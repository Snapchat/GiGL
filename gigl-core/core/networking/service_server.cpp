#include "networking/service_server.h"

#include <sys/socket.h>
#include <unistd.h>

#include <asio.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <utility>

#include "networking/connection.h"
#include "networking/io_threads.h"
#include "networking/reply_budget.h"
#include "networking/transport_util.h"

namespace gigl::networking {
namespace {

constexpr std::chrono::milliseconds kAcceptRetryDelay{10};
constexpr std::chrono::seconds kAcceptErrorLogInterval{60};

struct Hosted {
    std::unique_ptr<Service> service;
    std::optional<ReplyBudget> budget;
    std::unique_ptr<asio::thread_pool> pool;
};

class Session;

// What the server shares with its sessions.
struct ServerState {
    ServiceServerConfig config;
    std::vector<Hosted> hosted{};
    ConnectionCounters connectionCounters{};
    std::atomic<int64_t> protocolErrors{0};
    std::atomic<int64_t> acceptErrors{0};

    std::mutex mutex{};
    std::condition_variable changed{};
    std::set<std::shared_ptr<Session>> sessions{}; // the open connections; guarded by mutex
    int64_t requestsInService = 0;                 // requests whose Job exists; guarded by mutex
};

std::shared_ptr<const SendBuffer> errorFrame(ErrorCode errorCode, std::string message, uint64_t requestId) {
    const ErrorMessage error{static_cast<uint32_t>(errorCode), std::move(message)};
    return std::make_shared<const SendBuffer>(error.encode(requestId));
}

// Counts one request in ServerState::requestsInService for as long as it lives.
class CountedRequest {
public:
    explicit CountedRequest(ServerState& state) : _state(state) {
        const std::lock_guard<std::mutex> lock(_state.mutex);
        ++_state.requestsInService;
    }
    ~CountedRequest() {
        const std::lock_guard<std::mutex> lock(_state.mutex);
        --_state.requestsInService;
        _state.changed.notify_all();
    }
    CountedRequest(const CountedRequest&) = delete;
    CountedRequest& operator=(const CountedRequest&) = delete;

private:
    ServerState& _state;
};

// One request from prepare() until its reply has been handed to its connection or given up. stop() waits until none
// exists, so that no request is still waiting for a budget when the pools are joined.
struct Job {
    CountedRequest counted; // first, so that the request is counted until the rest of the job is destroyed
    std::shared_ptr<Session> session;
    uint64_t requestId;
    std::function<SendBuffer()> build;
    uint64_t maxFrameBytes; // the payload size limit of the reply
};

// A reply frame together with the budget it holds. The members are destroyed in reverse order, so the frame is freed
// before its bytes are granted again.
struct LeasedReply {
    BudgetLease lease;
    SendBuffer frame;
};

void runJob(const std::shared_ptr<Job>& job, BudgetLease lease);

// One connection of a client. Every member except the constructor arguments and _abandoned is touched only on the
// connection's executor, a strand.
class Session : public ConnectionHandler, public std::enable_shared_from_this<Session> {
public:
    Session(ServerState& state, asio::any_io_executor executor) : _state(state), _executor(std::move(executor)) {}

    [[nodiscard]] const asio::any_io_executor& executor() const {
        return _executor;
    }

    // Any thread. True once no reply of this session can be sent.
    [[nodiscard]] bool abandoned() const {
        return _abandoned.load();
    }

    // Before anything else runs on the executor. The connection and the session hold each other until it closes.
    void start(std::shared_ptr<Connection> connection) {
        _connection = std::move(connection);
        asio::post(_executor, [self = shared_from_this()] { self->resumeReading(); });
    }

    // Queues Goodbye behind the queued replies and closes once everything is written.
    void goodbye() {
        if (_closing) {
            return;
        }
        beginClosing();
        _connection->send(std::make_shared<const SendBuffer>(Goodbye::encode(/*requestId=*/0)));
        _connection->closeAfterWrites();
    }

    void forceClose() {
        _connection->close("the server stopped");
    }

    // The reply of a request that is in service; null if not even an Error frame could be built.
    void finish(std::shared_ptr<const SendBuffer> frame) {
        --_framesInService;
        if (_closing) {
            return;
        }
        if (!frame) {
            _connection->close("out of memory while answering a request");
            return;
        }
        _connection->send(std::move(frame));
        resumeReading();
    }

    void onHeader(const FrameHeader& header) override {
        if (_closing) {
            return;
        }
        if (_hosted == nullptr) {
            if (header.messageType != MessageType::Handshake) {
                fail(ErrorCode::Protocol, "the first frame must be a Handshake", header.requestId);
                return;
            }
            // So that a peer whose handshake has not been accepted cannot make the server allocate.
            if (header.payloadBytes > kMaxFirstFramePayloadBytes) {
                fail(ErrorCode::Protocol, "the first frame is too long to be a Handshake", header.requestId);
                return;
            }
        } else if (header.messageType == MessageType::Goodbye) {
            try {
                requireHeader(
                    header, MessageType::Goodbye, /*allowedFlags=*/0, /*hasEntries=*/false, /*payloadSize=*/0);
            } catch (const ProtocolError& error) {
                fail(ErrorCode::Protocol, error.what(), header.requestId);
                return;
            }
            // The client has failed its own open calls, so the replies in service are dropped.
            _connection->close("the client said goodbye");
            return;
        } else if (header.messageType != _hosted->service->requestType()) {
            fail(ErrorCode::Protocol,
                 "unexpected message type " + std::to_string(static_cast<uint16_t>(header.messageType)),
                 header.requestId);
            return;
        }
        if (const std::optional<PayloadView> payload = _connection->takeBuffered(header.payloadBytes)) {
            handleFrame(header, *payload);
            return;
        }
        _connection->readPayload(header.payloadBytes,
                                 [self = shared_from_this(), header](const asio::error_code& error, PayloadView view) {
                                     if (!error) {
                                         self->handleFrame(header, view);
                                     }
                                 });
    }

    void onProtocolError(const std::string& what) override {
        fail(ErrorCode::Protocol, what, /*requestId=*/0);
    }

    void onWritten() override {
        resumeReading();
    }

    void onClosed(const std::string& /*reason*/) override {
        beginClosing();
        const std::lock_guard<std::mutex> lock(_state.mutex);
        _state.sessions.erase(shared_from_this());
        _state.changed.notify_all();
    }

private:
    // Asks for the next frame unless one is being read, the connection is closing, or it is at a limit. Everything that
    // can lift one of those calls this again.
    void resumeReading() {
        if (_closing || _reading) {
            return;
        }
        if (_framesInService >= kMaxFramesInService || _connection->queuedBytes() >= kMaxQueuedReplyBytes) {
            return;
        }
        _reading = true;
        _connection->readHeader();
    }

    void handleFrame(const FrameHeader& header, PayloadView payload) {
        if (_closing) {
            return;
        }
        try {
            if (_hosted == nullptr) {
                handleHandshake(header, payload);
            } else {
                handleRequest(header, payload);
            }
        } catch (const ProtocolError& error) {
            fail(ErrorCode::Protocol, error.what(), header.requestId);
        } catch (const std::bad_alloc&) {
            fail(ErrorCode::Protocol, "out of memory while handling the request", header.requestId);
        }
        _reading = false;
        resumeReading();
    }

    void handleHandshake(const FrameHeader& header, PayloadView payload) {
        const Handshake handshake = Handshake::decode(header, payload);
        Hosted* hosted = nullptr;
        for (Hosted& candidate : _state.hosted) {
            if (candidate.service->requestType() == handshake.requestType) {
                hosted = &candidate;
            }
        }
        if (hosted == nullptr) {
            fail(ErrorCode::Protocol,
                 "no service answers message type " + std::to_string(static_cast<uint16_t>(handshake.requestType)),
                 header.requestId);
            return;
        }
        if (handshake.schemaFingerprint != hosted->service->schemaFingerprint()) {
            fail(ErrorCode::SchemaMismatch,
                 "the client's schema of the " + std::string(hosted->service->name()) +
                     " service differs from the server's (client partition " +
                     std::to_string(handshake.clientPartitionIndex) + ", process " +
                     std::to_string(handshake.clientProcessId) + ")",
                 header.requestId);
            return;
        }
        _hosted = hosted;
        const HandshakeAck ack{static_cast<uint32_t>(_state.config.partitionIndex), _state.config.maxFrameBytes};
        _connection->send(std::make_shared<const SendBuffer>(ack.encode(header.requestId)));
    }

    void handleRequest(const FrameHeader& header, PayloadView payload) {
        PreparedReply reply = _hosted->service->prepare(header, payload);
        const std::shared_ptr<Job> job(new Job{CountedRequest(_state),
                                               shared_from_this(),
                                               header.requestId,
                                               std::move(reply.build),
                                               _state.config.maxFrameBytes});
        ++_framesInService;
        asio::thread_pool& pool = *_hosted->pool;
        if (!_hosted->budget) {
            asio::post(pool, [job] { runJob(job, BudgetLease{}); });
            return;
        }
        _hosted->budget->acquire(reply.budgetBytes, [job, &pool](BudgetLease lease) {
            asio::post(pool, [job, lease = std::move(lease)]() mutable { runJob(job, std::move(lease)); });
        });
    }

    void beginClosing() {
        _closing = true;
        _abandoned.store(true);
    }

    // Queues an Error frame, then closes once it and everything before it is written.
    void fail(ErrorCode errorCode, std::string message, uint64_t requestId) {
        if (_closing) {
            return;
        }
        _state.protocolErrors.fetch_add(1);
        beginClosing();
        try {
            _connection->send(errorFrame(errorCode, std::move(message), requestId));
            _connection->closeAfterWrites();
        } catch (const std::bad_alloc&) {
            _connection->close("out of memory while refusing a frame");
        }
    }

    ServerState& _state;
    const asio::any_io_executor _executor;
    std::shared_ptr<Connection> _connection;
    Hosted* _hosted = nullptr; // null until the handshake is accepted
    int32_t _framesInService = 0;
    bool _reading = false;               // from readHeader() until the frame's payload has been handled
    bool _closing = false;               // no further frame is read or sent
    std::atomic<bool> _abandoned{false}; // _closing, for the pool threads
};

// The frame that answers the job's request. Throws what `build` throws.
std::shared_ptr<const SendBuffer> buildReply(const Job& job, BudgetLease lease) {
    SendBuffer frame = job.build();
    const uint64_t payloadBytes = frame.size() - kFrameHeaderBytes;
    if (payloadBytes > job.maxFrameBytes) {
        return errorFrame(ErrorCode::LookupFailed,
                          "a reply of " + std::to_string(payloadBytes) + " payload bytes exceeds the limit of " +
                              std::to_string(job.maxFrameBytes) +
                              " (GIGL_NATIVE_FETCH_MAX_FRAME_BYTES, the same on every node)",
                          job.requestId);
    }
    const auto leased = std::make_shared<const LeasedReply>(LeasedReply{std::move(lease), std::move(frame)});
    return {leased, &leased->frame};
}

// On a service's pool. Never throws for a failed build: the pool would end the process.
void runJob(const std::shared_ptr<Job>& job, BudgetLease lease) {
    if (job->session->abandoned()) {
        return; // the work is skipped, and the lease goes back
    }
    std::shared_ptr<const SendBuffer> frame;
    try {
        try {
            frame = buildReply(*job, std::move(lease));
        } catch (const std::exception& error) {
            frame = errorFrame(ErrorCode::LookupFailed, error.what(), job->requestId);
        } catch (...) {
            frame = errorFrame(ErrorCode::LookupFailed, "unknown error", job->requestId);
        }
    } catch (const std::bad_alloc&) {
        frame = nullptr; // not even the error frame: finish() closes the connection
    }
    asio::post(job->session->executor(),
               [session = job->session, frame = std::move(frame)]() mutable { session->finish(std::move(frame)); });
}

ServiceServerConfig validated(ServiceServerConfig config, const std::vector<HostedService>& services) {
    const auto require = [&config](bool holds, std::string_view rule) {
        if (!holds) {
            throw std::invalid_argument(config.name + ": " + std::string(rule));
        }
    };
    require(config.partitionIndex >= 0, "partitionIndex must not be negative");
    require(config.ioThreads >= 1, "ioThreads must be at least 1");
    require(config.maxFrameBytes >= 1, "maxFrameBytes must be at least 1");
    require(config.writeStallTimeout.count() > 0, "writeStallTimeout must be positive");
    std::set<MessageType> requestTypes;
    for (const HostedService& hosted : services) {
        require(hosted.service != nullptr, "a service is null");
        require(hosted.threads >= 1, "the threads of a service must be at least 1");
        require(hosted.maxReplyBytesInFlight.value_or(1) >= 1, "maxReplyBytesInFlight must be at least 1");
        require(requestTypes.insert(hosted.service->requestType()).second, "two services have one request type");
    }
    return config;
}

} // namespace

class ServiceServer::Impl {
public:
    Impl(ServiceServerConfig config, std::vector<HostedService> services)
        : _state{validated(std::move(config), services)},
          _ioThreads(_state.config.ioThreads),
          _acceptor(asio::make_strand(_ioThreads.context())),
          _acceptRetryTimer(_acceptor.get_executor()) {
        for (HostedService& service : services) {
            Hosted hosted{std::move(service.service),
                          std::nullopt,
                          std::make_unique<asio::thread_pool>(static_cast<size_t>(service.threads))};
            if (service.maxReplyBytesInFlight) {
                hosted.budget.emplace(*service.maxReplyBytesInFlight);
            }
            _state.hosted.push_back(std::move(hosted));
        }
        bindAndListen();
        asio::post(_acceptor.get_executor(), [this] { acceptNext(); });
    }

    ~Impl() {
        try {
            stop();
        } catch (const std::exception& error) {
            // Only running out of memory gets here. The server's threads may still use the members, so going on to
            // destroy them is not safe.
            std::fprintf(stderr, "%s: stop failed: %s\n", _state.config.name.c_str(), error.what());
            std::abort();
        }
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    [[nodiscard]] uint16_t port() const {
        return _port;
    }

    void stop() {
        const std::lock_guard<std::mutex> stopGuard(_stopMutex);
        if (_stopped) {
            return;
        }
        _stopped = true;
        closeAcceptor(); // no session is added after this

        for (const std::shared_ptr<Session>& session : openSessions()) {
            asio::post(session->executor(), [session] { session->goodbye(); });
        }
        const auto allClosed = [this] { return _state.sessions.empty(); };
        std::unique_lock<std::mutex> lock(_state.mutex);
        if (!_state.changed.wait_for(lock, kGracefulStopWait, allClosed)) {
            lock.unlock();
            for (const std::shared_ptr<Session>& session : openSessions()) {
                asio::post(session->executor(), [session] { session->forceClose(); });
            }
            lock.lock();
            _state.changed.wait(lock, allClosed);
        }
        // Requests that wait for a budget are granted as the running ones finish, and are skipped.
        _state.changed.wait(lock, [this] { return _state.requestsInService == 0; });
        lock.unlock();
        for (Hosted& hosted : _state.hosted) {
            hosted.pool->join();
        }
        _ioThreads.releaseWork();
        _ioThreads.join();
    }

    std::map<std::string, int64_t> takeCounters() {
        ConnectionCounters& connections = _state.connectionCounters;
        std::map<std::string, int64_t> counters{{"bytes_sent", connections.bytesSent.exchange(0)},
                                                {"bytes_received", connections.bytesReceived.exchange(0)},
                                                {"write_stall_closes", connections.writeStallCloses.exchange(0)},
                                                {"protocol_errors", _state.protocolErrors.exchange(0)},
                                                {"accept_errors", _state.acceptErrors.exchange(0)}};
        {
            const std::lock_guard<std::mutex> lock(_state.mutex);
            counters["open_connections"] = static_cast<int64_t>(_state.sessions.size());
        }
        for (Hosted& hosted : _state.hosted) {
            if (hosted.budget) {
                const std::string prefix(hosted.service->name());
                counters[prefix + "_budget_waits"] = hosted.budget->takeWaitCount();
                counters[prefix + "_budget_bytes_in_use"] = static_cast<int64_t>(hosted.budget->bytesInUse());
            }
            counters.merge(hosted.service->takeCounters());
        }
        return counters;
    }

private:
    void bindAndListen() {
        const ServiceServerConfig& config = _state.config;
        try {
            const asio::ip::tcp::endpoint endpoint(asio::ip::make_address(config.bindHost), config.port);
            _acceptor.open(endpoint.protocol());
            setCloseOnExec(_acceptor.native_handle());
            _acceptor.set_option(asio::ip::tcp::acceptor::reuse_address(/*v=*/true));
            _acceptor.bind(endpoint);
            _acceptor.listen();
            _port = _acceptor.local_endpoint().port();
        } catch (const asio::system_error& error) {
            throw std::runtime_error(config.name + ": cannot listen on " + config.bindHost + ":" +
                                     std::to_string(config.port) + ": " + error.what());
        }
    }

    // On the acceptor's strand, as onAccept is.
    void acceptNext() {
        if (!_acceptor.is_open()) {
            return;
        }
        auto socket = std::make_shared<asio::ip::tcp::socket>(asio::make_strand(_ioThreads.context()));
        _acceptor.async_accept(*socket, [this, socket](const asio::error_code& error) { onAccept(error, *socket); });
    }

    void onAccept(const asio::error_code& error, asio::ip::tcp::socket& socket) {
        if (error == asio::error::operation_aborted || !_acceptor.is_open()) {
            return;
        }
        if (error) {
            // A transient failure such as running out of file descriptors: count it, say so (at most once a
            // minute), and try again shortly.
            _state.acceptErrors.fetch_add(1);
            logAcceptError(error);
            _acceptRetryTimer.expires_after(kAcceptRetryDelay);
            _acceptRetryTimer.async_wait([this](const asio::error_code& timerError) {
                if (!timerError) {
                    acceptNext();
                }
            });
            return;
        }
        setCloseOnExecAndNoDelay(socket);
        const auto session = std::make_shared<Session>(_state, socket.get_executor());
        const ConnectionOptions options{
            _state.config.maxFrameBytes, _state.config.writeStallTimeout, &_state.connectionCounters};
        auto connection = std::make_shared<Connection>(std::move(socket), options, session);
        {
            const std::lock_guard<std::mutex> lock(_state.mutex);
            _state.sessions.insert(session);
        }
        session->start(std::move(connection));
        acceptNext();
    }

    // On the acceptor's strand, so the log time needs no lock.
    void logAcceptError(const asio::error_code& error) {
        const auto now = std::chrono::steady_clock::now();
        if (_lastAcceptErrorLog && now - *_lastAcceptErrorLog < kAcceptErrorLogInterval) {
            return;
        }
        _lastAcceptErrorLog = now;
        const std::string line = _state.config.name + ": accept failed with errno " + std::to_string(error.value()) +
                                 " (" + error.message() + "); retrying every " +
                                 std::to_string(kAcceptRetryDelay.count()) +
                                 " ms. Too many open files (EMFILE) means the process file descriptor limit is too "
                                 "low.\n";
        // Not std::cerr: without a free descriptor, UBSan cannot check the stream's type and reports it as invalid.
        std::fputs(line.c_str(), stderr);
    }

    void closeAcceptor() {
        std::promise<void> closed;
        asio::post(_acceptor.get_executor(), [this, &closed] {
            asio::error_code ignored;
            _acceptRetryTimer.cancel();
            // On Linux this stops the listener for every holder of the descriptor, including a forked child's copy.
            ::shutdown(_acceptor.native_handle(), SHUT_RDWR);
            _acceptor.close(ignored);
            closed.set_value();
        });
        closed.get_future().wait();
    }

    std::vector<std::shared_ptr<Session>> openSessions() {
        const std::lock_guard<std::mutex> lock(_state.mutex);
        return {_state.sessions.begin(), _state.sessions.end()};
    }

    // _state is declared first: the handlers that the io_context destroys last still point at it.
    ServerState _state;
    IoThreads _ioThreads;
    asio::ip::tcp::acceptor _acceptor;
    asio::steady_timer _acceptRetryTimer;
    std::optional<std::chrono::steady_clock::time_point> _lastAcceptErrorLog; // acceptor strand only
    std::mutex _stopMutex;
    bool _stopped = false; // guarded by _stopMutex
    uint16_t _port = 0;
};

ServiceServer::ServiceServer(ServiceServerConfig config, std::vector<HostedService> services)
    : _impl(std::make_unique<Impl>(std::move(config), std::move(services))), _creatorProcessId(::getpid()) {}

ServiceServer::~ServiceServer() {
    destroyUnlessForked(_impl, _creatorProcessId);
}

uint16_t ServiceServer::port() const {
    return _impl->port();
}

void ServiceServer::stop() {
    if (::getpid() == _creatorProcessId) {
        _impl->stop();
    }
}

std::map<std::string, int64_t> ServiceServer::takeCounters() {
    requireCreatorProcess(_creatorProcessId, "ServiceServer::takeCounters");
    return _impl->takeCounters();
}

} // namespace gigl::networking
