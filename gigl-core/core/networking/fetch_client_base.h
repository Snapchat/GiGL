// The part of a fetch client that does not depend on what is fetched: the IO threads, the connections to the servers
// of the other partitions (connect, handshake, write queue, frame header loop), the table of fetches in flight with
// their deadlines, the queue of finished fetches with its eventfd, and shutdown.
//
// NeighborFetchClient and FeatureFetchClient derive their Impl from FetchClientBase and supply what differs: how a
// submit is routed and turned into request frames, how a reply frame is read, and how a failure is described.
//
// Threading model:
//   - Caller threads run beginSubmit(), handOff(), publish(), takeCompletions(), shutdown(), numPendingFetches() and
//     takeBaseCounters(). They never touch a peer, a connection or a socket.
//   - One IO thread runs one asio::io_context. It owns every peer, connection, socket and timer, and everything the
//     clients keep per fetch and per connection. The base keeps a vector of IO threads so that the thread count is a
//     parameter, but only a count of exactly 1 is accepted: the clients' per-fetch and per-connection state is not
//     guarded for use from a second thread.
//   - The fetch table and the completion queue each have a mutex, so any thread may complete a fetch.
// Invariant: every fetch that beginSubmit() returns ends in exactly one completion: from publish() before it is
// handed off, or from completeFetch()/failFetch() after. FetchCore::finished decides the race; the loser does nothing.
// Transport threads never take the GIL and never call Python.

#pragma once

#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <asio.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "networking/neighbor_fetch_client.h" // PeerAddress, SubmitGate
#include "networking/transport_util.h"
#include "networking/wire_format.h"

namespace gigl::networking {

using SteadyClock = std::chrono::steady_clock;

// What the base needs to know of one fetch. A client's fetch state derives from it.
struct FetchCore {
    uint64_t token = 0;
    SteadyClock::time_point deadline;
    std::atomic<bool> finished{false}; // set once, by the call that completes the fetch
};

struct FetchClientBaseConfig {
    std::string className;     // for messages: "NeighborFetchClient"
    std::string fetchName;     // for messages: "neighbor fetch"
    std::string counterPrefix; // "tcp_" or "tcp_feature_"
    MessageType helloType;     // Hello or FeatureHello
    uint64_t schemaFingerprint;
    int32_t partitionIndex;
    int32_t numPartitions;
    std::vector<PeerAddress> peers; // exactly one per partition other than partitionIndex
    double requestTimeoutSeconds;   // > 0
    uint64_t maxFrameBytes;         // >= 1
    int32_t connectionsPerPeer = 1; // [1, 8]
    int32_t ioThreads = 1;          // exactly 1
    std::shared_ptr<SubmitGate> testSubmitGate;
};

enum class ConnectionState { Idle, Connecting, Handshaking, Ready, Closed };

// Completion: an aggregate {uint64_t token; std::optional<std::string> errorMessage; ...rest default-constructible}.
// Fetch: derives from FetchCore. ConnectionData: the client's own per-connection state, built from an io_context.
template<typename Completion, typename Fetch, typename ConnectionData>
class FetchClientBase {
public:
    struct Peer;

    // Owned by the IO thread of its peer.
    // NOLINTBEGIN(misc-non-private-member-variables-in-classes): the constructor makes this more than a plain struct
    struct Connection {
        Connection(asio::io_context& context, Peer* owner, int32_t connectionIndex)
            : peer(owner), index(connectionIndex), socket(context), resolver(context), data(context) {}
        Peer* const peer;
        const int32_t index;
        asio::ip::tcp::socket socket;
        asio::ip::tcp::resolver resolver;
        ConnectionState state = ConnectionState::Idle;
        uint64_t serverMaxFrameBytes = 0; // from the HelloAck
        std::deque<std::shared_ptr<const SendBuffer>> writeQueue;
        bool writing = false;
        std::array<uint8_t, kFrameHeaderBytes> headerBytes{};
        std::vector<uint8_t> controlPayload; // a HelloAck or Error payload
        // Bytes read ahead of what readExactly() was asked for: inputBuffer[inputBegin, inputEnd). Allocated on the
        // first small read.
        std::vector<uint8_t> inputBuffer;
        size_t inputBegin = 0;
        size_t inputEnd = 0;
        ConnectionData data;
    };
    // NOLINTEND(misc-non-private-member-variables-in-classes)

    struct Peer {
        PeerAddress address;  // immutable; caller threads read it for messages
        size_t ioThreadIndex; // immutable
        bool failed = false;  // for good; owning IO thread only, like everything below
        std::string failureReason;
        std::vector<std::unique_ptr<Connection>> connections;
    };

    FetchClientBase(const FetchClientBase&) = delete;
    FetchClientBase& operator=(const FetchClientBase&) = delete;

    // ---- Caller threads -------------------------------------------------------------------------------------------

    int completionFileDescriptor() const {
        return _completionFd.get();
    }

    // Never blocks. Swaps out the queue and resets the eventfd under the completion mutex, so no wake-up is lost.
    std::vector<Completion> takeCompletions() {
        requireCreatorProcess("takeCompletions");
        std::vector<Completion> taken;
        const std::lock_guard<std::mutex> lock(_completionMutex);
        taken.swap(_completions);
        eventfd_t ignoredValue = 0;
        ::eventfd_read(_completionFd.get(), &ignoredValue); // EAGAIN when already reset
        return taken;
    }

    // Idempotent. Fails every fetch in flight with the shutdown message, sends GOODBYE, closes the sockets and joins
    // the IO threads.
    void shutdown() {
        requireCreatorProcess("shutdown");
        const std::lock_guard<std::mutex> shutdownGuard(_shutdownMutex); // the joins below run under it
        requireNotIoThread("shutdown");
        if (_shutdownComplete) {
            return;
        }
        {
            const std::lock_guard<std::mutex> lock(_lifecycleMutex);
            _accepting = false;
        }
        // Thread 0 first: it fails the fetches. Every hand-off was posted before _accepting was cleared, so it has run.
        runOnIoThreadAndWait(0, [this] {
            _closed = true;
            _deadlineTimer.cancel();
            for (const std::shared_ptr<Fetch>& fetch : fetchesInFlight()) {
                failFetch(fetch, _shutdownMessage);
            }
        });
        for (size_t threadIndex = 0; threadIndex < _ioThreads.size(); ++threadIndex) {
            runOnIoThreadAndWait(threadIndex, [this, threadIndex] { closePeersOf(threadIndex); });
        }
        for (const std::unique_ptr<IoThread>& ioThread : _ioThreads) {
            ioThread->workGuard.reset();
        }
        for (const std::unique_ptr<IoThread>& ioThread : _ioThreads) {
            ioThread->thread.join();
        }
        _shutdownComplete = true;
    }

    int64_t numPendingFetches() const {
        const std::lock_guard<std::mutex> lock(_tokensMutex);
        return static_cast<int64_t>(_tokensInFlight.size());
    }

    pid_t creatorProcessId() const {
        return _creatorProcessId;
    }

protected:
    explicit FetchClientBase(FetchClientBaseConfig config)
        : _base(validated(std::move(config))),
          _shutdownMessage(_base.fetchName + " client shut down"),
          _creatorProcessId(::getpid()),
          _ioThreads(makeIoThreads(_base.ioThreads)),
          _completionFd(::eventfd(/*initval=*/0, EFD_CLOEXEC | EFD_NONBLOCK)),
          _deadlineTimer(_ioThreads.front()->context) {
        if (_completionFd.get() < 0) {
            throw std::runtime_error(_base.className + ": eventfd failed");
        }
        std::vector<PeerAddress> sortedPeers = _base.peers;
        std::sort(sortedPeers.begin(), sortedPeers.end(), [](const PeerAddress& left, const PeerAddress& right) {
            return left.partitionIndex < right.partitionIndex;
        });
        _peers.resize(static_cast<size_t>(_base.numPartitions));
        for (size_t ordinal = 0; ordinal < sortedPeers.size(); ++ordinal) {
            auto peer = std::make_unique<Peer>();
            peer->address = sortedPeers[ordinal];
            peer->ioThreadIndex = ordinal % _ioThreads.size();
            for (int32_t index = 0; index < _base.connectionsPerPeer; ++index) {
                peer->connections.push_back(
                    std::make_unique<Connection>(_ioThreads[peer->ioThreadIndex]->context, peer.get(), index));
            }
            _peers[static_cast<size_t>(peer->address.partitionIndex)] = std::move(peer);
        }
    }

    // Starts the IO threads. The most derived constructor calls it as its last statement, so that no constructor that
    // can still throw runs with a thread alive, and no thread can reach a hook before the client is fully built.
    void startIoThreads() {
        for (const std::unique_ptr<IoThread>& ioThread : _ioThreads) {
            ioThread->thread = std::thread([&context = ioThread->context, name = _base.className] {
                try {
                    context.run();
                } catch (const std::exception& exception) {
                    std::cerr << name << ": an IO thread failed: " << exception.what() << std::endl;
                    std::abort();
                } catch (...) {
                    std::cerr << name << ": an IO thread failed with an unknown exception" << std::endl;
                    std::abort();
                }
            });
        }
        _ioThreadsStarted = true;
    }

    // The most derived destructor must call shutdownQuietly(): the hooks are gone by the time this one runs. A client
    // whose IO threads are still running here would call a destroyed hook, so that is a fatal programming error. It
    // aborts with a message instead of using assert(), which release builds drop; this is the pattern the IO thread
    // wrapper uses for its fatal errors. The check does not apply in a forked child: the client's destructor leaks the
    // implementation there, because the child owns copies of the memory but not the threads.
    ~FetchClientBase() {
        if (_ioThreadsStarted && !_shutdownComplete && ::getpid() == _creatorProcessId) {
            std::cerr << _base.className
                      << ": destroyed with its IO threads running; the most derived destructor must call "
                         "shutdownQuietly()"
                      << std::endl;
            std::abort();
        }
    }

    void shutdownQuietly() noexcept {
        try {
            shutdown();
        } catch (...) {
            // shutdown only throws in a process that does not own the threads (a forked child), which leaks them.
        }
    }

    // ---- What a client supplies. All run on the IO thread of the connection, peer or fetch they are given. ---------

    // The handshake is done: send what was waiting for it.
    virtual void onConnectionReady(Connection& connection) = 0;
    // A frame that is not HelloAck, Error or Goodbye has arrived; its payload is unread. Read it with readExactly()
    // and end with readHeader(connection), or fail the peer.
    virtual void onReplyHeader(Connection& connection, const FrameHeader& header) = 0;
    // The server could not answer request frame `requestId`: fail the fetches of that frame only.
    virtual void onLookupFailed(Connection& connection, uint64_t requestId, const std::string& cause) = 0;
    // The peer is failed for good and its sockets are closed (also at shutdown): fail every fetch that waits on it
    // with failFetch(), then drop the client's own state of its connections.
    virtual void onPeerFailed(Peer& peer, const std::string& reason) = 0;
    // The fetch was just completed as an error: drop what the client holds for it.
    virtual void onFetchFailed(Fetch& fetch) = 0;
    // The whole error message of a fetch whose deadline passed.
    virtual std::string describeTimeout(const Fetch& fetch, const std::string& cause) = 0;

    // ---- Caller-thread half of submit -----------------------------------------------------------------------------

    void requireCreatorProcess(const char* operation) const {
        if (::getpid() != _creatorProcessId) {
            throw std::runtime_error(_base.className + "::" + operation +
                                     " was called in a process other than the one that created the client");
        }
    }

    // Waiting for an IO thread from an IO thread would never return, so that is a fatal programming error.
    void requireNotIoThread(const char* operation) const {
        for (const std::unique_ptr<IoThread>& ioThread : _ioThreads) {
            if (ioThread->thread.get_id() == std::this_thread::get_id()) {
                std::cerr << _base.className << "::" << operation << " was called from an IO thread" << std::endl;
                std::abort();
            }
        }
    }

    // Accepts a fetch: reserves its token and starts its deadline. std::runtime_error after shutdown or for a token
    // that is in flight. The caller must end with publish() or handOff().
    std::shared_ptr<Fetch> beginSubmit(uint64_t token) {
        {
            const std::lock_guard<std::mutex> lock(_lifecycleMutex);
            if (!_accepting) {
                throw std::runtime_error(_base.className + ": submit after shutdown");
            }
        }
        {
            const std::lock_guard<std::mutex> lock(_tokensMutex);
            if (!_tokensInFlight.insert(token).second) {
                throw std::runtime_error("submit: token " + std::to_string(token) + " is already in flight");
            }
        }
        if (_base.testSubmitGate != nullptr) {
            _base.testSubmitGate->waitUntilOpen();
        }
        auto fetch = std::make_shared<Fetch>();
        fetch->token = token;
        fetch->deadline = SteadyClock::now() + std::chrono::duration_cast<SteadyClock::duration>(
                                                   std::chrono::duration<double>(_base.requestTimeoutSeconds));
        return fetch;
    }

    // Queues a completion and signals the eventfd. Any thread.
    void publish(Completion completion) {
        {
            const std::lock_guard<std::mutex> lock(_tokensMutex);
            _tokensInFlight.erase(completion.token);
        }
        const std::lock_guard<std::mutex> lock(_completionMutex);
        _completions.push_back(std::move(completion));
        ::eventfd_write(_completionFd.get(), /*value=*/1);
    }

    // Registers the fetch and runs tasks[i] on IO thread i (an empty task is skipped). Registration and posting happen
    // under the lifecycle lock, which shutdown() takes before it fails the registered fetches, so a fetch handed off
    // here is always completed. std::runtime_error after shutdown.
    void handOff(const std::shared_ptr<Fetch>& fetch, std::vector<std::function<void()>> tasks) {
        {
            const std::lock_guard<std::mutex> lock(_lifecycleMutex);
            if (_accepting) {
                {
                    const std::lock_guard<std::mutex> fetchesLock(_fetchesMutex);
                    _fetches[fetch->token] = fetch;
                }
                for (size_t threadIndex = 0; threadIndex < _ioThreads.size(); ++threadIndex) {
                    std::function<void()> task = threadIndex < tasks.size() ? std::move(tasks[threadIndex]) : nullptr;
                    if (threadIndex != 0 && !task) {
                        continue;
                    }
                    asio::post(_ioThreads[threadIndex]->context, [this, threadIndex, fetch, task = std::move(task)] {
                        if (threadIndex == 0) {
                            armDeadlineTimer();
                        }
                        if (task && !fetch->finished) {
                            task();
                        }
                    });
                }
                return;
            }
        }
        {
            const std::lock_guard<std::mutex> lock(_tokensMutex);
            _tokensInFlight.erase(fetch->token);
        }
        throw std::runtime_error(_base.className + ": submit after shutdown");
    }

    // Runs `task` on IO thread 0 and waits for it. Does nothing after shutdown.
    template<typename Task>
    void runOnIoThread(Task task) {
        auto done = std::make_shared<std::promise<void>>();
        {
            const std::lock_guard<std::mutex> lock(_lifecycleMutex);
            if (!_accepting) {
                return;
            }
            requireNotIoThread("runOnIoThread"); // the threads are joined only after _accepting is cleared
            asio::post(_ioThreads.front()->context, [task = std::move(task), done]() mutable {
                task();
                done->set_value();
            });
        }
        done->get_future().wait();
    }

    // ---- IO threads -----------------------------------------------------------------------------------------------

    Peer& peerOf(int32_t partitionIndex) {
        return *_peers[static_cast<size_t>(partitionIndex)];
    }

    const std::vector<std::unique_ptr<Peer>>& peers() const {
        return _peers; // index = partition; the own partition holds nullptr
    }

    size_t numFetchesInFlight() const {
        const std::lock_guard<std::mutex> lock(_fetchesMutex);
        return _fetches.size();
    }

    bool isClosed() const {
        return _closed;
    }

    // The atomic flag in completeFetch() and failFetch() is the only guard against a second completion on several
    // paths: a peer failure that reaches one fetch through several of its frames, a lookup failure for a fetch that
    // already failed, the shutdown loop, and a reply that completes a fetch the deadline just failed.
    //
    // Completes the fetch once, successfully. False (and nothing happens) if it was already completed.
    bool completeFetch(const std::shared_ptr<Fetch>& fetch, Completion completion) {
        if (fetch->finished.exchange(true)) {
            return false;
        }
        forget(*fetch);
        publish(std::move(completion));
        return true;
    }

    // Completes the fetch once, as an error. False (and nothing happens) if it was already completed.
    bool failFetch(const std::shared_ptr<Fetch>& fetch, const std::string& message) {
        if (fetch->finished.exchange(true)) {
            return false;
        }
        forget(*fetch);
        onFetchFailed(*fetch);
        Completion completion{};
        completion.token = fetch->token;
        completion.errorMessage = message;
        publish(std::move(completion));
        return true;
    }

    // Starts connecting an idle connection; the hello goes out as soon as it is connected.
    void ensureConnecting(Connection& connection) {
        if (connection.state != ConnectionState::Idle) {
            return;
        }
        connection.state = ConnectionState::Connecting;
        const PeerAddress& address = connection.peer->address;
        connection.resolver.async_resolve(
            address.host,
            std::to_string(address.port),
            [this, &connection](const asio::error_code& error, const asio::ip::tcp::resolver::results_type& results) {
                if (_closed || connection.state != ConnectionState::Connecting) {
                    return;
                }
                if (error) {
                    failPeer(*connection.peer,
                             "could not resolve " + connection.peer->address.host + ": " + error.message());
                    return;
                }
                auto endpoints = std::make_shared<std::vector<asio::ip::tcp::endpoint>>();
                for (const auto& entry : results) {
                    endpoints->push_back(entry.endpoint());
                }
                connectTo(connection, endpoints, /*index=*/0);
            });
    }

    // Queues a frame for writing. `subRequestCount` > 0 counts it as a request frame.
    void send(Connection& connection,
              std::shared_ptr<const SendBuffer> frame,
              int64_t subRequestCount,
              int64_t idCount) {
        if (subRequestCount > 0) {
            _framesSent.fetch_add(1);
            _subRequestsSent.fetch_add(subRequestCount);
            _idsSent.fetch_add(idCount);
        }
        connection.writeQueue.push_back(std::move(frame));
        if (!connection.writing) {
            writeNext(connection);
        }
    }

    // Reads exactly byteCount (> 0) bytes into `destination`, then calls `next`. A failure fails the peer; on a closed
    // connection the chain ends silently.
    //
    // Small reads go through the connection's input buffer: one read call brings in whatever the peer has sent (up
    // to kInputBufferBytes), and the following small reads, which are usually the headers and payloads of the next
    // frames, are served from it with no system call. A read of more than kDirectReadMinBytes goes straight to
    // `destination` after the bytes already buffered are copied there, so rows and large payloads are not copied
    // through the buffer. Bytes arrive in order, and `next` runs after exactly byteCount bytes, as before. The bytes
    // received counter counts the bytes handed to a read, not the bytes read ahead into the buffer.
    // A `next` that is satisfied from the buffer is posted, not called from inside readExactly.
    template<typename Next>
    void readExactly(Connection& connection, uint8_t* destination, size_t byteCount, Next next) {
        if (_closed || connection.state == ConnectionState::Closed) {
            return;
        }
        const size_t buffered = connection.inputEnd - connection.inputBegin;
        const size_t fromBuffer = std::min(buffered, byteCount);
        if (fromBuffer > 0) {
            std::memcpy(destination, connection.inputBuffer.data() + connection.inputBegin, fromBuffer);
            connection.inputBegin += fromBuffer;
            _bytesReceived.fetch_add(static_cast<int64_t>(fromBuffer));
        }
        const size_t remaining = byteCount - fromBuffer;
        if (remaining == 0) {
            postContinuation(connection, std::move(next));
            return;
        }
        connection.inputBegin = 0; // the buffer is empty
        connection.inputEnd = 0;
        if (remaining > kDirectReadMinBytes) {
            asio::async_read(
                connection.socket,
                asio::buffer(destination + fromBuffer, remaining),
                [this, &connection, next = std::move(next)](const asio::error_code& error, size_t bytesRead) mutable {
                    if (_closed || connection.state == ConnectionState::Closed) {
                        return;
                    }
                    if (error) {
                        failPeer(*connection.peer, describeNetworkError(error));
                        return;
                    }
                    _bytesReceived.fetch_add(static_cast<int64_t>(bytesRead));
                    next();
                });
            return;
        }
        if (connection.inputBuffer.empty()) {
            connection.inputBuffer.resize(kInputBufferBytes);
        }
        asio::async_read(connection.socket,
                         asio::buffer(connection.inputBuffer),
                         asio::transfer_at_least(remaining),
                         [this, &connection, destination, fromBuffer, remaining, next = std::move(next)](
                             const asio::error_code& error, size_t bytesRead) mutable {
                             if (_closed || connection.state == ConnectionState::Closed) {
                                 return;
                             }
                             if (error) {
                                 failPeer(*connection.peer, describeNetworkError(error));
                                 return;
                             }
                             _bytesReceived.fetch_add(static_cast<int64_t>(remaining));
                             std::memcpy(destination + fromBuffer, connection.inputBuffer.data(), remaining);
                             connection.inputBegin = remaining;
                             connection.inputEnd = bytesRead;
                             next();
                         });
    }

    // Posts `next` to the IO thread instead of calling it. A continuation served from the buffer always goes through
    // the queue: the client has one IO thread, and handling several buffered replies in one handler run would delay the
    // submits and merge timers queued behind it, which makes completions and resubmits bursty and request frames
    // larger. Posting also keeps the stack bounded however many frames the buffer holds.
    template<typename Next>
    void postContinuation(Connection& connection, Next next) {
        asio::post(connection.socket.get_executor(), [this, &connection, next = std::move(next)]() mutable {
            if (_closed || connection.state == ConnectionState::Closed) {
                return;
            }
            next();
        });
    }

    // Waits for the next frame of the connection.
    void readHeader(Connection& connection) {
        readExactly(connection, connection.headerBytes.data(), connection.headerBytes.size(), [this, &connection] {
            onHeader(connection);
        });
    }

    void protocolError(Connection& connection, const std::string& what) {
        failPeer(*connection.peer, "protocol error: " + what);
    }

    // Marks the peer failed for good, closes its connections, and lets the client fail the fetches that wait on it.
    void failPeer(Peer& peer, const std::string& reason) {
        if (peer.failed) {
            return;
        }
        peer.failed = true;
        peer.failureReason = reason;
        for (const std::unique_ptr<Connection>& connection : peer.connections) {
            closeConnection(*connection);
        }
        onPeerFailed(peer, reason);
    }

    // "partition 2 (host:port)" or "partitions 1 (host:port), 2 (host:port)".
    std::string describePartitions(const std::set<int32_t>& partitions) const {
        std::string text = partitions.size() == 1 ? "partition " : "partitions ";
        bool first = true;
        for (const int32_t partitionIndex : partitions) {
            const PeerAddress& address = _peers[static_cast<size_t>(partitionIndex)]->address;
            text += (first ? "" : ", ") + std::to_string(partitionIndex) + " (" + address.host + ":" +
                    std::to_string(address.port) + ")";
            first = false;
        }
        return text;
    }

    // Deltas since the last call: <prefix>frames_sent, sub_requests_sent, ids_sent, bytes_sent, bytes_received.
    std::map<std::string, int64_t> takeBaseCounters() {
        const std::string& prefix = _base.counterPrefix;
        return {{prefix + "frames_sent", _framesSent.exchange(0)},
                {prefix + "sub_requests_sent", _subRequestsSent.exchange(0)},
                {prefix + "ids_sent", _idsSent.exchange(0)},
                {prefix + "bytes_sent", _bytesSent.exchange(0)},
                {prefix + "bytes_received", _bytesReceived.exchange(0)}};
    }

    const FetchClientBaseConfig& baseConfig() const {
        return _base;
    }

    const std::string& shutdownMessage() const {
        return _shutdownMessage;
    }

private:
    struct IoThread {
        asio::io_context context{1};
        asio::executor_work_guard<asio::io_context::executor_type> workGuard = asio::make_work_guard(context);
        std::thread thread;
    };

    static constexpr std::chrono::milliseconds kDeadlineCheckInterval{10};
    static constexpr uint64_t kMaxControlPayloadBytes = 1ULL << 20;
    // The size of a connection's input buffer, and the size above which a read goes straight to its destination.
    static constexpr size_t kInputBufferBytes = 64ULL << 10;
    static constexpr size_t kDirectReadMinBytes = 32ULL << 10;

    static FetchClientBaseConfig validated(FetchClientBaseConfig config) {
        const auto reject = [&config](const std::string& what) {
            throw std::invalid_argument(config.className + ": " + what);
        };
        if (config.numPartitions < 1 || config.partitionIndex < 0 || config.partitionIndex >= config.numPartitions) {
            reject("partitionIndex must be in [0, numPartitions)");
        }
        if (!(config.requestTimeoutSeconds > 0)) {
            reject("requestTimeoutSeconds must be positive");
        }
        // Far below the point where the nanosecond duration cast at submit would overflow (about 292 years).
        config.requestTimeoutSeconds = std::min(config.requestTimeoutSeconds, 1.0e9);
        if (config.maxFrameBytes < 1) {
            reject("maxFrameBytes must be at least 1");
        }
        if (config.connectionsPerPeer < 1 || config.connectionsPerPeer > 8) {
            reject("connectionsPerPeer must be in [1, 8]");
        }
        if (config.ioThreads != 1) {
            reject("ioThreads must be 1; more than one IO thread is not supported yet");
        }
        if (config.peers.size() != static_cast<size_t>(config.numPartitions - 1)) {
            reject("there must be exactly one peer per other partition");
        }
        std::set<int32_t> seenPartitions;
        for (const PeerAddress& peer : config.peers) {
            if (peer.partitionIndex < 0 || peer.partitionIndex >= config.numPartitions ||
                peer.partitionIndex == config.partitionIndex) {
                reject("a peer names its own or a nonexistent partition");
            }
            if (!seenPartitions.insert(peer.partitionIndex).second) {
                reject("two peers name the same partition");
            }
        }
        return config;
    }

    static std::vector<std::unique_ptr<IoThread>> makeIoThreads(int32_t count) {
        std::vector<std::unique_ptr<IoThread>> threads;
        for (int32_t index = 0; index < count; ++index) {
            threads.push_back(std::make_unique<IoThread>());
        }
        return threads;
    }

    template<typename Task>
    void runOnIoThreadAndWait(size_t threadIndex, Task task) {
        std::promise<void> done;
        asio::post(_ioThreads[threadIndex]->context, [&task, &done] {
            task();
            done.set_value();
        });
        done.get_future().wait();
    }

    std::vector<std::shared_ptr<Fetch>> fetchesInFlight() const {
        std::vector<std::shared_ptr<Fetch>> fetches;
        const std::lock_guard<std::mutex> lock(_fetchesMutex);
        fetches.reserve(_fetches.size());
        for (const auto& entry : _fetches) {
            fetches.push_back(entry.second);
        }
        return fetches;
    }

    void forget(const Fetch& fetch) {
        const std::lock_guard<std::mutex> lock(_fetchesMutex);
        _fetches.erase(fetch.token);
    }

    // ---- Deadlines (IO thread 0) ----------------------------------------------------------------------------------

    void armDeadlineTimer() {
        if (_deadlineTimerArmed || _closed) {
            return;
        }
        _deadlineTimerArmed = true;
        _deadlineTimer.expires_after(kDeadlineCheckInterval);
        _deadlineTimer.async_wait([this](const asio::error_code& error) {
            _deadlineTimerArmed = false;
            if (error || _closed) {
                return;
            }
            const auto now = SteadyClock::now();
            const std::string cause = "no reply within the " + formatSeconds(_base.requestTimeoutSeconds) +
                                      " s request timeout (" + formatSeconds(_base.requestTimeoutSeconds * 1e3) +
                                      " ms)";
            for (const std::shared_ptr<Fetch>& fetch : fetchesInFlight()) {
                if (fetch->deadline <= now && !fetch->finished) {
                    failFetch(fetch, describeTimeout(*fetch, cause));
                }
            }
            if (numFetchesInFlight() > 0) {
                armDeadlineTimer();
            }
        });
    }

    // ---- Connections (IO thread of the peer) ----------------------------------------------------------------------

    void connectTo(Connection& connection,
                   const std::shared_ptr<std::vector<asio::ip::tcp::endpoint>>& endpoints,
                   size_t index) {
        asio::error_code error;
        connection.socket.close(error);
        const asio::ip::tcp::endpoint& endpoint = (*endpoints)[index];
        connection.socket.open(endpoint.protocol(), error);
        if (error) {
            failPeer(*connection.peer, "could not open a socket: " + error.message());
            return;
        }
        setCloseOnExecAndNoDelay(connection.socket);
        connection.socket.async_connect(
            endpoint, [this, &connection, endpoints, index](const asio::error_code& connectError) {
                if (_closed || connection.state != ConnectionState::Connecting) {
                    return;
                }
                if (connectError) {
                    if (index + 1 < endpoints->size()) {
                        connectTo(connection, endpoints, index + 1);
                        return;
                    }
                    failPeer(*connection.peer, "connect failed: " + connectError.message());
                    return;
                }
                connection.state = ConnectionState::Handshaking;
                const HelloMessage hello{_base.schemaFingerprint,
                                         static_cast<uint32_t>(_base.partitionIndex),
                                         static_cast<uint32_t>(_creatorProcessId)};
                std::vector<uint8_t> frame = encodeHello(/*requestId=*/0, hello, _base.helloType);
                send(connection,
                     std::make_shared<const SendBuffer>(std::move(frame)),
                     /*subRequestCount=*/0,
                     /*idCount=*/0);
                readHeader(connection);
            });
    }

    // Writes the front frame and the small frames behind it in one gathered write (see gatheredFrameCount); a large
    // frame behind the front one waits for the next write.
    void writeNext(Connection& connection) {
        connection.writing = true;
        const size_t count = gatheredFrameCount(
            connection.writeQueue, [](const std::shared_ptr<const SendBuffer>& frame) { return frame->size(); });
        auto frames = std::make_shared<std::vector<std::shared_ptr<const SendBuffer>>>(
            connection.writeQueue.begin(), connection.writeQueue.begin() + static_cast<std::ptrdiff_t>(count));
        std::vector<asio::const_buffer> sequence;
        sequence.reserve(count);
        for (const std::shared_ptr<const SendBuffer>& frame : *frames) {
            sequence.emplace_back(frame->data(), frame->size());
        }
        asio::async_write(connection.socket,
                          sequence,
                          [this, &connection, frames](const asio::error_code& error, size_t bytesWritten) {
                              if (_closed || connection.state == ConnectionState::Closed) {
                                  return;
                              }
                              connection.writing = false;
                              if (error) {
                                  failPeer(*connection.peer, "write failed: " + describeNetworkError(error));
                                  return;
                              }
                              _bytesSent.fetch_add(static_cast<int64_t>(bytesWritten));
                              for (size_t index = 0; index < frames->size(); ++index) {
                                  connection.writeQueue.pop_front();
                              }
                              if (!connection.writeQueue.empty()) {
                                  writeNext(connection);
                              }
                          });
    }

    void onHeader(Connection& connection) {
        FrameHeader header{};
        // The client applies its own size limit to reply frames, so that it can name the setting.
        const DecodeResult result = decodeFrameHeader(
            connection.headerBytes.data(), connection.headerBytes.size(), std::numeric_limits<uint64_t>::max(), header);
        if (result.status != DecodeStatus::Ok) {
            protocolError(connection, result.errorMessage);
            return;
        }
        switch (header.messageType) {
            case MessageType::HelloAck:
            case MessageType::Error:
                if (header.payloadBytes > std::min(kMaxControlPayloadBytes, _base.maxFrameBytes)) {
                    protocolError(connection, "a control frame of " + std::to_string(header.payloadBytes) + " bytes");
                    return;
                }
                connection.controlPayload.assign(header.payloadBytes, /*value=*/0);
                if (header.payloadBytes == 0) {
                    onControlFrame(connection, header);
                    return;
                }
                readExactly(connection,
                            connection.controlPayload.data(),
                            connection.controlPayload.size(),
                            [this, &connection, header] { onControlFrame(connection, header); });
                return;
            case MessageType::Goodbye:
                failPeer(*connection.peer, "the peer sent GOODBYE and is shutting down");
                return;
            default:
                onReplyHeader(connection, header);
                return;
        }
    }

    void onControlFrame(Connection& connection, const FrameHeader& header) {
        const std::vector<uint8_t>& payload = connection.controlPayload;
        if (header.messageType == MessageType::HelloAck) {
            onHelloAck(connection, header);
        } else {
            ErrorMessage error{};
            const DecodeResult result = decodeError(header, payload.data(), payload.size(), error);
            if (result.status != DecodeStatus::Ok) {
                protocolError(connection, result.errorMessage);
                return;
            }
            const std::string text = "the peer reported " + errorCodeName(error.errorCode) + ": " + error.message;
            if (error.errorCode == static_cast<uint32_t>(ErrorCode::LookupFailed)) {
                onLookupFailed(connection, error.requestId, text);
            } else {
                failPeer(*connection.peer, text);
            }
        }
        if (connection.state != ConnectionState::Closed) {
            readHeader(connection);
        }
    }

    void onHelloAck(Connection& connection, const FrameHeader& header) {
        const Peer& peer = *connection.peer;
        HelloAckMessage ack{};
        const DecodeResult result =
            decodeHelloAck(header, connection.controlPayload.data(), connection.controlPayload.size(), ack);
        if (result.status != DecodeStatus::Ok) {
            protocolError(connection, result.errorMessage);
            return;
        }
        if (connection.state != ConnectionState::Handshaking) {
            protocolError(connection, "HELLO_ACK outside the handshake");
            return;
        }
        if (static_cast<int32_t>(ack.serverPartitionIndex) != peer.address.partitionIndex) {
            failPeer(*connection.peer,
                     "the server at this address serves partition " + std::to_string(ack.serverPartitionIndex) +
                         ", not partition " + std::to_string(peer.address.partitionIndex));
            return;
        }
        connection.serverMaxFrameBytes = ack.maxFrameBytes;
        connection.state = ConnectionState::Ready;
        onConnectionReady(connection);
    }

    // shutdown() before close() ends the connection even when a forked child holds a copy of the descriptor.
    static void closeConnection(Connection& connection) {
        connection.state = ConnectionState::Closed;
        connection.resolver.cancel();
        connection.writeQueue.clear();
        if (!connection.socket.is_open()) {
            return;
        }
        asio::error_code ignored;
        ::shutdown(connection.socket.native_handle(), SHUT_RDWR);
        connection.socket.close(ignored);
    }

    void closePeersOf(size_t threadIndex) {
        for (const std::unique_ptr<Peer>& peer : _peers) {
            if (peer == nullptr || peer->ioThreadIndex != threadIndex || peer->failed) {
                continue;
            }
            for (const std::unique_ptr<Connection>& connection : peer->connections) {
                if (connection->state == ConnectionState::Ready && !connection->writing) {
                    // Best effort and never blocking: a 32-byte frame fits any socket buffer that is not already full.
                    const std::vector<uint8_t> goodbye = encodeGoodbye(/*requestId=*/0);
                    asio::error_code ignored;
                    connection->socket.non_blocking(true, ignored);
                    connection->socket.write_some(asio::buffer(goodbye), ignored);
                }
            }
            failPeer(*peer, _shutdownMessage);
        }
    }

    // Immutable after construction.
    const FetchClientBaseConfig _base;
    const std::string _shutdownMessage;
    const pid_t _creatorProcessId;

    // The contexts outlive every socket and timer below; the threads are joined before any member is destroyed.
    const std::vector<std::unique_ptr<IoThread>> _ioThreads;

    // Finished fetches and the eventfd. Guarded by _completionMutex.
    FileDescriptor _completionFd;
    std::mutex _completionMutex;
    std::vector<Completion> _completions;

    // Tokens of fetches that were accepted and have not published a completion.
    mutable std::mutex _tokensMutex;
    std::set<uint64_t> _tokensInFlight;

    // Guards _accepting. handOff() registers and posts only while holding it with _accepting true; shutdown() clears
    // it before it fails the registered fetches.
    std::mutex _lifecycleMutex;
    bool _accepting = true;
    std::mutex _shutdownMutex; // serializes shutdown(); guards _shutdownComplete
    bool _shutdownComplete = false;
    bool _ioThreadsStarted = false; // set by startIoThreads()

    // Fetches handed off and not completed.
    mutable std::mutex _fetchesMutex;
    std::unordered_map<uint64_t, std::shared_ptr<Fetch>> _fetches;

    std::atomic<bool> _closed{false};
    std::vector<std::unique_ptr<Peer>> _peers; // the vector is immutable; each peer belongs to its IO thread
    asio::steady_timer _deadlineTimer;         // IO thread 0
    bool _deadlineTimerArmed = false;          // IO thread 0

    std::atomic<int64_t> _framesSent{0};
    std::atomic<int64_t> _subRequestsSent{0};
    std::atomic<int64_t> _idsSent{0};
    std::atomic<int64_t> _bytesSent{0};
    std::atomic<int64_t> _bytesReceived{0};
};

} // namespace gigl::networking
