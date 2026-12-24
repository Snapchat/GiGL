#include "networking/service_client.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <string_view>

#include "networking/async_result.h"
#include "networking/io_threads.h"
#include "networking/transport_util.h"

namespace gigl::networking {
namespace {

using SteadyClock = std::chrono::steady_clock;
using Tcp = asio::ip::tcp;

// The grain at which the deadlines of the open calls are checked.
constexpr std::chrono::milliseconds kDeadlineCheckInterval{10};
// HandshakeAck and Error payloads are short; a longer one is not believed.
constexpr uint64_t kMaxControlPayloadBytes = 1ULL << 20;

ServiceClientConfig validated(ServiceClientConfig config) {
    const auto reject = [&config](std::string_view what) {
        std::string message = config.name + " client: ";
        message += what;
        throw std::invalid_argument(message);
    };
    if (config.numPartitions < 1 || config.partitionIndex < 0 || config.partitionIndex >= config.numPartitions) {
        reject("partitionIndex must be in [0, numPartitions)");
    }
    if (!(config.requestTimeoutSeconds > 0)) {
        reject("requestTimeoutSeconds must be positive");
    }
    // Far below the point where the nanosecond duration of a deadline would overflow (about 292 years).
    config.requestTimeoutSeconds = std::min(config.requestTimeoutSeconds, 1.0e9);
    if (config.maxFrameBytes < 1) {
        reject("maxFrameBytes must be at least 1");
    }
    if (config.connectionsPerPeer < 1 || config.connectionsPerPeer > 8) {
        reject("connectionsPerPeer must be in [1, 8]");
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

std::string describeTimeout(double seconds) {
    return "no reply within the " + formatSeconds(seconds) + " s request timeout";
}

// The cause that fails a peer when reading a reply threw.
std::string describeReadFailure(const std::exception_ptr& failure) {
    try {
        std::rethrow_exception(failure);
    } catch (const ProtocolError& error) {
        return std::string("protocol error: ") + error.what();
    } catch (const std::exception& error) {
        return error.what();
    }
}

} // namespace

// NOLINTBEGIN(misc-non-private-member-variables-in-classes): the plain state of ServiceClient and of its links
struct ServiceClient::Impl {
    // A call from the start until its reply is read.
    struct OpenCall {
        AsyncResult<FrameHeader> header; // of the reply, or why there is none
        SteadyClock::time_point deadline;
        bool headerArrived = false;
    };

    struct Peer {
        PeerAddress address;
        std::string label;                  // "partition 2 (host:port)"
        std::optional<std::string> failure; // the text of every PeerError once the peer has failed for good
        std::vector<std::shared_ptr<ServiceClient::Link>> links;
        bool connecting = false; // the links have been told to connect
        size_t numCalls = 0;     // picks the link of the next call

        [[nodiscard]] std::string describe(std::string_view cause) const {
            std::string text = label + ": ";
            text += cause;
            return text;
        }
    };

    explicit Impl(ServiceClientConfig clientConfig);

    Peer& peerOf(int32_t partitionIndex);
    void openLinks(Peer& peer);
    void connectTo(const std::shared_ptr<Link>& link,
                   const std::shared_ptr<std::vector<Tcp::endpoint>>& endpoints,
                   size_t index);
    void sendRequest(Link& link, std::shared_ptr<const SendBuffer> frame);
    // Fails the peer for good, unless it has failed already.
    void failPeer(Peer& peer, std::string_view cause);
    void armDeadlineTimer();
    void checkDeadlines();
    void close();

    const ServiceClientConfig config;
    ConnectionCounters counters;
    std::atomic<int64_t> framesSent{0};

    std::mutex acceptMutex; // guards accepting: post() posts only while it holds it with accepting true
    bool accepting = true;
    std::mutex shutdownMutex; // serializes shutdown(); guards shutDown
    bool shutDown = false;

    // Everything below belongs to the IO thread. The sockets and timers go before the context they were built on.
    uint64_t nextRequestId = 1;
    IoThreads io{/*numThreads=*/1};
    asio::steady_timer deadlineTimer{io.context()};
    bool deadlineTimerArmed = false;
    std::vector<std::unique_ptr<Peer>> peers; // by partition; null for the own one
};

struct ServiceClient::Link : ConnectionHandler, std::enable_shared_from_this<Link> {
    Link(Impl& owner, Impl::Peer& target)
        : impl(owner), peer(target), resolver(owner.io.context()), socket(owner.io.context()) {}

    void onHeader(const FrameHeader& header) override;
    void onProtocolError(const std::string& what) override {
        impl.failPeer(peer, "protocol error: " + what);
    }
    void onWritten() override {}
    void onClosed(const std::string& reason) override {
        impl.failPeer(peer, reason + std::string(awaited()));
    }

    // What the link is waiting for, as the end of a failure text.
    std::string_view awaited() const;
    void onControlFrame(const FrameHeader& header, PayloadView payload);
    void onHandshakeAck(const FrameHeader& header, PayloadView payload);
    void onError(const FrameHeader& header, PayloadView payload);
    void onReply(const FrameHeader& header);

    Impl& impl;
    Impl::Peer& peer;
    Tcp::resolver resolver;
    Tcp::socket socket;                     // while connecting; `connection` takes it over
    std::shared_ptr<Connection> connection; // once connected
    bool ready = false;                     // the HandshakeAck has arrived
    std::vector<std::shared_ptr<const SendBuffer>> unsent;
    std::map<uint64_t, std::shared_ptr<Impl::OpenCall>> calls; // by request id
};
// NOLINTEND(misc-non-private-member-variables-in-classes)

ServiceClient::Impl::Impl(ServiceClientConfig clientConfig) : config(validated(std::move(clientConfig))) {
    peers.resize(static_cast<size_t>(config.numPartitions));
    for (const PeerAddress& address : config.peers) {
        auto peer = std::make_unique<Peer>();
        peer->address = address;
        peer->label = "partition " + std::to_string(address.partitionIndex) + " (" + address.host + ":" +
                      std::to_string(address.port) + ")";
        peers[static_cast<size_t>(address.partitionIndex)] = std::move(peer);
    }
}

ServiceClient::Impl::Peer& ServiceClient::Impl::peerOf(int32_t partitionIndex) {
    if (partitionIndex < 0 || partitionIndex >= config.numPartitions || partitionIndex == config.partitionIndex) {
        throw std::invalid_argument(config.name + " client: partition " + std::to_string(partitionIndex) +
                                    " is not a peer");
    }
    return *peers[static_cast<size_t>(partitionIndex)];
}

void ServiceClient::Impl::openLinks(Peer& peer) {
    if (peer.connecting) {
        return;
    }
    peer.connecting = true;
    for (int32_t i = 0; i < config.connectionsPerPeer; ++i) {
        auto link = std::make_shared<Link>(*this, peer);
        peer.links.push_back(link);
        link->resolver.async_resolve(
            peer.address.host,
            std::to_string(peer.address.port),
            [this, link](const asio::error_code& error, const Tcp::resolver::results_type& results) {
                if (link->peer.failure) {
                    return;
                }
                if (error) {
                    failPeer(link->peer, "could not resolve " + link->peer.address.host + ": " + error.message());
                    return;
                }
                auto endpoints = std::make_shared<std::vector<Tcp::endpoint>>();
                for (const auto& entry : results) {
                    endpoints->push_back(entry.endpoint());
                }
                connectTo(link, endpoints, /*index=*/0);
            });
    }
}

// Tries each resolved address once, in order.
void ServiceClient::Impl::connectTo(const std::shared_ptr<Link>& link,
                                    const std::shared_ptr<std::vector<Tcp::endpoint>>& endpoints,
                                    size_t index) {
    asio::error_code error;
    link->socket.close(error);
    const Tcp::endpoint& endpoint = (*endpoints)[index];
    const auto tryNext = [this, link, endpoints, index](std::string_view step, const asio::error_code& failure) {
        if (index + 1 < endpoints->size()) {
            connectTo(link, endpoints, index + 1);
            return;
        }
        std::string cause(step);
        cause += failure.message();
        failPeer(link->peer, cause);
    };
    link->socket.open(endpoint.protocol(), error);
    if (error) {
        tryNext("could not open a socket: ", error);
        return;
    }
    setCloseOnExecAndNoDelay(link->socket);
    link->socket.async_connect(endpoint, [this, link, tryNext](const asio::error_code& connectError) {
        if (link->peer.failure) {
            return;
        }
        if (connectError) {
            tryNext("connect failed: ", connectError);
            return;
        }
        ConnectionOptions options;
        options.maxFrameBytes = config.maxFrameBytes;
        options.counters = &counters;
        link->connection = std::make_shared<Connection>(std::move(link->socket), options, link);
        const Handshake handshake{config.schemaFingerprint,
                                  config.requestType,
                                  static_cast<uint32_t>(config.partitionIndex),
                                  static_cast<uint32_t>(::getpid())};
        link->connection->send(std::make_shared<const SendBuffer>(handshake.encode(/*requestId=*/0)));
        link->connection->readHeader();
    });
}

void ServiceClient::Impl::sendRequest(Link& link, std::shared_ptr<const SendBuffer> frame) {
    framesSent.fetch_add(1);
    link.connection->send(std::move(frame));
}

// NOLINTNEXTLINE(readability-convert-member-functions-to-static): an operation of the client, like the others
void ServiceClient::Impl::failPeer(Peer& peer, std::string_view cause) {
    if (peer.failure) {
        return;
    }
    peer.failure = peer.describe(cause);
    for (const std::shared_ptr<Link>& link : peer.links) {
        link->unsent.clear();
        link->resolver.cancel();
        asio::error_code ignored;
        link->socket.close(ignored);
        // A call whose header has arrived learns of the failure from its read, which the close below ends.
        for (const auto& [requestId, call] : std::exchange(link->calls, {})) {
            if (!call->headerArrived) {
                call->header.setError(std::make_exception_ptr(PeerError(*peer.failure)));
            }
        }
        if (link->connection) {
            link->connection->close(*peer.failure);
        }
    }
}

void ServiceClient::Impl::armDeadlineTimer() {
    if (deadlineTimerArmed) {
        return;
    }
    deadlineTimerArmed = true;
    deadlineTimer.expires_after(kDeadlineCheckInterval);
    deadlineTimer.async_wait([this](const asio::error_code& error) {
        deadlineTimerArmed = false;
        if (!error) {
            checkDeadlines();
        }
    });
}

void ServiceClient::Impl::checkDeadlines() {
    const SteadyClock::time_point now = SteadyClock::now();
    bool anyOpen = false;
    for (const std::unique_ptr<Peer>& peer : peers) {
        if (!peer || peer->failure) {
            continue;
        }
        std::optional<std::string_view> expiredWhile;
        for (const std::shared_ptr<Link>& link : peer->links) {
            for (const auto& [requestId, call] : link->calls) {
                anyOpen = true;
                if (call->deadline > now) {
                    continue;
                }
                expiredWhile = link->connection ? link->awaited() : " while connecting";
            }
        }
        if (expiredWhile) {
            failPeer(*peer, describeTimeout(config.requestTimeoutSeconds) + std::string(*expiredWhile));
        }
    }
    if (anyOpen) {
        armDeadlineTimer();
    }
}

void ServiceClient::Impl::close() {
    for (const std::unique_ptr<Peer>& peer : peers) {
        if (!peer || peer->failure) {
            continue;
        }
        for (const std::shared_ptr<Link>& link : peer->links) {
            if (link->ready) {
                // Best effort: an idle connection writes it at once, and the close drops it behind a pending write.
                link->connection->send(std::make_shared<const SendBuffer>(Goodbye::encode(/*requestId=*/0)));
            }
        }
    }
    for (const std::unique_ptr<Peer>& peer : peers) {
        if (peer) {
            failPeer(*peer, config.name + " client shut down");
        }
    }
    deadlineTimer.cancel();
}

std::string_view ServiceClient::Link::awaited() const {
    if (!ready) {
        return " while awaiting the HandshakeAck";
    }
    for (const auto& [requestId, call] : calls) {
        if (call->headerArrived) {
            return " while reading a reply";
        }
    }
    return calls.empty() ? "" : " while awaiting a reply";
}

void ServiceClient::Link::onHeader(const FrameHeader& header) {
    // A header that was already queued when the peer failed.
    if (peer.failure) {
        return;
    }
    switch (header.messageType) {
        case MessageType::HandshakeAck:
        case MessageType::Error:
            if (header.payloadBytes > kMaxControlPayloadBytes) {
                onProtocolError("a control frame of " + std::to_string(header.payloadBytes) + " bytes");
                return;
            }
            connection->readPayload(
                header.payloadBytes,
                [self = shared_from_this(), header](const asio::error_code& error, PayloadView payload) {
                    // A failed read has already failed the peer.
                    if (!error) {
                        self->onControlFrame(header, payload);
                    }
                });
            return;
        case MessageType::Goodbye:
            impl.failPeer(peer, "the peer sent GOODBYE and is shutting down");
            return;
        case MessageType::Handshake:
        default: // the message types of the services
            onReply(header);
            return;
    }
}

void ServiceClient::Link::onControlFrame(const FrameHeader& header, PayloadView payload) {
    try {
        if (header.messageType == MessageType::HandshakeAck) {
            onHandshakeAck(header, payload);
        } else {
            onError(header, payload);
        }
    } catch (const ProtocolError& error) {
        onProtocolError(error.what());
    }
    if (!peer.failure) {
        connection->readHeader();
    }
}

void ServiceClient::Link::onHandshakeAck(const FrameHeader& header, PayloadView payload) {
    const HandshakeAck ack = HandshakeAck::decode(header, payload);
    if (ready) {
        throw ProtocolError("a HandshakeAck outside the handshake");
    }
    if (static_cast<int32_t>(ack.serverPartitionIndex) != peer.address.partitionIndex) {
        impl.failPeer(peer,
                      "the server at this address serves partition " + std::to_string(ack.serverPartitionIndex) +
                          ", not partition " + std::to_string(peer.address.partitionIndex));
        return;
    }
    if (ack.maxFrameBytes < impl.config.maxFrameBytes) {
        impl.failPeer(peer,
                      "the peer's maxFrameBytes " + std::to_string(ack.maxFrameBytes) + " is below this client's " +
                          std::to_string(impl.config.maxFrameBytes) +
                          "; GIGL_NATIVE_FETCH_MAX_FRAME_BYTES must be the same on every node");
        return;
    }
    ready = true;
    for (std::shared_ptr<const SendBuffer>& frame : std::exchange(unsent, {})) {
        impl.sendRequest(*this, std::move(frame));
    }
}

void ServiceClient::Link::onError(const FrameHeader& header, PayloadView payload) {
    const ErrorMessage error = ErrorMessage::decode(header, payload);
    const std::string cause = "the peer reported " + errorCodeName(error.errorCode) + ": " + error.message;
    if (error.errorCode != static_cast<uint32_t>(ErrorCode::LookupFailed)) {
        impl.failPeer(peer, cause);
        return;
    }
    if (!ready) {
        throw ProtocolError("a lookup failed Error before the HandshakeAck");
    }
    const auto found = calls.find(header.requestId);
    if (found == calls.end()) {
        throw ProtocolError("an Error for request " + std::to_string(header.requestId) + " that is not pending");
    }
    found->second->header.setError(std::make_exception_ptr(PeerError(peer.describe(cause))));
    calls.erase(found);
}

void ServiceClient::Link::onReply(const FrameHeader& header) {
    const auto found = calls.find(header.requestId);
    if (!ready || found == calls.end()) {
        onProtocolError("a frame of message type " + std::to_string(static_cast<uint16_t>(header.messageType)) +
                        " for request " + std::to_string(header.requestId) + ", which is not pending");
        return;
    }
    found->second->headerArrived = true;
    found->second->header.setValue(header);
}

ServiceClient::ServiceClient(ServiceClientConfig config)
    : _creatorProcessId(::getpid()), _impl(std::make_unique<Impl>(std::move(config))) {}

ServiceClient::~ServiceClient() {
    if (::getpid() == _creatorProcessId) {
        try {
            shutdown();
        } catch (const std::exception& error) {
            // Only running out of memory gets here. The IO thread may still use the members, so going on to destroy
            // them is not safe.
            std::cerr << _impl->config.name << " client: shutdown failed: " << error.what() << std::endl;
            std::abort();
        }
    }
    destroyUnlessForked(_impl, _creatorProcessId);
}

void ServiceClient::post(std::function<void()> task) {
    requireCreatorProcess(_creatorProcessId, "ServiceClient::post");
    const std::lock_guard<std::mutex> lock(_impl->acceptMutex);
    if (!_impl->accepting) {
        throw std::runtime_error(_impl->config.name + " client shut down");
    }
    asio::post(_impl->io.context(), std::move(task));
}

void ServiceClient::shutdown() {
    requireCreatorProcess(_creatorProcessId, "ServiceClient::shutdown");
    // Joining the IO thread from itself would never return, so that is a fatal programming error.
    if (_impl->io.context().get_executor().running_in_this_thread()) {
        std::cerr << _impl->config.name << " client: shutdown was called on the IO thread" << std::endl;
        std::abort();
    }
    const std::lock_guard<std::mutex> shutdownLock(_impl->shutdownMutex);
    if (_impl->shutDown) {
        return;
    }
    {
        const std::lock_guard<std::mutex> lock(_impl->acceptMutex);
        _impl->accepting = false;
    }
    // Behind every task that post() accepted.
    asio::post(_impl->io.context(), [impl = _impl.get()] { impl->close(); });
    // The thread returns once every call has thrown and every coroutine has run to its end.
    _impl->io.releaseWork();
    _impl->io.join();
    _impl->shutDown = true;
}

ServiceClientCounters ServiceClient::takeCounters() {
    requireCreatorProcess(_creatorProcessId, "ServiceClient::takeCounters");
    return {_impl->framesSent.exchange(0),
            _impl->counters.bytesSent.exchange(0),
            _impl->counters.bytesReceived.exchange(0)};
}

asio::any_io_executor ServiceClient::executor() {
    return _impl->io.context().get_executor();
}

void ServiceClient::spawn(asio::awaitable<void> task) {
    asio::co_spawn(_impl->io.context(), std::move(task), [](const std::exception_ptr& failure) {
        if (failure) {
            std::rethrow_exception(failure);
        }
    });
}

uint64_t ServiceClient::takeRequestId() {
    return _impl->nextRequestId++;
}

asio::awaitable<ServiceClient::Reply> ServiceClient::awaitReply(int32_t partitionIndex,
                                                                uint64_t requestId,
                                                                std::vector<uint8_t> frame) {
    Impl::Peer& peer = _impl->peerOf(partitionIndex);
    const uint64_t payloadBytes = frame.size() - kFrameHeaderBytes;
    if (!peer.failure && payloadBytes > _impl->config.maxFrameBytes) {
        throw PeerError(peer.describe("a request frame of " + std::to_string(payloadBytes) +
                                      " payload bytes exceeds maxFrameBytes " +
                                      std::to_string(_impl->config.maxFrameBytes) +
                                      " (GIGL_NATIVE_FETCH_MAX_FRAME_BYTES); ask for fewer ids per fetch"));
    }
    if (!peer.failure) {
        _impl->openLinks(peer);
    }
    if (peer.failure) {
        throw PeerError(*peer.failure);
    }
    const std::shared_ptr<Link> link = peer.links[peer.numCalls++ % peer.links.size()];
    const auto openCall = std::make_shared<Impl::OpenCall>();
    openCall->deadline = SteadyClock::now() + std::chrono::duration_cast<SteadyClock::duration>(
                                                  std::chrono::duration<double>(_impl->config.requestTimeoutSeconds));
    link->calls.emplace(requestId, openCall);
    auto buffer = std::make_shared<const SendBuffer>(std::move(frame));
    if (link->ready) {
        _impl->sendRequest(*link, std::move(buffer));
    } else {
        link->unsent.push_back(std::move(buffer));
    }
    _impl->armDeadlineTimer();
    const FrameHeader header = co_await openCall->header.wait();
    co_return Reply{header, link, link->connection};
}

void ServiceClient::finishReply(const Reply& reply, const std::exception_ptr& failure) {
    Impl::Peer& peer = reply.link->peer;
    if (failure && !peer.failure) {
        _impl->failPeer(peer, describeReadFailure(failure));
    }
    if (!peer.failure) {
        try {
            reply.connection->readHeader();
        } catch (const std::logic_error&) {
            _impl->failPeer(peer, "protocol error: the reply was not read to its end");
        }
    }
    // Also for a reply that was read whole: the peer failed while this call was open.
    if (peer.failure) {
        throw PeerError(*peer.failure);
    }
    reply.link->calls.erase(reply.header.requestId);
}

} // namespace gigl::networking
