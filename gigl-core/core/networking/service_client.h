// The client end of one service of the native transport: connections to the servers of the other partitions, the
// handshake, typed request/reply calls and their deadlines.
//
// A client runs one IO thread. Any thread may construct it, post() to it and shut it down. spawn() and call() belong to
// the IO thread, so a caller reaches them through post().
//
// One failure rule: a protocol error, a lost connection, a refused handshake or a passed deadline fails a peer for
// good. Its connections close, every call that is open on it throws, and every later call to it throws with the first
// cause. So no late reply can arrive, and nothing has to recognise or drain one. A LookupFailed Error frame is a valid
// answer and fails its own call only.

#pragma once

#include <sys/types.h>

#include <asio.hpp>

#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "networking/connection.h"
#include "networking/wire_format.h"

namespace gigl::networking {

struct PeerAddress {
    std::string host;
    uint16_t port;
    int32_t partitionIndex;
};

struct ServiceClientConfig {
    std::string name;                 // starts the error texts: "neighbor fetch", "feature fetch"
    MessageType requestType;          // of every call; sent in the handshake
    uint64_t schemaFingerprint = 0;   // the server refuses the connection unless it equals its own
    int32_t partitionIndex = 0;       // of this client
    int32_t numPartitions = 1;        //
    std::vector<PeerAddress> peers;   // exactly one per partition other than partitionIndex
    double requestTimeoutSeconds = 0; // > 0, and capped at 1e9; from the start of a call, connecting included
    uint64_t maxFrameBytes = kDefaultMaxFrameBytes; // payload limit of a request and of a reply
    int32_t connectionsPerPeer = 1;                 // [1, 8]; calls to a peer rotate over them
};

// Why a call got no response. The text names the peer.
class PeerError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Since the last takeCounters().
struct ServiceClientCounters {
    int64_t framesSent; // request frames
    int64_t bytesSent;
    int64_t bytesReceived;
};

class ServiceClient {
public:
    // std::invalid_argument for a config that breaks the rules above.
    explicit ServiceClient(ServiceClientConfig config);
    // Shuts down. In a forked child, which has none of the threads, it leaks the client instead.
    ~ServiceClient();
    ServiceClient(const ServiceClient&) = delete;
    ServiceClient& operator=(const ServiceClient&) = delete;

    // Runs `task` on the IO thread. Any thread. std::runtime_error after shutdown or in a forked child.
    void post(std::function<void()> task);

    // Fails every peer, so that every open call throws, waits until everything posted and spawned has run to its end,
    // and joins the IO thread. Any thread but the IO thread; later calls do nothing. std::runtime_error in a forked
    // child. A DNS lookup in progress cannot be cancelled, so shutdown waits until the resolver returns.
    void shutdown();

    // Any thread. std::runtime_error in a forked child.
    ServiceClientCounters takeCounters();

    // Of the IO thread. Any thread. For timers, which must be destroyed before the client.
    asio::any_io_executor executor();

    // ---- IO thread only ----

    // Runs a coroutine. An exception that escapes it stops the process, as on any IO thread.
    void spawn(asio::awaitable<void> task);

    // Sends `request` to the server of `partitionIndex` and reads the whole reply: Response::decode, then
    // request.check(response). Throws PeerError, and std::invalid_argument for a partition that is not a peer.
    template<typename Request, typename Response>
    asio::awaitable<Response> call(int32_t partitionIndex, Request request);

    // As above, but the reply is read in stages into `destination`, by
    //   static asio::awaitable<Response> Response::read(FrameHeader, std::shared_ptr<Connection>, Destination);
    // which must consume the whole payload.
    template<typename Request, typename Response, typename Destination>
    asio::awaitable<Response> call(int32_t partitionIndex, Request request, Destination destination);

private:
    struct Impl;
    struct Link; // one connection to one peer

    // A reply whose header has arrived and whose payload is unread.
    struct Reply {
        FrameHeader header;
        std::shared_ptr<Link> link;
        std::shared_ptr<Connection> connection;
    };

    uint64_t takeRequestId();
    // Opens the call: sends `frame` and waits for the header of its reply. Throws as call() does.
    asio::awaitable<Reply> awaitReply(int32_t partitionIndex, uint64_t requestId, std::vector<uint8_t> frame);
    // Ends the call once its payload is read, or once reading it threw `failure`. A failure fails the peer. Throws
    // PeerError if the peer has failed.
    void finishReply(const Reply& reply, const std::exception_ptr& failure);

    pid_t _creatorProcessId;
    std::unique_ptr<Impl> _impl;
};

template<typename Request, typename Response>
asio::awaitable<Response> ServiceClient::call(int32_t partitionIndex, Request request) {
    const uint64_t requestId = takeRequestId();
    std::vector<uint8_t> frame = request.encode(requestId);
    const Reply reply = co_await awaitReply(partitionIndex, requestId, std::move(frame));
    std::optional<Response> response;
    std::exception_ptr failure;
    try {
        const PayloadView payload = co_await receive(reply.connection, reply.header.payloadBytes);
        response.emplace(Response::decode(reply.header, payload));
        request.check(*response);
    } catch (...) {
        failure = std::current_exception();
    }
    finishReply(reply, failure);
    co_return std::move(*response);
}

template<typename Request, typename Response, typename Destination>
asio::awaitable<Response> ServiceClient::call(int32_t partitionIndex, Request request, Destination destination) {
    const uint64_t requestId = takeRequestId();
    std::vector<uint8_t> frame = request.encode(requestId);
    const Reply reply = co_await awaitReply(partitionIndex, requestId, std::move(frame));
    std::optional<Response> response;
    std::exception_ptr failure;
    try {
        response.emplace(co_await Response::read(reply.header, reply.connection, std::move(destination)));
    } catch (...) {
        failure = std::current_exception();
    }
    finishReply(reply, failure);
    co_return std::move(*response);
}

} // namespace gigl::networking
