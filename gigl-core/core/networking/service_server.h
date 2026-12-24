// A TCP server that hosts services. A client's handshake names the request type that its connection will carry, and
// that picks the service. Each request is answered by the service's reply frame, or by an Error frame.
//
// Threading model:
//   - ioThreads threads run one asio::io_context. They accept connections, read and write frames and call
//     Service::prepare. No reply is built on an IO thread.
//   - Each service has its own pool of HostedService::threads threads, which run PreparedReply::build, so a slow
//     service does not delay another one. The finished frame is posted back to the connection's strand.
//   - Each connection owns a strand, and all of its state is touched only from that strand.
//
// Backpressure: a connection with kMaxFramesInService requests in service, or kMaxQueuedReplyBytes of replies that are
// not written yet, is not read until it is below both again.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <sys/types.h>

#include "networking/send_buffer.h"
#include "networking/wire_format.h"

namespace gigl::networking {

inline constexpr int32_t kMaxFramesInService = 64;                  // per connection
inline constexpr uint64_t kMaxQueuedReplyBytes = 256ULL << 20;      // per connection
inline constexpr uint64_t kMaxFirstFramePayloadBytes = 4096;        // a longer first frame is refused before it is read
inline constexpr std::chrono::milliseconds kGracefulStopWait{1500}; // for stop() to write the queued frames

struct PreparedReply {
    uint64_t budgetBytes = 0;          // held from before `build` runs until the reply is written or dropped
    std::function<SendBuffer()> build; // on the service's pool; an exception becomes a LookupFailed error
};

class Service {
public:
    virtual ~Service() = default;
    // Prefixes the service's budget counters.
    virtual std::string_view name() const = 0;
    virtual MessageType requestType() const = 0;
    // A connection is refused unless its handshake carries the same value.
    virtual uint64_t schemaFingerprint() const = 0;
    // On an IO thread, for several connections at once. Decodes and checks, does no lookup. A ProtocolError closes the
    // connection with an Error frame. The payload view is valid only during the call.
    virtual PreparedReply prepare(const FrameHeader& header, PayloadView payload) = 0;
    // Any thread.
    virtual std::map<std::string, int64_t> takeCounters() = 0;
};

struct HostedService {
    std::unique_ptr<Service> service;
    int32_t threads;                               // its own pool
    std::optional<uint64_t> maxReplyBytesInFlight; // no budget when empty
};

struct ServiceServerConfig {
    std::string name; // names the server in errors and logs
    std::string bindHost = "0.0.0.0";
    uint16_t port = 0; // 0 = any free port
    int32_t partitionIndex = 0;
    int32_t ioThreads = 4;
    // The payload size limit of a request and of a reply.
    uint64_t maxFrameBytes = kDefaultMaxFrameBytes;
    // A connection whose write makes no progress for this long is closed, which also returns the budget that its queued
    // replies hold. A peer that reads slowly but keeps reading is not affected.
    std::chrono::steady_clock::duration writeStallTimeout = std::chrono::seconds(60);
};

class ServiceServer {
public:
    // Binds, listens and starts. Throws std::invalid_argument for: partitionIndex < 0; ioThreads or a service's threads
    // < 1; maxFrameBytes or a service's maxReplyBytesInFlight == 0; a writeStallTimeout that is not positive; a null
    // service; two services with one request type. Throws std::runtime_error if binding fails. Sockets are
    // close-on-exec.
    ServiceServer(ServiceServerConfig config, std::vector<HostedService> services);

    // stop() in the creating process; in any other process (a forked child), leaks the threads without joining.
    ~ServiceServer();

    ServiceServer(const ServiceServer&) = delete;
    ServiceServer& operator=(const ServiceServer&) = delete;

    [[nodiscard]] uint16_t port() const;

    // Idempotent, any thread but the server's own. Stops accepting, sends Goodbye on every connection and closes it
    // once its queued frames are written, or after kGracefulStopWait, then joins every thread: nothing of the server
    // runs after it returns. Builds that are running finish first. Does nothing in a forked child.
    void stop();

    // Deltas since the last call: bytes_sent, bytes_received, protocol_errors, accept_errors, write_stall_closes
    // (connections closed because the peer stopped reading) and, per service with a budget, <name>_budget_waits
    // (replies that had to wait for the budget). Current values: open_connections and <name>_budget_bytes_in_use.
    // Then each service's own counters. std::runtime_error in a forked child.
    std::map<std::string, int64_t> takeCounters();

private:
    class Impl;
    std::unique_ptr<Impl> _impl;
    pid_t _creatorProcessId;
};

} // namespace gigl::networking
