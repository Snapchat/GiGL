// Merges the neighbor sub-requests of many fetches to one peer into one NeighborRequest frame.
//
// The unit is the sub-requests of one fetch for one peer. A unit is never split over frames, so a unit that alone
// exceeds the frame limit goes out on its own and ServiceClient::call refuses it.
//
// Only the request bytes of a merged frame are bounded. Replies that would each fit can exceed maxFrameBytes together,
// which fails every fetch of the frame. The default limit of 2 GiB leaves ample room.

#pragma once

#include <asio.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <vector>

#include "distributed/neighbor_messages.h"
#include "networking/async_result.h"
#include "networking/service_client.h"

namespace gigl::distributed {

struct NeighborRequestMergerConfig {
    int32_t numPartitions;
    bool withEdgeIds; // of every frame
    // How long a unit may wait for others to the same peer. std::nullopt (adaptive): 3.125 us x fetches in flight,
    // within [50, 200], and a unit of the only fetch in flight goes out at once. 0: every unit goes out at once, in
    // its own frame. > 0: that many microseconds.
    std::optional<int32_t> mergeWindowMicroseconds;
    uint64_t mergeFlushBytes; // queued id bytes at which a peer's frame goes out without waiting
    uint64_t maxFrameBytes;   // payload limit of a frame, as the ServiceClient has it
};

// Since the last takeCounters().
struct NeighborRequestMergerCounters {
    int64_t subRequestsSent;
    int64_t idsSent;
    int64_t mergeDelayMicroseconds; // summed over sub-requests: the time between queueing and sending
};

// Belongs to the IO thread of `client`, apart from takeCounters(). It must outlive that thread's work and be destroyed
// before the client, whose io_context its timers use.
class NeighborRequestMerger {
public:
    NeighborRequestMerger(networking::ServiceClient& client, NeighborRequestMergerConfig config);
    NeighborRequestMerger(const NeighborRequestMerger&) = delete;
    NeighborRequestMerger& operator=(const NeighborRequestMerger&) = delete;

    // Receives the sub-responses of one unit, in the order of its sub-requests, or the error that the frame's
    // ServiceClient::call threw.
    using Result = networking::AsyncResult<std::vector<NeighborSubResponse>>;

    // Queues one unit. `result` must live until it is set, which always happens.
    void ask(int32_t partitionIndex, std::vector<NeighborSubRequest> subRequests, Result& result);

    // Call them around the units of each fetch: the adaptive window depends on the fetches in flight.
    void fetchStarted() {
        ++_fetchesInFlight;
    }
    void fetchFinished() {
        --_fetchesInFlight;
    }

    // Sends every queued unit.
    void flushAll();
    // flushAll(), and no unit is held from here on. For shutdown: no window timer is left to outlive it.
    void close();

    // Any thread.
    NeighborRequestMergerCounters takeCounters();

private:
    // One unit that waits for its sub-responses.
    struct Waiter {
        Result* result;
        size_t subRequestCount;
        std::chrono::steady_clock::time_point queuedAt;
    };

    // The next frame of one peer.
    struct Queue {
        std::vector<NeighborSubRequest> subRequests;
        std::vector<Waiter> waiters;
        uint64_t payloadBytes = 0;
        uint64_t idBytes = 0;
        std::optional<asio::steady_timer> timer; // empty until first armed
    };

    void armTimer(int32_t partitionIndex);
    void flush(int32_t partitionIndex);
    asio::awaitable<void> sendFrame(int32_t partitionIndex, NeighborRequest request, std::vector<Waiter> waiters);

    networking::ServiceClient& _client;
    const NeighborRequestMergerConfig _config;
    std::vector<Queue> _queues; // by partition
    int64_t _fetchesInFlight = 0;
    bool _closed = false;
    std::atomic<int64_t> _subRequestsSent{0};
    std::atomic<int64_t> _idsSent{0};
    std::atomic<int64_t> _mergeDelayMicroseconds{0};
};

} // namespace gigl::distributed
