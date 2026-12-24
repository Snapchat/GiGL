#include "distributed/neighbor_request_merger.h"

#include <algorithm>
#include <exception>
#include <iterator>
#include <utility>

namespace gigl::distributed {
namespace {

constexpr double kAdaptiveWindowMicrosecondsPerFetch = 3.125;
constexpr double kAdaptiveWindowMinimumMicroseconds = 50;
constexpr double kAdaptiveWindowMaximumMicroseconds = 200;

} // namespace

NeighborRequestMerger::NeighborRequestMerger(networking::ServiceClient& client, NeighborRequestMergerConfig config)
    : _client(client), _config(config), _queues(static_cast<size_t>(config.numPartitions)) {}

void NeighborRequestMerger::ask(int32_t partitionIndex, std::vector<NeighborSubRequest> subRequests, Result& result) {
    Queue& queue = _queues[static_cast<size_t>(partitionIndex)];
    uint64_t idBytes = 0;
    for (const NeighborSubRequest& subRequest : subRequests) {
        idBytes += subRequest.ids.size() * sizeof(int64_t);
    }
    const uint64_t payloadBytes = subRequests.size() * kNeighborSubRequestEntryBytes + idBytes;
    if (!queue.waiters.empty() && queue.payloadBytes + payloadBytes > _config.maxFrameBytes) {
        flush(partitionIndex);
    }

    const bool startsFrame = queue.waiters.empty();
    queue.waiters.push_back(Waiter{&result, subRequests.size(), std::chrono::steady_clock::now()});
    if (startsFrame) {
        queue.subRequests = std::move(subRequests);
    } else {
        queue.subRequests.insert(queue.subRequests.end(),
                                 std::make_move_iterator(subRequests.begin()),
                                 std::make_move_iterator(subRequests.end()));
    }
    queue.payloadBytes += payloadBytes;
    queue.idBytes += idBytes;

    const bool noWindow = _closed || _config.mergeWindowMicroseconds == 0;
    const bool loneFetch = !_config.mergeWindowMicroseconds.has_value() && _fetchesInFlight <= 1;
    const bool full = queue.idBytes >= _config.mergeFlushBytes || queue.payloadBytes > _config.maxFrameBytes;
    if (noWindow || loneFetch || full) {
        flush(partitionIndex);
    } else if (startsFrame) {
        armTimer(partitionIndex);
    }
}

void NeighborRequestMerger::armTimer(int32_t partitionIndex) {
    double windowMicroseconds = 0;
    if (_config.mergeWindowMicroseconds.has_value()) {
        windowMicroseconds = *_config.mergeWindowMicroseconds;
    } else {
        windowMicroseconds = std::clamp(kAdaptiveWindowMicrosecondsPerFetch * static_cast<double>(_fetchesInFlight),
                                        kAdaptiveWindowMinimumMicroseconds,
                                        kAdaptiveWindowMaximumMicroseconds);
    }
    Queue& queue = _queues[static_cast<size_t>(partitionIndex)];
    if (!queue.timer) {
        queue.timer.emplace(_client.executor());
    }
    queue.timer->expires_after(std::chrono::microseconds(static_cast<int64_t>(windowMicroseconds)));
    // An expiry that is already queued when its frame leaves is not cancelled. It then sends the next frame early,
    // which only costs a merge.
    queue.timer->async_wait([this, partitionIndex](const asio::error_code& error) {
        if (!error) {
            flush(partitionIndex);
        }
    });
}

void NeighborRequestMerger::flush(int32_t partitionIndex) {
    Queue& queue = _queues[static_cast<size_t>(partitionIndex)];
    if (queue.waiters.empty()) {
        return;
    }
    if (queue.timer) {
        queue.timer->cancel();
    }
    const auto now = std::chrono::steady_clock::now();
    int64_t delayMicroseconds = 0;
    for (const Waiter& waiter : queue.waiters) {
        const auto waited = std::chrono::duration_cast<std::chrono::microseconds>(now - waiter.queuedAt);
        delayMicroseconds += waited.count() * static_cast<int64_t>(waiter.subRequestCount);
    }
    _mergeDelayMicroseconds.fetch_add(delayMicroseconds, std::memory_order_relaxed);
    _subRequestsSent.fetch_add(static_cast<int64_t>(queue.subRequests.size()), std::memory_order_relaxed);
    _idsSent.fetch_add(static_cast<int64_t>(queue.idBytes / sizeof(int64_t)), std::memory_order_relaxed);
    queue.payloadBytes = 0;
    queue.idBytes = 0;
    NeighborRequest request{_config.withEdgeIds, std::exchange(queue.subRequests, {})};
    _client.spawn(sendFrame(partitionIndex, std::move(request), std::exchange(queue.waiters, {})));
}

asio::awaitable<void> NeighborRequestMerger::sendFrame(int32_t partitionIndex,
                                                       NeighborRequest request,
                                                       std::vector<Waiter> waiters) {
    std::exception_ptr failure;
    try {
        NeighborResponse response =
            co_await _client.call<NeighborRequest, NeighborResponse>(partitionIndex, std::move(request));
        // The response has one sub-response per sub-request, in order: NeighborRequest::check.
        auto next = std::make_move_iterator(response.subResponses.begin());
        for (const Waiter& waiter : waiters) {
            const auto end = next + static_cast<std::ptrdiff_t>(waiter.subRequestCount);
            waiter.result->setValue(std::vector<NeighborSubResponse>(next, end));
            next = end;
        }
    } catch (const std::exception&) {
        failure = std::current_exception();
    }
    if (failure) {
        for (const Waiter& waiter : waiters) {
            waiter.result->setError(failure);
        }
    }
}

void NeighborRequestMerger::flushAll() {
    for (int32_t partitionIndex = 0; partitionIndex < _config.numPartitions; ++partitionIndex) {
        flush(partitionIndex);
    }
}

void NeighborRequestMerger::close() {
    _closed = true;
    flushAll();
}

NeighborRequestMergerCounters NeighborRequestMerger::takeCounters() {
    return {_subRequestsSent.exchange(0), _idsSent.exchange(0), _mergeDelayMicroseconds.exchange(0)};
}

} // namespace gigl::distributed
