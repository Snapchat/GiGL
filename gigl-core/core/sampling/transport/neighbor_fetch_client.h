// A TCP client that fetches the neighbors of node ids from the neighbor fetch servers of other machines.
//
// One client serves one sampling process. submit() routes the ids of each edge type by owning partition, reads the
// rows of the caller's own partition on the calling thread, and hands the remote ids to one IO thread. The IO thread
// merges the sub-requests of every fetch in flight into one frame per peer, enforces deadlines, matches replies to
// fetches, stitches the rows back into input order and signals each finished fetch on an eventfd.
//
// Threading model (the owner of each piece of state is also stated where it is declared in the .cpp):
//   - Caller threads run submit(), takeCompletions(), shutdown(), flushNow(), numPendingFetches() and takeCounters().
//     They never touch peer, socket or merger state; they post work to the IO thread and wait only for promises that
//     the IO thread fulfils without blocking.
//   - One IO thread runs one asio::io_context. It owns every socket, merger, timer, request table and fetch table.
//   - The completion queue and the eventfd are guarded by one mutex shared by the IO thread and the callers.
// Transport threads never take the GIL and never call Python.

#pragma once

#include <torch/torch.h>

#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "sampling/transport/partition_routing.h"
#include "sampling/transport/wire_format.h"

namespace gigl::transport {

struct PeerAddress {
    std::string host;
    uint16_t port;
    int32_t partitionIndex;
};

// Tests only: lets a test hold submit() inside C++ (no lock held) until another thread opens the gate. It is used to
// prove that the Python binding releases the GIL.
class SubmitGate {
public:
    // Idempotent.
    void open();
    // True while a submit is blocked on this gate.
    bool isWaiting() const;
    // Called by submit. Returns at once when the gate is already open.
    void waitUntilOpen();

private:
    mutable std::mutex _mutex;
    std::condition_variable _opened;
    bool _isOpen = false;
    int32_t _waiterCount = 0;
};

struct LocalEdgeType {
    std::string key;
    torch::Tensor indptr;
    torch::Tensor indices;
    std::optional<torch::Tensor> edgeIds;
    int64_t compressedIdOffset;
    int32_t
        sourceNodeTypeIndex; // index into partitionBookByNodeTypeIndex: the node type whose rows the edge type stores
};

struct NeighborFetchClientConfig {
    int32_t partitionIndex;
    int32_t numPartitions;
    std::string edgeDirection;
    std::vector<LocalEdgeType> edgeTypes; // strictly sorted by key, same as every server's
    std::vector<PartitionBookView> partitionBookByNodeTypeIndex;
    std::vector<PeerAddress> peers; // exactly one per partition other than partitionIndex
    bool withEdge;
    double requestTimeoutSeconds; // > 0
    // nullopt (adaptive): window = clamp(3.125 us x in-flight fetches, 50, 200), and a submit that finds no other
    //   fetch in flight flushes the mergers it touched at once.
    // 0: every submit sends its own frames at once (one frame per remote partition it touches), never coalesced
    //   with another submit's.
    // > 0: a fixed window; flushes only on the window, on mergeFlushBytes, or on flushNow().
    std::optional<int32_t> mergeWindowMicroseconds;
    std::optional<uint32_t> seed; // if set: setRandomSeed(*seed) at construction (this module's local draws)
    uint64_t maxFrameBytes = kDefaultMaxFrameBytes; // must be at least 1; the same as the servers'
    uint64_t mergeFlushBytes = 256ULL << 10;
    std::shared_ptr<SubmitGate> testSubmitGate; // null in production; if set, submit waits on it before local reads
};

struct FetchCompletion {
    uint64_t token;
    std::optional<std::string> errorMessage; // names the partition, the edge type keys and the cause
    std::vector<std::pair<int32_t, FetchRows>> rowsByEdgeTypeIndex; // submit order; empty on error
    std::map<std::string, double> stats; // nbr_rounds (1), nbr_rpc_count (remote partitions), nbr_issue_ms,
                                         // nbr_local_ms, nbr_stitch_ms, nbr_reply_mb
};

class NeighborFetchClient {
public:
    // std::invalid_argument for: unsorted keys; a missing or duplicate peer; a peer for its own partition;
    // sourceNodeTypeIndex out of range; requestTimeoutSeconds <= 0 (and a negative merge window, or a
    // partitionIndex outside [0, numPartitions)). c10::Error for a CSR makeRegisteredCsr rejects.
    // Starts one IO thread. Connects lazily, on the first sub-request for a peer.
    explicit NeighborFetchClient(NeighborFetchClientConfig config);

    // shutdown() in the creating process; in any other process (a forked child), leaks the object and its thread.
    ~NeighborFetchClient();

    NeighborFetchClient(const NeighborFetchClient&) = delete;
    NeighborFetchClient& operator=(const NeighborFetchClient&) = delete;

    // Copies every id. Routes per edge type with that edge type's book. Queues one sub-request per (remote partition,
    // edge type) on that peer's merger; reads local rows on the calling thread with
    // lookupNeighbors(localCsr, ids, requestedNeighborsPerId); returns without waiting for the network.
    // Flushing follows mergeWindowMicroseconds.
    // std::invalid_argument: a non-int64, non-1-D or non-CPU tensor; an index out of range; a duplicate index.
    // std::runtime_error: after shutdown; from another process; a token already in flight.
    // An id outside its book completes the fetch with an error instead of throwing.
    // Every fetch that submit accepts ends in exactly one completion.
    void submit(uint64_t token,
                const std::vector<std::pair<int32_t, torch::Tensor>>& idsByEdgeTypeIndex,
                int64_t requestedNeighborsPerId);

    // An eventfd (EFD_CLOEXEC | EFD_NONBLOCK), readable while completions are waiting.
    int completionFileDescriptor() const;

    // Never blocks. Under the completion mutex: swaps out the queue and resets the eventfd. Producers push and write
    // the eventfd under the same mutex, so no wake-up is lost. std::runtime_error from another process.
    std::vector<FetchCompletion> takeCompletions();

    // Idempotent. Fails every pending fetch with "neighbor fetch client shut down" (queued as completions), sends
    // GOODBYE, closes sockets, joins the IO thread. std::runtime_error from another process.
    void shutdown();

    int64_t numPendingFetches() const;

    // Flushes every peer's queued sub-requests now (posted to the IO thread; returns after they are encoded and
    // queued for writing, or, for a peer that is still connecting, after they are marked to go out as soon as it is
    // connected). Used by tests that need an exact frame count.
    void flushNow();

    // Deltas: tcp_frames_sent (NEIGHBOR_REQUEST frames), tcp_sub_requests_sent, tcp_ids_sent, tcp_bytes_sent,
    // tcp_bytes_received, tcp_merge_delay_us (sum over sub-requests of the time between queueing and sending).
    std::map<std::string, int64_t> takeCounters();

private:
    class Impl;
    std::unique_ptr<Impl> _impl;
};

} // namespace gigl::transport
