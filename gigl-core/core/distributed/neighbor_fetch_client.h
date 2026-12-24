// A client that fetches the neighbors of node ids from the fetch servers of other machines.
//
// One client serves one sampling process. submit() routes the ids of each edge type by owning partition and reads the
// rows of the caller's own partition on the calling thread. The IO thread of its ServiceClient asks every other owner,
// merging the requests of the fetches in flight (NeighborRequestMerger), stitches the rows back into input order and
// signals each finished fetch on an eventfd.
//
// A fetch that needs a failed peer completes once, with an error, at the latest when its other requests have ended. A
// peer that fails (service_client.h) stays failed, so every later fetch that needs it fails too; fetches that need only
// other partitions still work.
//
// Any thread may call the public methods. The transport threads never take the GIL and never call Python.

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "distributed/neighbor_rows.h"
#include "distributed/partition_routing.h"
#include "distributed/submit_gate.h"
#include "networking/service_client.h"
#include "networking/wire_format.h"

namespace gigl::distributed {

struct LocalEdgeType {
    std::string key;
    torch::Tensor indptr;
    torch::Tensor indices;
    std::optional<torch::Tensor> edgeIds;
    int64_t compressedIdOffset;
    // Index into partitionBookByNodeTypeIndex: the node type whose rows the edge type stores.
    int32_t sourceNodeTypeIndex;
};

struct NeighborFetchClientConfig {
    int32_t partitionIndex;
    int32_t numPartitions;
    std::string edgeDirection;
    std::vector<LocalEdgeType> edgeTypes; // strictly sorted by key, same as every server's
    std::vector<PartitionBookView> partitionBookByNodeTypeIndex;
    std::vector<networking::PeerAddress> peers; // exactly one per partition other than partitionIndex
    bool withEdge;
    double requestTimeoutSeconds; // > 0
    // std::nullopt is adaptive: see NeighborRequestMergerConfig.
    std::optional<int32_t> mergeWindowMicroseconds;
    std::optional<uint32_t> seed; // if set: setRandomSeed(*seed) at construction (this module's local draws)
    uint64_t maxFrameBytes = networking::kDefaultMaxFrameBytes; // at least 1; the same as the servers'
    uint64_t mergeFlushBytes = 256ULL << 10;
    std::shared_ptr<SubmitGate> testSubmitGate; // null in production; if set, submit waits on it before local reads
};

struct FetchCompletion {
    uint64_t token;
    std::optional<std::string> errorMessage; // names the edge type keys, the partition and the cause
    std::vector<std::pair<int32_t, FetchRows>> rowsByEdgeTypeIndex; // submit order; empty on error
    std::map<std::string, double> stats; // nbr_rounds (1), nbr_rpc_count (remote partitions), nbr_issue_ms,
                                         // nbr_local_ms, nbr_stitch_ms, nbr_reply_mb
};

class NeighborFetchClient {
public:
    // std::invalid_argument for: unsorted keys; a missing or duplicate peer; a peer for its own partition;
    // sourceNodeTypeIndex out of range; requestTimeoutSeconds <= 0; a negative merge window; a partitionIndex outside
    // [0, numPartitions); maxFrameBytes 0. c10::Error for a CSR makeRegisteredCsr rejects.
    // Starts one IO thread. Connects lazily, on the first request for a peer.
    explicit NeighborFetchClient(NeighborFetchClientConfig config);

    // shutdown() in the creating process; in any other process (a forked child), leaks the object and its thread.
    ~NeighborFetchClient();

    NeighborFetchClient(const NeighborFetchClient&) = delete;
    NeighborFetchClient& operator=(const NeighborFetchClient&) = delete;

    // Copies every id, routes each edge type's ids with that edge type's book, reads the local rows on the calling
    // thread and returns without waiting for the network.
    // std::invalid_argument: a non-int64, non-1-D or non-CPU tensor; an index out of range; a duplicate index.
    // std::runtime_error: after shutdown; from another process; a token already in flight.
    // An id outside its book completes the fetch with an error instead of throwing.
    // Every fetch that submit accepts ends in exactly one completion.
    void submit(uint64_t token,
                const std::vector<std::pair<int32_t, torch::Tensor>>& idsByEdgeTypeIndex,
                int64_t requestedNeighborsPerId);

    // An eventfd (EFD_CLOEXEC | EFD_NONBLOCK), readable while completions are waiting.
    int completionFileDescriptor() const;

    // Never blocks. std::runtime_error from another process.
    std::vector<FetchCompletion> takeCompletions();

    // Idempotent. Fails every fetch that waits for a peer with "neighbor fetch client shut down" (queued as
    // completions), says goodbye to the peers and joins the IO thread. std::runtime_error from another process.
    void shutdown();

    // std::runtime_error from another process.
    int64_t numPendingFetches() const;

    // Sends every queued request now, and returns once that is done. Used by tests that need an exact frame count.
    void flushNow();

    // Deltas: tcp_frames_sent (request frames), tcp_sub_requests_sent, tcp_ids_sent, tcp_bytes_sent,
    // tcp_bytes_received, tcp_merge_delay_us (sum over sub-requests of the time between queueing and sending).
    // std::runtime_error from another process.
    std::map<std::string, int64_t> takeCounters();

private:
    class Impl;
    pid_t _creatorProcessId;
    std::unique_ptr<Impl> _impl;
};

} // namespace gigl::distributed
