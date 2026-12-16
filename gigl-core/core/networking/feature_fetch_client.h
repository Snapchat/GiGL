// A TCP client that fetches feature rows of node and edge ids from the feature connections of other machines' servers.
//
// One client serves one sampling process and has its own IO thread and its own connections (never shared with
// NeighborFetchClient). submit() routes the ids of each item by owning partition, allocates the output tensors of the
// whole batch item, gathers the caller's own partition's rows into them on the calling thread, and hands one request
// frame per peer (more only when the frame limit forces a split) to the IO thread. The IO thread reads each reply
// through a bounce buffer straight into the output tensors at the rows' input positions, enforces deadlines and
// signals each finished fetch on an eventfd.
//
// Threading model (the owner of each piece of state is also stated where it is declared in the .cpp):
//   - Caller threads run submit(), takeCompletions(), shutdown(), numPendingFetches() and takeCounters(). They never
//     touch peer, socket or frame state.
//   - One IO thread runs one asio::io_context. It owns every socket, bounce buffer, timer, frame table and fetch table.
//   - The completion queue and the eventfd are guarded by one mutex shared by the IO thread and the callers.
// Transport threads never take the GIL and never call Python.

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "sampling/transport/feature_types.h"
#include "sampling/transport/neighbor_fetch_client.h"
#include "sampling/transport/partition_routing.h"
#include "sampling/transport/wire_format.h"

namespace gigl::transport {

struct LocalFeatureType {
    ServedFeatureType served;        // this partition's stores of the type, as the server holds them
    PartitionBookView partitionBook; // the type's feature partition book (node_feat_pb / edge_feat_pb)
};

struct FeatureFetchClientConfig {
    int32_t partitionIndex;
    int32_t numPartitions;
    std::vector<LocalFeatureType> featureTypes; // strictly sorted by key, the same keys and schemas as every server's
    std::vector<PeerAddress> peers;             // exactly one per partition other than partitionIndex
    double requestTimeoutSeconds;               // > 0; clamped to 1e9 like the neighbor client
    uint64_t maxFrameBytes = kDefaultMaxFrameBytes; // >= 1; the same as the servers'
    int32_t connectionsPerPeer = 1;                 // [1, 8]
    uint64_t receiveChunkBytes = 1ULL << 20;    // bounce buffer target size; >= 1; tests only (no env var, not bound
                                                // to Python; the settings rule has this one exception)
    std::shared_ptr<SubmitGate> testSubmitGate; // null in production; if set, submit waits on it before routing
};

struct FeatureFetchItem {
    int32_t featureTypeIndex;
    uint32_t storeMask;
    torch::Tensor ids; // 1-D int64 CPU
};

// One output per store bit in the item's mask: [ids.size(0), columns] with the store's dtype, contiguous.
struct FeatureRowsOutput {
    std::optional<torch::Tensor> nodeLabels;
    std::optional<torch::Tensor> raw;
    std::optional<torch::Tensor> packed;
};

struct FeatureFetchCompletion {
    uint64_t token;
    std::optional<std::string> errorMessage;   // names the partition, the feature type keys and the cause
    std::vector<FeatureRowsOutput> rowsByItem; // submit order; empty on error
    // On success exactly these eight keys, empty on error:
    //   feat_issue_ms (ms): entry of submit -> last request frame handed to the IO thread, minus feat_local_ms
    //   feat_local_ms (ms): sum over items of first own-partition gather call start -> last such call end
    //   feat_wait_ms (ms): end of submit -> IO thread read the last row byte of the last remote frame; 0 with no remote
    //     frames
    //   feat_copy_ms (ms): sum of bounce-to-output copy loops on the IO thread
    //   feat_remote_rows, feat_local_rows (rows): counted at routing, before any split
    //   feat_reply_mb (MiB = bytes / 2^20): sum of payloadBytes of every received FeatureResponse frame of the fetch
    //   feat_requests (count): sub-requests counted per (peer, item), before any split; the Python sampler submits one
    //     item per feature type per batch, so this is also per (peer, feature type)
    std::map<std::string, double> stats;
};

class FeatureFetchClient {
public:
    // std::invalid_argument: unsorted keys; a missing, duplicate or own-partition peer; requestTimeoutSeconds <= 0;
    // connectionsPerPeer outside [1, 8]; maxFrameBytes or receiveChunkBytes 0; partitionIndex out of range.
    // c10::Error for a store validateFeatureTypes rejects. Starts one IO thread; connects lazily.
    explicit FeatureFetchClient(FeatureFetchClientConfig config);

    // shutdown() in the creating process; in any other process (a forked child), leaks the object and its thread.
    ~FeatureFetchClient();

    FeatureFetchClient(const FeatureFetchClient&) = delete;
    FeatureFetchClient& operator=(const FeatureFetchClient&) = delete;

    // Copies every id. For each item: routes ids by the type's book, allocates the outputs, gathers the own
    // partition's rows into them at their input positions (gatherFeatureColumns with destinationRows), and queues one
    // sub-request per remote partition. Then hands one FeatureRequest frame per peer (more only when the frame limit
    // forces a split) to the IO thread and returns. Never waits for the network.
    // std::invalid_argument: a non-int64, non-1-D or non-CPU ids tensor; an index out of range; an empty mask, an
    // unknown mask bit, or a bit whose store this type does not have.
    // std::runtime_error: after shutdown; from another process; a token already in flight.
    // An id outside its book, or one row wider than the frame limit allows, completes the fetch with an error.
    // Every fetch that submit accepts ends in exactly one completion.
    void submit(uint64_t token, const std::vector<FeatureFetchItem>& items);

    // An eventfd (EFD_CLOEXEC | EFD_NONBLOCK), readable while completions are waiting.
    int completionFileDescriptor() const;

    // Never blocks. Under the completion mutex: swaps out the queue and resets the eventfd. std::runtime_error from
    // another process.
    std::vector<FeatureFetchCompletion> takeCompletions();

    // Idempotent. Fails every pending fetch with "feature fetch client shut down" (queued as completions), sends
    // GOODBYE, closes sockets, joins the IO thread. std::runtime_error from another process.
    void shutdown();

    int64_t numPendingFetches() const;

    // Integer deltas since the previous call, plain counts and bytes (not MiB): tcp_feature_frames_sent (request frames
    // written), tcp_feature_sub_requests_sent (after any split), tcp_feature_ids_sent, tcp_feature_bytes_sent (request
    // frames, headers included, and the hello frame of each connection), tcp_feature_bytes_received (every byte read
    // from the feature sockets, HelloAck and response frames, headers included).
    std::map<std::string, int64_t> takeCounters();

private:
    class Impl;
    std::unique_ptr<Impl> _impl;
};

} // namespace gigl::transport
