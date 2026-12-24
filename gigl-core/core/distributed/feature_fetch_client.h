// A TCP client that fetches feature rows of node and edge ids from the fetch servers of other machines.
//
// One client serves one sampling process and has its own IO thread and its own connections. submit() routes the ids of
// each item by owning partition, allocates the output tensors of the whole batch item, gathers the caller's own
// partition's rows into them on the calling thread, and cuts the rest into request frames that fit the frame limit.
// The IO thread reads the rows of each reply from the socket straight to their place in the output tensors and signals
// each finished fetch on an eventfd.
//
// A fetch fails on its first failure, and a peer that failed stays failed (networking/service_client.h).
//
// submit(), takeCompletions(), shutdown(), numPendingFetches() and takeCounters() may run on any thread. The IO thread
// never takes the GIL and never calls Python.

#pragma once

#include <torch/torch.h>

#include <sys/types.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "distributed/partition_routing.h"
#include "distributed/served_feature_types.h"
#include "distributed/submit_gate.h"
#include "networking/service_client.h"
#include "networking/wire_format.h"

namespace gigl::distributed {

struct LocalFeatureType {
    ServedFeatureType served;        // this partition's stores of the type, as the server holds them
    PartitionBookView partitionBook; // the type's feature partition book (node_feat_pb / edge_feat_pb)
};

struct FeatureFetchClientConfig {
    int32_t partitionIndex;
    int32_t numPartitions;
    std::vector<LocalFeatureType> featureTypes; // strictly sorted by key, the same keys and schemas as every server's
    std::vector<networking::PeerAddress> peers; // exactly one per partition other than partitionIndex
    double requestTimeoutSeconds;               // > 0, and capped at 1e9
    uint64_t maxFrameBytes = networking::kDefaultMaxFrameBytes; // >= 1; the same as the servers'
    int32_t connectionsPerPeer = 1;                             // [1, 8]
    uint64_t receiveChunkBytes = 1ULL << 20;    // the most row bytes per socket read; >= 1; only tests change it
    std::shared_ptr<SubmitGate> testSubmitGate; // null in production; if set, submit waits on it before routing
};

struct FeatureFetchItem {
    int32_t featureTypeIndex;
    FeatureStoreMask storeMask;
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
    std::optional<std::string> errorMessage;   // names the feature type keys, the partition and the cause
    std::vector<FeatureRowsOutput> rowsByItem; // submit order; empty on error
    // On success exactly these eight keys, empty on error:
    //   feat_issue_ms (ms): entry of submit -> request frames handed to the IO thread, minus feat_local_ms
    //   feat_local_ms (ms): time in the own-partition gathers
    //   feat_wait_ms (ms): end of submit -> IO thread read the last row byte of the last remote frame; 0 with no remote
    //     frames
    //   feat_copy_ms (ms): time the IO thread spent copying rows from its read buffer to the outputs
    //   feat_remote_rows, feat_local_rows (rows): counted at routing, before any split
    //   feat_reply_mb (MiB = bytes / 2^20): sum of the payload bytes of every FeatureResponse frame of the fetch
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

    // Copies every id, allocates the outputs, gathers the own partition's rows and hands the request frames of the
    // other partitions to the IO thread. Never waits for the network.
    // std::invalid_argument: a non-int64, non-1-D or non-CPU ids tensor; an index out of range; an empty mask, an
    // unknown mask bit, or a bit whose store this type does not have.
    // std::runtime_error: after shutdown; from another process; a token already in flight.
    // An id outside its book, or one row wider than the frame limit allows, completes the fetch with an error.
    // Every fetch that submit accepts ends in exactly one completion.
    void submit(uint64_t token, const std::vector<FeatureFetchItem>& items);

    // An eventfd (EFD_CLOEXEC | EFD_NONBLOCK), readable while completions are waiting.
    int completionFileDescriptor() const;

    // Never blocks. Takes the waiting completions and resets the eventfd. std::runtime_error from another process.
    std::vector<FeatureFetchCompletion> takeCompletions();

    // Idempotent. Every open fetch completes with an error that says "feature fetch client shut down" (or with the
    // earlier failure of its peer), then the IO thread is joined. std::runtime_error from another process.
    void shutdown();

    // std::runtime_error from another process.
    int64_t numPendingFetches() const;

    // Integer deltas since the previous call, plain counts and bytes (not MiB): tcp_feature_frames_sent (request frames
    // written), tcp_feature_sub_requests_sent (after any split), tcp_feature_ids_sent, tcp_feature_bytes_sent and
    // tcp_feature_bytes_received (every byte of the feature sockets, headers and handshakes included).
    // std::runtime_error from another process.
    std::map<std::string, int64_t> takeCounters();

private:
    class Impl;

    pid_t _creatorProcessId;
    std::unique_ptr<Impl> _impl;
};

} // namespace gigl::distributed
