// A TCP server that answers neighbor requests from other machines with the C++ neighbor lookup.
//
// One server runs per machine, in the process that owns the dataset. It holds references to the partition's CSR
// tensors (no copies) and answers each NEIGHBOR_REQUEST frame with lookupNeighbors over those tensors.
//
// The same server also serves feature rows over separate feature connections (a connection whose HANDSHAKE has
// ConnectionKind::Feature). It gathers the rows of one FEATURE_REQUEST straight into one send buffer and writes it with
// one call.
//
// Threading model:
//   - ioThreads threads run one asio::io_context. They accept connections and read and write frames. Every lookup
//     and every response encoding runs on the lookup pool, not on an IO thread.
//   - lookupThreads threads form an asio::thread_pool. One task serves one frame. The task posts its encoded response
//     back to the connection's strand.
//   - Each connection owns a strand. All of the connection's state is touched only from that strand, so there are no
//     locks on the hot path.
//   - featureThreads threads form a second asio::thread_pool, so feature gathers never delay neighbor lookups. One
//     task gathers one frame. A server-wide budget bounds the response bytes that are gathered or being written at
//     once; a gather over the budget waits in a queue (it never blocks a thread) and is released when an earlier
//     response finishes writing or its connection closes.
// Transport threads never take the GIL and never call Python.

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "networking/served_feature_types.h"
#include "networking/wire_format.h"

namespace gigl::networking {

// One edge type of the served partition. The tensors are referenced, not copied; the caller may drop its own
// references after construction.
struct ServedEdgeType {
    std::string key;                      // _edge_type_key(etype) in native_neighbor_lookup.py
    torch::Tensor indptr;                 // int32 or int64
    torch::Tensor indices;                // int32 or int64
    std::optional<torch::Tensor> edgeIds; // int64, or none
    int64_t compressedIdOffset;           // get_compressed_id_offset(topo) in gigl/utils/csr.py
};

struct NeighborFetchServerConfig {
    int32_t partitionIndex;
    int32_t numPartitions;
    std::string edgeDirection;             // "in" or "out"
    std::vector<ServedEdgeType> edgeTypes; // strictly sorted by key; index = wire edgeTypeId
    std::string bindHost = "0.0.0.0";
    uint16_t port = 0; // 0 = ephemeral
    int32_t ioThreads = 4;
    int32_t lookupThreads = 16;
    std::optional<uint32_t> seed;                   // if set: setRandomSeed(*seed) at construction
    uint64_t maxFrameBytes = kDefaultMaxFrameBytes; // must be at least 1
    int32_t maxFramesInServicePerConnection = 64;
    uint64_t maxQueuedResponseBytesPerConnection = 256ULL << 20;
    std::vector<ServedFeatureType> featureTypes;           // may be empty; index = wire featureTypeId
    int32_t featureThreads = 8;                            // >= 1; GIGL_NATIVE_SERVER_FEATURE_THREADS
    uint64_t maxInFlightFeatureResponseBytes = 2ULL << 30; // >= 1; GIGL_NATIVE_SERVER_FEATURE_BUDGET_BYTES
    // A connection whose write makes no progress (no byte accepted by the socket) for this long is closed, which also
    // returns the feature budget its queued responses hold. Must be > 0. Applies to feature connections only: a
    // neighbor connection holds no shared budget and its client reads continuously, so a frozen client is left to the
    // client's own request timeout. A peer that reads slowly but keeps reading is not affected.
    double writeStallTimeoutSeconds = 60.0;
};

class NeighborFetchServer {
public:
    // Throws std::invalid_argument for: unsorted or duplicate keys; partitionIndex outside [0, numPartitions);
    // ioThreads, lookupThreads or featureThreads < 1; maxFrameBytes == 0; maxInFlightFeatureResponseBytes == 0;
    // edgeDirection not "in" or "out"; featureTypes that validateFeatureTypes rejects with std::invalid_argument.
    // Throws c10::Error for a CSR that makeRegisteredCsr rejects or a feature store that makeFeatureColumns rejects,
    // and std::runtime_error if binding fails. Builds two RegisteredCsr per edge type (withEdge true and false) over
    // the same tensors, no weights. Sockets are close-on-exec. Records getpid().
    explicit NeighborFetchServer(NeighborFetchServerConfig config);

    // stop() in the creating process; in any other process (a forked child), leaks the threads without joining.
    ~NeighborFetchServer();

    NeighborFetchServer(const NeighborFetchServer&) = delete;
    NeighborFetchServer& operator=(const NeighborFetchServer&) = delete;

    // The port the server listens on (the real one when the config asked for an ephemeral port).
    uint16_t port() const;

    // Idempotent. Sends GOODBYE on every open connection, closes them, stops accepting, joins every thread.
    // Throws std::runtime_error in a process other than the creator.
    void stop();

    // Test only: runs `task` on the feature pool, e.g. to hold its threads so that gathers queue behind it.
    void runOnFeaturePoolForTesting(std::function<void()> task);

    // Deltas since the last call: frames, sub_requests, ids, lookup_us, bytes_sent, bytes_received,
    // open_connections (both kinds of connection; current value, not a delta), protocol_errors, accept_errors, and for
    // feature connections: feature_frames, feature_sub_requests, feature_rows, feature_gather_us, feature_bytes_sent,
    // feature_budget_waits (gathers that had to wait for the budget), feature_gathers_skipped (gathers dropped because
    // their connection had closed), feature_budget_bytes_in_use (current value), write_stall_closes (connections closed
    // by the write deadline) and request_buffer_bytes (current value: the capacity of every connection's request
    // buffer).
    std::map<std::string, int64_t> takeCounters();

private:
    class Impl;
    std::unique_ptr<Impl> _impl;
};

} // namespace gigl::networking
