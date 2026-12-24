// The TCP server that answers neighbor and feature requests from other machines: a networking::ServiceServer that hosts
// NeighborService and FeatureService.
//
// One server runs per machine, in the process that owns the dataset. It holds references to the partition's tensors (no
// copies). Each service has its own thread pool, so feature gathers never delay neighbor lookups, and one budget bounds
// the feature reply bytes that exist at once. Its threads never take the GIL and never call Python.

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "distributed/neighbor_service.h"
#include "distributed/served_feature_types.h"
#include "networking/service_server.h"
#include "networking/wire_format.h"

namespace gigl::distributed {

struct FetchServerConfig {
    int32_t partitionIndex;
    int32_t numPartitions;
    std::string edgeDirection;             // "in" or "out"
    std::vector<ServedEdgeType> edgeTypes; // may be empty; strictly sorted by key; index = wire edgeTypeId
    std::string bindHost = "0.0.0.0";
    uint16_t port = 0; // 0 = ephemeral
    int32_t ioThreads = 4;
    int32_t lookupThreads = 16;
    std::optional<uint32_t> seed; // if set: setRandomSeed(*seed) at construction
    uint64_t maxFrameBytes = networking::kDefaultMaxFrameBytes;
    std::vector<ServedFeatureType> featureTypes;           // may be empty; index = wire featureTypeId
    int32_t featureThreads = 8;                            // GIGL_NATIVE_SERVER_FEATURE_THREADS
    uint64_t maxInFlightFeatureResponseBytes = 2ULL << 30; // GIGL_NATIVE_SERVER_FEATURE_BUDGET_BYTES
    // A connection whose write makes no progress (no byte accepted by the socket) for this long is closed, which also
    // returns the feature budget its queued replies hold. A peer that reads slowly but keeps reading is not affected.
    double writeStallTimeoutSeconds = 60.0;
};

class FetchServer {
public:
    // Binds, listens and starts. Throws std::invalid_argument for: unsorted or duplicate keys; partitionIndex outside
    // [0, numPartitions); ioThreads, lookupThreads or featureThreads < 1; maxFrameBytes or
    // maxInFlightFeatureResponseBytes == 0; a writeStallTimeoutSeconds that is not positive; edgeDirection not "in" or
    // "out"; featureTypes that validateFeatureTypes rejects with std::invalid_argument. Throws c10::Error for a CSR
    // that makeRegisteredCsr rejects or a feature store that makeFeatureColumns rejects, and std::runtime_error if
    // binding fails.
    explicit FetchServer(FetchServerConfig config);

    // The port the server listens on (the real one when the config asked for an ephemeral port).
    uint16_t port() const {
        return _server.port();
    }

    // As ServiceServer::stop: idempotent, and does nothing in a forked child.
    void stop() {
        _server.stop();
    }

    // The counters of ServiceServer::takeCounters (the budget's are feature_budget_waits and
    // feature_budget_bytes_in_use), of NeighborService and of FeatureService.
    std::map<std::string, int64_t> takeCounters() {
        return _server.takeCounters();
    }

private:
    networking::ServiceServer _server;
};

} // namespace gigl::distributed
