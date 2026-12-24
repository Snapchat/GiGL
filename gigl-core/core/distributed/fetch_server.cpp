#include "distributed/fetch_server.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <utility>

#include "distributed/feature_service.h"
#include "sampling/neighbor_lookup.h"

namespace gigl::distributed {
namespace {

constexpr double kMaxWriteStallTimeoutSeconds = 1.0e9; // about 31 years; keeps the duration conversion in range

// Checks what neither the services nor ServiceServer check.
void validateConfig(const FetchServerConfig& config) {
    if (config.numPartitions < 1 || config.partitionIndex < 0 || config.partitionIndex >= config.numPartitions) {
        throw std::invalid_argument("FetchServer: partitionIndex must be in [0, numPartitions)");
    }
    if (config.edgeDirection != "in" && config.edgeDirection != "out") {
        throw std::invalid_argument(R"(FetchServer: edgeDirection must be "in" or "out")");
    }
    if (!(config.writeStallTimeoutSeconds > 0)) {
        throw std::invalid_argument("FetchServer: writeStallTimeoutSeconds must be positive");
    }
}

networking::ServiceServer startServer(FetchServerConfig config) {
    validateConfig(config);
    if (config.seed.has_value()) {
        gigl::setRandomSeed(*config.seed);
    }
    std::vector<networking::HostedService> services;
    services.push_back({std::make_unique<NeighborService>(config.edgeTypes, config.edgeDirection, config.numPartitions),
                        config.lookupThreads,
                        /*maxReplyBytesInFlight=*/std::nullopt});
    services.push_back(
        {std::make_unique<FeatureService>(config.featureTypes, config.numPartitions, config.maxFrameBytes),
         config.featureThreads,
         config.maxInFlightFeatureResponseBytes});
    const std::chrono::duration<double> writeStallTimeout(
        std::min(config.writeStallTimeoutSeconds, kMaxWriteStallTimeoutSeconds));
    return networking::ServiceServer(
        {/*name=*/"FetchServer",
         std::move(config.bindHost),
         config.port,
         config.partitionIndex,
         config.ioThreads,
         config.maxFrameBytes,
         std::chrono::duration_cast<std::chrono::steady_clock::duration>(writeStallTimeout)},
        std::move(services));
}

} // namespace

FetchServer::FetchServer(FetchServerConfig config) : _server(startServer(std::move(config))) {}

} // namespace gigl::distributed
