// Fixtures shared by the FetchServer test and the two fetch client tests: a small partitioned graph, small partitioned
// feature stores and the config of a server over them. Header-only; include it from one translation unit per test
// binary.

#pragma once

#include <torch/torch.h>

#include <asio.hpp>

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "distributed/fetch_server.h"
#include "distributed/partition_routing.h"
#include "distributed/served_feature_types.h"

namespace gigl::distributed::test {

inline constexpr int64_t kTestNodeCount = 12;
inline constexpr int64_t kTestFeatureNodeCount = 12;
inline constexpr int64_t kTestFeatureEdgeCount = 20;

// The contiguous ids [begin, end).
struct TestIdRange {
    int64_t begin;
    int64_t end;
};

// The ids that partition p of an n-partition fixture of idCount ids owns: [p * ceil(idCount / n),
// min(idCount, (p + 1) * ceil(idCount / n))).
inline TestIdRange testIdRange(int64_t idCount, int32_t partitionIndex, int32_t numPartitions) {
    const int64_t idsPerPartition = (idCount + numPartitions - 1) / numPartitions;
    return TestIdRange{std::min(idCount, partitionIndex * idsPerPartition),
                       std::min(idCount, (partitionIndex + 1) * idsPerPartition)};
}

// The partition book of the node fixtures: partition p owns testIdRange(idCount, p, numPartitions).
inline PartitionBookView makeTestBook(int32_t numPartitions, int64_t idCount = kTestNodeCount) {
    std::vector<int64_t> upperBounds;
    for (int32_t partitionIndex = 0; partitionIndex < numPartitions; ++partitionIndex) {
        upperBounds.push_back(testIdRange(idCount, partitionIndex, numPartitions).end);
    }
    return PartitionBookView(torch::tensor(upperBounds, torch::kLong));
}

// Partition p of an n-partition graph of N = 12 nodes. Edge type "a": node i -> (i+1)%N, (i+3)%N, edge ids 2i and 2i+1.
// Edge type "b": node i -> (i+2)%N, edge id i. Partition p holds the rows of the nodes testIdRange(N, p, n) only,
// indexed by global id (compressedIdOffset 0; the rows of other nodes are empty).
inline std::vector<ServedEdgeType> makeTestPartition(int32_t partitionIndex, int32_t numPartitions) {
    const std::vector<std::pair<std::string, std::vector<int64_t>>> shapes{{"a", {1, 3}}, {"b", {2}}};
    const TestIdRange owned = testIdRange(kTestNodeCount, partitionIndex, numPartitions);
    std::vector<ServedEdgeType> edgeTypes;
    for (const auto& [key, offsets] : shapes) {
        const auto degree = static_cast<int64_t>(offsets.size());
        std::vector<int64_t> indptr{0};
        std::vector<int64_t> indices;
        std::vector<int64_t> edgeIds;
        for (int64_t node = 0; node < kTestNodeCount; ++node) {
            if (node >= owned.begin && node < owned.end) {
                for (int64_t position = 0; position < degree; ++position) {
                    indices.push_back((node + offsets[position]) % kTestNodeCount);
                    edgeIds.push_back(node * degree + position);
                }
            }
            indptr.push_back(static_cast<int64_t>(indices.size()));
        }
        edgeTypes.push_back(ServedEdgeType{key,
                                           torch::tensor(indptr, torch::kLong),
                                           torch::tensor(indices, torch::kLong),
                                           torch::tensor(edgeIds, torch::kLong),
                                           /*compressedIdOffset=*/0});
    }
    return edgeTypes;
}

// A [ids.end - ids.begin, columns] tensor whose element (row, column) is valueOf(ids.begin + row, column).
template<typename ValueOf>
torch::Tensor fillRows(TestIdRange ids, int64_t columns, torch::ScalarType dtype, ValueOf valueOf) {
    std::vector<double> values;
    for (int64_t id = ids.begin; id < ids.end; ++id) {
        for (int64_t column = 0; column < columns; ++column) {
            values.push_back(static_cast<double>(valueOf(id, column)));
        }
    }
    return torch::tensor(values, torch::kDouble).reshape({ids.end - ids.begin, columns}).to(dtype).contiguous();
}

// Partition p of an n-partition feature fixture. Node ids 0..11 and edge ids 0..19, each owned by range: partition p
// owns testIdRange(count, p, n), and every store's idOffset is the range's begin.
//   "edge/e":            raw float16 [owned, 2] = {e, -e}.
//   "node/n":            labels int64 [owned, 2] = {i, i + 100}; raw float32 [owned, 3] = {i + 0.5, i + 0.25, -i};
//                        packed uint8 [owned, 5] = {(7i + c) % 256}.
//   "node/packed_only":  packed uint8 [owned, 3] = {(3i + c) % 256}.
// The keys are sorted, so the wire feature type ids are 0, 1 and 2 in the order above.
inline std::vector<ServedFeatureType> makeTestFeaturePartition(int32_t partitionIndex, int32_t numPartitions) {
    const TestIdRange nodes = testIdRange(kTestFeatureNodeCount, partitionIndex, numPartitions);
    const TestIdRange edges = testIdRange(kTestFeatureEdgeCount, partitionIndex, numPartitions);

    ServedFeatureType edgeType;
    edgeType.key = "edge/e";
    edgeType.raw = FeatureStoreColumns{
        fillRows(
            edges, /*columns=*/2, torch::kFloat16, [](int64_t id, int64_t column) { return column == 0 ? id : -id; }),
        edges.begin};

    ServedFeatureType nodeType;
    nodeType.key = "node/n";
    nodeType.nodeLabels = FeatureStoreColumns{
        fillRows(nodes, /*columns=*/2, torch::kInt64, [](int64_t id, int64_t column) { return id + 100 * column; }),
        nodes.begin};
    nodeType.raw = FeatureStoreColumns{fillRows(nodes,
                                                /*columns=*/3,
                                                torch::kFloat32,
                                                [](int64_t id, int64_t column) {
                                                    const double value = static_cast<double>(id);
                                                    return column == 2 ? -value : value + (column == 0 ? 0.5 : 0.25);
                                                }),
                                       nodes.begin};
    nodeType.packed = FeatureStoreColumns{fillRows(nodes,
                                                   /*columns=*/5,
                                                   torch::kUInt8,
                                                   [](int64_t id, int64_t column) { return (7 * id + column) % 256; }),
                                          nodes.begin};

    ServedFeatureType packedOnlyType;
    packedOnlyType.key = "node/packed_only";
    packedOnlyType.packed = FeatureStoreColumns{
        fillRows(
            nodes, /*columns=*/3, torch::kUInt8, [](int64_t id, int64_t column) { return (3 * id + column) % 256; }),
        nodes.begin};

    return {std::move(edgeType), std::move(nodeType), std::move(packedOnlyType)};
}

// A server of one partition of both fixtures, on a free port of 127.0.0.1, with edge direction "out".
inline FetchServerConfig makeTestServerConfig(int32_t partitionIndex, int32_t numPartitions) {
    FetchServerConfig config;
    config.partitionIndex = partitionIndex;
    config.numPartitions = numPartitions;
    config.edgeDirection = "out";
    config.edgeTypes = makeTestPartition(partitionIndex, numPartitions);
    config.featureTypes = makeTestFeaturePartition(partitionIndex, numPartitions);
    config.bindHost = "127.0.0.1";
    config.ioThreads = 2;
    config.lookupThreads = 2;
    config.featureThreads = 2;
    return config;
}

// A port on 127.0.0.1 that was bound and then closed, so a connect is refused.
inline uint16_t closedLocalPort() {
    asio::io_context ioContext;
    asio::ip::tcp::acceptor acceptor(
        ioContext, asio::ip::tcp::endpoint(asio::ip::make_address(/*str=*/"127.0.0.1"), /*port_num=*/0));
    const uint16_t port = acceptor.local_endpoint().port();
    acceptor.close();
    return port;
}

} // namespace gigl::distributed::test
