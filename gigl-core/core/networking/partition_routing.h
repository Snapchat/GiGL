// Divides node ids by the partition (machine) that owns them, and puts the per-partition answers back in the original
// order.
//
// The grouping order is the one of _group_hop_srcs_by_partition (gigl/distributed/base_sampler.py): the caller's own
// partition first, then (own + i) % numPartitions, with input order kept inside a partition.

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace gigl::networking {

// Maps a global node id to the index of the partition that owns it. Either a dense table (one entry per node) or a
// list of range upper bounds, like GLT's RangePartitionBook.
class PartitionBookView {
public:
    // 1-D contiguous CPU tensor of uint8, int8, int16, int32 or int64. Keeps a reference to the tensor.
    // Throws std::invalid_argument for any other tensor.
    static PartitionBookView fromTensor(torch::Tensor nodeToPartition);

    // upperBounds[p] is the exclusive upper node id of partition p. Must be non-empty, non-decreasing and start at 0 or
    // above (equal adjacent bounds make an empty partition). Throws std::invalid_argument otherwise.
    static PartitionBookView fromRangeBounds(std::vector<int64_t> upperBounds);

    // Tensor book: table[id]. Range book: index of the first bound greater than id.
    // Throws std::out_of_range for id < 0, id >= numNodes(), or a table entry that is negative or exceeds int32.
    int32_t partitionOf(int64_t globalNodeId) const;

    int64_t numNodes() const;

private:
    PartitionBookView() = default;

    torch::Tensor _table;
    const void* _tableData = nullptr;
    torch::ScalarType _tableType = torch::kInt64;
    std::vector<int64_t> _upperBounds;
    int64_t _numNodes = 0;
};

// The ids of one partition, with their positions in the caller's input.
struct RoutedIds {
    int32_t partitionIndex;
    std::vector<int64_t> ids;
    std::vector<int64_t> positions;
};

// Groups ids[0, count) by owner. Order: own partition first, then (own + i) % numPartitions. Partitions with no ids
// are omitted. Within a partition, input order is kept.
// Throws std::out_of_range as partitionOf does, and also for an owner >= numPartitions.
std::vector<RoutedIds> routeByPartition(
    const int64_t* ids, int64_t count, const PartitionBookView& book, int32_t ownPartitionIndex, int32_t numPartitions);

// The rows answered by one partition, in the order of `positions`.
struct PartialRowsView {
    const int64_t* positions;
    int64_t numIds;
    const int64_t* counts;
    const int64_t* neighbors;
    int64_t numNeighbors;
    const int64_t* edgeIds; // nullptr when the rows carry no edge ids
};

// All int64.
struct FetchRows {
    torch::Tensor neighbors;
    torch::Tensor counts;
    std::optional<torch::Tensor> edgeIds;
};

// Output row i is the row of input position i.
// Throws std::invalid_argument unless the positions of all partials cover [0, totalIds) exactly once, each partial's
// counts are non-negative and sum to its numNeighbors, and edgeIds is non-null on every partial when withEdgeIds.
// withEdgeIds false gives edgeIds == std::nullopt. totalIds 0 gives empty int64 tensors.
FetchRows stitchRows(int64_t totalIds, const std::vector<PartialRowsView>& partials, bool withEdgeIds);

} // namespace gigl::networking
