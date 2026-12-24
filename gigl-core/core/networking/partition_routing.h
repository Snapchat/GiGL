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

// Maps a global node id to the index of the partition that owns it, by the range upper bounds of GLT's
// RangePartitionBook: partition p owns the ids from upperBounds[p - 1] (0 for p = 0) up to, not including,
// upperBounds[p].
class PartitionBookView {
public:
    // upperBounds is a 1-D contiguous CPU int64 tensor, non-empty, non-decreasing and starting at 0 or above (equal
    // adjacent bounds make an empty partition). Keeps a reference to the tensor. Throws std::invalid_argument for any
    // other tensor.
    explicit PartitionBookView(torch::Tensor upperBounds);

    // The int32 owner of every id of a 1-D contiguous CPU int64 tensor. Throws std::invalid_argument for any other
    // tensor, and std::out_of_range for an id < 0 or >= numNodes().
    torch::Tensor partitionsOf(const torch::Tensor& globalNodeIds) const;

    int64_t numNodes() const;

private:
    torch::Tensor _upperBounds;
    int64_t _numNodes; // the last upper bound
};

// The ids of one partition, with their positions in the caller's input.
struct RoutedIds {
    int32_t partitionIndex;
    std::vector<int64_t> ids;
    std::vector<int64_t> positions;
};

// Groups the ids of a 1-D contiguous CPU int64 tensor by owner. Order: own partition first, then
// (own + i) % numPartitions. Partitions with no ids are omitted. Within a partition, input order is kept.
// Throws as partitionsOf does, and std::out_of_range for an owner >= numPartitions.
// Single-threaded.
std::vector<RoutedIds> routeByPartition(const torch::Tensor& ids,
                                        const PartitionBookView& book,
                                        int32_t ownPartitionIndex,
                                        int32_t numPartitions);

// The rows answered by one partition, in the order of `positions`.
struct PartialRowsView {
    const int64_t* positions;
    int64_t numIds;
    const int64_t* counts;
    const int64_t* neighbors;
    int64_t numNeighbors;
    std::optional<const int64_t*> edgeIds; // numNeighbors edge ids; std::nullopt when the rows carry none
};

// All int64.
struct FetchRows {
    torch::Tensor neighbors;
    torch::Tensor counts;
    std::optional<torch::Tensor> edgeIds;
};

// Output row i is the row of input position i.
// Throws std::invalid_argument unless the positions of all partials cover [0, totalIds) exactly once, each partial's
// counts are non-negative and sum to its numNeighbors, and every partial has edgeIds when withEdgeIds.
// withEdgeIds false gives edgeIds == std::nullopt. totalIds 0 gives empty int64 tensors.
FetchRows stitchRows(int64_t totalIds, const std::vector<PartialRowsView>& partials, bool withEdgeIds);

} // namespace gigl::networking
