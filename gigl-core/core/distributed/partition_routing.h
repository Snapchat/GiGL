// Divides node ids by the partition (machine) that owns them.
//
// The grouping order is the one of _group_hop_srcs_by_partition (gigl/distributed/base_sampler.py): the caller's own
// partition first, then (own + i) % numPartitions, with input order kept inside a partition.

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace gigl::distributed {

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

} // namespace gigl::distributed
