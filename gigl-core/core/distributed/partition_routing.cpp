#include "distributed/partition_routing.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace gigl::distributed {

PartitionBookView::PartitionBookView(torch::Tensor upperBounds) : _upperBounds(std::move(upperBounds)) {
    if (_upperBounds.dim() != 1 || !_upperBounds.device().is_cpu() || !_upperBounds.is_contiguous() ||
        _upperBounds.scalar_type() != torch::kInt64 || _upperBounds.numel() == 0) {
        throw std::invalid_argument("Range bounds must be a non-empty 1-D contiguous CPU int64 tensor");
    }
    // Checked because std::upper_bound on unsorted bounds returns wrong owners without an error.
    if (_upperBounds[0].item<int64_t>() < 0 || (_upperBounds.diff() < 0).any().item<bool>()) {
        throw std::invalid_argument("Range bounds must be non-decreasing and not start below 0");
    }
    _numNodes = _upperBounds[-1].item<int64_t>();
}

torch::Tensor PartitionBookView::partitionsOf(const torch::Tensor& globalNodeIds) const {
    if (globalNodeIds.dim() != 1 || !globalNodeIds.device().is_cpu() || !globalNodeIds.is_contiguous() ||
        globalNodeIds.scalar_type() != torch::kInt64) {
        throw std::invalid_argument("Node ids must be a 1-D contiguous CPU int64 tensor");
    }
    const int64_t* ids = globalNodeIds.data_ptr<int64_t>();
    const int64_t count = globalNodeIds.numel();
    const int64_t* boundsBegin = _upperBounds.data_ptr<int64_t>();
    const int64_t* boundsEnd = boundsBegin + _upperBounds.numel();
    torch::Tensor owners = torch::empty({count}, torch::kInt32);
    auto* ownerPtr = owners.data_ptr<int32_t>();
    // A serial loop, not torch::searchsorted: that starts torch's intra-op threads for a few hundred ids, and with many
    // sampler processes on a machine those threads oversubscribe its cores.
    for (int64_t position = 0; position < count; ++position) {
        const int64_t id = ids[position];
        if (id < 0 || id >= _numNodes) {
            throw std::out_of_range("Node id " + std::to_string(id) + " is outside the partition book");
        }
        // The owner is the first bound greater than the id, so a run of equal bounds (empty partitions) is passed over.
        ownerPtr[position] = static_cast<int32_t>(std::upper_bound(boundsBegin, boundsEnd, id) - boundsBegin);
    }
    return owners;
}

int64_t PartitionBookView::numNodes() const {
    return _numNodes;
}

std::vector<RoutedIds> routeByPartition(const torch::Tensor& ids,
                                        const PartitionBookView& book,
                                        int32_t ownPartitionIndex,
                                        int32_t numPartitions) {
    const torch::Tensor owners = book.partitionsOf(ids);
    const int64_t* idPtr = ids.data_ptr<int64_t>();
    const int32_t* ownerPtr = owners.data_ptr<int32_t>();
    const int64_t count = ids.numel();
    std::vector<size_t> idCounts(static_cast<size_t>(numPartitions), 0);
    for (int64_t position = 0; position < count; ++position) {
        const int32_t owner = ownerPtr[position];
        if (owner >= numPartitions) {
            throw std::out_of_range("Node " + std::to_string(idPtr[position]) + " is owned by partition " +
                                    std::to_string(owner) + " but there are " + std::to_string(numPartitions) +
                                    " partitions");
        }
        ++idCounts[static_cast<size_t>(owner)];
    }
    std::vector<RoutedIds> byOwner(static_cast<size_t>(numPartitions));
    for (int32_t partitionIndex = 0; partitionIndex < numPartitions; ++partitionIndex) {
        const auto slot = static_cast<size_t>(partitionIndex);
        byOwner[slot].partitionIndex = partitionIndex;
        byOwner[slot].ids.reserve(idCounts[slot]);
        byOwner[slot].positions.reserve(idCounts[slot]);
    }
    for (int64_t position = 0; position < count; ++position) {
        RoutedIds& routed = byOwner[static_cast<size_t>(ownerPtr[position])];
        routed.ids.push_back(idPtr[position]);
        routed.positions.push_back(position);
    }
    std::vector<RoutedIds> result;
    for (int32_t step = 0; step < numPartitions; ++step) {
        const int32_t partitionIndex = (ownPartitionIndex + step) % numPartitions;
        RoutedIds& routed = byOwner[static_cast<size_t>(partitionIndex)];
        if (!routed.ids.empty()) {
            result.push_back(std::move(routed));
        }
    }
    return result;
}

} // namespace gigl::distributed
