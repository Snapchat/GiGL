#include "networking/partition_routing.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace gigl::networking {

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

FetchRows stitchRows(int64_t totalIds, const std::vector<PartialRowsView>& partials, bool withEdgeIds) {
    if (totalIds < 0) {
        throw std::invalid_argument("totalIds must not be negative");
    }
    // Where each input position's row lives: which partial, and the row's first element within that partial.
    std::vector<int32_t> sourcePartial(static_cast<size_t>(totalIds), -1);
    std::vector<int64_t> sourceOffset(static_cast<size_t>(totalIds), 0);
    std::vector<int64_t> rowCounts(static_cast<size_t>(totalIds), 0);
    int64_t totalNeighbors = 0;
    int64_t coveredIds = 0;
    for (size_t partialIndex = 0; partialIndex < partials.size(); ++partialIndex) {
        const PartialRowsView& partial = partials[partialIndex];
        if (withEdgeIds && !partial.edgeIds.has_value()) {
            throw std::invalid_argument("A partial carries no edge ids but edge ids were requested");
        }
        int64_t runningOffset = 0;
        for (int64_t row = 0; row < partial.numIds; ++row) {
            const int64_t position = partial.positions[row];
            const int64_t rowCount = partial.counts[row];
            if (position < 0 || position >= totalIds) {
                throw std::invalid_argument("Position " + std::to_string(position) + " is outside [0, totalIds)");
            }
            if (sourcePartial[static_cast<size_t>(position)] != -1) {
                throw std::invalid_argument("Position " + std::to_string(position) + " appears more than once");
            }
            if (rowCount < 0 || rowCount > partial.numNeighbors - runningOffset) {
                throw std::invalid_argument("The counts of a partial do not fit its neighbors");
            }
            sourcePartial[static_cast<size_t>(position)] = static_cast<int32_t>(partialIndex);
            sourceOffset[static_cast<size_t>(position)] = runningOffset;
            rowCounts[static_cast<size_t>(position)] = rowCount;
            runningOffset += rowCount;
            ++coveredIds;
        }
        if (runningOffset != partial.numNeighbors) {
            throw std::invalid_argument("The counts of a partial do not sum to its numNeighbors");
        }
        totalNeighbors += partial.numNeighbors;
    }
    if (coveredIds != totalIds) {
        throw std::invalid_argument("The positions of the partials do not cover [0, totalIds)");
    }

    const torch::TensorOptions options = torch::TensorOptions().dtype(torch::kInt64);
    FetchRows rows;
    rows.counts = torch::empty({totalIds}, options);
    rows.neighbors = torch::empty({totalNeighbors}, options);
    torch::Tensor edgeIdsTensor;
    if (withEdgeIds) {
        edgeIdsTensor = torch::empty({totalNeighbors}, options);
        rows.edgeIds = edgeIdsTensor;
    }
    if (totalIds > 0) {
        std::memcpy(rows.counts.data_ptr<int64_t>(), rowCounts.data(), static_cast<size_t>(totalIds) * sizeof(int64_t));
    }
    auto* neighborsOut = rows.neighbors.data_ptr<int64_t>();
    int64_t* edgeIdsOut = nullptr;
    if (withEdgeIds) {
        edgeIdsOut = edgeIdsTensor.data_ptr<int64_t>();
    }
    int64_t writeOffset = 0;
    for (int64_t position = 0; position < totalIds; ++position) {
        const auto index = static_cast<size_t>(position);
        const int64_t rowCount = rowCounts[index];
        if (rowCount == 0) {
            continue;
        }
        const PartialRowsView& partial = partials[static_cast<size_t>(sourcePartial[index])];
        const size_t byteCount = static_cast<size_t>(rowCount) * sizeof(int64_t);
        std::memcpy(neighborsOut + writeOffset, partial.neighbors + sourceOffset[index], byteCount);
        // Every partial has edge ids when withEdgeIds, as checked above.
        if (withEdgeIds && partial.edgeIds.has_value()) {
            std::memcpy(edgeIdsOut + writeOffset, *partial.edgeIds + sourceOffset[index], byteCount);
        }
        writeOffset += rowCount;
    }
    return rows;
}

} // namespace gigl::networking
