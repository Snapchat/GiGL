#include "sampling/transport/partition_routing.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace gigl::transport {

namespace {

template<typename Entry>
int64_t readEntry(const void* data, int64_t index) {
    return static_cast<int64_t>(static_cast<const Entry*>(data)[index]);
}

} // namespace

PartitionBookView PartitionBookView::fromTensor(torch::Tensor nodeToPartition) {
    if (nodeToPartition.dim() != 1 || !nodeToPartition.device().is_cpu() || !nodeToPartition.is_contiguous()) {
        throw std::invalid_argument("The partition book must be a 1-D contiguous CPU tensor");
    }
    const torch::ScalarType type = nodeToPartition.scalar_type();
    if (type != torch::kUInt8 && type != torch::kInt8 && type != torch::kInt16 && type != torch::kInt32 &&
        type != torch::kInt64) {
        throw std::invalid_argument("The partition book must be uint8, int8, int16, int32 or int64");
    }
    PartitionBookView view;
    view._table = std::move(nodeToPartition);
    view._tableData = view._table.data_ptr();
    view._tableType = type;
    view._numNodes = view._table.numel();
    return view;
}

PartitionBookView PartitionBookView::fromRangeBounds(std::vector<int64_t> upperBounds) {
    if (upperBounds.empty() || upperBounds.front() < 0) {
        throw std::invalid_argument("Range bounds must be non-empty and not start below 0");
    }
    // Equal adjacent bounds are an empty partition, as in GLT's RangePartitionBook; upper_bound skips it.
    for (size_t index = 1; index < upperBounds.size(); ++index) {
        if (upperBounds[index] < upperBounds[index - 1]) {
            throw std::invalid_argument("Range bounds must be non-decreasing");
        }
    }
    PartitionBookView view;
    view._numNodes = upperBounds.back();
    view._upperBounds = std::move(upperBounds);
    return view;
}

int32_t PartitionBookView::partitionOf(int64_t globalNodeId) const {
    if (globalNodeId < 0 || globalNodeId >= _numNodes) {
        throw std::out_of_range("Node id " + std::to_string(globalNodeId) + " is outside the partition book");
    }
    if (_tableData == nullptr) {
        auto bound = std::upper_bound(_upperBounds.begin(), _upperBounds.end(), globalNodeId);
        return static_cast<int32_t>(bound - _upperBounds.begin());
    }
    int64_t entry = 0;
    switch (_tableType) {
        case torch::kUInt8:
            entry = readEntry<uint8_t>(_tableData, globalNodeId);
            break;
        case torch::kInt8:
            entry = readEntry<int8_t>(_tableData, globalNodeId);
            break;
        case torch::kInt16:
            entry = readEntry<int16_t>(_tableData, globalNodeId);
            break;
        case torch::kInt32:
            entry = readEntry<int32_t>(_tableData, globalNodeId);
            break;
        default:
            entry = readEntry<int64_t>(_tableData, globalNodeId);
            break;
    }
    if (entry < 0 || entry > std::numeric_limits<int32_t>::max()) {
        throw std::out_of_range("The partition book entry of node " + std::to_string(globalNodeId) +
                                " is not a partition index");
    }
    return static_cast<int32_t>(entry);
}

int64_t PartitionBookView::numNodes() const {
    return _numNodes;
}

std::vector<RoutedIds> routeByPartition(const int64_t* ids,
                                        int64_t count,
                                        const PartitionBookView& book,
                                        int32_t ownPartitionIndex,
                                        int32_t numPartitions) {
    std::vector<RoutedIds> byOwner(static_cast<size_t>(numPartitions));
    for (int32_t partitionIndex = 0; partitionIndex < numPartitions; ++partitionIndex) {
        byOwner[static_cast<size_t>(partitionIndex)].partitionIndex = partitionIndex;
    }
    for (int64_t position = 0; position < count; ++position) {
        const int32_t owner = book.partitionOf(ids[position]);
        if (owner >= numPartitions) {
            throw std::out_of_range("Node " + std::to_string(ids[position]) + " is owned by partition " +
                                    std::to_string(owner) + " but there are " + std::to_string(numPartitions) +
                                    " partitions");
        }
        RoutedIds& routed = byOwner[static_cast<size_t>(owner)];
        routed.ids.push_back(ids[position]);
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
        if (withEdgeIds && partial.edgeIds == nullptr) {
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
        if (withEdgeIds) {
            std::memcpy(edgeIdsOut + writeOffset, partial.edgeIds + sourceOffset[index], byteCount);
        }
        writeOffset += rowCount;
    }
    return rows;
}

} // namespace gigl::transport
