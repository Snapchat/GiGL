#include "distributed/neighbor_rows.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace gigl::distributed {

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

} // namespace gigl::distributed
