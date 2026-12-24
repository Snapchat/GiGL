// Puts the neighbor rows that each partition answered back in the order of the ids of the fetch.

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace gigl::distributed {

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

} // namespace gigl::distributed
