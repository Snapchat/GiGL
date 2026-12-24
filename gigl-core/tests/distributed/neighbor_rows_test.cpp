#include <gtest/gtest.h>

#include "distributed/neighbor_rows.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace gigl::distributed;

namespace {

PartialRowsView makePartial(const std::vector<int64_t>& positions,
                            const std::vector<int64_t>& counts,
                            const std::vector<int64_t>& neighbors,
                            std::optional<std::reference_wrapper<const std::vector<int64_t>>> edgeIds) {
    PartialRowsView partial{};
    partial.positions = positions.data();
    partial.numIds = static_cast<int64_t>(positions.size());
    partial.counts = counts.data();
    partial.neighbors = neighbors.data();
    partial.numNeighbors = static_cast<int64_t>(neighbors.size());
    if (edgeIds.has_value()) {
        partial.edgeIds = edgeIds->get().data();
    }
    return partial;
}

std::vector<int64_t> toVector(const torch::Tensor& tensor) {
    torch::Tensor contiguous = tensor.contiguous();
    const int64_t* data = contiguous.data_ptr<int64_t>();
    return {data, data + contiguous.numel()};
}

} // namespace

TEST(StitchRows, RestoresInputOrder) {
    const std::vector<int64_t> positionsA = {1, 3};
    const std::vector<int64_t> countsA = {2, 0};
    const std::vector<int64_t> neighborsA = {10, 11};
    const std::vector<int64_t> edgeIdsA = {100, 101};
    const std::vector<int64_t> positionsB = {0, 2};
    const std::vector<int64_t> countsB = {1, 1};
    const std::vector<int64_t> neighborsB = {20, 21};
    const std::vector<int64_t> edgeIdsB = {200, 201};
    std::vector<PartialRowsView> partials = {makePartial(positionsA, countsA, neighborsA, std::cref(edgeIdsA)),
                                             makePartial(positionsB, countsB, neighborsB, std::cref(edgeIdsB))};
    FetchRows rows = stitchRows(/*totalIds=*/4, partials, /*withEdgeIds=*/true);
    EXPECT_EQ(toVector(rows.counts), (std::vector<int64_t>{1, 2, 1, 0}));
    EXPECT_EQ(toVector(rows.neighbors), (std::vector<int64_t>{20, 10, 11, 21}));
    ASSERT_TRUE(rows.edgeIds.has_value());
    EXPECT_EQ(toVector(*rows.edgeIds), (std::vector<int64_t>{200, 100, 101, 201}));
}

TEST(StitchRows, RejectsGapsAndDuplicates) {
    const std::vector<int64_t> duplicatePositions = {0, 0};
    const std::vector<int64_t> twoCounts = {0, 0};
    const std::vector<int64_t> noNeighbors = {};
    std::vector<PartialRowsView> duplicates = {
        makePartial(duplicatePositions, twoCounts, noNeighbors, /*edgeIds=*/std::nullopt)};
    EXPECT_THROW(stitchRows(/*totalIds=*/2, duplicates, /*withEdgeIds=*/false), std::invalid_argument);

    const std::vector<int64_t> gapPositions = {0};
    const std::vector<int64_t> oneCount = {0};
    std::vector<PartialRowsView> gap = {makePartial(gapPositions, oneCount, noNeighbors, /*edgeIds=*/std::nullopt)};
    EXPECT_THROW(stitchRows(/*totalIds=*/2, gap, /*withEdgeIds=*/false), std::invalid_argument);
}

TEST(StitchRows, WithoutEdgeIdsReturnsNullopt) {
    const std::vector<int64_t> positions = {0};
    const std::vector<int64_t> counts = {1};
    const std::vector<int64_t> neighbors = {7};
    std::vector<PartialRowsView> partials = {makePartial(positions, counts, neighbors, /*edgeIds=*/std::nullopt)};
    FetchRows rows = stitchRows(/*totalIds=*/1, partials, /*withEdgeIds=*/false);
    EXPECT_EQ(toVector(rows.neighbors), (std::vector<int64_t>{7}));
    EXPECT_FALSE(rows.edgeIds.has_value());
    EXPECT_THROW(stitchRows(/*totalIds=*/1, partials, /*withEdgeIds=*/true), std::invalid_argument);
}
