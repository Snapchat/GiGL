#include <gtest/gtest.h>

#include "networking/partition_routing.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace gigl::networking;

namespace {

PartitionBookView makeRangeBook(const std::vector<int64_t>& upperBounds) {
    return PartitionBookView(torch::tensor(upperBounds, torch::kInt64));
}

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

std::vector<int32_t> ownersOf(const PartitionBookView& book, const std::vector<int64_t>& ids) {
    const torch::Tensor owners = book.partitionsOf(torch::tensor(ids, torch::kInt64));
    EXPECT_EQ(owners.scalar_type(), torch::kInt32);
    const int32_t* data = owners.data_ptr<int32_t>();
    return {data, data + owners.numel()};
}

} // namespace

TEST(PartitionBookView, RejectsBadBounds) {
    EXPECT_THROW(PartitionBookView(torch::zeros({3}, torch::kInt32)), std::invalid_argument);
    EXPECT_THROW(PartitionBookView(torch::zeros({2, 2}, torch::kInt64)), std::invalid_argument);
    EXPECT_THROW(makeRangeBook(/*upperBounds=*/{}), std::invalid_argument);
    EXPECT_THROW(makeRangeBook(/*upperBounds=*/{4, 3}), std::invalid_argument);
    EXPECT_THROW(makeRangeBook(/*upperBounds=*/{-1, 4}), std::invalid_argument);
}

TEST(PartitionBookView, RejectsUnknownAndMalformedIds) {
    const PartitionBookView book = makeRangeBook(/*upperBounds=*/{3, 6});
    EXPECT_THROW(ownersOf(book, /*ids=*/{-1}), std::out_of_range);
    EXPECT_THROW(ownersOf(book, /*ids=*/{0, 6}), std::out_of_range);
    EXPECT_THROW(book.partitionsOf(torch::zeros({2}, torch::kInt32)), std::invalid_argument);
    EXPECT_THROW(book.partitionsOf(torch::zeros({2, 2}, torch::kInt64)), std::invalid_argument);
}

TEST(PartitionBookView, AdjacentEmptyPartitionsOwnNoIds) {
    const PartitionBookView book = makeRangeBook(/*upperBounds=*/{0, 0, 3, 3, 3, 7, 7});
    EXPECT_EQ(ownersOf(book, /*ids=*/{0, 2, 3, 6}), (std::vector<int32_t>{2, 2, 5, 5}));
    EXPECT_EQ(book.numNodes(), 7);
    EXPECT_THROW(ownersOf(book, /*ids=*/{7}), std::out_of_range);

    std::vector<RoutedIds> routed = routeByPartition(torch::tensor(std::vector<int64_t>{3, 0}, torch::kInt64),
                                                     book,
                                                     /*ownPartitionIndex=*/0,
                                                     /*numPartitions=*/7);
    ASSERT_EQ(routed.size(), 2U);
    EXPECT_EQ(routed[0].partitionIndex, 2);
    EXPECT_EQ(routed[0].ids, (std::vector<int64_t>{0}));
    EXPECT_EQ(routed[1].partitionIndex, 5);
    EXPECT_EQ(routed[1].ids, (std::vector<int64_t>{3}));
}

TEST(RouteByPartition, MatchesGroupHopSrcsOrder) {
    constexpr int32_t kNumPartitions = 3;
    constexpr int32_t kOwnPartition = 1;
    const PartitionBookView book = makeRangeBook(/*upperBounds=*/{2, 4, 8});
    const torch::Tensor ids = torch::tensor(std::vector<int64_t>{5, 0, 7, 2, 4, 3}, torch::kInt64);
    std::vector<RoutedIds> routed =
        routeByPartition(ids, book, /*ownPartitionIndex=*/kOwnPartition, /*numPartitions=*/kNumPartitions);
    ASSERT_EQ(routed.size(), 3U);
    EXPECT_EQ(routed[0].partitionIndex, 1);
    EXPECT_EQ(routed[0].ids, (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(routed[0].positions, (std::vector<int64_t>{3, 5}));
    EXPECT_EQ(routed[1].partitionIndex, 2);
    EXPECT_EQ(routed[1].ids, (std::vector<int64_t>{5, 7, 4}));
    EXPECT_EQ(routed[1].positions, (std::vector<int64_t>{0, 2, 4}));
    EXPECT_EQ(routed[2].partitionIndex, 0);
    EXPECT_EQ(routed[2].ids, (std::vector<int64_t>{0}));
    EXPECT_EQ(routed[2].positions, (std::vector<int64_t>{1}));
}

TEST(RouteByPartition, ThrowsForUnknownIdsAndOwnersBeyondThePartitionCount) {
    const PartitionBookView book = makeRangeBook(/*upperBounds=*/{2, 4, 6});
    const auto route = [&](int64_t id, int32_t numPartitions) {
        return routeByPartition(
            torch::tensor(std::vector<int64_t>{id}, torch::kInt64), book, /*ownPartitionIndex=*/0, numPartitions);
    };
    EXPECT_THROW(route(/*id=*/-1, /*numPartitions=*/3), std::out_of_range);
    EXPECT_THROW(route(/*id=*/6, /*numPartitions=*/3), std::out_of_range);
    EXPECT_THROW(route(/*id=*/4, /*numPartitions=*/2), std::out_of_range);
}

TEST(RouteByPartition, RejectsMalformedIds) {
    const PartitionBookView book = makeRangeBook(/*upperBounds=*/{2, 4, 6});
    EXPECT_THROW(routeByPartition(torch::zeros({2}, torch::kInt32), book, /*ownPartitionIndex=*/0, /*numPartitions=*/3),
                 std::invalid_argument);
    EXPECT_THROW(
        routeByPartition(torch::zeros({2, 2}, torch::kInt64), book, /*ownPartitionIndex=*/0, /*numPartitions=*/3),
        std::invalid_argument);
}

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
