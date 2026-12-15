#include <gtest/gtest.h>

#include "sampling/transport/partition_routing.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace gigl::transport;

namespace {

PartitionBookView makeModuloBook(int64_t numNodes, int64_t numPartitions) {
    torch::Tensor table = torch::arange(numNodes, torch::kInt64) % numPartitions;
    return PartitionBookView::fromTensor(table);
}

PartialRowsView makePartial(const std::vector<int64_t>& positions,
                            const std::vector<int64_t>& counts,
                            const std::vector<int64_t>& neighbors,
                            const std::vector<int64_t>* edgeIds) {
    PartialRowsView partial{};
    partial.positions = positions.data();
    partial.numIds = static_cast<int64_t>(positions.size());
    partial.counts = counts.data();
    partial.neighbors = neighbors.data();
    partial.numNeighbors = static_cast<int64_t>(neighbors.size());
    partial.edgeIds = edgeIds == nullptr ? nullptr : edgeIds->data();
    return partial;
}

std::vector<int64_t> toVector(const torch::Tensor& tensor) {
    torch::Tensor contiguous = tensor.contiguous();
    const int64_t* data = contiguous.data_ptr<int64_t>();
    return std::vector<int64_t>(data, data + contiguous.numel());
}

} // namespace

TEST(PartitionBookView, TensorBookReturnsTheTableEntry) {
    const std::vector<int64_t> tableValues = {0, 1, 1, 0};
    torch::Tensor table = torch::tensor(tableValues, torch::kInt8);
    PartitionBookView book = PartitionBookView::fromTensor(table);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/2), 1);
    EXPECT_EQ(book.numNodes(), 4);
    EXPECT_THROW(book.partitionOf(/*globalNodeId=*/4), std::out_of_range);
    EXPECT_THROW(book.partitionOf(/*globalNodeId=*/-1), std::out_of_range);
}

TEST(PartitionBookView, TensorBookAcceptsEveryIntegerWidth) {
    const std::vector<int64_t> tableValues = {1, 0, 2};
    for (torch::ScalarType dtype : {torch::kUInt8, torch::kInt8, torch::kInt16, torch::kInt32, torch::kInt64}) {
        PartitionBookView book = PartitionBookView::fromTensor(torch::tensor(tableValues, dtype));
        EXPECT_EQ(book.partitionOf(/*globalNodeId=*/0), 1);
        EXPECT_EQ(book.partitionOf(/*globalNodeId=*/2), 2);
    }
}

TEST(PartitionBookView, RangeBookMatchesSearchsortedRight) {
    PartitionBookView book = PartitionBookView::fromRangeBounds(/*upperBounds=*/{4, 9});
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/0), 0);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/3), 0);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/4), 1);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/8), 1);
    EXPECT_EQ(book.numNodes(), 9);
    EXPECT_THROW(book.partitionOf(/*globalNodeId=*/9), std::out_of_range);
    EXPECT_THROW(book.partitionOf(/*globalNodeId=*/-1), std::out_of_range);
}

TEST(PartitionBookView, RejectsBadInputs) {
    EXPECT_THROW(PartitionBookView::fromTensor(torch::zeros({3}, torch::kFloat32)), std::invalid_argument);
    EXPECT_THROW(PartitionBookView::fromTensor(torch::zeros({2, 2}, torch::kInt64)), std::invalid_argument);
    EXPECT_THROW(PartitionBookView::fromRangeBounds(/*upperBounds=*/{}), std::invalid_argument);
    EXPECT_THROW(PartitionBookView::fromRangeBounds(/*upperBounds=*/{4, 3}), std::invalid_argument);
    EXPECT_THROW(PartitionBookView::fromRangeBounds(/*upperBounds=*/{-1, 4}), std::invalid_argument);
}

TEST(PartitionBookView, RangeBookWithAnEmptyFirstPartitionSkipsIt) {
    PartitionBookView book = PartitionBookView::fromRangeBounds(/*upperBounds=*/{0, 5, 9});
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/0), 1);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/4), 1);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/5), 2);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/8), 2);
    EXPECT_EQ(book.numNodes(), 9);
    EXPECT_THROW(book.partitionOf(/*globalNodeId=*/9), std::out_of_range);
}

TEST(PartitionBookView, RangeBookWithAnEmptyMiddlePartitionSkipsIt) {
    PartitionBookView book = PartitionBookView::fromRangeBounds(/*upperBounds=*/{5, 5, 10});
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/0), 0);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/4), 0);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/5), 2);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/9), 2);
    EXPECT_EQ(book.numNodes(), 10);
}

TEST(PartitionBookView, RangeBookWithAnEmptyLastPartitionNeverRoutesToIt) {
    PartitionBookView book = PartitionBookView::fromRangeBounds(/*upperBounds=*/{5, 10, 10});
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/0), 0);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/5), 1);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/9), 1);
    EXPECT_EQ(book.numNodes(), 10);
    EXPECT_THROW(book.partitionOf(/*globalNodeId=*/10), std::out_of_range);
}

TEST(PartitionBookView, RangeBookWithAdjacentEmptyPartitionsSkipsAllOfThem) {
    PartitionBookView book = PartitionBookView::fromRangeBounds(/*upperBounds=*/{0, 0, 3, 3, 3, 7, 7});
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/0), 2);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/2), 2);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/3), 5);
    EXPECT_EQ(book.partitionOf(/*globalNodeId=*/6), 5);
    EXPECT_EQ(book.numNodes(), 7);
}

TEST(RouteByPartition, MatchesGroupHopSrcsOrder) {
    constexpr int32_t kNumPartitions = 3;
    constexpr int32_t kOwnPartition = 1;
    PartitionBookView book = makeModuloBook(/*numNodes=*/8, /*numPartitions=*/kNumPartitions);
    const std::vector<int64_t> ids = {5, 0, 7, 2, 4, 3};
    std::vector<RoutedIds> routed = routeByPartition(ids.data(),
                                                     static_cast<int64_t>(ids.size()),
                                                     book,
                                                     /*ownPartitionIndex=*/kOwnPartition,
                                                     /*numPartitions=*/kNumPartitions);
    ASSERT_EQ(routed.size(), 3u);
    EXPECT_EQ(routed[0].partitionIndex, 1);
    EXPECT_EQ(routed[0].ids, (std::vector<int64_t>{7, 4}));
    EXPECT_EQ(routed[0].positions, (std::vector<int64_t>{2, 4}));
    EXPECT_EQ(routed[1].partitionIndex, 2);
    EXPECT_EQ(routed[1].ids, (std::vector<int64_t>{5, 2}));
    EXPECT_EQ(routed[1].positions, (std::vector<int64_t>{0, 3}));
    EXPECT_EQ(routed[2].partitionIndex, 0);
    EXPECT_EQ(routed[2].ids, (std::vector<int64_t>{0, 3}));
    EXPECT_EQ(routed[2].positions, (std::vector<int64_t>{1, 5}));
}

TEST(RouteByPartition, OmitsPartitionsWithNoIds) {
    PartitionBookView book = makeModuloBook(/*numNodes=*/6, /*numPartitions=*/3);
    const std::vector<int64_t> ids = {2, 5};
    std::vector<RoutedIds> routed = routeByPartition(ids.data(),
                                                     static_cast<int64_t>(ids.size()),
                                                     book,
                                                     /*ownPartitionIndex=*/0,
                                                     /*numPartitions=*/3);
    ASSERT_EQ(routed.size(), 1u);
    EXPECT_EQ(routed[0].partitionIndex, 2);
}

TEST(RouteByPartition, EmptyInputRoutesNothing) {
    PartitionBookView book = makeModuloBook(/*numNodes=*/6, /*numPartitions=*/3);
    std::vector<RoutedIds> routed =
        routeByPartition(/*ids=*/nullptr, /*count=*/0, book, /*ownPartitionIndex=*/0, /*numPartitions=*/3);
    EXPECT_TRUE(routed.empty());
}

TEST(RouteByPartition, ThrowsForUnknownIdsAndOwnersBeyondThePartitionCount) {
    PartitionBookView book = makeModuloBook(/*numNodes=*/6, /*numPartitions=*/3);
    const std::vector<int64_t> unknownId = {6};
    EXPECT_THROW(routeByPartition(unknownId.data(), /*count=*/1, book, /*ownPartitionIndex=*/0, /*numPartitions=*/3),
                 std::out_of_range);
    const std::vector<int64_t> knownId = {2};
    EXPECT_THROW(routeByPartition(knownId.data(), /*count=*/1, book, /*ownPartitionIndex=*/0, /*numPartitions=*/2),
                 std::out_of_range);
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
    std::vector<PartialRowsView> partials = {makePartial(positionsA, countsA, neighborsA, &edgeIdsA),
                                             makePartial(positionsB, countsB, neighborsB, &edgeIdsB)};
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
    std::vector<PartialRowsView> duplicates = {makePartial(duplicatePositions, twoCounts, noNeighbors, nullptr)};
    EXPECT_THROW(stitchRows(/*totalIds=*/2, duplicates, /*withEdgeIds=*/false), std::invalid_argument);

    const std::vector<int64_t> gapPositions = {0};
    const std::vector<int64_t> oneCount = {0};
    std::vector<PartialRowsView> gap = {makePartial(gapPositions, oneCount, noNeighbors, nullptr)};
    EXPECT_THROW(stitchRows(/*totalIds=*/2, gap, /*withEdgeIds=*/false), std::invalid_argument);
}

TEST(StitchRows, RejectsBadPartials) {
    const std::vector<int64_t> noNeighbors = {};
    const std::vector<int64_t> outOfRangePositions = {2};
    const std::vector<int64_t> oneCount = {0};
    std::vector<PartialRowsView> outOfRange = {makePartial(outOfRangePositions, oneCount, noNeighbors, nullptr)};
    EXPECT_THROW(stitchRows(/*totalIds=*/2, outOfRange, /*withEdgeIds=*/false), std::invalid_argument);

    const std::vector<int64_t> positions = {0};
    const std::vector<int64_t> countOfTwo = {2};
    const std::vector<int64_t> oneNeighbor = {7};
    std::vector<PartialRowsView> badSum = {makePartial(positions, countOfTwo, oneNeighbor, nullptr)};
    EXPECT_THROW(stitchRows(/*totalIds=*/1, badSum, /*withEdgeIds=*/false), std::invalid_argument);

    const std::vector<int64_t> countOfOne = {1};
    std::vector<PartialRowsView> missingEdgeIds = {makePartial(positions, countOfOne, oneNeighbor, nullptr)};
    EXPECT_THROW(stitchRows(/*totalIds=*/1, missingEdgeIds, /*withEdgeIds=*/true), std::invalid_argument);
}

TEST(StitchRows, WithoutEdgeIdsReturnsNullopt) {
    const std::vector<int64_t> positions = {0};
    const std::vector<int64_t> counts = {1};
    const std::vector<int64_t> neighbors = {7};
    std::vector<PartialRowsView> partials = {makePartial(positions, counts, neighbors, nullptr)};
    FetchRows rows = stitchRows(/*totalIds=*/1, partials, /*withEdgeIds=*/false);
    EXPECT_EQ(toVector(rows.neighbors), (std::vector<int64_t>{7}));
    EXPECT_FALSE(rows.edgeIds.has_value());
}

TEST(StitchRows, ZeroIdsGiveEmptyTensors) {
    FetchRows rows = stitchRows(/*totalIds=*/0, /*partials=*/{}, /*withEdgeIds=*/true);
    EXPECT_EQ(rows.counts.numel(), 0);
    EXPECT_EQ(rows.neighbors.numel(), 0);
    EXPECT_EQ(rows.counts.scalar_type(), torch::kInt64);
    EXPECT_EQ(rows.neighbors.scalar_type(), torch::kInt64);
    ASSERT_TRUE(rows.edgeIds.has_value());
    EXPECT_EQ(rows.edgeIds->numel(), 0);
    EXPECT_EQ(rows.edgeIds->scalar_type(), torch::kInt64);
}
