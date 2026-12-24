#include <gtest/gtest.h>

#include "distributed/partition_routing.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace gigl::distributed;

namespace {

PartitionBookView makeRangeBook(const std::vector<int64_t>& upperBounds) {
    return PartitionBookView(torch::tensor(upperBounds, torch::kInt64));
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
