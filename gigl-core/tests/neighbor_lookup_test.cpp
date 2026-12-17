#include <gtest/gtest.h>
#include "sampling/neighbor_lookup.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

using gigl::lookupNeighbors;
using gigl::makeRegisteredCsr;
using gigl::registerCsr;
using gigl::RegisteredCsr;
using gigl::setRandomSeed;
using gigl::unregisterCsr;

namespace {

// A small CSR with global ids starting at 100 (compressedIdOffset = 100):
//   row 0 (id 100): neighbors 10, 11, 12   edge ids 0, 1, 2
//   row 1 (id 101): no neighbors
//   row 2 (id 102): neighbor  20           edge id  3
//   row 3 (id 103): neighbors 30, 31       edge ids 4, 5
constexpr int64_t kOffset = 100;

torch::Tensor smallIndptr() {
    return torch::tensor(std::vector<int64_t>{0, 3, 3, 4, 6}, torch::kLong);
}

torch::Tensor smallIndices(torch::ScalarType dtype) {
    return torch::tensor(std::vector<int64_t>{10, 11, 12, 20, 30, 31}, torch::kLong).to(dtype);
}

torch::Tensor smallEdgeIds() {
    return torch::tensor(std::vector<int64_t>{0, 1, 2, 3, 4, 5}, torch::kLong);
}

RegisteredCsr smallCsr(bool withEdge,
                       torch::ScalarType indexDtype = torch::kLong,
                       torch::ScalarType indptrDtype = torch::kLong) {
    return RegisteredCsr{smallIndptr().to(indptrDtype),
                         smallIndices(indexDtype),
                         smallEdgeIds(),
                         /*edgeWeights=*/std::nullopt,
                         kOffset,
                         withEdge};
}

torch::Tensor ids(const std::vector<int64_t>& values) {
    return torch::tensor(values, torch::kLong);
}

std::vector<int64_t> toVector(const torch::Tensor& tensor) {
    const torch::Tensor contiguous = tensor.contiguous();
    return std::vector<int64_t>(contiguous.data_ptr<int64_t>(), contiguous.data_ptr<int64_t>() + contiguous.numel());
}

using Vec = std::vector<int64_t>;

// Registrations are process-global, so each test uses its own sampler id.
constexpr int64_t kSamplerForRoundTrip = 9001;
constexpr int64_t kSamplerForReplace = 9002;
constexpr int64_t kSamplerForUnregisterA = 9003;
constexpr int64_t kSamplerForUnregisterB = 9004;
constexpr int64_t kSamplerForValidation = 9005;

} // namespace

TEST(NeighborLookupTest, ShortRowsAreCopiedInStoredOrderWithEdgeIds) {
    const RegisteredCsr csr = smallCsr(/*withEdge=*/true);

    // Ids are out of row order on purpose; the reply follows the request order.
    auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({103, 100, 101, 102}), /*reqNum=*/10);

    EXPECT_EQ(toVector(neighbors), (Vec{30, 31, 10, 11, 12, 20}));
    EXPECT_EQ(toVector(counts), (Vec{2, 3, 0, 1}));
    ASSERT_TRUE(edgeIds.has_value());
    EXPECT_EQ(toVector(*edgeIds), (Vec{4, 5, 0, 1, 2, 3}));
}

TEST(NeighborLookupTest, RowsAreCappedAtReqNumWhenReqNumEqualsDegree) {
    const RegisteredCsr csr = smallCsr(/*withEdge=*/false);

    // reqNum == degree must copy the row in stored order, not sample it.
    auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({100}), /*reqNum=*/3);

    EXPECT_EQ(toVector(neighbors), (Vec{10, 11, 12}));
    EXPECT_EQ(toVector(counts), (Vec{3}));
    EXPECT_FALSE(edgeIds.has_value());
}

TEST(NeighborLookupTest, IdsOutsideThePartitionHaveNoNeighbors) {
    const RegisteredCsr csr = smallCsr(/*withEdge=*/true);

    // 99 is below the offset, 104 is one past the last row, and the max value must not overflow the row math.
    auto [neighbors, counts, edgeIds] =
        lookupNeighbors(csr, ids({99, 100, 104, std::numeric_limits<int64_t>::max() - 1, 0}), /*reqNum=*/10);

    EXPECT_EQ(toVector(counts), (Vec{0, 3, 0, 0, 0}));
    EXPECT_EQ(toVector(neighbors), (Vec{10, 11, 12}));
    ASSERT_TRUE(edgeIds.has_value());
    EXPECT_EQ(toVector(*edgeIds), (Vec{0, 1, 2}));
}

TEST(NeighborLookupTest, Int32IndicesAndRowPointersGiveTheSameReplyAsInt64) {
    const std::vector<int64_t> requested{100, 103, 101, 102};
    auto [neighbors64, counts64, edgeIds64] =
        lookupNeighbors(smallCsr(/*withEdge=*/true, /*indexDtype=*/torch::kLong), ids(requested), /*reqNum=*/10);

    for (const torch::ScalarType indexDtype : {torch::kLong, torch::kInt}) {
        for (const torch::ScalarType indptrDtype : {torch::kLong, torch::kInt}) {
            auto [neighbors, counts, edgeIds] =
                lookupNeighbors(smallCsr(/*withEdge=*/true, indexDtype, indptrDtype), ids(requested), /*reqNum=*/10);

            EXPECT_EQ(neighbors.scalar_type(), torch::kInt64);
            EXPECT_EQ(toVector(neighbors), toVector(neighbors64));
            EXPECT_EQ(toVector(counts), toVector(counts64));
            ASSERT_TRUE(edgeIds.has_value());
            EXPECT_EQ(toVector(*edgeIds), toVector(*edgeIds64));
        }
    }
}

TEST(NeighborLookupTest, NegativeOrHugeReqNumReturnsEveryNeighbor) {
    const RegisteredCsr csr = smallCsr(/*withEdge=*/false);

    for (const int64_t reqNum : {int64_t{-1}, int64_t{std::numeric_limits<int64_t>::max()}}) {
        auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({100, 103}), reqNum);
        EXPECT_EQ(toVector(neighbors), (Vec{10, 11, 12, 30, 31}));
        EXPECT_EQ(toVector(counts), (Vec{3, 2}));
    }
}

TEST(NeighborLookupTest, LongRowsAreSubSampledWithMatchingEdgeIds) {
    // One row of 50 neighbors where neighbor id = 1000 + position and edge id = 5000 + position.
    std::vector<int64_t> neighborValues;
    std::vector<int64_t> edgeIdValues;
    for (int64_t position = 0; position < 50; ++position) {
        neighborValues.push_back(1000 + position);
        edgeIdValues.push_back(5000 + position);
    }
    // The sub-sample path reads the row pointers for the degree, so cover both row-pointer widths.
    for (const torch::ScalarType indptrDtype : {torch::kLong, torch::kInt}) {
        const RegisteredCsr csr{torch::tensor(std::vector<int64_t>{0, 50}, torch::kLong).to(indptrDtype),
                                torch::tensor(neighborValues, torch::kLong),
                                torch::tensor(edgeIdValues, torch::kLong),
                                /*edgeWeights=*/std::nullopt,
                                /*compressedIdOffset=*/0,
                                /*withEdge=*/true};

        auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({0}), /*reqNum=*/8);

        EXPECT_EQ(toVector(counts), (Vec{8}));
        ASSERT_EQ(neighbors.numel(), 8);
        ASSERT_TRUE(edgeIds.has_value());
        const Vec sampledNeighbors = toVector(neighbors);
        const Vec sampledEdgeIds = toVector(*edgeIds);
        for (size_t i = 0; i < sampledNeighbors.size(); ++i) {
            EXPECT_GE(sampledNeighbors[i], 1000);
            EXPECT_LT(sampledNeighbors[i], 1050);
            // The edge id must come from the same position as the neighbor.
            EXPECT_EQ(sampledEdgeIds[i] - 5000, sampledNeighbors[i] - 1000);
        }
    }
}

TEST(NeighborLookupTest, SameSeedGivesSameSubSampleOnFreshThreads) {
    Vec neighborValues(200);
    for (int64_t position = 0; position < 200; ++position) {
        neighborValues[position] = position;
    }
    const RegisteredCsr csr{torch::tensor(std::vector<int64_t>{0, 200}, torch::kLong),
                            torch::tensor(neighborValues, torch::kLong),
                            /*edgeIds=*/std::nullopt,
                            /*edgeWeights=*/std::nullopt,
                            /*compressedIdOffset=*/0,
                            /*withEdge=*/false};

    // Each thread seeds its own generator the first time it sub-samples, so use a fresh thread per draw.
    auto drawOnFreshThread = [&](uint32_t seed) {
        setRandomSeed(seed);
        Vec drawn;
        std::thread worker([&] {
            auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({0}), /*reqNum=*/16);
            drawn = toVector(neighbors);
        });
        worker.join();
        return drawn;
    };

    const Vec first = drawOnFreshThread(7);
    const Vec second = drawOnFreshThread(7);
    const Vec other = drawOnFreshThread(8);

    EXPECT_EQ(first.size(), 16u);
    EXPECT_EQ(first, second);
    EXPECT_NE(first, other);
}

TEST(NeighborLookupTest, EmptyIdsGiveEmptyReply) {
    auto [neighbors, counts, edgeIds] = lookupNeighbors(smallCsr(/*withEdge=*/true), ids({}), /*reqNum=*/5);

    EXPECT_EQ(neighbors.numel(), 0);
    EXPECT_EQ(counts.numel(), 0);
    ASSERT_TRUE(edgeIds.has_value());
    EXPECT_EQ(edgeIds->numel(), 0);
}

TEST(NeighborLookupTest, EdgeIdsAreRequiredOnlyWhenTheSampleIsNotEmpty) {
    const RegisteredCsr csr{smallIndptr(),
                            smallIndices(torch::kLong),
                            /*edgeIds=*/std::nullopt,
                            /*edgeWeights=*/std::nullopt,
                            kOffset,
                            /*withEdge=*/true};

    // Row 1 has no neighbors, so there is nothing to attach edge ids to: an empty tensor, not an error.
    auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({101}), /*reqNum=*/5);
    EXPECT_EQ(neighbors.numel(), 0);
    ASSERT_TRUE(edgeIds.has_value());
    EXPECT_EQ(edgeIds->numel(), 0);

    // A non-empty sample cannot honor withEdge without edge ids.
    EXPECT_THROW(lookupNeighbors(csr, ids({100}), /*reqNum=*/5), c10::Error);
}

TEST(NeighborLookupTest, RejectsMalformedIds) {
    const RegisteredCsr csr = smallCsr(/*withEdge=*/false);

    EXPECT_THROW(lookupNeighbors(csr, torch::tensor(std::vector<int32_t>{100}, torch::kInt), /*reqNum=*/1), c10::Error);
    EXPECT_THROW(lookupNeighbors(csr, torch::zeros({2, 2}, torch::kLong), /*reqNum=*/1), c10::Error);
}

TEST(NeighborLookupTest, RegisteredCsrIsFoundByEdgeTypeAndRemovedBySampler) {
    registerCsr(kSamplerForRoundTrip,
                "follows",
                smallIndptr(),
                smallIndices(torch::kLong),
                smallEdgeIds(),
                /*edgeWeights=*/std::nullopt,
                kOffset,
                /*withEdge=*/true);
    // Same sampler, other edge type, other topology: neighbors shifted by 1000.
    registerCsr(kSamplerForRoundTrip,
                "blocks",
                smallIndptr(),
                smallIndices(torch::kLong) + 1000,
                /*edgeIds=*/std::nullopt,
                /*edgeWeights=*/std::nullopt,
                kOffset,
                /*withEdge=*/false);
    registerCsr(kSamplerForUnregisterA,
                "follows",
                smallIndptr(),
                smallIndices(torch::kLong),
                /*edgeIds=*/std::nullopt,
                /*edgeWeights=*/std::nullopt,
                kOffset,
                /*withEdge=*/false);

    auto [followsNeighbors, followsCounts, followsEdgeIds] =
        lookupNeighbors(kSamplerForRoundTrip, "follows", ids({103}), /*reqNum=*/5);
    EXPECT_EQ(toVector(followsNeighbors), (Vec{30, 31}));
    ASSERT_TRUE(followsEdgeIds.has_value());
    EXPECT_EQ(toVector(*followsEdgeIds), (Vec{4, 5}));

    auto [blocksNeighbors, blocksCounts, blocksEdgeIds] =
        lookupNeighbors(kSamplerForRoundTrip, "blocks", ids({103}), /*reqNum=*/5);
    EXPECT_EQ(toVector(blocksNeighbors), (Vec{1030, 1031}));
    EXPECT_FALSE(blocksEdgeIds.has_value());

    // Unregistering one sampler drops all its edge types and leaves other samplers alone.
    unregisterCsr(kSamplerForRoundTrip);
    EXPECT_THROW(lookupNeighbors(kSamplerForRoundTrip, "follows", ids({103}), /*reqNum=*/5), c10::Error);
    EXPECT_THROW(lookupNeighbors(kSamplerForRoundTrip, "blocks", ids({103}), /*reqNum=*/5), c10::Error);
    auto [survivorNeighbors, survivorCounts, survivorEdgeIds] =
        lookupNeighbors(kSamplerForUnregisterA, "follows", ids({103}), /*reqNum=*/5);
    EXPECT_EQ(toVector(survivorNeighbors), (Vec{30, 31}));

    unregisterCsr(kSamplerForUnregisterA);
}

TEST(NeighborLookupTest, UnknownSamplerOrEdgeTypeRaises) {
    registerCsr(kSamplerForUnregisterB,
                "follows",
                smallIndptr(),
                smallIndices(torch::kLong),
                /*edgeIds=*/std::nullopt,
                /*edgeWeights=*/std::nullopt,
                kOffset,
                /*withEdge=*/false);

    EXPECT_THROW(lookupNeighbors(kSamplerForUnregisterB, "missing", ids({100}), /*reqNum=*/1), c10::Error);
    EXPECT_THROW(lookupNeighbors(kSamplerForUnregisterB + 1000, "follows", ids({100}), /*reqNum=*/1), c10::Error);

    unregisterCsr(kSamplerForUnregisterB);
}

TEST(NeighborLookupTest, RegisteringAgainReplacesAndKeepsInFlightTensorsAlive) {
    registerCsr(kSamplerForReplace,
                "follows",
                smallIndptr(),
                smallIndices(torch::kLong),
                /*edgeIds=*/std::nullopt,
                /*edgeWeights=*/std::nullopt,
                kOffset,
                /*withEdge=*/false);
    // Same key, different offset and neighbors.
    registerCsr(kSamplerForReplace,
                "follows",
                smallIndptr(),
                smallIndices(torch::kLong) + 500,
                /*edgeIds=*/std::nullopt,
                /*edgeWeights=*/std::nullopt,
                /*compressedIdOffset=*/0,
                /*withEdge=*/false);

    auto [neighbors, counts, edgeIds] = lookupNeighbors(kSamplerForReplace, "follows", ids({3, 100}), /*reqNum=*/5);

    // Under the new registration id 3 is row 3, and id 100 is outside the four rows.
    EXPECT_EQ(toVector(counts), (Vec{2, 0}));
    EXPECT_EQ(toVector(neighbors), (Vec{530, 531}));

    unregisterCsr(kSamplerForReplace);
}

TEST(NeighborLookupTest, RegisterCsrRejectsInvalidInputs) {
    const torch::Tensor indices = smallIndices(torch::kLong);
    const std::string edgeType = "follows";

    // indptr must be int32 or int64.
    EXPECT_THROW(registerCsr(kSamplerForValidation,
                             edgeType,
                             smallIndptr().to(torch::kFloat),
                             indices,
                             /*edgeIds=*/std::nullopt,
                             /*edgeWeights=*/std::nullopt,
                             /*compressedIdOffset=*/0,
                             /*withEdge=*/false),
                 c10::Error);
    EXPECT_NO_THROW(registerCsr(kSamplerForValidation,
                                edgeType,
                                smallIndptr().to(torch::kInt),
                                indices,
                                /*edgeIds=*/std::nullopt,
                                /*edgeWeights=*/std::nullopt,
                                /*compressedIdOffset=*/0,
                                /*withEdge=*/false));
    unregisterCsr(kSamplerForValidation);
    // indptr must start at 0.
    EXPECT_THROW(registerCsr(kSamplerForValidation,
                             edgeType,
                             torch::tensor(std::vector<int64_t>{1, 3, 3, 4, 6}, torch::kLong),
                             indices,
                             /*edgeIds=*/std::nullopt,
                             /*edgeWeights=*/std::nullopt,
                             /*compressedIdOffset=*/0,
                             /*withEdge=*/false),
                 c10::Error);
    // indptr must not end past the indices.
    EXPECT_THROW(registerCsr(kSamplerForValidation,
                             edgeType,
                             torch::tensor(std::vector<int64_t>{0, 3, 3, 4, 7}, torch::kLong),
                             indices,
                             /*edgeIds=*/std::nullopt,
                             /*edgeWeights=*/std::nullopt,
                             /*compressedIdOffset=*/0,
                             /*withEdge=*/false),
                 c10::Error);
    // indices must be int32 or int64.
    EXPECT_THROW(registerCsr(kSamplerForValidation,
                             edgeType,
                             smallIndptr(),
                             indices.to(torch::kFloat),
                             /*edgeIds=*/std::nullopt,
                             /*edgeWeights=*/std::nullopt,
                             /*compressedIdOffset=*/0,
                             /*withEdge=*/false),
                 c10::Error);
    // edge ids must be int64 and as long as indices.
    EXPECT_THROW(registerCsr(kSamplerForValidation,
                             edgeType,
                             smallIndptr(),
                             indices,
                             smallEdgeIds().to(torch::kInt),
                             /*edgeWeights=*/std::nullopt,
                             /*compressedIdOffset=*/0,
                             /*withEdge=*/true),
                 c10::Error);
    EXPECT_THROW(registerCsr(kSamplerForValidation,
                             edgeType,
                             smallIndptr(),
                             indices,
                             smallEdgeIds().slice(0, 0, 4),
                             /*edgeWeights=*/std::nullopt,
                             /*compressedIdOffset=*/0,
                             /*withEdge=*/true),
                 c10::Error);

    // None of the failed calls registered anything.
    EXPECT_THROW(lookupNeighbors(kSamplerForValidation, edgeType, ids({100}), /*reqNum=*/1), c10::Error);
}

TEST(NeighborLookupTest, EmptyEdgeIdTensorCountsAsNoEdgeIds) {
    registerCsr(kSamplerForValidation,
                "follows",
                smallIndptr(),
                smallIndices(torch::kLong),
                torch::empty({0}, torch::kLong),
                /*edgeWeights=*/std::nullopt,
                kOffset,
                /*withEdge=*/true);

    // Same as registering without edge ids: a non-empty sample with withEdge raises.
    EXPECT_THROW(lookupNeighbors(kSamplerForValidation, "follows", ids({100}), /*reqNum=*/1), c10::Error);

    unregisterCsr(kSamplerForValidation);
}

// A CSR with one row of `degree` neighbors (neighbor id = 1000 + position, edge id = 5000 + position) and the given
// per-edge weights.
RegisteredCsr weightedRowCsr(const std::vector<float>& weights) {
    const int64_t degree = static_cast<int64_t>(weights.size());
    Vec neighborValues;
    Vec edgeIdValues;
    for (int64_t position = 0; position < degree; ++position) {
        neighborValues.push_back(1000 + position);
        edgeIdValues.push_back(5000 + position);
    }
    const torch::Tensor indptr = torch::tensor(Vec{0, degree}, torch::kLong);
    return RegisteredCsr{indptr,
                         torch::tensor(neighborValues, torch::kLong),
                         torch::tensor(edgeIdValues, torch::kLong),
                         gigl::cumulativeRowWeights(indptr, torch::tensor(weights, torch::kFloat)),
                         /*compressedIdOffset=*/0,
                         /*withEdge=*/true};
}

TEST(NeighborLookupTest, WeightedRowsWithAtMostReqNumNeighborsAreCopiedInOrderIncludingZeroWeights) {
    const RegisteredCsr csr = weightedRowCsr({0.0f, 2.0f, 0.0f});

    for (const int64_t reqNum : {int64_t{3}, int64_t{10}}) {
        auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({0}), reqNum);

        EXPECT_EQ(toVector(neighbors), (Vec{1000, 1001, 1002}));
        EXPECT_EQ(toVector(counts), (Vec{3}));
        ASSERT_TRUE(edgeIds.has_value());
        EXPECT_EQ(toVector(*edgeIds), (Vec{5000, 5001, 5002}));
    }
}

TEST(NeighborLookupTest, ZeroWeightEdgeIsNeverDrawnFromALongRow) {
    const RegisteredCsr csr = weightedRowCsr({1.0f, 0.0f, 1.0f, 1.0f});

    for (int trial = 0; trial < 500; ++trial) {
        auto [trialNeighbors, trialCounts, trialEdgeIds] = lookupNeighbors(csr, ids({0}), /*reqNum=*/3);
        ASSERT_EQ(trialNeighbors.numel(), 3);
        for (const int64_t neighbor : toVector(trialNeighbors)) {
            EXPECT_NE(neighbor, 1001);
        }
    }
}

TEST(NeighborLookupTest, WeightedDrawCountsFollowTheWeights) {
    const RegisteredCsr csr = weightedRowCsr({1.0f, 3.0f, 0.5f});

    // reqNum 2 < degree 3, so each request is two weighted draws; 5,000 requests make 10,000 draws.
    int64_t heavyCount = 0;
    int64_t lightCount = 0;
    for (int trial = 0; trial < 5000; ++trial) {
        auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({0}), /*reqNum=*/2);
        for (const int64_t neighbor : toVector(neighbors)) {
            if (neighbor == 1001) {
                ++heavyCount;
            } else if (neighbor == 1000) {
                ++lightCount;
            }
        }
    }
    // Weights 1 : 3 : 0.5 give probabilities 2/9, 6/9 and 1/9 of the 10,000 draws.
    EXPECT_NEAR(static_cast<double>(heavyCount) / 10000.0, 6.0 / 9.0, 0.03);
    EXPECT_NEAR(static_cast<double>(lightCount) / 10000.0, 2.0 / 9.0, 0.03);
}

TEST(NeighborLookupTest, WeightedDrawsCarryMatchingEdgeIds) {
    const RegisteredCsr csr = weightedRowCsr({1.0f, 2.0f, 3.0f, 4.0f, 5.0f});

    auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({0}), /*reqNum=*/4);

    ASSERT_TRUE(edgeIds.has_value());
    const Vec sampledNeighbors = toVector(neighbors);
    const Vec sampledEdgeIds = toVector(*edgeIds);
    ASSERT_EQ(sampledNeighbors.size(), 4u);
    for (size_t i = 0; i < sampledNeighbors.size(); ++i) {
        EXPECT_EQ(sampledEdgeIds[i] - 5000, sampledNeighbors[i] - 1000);
    }
}

TEST(NeighborLookupTest, SameSeedGivesSameWeightedSubSampleOnFreshThreads) {
    std::vector<float> weights(200);
    for (size_t position = 0; position < weights.size(); ++position) {
        weights[position] = 1.0f + static_cast<float>(position);
    }
    const RegisteredCsr csr = weightedRowCsr(weights);

    auto drawOnFreshThread = [&](uint32_t seed) {
        setRandomSeed(seed);
        Vec drawn;
        std::thread worker([&] {
            auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({0}), /*reqNum=*/16);
            drawn = toVector(neighbors);
        });
        worker.join();
        return drawn;
    };

    const Vec first = drawOnFreshThread(7);
    const Vec second = drawOnFreshThread(7);
    const Vec other = drawOnFreshThread(8);

    EXPECT_EQ(first.size(), 16u);
    EXPECT_EQ(first, second);
    EXPECT_NE(first, other);
}

TEST(NeighborLookupTest, WeightsAndEdgeIdsLineUpOnSeveralOffsetRowsOfEveryIndexWidth) {
    // The small CSR has 4 rows at kOffset with degrees 3, 0, 1 and 2. The long rows (3 and 2) each get their zero
    // weight at a different position. Row 0's zero weight is its middle neighbor (11, edge id 1); row 3's is its last
    // neighbor (31, edge id 5).
    const torch::Tensor weights = torch::tensor(std::vector<float>{1.0f, 0.0f, 2.0f, 5.0f, 3.0f, 0.0f}, torch::kFloat);

    for (const torch::ScalarType indexDtype : {torch::kLong, torch::kInt}) {
        for (const torch::ScalarType indptrDtype : {torch::kLong, torch::kInt}) {
            const torch::Tensor indptr = smallIndptr().to(indptrDtype);
            const RegisteredCsr csr{indptr,
                                    smallIndices(indexDtype),
                                    smallEdgeIds(),
                                    gigl::cumulativeRowWeights(indptr, weights),
                                    kOffset,
                                    /*withEdge=*/true};

            // reqNum 1 is below the degree of rows 0 and 3, so both are sampled by weight, not copied.
            for (int trial = 0; trial < 300; ++trial) {
                auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({100, 103}), /*reqNum=*/1);

                EXPECT_EQ(toVector(counts), (Vec{1, 1}));
                ASSERT_TRUE(edgeIds.has_value());
                const Vec sampledNeighbors = toVector(neighbors);
                const Vec sampledEdgeIds = toVector(*edgeIds);
                ASSERT_EQ(sampledNeighbors.size(), 2u);
                EXPECT_NE(sampledNeighbors[0], 11);
                EXPECT_NE(sampledNeighbors[1], 31);
                // Neighbors 10, 11, 12 have edge ids 0, 1, 2 and 30, 31 have 4, 5, so the ids differ by a fixed amount.
                EXPECT_EQ(sampledEdgeIds[0], sampledNeighbors[0] - 10);
                EXPECT_EQ(sampledEdgeIds[1], sampledNeighbors[1] - 26);
            }

            // An id below the offset is outside the partition's rows.
            auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, ids({kOffset - 1}), /*reqNum=*/1);
            EXPECT_EQ(toVector(counts), (Vec{0}));
            EXPECT_EQ(neighbors.numel(), 0);
        }
    }
}

TEST(NeighborLookupTest, RegisterCsrRejectsInvalidEdgeWeights) {
    const torch::Tensor indices = smallIndices(torch::kLong);
    const std::string edgeType = "follows";
    const torch::Tensor goodWeights = torch::ones({6}, torch::kFloat);

    // Weights must be float32.
    EXPECT_THROW(registerCsr(kSamplerForValidation,
                             edgeType,
                             smallIndptr(),
                             indices,
                             /*edgeIds=*/std::nullopt,
                             goodWeights.to(torch::kDouble),
                             /*compressedIdOffset=*/0,
                             /*withEdge=*/false),
                 c10::Error);
    // Weights must be as long as indices.
    EXPECT_THROW(registerCsr(kSamplerForValidation,
                             edgeType,
                             smallIndptr(),
                             indices,
                             /*edgeIds=*/std::nullopt,
                             goodWeights.slice(0, 0, 4),
                             /*compressedIdOffset=*/0,
                             /*withEdge=*/false),
                 c10::Error);
    // Weights must be on the CPU.
    EXPECT_THROW(registerCsr(kSamplerForValidation,
                             edgeType,
                             smallIndptr(),
                             indices,
                             /*edgeIds=*/std::nullopt,
                             goodWeights.to(torch::Device(torch::kMeta)),
                             /*compressedIdOffset=*/0,
                             /*withEdge=*/false),
                 c10::Error);

    // Weights must be finite and non-negative.
    for (const float badWeight :
         {-1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        torch::Tensor badWeights = goodWeights.clone();
        badWeights[4] = badWeight;
        EXPECT_THROW(registerCsr(kSamplerForValidation,
                                 edgeType,
                                 smallIndptr(),
                                 indices,
                                 /*edgeIds=*/std::nullopt,
                                 badWeights,
                                 /*compressedIdOffset=*/0,
                                 /*withEdge=*/false),
                     c10::Error);
    }
    // A row of two or more edges (row 3 holds edges 4 and 5) must not have weights that sum to zero.
    torch::Tensor zeroRowWeights = goodWeights.clone();
    zeroRowWeights[4] = 0.0f;
    zeroRowWeights[5] = 0.0f;
    EXPECT_THROW(registerCsr(kSamplerForValidation,
                             edgeType,
                             smallIndptr(),
                             indices,
                             /*edgeIds=*/std::nullopt,
                             zeroRowWeights,
                             /*compressedIdOffset=*/0,
                             /*withEdge=*/false),
                 c10::Error);
    // A row's weights must not sum past the float32 range.
    torch::Tensor overflowWeights = goodWeights.clone();
    overflowWeights[4] = std::numeric_limits<float>::max();
    overflowWeights[5] = std::numeric_limits<float>::max();
    EXPECT_THROW(registerCsr(kSamplerForValidation,
                             edgeType,
                             smallIndptr(),
                             indices,
                             /*edgeIds=*/std::nullopt,
                             overflowWeights,
                             /*compressedIdOffset=*/0,
                             /*withEdge=*/false),
                 c10::Error);

    // None of the failed calls registered anything.
    EXPECT_THROW(lookupNeighbors(kSamplerForValidation, edgeType, ids({100}), /*reqNum=*/1), c10::Error);

    EXPECT_NO_THROW(registerCsr(kSamplerForValidation,
                                edgeType,
                                smallIndptr(),
                                indices,
                                /*edgeIds=*/std::nullopt,
                                goodWeights,
                                /*compressedIdOffset=*/0,
                                /*withEdge=*/false));
    unregisterCsr(kSamplerForValidation);

    // A one-edge row (row 2, edge 3) with zero weight is accepted: it is always copied, never drawn from.
    torch::Tensor zeroSingleEdgeWeights = goodWeights.clone();
    zeroSingleEdgeWeights[3] = 0.0f;
    EXPECT_NO_THROW(registerCsr(kSamplerForValidation,
                                edgeType,
                                smallIndptr(),
                                indices,
                                /*edgeIds=*/std::nullopt,
                                zeroSingleEdgeWeights,
                                /*compressedIdOffset=*/0,
                                /*withEdge=*/false));
    unregisterCsr(kSamplerForValidation);
}

TEST(NeighborLookupTest, MakeRegisteredCsrRejectsWhatRegisterCsrRejects) {
    const torch::Tensor indices = smallIndices(torch::kLong);

    const torch::Tensor indptrNotStartingAtZero = torch::tensor(std::vector<int64_t>{1, 3, 3, 4, 6}, torch::kLong);
    EXPECT_THROW(makeRegisteredCsr(indptrNotStartingAtZero,
                                   indices,
                                   /*edgeIds=*/std::nullopt,
                                   /*edgeWeights=*/std::nullopt,
                                   kOffset,
                                   /*withEdge=*/false),
                 c10::Error);

    const torch::Tensor indptrPastIndices = torch::tensor(std::vector<int64_t>{0, 3, 3, 4, 7}, torch::kLong);
    EXPECT_THROW(makeRegisteredCsr(indptrPastIndices,
                                   indices,
                                   /*edgeIds=*/std::nullopt,
                                   /*edgeWeights=*/std::nullopt,
                                   kOffset,
                                   /*withEdge=*/false),
                 c10::Error);

    const torch::Tensor shortEdgeIds = torch::tensor(std::vector<int64_t>{0, 1, 2}, torch::kLong);
    EXPECT_THROW(makeRegisteredCsr(smallIndptr(),
                                   indices,
                                   shortEdgeIds,
                                   /*edgeWeights=*/std::nullopt,
                                   kOffset,
                                   /*withEdge=*/true),
                 c10::Error);
}

TEST(NeighborLookupTest, MakeRegisteredCsrDropsEmptyEdgeIds) {
    const RegisteredCsr csr = makeRegisteredCsr(smallIndptr(),
                                                smallIndices(torch::kLong),
                                                torch::empty({0}, torch::kLong),
                                                /*edgeWeights=*/std::nullopt,
                                                kOffset,
                                                /*withEdge=*/false);

    EXPECT_FALSE(csr.edgeIds.has_value());
}

TEST(NeighborLookupTest, LookupOverAMadeCsrEqualsTheRegisteredLookup) {
    constexpr int64_t kSamplerForMadeCsr = 9006;
    const std::string edgeType = "made_csr_edge";
    registerCsr(kSamplerForMadeCsr,
                edgeType,
                smallIndptr(),
                smallIndices(torch::kLong),
                smallEdgeIds(),
                /*edgeWeights=*/std::nullopt,
                kOffset,
                /*withEdge=*/true);
    const RegisteredCsr madeCsr = makeRegisteredCsr(smallIndptr(),
                                                    smallIndices(torch::kLong),
                                                    smallEdgeIds(),
                                                    /*edgeWeights=*/std::nullopt,
                                                    kOffset,
                                                    /*withEdge=*/true);
    const torch::Tensor requestedIds = ids({103, 100, 101, 102});

    auto [madeNeighbors, madeCounts, madeEdgeIds] = lookupNeighbors(madeCsr, requestedIds, /*reqNum=*/10);
    auto [neighbors, counts, edgeIds] = lookupNeighbors(kSamplerForMadeCsr, edgeType, requestedIds, /*reqNum=*/10);
    unregisterCsr(kSamplerForMadeCsr);

    EXPECT_TRUE(torch::equal(madeNeighbors, neighbors));
    EXPECT_TRUE(torch::equal(madeCounts, counts));
    ASSERT_TRUE(madeEdgeIds.has_value());
    ASSERT_TRUE(edgeIds.has_value());
    EXPECT_TRUE(torch::equal(*madeEdgeIds, *edgeIds));
}
