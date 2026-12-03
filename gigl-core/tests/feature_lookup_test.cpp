#include <gtest/gtest.h>
#include "sampling/feature_lookup.h"

#include <atomic>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using gigl::lookupFeatureRows;
using gigl::makeFeatureRows;
using gigl::RegisteredFeatureRows;
using gigl::registerFeatureRows;
using gigl::unregisterFeatureRows;

namespace {

using Vec = std::vector<int64_t>;
using Tensors = std::vector<torch::Tensor>;
using Mappings = std::vector<std::optional<torch::Tensor>>;
using Offsets = std::vector<std::optional<int64_t>>;

constexpr int64_t kNumEntities = 5;

// A fused layout of five entities, laid out like FusedFeatureStore.cpu_get serves them:
//   bytes  0-15  two int64 labels   {10 * row, 10 * row + 1}
//   bytes 16-27  three float32      {row + 0.5, row + 1.5, row + 2.5}
//   bytes 28-29  two uint8 sidecar  {100 + row, 101 + row}
//   bytes 30-31  zero padding
constexpr int64_t kLabelBegin = 0;
constexpr int64_t kRawBegin = 16;
constexpr int64_t kSidecarBegin = 28;
constexpr int64_t kPaddingBegin = 30;
constexpr int64_t kServedRowBytes = 32;

torch::Tensor labelValues() {
    return torch::tensor(Vec{0, 1, 10, 11, 20, 21, 30, 31, 40, 41}, torch::kLong).reshape({kNumEntities, 2});
}

torch::Tensor rawValues() {
    std::vector<float> values;
    for (int64_t row = 0; row < kNumEntities; ++row) {
        for (int64_t column = 0; column < 3; ++column) {
            values.push_back(static_cast<float>(row) + 0.5F + static_cast<float>(column));
        }
    }
    return torch::tensor(values, torch::kFloat).reshape({kNumEntities, 3});
}

torch::Tensor sidecarValues() {
    std::vector<int64_t> values;
    for (int64_t row = 0; row < kNumEntities; ++row) {
        values.push_back(100 + row);
        values.push_back(101 + row);
    }
    return torch::tensor(values, torch::kLong).to(torch::kUInt8).reshape({kNumEntities, 2});
}

// id -> row for the fused layout: not the identity, so a lookup that ignores the mapping fails.
torch::Tensor permutation() {
    return torch::tensor(Vec{3, 0, 4, 1, 2}, torch::kLong);
}

RegisteredFeatureRows fusedRows(const torch::Tensor& idToRow) {
    return makeFeatureRows({labelValues(), rawValues(), sidecarValues()},
                           {idToRow, idToRow, idToRow},
                           {std::nullopt, std::nullopt, std::nullopt},
                           {kLabelBegin, kRawBegin, kSidecarBegin},
                           kServedRowBytes);
}

torch::Tensor ids(const std::vector<int64_t>& values) {
    return torch::tensor(values, torch::kLong);
}

// Bytes [begin, end) of every served row, reinterpreted as `dtype`: [numRows, (end - begin) / element size].
torch::Tensor columnsAs(const torch::Tensor& served, int64_t begin, int64_t end, torch::ScalarType dtype) {
    return served.slice(1, begin, end).contiguous().view(dtype);
}

// Compares every byte of two served-row tensors.
void expectSameBytes(const torch::Tensor& actual, const torch::Tensor& expected) {
    ASSERT_EQ(actual.scalar_type(), torch::kUInt8);
    ASSERT_EQ(actual.sizes(), expected.sizes());
    EXPECT_TRUE(torch::equal(actual, expected));
}

// A one-store layout of a [rows, columns] float32 matrix filled with `fill`, for the registry tests.
Tensors filledStore(float fill) {
    return {torch::full({4, 2}, fill, torch::kFloat)};
}

// Registrations are process-global, so each test uses its own lookup id.
constexpr int64_t kLookupForRoundTrip = 7001;
constexpr int64_t kLookupForReplace = 7002;
constexpr int64_t kLookupForUnregisterA = 7003;
constexpr int64_t kLookupForUnregisterB = 7004;
constexpr int64_t kLookupForValidation = 7005;
constexpr int64_t kLookupForConcurrency = 7006;

} // namespace

TEST(FeatureLookupTest, FusedRowsHoldLabelsRawSidecarAndZeroPaddingInRequestOrder) {
    const RegisteredFeatureRows rows = fusedRows(permutation());

    // Ids are out of order and one repeats; row = permutation[id], so id 0 -> row 3, id 4 -> row 2, id 2 -> row 4.
    const Vec requested{4, 0, 2, 0};
    const Vec expectedRows{2, 3, 4, 3};
    const torch::Tensor served = lookupFeatureRows(rows, ids(requested));

    ASSERT_EQ(served.sizes(), (c10::IntArrayRef{4, kServedRowBytes}));
    ASSERT_EQ(served.scalar_type(), torch::kUInt8);
    const torch::Tensor rowIndex = ids(expectedRows);
    EXPECT_TRUE(
        torch::equal(columnsAs(served, kLabelBegin, kRawBegin, torch::kLong), labelValues().index_select(0, rowIndex)));
    EXPECT_TRUE(torch::equal(columnsAs(served, kRawBegin, kSidecarBegin, torch::kFloat),
                             rawValues().index_select(0, rowIndex)));
    EXPECT_TRUE(torch::equal(served.slice(1, kSidecarBegin, kPaddingBegin), sidecarValues().index_select(0, rowIndex)));
    // The output is uninitialized memory, so the padding is only zero if the kernel wrote it.
    EXPECT_TRUE(torch::equal(served.slice(1, kPaddingBegin, kServedRowBytes), torch::zeros({4, 2}, torch::kUInt8)));
}

TEST(FeatureLookupTest, ExactBytesOfOneFusedRow) {
    const torch::Tensor served = lookupFeatureRows(fusedRows(permutation()), ids({1}));

    // id 1 -> row 0: labels {0, 1}, raw {0.5, 1.5, 2.5}, sidecar {100, 101}.
    const torch::Tensor expectedRow =
        torch::cat({torch::tensor(Vec{0, 1}, torch::kLong).view(torch::kUInt8),
                    torch::tensor(std::vector<float>{0.5F, 1.5F, 2.5F}).view(torch::kUInt8),
                    torch::tensor(Vec{100, 101}, torch::kLong).to(torch::kUInt8),
                    torch::zeros({2}, torch::kUInt8)})
            .unsqueeze(0);
    expectSameBytes(served, expectedRow);
}

TEST(FeatureLookupTest, IdToRowMappingOffsetAndIdentityEachSelectTheRow) {
    const torch::Tensor values = rawValues();
    const int64_t servedBytes = 12;

    // A tensor mapping: id -> permutation[id].
    const RegisteredFeatureRows mapped = makeFeatureRows({values}, {permutation()}, {std::nullopt}, {0}, servedBytes);
    // A range partition whose first id is 100: row = id - 100.
    const RegisteredFeatureRows offset = makeFeatureRows({values}, {std::nullopt}, {100}, {0}, servedBytes);
    // Neither: row = id.
    const RegisteredFeatureRows identity = makeFeatureRows({values}, {std::nullopt}, {std::nullopt}, {0}, servedBytes);

    const auto floatsOf = [](const torch::Tensor& served) { return columnsAs(served, 0, 12, torch::kFloat); };
    EXPECT_TRUE(
        torch::equal(floatsOf(lookupFeatureRows(mapped, ids({4, 0, 2}))), values.index_select(0, ids({2, 3, 4}))));
    EXPECT_TRUE(torch::equal(floatsOf(lookupFeatureRows(offset, ids({104, 100, 102}))),
                             values.index_select(0, ids({4, 0, 2}))));
    EXPECT_TRUE(
        torch::equal(floatsOf(lookupFeatureRows(identity, ids({4, 0, 2}))), values.index_select(0, ids({4, 0, 2}))));
}

TEST(FeatureLookupTest, OtherRawDtypesAreCopiedBitExactly) {
    torch::manual_seed(0);
    const torch::Tensor source = torch::randn({6, 3});
    const Vec requested{5, 2, 2, 0};

    for (const torch::ScalarType dtype : {torch::kHalf, torch::kBFloat16, torch::kDouble}) {
        const torch::Tensor values = source.to(dtype);
        const int64_t rowBytes = 3 * static_cast<int64_t>(values.element_size());
        const RegisteredFeatureRows rows = makeFeatureRows({values}, {std::nullopt}, {std::nullopt}, {0}, rowBytes);

        const torch::Tensor served = lookupFeatureRows(rows, ids(requested));

        const torch::Tensor expected = values.index_select(0, ids(requested)).view(torch::kUInt8);
        expectSameBytes(served, expected);
    }
}

TEST(FeatureLookupTest, ZeroWidthStoreIsSkipped) {
    const torch::Tensor rawFloats = rawValues();
    // The empty store sits between the labels and the raw floats and contributes no bytes.
    const RegisteredFeatureRows rows =
        makeFeatureRows({labelValues(), torch::empty({kNumEntities, 0}, torch::kUInt8), rawFloats},
                        {std::nullopt, std::nullopt, std::nullopt},
                        {std::nullopt, std::nullopt, std::nullopt},
                        {0, 16, 16},
                        28);

    const torch::Tensor served = lookupFeatureRows(rows, ids({3, 1}));

    EXPECT_TRUE(torch::equal(columnsAs(served, 0, 16, torch::kLong), labelValues().index_select(0, ids({3, 1}))));
    EXPECT_TRUE(torch::equal(columnsAs(served, 16, 28, torch::kFloat), rawFloats.index_select(0, ids({3, 1}))));
}

TEST(FeatureLookupTest, TypeWithOnlyPaddingServesZeros) {
    // A type with no columns is served as one zero element.
    const RegisteredFeatureRows rows = makeFeatureRows({}, {}, {}, {}, 4);

    const torch::Tensor served = lookupFeatureRows(rows, ids({0, 7, 7}));

    expectSameBytes(served, torch::zeros({3, 4}, torch::kUInt8));
}

TEST(FeatureLookupTest, EmptyIdsGiveNoRowsOfTheServedWidth) {
    const torch::Tensor served = lookupFeatureRows(fusedRows(permutation()), ids({}));

    EXPECT_EQ(served.sizes(), (c10::IntArrayRef{0, kServedRowBytes}));
    EXPECT_EQ(served.scalar_type(), torch::kUInt8);
}

TEST(FeatureLookupTest, NonContiguousIdsGiveTheSameRowsAsContiguousIds) {
    const RegisteredFeatureRows rows = fusedRows(permutation());
    // Every other element of {4, x, 0, x, 2, x} is a strided, non-contiguous view of the ids 4, 0, 2.
    const torch::Tensor strided = ids({4, 9, 0, 9, 2, 9}).slice(0, 0, 6, 2);
    ASSERT_FALSE(strided.is_contiguous());

    expectSameBytes(lookupFeatureRows(rows, strided), lookupFeatureRows(rows, ids({4, 0, 2})));
}

TEST(FeatureLookupTest, OutOfRangeIdsRaise) {
    const torch::Tensor idToRow = permutation();
    const RegisteredFeatureRows mapped = fusedRows(idToRow);
    // An id beyond the id-to-row mapping, and a negative id.
    EXPECT_THROW(lookupFeatureRows(mapped, ids({0, 5})), c10::Error);
    EXPECT_THROW(lookupFeatureRows(mapped, ids({-1})), c10::Error);

    // A mapping that points past the values.
    const RegisteredFeatureRows pastValues =
        makeFeatureRows({rawValues()}, {torch::tensor(Vec{0, 5}, torch::kLong)}, {std::nullopt}, {0}, 12);
    EXPECT_NO_THROW(lookupFeatureRows(pastValues, ids({0})));
    EXPECT_THROW(lookupFeatureRows(pastValues, ids({1})), c10::Error);

    // Without a mapping: a row past the values, and a negative row.
    const RegisteredFeatureRows identity = makeFeatureRows({rawValues()}, {std::nullopt}, {std::nullopt}, {0}, 12);
    EXPECT_NO_THROW(lookupFeatureRows(identity, ids({kNumEntities - 1})));
    EXPECT_THROW(lookupFeatureRows(identity, ids({kNumEntities})), c10::Error);
    EXPECT_THROW(lookupFeatureRows(identity, ids({-1})), c10::Error);

    // With an offset: an id below the offset is a negative row, and an id past the last row is out of range.
    const RegisteredFeatureRows offset = makeFeatureRows({rawValues()}, {std::nullopt}, {100}, {0}, 12);
    EXPECT_NO_THROW(lookupFeatureRows(offset, ids({100, 104})));
    EXPECT_THROW(lookupFeatureRows(offset, ids({99})), c10::Error);
    EXPECT_THROW(lookupFeatureRows(offset, ids({105})), c10::Error);
    // The lowest id must not wrap around into a valid row.
    EXPECT_THROW(lookupFeatureRows(offset, ids({std::numeric_limits<int64_t>::min()})), c10::Error);

    // A zero-width store still checks its rows.
    const RegisteredFeatureRows zeroWidth =
        makeFeatureRows({torch::empty({kNumEntities, 0}, torch::kFloat)}, {std::nullopt}, {std::nullopt}, {0}, 4);
    EXPECT_NO_THROW(lookupFeatureRows(zeroWidth, ids({kNumEntities - 1})));
    EXPECT_THROW(lookupFeatureRows(zeroWidth, ids({kNumEntities})), c10::Error);
}

TEST(FeatureLookupTest, RejectsMalformedIds) {
    const RegisteredFeatureRows rows = fusedRows(permutation());

    EXPECT_THROW(lookupFeatureRows(rows, torch::tensor(std::vector<int32_t>{0, 1}, torch::kInt)), c10::Error);
    EXPECT_THROW(lookupFeatureRows(rows, torch::zeros({2, 2}, torch::kLong)), c10::Error);
}

TEST(FeatureLookupTest, MakeFeatureRowsRejectsInvalidInputs) {
    const torch::Tensor values = rawValues(); // 12 bytes per row
    const Mappings noMapping{std::nullopt};
    const Offsets noOffset{std::nullopt};

    // The four per-store sequences must have the same length.
    EXPECT_THROW(makeFeatureRows({values}, {}, noOffset, {0}, 12), c10::Error);
    EXPECT_THROW(makeFeatureRows({values}, noMapping, {}, {0}, 12), c10::Error);
    EXPECT_THROW(makeFeatureRows({values}, noMapping, noOffset, {}, 12), c10::Error);
    // The served width must be positive.
    EXPECT_THROW(makeFeatureRows({values}, noMapping, noOffset, {0}, 0), c10::Error);
    EXPECT_THROW(makeFeatureRows({}, {}, {}, {}, -4), c10::Error);
    // Values must be 2-D and contiguous.
    EXPECT_THROW(makeFeatureRows({values.reshape({-1})}, noMapping, noOffset, {0}, 12), c10::Error);
    EXPECT_THROW(makeFeatureRows({values.reshape({kNumEntities, 3, 1})}, noMapping, noOffset, {0}, 12), c10::Error);
    EXPECT_THROW(makeFeatureRows({values.t()}, noMapping, noOffset, {0}, 20), c10::Error);
    // At most one of a mapping and an offset.
    EXPECT_THROW(makeFeatureRows({values}, {permutation()}, {int64_t{0}}, {0}, 12), c10::Error);
    // A mapping must be int64 and 1-D.
    EXPECT_THROW(makeFeatureRows({values}, {permutation().to(torch::kInt)}, noOffset, {0}, 12), c10::Error);
    EXPECT_THROW(makeFeatureRows({values}, {permutation().unsqueeze(1)}, noOffset, {0}, 12), c10::Error);
    // The first store must start at byte 0, and each later one where the previous one ends: no gap, no overlap.
    EXPECT_THROW(makeFeatureRows({values}, noMapping, noOffset, {4}, 16), c10::Error);
    const Mappings twoNoMappings{std::nullopt, std::nullopt};
    const Offsets twoNoOffsets{std::nullopt, std::nullopt};
    EXPECT_NO_THROW(makeFeatureRows({values, values}, twoNoMappings, twoNoOffsets, {0, 12}, 24));
    EXPECT_THROW(makeFeatureRows({values, values}, twoNoMappings, twoNoOffsets, {0, 16}, 28), c10::Error);
    EXPECT_THROW(makeFeatureRows({values, values}, twoNoMappings, twoNoOffsets, {0, 8}, 24), c10::Error);
    // A store may not end past the served width.
    EXPECT_THROW(makeFeatureRows({values}, noMapping, noOffset, {0}, 11), c10::Error);
    // A negative id offset, and lazily negated values, whose stored bytes are not their values.
    EXPECT_THROW(makeFeatureRows({values}, noMapping, {-1}, {0}, 12), c10::Error);
    EXPECT_THROW(makeFeatureRows({torch::_neg_view(values)}, noMapping, noOffset, {0}, 12), c10::Error);
}

TEST(FeatureLookupTest, RegisteredRowsAreFoundByLookupIdAndTypeKey) {
    registerFeatureRows(kLookupForRoundTrip, "user", filledStore(1.0F), {std::nullopt}, {std::nullopt}, {0}, 8);
    registerFeatureRows(kLookupForRoundTrip, "item", filledStore(2.0F), {std::nullopt}, {std::nullopt}, {0}, 8);

    const torch::Tensor user = lookupFeatureRows(kLookupForRoundTrip, "user", ids({0, 3}));
    const torch::Tensor item = lookupFeatureRows(kLookupForRoundTrip, "item", ids({0, 3}));

    EXPECT_TRUE(torch::equal(columnsAs(user, 0, 8, torch::kFloat), torch::full({2, 2}, 1.0F, torch::kFloat)));
    EXPECT_TRUE(torch::equal(columnsAs(item, 0, 8, torch::kFloat), torch::full({2, 2}, 2.0F, torch::kFloat)));

    // The same lookup on the same ids is the same bytes as the registry-free overload.
    const RegisteredFeatureRows direct = makeFeatureRows(filledStore(1.0F), {std::nullopt}, {std::nullopt}, {0}, 8);
    expectSameBytes(user, lookupFeatureRows(direct, ids({0, 3})));

    unregisterFeatureRows(kLookupForRoundTrip);
}

TEST(FeatureLookupTest, UnknownLookupIdOrTypeKeyRaises) {
    registerFeatureRows(kLookupForValidation, "user", filledStore(1.0F), {std::nullopt}, {std::nullopt}, {0}, 8);

    EXPECT_THROW(lookupFeatureRows(kLookupForValidation + 1000, "user", ids({0})), c10::Error);
    EXPECT_THROW(lookupFeatureRows(kLookupForValidation, "item", ids({0})), c10::Error);
    EXPECT_NO_THROW(lookupFeatureRows(kLookupForValidation, "user", ids({0})));

    // A failed registration leaves nothing behind.
    EXPECT_THROW(
        registerFeatureRows(kLookupForValidation, "item", filledStore(1.0F), {std::nullopt}, {std::nullopt}, {4}, 16),
        c10::Error);
    EXPECT_THROW(lookupFeatureRows(kLookupForValidation, "item", ids({0})), c10::Error);

    unregisterFeatureRows(kLookupForValidation);
}

TEST(FeatureLookupTest, UnregisterRemovesEveryTypeOfOneLookupAndNoOtherLookup) {
    registerFeatureRows(kLookupForUnregisterA, "user", filledStore(1.0F), {std::nullopt}, {std::nullopt}, {0}, 8);
    registerFeatureRows(kLookupForUnregisterA, "item", filledStore(1.0F), {std::nullopt}, {std::nullopt}, {0}, 8);
    registerFeatureRows(kLookupForUnregisterB, "user", filledStore(2.0F), {std::nullopt}, {std::nullopt}, {0}, 8);

    unregisterFeatureRows(kLookupForUnregisterA);

    EXPECT_THROW(lookupFeatureRows(kLookupForUnregisterA, "user", ids({0})), c10::Error);
    EXPECT_THROW(lookupFeatureRows(kLookupForUnregisterA, "item", ids({0})), c10::Error);
    EXPECT_NO_THROW(lookupFeatureRows(kLookupForUnregisterB, "user", ids({0})));

    unregisterFeatureRows(kLookupForUnregisterB);
}

TEST(FeatureLookupTest, RegisteringAgainReplacesTheStores) {
    registerFeatureRows(kLookupForReplace, "user", filledStore(1.0F), {std::nullopt}, {std::nullopt}, {0}, 8);
    // Same key, different values.
    registerFeatureRows(kLookupForReplace, "user", filledStore(2.0F), {std::nullopt}, {std::nullopt}, {0}, 8);

    const torch::Tensor served = lookupFeatureRows(kLookupForReplace, "user", ids({1}));

    EXPECT_TRUE(torch::equal(columnsAs(served, 0, 8, torch::kFloat), torch::full({1, 2}, 2.0F, torch::kFloat)));

    unregisterFeatureRows(kLookupForReplace);
}

TEST(FeatureLookupTest, LookupsDuringRepeatedReRegistrationSeeOneRegistrationOrTheOther) {
    constexpr int kLookupThreads = 4;
    constexpr int kIterations = 200;
    registerFeatureRows(kLookupForConcurrency, "user", filledStore(1.0F), {std::nullopt}, {std::nullopt}, {0}, 8);
    const torch::Tensor expectedOne = torch::full({4, 2}, 1.0F, torch::kFloat);
    const torch::Tensor expectedTwo = torch::full({4, 2}, 2.0F, torch::kFloat);
    const torch::Tensor requested = ids({0, 1, 2, 3});

    std::atomic<bool> writing{true};
    std::atomic<int> unexpectedResults{0};
    std::atomic<int> lookupsDone{0};
    std::vector<std::thread> readers;
    for (int thread = 0; thread < kLookupThreads; ++thread) {
        readers.emplace_back([&]() {
            while (writing.load()) {
                const torch::Tensor floats =
                    columnsAs(lookupFeatureRows(kLookupForConcurrency, "user", requested), 0, 8, torch::kFloat);
                if (!torch::equal(floats, expectedOne) && !torch::equal(floats, expectedTwo)) {
                    ++unexpectedResults;
                }
                ++lookupsDone;
            }
        });
    }
    // Re-register only once the readers are looking up, so the lookups overlap the re-registrations.
    while (lookupsDone.load() < kLookupThreads) {
        std::this_thread::yield();
    }
    // Each re-registration frees the previous registration's tensors while readers may still hold them.
    for (int i = 0; i < kIterations; ++i) {
        const float fill = (i % 2 == 0) ? 2.0F : 1.0F;
        registerFeatureRows(kLookupForConcurrency, "user", filledStore(fill), {std::nullopt}, {std::nullopt}, {0}, 8);
    }
    writing.store(false);
    for (std::thread& reader : readers) {
        reader.join();
    }

    EXPECT_EQ(unexpectedResults.load(), 0);
    EXPECT_GT(lookupsDone.load(), kLookupThreads);

    unregisterFeatureRows(kLookupForConcurrency);
}
