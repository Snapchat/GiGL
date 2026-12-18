#include <ATen/Parallel.h>
#include <gtest/gtest.h>
#include "features/lossless_codec.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

using gigl::LosslessColumnRun;
using gigl::losslessColumnStats;
using gigl::losslessEncode;
using gigl::LosslessEncoding;
using gigl::LosslessEncodingGroup;

namespace {

constexpr float kInfinity = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

// Column runs from a flat list of (first column, first position, length) triples.
std::vector<LosslessColumnRun> columnRuns(const std::vector<int64_t>& flat) {
    std::vector<LosslessColumnRun> result;
    for (size_t i = 0; i + 2 < flat.size(); i += 3) {
        result.emplace_back(flat[i], flat[i + 1], flat[i + 2]);
    }
    return result;
}

LosslessEncodingGroup encodingGroup(LosslessEncoding encoding,
                                    int64_t byteOffset,
                                    const std::vector<int64_t>& flatColumnRuns) {
    return {encoding, byteOffset, columnRuns(flatColumnRuns)};
}

// Column-major input, so each test lists one column per line.
torch::Tensor matrix(const std::vector<std::vector<float>>& columns) {
    const int64_t numRows = columns.empty() ? 0 : static_cast<int64_t>(columns[0].size());
    torch::Tensor result = torch::empty({numRows, static_cast<int64_t>(columns.size())}, torch::kFloat32);
    for (size_t column = 0; column < columns.size(); ++column) {
        for (int64_t row = 0; row < numRows; ++row) {
            result[row][static_cast<int64_t>(column)] = columns[column][static_cast<size_t>(row)];
        }
    }
    return result;
}

uint32_t bitsOf(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// The definition the kernel must match: plain per-column loop below.
struct ReferenceStats {
    std::vector<double> minimum;
    std::vector<double> maximum;
    std::vector<bool> integral;
    std::vector<bool> negativeZero;
};

ReferenceStats referenceStats(const torch::Tensor& features) {
    const int64_t numRows = features.size(0);
    const int64_t width = features.size(1);
    ReferenceStats stats{std::vector<double>(width, std::numeric_limits<double>::infinity()),
                         std::vector<double>(width, -std::numeric_limits<double>::infinity()),
                         std::vector<bool>(width, true),
                         std::vector<bool>(width, false)};
    for (int64_t column = 0; column < width; ++column) {
        bool nan = false;
        for (int64_t row = 0; row < numRows; ++row) {
            const float value = features[row][column].item<float>();
            nan = nan || std::isnan(value);
            stats.minimum[column] = std::min<double>(stats.minimum[column], value);
            stats.maximum[column] = std::max<double>(stats.maximum[column], value);
            stats.integral[column] = stats.integral[column] && value == std::floor(value);
            stats.negativeZero[column] = stats.negativeZero[column] || bitsOf(value) == 0x80000000U;
        }
        if (nan) {
            stats.minimum[column] = std::numeric_limits<double>::quiet_NaN();
            stats.maximum[column] = std::numeric_limits<double>::quiet_NaN();
        }
    }
    return stats;
}

void expectSameValue(double expected, double actual, int64_t column) {
    if (std::isnan(expected)) {
        EXPECT_TRUE(std::isnan(actual)) << "column " << column;
    } else {
        EXPECT_EQ(expected, actual) << "column " << column;
    }
}

void expectStatsMatchReference(const torch::Tensor& features) {
    const ReferenceStats expected = referenceStats(features);
    auto [minimum, maximum, integral, negativeZero] = losslessColumnStats(features);
    ASSERT_EQ(minimum.scalar_type(), torch::kFloat64);
    ASSERT_EQ(integral.scalar_type(), torch::kBool);
    for (int64_t column = 0; column < features.size(1); ++column) {
        expectSameValue(expected.minimum[column], minimum[column].item<double>(), column);
        expectSameValue(expected.maximum[column], maximum[column].item<double>(), column);
        EXPECT_EQ(expected.integral[column], integral[column].item<bool>()) << "column " << column;
        EXPECT_EQ(expected.negativeZero[column], negativeZero[column].item<bool>()) << "column " << column;
    }
}

// Every value the integrality test treats specially, next to ordinary ones.
const std::vector<float> kSpecialValues{
    0.0F,       -0.0F,      1.0F,        -1.0F,         0.5F,           -0.5F,         2.5F,    8388607.5F, -8388607.5F,
    8388608.0F, 8388610.0F, 16777216.0F, 2147483648.0F, -2147483648.0F, 2147483520.0F, 3.0e38F, -3.0e38F,   1.0e-45F,
    1.0e-30F,   kInfinity,  -kInfinity,  kNan};

} // namespace

TEST(LosslessColumnStatsTest, EverySpecialValueMatchesTheTorchDefinition) {
    // One column per special value: the value alone, then next to whole numbers.
    std::vector<std::vector<float>> columns;
    for (const float value : kSpecialValues) {
        columns.push_back({value});
        columns.push_back({3.0F, value, -7.0F});
    }
    for (const std::vector<float>& column : columns) {
        expectStatsMatchReference(matrix({column}));
    }
}

TEST(LosslessColumnStatsTest, ManyRowsGiveTheSameStatsAtOneAndFourThreads) {
    // Enough rows for several blocks, with a NaN, a -0.0 and a fraction in different blocks of different columns.
    const int64_t numRows = 10000;
    torch::Tensor features = torch::randint(-300, 300, {numRows, 9}, torch::kFloat32);
    features[17][1] = kNan;
    features[9000][2] = -0.0F;
    features[5000][3] = 0.25F;
    features[numRows - 1][4] = kInfinity;
    features[0][5] = 2147483520.0F;
    const int originalThreads = at::get_num_threads();
    for (const int threads : {1, 4}) {
        at::set_num_threads(threads);
        expectStatsMatchReference(features);
    }
    at::set_num_threads(originalThreads);
}

TEST(LosslessColumnStatsTest, ZeroRowsGiveTheIdentityOfMerge) {
    auto [minimum, maximum, integral, negativeZero] = losslessColumnStats(torch::empty({0, 2}, torch::kFloat32));
    EXPECT_EQ(minimum[0].item<double>(), std::numeric_limits<double>::infinity());
    EXPECT_EQ(maximum[1].item<double>(), -std::numeric_limits<double>::infinity());
    EXPECT_TRUE(integral.all().item<bool>());
    EXPECT_FALSE(negativeZero.any().item<bool>());
}

TEST(LosslessColumnStatsTest, RowStridedViewsAreScannedInPlace) {
    torch::Tensor wide = torch::randint(0, 50, {100, 6}, torch::kFloat32);
    wide[3][2] = 0.5F;
    expectStatsMatchReference(wide.index({torch::indexing::Slice(), torch::indexing::Slice(1, 4)}));
    expectStatsMatchReference(wide.index({torch::indexing::Slice(torch::indexing::None, torch::indexing::None, 3)}));
}

TEST(LosslessColumnStatsTest, RejectsWhatItCannotRead) {
    EXPECT_THROW(losslessColumnStats(torch::zeros({2, 2}, torch::kFloat64)), std::invalid_argument);
    EXPECT_THROW(losslessColumnStats(torch::zeros({4}, torch::kFloat32)), std::invalid_argument);
    EXPECT_THROW(losslessColumnStats(torch::zeros({3, 2}, torch::kFloat32).t()), std::invalid_argument);
}

TEST(LosslessEncodeTest, PacksTheModuleDocstringExampleByteForByte) {
    // The example of lossless.py: columns int16, int8, uint8_bias1, int32, bit. The layout is int32 at byte 0,
    // int16 at 4, int8 at 6, uint8_bias1 at 7, bit at 8, padded to 12 bytes.
    const torch::Tensor features =
        matrix({{300.0F, -2.0F}, {-3.0F, 127.0F}, {-1.0F, 254.0F}, {100000.0F, -7.0F}, {1.0F, 0.0F}});
    const std::vector<LosslessEncodingGroup> groups{
        encodingGroup(LosslessEncoding::Int32, /*byteOffset=*/0, {3, 0, 1}),
        encodingGroup(LosslessEncoding::Int16, /*byteOffset=*/4, {0, 0, 1}),
        encodingGroup(LosslessEncoding::Int8, /*byteOffset=*/6, {1, 0, 1}),
        encodingGroup(LosslessEncoding::Uint8Bias1, /*byteOffset=*/7, {2, 0, 1}),
        encodingGroup(LosslessEncoding::Bit, /*byteOffset=*/8, {4, 0, 1})};
    torch::Tensor out = torch::zeros({2, 12}, torch::kUInt8);
    losslessEncode(
        features, out, /*outByteOffset=*/0, groups, /*remainingOut=*/std::nullopt, /*remainingColumnRuns=*/{});

    const std::vector<uint8_t> expected{
        0xa0, 0x86, 0x01, 0x00, 0x2c, 0x01, 0xfd, 0x00, 0x01, 0x00, 0x00, 0x00, // row 0
        0xf9, 0xff, 0xff, 0xff, 0xfe, 0xff, 0x7f, 0xff, 0x00, 0x00, 0x00, 0x00, // row 1
    };
    const torch::Tensor contiguous = out.contiguous();
    EXPECT_EQ(std::vector<uint8_t>(contiguous.data_ptr<uint8_t>(), contiguous.data_ptr<uint8_t>() + 24), expected);
}

TEST(LosslessEncodeTest, StoresEveryEncodingAtItsBoundsWithLongAndShortRuns) {
    // Column c of the input holds encoding c % 6 (interleaved, so every run has length 1) in the first layout, and
    // the same columns grouped by encoding (one run each) in the second.
    const int64_t numRows = 3000;
    const std::vector<std::pair<int64_t, int64_t>> bounds{
        {-2147483648LL, 2147483520LL}, {-32768, 32767}, {-128, 127}, {0, 255}, {-1, 254}, {0, 1}};
    const std::vector<LosslessEncoding> encodings{LosslessEncoding::Int32,
                                                  LosslessEncoding::Int16,
                                                  LosslessEncoding::Int8,
                                                  LosslessEncoding::Uint8,
                                                  LosslessEncoding::Uint8Bias1,
                                                  LosslessEncoding::Bit};
    // 20 columns per encoding: one column run of 20 is long enough for the copy by column runs (kMinMeanRunLength).
    const int64_t perEncoding = 20;
    torch::Tensor interleaved = torch::empty({numRows, 6 * perEncoding}, torch::kFloat32);
    for (int64_t encoding = 0; encoding < 6; ++encoding) {
        const auto [low, high] = bounds[encoding];
        for (int64_t k = 0; k < perEncoding; ++k) {
            const int64_t column = k * 6 + encoding;
            interleaved.index_put_({torch::indexing::Slice(), column},
                                   torch::randint(low, high + 1, {numRows}, torch::kLong).to(torch::kFloat32));
            interleaved[0][column] = static_cast<float>(low);
            interleaved[1][column] = static_cast<float>(high);
        }
    }
    interleaved[2][0] = -0.0F; // -0.0 is written as 0 in an integer encoding

    // Byte offsets: int32 0, int16 80, int8 120, uint8 140, uint8_bias1 160, bit 180 (3 bytes), padded to 184.
    const std::vector<int64_t> offsets{0, 80, 120, 140, 160, 180};
    std::vector<LosslessEncodingGroup> interleavedGroups;
    for (int64_t encoding = 0; encoding < 6; ++encoding) {
        std::vector<int64_t> flat;
        for (int64_t k = 0; k < perEncoding; ++k) {
            flat.insert(flat.end(), {k * 6 + encoding, k, 1});
        }
        interleavedGroups.push_back(encodingGroup(encodings[encoding], offsets[encoding], flat));
    }
    torch::Tensor packed = torch::zeros({numRows, 184}, torch::kUInt8);
    losslessEncode(interleaved,
                   packed,
                   /*outByteOffset=*/0,
                   interleavedGroups,
                   /*remainingOut=*/std::nullopt,
                   /*remainingColumnRuns=*/{});
    // Column k = 0 of each group holds the lowest value in row 0 and the highest in row 1.
    auto storedAt = [&](int64_t row, int64_t byteOffset, auto* typeTag) {
        std::remove_pointer_t<decltype(typeTag)> value;
        std::memcpy(&value, packed[row].data_ptr<uint8_t>() + byteOffset, sizeof(value));
        return static_cast<int64_t>(value);
    };
    EXPECT_EQ(storedAt(0, 0, static_cast<int32_t*>(nullptr)), -2147483648LL);
    EXPECT_EQ(storedAt(1, 0, static_cast<int32_t*>(nullptr)), 2147483520LL);
    EXPECT_EQ(storedAt(0, 80, static_cast<int16_t*>(nullptr)), -32768);
    EXPECT_EQ(storedAt(1, 80, static_cast<int16_t*>(nullptr)), 32767);
    EXPECT_EQ(storedAt(0, 120, static_cast<int8_t*>(nullptr)), -128);
    EXPECT_EQ(storedAt(1, 120, static_cast<int8_t*>(nullptr)), 127);
    EXPECT_EQ(storedAt(0, 140, static_cast<uint8_t*>(nullptr)), 0);
    EXPECT_EQ(storedAt(1, 140, static_cast<uint8_t*>(nullptr)), 255);
    EXPECT_EQ(storedAt(0, 160, static_cast<uint8_t*>(nullptr)), 0); // -1 plus the bias of 1
    EXPECT_EQ(storedAt(1, 160, static_cast<uint8_t*>(nullptr)), 255);
    EXPECT_EQ(storedAt(0, 180, static_cast<uint8_t*>(nullptr)) & 1, 0);
    EXPECT_EQ(storedAt(1, 180, static_cast<uint8_t*>(nullptr)) & 1, 1);
    // -0.0 is written as 0 in an integer encoding.
    EXPECT_EQ(storedAt(2, 0, static_cast<int32_t*>(nullptr)), 0);

    // The same data sorted by encoding gives one run per group and must give the same bytes.
    std::vector<int64_t> order;
    for (int64_t encoding = 0; encoding < 6; ++encoding) {
        for (int64_t k = 0; k < perEncoding; ++k) {
            order.push_back(k * 6 + encoding);
        }
    }
    const torch::Tensor sorted = interleaved.index_select(1, torch::tensor(order, torch::kLong));
    std::vector<LosslessEncodingGroup> sortedGroups;
    for (int64_t encoding = 0; encoding < 6; ++encoding) {
        sortedGroups.push_back(
            encodingGroup(encodings[encoding], offsets[encoding], {encoding * perEncoding, 0, perEncoding}));
    }
    torch::Tensor sortedPacked = torch::zeros({numRows, 184}, torch::kUInt8);
    losslessEncode(sorted,
                   sortedPacked,
                   /*outByteOffset=*/0,
                   sortedGroups,
                   /*remainingOut=*/std::nullopt,
                   /*remainingColumnRuns=*/{});
    EXPECT_TRUE(torch::equal(sortedPacked, packed));
}

TEST(LosslessEncodeTest, CopiesRemainingColumnsBitForBitAndWritesAtTheOffset) {
    const torch::Tensor features = matrix({{1.5F, -0.0F, kNan}, {4.0F, 5.0F, 6.0F}, {kInfinity, 2.0F, 3.0e38F}});
    // Column 1 is int8 at byte 4 of the region; columns 0 and 2 stay float32.
    const std::vector<LosslessEncodingGroup> groups{encodingGroup(LosslessEncoding::Int8, /*byteOffset=*/0, {1, 0, 1})};
    torch::Tensor out = torch::zeros({3, 8}, torch::kUInt8);
    torch::Tensor remaining = torch::empty({3, 2}, torch::kFloat32);
    losslessEncode(features, out, /*outByteOffset=*/4, groups, remaining, columnRuns({0, 0, 1, 2, 1, 1}));

    EXPECT_EQ(out[0][4].item<uint8_t>(), 4);
    EXPECT_EQ(out[2][4].item<uint8_t>(), 6);
    EXPECT_EQ(out.index({torch::indexing::Slice(), torch::indexing::Slice(0, 4)}).sum().item<int64_t>(), 0);
    const torch::Tensor expectedRemaining = features.index({torch::indexing::Slice(), torch::tensor({0, 2})});
    EXPECT_TRUE(torch::equal(remaining.view(torch::kInt32), expectedRemaining.contiguous().view(torch::kInt32)));
}

TEST(LosslessEncodeTest, RejectsBadLayoutsAndUnalignedRows) {
    const torch::Tensor features = torch::zeros({4, 3}, torch::kFloat32);
    torch::Tensor out = torch::zeros({4, 4}, torch::kUInt8);
    const std::vector<LosslessEncodingGroup> columnOutOfRange{
        encodingGroup(LosslessEncoding::Int8, /*byteOffset=*/0, {2, 0, 2})};
    EXPECT_THROW(losslessEncode(features,
                                out,
                                /*outByteOffset=*/0,
                                columnOutOfRange,
                                /*remainingOut=*/std::nullopt,
                                /*remainingColumnRuns=*/{}),
                 std::invalid_argument);
    const std::vector<LosslessEncodingGroup> bytesOutOfRange{
        encodingGroup(LosslessEncoding::Int32, /*byteOffset=*/0, {0, 0, 2})};
    EXPECT_THROW(losslessEncode(features,
                                out,
                                /*outByteOffset=*/0,
                                bytesOutOfRange,
                                /*remainingOut=*/std::nullopt,
                                /*remainingColumnRuns=*/{}),
                 std::invalid_argument);
    const std::vector<LosslessEncodingGroup> misalignedGroup{
        encodingGroup(LosslessEncoding::Int16, /*byteOffset=*/1, {0, 0, 1})};
    EXPECT_THROW(losslessEncode(features,
                                out,
                                /*outByteOffset=*/0,
                                misalignedGroup,
                                /*remainingOut=*/std::nullopt,
                                /*remainingColumnRuns=*/{}),
                 std::invalid_argument);
    const std::vector<LosslessEncodingGroup> unknownEncoding{
        {static_cast<LosslessEncoding>(7), 0, columnRuns({0, 0, 1})}};
    EXPECT_THROW(losslessEncode(features,
                                out,
                                /*outByteOffset=*/0,
                                unknownEncoding,
                                /*remainingOut=*/std::nullopt,
                                /*remainingColumnRuns=*/{}),
                 std::invalid_argument);
}

TEST(LosslessEncodeTest, CopiesALongRunOfRemainingColumns) {
    // Twelve float32 columns in one run take the run-by-run copy; column 12 is int8.
    torch::Tensor features = torch::randn({2048, 13}, torch::kFloat32);
    features.index_put_({torch::indexing::Slice(), 12}, 3.0F);
    features[5][2] = -0.0F;
    features[7][4] = kNan;
    const std::vector<LosslessEncodingGroup> groups{
        encodingGroup(LosslessEncoding::Int8, /*byteOffset=*/0, {12, 0, 1})};
    torch::Tensor out = torch::zeros({2048, 4}, torch::kUInt8);
    torch::Tensor remaining = torch::empty({2048, 12}, torch::kFloat32);
    losslessEncode(features, out, /*outByteOffset=*/0, groups, remaining, columnRuns({0, 0, 12}));

    const torch::Tensor expectedRemaining = features.index({torch::indexing::Slice(), torch::indexing::Slice(0, 12)});
    EXPECT_TRUE(torch::equal(remaining.view(torch::kInt32), expectedRemaining.contiguous().view(torch::kInt32)));
    EXPECT_EQ(out.index({torch::indexing::Slice(), 0}).sum().item<int64_t>(), 3 * 2048);
}

TEST(LosslessEncodeTest, RejectsRunsWhoseBoundsOverflow) {
    const torch::Tensor features = torch::zeros({4, 2}, torch::kFloat32);
    torch::Tensor out = torch::zeros({4, 4}, torch::kUInt8);
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    for (const std::vector<LosslessEncodingGroup>& groups :
         {std::vector<LosslessEncodingGroup>{encodingGroup(LosslessEncoding::Int8, /*byteOffset=*/kMax, {0, 0, 1})},
          std::vector<LosslessEncodingGroup>{encodingGroup(LosslessEncoding::Int8, /*byteOffset=*/0, {kMax, 0, 1})},
          std::vector<LosslessEncodingGroup>{encodingGroup(LosslessEncoding::Int8, /*byteOffset=*/0, {0, kMax, 1})}}) {
        EXPECT_THROW(losslessEncode(features,
                                    out,
                                    /*outByteOffset=*/0,
                                    groups,
                                    /*remainingOut=*/std::nullopt,
                                    /*remainingColumnRuns=*/{}),
                     std::invalid_argument);
    }
}

TEST(LosslessEncodeTest, WritesEveryByteFromTheOffsetSoOutNeedsNoZeroFill) {
    // int16 at bytes 0-1 and one bit column at byte 2 of the region; region bytes 3-7 are padding.
    const torch::Tensor features = matrix({{-2.0F, 300.0F}, {1.0F, 0.0F}});
    const std::vector<LosslessEncodingGroup> groups{encodingGroup(LosslessEncoding::Int16, /*byteOffset=*/0, {0, 0, 1}),
                                                    encodingGroup(LosslessEncoding::Bit, /*byteOffset=*/2, {1, 0, 1})};
    torch::Tensor out = torch::full({2, 12}, 0xAB, torch::kUInt8);
    losslessEncode(
        features, out, /*outByteOffset=*/4, groups, /*remainingOut=*/std::nullopt, /*remainingColumnRuns=*/{});

    const std::vector<uint8_t> expected{
        0xab, 0xab, 0xab, 0xab, 0xfe, 0xff, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, // row 0
        0xab, 0xab, 0xab, 0xab, 0x2c, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // row 1
    };
    const torch::Tensor contiguous = out.contiguous();
    EXPECT_EQ(std::vector<uint8_t>(contiguous.data_ptr<uint8_t>(), contiguous.data_ptr<uint8_t>() + 24), expected);
}

TEST(LosslessEncodeTest, RejectsGroupsWithAGapOrAnOverlap) {
    const torch::Tensor features = torch::zeros({4, 2}, torch::kFloat32);
    torch::Tensor out = torch::zeros({4, 8}, torch::kUInt8);
    for (const std::vector<LosslessEncodingGroup>& groups :
         {std::vector<LosslessEncodingGroup>{encodingGroup(LosslessEncoding::Int8, /*byteOffset=*/1, {0, 0, 1})},
          std::vector<LosslessEncodingGroup>{encodingGroup(LosslessEncoding::Int8, /*byteOffset=*/0, {0, 0, 1}),
                                             encodingGroup(LosslessEncoding::Int8, /*byteOffset=*/2, {1, 0, 1})},
          std::vector<LosslessEncodingGroup>{encodingGroup(LosslessEncoding::Int16, /*byteOffset=*/0, {0, 0, 1}),
                                             encodingGroup(LosslessEncoding::Int8, /*byteOffset=*/1, {1, 0, 1})}}) {
        EXPECT_THROW(losslessEncode(features,
                                    out,
                                    /*outByteOffset=*/0,
                                    groups,
                                    /*remainingOut=*/std::nullopt,
                                    /*remainingColumnRuns=*/{}),
                     std::invalid_argument);
    }
}
