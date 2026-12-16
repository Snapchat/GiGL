// Kernels of lossless_codec.h; that file describes how they work and the names they use.
//
// Call tree of this file (helpers are in the anonymous namespace):
//
//   losslessColumnStats
//     checkFloatMatrix                    input checks
//     numRowBlocks, runRowBlocks          one thread per row block
//       scanRow                           folds one row into the block's per-column accumulators
//     (merge of the block accumulators, then the float64 / bool outputs)
//
//   losslessEncode
//     checkFloatMatrix, checkByteMatrix   input checks
//     makeEncodingGroup                   per encoding group, and once for the remaining columns: checks the column
//                                         runs and bytes, builds EncodingGroup::columns, and picks a copy by column
//                                         runs or column by column
//     (check that the encoding groups tile the region, to know where the padding starts)
//     numRowBlocks, runRowBlocks          one thread per row block; for each row:
//       encodeColumnRuns<Stored, bias>    every non-bit encoding group, and the remaining float32 columns
//       encodeBits                        the bit encoding group
//       (memset of the padding bytes)

#include "lossless_codec.h"

#include <ATen/Parallel.h>
#include <c10/util/ArrayRef.h>
#include <c10/util/bit_cast.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace gigl {

namespace {

// The kernels read float32 tensors as float and rely on IEEE 754 binary32 bit patterns (-0.0, NaN, the 2**23 bound).
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "float must be IEEE 754 binary32");

// Constants
// ---------

// Smallest row block that gets its own thread (numRowBlocks). Below it, starting another thread costs more than the
// rows it takes over.
constexpr int64_t kMinRowsPerBlock = 1024;

// Smallest float32 magnitude, 2**23, from which every value is a whole number (scanRow). Below it the scan checks
// whole numbers through an int32 conversion, which this bound keeps in range.
constexpr float kAllWholeMagnitude = 8388608.0F;

// Bit pattern of -0.0 as a float32 (scanRow). The scan compares bits because -0.0 == 0.0 is true for floats.
constexpr uint32_t kNegativeZeroBits = 0x80000000U;

// Smallest mean column run length (columns per column run) from which an encoding group is copied column run by column
// run instead of column by column (makeEncodingGroup). Picked from a sweep of the encode on 200k-500k rows, 128 and 512
// columns, int8 and float32 encoding groups, at 1 and 16 threads: at a mean of 8 the copy column by column was 7-26%
// faster, at 12-16 the two were within 15% of each other, and from 32 the copy by column runs was 10-25% faster.
constexpr int64_t kMinMeanRunLength = 16;

// Bytes per column of an encoding (makeEncodingGroup): the size of the type that encodeColumnRuns stores; 0 for Bit,
// which packs eight columns per byte.
int64_t elementBytes(LosslessEncoding encoding) {
    switch (encoding) {
        case LosslessEncoding::Float32:
            return sizeof(float);
        case LosslessEncoding::Int32:
            return sizeof(int32_t);
        case LosslessEncoding::Int16:
            return sizeof(int16_t);
        case LosslessEncoding::Int8:
            return sizeof(int8_t);
        // Uint8Bias1 stores uint8_t like Uint8. Each encoding keeps its own case instead of a fallthrough.
        // NOLINTNEXTLINE(bugprone-branch-clone)
        case LosslessEncoding::Uint8:
            return sizeof(uint8_t);
        case LosslessEncoding::Uint8Bias1:
            return sizeof(uint8_t);
        case LosslessEncoding::Bit:
            return 0;
    }
    throw std::invalid_argument("unknown lossless encoding code " + std::to_string(static_cast<int64_t>(encoding)));
}

// Helpers
// -------

// Number of row blocks to split numRows into: one per torch intra-op thread (torch.get_num_threads()), but no block
// smaller than kMinRowsPerBlock, and at least one.
int64_t numRowBlocks(int64_t numRows) {
    return std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), numRows / kMinRowsPerBlock));
}

// Calls processBlock(block, rowBegin, rowEnd) for each of numBlocks equal row blocks of numRows, each block on its own
// thread (block 0 on the calling thread), and rethrows the first exception. Plain threads rather than at::parallel_for:
// at::parallel_for runs serially unless the extension links OpenMP, which gigl-core does not. Starting the threads
// costs about 1 ms per call at 16 threads, and plain threads that block in join() slow down less than spinning OpenMP
// threads when a process is given more threads than it has cores.
template<typename ProcessBlock>
void runRowBlocks(int64_t numRows, int64_t numBlocks, const ProcessBlock& processBlock) {
    std::exception_ptr firstError;
    std::mutex errorMutex;
    auto runBlock = [&](int64_t block) {
        try {
            processBlock(block, numRows * block / numBlocks, numRows * (block + 1) / numBlocks);
        } catch (...) {
            const std::lock_guard<std::mutex> lock(errorMutex);
            if (!firstError) {
                firstError = std::current_exception();
            }
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(numBlocks - 1);
    auto joinAll = [&threads]() {
        for (std::thread& thread : threads) {
            thread.join();
        }
    };
    try {
        for (int64_t block = 1; block < numBlocks; ++block) {
            threads.emplace_back(runBlock, block);
        }
    } catch (...) {
        // A thread that cannot start (for example at the process's thread limit) throws std::system_error. Join the
        // started threads first: destroying a joinable std::thread terminates the process.
        joinAll();
        throw;
    }
    runBlock(0);
    joinAll();
    if (firstError) {
        std::rethrow_exception(firstError);
    }
}

void checkFloatMatrix(const torch::Tensor& tensor, const char* name) {
    if (tensor.device().type() != torch::kCPU || tensor.scalar_type() != torch::kFloat32 || tensor.dim() != 2 ||
        (tensor.size(1) > 1 && tensor.stride(1) != 1)) {
        throw std::invalid_argument(std::string(name) + " must be a float32 [N, D] CPU tensor with unit column stride");
    }
}

void checkByteMatrix(const torch::Tensor& tensor, const char* name) {
    if (tensor.device().type() != torch::kCPU || tensor.scalar_type() != torch::kUInt8 || tensor.dim() != 2 ||
        (tensor.size(1) > 1 && tensor.stride(1) != 1) || (tensor.size(0) > 1 && tensor.stride(0) % 4 != 0) ||
        reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 4 != 0) {
        throw std::invalid_argument(
            std::string(name) + " must be a uint8 [N, W] CPU tensor with unit column stride and 4-byte aligned rows");
    }
}

struct ColumnRun {
    int64_t column;   // first feature column
    int64_t position; // first position in the encoding group
    int64_t length;   // number of columns
};

struct EncodingGroup {
    LosslessEncoding encoding;
    int64_t byteOffset;
    int64_t numBytes;
    int64_t numColumns;
    std::vector<ColumnRun> columnRuns;
    // Feature column of every position, for encoding groups whose column runs are short.
    std::vector<int64_t> columns;
    // Whether to copy column run by column run (vectorized) instead of column by column (one indexed load or store per
    // column). Short column runs cost more in loop overhead than the vectorized copy saves.
    bool copyByColumnRuns;
};

// Checks one encoding group against the feature width (columnLimit) and the bytes of a row it may write (byteLimit),
// and builds its column list. Limits are compared by subtraction, so a huge value cannot overflow past a check.
EncodingGroup makeEncodingGroup(LosslessEncoding encoding,
                                int64_t byteOffset,
                                const std::vector<LosslessColumnRun>& columnRuns,
                                int64_t columnLimit,
                                int64_t byteLimit) {
    const int64_t bytesPerColumn = elementBytes(encoding);
    EncodingGroup group{encoding, byteOffset, 0, 0, {}, {}, false};
    group.columnRuns.reserve(columnRuns.size());
    // The column runs are expected to cover the positions from 0 with no gap or overlap, as
    // FeatureCodec.native_encoding_groups and column_runs build them. This is not checked: a gap would leave bytes of
    // a torch::empty output unwritten.
    for (const auto& [column, position, length] : columnRuns) {
        if (column < 0 || position < 0 || length < 0 || length > columnLimit - column ||
            length > std::numeric_limits<int64_t>::max() - position) {
            throw std::invalid_argument("a lossless column run is out of range");
        }
        group.columnRuns.push_back(ColumnRun{column, position, length});
        group.numColumns = std::max(group.numColumns, position + length);
    }
    group.columns.assign(group.numColumns, 0);
    for (const ColumnRun& run : group.columnRuns) {
        for (int64_t k = 0; k < run.length; ++k) {
            group.columns[run.position + k] = run.column + k;
        }
    }
    group.copyByColumnRuns = group.numColumns >= kMinMeanRunLength * static_cast<int64_t>(group.columnRuns.size());
    if (byteOffset < 0 || byteOffset > byteLimit ||
        (bytesPerColumn > 0 && group.numColumns > (byteLimit - byteOffset) / bytesPerColumn) ||
        (bytesPerColumn == 0 && (group.numColumns + 7) / 8 > byteLimit - byteOffset) ||
        (bytesPerColumn > 1 && byteOffset % bytesPerColumn != 0)) {
        throw std::invalid_argument("a lossless encoding group's bytes are out of range or misaligned");
    }
    group.numBytes = bytesPerColumn == 0 ? (group.numColumns + 7) / 8 : group.numColumns * bytesPerColumn;
    return group;
}

template<typename Stored, int bias>
inline void encodeColumnRuns(c10::ArrayRef<float> source, uint8_t* __restrict groupBytes, const EncodingGroup& group) {
    auto* destination = reinterpret_cast<Stored*>(groupBytes);
    if (!group.copyByColumnRuns) {
        const int64_t* columns = group.columns.data();
        for (int64_t k = 0; k < group.numColumns; ++k) {
            if constexpr (bias == 0) {
                destination[k] = static_cast<Stored>(source[columns[k]]);
            } else {
                destination[k] = static_cast<Stored>(source[columns[k]] + static_cast<float>(bias));
            }
        }
        return;
    }
    for (const ColumnRun& run : group.columnRuns) {
        const c10::ArrayRef<float> from = source.slice(run.column, run.length);
        Stored* to = destination + run.position;
        for (int64_t k = 0; k < run.length; ++k) {
            // No addition without a bias: -0.0 + 0.0 is +0.0, and float32 columns must keep their bits.
            if constexpr (bias == 0) {
                to[k] = static_cast<Stored>(from[k]);
            } else {
                to[k] = static_cast<Stored>(from[k] + static_cast<float>(bias));
            }
        }
    }
}

inline void encodeBits(c10::ArrayRef<float> source, uint8_t* __restrict groupBytes, const EncodingGroup& group) {
    const int64_t* columns = group.columns.data();
    for (int64_t byte = 0; byte * 8 < group.numColumns; ++byte) {
        uint8_t packed = 0;
        const int64_t end = std::min<int64_t>(8, group.numColumns - byte * 8);
        for (int64_t bit = 0; bit < end; ++bit) {
            packed |= static_cast<uint8_t>(static_cast<uint8_t>(source[columns[byte * 8 + bit]]) << bit);
        }
        groupBytes[byte] = packed;
    }
}

// Folds one row into the per-column accumulators of a block. The accumulators are written through __restrict function
// parameters, so the loop vectorizes without runtime alias checks.
inline void scanRow(c10::ArrayRef<float> values,
                    float* __restrict minimum,
                    float* __restrict maximum,
                    int32_t* __restrict notIntegral,
                    int32_t* __restrict negativeZero,
                    int32_t* __restrict hasNan) {
    const auto width = static_cast<int64_t>(values.size());
    for (int64_t column = 0; column < width; ++column) {
        const float value = values[column];
        const auto bits = c10::bit_cast<uint32_t>(value);
        minimum[column] = value < minimum[column] ? value : minimum[column];
        maximum[column] = value > maximum[column] ? value : maximum[column];
        // value == floor(value) without floor (which needs SSE4.1): a magnitude of at least 2**23 is
        // whole (or infinite); a smaller one is whole exactly when truncating it to int32 loses nothing.
        // NaN fails both tests. The select keeps the int32 conversion in range.
        // Bitwise, not short-circuit, operators keep the loop free of branches so that it vectorizes.
        const float magnitude = std::fabs(value);
        // value if its magnitude is below 2**23, else 0, as a bit mask (a ternary here stops vectorization).
        const uint32_t smallBits = bits & (0U - static_cast<uint32_t>(magnitude < kAllWholeMagnitude));
        const auto small = c10::bit_cast<float>(smallBits);
        const int32_t whole = static_cast<int32_t>(magnitude >= kAllWholeMagnitude) |
                              static_cast<int32_t>(static_cast<float>(static_cast<int32_t>(small)) == value);
        notIntegral[column] |= whole ^ 1;
        negativeZero[column] |= static_cast<int32_t>(bits == kNegativeZeroBits);
        hasNan[column] |= static_cast<int32_t>(value != value);
    }
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> losslessColumnStats(
    const torch::Tensor& features) {
    checkFloatMatrix(features, "features");
    const int64_t numRows = features.size(0);
    const int64_t width = features.size(1);
    const int64_t rowStride = features.stride(0);
    const float* data = features.data_ptr<float>();

    // One block of rows per thread. Each block accumulates into its own vectors (a few KB, in L1), which are
    // allocated by the thread that uses them: blocks sharing a cache line would contend for it on every row.
    // The blocks are merged at the end.
    const int64_t numBlocks = numRowBlocks(numRows);
    std::vector<std::vector<float>> minimum(numBlocks);
    std::vector<std::vector<float>> maximum(numBlocks);
    // Flags are int32 so that they vectorize in lanes of the same width as the float values.
    std::vector<std::vector<int32_t>> notIntegral(numBlocks);
    std::vector<std::vector<int32_t>> negativeZero(numBlocks);
    std::vector<std::vector<int32_t>> hasNan(numBlocks);

    runRowBlocks(numRows, numBlocks, [&](int64_t block, int64_t rowBegin, int64_t rowEnd) {
        minimum[block].assign(width, std::numeric_limits<float>::infinity());
        maximum[block].assign(width, -std::numeric_limits<float>::infinity());
        notIntegral[block].assign(width, 0);
        negativeZero[block].assign(width, 0);
        hasNan[block].assign(width, 0);
        for (int64_t row = rowBegin; row < rowEnd; ++row) {
            scanRow(c10::ArrayRef<float>(data + row * rowStride, width),
                    minimum[block].data(),
                    maximum[block].data(),
                    notIntegral[block].data(),
                    negativeZero[block].data(),
                    hasNan[block].data());
        }
    });

    auto doubleOptions = torch::TensorOptions().dtype(torch::kFloat64);
    torch::Tensor minimumOut = torch::full({width}, std::numeric_limits<double>::infinity(), doubleOptions);
    torch::Tensor maximumOut = torch::full({width}, -std::numeric_limits<double>::infinity(), doubleOptions);
    torch::Tensor integralOut = torch::ones({width}, torch::kBool);
    torch::Tensor negativeZeroOut = torch::zeros({width}, torch::kBool);
    if (numRows == 0) {
        return {minimumOut, maximumOut, integralOut, negativeZeroOut};
    }
    auto* minimumData = minimumOut.data_ptr<double>();
    auto* maximumData = maximumOut.data_ptr<double>();
    auto* integralData = integralOut.data_ptr<bool>();
    auto* negativeZeroData = negativeZeroOut.data_ptr<bool>();
    for (int64_t column = 0; column < width; ++column) {
        float columnMinimum = std::numeric_limits<float>::infinity();
        float columnMaximum = -std::numeric_limits<float>::infinity();
        bool nan = false;
        for (int64_t block = 0; block < numBlocks; ++block) {
            columnMinimum = std::min(columnMinimum, minimum[block][column]);
            columnMaximum = std::max(columnMaximum, maximum[block][column]);
            nan = nan || hasNan[block][column] != 0;
            integralData[column] = integralData[column] && notIntegral[block][column] == 0;
            negativeZeroData[column] = negativeZeroData[column] || negativeZero[block][column] != 0;
        }
        // torch.amin and torch.amax propagate NaN.
        minimumData[column] = nan ? std::numeric_limits<double>::quiet_NaN() : columnMinimum;
        maximumData[column] = nan ? std::numeric_limits<double>::quiet_NaN() : columnMaximum;
    }
    return {minimumOut, maximumOut, integralOut, negativeZeroOut};
}

void losslessEncode(const torch::Tensor& features,
                    const torch::Tensor& out,
                    int64_t outByteOffset,
                    const std::vector<LosslessEncodingGroup>& encodingGroups,
                    const std::optional<torch::Tensor>& remainingOut,
                    const std::vector<LosslessColumnRun>& remainingColumnRuns) {
    checkFloatMatrix(features, "features");
    checkByteMatrix(out, "out");
    if (out.size(0) != features.size(0) || outByteOffset < 0 || outByteOffset % 4 != 0) {
        throw std::invalid_argument("out must have the rows of features and a 4-byte aligned offset");
    }
    std::vector<EncodingGroup> parsedEncodingGroups;
    parsedEncodingGroups.reserve(encodingGroups.size());
    for (const auto& [encoding, byteOffset, columnRuns] : encodingGroups) {
        parsedEncodingGroups.push_back(
            makeEncodingGroup(encoding, byteOffset, columnRuns, features.size(1), out.size(1) - outByteOffset));
    }
    // The encoding groups must tile the region from byte 0 with no gap or overlap. The kernel then zeroes the bytes
    // after the last group, so it writes every byte of out[:, outByteOffset:] and out needs no zero fill beforehand.
    std::vector<std::pair<int64_t, int64_t>> byteRanges;
    byteRanges.reserve(parsedEncodingGroups.size());
    for (const EncodingGroup& group : parsedEncodingGroups) {
        byteRanges.emplace_back(group.byteOffset, group.numBytes);
    }
    std::sort(byteRanges.begin(), byteRanges.end());
    int64_t usedBytes = 0;
    for (const auto& [byteOffset, numBytes] : byteRanges) {
        if (byteOffset != usedBytes) {
            throw std::invalid_argument(
                "lossless encoding groups must cover their bytes from 0 with no gap or overlap");
        }
        usedBytes += numBytes;
    }
    const int64_t paddingBytes = out.size(1) - outByteOffset - usedBytes;
    std::optional<EncodingGroup> remainingEncodingGroup;
    uint8_t* remainingData = nullptr;
    int64_t remainingStride = 0;
    if (remainingOut.has_value()) {
        checkFloatMatrix(*remainingOut, "remaining_out");
        if (remainingOut->size(0) != features.size(0)) {
            throw std::invalid_argument("remaining_out must have the rows of features");
        }
        remainingEncodingGroup = makeEncodingGroup(LosslessEncoding::Float32,
                                                   /*byteOffset=*/0,
                                                   remainingColumnRuns,
                                                   features.size(1),
                                                   remainingOut->size(1) * static_cast<int64_t>(sizeof(float)));
        remainingData = reinterpret_cast<uint8_t*>(remainingOut->data_ptr<float>());
        remainingStride = remainingOut->stride(0) * static_cast<int64_t>(sizeof(float));
    } else if (!remainingColumnRuns.empty()) {
        throw std::invalid_argument("remaining_column_runs needs remaining_out");
    }
    const float* featureData = features.data_ptr<float>();
    const int64_t featureStride = features.stride(0);
    uint8_t* outData = out.data_ptr<uint8_t>() + outByteOffset;
    const int64_t outStride = out.stride(0);

    const int64_t numRows = features.size(0);
    runRowBlocks(numRows, numRowBlocks(numRows), [&](int64_t /*block*/, int64_t rowBegin, int64_t rowEnd) {
        for (int64_t row = rowBegin; row < rowEnd; ++row) {
            const c10::ArrayRef<float> source(featureData + row * featureStride, features.size(1));
            uint8_t* rowBytes = outData + row * outStride;
            for (const EncodingGroup& group : parsedEncodingGroups) {
                uint8_t* groupBytes = rowBytes + group.byteOffset;
                switch (group.encoding) {
                    case LosslessEncoding::Float32:
                        encodeColumnRuns<float, 0>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Int32:
                        encodeColumnRuns<int32_t, 0>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Int16:
                        encodeColumnRuns<int16_t, 0>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Int8:
                        encodeColumnRuns<int8_t, 0>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Uint8:
                        encodeColumnRuns<uint8_t, 0>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Uint8Bias1:
                        encodeColumnRuns<uint8_t, 1>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Bit:
                        encodeBits(source, groupBytes, group);
                        break;
                }
            }
            if (paddingBytes > 0) {
                std::memset(rowBytes + usedBytes, 0, paddingBytes);
            }
            if (remainingEncodingGroup.has_value()) {
                encodeColumnRuns<float, 0>(source, remainingData + row * remainingStride, *remainingEncodingGroup);
            }
        }
    });
}

} // namespace gigl
