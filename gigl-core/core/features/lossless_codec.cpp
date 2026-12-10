#include "lossless_codec.h"

#include <ATen/Parallel.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace gigl {

namespace {

// Rows per block below which another thread costs more than it saves.
constexpr int64_t kMinRowsPerBlock = 1024;

// Number of row blocks to split numRows into: one per torch intra-op thread (torch.get_num_threads()), but no block
// smaller than kMinRowsPerBlock, and at least one.
int64_t numRowBlocks(int64_t numRows) {
    return std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), numRows / kMinRowsPerBlock));
}

// Calls body(block, rowBegin, rowEnd) for each of numBlocks equal row blocks of numRows, each block on its own thread
// (block 0 on the calling thread), and rethrows the first exception. Plain threads rather than at::parallel_for:
// at::parallel_for runs serially unless the extension links OpenMP, which gigl-core does not. Starting the threads
// costs about 1 ms per call at 16 threads, and plain threads that block in join() slow down less than spinning OpenMP
// threads when a process is given more threads than it has cores.
template<typename Body>
void runRowBlocks(int64_t numRows, int64_t numBlocks, const Body& body) {
    std::exception_ptr firstError;
    std::mutex errorMutex;
    auto runBlock = [&](int64_t block) {
        try {
            body(block, numRows * block / numBlocks, numRows * (block + 1) / numBlocks);
        } catch (...) {
            const std::lock_guard<std::mutex> lock(errorMutex);
            if (!firstError) {
                firstError = std::current_exception();
            }
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(numBlocks - 1);
    for (int64_t block = 1; block < numBlocks; ++block) {
        threads.emplace_back(runBlock, block);
    }
    runBlock(0);
    for (std::thread& thread : threads) {
        thread.join();
    }
    if (firstError) {
        std::rethrow_exception(firstError);
    }
}

// Every float32 of magnitude at least 2**23 is a whole number.
constexpr float kAllWholeMagnitude = 8388608.0F;
constexpr uint32_t kNegativeZeroBits = 0x80000000U;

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

struct Run {
    int64_t column;   // feature column (encode) or output column (decode)
    int64_t position; // position within the group
    int64_t length;
};

struct Group {
    LosslessEncoding encoding;
    int64_t byteOffset;
    int64_t numColumns;
    std::vector<Run> runs;
    // Matrix column of every position, for groups whose runs are short.
    std::vector<int64_t> columns;
    // Whether to copy run by run (vectorized) instead of column by column (one indexed load or store per column).
    // Short runs cost more in loop overhead than the vectorized copy saves.
    bool byRuns;
};

// Mean run length from which a group is copied run by run.
constexpr int64_t kMinMeanRunLength = 8;

std::vector<Run> toRuns(const torch::Tensor& runs) {
    if (runs.device().type() != torch::kCPU || runs.scalar_type() != torch::kInt64 || runs.dim() != 2 ||
        runs.size(1) != 3) {
        throw std::invalid_argument("runs must be an int64 [numRuns, 3] CPU tensor");
    }
    auto contiguous = runs.contiguous();
    const int64_t* data = contiguous.data_ptr<int64_t>();
    std::vector<Run> result;
    for (int64_t i = 0; i < runs.size(0); ++i) {
        result.push_back(Run{data[3 * i], data[3 * i + 1], data[3 * i + 2]});
    }
    return result;
}

std::vector<Group> toGroups(const std::vector<LosslessGroup>& groups, int64_t columnLimit, int64_t byteLimit) {
    std::vector<Group> result;
    for (const auto& [encoding, byteOffset, runs] : groups) {
        if (encoding < 0 || encoding > static_cast<int64_t>(LosslessEncoding::Bit)) {
            throw std::invalid_argument("unknown lossless encoding code " + std::to_string(encoding));
        }
        Group group{static_cast<LosslessEncoding>(encoding), byteOffset, 0, toRuns(runs), {}, false};
        for (const Run& run : group.runs) {
            if (run.column < 0 || run.length < 0 || run.position < 0 || run.column + run.length > columnLimit) {
                throw std::invalid_argument("a lossless column run is out of range");
            }
            group.numColumns = std::max(group.numColumns, run.position + run.length);
        }
        group.columns.assign(group.numColumns, 0);
        for (const Run& run : group.runs) {
            for (int64_t k = 0; k < run.length; ++k) {
                group.columns[run.position + k] = run.column + k;
            }
        }
        group.byRuns = group.numColumns >= kMinMeanRunLength * static_cast<int64_t>(group.runs.size());
        static constexpr int64_t kElementBytes[] = {4, 4, 2, 1, 1, 1, 0};
        int64_t elementBytes = kElementBytes[encoding];
        int64_t groupBytes = elementBytes == 0 ? (group.numColumns + 7) / 8 : group.numColumns * elementBytes;
        if (byteOffset < 0 || byteOffset + groupBytes > byteLimit ||
            (elementBytes > 1 && byteOffset % elementBytes != 0)) {
            throw std::invalid_argument("a lossless group's bytes are out of range or misaligned");
        }
        result.push_back(std::move(group));
    }
    return result;
}

template<typename Stored, int bias>
inline void encodeRuns(const float* __restrict source, uint8_t* __restrict groupBytes, const Group& group) {
    auto* destination = reinterpret_cast<Stored*>(groupBytes);
    if (!group.byRuns) {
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
    for (const Run& run : group.runs) {
        const float* from = source + run.column;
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

inline void encodeBits(const float* __restrict source, uint8_t* __restrict groupBytes, const Group& group) {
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

template<typename Stored, int bias>
inline void decodeRuns(const uint8_t* __restrict groupBytes, float* __restrict destination, const Group& group) {
    const auto* source = reinterpret_cast<const Stored*>(groupBytes);
    if (!group.byRuns) {
        const int64_t* columns = group.columns.data();
        for (int64_t k = 0; k < group.numColumns; ++k) {
            if constexpr (bias == 0) {
                destination[columns[k]] = static_cast<float>(source[k]);
            } else {
                destination[columns[k]] = static_cast<float>(source[k]) - static_cast<float>(bias);
            }
        }
        return;
    }
    for (const Run& run : group.runs) {
        const Stored* from = source + run.position;
        float* to = destination + run.column;
        for (int64_t k = 0; k < run.length; ++k) {
            if constexpr (bias == 0) {
                to[k] = static_cast<float>(from[k]);
            } else {
                to[k] = static_cast<float>(from[k]) - static_cast<float>(bias);
            }
        }
    }
}

inline void decodeBits(const uint8_t* __restrict groupBytes, float* __restrict destination, const Group& group) {
    const int64_t* columns = group.columns.data();
    for (int64_t position = 0; position < group.numColumns; ++position) {
        destination[columns[position]] = static_cast<float>((groupBytes[position >> 3] >> (position & 7)) & 1);
    }
}

// Folds one row into the per-column accumulators of a block. The accumulators are function parameters so that
// __restrict applies and the loop vectorizes without runtime alias checks.
inline void scanRow(const float* __restrict values,
                    float* __restrict minimum,
                    float* __restrict maximum,
                    int32_t* __restrict notIntegral,
                    int32_t* __restrict negativeZero,
                    int32_t* __restrict hasNan,
                    int64_t width) {
    for (int64_t column = 0; column < width; ++column) {
        const float value = values[column];
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        minimum[column] = value < minimum[column] ? value : minimum[column];
        maximum[column] = value > maximum[column] ? value : maximum[column];
        // value == floor(value) without floor (which needs SSE4.1): a magnitude of at least 2**23 is
        // whole (or infinite); a smaller one is whole exactly when truncating it to int32 loses nothing.
        // NaN fails both tests. The select keeps the int32 conversion in range.
        // Bitwise, not short-circuit, operators keep the loop free of branches so that it vectorizes.
        const float magnitude = std::fabs(value);
        // value if its magnitude is below 2**23, else 0, as a bit mask (a ternary here stops vectorization).
        const uint32_t smallBits = bits & (0U - static_cast<uint32_t>(magnitude < kAllWholeMagnitude));
        float small;
        std::memcpy(&small, &smallBits, sizeof(small));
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
            scanRow(data + row * rowStride,
                    minimum[block].data(),
                    maximum[block].data(),
                    notIntegral[block].data(),
                    negativeZero[block].data(),
                    hasNan[block].data(),
                    width);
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
                    const std::vector<LosslessGroup>& groups,
                    const std::optional<torch::Tensor>& remainingOut,
                    const std::optional<torch::Tensor>& remainingRuns) {
    checkFloatMatrix(features, "features");
    checkByteMatrix(out, "out");
    if (out.size(0) != features.size(0) || outByteOffset < 0 || outByteOffset % 4 != 0) {
        throw std::invalid_argument("out must have the rows of features and a 4-byte aligned offset");
    }
    const std::vector<Group> parsedGroups = toGroups(groups, features.size(1), out.size(1) - outByteOffset);
    std::vector<Run> parsedRemaining;
    float* remainingData = nullptr;
    int64_t remainingStride = 0;
    if (remainingOut.has_value()) {
        checkFloatMatrix(*remainingOut, "remaining_out");
        if (!remainingRuns.has_value() || remainingOut->size(0) != features.size(0)) {
            throw std::invalid_argument("remaining_out needs remaining_runs and the rows of features");
        }
        parsedRemaining = toRuns(*remainingRuns);
        for (const Run& run : parsedRemaining) {
            if (run.column < 0 || run.position < 0 || run.length < 0 || run.column + run.length > features.size(1) ||
                run.position + run.length > remainingOut->size(1)) {
                throw std::invalid_argument("a remaining column run is out of range");
            }
        }
        remainingData = remainingOut->data_ptr<float>();
        remainingStride = remainingOut->stride(0);
    }
    const float* featureData = features.data_ptr<float>();
    const int64_t featureStride = features.stride(0);
    uint8_t* outData = out.data_ptr<uint8_t>() + outByteOffset;
    const int64_t outStride = out.stride(0);

    const int64_t numRows = features.size(0);
    runRowBlocks(numRows, numRowBlocks(numRows), [&](int64_t /*block*/, int64_t rowBegin, int64_t rowEnd) {
        for (int64_t row = rowBegin; row < rowEnd; ++row) {
            const float* source = featureData + row * featureStride;
            uint8_t* rowBytes = outData + row * outStride;
            for (const Group& group : parsedGroups) {
                uint8_t* groupBytes = rowBytes + group.byteOffset;
                switch (group.encoding) {
                    case LosslessEncoding::Float32:
                        encodeRuns<float, 0>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Int32:
                        encodeRuns<int32_t, 0>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Int16:
                        encodeRuns<int16_t, 0>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Int8:
                        encodeRuns<int8_t, 0>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Uint8:
                        encodeRuns<uint8_t, 0>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Uint8Bias1:
                        encodeRuns<uint8_t, 1>(source, groupBytes, group);
                        break;
                    case LosslessEncoding::Bit:
                        encodeBits(source, groupBytes, group);
                        break;
                }
            }
            if (remainingData != nullptr) {
                float* remainingRow = remainingData + row * remainingStride;
                for (const Run& run : parsedRemaining) {
                    std::memcpy(remainingRow + run.position, source + run.column, sizeof(float) * run.length);
                }
            }
        }
    });
}

void losslessDecode(const torch::Tensor& rows, const torch::Tensor& out, const std::vector<LosslessGroup>& groups) {
    checkByteMatrix(rows, "rows");
    checkFloatMatrix(out, "out");
    if (out.size(0) != rows.size(0)) {
        throw std::invalid_argument("out must have the rows of rows");
    }
    const std::vector<Group> parsedGroups = toGroups(groups, out.size(1), rows.size(1));
    const auto* rowData = rows.data_ptr<uint8_t>();
    const int64_t rowStride = rows.stride(0);
    auto* outData = out.data_ptr<float>();
    const int64_t outStride = out.stride(0);

    const int64_t numRows = rows.size(0);
    runRowBlocks(numRows, numRowBlocks(numRows), [&](int64_t /*block*/, int64_t rowBegin, int64_t rowEnd) {
        for (int64_t row = rowBegin; row < rowEnd; ++row) {
            const uint8_t* rowBytes = rowData + row * rowStride;
            float* destination = outData + row * outStride;
            for (const Group& group : parsedGroups) {
                const uint8_t* groupBytes = rowBytes + group.byteOffset;
                switch (group.encoding) {
                    case LosslessEncoding::Float32:
                        decodeRuns<float, 0>(groupBytes, destination, group);
                        break;
                    case LosslessEncoding::Int32:
                        decodeRuns<int32_t, 0>(groupBytes, destination, group);
                        break;
                    case LosslessEncoding::Int16:
                        decodeRuns<int16_t, 0>(groupBytes, destination, group);
                        break;
                    case LosslessEncoding::Int8:
                        decodeRuns<int8_t, 0>(groupBytes, destination, group);
                        break;
                    case LosslessEncoding::Uint8:
                        decodeRuns<uint8_t, 0>(groupBytes, destination, group);
                        break;
                    case LosslessEncoding::Uint8Bias1:
                        decodeRuns<uint8_t, 1>(groupBytes, destination, group);
                        break;
                    case LosslessEncoding::Bit:
                        decodeBits(groupBytes, destination, group);
                        break;
                }
            }
        }
    });
}

} // namespace gigl
