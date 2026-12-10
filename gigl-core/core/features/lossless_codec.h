// Single-pass CPU kernels for lossless feature compression: the column-statistics scan, the encode
// into packed uint8 rows, and the decode back to float32.
//
// The layout (which columns go to which byte offset as which encoding) is decided in Python by
// gigl.common.utils.feature_quantization.lossless.FeatureCodec; these kernels only execute it, one pass
// over the rows, split into row blocks that run on one thread each, up to torch.get_num_threads() threads.
// Results are bit-identical to the torch implementation in lossless.py.

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

namespace gigl {

// Encoding codes shared with lossless.py (_NATIVE_ENCODING_CODES).
enum class LosslessEncoding : int64_t {
    Float32 = 0,
    Int32 = 1,
    Int16 = 2,
    Int8 = 3,
    Uint8 = 4,
    Uint8Bias1 = 5,
    Bit = 6,
};

// One encoding group of a packed row: its encoding, the byte offset of the group in the packed row,
// and its column runs as an int64 [numRuns, 3] tensor of (feature column, position in group, length).
using LosslessGroup = std::tuple<int64_t, int64_t, torch::Tensor>;

// Per-column statistics of a float32 [N, D] matrix (unit column stride): minimum and maximum as float64
// (NaN when the column holds a NaN), whether every value is a whole number (False for NaN, True for
// +-inf, as x == floor(x)), and whether some value is -0.0. Zero rows give +inf, -inf, True, False.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> losslessColumnStats(
    const torch::Tensor& features);

// Writes each group's columns of float32 features [N, D] into the uint8 rows out [N, W] at outByteOffset plus
// the group's byte offset, and, when remainingOut is given, copies the float32 columns named by remainingRuns
// (feature column, position in remainingOut, length) into remainingOut [N, R].
// Values must already be known to fit their encoding (no range check: an out-of-range value is undefined).
void losslessEncode(const torch::Tensor& features,
                    const torch::Tensor& out,
                    int64_t outByteOffset,
                    const std::vector<LosslessGroup>& groups,
                    const std::optional<torch::Tensor>& remainingOut,
                    const std::optional<torch::Tensor>& remainingRuns);

// Inverse of losslessEncode for one packed region: reads uint8 rows [N, W] and writes float32 into out [N, C].
// For decode, a run is (output column, position in group, length).
void losslessDecode(const torch::Tensor& rows, const torch::Tensor& out, const std::vector<LosslessGroup>& groups);

} // namespace gigl
