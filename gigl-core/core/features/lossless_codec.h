// CPU kernels for lossless feature compression: one scan of the raw feature matrix for per-column statistics, then
// one encode that writes the packed uint8 rows.
//
// The layout (which columns go to which byte offset as which encoding) is decided in Python by
// gigl.common.utils.feature_quantization.lossless.FeatureCodec; these kernels only execute it.
//
// How the pieces fit together
// ---------------------------
//
//   ColumnStats.from_features (lossless.py) -> column_stats -> losslessColumnStats
//       per-column minimum, maximum, integrality and -0.0 flag, merged over ranks in Python
//   FeatureCodec.from_stats (lossless.py)
//       picks each column's encoding and lays the encodings out as encoding groups
//   _compress_lossless_columns (lossless_compression.py) -> encode -> losslessEncode
//       writes the packed columns and copies the columns that stay float32, in one read of the matrix
//
// Names
// -----
//
// - Feature column: a column of the input float32 matrix `features` [N, D].
// - Encoding group (EncodingGroup, LosslessEncodingGroup): the columns of one encoding, stored side by side in each
//   packed row from the encoding group's byte offset. The column at position p of an encoding group is element p of
//   the group's array of the encoded type (bit p % 8 of byte p / 8 for `Bit`). FeatureCodec puts encoding groups in a
//   fixed order and aligns each to its element size.
// - Column run (ColumnRun, LosslessColumnRun): consecutive feature columns stored at consecutive positions of one
//   encoding group. An encoding group whose feature columns are 4, 5, 6 and 9 has two column runs:
//   (column 4, position 0, length 3) and (column 9, position 3, length 1). A long column run is a plain strided loop
//   that vectorizes; an encoding group of many short column runs is instead copied column by column through a list of
//   its feature columns (EncodingGroup::columns), which costs less than a loop per column run.
// - Remaining columns: the feature columns that stay float32 outside the packed row. The encode copies them into
//   `remaining_out` as one more float32 encoding group, so the same column run logic applies.
// - Row block: a range of rows that one thread handles. Rows are independent, so blocks need no locking; the scan
//   keeps per-block statistics and merges them at the end.
//
// Scan statistics are equal to torch's (amin, amax, x == floor(x), and a -0.0 bit test), with two differences that
// FeatureCodec.from_stats never reads: a NaN minimum or maximum is the canonical quiet NaN, and the minimum or maximum
// of a column with both 0.0 and -0.0 can be either zero (such a column stays float32 because of its -0.0).

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

namespace gigl {

// How a group stores its columns. Python reads these names through the binding (gigl_core.lossless_codec.Encoding),
// so this enum is the one list of the encodings the kernels support. Each name is a FeatureCodec encoding name.
enum class LosslessEncoding : int64_t {
    Float32 = 0,
    Int32 = 1,
    Int16 = 2,
    Int8 = 3,
    Uint8 = 4,
    Uint8Bias1 = 5,
    Bit = 6,
};

// A column run: `length` consecutive feature columns, from `firstColumn`, that are stored at consecutive positions of
// an encoding group, from `firstPosition`. As a tuple: (firstColumn, firstPosition, length).
using LosslessColumnRun = std::tuple<int64_t, int64_t, int64_t>;

// One encoding group of a packed row: its encoding, its byte offset in the packed row, and its column runs.
using LosslessEncodingGroup = std::tuple<LosslessEncoding, int64_t, std::vector<LosslessColumnRun>>;

// Per-column statistics of a float32 [N, D] matrix (unit column stride): minimum and maximum as float64
// (NaN when the column holds a NaN), whether every value is a whole number (False for NaN, True for
// +-inf, as x == floor(x)), and whether some value is -0.0. Zero rows give +inf, -inf, True, False.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> losslessColumnStats(
    const torch::Tensor& features);

// Writes each encoding group's columns of float32 features [N, D] into the uint8 rows out [N, W] at outByteOffset plus
// the encoding group's byte offset, and, when remainingOut is given, copies the float32 columns named by
// remainingColumnRuns into remainingOut [N, R] (a column run's positions are columns of remainingOut).
// The encoding groups must cover the bytes from outByteOffset with no gap or overlap; the bytes after the last
// encoding group are set to zero. The column runs of an encoding group must cover its positions from 0 with no gap or
// overlap; FeatureCodec.native_encoding_groups and column_runs always build them that way, and the kernel does not
// check it. So every byte of out[:, outByteOffset:] is written, and out can come from torch::empty.
// Values must already be known to fit their encoding (no range check: an out-of-range value is undefined).
void losslessEncode(const torch::Tensor& features,
                    const torch::Tensor& out,
                    int64_t outByteOffset,
                    const std::vector<LosslessEncodingGroup>& encodingGroups,
                    const std::optional<torch::Tensor>& remainingOut,
                    const std::vector<LosslessColumnRun>& remainingColumnRuns);

} // namespace gigl
