"""Pins the native lossless kernels (``gigl_core.lossless_codec``) to the torch implementation they replace on the CPU."""

import random
import unittest
from unittest import mock

import torch
from absl.testing import absltest
from parameterized import parameterized

from gigl.common.utils.feature_quantization import lossless
from gigl.common.utils.feature_quantization.lossless import ColumnStats, FeatureCodec
from gigl.common.utils.feature_quantization.lossless_compression import (
    _compress_lossless_columns,
)
from tests.test_assets.test_case import TestCase

# Values at every edge of the scan and of each encoding: signed zeros, non-finite values, fractions, denormals, the
# magnitude from which every float32 is whole (2**23), the bounds of each integer encoding and one past each.
_SPECIAL_VALUES: list[float] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    2.5,
    float("nan"),
    float("inf"),
    float("-inf"),
    1e-45,
    1e-30,
    8388607.5,
    -8388607.5,
    2.0**23,
    2.0**23 + 2,
    2.0**24,
    2.0**31,
    -(2.0**31),
    2.0**31 - 128,
    2.0**31 - 256,
    3.4028234663852886e38,
    -3.4028234663852886e38,
    127.0,
    128.0,
    -128.0,
    -129.0,
    255.0,
    256.0,
    254.0,
    -2.0,
    32767.0,
    32768.0,
    -32768.0,
    -32769.0,
]

# Inclusive value ranges of the integer encodings, plus a narrow range that picks bit, int8 or uint8.
_INTEGER_RANGES: list[tuple[int, int]] = [
    (0, 1),
    (-128, 127),
    (0, 255),
    (-1, 254),
    (-32768, 32767),
    (-(2**31), 2**31 - 128),
    (-3, 3),
]


def _random_matrix(
    generator: random.Random, num_rows: int, num_columns: int
) -> torch.Tensor:
    """A float32 matrix whose columns are random ids of one encoding, dense values, or special values.

    Some id columns get one special value, so they may fall out of their encoding or out of every encoding.
    """
    features = torch.empty(num_rows, num_columns)
    for column in range(num_columns):
        kind = generator.randrange(3)
        if kind == 0:
            values = torch.randn(num_rows) * 10 ** generator.uniform(-3, 6)
        elif kind == 1:
            values = torch.tensor(
                [generator.choice(_SPECIAL_VALUES) for _ in range(num_rows)]
            )
        else:
            low, high = generator.choice(_INTEGER_RANGES)
            values = torch.randint(
                low, high + 1, (num_rows,), dtype=torch.int64
            ).float()
            if num_rows and generator.random() < 0.2:
                values[generator.randrange(num_rows)] = generator.choice(
                    _SPECIAL_VALUES
                )
        features[:, column] = values
    return features


def _interleaved_id_matrix(num_rows: int, interleaved: bool) -> torch.Tensor:
    """Ten columns of every integer encoding plus ten dense columns, in a shuffled or grouped column order."""
    columns: list[torch.Tensor] = []
    for low, high in _INTEGER_RANGES[:6]:
        for _ in range(10):
            column = torch.randint(
                low, high + 1, (num_rows,), dtype=torch.int64
            ).float()
            column[:2] = torch.tensor([float(low), float(high)])
            columns.append(column)
    for _ in range(10):
        columns.append(torch.randn(num_rows))
    if interleaved:
        order = torch.randperm(
            len(columns), generator=torch.Generator().manual_seed(0)
        ).tolist()
        columns = [columns[i] for i in order]
    return torch.stack(columns, dim=1)


class LosslessNativeTest(TestCase):
    def setUp(self) -> None:
        self._num_threads = torch.get_num_threads()
        torch.manual_seed(0)

    def tearDown(self) -> None:
        torch.set_num_threads(self._num_threads)

    def _assert_native_matches_torch(self, features: torch.Tensor) -> None:
        """Scan, encode and decode ``features`` through both paths and requires bit-identical results."""
        native_stats = ColumnStats.from_features(features)
        torch_stats = ColumnStats._from_features_torch(features)
        self.assertTrue(torch.equal(native_stats.integral, torch_stats.integral))
        self.assertTrue(
            torch.equal(native_stats.has_negative_zero, torch_stats.has_negative_zero)
        )
        # Values compare equal (so 0.0 == -0.0, which from_stats cannot tell apart) and NaN matches NaN.
        for native, reference in (
            (native_stats.minimum, torch_stats.minimum),
            (native_stats.maximum, torch_stats.maximum),
        ):
            self.assertTrue(
                bool(
                    ((native == reference) | (native.isnan() & reference.isnan())).all()
                )
            )

        codec = FeatureCodec.from_stats(native_stats)
        native_rows = codec.encode(features, validate=False)
        torch_rows = torch.zeros_like(native_rows)
        codec._encode_torch(features, torch_rows, validate=False)
        self.assertTrue(torch.equal(native_rows, torch_rows))

        native_decoded = codec.decode(native_rows)
        torch_decoded = torch.empty_like(native_decoded)
        codec._decode_torch(native_rows, torch_decoded)
        self.assertTrue(
            torch.equal(
                native_decoded.view(torch.int32), torch_decoded.view(torch.int32)
            )
        )

    @parameterized.expand([(0,), (1,), (2,), (7,), (1023,), (1024,), (1025,), (5000,)])
    def test_random_columns_with_special_values_match_torch(
        self, num_rows: int
    ) -> None:
        generator = random.Random(num_rows)
        for num_columns in (1, 2, 9, 33, 70):
            self._assert_native_matches_torch(
                _random_matrix(generator, num_rows, num_columns)
            )

    def test_every_special_value_alone_and_among_ids_matches_torch(self) -> None:
        columns: list[torch.Tensor] = []
        for value in _SPECIAL_VALUES:
            columns.append(torch.tensor([value, value, value]))
            columns.append(torch.tensor([3.0, value, -7.0]))
        self._assert_native_matches_torch(torch.stack(columns, dim=1))

    @parameterized.expand([("interleaved", True), ("grouped", False)])
    def test_column_order_matches_torch_at_one_four_and_32_threads(
        self, _: str, interleaved: bool
    ) -> None:
        features = _interleaved_id_matrix(5000, interleaved)
        for num_threads in (1, 4, 32):
            torch.set_num_threads(num_threads)
            self._assert_native_matches_torch(features)

    def test_strided_views_match_torch(self) -> None:
        wide = _random_matrix(random.Random(1), 3000, 40)
        self._assert_native_matches_torch(wide[::3])
        self._assert_native_matches_torch(wide[:, 5:30])

    def test_compression_of_float32_and_float64_inputs_gives_the_same_sidecar(
        self,
    ) -> None:
        # float32 input takes the native single-pass encode; float64 input takes the chunked torch encode.
        features = _interleaved_id_matrix(3000, interleaved=True)
        stats = ColumnStats.from_features(features)
        native_raw, native_packed, native_metadata = _compress_lossless_columns(
            features, None, None, stats, "test"
        )
        torch_raw, torch_packed, torch_metadata = _compress_lossless_columns(
            features.double(), None, None, stats, "test"
        )
        self.assertEqual(native_metadata, torch_metadata)
        assert native_packed is not None and torch_packed is not None
        assert native_raw is not None and torch_raw is not None
        self.assertTrue(torch.equal(native_packed, torch_packed))
        self.assertTrue(torch.equal(native_raw, torch_raw.float()))

    def test_float32_cpu_tensors_use_the_native_kernels(self) -> None:
        features = _interleaved_id_matrix(100, interleaved=True)
        with mock.patch.object(lossless, "_native", wraps=lossless._native) as native:
            codec = FeatureCodec.from_stats(ColumnStats.from_features(features))
            codec.decode(codec.encode(features, validate=False))
        native.column_stats.assert_called_once()
        native.encode.assert_called_once()
        native.decode.assert_called_once()

    def test_other_dtypes_validated_encodes_and_bfloat16_codecs_use_torch(self) -> None:
        features = _interleaved_id_matrix(100, interleaved=True)
        codec = FeatureCodec.from_stats(ColumnStats.from_features(features))
        bfloat16_codec = FeatureCodec(("bfloat16", "int8"))
        self.assertIsNone(bfloat16_codec.native_groups())
        with mock.patch.object(lossless, "_native") as native:
            ColumnStats.from_features(features.double())
            codec.encode(features, validate=True)
            bfloat16_codec.decode(bfloat16_codec.encode(torch.tensor([[1.5, -3.0]])))
        native.column_stats.assert_not_called()
        native.encode.assert_not_called()
        native.decode.assert_not_called()

    def test_torch_scan_keeps_its_accumulators_on_the_input_device(self) -> None:
        # A meta tensor stands in for a GPU tensor here: it is not on the CPU, and has no data to copy back. The scan
        # gets through every chunk only if its accumulators are on the input's device (a CPU accumulator raises a
        # RuntimeError for the device mismatch). It then fails at the final copy of the statistics to the CPU.
        for dtype in (torch.float32, torch.float64):
            features = torch.empty(10, 3, dtype=dtype, device="meta")
            with self.subTest(dtype=dtype):
                with self.assertRaises(NotImplementedError):
                    ColumnStats.from_features(features)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires a CUDA device")
    def test_cuda_tensors_use_torch(self) -> None:
        features = _interleaved_id_matrix(100, interleaved=True).cuda()
        with mock.patch.object(lossless, "_native") as native:
            stats = ColumnStats.from_features(features)
            codec = FeatureCodec.from_stats(stats)
            rows = codec.encode(features, validate=False)
            decoded = codec.decode(rows)
        native.column_stats.assert_not_called()
        native.encode.assert_not_called()
        native.decode.assert_not_called()
        self.assertEqual(rows.device, features.device)
        self.assertTrue(torch.equal(decoded.cpu(), features.cpu()))


if __name__ == "__main__":
    absltest.main()
