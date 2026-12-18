import pickle
import unittest
from typing import Optional

import torch
from absl.testing import absltest
from gigl_core import lossless_codec as native_lossless_codec
from parameterized import parameterized

from gigl.common.utils.feature_quantization.lossless import (
    ColumnStats,
    FeatureCodec,
    narrowest_integer_encoding,
)
from tests.test_assets.test_case import TestCase


def _encode_with_native_kernel(
    codec: FeatureCodec, features: torch.Tensor
) -> torch.Tensor:
    """Packs every column of float32 ``features`` ``[N, codec.num_columns]`` into ``uint8`` ``[N, codec.row_bytes]``.

    The values are not range-checked: they must fit the codec's encodings, as they do for a codec from
    ``FeatureCodec.from_stats`` of the same data.

    Args:
        codec: The layout to pack with.
        features: The float32 CPU matrix to pack; column ``i`` is codec column ``i``.

    Returns:
        The packed rows.
    """
    packed = torch.empty(features.shape[0], codec.row_bytes, dtype=torch.uint8)
    native_lossless_codec.encode(
        features,
        packed,
        0,
        codec.native_encoding_groups(range(codec.num_columns)),
    )
    return packed


# A miniature feature set: real-valued columns around categorical id blocks of every width. Every
# id block has an out-of-vocabulary id of -1, like a vocabulary feature.
#   columns 0-4 dense | 5-7 ids in [-1, 70] | 8-9 dense | 10-13 ids in [-1, 210]
#   | 14-16 ids in [-1, 1247] | 17 dense | 18-19 ids in [-1, 265771] | 20-21 ids in [0, 300]
#   | 22-30 one-hot (0 or 1)
_FEATURES: list[tuple[str, int, Optional[tuple[int, int]]]] = [
    ("dense_a", 5, None),
    ("small_ids", 3, (-1, 70)),
    ("dense_b", 2, None),
    ("byte_ids", 4, (-1, 210)),
    ("short_ids", 3, (-1, 1247)),
    ("dense_c", 1, None),
    ("wide_ids", 2, (-1, 265771)),
    ("unsigned_ids", 2, (0, 300)),
    ("one_hot", 9, (0, 1)),
]
_NUM_COLUMNS = sum(width for _, width, _ in _FEATURES)
_EXPECTED_ENCODINGS = (
    ["float32"] * 5
    + ["int8"] * 3
    + ["float32"] * 2
    + ["uint8_bias1"] * 4
    + ["int16"] * 3
    + ["float32"]
    + ["int32"] * 2
    + ["int16"] * 2
    + ["bit"] * 9
)


def _features(num_rows: int, seed: int) -> torch.Tensor:
    """Float32 rows: gaussian dense columns (plus inf, NaN, -0.0) and ids that hit both ends of their range."""
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(num_rows, _NUM_COLUMNS, generator=generator)
    features[0, 0] = float("inf")
    features[1, 1] = float("nan")
    features[2, 2] = -0.0
    column = 0
    for _, width, domain in _FEATURES:
        if domain is not None:
            low, high = domain
            ids = torch.randint(
                low, high + 1, (num_rows, width), generator=generator
            ).float()
            ids[3], ids[4] = low, high
            features[:, column : column + width] = ids
        column += width
    return features


def _fit(features: torch.Tensor) -> FeatureCodec:
    return FeatureCodec.from_stats(ColumnStats.from_features(features))


def _same_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
    return torch.equal(left.view(torch.int32), right.view(torch.int32))


class FeatureCodecTest(TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.features = _features(1000, seed=0)
        self.codec = _fit(self.features)

    def test_narrowest_encoding_is_chosen_per_column_and_rows_shrink(self) -> None:
        self.assertEqual(list(self.codec.column_encodings), _EXPECTED_ENCODINGS)
        # 8 float32 + 2 int32 = 40 B, then 5 int16 = 10 B, then 7 one-byte columns, then 9 bits in
        # 2 bytes, padded to 4.
        self.assertEqual(self.codec.row_bytes, 60)
        self.assertEqual(narrowest_integer_encoding(0, 1), "bit")
        self.assertEqual(narrowest_integer_encoding(0, 0), "bit")
        self.assertEqual(narrowest_integer_encoding(-1, 1), "int8")
        self.assertEqual(narrowest_integer_encoding(0, 200), "uint8")
        self.assertLess(self.codec.row_bytes, 4 * _NUM_COLUMNS)

    def test_round_trip_is_bit_exact_including_extremes_and_non_finite_dense(
        self,
    ) -> None:
        packed = _encode_with_native_kernel(self.codec, self.features)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.shape, (1000, self.codec.row_bytes))
        decoded = self.codec.decode(packed)
        self.assertEqual(decoded.dtype, torch.float32)
        self.assertTrue(_same_bits(decoded, self.features))

    def test_round_trip_covers_domain_edges(self) -> None:
        features = _features(8, seed=1)
        column = 5  # ids in [-1, 70]
        features[:, column] = torch.tensor(
            [-1.0, 0.0, 1.0, 70.0, -1.0, 70.0, 0.0, 69.0]
        )
        column = 18  # ids in [-1, 265771]
        features[:, column] = torch.tensor(
            [-1.0, 0.0, 255.0, 256.0, 65535.0, 65536.0, 265771.0, -1.0]
        )
        codec = _fit(features)
        self.assertTrue(
            _same_bits(
                codec.decode(_encode_with_native_kernel(codec, features)), features
            )
        )

    def test_decode_handles_gathered_strided_misaligned_and_column_strided_rows(
        self,
    ) -> None:
        packed = _encode_with_native_kernel(self.codec, self.features)
        index = torch.tensor([999, 0, 17, 17, 500, 3])
        self.assertTrue(
            _same_bits(self.codec.decode(packed[index]), self.features[index])
        )
        # A strided view of the packed matrix (every other row) is not contiguous.
        self.assertTrue(_same_bits(self.codec.decode(packed[::2]), self.features[::2]))

        # Rows that start one byte into a larger buffer cannot be reinterpreted in place.
        buffer = torch.zeros(10 * self.codec.row_bytes + 1, dtype=torch.uint8)
        buffer[1:] = packed[:10].flatten()
        shifted = buffer[1:].view(10, self.codec.row_bytes)
        self.assertTrue(shifted.storage_offset() % 4 != 0)
        self.assertTrue(_same_bits(self.codec.decode(shifted), self.features[:10]))

        # Every packed byte of a row pair interleaved into one wider tensor: columns are not contiguous.
        interleaved = torch.stack([packed[:10], packed[:10]], dim=-1)[:, :, 0]
        self.assertNotEqual(interleaved.stride(1), 1)
        self.assertTrue(_same_bits(self.codec.decode(interleaved), self.features[:10]))

    def test_bit_columns_pack_eight_per_byte_least_significant_bit_first(self) -> None:
        for num_bit_columns in (1, 7, 8, 9, 17):
            codec = FeatureCodec(("float32", "int16") + ("bit",) * num_bit_columns)
            generator = torch.Generator().manual_seed(num_bit_columns)
            bits = torch.randint(0, 2, (50, num_bit_columns), generator=generator)
            features = torch.cat([torch.randn(50, 2), bits.float()], dim=1)
            features[:, 1] = torch.randint(-300, 300, (50,), generator=generator)
            packed = _encode_with_native_kernel(codec, features)
            num_bit_bytes = (num_bit_columns + 7) // 8
            self.assertEqual(codec.row_bytes, (4 + 2 + num_bit_bytes + 3) // 4 * 4)
            self.assertTrue(_same_bits(codec.decode(packed), features))
            # The bit group sits after the 4-byte and 2-byte groups.
            bit_bytes = packed[:, 6 : 6 + num_bit_bytes]
            for column in range(num_bit_columns):
                stored = (bit_bytes[:, column // 8] >> (column % 8)) & 1
                self.assertTrue(torch.equal(stored.long(), bits[:, column]))
            # Padding bits of the last byte stay zero.
            if num_bit_columns % 8:
                self.assertTrue(
                    torch.equal(
                        bit_bytes[:, -1] >> (num_bit_columns % 8),
                        torch.zeros(50, dtype=torch.uint8),
                    )
                )

    def test_empty_batch_round_trips(self) -> None:
        empty = self.features[:0]
        decoded = self.codec.decode(_encode_with_native_kernel(self.codec, empty))
        self.assertEqual(decoded.shape, (0, _NUM_COLUMNS))

    @parameterized.expand(
        [
            ("fractional", 6, 1.5, "float32"),
            ("nan", 6, float("nan"), "float32"),
            ("infinite", 6, float("inf"), "float32"),
            ("beyond_int32", 6, 2.0**40, "float32"),
            ("widens_to_uint8_bias1", 6, 200.0, "uint8_bias1"),
            ("widens_to_int16", 11, -2.0, "int16"),
        ]
    )
    def test_column_encoding_follows_the_values_it_holds(
        self, _: str, column: int, bad_value: float, expected_encoding: str
    ) -> None:
        features = _features(50, seed=2)
        features[7, column] = bad_value
        codec = _fit(features)
        expected = list(_EXPECTED_ENCODINGS)
        expected[column] = expected_encoding
        self.assertEqual(list(codec.column_encodings), expected)
        self.assertTrue(
            _same_bits(
                codec.decode(_encode_with_native_kernel(codec, features)), features
            )
        )

    def test_integral_columns_are_packed_without_any_declaration(self) -> None:
        features = _features(50, seed=3)
        features[:, 0] = 3.0  # a "dense" column that happens to hold one whole number
        self.assertEqual(_fit(features).column_encodings[0], "int8")

    def test_stats_merged_over_partitions_decide_the_codec(self) -> None:
        first, second = _features(50, seed=5), _features(50, seed=6)
        second[3, 6] = 1000.0  # does not fit int8
        merged = FeatureCodec.from_stats(
            ColumnStats.merge(
                [ColumnStats.from_features(first), ColumnStats.from_features(second)]
            )
        )
        alone = _fit(first)
        self.assertEqual(merged.column_encodings[6], "int16")
        self.assertEqual(alone.column_encodings[6], "int8")
        for features in (first, second):
            self.assertTrue(
                _same_bits(
                    merged.decode(_encode_with_native_kernel(merged, features)),
                    features,
                )
            )

    def test_negative_zero_keeps_a_column_float32_so_decoding_is_bit_exact(
        self,
    ) -> None:
        features = torch.tensor([[0.0, 1.0, 5.0], [0.0, 0.0, 2.0], [0.0, 1.0, 3.0]])
        other_rank = torch.tensor([[-0.0, 1.0, 4.0]])
        merged = FeatureCodec.from_stats(
            ColumnStats.merge(
                [
                    ColumnStats.from_features(features),
                    ColumnStats.from_features(other_rank),
                ]
            )
        )
        # Column 0 holds a -0.0 only on the other rank; every rank must still keep it float32.
        self.assertEqual(merged.column_encodings, ("float32", "bit", "int8"))
        for part in (features, other_rank):
            self.assertTrue(
                _same_bits(
                    merged.decode(_encode_with_native_kernel(merged, part)), part
                )
            )

    def test_stats_report_extremes_integrality_and_negative_zero(self) -> None:
        # Columns: whole numbers, a -0.0 among zeros, a fraction, a NaN, and only +0.0.
        nan = float("nan")
        features = torch.tensor(
            [
                [-3.0, 0.0, 0.5, 1.0, 0.0],
                [7.0, -0.0, 2.0, nan, 0.0],
                [2.0, 0.0, -1.0, 4.0, 0.0],
            ],
            dtype=torch.float32,
        )
        stats = ColumnStats.from_features(features)
        for column, (low, high) in {
            0: (-3, 7),
            1: (0, 0),
            2: (-1, 2),
            4: (0, 0),
        }.items():
            self.assertEqual(stats.minimum[column].item(), low)
            self.assertEqual(stats.maximum[column].item(), high)
        self.assertTrue(stats.minimum[3].isnan() and stats.maximum[3].isnan())
        self.assertEqual(stats.integral.tolist(), [True, True, False, False, True])
        self.assertEqual(
            stats.has_negative_zero.tolist(), [False, True, False, False, False]
        )

    def test_stats_find_a_negative_zero_in_the_last_row_block_of_a_column_slice(
        self,
    ) -> None:
        # Enough rows for several row blocks of the native scan (at least 1024 rows each).
        width = 64
        rows = 3 * 4096 + 5
        features = torch.ones(rows, width + 2)
        features[rows - 1, 11] = -0.0
        stats = ColumnStats.from_features(features[:, 1:-1])
        self.assertEqual(stats.has_negative_zero.nonzero().flatten().tolist(), [10])

    def test_hand_written_spec_packs_without_any_schema(self) -> None:
        codec = FeatureCodec(("float32", "int8", "uint8", "int16", "uint8_bias1"))
        features = torch.tensor(
            [[0.5, -128.0, 255.0, -32768.0, -1.0], [-0.0, 127.0, 0.0, 32767.0, 254.0]]
        )
        self.assertEqual(
            codec.row_bytes, 12
        )  # 9 bytes of columns, padded to a multiple of 4
        self.assertTrue(
            _same_bits(
                codec.decode(_encode_with_native_kernel(codec, features)), features
            )
        )

    def test_decode_refuses_rows_of_the_wrong_width_or_dtype(self) -> None:
        with self.assertRaises(ValueError):
            self.codec.decode(
                torch.zeros(3, self.codec.row_bytes + 4, dtype=torch.uint8)
            )
        with self.assertRaises(ValueError):
            self.codec.decode(torch.zeros(3, self.codec.row_bytes))

    def test_codec_survives_pickle(self) -> None:
        restored = pickle.loads(pickle.dumps(self.codec))
        self.assertEqual(restored, self.codec)
        self.assertTrue(
            _same_bits(
                restored.decode(_encode_with_native_kernel(self.codec, self.features)),
                self.features,
            )
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_decode_on_cuda_matches_cpu_decode(self) -> None:
        packed = _encode_with_native_kernel(self.codec, self.features)
        decoded = self.codec.decode(packed.cuda())
        self.assertEqual(decoded.device.type, "cuda")
        self.assertTrue(_same_bits(decoded.cpu(), self.features))
        index = torch.tensor([5, 1, 999, 1], device="cuda")
        self.assertTrue(
            _same_bits(
                self.codec.decode(packed.cuda()[index]).cpu(),
                self.features[index.cpu()],
            )
        )


if __name__ == "__main__":
    absltest.main()
