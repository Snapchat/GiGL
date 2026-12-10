import unittest

import numpy as np
import torch

from gigl.common.utils.feature_quantization.lossless import FeatureCodec
from gigl.common.utils.feature_quantization.numpy_ops import quantize_ndarray
from gigl.common.utils.feature_quantization.torch_ops import (
    dequantize_torch_tensor,
    materialize_lossless_on_cpu,
)
from gigl.types.graph import FeatureQuantizationMetadata
from tests.test_assets.test_case import TestCase


class TorchFeatureQuantizationOpsTest(TestCase):
    def test_quantize_numpy_dequantize_torch_round_trip_single_bit(self) -> None:
        features = np.array([[-2.0, -0.5, 0.5, 3.0, -3.0]], dtype=np.float32)
        metadata = FeatureQuantizationMetadata(
            bits=1,
            feature_dim=features.shape[1],
            quantized_feature_indices=tuple(range(features.shape[1])),
            neg_mean=-1.25,
            pos_mean=1.75,
        )

        assert metadata.bits is not None
        packed = quantize_ndarray(features, bits=metadata.bits)
        actual = dequantize_torch_tensor(torch.from_numpy(packed), metadata=metadata)

        torch.testing.assert_close(
            actual, torch.tensor([[-1.25, -1.25, 1.75, 1.75, -1.25]])
        )

    def test_quantize_numpy_dequantize_torch_round_trip_multi_bit(self) -> None:
        features = np.array([[-1.0, 0.0, 1.0, 2.0, 4.0]], dtype=np.float32)
        clip_min = 0.0
        clip_max = 3.0
        metadata = FeatureQuantizationMetadata(
            bits=2,
            feature_dim=features.shape[1],
            quantized_feature_indices=tuple(range(features.shape[1])),
            clip_min=clip_min,
            clip_max=clip_max,
        )

        assert metadata.bits is not None
        packed = quantize_ndarray(
            features, bits=metadata.bits, clip_min=clip_min, clip_max=clip_max
        )
        actual = dequantize_torch_tensor(torch.from_numpy(packed), metadata=metadata)

        torch.testing.assert_close(actual, torch.tensor([[0.0, 0.0, 1.0, 2.0, 3.0]]))

    def test_dequantize_torch_tensor_single_bit_unpacks_full_byte(self) -> None:
        # 0b10101010 = 170 unpacks high-bits-first to [1, 0, 1, 0, 1, 0, 1, 0].
        # Code 1 maps to pos_mean and code 0 maps to neg_mean.
        metadata = FeatureQuantizationMetadata(
            bits=1,
            feature_dim=8,
            quantized_feature_indices=tuple(range(8)),
            neg_mean=-1.5,
            pos_mean=2.5,
        )
        actual = dequantize_torch_tensor(
            torch.tensor([[170]], dtype=torch.uint8), metadata=metadata
        )
        torch.testing.assert_close(
            actual,
            torch.tensor([[2.5, -1.5, 2.5, -1.5, 2.5, -1.5, 2.5, -1.5]]),
        )

    def test_dequantize_torch_tensor_single_bit_trims_padded_codes(self) -> None:
        # 0b10101000 = 168 unpacks to [1, 0, 1, 0, 1, 0, 0, 0].
        # The final three zeros are padding and are trimmed to five logical features.
        metadata = FeatureQuantizationMetadata(
            bits=1,
            feature_dim=5,
            quantized_feature_indices=tuple(range(5)),
            neg_mean=-1.5,
            pos_mean=2.5,
        )
        actual = dequantize_torch_tensor(
            torch.tensor([[168]], dtype=torch.uint8), metadata=metadata
        )
        torch.testing.assert_close(actual, torch.tensor([[2.5, -1.5, 2.5, -1.5, 2.5]]))

    def test_dequantize_torch_tensor_two_bit_unpacks_ascending_codes(self) -> None:
        # 27 = 0b00011011 unpacks high-bits-first into 2-bit codes [0, 1, 2, 3].
        # With clip range [0, 3], those codes dequantize exactly to the same values.
        metadata = FeatureQuantizationMetadata(
            bits=2,
            feature_dim=4,
            quantized_feature_indices=tuple(range(4)),
            clip_min=0.0,
            clip_max=3.0,
        )
        actual = dequantize_torch_tensor(
            torch.tensor([[27]], dtype=torch.uint8), metadata=metadata
        )
        torch.testing.assert_close(actual, torch.tensor([[0.0, 1.0, 2.0, 3.0]]))

    def test_dequantize_torch_tensor_two_bit_unpacks_descending_codes(self) -> None:
        # 228 = 0b11100100 unpacks high-bits-first into 2-bit codes [3, 2, 1, 0].
        # With clip range [0, 3], those codes dequantize exactly to the same values.
        metadata = FeatureQuantizationMetadata(
            bits=2,
            feature_dim=4,
            quantized_feature_indices=tuple(range(4)),
            clip_min=0.0,
            clip_max=3.0,
        )
        actual = dequantize_torch_tensor(
            torch.tensor([[228]], dtype=torch.uint8), metadata=metadata
        )
        torch.testing.assert_close(actual, torch.tensor([[3.0, 2.0, 1.0, 0.0]]))

    def test_dequantize_torch_tensor_two_bit_trims_padded_codes(self) -> None:
        # [27, 64] unpacks to [0, 1, 2, 3, 1, 0, 0, 0].
        # The final three zeros are padding and are trimmed to five logical features.
        metadata = FeatureQuantizationMetadata(
            bits=2,
            feature_dim=5,
            quantized_feature_indices=tuple(range(5)),
            clip_min=0.0,
            clip_max=3.0,
        )
        actual = dequantize_torch_tensor(
            torch.tensor([[27, 64]], dtype=torch.uint8), metadata=metadata
        )
        torch.testing.assert_close(actual, torch.tensor([[0.0, 1.0, 2.0, 3.0, 1.0]]))

    def test_dequantize_torch_tensor_four_bit_unpacks_ascending_codes(self) -> None:
        # 15 = 0x0F unpacks high-bits-first into 4-bit codes [0, 15].
        # With clip range [0, 15], those codes dequantize exactly to the same values.
        metadata = FeatureQuantizationMetadata(
            bits=4,
            feature_dim=2,
            quantized_feature_indices=tuple(range(2)),
            clip_min=0.0,
            clip_max=15.0,
        )
        actual = dequantize_torch_tensor(
            torch.tensor([[15]], dtype=torch.uint8), metadata=metadata
        )
        torch.testing.assert_close(actual, torch.tensor([[0.0, 15.0]]))

    def test_dequantize_torch_tensor_four_bit_unpacks_descending_codes(self) -> None:
        # 240 = 0xF0 unpacks high-bits-first into 4-bit codes [15, 0].
        # With clip range [0, 15], those codes dequantize exactly to the same values.
        metadata = FeatureQuantizationMetadata(
            bits=4,
            feature_dim=2,
            quantized_feature_indices=tuple(range(2)),
            clip_min=0.0,
            clip_max=15.0,
        )
        actual = dequantize_torch_tensor(
            torch.tensor([[240]], dtype=torch.uint8), metadata=metadata
        )
        torch.testing.assert_close(actual, torch.tensor([[15.0, 0.0]]))

    def test_dequantize_torch_tensor_four_bit_trims_padded_codes(self) -> None:
        # [15, 128] unpacks to 4-bit codes [0, 15, 8, 0].
        # The final zero is padding and is trimmed to three logical features.
        metadata = FeatureQuantizationMetadata(
            bits=4,
            feature_dim=3,
            quantized_feature_indices=tuple(range(3)),
            clip_min=0.0,
            clip_max=15.0,
        )
        actual = dequantize_torch_tensor(
            torch.tensor([[15, 128]], dtype=torch.uint8), metadata=metadata
        )
        torch.testing.assert_close(actual, torch.tensor([[0.0, 15.0, 8.0]]))

    def test_dequantize_torch_tensor_eight_bit_reads_one_code_per_column(self) -> None:
        # 8-bit quantization stores one code per uint8 column, so unpacking preserves order.
        metadata = FeatureQuantizationMetadata(
            bits=8,
            feature_dim=3,
            quantized_feature_indices=tuple(range(3)),
            clip_min=0.0,
            clip_max=255.0,
        )
        actual = dequantize_torch_tensor(
            torch.tensor([[0, 128, 255]], dtype=torch.uint8), metadata=metadata
        )
        torch.testing.assert_close(actual, torch.tensor([[0.0, 128.0, 255.0]]))

    def test_dequantize_torch_tensor_rejects_wrong_packed_feature_dim(self) -> None:
        # Five 2-bit features need two packed bytes: four codes in the first byte,
        # then one code plus padding in the second byte. One input byte is too short.
        metadata = FeatureQuantizationMetadata(
            bits=2,
            feature_dim=5,
            quantized_feature_indices=tuple(range(5)),
            clip_min=0.0,
            clip_max=3.0,
        )
        with self.assertRaises(ValueError):
            dequantize_torch_tensor(
                torch.tensor([[27]], dtype=torch.uint8), metadata=metadata
            )

    def test_dequantize_torch_tensor_requires_single_bit_neg_mean(self) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=1,
            feature_dim=2,
            quantized_feature_indices=(0, 1),
            pos_mean=1.0,
        )
        with self.assertRaises(ValueError):
            dequantize_torch_tensor(
                torch.tensor([[128]], dtype=torch.uint8), metadata=metadata
            )

    def test_dequantize_torch_tensor_requires_single_bit_pos_mean(self) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=1,
            feature_dim=2,
            quantized_feature_indices=(0, 1),
            neg_mean=-1.0,
        )
        with self.assertRaises(ValueError):
            dequantize_torch_tensor(
                torch.tensor([[128]], dtype=torch.uint8), metadata=metadata
            )

    def test_dequantize_torch_tensor_requires_multi_bit_clip_min(self) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=4,
            feature_dim=2,
            quantized_feature_indices=(0, 1),
            clip_max=1.0,
        )
        with self.assertRaises(ValueError):
            dequantize_torch_tensor(
                torch.tensor([[15]], dtype=torch.uint8), metadata=metadata
            )

    def test_dequantize_torch_tensor_requires_multi_bit_clip_max(self) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=4,
            feature_dim=2,
            quantized_feature_indices=(0, 1),
            clip_min=0.0,
        )
        with self.assertRaises(ValueError):
            dequantize_torch_tensor(
                torch.tensor([[15]], dtype=torch.uint8), metadata=metadata
            )

    def test_dequantize_torch_tensor_decodes_quantized_then_lossless_columns(
        self,
    ) -> None:
        # Logical columns 0 and 2 are 2-bit quantized, columns 1 and 4 are ids stored losslessly.
        quantized_features = np.array([[0.0, 3.0], [2.0, 1.0]], dtype=np.float32)
        ids = torch.tensor([[-1.0, 40000.0], [127.0, -7.0]])
        codec = FeatureCodec(("int8", "int32"))
        metadata = FeatureQuantizationMetadata(
            bits=2,
            feature_dim=5,
            quantized_feature_indices=(0, 2),
            clip_min=0.0,
            clip_max=3.0,
            lossless_feature_indices=(1, 4),
            lossless_column_encodings=codec.column_encodings,
        )
        quantized = torch.from_numpy(
            quantize_ndarray(quantized_features, bits=2, clip_min=0.0, clip_max=3.0)
        )
        packed = torch.cat(
            [
                torch.nn.functional.pad(
                    quantized, (0, metadata.lossless_byte_offset - quantized.shape[1])
                ),
                codec.encode(ids),
            ],
            dim=1,
        )

        decoded = dequantize_torch_tensor(packed, metadata=metadata)

        self.assertEqual(packed.shape[1], metadata.packed_feature_dim)
        torch.testing.assert_close(
            decoded,
            torch.cat([torch.from_numpy(quantized_features), ids], dim=1),
            atol=0,
            rtol=0,
        )

    def test_dequantize_torch_tensor_handles_lossless_only_batched_and_empty_rows(
        self,
    ) -> None:
        codec = FeatureCodec(("uint8_bias1", "int16", "bit"))
        ids = torch.tensor([[-1.0, -300.0, 1.0], [254.0, 300.0, 0.0]])
        metadata = FeatureQuantizationMetadata(
            bits=None,
            feature_dim=3,
            lossless_feature_indices=(0, 1, 2),
            lossless_column_encodings=codec.column_encodings,
        )
        packed = codec.encode(ids)

        torch.testing.assert_close(
            dequantize_torch_tensor(packed, metadata=metadata), ids, atol=0, rtol=0
        )
        # Leading batch dimensions are preserved.
        torch.testing.assert_close(
            dequantize_torch_tensor(packed.reshape(1, 2, -1), metadata=metadata),
            ids.reshape(1, 2, 3),
            atol=0,
            rtol=0,
        )
        with self.assertRaises(ValueError):
            dequantize_torch_tensor(
                torch.zeros(2, metadata.packed_feature_dim + 4, dtype=torch.uint8),
                metadata=metadata,
            )

        no_packed_columns = FeatureQuantizationMetadata(bits=None, feature_dim=3)
        decoded = dequantize_torch_tensor(
            torch.zeros(4, 0, dtype=torch.uint8), metadata=no_packed_columns
        )
        self.assertEqual(decoded.shape, (4, 0))
        self.assertEqual(decoded.dtype, torch.float32)

    def test_dequantize_torch_tensor_decodes_zero_lossless_rows(self) -> None:
        codec = FeatureCodec(("int8", "bit"))
        metadata = FeatureQuantizationMetadata(
            bits=None,
            feature_dim=2,
            lossless_feature_indices=(0, 1),
            lossless_column_encodings=codec.column_encodings,
        )
        packed = torch.zeros(0, metadata.packed_feature_dim, dtype=torch.uint8)

        decoded = dequantize_torch_tensor(packed, metadata=metadata)

        self.assertEqual(decoded.shape, (0, 2))
        self.assertEqual(decoded.dtype, torch.float32)
        self.assertEqual(
            dequantize_torch_tensor(
                packed.reshape(3, 0, metadata.packed_feature_dim), metadata=metadata
            ).shape,
            (3, 0, 2),
        )


def _lossless_metadata_and_rows(
    num_rows: int,
) -> tuple[FeatureQuantizationMetadata, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Six logical columns: ids at 0, 2, 3 and 5 stored losslessly, real values at 1 and 4 left raw.

    Returns the metadata, the packed lossless rows, the raw matrix and the expected ``[N, 6]`` features.
    """
    generator = torch.Generator().manual_seed(num_rows)
    features = torch.stack(
        [
            torch.randint(-1, 255, (num_rows,), generator=generator).float(),
            torch.randn(num_rows, generator=generator),
            torch.randint(0, 2, (num_rows,), generator=generator).float(),
            torch.randint(-32768, 32768, (num_rows,), generator=generator).float(),
            torch.randn(num_rows, generator=generator),
            torch.randint(-(2**20), 2**20, (num_rows,), generator=generator).float(),
        ],
        dim=1,
    )
    if num_rows:
        # Raw columns are copied bit for bit, including -0.0 and NaN.
        features[0, 1] = -0.0
        features[-1, 4] = float("nan")
    lossless_columns = (0, 2, 3, 5)
    codec = FeatureCodec(("uint8_bias1", "bit", "int16", "int32"))
    metadata = FeatureQuantizationMetadata(
        bits=None,
        feature_dim=6,
        lossless_feature_indices=lossless_columns,
        lossless_column_encodings=codec.column_encodings,
    )
    packed = codec.encode(features[:, list(lossless_columns)])
    raw = features[:, [1, 4]].contiguous()
    return metadata, packed, raw, features


def _materialize_by_decode_and_scatter(
    packed: torch.Tensor, raw: torch.Tensor, metadata: FeatureQuantizationMetadata
) -> torch.Tensor:
    decoded = dequantize_torch_tensor(packed, metadata=metadata)
    materialized = torch.empty(packed.size(0), metadata.feature_dim)
    indices = metadata.scatter_index_tensors(materialized.device)
    materialized[:, indices.quantized] = decoded
    materialized[:, indices.raw] = raw
    return materialized


class MaterializeLosslessOnCpuTest(TestCase):
    def test_matches_decode_and_scatter_bit_for_bit(self) -> None:
        for num_rows in (1, 7, 3000):
            metadata, packed, raw, features = _lossless_metadata_and_rows(num_rows)

            materialized = materialize_lossless_on_cpu(packed, raw, metadata)

            assert materialized is not None
            expected = _materialize_by_decode_and_scatter(packed, raw, metadata)
            self.assertTrue(
                torch.equal(materialized.view(torch.int32), expected.view(torch.int32))
            )
            self.assertTrue(
                torch.equal(materialized.view(torch.int32), features.view(torch.int32))
            )

    def test_zero_rows_give_an_empty_matrix(self) -> None:
        metadata, packed, raw, _ = _lossless_metadata_and_rows(0)

        materialized = materialize_lossless_on_cpu(packed, raw, metadata)

        assert materialized is not None
        self.assertEqual(materialized.shape, (0, 6))

    def test_rows_that_start_off_a_four_byte_boundary_are_copied_first(self) -> None:
        metadata, packed, raw, features = _lossless_metadata_and_rows(50)
        buffer = torch.zeros(packed.numel() + 1, dtype=torch.uint8)
        shifted = buffer[1:].view(packed.shape)
        shifted.copy_(packed)
        self.assertEqual(shifted.data_ptr() % 4, 1)

        materialized = materialize_lossless_on_cpu(shifted, raw, metadata)

        assert materialized is not None
        self.assertTrue(
            torch.equal(materialized.view(torch.int32), features.view(torch.int32))
        )

    def test_returns_none_when_the_native_path_does_not_apply(self) -> None:
        metadata, packed, raw, _ = _lossless_metadata_and_rows(4)
        self.assertIsNone(materialize_lossless_on_cpu(packed, raw.double(), metadata))

        quantized_and_lossless = FeatureQuantizationMetadata(
            bits=2,
            feature_dim=3,
            quantized_feature_indices=(0,),
            clip_min=0.0,
            clip_max=3.0,
            lossless_feature_indices=(1,),
            lossless_column_encodings=("int8",),
        )
        self.assertIsNone(
            materialize_lossless_on_cpu(
                torch.zeros(
                    4, quantized_and_lossless.packed_feature_dim, dtype=torch.uint8
                ),
                torch.zeros(4, 1),
                quantized_and_lossless,
            )
        )

        bfloat16_metadata = FeatureQuantizationMetadata(
            bits=None,
            feature_dim=1,
            lossless_feature_indices=(0,),
            lossless_column_encodings=("bfloat16",),
        )
        self.assertIsNone(
            materialize_lossless_on_cpu(
                torch.zeros(4, bfloat16_metadata.packed_feature_dim, dtype=torch.uint8),
                torch.zeros(4, 0),
                bfloat16_metadata,
            )
        )

    @unittest.skipUnless(torch.cuda.is_available(), "Requires a CUDA device")
    def test_returns_none_for_cuda_tensors(self) -> None:
        metadata, packed, raw, _ = _lossless_metadata_and_rows(4)
        self.assertIsNone(
            materialize_lossless_on_cpu(packed.cuda(), raw.cuda(), metadata)
        )
