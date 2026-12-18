"""Input checks of the native lossless kernels (``gigl_core.lossless_codec``) as the compression path uses them."""

import torch
from absl.testing import absltest

from gigl.common.utils.feature_quantization.lossless import ColumnStats, FeatureCodec
from gigl.common.utils.feature_quantization.lossless_compression import (
    _compress_lossless_columns,
)
from tests.test_assets.test_case import TestCase


class LosslessNativeInputTest(TestCase):
    def test_scan_refuses_a_matrix_the_kernel_cannot_read_in_place(self) -> None:
        for features in (
            torch.zeros(4, 3, dtype=torch.float64),
            torch.zeros(4, 3, dtype=torch.bfloat16),
            torch.zeros(3, 4).t(),
        ):
            with self.assertRaises(ValueError):
                ColumnStats.from_features(features)

    def test_compression_refuses_a_float64_matrix(self) -> None:
        features = torch.tensor([[0.0, 1.0], [3.0, 0.0]])
        stats = ColumnStats.from_features(features)
        with self.assertRaises(ValueError):
            _compress_lossless_columns(features.double(), None, None, stats, "user")

    def test_native_layout_refuses_a_bfloat16_column(self) -> None:
        with self.assertRaises(ValueError):
            FeatureCodec(("int8", "bfloat16")).native_encoding_groups([0, 1])


if __name__ == "__main__":
    absltest.main()
