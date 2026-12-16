"""Test helper that packs a whole feature matrix with the native lossless encode kernel."""

import torch
from gigl_core import lossless_codec as native_lossless_codec

from gigl.common.utils.feature_quantization.lossless import FeatureCodec


def encode_with_native_kernel(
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
