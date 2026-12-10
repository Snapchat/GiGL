"""Torch feature dequantization helpers for dataloader collation.

Quantization lives in numpy_ops.py because preprocessing works with CPU arrays
in an environment without torch. Dequantization runs in the dataloader collate
path, where packed feature data is already represented as torch tensors.
"""

from functools import lru_cache
from typing import Optional

import torch
from gigl_core import lossless_codec as native_lossless_codec
from jaxtyping import Float32, UInt8

from gigl.common.utils.feature_quantization.lossless import (
    FeatureCodec,
    aligned_byte_rows,
)
from gigl.types.graph import FeatureQuantizationMetadata


def dequantize_torch_tensor(
    packed_features: UInt8[torch.Tensor, "... packed_feature_dim"],
    metadata: FeatureQuantizationMetadata,
) -> Float32[torch.Tensor, "... {len(metadata.packed_feature_indices)}"]:
    """Reconstruct float features from packed uint8 rows.

    The columns come back in ``metadata.packed_feature_indices`` order: first the n-bit quantized columns
    (approximate), then the lossless columns (exact, except ``bfloat16`` ones).
    """

    if packed_features.size(-1) != metadata.packed_feature_dim:
        raise ValueError(
            f"Expected packed feature dim {metadata.packed_feature_dim} for "
            f"{metadata.quantized_feature_dim} quantized and {metadata.lossless_feature_dim} lossless features, got "
            f"{packed_features.size(-1)}."
        )

    regions: list[torch.Tensor] = []
    if metadata.quantized_feature_dim:
        regions.append(
            _dequantize_region(
                packed_features[..., : metadata.quantized_packed_dim], metadata
            )
        )
    lossless_codec = metadata.lossless_codec
    if lossless_codec is not None:
        lossless_rows = packed_features[..., metadata.lossless_byte_offset :]
        leading_shape = lossless_rows.shape[:-1]
        regions.append(
            lossless_codec.decode(
                lossless_rows.reshape(-1, lossless_rows.size(-1))
            ).reshape(*leading_shape, lossless_codec.num_columns)
        )
    if not regions:
        return packed_features.new_zeros(
            (*packed_features.shape[:-1], 0), dtype=torch.float32
        )
    if len(regions) == 1:
        return regions[0]
    return torch.cat(regions, dim=-1)


@lru_cache(maxsize=256)
def _native_materialize_groups(
    metadata: FeatureQuantizationMetadata,
) -> Optional[
    tuple[list[tuple[int, int, torch.Tensor]], list[tuple[int, int, torch.Tensor]]]
]:
    """Native decode layouts that write the lossless and the raw columns at their logical positions.

    ``None`` if the metadata has a quantized region or a column without a native encoding.
    """
    codec = metadata.lossless_codec
    if metadata.quantized_feature_dim or codec is None:
        return None
    lossless_groups = codec.native_groups(metadata.lossless_feature_indices)
    raw_groups = FeatureCodec(("float32",) * metadata.raw_feature_dim).native_groups(
        metadata.raw_feature_indices
    )
    if lossless_groups is None or raw_groups is None:
        return None
    return lossless_groups, raw_groups


def materialize_lossless_on_cpu(
    packed_features: UInt8[torch.Tensor, "rows packed_feature_dim"],
    raw_features: torch.Tensor,
    metadata: FeatureQuantizationMetadata,
) -> Optional[Float32[torch.Tensor, "rows {metadata.feature_dim}"]]:
    """Builds the ``[N, feature_dim]`` float32 features from packed lossless rows and the raw columns in one pass.

    Equal to decoding with ``dequantize_torch_tensor`` and scattering the decoded and raw columns to their logical
    positions, without the intermediate matrix or the column scatters.

    Returns ``None`` when this path does not apply: a tensor is not on the CPU, the raw matrix is not a float32 matrix
    with unit column stride, or the metadata has a quantized region or a ``bfloat16`` column.

    Args:
        packed_features: Packed ``uint8`` rows of one entity type, as stored by lossless compression.
        raw_features: The float32 columns that stayed uncompressed, ``[N, metadata.raw_feature_dim]``.
        metadata: The type's quantization metadata, which gives each column's logical position.

    Returns:
        The ``[N, metadata.feature_dim]`` float32 features, or ``None`` when this path does not apply.
    """
    groups = _native_materialize_groups(metadata)
    if (
        groups is None
        or packed_features.device.type != "cpu"
        or raw_features.device.type != "cpu"
        or raw_features.dtype != torch.float32
        or raw_features.dim() != 2
        or (raw_features.size(1) > 1 and raw_features.stride(1) != 1)
    ):
        return None
    lossless_groups, raw_groups = groups
    materialized = torch.empty(packed_features.size(0), metadata.feature_dim)
    rows = aligned_byte_rows(packed_features[:, metadata.lossless_byte_offset :])
    native_lossless_codec.decode(rows, materialized, lossless_groups)
    if metadata.raw_feature_dim:
        raw_bytes = aligned_byte_rows(raw_features.contiguous().view(torch.uint8))
        native_lossless_codec.decode(raw_bytes, materialized, raw_groups)
    return materialized


def _dequantize_region(
    packed_features: torch.Tensor, metadata: FeatureQuantizationMetadata
) -> torch.Tensor:
    assert metadata.bits is not None
    codes = _unpack_torch_tensor(
        packed_features, dim=metadata.quantized_feature_dim, bits=metadata.bits
    ).float()
    if metadata.bits == 1:
        if metadata.neg_mean is None or metadata.pos_mean is None:
            raise ValueError("1-bit dequantization requires pos_mean/neg_mean")
        return torch.where(codes.bool(), metadata.pos_mean, metadata.neg_mean)
    else:
        if metadata.clip_min is None or metadata.clip_max is None:
            raise ValueError(
                f"{metadata.bits}-bit dequantization requires clip_min/clip_max"
            )
        levels = (1 << metadata.bits) - 1
        return metadata.clip_min + (codes / levels) * (
            metadata.clip_max - metadata.clip_min
        )


def _unpack_torch_tensor(
    packed_features: torch.Tensor, *, dim: int, bits: int
) -> torch.Tensor:
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    # Extract high-bits-first codes from each packed byte.
    shifts = bits * torch.arange(
        per_byte - 1, -1, -1, device=packed_features.device, dtype=torch.uint8
    )
    codes = (packed_features.unsqueeze(-1) >> shifts).bitwise_and(mask)
    return codes.reshape(*packed_features.shape[:-1], -1)[..., :dim]
