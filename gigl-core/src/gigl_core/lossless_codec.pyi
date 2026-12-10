from typing import Optional, Sequence

import torch

def column_stats(
    features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-column minimum and maximum (float64, NaN if the column holds a NaN), integral and has-negative-zero
    flags (bool) of a float32 ``[N, D]`` CPU matrix with unit column stride, in one pass.

    Identical to ``ColumnStats.from_features`` in ``gigl.common.utils.feature_quantization.lossless``.
    """

def encode(
    features: torch.Tensor,
    out: torch.Tensor,
    out_byte_offset: int,
    groups: Sequence[tuple[int, int, torch.Tensor]],
    remaining_out: Optional[torch.Tensor] = None,
    remaining_runs: Optional[torch.Tensor] = None,
) -> None:
    """Writes the packed columns of float32 ``features`` into uint8 ``out`` at ``out_byte_offset``, in one pass.

    ``groups`` is ``FeatureCodec.native_groups``. When ``remaining_out`` is given, also copies the float32 columns
    named by ``remaining_runs`` (a ``column_runs`` tensor) into it. Values are not range-checked.
    """

def decode(
    rows: torch.Tensor, out: torch.Tensor, groups: Sequence[tuple[int, int, torch.Tensor]]
) -> None:
    """Inverse of ``encode``: writes the float32 columns of uint8 ``rows`` into ``out``, in one pass."""
