import enum
from typing import Optional, Sequence

import torch

class Encoding(enum.Enum):
    """How an encoding group of the packed row stores its columns. Each member name is a ``FeatureCodec`` encoding name."""

    float32 = 0
    int32 = 1
    int16 = 2
    int8 = 3
    uint8 = 4
    uint8_bias1 = 5
    bit = 6

def column_stats(
    features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-column minimum and maximum (float64, NaN if the column holds a NaN), integral and has-negative-zero
    flags (bool) of a float32 ``[N, D]`` CPU matrix with unit column stride, in one pass.

    Backs ``ColumnStats.from_features`` in ``gigl.common.utils.feature_quantization.lossless``.
    """

def encode(
    features: torch.Tensor,
    out: torch.Tensor,
    out_byte_offset: int,
    encoding_groups: Sequence[tuple[Encoding, int, Sequence[tuple[int, int, int]]]],
    remaining_out: Optional[torch.Tensor] = None,
    remaining_column_runs: Sequence[tuple[int, int, int]] = (),
) -> None:
    """Writes the packed columns of float32 ``features`` into uint8 ``out`` at ``out_byte_offset``, in one pass.

    ``encoding_groups`` is ``FeatureCodec.native_encoding_groups``: one ``(encoding, byte offset, column runs)`` per
    encoding group, where a column run is ``(first feature column, first position in the encoding group, length)``.

    The column runs of an encoding group must cover its positions from 0 with no gap or overlap. This is not checked.

    When ``remaining_out`` is given, also copies the float32 columns named by ``remaining_column_runs``
    (``column_runs``) into it.

    Values are not range-checked.
    """
