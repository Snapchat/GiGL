"""Feature rows that every machine keeps a copy of, chosen once in the process that builds the dataset.

``GIGL_HOT_FEATURE_ROWS`` names node types and how many of their nodes to keep. The nodes with the highest global
in-degree are the ones that other machines' batches ask for most often, so a machine that holds their rows locally sends
fewer requests over the network.

Everything is built once, in the process that calls ``build_dataset``; the loader and sampling processes only map the
result through the dataset's IPC handle.

A hot row is the exact served byte row of ``FusedFeatureStore.cpu_get`` for its node, so a batch is the same with and
without hot rows.
"""

import hashlib
from dataclasses import dataclass
from typing import Final, Optional

import torch
from jaxtyping import Bool, Int64, UInt8

# Entries of the in-degree tensor looked at per step of the selection; bounds its temporaries (a bool mask and an int64
# index list, at most about 9 bytes per entry).
_SELECTION_CHUNK: Final[int] = 1 << 25


@dataclass(frozen=True)
class HotFeatureRows:
    """The kept rows of one node type.

    Attributes:
        ids: Sorted, unique global node ids, int64 ``[K]``.
        rows: ``[K, served row bytes]`` uint8, row ``i`` the served row (``FusedFeatureStore.cpu_get``) of ``ids[i]``.
    """

    ids: Int64[torch.Tensor, "num_hot"]
    rows: UInt8[torch.Tensor, "num_hot row_bytes"]


def _kth_largest(values: torch.Tensor, count: int) -> int:
    """The ``count``-th largest entry of a 1-D integer tensor, found a chunk at a time.

    Args:
        values: A 1-D tensor with at least ``count`` entries.
        count: A rank, at least 1.

    Returns:
        The entry that has ``count - 1`` entries above it in a descending sort.
    """
    best = torch.empty(0, dtype=values.dtype)
    for start in range(0, values.numel(), _SELECTION_CHUNK):
        chunk = values[start : start + _SELECTION_CHUNK]
        chunk_best = chunk.topk(min(count, chunk.numel())).values
        merged = torch.cat([best, chunk_best])
        best = merged.topk(min(count, merged.numel())).values
    return int(best[count - 1])


def select_hot_ids(in_degree: torch.Tensor, count: Optional[int]) -> torch.Tensor:
    """The node ids whose rows are kept: the ``count`` nodes of highest in-degree, or all nodes.

    Ties at the lowest selected in-degree go to the lower node id, so every machine that holds the same in-degree tensor
    selects the same ids.

    Example:
        >>> select_hot_ids(torch.tensor([5, 1, 5, 3, 3, 0]), 3).tolist()
        [0, 2, 3]

    Args:
        in_degree: The global in-degree of every node of the type, 1-D, indexed by node id.
        count: How many nodes to select, or ``None`` for all of them.

    Returns:
        torch.Tensor: The ids, int64, sorted ascending and unique; every id when ``count`` is ``None`` or at least the
            number of nodes.
    """
    total = in_degree.numel()
    if count is None or count >= total:
        return torch.arange(total, dtype=torch.int64)
    threshold = _kth_largest(in_degree, count)
    above_count = 0
    for start in range(0, total, _SELECTION_CHUNK):
        above_count += int(
            (in_degree[start : start + _SELECTION_CHUNK] > threshold).sum()
        )
    tied_needed = count - above_count
    selected: list[torch.Tensor] = []
    tied_selected = 0
    for start in range(0, total, _SELECTION_CHUNK):
        chunk = in_degree[start : start + _SELECTION_CHUNK]
        selected.append(torch.nonzero(chunk > threshold).flatten() + start)
        if tied_selected < tied_needed:
            tied = torch.nonzero(chunk == threshold).flatten()[
                : tied_needed - tied_selected
            ]
            selected.append(tied + start)
            tied_selected += tied.numel()
    ids = torch.cat(selected)
    ids, _ = ids.sort()
    return ids


def hot_ids_digest(ids: torch.Tensor) -> str:
    """A SHA-256 hex digest of the bytes of an int64 id tensor."""
    digest = hashlib.sha256()
    contiguous = ids.contiguous()
    # 1 << 22 ids is 32 MiB per update.
    for start in range(0, contiguous.numel(), 1 << 22):
        digest.update(contiguous[start : start + (1 << 22)].numpy().tobytes())
    return digest.hexdigest()


def find_hot_rows(
    hot_ids: Int64[torch.Tensor, "num_hot"],
    ids: Int64[torch.Tensor, "num_ids"],
    is_candidate: Bool[torch.Tensor, "num_ids"],
) -> tuple[Int64[torch.Tensor, "num_hits"], Int64[torch.Tensor, "num_hits"]]:
    """Positions in ``ids`` of the candidate ids that are hot, and the row of each in ``hot_ids``.

    Example:
        >>> positions, hot_index = find_hot_rows(
        ...     torch.tensor([2, 5, 9]), torch.tensor([9, 1, 5]), torch.tensor([True, True, False])
        ... )
        >>> positions.tolist(), hot_index.tolist()
        ([0], [2])

    Args:
        hot_ids: Sorted, unique hot node ids.
        ids: The node ids looked up.
        is_candidate: Which entries of ``ids`` may be served from the hot rows.

    Returns:
        The positions in ``ids`` of the candidates found in ``hot_ids``, in ascending order, and for each the index of
        its id in ``hot_ids``.
    """
    candidate_positions = torch.nonzero(is_candidate).flatten()
    if hot_ids.numel() == 0 or candidate_positions.numel() == 0:
        empty = torch.empty(0, dtype=torch.int64)
        return empty, empty
    candidate_ids = ids[candidate_positions]
    hot_index = torch.searchsorted(hot_ids, candidate_ids).clamp_(
        max=hot_ids.numel() - 1
    )
    is_hit = hot_ids[hot_index] == candidate_ids
    return candidate_positions[is_hit], hot_index[is_hit]


def edge_share_of_hot_ids(in_degree: torch.Tensor, hot_ids: torch.Tensor) -> float:
    """Share of all in-edges of the type that point at ``hot_ids``; 0.0 when there are no edges."""
    total = int(in_degree.sum(dtype=torch.int64))
    if total == 0:
        return 0.0
    return int(in_degree[hot_ids].sum(dtype=torch.int64)) / total
