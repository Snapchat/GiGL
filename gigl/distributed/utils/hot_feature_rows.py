"""Feature rows that every machine keeps a copy of, chosen once in the process that builds the dataset.

``GIGL_HOT_FEATURE_ROWS`` names node types and how many of their nodes to keep. The nodes with the highest global
in-degree are the ones that other machines' batches ask for most often, so a machine that holds their rows locally sends
fewer requests over the network.

Everything is built once, in the process that calls ``build_dataset``; the loader and sampling processes only map the
result through the dataset's IPC handle.

A hot row is the exact served byte row of ``FusedFeatureStore.cpu_get`` for its node, so a batch is the same with and
without hot rows.
"""

import gc
import hashlib
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Optional, TypeVar, Union

import torch
from graphlearn_torch.data import Feature
from graphlearn_torch.partition import PartitionBook
from graphlearn_torch.typing import NodeType
from jaxtyping import Bool, Int64, UInt8

from gigl.common.logger import Logger
from gigl.distributed.constants import HOT_FEATURE_ROWS_ENV
from gigl.distributed.utils.degree import compute_global_in_degree, in_degree_bytes
from gigl.distributed.utils.device import get_device_from_process_group
from gigl.distributed.utils.partition_book import get_total_ids
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE
from gigl.utils.host_memory import available_memory_bytes
from gigl.utils.share_memory import (
    _human_bytes,
    _shared_memory_shortfall,
    allocate_preshared,
    share_memory,
)

if TYPE_CHECKING:
    from gigl.distributed.dist_dataset import DistDataset
    from gigl.distributed.utils.fused_feature import FusedFeatureStore

logger = Logger()

_Result = TypeVar("_Result")

# Entries of the in-degree tensor looked at per step of the selection; bounds its temporaries (a bool mask and an int64
# index list, at most about 9 bytes per entry).
_SELECTION_CHUNK: Final[int] = 1 << 25
# Bytes of rows read from a store, and broadcast to the other ranks, per step.
_EXCHANGE_CHUNK_BYTES: Final[int] = 64 << 20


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
    if count is not None and count < 1:
        raise ValueError(f"count must be at least 1 or None, got {count}.")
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
    """A SHA-256 hex digest of the bytes of an int64 id tensor.

    Args:
        ids: The ids, int64.

    Returns:
        The hex digest.

    Raises:
        ValueError: If ``ids`` is not int64, since the digest depends on the byte width.
    """
    if ids.dtype != torch.int64:
        raise ValueError(f"ids must be int64, got {ids.dtype}.")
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


def _stores_by_type(dataset: "DistDataset") -> dict[NodeType, "FusedFeatureStore"]:
    """The fused store (raw, packed sidecar, node labels) of every node type of ``dataset`` that has one.

    Built the way ``build_fused_dist_feature`` builds the stores of the sampler, so a row is the row it serves.
    Homogeneous data is keyed by ``DEFAULT_HOMOGENEOUS_NODE_TYPE``.
    """
    # Imported here because fused_feature imports this module.
    from gigl.distributed.utils.fused_feature import FusedFeatureStore

    raw = dataset.node_features
    packed = dataset.node_packed_features
    labels = dataset.node_labels
    stores: dict[NodeType, FusedFeatureStore] = {}
    if (
        isinstance(raw, Feature)
        or isinstance(packed, Feature)
        or isinstance(labels, Feature)
    ):
        assert raw is None or isinstance(raw, Feature)
        assert packed is None or isinstance(packed, Feature)
        assert labels is None or isinstance(labels, Feature)
        stores[DEFAULT_HOMOGENEOUS_NODE_TYPE] = FusedFeatureStore(raw, packed, labels)
    else:
        raw_by_type = raw or {}
        packed_by_type = packed or {}
        labels_by_type = labels or {}
        for node_type in (
            raw_by_type.keys() | packed_by_type.keys() | labels_by_type.keys()
        ):
            stores[node_type] = FusedFeatureStore(
                raw_by_type.get(node_type),
                packed_by_type.get(node_type),
                labels_by_type.get(node_type),
            )
    for store in stores.values():
        store.lazy_init_with_ipc_handle()
    return stores


def _node_book(
    dataset: "DistDataset", node_type: NodeType
) -> Union[torch.Tensor, PartitionBook]:
    """The node partition book of ``node_type``: the owner of every global node id."""
    node_pb = dataset.node_pb
    if isinstance(node_pb, dict):
        return node_pb[node_type]
    assert node_pb is not None
    return node_pb


def agree_on_outcome(
    step: str,
    failure: Optional[Union[str, BaseException]],
    payload: object = None,
) -> list[object]:
    """Exchanges whether this rank succeeded at ``step``, with an optional payload, and raises on every rank if any failed.

    Every rank must call it at the same point. A rank that failed raises its own error; the others raise a
    ``RuntimeError`` naming the failed ranks. If the exchange itself fails while this rank has an error, that error
    is raised from the exchange's error.

    Args:
        step: What was being done, for the message.
        failure: This rank's error or the reason it failed, or ``None``.
        payload: A picklable value every rank sends along.

    Returns:
        Every rank's payload, in rank order.
    """
    reason: Optional[str] = None
    if failure is not None:
        reason = (
            failure
            if isinstance(failure, str)
            else f"{type(failure).__name__}: {failure}"
        )
    gathered: list[object] = [None for _ in range(torch.distributed.get_world_size())]
    try:
        torch.distributed.all_gather_object(gathered, (reason, payload))
    except Exception as collective_error:
        if isinstance(failure, BaseException):
            raise failure from collective_error
        if failure is not None:
            raise RuntimeError(failure) from collective_error
        raise
    failed: list[str] = []
    payloads: list[object] = []
    for rank, entry in enumerate(gathered):
        assert isinstance(entry, tuple)
        rank_reason, rank_payload = entry
        payloads.append(rank_payload)
        if rank_reason is not None:
            failed.append(f"rank {rank}: {rank_reason}")
    if failed:
        if isinstance(failure, BaseException):
            raise failure
        raise RuntimeError(
            f"{HOT_FEATURE_ROWS_ENV}: step '{step}' failed on " + "; ".join(failed)
        )
    return payloads


def raise_unless_every_rank_succeeded(
    step: str, failure: Optional[Union[str, BaseException]]
) -> None:
    """Exchanges every rank's outcome of ``step`` and raises on every rank if any rank failed.

    Every rank must call it at the same point, so that an error on one rank never leaves the others waiting in a later
    collective. The rank that failed raises its own error; the others raise a ``RuntimeError`` that names
    ``HOT_FEATURE_ROWS_ENV``, the step, and each failed rank.

    Args:
        step: What was being done, for the message.
        failure: This rank's error or the reason it failed, or ``None``.

    Raises:
        RuntimeError: On every rank that did not fail itself, if any rank failed.
    """
    agree_on_outcome(step, failure)


def _run_step(
    step: str, work: Callable[[], tuple[_Result, object]]
) -> tuple[Optional[_Result], list[object]]:
    """Runs ``work`` on this rank, then agrees with every rank on the outcome before anyone continues.

    Args:
        step: What is being done, for the message.
        work: Returns this rank's result and the payload to send along.

    Returns:
        This rank's result and every rank's payload, in rank order.
    """
    result: Optional[_Result] = None
    payload: object = None
    failure: Optional[Exception] = None
    try:
        result, payload = work()
    except Exception as error:
        failure = error
    return result, agree_on_outcome(step, failure, payload)


def _check_request(
    dataset: "DistDataset", requested: Mapping[NodeType, Optional[int]]
) -> tuple[dict[NodeType, "FusedFeatureStore"], dict[NodeType, int]]:
    """Checks, on this rank only, that the request can be built from ``dataset``.

    Raises:
        ValueError: If a type has no node feature or packed feature store, or the dataset's partition is not this
            rank's, or there is not enough memory for the in-degree.
    """
    if dataset.partition_idx != torch.distributed.get_rank():
        raise ValueError(
            f"The dataset holds partition {dataset.partition_idx} but this is rank {torch.distributed.get_rank()}."
        )
    if dataset.num_partitions != torch.distributed.get_world_size():
        raise ValueError(
            f"The dataset has {dataset.num_partitions} partitions but the process group has "
            f"{torch.distributed.get_world_size()} ranks."
        )
    all_stores = _stores_by_type(dataset)
    stores: dict[NodeType, "FusedFeatureStore"] = {}
    node_counts: dict[NodeType, int] = {}
    for node_type in requested:
        if node_type not in all_stores or not all_stores[node_type].has_features:
            raise ValueError(
                f"{HOT_FEATURE_ROWS_ENV} names {node_type!r}, which has no node feature or packed feature store; "
                f"types with one: {sorted(t for t, s in all_stores.items() if s.has_features)}"
            )
        stores[node_type] = all_stores[node_type]
        node_counts[node_type] = get_total_ids(_node_book(dataset, node_type))
    needed = in_degree_bytes(node_counts, list(requested))
    available = available_memory_bytes()
    if needed > available:
        raise ValueError(
            f"The in-degree needs {_human_bytes(needed)} of memory but {_human_bytes(available)} is available."
        )
    return stores, node_counts


def _compute_in_degrees(
    dataset: "DistDataset", node_counts: dict[NodeType, int]
) -> dict[NodeType, torch.Tensor]:
    """The global in-degree of every requested node type; a collective."""
    graph = dataset.graph
    if graph is None:
        raise ValueError("The dataset has no graph.")
    return compute_global_in_degree(
        graph, dataset.edge_dir, list(node_counts), node_counts
    )


def _select(
    in_degrees: dict[NodeType, torch.Tensor],
    requested: Mapping[NodeType, Optional[int]],
) -> tuple[dict[NodeType, torch.Tensor], dict[NodeType, float]]:
    """The hot ids of every requested type, and the share of the type's in-edges that point at them."""
    hot_ids: dict[NodeType, torch.Tensor] = {}
    shares: dict[NodeType, float] = {}
    for node_type, count in requested.items():
        hot_ids[node_type] = select_hot_ids(in_degrees[node_type], count)
        shares[node_type] = edge_share_of_hot_ids(
            in_degrees[node_type], hot_ids[node_type]
        )
    return hot_ids, shares


def _row_bytes_of(store: "FusedFeatureStore") -> int:
    return store.served_columns()[1]


def _check_shared_memory(
    hot_ids: dict[NodeType, torch.Tensor], stores: dict[NodeType, "FusedFeatureStore"]
) -> None:
    """Raises if the ids and rows of all types do not fit in shared memory on this machine.

    Raises:
        RuntimeError: If ``/dev/shm`` cannot hold the total; allocating anyway risks SIGBUS on the first write.
    """
    bytes_by_type: dict[NodeType, int] = {}
    for node_type, ids in hot_ids.items():
        bytes_by_type[node_type] = ids.numel() * (8 + _row_bytes_of(stores[node_type]))
    total = sum(bytes_by_type.values())
    shortfall = _shared_memory_shortfall(total)
    if shortfall is not None:
        described = ", ".join(
            f"{node_type}: {_human_bytes(size)}"
            for node_type, size in sorted(bytes_by_type.items())
        )
        raise RuntimeError(
            f"{HOT_FEATURE_ROWS_ENV} needs {_human_bytes(total)} of shared memory ({described}) but {shortfall}. "
            "Lower the counts, or raise the shared-memory limit of the container."
        )


def _fill_owned_rows(
    store: "FusedFeatureStore",
    hot_ids: torch.Tensor,
    owned_positions: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Sets ``rows[owned_positions]`` to the served rows of ``hot_ids[owned_positions]``, a chunk at a time."""
    chunk_rows = max(1, _EXCHANGE_CHUNK_BYTES // max(1, rows.shape[1]))
    for start in range(0, owned_positions.numel(), chunk_rows):
        positions = owned_positions[start : start + chunk_rows]
        rows[positions] = store.cpu_get(hot_ids[positions])


def _allocate_and_fill(
    dataset: "DistDataset",
    stores: dict[NodeType, "FusedFeatureStore"],
    hot_ids: dict[NodeType, torch.Tensor],
) -> dict[NodeType, HotFeatureRows]:
    """Allocates the shared tensors of every type and fills the rows this rank owns."""
    result: dict[NodeType, HotFeatureRows] = {}
    for node_type, ids in hot_ids.items():
        shared_ids = allocate_preshared((ids.numel(),), torch.int64, random_access=True)
        shared_ids.copy_(ids)
        shared_rows = allocate_preshared(
            (ids.numel(), _row_bytes_of(stores[node_type])),
            torch.uint8,
            random_access=True,
        )
        owner = _node_book(dataset, node_type)[ids]
        owned_positions = torch.nonzero(owner == dataset.partition_idx).flatten()
        _fill_owned_rows(stores[node_type], ids, owned_positions, shared_rows)
        share_memory(entity=shared_ids)
        share_memory(entity=shared_rows)
        result[node_type] = HotFeatureRows(ids=shared_ids, rows=shared_rows)
    return result


def _broadcast_rows(
    rows: torch.Tensor, owner: torch.Tensor, num_partitions: int, device: torch.device
) -> None:
    """For each owner in order and each chunk of its positions, broadcasts those rows from the owner to every rank."""
    chunk_rows = max(1, _EXCHANGE_CHUNK_BYTES // max(1, rows.shape[1]))
    this_rank = torch.distributed.get_rank()
    for owner_rank in range(num_partitions):
        positions = torch.nonzero(owner == owner_rank).flatten()
        for start in range(0, positions.numel(), chunk_rows):
            chunk_positions = positions[start : start + chunk_rows]
            if owner_rank == this_rank:
                buffer = rows[chunk_positions].to(device)
            else:
                buffer = torch.empty(
                    chunk_positions.numel(),
                    rows.shape[1],
                    dtype=torch.uint8,
                    device=device,
                )
            torch.distributed.broadcast(buffer, src=owner_rank)
            if owner_rank != this_rank:
                rows[chunk_positions] = buffer.cpu()


def _exchange_rows(
    dataset: "DistDataset", hot_rows: dict[NodeType, HotFeatureRows]
) -> None:
    """Fills the rows of every type that other ranks own, by broadcasts from their owners; a collective."""
    device = get_device_from_process_group()
    for node_type in sorted(hot_rows):
        owner = _node_book(dataset, node_type)[hot_rows[node_type].ids]
        _broadcast_rows(hot_rows[node_type].rows, owner, dataset.num_partitions, device)


def build_hot_feature_rows(
    dataset: "DistDataset", requested: Mapping[NodeType, Optional[int]]
) -> dict[NodeType, HotFeatureRows]:
    """Selects, fetches and places in shared memory the hot rows of every requested type.

    Runs in the process that called ``build_dataset``, on its default process group; every rank must call it with the
    same setting.
    Each step runs on this rank only, and then every rank agrees on whether every rank succeeded, so that every rank
    issues the same collectives and raises together.
    The steps are: local validation and the in-degree memory check, the in-degree, the selection and the agreement on
    the selected ids, the ``/dev/shm`` check, the allocation and filling of the rows this rank owns, and the broadcasts
    of the rows from their owners.
    Nothing is returned before the last agreement, so a failure leaves no partial result.
    Logs one line per type.

    Args:
        dataset: This rank's partition of the built dataset.
        requested: Per node type, the number of nodes to keep, or ``None`` for all.

    Returns:
        The kept rows of every requested type.

    Raises:
        RuntimeError: On every rank that did not fail itself, if any rank failed a step or the ranks selected
            different ids.
    """
    stores_and_counts, type_names = _run_step(
        "validation", lambda: (_check_request(dataset, requested), sorted(requested))
    )
    if any(names != type_names[0] for names in type_names):
        raise RuntimeError(
            f"{HOT_FEATURE_ROWS_ENV} names different node types on different ranks: {type_names}"
        )
    assert stores_and_counts is not None
    stores, node_counts = stores_and_counts

    select_start = time.monotonic()
    in_degrees, _ = _run_step(
        "in-degree", lambda: (_compute_in_degrees(dataset, node_counts), None)
    )
    assert in_degrees is not None

    def select_and_digest() -> tuple[
        tuple[dict[NodeType, torch.Tensor], dict[NodeType, float]], dict[NodeType, str]
    ]:
        selection = _select(in_degrees, requested)
        digests: dict[NodeType, str] = {}
        for node_type, ids in selection[0].items():
            digests[node_type] = hot_ids_digest(ids)
        return selection, digests

    selection, digests = _run_step("selection", select_and_digest)
    assert selection is not None
    hot_ids, shares = selection
    del in_degrees
    gc.collect()
    mismatched: list[str] = []
    for node_type in sorted(requested):
        by_rank: list[str] = []
        for rank_digests in digests:
            assert isinstance(rank_digests, dict)
            by_rank.append(str(rank_digests[node_type]))
        if len(set(by_rank)) > 1:
            mismatched.append(f"{node_type}: {by_rank}")
    if mismatched:
        raise RuntimeError(
            f"{HOT_FEATURE_ROWS_ENV}: the ranks selected different hot ids, so the in-degree differs or the setting "
            "is not identical on every node (digest of each rank, in rank order): "
            + "; ".join(mismatched)
        )
    select_seconds = time.monotonic() - select_start

    _run_step("shared memory", lambda: (_check_shared_memory(hot_ids, stores), None))
    hot_rows, _ = _run_step(
        "allocation", lambda: (_allocate_and_fill(dataset, stores, hot_ids), None)
    )
    assert hot_rows is not None
    exchange_start = time.monotonic()
    _run_step("exchange", lambda: (_exchange_rows(dataset, hot_rows), None))
    exchange_seconds = time.monotonic() - exchange_start
    for node_type in sorted(hot_rows):
        rows = hot_rows[node_type]
        logger.info(
            f"Hot feature rows of {node_type}: {rows.ids.numel():,} nodes, "
            f"{_human_bytes(rows.ids.numel() * (8 + rows.rows.shape[1]))}, {shares[node_type]:.1%} of in-edges, "
            f"selected in {select_seconds:.1f} s, exchanged in {exchange_seconds:.1f} s"
        )
    return hot_rows
