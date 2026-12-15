"""Node feature rows that every machine keeps a copy of, built once in the process that calls ``build_dataset``.

Each machine holds one partition, so most feature rows a batch needs live on other machines.
The nodes with the highest global in-degree are the ones that other machines' batches ask for most often.
Every machine keeps a copy of their rows in shared memory, and the sampler reads them locally
(``FusedDistFeature.attach_cached_rows``).

A cached row is the exact served byte row of ``FusedFeatureStore.cpu_get`` for its node, so a batch is the same with and
without the cache.
"""

import time
from typing import Final, Optional, Union

import torch
from graphlearn_torch.data import Graph
from graphlearn_torch.partition import PartitionBook
from graphlearn_torch.typing import NodeType

from gigl.common.logger import Logger
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.utils.degree import compute_global_in_degree
from gigl.distributed.utils.device import get_device_from_process_group
from gigl.distributed.utils.fused_feature import CachedFeatureRows, FusedFeatureStore
from gigl.distributed.utils.partition_book import get_total_ids
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE
from gigl.utils.share_memory import allocate_preshared, is_disk_backed, share_memory

logger = Logger()

# Bytes of rows broadcast to the other ranks per collective.
_EXCHANGE_CHUNK_BYTES: Final[int] = 64 << 20


def build_cached_node_features(
    dataset: DistDataset, num_rows: Union[int, dict[NodeType, int]]
) -> Optional[Union[CachedFeatureRows, dict[NodeType, CachedFeatureRows]]]:
    """Selects the most-referenced nodes, and puts their feature rows from every owner in shared memory on every rank.

    A collective on the default process group: every rank must call it with the same ``num_rows``, and each rank must
    hold the partition of its own rank.

    Per node type, the kept nodes are the ``num_rows`` nodes with the highest global in-degree; ties go to the lower
    node id.

    Args:
        dataset: This rank's partition of the built dataset.
        num_rows: Nodes to keep: one count for homogeneous data, or one per node type.

    Returns:
        The cached rows, shaped like ``dataset.node_features``; ``None`` with one rank, which holds every row.

    Raises:
        ValueError: If the dataset's partition is not this rank's, or ``num_rows`` does not match the shape of the node
            features.
    """
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    if world_size == 1:
        logger.info("One rank holds every feature row, so no node features are cached.")
        return None
    if dataset.partition_idx != rank:
        raise ValueError(
            f"The dataset holds partition {dataset.partition_idx}, but this is rank {rank}."
        )
    graph = dataset.graph
    assert graph is not None
    features = dataset.node_features
    packed = dataset.node_packed_features
    labels = dataset.node_labels
    partition_book = dataset.node_feat_pb
    assert partition_book is not None
    if isinstance(graph, Graph):
        if not isinstance(num_rows, int):
            raise ValueError("The dataset is homogeneous, so num_rows must be an int.")
        if features is None and packed is None:
            raise ValueError("The dataset has no node features to cache.")
        assert not isinstance(features, dict) and not isinstance(packed, dict)
        assert not isinstance(labels, dict) and not isinstance(partition_book, dict)
        in_degree = compute_global_in_degree(
            graph, dataset.edge_dir, get_total_ids(partition_book)
        )
        return _build_one(
            "homogeneous",
            FusedFeatureStore(features, packed, labels),
            partition_book,
            in_degree,
            num_rows,
        )
    assert isinstance(partition_book, dict)
    # A labeled homogeneous dataset keys its node features by the default homogeneous node type.
    if isinstance(num_rows, int):
        num_rows = {DEFAULT_HOMOGENEOUS_NODE_TYPE: num_rows}
    features_by_type = features or {}
    packed_by_type = packed or {}
    labels_by_type = labels or {}
    cached: dict[NodeType, CachedFeatureRows] = {}
    # Sorted, so every rank issues its collectives in the same order.
    for node_type in sorted(num_rows):
        if node_type not in features_by_type and node_type not in packed_by_type:
            raise ValueError(f"num_rows names {node_type}, which has no node features.")
        type_book = partition_book[node_type]
        in_degree = compute_global_in_degree(
            graph, dataset.edge_dir, {node_type: get_total_ids(type_book)}
        )
        store = FusedFeatureStore(
            features_by_type.get(node_type),
            packed_by_type.get(node_type),
            labels_by_type.get(node_type),
        )
        cached[node_type] = _build_one(
            node_type, store, type_book, in_degree[node_type], num_rows[node_type]
        )
    return cached


def _select_top_ids(in_degree: torch.Tensor, count: int) -> torch.Tensor:
    """The ids of the ``count`` largest entries of ``in_degree``, sorted ascending; ties go to the lower id.

    The stable sort keeps equal entries in id order, so every rank that holds the same tensor selects the same ids.

    Example:
        >>> _select_top_ids(torch.tensor([5, 1, 5, 3, 3, 0]), 3).tolist()
        [0, 2, 3]
    """
    return (
        torch.sort(in_degree, descending=True, stable=True)
        .indices[:count]
        .sort()
        .values
    )


def _allocate_shared(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """An uninitialized tensor in shared memory; raises if it did not fit in memory and was placed on disk."""
    tensor = allocate_preshared(shape, dtype, random_access=True)
    if is_disk_backed(tensor):
        raise RuntimeError(
            f"The cached node features {tuple(shape)} did not fit in memory and were placed on disk, where "
            "scattered reads are very slow. Lower num_cached_node_feature_rows."
        )
    return tensor


def _build_one(
    name: str,
    store: FusedFeatureStore,
    partition_book: Union[torch.Tensor, PartitionBook],
    in_degree: torch.Tensor,
    count: int,
) -> CachedFeatureRows:
    """Selects the cached ids of one node type, and broadcasts each rank's rows of them to every other rank."""
    start_time = time.monotonic()
    store.lazy_init_with_ipc_handle()
    selected = _select_top_ids(in_degree, count)
    edge_share = int(in_degree[selected].sum(dtype=torch.int64)) / max(
        1, int(in_degree.sum(dtype=torch.int64))
    )
    del in_degree
    ids = _allocate_shared((selected.numel(),), torch.int64)
    ids.copy_(selected)
    del selected
    _, row_bytes = store.served_columns()
    rows = _allocate_shared((ids.numel(), row_bytes), torch.uint8)
    owners = partition_book[ids]
    rank = torch.distributed.get_rank()
    device = get_device_from_process_group()
    chunk_rows = max(1, _EXCHANGE_CHUNK_BYTES // max(1, row_bytes))
    for owner in range(torch.distributed.get_world_size()):
        owned_positions = torch.nonzero(owners == owner).flatten()
        for start in range(0, owned_positions.numel(), chunk_rows):
            positions = owned_positions[start : start + chunk_rows]
            if owner == rank:
                chunk = store.cpu_get(ids[positions]).to(device)
            else:
                chunk = torch.empty(
                    (positions.numel(), row_bytes), dtype=torch.uint8, device=device
                )
            torch.distributed.broadcast(chunk, src=owner)
            rows[positions] = chunk.cpu()
    share_memory(entity=ids)
    share_memory(entity=rows)
    logger.info(
        f"Cached node features of {name}: {ids.numel():,} rows of {row_bytes} bytes, {edge_share:.1%} of in-edges, "
        f"built in {time.monotonic() - start_time:.1f} s"
    )
    return CachedFeatureRows(ids=ids, rows=rows)
