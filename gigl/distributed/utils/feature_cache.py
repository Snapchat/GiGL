"""Node feature rows that every machine keeps a copy of, built once per machine in the build process of ``build_dataset``.

Each machine holds one partition, so most feature rows a batch needs live on other machines.
The nodes that the most stored edges pull in as a sampled neighbor are the ones that other machines' batches ask for
most often.
Every machine keeps a copy of their rows that other machines own in shared memory, and the sampler reads them locally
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
from gigl.distributed.utils.degree import compute_global_neighbor_occurrences
from gigl.distributed.utils.device import get_device_from_process_group
from gigl.distributed.utils.fused_feature import CachedFeatureRows, FusedFeatureStore
from gigl.distributed.utils.partition_book import get_total_ids
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE
from gigl.utils.share_memory import allocate_preshared, share_memory

logger = Logger()

# Bytes of rows broadcast to the other ranks per collective.
_EXCHANGE_CHUNK_BYTES: Final[int] = 64 << 20


def build_cached_node_features(
    dataset: DistDataset, num_rows: Union[int, dict[NodeType, int]]
) -> Optional[Union[CachedFeatureRows, dict[NodeType, CachedFeatureRows]]]:
    """Selects the most-requested nodes, and puts their feature rows from every owner in shared memory on every rank.

    A collective on the default process group: every rank must call it with the same ``num_rows``, and each rank must
    hold the partition of its own rank.

    Per node type, the kept nodes are the ``num_rows`` nodes that the most stored edges pull in as a sampled neighbor;
    ties go to the lower node id.

    Args:
        dataset: This rank's partition of the built dataset.
        num_rows: Nodes to keep: one count for homogeneous or labeled homogeneous data, or one per node type.
            A count of -1 keeps every node of the type.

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
        start_time = time.monotonic()
        occurrences = compute_global_neighbor_occurrences(
            graph, dataset.edge_dir, get_total_ids(partition_book)
        )
        return _build_one(
            "homogeneous",
            FusedFeatureStore(features, packed, labels),
            partition_book,
            occurrences,
            num_rows,
            start_time,
        )
    assert isinstance(partition_book, dict)
    features_by_type = features or {}
    packed_by_type = packed or {}
    labels_by_type = labels or {}
    if isinstance(num_rows, int):
        # Labeled homogeneous data: homogeneous input whose node features are keyed by the default node type.
        if set(features_by_type) | set(packed_by_type) != {
            DEFAULT_HOMOGENEOUS_NODE_TYPE
        }:
            raise ValueError(
                "The dataset is heterogeneous, so num_rows must be a dict of node type to count."
            )
        num_rows = {DEFAULT_HOMOGENEOUS_NODE_TYPE: num_rows}
    cached: dict[NodeType, CachedFeatureRows] = {}
    # Sorted, so every rank issues its collectives in the same order.
    for node_type in sorted(num_rows):
        if node_type not in features_by_type and node_type not in packed_by_type:
            raise ValueError(f"num_rows names {node_type}, which has no node features.")
        type_book = partition_book[node_type]
        start_time = time.monotonic()
        occurrences = compute_global_neighbor_occurrences(
            graph, dataset.edge_dir, {node_type: get_total_ids(type_book)}
        )
        # A type may lack some of the stores (for example packed-only features, or no labels).
        store = FusedFeatureStore(
            features_by_type.get(node_type),
            packed_by_type.get(node_type),
            labels_by_type.get(node_type),
        )
        cached[node_type] = _build_one(
            node_type,
            store,
            type_book,
            occurrences[node_type],
            num_rows[node_type],
            start_time,
        )
    return cached


def _build_one(
    name: str,
    store: FusedFeatureStore,
    partition_book: Union[torch.Tensor, PartitionBook],
    occurrences: torch.Tensor,
    count: int,
    start_time: float,
) -> CachedFeatureRows:
    """Selects the cached ids of one node type, and broadcasts each rank's rows of them to every other rank.

    The rows are grouped by owner, so each broadcast fills one contiguous block, which stays fast if the rows spill to
    disk.

    A rank does not keep its own block: the sampler asks the cache only for ids that other ranks own.

    ``start_time`` is when the neighbor counting of this type began, for the log.
    """
    count_seconds = time.monotonic() - start_time
    store.lazy_init_with_ipc_handle()
    num_nodes = occurrences.numel()
    if count == -1:
        count = num_nodes
    # The stable sort keeps equal counts in id order, so ties go to the lower id and every rank selects the same ids.
    sorted_counts, order = torch.sort(occurrences, descending=True, stable=True)
    selected = order[:count].sort().values
    kept_counts = sorted_counts[:count]
    edge_share = int(kept_counts.sum(dtype=torch.int64)) / max(
        1, int(sorted_counts.sum(dtype=torch.int64))
    )
    highest_count = int(kept_counts[0])
    median_count = int(kept_counts[(kept_counts.numel() - 1) // 2])
    lowest_count = int(kept_counts[-1])
    del occurrences, sorted_counts, order, kept_counts
    owners = partition_book[selected].to(torch.int64)
    # Stable, so the ids of each owner stay ascending and the keys are sorted.
    by_owner = torch.sort(owners, stable=True).indices
    selected = selected[by_owner]
    owners = owners[by_owner]
    del by_owner
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    owner_ends = torch.bincount(owners, minlength=world_size).cumsum(0).tolist()
    own_start = owner_ends[rank - 1] if rank > 0 else 0
    own_end = owner_ends[rank]
    num_own = own_end - own_start
    keys = allocate_preshared(
        (selected.numel() - num_own,), torch.int64, random_access=True
    )
    torch.add(
        selected[:own_start],
        owners[:own_start],
        alpha=num_nodes,
        out=keys[:own_start],
    )
    torch.add(
        selected[own_end:], owners[own_end:], alpha=num_nodes, out=keys[own_start:]
    )
    del owners
    _, row_bytes = store.served_columns()
    rows = allocate_preshared(
        (keys.numel(), row_bytes), torch.uint8, random_access=True
    )
    device = get_device_from_process_group()
    chunk_rows = max(1, _EXCHANGE_CHUNK_BYTES // max(1, row_bytes))
    exchange_start_time = time.monotonic()
    owner_start = 0
    for owner, owner_end in enumerate(owner_ends):
        # The blocks after this rank's own block move up by its size.
        row_offset = 0 if owner < rank else -num_own
        for start in range(owner_start, owner_end, chunk_rows):
            end = min(start + chunk_rows, owner_end)
            if owner == rank:
                chunk = store.cpu_get(selected[start:end]).to(device)
            else:
                chunk = torch.empty(
                    (end - start, row_bytes), dtype=torch.uint8, device=device
                )
            torch.distributed.broadcast(chunk, src=owner)
            if owner != rank:
                rows[start + row_offset : end + row_offset] = chunk.cpu()
        owner_start = owner_end
    # allocate_preshared returns a plain tensor below its spill threshold; share those, the others are already shared.
    share_memory(entity=keys)
    share_memory(entity=rows)
    cache_bytes = keys.numel() * (8 + row_bytes)
    logger.info(
        f"Cached node features of {name}: {keys.numel():,} rows of {row_bytes} bytes ({cache_bytes / 2**20:,.1f} MiB), "
        f"{edge_share:.1%} of the edges that pull in this type. Neighbor counts of the kept nodes: highest {highest_count:,}, "
        f"median {median_count:,}, lowest {lowest_count:,}. Counted neighbors in {count_seconds:.1f} s, exchanged rows in "
        f"{time.monotonic() - exchange_start_time:.1f} s."
    )
    return CachedFeatureRows(keys=keys, rows=rows, num_nodes=num_nodes)
