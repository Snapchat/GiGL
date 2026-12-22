"""Small graphs split across N partitions, for tests that need real remote fetches between processes.

Three graphs are available, each as one ``DistDataset`` per rank:

- heterogeneous: users (ids 0 to 8, user 8 has no edges), items (0 to 7) and tags (0 to 3) with four edge types;
- homogeneous: the users and the ``USER_FOLLOWS_USER`` edges only;
- labeled homogeneous: one default node type with 9 nodes, its message passing edges and two label edge types.

Every graph is range partitioned, as the production partitioner builds it:

- Each node type is split into contiguous id ranges (``NODE_PARTITION_SIZES``) with a ``RangePartitionBook``. The sizes
  are uneven and differ between node types, so a lookup routed by the book of another type reads wrong rows.
- An edge is stored on the partition of its source under ``edge_dir="out"`` and of its destination under ``"in"``.
- Edge ids are ``arange`` per edge type over the edges ordered by that node, so each partition owns one contiguous range
  of edge ids, and the edge partition books are ``RangePartitionBook``s too. ``global_edge_indices`` gives the edges in
  edge id order.
- Every store maps an id to its row by the offset of the partition's range (``OffsetId2Index``).
"""

import contextlib
import signal
from collections.abc import Iterator
from typing import Any, Callable, Final, Literal, Optional, Union

import torch
from graphlearn_torch.distributed import init_rpc, init_worker_group, rpc_is_initialized
from graphlearn_torch.partition import RangePartitionBook

from gigl.distributed.constants import (
    FeatureTransport,
    NeighborTransport,
    resolve_feature_transport,
    resolve_ppr_neighbor_transport,
)
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.native_neighbor_server import (
    start_native_neighbor_server,
    stop_native_neighbor_server,
)
from gigl.distributed.utils import get_free_port, get_process_group_name
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.types.graph import (
    DEFAULT_HOMOGENEOUS_EDGE_TYPE,
    DEFAULT_HOMOGENEOUS_NODE_TYPE,
    FeaturePartitionData,
    FeatureQuantizationMetadata,
    GraphPartitionData,
    PartitionOutput,
    is_label_edge_type,
    message_passing_to_negative_label,
    message_passing_to_positive_label,
)

USER: Final[NodeType] = NodeType("user")
ITEM: Final[NodeType] = NodeType("item")
TAG: Final[NodeType] = NodeType("tag")
USER_BUYS_ITEM: Final[EdgeType] = EdgeType(USER, Relation("buys"), ITEM)
ITEM_BOUGHT_BY_USER: Final[EdgeType] = EdgeType(ITEM, Relation("bought_by"), USER)
USER_FOLLOWS_USER: Final[EdgeType] = EdgeType(USER, Relation("follows"), USER)
USER_TAGGED_TAG: Final[EdgeType] = EdgeType(USER, Relation("tagged"), TAG)
HETEROGENEOUS_EDGE_TYPES: Final[list[EdgeType]] = [
    USER_BUYS_ITEM,
    ITEM_BOUGHT_BY_USER,
    USER_FOLLOWS_USER,
    USER_TAGGED_TAG,
]
NUM_NODES: Final[dict[NodeType, int]] = {USER: 9, ITEM: 8, TAG: 4}
LABELED_HOMOGENEOUS_NUM_NODES: Final[int] = 9
# world size -> node type -> how many ids each partition owns, as one contiguous range in partition order.
NODE_PARTITION_SIZES: Final[dict[int, dict[NodeType, tuple[int, ...]]]] = {
    1: {USER: (9,), ITEM: (8,), TAG: (4,), DEFAULT_HOMOGENEOUS_NODE_TYPE: (9,)},
    2: {USER: (5, 4), ITEM: (3, 5), TAG: (1, 3), DEFAULT_HOMOGENEOUS_NODE_TYPE: (5, 4)},
    3: {
        USER: (2, 4, 3),
        ITEM: (3, 1, 4),
        TAG: (1, 2, 1),
        DEFAULT_HOMOGENEOUS_NODE_TYPE: (2, 4, 3),
    },
}

_NUM_RING_NODES: Final[int] = 8
_FEATURE_DIMENSION: Final[int] = 4


def _global_heterogeneous_edge_indices() -> dict[EdgeType, torch.Tensor]:
    """The whole heterogeneous graph as one ``[2, num_edges]`` COO tensor per edge type."""
    users = torch.arange(_NUM_RING_NODES)
    even_users = users[users % 2 == 0]
    followers = torch.cat([even_users, torch.tensor([1])])
    return {
        USER_BUYS_ITEM: torch.stack(
            [
                torch.cat([users, users]),
                torch.cat(
                    [(users + 1) % _NUM_RING_NODES, (users + 3) % _NUM_RING_NODES]
                ),
            ]
        ),
        ITEM_BOUGHT_BY_USER: torch.stack([users, (users + 2) % _NUM_RING_NODES]),
        USER_FOLLOWS_USER: torch.stack([followers, (followers + 2) % _NUM_RING_NODES]),
        USER_TAGGED_TAG: torch.stack([users, users % 4]),
    }


def _global_labeled_homogeneous_edge_indices() -> dict[EdgeType, torch.Tensor]:
    """The whole labeled homogeneous graph, label edge types included."""
    nodes = torch.arange(LABELED_HOMOGENEOUS_NUM_NODES)
    some_nodes = torch.tensor([0, 1, 2, 4, 6, 8])
    message_passing_sources = torch.cat([some_nodes, nodes])
    message_passing_destinations = torch.cat(
        [
            (some_nodes + 2) % LABELED_HOMOGENEOUS_NUM_NODES,
            (nodes + 5) % LABELED_HOMOGENEOUS_NUM_NODES,
        ]
    )
    return {
        DEFAULT_HOMOGENEOUS_EDGE_TYPE: torch.stack(
            [message_passing_sources, message_passing_destinations]
        ),
        message_passing_to_positive_label(DEFAULT_HOMOGENEOUS_EDGE_TYPE): torch.stack(
            [nodes, (nodes + 1) % LABELED_HOMOGENEOUS_NUM_NODES]
        ),
        message_passing_to_negative_label(DEFAULT_HOMOGENEOUS_EDGE_TYPE): torch.stack(
            [nodes, (nodes + 4) % LABELED_HOMOGENEOUS_NUM_NODES]
        ),
    }


def node_owners(node_type: NodeType, world_size: int) -> torch.Tensor:
    """The owning partition of every node of a type.

    Args:
        node_type (NodeType): The node type.
        world_size (int): The number of partitions.

    Returns:
        torch.Tensor: One partition index per node id.
    """
    sizes = torch.tensor(NODE_PARTITION_SIZES[world_size][node_type])
    return torch.repeat_interleave(torch.arange(world_size), sizes)


def global_edge_indices(
    kind: Literal["heterogeneous", "homogeneous", "labeled_homogeneous"],
    edge_dir: Literal["in", "out"] = "out",
) -> dict[EdgeType, torch.Tensor]:
    """The whole graph, each edge type in edge id order: column ``e`` of its ``[2, num_edges]`` tensor is edge ``e``.

    Args:
        kind (Literal["heterogeneous", "homogeneous", "labeled_homogeneous"]): Which graph.
        edge_dir (Literal["in", "out"]): ``"out"`` orders the edges by source, ``"in"`` by destination.

    Returns:
        dict[EdgeType, torch.Tensor]: The edges of every edge type.
    """
    if kind == "heterogeneous":
        edge_indices = _global_heterogeneous_edge_indices()
    elif kind == "homogeneous":
        edge_indices = {
            USER_FOLLOWS_USER: _global_heterogeneous_edge_indices()[USER_FOLLOWS_USER]
        }
    else:
        edge_indices = _global_labeled_homogeneous_edge_indices()
    owner_row = 0 if edge_dir == "out" else 1
    ordered: dict[EdgeType, torch.Tensor] = {}
    for edge_type, edge_index in edge_indices.items():
        order = torch.argsort(edge_index[owner_row], stable=True)
        ordered[edge_type] = edge_index[:, order]
    return ordered


def _range_partition_book(sizes: tuple[int, ...], rank: int) -> RangePartitionBook:
    """The ``RangePartitionBook`` of ranges of ``sizes``, as the production partitioner builds one."""
    partition_ranges: list[tuple[int, int]] = []
    start = 0
    for size in sizes:
        partition_ranges.append((start, start + size))
        start += size
    return RangePartitionBook(partition_ranges=partition_ranges, partition_idx=rank)


def _node_partition_books(
    node_types: list[NodeType], rank: int, world_size: int
) -> dict[NodeType, RangePartitionBook]:
    """The node partition book of every node type."""
    books: dict[NodeType, RangePartitionBook] = {}
    for node_type in node_types:
        sizes = NODE_PARTITION_SIZES[world_size][node_type]
        books[node_type] = _range_partition_book(sizes, rank)
    return books


def _partitioned_edges(
    edge_indices: dict[EdgeType, torch.Tensor],
    rank: int,
    world_size: int,
    edge_dir: Literal["in", "out"],
) -> tuple[dict[EdgeType, GraphPartitionData], dict[EdgeType, RangePartitionBook]]:
    """This rank's edges and the edge partition book of every edge type.

    Args:
        edge_indices (dict[EdgeType, torch.Tensor]): All edges, from ``global_edge_indices`` with the same ``edge_dir``.
        rank (int): This partition.
        world_size (int): The number of partitions.
        edge_dir (Literal["in", "out"]): ``"out"`` stores an edge on its source's partition, ``"in"`` on its
            destination's.

    Returns:
        tuple[dict[EdgeType, GraphPartitionData], dict[EdgeType, RangePartitionBook]]: This rank's edges with their
        global edge ids, and the edge partition books.
    """
    owner_row = 0 if edge_dir == "out" else 1
    node_type_position = 0 if edge_dir == "out" else 2
    partitioned_edge_index: dict[EdgeType, GraphPartitionData] = {}
    edge_partition_book: dict[EdgeType, RangePartitionBook] = {}
    for edge_type, edge_index in edge_indices.items():
        owners = node_owners(edge_type[node_type_position], world_size)
        edge_owners = owners[edge_index[owner_row]]
        sizes = tuple(torch.bincount(edge_owners, minlength=world_size).tolist())
        owned = edge_owners == rank
        edge_ids = torch.arange(edge_index.size(1))
        partitioned_edge_index[edge_type] = GraphPartitionData(
            edge_index=edge_index[:, owned], edge_ids=edge_ids[owned]
        )
        edge_partition_book[edge_type] = _range_partition_book(sizes, rank)
    return partitioned_edge_index, edge_partition_book


def _owned(
    book: RangePartitionBook, rank: int, table: torch.Tensor
) -> FeaturePartitionData:
    """The rows of ``table`` (indexed by global id) whose id ``book`` assigns to ``rank``, in id order."""
    owned = book[torch.arange(table.size(0))] == rank
    return FeaturePartitionData(feats=table[owned], ids=None)


def build_heterogeneous_partition(
    rank: int,
    world_size: int,
    edge_dir: Literal["in", "out"] = "out",
    with_node_features: bool = False,
) -> DistDataset:
    """Builds one partition of the heterogeneous graph.

    Node features, when requested, are float32 ``[num_nodes, 4]`` per node type with row ``i`` equal to ``[i, i, i, i]``.

    Args:
        rank (int): This partition.
        world_size (int): The number of partitions.
        edge_dir (Literal["in", "out"]): The sampling direction of the dataset.
        with_node_features (bool): Whether to add node features.

    Returns:
        DistDataset: The built partition.
    """
    partitioned_edge_index, edge_partition_book = _partitioned_edges(
        global_edge_indices("heterogeneous", edge_dir), rank, world_size, edge_dir
    )
    node_partition_book = _node_partition_books(list(NUM_NODES), rank, world_size)
    partitioned_node_features: Optional[dict[NodeType, FeaturePartitionData]] = None
    if with_node_features:
        partitioned_node_features = {}
        for node_type, num_nodes in NUM_NODES.items():
            ids = torch.arange(num_nodes, dtype=torch.float32)
            table = ids.unsqueeze(1).repeat(1, _FEATURE_DIMENSION)
            partitioned_node_features[node_type] = _owned(
                node_partition_book[node_type], rank, table
            )
    partition_output = PartitionOutput(
        node_partition_book=node_partition_book,
        edge_partition_book=edge_partition_book,
        partitioned_edge_index=partitioned_edge_index,
        partitioned_node_features=partitioned_node_features,
        partitioned_edge_features=None,
        partitioned_positive_labels=None,
        partitioned_negative_labels=None,
        partitioned_node_labels=None,
    )
    dataset = DistDataset(rank=rank, world_size=world_size, edge_dir=edge_dir)
    dataset.build(partition_output=partition_output)
    return dataset


def build_homogeneous_partition(
    rank: int, world_size: int, edge_dir: Literal["in", "out"] = "out"
) -> DistDataset:
    """Builds one partition of the homogeneous graph: the users and ``USER_FOLLOWS_USER``.

    Args:
        rank (int): This partition.
        world_size (int): The number of partitions.
        edge_dir (Literal["in", "out"]): The sampling direction of the dataset.

    Returns:
        DistDataset: The built partition, with one partition book per kind and one ``GraphPartitionData``.
    """
    partitioned_edge_index, edge_partition_book = _partitioned_edges(
        global_edge_indices("homogeneous", edge_dir), rank, world_size, edge_dir
    )
    partition_output = PartitionOutput(
        node_partition_book=_node_partition_books([USER], rank, world_size)[USER],
        edge_partition_book=edge_partition_book[USER_FOLLOWS_USER],
        partitioned_edge_index=partitioned_edge_index[USER_FOLLOWS_USER],
        partitioned_node_features=None,
        partitioned_edge_features=None,
        partitioned_positive_labels=None,
        partitioned_negative_labels=None,
        partitioned_node_labels=None,
    )
    dataset = DistDataset(rank=rank, world_size=world_size, edge_dir=edge_dir)
    dataset.build(partition_output=partition_output)
    return dataset


def build_labeled_homogeneous_partition(rank: int, world_size: int) -> DistDataset:
    """Builds one partition of the labeled homogeneous graph, with ``edge_dir="out"``.

    The label edges are stored in ``partitioned_edge_index`` like any other edge type, as
    ``create_heterogeneous_dataset_for_ablp`` stores them.

    Args:
        rank (int): This partition.
        world_size (int): The number of partitions.

    Returns:
        DistDataset: The built partition.
    """
    partitioned_edge_index, edge_partition_book = _partitioned_edges(
        global_edge_indices("labeled_homogeneous"), rank, world_size, "out"
    )
    partition_output = PartitionOutput(
        node_partition_book=_node_partition_books(
            [DEFAULT_HOMOGENEOUS_NODE_TYPE], rank, world_size
        ),
        edge_partition_book=edge_partition_book,
        partitioned_edge_index=partitioned_edge_index,
        partitioned_node_features=None,
        partitioned_edge_features=None,
        partitioned_positive_labels=None,
        partitioned_negative_labels=None,
        partitioned_node_labels=None,
    )
    dataset = DistDataset(rank=rank, world_size=world_size, edge_dir="out")
    dataset.build(partition_output=partition_output)
    return dataset


def _feature_rows(columns: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """A ``[num_ids, len(columns)]`` table whose column ``c`` is ``columns[c]``, one value per id."""
    return torch.stack(columns, dim=1).to(dtype)


def _user_tables(
    num_nodes: int, raw_dtype: torch.dtype, node_label_columns: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The global raw, packed and label tables of the users; every value is a function of the user's id."""
    ids = torch.arange(num_nodes)
    raw = _feature_rows([ids, ids + 0.5, -ids], raw_dtype)
    packed = _feature_rows([(7 * ids) % 256, (7 * ids + 1) % 256], torch.uint8)
    labels = _feature_rows([ids, 100 + ids], torch.int64)[:, :node_label_columns]
    return raw, packed, labels


def _edge_tables(
    num_edges: int, raw_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """The global raw ``[e, e + 0.5]`` and packed ``[e % 256]`` tables of an edge type with edge features."""
    ids = torch.arange(num_edges)
    return (
        _feature_rows([ids, ids + 0.5], raw_dtype),
        _feature_rows([ids % 256], torch.uint8),
    )


def _quantization_metadata(
    raw_columns: int, packed_columns: int
) -> FeatureQuantizationMetadata:
    """Metadata of a type whose last ``packed_columns`` logical columns are 8-bit packed, one byte each.

    Production always has metadata for packed columns; the values here are only shaped like it, the test graphs hold
    arbitrary bytes.
    """
    return FeatureQuantizationMetadata(
        bits=8,
        feature_dim=raw_columns + packed_columns,
        quantized_feature_indices=tuple(
            range(raw_columns, raw_columns + packed_columns)
        ),
        clip_min=0.0,
        clip_max=255.0,
    )


_NUM_BUYS_EDGES: Final[int] = 16
_NUM_FOLLOWS_EDGES: Final[int] = 5
_GraphKind = Literal["heterogeneous", "homogeneous", "labeled_homogeneous"]
# store name -> node or edge type -> the global table of the store, one row per id
_Tables = dict[str, dict[Union[NodeType, EdgeType], torch.Tensor]]


def expected_feature_tables(
    kind: _GraphKind, raw_dtype: torch.dtype, node_label_columns: int, packed: bool
) -> _Tables:
    """The global table of every store of the graph, written out from the documented formulas.

    Args:
        kind: Which graph.
        raw_dtype: The dtype of the raw tables.
        node_label_columns: The number of label columns, 1 or 2.
        packed: Whether the graph has packed sidecars.

    Returns:
        Store name (``node_features``, ``node_labels``, ``node_packed_features``, ``edge_features``,
        ``edge_packed_features``) -> node or edge type -> the table with one row per id.
    """
    users = torch.arange(9)
    user_raw = torch.stack([users, users + 0.5, -users], dim=1).to(raw_dtype)
    user_packed = torch.stack([(7 * users) % 256, (7 * users + 1) % 256], dim=1).to(
        torch.uint8
    )
    user_labels = torch.stack([users, 100 + users], dim=1)[:, :node_label_columns]
    if kind == "labeled_homogeneous":
        return {
            "node_features": {DEFAULT_HOMOGENEOUS_NODE_TYPE: user_raw},
            "node_labels": {DEFAULT_HOMOGENEOUS_NODE_TYPE: user_labels},
        }
    buys = torch.arange(_NUM_BUYS_EDGES)
    buys_raw = torch.stack([buys, buys + 0.5], dim=1).to(raw_dtype)
    buys_packed = (buys % 256).unsqueeze(1).to(torch.uint8)
    tables: _Tables = {
        "node_features": {USER: user_raw},
        "node_labels": {USER: user_labels},
        "node_packed_features": {},
        "edge_features": {},
        "edge_packed_features": {},
    }
    if packed:
        tables["node_packed_features"][USER] = user_packed
    follows = torch.arange(_NUM_FOLLOWS_EDGES)
    if kind == "homogeneous":
        follows_raw = torch.stack([follows, follows + 0.5], dim=1).to(raw_dtype)
        tables["edge_features"][USER_FOLLOWS_USER] = follows_raw
        if packed:
            follows_packed = (follows % 256).unsqueeze(1).to(torch.uint8)
            tables["edge_packed_features"][USER_FOLLOWS_USER] = follows_packed
        return tables
    items = torch.arange(8)
    tags = torch.arange(4)
    tables["node_features"][ITEM] = torch.stack([100 + items] * 4, dim=1).to(raw_dtype)
    if packed:
        tag_columns = [(3 * tags + c) % 256 for c in range(3)]
        tables["node_packed_features"][TAG] = torch.stack(tag_columns, dim=1).to(
            torch.uint8
        )
        tables["edge_packed_features"][USER_BUYS_ITEM] = buys_packed
    tables["edge_features"][USER_BUYS_ITEM] = buys_raw
    tables["edge_features"][USER_FOLLOWS_USER] = (-follows).unsqueeze(1).to(raw_dtype)
    return tables


def build_featured_partition(
    rank: int,
    world_size: int,
    kind: Literal["heterogeneous", "homogeneous", "labeled_homogeneous"],
    edge_dir: Literal["in", "out"] = "out",
    raw_dtype: torch.dtype = torch.float32,
    node_label_columns: int = 1,
    packed: bool = True,
    with_features: bool = True,
    labeled_homogeneous_packed: bool = False,
) -> DistDataset:
    """Builds one partition of a graph with node and edge features, packed sidecars and node labels.

    The graphs and their ownership are those of the other builders. Every value is a function of the global id, so a
    row that was fetched from the wrong place cannot match the global table:

    - heterogeneous: ``user`` raw ``[9, 3]`` row ``i = [i, i + 0.5, -i]``, packed ``uint8 [9, 2] = [7i % 256,
      (7i + 1) % 256]``, labels ``int64 [9, node_label_columns] = [i, 100 + i]`` cut to the columns;
      ``item`` raw only ``[8, 4] = [100 + i] * 4``; ``tag`` packed only ``[4, 3] = [(3i + c) % 256]``; edge features
      on ``USER_BUYS_ITEM`` (raw ``[E, 2] = [e, e + 0.5]``, packed ``[E, 1] = [e % 256]``) and on
      ``USER_FOLLOWS_USER`` (raw only ``[E, 1] = [-e]``).
    - homogeneous: the user rows above, and ``USER_FOLLOWS_USER`` edge raw and packed as for ``USER_BUYS_ITEM``.
    - labeled homogeneous: raw ``[9, 3]`` and labels as for ``user``; no packed sidecar, no edge features.

    Raw values are cast to ``raw_dtype``. Edge feature partition books are the edge partition books.

    Packed sidecars come with quantization metadata (8 bits, one byte per packed column), as in production, so
    ``DistDataset.build`` describes every type, ``tag`` included, which has no raw store.
    The bytes themselves are not quantized values.

    Args:
        rank (int): This partition.
        world_size (int): The number of partitions.
        kind (Literal["heterogeneous", "homogeneous", "labeled_homogeneous"]): Which graph.
        edge_dir (Literal["in", "out"]): The sampling direction; the labeled homogeneous graph supports ``"out"``
            only.
        raw_dtype (torch.dtype): The dtype of the raw feature tables.
        node_label_columns (int): The number of columns of the node labels, 1 or 2.
        packed (bool): Whether to build the packed sidecars.
        with_features (bool): ``False`` builds the same graph and ownership with no node features, packed sidecars,
            node labels or edge features; ``raw_dtype``, ``node_label_columns`` and ``packed`` are then ignored.
        labeled_homogeneous_packed (bool): Gives the labeled homogeneous graph the packed node sidecar of the users
            (as for ``user``) when ``packed`` is also set. Off by default, which keeps that graph's stores as documented
            above.

    Returns:
        DistDataset: The built partition.

    Raises:
        ValueError: For ``edge_dir="in"`` on the labeled homogeneous graph.
    """
    if kind == "labeled_homogeneous" and edge_dir != "out":
        raise ValueError("The labeled homogeneous graph supports edge_dir='out' only.")
    edge_indices = global_edge_indices(kind, edge_dir)
    if kind == "heterogeneous":
        node_counts = dict(NUM_NODES)
    elif kind == "homogeneous":
        node_counts = {USER: NUM_NODES[USER]}
    else:
        node_counts = {DEFAULT_HOMOGENEOUS_NODE_TYPE: LABELED_HOMOGENEOUS_NUM_NODES}
    partitioned_edge_index, edge_partition_book = _partitioned_edges(
        edge_indices, rank, world_size, edge_dir
    )
    node_partition_book = _node_partition_books(list(node_counts), rank, world_size)

    node_features: dict[NodeType, FeaturePartitionData] = {}
    node_packed_features: dict[NodeType, FeaturePartitionData] = {}
    node_labels: dict[NodeType, FeaturePartitionData] = {}
    node_metadata: dict[NodeType, FeatureQuantizationMetadata] = {}
    edge_features: dict[EdgeType, FeaturePartitionData] = {}
    edge_packed_features: dict[EdgeType, FeaturePartitionData] = {}
    edge_metadata: dict[EdgeType, FeatureQuantizationMetadata] = {}
    if with_features:
        user_type = USER
        if kind == "labeled_homogeneous":
            user_type = DEFAULT_HOMOGENEOUS_NODE_TYPE
        user_raw, user_packed, user_labels = _user_tables(
            node_counts[user_type], raw_dtype, node_label_columns
        )
        user_book = node_partition_book[user_type]
        node_features[user_type] = _owned(user_book, rank, user_raw)
        node_labels[user_type] = _owned(user_book, rank, user_labels)
        if packed and (kind != "labeled_homogeneous" or labeled_homogeneous_packed):
            node_packed_features[user_type] = _owned(user_book, rank, user_packed)
            node_metadata[user_type] = _quantization_metadata(3, 2)
        if kind == "heterogeneous":
            item_ids = torch.arange(NUM_NODES[ITEM])
            item_raw = _feature_rows([100 + item_ids] * 4, raw_dtype)
            item_book = node_partition_book[ITEM]
            node_features[ITEM] = _owned(item_book, rank, item_raw)
            if packed:
                tag_ids = torch.arange(NUM_NODES[TAG])
                tag_columns = [(3 * tag_ids + c) % 256 for c in range(3)]
                tag_packed = _feature_rows(tag_columns, torch.uint8)
                tag_book = node_partition_book[TAG]
                node_packed_features[TAG] = _owned(tag_book, rank, tag_packed)
                node_metadata[TAG] = _quantization_metadata(0, 3)
        if kind != "labeled_homogeneous":
            main_edge_type = USER_BUYS_ITEM
            if kind == "homogeneous":
                main_edge_type = USER_FOLLOWS_USER
            num_edges = edge_indices[main_edge_type].size(1)
            edge_raw, edge_packed = _edge_tables(num_edges, raw_dtype)
            main_book = edge_partition_book[main_edge_type]
            edge_features[main_edge_type] = _owned(main_book, rank, edge_raw)
            if packed:
                edge_packed_features[main_edge_type] = _owned(
                    main_book, rank, edge_packed
                )
                edge_metadata[main_edge_type] = _quantization_metadata(2, 1)
            if kind == "heterogeneous":
                follows_ids = torch.arange(edge_indices[USER_FOLLOWS_USER].size(1))
                follows_raw = _feature_rows([-follows_ids], raw_dtype)
                follows_book = edge_partition_book[USER_FOLLOWS_USER]
                edge_features[USER_FOLLOWS_USER] = _owned(
                    follows_book, rank, follows_raw
                )

    def stores_or_none(stores: dict[Any, Any], homogeneous_key: Any) -> Any:
        """``None`` for no stores, the single store of the homogeneous graph, else the dict of stores."""
        if not stores:
            return None
        if kind == "homogeneous":
            return stores[homogeneous_key]
        return stores

    def quantization_metadata_or_none(metadata: dict[NodeType, Any]) -> Any:
        """The scalar metadata of the one node type of a labeled homogeneous graph, as the loader expects."""
        if kind == "labeled_homogeneous" and metadata:
            return metadata[DEFAULT_HOMOGENEOUS_NODE_TYPE]
        return stores_or_none(metadata, USER)

    partition_output = PartitionOutput(
        node_partition_book=stores_or_none(node_partition_book, USER),
        edge_partition_book=stores_or_none(edge_partition_book, USER_FOLLOWS_USER),
        partitioned_edge_index=stores_or_none(
            partitioned_edge_index, USER_FOLLOWS_USER
        ),
        partitioned_node_features=stores_or_none(node_features, USER),
        partitioned_edge_features=stores_or_none(edge_features, USER_FOLLOWS_USER),
        partitioned_positive_labels=None,
        partitioned_negative_labels=None,
        partitioned_node_labels=stores_or_none(node_labels, USER),
        partitioned_node_packed_features=stores_or_none(node_packed_features, USER),
        partitioned_edge_packed_features=stores_or_none(
            edge_packed_features, USER_FOLLOWS_USER
        ),
    )
    dataset = DistDataset(
        rank=rank,
        world_size=world_size,
        edge_dir=edge_dir,
        node_quantization_metadata=quantization_metadata_or_none(node_metadata),
        edge_quantization_metadata=stores_or_none(edge_metadata, USER_FOLLOWS_USER),
    )
    dataset.build(partition_output=partition_output)
    return dataset


def total_degree_tensors(
    kind: Literal["heterogeneous", "homogeneous", "labeled_homogeneous"],
    edge_dir: Literal["in", "out"] = "out",
) -> Union[torch.Tensor, dict[NodeType, torch.Tensor]]:
    """The degree tensors a PPR sampler on the graph needs.

    Each is int32 and holds, per node, the sum over every non-label edge type of the degree along ``edge_dir``.

    Args:
        kind (Literal["heterogeneous", "homogeneous", "labeled_homogeneous"]): Which graph.
        edge_dir (Literal["in", "out"]): The sampling direction.

    Returns:
        Union[torch.Tensor, dict[NodeType, torch.Tensor]]: One tensor for the homogeneous graph, else one per node type.
    """
    num_nodes: dict[NodeType, int]
    if kind == "heterogeneous":
        edge_indices = _global_heterogeneous_edge_indices()
        num_nodes = dict(NUM_NODES)
    elif kind == "homogeneous":
        edge_indices = {
            USER_FOLLOWS_USER: _global_heterogeneous_edge_indices()[USER_FOLLOWS_USER]
        }
        num_nodes = {USER: NUM_NODES[USER]}
    else:
        edge_indices = _global_labeled_homogeneous_edge_indices()
        num_nodes = {DEFAULT_HOMOGENEOUS_NODE_TYPE: LABELED_HOMOGENEOUS_NUM_NODES}
    anchor_row = 0 if edge_dir == "out" else 1
    anchor_type_index = 0 if edge_dir == "out" else 2
    degrees: dict[NodeType, torch.Tensor] = {
        node_type: torch.zeros(count, dtype=torch.int32)
        for node_type, count in num_nodes.items()
    }
    for edge_type, edge_index in edge_indices.items():
        if is_label_edge_type(edge_type):
            continue
        anchor_type = edge_type[anchor_type_index]
        degrees[anchor_type] += torch.bincount(
            edge_index[anchor_row], minlength=num_nodes[anchor_type]
        ).to(torch.int32)
    if kind == "homogeneous":
        return degrees[USER]
    return degrees


def init_partition_rpc(rank: int, world_size: int, master_port: int) -> None:
    """Joins the sampling RPC group of ``world_size`` processes on this machine.

    Args:
        rank (int): This process's rank.
        world_size (int): The number of processes.
        master_port (int): The port of the RPC master on ``127.0.0.1``.
    """
    init_worker_group(world_size=world_size, rank=rank)
    init_rpc(master_addr="127.0.0.1", master_port=master_port, num_rpc_threads=4)


def init_in_process_rpc() -> None:
    """Makes sure the unit-test process has an RPC group of one process.

    GLT initialises RPC at most once per process and never again after a shutdown.
    This is safe to call from any number of tests: after the first call it does nothing.
    The group is named like the one that ``distributed_partitioner_test`` creates in the same process,
    so the tests can run in either order and share it.
    Tests that use it must not shut RPC down. The group ends when the process exits.
    Tests that need to shut RPC down run in their own processes (``mp.spawn``).
    """
    if rpc_is_initialized():
        return
    init_worker_group(world_size=1, rank=0, group_name=get_process_group_name(0))
    init_rpc(master_addr="127.0.0.1", master_port=get_free_port(), num_rpc_threads=4)


def run_with_timeout(function: Callable[[], None], timeout_seconds: int = 300) -> None:
    """Runs ``function``, failing instead of hanging if it takes more than ``timeout_seconds``.

    Args:
        function (Callable[[], None]): What to run.
        timeout_seconds (int): The limit.

    Raises:
        TimeoutError: If ``function`` is still running after ``timeout_seconds``.
    """

    def on_timeout(*_: Any) -> None:
        raise TimeoutError(f"Still running after {timeout_seconds} seconds.")

    signal.signal(signal.SIGALRM, on_timeout)
    signal.alarm(timeout_seconds)
    try:
        function()
    finally:
        signal.alarm(0)


@contextlib.contextmanager
def native_neighbor_server_if_tcp(dataset: DistDataset) -> Iterator[None]:
    """Runs a native neighbor server over ``dataset`` while the neighbor or the feature transport is TCP.

    Does nothing when both transports are RPC.
    The server advertises ``127.0.0.1``. It is stopped on exit, also after an exception.

    Args:
        dataset (DistDataset): The dataset to serve.
    """
    neighbor_is_tcp = resolve_ppr_neighbor_transport() is NeighborTransport.TCP
    feature_is_tcp = resolve_feature_transport() is FeatureTransport.TCP
    if not neighbor_is_tcp and not feature_is_tcp:
        yield
        return
    start_native_neighbor_server(
        dataset, serve_features=feature_is_tcp, advertised_host="127.0.0.1"
    )
    try:
        yield
    finally:
        stop_native_neighbor_server(dataset)


def start_native_neighbor_server_if_tcp(dataset: DistDataset) -> None:
    """Starts a native neighbor server over ``dataset`` when the neighbor or the feature transport is TCP.

    Does nothing when both transports are RPC.
    The server advertises ``127.0.0.1``.
    It is never stopped here: ``start_native_neighbor_server`` registers a stop at exit of the starting process.
    Use it only in a process that exits after the test, such as one started by ``mp.spawn``, and use
    ``native_neighbor_server_if_tcp`` when the server must stop earlier.

    Args:
        dataset (DistDataset): The dataset to serve.
    """
    neighbor_is_tcp = resolve_ppr_neighbor_transport() is NeighborTransport.TCP
    feature_is_tcp = resolve_feature_transport() is FeatureTransport.TCP
    if neighbor_is_tcp or feature_is_tcp:
        start_native_neighbor_server(
            dataset, serve_features=feature_is_tcp, advertised_host="127.0.0.1"
        )
