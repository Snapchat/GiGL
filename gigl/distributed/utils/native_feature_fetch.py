"""Python side of the native feature fetch over TCP.

``served_feature_types`` and ``local_feature_types`` describe a partition's feature stores to
``gigl_core.neighbor_fetch``, ``store_mask`` picks the stores of one fetch, and ``AsyncFeatureFetchClient`` turns the
client's completion file descriptor into awaitable fetches on one asyncio loop (the reader is shared with
``AsyncNeighborFetchClient``).

The frame limit (``GIGL_NATIVE_FETCH_MAX_FRAME_BYTES``) must be identical on every node: a feature client fails a peer
whose limit is below its own.
"""

import asyncio
from typing import Literal, Optional, Union, cast

import torch
from gigl_core import neighbor_fetch
from graphlearn_torch.data import Feature
from graphlearn_torch.partition import RangePartitionBook
from graphlearn_torch.partition.partition_book import OffsetId2Index
from graphlearn_torch.typing import EdgeType, NodeType

from gigl.common.logger import Logger
from gigl.distributed.constants import (
    FEATURE_TRANSPORT_ENV,
    PPR_NEIGHBOR_TRANSPORT_ENV,
    native_feature_connections_per_peer,
    native_fetch_max_frame_bytes,
    native_fetch_request_timeout_seconds,
)
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.utils.fused_feature import FusedFeatureStore
from gigl.distributed.utils.native_feature_lookup import _type_key
from gigl.distributed.utils.native_neighbor_fetch import (
    AsyncNativeFetchClient,
    raise_open_file_limit,
    resolve_peer_addresses,
)

logger = Logger()


def feature_type_key(
    kind: Literal["node", "edge"],
    entity_type: Optional[Union[NodeType, EdgeType]],
) -> str:
    """The key of a node or edge type's feature stores on the wire.

    Example:
        >>> feature_type_key("node", None)
        'node/homogeneous'
        >>> feature_type_key("edge", None)
        'edge/homogeneous'

    Args:
        kind (Literal["node", "edge"]): Whether the stores hold node or edge features.
        entity_type (Optional[Union[NodeType, EdgeType]]): The node or edge type, or ``None`` for homogeneous data.

    Returns:
        str: ``"<kind>/<type key>"``.
    """
    return f"{kind}/{_type_key(entity_type)}"


def _range_partitioning_error(found: str) -> ValueError:
    """The error of a dataset that the native TCP transports cannot serve because it is not range partitioned."""
    return ValueError(
        f"The native TCP transports need range partitioning, but {found}. To use torch RPC instead, set "
        f"{PPR_NEIGHBOR_TRANSPORT_ENV} and {FEATURE_TRANSPORT_ENV} to rpc or leave them unset."
    )


def _partition_book_view(
    partition_book: Union[torch.Tensor, RangePartitionBook],
) -> neighbor_fetch.PartitionBookView:
    """A native view of one node or edge type's partition book.

    Args:
        partition_book (Union[torch.Tensor, RangePartitionBook]): The type's partition book.

    Returns:
        neighbor_fetch.PartitionBookView: The view over the same ranges.

    Raises:
        ValueError: If the book is not a ``RangePartitionBook``, for example a tensor.
    """
    if isinstance(partition_book, RangePartitionBook):
        return neighbor_fetch.PartitionBookView(partition_book.partition_bounds)
    raise _range_partitioning_error(
        f"a partition book is a {type(partition_book).__name__}, not a RangePartitionBook"
    )


def _check_node_partition_books(node_partition_book: object) -> None:
    """Raises unless every node type's partition book is a ``RangePartitionBook``.

    Args:
        node_partition_book (object): The book of homogeneous data, or a dict of one book per node type.

    Raises:
        ValueError: As ``_partition_book_view``.
    """
    books = [node_partition_book]
    if isinstance(node_partition_book, dict):
        books = list(node_partition_book.values())
    for book in books:
        _partition_book_view(cast(Union[torch.Tensor, RangePartitionBook], book))


def _stores_by_type(
    stores: Optional[Union[Feature, dict[NodeType, Feature], dict[EdgeType, Feature]]],
) -> dict[Optional[Union[NodeType, EdgeType]], Feature]:
    """A dataset's stores of one kind, keyed by type; a single ``Feature`` of homogeneous data is keyed ``None``."""
    if stores is None:
        return {}
    if isinstance(stores, Feature):
        return {None: stores}
    return dict(stores)


def _columns(
    feature: Optional[Feature],
) -> Optional[neighbor_fetch.FeatureStoreColumns]:
    """The native description of one store; the tensors are referenced, not copied.

    Args:
        feature (Optional[Feature]): The store, or ``None``.

    Returns:
        Optional[neighbor_fetch.FeatureStoreColumns]: ``None`` for no store.

    Raises:
        ValueError: If the store's ``id2index`` is not an ``OffsetId2Index``, as range partitioning gives.
    """
    if feature is None:
        return None
    feature.lazy_init_with_ipc_handle()
    if not isinstance(feature.id2index, OffsetId2Index):
        raise _range_partitioning_error(
            f"a feature store's id2index is a {type(feature.id2index).__name__}, not an OffsetId2Index"
        )
    return neighbor_fetch.FeatureStoreColumns(
        values=feature.feature_tensor,
        id_offset=int(feature.id2index.offset),
    )


def _served_types_with_entities(
    dataset: DistDataset,
) -> list[
    tuple[
        neighbor_fetch.ServedFeatureType,
        Literal["node", "edge"],
        Optional[Union[NodeType, EdgeType]],
    ]
]:
    """Every feature type of the dataset with its kind and entity type, sorted by key."""
    node_labels = _stores_by_type(dataset.node_labels)
    node_raw = _stores_by_type(dataset.node_features)
    node_packed = _stores_by_type(dataset.node_packed_features)
    edge_raw = _stores_by_type(dataset.edge_features)
    edge_packed = _stores_by_type(dataset.edge_packed_features)
    entries: list[
        tuple[
            neighbor_fetch.ServedFeatureType,
            Literal["node", "edge"],
            Optional[Union[NodeType, EdgeType]],
        ]
    ] = []
    for node_type in node_labels.keys() | node_raw.keys() | node_packed.keys():
        served = neighbor_fetch.ServedFeatureType(
            key=feature_type_key("node", node_type),
            node_labels=_columns(node_labels.get(node_type)),
            raw=_columns(node_raw.get(node_type)),
            packed=_columns(node_packed.get(node_type)),
        )
        entries.append((served, "node", node_type))
    for edge_type in edge_raw.keys() | edge_packed.keys():
        served = neighbor_fetch.ServedFeatureType(
            key=feature_type_key("edge", edge_type),
            node_labels=None,
            raw=_columns(edge_raw.get(edge_type)),
            packed=_columns(edge_packed.get(edge_type)),
        )
        entries.append((served, "edge", edge_type))
    entries.sort(key=lambda entry: entry[0].key)
    return entries


def served_feature_types(
    dataset: DistDataset,
) -> list[neighbor_fetch.ServedFeatureType]:
    """Describes a partition's feature stores for a ``NeighborFetchServer``, sorted by key.

    Node types are the union of the types of the node labels, node features and node packed features; edge types are
    those of the edge features and edge packed features.
    The tensors are referenced, not copied, so the caller must keep them unchanged while the server runs.

    Args:
        dataset (DistDataset): The partition's dataset.

    Returns:
        list[neighbor_fetch.ServedFeatureType]: One entry per node or edge type with at least one store, sorted by
            ``feature_type_key``; the index is the wire feature type id.

    Raises:
        ValueError: If a store's ``id2index`` is not an ``OffsetId2Index``.
    """
    return [served for served, _, _ in _served_types_with_entities(dataset)]


def _local_feature_types_with_keys(
    dataset: DistDataset,
) -> tuple[list[neighbor_fetch.LocalFeatureType], list[str]]:
    """Describes a partition's feature stores and their partition books for a ``FeatureFetchClient``, sorted by key.

    Args:
        dataset (DistDataset): The partition's dataset.

    Returns:
        tuple[list[neighbor_fetch.LocalFeatureType], list[str]]: The entries of ``served_feature_types``, each with its
            type's ``node_feat_pb`` or ``edge_feat_pb``, and their keys in the same order.

    Raises:
        ValueError: If a type has no partition book, its book is not a ``RangePartitionBook``, or a store's
            ``id2index`` is not an ``OffsetId2Index``.
    """
    local: list[neighbor_fetch.LocalFeatureType] = []
    keys: list[str] = []
    for served, kind, entity_type in _served_types_with_entities(dataset):
        books = dataset.node_feat_pb if kind == "node" else dataset.edge_feat_pb
        book: object
        if isinstance(books, dict):
            if entity_type not in books:
                raise ValueError(f"No feature partition book for {served.key}")
            book = books[entity_type]
        else:
            book = books
        if book is None:
            raise ValueError(f"No feature partition book for {served.key}")
        keys.append(served.key)
        local.append(
            neighbor_fetch.LocalFeatureType(
                served=served,
                partition_book=_partition_book_view(
                    cast(Union[torch.Tensor, RangePartitionBook], book)
                ),
            )
        )
    return local, keys


def local_feature_types(
    dataset: DistDataset,
) -> list[neighbor_fetch.LocalFeatureType]:
    """Describes a partition's feature stores and their partition books for a ``FeatureFetchClient``, sorted by key.

    Args:
        dataset (DistDataset): The partition's dataset.

    Returns:
        list[neighbor_fetch.LocalFeatureType]: The entries of ``served_feature_types``, each with its type's
            ``node_feat_pb`` or ``edge_feat_pb``.

    Raises:
        ValueError: If a type has no partition book, its book is not a ``RangePartitionBook``, or a store's
            ``id2index`` is not an ``OffsetId2Index``.
    """
    return _local_feature_types_with_keys(dataset)[0]


def store_mask(store: FusedFeatureStore, with_node_labels: bool) -> int:
    """The ``FEATURE_STORE_*`` bits of the stores a fetch reads from a fused store.

    Args:
        store (FusedFeatureStore): The type's fused store.
        with_node_labels (bool): Whether the fetch wants the node labels, if the store has them.

    Returns:
        int: The mask; 0 if the store has none of the wanted stores.
    """
    mask = 0
    if with_node_labels and store.node_label_store is not None:
        mask |= neighbor_fetch.FEATURE_STORE_NODE_LABELS
    if store.raw_store is not None:
        mask |= neighbor_fetch.FEATURE_STORE_RAW
    if store.packed_store is not None:
        mask |= neighbor_fetch.FEATURE_STORE_PACKED
    return mask


class AsyncFeatureFetchClient(
    AsyncNativeFetchClient[
        neighbor_fetch.FeatureFetchClient, neighbor_fetch.FeatureFetchCompletion
    ]
):
    """Awaitable feature fetches over a ``FeatureFetchClient``, resolved on one asyncio loop."""

    def __init__(self, client: neighbor_fetch.FeatureFetchClient) -> None:
        """Wraps a client; the loop is picked up on the first ``start_fetch``.

        Args:
            client (neighbor_fetch.FeatureFetchClient): The client to wrap.
        """
        super().__init__(client, "feature fetch client")

    def start_fetch(
        self, items: list[tuple[int, int, torch.Tensor]]
    ) -> "asyncio.Future[neighbor_fetch.FeatureFetchCompletion]":
        """Submits a fetch and returns the future of its completion.

        Must run on the loop thread.

        Args:
            items (list[tuple[int, int, torch.Tensor]]): ``(feature type index, store mask, int64 CPU ids)``.

        Returns:
            asyncio.Future[neighbor_fetch.FeatureFetchCompletion]: Resolves to the completion, or raises
                ``RuntimeError`` with its ``error_message``.

        Raises:
            RuntimeError: If the client was closed or its completion reader failed.
            ValueError: As raised, unchanged, by ``FeatureFetchClient.submit`` for invalid input.
        """
        return self.start(lambda token: self.client.submit(token=token, items=items))


# (partition index, server address, why this process cannot use the tcp transport or None, feature schema fingerprint)
FeatureTransportChoice = tuple[
    int, Optional[tuple[str, int]], Optional[str], Optional[int]
]


def feature_transport_choice(
    dataset: DistDataset, device: torch.device
) -> FeatureTransportChoice:
    """What this process tells the others when its sampler is built for the tcp feature transport.

    Never raises, because it runs before a collective that every rank must reach.

    Args:
        dataset (DistDataset): The sampler's dataset.
        device (torch.device): The sampler's device.

    Returns:
        FeatureTransportChoice: The partition index, the server address, the reason this process cannot use the
            transport (``None`` if it can) and the fingerprint of its feature schema.
    """
    problem: Optional[str] = None
    fingerprint: Optional[int] = None
    if device != torch.device("cpu"):
        problem = f"the sampler device is {device}, not CPU"
    elif dataset.native_neighbor_server_address is None:
        problem = "the dataset has no native neighbor server address"
    else:
        try:
            # Everything that can fail on this rank alone when the client is built is checked here, before the
            # collective, so a failure is reported to every rank instead of leaving them waiting.
            _local_feature_types_with_keys(dataset)
            native_fetch_request_timeout_seconds()
            native_fetch_max_frame_bytes()
            native_feature_connections_per_peer()
            fingerprint = neighbor_fetch.feature_schema_fingerprint(
                served_feature_types(dataset), dataset.num_partitions
            )
        except Exception as error:
            logger.exception("The tcp feature client cannot be built")
            problem = f"the tcp feature client cannot be built: {type(error).__name__}: {error}"
    return (
        dataset.partition_idx,
        dataset.native_neighbor_server_address,
        problem,
        fingerprint,
    )


def resolve_feature_peers(
    choices_by_worker: dict[str, FeatureTransportChoice],
    own_partition_index: int,
    num_partitions: int,
) -> list[neighbor_fetch.PeerAddress]:
    """Checks every worker's tcp feature transport choice and returns the servers of the other partitions.

    Every process runs this on the same gathered choices, so all of them raise the same error.
    The checks are separate passes: first every worker's own problem, then that all feature schemas are equal, then
    the addresses.

    Args:
        choices_by_worker (dict[str, FeatureTransportChoice]): The choice of every worker, all for the tcp transport.
        own_partition_index (int): This process's partition.
        num_partitions (int): The number of partitions.

    Returns:
        list[neighbor_fetch.PeerAddress]: One peer per other partition, sorted by partition.

    Raises:
        RuntimeError: If any worker has a problem, the feature schemas differ, or the addresses are incomplete.
    """
    problems: list[str] = []
    for worker_name, (_, _, problem, _) in choices_by_worker.items():
        if problem is not None:
            problems.append(f"{worker_name}: {problem}")
    if problems:
        raise RuntimeError(
            f"{FEATURE_TRANSPORT_ENV}=tcp cannot be used; " + "; ".join(problems)
        )
    fingerprints: dict[str, Optional[int]] = {}
    addresses_by_worker: dict[str, tuple[int, Optional[tuple[str, int]]]] = {}
    for worker_name, choice in choices_by_worker.items():
        fingerprints[worker_name] = choice[3]
        addresses_by_worker[worker_name] = (choice[0], choice[1])
    if len(set(fingerprints.values())) > 1:
        described: list[str] = []
        for worker_name, fingerprint in fingerprints.items():
            described.append(f"{worker_name}: {fingerprint}")
        raise RuntimeError(
            "The feature schema (types, store dtypes and widths) differs between processes, so the tcp feature "
            f"transport ({FEATURE_TRANSPORT_ENV}) cannot be used; fingerprints: "
            + ", ".join(described)
        )
    return resolve_peer_addresses(
        addresses_by_worker, own_partition_index, num_partitions, FEATURE_TRANSPORT_ENV
    )


def build_feature_fetch_client(
    dataset: DistDataset, peers: list[neighbor_fetch.PeerAddress]
) -> Optional[tuple[AsyncFeatureFetchClient, dict[str, int]]]:
    """The feature client of a sampler, and the index of every feature type key in its sorted list.

    Raises the process's open file limit first.

    Args:
        dataset (DistDataset): The sampler's dataset.
        peers (list[neighbor_fetch.PeerAddress]): The server of every other partition.

    Returns:
        Optional[tuple[AsyncFeatureFetchClient, dict[str, int]]]: ``None`` if the dataset has no feature stores.
    """
    local_types, keys = _local_feature_types_with_keys(dataset)
    if not local_types:
        return None
    raise_open_file_limit()
    client = neighbor_fetch.FeatureFetchClient(
        partition_index=dataset.partition_idx,
        num_partitions=dataset.num_partitions,
        feature_types=local_types,
        peers=peers,
        request_timeout_seconds=float(native_fetch_request_timeout_seconds()),
        max_frame_bytes=native_fetch_max_frame_bytes(),
        connections_per_peer=native_feature_connections_per_peer(),
    )
    index_by_key: dict[str, int] = {}
    for index, key in enumerate(keys):
        index_by_key[key] = index
    return AsyncFeatureFetchClient(client), index_by_key
