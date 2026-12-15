"""The featured test partitions, and ``local_feature_types`` checked against a real server built on them."""

import time
from typing import Any, Final, Literal, Optional, Union, cast

import torch
from gigl_core import neighbor_fetch
from graphlearn_torch.data import Feature
from graphlearn_torch.partition import RangePartitionBook
from graphlearn_torch.partition.partition_book import OffsetId2Index

from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.utils import native_feature_fetch
from gigl.src.common.types.graph_data import EdgeType, NodeType
from tests.test_assets.distributed.multi_partition_graph import (
    ITEM,
    RANGE_PARTITION_SIZES,
    TAG,
    USER,
    USER_BUYS_ITEM,
    USER_FOLLOWS_USER,
    build_featured_partition,
    expected_feature_tables,
)
from tests.test_assets.distributed.utils import wait_until_readable
from tests.test_assets.test_case import TestCase

_WAIT_SECONDS: Final[float] = 10.0
_Kind = Literal["heterogeneous", "homogeneous", "labeled_homogeneous"]
_EdgeDirection = Literal["in", "out"]
_KINDS: Final[list[_Kind]] = ["heterogeneous", "homogeneous", "labeled_homogeneous"]


def _stored_pairs(store: Feature, owned_ids: torch.Tensor) -> dict[int, torch.Tensor]:
    """The ``(global id -> row)`` pairs a store holds, for the ids its partition owns."""
    store.lazy_init_with_ipc_handle()
    rows = store.feature_tensor
    assert rows.size(0) == owned_ids.numel()
    pairs: dict[int, torch.Tensor] = {}
    for global_id in owned_ids:
        pairs[int(global_id)] = rows[store.id2index[global_id]]
    return pairs


def _book_of(
    dataset: DistDataset,
    is_edge_store: bool,
    entity_type: Union[NodeType, EdgeType],
    kind: _Kind,
) -> torch.Tensor:
    """The partition book of one node or edge type, as a tensor."""
    if is_edge_store:
        books = cast(Any, dataset.edge_pb)
    else:
        books = cast(Any, dataset.node_pb)
    if kind == "homogeneous":
        return books
    return books[entity_type]


def _stores_of(dataset: DistDataset, name: str) -> dict[object, Feature]:
    stores = getattr(dataset, name)
    if stores is None:
        return {}
    if isinstance(stores, Feature):
        return {None: stores}
    return dict(stores)


class FeaturedPartitionTest(TestCase):
    _datasets: dict[tuple[_Kind, int, _EdgeDirection], list[DistDataset]]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._datasets = {}
        for kind in _KINDS:
            for world_size in (2, 3):
                for edge_dir in ("out", "in"):
                    if kind == "labeled_homogeneous" and edge_dir == "in":
                        continue
                    partitions: list[DistDataset] = []
                    for rank in range(world_size):
                        partitions.append(
                            build_featured_partition(rank, world_size, kind, edge_dir)
                        )
                    cls._datasets[(kind, world_size, edge_dir)] = partitions

    @classmethod
    def tearDownClass(cls) -> None:
        # Each dataset holds shared-memory descriptors open until it is freed.
        cls._datasets.clear()
        super().tearDownClass()

    def _assert_covers_every_store(
        self,
        kind: _Kind,
        datasets: list[DistDataset],
        raw_dtype: torch.dtype = torch.float32,
        node_label_columns: int = 1,
        packed: bool = True,
    ) -> None:
        expected = expected_feature_tables(kind, raw_dtype, node_label_columns, packed)
        for name, tables in expected.items():
            is_edge_store = name.startswith("edge")
            for entity_type, table in tables.items():
                union: dict[int, torch.Tensor] = {}
                for rank, dataset in enumerate(datasets):
                    stores = _stores_of(dataset, name)
                    # A homogeneous dataset keeps its only store of a kind under no type.
                    store_key: Any = entity_type
                    if kind == "homogeneous":
                        store_key = None
                    store = stores[store_key]
                    self.assertEqual(store.feature_tensor.dtype, table.dtype)
                    book = _book_of(dataset, is_edge_store, entity_type, kind)
                    owned_ids = torch.arange(table.size(0))[
                        book[: table.size(0)] == rank
                    ]
                    pairs = _stored_pairs(store, owned_ids)
                    self.assertFalse(union.keys() & pairs.keys())
                    union.update(pairs)
                self.assertEqual(sorted(union), list(range(table.size(0))))
                actual = torch.stack([union[i] for i in range(table.size(0))])
                self.assert_tensor_equality(actual, table)
            for dataset in datasets:
                held = set(_stores_of(dataset, name))
                wanted: set[Any] = set(tables)
                if kind == "homogeneous" and tables:
                    wanted = {None}
                self.assertEqual(held, wanted)

    def test_featured_partitions_cover_every_store(self) -> None:
        for (kind, world_size, edge_dir), datasets in self._datasets.items():
            with self.subTest(kind=kind, world_size=world_size, edge_dir=edge_dir):
                self._assert_covers_every_store(kind, datasets)

    def test_dtype_label_columns_and_packed_options(self) -> None:
        for kind in ("heterogeneous", "homogeneous"):
            with self.subTest(kind=kind):
                datasets: list[DistDataset] = []
                for rank in range(2):
                    datasets.append(
                        build_featured_partition(
                            rank,
                            2,
                            kind,
                            raw_dtype=torch.float64,
                            node_label_columns=2,
                            packed=False,
                        )
                    )
                self._assert_covers_every_store(
                    kind,
                    datasets,
                    raw_dtype=torch.float64,
                    node_label_columns=2,
                    packed=False,
                )

    def test_packed_sidecars_come_with_feature_info(self) -> None:
        dataset = self._datasets[("heterogeneous", 2, "out")][0]
        node_feature_info = cast(Any, dataset.node_feature_info)
        edge_feature_info = cast(Any, dataset.edge_feature_info)
        self.assertEqual(set(node_feature_info), {USER, ITEM, TAG})
        self.assertEqual(node_feature_info[TAG].dim, 3)
        self.assertEqual(set(edge_feature_info), {USER_BUYS_ITEM, USER_FOLLOWS_USER})

    def test_range_partitioned_stores_hold_their_range_at_its_offset(self) -> None:
        datasets: list[DistDataset] = []
        for rank in range(3):
            datasets.append(
                build_featured_partition(
                    rank, 3, "heterogeneous", range_partitioned=True
                )
            )
        tables = expected_feature_tables("heterogeneous", torch.float32, 1, True)
        checked_stores = 0
        for name, tables_by_type in tables.items():
            for entity_type, table in tables_by_type.items():
                start = 0
                for rank, dataset in enumerate(datasets):
                    end = start + RANGE_PARTITION_SIZES[entity_type][rank]
                    store = _stores_of(dataset, name)[entity_type]
                    store.lazy_init_with_ipc_handle()
                    self.assertIsInstance(store.id2index, OffsetId2Index)
                    self.assertEqual(store.id2index.offset, start)
                    self.assert_tensor_equality(store.feature_tensor, table[start:end])
                    is_edge_store = name.startswith("edge")
                    book = _book_of(
                        dataset, is_edge_store, entity_type, "heterogeneous"
                    )
                    self.assertIsInstance(book, RangePartitionBook)
                    start = end
                    checked_stores += 1
        # Eight stores (user and item raw, user and tag packed, user labels, two edge raw, one edge packed) per partition.
        self.assertEqual(checked_stores, 8 * 3)

    def test_without_features_every_store_is_none(self) -> None:
        for kind in _KINDS:
            with self.subTest(kind=kind):
                dataset = build_featured_partition(
                    0,
                    2,
                    kind,
                    raw_dtype=torch.float64,
                    node_label_columns=2,
                    with_features=False,
                )
                self.assertIsNone(dataset.node_features)
                self.assertIsNone(dataset.node_packed_features)
                self.assertIsNone(dataset.node_labels)
                self.assertIsNone(dataset.edge_features)
                self.assertIsNone(dataset.edge_packed_features)


def _wait_for_completion(
    client: neighbor_fetch.FeatureFetchClient,
) -> neighbor_fetch.FeatureFetchCompletion:
    deadline = time.monotonic() + _WAIT_SECONDS
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("no completion arrived in time")
        wait_until_readable(client.completion_file_descriptor(), remaining)
        completions = client.take_completions()
        if completions:
            return completions[0]


class LocalFeatureTypesTest(TestCase):
    _client_datasets: dict[_Kind, DistDataset]
    _server_datasets: dict[_Kind, DistDataset]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # Partition 0 is the client's, partition 1 the server's. The heterogeneous graph gives its three node types
        # three different books on the ids they share (user i % 2, item (i + 1) % 2, tag [0, 0, 0, 1]), so a fetch
        # routed by the book of the wrong node type reads wrong rows.
        hetero_owners: dict[NodeType, Union[int, torch.Tensor]] = {
            ITEM: 1,
            TAG: torch.tensor([0, 0, 0, 1]),
        }
        cls._client_datasets = {}
        cls._server_datasets = {}
        cls._client_datasets["heterogeneous"] = build_featured_partition(
            0, 2, "heterogeneous", node_owner_offsets=hetero_owners
        )
        cls._server_datasets["heterogeneous"] = build_featured_partition(
            1, 2, "heterogeneous", node_owner_offsets=hetero_owners
        )
        # The homogeneous case checks the node book (i % 2) against the edge book ([0, 0, 0, 0, 1]).
        cls._client_datasets["homogeneous"] = build_featured_partition(
            0, 2, "homogeneous"
        )
        cls._server_datasets["homogeneous"] = build_featured_partition(
            1, 2, "homogeneous"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        # Each dataset holds shared-memory descriptors open until it is freed.
        cls._client_datasets.clear()
        cls._server_datasets.clear()
        super().tearDownClass()

    def _fetch_and_compare(
        self,
        kind: _Kind,
        types: list[tuple[str, Union[NodeType, EdgeType], tuple[Optional[str], ...]]],
    ) -> None:
        """Fetches every type, every id, from the server of partition 1, and compares with the global tables.

        ``types`` lists ``(feature type key, entity type, store name of node labels / raw / packed or None)``.
        """
        client_dataset = self._client_datasets[kind]
        server = neighbor_fetch.NeighborFetchServer(
            partition_index=1,
            num_partitions=2,
            edge_direction="out",
            edge_types=[],
            bind_host="127.0.0.1",
            feature_types=native_feature_fetch.served_feature_types(
                self._server_datasets[kind]
            ),
        )
        self.addCleanup(server.stop)
        client = neighbor_fetch.FeatureFetchClient(
            partition_index=0,
            num_partitions=2,
            feature_types=native_feature_fetch.local_feature_types(client_dataset),
            peers=[
                neighbor_fetch.PeerAddress(
                    host="127.0.0.1", port=server.port(), partition_index=1
                )
            ],
            request_timeout_seconds=_WAIT_SECONDS,
        )
        self.addCleanup(client.shutdown)
        expected = expected_feature_tables(kind, torch.float32, 1, True)
        sorted_keys: list[str] = []
        for served in native_feature_fetch.served_feature_types(client_dataset):
            sorted_keys.append(served.key)
        self.assertEqual(sorted_keys, sorted(key for key, _, _ in types))
        masks = (
            neighbor_fetch.FEATURE_STORE_NODE_LABELS,
            neighbor_fetch.FEATURE_STORE_RAW,
            neighbor_fetch.FEATURE_STORE_PACKED,
        )
        for key, entity_type, store_names in types:
            num_ids = 0
            mask = 0
            for store_name, bit in zip(store_names, masks):
                if store_name is not None:
                    num_ids = expected[store_name][entity_type].size(0)
                    mask |= bit
            ids = torch.arange(num_ids, dtype=torch.int64).flip(0)
            with self.subTest(kind=kind, key=key):
                client.submit(token=1, items=[(sorted_keys.index(key), mask, ids)])
                completion = _wait_for_completion(client)
                self.assertIsNone(completion.error_message)
                self.assertGreater(completion.stats["feat_remote_rows"], 0)
                self.assertGreater(completion.stats["feat_local_rows"], 0)
                for store_name, rows in zip(store_names, completion.rows_by_item[0]):
                    if store_name is None:
                        self.assertIsNone(rows)
                        continue
                    assert rows is not None
                    self.assert_tensor_equality(
                        rows, expected[store_name][entity_type][ids]
                    )

    def test_every_heterogeneous_type_is_routed_by_its_own_partition_book(self) -> None:
        key = native_feature_fetch.feature_type_key
        self._fetch_and_compare(
            "heterogeneous",
            [
                (
                    key("node", USER),
                    USER,
                    ("node_labels", "node_features", "node_packed_features"),
                ),
                (key("node", ITEM), ITEM, (None, "node_features", None)),
                (key("node", TAG), TAG, (None, None, "node_packed_features")),
                (
                    key("edge", USER_BUYS_ITEM),
                    USER_BUYS_ITEM,
                    (None, "edge_features", "edge_packed_features"),
                ),
                (
                    key("edge", USER_FOLLOWS_USER),
                    USER_FOLLOWS_USER,
                    (None, "edge_features", None),
                ),
            ],
        )

    def test_homogeneous_node_and_edge_books_route_their_own_stores(self) -> None:
        key = native_feature_fetch.feature_type_key
        self._fetch_and_compare(
            "homogeneous",
            [
                (
                    key("node", None),
                    USER,
                    ("node_labels", "node_features", "node_packed_features"),
                ),
                (
                    key("edge", None),
                    USER_FOLLOWS_USER,
                    (None, "edge_features", "edge_packed_features"),
                ),
            ],
        )

    def test_a_type_without_a_partition_book_raises(self) -> None:
        for kind in ("heterogeneous", "homogeneous"):
            dataset = self._client_datasets[kind]
            # The datasets are shared by the tests of the class, so the books are put back. A book is read from
            # the feature book if there is one, else from the graph book, so both are cleared.
            saved = (
                dataset._node_feat_pb,
                dataset._node_partition_book,
                dataset._edge_feat_pb,
                dataset._edge_partition_book,
            )
            self.addCleanup(self._restore_books, dataset, saved)
            empty: Any = {}
            if kind == "homogeneous":
                empty = None
            for books in ("node", "edge"):
                with self.subTest(kind=kind, books=books):
                    if books == "node":
                        dataset._node_feat_pb = empty
                        dataset._node_partition_book = empty
                    else:
                        dataset._edge_feat_pb = empty
                        dataset._edge_partition_book = empty
                    try:
                        with self.assertRaises(ValueError):
                            native_feature_fetch.local_feature_types(dataset)
                    finally:
                        self._restore_books(dataset, saved)

    @staticmethod
    def _restore_books(dataset: DistDataset, saved: tuple[Any, Any, Any, Any]) -> None:
        (
            dataset._node_feat_pb,
            dataset._node_partition_book,
            dataset._edge_feat_pb,
            dataset._edge_partition_book,
        ) = saved
