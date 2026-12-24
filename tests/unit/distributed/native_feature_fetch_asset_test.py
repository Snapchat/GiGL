"""``local_feature_types`` checked against a real server built on the featured test partitions."""

import time
from typing import Any, Final, Literal, Optional, Union
from unittest.mock import patch

import torch
from gigl_core import neighbor_fetch
from graphlearn_torch.data import Feature

from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.utils import native_feature_fetch
from gigl.src.common.types.graph_data import EdgeType, NodeType
from tests.test_assets.distributed.multi_partition_graph import (
    ITEM,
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
        # Partition 0 is the client's, partition 1 the server's. The three node types of the heterogeneous graph have
        # three different books on the ids they share (users split after id 4, items after 2, tags after 0), so a fetch
        # routed by the book of the wrong node type reads wrong rows.
        cls._client_datasets = {}
        cls._server_datasets = {}
        kinds: tuple[_Kind, ...] = ("heterogeneous", "homogeneous")
        for kind in kinds:
            cls._client_datasets[kind] = build_featured_partition(0, 2, kind)
            cls._server_datasets[kind] = build_featured_partition(1, 2, kind)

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

    def test_every_type_is_routed_by_its_own_partition_book(self) -> None:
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
        # The homogeneous graph checks the node book (split after id 4) against the edge book (split after id 3).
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

    def test_a_dataset_that_is_not_range_partitioned_raises(self) -> None:
        dataset = self._client_datasets["homogeneous"]
        node_feature = dataset.node_features
        assert isinstance(node_feature, Feature)
        tensor_book = torch.zeros(9, dtype=torch.int64)
        # The datasets are shared by the tests of the class, so every change is put back by ``patch.object``.
        for name, target, attribute, value in [
            ("node book", dataset, "_node_feat_pb", tensor_book),
            ("edge feature book", dataset, "_edge_feat_pb", tensor_book),
            ("id2index", node_feature, "id2index", torch.arange(9)),
        ]:
            with self.subTest(name):
                with patch.object(target, attribute, value):
                    with self.assertRaises(ValueError):
                        native_feature_fetch.local_feature_types(dataset)
        with patch.object(node_feature, "id2index", torch.arange(9)):
            with self.assertRaises(ValueError):
                native_feature_fetch.served_feature_types(dataset)

    @staticmethod
    def _restore_books(dataset: DistDataset, saved: tuple[Any, Any, Any, Any]) -> None:
        (
            dataset._node_feat_pb,
            dataset._node_partition_book,
            dataset._edge_feat_pb,
            dataset._edge_partition_book,
        ) = saved
