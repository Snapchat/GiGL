"""The feature part of ``gigl_core.neighbor_fetch``, ``native_feature_fetch`` and ``AsyncFeatureFetchClient``.

A server for partition 1 and a client for partition 0 run in the same process and talk over a loopback socket.
Ids are owned by ``id % 2``.
"""

import ast
import time
from pathlib import Path
from typing import Final

import torch
from gigl_core import neighbor_fetch
from graphlearn_torch.data import Feature
from graphlearn_torch.partition.partition_book import OffsetId2Index

from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.utils import native_feature_fetch
from tests.test_assets.distributed.utils import wait_until_readable
from tests.test_assets.test_case import TestCase

_NUM_NODES: Final[int] = 12
_NUM_PARTITIONS: Final[int] = 2
_WAIT_SECONDS: Final[float] = 10.0
_USER_KEY: Final[str] = "node/user"
_ITEM_KEY: Final[str] = "node/item"
_FETCH_IDS: Final[list[int]] = [5, 0, 7, 2, 11, 4]
_ALL_STORES: Final[int] = 7


def _global_tensors() -> dict[str, torch.Tensor]:
    """The whole graph's stores: user labels, raw and packed, and item packed."""
    nodes = torch.arange(_NUM_NODES)
    return {
        "user_labels": (nodes * 10).unsqueeze(1),
        "user_raw": torch.stack([nodes, nodes + 100, nodes + 200], dim=1).float(),
        "user_packed": torch.stack([nodes, nodes + 50], dim=1).to(torch.uint8),
        "item_packed": torch.stack([nodes + 1, nodes + 2, nodes + 3], dim=1).to(
            torch.uint8
        ),
    }


def _columns(
    global_values: torch.Tensor, partition_index: int
) -> neighbor_fetch.FeatureStoreColumns:
    """The rows of the ids that ``partition_index`` owns, with a table from global id to row."""
    owned = torch.nonzero(
        torch.arange(_NUM_NODES) % _NUM_PARTITIONS == partition_index
    ).flatten()
    id_to_row = torch.zeros(_NUM_NODES, dtype=torch.int64)
    id_to_row[owned] = torch.arange(owned.numel())
    return neighbor_fetch.FeatureStoreColumns(
        values=global_values[owned].contiguous(), id_to_row=id_to_row, id_offset=None
    )


def _served_types(partition_index: int) -> list[neighbor_fetch.ServedFeatureType]:
    tensors = _global_tensors()
    return [
        neighbor_fetch.ServedFeatureType(
            key=_ITEM_KEY,
            node_labels=None,
            raw=None,
            packed=_columns(tensors["item_packed"], partition_index),
        ),
        neighbor_fetch.ServedFeatureType(
            key=_USER_KEY,
            node_labels=_columns(tensors["user_labels"], partition_index),
            raw=_columns(tensors["user_raw"], partition_index),
            packed=_columns(tensors["user_packed"], partition_index),
        ),
    ]


def _make_server() -> neighbor_fetch.NeighborFetchServer:
    return neighbor_fetch.NeighborFetchServer(
        partition_index=1,
        num_partitions=_NUM_PARTITIONS,
        edge_direction="out",
        edge_types=[],
        bind_host="127.0.0.1",
        port=0,
        io_threads=2,
        lookup_threads=2,
        feature_types=_served_types(1),
        feature_threads=2,
    )


def _make_client(peer_port: int) -> neighbor_fetch.FeatureFetchClient:
    book = neighbor_fetch.PartitionBookView.from_tensor(
        torch.arange(_NUM_NODES, dtype=torch.int64) % _NUM_PARTITIONS
    )
    local_types = [
        neighbor_fetch.LocalFeatureType(served=served, partition_book=book)
        for served in _served_types(0)
    ]
    return neighbor_fetch.FeatureFetchClient(
        partition_index=0,
        num_partitions=_NUM_PARTITIONS,
        feature_types=local_types,
        peers=[
            neighbor_fetch.PeerAddress(
                host="127.0.0.1", port=peer_port, partition_index=1
            )
        ],
        request_timeout_seconds=_WAIT_SECONDS,
    )


def _items() -> list[tuple[int, int, torch.Tensor]]:
    """Both types: the item type (index 0) packed only, the user type (index 1) all three stores."""
    ids = torch.tensor(_FETCH_IDS, dtype=torch.int64)
    return [(0, 4, ids), (1, _ALL_STORES, ids)]


def _wait_for_completions(
    client: neighbor_fetch.FeatureFetchClient, count: int
) -> list[neighbor_fetch.FeatureFetchCompletion]:
    """Blocks on the completion file descriptor until ``count`` completions were taken, or raises ``TimeoutError``."""
    completions: list[neighbor_fetch.FeatureFetchCompletion] = []
    deadline = time.monotonic() + _WAIT_SECONDS
    while len(completions) < count:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("no completion arrived in time")
        wait_until_readable(client.completion_file_descriptor(), remaining)
        completions.extend(client.take_completions())
    return completions


class NativeFeatureFetchBindingsTest(TestCase):
    def _start_pair(
        self,
    ) -> tuple[neighbor_fetch.NeighborFetchServer, neighbor_fetch.FeatureFetchClient]:
        server = _make_server()
        self.addCleanup(server.stop)
        client = _make_client(server.port())
        # Cleanups run last in, first out, so the client shuts down before the server stops.
        self.addCleanup(client.shutdown)
        return server, client

    def _assert_rows_match_the_stores(
        self, completion: neighbor_fetch.FeatureFetchCompletion
    ) -> None:
        self.assertIsNone(completion.error_message)
        tensors = _global_tensors()
        ids = torch.tensor(_FETCH_IDS, dtype=torch.int64)
        self.assertEqual(len(completion.rows_by_item), 2)
        item_labels, item_raw, item_packed = completion.rows_by_item[0]
        self.assertIsNone(item_labels)
        self.assertIsNone(item_raw)
        assert item_packed is not None
        self.assertEqual(item_packed.dtype, torch.uint8)
        self.assertTrue(torch.equal(item_packed, tensors["item_packed"][ids]))
        user_labels, user_raw, user_packed = completion.rows_by_item[1]
        assert (
            user_labels is not None and user_raw is not None and user_packed is not None
        )
        self.assertEqual(user_labels.dtype, torch.int64)
        self.assertEqual(user_raw.dtype, torch.float32)
        self.assertEqual(user_packed.dtype, torch.uint8)
        self.assertTrue(torch.equal(user_labels, tensors["user_labels"][ids]))
        self.assertTrue(torch.equal(user_raw, tensors["user_raw"][ids]))
        self.assertTrue(torch.equal(user_packed, tensors["user_packed"][ids]))

    def test_two_partition_fetch_matches_the_stores(self) -> None:
        server, client = self._start_pair()
        client.submit(token=1, items=_items())
        completions = _wait_for_completions(client, 1)
        self.assertEqual(completions[0].token, 1)
        self._assert_rows_match_the_stores(completions[0])
        self.assertGreater(completions[0].stats["feat_remote_rows"], 0)
        self.assertGreater(server.take_counters()["feature_rows"], 0)

    def test_served_feature_types_reads_every_store_and_mapping(self) -> None:
        user_labels = Feature(
            torch.arange(6).unsqueeze(1),
            id2index=torch.arange(6),
            with_gpu=False,
            dtype=torch.int64,
        )
        user_raw = Feature(torch.ones(6, 3), id2index=torch.arange(6), with_gpu=False)
        user_packed = Feature(
            torch.ones(6, 2, dtype=torch.uint8),
            id2index=torch.arange(6),
            with_gpu=False,
            dtype=torch.uint8,
        )
        item_packed = Feature(
            torch.ones(4, 5, dtype=torch.uint8),
            id2index=OffsetId2Index(8),
            with_gpu=False,
            dtype=torch.uint8,
        )
        edge_raw = Feature(torch.ones(7, 2), id2index=torch.arange(7), with_gpu=False)
        edge_type = ("user", "to", "item")
        dataset = DistDataset(rank=0, world_size=2, edge_dir="out")
        dataset.node_labels = {"user": user_labels}
        dataset.node_features = {"user": user_raw}
        dataset.node_packed_features = {"user": user_packed, "item": item_packed}
        dataset.edge_features = {edge_type: edge_raw}

        served = native_feature_fetch.served_feature_types(dataset)

        keys = [feature_type.key for feature_type in served]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(keys), 3)
        self.assertEqual([key.split("/")[0] for key in keys], ["edge", "node", "node"])
        by_key = {feature_type.key: feature_type for feature_type in served}
        user_type = by_key[native_feature_fetch.feature_type_key("node", "user")]
        item_type = by_key[native_feature_fetch.feature_type_key("node", "item")]
        edge_served = by_key[native_feature_fetch.feature_type_key("edge", edge_type)]
        assert user_type.node_labels is not None and user_type.raw is not None
        assert user_type.packed is not None and item_type.packed is not None
        assert edge_served.raw is not None
        self.assertIsNone(item_type.raw)
        self.assertIsNone(item_type.node_labels)
        self.assertIsNone(edge_served.node_labels)
        self.assertEqual(
            user_type.node_labels.values.data_ptr(),
            user_labels.feature_tensor.data_ptr(),
        )
        self.assertEqual(
            user_type.raw.values.data_ptr(), user_raw.feature_tensor.data_ptr()
        )
        self.assertEqual(
            user_type.packed.values.data_ptr(), user_packed.feature_tensor.data_ptr()
        )
        self.assertEqual(
            edge_served.raw.values.data_ptr(), edge_raw.feature_tensor.data_ptr()
        )
        self.assertIsNone(user_type.raw.id_offset)
        self.assertIsNotNone(user_type.raw.id_to_row)
        self.assertEqual(item_type.packed.id_offset, 8)
        self.assertIsNone(item_type.packed.id_to_row)
        self.assertEqual(
            item_type.packed.values.data_ptr(), item_packed.feature_tensor.data_ptr()
        )

    def test_stubs_match_the_module(self) -> None:
        stub_path = (
            Path(__file__).resolve().parents[3]
            / "gigl-core"
            / "src"
            / "gigl_core"
            / "neighbor_fetch.pyi"
        )
        tree = ast.parse(stub_path.read_text())
        names: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                names.append(node.name)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.append(node.target.id)
        self.assertGreater(len(names), 0)
        for name in names:
            self.assertTrue(hasattr(neighbor_fetch, name), name)


if __name__ == "__main__":
    from absl.testing import absltest

    absltest.main()
