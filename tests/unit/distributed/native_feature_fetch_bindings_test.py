"""The feature part of ``gigl_core.neighbor_fetch``, ``native_feature_fetch`` and ``AsyncFeatureFetchClient``.

A server for partition 1 and a client for partition 0 run in the same process and talk over a loopback socket.
Ids are owned by ``id % 2``.
"""

import ast
import asyncio
import os
import socket
import threading
import time
from pathlib import Path
from typing import Final, Optional

import torch
import torch.multiprocessing as mp
from gigl_core import neighbor_fetch
from graphlearn_torch.data import Feature
from graphlearn_torch.partition.partition_book import OffsetId2Index

from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.utils import native_feature_fetch
from gigl.distributed.utils.fused_feature import FusedFeatureStore
from gigl.distributed.utils.native_feature_fetch import AsyncFeatureFetchClient
from tests.test_assets.distributed.utils import wait_until_readable
from tests.test_assets.test_case import TestCase

_NUM_NODES: Final[int] = 12
_NUM_PARTITIONS: Final[int] = 2
_WAIT_SECONDS: Final[float] = 10.0
_NUMBER_OF_UNGATED_SUBMITS: Final[int] = 50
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


def _make_server(
    feature_types: Optional[list[neighbor_fetch.ServedFeatureType]] = None,
) -> neighbor_fetch.NeighborFetchServer:
    return neighbor_fetch.NeighborFetchServer(
        partition_index=1,
        num_partitions=_NUM_PARTITIONS,
        edge_direction="out",
        edge_types=[],
        bind_host="127.0.0.1",
        port=0,
        io_threads=2,
        lookup_threads=2,
        feature_types=_served_types(1) if feature_types is None else feature_types,
        feature_threads=2,
    )


def _make_client(
    peer_port: int,
    reverse_types: bool = False,
    gate: Optional[neighbor_fetch._SubmitGate] = None,
) -> neighbor_fetch.FeatureFetchClient:
    book = neighbor_fetch.PartitionBookView.from_tensor(
        torch.arange(_NUM_NODES, dtype=torch.int64) % _NUM_PARTITIONS
    )
    local_types = [
        neighbor_fetch.LocalFeatureType(served=served, partition_book=book)
        for served in _served_types(0)
    ]
    if reverse_types:
        local_types.reverse()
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
        _test_submit_gate=gate,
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


def _gil_child_main() -> None:
    """Runs in a spawned child. Raises (so the exit code is non-zero) unless the GIL is released as required.

    The main thread calls ``submit`` while a gate holds it inside C++; a second Python thread must be able to run and
    open the gate. Then 50 submits run while another Python thread takes completions in a loop.
    """
    server = _make_server()
    gate = neighbor_fetch._SubmitGate()
    client = _make_client(server.port(), gate=gate)
    try:
        ran: list[str] = []

        def open_the_gate() -> None:
            while not gate.is_waiting():
                time.sleep(0.001)
            ran.append("ran")
            gate.open()

        opener = threading.Thread(target=open_the_gate)
        opener.start()
        client.submit(token=1000, items=_items())
        opener.join()
        if ran != ["ran"]:
            raise AssertionError(f"the opener thread did not run exactly once: {ran}")
        first = _wait_for_completions(client, 1)
        if first[0].token != 1000 or first[0].error_message is not None:
            raise AssertionError("the gated fetch did not complete successfully")

        seen_tokens: list[int] = []
        taker_failure: list[str] = []

        def take_in_a_loop() -> None:
            try:
                while len(seen_tokens) < _NUMBER_OF_UNGATED_SUBMITS:
                    wait_until_readable(client.completion_file_descriptor(), 1.0)
                    for completion in client.take_completions():
                        if completion.error_message is not None:
                            taker_failure.append(completion.error_message)
                        seen_tokens.append(completion.token)
            except Exception as e:
                taker_failure.append(repr(e))

        taker = threading.Thread(target=take_in_a_loop)
        taker.start()
        for token in range(_NUMBER_OF_UNGATED_SUBMITS):
            client.submit(token=token, items=_items())
        taker.join()
        if taker_failure:
            raise AssertionError(f"the taker thread failed: {taker_failure}")
        if sorted(seen_tokens) != list(range(_NUMBER_OF_UNGATED_SUBMITS)):
            raise AssertionError("not every token was seen")
    finally:
        client.shutdown()
        server.stop()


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

    def test_fetch_works_through_asyncio_add_reader(self) -> None:
        _, client = self._start_pair()

        async def run() -> neighbor_fetch.FeatureFetchCompletion:
            async_client = AsyncFeatureFetchClient(client)
            try:
                return await asyncio.wait_for(
                    async_client.start_fetch(_items()), timeout=_WAIT_SECONDS
                )
            finally:
                async_client.close()

        completion = asyncio.run(run())
        self._assert_rows_match_the_stores(completion)
        self.assertGreater(completion.stats["feat_remote_rows"], 0)

    def test_errors_become_runtime_error(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            closed_port = probe.getsockname()[1]
        client = _make_client(closed_port)
        self.addCleanup(client.shutdown)

        async def run() -> None:
            async_client = AsyncFeatureFetchClient(client)
            try:
                with self.assertRaises(RuntimeError):
                    await asyncio.wait_for(
                        async_client.start_fetch(_items()), timeout=_WAIT_SECONDS
                    )
            finally:
                async_client.close()

        asyncio.run(run())

    def test_server_accepts_a_write_stall_timeout_and_rejects_zero(self) -> None:
        server = neighbor_fetch.NeighborFetchServer(
            partition_index=1,
            num_partitions=_NUM_PARTITIONS,
            edge_direction="out",
            edge_types=[],
            bind_host="127.0.0.1",
            feature_types=_served_types(1),
            write_stall_timeout_seconds=5,
        )
        self.addCleanup(server.stop)
        self.assertGreater(server.port(), 0)
        with self.assertRaises(ValueError):
            neighbor_fetch.NeighborFetchServer(
                partition_index=1,
                num_partitions=_NUM_PARTITIONS,
                edge_direction="out",
                edge_types=[],
                bind_host="127.0.0.1",
                feature_types=_served_types(1),
                write_stall_timeout_seconds=0,
            )

    def test_bad_inputs_raise_value_error(self) -> None:
        _, client = self._start_pair()
        ids = torch.tensor(_FETCH_IDS, dtype=torch.int64)
        with self.assertRaises(ValueError):
            client.submit(token=1, items=[(1, _ALL_STORES, ids.to(torch.int32))])
        with self.assertRaises(ValueError):
            client.submit(token=2, items=[(9, _ALL_STORES, ids)])
        with self.assertRaises(ValueError):
            client.submit(token=3, items=[(1, 0, ids)])
        with self.assertRaises(ValueError):
            _make_client(1, reverse_types=True)

    def test_range_bounds_with_empty_partitions_route_like_searchsorted(self) -> None:
        upper_bounds = [0, 5, 5, 9, 9]
        view = neighbor_fetch.PartitionBookView.from_range_bounds(upper_bounds)
        node_ids = torch.arange(9, dtype=torch.int64)
        expected = torch.searchsorted(
            torch.tensor(upper_bounds, dtype=torch.int64), node_ids, right=True
        )
        self.assertEqual(
            [view.partition_of(int(node_id)) for node_id in node_ids],
            expected.tolist(),
        )
        with self.assertRaises(ValueError):
            neighbor_fetch.PartitionBookView.from_range_bounds([5, 4])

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

    def test_store_mask_follows_the_fused_store(self) -> None:
        labels = Feature(
            torch.arange(4).unsqueeze(1),
            id2index=torch.arange(4),
            with_gpu=False,
            dtype=torch.int64,
        )
        raw = Feature(torch.ones(4, 3), id2index=torch.arange(4), with_gpu=False)
        packed = Feature(
            torch.ones(4, 2, dtype=torch.uint8),
            id2index=torch.arange(4),
            with_gpu=False,
            dtype=torch.uint8,
        )
        with_labels = FusedFeatureStore(raw, packed, labels)
        without_labels = FusedFeatureStore(raw, packed)
        expected_with_labels = (
            neighbor_fetch.FEATURE_STORE_NODE_LABELS
            | neighbor_fetch.FEATURE_STORE_RAW
            | neighbor_fetch.FEATURE_STORE_PACKED
        )
        expected_without_labels = (
            neighbor_fetch.FEATURE_STORE_RAW | neighbor_fetch.FEATURE_STORE_PACKED
        )
        self.assertEqual(
            native_feature_fetch.store_mask(with_labels, True), expected_with_labels
        )
        self.assertEqual(
            native_feature_fetch.store_mask(with_labels, False),
            expected_without_labels,
        )
        self.assertEqual(
            native_feature_fetch.store_mask(without_labels, True),
            expected_without_labels,
        )
        self.assertEqual(
            native_feature_fetch.store_mask(without_labels, False),
            expected_without_labels,
        )

    def test_client_calls_release_the_gil_under_concurrent_python_threads(
        self,
    ) -> None:
        child = mp.get_context("spawn").Process(target=_gil_child_main)
        child.start()
        child.join(timeout=30)
        if child.is_alive():
            child.kill()
            child.join()
            self.fail("the child is stuck: a binding held the GIL")
        self.assertEqual(child.exitcode, 0)

    def test_client_raises_in_a_forked_child_and_keeps_working_in_the_parent(
        self,
    ) -> None:
        _, client = self._start_pair()
        process_id = os.fork()
        if process_id == 0:
            exit_code = 1
            try:
                submit_raised = False
                try:
                    client.submit(token=1, items=_items())
                except RuntimeError:
                    submit_raised = True
                exit_code = 0 if submit_raised else 1
                del client
            finally:
                os._exit(exit_code)
        exit_status: Optional[int] = None
        deadline = time.monotonic() + _WAIT_SECONDS
        while time.monotonic() < deadline:
            finished_id, status = os.waitpid(process_id, os.WNOHANG)
            if finished_id == process_id:
                exit_status = status
                break
            time.sleep(0.01)
        if exit_status is None:
            os.kill(process_id, 9)
            os.waitpid(process_id, 0)
            self.fail("the forked child did not exit in time")
        self.assertEqual(exit_status, 0)
        client.submit(token=2, items=_items())
        completions = _wait_for_completions(client, 1)
        self._assert_rows_match_the_stores(completions[0])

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
