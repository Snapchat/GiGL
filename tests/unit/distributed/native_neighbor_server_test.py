"""The native neighbor server's settings, its address on ``DistDataset`` and its start and stop."""

import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing.reduction import ForkingPickler
from typing import Any, Final
from unittest import mock

import torch
import torch.multiprocessing as mp
from gigl_core import neighbor_fetch
from graphlearn_torch.data import Feature

from gigl.distributed.constants import (
    FEATURE_TRANSPORT_ENV,
    NATIVE_FEATURE_CONNECTIONS_PER_PEER_ENV,
    NATIVE_FETCH_MAX_FRAME_BYTES_ENV,
    NATIVE_FETCH_MERGE_WINDOW_US_ENV,
    NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS_ENV,
    NATIVE_SERVER_FEATURE_BUDGET_BYTES_ENV,
    NATIVE_SERVER_FEATURE_THREADS_ENV,
    NATIVE_SERVER_IO_THREADS_ENV,
    NATIVE_SERVER_LOOKUP_THREADS_ENV,
    NATIVE_SERVER_WRITE_STALL_TIMEOUT_SECONDS_ENV,
    PPR_NEIGHBOR_TRANSPORT_ENV,
    FeatureTransport,
    NeighborTransport,
    native_feature_connections_per_peer,
    native_fetch_max_frame_bytes,
    native_fetch_merge_window_microseconds,
    native_fetch_request_timeout_seconds,
    native_server_feature_budget_bytes,
    native_server_feature_threads,
    native_server_io_threads,
    native_server_lookup_threads,
    native_server_write_stall_timeout_seconds,
    resolve_feature_transport,
    resolve_ppr_neighbor_transport,
)
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.native_neighbor_server import (
    start_native_neighbor_server,
    stop_native_neighbor_server,
)
from gigl.distributed.utils.native_feature_fetch import (
    feature_type_key,
    served_feature_types,
)
from gigl.distributed.utils.native_neighbor_fetch import (
    edge_type_keys,
    served_edge_types,
)
from gigl.distributed.utils.native_neighbor_lookup import _edge_type_key
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.types.graph import GraphPartitionData, PartitionOutput
from tests.test_assets.distributed.utils import wait_until_readable
from tests.test_assets.test_case import TestCase

_NUM_NODES: Final[int] = 6
_NUM_PARTITIONS: Final[int] = 2
_WAIT_SECONDS: Final[float] = 10.0
_USER: Final[NodeType] = NodeType("user")
_FOLLOWS: Final[EdgeType] = EdgeType(_USER, Relation("follows"), _USER)
_LIKES: Final[EdgeType] = EdgeType(_USER, Relation("likes"), _USER)


def _ring_edges() -> torch.Tensor:
    """The directed ring ``i -> (i + 1) % 6``; the edge id of the edge out of ``i`` is ``i``."""
    sources = torch.arange(_NUM_NODES)
    return torch.stack([sources, (sources + 1) % _NUM_NODES])


def _ring_partition(rank: int, world_size: int) -> GraphPartitionData:
    """The ring edges whose source ``i`` has ``i % world_size == rank``."""
    edges = _ring_edges()
    owned = (edges[0] % world_size) == rank
    return GraphPartitionData(edge_index=edges[:, owned], edge_ids=edges[0][owned])


def _ring_dataset(rank: int = 0, world_size: int = 1) -> DistDataset:
    """A homogeneous ring partition: partition ``rank`` of ``world_size`` owns the nodes ``i % world_size == rank``."""
    partition_output = PartitionOutput(
        node_partition_book=torch.arange(_NUM_NODES, dtype=torch.int64) % world_size,
        edge_partition_book=None,
        partitioned_edge_index=_ring_partition(rank, world_size),
        partitioned_node_features=None,
        partitioned_edge_features=None,
        partitioned_positive_labels=None,
        partitioned_negative_labels=None,
        partitioned_node_labels=None,
    )
    dataset = DistDataset(rank=rank, world_size=world_size, edge_dir="out")
    dataset.build(partition_output=partition_output, retain_edge_ids=True)
    return dataset


def _heterogeneous_dataset(edge_types: list[EdgeType]) -> DistDataset:
    """A one-partition dataset whose edge types are inserted in the given order."""
    partition_output = PartitionOutput(
        node_partition_book={_USER: torch.zeros(_NUM_NODES, dtype=torch.int64)},
        edge_partition_book=None,
        partitioned_edge_index={
            edge_type: _ring_partition(0, 1) for edge_type in edge_types
        },
        partitioned_node_features=None,
        partitioned_edge_features=None,
        partitioned_positive_labels=None,
        partitioned_negative_labels=None,
        partitioned_node_labels=None,
    )
    dataset = DistDataset(rank=0, world_size=1, edge_dir="out")
    dataset.build(partition_output=partition_output, retain_edge_ids=True)
    return dataset


@contextmanager
def _running_server(
    dataset: DistDataset, advertised_host: str = "127.0.0.1"
) -> Iterator[tuple[str, int]]:
    """Starts the dataset's server and always stops it."""
    address = start_native_neighbor_server(
        dataset, serve_features=True, advertised_host=advertised_host
    )
    try:
        yield address
    finally:
        stop_native_neighbor_server(dataset)


def _fetch_degrees_from_partition_one(
    address: tuple[str, int], edge_type_key: str, node_ids: list[int]
) -> list[int]:
    """Fetches the out-degrees of ``node_ids`` from the server of partition 1 with a client of partition 0."""
    empty_indptr = torch.zeros(_NUM_NODES + 1, dtype=torch.int64)
    empty = torch.zeros(0, dtype=torch.int64)
    client = neighbor_fetch.NeighborFetchClient(
        partition_index=0,
        num_partitions=_NUM_PARTITIONS,
        edge_direction="out",
        edge_types=[
            neighbor_fetch.LocalEdgeType(
                key=edge_type_key,
                indptr=empty_indptr,
                indices=empty,
                edge_ids=empty,
                compressed_id_offset=0,
                source_node_type_index=0,
            )
        ],
        partition_book_by_node_type_index=[
            neighbor_fetch.PartitionBookView.from_tensor(
                torch.arange(_NUM_NODES, dtype=torch.int64) % _NUM_PARTITIONS
            )
        ],
        peers=[
            neighbor_fetch.PeerAddress(
                host=address[0], port=address[1], partition_index=1
            )
        ],
        with_edge=False,
        request_timeout_seconds=_WAIT_SECONDS,
        merge_window_microseconds=0,
        seed=None,
    )
    try:
        client.submit(
            token=1,
            ids_by_edge_type_index=[(0, torch.tensor(node_ids, dtype=torch.int64))],
            requested_neighbors_per_id=10,
        )
        deadline = time.monotonic() + _WAIT_SECONDS
        while time.monotonic() < deadline:
            wait_until_readable(client.completion_file_descriptor(), 1.0)
            completions = client.take_completions()
            if completions:
                completion = completions[0]
                assert completion.error_message is None, completion.error_message
                _, (_, counts, _) = completion.rows_by_edge_type_index[0]
                return counts.tolist()
        raise AssertionError("The fetch did not complete in time.")
    finally:
        client.shutdown()


def _spawned_fetch(
    process_index: int, dataset: DistDataset, results: Any, edge_type_key: str
) -> None:
    """Runs in a spawned child: reads the server address from the dataset it received."""
    address = dataset.native_neighbor_server_address
    assert address is not None
    results.put(_fetch_degrees_from_partition_one(address, edge_type_key, [1, 3]))


class NativeNeighborServerTest(TestCase):
    def test_resolve_ppr_neighbor_transport(self) -> None:
        for value, expected in [
            (None, NeighborTransport.RPC),
            ("", NeighborTransport.RPC),
            ("rpc", NeighborTransport.RPC),
            ("RPC", NeighborTransport.RPC),
            ("tcp", NeighborTransport.TCP),
            ("TCP", NeighborTransport.TCP),
            (" tcp\n", NeighborTransport.TCP),
        ]:
            with mock.patch.dict(os.environ):
                os.environ.pop(PPR_NEIGHBOR_TRANSPORT_ENV, None)
                if value is not None:
                    os.environ[PPR_NEIGHBOR_TRANSPORT_ENV] = value
                self.assertEqual(resolve_ppr_neighbor_transport(), expected)
        with mock.patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "native_tcp"}):
            with self.assertRaises(ValueError):
                resolve_ppr_neighbor_transport()

    def test_tuning_variables_default_and_fall_back(self) -> None:
        with mock.patch.dict(os.environ):
            for name in [
                NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS_ENV,
                NATIVE_FETCH_MERGE_WINDOW_US_ENV,
                NATIVE_SERVER_LOOKUP_THREADS_ENV,
                NATIVE_SERVER_IO_THREADS_ENV,
                NATIVE_FETCH_MAX_FRAME_BYTES_ENV,
            ]:
                os.environ.pop(name, None)
            self.assertEqual(native_fetch_request_timeout_seconds(), 600)
            self.assertIsNone(native_fetch_merge_window_microseconds())
            self.assertEqual(native_server_lookup_threads(), 16)
            self.assertEqual(native_server_io_threads(), 4)
            self.assertEqual(native_fetch_max_frame_bytes(), 2 << 30)
        for name, resolver in [
            (NATIVE_SERVER_IO_THREADS_ENV, native_server_io_threads),
            (NATIVE_FETCH_MAX_FRAME_BYTES_ENV, native_fetch_max_frame_bytes),
        ]:
            with mock.patch.dict(os.environ, {name: "7"}):
                self.assertEqual(resolver(), 7)
            for bad_value in ["x", "0", "-3"]:
                with mock.patch.dict(os.environ, {name: bad_value}):
                    self.assertEqual(
                        resolver(),
                        4 if resolver is native_server_io_threads else 2 << 30,
                    )
        with mock.patch.dict(os.environ, {NATIVE_FETCH_MERGE_WINDOW_US_ENV: "0"}):
            self.assertEqual(native_fetch_merge_window_microseconds(), 0)
        with mock.patch.dict(os.environ, {NATIVE_FETCH_MERGE_WINDOW_US_ENV: "-1"}):
            self.assertIsNone(native_fetch_merge_window_microseconds())
        with mock.patch.dict(
            os.environ, {NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS_ENV: "x"}
        ):
            self.assertEqual(native_fetch_request_timeout_seconds(), 600)

    def test_start_passes_the_tuning_settings_to_the_server(self) -> None:
        dataset = _ring_dataset()
        settings = {
            NATIVE_SERVER_IO_THREADS_ENV: "3",
            NATIVE_SERVER_LOOKUP_THREADS_ENV: "5",
            NATIVE_FETCH_MAX_FRAME_BYTES_ENV: str(3 << 30),
        }
        try:
            with (
                mock.patch.dict(os.environ, settings),
                mock.patch.object(
                    neighbor_fetch,
                    "NeighborFetchServer",
                    wraps=neighbor_fetch.NeighborFetchServer,
                ) as server_class,
            ):
                start_native_neighbor_server(
                    dataset, serve_features=True, advertised_host="127.0.0.1"
                )
            keyword_arguments = server_class.call_args.kwargs
            self.assertEqual(keyword_arguments["io_threads"], 3)
            self.assertEqual(keyword_arguments["lookup_threads"], 5)
            self.assertEqual(keyword_arguments["max_frame_bytes"], 3 << 30)
        finally:
            stop_native_neighbor_server(dataset)

    def test_resolve_feature_transport(self) -> None:
        for value, expected in [
            (None, FeatureTransport.RPC),
            ("", FeatureTransport.RPC),
            ("rpc", FeatureTransport.RPC),
            (" RPC ", FeatureTransport.RPC),
            ("tcp", FeatureTransport.TCP),
            ("TCP", FeatureTransport.TCP),
        ]:
            with mock.patch.dict(os.environ):
                os.environ.pop(FEATURE_TRANSPORT_ENV, None)
                if value is not None:
                    os.environ[FEATURE_TRANSPORT_ENV] = value
                self.assertEqual(resolve_feature_transport(), expected)
        with mock.patch.dict(os.environ, {FEATURE_TRANSPORT_ENV: "native"}):
            with self.assertRaises(ValueError):
                resolve_feature_transport()

    def test_feature_settings_default_and_reject_bad_values(self) -> None:
        settings = [
            (
                NATIVE_FEATURE_CONNECTIONS_PER_PEER_ENV,
                native_feature_connections_per_peer,
                1,
            ),
            (NATIVE_SERVER_FEATURE_THREADS_ENV, native_server_feature_threads, 8),
            (
                NATIVE_SERVER_FEATURE_BUDGET_BYTES_ENV,
                native_server_feature_budget_bytes,
                2 << 30,
            ),
            (
                NATIVE_SERVER_WRITE_STALL_TIMEOUT_SECONDS_ENV,
                native_server_write_stall_timeout_seconds,
                60,
            ),
        ]
        for name, resolver, default in settings:
            with mock.patch.dict(os.environ):
                os.environ.pop(name, None)
                self.assertEqual(resolver(), default)
            with mock.patch.dict(os.environ, {name: "2"}):
                self.assertEqual(resolver(), 2)
            with mock.patch.dict(os.environ, {name: " 2 "}):
                self.assertEqual(resolver(), 2)
            for bad_value in ["0", "x", "-1"]:
                with mock.patch.dict(os.environ, {name: bad_value}):
                    with self.assertRaises(ValueError):
                        resolver()
        with mock.patch.dict(
            os.environ, {NATIVE_FEATURE_CONNECTIONS_PER_PEER_ENV: "9"}
        ):
            with self.assertRaises(ValueError):
                native_feature_connections_per_peer()
        with mock.patch.dict(
            os.environ, {NATIVE_FEATURE_CONNECTIONS_PER_PEER_ENV: "8"}
        ):
            self.assertEqual(native_feature_connections_per_peer(), 8)

    def test_start_passes_the_feature_settings_to_the_server(self) -> None:
        dataset = _ring_dataset()
        settings = {
            NATIVE_SERVER_FEATURE_THREADS_ENV: "3",
            NATIVE_SERVER_FEATURE_BUDGET_BYTES_ENV: "12345",
            NATIVE_SERVER_WRITE_STALL_TIMEOUT_SECONDS_ENV: "7",
        }
        try:
            with (
                mock.patch.dict(os.environ, settings),
                mock.patch.object(
                    neighbor_fetch,
                    "NeighborFetchServer",
                    wraps=neighbor_fetch.NeighborFetchServer,
                ) as server_class,
            ):
                start_native_neighbor_server(
                    dataset, serve_features=True, advertised_host="127.0.0.1"
                )
            keyword_arguments = server_class.call_args.kwargs
            self.assertEqual(keyword_arguments["feature_threads"], 3)
            self.assertEqual(
                keyword_arguments["max_in_flight_feature_response_bytes"], 12345
            )
            self.assertEqual(keyword_arguments["write_stall_timeout_seconds"], 7)
            self.assertEqual(keyword_arguments["feature_types"], [])
        finally:
            stop_native_neighbor_server(dataset)

    def test_a_neighbor_only_start_passes_no_feature_types(self) -> None:
        dataset = _ring_dataset()
        dataset.node_features = Feature(
            torch.zeros(_NUM_NODES, 3),
            id2index=torch.arange(_NUM_NODES),
            with_gpu=False,
        )
        try:
            with mock.patch.object(
                neighbor_fetch,
                "NeighborFetchServer",
                wraps=neighbor_fetch.NeighborFetchServer,
            ) as server_class:
                start_native_neighbor_server(
                    dataset, serve_features=False, advertised_host="127.0.0.1"
                )
            self.assertEqual(server_class.call_args.kwargs["feature_types"], [])
        finally:
            stop_native_neighbor_server(dataset)

    def test_a_feature_start_passes_the_served_feature_types(self) -> None:
        dataset = _ring_dataset()
        dataset.node_features = Feature(
            torch.zeros(_NUM_NODES, 3),
            id2index=torch.arange(_NUM_NODES),
            with_gpu=False,
        )
        try:
            with mock.patch.object(
                neighbor_fetch,
                "NeighborFetchServer",
                wraps=neighbor_fetch.NeighborFetchServer,
            ) as server_class:
                start_native_neighbor_server(
                    dataset, serve_features=True, advertised_host="127.0.0.1"
                )
            served = server_class.call_args.kwargs["feature_types"]
            self.assertEqual(
                [feature.key for feature in served], [feature_type_key("node", None)]
            )
        finally:
            stop_native_neighbor_server(dataset)

    def test_an_invalid_feature_setting_fails_the_start(self) -> None:
        dataset = _ring_dataset()
        with mock.patch.dict(os.environ, {NATIVE_SERVER_FEATURE_THREADS_ENV: "0"}):
            with self.assertRaises(ValueError):
                start_native_neighbor_server(
                    dataset, serve_features=True, advertised_host="127.0.0.1"
                )
        self.assertIsNone(dataset.native_neighbor_server_address)

    def test_start_serves_the_dataset_features(self) -> None:
        dataset = _ring_dataset(rank=0, world_size=_NUM_PARTITIONS)
        raw = torch.arange(_NUM_NODES * 3, dtype=torch.float32).reshape(_NUM_NODES, 3)
        packed = torch.arange(_NUM_NODES * 2, dtype=torch.uint8).reshape(_NUM_NODES, 2)
        dataset.node_features = Feature(
            raw, id2index=torch.arange(_NUM_NODES), with_gpu=False
        )
        dataset.node_packed_features = Feature(
            packed, id2index=torch.arange(_NUM_NODES), with_gpu=False, dtype=torch.uint8
        )
        served = served_feature_types(dataset)
        self.assertEqual(
            [feature.key for feature in served], [feature_type_key("node", None)]
        )
        book = neighbor_fetch.PartitionBookView.from_tensor(
            torch.zeros(_NUM_NODES, dtype=torch.int64)
        )
        with _running_server(dataset) as address:
            client = neighbor_fetch.FeatureFetchClient(
                partition_index=1,
                num_partitions=_NUM_PARTITIONS,
                feature_types=[
                    neighbor_fetch.LocalFeatureType(
                        served=served[0], partition_book=book
                    )
                ],
                peers=[
                    neighbor_fetch.PeerAddress(
                        host=address[0], port=address[1], partition_index=0
                    )
                ],
                request_timeout_seconds=_WAIT_SECONDS,
            )
            try:
                mask = (
                    neighbor_fetch.FEATURE_STORE_RAW
                    | neighbor_fetch.FEATURE_STORE_PACKED
                )
                client.submit(
                    token=1,
                    items=[(0, mask, torch.tensor([0, 2], dtype=torch.int64))],
                )
                deadline = time.monotonic() + _WAIT_SECONDS
                completions: list[Any] = []
                while not completions and time.monotonic() < deadline:
                    wait_until_readable(client.completion_file_descriptor(), 1.0)
                    completions = client.take_completions()
                self.assertEqual(len(completions), 1)
                completion = completions[0]
                self.assertIsNone(completion.error_message)
                _, fetched_raw, fetched_packed = completion.rows_by_item[0]
                assert fetched_raw is not None and fetched_packed is not None
                self.assertTrue(torch.equal(fetched_raw, raw[[0, 2]]))
                self.assertTrue(torch.equal(fetched_packed, packed[[0, 2]]))
                self.assertEqual(completion.stats["feat_remote_rows"], 2)
            finally:
                client.shutdown()

    def test_ipc_round_trip_carries_the_server_address(self) -> None:
        dataset = _ring_dataset()
        self.assertIsNone(
            ForkingPickler.loads(
                ForkingPickler.dumps(dataset)
            ).native_neighbor_server_address
        )
        dataset.native_neighbor_server_address = ("127.0.0.1", 1234)
        rebuilt = ForkingPickler.loads(ForkingPickler.dumps(dataset))
        self.assertEqual(rebuilt.native_neighbor_server_address, ("127.0.0.1", 1234))

    def test_start_sets_the_address_and_stop_clears_it(self) -> None:
        dataset = _ring_dataset()
        try:
            address = start_native_neighbor_server(
                dataset, serve_features=True, advertised_host="127.0.0.1"
            )
            self.assertEqual(address[0], "127.0.0.1")
            self.assertGreater(address[1], 0)
            self.assertEqual(dataset.native_neighbor_server_address, address)
            with self.assertRaises(RuntimeError):
                start_native_neighbor_server(
                    dataset, serve_features=True, advertised_host="127.0.0.1"
                )
            stop_native_neighbor_server(dataset)
            self.assertIsNone(dataset.native_neighbor_server_address)
            stop_native_neighbor_server(dataset)
        finally:
            stop_native_neighbor_server(dataset)

    def test_importing_the_server_module_first_does_not_load_the_native_extension(
        self,
    ) -> None:
        code = (
            "import sys\n"
            "import gigl.distributed.native_neighbor_server\n"
            "assert 'gigl_core.neighbor_fetch' not in sys.modules\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_loopback_hostname_resolution_warns_and_still_starts(self) -> None:
        dataset = _ring_dataset()
        try:
            with (
                mock.patch(
                    "gigl.distributed.native_neighbor_server.socket.gethostbyname",
                    return_value="127.0.1.1",
                ),
                mock.patch(
                    "gigl.distributed.native_neighbor_server.logger"
                ) as mock_logger,
            ):
                address = start_native_neighbor_server(dataset, serve_features=True)
            self.assertEqual(address[0], "127.0.1.1")
            mock_logger.warning.assert_called_once()
            message = mock_logger.warning.call_args.args[0]
            self.assertIn("127.0.1.1", message)
            self.assertIn(socket.gethostname(), message)
        finally:
            stop_native_neighbor_server(dataset)

    def test_explicit_advertised_host_does_not_warn(self) -> None:
        dataset = _ring_dataset()
        try:
            with mock.patch(
                "gigl.distributed.native_neighbor_server.logger"
            ) as mock_logger:
                start_native_neighbor_server(
                    dataset, serve_features=True, advertised_host="127.0.0.1"
                )
            mock_logger.warning.assert_not_called()
        finally:
            stop_native_neighbor_server(dataset)

    def test_two_servers_on_one_host_get_different_ports(self) -> None:
        first_dataset = _ring_dataset()
        second_dataset = _ring_dataset()
        with _running_server(first_dataset) as first_address:
            with _running_server(second_dataset) as second_address:
                self.assertNotEqual(first_address[1], second_address[1])

    def test_edge_type_keys_and_served_edge_types_are_sorted_by_key(self) -> None:
        dataset = _heterogeneous_dataset([_LIKES, _FOLLOWS])
        graph = dataset.graph
        assert graph is not None
        expected = sorted(_edge_type_key(edge_type) for edge_type in [_LIKES, _FOLLOWS])
        self.assertEqual(edge_type_keys(graph), expected)
        self.assertEqual([served.key for served in served_edge_types(graph)], expected)

    def test_spawned_children_reach_the_parent_server_through_the_dataset(
        self,
    ) -> None:
        dataset = _ring_dataset(rank=1, world_size=_NUM_PARTITIONS)
        graph = dataset.graph
        assert graph is not None
        edge_type_key = edge_type_keys(graph)[0]
        results = mp.get_context("spawn").Queue()
        with _running_server(dataset):
            mp.spawn(
                _spawned_fetch,
                args=(dataset, results, edge_type_key),
                nprocs=2,
                join=True,
            )
            collected = [results.get(timeout=_WAIT_SECONDS) for _ in range(2)]
            stop_started = time.monotonic()
            stop_native_neighbor_server(dataset)
            self.assertLess(time.monotonic() - stop_started, 2.0)
        self.assertEqual(collected, [[1, 1], [1, 1]])

    def test_forked_child_exit_does_not_stop_the_parent_server(self) -> None:
        dataset = _ring_dataset(rank=1, world_size=_NUM_PARTITIONS)
        graph = dataset.graph
        assert graph is not None
        edge_type_key = edge_type_keys(graph)[0]
        registered_hooks: list[tuple[Any, tuple[Any, ...]]] = []

        def capture(function: Any, *args: Any) -> Any:
            registered_hooks.append((function, args))
            return function

        with mock.patch("atexit.register", side_effect=capture):
            with _running_server(dataset) as address:
                self.assertEqual(len(registered_hooks), 1)
                hook, hook_arguments = registered_hooks[0]
                child_process_id = os.fork()
                if child_process_id == 0:
                    exit_code = 0
                    try:
                        hook(*hook_arguments)
                    except BaseException:
                        exit_code = 1
                    os._exit(exit_code)
                _, wait_status = os.waitpid(child_process_id, 0)
                self.assertEqual(os.waitstatus_to_exitcode(wait_status), 0)
                self.assertEqual(
                    _fetch_degrees_from_partition_one(address, edge_type_key, [1, 3]),
                    [1, 1],
                )
