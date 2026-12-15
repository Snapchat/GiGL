"""The ``gigl_core.neighbor_fetch`` bindings and ``AsyncNeighborFetchClient``, in a single process with no RPC.

A server for partition 1 and a client for partition 0 run in the same process and talk over a loopback socket.
"""

import ast
import asyncio
import os
import resource
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Final, Optional, cast
from unittest import mock

import torch
import torch.multiprocessing as mp
from gigl_core import neighbor_fetch
from gigl_core import neighbor_lookup as native_lookup

from gigl.distributed.utils import native_neighbor_fetch
from gigl.distributed.utils.native_neighbor_fetch import AsyncNeighborFetchClient
from tests.test_assets.distributed.utils import wait_until_readable
from tests.test_assets.test_case import TestCase

_NUM_NODES: Final[int] = 12
_NUM_PARTITIONS: Final[int] = 2
_LARGE_FANOUT: Final[int] = 100
_WAIT_SECONDS: Final[float] = 10.0
_EDGE_TYPE_KEYS: Final[list[str]] = ["a", "b"]
_FETCH_IDS: Final[list[int]] = [5, 0, 7, 2]
_NUMBER_OF_UNGATED_SUBMITS: Final[int] = 50


def _edge_targets(key: str, source: int) -> list[int]:
    """The destinations of the line graph's edges out of ``source`` for the edge type ``key``."""
    if key == "a":
        return [(source + 1) % _NUM_NODES, (source + 3) % _NUM_NODES]
    return [(source + 2) % _NUM_NODES]


def _line_graph_partition(
    partition_index: int, num_partitions: int
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Builds one partition of the 12-node test graph as int64 CSR over global ids.

    Edge type ``"a"`` has the edges ``i -> (i+1)%12, (i+3)%12`` and edge type ``"b"`` has ``i -> (i+2)%12``.
    The partition holds the rows of the nodes with ``i % num_partitions == partition_index``; the other rows are empty.
    Edge ids are the positions in the whole graph's edge list of that edge type.

    Args:
        partition_index (int): The partition to build.
        num_partitions (int): The number of partitions.

    Returns:
        dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]: ``indptr``, ``indices`` and ``edge_ids`` per key.
    """
    result: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for key in _EDGE_TYPE_KEYS:
        indptr: list[int] = [0]
        indices: list[int] = []
        edge_ids: list[int] = []
        global_edge_id = 0
        for source in range(_NUM_NODES):
            targets = _edge_targets(key, source)
            if source % num_partitions == partition_index:
                indices.extend(targets)
                edge_ids.extend(range(global_edge_id, global_edge_id + len(targets)))
            global_edge_id += len(targets)
            indptr.append(len(indices))
        result[key] = (
            torch.tensor(indptr, dtype=torch.int64),
            torch.tensor(indices, dtype=torch.int64),
            torch.tensor(edge_ids, dtype=torch.int64),
        )
    return result


def _make_server(
    partition_index: int, max_frame_bytes: Optional[int] = None
) -> "neighbor_fetch.NeighborFetchServer":
    partition = _line_graph_partition(partition_index, _NUM_PARTITIONS)
    edge_types = [
        neighbor_fetch.ServedEdgeType(
            key=key,
            indptr=partition[key][0],
            indices=partition[key][1],
            edge_ids=partition[key][2],
            compressed_id_offset=0,
        )
        for key in _EDGE_TYPE_KEYS
    ]
    frame_limit_arguments: dict[str, Any] = {}
    if max_frame_bytes is not None:
        frame_limit_arguments["max_frame_bytes"] = max_frame_bytes
    return neighbor_fetch.NeighborFetchServer(
        partition_index=partition_index,
        num_partitions=_NUM_PARTITIONS,
        edge_direction="out",
        edge_types=edge_types,
        bind_host="127.0.0.1",
        port=0,
        io_threads=2,
        lookup_threads=2,
        seed=0,
        **frame_limit_arguments,
    )


def _make_client(
    peer_port: int,
    edge_type_keys: Optional[list[str]] = None,
    gate: Optional["neighbor_fetch._SubmitGate"] = None,
    max_frame_bytes: Optional[int] = None,
) -> "neighbor_fetch.NeighborFetchClient":
    partition = _line_graph_partition(0, _NUM_PARTITIONS)
    keys = edge_type_keys if edge_type_keys is not None else _EDGE_TYPE_KEYS
    edge_types = [
        neighbor_fetch.LocalEdgeType(
            key=key,
            indptr=partition[key][0],
            indices=partition[key][1],
            edge_ids=partition[key][2],
            compressed_id_offset=0,
            source_node_type_index=0,
        )
        for key in keys
    ]
    frame_limit_arguments: dict[str, int] = {}
    if max_frame_bytes is not None:
        frame_limit_arguments["max_frame_bytes"] = max_frame_bytes
    return neighbor_fetch.NeighborFetchClient(
        partition_index=0,
        num_partitions=_NUM_PARTITIONS,
        edge_direction="out",
        edge_types=edge_types,
        partition_book_by_node_type_index=[
            neighbor_fetch.PartitionBookView.from_tensor(
                torch.arange(_NUM_NODES, dtype=torch.int64) % _NUM_PARTITIONS
            )
        ],
        peers=[
            neighbor_fetch.PeerAddress(
                host="127.0.0.1", port=peer_port, partition_index=1
            )
        ],
        with_edge=True,
        request_timeout_seconds=_WAIT_SECONDS,
        merge_window_microseconds=0,
        seed=None,
        _test_submit_gate=gate,
        **frame_limit_arguments,
    )


def _wait_for_completions(
    client: "neighbor_fetch.NeighborFetchClient", count: int
) -> list["neighbor_fetch.FetchCompletion"]:
    """Blocks on the completion file descriptor until ``count`` completions were taken, or raises ``TimeoutError``."""
    completions: list["neighbor_fetch.FetchCompletion"] = []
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
    server = _make_server(1)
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
        client.submit(
            token=1000,
            ids_by_edge_type_index=[(0, torch.tensor(_FETCH_IDS, dtype=torch.int64))],
            requested_neighbors_per_id=_LARGE_FANOUT,
        )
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
            client.submit(
                token=token,
                ids_by_edge_type_index=[
                    (0, torch.tensor(_FETCH_IDS, dtype=torch.int64))
                ],
                requested_neighbors_per_id=_LARGE_FANOUT,
            )
        taker.join()
        if taker_failure:
            raise AssertionError(f"the taker thread failed: {taker_failure}")
        if sorted(seen_tokens) != list(range(_NUMBER_OF_UNGATED_SUBMITS)):
            raise AssertionError("not every token was seen")
    finally:
        client.shutdown()
        server.stop()


class NativeNeighborFetchBindingsTest(TestCase):
    def setUp(self) -> None:
        super().setUp()
        self._sampler_id = 987_654

    def _start_pair(
        self,
    ) -> tuple[
        "neighbor_fetch.NeighborFetchServer", "neighbor_fetch.NeighborFetchClient"
    ]:
        server = _make_server(1)
        self.addCleanup(server.stop)
        client = _make_client(server.port())
        # Cleanups run last in, first out, so the client shuts down before the server stops.
        self.addCleanup(client.shutdown)
        return server, client

    def _reference_rows(
        self, ids: list[int]
    ) -> list[tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        """The lookup over the whole graph, for each edge type, through the existing single-process kernel."""
        whole_graph = _line_graph_partition(0, 1)
        self.addCleanup(native_lookup.unregister_csr, self._sampler_id)
        for key in _EDGE_TYPE_KEYS:
            native_lookup.register_csr(
                sampler_id=self._sampler_id,
                edge_type=key,
                indptr=whole_graph[key][0],
                indices=whole_graph[key][1],
                edge_ids=whole_graph[key][2],
                edge_weights=None,
                compressed_id_offset=0,
                with_edge=True,
            )
        id_tensor = torch.tensor(ids, dtype=torch.int64)
        lookup_neighbors = cast(
            Callable[
                [int, str, torch.Tensor, int],
                tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
            ],
            torch.ops.gigl_core.lookup_neighbors,
        )
        return [
            lookup_neighbors(self._sampler_id, key, id_tensor, _LARGE_FANOUT)
            for key in _EDGE_TYPE_KEYS
        ]

    def _assert_rows_match_reference(
        self, completion: "neighbor_fetch.FetchCompletion"
    ) -> None:
        self.assertIsNone(completion.error_message)
        reference = self._reference_rows(_FETCH_IDS)
        self.assertEqual(
            [index for index, _ in completion.rows_by_edge_type_index], [0, 1]
        )
        for edge_type_index, (
            neighbors,
            counts,
            edge_ids,
        ) in completion.rows_by_edge_type_index:
            expected_neighbors, expected_counts, expected_edge_ids = reference[
                edge_type_index
            ]
            self.assertTrue(torch.equal(neighbors, expected_neighbors))
            self.assertTrue(torch.equal(counts, expected_counts))
            assert edge_ids is not None and expected_edge_ids is not None
            self.assertTrue(torch.equal(edge_ids, expected_edge_ids))

    def _ids_for_both_edge_types(self) -> list[tuple[int, torch.Tensor]]:
        return [
            (index, torch.tensor(_FETCH_IDS, dtype=torch.int64)) for index in range(2)
        ]

    def test_two_partition_fetch_matches_a_single_partition_lookup(self) -> None:
        _, client = self._start_pair()
        client.submit(
            token=7,
            ids_by_edge_type_index=self._ids_for_both_edge_types(),
            requested_neighbors_per_id=_LARGE_FANOUT,
        )
        completions = _wait_for_completions(client, 1)
        self.assertEqual(completions[0].token, 7)
        self._assert_rows_match_reference(completions[0])

    def test_fetch_waits_on_a_completion_descriptor_numbered_above_1024(self) -> None:
        soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
        wanted_limit = (
            4096 if hard_limit == resource.RLIM_INFINITY else min(4096, hard_limit)
        )
        if soft_limit < wanted_limit:
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted_limit, hard_limit))
            self.addCleanup(
                resource.setrlimit, resource.RLIMIT_NOFILE, (soft_limit, hard_limit)
            )
        read_end, write_end = os.pipe()
        self.addCleanup(os.close, read_end)
        self.addCleanup(os.close, write_end)
        filler_descriptors: list[int] = []

        def close_fillers() -> None:
            for descriptor in filler_descriptors:
                os.close(descriptor)

        self.addCleanup(close_fillers)
        for _ in range(1100):
            filler_descriptors.append(os.dup(read_end))
        _, client = self._start_pair()
        self.assertGreaterEqual(client.completion_file_descriptor(), 1024)
        client.submit(
            token=7,
            ids_by_edge_type_index=self._ids_for_both_edge_types(),
            requested_neighbors_per_id=_LARGE_FANOUT,
        )
        completions = _wait_for_completions(client, 1)
        self._assert_rows_match_reference(completions[0])

    def test_fetch_works_through_asyncio_add_reader(self) -> None:
        _, client = self._start_pair()

        async def run() -> "neighbor_fetch.FetchCompletion":
            async_client = AsyncNeighborFetchClient(client)
            try:
                return await asyncio.wait_for(
                    async_client.fetch(self._ids_for_both_edge_types(), _LARGE_FANOUT),
                    timeout=_WAIT_SECONDS,
                )
            finally:
                async_client.close()

        self._assert_rows_match_reference(asyncio.run(run()))

    def test_errors_become_runtime_error(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            closed_port = probe.getsockname()[1]
        client = _make_client(closed_port)
        self.addCleanup(client.shutdown)

        async def run() -> None:
            async_client = AsyncNeighborFetchClient(client)
            try:
                with self.assertRaises(RuntimeError):
                    await asyncio.wait_for(
                        async_client.fetch(
                            self._ids_for_both_edge_types(), _LARGE_FANOUT
                        ),
                        timeout=_WAIT_SECONDS,
                    )
            finally:
                async_client.close()

        asyncio.run(run())

    def test_a_reply_over_the_client_frame_limit_fails_the_fetch_and_names_the_setting(
        self,
    ) -> None:
        server = _make_server(1)
        self.addCleanup(server.stop)
        # Large enough for the handshake and a one-id reply, too small for the four-id reply.
        client = _make_client(server.port(), max_frame_bytes=200)
        self.addCleanup(client.shutdown)
        client.submit(
            token=1,
            ids_by_edge_type_index=self._ids_for_both_edge_types(),
            requested_neighbors_per_id=_LARGE_FANOUT,
        )
        completion = _wait_for_completions(client, 1)[0]
        assert completion.error_message is not None
        # The message is how an operator learns which setting to raise.
        self.assertIn("GIGL_NATIVE_FETCH_MAX_FRAME_BYTES", completion.error_message)

    def test_frame_limits_above_two_gib_are_accepted_and_zero_is_rejected(self) -> None:
        server = _make_server(1, max_frame_bytes=3 << 30)
        self.addCleanup(server.stop)
        client = _make_client(server.port(), max_frame_bytes=3 << 30)
        self.addCleanup(client.shutdown)
        client.submit(
            token=1,
            ids_by_edge_type_index=self._ids_for_both_edge_types(),
            requested_neighbors_per_id=_LARGE_FANOUT,
        )
        self.assertIsNone(_wait_for_completions(client, 1)[0].error_message)
        with self.assertRaises(ValueError):
            _make_server(1, max_frame_bytes=0)
        with self.assertRaises(ValueError):
            _make_client(server.port(), max_frame_bytes=0)

    def test_bad_inputs_raise_value_error(self) -> None:
        server, client = self._start_pair()
        with self.assertRaises(ValueError):
            client.submit(
                token=1,
                ids_by_edge_type_index=[(0, torch.tensor([5], dtype=torch.int32))],
                requested_neighbors_per_id=_LARGE_FANOUT,
            )
        with self.assertRaises(ValueError):
            client.submit(
                token=2,
                ids_by_edge_type_index=[(9, torch.tensor([5], dtype=torch.int64))],
                requested_neighbors_per_id=_LARGE_FANOUT,
            )
        with self.assertRaises(ValueError):
            _make_client(server.port(), edge_type_keys=["b", "a"])

    def test_fetch_reraises_submit_errors_unchanged(self) -> None:
        _, client = self._start_pair()

        async def run() -> None:
            async_client = AsyncNeighborFetchClient(client)
            try:
                with self.assertRaises(ValueError):
                    await async_client.fetch(
                        [(0, torch.tensor([5], dtype=torch.int32))], _LARGE_FANOUT
                    )
                completion = await asyncio.wait_for(
                    async_client.fetch(self._ids_for_both_edge_types(), _LARGE_FANOUT),
                    timeout=_WAIT_SECONDS,
                )
                self.assertIsNone(completion.error_message)
            finally:
                async_client.close()

        asyncio.run(run())

    def test_server_and_client_raise_in_a_forked_child_and_keep_working_in_the_parent(
        self,
    ) -> None:
        server, client = self._start_pair()
        process_id = os.fork()
        if process_id == 0:
            exit_code = 1
            try:
                submit_raised = False
                stop_raised = False
                try:
                    client.submit(
                        token=1,
                        ids_by_edge_type_index=self._ids_for_both_edge_types(),
                        requested_neighbors_per_id=_LARGE_FANOUT,
                    )
                except RuntimeError:
                    submit_raised = True
                try:
                    server.stop()
                except RuntimeError:
                    stop_raised = True
                exit_code = 0 if submit_raised and stop_raised else 1
                del client, server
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
        client.submit(
            token=2,
            ids_by_edge_type_index=self._ids_for_both_edge_types(),
            requested_neighbors_per_id=_LARGE_FANOUT,
        )
        completions = _wait_for_completions(client, 1)
        self._assert_rows_match_reference(completions[0])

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

    def test_stubs_match_the_module(self) -> None:
        stub_path = (
            Path(__file__).resolve().parents[3]
            / "gigl-core"
            / "src"
            / "gigl_core"
            / "neighbor_fetch.pyi"
        )
        tree = ast.parse(stub_path.read_text())
        names = [
            node.name
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        ]
        self.assertGreater(len(names), 0)
        for name in names:
            self.assertTrue(hasattr(neighbor_fetch, name), name)


class _ScriptedClient:
    """Stands in for ``NeighborFetchClient`` so the reader callback can be driven with chosen completions."""

    def __init__(self) -> None:
        self._read_end, self._write_end = os.pipe()
        self.scripted_batches: list[object] = []
        self.shutdown_calls = 0

    def completion_file_descriptor(self) -> int:
        return self._read_end

    def submit(
        self,
        token: int,
        ids_by_edge_type_index: list[tuple[int, torch.Tensor]],
        requested_neighbors_per_id: int,
    ) -> None:
        pass

    def take_completions(self) -> list[object]:
        batch = self.scripted_batches.pop(0)
        if isinstance(batch, BaseException):
            raise batch
        return cast(list[object], batch)

    def shutdown(self) -> None:
        self.shutdown_calls += 1

    def release(self) -> None:
        os.close(self._read_end)
        os.close(self._write_end)


def _completion(token: int) -> neighbor_fetch.FetchCompletion:
    return cast(
        neighbor_fetch.FetchCompletion,
        SimpleNamespace(
            token=token, error_message=None, rows_by_edge_type_index=[], stats={}
        ),
    )


class RaiseOpenFileLimitTest(TestCase):
    def test_raises_the_soft_limit_to_the_hard_limit_and_never_lowers_it(self) -> None:
        with (
            mock.patch.object(
                native_neighbor_fetch.resource, "getrlimit", return_value=(1024, 65536)
            ),
            mock.patch.object(native_neighbor_fetch.resource, "setrlimit") as setrlimit,
        ):
            native_neighbor_fetch.raise_open_file_limit()
        setrlimit.assert_called_once_with(
            native_neighbor_fetch.resource.RLIMIT_NOFILE, (65536, 65536)
        )
        with (
            mock.patch.object(
                native_neighbor_fetch.resource, "getrlimit", return_value=(65536, 65536)
            ),
            mock.patch.object(native_neighbor_fetch.resource, "setrlimit") as setrlimit,
        ):
            native_neighbor_fetch.raise_open_file_limit()
        setrlimit.assert_not_called()

    def test_warns_with_both_numbers_when_the_hard_limit_is_low(self) -> None:
        with (
            mock.patch.object(
                native_neighbor_fetch, "_has_raised_open_file_limit", False
            ),
            mock.patch.object(
                native_neighbor_fetch.resource, "getrlimit", return_value=(1024, 4096)
            ),
            mock.patch.object(native_neighbor_fetch.resource, "setrlimit"),
            mock.patch.object(native_neighbor_fetch, "logger") as mock_logger,
        ):
            native_neighbor_fetch.raise_open_file_limit()
        mock_logger.warning.assert_called_once()
        message = mock_logger.warning.call_args.args[0]
        self.assertIn("4096", message)
        self.assertIn("1024", message)

    def test_a_refused_raise_warns_and_does_not_raise(self) -> None:
        with (
            mock.patch.object(
                native_neighbor_fetch.resource, "getrlimit", return_value=(1024, 65536)
            ),
            mock.patch.object(
                native_neighbor_fetch.resource,
                "setrlimit",
                side_effect=ValueError("no"),
            ),
            mock.patch.object(native_neighbor_fetch, "logger") as mock_logger,
        ):
            native_neighbor_fetch.raise_open_file_limit()
        mock_logger.warning.assert_called_once()


class AsyncNeighborFetchClientReaderTest(TestCase):
    def _make(self) -> tuple[_ScriptedClient, AsyncNeighborFetchClient]:
        scripted = _ScriptedClient()
        self.addCleanup(scripted.release)
        return scripted, AsyncNeighborFetchClient(
            cast(neighbor_fetch.NeighborFetchClient, scripted)
        )

    def test_unknown_token_does_not_lose_the_other_completions(self) -> None:
        scripted, async_client = self._make()
        scripted.scripted_batches.append([_completion(999), _completion(0)])

        async def run() -> None:
            pending = asyncio.ensure_future(async_client.fetch([], 1))
            await asyncio.sleep(0)
            async_client._resolve_completions()
            completion = await asyncio.wait_for(pending, timeout=_WAIT_SECONDS)
            self.assertEqual(completion.token, 0)
            scripted.scripted_batches.append([_completion(1)])
            second = asyncio.ensure_future(async_client.fetch([], 1))
            await asyncio.sleep(0)
            async_client._resolve_completions()
            await asyncio.wait_for(second, timeout=_WAIT_SECONDS)

        asyncio.run(run())

    def test_take_completions_failure_fails_every_pending_fetch_and_later_fetches(
        self,
    ) -> None:
        scripted, async_client = self._make()
        scripted.scripted_batches.append(RuntimeError("take failed"))

        async def run() -> None:
            first = asyncio.ensure_future(async_client.fetch([], 1))
            second = asyncio.ensure_future(async_client.fetch([], 1))
            await asyncio.sleep(0)
            async_client._resolve_completions()
            for pending in (first, second):
                with self.assertRaises(RuntimeError):
                    await asyncio.wait_for(pending, timeout=_WAIT_SECONDS)
            with self.assertRaises(RuntimeError):
                await async_client.fetch([], 1)

        asyncio.run(run())


if __name__ == "__main__":
    from absl.testing import absltest

    absltest.main()
