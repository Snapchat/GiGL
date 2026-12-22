"""The tcp feature path of the sampler: ``_fetch_features`` and the transport checks, against real native servers.

Most tests use a bare ``BaseDistNeighborSampler`` with the few attributes that the hook and the transport check read,
because a sampler built over several partitions needs a sampling RPC group of several processes. The test of a dataset
without features builds a real sampler in a group of one.
"""

import asyncio
import contextlib
import gc
import multiprocessing
import os
import signal
import time
from types import SimpleNamespace
from typing import Any, Final, Optional, cast
from unittest.mock import MagicMock, patch

import torch
from gigl_core import neighbor_fetch
from graphlearn_torch.distributed.event_loop import ConcurrentEventLoop
from graphlearn_torch.sampler import NodeSamplerInput
from graphlearn_torch.typing import NodeType

from gigl.distributed.base_dist_loader import BaseDistLoader
from gigl.distributed.base_sampler import BaseDistNeighborSampler, FeatureRequest
from gigl.distributed.constants import (
    FEATURE_TRANSPORT_ENV,
    NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS_ENV,
    NATIVE_NEIGHBOR_LOOKUP_ENV,
    FeatureTransport,
)
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.dist_neighbor_sampler import DistNeighborSampler
from gigl.distributed.dist_ppr_sampler import DistPPRNeighborSampler
from gigl.distributed.native_fetch_ppr_sampler import NativeFetchDistPPRNeighborSampler
from gigl.distributed.native_neighbor_server import (
    start_native_neighbor_server,
    stop_native_neighbor_server,
)
from gigl.distributed.sampler_options import (
    KHopNeighborSamplerOptions,
    PPRSamplerOptions,
)
from gigl.distributed.utils import native_feature_fetch
from gigl.distributed.utils.fused_feature import CachedFeatureRows
from gigl.distributed.utils.native_neighbor_fetch import resolve_peer_addresses
from gigl.distributed.utils.sampling_stats import SamplingStats
from tests.test_assets.distributed.feature_fetch_sampler import (
    bare_sampler,
    build_fused_features,
    build_tcp_feature_client,
    fused_stores,
    in_process_feature_rpc,
)
from tests.test_assets.distributed.multi_partition_graph import (
    ITEM,
    NUM_NODES,
    TAG,
    USER,
    build_featured_partition,
    init_in_process_rpc,
    node_owners,
)
from tests.test_assets.test_case import TestCase

_WAIT_SECONDS: Final[float] = 10.0


class NativeFeatureFetchSamplerTest(TestCase):
    _client_dataset: DistDataset
    _server_dataset: DistDataset

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # Partition 0 is the sampler's, partition 1 the remote one. Each node type is split at a different id, so a
        # lookup routed by the wrong book reads wrong rows.
        cls._client_dataset = build_featured_partition(0, 2, "heterogeneous")
        cls._server_dataset = build_featured_partition(1, 2, "heterogeneous")
        start_native_neighbor_server(
            cls._client_dataset, serve_features=True, advertised_host="127.0.0.1"
        )
        start_native_neighbor_server(
            cls._server_dataset, serve_features=True, advertised_host="127.0.0.1"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        stop_native_neighbor_server(cls._client_dataset)
        stop_native_neighbor_server(cls._server_dataset)
        super().tearDownClass()

    def test_a_dataset_without_features_builds_no_client_and_still_samples_under_tcp(
        self,
    ) -> None:
        init_in_process_rpc()
        dataset = build_featured_partition(0, 1, "heterogeneous", with_features=False)
        start_native_neighbor_server(
            dataset, serve_features=True, advertised_host="127.0.0.1"
        )
        self.addCleanup(stop_native_neighbor_server, dataset)
        assert isinstance(dataset.graph, dict)
        num_neighbors: dict[Any, list[int]] = {}
        for edge_type in dataset.graph:
            num_neighbors[edge_type] = [3, 3]
        sampler = DistNeighborSampler(
            data=dataset,
            num_neighbors=num_neighbors,
            with_edge=True,
            edge_dir="out",
            concurrency=1,
            device=torch.device("cpu"),
            collect_features=True,
            feature_transport=FeatureTransport.TCP,
        )
        self.assertIsNone(sampler._feature_fetch_client)
        sampler.start_loop()
        try:
            output = sampler.run_task(
                sampler._sample_from_nodes(
                    NodeSamplerInput(node=torch.tensor([0, 1, 5]), input_type=USER)
                )
            )
            message = sampler.run_task(sampler._collate_fn(output))
        finally:
            sampler.shutdown_loop()
        self.assertIn("user.ids", message)
        for key in message:
            self.assertFalse(key.endswith(("nfeats", "nlabels", "efeats")), key)
            self.assertFalse(key.startswith("#META.") and "PACKED" in key.upper(), key)

    def test_resolve_feature_peers_gives_one_peer_per_other_partition(self) -> None:
        choices: dict[str, native_feature_fetch.FeatureTransportChoice] = {
            "worker0": (0, ("host0", 10), None, 7),
            "worker1": (1, ("host1", 11), None, 7),
            "worker2": (2, ("host2", 12), None, 7),
        }
        peers = native_feature_fetch.resolve_feature_peers(choices, 1, 3)
        self.assertEqual(
            [(peer.partition_index, peer.host, peer.port) for peer in peers],
            [(0, "host0", 10), (2, "host2", 12)],
        )
        problem = dict(choices)
        problem["worker2"] = (
            2,
            None,
            "the dataset has no native neighbor server address",
            None,
        )
        different_schema = dict(choices)
        different_schema["worker2"] = (2, ("host2", 12), None, 8)
        no_address = dict(choices)
        no_address["worker2"] = (2, None, None, 7)
        duplicate_partition = dict(choices)
        duplicate_partition["worker2"] = (1, ("host2", 12), None, 7)
        absent_partition = dict(choices)
        del absent_partition["worker2"]
        for bad_choices, named in [
            (problem, "worker2"),
            (different_schema, FEATURE_TRANSPORT_ENV),
            (no_address, FEATURE_TRANSPORT_ENV),
            (duplicate_partition, FEATURE_TRANSPORT_ENV),
            (absent_partition, FEATURE_TRANSPORT_ENV),
        ]:
            with self.subTest(named=named, workers=sorted(bad_choices)):
                with self.assertRaises(RuntimeError) as raised:
                    native_feature_fetch.resolve_feature_peers(bad_choices, 1, 3)
                self.assertIn(named, str(raised.exception))

    def test_a_rank_that_cannot_use_tcp_is_named_on_every_rank(self) -> None:
        good = native_feature_fetch.feature_transport_choice(
            self._client_dataset, torch.device("cpu")
        )
        # A dataset whose server was never started has no address.
        without_server = native_feature_fetch.feature_transport_choice(
            build_featured_partition(1, 2, "heterogeneous"), torch.device("cpu")
        )
        not_on_cpu = native_feature_fetch.feature_transport_choice(
            self._server_dataset, torch.device("meta")
        )
        for bad in (without_server, not_on_cpu):
            self.assertIsNotNone(bad[2])
            with self.subTest(problem=bad[2]):
                for dataset in (self._client_dataset, self._server_dataset):
                    with self.assertRaises(RuntimeError) as raised:
                        bare_sampler(dataset)._set_up_feature_transport(
                            {"worker0": good, "worker1": bad}
                        )
                    self.assertIn("worker1", str(raised.exception))
                    self.assertNotIn("worker0", str(raised.exception))

    def test_a_feature_schema_mismatch_raises_on_every_rank(self) -> None:
        packed = native_feature_fetch.feature_transport_choice(
            self._client_dataset, torch.device("cpu")
        )
        # The same graph without packed sidecars has a different feature schema.
        unpacked_dataset = build_featured_partition(1, 2, "heterogeneous", packed=False)
        unpacked_fingerprint = neighbor_fetch.feature_schema_fingerprint(
            native_feature_fetch.served_feature_types(unpacked_dataset), 2
        )
        self.assertNotEqual(packed[3], unpacked_fingerprint)
        unpacked = (1, ("127.0.0.1", 1), None, unpacked_fingerprint)
        for dataset in (self._client_dataset, self._server_dataset):
            with self.assertRaises(RuntimeError) as raised:
                bare_sampler(dataset)._set_up_feature_transport(
                    {"worker0": packed, "worker1": unpacked}
                )
            self.assertIn("worker0", str(raised.exception))
            self.assertIn("worker1", str(raised.exception))

    def test_a_failing_native_ppr_sampler_init_closes_the_feature_client(self) -> None:
        closed: list[bool] = []

        def fake_base_init(sampler: Any, *args: Any, **kwargs: Any) -> None:
            sampler._feature_fetch_client = SimpleNamespace(
                close=lambda: closed.append(True)
            )
            sampler.device = torch.device("cpu")
            sampler.data = SimpleNamespace(graph_caching=True)

        with patch.object(DistPPRNeighborSampler, "__init__", fake_base_init):
            with self.assertRaises(ValueError):
                NativeFetchDistPPRNeighborSampler()
        self.assertEqual(closed, [True])

    def test_resolve_peer_addresses(self) -> None:
        peers = resolve_peer_addresses(
            {"a": (0, ("h0", 1)), "b": (2, ("h2", 3)), "c": (1, ("h1", 2))},
            1,
            3,
            "THE_FLAG",
        )
        self.assertEqual(
            [(p.partition_index, p.host, p.port) for p in peers],
            [(0, "h0", 1), (2, "h2", 3)],
        )
        bad_addresses: list[dict[str, tuple[int, Optional[tuple[str, int]]]]] = [
            {"a": (0, ("h0", 1)), "b": (1, None)},
            {"a": (0, ("h0", 1)), "b": (0, ("h0", 2))},
            {"a": (0, ("h0", 1))},
        ]
        for addresses in bad_addresses:
            with self.assertRaises(RuntimeError) as raised:
                resolve_peer_addresses(addresses, 0, 2, "THE_FLAG")
            self.assertIn("THE_FLAG", str(raised.exception))

    def test_tcp_serves_cached_rows_locally_and_matches_the_rpc_fetch(self) -> None:
        init_in_process_rpc()
        datasets = [self._client_dataset, self._server_dataset]
        stores_by_partition = [fused_stores(dataset)[0] for dataset in datasets]
        # The client caches remote users 5 and 6, and every item (as a count of all would), including the items it
        # owns. Tags have no cached rows.
        cached_ids = {USER: [5, 6], ITEM: list(range(NUM_NODES[ITEM]))}
        cached: dict[NodeType, CachedFeatureRows] = {}
        for node_type, ids in cached_ids.items():
            owners = node_owners(node_type, 2).tolist()
            owned = sorted((owners[i], i) for i in ids)
            keys = torch.tensor(
                [owner * NUM_NODES[node_type] + i for owner, i in owned]
            )
            rows = torch.cat(
                [
                    stores_by_partition[owner][node_type].cpu_get(torch.tensor([i]))
                    for owner, i in owned
                ]
            )
            cached[node_type] = CachedFeatureRows(
                keys=keys, rows=rows, num_nodes=NUM_NODES[node_type]
            )
        requests = [
            # Users 0 and 2 are local, 5 and 6 cached, 7 and 8 remote.
            FeatureRequest("node", USER, torch.tensor([0, 5, 7, 6, 2, 8]), True),
            # Item 0 is local, the others are cached.
            FeatureRequest("node", ITEM, torch.tensor([0, 3, 4, 6]), True),
            # Tags 1 and 3 are remote.
            FeatureRequest("node", TAG, torch.tensor([0, 1, 3]), False),
        ]
        features_of_client = build_fused_features(
            self._client_dataset, collect_features=True, with_edge=False
        )
        features_of_server = build_fused_features(
            self._server_dataset, collect_features=True, with_edge=False
        )
        client_node_feature = features_of_client[0]
        assert client_node_feature is not None
        client_node_feature.attach_cached_rows(cached)
        # One loop for both fetches, as the tcp client binds to the loop of its first fetch.
        loop = asyncio.new_event_loop()
        self.addCleanup(loop.close)

        rpc_sampler = bare_sampler(self._client_dataset, features=features_of_client)
        with in_process_feature_rpc(
            [features_of_client, features_of_server]
        ) as requested_partitions:
            rpc_values = loop.run_until_complete(rpc_sampler._fetch_features(requests))
        self.assertTrue(requested_partitions)

        client, index_by_key = build_tcp_feature_client(datasets)
        self.addCleanup(client.close)
        server = self._server_dataset._native_neighbor_server
        assert server is not None
        tcp_sampler = bare_sampler(
            self._client_dataset, client, index_by_key, features_of_client
        )
        server.take_counters()
        tcp_sampler._stats = SamplingStats("TEST", every_n_batches=100, scope="test")
        tcp_values = loop.run_until_complete(tcp_sampler._fetch_features(requests))
        # Only users 7 and 8 and tags 1 and 3 reach the peer.
        self.assertEqual(server.take_counters()["feature_rows"], 4)

        for rpc_value, tcp_value in zip(rpc_values, tcp_values, strict=True):
            for rpc_part, tcp_part in zip(rpc_value, tcp_value, strict=True):
                if rpc_part is None:
                    self.assertIsNone(tcp_part)
                else:
                    assert tcp_part is not None
                    self.assert_tensor_equality(tcp_part, rpc_part)
        # The users' raw rows are [i, i + 0.5, -i].
        self.assert_tensor_equality(
            tcp_values[0][0][:, 0], torch.tensor([0.0, 5, 7, 6, 2, 8])
        )
        counters = tcp_sampler._stats._values
        for key, expected in {
            "feat_remote_rows.user": 2,
            "feat_hot_rows.user": 2,
            "feat_remote_rows.item": 0,
            "feat_hot_rows.item": 3,
            "feat_remote_rows.tag": 2,
            "feat_hot_rows.tag": 0,
        }.items():
            self.assertEqual(counters[key], expected, key)

        # Without the cached copy every non-local row is remote and none is hot.
        uncached_features = build_fused_features(
            self._client_dataset, collect_features=True, with_edge=False
        )
        uncached_sampler = bare_sampler(
            self._client_dataset, client, index_by_key, uncached_features
        )
        uncached_sampler._stats = SamplingStats(
            "TEST", every_n_batches=100, scope="test"
        )
        loop.run_until_complete(uncached_sampler._fetch_features(requests))
        uncached_counters = uncached_sampler._stats._values
        self.assertEqual(uncached_counters["feat_hot_rows.user"], 0)
        self.assertEqual(uncached_counters["feat_remote_rows.user"], 4)
        self.assertEqual(uncached_counters["feat_remote_rows.item"], 3)


_STALLED_PEER_REQUEST_TIMEOUT_SECONDS: Final[str] = "30"
_PEER_PROCESS_LIFETIME_SECONDS: Final[float] = 120.0
_STALLED_PEER_TEST_ALARM_SECONDS: Final[int] = 90
# The text of a fetch that the client's shutdown fails, and of one that the request deadline fails.
_SHUTDOWN_ERROR_FRAGMENT: Final[str] = "feature fetch client shut down"
_DEADLINE_ERROR_FRAGMENT: Final[str] = "no reply within the"


def _process_state(process_id: int) -> str:
    """The state letter of a process from ``/proc/<pid>/stat`` (``T`` is stopped)."""
    with open(f"/proc/{process_id}/stat") as stat_file:
        stat = stat_file.read()
    return stat.rsplit(")", 1)[1].split()[0]


def _serve_partition_one(
    address_queue: Any, stop_event: Any, lifetime_seconds: float
) -> None:
    """The process of the stalled-peer tests: serves partition 1 until told to stop, or until its lifetime is over."""
    dataset = build_featured_partition(1, 2, "heterogeneous")
    start_native_neighbor_server(
        dataset, serve_features=True, advertised_host="127.0.0.1"
    )
    address_queue.put(dataset.native_neighbor_server_address)
    stop_event.wait(lifetime_seconds)
    stop_native_neighbor_server(dataset)


class NativeFeatureFetchStalledPeerTest(TestCase):
    """A fetch that is in flight, with a peer that is stopped (``SIGSTOP``) so that it never answers."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        context = multiprocessing.get_context("spawn")
        address_queue = context.Queue()
        cls._stop_event = context.Event()
        cls._peer_process = context.Process(
            target=_serve_partition_one,
            args=(address_queue, cls._stop_event, _PEER_PROCESS_LIFETIME_SECONDS),
        )
        cls._peer_process.start()
        host, port = address_queue.get(timeout=_PEER_PROCESS_LIFETIME_SECONDS)
        cls._peer = neighbor_fetch.PeerAddress(host=host, port=port, partition_index=1)
        cls._client_dataset = build_featured_partition(0, 2, "heterogeneous")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._stop_event.set()
        cls._peer_process.join(timeout=_WAIT_SECONDS)
        if cls._peer_process.is_alive():
            cls._peer_process.kill()
            cls._peer_process.join()
        super().tearDownClass()

    def _sampler_with_a_client(self) -> BaseDistNeighborSampler:
        """A bare sampler of partition 0 with a feature client over the peer, which waits 30 s before a deadline."""
        with patch.dict(
            os.environ,
            {
                NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS_ENV: _STALLED_PEER_REQUEST_TIMEOUT_SECONDS
            },
        ):
            built = native_feature_fetch.build_feature_fetch_client(
                self._client_dataset, [self._peer]
            )
        assert built is not None
        client, index_by_key = built
        self.addCleanup(client.close)
        return bare_sampler(self._client_dataset, client, index_by_key)

    async def _fetch_from_the_peer(self, sampler: BaseDistNeighborSampler) -> None:
        """A remote fetch that must succeed: it proves the connection works, and that the peer owns users 5 and 7."""
        values = await asyncio.wait_for(
            sampler._fetch_features(self._remote_requests()), _WAIT_SECONDS
        )
        self.assert_tensor_equality(values[0][0][:, 0], torch.tensor([5.0, 7.0]))

    @staticmethod
    def _remote_requests() -> list[FeatureRequest]:
        # Users 5 and 7 belong to partition 1.
        return [FeatureRequest("node", USER, torch.tensor([5, 7]), True)]

    def setUp(self) -> None:
        super().setUp()
        # A hang anywhere in a test (an await, a join, a close) fails it after this long.
        previous_alarm_handler = signal.signal(signal.SIGALRM, self._fail_on_alarm)
        self.addCleanup(signal.signal, signal.SIGALRM, previous_alarm_handler)
        signal.alarm(_STALLED_PEER_TEST_ALARM_SECONDS)
        self.addCleanup(signal.alarm, 0)

    @staticmethod
    def _fail_on_alarm(*_: Any) -> None:
        raise TimeoutError(
            f"The test is still running after {_STALLED_PEER_TEST_ALARM_SECONDS} seconds."
        )

    def _stop_the_peer(self) -> None:
        """Stops the peer process (``SIGSTOP``) and returns once ``/proc`` shows that it is stopped."""
        process_id = self._peer_process.pid
        assert process_id is not None
        # Whatever happens next, the peer is running again at the end of the test.
        self.addCleanup(self._resume_the_peer)
        os.kill(process_id, signal.SIGSTOP)
        deadline = time.monotonic() + _WAIT_SECONDS
        while _process_state(process_id) != "T":
            self.assertLess(time.monotonic(), deadline, "the peer did not stop")
            time.sleep(0.01)

    def _resume_the_peer(self) -> None:
        assert self._peer_process.pid is not None
        with contextlib.suppress(ProcessLookupError):
            os.kill(self._peer_process.pid, signal.SIGCONT)

    @staticmethod
    def _pending_fetches(client: native_feature_fetch.AsyncFeatureFetchClient) -> int:
        return len(client._futures_by_token)

    def _wait_until_in_flight_sync(
        self, client: native_feature_fetch.AsyncFeatureFetchClient
    ) -> None:
        """Returns once a request frame sent after the counters were drained is on the wire and its fetch is pending.

        The peer is stopped, so that fetch cannot be answered: from here it stays in flight until something ends it.
        """
        frames_sent = 0
        deadline = time.monotonic() + _WAIT_SECONDS
        while frames_sent == 0 or self._pending_fetches(client) != 1:
            frames_sent += client.client.take_counters()["tcp_feature_frames_sent"]
            self.assertLess(time.monotonic(), deadline, "no request was sent")
            time.sleep(0.005)

    async def _start_a_stalled_fetch(
        self,
        sampler: BaseDistNeighborSampler,
        client: native_feature_fetch.AsyncFeatureFetchClient,
    ) -> "asyncio.Future[Any]":
        """Warms the connection up, stops the peer, and returns a fetch that is in flight and cannot be answered."""
        await self._fetch_from_the_peer(sampler)
        # The warm-up's frames are counted until taken; the wait below must only see this fetch's.
        client.client.take_counters()
        self._stop_the_peer()
        fetch = asyncio.ensure_future(sampler._fetch_features(self._remote_requests()))
        frames_sent = 0
        deadline = time.monotonic() + _WAIT_SECONDS
        while frames_sent == 0 or self._pending_fetches(client) != 1:
            frames_sent += client.client.take_counters()["tcp_feature_frames_sent"]
            self.assertLess(time.monotonic(), deadline, "no request was sent")
            await asyncio.sleep(0.005)
        self.assertFalse(fetch.done())
        return fetch

    def test_shutdown_loop_from_another_thread_fails_a_fetch_in_flight_on_the_loop(
        self,
    ) -> None:
        sampler = self._sampler_with_a_client()
        client = cast(
            native_feature_fetch.AsyncFeatureFetchClient, sampler._feature_fetch_client
        )
        # As in a sampling worker: the loop runs in its own thread, and another thread shuts the sampler down.
        ConcurrentEventLoop.__init__(sampler, 1)
        sampler.start_loop()
        # A second shutdown_loop is safe, so a failed assertion cannot leave the loop and client running.
        self.addCleanup(sampler.shutdown_loop)
        outcomes: list[BaseException] = []

        async def fetch_and_record() -> None:
            try:
                await sampler._fetch_features(self._remote_requests())
            except BaseException as error:
                outcomes.append(error)

        sampler.run_task(self._fetch_from_the_peer(sampler))
        client.client.take_counters()
        self._stop_the_peer()
        sampler.add_task(fetch_and_record())
        self._wait_until_in_flight_sync(client)
        self.assertEqual(outcomes, [])

        start = time.monotonic()
        sampler.shutdown_loop()
        elapsed = time.monotonic() - start

        self.assertLess(elapsed, _WAIT_SECONDS)
        self.assertEqual(len(outcomes), 1)
        self.assertIsInstance(outcomes[0], RuntimeError)
        self.assertIn(_SHUTDOWN_ERROR_FRAGMENT, str(outcomes[0]))
        self.assertNotIn(_DEADLINE_ERROR_FRAGMENT, str(outcomes[0]))

    def test_a_cancelled_fetch_leaks_nothing_and_its_late_reply_is_dropped(
        self,
    ) -> None:
        sampler = self._sampler_with_a_client()
        client = cast(
            native_feature_fetch.AsyncFeatureFetchClient, sampler._feature_fetch_client
        )
        unhandled: list[dict[str, Any]] = []

        async def run() -> None:
            asyncio.get_running_loop().set_exception_handler(
                lambda _loop, context: unhandled.append(context)
            )
            fetch = await self._start_a_stalled_fetch(sampler, client)
            self.assertEqual(self._pending_fetches(client), 1)
            fetch.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await fetch
            # The cancelled fetch is still registered: the peer has not answered it.
            self.assertEqual(self._pending_fetches(client), 1)
            # The peer answers the cancelled fetch late, and then a new fetch.
            self._resume_the_peer()
            await self._fetch_from_the_peer(sampler)
            # The late reply was consumed without failing the reader, and the client still serves.
            self.assertIsNone(client._reader_failure)
            # The server gathers on several threads, so the late reply can arrive after the new fetch's reply.
            deadline = time.monotonic() + _WAIT_SECONDS
            while self._pending_fetches(client) != 0:
                self.assertLess(
                    time.monotonic(), deadline, "the late reply never arrived"
                )
                await asyncio.sleep(0.005)
            await self._fetch_from_the_peer(sampler)
            gc.collect()

        asyncio.run(run())
        self.assertEqual(unhandled, [])


class CreateMpProducerFeatureTransportTest(TestCase):
    def setUp(self) -> None:
        super().setUp()
        channel_patcher = patch.object(BaseDistLoader, "create_colocated_channel")
        self._create_channel = channel_patcher.start()
        self.addCleanup(channel_patcher.stop)

    def _create_producer(
        self,
        sampler_options: KHopNeighborSamplerOptions | PPRSamplerOptions,
        server_address: Optional[tuple[str, int]] = ("127.0.0.1", 1),
        worker_device: torch.device = torch.device("cpu"),
    ) -> MagicMock:
        """Builds a producer with ``DistSamplingProducer`` patched; returns that patched class."""
        dataset = MagicMock()
        dataset.degree_tensor = torch.ones(4, dtype=torch.int32)
        dataset.native_neighbor_server_address = server_address
        sampling_config = MagicMock()
        sampling_config.with_weight = False
        worker_options = MagicMock()
        worker_options.worker_devices = [worker_device]
        with patch(
            "gigl.distributed.base_dist_loader.DistSamplingProducer"
        ) as producer_class:
            BaseDistLoader.create_mp_producer(
                dataset=dataset,
                sampler_input=MagicMock(),
                sampling_config=sampling_config,
                worker_options=worker_options,
                sampler_options=sampler_options,
                channel_name="test",
            )
        return producer_class

    def test_tcp_without_its_requirements_raises_before_the_channel_is_created(
        self,
    ) -> None:
        sampler_options = KHopNeighborSamplerOptions(num_neighbors=[2])
        with patch.dict(os.environ, {FEATURE_TRANSPORT_ENV: "tcp"}):
            with self.assertRaises(ValueError) as no_server:
                self._create_producer(sampler_options, server_address=None)
            self.assertIn("no native neighbor server", str(no_server.exception))

            with patch.dict(os.environ, {NATIVE_NEIGHBOR_LOOKUP_ENV: "off"}):
                with self.assertRaises(ValueError) as lookup_off:
                    self._create_producer(sampler_options)
            self.assertIn(NATIVE_NEIGHBOR_LOOKUP_ENV, str(lookup_off.exception))

            with self.assertRaises(ValueError) as cuda_device:
                self._create_producer(
                    sampler_options, worker_device=torch.device("cuda:0")
                )
            self.assertIn("CPU", str(cuda_device.exception))
        self._create_channel.assert_not_called()


if __name__ == "__main__":
    from absl.testing import absltest

    absltest.main()
