"""The tcp feature path of the sampler: ``_fetch_features`` against real native servers in this process.

A sampler is not built here (that needs a sampling RPC group of several processes). The hook and the transport check
only read a few attributes, so a bare ``BaseDistNeighborSampler`` with those attributes set stands in.
"""

import asyncio
import contextlib
import gc
import inspect
import multiprocessing
import os
import re
import signal
import time
from types import SimpleNamespace
from typing import Any, Final, Optional, cast
from unittest.mock import MagicMock, patch

import torch
from gigl_core import neighbor_fetch
from graphlearn_torch.distributed.event_loop import ConcurrentEventLoop

from gigl.distributed.base_dist_loader import BaseDistLoader
from gigl.distributed.base_sampler import BaseDistNeighborSampler, FeatureRequest
from gigl.distributed.constants import (
    FEATURE_TRANSPORT_ENV,
    NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS_ENV,
    NATIVE_NEIGHBOR_LOOKUP_ENV,
    FeatureTransport,
)
from gigl.distributed.dist_dataset import DistDataset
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
from gigl.distributed.utils.native_neighbor_fetch import resolve_peer_addresses
from gigl.distributed.utils.sampling_stats import SamplingStats
from tests.test_assets.distributed.feature_fetch_sampler import (
    ATTRIBUTES_SET_BY_BARE_SAMPLER,
    bare_sampler,
    build_fused_features,
    build_tcp_feature_client,
    in_process_feature_rpc,
    recorded_feature_fetches,
)
from tests.test_assets.distributed.multi_partition_graph import (
    ITEM,
    TAG,
    USER,
    USER_BUYS_ITEM,
    USER_FOLLOWS_USER,
    build_featured_partition,
    init_in_process_rpc,
)
from tests.test_assets.test_case import TestCase

_WAIT_SECONDS: Final[float] = 10.0
_GATHER_TAG: Final[str] = "gigl_native_feature_lookup"
_NUM_USERS: Final[int] = 9
_NUM_ITEMS: Final[int] = 8
_NUM_TAGS: Final[int] = 4
_NUM_BUYS_EDGES: Final[int] = 16


class NativeFeatureFetchSamplerTest(TestCase):
    _client_dataset: DistDataset
    _server_dataset: DistDataset

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # Partition 0 is the sampler's, partition 1 the remote one. The items are owned by (i + 1) % 2 and the
        # users by i % 2, so a lookup routed by the wrong book reads wrong rows. Each partition's id-to-row table
        # maps the ids it does not own to row 0, so an id sent to the wrong server returns a plausible wrong row.
        offsets = {ITEM: 1}
        cls._client_dataset = build_featured_partition(
            0, 2, "heterogeneous", node_owner_offsets=offsets
        )
        cls._server_dataset = build_featured_partition(
            1, 2, "heterogeneous", node_owner_offsets=offsets
        )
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

    def _sampler_with_client(
        self, dataset: Optional[DistDataset] = None
    ) -> BaseDistNeighborSampler:
        """A bare sampler of partition 0 with a feature client over the server of partition 1."""
        dataset = dataset or self._client_dataset
        client, index_by_key = build_tcp_feature_client(
            [self._client_dataset, self._server_dataset]
        )
        self.addCleanup(client.close)
        return bare_sampler(dataset, client, index_by_key)

    def test_every_type_is_fetched_from_its_owner(self) -> None:
        sampler = self._sampler_with_client()
        users = torch.arange(_NUM_USERS).flip(0)
        items = torch.arange(_NUM_ITEMS).flip(0)
        tags = torch.arange(_NUM_TAGS)
        buys = torch.arange(_NUM_BUYS_EDGES)
        follows = torch.arange(5)
        requests = [
            FeatureRequest("node", USER, users, True),
            FeatureRequest("node", ITEM, items, False),
            FeatureRequest("node", TAG, tags, False),
            FeatureRequest("edge", USER_BUYS_ITEM, buys, False),
            FeatureRequest("edge", USER_FOLLOWS_USER, follows, False),
        ]
        client = cast(
            native_feature_fetch.AsyncFeatureFetchClient, sampler._feature_fetch_client
        )

        async def run() -> list[Any]:
            return await sampler._fetch_features(requests)

        with recorded_feature_fetches(client) as completions:
            values = asyncio.run(asyncio.wait_for(run(), _WAIT_SECONDS))
        self.assertEqual(len(completions), 1)
        self.assertGreater(completions[0].stats["feat_remote_rows"], 0)
        self.assertGreater(completions[0].stats["feat_local_rows"], 0)

        user_raw, user_packed, user_labels = values[0]
        self.assert_tensor_equality(
            user_raw, torch.stack([users, users + 0.5, -users], dim=1).float()
        )
        self.assert_tensor_equality(
            user_packed,
            torch.stack([(7 * users) % 256, (7 * users + 1) % 256], 1).to(torch.uint8),
        )
        self.assert_tensor_equality(user_labels, torch.stack([users], dim=1))
        item_raw, item_packed, item_labels = values[1]
        self.assert_tensor_equality(
            item_raw, torch.stack([100 + items] * 4, dim=1).float()
        )
        self.assertIsNone(item_packed)
        self.assertIsNone(item_labels)
        # A type with only a packed sidecar has a raw matrix with zero columns.
        tag_raw, tag_packed, tag_labels = values[2]
        self.assertEqual(tag_raw.shape, (_NUM_TAGS, 0))
        self.assertEqual(tag_raw.dtype, torch.float32)
        self.assert_tensor_equality(
            tag_packed,
            torch.stack([(3 * tags + c) % 256 for c in range(3)], 1).to(torch.uint8),
        )
        self.assertIsNone(tag_labels)
        buys_raw, buys_packed, _ = values[3]
        self.assert_tensor_equality(
            buys_raw, torch.stack([buys, buys + 0.5], 1).float()
        )
        self.assert_tensor_equality(
            buys_packed, (buys % 256).unsqueeze(1).to(torch.uint8)
        )
        follows_raw, follows_packed, _ = values[4]
        self.assert_tensor_equality(follows_raw, (-follows).unsqueeze(1).float())
        self.assertIsNone(follows_packed)

    def _feature_stats_of_one_batch(
        self, sampler: BaseDistNeighborSampler, requests: list[FeatureRequest]
    ) -> dict[str, float]:
        """Runs one batch through ``_fetch_features`` with sampling statistics on; returns the reported ``feat_*`` keys."""
        stats = SamplingStats("TEST", every_n_batches=1, scope="test")
        sampler._stats = stats
        asyncio.run(asyncio.wait_for(sampler._fetch_features(requests), _WAIT_SECONDS))
        stats.batch_done()
        reported: dict[str, float] = {}
        for key, value in re.findall(
            r"((?:feat_|collate_|tcp_feature_)\w+)=([0-9.]+)", stats.last_report or ""
        ):
            reported[key] = float(value)
        return reported

    def test_both_transports_report_the_same_feature_keys(self) -> None:
        # The fused lookups register a callee, which needs an RPC group; one process is enough here.
        init_in_process_rpc()
        datasets = [self._client_dataset, self._server_dataset]
        features_by_partition = []
        for dataset in datasets:
            features_by_partition.append(build_fused_features(dataset, True, True))
        rpc_sampler = bare_sampler(
            self._client_dataset, features=features_by_partition[0]
        )
        tcp_sampler = self._sampler_with_client()
        requests = [
            FeatureRequest("node", USER, torch.arange(_NUM_USERS), True),
            FeatureRequest("node", ITEM, torch.arange(_NUM_ITEMS), False),
            FeatureRequest(
                "edge", USER_BUYS_ITEM, torch.arange(_NUM_BUYS_EDGES), False
            ),
        ]
        with in_process_feature_rpc(features_by_partition):
            rpc_stats = self._feature_stats_of_one_batch(rpc_sampler, requests)
        tcp_stats = self._feature_stats_of_one_batch(tcp_sampler, requests)

        feature_keys = {
            "feat_issue_ms",
            "feat_local_ms",
            "feat_wait_ms",
            "feat_copy_ms",
            "feat_remote_rows",
            "feat_local_rows",
            "feat_reply_mb",
            "feat_requests",
        }
        self.assertEqual(
            {key for key in rpc_stats if key.startswith("feat_")}, feature_keys
        )
        self.assertEqual(
            {key for key in tcp_stats if key.startswith("feat_")}, feature_keys
        )
        self.assertIn("collate_wait_ms", rpc_stats)
        self.assertIn("collate_wait_ms", tcp_stats)
        self.assertGreater(rpc_stats["feat_remote_rows"], 0)
        self.assertEqual(rpc_stats["feat_remote_rows"], tcp_stats["feat_remote_rows"])
        self.assertEqual(rpc_stats["feat_local_rows"], tcp_stats["feat_local_rows"])
        self.assertEqual(rpc_stats["feat_requests"], tcp_stats["feat_requests"])

    def test_the_tcp_client_counters_reach_the_stats_as_window_deltas(self) -> None:
        sampler = self._sampler_with_client()
        requests = [FeatureRequest("node", USER, torch.arange(_NUM_USERS), True)]
        tcp_stats = self._feature_stats_of_one_batch(sampler, requests)
        self.assertGreater(tcp_stats["tcp_feature_frames_sent"], 0)
        self.assertGreater(tcp_stats["tcp_feature_ids_sent"], 0)
        self.assertGreater(tcp_stats["tcp_feature_bytes_received"], 0)
        # The sampler took the counters, so the client's next window starts at 0.
        client = cast(
            native_feature_fetch.AsyncFeatureFetchClient, sampler._feature_fetch_client
        )
        self.assertEqual(client.client.take_counters()["tcp_feature_frames_sent"], 0)

    def test_a_failed_rpc_lookup_reports_no_feature_keys(self) -> None:
        def async_get(*args: Any, **kwargs: Any) -> torch.futures.Future:
            future: torch.futures.Future = torch.futures.Future()
            future.set_exception(RuntimeError("lookup failed"))
            return future

        sampler = bare_sampler(
            self._client_dataset,
            features=cast(Any, (SimpleNamespace(async_get=async_get), None)),
        )
        stats = SamplingStats("TEST", every_n_batches=1, scope="test")
        sampler._stats = stats
        requests = [FeatureRequest("node", USER, torch.arange(2), False)]
        with self.assertRaises(RuntimeError):
            asyncio.run(
                asyncio.wait_for(sampler._fetch_features(requests), _WAIT_SECONDS)
            )
        stats.batch_done()
        self.assertNotIn("feat_", stats.last_report or "")

    def test_the_rpc_path_with_stats_off_creates_no_timings(self) -> None:
        async_get_calls: list[Any] = []

        def async_get(ids: Any, input_type: Any) -> torch.futures.Future:
            # The two-argument signature of before the timers: any further argument raises a TypeError.
            async_get_calls.append((ids, input_type))
            future: torch.futures.Future = torch.futures.Future()
            future.set_result((torch.zeros(2, 1), None, None))
            return future

        sampler = bare_sampler(
            self._client_dataset,
            features=cast(
                Any,
                (SimpleNamespace(async_get=async_get), None),
            ),
        )
        self.assertIsNone(sampler._stats)
        requests = [FeatureRequest("node", USER, torch.arange(2), False)]
        with patch(
            "gigl.distributed.base_sampler.FeatureFetchTimings",
            side_effect=AssertionError("a timings object was created"),
        ):
            asyncio.run(
                asyncio.wait_for(sampler._fetch_features(requests), _WAIT_SECONDS)
            )
        self.assertEqual(len(async_get_calls), 1)

    def test_empty_ids_give_empty_rows(self) -> None:
        sampler = self._sampler_with_client()
        requests = [
            FeatureRequest("node", USER, torch.empty(0, dtype=torch.int64), True)
        ]
        values = asyncio.run(
            asyncio.wait_for(sampler._fetch_features(requests), _WAIT_SECONDS)
        )
        raw, packed, labels = values[0]
        self.assertEqual(raw.shape, (0, 3))
        self.assertEqual(cast(torch.Tensor, packed).shape, (0, 2))
        self.assertEqual(cast(torch.Tensor, labels).shape, (0, 1))

    def test_a_failed_fetch_fails_the_batch(self) -> None:
        # A server of its own, so stopping it leaves the other tests alone.
        server = neighbor_fetch.NeighborFetchServer(
            partition_index=1,
            num_partitions=2,
            edge_direction="out",
            edge_types=[],
            bind_host="127.0.0.1",
            feature_types=native_feature_fetch.served_feature_types(
                self._server_dataset
            ),
        )
        self.addCleanup(server.stop)
        peer = neighbor_fetch.PeerAddress(
            host="127.0.0.1", port=server.port(), partition_index=1
        )
        built = native_feature_fetch.build_feature_fetch_client(
            self._client_dataset, [peer]
        )
        assert built is not None
        client, index_by_key = built
        self.addCleanup(client.close)
        sampler = bare_sampler(self._client_dataset, client, index_by_key)
        server.stop()
        requests = [FeatureRequest("node", USER, torch.arange(_NUM_USERS), True)]
        with self.assertRaises(RuntimeError):
            asyncio.run(
                asyncio.wait_for(sampler._fetch_features(requests), _WAIT_SECONDS)
            )

    def test_shutdown_stops_the_feature_client_between_the_loop_stop_and_its_close(
        self,
    ) -> None:
        sampler = self._sampler_with_client()
        calls: list[str] = []
        # The real client is closed by the cleanup of _sampler_with_client; its shutdown cannot be patched.
        sampler._feature_fetch_client = cast(
            Any,
            SimpleNamespace(
                client=SimpleNamespace(
                    shutdown=lambda: calls.append("feature shutdown")
                ),
                close=lambda: calls.append("feature close"),
            ),
        )
        with patch(
            "gigl.distributed.base_sampler.GLTDistNeighborSampler.shutdown_loop",
            lambda self: calls.append("wait for tasks"),
        ):
            sampler.shutdown_loop()
        self.assertEqual(calls, ["feature shutdown", "wait for tasks", "feature close"])

    def test_the_ppr_sampler_stops_both_clients_around_the_loop_stop(self) -> None:
        calls: list[str] = []

        def client_named(name: str) -> Any:
            return SimpleNamespace(
                client=SimpleNamespace(
                    shutdown=lambda: calls.append(f"{name} shutdown")
                ),
                close=lambda: calls.append(f"{name} close"),
            )

        sampler = NativeFetchDistPPRNeighborSampler.__new__(
            NativeFetchDistPPRNeighborSampler
        )
        sampler._loop_lag_probe = None
        sampler._fetch_client = client_named("neighbor")
        sampler._feature_fetch_client = client_named("feature")
        with patch(
            "gigl.distributed.base_sampler.GLTDistNeighborSampler.shutdown_loop",
            lambda self: calls.append("wait for tasks"),
        ):
            sampler.shutdown_loop()
        # Both clients fail their fetches before the wait for pending tasks, and are closed after the loop stopped.
        self.assertEqual(
            calls,
            [
                "neighbor shutdown",
                "feature shutdown",
                "wait for tasks",
                "feature close",
                "neighbor close",
            ],
        )

    def test_without_features_no_client_is_built(self) -> None:
        dataset = build_featured_partition(0, 2, "heterogeneous", with_features=False)
        peer = neighbor_fetch.PeerAddress(host="127.0.0.1", port=1, partition_index=1)
        self.assertIsNone(
            native_feature_fetch.build_feature_fetch_client(dataset, [peer])
        )

    def test_a_transport_mismatch_raises_the_same_error_on_every_rank(self) -> None:
        choice = native_feature_fetch.feature_transport_choice(
            self._server_dataset, torch.device("cpu")
        )
        choices: dict[str, Optional[tuple]] = {"worker0": None, "worker1": choice}
        messages: list[str] = []
        for dataset in (self._client_dataset, self._server_dataset):
            with self.assertRaises(RuntimeError) as raised:
                bare_sampler(dataset)._set_up_feature_transport(choices)
            messages.append(str(raised.exception))
        # The variable's name tells the operator what to fix, and every worker's choice is named.
        self.assertIn(FEATURE_TRANSPORT_ENV, messages[0])
        self.assertIn("worker0: rpc", messages[0])
        self.assertIn("worker1: tcp", messages[0])
        self.assertEqual(messages[0], messages[1])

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

    def test_any_failure_while_choosing_is_this_ranks_problem(self) -> None:
        good = native_feature_fetch.feature_transport_choice(
            self._client_dataset, torch.device("cpu")
        )
        # A TypeError, not only a ValueError or RuntimeError, must be reported through the gathered value.
        with patch.object(
            native_feature_fetch,
            "_local_feature_types_with_keys",
            side_effect=TypeError("bad store"),
        ):
            failing = native_feature_fetch.feature_transport_choice(
                self._server_dataset, torch.device("cpu")
            )
        self.assertIn("TypeError: bad store", cast(str, failing[2]))
        for dataset in (self._client_dataset, self._server_dataset):
            with self.assertRaises(RuntimeError) as raised:
                bare_sampler(dataset)._set_up_feature_transport(
                    {"worker0": good, "worker1": failing}
                )
            self.assertIn("worker1", str(raised.exception))
            self.assertIn("bad store", str(raised.exception))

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

    def test_rpc_everywhere_builds_no_client(self) -> None:
        sampler = bare_sampler(self._client_dataset)
        sampler._set_up_feature_transport({"worker0": None, "worker1": None})
        self.assertIsNone(sampler._feature_fetch_client)

    def _gather_returning(
        self, other_payload: tuple[Any, ...], sent: list[tuple[Any, ...]]
    ) -> Any:
        """A fake ``all_gather``: records this rank's payload and returns it with another rank's."""

        def fake_all_gather(payload: tuple[Any, ...]) -> dict[str, tuple[Any, ...]]:
            sent.append(payload)
            return {"worker0": payload, "worker1": other_payload}

        return fake_all_gather

    def test_the_gather_carries_the_transport_choice_of_rpc_and_tcp(self) -> None:
        rpc_payload = (_GATHER_TAG, {"node": None, "edge": None}, None)
        sent: list[tuple[Any, ...]] = []
        sampler = bare_sampler(self._client_dataset)
        with patch(
            "gigl.distributed.base_sampler.all_gather",
            self._gather_returning(rpc_payload, sent),
        ):
            sampler._enable_native_feature_lookup_on_all_ranks(None)
        self.assertEqual(sent, [rpc_payload])
        self.assertIsNone(sampler._feature_fetch_client)

        own_choice = native_feature_fetch.feature_transport_choice(
            self._client_dataset, torch.device("cpu")
        )
        other_choice = native_feature_fetch.feature_transport_choice(
            self._server_dataset, torch.device("cpu")
        )
        sent = []
        sampler = bare_sampler(self._client_dataset)
        self.addCleanup(self._close_client_of, sampler)
        with patch(
            "gigl.distributed.base_sampler.all_gather",
            self._gather_returning(
                (_GATHER_TAG, {"node": None, "edge": None}, other_choice), sent
            ),
        ):
            sampler._enable_native_feature_lookup_on_all_ranks(FeatureTransport.TCP)
        self.assertEqual(
            sent, [(_GATHER_TAG, {"node": None, "edge": None}, own_choice)]
        )
        self.assertIsNotNone(sampler._feature_fetch_client)
        self.assertIn(
            native_feature_fetch.feature_type_key("node", USER),
            sampler._feature_type_index_by_key,
        )

    @staticmethod
    def _close_client_of(sampler: BaseDistNeighborSampler) -> None:
        if sampler._feature_fetch_client is not None:
            sampler._feature_fetch_client.close()

    def test_the_gathered_transport_choice_is_checked_by_position(self) -> None:
        reasons: dict[str, Optional[str]] = {"node": None, "edge": None}
        own_choice = native_feature_fetch.feature_transport_choice(
            self._client_dataset, torch.device("cpu")
        )
        server_choice = native_feature_fetch.feature_transport_choice(
            self._server_dataset, torch.device("cpu")
        )
        other_fingerprint = neighbor_fetch.feature_schema_fingerprint(
            native_feature_fetch.served_feature_types(
                build_featured_partition(1, 2, "heterogeneous", packed=False)
            ),
            2,
        )
        other_schema = server_choice[:3] + (other_fingerprint,)
        with_problem = server_choice[:2] + ("boom",) + server_choice[3:]
        cases: list[tuple[Optional[FeatureTransport], Any, str]] = [
            # Another rank uses rpc.
            (FeatureTransport.TCP, None, "worker0: tcp"),
            # This rank uses rpc and another uses tcp.
            (None, server_choice, "worker1: tcp"),
            # The element 3 of the choice, the schema fingerprint, reaches the mismatch pass.
            (FeatureTransport.TCP, other_schema, "schema"),
            # The element 2, the problem, does too.
            (FeatureTransport.TCP, with_problem, "boom"),
        ]
        for transport, other_choice, expected_text in cases:
            with self.subTest(expected=expected_text):
                sampler = bare_sampler(self._client_dataset)
                with patch(
                    "gigl.distributed.base_sampler.all_gather",
                    self._gather_returning((_GATHER_TAG, reasons, other_choice), []),
                ):
                    with self.assertRaises(RuntimeError) as raised:
                        sampler._enable_native_feature_lookup_on_all_ranks(transport)
                self.assertIn(expected_text, str(raised.exception))
                self.assertIsNone(sampler._feature_fetch_client)
        self.assertNotEqual(own_choice[3], other_fingerprint)

    def test_tcp_without_the_native_lookup_fails_before_anything_starts(self) -> None:
        with (
            patch.object(BaseDistNeighborSampler, "_init_glt_sampler") as init_glt,
            patch(
                "gigl.distributed.base_sampler.resolve_native_neighbor_lookup",
                return_value=False,
            ),
        ):
            with self.assertRaises(ValueError):
                BaseDistNeighborSampler(
                    data=self._client_dataset, feature_transport=FeatureTransport.TCP
                )
        init_glt.assert_not_called()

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

    def test_the_bare_sampler_sets_every_attribute_the_methods_read(self) -> None:
        readable = ATTRIBUTES_SET_BY_BARE_SAMPLER | set(dir(BaseDistNeighborSampler))
        for method in (
            BaseDistNeighborSampler._fetch_features,
            BaseDistNeighborSampler._fetch_features_over_tcp,
            BaseDistNeighborSampler._fused_store,
            BaseDistNeighborSampler._set_up_feature_transport,
            BaseDistNeighborSampler._enable_native_feature_lookup_on_all_ranks,
            BaseDistNeighborSampler.shutdown_loop,
        ):
            read = set(re.findall(r"self\.(\w+)", inspect.getsource(method)))
            self.assertEqual(
                read - readable,
                set(),
                f"{method.__name__} reads attributes that _bare_sampler does not set; add them to it and to "
                "ATTRIBUTES_SET_BY_BARE_SAMPLER",
            )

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
    dataset = build_featured_partition(
        1, 2, "heterogeneous", node_owner_offsets={ITEM: 1}
    )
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
        cls._client_dataset = build_featured_partition(
            0, 2, "heterogeneous", node_owner_offsets={ITEM: 1}
        )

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
        """A remote fetch that must succeed: it proves the connection works, and that the peer owns users 1 and 3."""
        values = await asyncio.wait_for(
            sampler._fetch_features(self._remote_requests()), _WAIT_SECONDS
        )
        self.assert_tensor_equality(values[0][0][:, 0], torch.tensor([1.0, 3.0]))

    @staticmethod
    def _remote_requests() -> list[FeatureRequest]:
        # Users 1 and 3 belong to partition 1.
        return [FeatureRequest("node", USER, torch.tensor([1, 3]), True)]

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

    def test_shutdown_fails_a_fetch_in_flight_before_its_deadline(self) -> None:
        sampler = self._sampler_with_a_client()
        client = cast(
            native_feature_fetch.AsyncFeatureFetchClient, sampler._feature_fetch_client
        )

        async def run() -> float:
            fetch = await self._start_a_stalled_fetch(sampler, client)
            self.assertEqual(self._pending_fetches(client), 1)
            start = time.monotonic()
            client.client.shutdown()
            with self.assertRaises(RuntimeError) as raised:
                await asyncio.wait_for(fetch, _WAIT_SECONDS)
            self.assertIn(_SHUTDOWN_ERROR_FRAGMENT, str(raised.exception))
            self.assertNotIn(_DEADLINE_ERROR_FRAGMENT, str(raised.exception))
            self.assertIsNone(client._reader_failure)
            return time.monotonic() - start

        elapsed = asyncio.run(run())
        # The deadline is 30 s: only the shutdown can have ended the fetch this fast.
        self.assertLess(elapsed, _WAIT_SECONDS)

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

    def test_a_cancelled_fetch_that_then_fails_leaks_no_exception(self) -> None:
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
            # The cancelled fetch now completes as an error; the reader has to drop it quietly.
            client.client.shutdown()
            deadline = time.monotonic() + _WAIT_SECONDS
            while self._pending_fetches(client) != 0:
                self.assertLess(time.monotonic(), deadline, "the error never arrived")
                await asyncio.sleep(0.005)
            self.assertIsNone(client._reader_failure)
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

    def test_tcp_is_passed_to_k_hop_and_ppr_producers(self) -> None:
        with patch.dict(os.environ, {FEATURE_TRANSPORT_ENV: "tcp"}):
            for sampler_options in (
                KHopNeighborSamplerOptions(num_neighbors=[2]),
                PPRSamplerOptions(),
            ):
                producer_class = self._create_producer(sampler_options)
                self.assertIs(
                    producer_class.call_args.kwargs["feature_transport"],
                    FeatureTransport.TCP,
                )

    def test_rpc_and_unset_pass_none(self) -> None:
        with patch.dict(os.environ):
            os.environ.pop(FEATURE_TRANSPORT_ENV, None)
            producer_class = self._create_producer(PPRSamplerOptions())
            self.assertIsNone(producer_class.call_args.kwargs["feature_transport"])
            os.environ[FEATURE_TRANSPORT_ENV] = "rpc"
            producer_class = self._create_producer(
                KHopNeighborSamplerOptions(num_neighbors=[2])
            )
            self.assertIsNone(producer_class.call_args.kwargs["feature_transport"])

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
