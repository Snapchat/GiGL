"""Building the hot feature rows: the rows equal the owners' served rows, and every failure ends on every rank.

The real-rank tests run all scenarios, successes then failures then a success again, one after another on three gloo
ranks in a single spawn; every failure must leave the process group usable. The mocked tests check, step by step, that
the outcome exchange is issued exactly once per step on every path.
"""

import datetime
import hashlib
import os
from typing import Any, Optional
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from absl.testing import absltest
from parameterized import parameterized

from gigl.distributed.constants import HOT_FEATURE_ROWS_ENV
from gigl.distributed.dataset_factory import build_dataset_from_task_config_uri
from gigl.distributed.utils import get_free_ports, hot_feature_rows
from gigl.distributed.utils.hot_feature_rows import (
    HotFeatureRows,
    _check_request,
    _check_shared_memory,
    agree_on_outcome,
    build_hot_feature_rows,
)
from gigl.src.mocking.lib.versioning import get_mocked_dataset_artifact_metadata
from gigl.src.mocking.mocking_assets.mocked_datasets_for_pipeline_tests import (
    CORA_USER_DEFINED_NODE_ANCHOR_MOCKED_DATASET_INFO,
)
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE
from tests.test_assets.test_case import TestCase
from tests.unit.distributed.native_feature_lookup_test import (
    _EDGE_TYPES,
    _NODE_A,
    _NODE_D,
    _NUM_NODES,
    _NUM_PARTITIONS,
    _edges,
    _partition_dataset,
)

_HOT_COUNT = 7
_GROUP_TIMEOUT_SECONDS = 120


def _hot_setting(heterogeneous: bool) -> dict[str, Optional[int]]:
    if heterogeneous:
        return {_NODE_A: _HOT_COUNT, _NODE_D: None}
    return {DEFAULT_HOMOGENEOUS_NODE_TYPE: _HOT_COUNT}


def _run_scenario(
    rank: int, scenario: dict[str, Any], datasets: dict[tuple[bool, bool], Any]
) -> dict[str, Any]:
    """Builds the dataset partition of ``rank``, runs the build, and returns the rows or the error."""
    allocations = [0]
    real_allocate = hot_feature_rows.allocate_preshared

    def counting_allocate(*args: Any, **kwargs: Any) -> torch.Tensor:
        allocations[0] += 1
        return real_allocate(*args, **kwargs)

    real_fill = hot_feature_rows._fill_owned_rows

    def fill(*args: Any, **kwargs: Any) -> None:
        if scenario.get("fill_fails_rank") == rank:
            raise RuntimeError(f"fill failed on purpose, rank {rank}")
        real_fill(*args, **kwargs)

    real_count = hot_feature_rows._count_local_in_degree

    def count(*args: Any, **kwargs: Any) -> Any:
        if scenario.get("local_count_fails_rank") == rank:
            raise ValueError(f"counting failed on purpose, rank {rank}")
        return real_count(*args, **kwargs)

    def disk_backed(_: torch.Tensor) -> bool:
        return scenario.get("disk_backed_rank") == rank

    real_layouts = hot_feature_rows._row_layouts

    def layouts(*args: Any, **kwargs: Any) -> Any:
        result = real_layouts(*args, **kwargs)
        if scenario.get("layout_differs_rank") == rank:
            return {
                node_type: (width + 1, []) for node_type, (width, _) in result.items()
            }
        return result

    def shortfall(_: int) -> Optional[str]:
        if scenario.get("shortfall_rank") == rank:
            return "the probe says the mount is full"
        return None

    def available_memory() -> int:
        if scenario.get("no_memory_rank") == rank:
            return 0
        return 1 << 40

    outcome: dict[str, Any] = {"error": None, "allocations": 0}
    try:
        key = (scenario["heterogeneous"], scenario["range_nodes"])
        if key not in datasets:
            datasets[key] = _partition_dataset(
                rank, "out", scenario["range_nodes"], True, scenario["heterogeneous"]
            )
        dataset = datasets[key]
        if scenario.get("labels_only_rank") == rank:
            # A copy of the partition without node features, so that the shared one is left alone.
            dataset = _partition_dataset(
                rank, "out", scenario["range_nodes"], True, scenario["heterogeneous"]
            )
            dataset.node_features = None
            dataset.node_packed_features = None
        setting = dict(scenario["setting"])
        setting.update(scenario.get("setting_by_rank", {}).get(rank, {}))
        with (
            patch.object(hot_feature_rows, "allocate_preshared", counting_allocate),
            patch.object(hot_feature_rows, "_fill_owned_rows", fill),
            patch.object(hot_feature_rows, "_count_local_in_degree", count),
            patch.object(hot_feature_rows, "is_disk_backed", disk_backed),
            patch.object(hot_feature_rows, "_row_layouts", layouts),
            patch.object(
                hot_feature_rows,
                "_EXCHANGE_CHUNK_BYTES",
                scenario.get("chunk_bytes", 1 << 26),
            ),
            patch.object(hot_feature_rows, "shared_memory_shortfall", shortfall),
            patch.object(hot_feature_rows, "available_memory_bytes", available_memory),
        ):
            hot = build_hot_feature_rows(dataset, setting)
        outcome["hot"] = {
            node_type: (rows.ids.clone(), rows.rows.clone(), rows.rows.is_shared())
            for node_type, rows in hot.items()
        }
        # The rows this rank owns, as its own store serves them, to compare the hot rows with.
        stores = hot_feature_rows._stores_by_type(dataset)
        owned: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for node_type, rows in hot.items():
            owner = hot_feature_rows._node_book(dataset, node_type)[rows.ids]
            positions = torch.nonzero(owner == rank).flatten()
            owned[node_type] = (
                positions,
                stores[node_type].cpu_get(rows.ids[positions]),
            )
        outcome["owned"] = owned
    except Exception as error:
        outcome["error"] = f"{type(error).__name__}: {error}"
    outcome["allocations"] = allocations[0]
    return outcome


def _scenarios_worker(
    rank: int,
    port: int,
    scenarios: dict[str, dict[str, Any]],
    results: Any,
) -> None:
    """Runs every scenario one after another in one process group, which every failure must leave usable."""
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=_NUM_PARTITIONS,
        timeout=datetime.timedelta(seconds=_GROUP_TIMEOUT_SECONDS),
    )
    datasets: dict[tuple[bool, bool], Any] = {}
    for name, scenario in scenarios.items():
        results[(name, rank)] = _run_scenario(rank, scenario, datasets)
        dist.barrier()
    dist.destroy_process_group()


# A chunk of about three rows, so that every owner's rows take several chunks and the last one is partial.
_DEFAULTS: dict[str, Any] = {
    "range_nodes": True,
    "heterogeneous": False,
    "chunk_bytes": 96,
}
_SCENARIOS: dict[str, dict[str, Any]] = {
    "homogeneous_range": {},
    "homogeneous_tensor": {"range_nodes": False},
    "heterogeneous_range": {"heterogeneous": True},
    "heterogeneous_tensor": {"heterogeneous": True, "range_nodes": False},
    "fill_fails": {"fill_fails_rank": 1},
    "shortfall": {"shortfall_rank": 2},
    "no_memory": {"no_memory_rank": 0},
    "count_fails": {"local_count_fails_rank": 1},
    "disk_backed": {"disk_backed_rank": 2},
    "layout_differs": {"layout_differs_rank": 1},
    "settings_differ": {
        "setting_by_rank": {1: {DEFAULT_HOMOGENEOUS_NODE_TYPE: 6}},
    },
    "labels_only": {"labels_only_rank": 1},
    # After every failure above, the group still builds.
    "healthy_after_failures": {},
}
_RESULTS: dict[tuple[str, int], dict[str, Any]] = {}
_SPAWN_ERROR: list[BaseException] = []


def _run(name: str) -> dict[int, dict[str, Any]]:
    """The outcome of a scenario on every rank; all scenarios run together, once."""
    if _SPAWN_ERROR:
        raise _SPAWN_ERROR[0]
    if not _RESULTS:
        scenarios: dict[str, dict[str, Any]] = {}
        for scenario_name, overrides in _SCENARIOS.items():
            scenario = {**_DEFAULTS, **overrides}
            scenario.setdefault("setting", _hot_setting(scenario["heterogeneous"]))
            scenarios[scenario_name] = scenario
        try:
            with mp.Manager() as manager:
                results = manager.dict()
                mp.spawn(
                    _scenarios_worker,
                    args=(get_free_ports(1)[0], scenarios, results),
                    nprocs=_NUM_PARTITIONS,
                )
                _RESULTS.update(dict(results))
        except Exception as error:
            _SPAWN_ERROR.append(error)
            raise
    return {rank: _RESULTS[(name, rank)] for rank in range(_NUM_PARTITIONS)}


def _expected_in_degree(node_type: str, heterogeneous: bool) -> torch.Tensor:
    """Counts the destinations of the edges whose destination type is ``node_type``, over the whole graph."""
    counts = torch.zeros(_NUM_NODES, dtype=torch.int64)
    if heterogeneous:
        for edge_type in _EDGE_TYPES:
            if edge_type[-1] == node_type:
                counts += torch.bincount(_edges(edge_type)[1], minlength=_NUM_NODES)
    else:
        counts += torch.bincount(_edges(None)[1], minlength=_NUM_NODES)
    return counts


def _expected_rows(
    results: dict[int, dict[str, Any]], node_type: str, count: int
) -> torch.Tensor:
    """The served rows of the hot ids, put together from what each rank's own store serves for the ids it owns."""
    rows: Optional[torch.Tensor] = None
    for outcome in results.values():
        positions, owned_rows = outcome["owned"][node_type]
        if rows is None:
            rows = torch.zeros(count, owned_rows.shape[1], dtype=torch.uint8)
        rows[positions] = owned_rows
    assert rows is not None
    return rows


class BuildHotFeatureRowsTest(TestCase):
    def _assert_failed_everywhere(
        self,
        results: dict[int, dict[str, Any]],
        failed_rank: int,
        own_text: str,
    ) -> None:
        """The failed rank raises its own error; every other rank raises one that names the failed rank."""
        for rank, outcome in results.items():
            self.assertIsNotNone(outcome["error"])
            self.assertNotIn("hot", outcome)
            if rank == failed_rank:
                self.assertIn(own_text, outcome["error"])
            else:
                self.assertIn(f"rank {failed_rank}", outcome["error"])

    @parameterized.expand(
        [
            ("homogeneous_range", False, True),
            ("homogeneous_tensor", False, False),
            ("heterogeneous_range", True, True),
            ("heterogeneous_tensor", True, False),
            ("healthy_after_failures", False, True),
        ]
    )
    def test_hot_rows_equal_the_owners_served_rows(
        self, _name: str, heterogeneous: bool, range_nodes: bool
    ) -> None:
        results = _run(_name)
        for outcome in results.values():
            self.assertIsNone(outcome["error"])
        setting = _hot_setting(heterogeneous)
        for node_type, count in setting.items():
            first_ids = results[0]["hot"][node_type][0]
            expected_rows = _expected_rows(results, node_type, first_ids.numel())
            for outcome in results.values():
                ids, rows, is_shared = outcome["hot"][node_type]
                self.assertTrue(torch.equal(ids, first_ids))
                self.assertTrue(torch.equal(ids, ids.sort().values))
                self.assertEqual(ids.numel(), count or _NUM_NODES)
                self.assertTrue(torch.equal(rows, expected_rows))
                self.assertTrue(is_shared)

    def test_selection_follows_in_degree(self) -> None:
        results = _run("heterogeneous_range")
        in_degree = _expected_in_degree(_NODE_A, heterogeneous=True)
        order = sorted(
            range(_NUM_NODES), key=lambda node: (-int(in_degree[node]), node)
        )
        expected = sorted(order[:_HOT_COUNT])
        for outcome in results.values():
            self.assertEqual(outcome["hot"][_NODE_A][0].tolist(), expected)

    def test_one_rank_failing_to_fill_makes_every_rank_raise(self) -> None:
        results = _run("fill_fails")
        self._assert_failed_everywhere(results, 1, "fill failed on purpose")

    def test_shared_memory_shortfall_on_one_rank_raises_everywhere_before_allocating(
        self,
    ) -> None:
        results = _run("shortfall")
        self._assert_failed_everywhere(results, 2, "the mount is full")
        for outcome in results.values():
            self.assertEqual(outcome["allocations"], 0)

    def test_in_degree_memory_shortfall_raises_everywhere(self) -> None:
        results = _run("no_memory")
        self._assert_failed_everywhere(results, 0, "of private memory")

    def test_a_local_failure_of_the_in_degree_counts_raises_everywhere(self) -> None:
        results = _run("count_fails")
        self._assert_failed_everywhere(results, 1, "counting failed on purpose")

    def test_rows_placed_on_disk_raise_everywhere(self) -> None:
        results = _run("disk_backed")
        self._assert_failed_everywhere(results, 2, "placed on disk")

    def test_different_row_layouts_raise_everywhere(self) -> None:
        results = _run("layout_differs")
        for outcome in results.values():
            self.assertIsNotNone(outcome["error"])
            self.assertIn("layout", outcome["error"])

    def test_different_settings_raise_everywhere(self) -> None:
        results = _run("settings_differ")
        for outcome in results.values():
            self.assertIsNotNone(outcome["error"])
            self.assertIn("disagree", outcome["error"])

    def test_type_without_features_raises_everywhere(self) -> None:
        results = _run("labels_only")
        self._assert_failed_everywhere(results, 1, "no node feature or packed")


_STEPS = [
    "_check_request",
    "_count_local_in_degree",
    "all_reduce_in_degree",
    "_select",
    "_check_shared_memory",
    "_allocate_and_fill",
    "_exchange_rows",
]
_TYPE = "item"


class _Peer:
    """Scripted behavior of the second rank at each outcome collective."""

    def __init__(
        self,
        failing_call: Optional[int],
        world_size: int = 2,
        differing_call: Optional[int] = None,
    ) -> None:
        self.failing_call = failing_call
        self.differing_call = differing_call
        self.world_size = world_size
        self.calls = 0

    def all_gather_object(self, gathered: list[Any], own: Any) -> None:
        self.calls += 1
        gathered[0] = own
        for rank in range(1, self.world_size):
            if self.calls == self.failing_call:
                gathered[rank] = ("RuntimeError: peer broke", None)
            elif self.calls == self.differing_call:
                gathered[rank] = (None, "a different payload")
            else:
                gathered[rank] = (None, own[1])


class OutcomeOrderingTest(TestCase):
    """The outcome collective runs once per step on every path, before any rank raises."""

    def _patches(self, peer: _Peer) -> tuple[dict[str, MagicMock], list[Any]]:
        hot_ids = torch.tensor([1, 2, 3])
        hot = {
            _TYPE: HotFeatureRows(
                ids=hot_ids, rows=torch.zeros(3, 4, dtype=torch.uint8)
            )
        }
        mocks: dict[str, MagicMock] = {
            "_check_request": MagicMock(
                return_value=({_TYPE: MagicMock()}, {_TYPE: 10})
            ),
            "_count_local_in_degree": MagicMock(),
            "all_reduce_in_degree": MagicMock(
                return_value={_TYPE: torch.ones(10, dtype=torch.int32)}
            ),
            "_select": MagicMock(return_value=({_TYPE: hot_ids}, {_TYPE: 0.5})),
            "_check_shared_memory": MagicMock(return_value=None),
            "_allocate_and_fill": MagicMock(return_value=MagicMock(hot_rows=hot)),
            "_exchange_rows": MagicMock(return_value=None),
        }
        patchers: list[Any] = [
            patch.object(hot_feature_rows, name, mock) for name, mock in mocks.items()
        ]
        patchers.append(
            patch.object(dist, "all_gather_object", side_effect=peer.all_gather_object)
        )
        patchers.append(patch.object(dist, "get_world_size", return_value=2))
        patchers.append(patch.object(dist, "get_rank", return_value=0))
        return mocks, patchers

    def _run(self, peer: _Peer, failing_step: Optional[int] = None, error: Any = None):
        mocks, patchers = self._patches(peer)
        if failing_step is not None:
            mocks[_STEPS[failing_step]].side_effect = error
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        try:
            result: Any = build_hot_feature_rows(MagicMock(), {_TYPE: 3})
            raised: Optional[BaseException] = None
        except Exception as caught:
            result, raised = None, caught
        return mocks, result, raised

    def test_healthy_run_gathers_once_per_step(self) -> None:
        peer = _Peer(failing_call=None)
        mocks, result, raised = self._run(peer)
        self.assertIsNone(raised)
        self.assertEqual(peer.calls, len(_STEPS))
        self.assertEqual(list(result), [_TYPE])

    @parameterized.expand([(index, step) for index, step in enumerate(_STEPS)])
    def test_a_local_failure_is_raised_after_exactly_one_gather_of_its_step(
        self, index: int, _step: str
    ) -> None:
        peer = _Peer(failing_call=None)
        local_error = ValueError("local failure")
        mocks, _, raised = self._run(peer, index, local_error)
        self.assertIs(raised, local_error)
        self.assertEqual(peer.calls, index + 1)
        for later in _STEPS[index + 1 :]:
            mocks[later].assert_not_called()

    @parameterized.expand([(index, step) for index, step in enumerate(_STEPS)])
    def test_a_healthy_rank_raises_after_its_own_step_when_a_peer_failed(
        self, index: int, _step: str
    ) -> None:
        peer = _Peer(failing_call=index + 1)
        mocks, _, raised = self._run(peer)
        self.assertIsInstance(raised, RuntimeError)
        self.assertIn("rank 1", str(raised))
        self.assertEqual(peer.calls, index + 1)
        mocks[_STEPS[index]].assert_called_once()
        for later in _STEPS[index + 1 :]:
            mocks[later].assert_not_called()

    def test_a_failing_collective_does_not_hide_the_local_error(self) -> None:
        collective_error = RuntimeError("gather broke")
        local_error = ValueError("local failure")
        mocks, patchers = self._patches(_Peer(failing_call=None))
        mocks["_check_request"].side_effect = local_error
        patchers[-3] = patch.object(
            dist, "all_gather_object", side_effect=collective_error
        )
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        with self.assertRaises(ValueError) as context:
            build_hot_feature_rows(MagicMock(), {_TYPE: 3})
        self.assertIs(context.exception, local_error)
        self.assertIs(context.exception.__cause__, collective_error)

    def test_a_failing_collective_without_a_local_error_propagates(self) -> None:
        collective_error = RuntimeError("gather broke")
        with (
            patch.object(dist, "get_world_size", return_value=2),
            patch.object(dist, "all_gather_object", side_effect=collective_error),
        ):
            with self.assertRaises(RuntimeError) as context:
                agree_on_outcome("step", None)
        self.assertIs(context.exception, collective_error)

    def test_ranks_that_own_different_row_counts_raise_after_the_allocation(
        self,
    ) -> None:
        peer = _Peer(
            failing_call=None, differing_call=_STEPS.index("_allocate_and_fill") + 1
        )
        mocks, _, raised = self._run(peer)
        self.assertIsInstance(raised, RuntimeError)
        self.assertIn("disagree", str(raised))
        mocks["_exchange_rows"].assert_not_called()

    def test_types_kept_whole_need_no_in_degree(self) -> None:
        peer = _Peer(failing_call=None)
        mocks, patchers = self._patches(peer)
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        result = build_hot_feature_rows(MagicMock(), {_TYPE: None})
        self.assertEqual(list(result), [_TYPE])
        mocks["_count_local_in_degree"].assert_not_called()
        mocks["all_reduce_in_degree"].assert_not_called()
        self.assertEqual(peer.calls, len(_STEPS) - 2)

    def test_one_rank_builds_nothing(self) -> None:
        peer = _Peer(failing_call=None)
        mocks, patchers = self._patches(peer)
        patchers.append(patch.object(dist, "get_world_size", return_value=1))
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.assertEqual(build_hot_feature_rows(MagicMock(), {_TYPE: 3}), {})
        mocks["_check_request"].assert_not_called()
        self.assertEqual(peer.calls, 0)

    def test_the_message_names_the_setting_and_the_step(self) -> None:
        peer = _Peer(failing_call=1)
        _, _, raised = self._run(peer)
        assert raised is not None
        self.assertIn(HOT_FEATURE_ROWS_ENV, str(raised))


class SharedMemoryCheckTest(TestCase):
    def _store(self) -> MagicMock:
        store = MagicMock()
        store.served_columns.return_value = ([], 8)
        return store

    def test_the_container_memory_limit_is_checked_as_well_as_dev_shm(self) -> None:
        hot_ids = {_TYPE: torch.arange(100)}
        with (
            patch.object(
                hot_feature_rows, "shared_memory_shortfall", return_value=None
            ),
            patch.object(hot_feature_rows, "available_memory_bytes", return_value=10),
        ):
            with self.assertRaises(RuntimeError):
                _check_shared_memory(hot_ids, {_TYPE: self._store()})
        with (
            patch.object(
                hot_feature_rows, "shared_memory_shortfall", return_value=None
            ),
            patch.object(
                hot_feature_rows, "available_memory_bytes", return_value=1 << 40
            ),
        ):
            _check_shared_memory(hot_ids, {_TYPE: self._store()})

    def test_the_container_memory_check_keeps_the_headroom_reserve(self) -> None:
        # 100 ids of 16 bytes each need 1600 bytes; 1700 are available, but a reserve of 200 leaves too little.
        hot_ids = {_TYPE: torch.arange(100)}
        for reserve, should_raise in [(200, True), (50, False)]:
            with (
                patch.object(
                    hot_feature_rows, "shared_memory_shortfall", return_value=None
                ),
                patch.object(
                    hot_feature_rows, "available_memory_bytes", return_value=1700
                ),
                patch.object(
                    hot_feature_rows,
                    "random_access_headroom_reserve_bytes",
                    return_value=reserve,
                ),
            ):
                if should_raise:
                    with self.assertRaises(RuntimeError):
                        _check_shared_memory(hot_ids, {_TYPE: self._store()})
                else:
                    _check_shared_memory(hot_ids, {_TYPE: self._store()})

    def test_a_dev_shm_shortfall_raises(self) -> None:
        with (
            patch.object(
                hot_feature_rows, "shared_memory_shortfall", return_value="full"
            ),
            patch.object(
                hot_feature_rows, "available_memory_bytes", return_value=1 << 40
            ),
        ):
            with self.assertRaises(RuntimeError):
                _check_shared_memory({_TYPE: torch.arange(100)}, {_TYPE: self._store()})


class PrivateMemoryCheckTest(TestCase):
    def _in_degree_types(self, requested: dict[str, Optional[int]]) -> list[str]:
        """The node types ``_check_request`` charges the in-degree for, with 1000 nodes of each requested type."""
        store = MagicMock()
        store.has_features = True
        dataset = MagicMock()
        dataset.partition_idx = 0
        dataset.num_partitions = 1
        charged: list[str] = []

        def record(node_counts: dict[str, int], node_types: list[str]) -> int:
            charged.extend(node_types)
            return 0

        with (
            patch.object(dist, "get_rank", return_value=0),
            patch.object(dist, "get_world_size", return_value=1),
            patch.object(
                hot_feature_rows,
                "_stores_by_type",
                return_value={name: store for name in requested},
            ),
            patch.object(hot_feature_rows, "_node_book", return_value=None),
            patch.object(hot_feature_rows, "get_total_ids", return_value=1000),
            patch.object(
                hot_feature_rows, "available_memory_bytes", return_value=1 << 40
            ),
            patch.object(hot_feature_rows, "in_degree_bytes", side_effect=record),
        ):
            _check_request(dataset, requested)
        return charged

    def test_types_kept_whole_are_not_charged_for_the_in_degree(self) -> None:
        self.assertEqual(
            self._in_degree_types({"item": None, "category": 5}), ["category"]
        )

    def test_no_in_degree_is_charged_when_no_type_has_a_count(self) -> None:
        self.assertEqual(self._in_degree_types({"item": None}), [])


def _build_dataset_worker(
    rank: int, port: int, task_config_uri: Any, results: Any
) -> None:
    """Runs the real build_dataset on two ranks with the setting on, and checks this rank's rows against its store."""
    # The test graph is tiny, so the container headroom reserve would only make the check depend on the machine.
    os.environ["GIGL_RANDOM_ACCESS_HEADROOM_RESERVE_BYTES"] = "0"
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=300),
    )
    outcome: dict[str, Any] = {"error": None}
    try:
        with patch.dict(
            os.environ, {HOT_FEATURE_ROWS_ENV: f"{DEFAULT_HOMOGENEOUS_NODE_TYPE}=40"}
        ):
            dataset = build_dataset_from_task_config_uri(
                task_config_uri,
                is_inference=True,
                _tfrecord_uri_pattern=".*data.tfrecord$",
            )
        hot = dataset.hot_feature_rows
        assert hot is not None
        rows = hot[DEFAULT_HOMOGENEOUS_NODE_TYPE]
        stores = hot_feature_rows._stores_by_type(dataset)
        book = hot_feature_rows._node_book(dataset, DEFAULT_HOMOGENEOUS_NODE_TYPE)
        owned = torch.nonzero(book[rows.ids] == rank).flatten()
        outcome["own_rows_match_the_store"] = bool(
            torch.equal(
                rows.rows[owned],
                stores[DEFAULT_HOMOGENEOUS_NODE_TYPE].cpu_get(rows.ids[owned]),
            )
        )
        outcome["owned"] = owned.numel()
        outcome["count"] = rows.ids.numel()
        outcome["digest"] = hot_feature_rows.hot_ids_digest(rows.ids)
        outcome["rows_digest"] = hashlib.sha256(rows.rows.numpy().tobytes()).hexdigest()
        outcome["shared"] = bool(rows.ids.is_shared() and rows.rows.is_shared())
        outcome["group_alive"] = dist.is_initialized()
    except Exception as error:
        outcome["error"] = f"{type(error).__name__}: {error}"
    results[rank] = outcome
    if dist.is_initialized():
        dist.destroy_process_group()


class RealBuildDatasetTest(TestCase):
    def test_build_dataset_keeps_the_owners_served_rows_on_every_rank(self) -> None:
        task_config_uri = get_mocked_dataset_artifact_metadata()[
            CORA_USER_DEFINED_NODE_ANCHOR_MOCKED_DATASET_INFO.name
        ].frozen_gbml_config_uri
        port = get_free_ports(1)[0]
        with mp.Manager() as manager:
            results = manager.dict()
            mp.spawn(
                _build_dataset_worker, args=(port, task_config_uri, results), nprocs=2
            )
            outcomes = dict(results)
        for outcome in outcomes.values():
            self.assertIsNone(outcome["error"])
            self.assertTrue(outcome["own_rows_match_the_store"])
            self.assertTrue(outcome["shared"])
            # The caller created the group, so build_dataset leaves it alive.
            self.assertTrue(outcome["group_alive"])
            self.assertEqual(outcome["count"], 40)
        self.assertGreater(outcomes[0]["owned"] + outcomes[1]["owned"], 0)
        self.assertEqual(outcomes[0]["owned"] + outcomes[1]["owned"], 40)
        # Every rank holds the same ids and the same bytes, so every row equals its owner's served row.
        self.assertEqual(outcomes[0]["digest"], outcomes[1]["digest"])
        self.assertEqual(outcomes[0]["rows_digest"], outcomes[1]["rows_digest"])


if __name__ == "__main__":
    absltest.main()
