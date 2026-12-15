"""Tests for parsing and validating the hot feature rows setting and its use in `build_dataset`."""

import datetime
import os
from typing import Any
from unittest import mock

import torch.distributed as dist
import torch.multiprocessing as mp
from absl.testing import absltest
from parameterized import parameterized

from gigl.common.data.load_torch_tensors import SerializedGraphMetadata
from gigl.common.data.loader_types import SerializedTFRecordInfo
from gigl.distributed import dataset_factory
from gigl.distributed.constants import HOT_FEATURE_ROWS_ENV, resolve_hot_feature_rows
from gigl.distributed.dataset_factory import _validated_hot_feature_rows
from gigl.distributed.graph_store import storage_utils
from gigl.distributed.utils import get_free_ports
from gigl.src.common.types.graph_data import NodeType
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE
from tests.test_assets.test_case import TestCase


class HotFeatureRowsSettingTest(TestCase):
    def test_unset_and_empty_are_off(self) -> None:
        with mock.patch.dict(os.environ, clear=False) as environment:
            environment.pop(HOT_FEATURE_ROWS_ENV, None)
            self.assertEqual(resolve_hot_feature_rows(), {})
        for value in ["", " , "]:
            with mock.patch.dict(os.environ, {HOT_FEATURE_ROWS_ENV: value}):
                self.assertEqual(resolve_hot_feature_rows(), {})

    def test_counts_and_all(self) -> None:
        with mock.patch.dict(
            os.environ, {HOT_FEATURE_ROWS_ENV: "item=1000000, category=ALL"}
        ):
            result = resolve_hot_feature_rows()
        self.assertEqual(result, {"item": 1000000, "category": None})
        self.assertEqual(list(result), ["item", "category"])

    @parameterized.expand(
        [
            ("no_equals", "item"),
            ("no_name", "=5"),
            ("no_count", "item="),
            ("zero", "item=0"),
            ("negative", "item=-1"),
            ("not_a_number", "item=x"),
            ("duplicate", "item=1,item=2"),
            ("underscore", "item=1_0"),
            ("plus_sign", "item=+5"),
        ]
    )
    def test_invalid_values_raise(self, _name: str, value: str) -> None:
        with mock.patch.dict(os.environ, {HOT_FEATURE_ROWS_ENV: value}):
            with self.assertRaises(ValueError):
                resolve_hot_feature_rows()


def _metadata(heterogeneous: bool = True) -> SerializedGraphMetadata:
    if heterogeneous:
        return SerializedGraphMetadata(
            node_entity_info={
                NodeType("item"): mock.Mock(),
                NodeType("category"): mock.Mock(),
            },
            edge_entity_info={},
        )
    return SerializedGraphMetadata(
        node_entity_info=mock.Mock(
            spec=SerializedTFRecordInfo, feature_keys=["feat"], packed_feature_key=None
        ),
        edge_entity_info=mock.Mock(),
    )


class ValidatedHotFeatureRowsTest(TestCase):
    def setUp(self) -> None:
        super().setUp()
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{get_free_ports(1)[0]}",
            rank=0,
            world_size=1,
        )

    def tearDown(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()
        super().tearDown()

    def _validate(self, value: str, heterogeneous: bool = True) -> Any:
        with mock.patch.dict(os.environ, {HOT_FEATURE_ROWS_ENV: value}):
            return _validated_hot_feature_rows(_metadata(heterogeneous), False)

    def test_unset_is_off(self) -> None:
        with mock.patch.dict(os.environ, clear=False) as environment:
            environment.pop(HOT_FEATURE_ROWS_ENV, None)
            with mock.patch.object(dist, "all_gather_object") as gather:
                self.assertEqual(_validated_hot_feature_rows(_metadata(), False), {})
        gather.assert_not_called()

    def test_setting_off_reads_no_metadata(self) -> None:
        metadata = mock.Mock(spec=[])
        with mock.patch.dict(os.environ, clear=False) as environment:
            environment.pop(HOT_FEATURE_ROWS_ENV, None)
            self.assertEqual(_validated_hot_feature_rows(metadata, False), {})
        self.assertEqual(metadata.mock_calls, [])

    def test_valid_setting(self) -> None:
        self.assertEqual(
            self._validate("item=5, category=all"), {"item": 5, "category": None}
        )

    def test_unknown_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            self._validate("tag=5")

    def test_type_without_node_features_raises(self) -> None:
        metadata = SerializedGraphMetadata(
            node_entity_info={
                NodeType("item"): mock.Mock(
                    feature_keys=["f"], packed_feature_key=None
                ),
                NodeType("category"): mock.Mock(
                    feature_keys=[], packed_feature_key=None
                ),
            },
            edge_entity_info={},
        )
        with mock.patch.dict(os.environ, {HOT_FEATURE_ROWS_ENV: "category=5"}):
            with self.assertRaises(ValueError):
                _validated_hot_feature_rows(metadata, False)
        with mock.patch.dict(os.environ, {HOT_FEATURE_ROWS_ENV: "item=5"}):
            self.assertEqual(_validated_hot_feature_rows(metadata, False), {"item": 5})

    def test_homogeneous_accepts_only_the_default_type(self) -> None:
        self.assertEqual(
            self._validate(f"{DEFAULT_HOMOGENEOUS_NODE_TYPE}=5", heterogeneous=False),
            {DEFAULT_HOMOGENEOUS_NODE_TYPE: 5},
        )
        with self.assertRaises(ValueError):
            self._validate("item=5", heterogeneous=False)

    def test_distributed_context_without_group_raises(self) -> None:
        dist.destroy_process_group()
        with mock.patch.dict(os.environ, {HOT_FEATURE_ROWS_ENV: "item=5"}):
            with self.assertRaises(ValueError):
                _validated_hot_feature_rows(_metadata(), True)


def _mismatch_worker(rank: int, port: int, results: Any) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    value = "item=5" if rank == 0 else "item=6"
    try:
        with mock.patch.dict(os.environ, {HOT_FEATURE_ROWS_ENV: value}):
            _validated_hot_feature_rows(_metadata(), False)
        results[rank] = "no error"
    except Exception as error:
        results[rank] = type(error).__name__
    dist.destroy_process_group()


class SettingMismatchAcrossRanksTest(TestCase):
    def test_different_settings_raise_on_every_rank(self) -> None:
        with mp.Manager() as manager:
            results = manager.dict()
            mp.spawn(_mismatch_worker, args=(get_free_ports(1)[0], results), nprocs=2)
            self.assertEqual(dict(results), {0: "RuntimeError", 1: "RuntimeError"})


class BuildStorageDatasetGuardTest(TestCase):
    def test_storage_nodes_reject_the_setting(self) -> None:
        with (
            mock.patch.dict(os.environ, {HOT_FEATURE_ROWS_ENV: "item=5"}),
            mock.patch.object(storage_utils, "build_dataset") as build,
            mock.patch.object(
                storage_utils.GbmlConfigPbWrapper,
                "get_gbml_config_pb_wrapper_from_uri",
            ) as load_config,
        ):
            with self.assertRaises(ValueError):
                storage_utils.build_storage_dataset(mock.Mock(), "out")
        build.assert_not_called()
        load_config.assert_not_called()


class _FakeGroup:
    """Stands in for the torch.distributed calls of build_dataset and records them in order."""

    def __init__(self) -> None:
        self.calls = mock.Mock()
        self.initialized = False
        self.gather = mock.Mock()

    def patches(self) -> list[Any]:
        def init_process_group(**_: Any) -> None:
            self.initialized = True
            self.calls.init_process_group()

        def destroy_process_group() -> None:
            self.initialized = False
            self.calls.destroy_process_group()

        fake_manager = mock.MagicMock()
        fake_manager.dict.return_value = {"dataset": mock.Mock()}
        return [
            mock.patch.object(
                dataset_factory.torch.distributed,
                "is_initialized",
                side_effect=lambda: self.initialized,
            ),
            mock.patch.object(
                dataset_factory.torch.distributed,
                "init_process_group",
                side_effect=init_process_group,
            ),
            mock.patch.object(
                dataset_factory.torch.distributed,
                "destroy_process_group",
                side_effect=destroy_process_group,
            ),
            mock.patch.object(
                dataset_factory.torch.distributed, "get_world_size", return_value=2
            ),
            mock.patch.object(
                dataset_factory.torch.distributed, "get_rank", return_value=0
            ),
            mock.patch.object(
                dataset_factory.torch.distributed, "all_gather_object", self.gather
            ),
            mock.patch.object(
                dataset_factory, "get_internal_ip_from_master_node", return_value="ip"
            ),
            mock.patch.object(
                dataset_factory,
                "get_free_ports_from_master_node",
                return_value=[1, 2],
            ),
            mock.patch.object(dataset_factory.mp, "Manager", return_value=fake_manager),
            mock.patch.object(
                dataset_factory.mp,
                "spawn",
                side_effect=lambda **_: self.calls.spawn(),
            ),
            mock.patch.object(
                dataset_factory,
                "_exclude_edge_types",
                side_effect=lambda **kwargs: (
                    kwargs["serialized_graph_metadata"],
                    None,
                ),
            ),
        ]


class BuildDatasetHotRowsOrderingTest(TestCase):
    def _run(self, hot_setting: dict[str, Any], build_error: Any = None) -> _FakeGroup:
        group = _FakeGroup()
        patches = group.patches()
        build = mock.Mock(side_effect=build_error, return_value={"item": mock.Mock()})
        group.calls.attach_mock(build, "build_hot_feature_rows")
        patches.append(
            mock.patch.object(dataset_factory, "build_hot_feature_rows", build)
        )
        patches.append(
            mock.patch.object(
                dataset_factory,
                "_validated_hot_feature_rows",
                return_value=hot_setting,
            )
        )
        with mock.patch.dict(os.environ, clear=False) as environment:
            environment.pop(HOT_FEATURE_ROWS_ENV, None)
            for patcher in patches:
                patcher.start()
                self.addCleanup(patcher.stop)
            try:
                dataset_factory.build_dataset(_metadata(), "out")
            except Exception as error:
                if build_error is None or error is not build_error:
                    raise
        return group

    def _names(self, group: _FakeGroup) -> list[str]:
        return [call[0] for call in group.calls.mock_calls]

    def test_group_is_still_destroyed_before_the_build_when_off(self) -> None:
        group = self._run({})
        self.assertEqual(
            self._names(group),
            ["init_process_group", "destroy_process_group", "spawn"],
        )

    def test_no_outcome_exchange_is_issued_when_off(self) -> None:
        group = _FakeGroup()
        patches = group.patches()
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        with mock.patch.dict(os.environ, clear=False) as environment:
            environment.pop(HOT_FEATURE_ROWS_ENV, None)
            dataset_factory.build_dataset(_metadata(), "out")
        group.gather.assert_not_called()
        self.assertEqual(
            self._names(group),
            ["init_process_group", "destroy_process_group", "spawn"],
        )

    def test_a_build_that_returns_nothing_leaves_the_dataset_without_hot_rows(
        self,
    ) -> None:
        group = _FakeGroup()
        patches = group.patches()
        patches.append(
            mock.patch.object(
                dataset_factory, "build_hot_feature_rows", return_value={}
            )
        )
        patches.append(
            mock.patch.object(
                dataset_factory,
                "_validated_hot_feature_rows",
                return_value={"item": 5},
            )
        )
        with mock.patch.dict(os.environ, clear=False) as environment:
            environment.pop(HOT_FEATURE_ROWS_ENV, None)
            for patcher in patches:
                patcher.start()
                self.addCleanup(patcher.stop)
            dataset = dataset_factory.build_dataset(_metadata(), "out")
        self.assertNotIn("hot_feature_rows", vars(dataset))

    def test_group_is_destroyed_after_the_build_when_on(self) -> None:
        group = self._run({"item": 5})
        self.assertEqual(
            self._names(group),
            [
                "init_process_group",
                "spawn",
                "build_hot_feature_rows",
                "destroy_process_group",
            ],
        )

    def test_group_is_destroyed_when_the_build_raises(self) -> None:
        group = self._run({"item": 5}, build_error=RuntimeError("peer failed"))
        self.assertEqual(
            self._names(group),
            [
                "init_process_group",
                "spawn",
                "build_hot_feature_rows",
                "destroy_process_group",
            ],
        )


if __name__ == "__main__":
    absltest.main()
