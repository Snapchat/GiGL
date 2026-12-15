"""Tests for choosing the cached node feature rows, checking the request, and carrying the rows through IPC."""

from multiprocessing.reduction import ForkingPickler
from typing import Any
from unittest import mock

import torch
import torch.distributed as dist
from absl.testing import absltest
from parameterized import parameterized

from gigl.common.data.load_torch_tensors import SerializedGraphMetadata
from gigl.common.data.loader_types import SerializedTFRecordInfo
from gigl.distributed.dataset_factory import _check_num_cached_node_feature_rows
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.utils import get_free_ports
from gigl.distributed.utils.feature_cache import (
    _select_top_ids,
    build_cached_node_features,
)
from gigl.distributed.utils.fused_feature import CachedFeatureRows, _find_cached_rows
from gigl.src.common.types.graph_data import NodeType
from tests.test_assets.test_case import TestCase


class SelectTopIdsTest(TestCase):
    def test_ties_go_to_the_lower_id(self) -> None:
        in_degree = torch.tensor([5, 1, 5, 3, 3, 0], dtype=torch.int32)
        self.assertEqual(_select_top_ids(in_degree, 2).tolist(), [0, 2])
        self.assertEqual(_select_top_ids(in_degree, 3).tolist(), [0, 2, 3])
        self.assertEqual(_select_top_ids(in_degree, 4).tolist(), [0, 2, 3, 4])

    def test_a_count_above_the_node_count_keeps_every_node(self) -> None:
        in_degree = torch.tensor([2, 7, 1], dtype=torch.int32)
        selected = _select_top_ids(in_degree, 99)
        self.assertEqual(selected.tolist(), [0, 1, 2])
        self.assertEqual(selected.dtype, torch.int64)

    def test_matches_a_full_sort_with_many_ties(self) -> None:
        generator = torch.Generator().manual_seed(0)
        in_degree = torch.randint(
            0, 20, (1000,), generator=generator, dtype=torch.int32
        )
        for count in (1, 17, 250, 999):
            order = sorted(range(1000), key=lambda node: (-int(in_degree[node]), node))
            self.assertEqual(
                _select_top_ids(in_degree, count).tolist(), sorted(order[:count])
            )


class FindCachedRowsTest(TestCase):
    def test_only_cached_candidates_are_found(self) -> None:
        positions, cached_index = _find_cached_rows(
            torch.tensor([2, 5, 9]),
            torch.tensor([9, 1, 5, 2, 10]),
            torch.tensor([True, True, False, True, True]),
        )
        self.assertEqual(positions.tolist(), [0, 3])
        self.assertEqual(cached_index.tolist(), [2, 0])


def _metadata(heterogeneous: bool) -> SerializedGraphMetadata:
    with_features = mock.Mock(
        spec=SerializedTFRecordInfo, feature_keys=["f"], packed_feature_key=None
    )
    if not heterogeneous:
        return SerializedGraphMetadata(
            node_entity_info=with_features, edge_entity_info={}
        )
    without_features = mock.Mock(
        spec=SerializedTFRecordInfo, feature_keys=[], packed_feature_key=None
    )
    return SerializedGraphMetadata(
        node_entity_info={
            NodeType("item"): with_features,
            NodeType("category"): without_features,
        },
        edge_entity_info={},
    )


class CheckNumCachedNodeFeatureRowsTest(TestCase):
    @parameterized.expand(
        [("homogeneous", False, 5), ("heterogeneous", True, {NodeType("item"): 5})]
    )
    def test_valid_requests_pass(
        self, _name: str, heterogeneous: bool, num_rows: Any
    ) -> None:
        _check_num_cached_node_feature_rows(_metadata(heterogeneous), num_rows)

    @parameterized.expand(
        [
            ("dict_for_homogeneous", False, {NodeType("item"): 5}),
            ("int_for_heterogeneous", True, 5),
            ("unknown_type", True, {NodeType("tag"): 5}),
            ("type_without_features", True, {NodeType("category"): 5}),
            ("count_below_one", True, {NodeType("item"): 0}),
            ("homogeneous_count_below_one", False, 0),
        ]
    )
    def test_invalid_requests_raise(
        self, _name: str, heterogeneous: bool, num_rows: Any
    ) -> None:
        with self.assertRaises(ValueError):
            _check_num_cached_node_feature_rows(_metadata(heterogeneous), num_rows)


class OneRankTest(TestCase):
    def test_one_rank_caches_nothing(self) -> None:
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{get_free_ports(1)[0]}",
            rank=0,
            world_size=1,
        )
        try:
            self.assertIsNone(build_cached_node_features(mock.Mock(), 5))
        finally:
            dist.destroy_process_group()


class DistDatasetIpcTest(TestCase):
    @parameterized.expand([("homogeneous", False), ("heterogeneous", True)])
    def test_cached_rows_survive_the_ipc_handle(
        self, _name: str, heterogeneous: bool
    ) -> None:
        dataset = DistDataset(rank=0, world_size=1, edge_dir="out")
        cached = CachedFeatureRows(
            ids=torch.tensor([2, 5, 9]),
            rows=torch.arange(12, dtype=torch.uint8).reshape(3, 4),
        )
        dataset.cached_node_features = (
            {NodeType("item"): cached} if heterogeneous else cached
        )
        rebuilt = ForkingPickler.loads(
            ForkingPickler.dumps(dataset)
        ).cached_node_features
        if heterogeneous:
            assert isinstance(rebuilt, dict)
            rebuilt = rebuilt[NodeType("item")]
        assert isinstance(rebuilt, CachedFeatureRows)
        self.assertTrue(torch.equal(rebuilt.ids, cached.ids))
        self.assertTrue(torch.equal(rebuilt.rows, cached.rows))
        self.assertTrue(rebuilt.ids.is_shared())
        self.assertTrue(rebuilt.rows.is_shared())

    def test_a_dataset_without_a_cache_round_trips_with_none(self) -> None:
        dataset = DistDataset(rank=0, world_size=1, edge_dir="out")
        rebuilt = ForkingPickler.loads(ForkingPickler.dumps(dataset))
        self.assertIsNone(rebuilt.cached_node_features)


if __name__ == "__main__":
    absltest.main()
