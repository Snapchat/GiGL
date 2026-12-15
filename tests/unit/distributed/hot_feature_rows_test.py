from multiprocessing.reduction import ForkingPickler
from unittest.mock import patch

import torch
from absl.testing import absltest

from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.utils import hot_feature_rows
from gigl.distributed.utils.hot_feature_rows import (
    HotFeatureRows,
    edge_share_of_hot_ids,
    find_hot_rows,
    hot_ids_digest,
    select_hot_ids,
)
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE
from tests.test_assets.test_case import TestCase


class SelectHotIdsTest(TestCase):
    def test_top_k_with_ties_takes_lower_ids(self) -> None:
        in_degree = torch.tensor([5, 1, 5, 3, 3, 0], dtype=torch.int32)
        self.assertEqual(select_hot_ids(in_degree, 3).tolist(), [0, 2, 3])
        self.assertEqual(select_hot_ids(in_degree, 2).tolist(), [0, 2])
        self.assertEqual(select_hot_ids(in_degree, 4).tolist(), [0, 2, 3, 4])

    def test_all_ties(self) -> None:
        in_degree = torch.zeros(10, dtype=torch.int32)
        self.assertEqual(select_hot_ids(in_degree, 4).tolist(), [0, 1, 2, 3])

    def test_all_and_oversized_count(self) -> None:
        in_degree = torch.tensor([2, 7, 1], dtype=torch.int32)
        self.assertEqual(select_hot_ids(in_degree, None).tolist(), [0, 1, 2])
        self.assertEqual(select_hot_ids(in_degree, 3).tolist(), [0, 1, 2])
        self.assertEqual(select_hot_ids(in_degree, 99).tolist(), [0, 1, 2])
        self.assertEqual(select_hot_ids(in_degree, None).dtype, torch.int64)

    def test_chunked_selection_matches_a_full_sort(self) -> None:
        generator = torch.Generator().manual_seed(0)
        in_degree = torch.randint(
            0, 20, (1000,), generator=generator, dtype=torch.int32
        )
        for count in (1, 17, 250, 999):
            order = sorted(range(1000), key=lambda node: (-int(in_degree[node]), node))
            expected = sorted(order[:count])
            with patch.object(hot_feature_rows, "_SELECTION_CHUNK", 64):
                self.assertEqual(select_hot_ids(in_degree, count).tolist(), expected)


class SelectHotIdsTiesTest(TestCase):
    def test_many_ties_at_the_threshold_across_chunk_boundaries(self) -> None:
        # 5 nodes above the threshold, then 995 nodes tied at it: the lowest tied ids fill the rest of the count.
        in_degree = torch.ones(1000, dtype=torch.int32)
        in_degree[[3, 400, 401, 750, 999]] = 9
        for chunk in (7, 64, 1000):
            with patch.object(hot_feature_rows, "_SELECTION_CHUNK", chunk):
                selected = select_hot_ids(in_degree, 300)
            tied = [node for node in range(1000) if node not in (3, 400, 401, 750, 999)]
            expected = sorted([3, 400, 401, 750, 999] + tied[:295])
            self.assertEqual(selected.tolist(), expected)
            self.assertEqual(selected.dtype, torch.int64)

    def test_threshold_at_the_extreme_values(self) -> None:
        in_degree = torch.tensor([0, 2**31 - 1, 2**31 - 1, 0], dtype=torch.int32)
        self.assertEqual(select_hot_ids(in_degree, 1).tolist(), [1])
        self.assertEqual(select_hot_ids(in_degree, 3).tolist(), [0, 1, 2])


class SelectHotIdsValidationTest(TestCase):
    def test_count_below_one_raises(self) -> None:
        for count in (0, -1):
            with self.assertRaises(ValueError):
                select_hot_ids(torch.tensor([1, 2, 3]), count)


class HotIdsDigestTest(TestCase):
    def test_non_int64_ids_raise(self) -> None:
        with self.assertRaises(ValueError):
            hot_ids_digest(torch.tensor([1, 5, 9], dtype=torch.int32))

    def test_equal_ids_have_equal_digests(self) -> None:
        self.assertEqual(
            hot_ids_digest(torch.tensor([1, 5, 9])),
            hot_ids_digest(torch.tensor([1, 5, 9])),
        )

    def test_a_changed_id_changes_the_digest(self) -> None:
        self.assertNotEqual(
            hot_ids_digest(torch.tensor([1, 5, 9])),
            hot_ids_digest(torch.tensor([1, 5, 10])),
        )


class FindHotRowsTest(TestCase):
    def test_hits_are_candidate_ids_in_hot_ids(self) -> None:
        hot_ids = torch.tensor([2, 5, 9])
        ids = torch.tensor([9, 1, 5, 5, 2, 7])
        positions, hot_index = find_hot_rows(
            hot_ids, ids, torch.ones(6, dtype=torch.bool)
        )
        self.assertEqual(positions.tolist(), [0, 2, 3, 4])
        self.assertEqual(hot_index.tolist(), [2, 1, 1, 0])

    def test_non_candidates_are_never_hits(self) -> None:
        hot_ids = torch.tensor([2, 5, 9])
        ids = torch.tensor([9, 1, 5, 5, 2, 7])
        is_candidate = torch.ones(6, dtype=torch.bool)
        is_candidate[0] = False
        positions, hot_index = find_hot_rows(hot_ids, ids, is_candidate)
        self.assertEqual(positions.tolist(), [2, 3, 4])
        self.assertEqual(hot_index.tolist(), [1, 1, 0])

    def test_ids_above_and_below_every_hot_id_miss(self) -> None:
        positions, hot_index = find_hot_rows(
            torch.tensor([5, 9]),
            torch.tensor([0, 100]),
            torch.ones(2, dtype=torch.bool),
        )
        self.assertEqual(positions.numel(), 0)
        self.assertEqual(hot_index.numel(), 0)

    def test_hit_at_the_last_hot_index_and_miss_above_all(self) -> None:
        hot_ids = torch.tensor([5, 9])
        positions, hot_index = find_hot_rows(
            hot_ids, torch.tensor([9]), torch.ones(1, dtype=torch.bool)
        )
        self.assertEqual(positions.tolist(), [0])
        self.assertEqual(hot_index.tolist(), [1])
        positions, hot_index = find_hot_rows(
            hot_ids, torch.tensor([10]), torch.ones(1, dtype=torch.bool)
        )
        self.assertEqual(positions.numel(), 0)
        self.assertEqual(hot_index.numel(), 0)

    def test_empty_hot_ids_and_empty_ids(self) -> None:
        for hot_ids, ids in [
            (torch.empty(0, dtype=torch.int64), torch.tensor([1, 2])),
            (torch.tensor([1, 2]), torch.empty(0, dtype=torch.int64)),
        ]:
            positions, hot_index = find_hot_rows(
                hot_ids, ids, torch.ones(ids.numel(), dtype=torch.bool)
            )
            self.assertEqual(positions.dtype, torch.int64)
            self.assertEqual(hot_index.dtype, torch.int64)
            self.assertEqual(positions.numel(), 0)
            self.assertEqual(hot_index.numel(), 0)

    def test_matches_a_set_lookup_on_random_data(self) -> None:
        generator = torch.Generator().manual_seed(1)
        ids = torch.randint(0, 500, (1000,), generator=generator)
        hot_ids = torch.unique(torch.randint(0, 500, (100,), generator=generator))
        is_candidate = torch.rand(1000, generator=generator) < 0.7
        hot_set = set(hot_ids.tolist())
        expected_positions = [
            position
            for position, node in enumerate(ids.tolist())
            if is_candidate[position] and node in hot_set
        ]
        positions, hot_index = find_hot_rows(hot_ids, ids, is_candidate)
        self.assertEqual(positions.tolist(), expected_positions)
        self.assertEqual(
            hot_ids[hot_index].tolist(), [int(ids[p]) for p in expected_positions]
        )


class EdgeShareTest(TestCase):
    def test_share_of_edges(self) -> None:
        in_degree = torch.tensor([4, 0, 1, 5], dtype=torch.int32)
        self.assertAlmostEqual(
            edge_share_of_hot_ids(in_degree, torch.tensor([0, 3])), 0.9
        )

    def test_no_edges_is_zero(self) -> None:
        self.assertEqual(
            edge_share_of_hot_ids(torch.zeros(4, dtype=torch.int32), torch.tensor([1])),
            0.0,
        )


class DistDatasetHotRowsIpcTest(TestCase):
    def test_hot_rows_survive_the_ipc_handle(self) -> None:
        dataset = DistDataset(rank=0, world_size=1, edge_dir="out")
        hot = HotFeatureRows(
            ids=torch.tensor([2, 5, 9]),
            rows=torch.arange(12, dtype=torch.uint8).reshape(3, 4),
        )
        dataset.hot_feature_rows = {DEFAULT_HOMOGENEOUS_NODE_TYPE: hot}
        rebuilt = ForkingPickler.loads(ForkingPickler.dumps(dataset))
        rebuilt_rows = rebuilt.hot_feature_rows
        assert rebuilt_rows is not None
        rebuilt_hot = rebuilt_rows[DEFAULT_HOMOGENEOUS_NODE_TYPE]
        self.assertTrue(torch.equal(rebuilt_hot.ids, hot.ids))
        self.assertTrue(torch.equal(rebuilt_hot.rows, hot.rows))
        self.assertTrue(rebuilt_hot.ids.is_shared())
        self.assertTrue(rebuilt_hot.rows.is_shared())

    def test_dataset_without_hot_rows_round_trips_with_none(self) -> None:
        dataset = DistDataset(rank=0, world_size=1, edge_dir="out")
        self.assertIsNone(dataset.hot_feature_rows)
        rebuilt = ForkingPickler.loads(ForkingPickler.dumps(dataset))
        self.assertIsNone(rebuilt.hot_feature_rows)


if __name__ == "__main__":
    absltest.main()
