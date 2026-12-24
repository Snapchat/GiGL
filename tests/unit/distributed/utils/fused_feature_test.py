import threading
import time
from typing import Any, Optional, cast
from unittest.mock import Mock, patch

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.data import Feature
from graphlearn_torch.distributed import (
    barrier,
    init_rpc,
    init_worker_group,
    shutdown_rpc,
)
from graphlearn_torch.distributed.dist_feature import DistFeature
from graphlearn_torch.distributed.rpc import (
    RpcDataPartitionRouter,
    rpc_sync_data_partitions,
)
from graphlearn_torch.utils import id2idx
from parameterized import parameterized

from gigl.distributed.utils import get_free_port
from gigl.distributed.utils.feature_fetch_timings import (
    FEATURE_STATS_KEYS,
    FeatureFetchTimings,
)
from gigl.distributed.utils.fused_feature import (
    CachedFeatureRows,
    FusedDistFeature,
    FusedFeatureStore,
    build_fused_dist_feature,
)
from gigl.distributed.utils.sampling_stats import SamplingStats
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE
from tests.test_assets.test_case import TestCase

_NUM_ENTITIES = 12
_RAW_COLUMNS = 3
_PACKED_COLUMNS = 5
_NODE_LABEL_COLUMNS = 2


class _CountingDistFeature(DistFeature):
    """Counts the lookups other partitions request from this one."""

    served_requests = 0

    def local_get(self, ids, input_type=None):
        self.served_requests += 1
        return super().local_get(ids, input_type)


class _CountingFusedDistFeature(FusedDistFeature):
    served_requests = 0

    def local_get(self, ids, input_type=None):
        self.served_requests += 1
        return super().local_get(ids, input_type)


def _features(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    raw = torch.randn(_NUM_ENTITIES, _RAW_COLUMNS, generator=generator)
    packed = torch.randint(
        0, 256, (_NUM_ENTITIES, _PACKED_COLUMNS), generator=generator, dtype=torch.uint8
    )
    return raw, packed


def _node_labels(entity_type: Optional[str]) -> torch.Tensor:
    """Global int64 node label matrix of a type, with large values so that a byte or dtype mixup shows."""
    seed = 100 + len(str(entity_type))
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        -(2**40), 2**40, (_NUM_ENTITIES, _NODE_LABEL_COLUMNS), generator=generator
    )


def _local_ids(rank: int, owner: torch.Tensor) -> torch.Tensor:
    return torch.nonzero(owner == rank).flatten()


def _local_stores(
    rank: int, raw: torch.Tensor, packed: torch.Tensor, owner: torch.Tensor
) -> tuple[Feature, Feature]:
    """This partition's rows of the global matrices, indexed by global id."""
    ids = torch.nonzero(owner == rank).flatten()
    return (
        Feature(raw[ids], id2index=id2idx(ids), with_gpu=False),
        Feature(packed[ids], id2index=id2idx(ids), with_gpu=False, dtype=torch.uint8),
    )


def _lookup_on_partition(
    rank: int, master_port: int, output: dict, is_heterogeneous: bool
) -> None:
    """Looks up every type through GLT ``DistFeature`` objects and through the fused feature.

    Heterogeneous data has a type with both stores, a raw-only type and a sidecar-only type.
    """
    init_worker_group(world_size=2, rank=rank)
    init_rpc(master_addr="127.0.0.1", master_port=master_port, num_rpc_threads=4)
    router = RpcDataPartitionRouter(rpc_sync_data_partitions(2, rank))
    owner = torch.arange(_NUM_ENTITIES) % 2
    types = ["user", "story", "ad"] if is_heterogeneous else [None]
    globals_by_type = {t: _features(seed) for seed, t in enumerate(types)}
    stores = {t: _local_stores(rank, *globals_by_type[t], owner) for t in types}
    # "story" has no sidecar and "ad" has no raw store.
    raw_stores = {t: stores[t][0] for t in types if t != "ad"}
    packed_stores = {t: stores[t][1] for t in types if t != "story"}

    def hetero_or_homo(per_type: dict):
        return per_type if is_heterogeneous else per_type[None]

    # Every type but the raw-only "story" has two node label columns.
    node_label_stores: dict[Optional[str], Feature] = {}
    for t in types:
        if t == "story":
            continue
        node_label_stores[t] = Feature(
            _node_labels(t)[_local_ids(rank, owner)],
            id2index=id2idx(_local_ids(rank, owner)),
            with_gpu=False,
            dtype=torch.int64,
        )
    pb = hetero_or_homo({t: owner for t in types})
    # Lookups write their results to their device, which defaults to a GPU when one is visible.
    cpu = torch.device("cpu")
    separate_raw = _CountingDistFeature(
        2, rank, hetero_or_homo(raw_stores), pb, False, router, cpu
    )
    separate_packed = _CountingDistFeature(
        2, rank, hetero_or_homo(packed_stores), pb, False, router, cpu
    )
    fused = build_fused_dist_feature(
        2,
        rank,
        hetero_or_homo(raw_stores),
        hetero_or_homo(packed_stores),
        pb,
        router,
        cpu,
        node_labels=hetero_or_homo(node_label_stores),
    )
    assert fused is not None
    # Count the requests the fused feature serves instead of those of a plain one.
    counting_fused = _CountingFusedDistFeature(
        2, rank, fused.local_feature, pb, router, cpu
    )

    # Ids from both partitions, repeated and unordered.
    ids = torch.tensor([5, 0, 7, 7, 2, 11, 4, 9])
    matches = True
    for t in types:
        expected_raw, expected_packed = globals_by_type[t]
        fused_raw, fused_packed, fused_node_labels = counting_fused.async_get(
            ids, t
        ).wait()
        matches &= fused_raw.is_contiguous()
        if t in node_label_stores:
            assert fused_node_labels is not None
            matches &= torch.equal(fused_node_labels, _node_labels(t)[ids])
        else:
            matches &= fused_node_labels is None
        if t in raw_stores:
            raw = separate_raw.async_get(ids, t).wait()
            matches &= torch.equal(raw, expected_raw[ids])
            matches &= torch.equal(fused_raw, expected_raw[ids])
        else:
            matches &= fused_raw.shape == (len(ids), 0)
            matches &= fused_raw.dtype == torch.float32
        if t in packed_stores:
            packed = separate_packed.async_get(ids, t).wait()
            assert fused_packed is not None
            matches &= fused_packed.is_contiguous()
            matches &= torch.equal(packed, expected_packed[ids])
            matches &= torch.equal(fused_packed, expected_packed[ids])
        else:
            matches &= fused_packed is None
    barrier()
    output[rank] = (
        matches,
        separate_raw.served_requests + separate_packed.served_requests,
        counting_fused.served_requests,
    )
    barrier()
    shutdown_rpc()


def _store(raw: torch.Tensor, packed: torch.Tensor) -> FusedFeatureStore:
    return FusedFeatureStore(
        Feature(raw, id2index=torch.arange(len(raw)), with_gpu=False),
        Feature(
            packed,
            id2index=torch.arange(len(packed)),
            with_gpu=False,
            dtype=torch.uint8,
        ),
    )


# Three float32 columns and five sidecar columns are 17 bytes, padded to a multiple of 4.
_SERVED_ROW_BYTES = 20


class FusedFeatureStoreTest(TestCase):
    def test_served_rows_split_back_into_the_raw_and_packed_matrices(self) -> None:
        raw, packed = _features(0)
        store = _store(raw, packed)
        ids = torch.tensor([3, 3, 0, 11])

        local_raw, local_packed, _ = store[ids]
        served = store.cpu_get(ids)
        split_raw, split_packed, _ = store.split(served)

        assert local_packed is not None
        self.assertTrue(torch.equal(local_raw, raw[ids]))
        self.assertTrue(torch.equal(local_packed, packed[ids]))
        self.assertEqual(served.dtype, torch.uint8)
        self.assertEqual(served.shape, (4, _SERVED_ROW_BYTES))
        self.assertTrue(
            torch.equal(served[:, -3:], torch.zeros(4, 3, dtype=torch.uint8))
        )
        self.assertTrue(torch.equal(split_raw, raw[ids]))
        self.assertTrue(torch.equal(split_packed, packed[ids]))

    def test_a_single_served_row_splits_like_many(self) -> None:
        raw, packed = _features(2)
        store = _store(raw, packed)
        split_raw, split_packed, _ = store.split(store.cpu_get(torch.tensor([7])))
        self.assertTrue(torch.equal(split_raw, raw[7:8]))
        self.assertTrue(torch.equal(split_packed, packed[7:8]))

    def test_no_ids_gives_empty_rows_of_the_full_width(self) -> None:
        raw, packed = _features(1)
        store = _store(raw, packed)
        served = store.cpu_get(torch.empty(0, dtype=torch.long))
        split_raw, split_packed, _ = store.split(served)
        self.assertEqual(served.shape, (0, _SERVED_ROW_BYTES))
        self.assertEqual(split_raw.shape, (0, _RAW_COLUMNS))
        self.assertEqual(split_packed.shape, (0, _PACKED_COLUMNS))

    def test_other_dtypes_widths_and_id_mappings_match_separate_lookups(self) -> None:
        for raw_dtype, raw_columns, packed_columns, has_id2index in (
            (torch.float64, 3, 5, True),
            (torch.bfloat16, 3, 1, False),
            (torch.float32, 1, 0, True),
        ):
            with self.subTest(raw_dtype=raw_dtype, raw_columns=raw_columns):
                raw = torch.randn(_NUM_ENTITIES, raw_columns).to(raw_dtype)
                packed = torch.randint(
                    0, 255, (_NUM_ENTITIES, packed_columns), dtype=torch.uint8
                )
                id2index = torch.randperm(_NUM_ENTITIES) if has_id2index else None
                store = FusedFeatureStore(
                    Feature(raw, id2index=id2index, with_gpu=False, dtype=raw_dtype),
                    Feature(
                        packed, id2index=id2index, with_gpu=False, dtype=torch.uint8
                    ),
                )
                for ids in (
                    torch.tensor([5, 1, 1]),
                    torch.tensor([2]),
                    torch.empty(0, dtype=torch.long),
                ):
                    assert store._raw is not None and store._packed is not None
                    expected_raw = store._raw.cpu_get(ids)
                    expected_packed = store._packed.cpu_get(ids)
                    served = store.cpu_get(ids)
                    split_raw, split_packed, _ = store.split(served)
                    self.assertEqual(split_raw.dtype, raw_dtype)
                    self.assertTrue(torch.equal(split_raw, expected_raw))
                    self.assertTrue(torch.equal(split_packed, expected_packed))
                    self.assertEqual(served.shape[1] % raw_dtype.itemsize, 0)

    def test_raw_only_rows_are_the_raw_bytes_without_padding(self) -> None:
        raw, _ = _features(0)
        store = FusedFeatureStore(
            Feature(raw, id2index=torch.arange(len(raw)), with_gpu=False), None
        )
        ids = torch.tensor([4, 4, 1])

        local_raw, local_packed, _ = store[ids]
        served = store.cpu_get(ids)
        split_raw, split_packed, _ = store.split(served)

        self.assertIsNone(local_packed)
        self.assertTrue(torch.equal(local_raw, raw[ids]))
        self.assertEqual(served.shape, (3, _RAW_COLUMNS * 4))
        self.assertTrue(torch.equal(split_raw, raw[ids]))
        self.assertEqual(split_packed.shape, (3, 0))

    def test_sidecar_only_rows_have_a_float32_raw_matrix_without_columns(self) -> None:
        _, packed = _features(0)
        store = FusedFeatureStore(
            None,
            Feature(
                packed,
                id2index=torch.arange(len(packed)),
                with_gpu=False,
                dtype=torch.uint8,
            ),
        )
        ids = torch.tensor([4, 4, 1])

        local_raw, local_packed, _ = store[ids]
        served = store.cpu_get(ids)
        split_raw, split_packed, _ = store.split(served)

        self.assertEqual(local_raw.shape, (3, 0))
        self.assertEqual(local_raw.dtype, torch.float32)
        assert local_packed is not None
        self.assertTrue(torch.equal(local_packed, packed[ids]))
        # Five sidecar bytes padded to a multiple of the float32 size.
        self.assertEqual(served.shape, (3, 8))
        self.assertEqual(split_raw.shape, (3, 0))
        self.assertEqual(split_raw.dtype, torch.float32)
        self.assertTrue(torch.equal(split_packed, packed[ids]))

    def test_node_labels_are_served_first_and_split_back_for_every_combination(
        self,
    ) -> None:
        raw, packed = _features(5)
        node_labels = _node_labels("user")
        ids = torch.tensor([3, 0, 11, 3])

        def feature(values: torch.Tensor, dtype: Optional[torch.dtype]) -> Feature:
            return Feature(
                values,
                id2index=torch.arange(len(values)),
                with_gpu=False,
                dtype=dtype,
            )

        for raw_dtype in (torch.float32, torch.bfloat16, torch.float64):
            for has_raw, has_packed in (
                (True, True),
                (True, False),
                (False, True),
                (False, False),
            ):
                raw_feature = None
                if has_raw:
                    raw_feature = feature(raw.to(raw_dtype), None)
                packed_feature = None
                if has_packed:
                    packed_feature = feature(packed, torch.uint8)
                store = FusedFeatureStore(
                    raw_feature, packed_feature, feature(node_labels, torch.int64)
                )
                served = store.cpu_get(ids)
                split_raw, split_packed, split_node_labels = store.split(served)
                local_raw, local_packed, local_node_labels = store[ids]

                self.assertEqual(served.shape[1] % 8, 0)
                assert split_node_labels is not None and local_node_labels is not None
                self.assertTrue(torch.equal(split_node_labels, node_labels[ids]))
                self.assertTrue(torch.equal(local_node_labels, node_labels[ids]))
                if has_raw:
                    self.assertTrue(torch.equal(split_raw, raw.to(raw_dtype)[ids]))
                    self.assertTrue(torch.equal(local_raw, raw.to(raw_dtype)[ids]))
                else:
                    self.assertEqual(split_raw.shape, (len(ids), 0))
                if has_packed:
                    self.assertTrue(torch.equal(split_packed, packed[ids]))
                    assert local_packed is not None
                    self.assertTrue(torch.equal(local_packed, packed[ids]))
                else:
                    self.assertEqual(split_packed.shape, (len(ids), 0))
                    self.assertIsNone(local_packed)

    def test_zero_width_raw_stores_give_empty_raw_rows(self) -> None:
        for raw_dtype in (torch.float32, torch.float64, torch.bfloat16):
            for packed_columns in (0, 5):
                for ids in (
                    torch.tensor([5, 1, 1]),
                    torch.tensor([2]),
                    torch.empty(0, dtype=torch.long),
                ):
                    with self.subTest(
                        raw_dtype=raw_dtype,
                        packed_columns=packed_columns,
                        num_ids=len(ids),
                    ):
                        packed = torch.randint(
                            0, 255, (_NUM_ENTITIES, packed_columns), dtype=torch.uint8
                        )
                        store = FusedFeatureStore(
                            Feature(
                                torch.empty(_NUM_ENTITIES, 0, dtype=raw_dtype),
                                id2index=torch.arange(_NUM_ENTITIES),
                                with_gpu=False,
                                dtype=raw_dtype,
                            ),
                            Feature(
                                packed,
                                id2index=torch.arange(_NUM_ENTITIES),
                                with_gpu=False,
                                dtype=torch.uint8,
                            )
                            if packed_columns
                            else None,
                        )

                        local_raw, local_packed, _ = store[ids]
                        split_raw, split_packed, _ = store.split(store.cpu_get(ids))

                        for raw_rows in (local_raw, split_raw):
                            self.assertEqual(raw_rows.shape, (len(ids), 0))
                            self.assertEqual(raw_rows.dtype, raw_dtype)
                        self.assertEqual(split_packed.shape, (len(ids), packed_columns))
                        if packed_columns:
                            self.assertTrue(torch.equal(split_packed, packed[ids]))
                            assert local_packed is not None
                            self.assertTrue(torch.equal(local_packed, packed[ids]))
                        else:
                            self.assertIsNone(local_packed)

    def test_a_store_needs_at_least_one_part(self) -> None:
        with self.assertRaises(ValueError):
            FusedFeatureStore(None, None)


class BuildFusedDistFeatureTest(TestCase):
    def test_zero_width_raw_stores_are_kept_with_no_columns(self) -> None:
        raw, packed = _features(0)
        no_raw_columns = Feature(
            torch.empty(_NUM_ENTITIES, 0),
            id2index=torch.arange(_NUM_ENTITIES),
            with_gpu=False,
        )
        sidecar = Feature(
            packed,
            id2index=torch.arange(_NUM_ENTITIES),
            with_gpu=False,
            dtype=torch.uint8,
        )
        owner = torch.zeros(_NUM_ENTITIES, dtype=torch.long)
        router = Mock(spec=RpcDataPartitionRouter)

        with patch("gigl.distributed.utils.fused_feature.rpc_register"):
            homogeneous = build_fused_dist_feature(
                1, 0, no_raw_columns, sidecar, owner, router
            )
            fused = build_fused_dist_feature(
                1,
                0,
                {
                    "user": no_raw_columns,
                    "story": Feature(
                        raw, id2index=torch.arange(_NUM_ENTITIES), with_gpu=False
                    ),
                },
                {"user": sidecar, "story": sidecar},
                {"user": owner, "story": owner},
                router,
            )
        assert homogeneous is not None
        assert isinstance(homogeneous.local_feature, FusedFeatureStore)
        self.assertIs(homogeneous.local_feature._raw, no_raw_columns)
        assert fused is not None
        assert isinstance(fused.local_feature, dict)
        self.assertEqual(set(fused.local_feature), {"user", "story"})
        self.assertIs(fused.local_feature["user"]._raw, no_raw_columns)
        self.assertIsNotNone(fused.local_feature["story"]._raw)

    def test_types_without_a_sidecar_are_fused_as_raw_only(self) -> None:
        raw, packed = _features(0)
        raw_feature = Feature(raw, id2index=torch.arange(_NUM_ENTITIES), with_gpu=False)
        sidecar = Feature(
            packed,
            id2index=torch.arange(_NUM_ENTITIES),
            with_gpu=False,
            dtype=torch.uint8,
        )
        owner = torch.zeros(_NUM_ENTITIES, dtype=torch.long)
        router = Mock(spec=RpcDataPartitionRouter)
        raw_by_type = {"user": raw_feature, "story": raw_feature}
        owner_by_type = {"user": owner, "story": owner}

        with patch("gigl.distributed.utils.fused_feature.rpc_register"):
            homogeneous = build_fused_dist_feature(
                1, 0, raw_feature, None, owner, router
            )
            fused = build_fused_dist_feature(
                1, 0, raw_by_type, {"story": sidecar}, owner_by_type, router
            )
            sidecar_only_types = build_fused_dist_feature(
                1, 0, None, {"story": sidecar}, owner_by_type, router
            )
        assert homogeneous is not None
        assert isinstance(homogeneous.local_feature, FusedFeatureStore)
        self.assertIsNone(homogeneous.local_feature._packed)
        assert fused is not None
        assert isinstance(fused.local_feature, dict)
        self.assertEqual(set(fused.local_feature), {"user", "story"})
        self.assertIsNone(fused.local_feature["user"]._packed)
        self.assertIsNotNone(fused.local_feature["story"]._packed)
        assert sidecar_only_types is not None
        assert isinstance(sidecar_only_types.local_feature, dict)
        self.assertEqual(set(sidecar_only_types.local_feature), {"story"})

    def test_a_type_with_only_node_labels_is_fused(self) -> None:
        node_labels = Feature(
            _node_labels("user"),
            id2index=torch.arange(_NUM_ENTITIES),
            with_gpu=False,
            dtype=torch.int64,
        )
        owner = torch.zeros(_NUM_ENTITIES, dtype=torch.long)
        router = Mock(spec=RpcDataPartitionRouter)

        with patch("gigl.distributed.utils.fused_feature.rpc_register"):
            homogeneous = build_fused_dist_feature(
                1, 0, None, None, owner, router, node_labels=node_labels
            )
            heterogeneous = build_fused_dist_feature(
                1,
                0,
                None,
                None,
                {"user": owner},
                router,
                node_labels={"user": node_labels},
            )

        assert homogeneous is not None and heterogeneous is not None
        assert isinstance(homogeneous.local_feature, FusedFeatureStore)
        assert isinstance(heterogeneous.local_feature, dict)
        self.assertEqual(set(heterogeneous.local_feature), {"user"})

    def test_no_stores_gives_no_fused_feature(self) -> None:
        owner = torch.zeros(_NUM_ENTITIES, dtype=torch.long)
        router = Mock(spec=RpcDataPartitionRouter)
        self.assertIsNone(build_fused_dist_feature(1, 0, None, None, owner, router))
        self.assertIsNone(
            build_fused_dist_feature(1, 0, {}, None, {"user": owner}, router)
        )


class FusedDistFeatureStitchTest(TestCase):
    def test_stitching_local_and_remote_rows_restores_the_requested_order(
        self,
    ) -> None:
        owner = torch.arange(_NUM_ENTITIES) % 2
        ids = torch.tensor([5, 0, 7, 7, 2, 11])
        for raw_dtype in (torch.float32, torch.float64, torch.bfloat16):
            for raw_columns, packed_columns in ((3, 5), (3, 0), (0, 5), (0, 0)):
                with self.subTest(
                    raw_dtype=raw_dtype,
                    raw_columns=raw_columns,
                    packed_columns=packed_columns,
                ):
                    raw = torch.randn(_NUM_ENTITIES, raw_columns).to(raw_dtype)
                    packed = torch.randint(
                        0, 255, (_NUM_ENTITIES, packed_columns), dtype=torch.uint8
                    )
                    store = FusedFeatureStore(
                        Feature(
                            raw,
                            id2index=torch.arange(_NUM_ENTITIES),
                            with_gpu=False,
                            dtype=raw_dtype,
                        ),
                        Feature(
                            packed,
                            id2index=torch.arange(_NUM_ENTITIES),
                            with_gpu=False,
                            dtype=torch.uint8,
                        )
                        if packed_columns
                        else None,
                    )
                    # The stitch writes to the lookup's device, which defaults to a GPU when one is visible.
                    with patch("gigl.distributed.utils.fused_feature.rpc_register"):
                        feature = FusedDistFeature(
                            2,
                            0,
                            store,
                            owner,
                            Mock(spec=RpcDataPartitionRouter),
                            torch.device("cpu"),
                        )
                    local_positions = torch.nonzero(owner[ids] == 0).flatten()
                    remote_positions = torch.nonzero(owner[ids] == 1).flatten()

                    stitched_raw, stitched_packed, _ = feature._stitch_fused(
                        ids,
                        store[ids[local_positions]],
                        local_positions,
                        [(store.cpu_get(ids[remote_positions]), remote_positions)],
                    )

                    self.assertEqual(stitched_raw.dtype, raw_dtype)
                    self.assertTrue(torch.equal(stitched_raw, raw[ids]))
                    if packed_columns:
                        assert stitched_packed is not None
                        self.assertTrue(torch.equal(stitched_packed, packed[ids]))
                    else:
                        self.assertIsNone(stitched_packed)

    def test_rows_from_several_remote_partitions_land_at_their_positions(
        self,
    ) -> None:
        owner = torch.arange(_NUM_ENTITIES) % 3
        ids = torch.tensor([5, 0, 7, 7, 2, 11, 4, 9, 1])
        raw = torch.randn(_NUM_ENTITIES, 3)
        packed = torch.randint(0, 255, (_NUM_ENTITIES, 5), dtype=torch.uint8)
        node_labels = torch.randint(0, 9, (_NUM_ENTITIES, 2), dtype=torch.int64)
        id2index = torch.arange(_NUM_ENTITIES)
        store = FusedFeatureStore(
            Feature(raw, id2index=id2index, with_gpu=False),
            Feature(packed, id2index=id2index, with_gpu=False, dtype=torch.uint8),
            Feature(node_labels, id2index=id2index, with_gpu=False, dtype=torch.int64),
        )
        with patch("gigl.distributed.utils.fused_feature.rpc_register"):
            feature = FusedDistFeature(
                3,
                0,
                store,
                owner,
                Mock(spec=RpcDataPartitionRouter),
                torch.device("cpu"),
            )
        local_positions = torch.nonzero(owner[ids] == 0).flatten()
        # Replies arrive in partition order, so each one's positions interleave with the other's and the local ones.
        remotes: list[tuple[torch.Tensor, torch.Tensor]] = []
        for partition in (1, 2):
            positions = torch.nonzero(owner[ids] == partition).flatten()
            remotes.append((store.cpu_get(ids[positions]), positions))

        stitched_raw, stitched_packed, stitched_node_labels = feature._stitch_fused(
            ids, store[ids[local_positions]], local_positions, remotes
        )

        self.assertTrue(torch.equal(stitched_raw, raw[ids]))
        assert stitched_packed is not None
        self.assertTrue(torch.equal(stitched_packed, packed[ids]))
        assert stitched_node_labels is not None
        self.assertTrue(torch.equal(stitched_node_labels, node_labels[ids]))


def _added_values(stats: Mock) -> dict[str, float]:
    """The sum of the values added to a mocked ``SamplingStats``, by key."""
    recorded: dict[str, float] = {}
    for call in stats.add.call_args_list:
        key, value = call.args
        recorded[key] = recorded.get(key, 0.0) + value
    return recorded


class FusedDistFeatureTimingsTest(TestCase):
    def _feature_and_store(self) -> tuple[FusedDistFeature, FusedFeatureStore]:
        owner = torch.arange(_NUM_ENTITIES) % 2
        raw, packed = _features(0)
        store = _store(raw, packed)
        router = Mock(spec=RpcDataPartitionRouter)
        router.get_to_worker.side_effect = lambda partition: partition
        with patch("gigl.distributed.utils.fused_feature.rpc_register"):
            feature = FusedDistFeature(2, 0, store, owner, router, torch.device("cpu"))
        return feature, store

    def test_async_get_records_every_component_with_timings(self) -> None:
        feature, store = self._feature_and_store()
        # Ids 5, 7, 7 and 11 are owned by partition 1, ids 0, 2 and 4 by this partition.
        ids = torch.tensor([5, 0, 7, 7, 2, 11, 4])
        reply_future: torch.futures.Future = torch.futures.Future()
        requested: list[Any] = []

        def request(to_worker: int, callee_id: int, args: tuple) -> Any:
            requested.append((to_worker, args))
            return reply_future

        timings = FeatureFetchTimings()
        with patch("gigl.distributed.utils.fused_feature.rpc_request_async", request):
            result_future = feature.async_get(ids, None, timings)
            issue_end_seconds = time.perf_counter()
            self.assertFalse(result_future.done())
            time.sleep(0.01)
            reply_future.set_result(store.cpu_get(torch.tensor([5, 7, 7, 11])))
            raw, packed, _ = result_future.wait()
        self.assertEqual(len(requested), 1)
        raw_expected, packed_expected = _features(0)
        self.assertTrue(torch.equal(raw, raw_expected[ids]))
        self.assertTrue(torch.equal(cast(torch.Tensor, packed), packed_expected[ids]))
        stats = Mock(spec=SamplingStats)
        timings.report(stats, issue_end_seconds)
        recorded = _added_values(stats)
        self.assertEqual(set(recorded), set(FEATURE_STATS_KEYS))
        self.assertEqual(recorded["feat_remote_rows"], 4)
        self.assertEqual(recorded["feat_local_rows"], 3)
        self.assertEqual(recorded["feat_requests"], 1)
        self.assertGreater(recorded["feat_reply_mb"], 0.0)
        self.assertGreater(recorded["feat_issue_ms"], 0.0)
        self.assertGreater(recorded["feat_local_ms"], 0.0)
        self.assertGreater(recorded["feat_copy_ms"], 0.0)
        # The reply was completed after a 10 ms sleep that started after the issue ended.
        self.assertGreaterEqual(recorded["feat_wait_ms"], 5.0)

    def test_a_reply_completed_on_another_thread_is_recorded_before_the_result(
        self,
    ) -> None:
        feature, store = self._feature_and_store()
        ids = torch.tensor([5, 0, 7, 2])
        reply_future: torch.futures.Future = torch.futures.Future()

        def request(to_worker: int, callee_id: int, args: tuple) -> Any:
            return reply_future

        def complete_later() -> None:
            time.sleep(0.02)
            reply_future.set_result(store.cpu_get(torch.tensor([5, 7])))

        timings = FeatureFetchTimings()
        with patch("gigl.distributed.utils.fused_feature.rpc_request_async", request):
            result_future = feature.async_get(ids, None, timings)
            issue_end_seconds = time.perf_counter()
            thread = threading.Thread(target=complete_later)
            thread.start()
            result_future.wait()
            # Reported as soon as the result exists, as the sampler does after its await.
            stats = Mock(spec=SamplingStats)
            timings.report(stats, issue_end_seconds)
            thread.join()
        recorded = _added_values(stats)
        self.assertGreater(recorded["feat_reply_mb"], 0.0)
        self.assertGreater(recorded["feat_copy_ms"], 0.0)
        self.assertGreaterEqual(recorded["feat_wait_ms"], 10.0)

    def test_an_unknown_timing_key_raises(self) -> None:
        timings = FeatureFetchTimings()
        with self.assertRaises(ValueError):
            timings.add("feat_remote_rowz", 1.0)
        with self.assertRaises(ValueError):
            timings.add("feat_wait_ms", 1.0)

    def test_report_gives_zero_for_components_that_did_not_happen(self) -> None:
        feature, _ = self._feature_and_store()
        ids = torch.tensor([0, 2, 4])
        timings = FeatureFetchTimings()
        feature.async_get(ids, None, timings).wait()
        stats = Mock(spec=SamplingStats)
        timings.report(stats, time.perf_counter())
        recorded = _added_values(stats)
        self.assertEqual(set(recorded), set(FEATURE_STATS_KEYS))
        self.assertEqual(recorded["feat_local_rows"], 3)
        for key in (
            "feat_remote_rows",
            "feat_requests",
            "feat_wait_ms",
            "feat_copy_ms",
            "feat_reply_mb",
        ):
            self.assertEqual(recorded[key], 0.0, key)

    def test_async_get_without_timings_reads_no_clock(self) -> None:
        feature, store = self._feature_and_store()
        ids = torch.tensor([5, 0, 7, 2])

        def request(to_worker: int, callee_id: int, args: tuple) -> Any:
            reply: torch.futures.Future = torch.futures.Future()
            reply.set_result(store.cpu_get(args[0]))
            return reply

        with (
            patch("gigl.distributed.utils.fused_feature.rpc_request_async", request),
            patch(
                "gigl.distributed.utils.fused_feature.time.perf_counter",
                side_effect=AssertionError("a clock was read"),
            ),
        ):
            raw, _, _ = feature.async_get(ids).wait()
        self.assertEqual(raw.shape[0], 4)


class FusedDistFeatureTest(TestCase):
    def _run(self, is_heterogeneous: bool) -> dict:
        output = mp.Manager().dict()
        mp.spawn(
            _lookup_on_partition,
            args=(get_free_port(), output, is_heterogeneous),
            nprocs=2,
        )
        return dict(output)

    def test_homogeneous_lookup_matches_separate_lookups_with_half_the_requests(
        self,
    ) -> None:
        for rank, (matches, separate_requests, fused_requests) in self._run(
            False
        ).items():
            self.assertTrue(matches, f"rank {rank} fetched different rows")
            self.assertEqual(separate_requests, 2)
            self.assertEqual(fused_requests, 1)

    def test_heterogeneous_lookup_needs_one_request_per_type_and_partition(
        self,
    ) -> None:
        for rank, (matches, separate_requests, fused_requests) in self._run(
            True
        ).items():
            self.assertTrue(matches, f"rank {rank} fetched different rows")
            # Three node types, each fetched once from the other partition. The separate lookups need one
            # request for each store a type has, which is 4 across the three types.
            self.assertEqual(separate_requests, 4)
            self.assertEqual(fused_requests, 3)


class FusedDistFeatureCachedRowsTest(TestCase):
    """Cached rows serve remote ids from local memory; results match the lookup without them."""

    _CACHED_IDS = torch.tensor([1, 2, 4, 8])

    def _store(self, raw_columns: int, packed_columns: int, label_columns: int):
        id2index = torch.arange(_NUM_ENTITIES)
        raw = torch.randn(_NUM_ENTITIES, raw_columns)
        packed = torch.randint(
            0, 255, (_NUM_ENTITIES, packed_columns), dtype=torch.uint8
        )
        labels = torch.randint(0, 9, (_NUM_ENTITIES, label_columns), dtype=torch.int64)
        return FusedFeatureStore(
            Feature(raw, id2index=id2index, with_gpu=False) if raw_columns else None,
            Feature(packed, id2index=id2index, with_gpu=False, dtype=torch.uint8)
            if packed_columns
            else None,
            Feature(labels, id2index=id2index, with_gpu=False, dtype=torch.int64)
            if label_columns
            else None,
        )

    def _feature(
        self,
        store: Any,
    ) -> FusedDistFeature:
        # Three partitions, this one is partition 0.
        owner = torch.arange(_NUM_ENTITIES) % 3
        books: Any = owner
        if isinstance(store, dict):
            books = {node_type: owner for node_type in store}
        with patch("gigl.distributed.utils.fused_feature.rpc_register"):
            feature = FusedDistFeature(
                3,
                0,
                store,
                books,
                Mock(spec=RpcDataPartitionRouter),
                torch.device("cpu"),
            )
        return feature

    def _cached_rows(
        self, store: FusedFeatureStore, cached_ids: torch.Tensor
    ) -> CachedFeatureRows:
        """The cache the build makes: rows grouped by owner (``id % 3``), then by id."""
        keys = ((cached_ids % 3) * _NUM_ENTITIES + cached_ids).sort().values
        return CachedFeatureRows(
            keys=keys, rows=store.cpu_get(keys % _NUM_ENTITIES), num_nodes=_NUM_ENTITIES
        )

    def _lookup(
        self,
        feature: FusedDistFeature,
        store: Any,
        ids: torch.Tensor,
        native: bool = False,
        input_type: Optional[str] = None,
    ):
        """Runs async_get with the remote request replaced by a fake owner; returns the result and requested ids."""
        requested: list[torch.Tensor] = []

        def fake_request(remote_ids, requested_type):
            requested.append(remote_ids.clone())
            future: torch.futures.Future = torch.futures.Future()
            owner_store = store[requested_type] if isinstance(store, dict) else store
            future.set_result(owner_store.cpu_get(remote_ids))
            return future

        def fake_native(worker, callee_id, requested_type, remote_ids):
            return fake_request(remote_ids, requested_type)

        feature.native_lookup = native
        with (
            patch(
                "gigl.distributed.utils.fused_feature.rpc_request_async",
                side_effect=lambda worker, callee, args: fake_request(*args),
            ),
            patch(
                "gigl.distributed.utils.fused_feature.lookup_remote",
                side_effect=fake_native,
            ),
        ):
            result = feature.async_get(ids, input_type).wait()
        return result, requested

    def _assert_same(self, with_cache, without_cache) -> None:
        for left, right in zip(with_cache, without_cache):
            if left is None:
                self.assertIsNone(right)
            else:
                self.assertTrue(torch.equal(left, right))

    @parameterized.expand(
        [
            ("raw_only", 3, 0, 0),
            ("packed_only", 0, 5, 0),
            ("raw_packed_labels", 3, 5, 2),
        ]
    )
    def test_cached_ids_are_not_requested_and_results_match(
        self, _name: str, raw: int, packed: int, labels: int
    ) -> None:
        store = self._store(raw, packed, labels)
        feature = self._feature(store)
        # Owners are id % 3: 0 local; 1, 4, 7, 10 and 2, 5, 8, 11 remote. Cached: 1, 2, 4, 8.
        ids = torch.tensor([3, 1, 5, 4, 1, 7, 0, 8, 10, 2, 11])
        expected, requested_before = self._lookup(feature, store, ids)
        feature.attach_cached_rows(self._cached_rows(store, self._CACHED_IDS))
        actual, requested_after = self._lookup(feature, store, ids)
        self._assert_same(actual, expected)
        self.assertEqual(
            sorted(torch.cat(requested_before).tolist()),
            sorted(i for i in ids.tolist() if i % 3 != 0),
        )
        requested = torch.cat(requested_after).tolist()
        self.assertEqual(set(requested), {5, 7, 10, 11})
        self.assertFalse(set(requested) & set(self._CACHED_IDS.tolist()))

    def test_all_remote_ids_cached_sends_nothing(self) -> None:
        store = self._store(3, 5, 2)
        feature = self._feature(store)
        ids = torch.tensor([3, 1, 2, 4, 1, 0])
        expected, _ = self._lookup(feature, store, ids)
        feature.attach_cached_rows(self._cached_rows(store, self._CACHED_IDS))
        actual, requested = self._lookup(feature, store, ids)
        self.assertEqual(requested, [])
        self._assert_same(actual, expected)

    def test_native_path_also_skips_cached_ids(self) -> None:
        store = self._store(3, 5, 2)
        feature = self._feature(store)
        ids = torch.tensor([3, 1, 5, 4, 1, 7, 0, 8, 10, 2, 11])
        expected, _ = self._lookup(feature, store, ids, native=True)
        feature.attach_cached_rows(self._cached_rows(store, self._CACHED_IDS))
        actual, requested = self._lookup(feature, store, ids, native=True)
        self._assert_same(actual, expected)
        self.assertEqual(set(torch.cat(requested).tolist()), {5, 7, 10, 11})

    def test_a_local_id_that_is_also_cached_is_read_from_the_local_store(self) -> None:
        store = self._store(3, 5, 2)
        feature = self._feature(store)
        # Ids 0 and 3 are owned here. Their cached rows are all zeros, so they would show if they were used.
        cached_rows = self._cached_rows(store, torch.tensor([0, 1, 3]))
        cached_rows.rows[cached_rows.keys < _NUM_ENTITIES] = 0
        feature.attach_cached_rows(cached_rows)
        ids = torch.tensor([0, 1, 3, 4])
        expected, _ = self._lookup(self._feature(store), store, ids)
        actual, requested = self._lookup(feature, store, ids)
        self._assert_same(actual, expected)
        self.assertEqual(sorted(torch.cat(requested).tolist()), [4])

    @parameterized.expand(
        [("homogeneous_keys", None), ("default_type_keys", "default")]
    )
    def test_stores_keyed_by_the_default_type_accept_cached_rows(
        self, _name: str, keyed_by: Optional[str]
    ) -> None:
        # A labeled homogeneous dataset keys its node stores by the default node type.
        store = self._store(3, 5, 2)
        if keyed_by is None:
            stores: Any = store
            input_type = None
        else:
            stores = {DEFAULT_HOMOGENEOUS_NODE_TYPE: store}
            input_type = DEFAULT_HOMOGENEOUS_NODE_TYPE
        feature = self._feature(stores)
        ids = torch.tensor([3, 1, 5, 4, 1, 7, 0, 8, 10, 2, 11])
        expected, _ = self._lookup(feature, stores, ids, input_type=input_type)
        cached_rows: Any = self._cached_rows(store, self._CACHED_IDS)
        if keyed_by is not None:
            cached_rows = {DEFAULT_HOMOGENEOUS_NODE_TYPE: cached_rows}
        feature.attach_cached_rows(cached_rows)
        actual, requested = self._lookup(feature, stores, ids, input_type=input_type)
        self._assert_same(actual, expected)
        self.assertEqual(set(torch.cat(requested).tolist()), {5, 7, 10, 11})

    def test_one_type_with_cached_rows_and_one_without(self) -> None:
        stores = {"item": self._store(3, 5, 0), "category": self._store(2, 0, 0)}
        feature = self._feature(stores)
        ids = torch.tensor([3, 1, 5, 4, 7, 0, 8, 10, 2, 11])
        expected = {
            name: self._lookup(feature, stores, ids, input_type=name)[0]
            for name in stores
        }
        feature.attach_cached_rows(
            {"item": self._cached_rows(stores["item"], self._CACHED_IDS)}
        )
        item, item_requested = self._lookup(feature, stores, ids, input_type="item")
        category, category_requested = self._lookup(
            feature, stores, ids, input_type="category"
        )
        self._assert_same(item, expected["item"])
        self._assert_same(category, expected["category"])
        self.assertEqual(set(torch.cat(item_requested).tolist()), {5, 7, 10, 11})
        self.assertEqual(len(torch.cat(category_requested)), 8)

    def test_cached_rows_that_do_not_match_the_store_are_rejected(self) -> None:
        store = self._store(3, 5, 2)
        feature = self._feature(store)
        cached_rows = self._cached_rows(store, self._CACHED_IDS)
        narrow = CachedFeatureRows(
            keys=cached_rows.keys,
            rows=cached_rows.rows[:, :-1].contiguous(),
            num_nodes=cached_rows.num_nodes,
        )
        with self.assertRaises(ValueError):
            feature.attach_cached_rows(narrow)
        with self.assertRaises(ValueError):
            feature.attach_cached_rows({"missing": cached_rows})

    def test_without_cached_rows_nothing_changes(self) -> None:
        store = self._store(3, 5, 2)
        feature = self._feature(store)
        ids = torch.tensor([3, 1, 5, 4, 7, 0, 8, 10, 2, 11])
        _, requested = self._lookup(feature, store, ids)
        self.assertEqual(
            sorted(torch.cat(requested).tolist()),
            sorted(i for i in ids.tolist() if i % 3 != 0),
        )


if __name__ == "__main__":
    absltest.main()
