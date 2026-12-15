"""The real ``build_dataset`` with ``num_cached_node_feature_rows``: every rank keeps the owners' served rows."""

import datetime
import hashlib
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from absl.testing import absltest

from gigl.common import UriFactory
from gigl.distributed.dataset_factory import build_dataset
from gigl.distributed.utils import get_free_ports
from gigl.distributed.utils.fused_feature import CachedFeatureRows, FusedFeatureStore
from gigl.distributed.utils.serialized_graph_metadata_translator import (
    convert_pb_to_serialized_graph_metadata,
)
from gigl.src.common.types.pb_wrappers.gbml_config import GbmlConfigPbWrapper
from gigl.src.mocking.lib.versioning import get_mocked_dataset_artifact_metadata
from gigl.src.mocking.mocking_assets.mocked_datasets_for_pipeline_tests import (
    CORA_USER_DEFINED_NODE_ANCHOR_MOCKED_DATASET_INFO,
)
from tests.test_assets.test_case import TestCase

_NUM_CACHED = 40


def _build_dataset_worker(
    rank: int, port: int, task_config_uri: str, results: dict
) -> None:
    """Runs the real build_dataset on two ranks with the cache on, and checks this rank's rows against its store."""
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=300),
    )
    gbml_config_pb_wrapper = GbmlConfigPbWrapper.get_gbml_config_pb_wrapper_from_uri(
        gbml_config_uri=UriFactory.create_uri(task_config_uri)
    )
    serialized_graph_metadata = convert_pb_to_serialized_graph_metadata(
        preprocessed_metadata_pb_wrapper=gbml_config_pb_wrapper.preprocessed_metadata_pb_wrapper,
        graph_metadata_pb_wrapper=gbml_config_pb_wrapper.graph_metadata_pb_wrapper,
        tfrecord_uri_pattern=".*data.tfrecord$",
    )
    dataset = build_dataset(
        serialized_graph_metadata=serialized_graph_metadata,
        sample_edge_direction="in",
        num_cached_node_feature_rows=_NUM_CACHED,
    )
    cached = dataset.cached_node_features
    assert isinstance(cached, CachedFeatureRows)
    assert not isinstance(dataset.node_features, dict)
    assert not isinstance(dataset.node_packed_features, dict)
    assert not isinstance(dataset.node_labels, dict)
    assert dataset.node_feat_pb is not None and not isinstance(
        dataset.node_feat_pb, dict
    )
    store = FusedFeatureStore(
        dataset.node_features, dataset.node_packed_features, dataset.node_labels
    )
    store.lazy_init_with_ipc_handle()
    ids = cached.keys % cached.num_nodes
    owners = cached.keys // cached.num_nodes
    owned = owners == rank
    outcome: dict[str, Any] = {
        "owners_match_the_partition_book": torch.equal(
            owners, dataset.node_feat_pb[ids].to(torch.int64)
        ),
        "own_rows_match_the_store": torch.equal(
            cached.rows[owned], store.cpu_get(ids[owned])
        ),
        "owned": int(owned.sum()),
        "count": cached.keys.numel(),
        "keys": cached.keys.clone(),
        "rows_digest": hashlib.sha256(cached.rows.numpy().tobytes()).hexdigest(),
        "shared": cached.keys.is_shared() and cached.rows.is_shared(),
        "group_alive": dist.is_initialized(),
    }
    results[rank] = outcome
    dist.destroy_process_group()


class BuildDatasetWithFeatureCacheTest(TestCase):
    def test_every_rank_keeps_the_owners_served_rows(self) -> None:
        task_config_uri = get_mocked_dataset_artifact_metadata()[
            CORA_USER_DEFINED_NODE_ANCHOR_MOCKED_DATASET_INFO.name
        ].frozen_gbml_config_uri
        with mp.Manager() as manager:
            results = manager.dict()
            mp.spawn(
                _build_dataset_worker,
                args=(get_free_ports(1)[0], str(task_config_uri), results),
                nprocs=2,
            )
            outcomes = dict(results)
        for outcome in outcomes.values():
            self.assertTrue(outcome["owners_match_the_partition_book"])
            self.assertTrue(outcome["own_rows_match_the_store"])
            self.assertTrue(outcome["shared"])
            # The caller created the group, so build_dataset leaves it alive.
            self.assertTrue(outcome["group_alive"])
            self.assertEqual(outcome["count"], _NUM_CACHED)
        self.assertEqual(outcomes[0]["owned"] + outcomes[1]["owned"], _NUM_CACHED)
        self.assertGreater(min(outcomes[0]["owned"], outcomes[1]["owned"]), 0)
        # Every rank holds the same ids and the same bytes, so every row equals its owner's served row.
        self.assertTrue(torch.equal(outcomes[0]["keys"], outcomes[1]["keys"]))
        self.assertEqual(outcomes[0]["rows_digest"], outcomes[1]["rows_digest"])


if __name__ == "__main__":
    absltest.main()
