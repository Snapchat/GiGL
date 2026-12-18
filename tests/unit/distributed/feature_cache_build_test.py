"""The real ``build_dataset`` with ``num_cached_node_feature_rows``: each rank keeps the other rank's served rows."""

import os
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
    """Runs the real build_dataset on two ranks with the cache on and no caller group.

    Returns this rank's cached rows, and the served rows of every node it owns, for the other rank to check against.
    """
    # build_dataset creates its own group from these, as on a cluster.
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "2"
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
    all_ids = torch.arange(cached.num_nodes)
    owned_ids = all_ids[dataset.node_feat_pb[all_ids].to(torch.int64) == rank]
    outcome: dict[str, Any] = {
        "owners": (cached.keys // cached.num_nodes).clone(),
        "owners_match_the_partition_book": torch.equal(
            cached.keys // cached.num_nodes, dataset.node_feat_pb[ids].to(torch.int64)
        ),
        "keys_sorted": bool((cached.keys[1:] > cached.keys[:-1]).all()),
        "ids": ids.clone(),
        "rows": cached.rows.clone(),
        "owned_ids": owned_ids,
        "owned_rows": store.cpu_get(owned_ids),
        "shared": cached.keys.is_shared() and cached.rows.is_shared(),
        "group_alive": dist.is_initialized(),
    }
    results[rank] = outcome


class BuildDatasetWithFeatureCacheTest(TestCase):
    def test_each_rank_keeps_the_other_ranks_served_rows(self) -> None:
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
        for rank, outcome in outcomes.items():
            other = outcomes[1 - rank]
            self.assertTrue(outcome["owners_match_the_partition_book"])
            self.assertTrue(outcome["keys_sorted"])
            self.assertTrue(outcome["shared"])
            # build_dataset created the group itself, so it destroyed it.
            self.assertFalse(outcome["group_alive"])
            # A rank keeps only rows that the other rank owns.
            self.assertTrue(bool((outcome["owners"] == 1 - rank).all()))
            self.assertGreater(outcome["ids"].numel(), 0)
            position = torch.searchsorted(other["owned_ids"], outcome["ids"])
            self.assertTrue(torch.equal(other["owned_ids"][position], outcome["ids"]))
            self.assertTrue(torch.equal(outcome["rows"], other["owned_rows"][position]))
        # The two ranks keep disjoint parts of one selection.
        self.assertEqual(
            outcomes[0]["ids"].numel() + outcomes[1]["ids"].numel(), _NUM_CACHED
        )


if __name__ == "__main__":
    absltest.main()
