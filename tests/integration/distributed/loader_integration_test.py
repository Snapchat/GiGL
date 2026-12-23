"""Neighbor and anchor-based link prediction loaders on two ranks, each holding one partition of a real dataset.

Each rank builds its partition with ``num_cached_node_feature_rows``, then iterates a ``DistNeighborLoader`` and a ``DistABLPLoader`` in turns, like a
training script with a train and a validation loader.

Every rank records a digest of each node's feature row in every batch.
At the end, every node must have the same row on every rank and in every loader, whether it was read locally, from the
cache, or from its owner over RPC.
"""

import datetime
import hashlib
import itertools
import time
from typing import Any, Final, Optional, Union
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import shutdown_rpc
from parameterized import param, parameterized
from torch_geometric.data import Data, HeteroData

from gigl.common.data.loader_types import SerializedTFRecordInfo
from gigl.distributed.dataset_factory import build_dataset
from gigl.distributed.dist_ablp_neighborloader import DistABLPLoader
from gigl.distributed.distributed_neighborloader import DistNeighborLoader
from gigl.distributed.utils import get_free_port
from gigl.distributed.utils.fused_feature import CachedFeatureRows
from gigl.distributed.utils.serialized_graph_metadata_translator import (
    convert_pb_to_serialized_graph_metadata,
)
from gigl.src.common.types.graph_data import NodeType
from gigl.src.common.types.pb_wrappers.gbml_config import GbmlConfigPbWrapper
from gigl.src.mocking.lib.mocked_dataset_resources import MockedDatasetInfo
from gigl.src.mocking.lib.versioning import get_mocked_dataset_artifact_metadata
from gigl.src.mocking.mocking_assets.mocked_datasets_for_pipeline_tests import (
    CORA_USER_DEFINED_NODE_ANCHOR_MOCKED_DATASET_INFO,
    DBLP_GRAPH_NODE_ANCHOR_MOCKED_DATASET_INFO,
)
from gigl.types.graph import (
    DEFAULT_HOMOGENEOUS_NODE_TYPE,
    is_label_edge_type,
    to_homogeneous,
)
from gigl.utils.data_splitters import DistNodeAnchorLinkSplitter
from tests.test_assets.test_case import TestCase

_WORLD_SIZE: Final[int] = 2
_BATCH_SIZE: Final[int] = 16
_NUM_CACHED_ROWS: Final[int] = 500
# A collective that waits longer than this fails, so a rank that dies does not hang the other.
_PROCESS_GROUP_TIMEOUT: Final[datetime.timedelta] = datetime.timedelta(minutes=2)
# Bounds the whole test, because a hang in RPC or in the sampling workers is outside the process group's timeout.
# One dataset takes about 2 minutes locally.
_TEST_TIMEOUT_SECONDS: Final[int] = 6 * 60


def _record_rows(
    datum: Union[Data, HeteroData], digests: dict[str, dict[int, str]]
) -> None:
    """Adds a digest of every node's feature row to ``digests``.

    Asserts that a node seen before has the same row.
    """
    if isinstance(datum, HeteroData):
        stores = [(str(node_type), datum[node_type]) for node_type in datum.node_types]
    else:
        stores = [(str(DEFAULT_HOMOGENEOUS_NODE_TYPE), datum)]
    for node_type, store in stores:
        if "x" not in store:
            continue
        seen = digests.setdefault(node_type, {})
        for node_id, row in zip(store.node.tolist(), store.x):
            digest = hashlib.sha256(row.contiguous().numpy().tobytes()).hexdigest()
            assert seen.setdefault(node_id, digest) == digest, (
                f"node {node_id} of {node_type} has two different feature rows"
            )


def _run_loaders(
    rank: int,
    port: int,
    mocked_dataset_info: MockedDatasetInfo,
    results: dict,
) -> None:
    """Builds this rank's partition, runs both loaders in turns, and puts what it saw in ``results[rank]``."""
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=_WORLD_SIZE,
        timeout=_PROCESS_GROUP_TIMEOUT,
    )
    gbml_config_pb_wrapper = GbmlConfigPbWrapper.get_gbml_config_pb_wrapper_from_uri(
        gbml_config_uri=get_mocked_dataset_artifact_metadata()[
            mocked_dataset_info.name
        ].frozen_gbml_config_uri
    )
    serialized_graph_metadata = convert_pb_to_serialized_graph_metadata(
        preprocessed_metadata_pb_wrapper=gbml_config_pb_wrapper.preprocessed_metadata_pb_wrapper,
        graph_metadata_pb_wrapper=gbml_config_pb_wrapper.graph_metadata_pb_wrapper,
        tfrecord_uri_pattern=".*.tfrecord(.gz)?$",
    )
    node_entity_info = serialized_graph_metadata.node_entity_info
    is_heterogeneous = not isinstance(node_entity_info, SerializedTFRecordInfo)
    supervision_edge_types = (
        gbml_config_pb_wrapper.task_metadata_pb_wrapper.get_supervision_edge_types()
    )
    ssl_positive_label_percentage: Optional[float] = None
    num_cached_rows: Union[int, dict[NodeType, int]] = _NUM_CACHED_ROWS
    if is_heterogeneous:
        ssl_positive_label_percentage = 0.1
        assert not isinstance(node_entity_info, SerializedTFRecordInfo)
        num_cached_rows = {}
        for node_type, info in node_entity_info.items():
            if info.feature_keys or info.packed_feature_key:
                num_cached_rows[node_type] = _NUM_CACHED_ROWS
    splitter = DistNodeAnchorLinkSplitter(
        sampling_direction="in",
        supervision_edge_types=supervision_edge_types if is_heterogeneous else None,
        should_convert_labels_to_edges=True,
    )
    dataset = build_dataset(
        serialized_graph_metadata=serialized_graph_metadata,
        sample_edge_direction="in",
        splitter=splitter,
        _ssl_positive_label_percentage=ssl_positive_label_percentage,
        num_cached_node_feature_rows=num_cached_rows,
    )
    cached_node_features = dataset.cached_node_features
    assert cached_node_features is not None
    assert not isinstance(cached_node_features, CachedFeatureRows)
    assert isinstance(dataset.graph, dict)
    train_node_ids = dataset.train_node_ids
    assert train_node_ids is not None
    assert not isinstance(train_node_ids, torch.Tensor)
    assert dataset.node_feat_pb is not None

    loader_options: dict[str, Any] = {
        "batch_size": _BATCH_SIZE,
        "pin_memory_device": torch.device("cpu"),
    }
    ablp_options: dict[str, Any] = {}
    if is_heterogeneous:
        supervision_edge_type = supervision_edge_types[0]
        anchor_node_type = supervision_edge_type.src_node_type
        supervision_node_type = supervision_edge_type.dst_node_type
        num_neighbors: Any = {}
        for edge_type in dataset.graph.keys():
            if not is_label_edge_type(edge_type):
                num_neighbors[edge_type] = [2, 2]
        anchors = train_node_ids[anchor_node_type]
        input_nodes: Any = (anchor_node_type, anchors)
        ablp_options["supervision_edge_type"] = supervision_edge_type
    else:
        num_neighbors = [2, 2]
        anchors = to_homogeneous(train_node_ids)
        input_nodes = anchors
    # The loaders treat ranks with the same IP address as processes of one machine, which share one partition.
    # Give each rank its own loopback address, so each rank is one machine with its own partition.
    with mock.patch(
        "gigl.distributed.utils.get_internal_ip_from_all_ranks",
        return_value=[f"127.0.0.{other_rank + 1}" for other_rank in range(_WORLD_SIZE)],
    ):
        neighbor_loader = DistNeighborLoader(
            dataset=dataset,
            num_neighbors=num_neighbors,
            input_nodes=input_nodes,
            **loader_options,
        )
        ablp_loader = DistABLPLoader(
            dataset=dataset,
            num_neighbors=num_neighbors,
            input_nodes=input_nodes,
            **ablp_options,
            **loader_options,
        )

    neighbor_batch_count, ablp_batch_count = 0, 0
    digests: dict[str, dict[int, str]] = {}
    # One batch of each loader in turn; the loader that runs out first gives None.
    for neighbor_datum, ablp_datum in itertools.zip_longest(
        neighbor_loader, ablp_loader
    ):
        if neighbor_datum is not None:
            neighbor_batch_count += 1
            _record_rows(neighbor_datum, digests)
        if ablp_datum is None:
            continue
        ablp_batch_count += 1
        _record_rows(ablp_datum, digests)
        assert isinstance(ablp_datum.y_positive, dict)
        if is_heterogeneous:
            assert isinstance(ablp_datum, HeteroData)
            num_supervision_nodes = len(ablp_datum[supervision_node_type].node)
            for anchor, positives in ablp_datum.y_positive.items():
                assert anchor < len(ablp_datum[anchor_node_type].batch)
                assert torch.all(positives < num_supervision_nodes)
        else:
            assert isinstance(ablp_datum, Data)
            assert isinstance(ablp_datum.y_negative, dict)
            assert ablp_datum.y_positive.keys() == ablp_datum.y_negative.keys()

    # Count the nodes seen that the other rank owns, so the test cannot pass without reading over RPC.
    # Count the ones that the cache holds too, so it cannot pass with the cache unused.
    remote_nodes_seen = 0
    cached_remote_nodes_seen = 0
    for node_type, rows in digests.items():
        partition_book = dataset.node_feat_pb
        if isinstance(partition_book, dict):
            partition_book = partition_book[NodeType(node_type)]
        seen_ids = torch.tensor(list(rows.keys()), dtype=torch.int64)
        is_remote = partition_book[seen_ids] != rank
        remote_nodes_seen += int(is_remote.sum())
        if NodeType(node_type) in cached_node_features:
            cached = cached_node_features[NodeType(node_type)]
            is_cached = torch.isin(seen_ids, cached.keys % cached.num_nodes)
            cached_remote_nodes_seen += int((is_remote & is_cached).sum())
    results[rank] = {
        "neighbor_batch_count": neighbor_batch_count,
        "ablp_batch_count": ablp_batch_count,
        "expected_batches": -(-anchors.numel() // _BATCH_SIZE),
        "digests": digests,
        "remote_nodes_seen": remote_nodes_seen,
        "cached_remote_nodes_seen": cached_remote_nodes_seen,
    }
    # The other rank may still sample from this one.
    dist.barrier()
    shutdown_rpc()
    dist.destroy_process_group()


class LoaderIntegrationTest(TestCase):
    @parameterized.expand(
        [
            param(
                "cora_labeled_homogeneous",
                mocked_dataset_info=CORA_USER_DEFINED_NODE_ANCHOR_MOCKED_DATASET_INFO,
            ),
            param(
                "dblp_heterogeneous",
                mocked_dataset_info=DBLP_GRAPH_NODE_ANCHOR_MOCKED_DATASET_INFO,
            ),
        ]
    )
    def test_both_loaders_on_two_ranks(
        self, _name: str, mocked_dataset_info: MockedDatasetInfo
    ) -> None:
        with mp.Manager() as manager:
            results = manager.dict()
            context = mp.spawn(
                _run_loaders,
                args=(get_free_port(), mocked_dataset_info, results),
                nprocs=_WORLD_SIZE,
                join=False,
            )
            deadline = time.monotonic() + _TEST_TIMEOUT_SECONDS
            # join raises if a rank failed, and returns True once every rank is done.
            while not context.join(timeout=max(0.0, deadline - time.monotonic())):
                if time.monotonic() >= deadline:
                    for process in context.processes:
                        process.kill()
                    self.fail(f"The ranks did not finish in {_TEST_TIMEOUT_SECONDS} s.")
            outcomes = dict(results)
        for outcome in outcomes.values():
            self.assertEqual(
                outcome["neighbor_batch_count"], outcome["expected_batches"]
            )
            self.assertEqual(outcome["ablp_batch_count"], outcome["expected_batches"])
            self.assertGreater(outcome["remote_nodes_seen"], 0)
            self.assertGreater(outcome["cached_remote_nodes_seen"], 0)
        # A node read by both ranks has the same feature row on both.
        first, second = outcomes[0]["digests"], outcomes[1]["digests"]
        shared_nodes = 0
        for node_type in first.keys() & second.keys():
            for node_id in first[node_type].keys() & second[node_type].keys():
                self.assertEqual(
                    first[node_type][node_id],
                    second[node_type][node_id],
                    f"node {node_id} of {node_type}",
                )
                shared_nodes += 1
        self.assertGreater(shared_nodes, 0)


if __name__ == "__main__":
    absltest.main()
