"""Hot feature rows must not change a batch, and must be read locally instead of being requested.

Each rank of a three-partition graph samples every seed with samplers built before and after the hot rows are
attached, and the collated batches are compared exactly. The remote node feature ids that each set of samplers sends
are counted, so the comparison cannot pass with the hot rows silently off.
"""

import os
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from typing import Any, Optional
from unittest import mock

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import (
    barrier,
    init_rpc,
    init_worker_group,
    shutdown_rpc,
)
from graphlearn_torch.sampler import NodeSamplerInput
from parameterized import parameterized

import gigl.distributed.utils.fused_feature as fused_feature_module
from gigl.distributed.constants import NATIVE_NEIGHBOR_LOOKUP_ENV
from gigl.distributed.dist_neighbor_sampler import DistNeighborSampler
from gigl.distributed.dist_ppr_sampler import DistPPRNeighborSampler
from gigl.distributed.sampler import NODE_PACKED_FEATURES_METADATA_KEY
from gigl.distributed.utils import get_free_ports
from gigl.distributed.utils.degree import compute_and_broadcast_degree_tensor
from gigl.distributed.utils.hot_feature_rows import build_hot_feature_rows
from gigl.src.common.types.graph_data import NodeType
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE
from tests.test_assets.test_case import TestCase
from tests.unit.distributed.native_feature_lookup_test import (
    _LARGE_FANOUT,
    _NODE_A,
    _NODE_AB,
    _NODE_D,
    _NODE_E,
    _NODE_TYPES,
    _NUM_NODES,
    _NUM_PARTITIONS,
    _partition_dataset,
)

_HOMOGENEOUS_SETTING: dict[str, Optional[int]] = {DEFAULT_HOMOGENEOUS_NODE_TYPE: 20}
# Types with raw, packed and label stores (a), raw only (a-b), packed and labels (d) and raw and packed (1:e).
_HETEROGENEOUS_SETTING: dict[str, Optional[int]] = {
    _NODE_A: 10,
    _NODE_AB: None,
    _NODE_D: 10,
    _NODE_E: 5,
}


@dataclass(frozen=True)
class _Config:
    heterogeneous: bool
    # The value of the native lookup switch: "off", or "" (unset, which is on).
    native_flag: str


def _sample_config(
    rank: int, config: _Config, requested_ids: dict[int, int]
) -> dict[str, Any]:
    """Samples every seed with and without hot rows, and returns both sets of batches and the remote ids sent."""
    os.environ[NATIVE_NEIGHBOR_LOOKUP_ENV] = config.native_flag
    dataset = _partition_dataset(rank, "out", True, True, config.heterogeneous)
    degrees = compute_and_broadcast_degree_tensor(dataset.graph, "out")

    def build_samplers(
        data: Any, collect_features: bool = True
    ) -> tuple[DistNeighborSampler, DistPPRNeighborSampler]:
        k_hop_sampler = DistNeighborSampler(
            data=data,
            num_neighbors=[_LARGE_FANOUT, _LARGE_FANOUT],
            with_edge=True,
            collect_features=collect_features,
            concurrency=1,
            device=torch.device("cpu"),
        )
        ppr_sampler = DistPPRNeighborSampler(
            data=data,
            num_neighbors=[-1],
            with_edge=True,
            collect_features=collect_features,
            concurrency=1,
            device=torch.device("cpu"),
            degree_tensors=degrees,
            max_ppr_nodes=12,
            num_neighbors_per_hop=_LARGE_FANOUT,
        )
        return k_hop_sampler, ppr_sampler

    def sample_all(
        k_hop_sampler: DistNeighborSampler, ppr_sampler: DistPPRNeighborSampler
    ) -> dict[str, dict[str, torch.Tensor]]:
        seeds = torch.arange(_NUM_NODES)
        input_types: list[Optional[NodeType]] = [None]
        if config.heterogeneous:
            input_types = list(_NODE_TYPES)
        messages: dict[str, dict[str, torch.Tensor]] = {}
        for name, sampler in (("khop", k_hop_sampler), ("ppr", ppr_sampler)):
            for input_type in input_types:
                if name == "ppr" and input_type not in (None, _NODE_A):
                    continue
                sampler_output = sampler.run_task(
                    coro=sampler._sample_from_nodes(
                        NodeSamplerInput(node=seeds, input_type=input_type)
                    )
                )
                message = sampler.run_task(coro=sampler._collate_fn(sampler_output))
                messages[f"{name}/{input_type}"] = dict(message)
        return messages

    def node_callee_ids(*samplers: Any) -> list[int]:
        return [sampler.dist_node_feature.rpc_callee_id for sampler in samplers]

    without_samplers = build_samplers(dataset)
    for sampler in without_samplers:
        sampler.start_loop()
    barrier()
    without_messages = sample_all(*without_samplers)
    barrier()
    without_remote_ids = sum(
        requested_ids.get(callee_id, 0)
        for callee_id in node_callee_ids(*without_samplers)
    )

    setting = _HETEROGENEOUS_SETTING if config.heterogeneous else _HOMOGENEOUS_SETTING
    dataset.hot_feature_rows = build_hot_feature_rows(dataset, setting)
    # Sampling workers receive the dataset through its IPC handle.
    rebuilt = ForkingPickler.loads(ForkingPickler.dumps(dataset))
    with_samplers = build_samplers(rebuilt)
    for sampler in with_samplers:
        sampler.start_loop()
    barrier()
    with_messages = sample_all(*with_samplers)
    barrier()
    with_remote_ids = sum(
        requested_ids.get(callee_id, 0) for callee_id in node_callee_ids(*with_samplers)
    )

    labels_only_samplers = build_samplers(rebuilt, collect_features=False)
    labels_only_hot_rows = [
        sampler.dist_node_feature._hot_rows for sampler in labels_only_samplers
    ]
    result = {
        "without": without_messages,
        "with": with_messages,
        "without_remote_ids": without_remote_ids,
        "with_remote_ids": with_remote_ids,
        "labels_only_hot_rows": labels_only_hot_rows,
        "attached_hot_types": [
            len(sampler.dist_node_feature._hot_rows) for sampler in with_samplers
        ],
    }
    barrier()
    for sampler in (*without_samplers, *with_samplers):
        sampler.shutdown_loop()
    return result


def _sample_on_partition(
    rank: int,
    rpc_port: int,
    process_group_port: int,
    configs: list[_Config],
    output: dict,
) -> None:
    """Samples every configuration, one after another, in one process group and one RPC group."""
    # The test graph is tiny, so the container headroom reserve would only make the memory check depend on the machine.
    os.environ["GIGL_RANDOM_ACCESS_HEADROOM_RESERVE_BYTES"] = "0"
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{process_group_port}",
        rank=rank,
        world_size=_NUM_PARTITIONS,
    )
    init_worker_group(world_size=_NUM_PARTITIONS, rank=rank)
    init_rpc(master_addr="127.0.0.1", master_port=rpc_port, num_rpc_threads=4)

    # Ids requested from other partitions, by the callee id of the lookup that asked.
    requested_ids: dict[int, int] = {}
    original_python_request = fused_feature_module.rpc_request_async
    original_native_request = fused_feature_module.lookup_remote

    def spy_python_request(worker_name, callee_id, args=None, kwargs=None):
        assert args is not None
        requested_ids[callee_id] = requested_ids.get(callee_id, 0) + len(args[0])
        return original_python_request(worker_name, callee_id, args=args, kwargs=kwargs)

    def spy_native_request(worker_name, lookup_id, input_type, ids):
        requested_ids[lookup_id] = requested_ids.get(lookup_id, 0) + len(ids)
        return original_native_request(worker_name, lookup_id, input_type, ids)

    spies = [
        mock.patch.object(
            fused_feature_module, "rpc_request_async", spy_python_request
        ),
        mock.patch.object(fused_feature_module, "lookup_remote", spy_native_request),
    ]
    for spy in spies:
        spy.start()

    for index, config in enumerate(configs):
        output[(index, rank)] = _sample_config(rank, config, requested_ids)
    for spy in spies:
        spy.stop()
    shutdown_rpc()
    torch.distributed.destroy_process_group()


_CONFIGS = [
    ("homogeneous_python_lookup", _Config(False, "off")),
    ("homogeneous_native_lookup", _Config(False, "")),
    ("heterogeneous_python_lookup", _Config(True, "off")),
    ("heterogeneous_native_lookup", _Config(True, "")),
]
_RESULTS: dict[_Config, dict[int, Any]] = {}
_SPAWN_ERROR: list[BaseException] = []


def _results(config: _Config) -> dict[int, Any]:
    """The result of a configuration on every rank; all configurations run together, once."""
    if _SPAWN_ERROR:
        raise _SPAWN_ERROR[0]
    if not _RESULTS:
        configs = [config for _, config in _CONFIGS]
        output = mp.Manager().dict()
        try:
            mp.spawn(
                _sample_on_partition,
                args=(*get_free_ports(num_ports=2), configs, output),
                nprocs=_NUM_PARTITIONS,
            )
        except Exception as error:
            _SPAWN_ERROR.append(error)
            raise
        for index, known in enumerate(configs):
            _RESULTS[known] = {
                rank: output[(index, rank)] for rank in range(_NUM_PARTITIONS)
            }
    return _RESULTS[config]


class HotFeatureRowsDifferentialTest(TestCase):
    @parameterized.expand(_CONFIGS)
    def test_batches_are_identical_with_hot_rows_on_and_off(
        self, _name: str, config: _Config
    ) -> None:
        for rank, result in _results(config).items():
            self.assertEqual(result["without"].keys(), result["with"].keys())
            packed_key_seen = False
            for name, without_message in result["without"].items():
                with_message = result["with"][name]
                self.assertEqual(without_message.keys(), with_message.keys())
                for key, without_value in without_message.items():
                    with_value = with_message[key]
                    self.assertEqual(with_value.dtype, without_value.dtype)
                    self.assertTrue(
                        torch.equal(with_value, without_value),
                        f"rank {rank} {name} {key}",
                    )
                    if NODE_PACKED_FEATURES_METADATA_KEY in key:
                        packed_key_seen = True
            self.assertTrue(packed_key_seen)

    @parameterized.expand(_CONFIGS)
    def test_fewer_remote_ids_are_requested(self, _name: str, config: _Config) -> None:
        for result in _results(config).values():
            self.assertGreater(result["without_remote_ids"], 0)
            self.assertLess(result["with_remote_ids"], result["without_remote_ids"])
            self.assertEqual(
                result["attached_hot_types"],
                [
                    len(
                        _HETEROGENEOUS_SETTING
                        if config.heterogeneous
                        else _HOMOGENEOUS_SETTING
                    )
                ]
                * 2,
            )

    @parameterized.expand(_CONFIGS)
    def test_labels_only_samplers_ignore_hot_rows(
        self, _name: str, config: _Config
    ) -> None:
        for result in _results(config).values():
            self.assertEqual(result["labels_only_hot_rows"], [{}, {}])


if __name__ == "__main__":
    absltest.main()
