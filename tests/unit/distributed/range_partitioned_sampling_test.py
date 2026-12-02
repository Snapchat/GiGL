"""Sampling a range-partitioned graph must match sampling the same graph without row offsets.

Under a range partition book each rank's topology stores only the rows of the ids it owns and
records its range start as a row offset. Under a tensor partition book every rank stores a row
for every id. Each test builds the same three-partition graph both ways, samples it from every
rank, and compares the outputs exactly.
"""

import os
from typing import Any, Literal
from unittest import mock

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.data import Graph, Topology
from graphlearn_torch.distributed import (
    barrier,
    init_rpc,
    init_worker_group,
    shutdown_rpc,
)
from graphlearn_torch.partition import RangePartitionBook
from graphlearn_torch.sampler import NodeSamplerInput
from parameterized import param, parameterized

from gigl.distributed.base_sampler import (
    BaseDistNeighborSampler,
    _GlobalIdNeighborSampler,
    _is_range_partitioned_compact,
)
from gigl.distributed.constants import RANK_LOCAL_CSR_ROWS_ENV
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.dist_ppr_sampler import DistPPRNeighborSampler
from gigl.distributed.utils import get_free_port
from gigl.distributed.utils.degree import compute_and_broadcast_degree_tensor
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.types.graph import GraphPartitionData, PartitionOutput
from gigl.utils.csr import CompactTopology, get_compressed_id_offset
from tests.test_assets.test_case import TestCase

_USER = NodeType("user")
_FOLLOWS = EdgeType(_USER, Relation("follows"), _USER)
_LIKES = EdgeType(_USER, Relation("likes"), _USER)
# Uneven ranges. Nodes 27 to 29 have no edges, so the last rank ends in zero-degree rows.
_PARTITION_RANGES = [(0, 7), (7, 19), (19, 30)]
_NUM_NODES = 30
_NUM_PARTITIONS = 3
# Larger than any degree in the graph, so a fixed fanout returns every neighbor.
_LARGE_FANOUT = 64


def _edges(edge_type: EdgeType) -> torch.Tensor:
    """All edges of ``edge_type``, between nodes 0 to 26, with distinct (src, dst) pairs."""
    seed = 3
    if edge_type == _LIKES:
        seed = 5
    generator = torch.Generator().manual_seed(seed)
    pairs = torch.randint(0, 27, (2, 200), generator=generator)
    return torch.unique(pairs, dim=1)


def _partition_dataset(
    rank: int, edge_dir: Literal["in", "out"], range_partitioned: bool
) -> DistDataset:
    """The partition of ``rank``: each edge goes to the owner of the node it is sampled from.

    Both kinds of partition book assign the same nodes to the same ranks.
    """
    compressed = 0
    if edge_dir == "in":
        compressed = 1
    start, end = _PARTITION_RANGES[rank]
    partitioned_edge_index: dict[EdgeType, GraphPartitionData] = {}
    for edge_type in (_FOLLOWS, _LIKES):
        edges = _edges(edge_type)
        owned = (edges[compressed] >= start) & (edges[compressed] < end)
        partitioned_edge_index[edge_type] = GraphPartitionData(
            edge_index=edges[:, owned], edge_ids=None
        )
    if range_partitioned:
        node_partition_book = RangePartitionBook(
            partition_ranges=_PARTITION_RANGES, partition_idx=rank
        )
    else:
        node_partition_book = torch.zeros(_NUM_NODES, dtype=torch.int64)
        for partition_index, (range_start, range_end) in enumerate(_PARTITION_RANGES):
            node_partition_book[range_start:range_end] = partition_index
    partition_output = PartitionOutput(
        node_partition_book={_USER: node_partition_book},
        edge_partition_book=None,
        partitioned_edge_index=partitioned_edge_index,
        partitioned_node_features=None,
        partitioned_edge_features=None,
        partitioned_positive_labels=None,
        partitioned_negative_labels=None,
        partitioned_node_labels=None,
    )
    dataset = DistDataset(rank=rank, world_size=_NUM_PARTITIONS, edge_dir=edge_dir)
    # The samplers sample with edge ids, which the compact build stores only on request.
    dataset.build(partition_output=partition_output, retain_edge_ids=True)
    return dataset


def _to_lists(value: Any) -> Any:
    """Convert tensors, possibly nested in dicts and sampler outputs, to comparable lists."""
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _to_lists(item) for key, item in value.items()}
    if hasattr(value, "__dict__"):
        return {key: _to_lists(item) for key, item in vars(value).items()}
    return value


def _sample_on_partition(
    rank: int,
    rpc_port: int,
    process_group_ports: dict[tuple[Literal["in", "out"], bool, bool], int],
    output: dict,
) -> None:
    """Sample every node from this rank for each edge_dir, partition book kind and row layout.

    All six cases run in this one process, one after another, over a single RPC session
    (GLT cannot re-initialize RPC after a shutdown), so the module imports and RPC setup
    are paid once. Results are stored in ``output`` under
    (rank, edge_dir, range_partitioned, rank_local_rows).
    """
    init_worker_group(world_size=_NUM_PARTITIONS, rank=rank)
    init_rpc(master_addr="127.0.0.1", master_port=rpc_port, num_rpc_threads=4)
    for (
        edge_dir,
        range_partitioned,
        rank_local_rows,
    ), process_group_port in process_group_ports.items():
        output[(rank, edge_dir, range_partitioned, rank_local_rows)] = _sample_case(
            rank, process_group_port, edge_dir, range_partitioned, rank_local_rows
        )
    shutdown_rpc()


def _sample_case(
    rank: int,
    process_group_port: int,
    edge_dir: Literal["in", "out"],
    range_partitioned: bool,
    rank_local_rows: bool,
) -> dict[str, Any]:
    """Sample every node from this rank, through routing and directly, and return the results."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{process_group_port}",
        rank=rank,
        world_size=_NUM_PARTITIONS,
    )
    rank_local_rows_value = "off"
    if rank_local_rows:
        rank_local_rows_value = "on"
    # The dataset build reads the value when it runs.
    with mock.patch.dict(os.environ, {RANK_LOCAL_CSR_ROWS_ENV: rank_local_rows_value}):
        dataset = _partition_dataset(rank, edge_dir, range_partitioned)
    assert isinstance(dataset.graph, dict)
    start, end = _PARTITION_RANGES[rank]
    expected_offset = 0
    expected_rows = _NUM_NODES
    if range_partitioned:
        expected_rows = end
        if rank_local_rows:
            expected_offset = start
            expected_rows = end - start
    for graph in dataset.graph.values():
        assert get_compressed_id_offset(graph.topo) == expected_offset
        assert graph.topo.indptr.numel() == expected_rows + 1

    degrees = compute_and_broadcast_degree_tensor(dataset.graph, edge_dir)
    sampler = BaseDistNeighborSampler(
        data=dataset, num_neighbors=[-1], with_edge=True, concurrency=1
    )
    ppr_sampler = DistPPRNeighborSampler(
        data=dataset,
        num_neighbors=[-1],
        concurrency=1,
        degree_tensors=degrees,
        max_ppr_nodes=10,
    )
    sampler.start_loop()
    ppr_sampler.start_loop()
    barrier()
    # Every id: below this rank's range, in it (first and last owned rows), and above it.
    seeds = torch.arange(_NUM_NODES)
    result: dict[str, Any] = {"degrees": _to_lists(degrees)}
    for edge_type in (_FOLLOWS, _LIKES):
        for fanout in (-1, _LARGE_FANOUT):
            routed = sampler.run_task(
                coro=sampler._sample_one_hop(seeds, fanout, edge_type)
            )
            direct = sampler.sampler.sample_one_hop(seeds, fanout, edge_type)
            key = f"{edge_type}/{fanout}"
            result[f"routed/{key}"] = _to_lists(routed)
            result[f"direct/{key}"] = _to_lists(direct)
    ppr_output = ppr_sampler.run_task(
        coro=ppr_sampler._sample_from_nodes(
            NodeSamplerInput(node=seeds, input_type=_USER)
        )
    )
    result["ppr"] = _to_lists(ppr_output)
    barrier()
    sampler.shutdown_loop()
    ppr_sampler.shutdown_loop()
    torch.distributed.destroy_process_group()
    return result


def _run() -> dict[tuple[int, str, bool, bool], Any]:
    """Spawn the partitions once and return results keyed by (rank, edge_dir, range_partitioned, rank_local_rows)."""
    output = mp.Manager().dict()
    process_group_ports = {
        (edge_dir, range_partitioned, rank_local_rows): get_free_port()
        for edge_dir in ("in", "out")
        for range_partitioned, rank_local_rows in (
            (False, True),
            (True, True),
            (True, False),
        )
    }
    mp.spawn(
        _sample_on_partition,
        args=(get_free_port(), process_group_ports, output),
        nprocs=_NUM_PARTITIONS,
    )
    return dict(output)


def _assert_routed_hop_matches_edges(
    test: TestCase,
    routed: dict[str, Any],
    edge_type: EdgeType,
    edge_dir: str,
    case: str,
) -> None:
    """The routed full-fanout hop returns, for each seed in order, exactly its neighbors in the graph."""
    edges = _edges(edge_type)
    sampled_from, neighbor = 0, 1
    if edge_dir == "in":
        sampled_from, neighbor = 1, 0
    expected: dict[int, list[int]] = {seed: [] for seed in range(_NUM_NODES)}
    for source, destination in zip(
        edges[sampled_from].tolist(), edges[neighbor].tolist()
    ):
        expected[source].append(destination)
    position = 0
    for seed, count in enumerate(routed["nbr_num"]):
        got = sorted(routed["nbr"][position : position + count])
        test.assertEqual(got, sorted(expected[seed]), f"{case} seed {seed}")
        position += count
    test.assertEqual(position, len(routed["nbr"]), case)


class RangePartitionedSamplingTest(TestCase):
    def test_compressed_id_offsets_sample_exactly_as_rows_for_every_id(self) -> None:
        results = _run()
        for edge_dir in ("in", "out"):
            for rank in range(_NUM_PARTITIONS):
                every_row = results[(rank, edge_dir, False, True)]
                offset_rows = results[(rank, edge_dir, True, True)]
                self.assertEqual(set(offset_rows), set(every_row))
                for edge_type in (_FOLLOWS, _LIKES):
                    for kind, result in (("tensor", every_row), ("range", offset_rows)):
                        _assert_routed_hop_matches_edges(
                            self,
                            result[f"routed/{edge_type}/-1"],
                            edge_type,
                            edge_dir,
                            f"{kind} {edge_dir} rank {rank} {edge_type}",
                        )
                for key, expected in every_row.items():
                    self.assertEqual(
                        offset_rows[key], expected, f"{edge_dir} rank {rank} {key}"
                    )
                # With rank-local rows off, every rank has offset 0 and rows up to its range end.
                full_range_rows = results[(rank, edge_dir, True, False)]
                self.assertEqual(set(full_range_rows), set(every_row))
                for key, expected in every_row.items():
                    self.assertEqual(
                        full_range_rows[key], expected, f"{edge_dir} rank {rank} {key}"
                    )
            # The graph must give the samplers real work: some neighbors from every partition.
            sampled = results[(0, edge_dir, False, True)][f"routed/{_FOLLOWS}/-1"]
            self.assertGreater(len(sampled["nbr"]), _NUM_NODES)
            self.assertEqual(
                results[(0, edge_dir, False, True)]["degrees"]["user"][27:], [0, 0, 0]
            )


class GlobalIdNeighborSamplerTest(TestCase):
    """``_GlobalIdNeighborSampler`` on topologies with and without a row offset."""

    def _sampler(
        self,
        topology: Topology,
        is_range_partitioned_compact: bool,
        with_neg: bool = False,
    ) -> _GlobalIdNeighborSampler:
        return _GlobalIdNeighborSampler(
            Graph(topology, "CPU", None),
            [-1],
            device=torch.device("cpu"),
            with_neg=with_neg,
            is_range_partitioned_compact=is_range_partitioned_compact,
        )

    def test_sampling_takes_global_ids_on_a_compressed_id_offset(self) -> None:
        """Ids 7 to 9 are stored as rows 0 to 2."""
        topology = CompactTopology(
            torch.tensor([[0, 1], [0, 1]]),
            layout="CSR",
            num_rows=3,
            compressed_id_offset=7,
        )
        output = self._sampler(
            topology, is_range_partitioned_compact=True
        ).sample_one_hop(torch.tensor([0, 7, 8, 9, 10]), -1)
        self.assertEqual(output.nbr.tolist(), [0, 1])
        self.assertEqual(output.nbr_num.tolist(), [0, 1, 1, 0, 0])

    def test_glt_topology_samples_as_glt_does(self) -> None:
        """GLT's own build has no row offset; ids past its last row get no neighbors."""
        topology = Topology(edge_index=torch.tensor([[0, 1, 1], [2, 0, 2]]))
        seeds = torch.tensor([1, 0, 5])
        output = self._sampler(
            topology, is_range_partitioned_compact=False
        ).sample_one_hop(seeds, -1)
        self.assertEqual(output.nbr.tolist(), [0, 2, 2])
        self.assertEqual(output.nbr_num.tolist(), [2, 1, 0])

    def test_negative_sampling_raises_when_only_owned_rows_are_stored(self) -> None:
        topology = CompactTopology(
            torch.tensor([[0, 1], [0, 1]]), layout="CSR", compressed_id_offset=0
        )
        with self.assertRaises(ValueError):
            self._sampler(
                topology, is_range_partitioned_compact=True, with_neg=True
            ).lazy_init_neg_sampler()

    def test_subgraph_extraction_raises_when_only_owned_rows_are_stored(self) -> None:
        topology = CompactTopology(
            torch.tensor([[0, 1], [0, 1]]), layout="CSR", compressed_id_offset=0
        )
        with self.assertRaises(ValueError):
            self._sampler(topology, is_range_partitioned_compact=True).subgraph_op

    @parameterized.expand(
        [
            param("range_rank_0", rank=0, range_partitioned=True, expected=True),
            param("range_rank_1", rank=1, range_partitioned=True, expected=True),
            param("tensor_rank_1", rank=1, range_partitioned=False, expected=False),
        ]
    )
    def test_every_rank_of_a_range_partitioned_build_is_range_partitioned_compact(
        self, _name: str, rank: int, range_partitioned: bool, expected: bool
    ) -> None:
        dataset = _partition_dataset(rank, "out", range_partitioned)
        self.assertEqual(_is_range_partitioned_compact(dataset), expected)


if __name__ == "__main__":
    absltest.main()
