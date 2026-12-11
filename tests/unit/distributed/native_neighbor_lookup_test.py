"""The native neighbor lookup must sample exactly what GLT's sampler and Python callee sample.

The multi-process tests build one three-partition graph with node features, homogeneous or heterogeneous, sample it
from every rank with ``GIGL_NATIVE_NEIGHBOR_LOOKUP`` off and then on, and compare one-hop neighbors, k-hop samples,
PPR tokens and scores, and the collated message with features, exactly.
"""

import os
from typing import Any, Literal, Optional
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

import gigl.distributed.base_sampler as base_sampler_module
from gigl.distributed.base_sampler import (
    BaseDistNeighborSampler,
    _GlobalIdNeighborSampler,
)
from gigl.distributed.constants import (
    NATIVE_NEIGHBOR_LOOKUP_ENV,
    resolve_native_neighbor_lookup,
)
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.dist_neighbor_sampler import DistNeighborSampler
from gigl.distributed.dist_ppr_sampler import DistPPRNeighborSampler
from gigl.distributed.utils import get_free_port
from gigl.distributed.utils import (
    native_neighbor_lookup as native_neighbor_lookup_module,
)
from gigl.distributed.utils.degree import compute_and_broadcast_degree_tensor
from gigl.distributed.utils.native_neighbor_lookup import (
    _edge_type_key,
    lookup_local,
    register_partition_csr,
)
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.types.graph import FeaturePartitionData, GraphPartitionData, PartitionOutput
from tests.test_assets.test_case import TestCase

_USER = NodeType("user")
_FOLLOWS = EdgeType(_USER, Relation("follows"), _USER)
_LIKES = EdgeType(_USER, Relation("likes"), _USER)
_ABC = EdgeType(NodeType("a"), Relation("b"), NodeType("c"))
_PARTITION_RANGES = [(0, 37), (37, 101), (101, 150)]
_NUM_NODES = 150
_NUM_PARTITIONS = 3
# Larger than any degree in the graph, so the fanout returns every neighbor.
_LARGE_FANOUT = 1000
# Smaller than many degrees, so those lists are sub-sampled.
_SMALL_FANOUT = 2


def _edges(edge_type: Optional[EdgeType]) -> torch.Tensor:
    """Distinct (src, dst) pairs between nodes 0 to 139; nodes 140 to 149 have no edges."""
    seed = 11
    if edge_type == _LIKES:
        seed = 13
    generator = torch.Generator().manual_seed(seed)
    # Skewed sources give a spread of degrees, including some above _SMALL_FANOUT and some zero.
    sources = (torch.rand(3000, generator=generator) ** 2 * 140).long()
    destinations = torch.randint(0, 140, (3000,), generator=generator)
    return torch.unique(torch.stack([sources, destinations]), dim=1)


def _edge_types(heterogeneous: bool) -> list[Optional[EdgeType]]:
    if heterogeneous:
        return [_FOLLOWS, _LIKES]
    return [None]


def _partition_dataset(
    rank: int,
    edge_dir: Literal["in", "out"],
    range_partitioned: bool,
    heterogeneous: bool,
) -> DistDataset:
    """The partition of ``rank``; node ``i`` has feature row ``[i, -i, 0.5 * i]``."""
    compressed = 0
    if edge_dir == "in":
        compressed = 1
    start, end = _PARTITION_RANGES[rank]

    def owned_edges(edge_type: Optional[EdgeType]) -> GraphPartitionData:
        edges = _edges(edge_type)
        owned = (edges[compressed] >= start) & (edges[compressed] < end)
        edge_index = edges[:, owned]
        if range_partitioned:
            # int32 ids give the compact build int32 column ids; the tensor-book case keeps int64.
            edge_index = edge_index.to(torch.int32)
        return GraphPartitionData(edge_index=edge_index, edge_ids=None)

    node_partition_book: Any
    if range_partitioned:
        node_partition_book = RangePartitionBook(
            partition_ranges=_PARTITION_RANGES, partition_idx=rank
        )
    else:
        node_partition_book = torch.zeros(_NUM_NODES, dtype=torch.int64)
        for partition_index, (range_start, range_end) in enumerate(_PARTITION_RANGES):
            node_partition_book[range_start:range_end] = partition_index
    owned_nodes = torch.arange(start, end)
    features = FeaturePartitionData(
        feats=torch.stack(
            [owned_nodes.float(), -owned_nodes.float(), 0.5 * owned_nodes.float()],
            dim=1,
        ),
        ids=owned_nodes,
    )
    if heterogeneous:
        partition_output = PartitionOutput(
            node_partition_book={_USER: node_partition_book},
            edge_partition_book=None,
            partitioned_edge_index={
                _FOLLOWS: owned_edges(_FOLLOWS),
                _LIKES: owned_edges(_LIKES),
            },
            partitioned_node_features={_USER: features},
            partitioned_edge_features=None,
            partitioned_positive_labels=None,
            partitioned_negative_labels=None,
            partitioned_node_labels=None,
        )
    else:
        partition_output = PartitionOutput(
            node_partition_book=node_partition_book,
            edge_partition_book=None,
            partitioned_edge_index=owned_edges(None),
            partitioned_node_features=features,
            partitioned_edge_features=None,
            partitioned_positive_labels=None,
            partitioned_negative_labels=None,
            partitioned_node_labels=None,
        )
    dataset = DistDataset(rank=rank, world_size=_NUM_PARTITIONS, edge_dir=edge_dir)
    dataset.build(partition_output=partition_output, retain_edge_ids=True)
    return dataset


def _to_lists(value: Any) -> Any:
    """Convert tensors, possibly nested in dicts and sampler outputs, to comparable values."""
    if isinstance(value, torch.Tensor):
        return (str(value.dtype), value.tolist())
    if isinstance(value, dict):
        return {str(key): _to_lists(item) for key, item in value.items()}
    if hasattr(value, "__dict__"):
        return {key: _to_lists(item) for key, item in vars(value).items()}
    return value


def _sample_on_partition(
    rank: int,
    rpc_port: int,
    process_group_port: int,
    edge_dir: Literal["in", "out"],
    range_partitioned: bool,
    heterogeneous: bool,
    with_edge: bool,
    flag_value: str,
    unsupported_rank: Optional[int],
    raising_rank: Optional[int],
    output: dict,
) -> None:
    """Samples every node from this rank with the native neighbor lookup on or off and records the results."""
    os.environ[NATIVE_NEIGHBOR_LOOKUP_ENV] = flag_value
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{process_group_port}",
        rank=rank,
        world_size=_NUM_PARTITIONS,
    )
    init_worker_group(world_size=_NUM_PARTITIONS, rank=rank)
    init_rpc(master_addr="127.0.0.1", master_port=rpc_port, num_rpc_threads=4)
    dataset = _partition_dataset(rank, edge_dir, range_partitioned, heterogeneous)
    degrees = compute_and_broadcast_degree_tensor(dataset.graph, edge_dir)
    input_type: Optional[NodeType] = None
    if heterogeneous:
        input_type = _USER

    # A rank that cannot serve the native path, as a GPU sampler cannot.
    register_patch = mock.patch.object(
        base_sampler_module,
        "register_partition_csr",
        return_value="the sampler device is cuda:0, not CPU",
    )
    if rank == unsupported_rank:
        register_patch.start()
    # A rank whose registration raises.
    raising_patch = mock.patch.object(
        native_neighbor_lookup_module.native_lookup,
        "register_csr",
        side_effect=ValueError("registration failed"),
    )
    if rank == raising_rank:
        raising_patch.start()
    if unsupported_rank is not None or raising_rank is not None:
        # Every rank must raise from the first sampler, and none may hang.
        try:
            BaseDistNeighborSampler(
                data=dataset,
                num_neighbors=[-1],
                with_edge=with_edge,
                concurrency=1,
                device=torch.device("cpu"),
            )
        except RuntimeError as error:
            output[rank] = {"error": str(error)}
        else:
            output[rank] = {"error": None}
        if rank == unsupported_rank:
            register_patch.stop()
        if rank == raising_rank:
            raising_patch.stop()
        shutdown_rpc()
        torch.distributed.destroy_process_group()
        return
    # Production samplers run on the CPU; this keeps the test independent of the machine's GPU.
    one_hop_sampler = BaseDistNeighborSampler(
        data=dataset,
        num_neighbors=[-1],
        with_edge=with_edge,
        concurrency=1,
        device=torch.device("cpu"),
    )
    k_hop_sampler = DistNeighborSampler(
        data=dataset,
        num_neighbors=[_LARGE_FANOUT, _LARGE_FANOUT],
        with_edge=with_edge,
        collect_features=True,
        concurrency=1,
        device=torch.device("cpu"),
    )
    ppr_sampler = DistPPRNeighborSampler(
        data=dataset,
        num_neighbors=[-1],
        with_edge=with_edge,
        collect_features=True,
        concurrency=1,
        device=torch.device("cpu"),
        degree_tensors=degrees,
        max_ppr_nodes=12,
        num_neighbors_per_hop=_LARGE_FANOUT,
    )
    samplers = [one_hop_sampler, k_hop_sampler, ppr_sampler]
    for sampler in samplers:
        sampler.start_loop()
    barrier()

    # GLT's Python neighbor requests go to the multi-edge-type callee, which delegates to the sampling callee.
    sampling_callee_ids = {
        sampler.rpc_multi_etype_callee_id for sampler in samplers
    } | {sampler.rpc_sample_callee_id for sampler in samplers}
    python_requests: list[int] = []
    native_requests: list[int] = []
    local_native_lookups: list[int] = []
    glt_local_one_hops: list[int] = []
    original_python_request = base_sampler_module.rpc_request_async
    original_native_request = base_sampler_module.lookup_remote
    original_local_lookup = base_sampler_module.lookup_local
    original_glt_one_hop = _GlobalIdNeighborSampler.sample_one_hop

    def spy_python_request(worker_name, callee_id, args=None, kwargs=None):
        python_requests.append(callee_id)
        return original_python_request(worker_name, callee_id, args=args, kwargs=kwargs)

    def spy_native_request(worker_name, sampler_id, etypes, ids_per_edge_type, req_num):
        native_requests.append(sampler_id)
        return original_native_request(
            worker_name, sampler_id, etypes, ids_per_edge_type, req_num
        )

    def spy_local_lookup(sampler_id, etype, ids, req_num):
        local_native_lookups.append(sampler_id)
        return original_local_lookup(sampler_id, etype, ids, req_num)

    def spy_glt_one_hop(sampler_self, input_seeds, req_num, etype=None):
        glt_local_one_hops.append(req_num)
        return original_glt_one_hop(sampler_self, input_seeds, req_num, etype)

    seeds = torch.arange(_NUM_NODES)
    result: dict[str, Any] = {}
    with (
        mock.patch.object(base_sampler_module, "rpc_request_async", spy_python_request),
        mock.patch.object(base_sampler_module, "lookup_remote", spy_native_request),
        mock.patch.object(base_sampler_module, "lookup_local", spy_local_lookup),
        mock.patch.object(_GlobalIdNeighborSampler, "sample_one_hop", spy_glt_one_hop),
    ):
        for edge_type in _edge_types(heterogeneous):
            for fanout in (-1, _LARGE_FANOUT):
                routed = one_hop_sampler.run_task(
                    coro=one_hop_sampler._sample_one_hop(seeds, fanout, edge_type)
                )
                result[f"routed/{edge_type}/{fanout}"] = _to_lists(routed)
            subsampled = one_hop_sampler.run_task(
                coro=one_hop_sampler._sample_one_hop(seeds, _SMALL_FANOUT, edge_type)
            )
            result[f"subsampled/{edge_type}"] = _to_lists(subsampled)
        for name, sampler in (("khop", k_hop_sampler), ("ppr", ppr_sampler)):
            sampler_output = sampler.run_task(
                coro=sampler._sample_from_nodes(
                    NodeSamplerInput(node=seeds, input_type=input_type)
                )
            )
            result[f"{name}/output"] = _to_lists(sampler_output)
            message = sampler.run_task(coro=sampler._collate_fn(sampler_output))
            result[f"{name}/message"] = _to_lists(message)
    barrier()
    result["indices_dtypes"] = []
    if isinstance(dataset.graph, dict):
        for graph in dataset.graph.values():
            result["indices_dtypes"].append(str(graph.topo.indices.dtype))
    elif dataset.graph is not None:
        result["indices_dtypes"].append(str(dataset.graph.topo.indices.dtype))
    result["native_flags"] = [sampler._native_neighbor_lookup for sampler in samplers]
    result["python_neighbor_requests"] = sum(
        1 for callee_id in python_requests if callee_id in sampling_callee_ids
    )
    result["native_neighbor_requests"] = len(native_requests)
    result["local_native_lookups"] = len(local_native_lookups)
    result["glt_local_one_hops"] = len(glt_local_one_hops)
    output[rank] = result
    barrier()
    for sampler in samplers:
        sampler.shutdown_loop()
    shutdown_rpc()
    torch.distributed.destroy_process_group()


def _run(
    edge_dir: Literal["in", "out"],
    range_partitioned: bool,
    heterogeneous: bool,
    with_edge: bool,
    flag_value: str,
    unsupported_rank: Optional[int] = None,
    raising_rank: Optional[int] = None,
) -> dict[int, Any]:
    output = mp.Manager().dict()
    mp.spawn(
        _sample_on_partition,
        args=(
            get_free_port(),
            get_free_port(),
            edge_dir,
            range_partitioned,
            heterogeneous,
            with_edge,
            flag_value,
            unsupported_rank,
            raising_rank,
            output,
        ),
        nprocs=_NUM_PARTITIONS,
    )
    return dict(output)


def _neighbor_sets(
    edge_type: Optional[EdgeType], edge_dir: Literal["in", "out"]
) -> dict[int, set[int]]:
    edges = _edges(edge_type)
    compressed, other = 0, 1
    if edge_dir == "in":
        compressed, other = 1, 0
    neighbors: dict[int, set[int]] = {node: set() for node in range(_NUM_NODES)}
    for source, destination in zip(edges[compressed].tolist(), edges[other].tolist()):
        neighbors[source].add(destination)
    return neighbors


class NativeNeighborLookupParityTest(TestCase):
    def _assert_same_samples(
        self,
        python_result: dict[str, Any],
        native_result: dict[str, Any],
        rank: int,
        heterogeneous: bool,
        edge_dir: Literal["in", "out"],
    ) -> None:
        for result_key, expected in python_result.items():
            if result_key.startswith(("routed", "khop", "ppr")):
                self.assertEqual(
                    native_result[result_key], expected, f"rank {rank} {result_key}"
                )
        # Sub-sampled lists draw differently, but keep counts and draw from the row.
        for edge_type in _edge_types(heterogeneous):
            key = f"subsampled/{edge_type}"
            self.assertEqual(
                native_result[key]["nbr_num"], python_result[key]["nbr_num"]
            )
            neighbor_sets = _neighbor_sets(edge_type, edge_dir)
            _, counts = native_result[key]["nbr_num"]
            _, neighbors = native_result[key]["nbr"]
            position = 0
            for node, count in enumerate(counts):
                self.assertEqual(count, min(_SMALL_FANOUT, len(neighbor_sets[node])))
                for neighbor in neighbors[position : position + count]:
                    self.assertIn(neighbor, neighbor_sets[node])
                position += count

    @parameterized.expand(
        [
            param(
                "hetero_range_out_edges",
                edge_dir="out",
                range_partitioned=True,
                heterogeneous=True,
                with_edge=True,
            ),
            param(
                "hetero_range_in_no_edges",
                edge_dir="in",
                range_partitioned=True,
                heterogeneous=True,
                with_edge=False,
            ),
            param(
                "hetero_tensor_book_out",
                edge_dir="out",
                range_partitioned=False,
                heterogeneous=True,
                with_edge=False,
            ),
            param(
                "homo_range_out_edges",
                edge_dir="out",
                range_partitioned=True,
                heterogeneous=False,
                with_edge=True,
            ),
            param(
                "homo_tensor_book_in",
                edge_dir="in",
                range_partitioned=False,
                heterogeneous=False,
                with_edge=False,
            ),
        ]
    )
    def test_native_path_samples_exactly_as_the_python_path(
        self,
        _name: str,
        edge_dir: Literal["in", "out"],
        range_partitioned: bool,
        heterogeneous: bool,
        with_edge: bool,
    ) -> None:
        python_path = _run(
            edge_dir, range_partitioned, heterogeneous, with_edge, flag_value="off"
        )
        # Unset is on.
        native_path = _run(
            edge_dir, range_partitioned, heterogeneous, with_edge, flag_value=""
        )
        for rank in range(_NUM_PARTITIONS):
            python_result = python_path[rank]
            native_result = native_path[rank]
            # Which path served the requests.
            self.assertEqual(python_result["native_flags"], [False, False, False])
            self.assertEqual(native_result["native_flags"], [True, True, True])
            self.assertGreater(python_result["python_neighbor_requests"], 0)
            self.assertEqual(python_result["native_neighbor_requests"], 0)
            self.assertEqual(native_result["python_neighbor_requests"], 0)
            self.assertGreater(native_result["native_neighbor_requests"], 0)
            # Local nodes use the same kernel, and GLT's local sampler is not used.
            self.assertGreater(native_result["local_native_lookups"], 0)
            self.assertEqual(native_result["glt_local_one_hops"], 0)
            self.assertEqual(python_result["local_native_lookups"], 0)
            self.assertGreater(python_result["glt_local_one_hops"], 0)
            self._assert_same_samples(
                python_result, native_result, rank, heterogeneous, edge_dir
            )
        # The graph gives the samplers real work: remote neighbors and some sub-sampled lists.
        first_edge_type = _edge_types(heterogeneous)[0]
        _, all_neighbors = python_path[0][f"routed/{first_edge_type}/-1"]["nbr"]
        self.assertGreater(len(all_neighbors), 10 * _NUM_NODES)
        expected_dtype = "torch.int64"
        if range_partitioned:
            expected_dtype = "torch.int32"
        self.assertEqual(
            python_path[0]["indices_dtypes"],
            [expected_dtype] * len(_edge_types(heterogeneous)),
        )

    def test_one_rank_that_cannot_serve_makes_every_rank_raise(self) -> None:
        results = _run(
            "out",
            True,
            heterogeneous=True,
            with_edge=True,
            flag_value="on",
            unsupported_rank=1,
        )
        for rank in range(_NUM_PARTITIONS):
            self.assertIsNotNone(results[rank]["error"])
            self.assertIn(NATIVE_NEIGHBOR_LOOKUP_ENV, results[rank]["error"])

    def test_one_rank_whose_registration_raises_makes_every_rank_raise(self) -> None:
        results = _run(
            "out",
            True,
            heterogeneous=True,
            with_edge=True,
            flag_value="on",
            raising_rank=1,
        )
        for rank in range(_NUM_PARTITIONS):
            self.assertIsNotNone(results[rank]["error"])
            self.assertIn(NATIVE_NEIGHBOR_LOOKUP_ENV, results[rank]["error"])


class NativeLookupTest(TestCase):
    """The C++ lookup against GLT's semantics on hand-made CSRs, in one process."""

    def setUp(self) -> None:
        super().setUp()
        import gigl_core.neighbor_lookup as native

        self.native = native

    def tearDown(self) -> None:
        self.native.unregister_csr(7)
        super().tearDown()

    @parameterized.expand(
        [
            param(
                "int32_indices_int32_indptr",
                dtype=torch.int32,
                indptr_dtype=torch.int32,
            ),
            param(
                "int32_indices_int64_indptr",
                dtype=torch.int32,
                indptr_dtype=torch.int64,
            ),
            param(
                "int64_indices_int32_indptr",
                dtype=torch.int64,
                indptr_dtype=torch.int32,
            ),
            param(
                "int64_indices_int64_indptr",
                dtype=torch.int64,
                indptr_dtype=torch.int64,
            ),
        ]
    )
    def test_rows_with_an_offset_copy_in_order(
        self, _name: str, dtype: torch.dtype, indptr_dtype: torch.dtype
    ) -> None:
        # Rows 10, 11 and 12 of the global id space; row 11 is empty.
        indptr = torch.tensor([0, 2, 2, 5], dtype=indptr_dtype)
        indices = torch.tensor([7, 8, 1, 2, 3], dtype=dtype)
        edge_ids = torch.tensor([70, 80, 10, 20, 30])
        self.native.register_csr(
            sampler_id=7,
            edge_type=_edge_type_key(_ABC),
            indptr=indptr,
            indices=indices,
            edge_ids=edge_ids,
            edge_weights=None,
            compressed_id_offset=10,
            with_edge=True,
        )
        output = lookup_local(7, _ABC, torch.tensor([12, 9, 10, 11, 13, 12]), 1000)
        self.assertEqual(output.nbr_num.tolist(), [3, 0, 2, 0, 0, 3])
        self.assertEqual(output.nbr.tolist(), [1, 2, 3, 7, 8, 1, 2, 3])
        self.assertEqual(output.edge.tolist(), [10, 20, 30, 70, 80, 10, 20, 30])
        self.assertEqual(output.nbr.dtype, torch.int64)

    def test_without_edge_ids_replies_without_edges(self) -> None:
        self.native.register_csr(
            sampler_id=7,
            edge_type="homogeneous_edge",
            indptr=torch.tensor([0, 1]),
            indices=torch.tensor([4]),
            edge_ids=None,
            edge_weights=None,
            compressed_id_offset=0,
            with_edge=False,
        )
        output = lookup_local(7, None, torch.tensor([0]), -1)
        self.assertIsNone(output.edge)

    def test_a_non_empty_sample_with_edges_needs_edge_ids(self) -> None:
        self.native.register_csr(
            sampler_id=7,
            edge_type="homogeneous_edge",
            indptr=torch.tensor([0, 1, 1]),
            indices=torch.tensor([4]),
            edge_ids=None,
            edge_weights=None,
            compressed_id_offset=0,
            with_edge=True,
        )
        output = lookup_local(7, None, torch.tensor([1]), -1)
        self.assertEqual(output.nbr_num.tolist(), [0])
        self.assertEqual(output.edge.shape, (0,))
        self.assertEqual(output.edge.dtype, torch.int64)
        with self.assertRaises(RuntimeError):
            lookup_local(7, None, torch.tensor([0]), -1)

    def test_long_rows_are_sampled_with_replacement_from_the_row(self) -> None:
        self.native.register_csr(
            sampler_id=7,
            edge_type="homogeneous_edge",
            indptr=torch.tensor([0, 6]),
            indices=torch.arange(100, 106),
            edge_ids=None,
            edge_weights=None,
            compressed_id_offset=0,
            with_edge=False,
        )
        output = lookup_local(7, None, torch.tensor([0, 0]), 4)
        self.assertEqual(output.nbr_num.tolist(), [4, 4])
        self.assertTrue(all(100 <= value < 106 for value in output.nbr.tolist()))

    def test_weighted_long_rows_never_draw_a_zero_weight_neighbor(self) -> None:
        self.native.register_csr(
            7,
            "homogeneous_edge",
            torch.tensor([0, 6]),
            torch.arange(100, 106),
            None,
            torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0]),
            0,
            False,
        )
        output = lookup_local(7, None, torch.zeros(200, dtype=torch.int64), 4)
        self.assertEqual(output.nbr_num.tolist(), [4] * 200)
        self.assertEqual(set(output.nbr.tolist()) & {101, 103}, set())
        self.assertEqual(set(output.nbr.tolist()), {100, 102, 104, 105})

    def test_weighted_short_rows_are_copied_including_zero_weight_neighbors(
        self,
    ) -> None:
        self.native.register_csr(
            7,
            "homogeneous_edge",
            torch.tensor([0, 3]),
            torch.arange(100, 103),
            None,
            torch.tensor([0.0, 1.0, 0.0]),
            0,
            False,
        )
        output = lookup_local(7, None, torch.tensor([0]), 3)
        self.assertEqual(output.nbr.tolist(), [100, 101, 102])

    def test_weights_registered_on_the_graph_are_ignored_without_with_weight(
        self,
    ) -> None:
        graph = Graph(
            Topology(
                edge_index=torch.stack([torch.zeros(6).long(), torch.arange(6)]),
                edge_weights=torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                layout="CSR",
            ),
            mode="CPU",
        )
        self.assertIsNone(
            register_partition_csr(
                7,
                graph,
                with_edge=False,
                with_weight=False,
                device=torch.device("cpu"),
                seed=None,
            )
        )
        output = lookup_local(7, None, torch.zeros(200, dtype=torch.int64), 4)
        # Uniform draws reach the zero-weight neighbors.
        self.assertGreater(len(set(output.nbr.tolist())), 2)

    def test_unregistered_sampler_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            lookup_local(7, None, torch.tensor([0]), 1)

    def test_an_indptr_that_overruns_indices_is_rejected(self) -> None:
        with self.assertRaises(RuntimeError):
            self.native.register_csr(
                sampler_id=7,
                edge_type="homogeneous_edge",
                indptr=torch.tensor([0, 3]),
                indices=torch.tensor([4]),
                edge_ids=None,
                edge_weights=None,
                compressed_id_offset=0,
                with_edge=False,
            )


class RegisterPartitionCsrTest(TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.graph = Graph(
            Topology(
                edge_index=torch.tensor([[0, 0, 1], [1, 2, 2]]),
                edge_weights=torch.tensor([1.0, 0.0, 1.0]),
                layout="CSR",
            ),
            mode="CPU",
        )

    def tearDown(self) -> None:
        import gigl_core.neighbor_lookup as native

        native.unregister_csr(7)
        super().tearDown()

    @parameterized.expand(
        [
            param("cpu", device="cpu", with_weight=False, can_register=True),
            param("weighted", device="cpu", with_weight=True, can_register=True),
            param("gpu_device", device="cuda", with_weight=False, can_register=False),
        ]
    )
    def test_registers_only_what_the_lookup_supports(
        self, _name: str, device: str, with_weight: bool, can_register: bool
    ) -> None:
        failure_reason = register_partition_csr(
            7,
            self.graph,
            with_edge=False,
            with_weight=with_weight,
            device=torch.device(device),
            seed=None,
        )
        if can_register:
            self.assertIsNone(failure_reason)
        else:
            self.assertIsNotNone(failure_reason)

    def test_weighted_sampling_needs_edge_weights(self) -> None:
        graph = Graph(
            Topology(edge_index=torch.tensor([[0, 0, 1], [1, 2, 2]]), layout="CSR"),
            mode="CPU",
        )
        for with_weight in (True, False):
            failure_reason = register_partition_csr(
                7,
                graph,
                with_edge=False,
                with_weight=with_weight,
                device=torch.device("cpu"),
                seed=None,
            )
            self.assertEqual(failure_reason is not None, with_weight)

    def test_a_registration_error_is_returned_not_raised(self) -> None:
        with mock.patch.object(
            native_neighbor_lookup_module.native_lookup,
            "register_csr",
            side_effect=ValueError("registration failed"),
        ):
            failure_reason = register_partition_csr(
                7,
                self.graph,
                with_edge=False,
                with_weight=False,
                device=torch.device("cpu"),
                seed=None,
            )
        self.assertIsNotNone(failure_reason)

    def test_a_non_cpu_graph_is_not_registered(self) -> None:
        self.graph.mode = "ZERO_COPY"
        self.assertIsNotNone(
            register_partition_csr(
                7,
                {_FOLLOWS: self.graph},
                with_edge=False,
                with_weight=False,
                device=torch.device("cpu"),
                seed=None,
            )
        )


class FlagTest(TestCase):
    def test_on_unless_set_to_off(self) -> None:
        for value, expected in (("", True), ("on", True), ("OFF", False)):
            with mock.patch.dict(os.environ, {NATIVE_NEIGHBOR_LOOKUP_ENV: value}):
                self.assertEqual(resolve_native_neighbor_lookup(), expected)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(resolve_native_neighbor_lookup())
        with mock.patch.dict(os.environ, {NATIVE_NEIGHBOR_LOOKUP_ENV: "1"}):
            with self.assertRaises(ValueError):
                resolve_native_neighbor_lookup()

    def test_edge_type_keys(self) -> None:
        self.assertEqual(_edge_type_key(None), "homogeneous_edge")
        self.assertEqual(_edge_type_key(_FOLLOWS), "4:user7:follows4:user")


if __name__ == "__main__":
    absltest.main()
