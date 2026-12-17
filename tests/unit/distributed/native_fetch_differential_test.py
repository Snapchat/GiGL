"""Differential test: the TCP neighbor fetch must give the same sampler output as the torch RPC fetch.

Each case runs one process per partition. Every rank builds a ``DistPPRNeighborSampler`` (neighbors over torch RPC)
and a ``NativeFetchDistPPRNeighborSampler`` (neighbors over TCP) on the same partition with the same arguments. Rank 0
samples the same seeds with both and compares the collated messages key by key, including dtype and shape.

Exact equality holds only when no frontier node has more neighbors than ``num_neighbors_per_hop``: above the limit
both samplers draw a uniform sample of the same size with different random draws. So every equality case uses a
limit of 100, above the largest degree of the test graphs (the largest total out-degree is 4), and the sub-sampled
case asserts invariants instead.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Final, Literal
from unittest import mock

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import barrier, shutdown_rpc
from graphlearn_torch.partition import RangePartitionBook
from graphlearn_torch.sampler import NodeSamplerInput
from parameterized import param, parameterized

from gigl.distributed.constants import PPR_NEIGHBOR_TRANSPORT_ENV
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.dist_ppr_sampler import (
    PPR_EDGE_INDEX_METADATA_KEY,
    PPR_WEIGHT_METADATA_KEY,
    DistPPRNeighborSampler,
)
from gigl.distributed.native_fetch_ppr_sampler import NativeFetchDistPPRNeighborSampler
from gigl.distributed.native_neighbor_server import (
    start_native_neighbor_server,
    stop_native_neighbor_server,
)
from gigl.distributed.sampler import ABLPNodeSamplerInput
from gigl.distributed.utils import get_free_port
from gigl.distributed.utils.neighborloader import extract_edge_type_metadata
from gigl.types.graph import (
    DEFAULT_HOMOGENEOUS_EDGE_TYPE,
    DEFAULT_HOMOGENEOUS_NODE_TYPE,
    GraphPartitionData,
    PartitionOutput,
    message_passing_to_negative_label,
    message_passing_to_positive_label,
)
from gigl.utils.data_splitters import PADDING_NODE
from tests.test_assets.distributed.multi_partition_graph import (
    HETEROGENEOUS_EDGE_TYPES,
    ITEM,
    ITEM_BOUGHT_BY_USER,
    NUM_NODES,
    USER,
    USER_BUYS_ITEM,
    USER_FOLLOWS_USER,
    USER_TAGGED_TAG,
    _global_heterogeneous_edge_indices,
    build_heterogeneous_partition,
    build_homogeneous_partition,
    build_labeled_homogeneous_partition,
    init_partition_rpc,
    run_with_timeout,
    total_degree_tensors,
)
from tests.test_assets.test_case import TestCase

_Kind = Literal["heterogeneous", "homogeneous", "labeled_homogeneous"]

# Above every degree of the test graphs, so both samplers keep every neighbor and must agree exactly.
_NEIGHBOR_LIMIT_ABOVE_EVERY_DEGREE: Final[int] = 100
_NUM_NEIGHBORS: Final[int] = 5


def assert_sample_messages_equal(
    test: TestCase, tcp: dict[str, torch.Tensor], rpc: dict[str, torch.Tensor]
) -> None:
    """Asserts two collated sampler messages are identical, key by key.

    The key sets must be equal, and every tensor must be equal in dtype and shape and satisfy ``torch.equal``.
    ``torch.equal`` alone treats an int32 and an int64 tensor with the same values as equal, so dtypes are compared
    first.

    Args:
        test (TestCase): The test whose assertions report the difference.
        tcp (dict[str, torch.Tensor]): The message of the sampler that fetches over TCP.
        rpc (dict[str, torch.Tensor]): The message of the sampler that fetches over torch RPC.
    """
    test.assertEqual(set(tcp), set(rpc))
    for key, rpc_tensor in rpc.items():
        tcp_tensor = tcp[key]
        test.assertEqual(tcp_tensor.dtype, rpc_tensor.dtype, key)
        test.assertEqual(tcp_tensor.shape, rpc_tensor.shape, key)
        test.assertTrue(torch.equal(tcp_tensor, rpc_tensor), key)


def _range_partitioned_homogeneous_dataset(
    rank: int, world_size: int, edge_dir: Literal["in", "out"]
) -> DistDataset:
    """The homogeneous graph with ``RangePartitionBook`` nodes: partition ``p`` holds one contiguous id range.

    The shared asset only builds tensor partition books with ``i % world_size`` ownership, so this builds the one
    range-partitioned dataset the differential test needs, from the asset's global edge list.
    Edges live on the partition of their source under ``"out"`` and of their destination under ``"in"``.
    """
    num_users = NUM_NODES[USER]
    per_partition, remainder = divmod(num_users, world_size)
    partition_ranges: list[tuple[int, int]] = []
    start = 0
    for partition_index in range(world_size):
        end = start + per_partition + (1 if partition_index < remainder else 0)
        partition_ranges.append((start, end))
        start = end
    upper_bounds = torch.tensor([end for _, end in partition_ranges])
    edge_index = _global_heterogeneous_edge_indices()[USER_FOLLOWS_USER]
    owner_row = 0 if edge_dir == "out" else 1
    edge_partition_book = torch.bucketize(
        edge_index[owner_row], upper_bounds, right=True
    )
    owned = edge_partition_book == rank
    partition_output = PartitionOutput(
        node_partition_book=RangePartitionBook(partition_ranges, rank),
        edge_partition_book=edge_partition_book,
        partitioned_edge_index=GraphPartitionData(
            edge_index=edge_index[:, owned],
            edge_ids=torch.arange(edge_index.size(1))[owned],
        ),
        partitioned_node_features=None,
        partitioned_edge_features=None,
        partitioned_positive_labels=None,
        partitioned_negative_labels=None,
        partitioned_node_labels=None,
    )
    dataset = DistDataset(rank=rank, world_size=world_size, edge_dir=edge_dir)
    dataset.build(partition_output=partition_output)
    return dataset


def _users(*ids: int) -> NodeSamplerInput:
    return NodeSamplerInput(node=torch.tensor(list(ids)), input_type=USER)


def _homogeneous_seeds() -> NodeSamplerInput:
    return NodeSamplerInput(node=torch.tensor([0, 1, 5]), input_type=None)


def _users_0_1_5() -> NodeSamplerInput:
    return _users(0, 1, 5)


def _user_3() -> NodeSamplerInput:
    return _users(3)


def _isolated_user() -> NodeSamplerInput:
    return _users(8)


def _cross_type_supervision() -> NodeSamplerInput:
    return ABLPNodeSamplerInput(
        node=torch.tensor([0, 2]),
        input_type=USER,
        positive_label_by_edge_types={
            message_passing_to_positive_label(USER_BUYS_ITEM): torch.tensor(
                [[1, PADDING_NODE], [3, 5]]
            )
        },
        negative_label_by_edge_types={},
    )


def _all_padding_negatives() -> NodeSamplerInput:
    return ABLPNodeSamplerInput(
        node=torch.tensor([0, 2]),
        input_type=USER,
        positive_label_by_edge_types={
            message_passing_to_positive_label(USER_BUYS_ITEM): torch.tensor(
                [[1, PADDING_NODE], [3, 5]]
            )
        },
        negative_label_by_edge_types={
            message_passing_to_negative_label(USER_TAGGED_TAG): torch.tensor(
                [[PADDING_NODE, PADDING_NODE], [PADDING_NODE, PADDING_NODE]]
            )
        },
    )


def _destination_only_supervision() -> NodeSamplerInput:
    return ABLPNodeSamplerInput(
        node=torch.tensor([0, 2]),
        input_type=USER,
        positive_label_by_edge_types={
            message_passing_to_positive_label(USER_TAGGED_TAG): torch.tensor([[0], [2]])
        },
        negative_label_by_edge_types={},
    )


def _labeled_homogeneous_supervision() -> NodeSamplerInput:
    return ABLPNodeSamplerInput(
        node=torch.tensor([0, 3]),
        input_type=DEFAULT_HOMOGENEOUS_NODE_TYPE,
        positive_label_by_edge_types={
            message_passing_to_positive_label(
                DEFAULT_HOMOGENEOUS_EDGE_TYPE
            ): torch.tensor([[1], [4]])
        },
        negative_label_by_edge_types={
            message_passing_to_negative_label(
                DEFAULT_HOMOGENEOUS_EDGE_TYPE
            ): torch.tensor([[4], [7]])
        },
    )


@dataclass(frozen=True)
class _Case:
    """One differential case: the graph, how it is partitioned and sampled, and the seeds."""

    kind: _Kind
    world_size: int
    build_inputs: Callable[[], NodeSamplerInput]
    edge_dir: Literal["in", "out"] = "out"
    range_partition_book: bool = False
    sampler_arguments: dict[str, Any] = field(default_factory=dict)
    # Whether the seeds put a fetch on a partition other than rank 0's, so a frame must cross a socket.
    crosses_a_socket: bool = True


_CASES: Final[dict[str, _Case]] = {
    "homogeneous_2_partitions": _Case("homogeneous", 2, _homogeneous_seeds),
    "homogeneous_3_partitions": _Case("homogeneous", 3, _homogeneous_seeds),
    "homogeneous_edge_dir_in": _Case(
        "homogeneous", 2, _homogeneous_seeds, edge_dir="in"
    ),
    "homogeneous_range_partition_book": _Case(
        "homogeneous", 2, _homogeneous_seeds, range_partition_book=True
    ),
    "homogeneous_range_partition_book_edge_dir_in": _Case(
        "homogeneous",
        3,
        _homogeneous_seeds,
        edge_dir="in",
        range_partition_book=True,
    ),
    "heterogeneous_edge_dir_out": _Case("heterogeneous", 2, _users_0_1_5),
    "heterogeneous_edge_dir_in": _Case("heterogeneous", 2, _users_0_1_5, edge_dir="in"),
    "heterogeneous_3_partitions": _Case("heterogeneous", 3, _users_0_1_5),
    "ablp_cross_type_supervision": _Case("heterogeneous", 2, _cross_type_supervision),
    "ablp_all_padding_negatives": _Case("heterogeneous", 2, _all_padding_negatives),
    "ablp_destination_only_supervision_type": _Case(
        "heterogeneous", 2, _destination_only_supervision
    ),
    "labeled_homogeneous_ablp": _Case(
        "labeled_homogeneous", 2, _labeled_homogeneous_supervision
    ),
    "typed_ppr": _Case(
        "heterogeneous",
        2,
        _users_0_1_5,
        sampler_arguments={
            "typed_channel_ratios": {
                USER_BUYS_ITEM: 0.5,
                (USER_FOLLOWS_USER, ITEM_BOUGHT_BY_USER): 0.5,
            }
        },
    ),
    "include_sampled_edges": _Case(
        "heterogeneous",
        2,
        _users_0_1_5,
        sampler_arguments={"include_sampled_edges": True},
    ),
    "terminal_item_type": _Case(
        "heterogeneous",
        2,
        _user_3,
        sampler_arguments={"terminal_node_types": [ITEM]},
    ),
    "max_fetch_iterations_1": _Case(
        "heterogeneous", 2, _users_0_1_5, sampler_arguments={"max_fetch_iterations": 1}
    ),
    "isolated_seed": _Case("heterogeneous", 2, _isolated_user, crosses_a_socket=False),
}


def _build_dataset(case: _Case, rank: int) -> DistDataset:
    if case.kind == "heterogeneous":
        return build_heterogeneous_partition(
            rank, case.world_size, case.edge_dir, with_node_features=True
        )
    if case.kind == "labeled_homogeneous":
        return build_labeled_homogeneous_partition(rank, case.world_size)
    if case.range_partition_book:
        return _range_partitioned_homogeneous_dataset(
            rank, case.world_size, case.edge_dir
        )
    return build_homogeneous_partition(rank, case.world_size, case.edge_dir)


def _sampler_arguments(
    dataset: DistDataset,
    case: _Case,
    num_neighbors_per_hop: int,
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """The keyword arguments both samplers of a rank are built with."""
    num_neighbors: Any = [_NUM_NEIGHBORS]
    if isinstance(dataset.graph, dict):
        num_neighbors = {edge_type: [_NUM_NEIGHBORS] for edge_type in dataset.graph}
    arguments: dict[str, Any] = dict(
        data=dataset,
        num_neighbors=num_neighbors,
        with_edge=True,
        edge_dir=case.edge_dir,
        concurrency=1,
        device=torch.device("cpu"),
        degree_tensors=total_degree_tensors(case.kind, case.edge_dir),
        num_neighbors_per_hop=num_neighbors_per_hop,
        collect_features=case.kind == "heterogeneous",
    )
    arguments.update(overrides)
    return arguments


def _sample_message(
    sampler: DistPPRNeighborSampler, inputs: NodeSamplerInput
) -> dict[str, torch.Tensor]:
    output = sampler.run_task(sampler._sample_from_nodes(inputs))
    return sampler.run_task(sampler._collate_fn(output))


def _run_rank(
    rank: int,
    master_port: int,
    case: _Case,
    num_neighbors_per_hop: int,
    check_rank_zero: Callable[
        [DistPPRNeighborSampler, NativeFetchDistPPRNeighborSampler, list[str]], None
    ],
) -> None:
    """Runs one rank of a case: start the server and the samplers, let rank 0 check, then tear everything down.

    A failed check is collected and raised after the barrier, so the other ranks never wait for the alarm because
    rank 0 raised before reaching the barrier.
    """

    def run() -> None:
        dataset = _build_dataset(case, rank)
        samplers: list[DistPPRNeighborSampler] = []
        problems: list[str] = []
        start_native_neighbor_server(
            dataset, serve_features=False, advertised_host="127.0.0.1"
        )
        try:
            init_partition_rpc(rank, case.world_size, master_port)
            arguments = _sampler_arguments(
                dataset, case, num_neighbors_per_hop, case.sampler_arguments
            )
            plain = DistPPRNeighborSampler(**arguments)
            samplers.append(plain)
            native = NativeFetchDistPPRNeighborSampler(**arguments)
            samplers.append(native)
            plain.start_loop()
            native.start_loop()
            if rank == 0:
                try:
                    check_rank_zero(plain, native, problems)
                except Exception as error:
                    problems.append(f"raised {error!r}")
            barrier()
        finally:
            for sampler in samplers:
                sampler.shutdown_loop()
            shutdown_rpc()
            stop_native_neighbor_server(dataset)
        assert not problems, f"rank {rank}: {problems}"

    run_with_timeout(run)


def _check_equal_messages(
    case: _Case,
    plain: DistPPRNeighborSampler,
    native: NativeFetchDistPPRNeighborSampler,
    problems: list[str],
) -> None:
    inputs = case.build_inputs()
    rpc_message = _sample_message(plain, inputs)
    native._fetch_client.client.take_counters()
    tcp_message = _sample_message(native, inputs)
    counters = native._fetch_client.client.take_counters()
    try:
        assert_sample_messages_equal(TestCase(), tcp_message, rpc_message)
    except AssertionError as error:
        problems.append(str(error))
    # Without frames on a socket the equality above would hold for any fetch, so require them where a seed is remote.
    if case.crosses_a_socket:
        if counters["tcp_frames_sent"] == 0 or counters["tcp_bytes_received"] == 0:
            problems.append(f"no frame crossed a socket: {counters}")
    elif counters["tcp_frames_sent"] != 0:
        problems.append(f"a local-only case sent frames: {counters}")


def _run_equal_case(rank: int, master_port: int, case_name: str) -> None:
    case = _CASES[case_name]

    def check(
        plain: DistPPRNeighborSampler,
        native: NativeFetchDistPPRNeighborSampler,
        problems: list[str],
    ) -> None:
        _check_equal_messages(case, plain, native, problems)

    _run_rank(rank, master_port, case, _NEIGHBOR_LIMIT_ABOVE_EVERY_DEGREE, check)


_SUB_SAMPLED_CASE: Final[_Case] = _Case(
    "heterogeneous", 2, _users_0_1_5, sampler_arguments={"include_sampled_edges": True}
)
_SUB_SAMPLED_NUM_SEEDS: Final[int] = 3
_META_PREFIX: Final[str] = "#META."


def _check_message_invariants(
    message: dict[str, torch.Tensor], problems: list[str], transport: str
) -> None:
    """The PPR relation edges of a message.

    Per PPR edge type, every source row is a seed index, every destination is a row of the message's node ids of the
    destination type and that node id exists in the graph, weights are positive, and there is one weight per edge.
    Fails if the message has no PPR edge index or no PPR weight at all, so a key naming mistake cannot make the checks
    vacuous.
    """
    # The collated message prefixes sampler metadata with "#META.", as ``BaseGiGLSampler._collate_fn`` does.
    metadata = {
        key[len(_META_PREFIX) :]: value
        for key, value in message.items()
        if key.startswith(_META_PREFIX)
    }
    matched, _ = extract_edge_type_metadata(
        metadata=metadata,
        prefixes=[PPR_EDGE_INDEX_METADATA_KEY, PPR_WEIGHT_METADATA_KEY],
    )
    edge_indices = matched[PPR_EDGE_INDEX_METADATA_KEY]
    weights_by_edge_type = matched[PPR_WEIGHT_METADATA_KEY]
    if not edge_indices or not weights_by_edge_type:
        problems.append(f"{transport}: no PPR edge index or weight keys in the message")
        return
    if set(edge_indices) != set(weights_by_edge_type):
        problems.append(f"{transport}: PPR edge index and weight edge types differ")
        return
    for edge_type, edge_index in edge_indices.items():
        weights = weights_by_edge_type[edge_type]
        sources, destinations = edge_index[0], edge_index[1]
        destination_type = edge_type[2]
        destination_node_ids = message[f"{destination_type}.ids"]
        if sources.numel() and not (
            0 <= int(sources.min()) and int(sources.max()) < _SUB_SAMPLED_NUM_SEEDS
        ):
            problems.append(f"{transport} {edge_type}: source rows {sources.tolist()}")
        if destinations.numel() and not (
            0 <= int(destinations.min())
            and int(destinations.max()) < destination_node_ids.numel()
        ):
            problems.append(
                f"{transport} {edge_type}: destination rows {destinations.tolist()} for "
                f"{destination_node_ids.numel()} nodes"
            )
        if destination_node_ids.numel() and not (
            0 <= int(destination_node_ids.min())
            and int(destination_node_ids.max()) < NUM_NODES[destination_type]
        ):
            problems.append(
                f"{transport} {edge_type}: node ids {destination_node_ids.tolist()} not in the graph"
            )
        if not bool((weights > 0).all()):
            problems.append(f"{transport} {edge_type}: weights {weights.tolist()}")
        if weights.shape[0] != edge_index.shape[1]:
            problems.append(
                f"{transport} {edge_type}: {weights.shape[0]} weights for {edge_index.shape[1]} pairs"
            )


def _check_sub_sampled_fetch(
    sampler: DistPPRNeighborSampler, problems: list[str], transport: str
) -> None:
    """With a limit of 1 each node gets ``min(degree, 1)`` neighbors, each a real neighbor along a real edge."""
    global_edges = _global_heterogeneous_edge_indices()
    nodes = torch.arange(NUM_NODES[USER])
    nodes_by_edge_type_id = {
        sampler._etype_to_etype_id[edge_type]: nodes[nodes < NUM_NODES[edge_type[0]]]
        for edge_type in HETEROGENEOUS_EDGE_TYPES
    }
    fetched = sampler.run_task(sampler._batch_fetch_neighbors(nodes_by_edge_type_id))
    for edge_type in HETEROGENEOUS_EDGE_TYPES:
        edge_index = global_edges[edge_type]
        tensors = fetched[sampler._etype_to_etype_id[edge_type]]
        assert tensors.edge_ids is not None
        offset = 0
        for node, count in zip(tensors.node_ids.tolist(), tensors.counts.tolist()):
            degree = int((edge_index[0] == node).sum())
            if count != min(degree, 1):
                problems.append(f"{transport} {edge_type} node {node}: count {count}")
            for position in range(offset, offset + count):
                neighbor = int(tensors.flat_neighbor_ids[position])
                edge_id = int(tensors.edge_ids[position])
                if edge_index[:, edge_id].tolist() != [node, neighbor]:
                    problems.append(
                        f"{transport} {edge_type}: {node}->{neighbor} is not edge {edge_id}"
                    )
            offset += count


def _run_sub_sampled_case(rank: int, master_port: int) -> None:
    def check(
        plain: DistPPRNeighborSampler,
        native: NativeFetchDistPPRNeighborSampler,
        problems: list[str],
    ) -> None:
        messages: dict[str, dict[str, torch.Tensor]] = {}
        for transport, sampler in (("rpc", plain), ("tcp", native)):
            messages[transport] = _sample_message(
                sampler, _SUB_SAMPLED_CASE.build_inputs()
            )
            _check_message_invariants(messages[transport], problems, transport)
            _check_sub_sampled_fetch(sampler, problems, transport)
        if set(messages["tcp"]) != set(messages["rpc"]):
            problems.append(
                f"key sets differ: {sorted(set(messages['tcp']) ^ set(messages['rpc']))}"
            )

    _run_rank(rank, master_port, _SUB_SAMPLED_CASE, 1, check)


class NativeFetchDifferentialTest(TestCase):
    @parameterized.expand([param(name, case_name=name) for name in _CASES])
    def test_tcp_transport_matches_the_rpc_transport(
        self, _name: str, case_name: str
    ) -> None:
        with mock.patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "tcp"}):
            mp.spawn(
                _run_equal_case,
                args=(get_free_port(), case_name),
                nprocs=_CASES[case_name].world_size,
            )

    def test_sub_sampled_walks_keep_structural_invariants(self) -> None:
        mp.spawn(_run_sub_sampled_case, args=(get_free_port(),), nprocs=2)

    def test_comparison_detects_a_dtype_difference(self) -> None:
        message = {"values": torch.tensor([1, 2], dtype=torch.int64)}
        assert_sample_messages_equal(self, message, dict(message))
        with self.assertRaises(AssertionError):
            assert_sample_messages_equal(
                self, {"values": torch.tensor([1, 2], dtype=torch.int32)}, message
            )

    def test_comparison_detects_a_value_difference_and_a_missing_key(self) -> None:
        message = {"values": torch.tensor([1, 2])}
        with self.assertRaises(AssertionError):
            assert_sample_messages_equal(
                self, {"values": torch.tensor([2, 1])}, message
            )
        with self.assertRaises(AssertionError):
            assert_sample_messages_equal(self, {}, message)


if __name__ == "__main__":
    absltest.main()
