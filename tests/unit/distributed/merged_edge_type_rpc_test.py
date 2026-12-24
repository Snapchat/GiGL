"""Tests for fetching several edge types' neighbors with one RPC per remote partition.

The end-to-end check runs one process per partition, the way ``remote_hop_routing_test`` does, so frontiers
really route to a remote partition, with the native neighbor lookup on (a merged request is a TorchScript RPC over
the C++ lookup) and off (GLT's Python RPC callee).
"""

import os
import signal
from typing import Any, Callable, Optional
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
from graphlearn_torch.partition import RangePartitionBook
from graphlearn_torch.sampler import NeighborOutput
from graphlearn_torch.typing import EdgeType
from parameterized import param, parameterized

import gigl.distributed.native_fetch_ppr_sampler
from gigl.distributed.base_sampler import BaseDistNeighborSampler
from gigl.distributed.constants import (
    NATIVE_NEIGHBOR_LOOKUP_ENV,
    PPR_MERGE_EDGE_TYPE_RPCS_ENV,
    PPR_NEIGHBOR_TRANSPORT_ENV,
    resolve_ppr_merge_edge_type_rpcs,
)
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.dist_ppr_sampler import DistPPRNeighborSampler
from gigl.distributed.native_fetch_ppr_sampler import NativeFetchDistPPRNeighborSampler
from gigl.distributed.utils import get_free_port
from gigl.types.graph import GraphPartitionData, PartitionOutput
from tests.test_assets.distributed.multi_partition_graph import (
    native_neighbor_server_if_tcp,
)
from tests.test_assets.test_case import TestCase

_NUM_NODES_PER_TYPE = 8
_NUM_NEIGHBORS = 5
_USER_BUYS_ITEM: EdgeType = ("user", "buys", "item")
_ITEM_BOUGHT_BY_USER: EdgeType = ("item", "bought_by", "user")
# Only even users, plus user 1, have these edges, so most odd users have no follows edges on partition 1.
_USER_FOLLOWS_USER: EdgeType = ("user", "follows", "user")
_EDGE_TYPES = [_USER_BUYS_ITEM, _ITEM_BOUGHT_BY_USER, _USER_FOLLOWS_USER]
_TEST_TIMEOUT_SECONDS = 300


def _global_edge_indices() -> dict[EdgeType, torch.Tensor]:
    """The full graph. Every node ``i`` has at most ``_NUM_NEIGHBORS`` neighbors, so sampling is exhaustive."""
    users = torch.arange(_NUM_NODES_PER_TYPE)
    even_users = users[users % 2 == 0]
    followers = torch.cat([even_users, torch.tensor([1])])
    return {
        _USER_BUYS_ITEM: torch.stack(
            [
                torch.cat([users, users]),
                torch.cat(
                    [
                        (users + 1) % _NUM_NODES_PER_TYPE,
                        (users + 3) % _NUM_NODES_PER_TYPE,
                    ]
                ),
            ]
        ),
        _ITEM_BOUGHT_BY_USER: torch.stack([users, (users + 2) % _NUM_NODES_PER_TYPE]),
        _USER_FOLLOWS_USER: torch.stack(
            [followers, (followers + 2) % _NUM_NODES_PER_TYPE]
        ),
    }


def _partition_dataset(rank: int, range_partitioned: bool = False) -> DistDataset:
    """One of two partitions; a node's out-edges live on its partition.

    Node ``i`` of every type lives on partition ``i % 2``. With ``range_partitioned``, which the TCP transport needs,
    partition 0 owns the first half of the ids of every type and partition 1 the second.
    """
    owner_of_node = torch.arange(_NUM_NODES_PER_TYPE) % 2
    if range_partitioned:
        owner_of_node = torch.arange(_NUM_NODES_PER_TYPE) // (_NUM_NODES_PER_TYPE // 2)
    node_partition_book: dict[str, Any] = {}
    for node_type in ("user", "item"):
        node_partition_book[node_type] = owner_of_node
        if range_partitioned:
            half = _NUM_NODES_PER_TYPE // 2
            node_partition_book[node_type] = RangePartitionBook(
                partition_ranges=[(0, half), (half, _NUM_NODES_PER_TYPE)],
                partition_idx=rank,
            )
    edge_partition_book: dict[EdgeType, torch.Tensor] = {}
    partitioned_edge_index: dict[EdgeType, GraphPartitionData] = {}
    for edge_type, edge_index in _global_edge_indices().items():
        edge_ids = torch.arange(edge_index.size(1))
        owned = owner_of_node[edge_index[0]] == rank
        edge_partition_book[edge_type] = owner_of_node[edge_index[0]]
        partitioned_edge_index[edge_type] = GraphPartitionData(
            edge_index=edge_index[:, owned], edge_ids=edge_ids[owned]
        )
    partition_output = PartitionOutput(
        node_partition_book=node_partition_book,
        edge_partition_book=edge_partition_book,
        partitioned_edge_index=partitioned_edge_index,
        partitioned_node_features=None,
        partitioned_edge_features=None,
        partitioned_positive_labels=None,
        partitioned_negative_labels=None,
        partitioned_node_labels=None,
    )
    dataset = DistDataset(rank=rank, world_size=2, edge_dir="out")
    dataset.build(partition_output=partition_output)
    return dataset


def _frontiers(rank: int) -> dict[str, dict[EdgeType, torch.Tensor]]:
    """Frontiers per scenario for one rank. Odd ids are on partition 1, even ids on partition 0."""
    empty = torch.tensor([], dtype=torch.long)
    return {
        "mixed_local_and_remote": {
            _USER_BUYS_ITEM: torch.tensor([0, 1, 2, 5]),
            _ITEM_BOUGHT_BY_USER: torch.tensor([3, 4, 7]),
            _USER_FOLLOWS_USER: torch.tensor([0, 2, 6]),
        },
        "one_edge_type_empty": {
            _USER_BUYS_ITEM: torch.tensor([1, 2, 6]),
            _ITEM_BOUGHT_BY_USER: empty,
            _USER_FOLLOWS_USER: torch.tensor([4, 5]),
        },
        "all_edge_types_empty": {edge_type: empty for edge_type in _EDGE_TYPES},
        # Rank 0 asks partition 1 about users 3, 5 and 7, which have no follows edges, so it answers with
        # zero neighbors for them.
        "sources_without_edges_on_remote_partition": {
            _USER_BUYS_ITEM: torch.tensor([3 - 3 * rank, 5 - 5 * rank]),
            _ITEM_BOUGHT_BY_USER: torch.tensor([1 - rank]),
            _USER_FOLLOWS_USER: torch.tensor([3, 5, 7])
            if rank == 0
            else torch.tensor([0]),
        },
        "only_own_partition": {
            _USER_BUYS_ITEM: torch.tensor([rank, rank + 2]),
            _ITEM_BOUGHT_BY_USER: torch.tensor([rank + 4]),
            _USER_FOLLOWS_USER: torch.tensor([rank + 6]),
        },
    }


def _init_rpc(rank: int, master_port: int) -> None:
    init_worker_group(world_size=2, rank=rank)
    init_rpc(master_addr="127.0.0.1", master_port=master_port, num_rpc_threads=4)


def _build_sampler(rank: int, native: bool) -> BaseDistNeighborSampler:
    """A started sampler on the CPU with the native neighbor lookup switched on or off for its construction.

    Constructing a sampler is a collective, so every rank must build the same samplers in the same order.
    """
    environment = {NATIVE_NEIGHBOR_LOOKUP_ENV: "on" if native else "off"}
    with mock.patch.dict(os.environ, environment):
        sampler = BaseDistNeighborSampler(
            data=_partition_dataset(rank),
            num_neighbors={edge_type: [_NUM_NEIGHBORS] for edge_type in _EDGE_TYPES},
            with_edge=True,
            concurrency=1,
            device=torch.device("cpu"),
        )
    sampler.start_loop()
    return sampler


def _run_with_timeout(function: Callable[[], None]) -> None:
    """Runs ``function``, failing instead of hanging if it takes more than the test timeout."""

    def on_timeout(*_: Any) -> None:
        raise TimeoutError(f"Still running after {_TEST_TIMEOUT_SECONDS} seconds.")

    signal.signal(signal.SIGALRM, on_timeout)
    signal.alarm(_TEST_TIMEOUT_SECONDS)
    try:
        function()
    finally:
        signal.alarm(0)


def _fetch_as_lists(
    fetched: dict[int, Any],
) -> dict[int, tuple[list[int], list[int], list[int], Optional[list[int]]]]:
    return {
        edge_type_id: (
            tensors.node_ids.tolist(),
            tensors.flat_neighbor_ids.tolist(),
            tensors.counts.tolist(),
            None if tensors.edge_ids is None else tensors.edge_ids.tolist(),
        )
        for edge_type_id, tensors in fetched.items()
    }


def _total_degree_tensors() -> dict[str, torch.Tensor]:
    """Each node's out-degree summed over every edge type, as the PPR sampler's degree tensors hold it."""
    degree_tensors: dict[str, torch.Tensor] = {
        node_type: torch.zeros(_NUM_NODES_PER_TYPE, dtype=torch.int32)
        for node_type in ("user", "item")
    }
    for edge_type, edge_index in _global_edge_indices().items():
        degree_tensors[edge_type[0]] += torch.bincount(
            edge_index[0], minlength=_NUM_NODES_PER_TYPE
        ).to(torch.int32)
    return degree_tensors


def _true_neighbors(
    edge_type: EdgeType, ids: torch.Tensor
) -> list[list[tuple[int, int]]]:
    """Each source's ``(neighbor, edge id)`` pairs along ``edge_type`` in the full graph, sorted."""
    edge_index = _global_edge_indices()[edge_type]
    pairs: dict[int, list[tuple[int, int]]] = {}
    for edge_id, (source, destination) in enumerate(edge_index.t().tolist()):
        pairs.setdefault(source, []).append((destination, edge_id))
    return [sorted(pairs.get(source, [])) for source in ids.tolist()]


def _hop_as_pairs(output: Any, ids: torch.Tensor) -> list[list[tuple[int, int]]]:
    """A hop result as each source's sorted ``(neighbor, edge id)`` pairs."""
    if not isinstance(output, NeighborOutput):
        # GLT's placeholder for a hop with no sources.
        assert output.numel() == 0 and ids.numel() == 0
        return []
    assert output.edge is not None
    pairs = []
    offset = 0
    for count in output.nbr_num.tolist():
        pairs.append(
            sorted(
                zip(
                    output.nbr[offset : offset + count].tolist(),
                    output.edge[offset : offset + count].tolist(),
                )
            )
        )
        offset += count
    return pairs


def _build_ppr_sampler(
    dataset: DistDataset, native: bool, merge: bool
) -> DistPPRNeighborSampler:
    environment = {
        NATIVE_NEIGHBOR_LOOKUP_ENV: "on" if native else "off",
        PPR_MERGE_EDGE_TYPE_RPCS_ENV: "on" if merge else "off",
    }
    with mock.patch.dict(os.environ, environment):
        sampler = DistPPRNeighborSampler(
            data=dataset,
            num_neighbors={edge_type: [_NUM_NEIGHBORS] for edge_type in _EDGE_TYPES},
            with_edge=True,
            concurrency=1,
            device=torch.device("cpu"),
            degree_tensors=_total_degree_tensors(),
            num_neighbors_per_hop=_NUM_NEIGHBORS,
            include_sampled_edges=True,
        )
    sampler.start_loop()
    return sampler


def _check_merged_hops_and_ppr_fetch(rank: int, master_port: int, native: bool) -> None:
    """On two partitions, merged hops return every true neighbor, and the merged PPR fetch matches the unmerged one.

    Each frontier holds several edge types routed to the other partition, so the merged requests carry more than one
    edge type.
    """

    def check() -> None:
        _init_rpc(rank, master_port)
        hop_sampler = _build_sampler(rank, native)
        dataset = _partition_dataset(rank)
        unmerged_ppr = _build_ppr_sampler(dataset, native, merge=False)
        merged_ppr = _build_ppr_sampler(dataset, native, merge=True)
        barrier()
        assert hop_sampler._native_neighbor_lookup == native
        assert merged_ppr._merge_edge_type_rpcs
        assert not unmerged_ppr._merge_edge_type_rpcs
        for scenario, frontier in _frontiers(rank).items():
            merged = hop_sampler.run_task(
                hop_sampler._sample_one_hop_multi_etype(frontier, _NUM_NEIGHBORS)
            )
            assert set(merged) == set(frontier), scenario
            for edge_type, ids in frontier.items():
                assert _hop_as_pairs(merged[edge_type], ids) == _true_neighbors(
                    edge_type, ids
                ), (scenario, edge_type)

            # As in a real fetch round, only edge types with a non-empty frontier are requested.
            nodes_by_edge_type_id = {
                unmerged_ppr._etype_to_etype_id[edge_type]: ids
                for edge_type, ids in frontier.items()
                if ids.numel() > 0
            }
            if not nodes_by_edge_type_id:
                continue
            unmerged_fetch = _fetch_as_lists(
                unmerged_ppr.run_task(
                    unmerged_ppr._batch_fetch_neighbors(nodes_by_edge_type_id)
                )
            )
            merged_fetch = _fetch_as_lists(
                merged_ppr.run_task(
                    merged_ppr._batch_fetch_neighbors(nodes_by_edge_type_id)
                )
            )
            assert merged_fetch == unmerged_fetch, scenario
        barrier()
        for sampler in (hop_sampler, unmerged_ppr, merged_ppr):
            sampler.shutdown_loop()
        shutdown_rpc()

    _run_with_timeout(check)


def _build_ppr_sampler_with_merge_flag(
    sampler_class: type[DistPPRNeighborSampler],
    dataset: DistDataset,
    merge_flag: Optional[str],
) -> DistPPRNeighborSampler:
    """A started PPR sampler built with ``GIGL_PPR_MERGE_EDGE_TYPE_RPCS`` set to ``merge_flag``, or unset if ``None``."""
    with mock.patch.dict(os.environ):
        os.environ.pop(PPR_MERGE_EDGE_TYPE_RPCS_ENV, None)
        if merge_flag is not None:
            os.environ[PPR_MERGE_EDGE_TYPE_RPCS_ENV] = merge_flag
        sampler = sampler_class(
            data=dataset,
            num_neighbors={edge_type: [_NUM_NEIGHBORS] for edge_type in _EDGE_TYPES},
            with_edge=True,
            concurrency=1,
            device=torch.device("cpu"),
            degree_tensors=_total_degree_tensors(),
            num_neighbors_per_hop=_NUM_NEIGHBORS,
            include_sampled_edges=True,
        )
    sampler.start_loop()
    return sampler


def _differences_between_fetches(
    expected: dict[int, Any], actual: dict[int, Any]
) -> list[str]:
    """What differs between two ``_batch_fetch_neighbors`` results, key by key, comparing dtypes too."""
    if set(actual) != set(expected):
        return [f"edge type ids differ: {sorted(actual)} != {sorted(expected)}"]
    differences: list[str] = []
    for edge_type_id, expected_tensors in expected.items():
        actual_tensors = actual[edge_type_id]
        for name in ("node_ids", "flat_neighbor_ids", "counts", "edge_ids"):
            expected_tensor = getattr(expected_tensors, name)
            actual_tensor = getattr(actual_tensors, name)
            if expected_tensor is None or actual_tensor is None:
                if expected_tensor is not actual_tensor:
                    differences.append(f"{edge_type_id}.{name}: None mismatch")
                continue
            if actual_tensor.dtype != expected_tensor.dtype:
                differences.append(
                    f"{edge_type_id}.{name}: dtype {actual_tensor.dtype} != {expected_tensor.dtype}"
                )
            elif not torch.equal(actual_tensor, expected_tensor):
                differences.append(
                    f"{edge_type_id}.{name}: {actual_tensor.tolist()} != {expected_tensor.tolist()}"
                )
    return differences


def _check_tcp_transport_ignores_the_merge_flag(rank: int, master_port: int) -> None:
    """Under both merge flag values, the TCP fetch equals the RPC reference, and only ``on`` logs that it is ignored."""

    def check() -> None:
        _init_rpc(rank, master_port)
        dataset = _partition_dataset(rank, range_partitioned=True)
        samplers: list[DistPPRNeighborSampler] = []
        problems: list[str] = []
        with native_neighbor_server_if_tcp(dataset):
            try:
                try:
                    reference = _build_ppr_sampler_with_merge_flag(
                        DistPPRNeighborSampler, dataset, merge_flag=None
                    )
                    samplers.append(reference)
                    tcp_samplers: dict[str, DistPPRNeighborSampler] = {}
                    debug_call_counts: dict[str, int] = {}
                    for merge_flag in ("on", "off"):
                        with mock.patch.object(
                            gigl.distributed.native_fetch_ppr_sampler.logger, "debug"
                        ) as debug_mock:
                            tcp_sampler = _build_ppr_sampler_with_merge_flag(
                                NativeFetchDistPPRNeighborSampler, dataset, merge_flag
                            )
                        samplers.append(tcp_sampler)
                        tcp_samplers[merge_flag] = tcp_sampler
                        debug_call_counts[merge_flag] = debug_mock.call_count
                    if debug_call_counts != {"on": 1, "off": 0}:
                        problems.append(f"debug call counts: {debug_call_counts}")
                    frontier = _frontiers(rank)["mixed_local_and_remote"]
                    nodes_by_edge_type_id = {
                        reference._etype_to_etype_id[edge_type]: ids
                        for edge_type, ids in frontier.items()
                    }
                    expected = reference.run_task(
                        reference._batch_fetch_neighbors(nodes_by_edge_type_id)
                    )
                    for merge_flag, tcp_sampler in tcp_samplers.items():
                        actual = tcp_sampler.run_task(
                            tcp_sampler._batch_fetch_neighbors(nodes_by_edge_type_id)
                        )
                        for difference in _differences_between_fetches(
                            expected, actual
                        ):
                            problems.append(f"merge flag {merge_flag}: {difference}")
                except Exception as error:
                    problems.append(f"raised {error!r}")
                barrier()
            finally:
                for sampler in samplers:
                    sampler.shutdown_loop()
                shutdown_rpc()
        assert not problems, f"rank {rank}: {problems}"

    _run_with_timeout(check)


class MergeEnvironmentVariableTest(TestCase):
    def test_merging_is_on_unless_turned_off(self) -> None:
        for value, expected in (("", True), ("on", True), ("OFF", False)):
            with mock.patch.dict(os.environ, {PPR_MERGE_EDGE_TYPE_RPCS_ENV: value}):
                self.assertEqual(resolve_ppr_merge_edge_type_rpcs(), expected, value)
        with mock.patch.dict(os.environ, {PPR_MERGE_EDGE_TYPE_RPCS_ENV: "sometimes"}):
            with self.assertRaises(ValueError):
                resolve_ppr_merge_edge_type_rpcs()


class MergedHopAndPprFetchTest(TestCase):
    @parameterized.expand(
        [
            param("native_lookup", native=True),
            param("python_callee", native=False),
        ]
    )
    def test_merged_requests_return_the_true_neighbors_on_two_partitions(
        self, _name: str, native: bool
    ) -> None:
        mp.spawn(
            _check_merged_hops_and_ppr_fetch,
            args=(get_free_port(), native),
            nprocs=2,
        )

    def test_tcp_transport_ignores_the_merge_flag(self) -> None:
        with mock.patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "tcp"}):
            mp.spawn(
                _check_tcp_transport_ignores_the_merge_flag,
                args=(get_free_port(),),
                nprocs=2,
            )


if __name__ == "__main__":
    absltest.main()
