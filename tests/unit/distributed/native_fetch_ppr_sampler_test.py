"""Tests for ``NativeFetchDistPPRNeighborSampler`` and the shared multi-partition test graph.

The sampler tests run one process per partition, so frontiers really route to a remote partition: the native sampler's
fetches go over TCP to the other process's neighbor server, and the plain PPR sampler's go over torch RPC.
"""

import contextlib
import os
import time
from collections.abc import Iterator
from typing import Literal, Optional, cast
from unittest.mock import MagicMock, patch

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import barrier, shutdown_rpc
from graphlearn_torch.sampler import NodeSamplerInput
from graphlearn_torch.typing import EdgeType, NodeType
from parameterized import param, parameterized

from gigl.distributed.base_dist_loader import BaseDistLoader
from gigl.distributed.constants import (
    PPR_NEIGHBOR_TRANSPORT_ENV,
    SAMPLING_STATS_EVERY_N_BATCHES_ENV,
    NeighborTransport,
)
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.dist_ppr_sampler import DistPPRNeighborSampler
from gigl.distributed.native_fetch_ppr_sampler import NativeFetchDistPPRNeighborSampler
from gigl.distributed.native_neighbor_server import (
    start_native_neighbor_server,
    stop_native_neighbor_server,
)
from gigl.distributed.sampler_options import (
    KHopNeighborSamplerOptions,
    PPRSamplerOptions,
)
from gigl.distributed.utils import get_free_port
from gigl.utils.csr import get_compressed_id_offset
from tests.test_assets.distributed.multi_partition_graph import (
    HETEROGENEOUS_EDGE_TYPES,
    ITEM,
    TAG,
    USER,
    USER_BUYS_ITEM,
    USER_FOLLOWS_USER,
    _global_heterogeneous_edge_indices,
    build_heterogeneous_partition,
    build_homogeneous_partition,
    build_labeled_homogeneous_partition,
    init_partition_rpc,
    run_with_timeout,
    total_degree_tensors,
)
from tests.test_assets.test_case import TestCase

_NUM_NEIGHBORS = 100


def _sampler_kwargs(dataset: DistDataset) -> dict:
    return dict(
        data=dataset,
        num_neighbors={edge_type: [5] for edge_type in HETEROGENEOUS_EDGE_TYPES},
        with_edge=True,
        concurrency=1,
        device=torch.device("cpu"),
        degree_tensors=total_degree_tensors("heterogeneous"),
        num_neighbors_per_hop=_NUM_NEIGHBORS,
        include_sampled_edges=True,
    )


@contextlib.contextmanager
def _two_samplers(
    rank: int, master_port: int, start_server: bool = True
) -> Iterator[tuple[DistPPRNeighborSampler, NativeFetchDistPPRNeighborSampler]]:
    """The plain and the native sampler of this rank, started, with everything stopped on exit."""
    dataset = build_heterogeneous_partition(rank, 2)
    samplers: list[DistPPRNeighborSampler] = []
    try:
        if start_server:
            start_native_neighbor_server(
                dataset, serve_features=False, advertised_host="127.0.0.1"
            )
        init_partition_rpc(rank, 2, master_port)
        plain = DistPPRNeighborSampler(**_sampler_kwargs(dataset))
        samplers.append(plain)
        native = NativeFetchDistPPRNeighborSampler(**_sampler_kwargs(dataset))
        samplers.append(native)
        plain.start_loop()
        native.start_loop()
        yield plain, native
        barrier()
    finally:
        for sampler in samplers:
            sampler.shutdown_loop()
        shutdown_rpc()
        stop_native_neighbor_server(dataset)


def _check_fetch_equals_the_rpc_fetch(rank: int, master_port: int) -> None:
    def check() -> None:
        with _two_samplers(rank, master_port) as (plain, native):
            if rank != 0:
                return
            nodes_by_edge_type_id = {
                plain._etype_to_etype_id[USER_BUYS_ITEM]: torch.tensor([0, 1, 5]),
                plain._etype_to_etype_id[USER_FOLLOWS_USER]: torch.tensor([1, 2]),
            }
            expected = plain.run_task(
                plain._batch_fetch_neighbors(nodes_by_edge_type_id)
            )
            actual = native.run_task(
                native._batch_fetch_neighbors(nodes_by_edge_type_id)
            )
            assert set(actual) == set(expected)
            for edge_type_id, expected_tensors in expected.items():
                actual_tensors = actual[edge_type_id]
                assert torch.equal(actual_tensors.node_ids, expected_tensors.node_ids)
                assert torch.equal(
                    actual_tensors.flat_neighbor_ids, expected_tensors.flat_neighbor_ids
                )
                assert torch.equal(actual_tensors.counts, expected_tensors.counts)
                assert expected_tensors.edge_ids is not None
                assert actual_tensors.edge_ids is not None
                assert torch.equal(actual_tensors.edge_ids, expected_tensors.edge_ids)

    run_with_timeout(check)


def _check_one_batch_equals_the_rpc_sampler(rank: int, master_port: int) -> None:
    def check() -> None:
        with _two_samplers(rank, master_port) as (plain, native):
            if rank != 0:
                return
            messages = []
            for sampler in (plain, native):
                output = sampler.run_task(
                    sampler._sample_from_nodes(
                        NodeSamplerInput(node=torch.tensor([0, 1, 5]), input_type=USER)
                    )
                )
                messages.append(sampler.run_task(sampler._collate_fn(output)))
            expected, actual = messages
            assert set(actual) == set(expected)
            for key, expected_value in expected.items():
                actual_value = actual[key]
                assert actual_value.dtype == expected_value.dtype, key
                assert torch.equal(actual_value, expected_value), key

    run_with_timeout(check)


def _check_discovery_raises_on_every_rank(rank: int, master_port: int) -> None:
    def check() -> None:
        dataset = build_heterogeneous_partition(rank, 2)
        try:
            if rank == 0:
                start_native_neighbor_server(
                    dataset, serve_features=False, advertised_host="127.0.0.1"
                )
            init_partition_rpc(rank, 2, master_port)
            plain = DistPPRNeighborSampler(**_sampler_kwargs(dataset))
            raised = False
            try:
                NativeFetchDistPPRNeighborSampler(**_sampler_kwargs(dataset))
            except RuntimeError:
                raised = True
            assert raised, f"rank {rank} did not raise"
            barrier()
            plain.shutdown_loop()
        finally:
            shutdown_rpc()
            stop_native_neighbor_server(dataset)

    run_with_timeout(check)


def _check_weighted_sampling_is_rejected(rank: int, master_port: int) -> None:
    def check() -> None:
        dataset = build_heterogeneous_partition(0, 1)
        init_partition_rpc(0, 1, master_port)
        try:
            raised = False
            try:
                NativeFetchDistPPRNeighborSampler(
                    **_sampler_kwargs(dataset), with_weight=True
                )
            except ValueError:
                raised = True
            assert raised
        finally:
            shutdown_rpc()

    run_with_timeout(check)


class _RecordingChannel:
    """Stands in for the shared-memory channel and records every message sent to it."""

    def __init__(self) -> None:
        self.messages: list[dict[str, torch.Tensor]] = []

    def send(self, message: dict[str, torch.Tensor]) -> None:
        self.messages.append(message)


def _check_tcp_fetch_reports_phase_timings(rank: int, master_port: int) -> None:
    def check() -> None:
        os.environ[SAMPLING_STATS_EVERY_N_BATCHES_ENV] = "1"
        channel = _RecordingChannel()
        dataset = build_heterogeneous_partition(rank, 2)
        sampler = None
        report = None
        try:
            start_native_neighbor_server(
                dataset, serve_features=False, advertised_host="127.0.0.1"
            )
            init_partition_rpc(rank, 2, master_port)
            sampler = NativeFetchDistPPRNeighborSampler(
                **_sampler_kwargs(dataset), channel=channel
            )
            sampler.start_loop()
            if rank == 0:
                sampler.sample_from_nodes(
                    NodeSamplerInput(node=torch.tensor([0, 1, 5]), input_type=USER)
                )
                assert sampler._stats is not None
                deadline = time.monotonic() + 60
                while sampler._stats.last_report is None:
                    assert time.monotonic() < deadline, "no stats window closed"
                    time.sleep(0.05)
                report = sampler._stats.last_report
            barrier()
        finally:
            if sampler is not None:
                sampler.shutdown_loop()
            shutdown_rpc()
            stop_native_neighbor_server(dataset)
        # Checked after the shutdown, so a missing key fails this rank without leaving the other one waiting.
        if rank == 0:
            assert report is not None
            values = {}
            for field in report.split():
                if "=" in field:
                    name, _, text = field.partition("=")
                    values[name] = text
            for key in (
                "nbr_rounds",
                "nbr_wait_ms",
                "nbr_issue_ms",
                "nbr_reply_mb",
                "tcp_frames_sent",
                "tcp_bytes_received",
                "ppr_iterations",
            ):
                assert key in values, f"{key} missing from {report}"
            # One batch per window, so each value is the batch's own total. The report has two decimals, so
            # nbr_reply_mb (a few hundred bytes) can print as 0.00; tcp_bytes_received shows that bytes arrived.
            assert float(values["nbr_rounds"]) >= 1, report
            assert float(values["nbr_wait_ms"]) > 0, report
            assert float(values["nbr_reply_mb"]) >= 0, report
            assert float(values["tcp_frames_sent"]) >= 1, report
            assert float(values["tcp_bytes_received"]) > 0, report

    run_with_timeout(check)


def _triples(
    dataset: DistDataset, edge_type: EdgeType, edge_dir: Literal["in", "out"]
) -> set[tuple[int, int, int]]:
    """The ``(source, destination, edge id)`` of every edge of ``edge_type`` stored on this partition."""
    graph_by_edge_type = dataset.graph
    assert isinstance(graph_by_edge_type, dict)
    topo = graph_by_edge_type[edge_type].topo
    row_ids = torch.repeat_interleave(
        torch.arange(topo.indptr.numel() - 1) + get_compressed_id_offset(topo),
        torch.diff(topo.indptr),
    )
    if edge_dir == "out":
        sources, destinations = row_ids, topo.indices
    else:
        sources, destinations = topo.indices, row_ids
    return set(zip(sources.tolist(), destinations.tolist(), topo.edge_ids.tolist()))


class NativeFetchPPRSamplerTest(TestCase):
    def test_fetch_equals_the_rpc_fetch(self) -> None:
        mp.spawn(_check_fetch_equals_the_rpc_fetch, args=(get_free_port(),), nprocs=2)

    def test_one_batch_equals_the_rpc_sampler(self) -> None:
        mp.spawn(
            _check_one_batch_equals_the_rpc_sampler, args=(get_free_port(),), nprocs=2
        )

    def test_discovery_raises_on_every_rank_when_a_rank_has_no_server(self) -> None:
        mp.spawn(
            _check_discovery_raises_on_every_rank, args=(get_free_port(),), nprocs=2
        )

    def test_tcp_fetch_reports_phase_timings(self) -> None:
        mp.spawn(
            _check_tcp_fetch_reports_phase_timings,
            args=(get_free_port(),),
            nprocs=2,
        )

    def test_weighted_sampling_is_rejected(self) -> None:
        mp.spawn(
            _check_weighted_sampling_is_rejected, args=(get_free_port(),), nprocs=1
        )


class CreateMpProducerTransportTest(TestCase):
    def _producer_transport(
        self,
        sampler_options: PPRSamplerOptions | KHopNeighborSamplerOptions,
        server_address: Optional[tuple[str, int]] = ("127.0.0.1", 1),
        with_weight: bool = False,
    ) -> object:
        dataset = MagicMock()
        dataset.degree_tensor = torch.ones(4, dtype=torch.int32)
        dataset.native_neighbor_server_address = server_address
        sampling_config = MagicMock()
        sampling_config.with_weight = with_weight
        with (
            patch(
                "gigl.distributed.base_dist_loader.DistSamplingProducer"
            ) as producer_class,
            patch.object(BaseDistLoader, "create_colocated_channel"),
        ):
            BaseDistLoader.create_mp_producer(
                dataset=dataset,
                sampler_input=MagicMock(),
                sampling_config=sampling_config,
                worker_options=MagicMock(),
                sampler_options=sampler_options,
                channel_name="test",
            )
        return producer_class.call_args.kwargs["neighbor_transport"]

    def test_create_mp_producer_passes_the_transport_for_ppr_only(self) -> None:
        with patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "tcp"}):
            self.assertIs(
                self._producer_transport(PPRSamplerOptions()), NeighborTransport.TCP
            )
            self.assertIsNone(
                self._producer_transport(KHopNeighborSamplerOptions(num_neighbors=[2]))
            )
        with patch.dict(os.environ):
            os.environ.pop(PPR_NEIGHBOR_TRANSPORT_ENV, None)
            self.assertIsNone(self._producer_transport(PPRSamplerOptions()))
        with patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "rpc"}):
            self.assertIsNone(self._producer_transport(PPRSamplerOptions()))

    def test_tcp_without_a_server_address_fails_before_spawning_workers(self) -> None:
        with patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "tcp"}):
            with self.assertRaises(ValueError) as raised:
                self._producer_transport(PPRSamplerOptions(), server_address=None)
        self.assertIn(PPR_NEIGHBOR_TRANSPORT_ENV, str(raised.exception))
        self.assertIn("build_dataset", str(raised.exception))

    def test_tcp_with_weighted_sampling_fails_before_spawning_workers(self) -> None:
        with patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "tcp"}):
            with self.assertRaises(ValueError):
                self._producer_transport(PPRSamplerOptions(), with_weight=True)

    def test_other_configurations_do_not_need_a_server_address(self) -> None:
        with patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "tcp"}):
            self.assertIsNone(
                self._producer_transport(
                    KHopNeighborSamplerOptions(num_neighbors=[2]), server_address=None
                )
            )
        with patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "rpc"}):
            self.assertIsNone(
                self._producer_transport(PPRSamplerOptions(), server_address=None)
            )


class MultiPartitionGraphTest(TestCase):
    @parameterized.expand(
        [
            param("two_partitions_out", world_size=2, edge_dir="out"),
            param("two_partitions_in", world_size=2, edge_dir="in"),
            param("three_partitions_out", world_size=3, edge_dir="out"),
            param("three_partitions_in", world_size=3, edge_dir="in"),
        ]
    )
    def test_asset_partitions_cover_the_graph(
        self, _name: str, world_size: int, edge_dir: Literal["in", "out"]
    ) -> None:
        datasets = [
            build_heterogeneous_partition(rank, world_size, edge_dir)
            for rank in range(world_size)
        ]
        for edge_type, edge_index in _global_heterogeneous_edge_indices().items():
            expected = {
                (source, destination, edge_id)
                for edge_id, (source, destination) in enumerate(edge_index.t().tolist())
            }
            actual: set[tuple[int, int, int]] = set()
            for dataset in datasets:
                partition_triples = _triples(dataset, edge_type, edge_dir)
                self.assertTrue(actual.isdisjoint(partition_triples), edge_type)
                actual |= partition_triples
            self.assertEqual(actual, expected, edge_type)

    def test_total_degrees(self) -> None:
        degrees = cast(
            dict[NodeType, torch.Tensor], total_degree_tensors("heterogeneous")
        )
        self.assertEqual(degrees[USER].tolist(), [4, 4, 4, 3, 4, 3, 4, 3, 0])
        self.assertEqual(degrees[ITEM].tolist(), [1] * 8)
        self.assertEqual(degrees[TAG].tolist(), [0] * 4)
        for tensor in degrees.values():
            self.assertEqual(tensor.dtype, torch.int32)

    def test_other_graphs_build(self) -> None:
        homogeneous = build_homogeneous_partition(1, 2)
        self.assertIsInstance(homogeneous.node_pb, torch.Tensor)
        labeled = build_labeled_homogeneous_partition(1, 2)
        assert isinstance(labeled.graph, dict)
        self.assertEqual(len(labeled.graph), 3)
        homogeneous_degrees = total_degree_tensors("homogeneous")
        assert isinstance(homogeneous_degrees, torch.Tensor)
        self.assertEqual(homogeneous_degrees.shape, (9,))


if __name__ == "__main__":
    absltest.main()
