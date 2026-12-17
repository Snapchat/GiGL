"""Loader-level test of the TCP feature transport with two ranks.

Two processes play two machines. Each starts its native server, builds a ``DistNeighborLoader`` with two sampling
workers over a heterogeneous graph with node features, edge features and labels, and iterates it with batch size 1. The
sampling workers receive the dataset (and with it the address of the server) through ``share_ipc``, find the other
rank's server through the piggybacked gather, and fetch the feature rows of the other partition from it.

The job runs once with ``GIGL_FEATURE_TRANSPORT=rpc`` and once with ``tcp``. Every batch must be identical, tensor by
tensor, because no node has more neighbors than the sampler's neighbor limit.
"""

import os
import time
from typing import Any, Callable, Final
from unittest import mock

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import shutdown_rpc
from parameterized import param, parameterized
from torch_geometric.data import Data, HeteroData

from gigl.distributed.constants import FEATURE_TRANSPORT_ENV
from gigl.distributed.dist_ablp_neighborloader import DistABLPLoader
from gigl.distributed.distributed_neighborloader import DistNeighborLoader
from gigl.distributed.sampler_options import (
    KHopNeighborSamplerOptions,
    PPRSamplerOptions,
    SamplerOptions,
)
from gigl.distributed.utils import get_free_port
from tests.test_assets.distributed.multi_partition_graph import (
    USER,
    build_featured_partition,
    native_neighbor_server_if_tcp,
    run_with_timeout,
)
from tests.test_assets.test_case import TestCase
from tests.unit.distributed.native_fetch_differential_test import (
    assert_sample_messages_equal,
)
from tests.unit.distributed.native_fetch_loader_test import (
    _FAKE_MACHINE_ADDRESSES,
    _NUM_SAMPLING_WORKERS,
    _RANK_ONE_START_DELAY_SECONDS,
    _RANK_TIMEOUT_SECONDS,
    _SEEDS_BY_RANK,
    _WORLD_SIZE,
    _decode_batch,
    _encode_batch,
)

# Above the largest degree of the test graph (4), so that sampling keeps every neighbor and the batches are exact.
_NEIGHBOR_LIMIT: Final[int] = 10
_EncodedBatches = dict[int, dict[str, Any]]


def _run_rank(
    rank: int,
    init_port: int,
    sampler_options: SamplerOptions,
    results: Any,
) -> None:
    """One rank: server, loader, iteration, barrier, shutdown. Puts ``(rank, batches, counters)`` on ``results``."""

    def run() -> None:
        torch.distributed.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{init_port}",
            rank=rank,
            world_size=_WORLD_SIZE,
        )
        # Unpacked, because the packed bytes are covered by the sampler-level differential test.
        dataset = build_featured_partition(
            rank, _WORLD_SIZE, "heterogeneous", packed=False
        )
        num_neighbors = [_NEIGHBOR_LIMIT]
        if isinstance(sampler_options, PPRSamplerOptions):
            num_neighbors = []
        batches: _EncodedBatches = {}
        counters: dict[str, int] = {}
        with native_neighbor_server_if_tcp(dataset):
            # One machine plays both ranks, so each rank must look like its own machine to the loader.
            with (
                mock.patch(
                    "gigl.distributed.utils.get_internal_ip_from_all_ranks",
                    return_value=_FAKE_MACHINE_ADDRESSES,
                ),
                mock.patch(
                    "gigl.distributed.utils.degree.get_internal_ip_from_all_ranks",
                    return_value=_FAKE_MACHINE_ADDRESSES,
                ),
            ):
                loader = DistNeighborLoader(
                    dataset=dataset,
                    num_neighbors=num_neighbors,
                    input_nodes=(
                        USER,
                        torch.tensor(_SEEDS_BY_RANK[rank], dtype=torch.int64),
                    ),
                    num_workers=_NUM_SAMPLING_WORKERS,
                    batch_size=1,
                    sampler_options=sampler_options,
                    pin_memory_device=torch.device("cpu"),
                    process_start_gap_seconds=0,
                )
            if rank == 1:
                time.sleep(_RANK_ONE_START_DELAY_SECONDS)
            for batch in loader:
                assert isinstance(batch, HeteroData)
                batches[int(batch[USER].batch[0])] = _encode_batch(batch)
            server = dataset._native_neighbor_server
            if server is not None:
                counters = server.take_counters()
            # The barrier keeps this rank's server running until every rank has finished sampling. Rank 1's workers
            # fetch from rank 0's server after rank 0 finished, so rank 0's counters are read after the barrier too.
            torch.distributed.barrier()
            if server is not None:
                for name, value in server.take_counters().items():
                    counters[name] = counters.get(name, 0) + value
            loader.shutdown()
        shutdown_rpc()
        torch.distributed.destroy_process_group()
        results.put((rank, batches, counters))

    run_with_timeout(run, timeout_seconds=_RANK_TIMEOUT_SECONDS)


def _run_training_rank(
    rank: int,
    init_port: int,
    sampler_options: SamplerOptions,
    results: Any,
) -> None:
    """One rank of the training shape: an ABLP loader and a second loader on one dataset and one server.

    The ABLP loader is the main loader of a training job and the neighbor loader is its random-negative loader. Both
    are alive for the whole iteration, so their sampling workers fetch from the same servers at the same time. The
    graph is the labeled homogeneous one, with packed features, raw features and node labels.
    Puts ``(rank, {"ablp": batches, "negatives": batches}, counters)`` on ``results``.
    """

    def run() -> None:
        torch.distributed.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{init_port}",
            rank=rank,
            world_size=_WORLD_SIZE,
        )
        dataset = build_featured_partition(
            rank,
            _WORLD_SIZE,
            "labeled_homogeneous",
            packed=True,
            labeled_homogeneous_packed=True,
        )
        seeds = torch.tensor(_SEEDS_BY_RANK[rank], dtype=torch.int64)
        batches: dict[str, _EncodedBatches] = {"ablp": {}, "negatives": {}}
        counters: dict[str, int] = {}
        with native_neighbor_server_if_tcp(dataset):
            with (
                mock.patch(
                    "gigl.distributed.utils.get_internal_ip_from_all_ranks",
                    return_value=_FAKE_MACHINE_ADDRESSES,
                ),
                mock.patch(
                    "gigl.distributed.utils.degree.get_internal_ip_from_all_ranks",
                    return_value=_FAKE_MACHINE_ADDRESSES,
                ),
            ):
                ablp_loader = DistABLPLoader(
                    dataset=dataset,
                    num_neighbors=[_NEIGHBOR_LIMIT],
                    input_nodes=seeds,
                    num_workers=_NUM_SAMPLING_WORKERS,
                    batch_size=1,
                    sampler_options=sampler_options,
                    pin_memory_device=torch.device("cpu"),
                    process_start_gap_seconds=0,
                    use_label_edge_index_output=True,
                )
                negatives_loader = DistNeighborLoader(
                    dataset=dataset,
                    num_neighbors=[_NEIGHBOR_LIMIT],
                    input_nodes=seeds,
                    num_workers=1,
                    batch_size=1,
                    sampler_options=sampler_options,
                    pin_memory_device=torch.device("cpu"),
                    process_start_gap_seconds=0,
                )
            if rank == 1:
                time.sleep(_RANK_ONE_START_DELAY_SECONDS)
            # Interleaved, so that both loaders' workers fetch while the other loader is mid-epoch.
            for ablp_batch, negatives_batch in zip(ablp_loader, negatives_loader):
                assert isinstance(ablp_batch, Data)
                assert isinstance(negatives_batch, Data)
                batches["ablp"][int(ablp_batch.batch[0])] = _encode_batch(ablp_batch)
                batches["negatives"][int(negatives_batch.batch[0])] = _encode_batch(
                    negatives_batch
                )
            server = dataset._native_neighbor_server
            if server is not None:
                counters = server.take_counters()
            torch.distributed.barrier()
            if server is not None:
                for name, value in server.take_counters().items():
                    counters[name] = counters.get(name, 0) + value
            ablp_loader.shutdown()
            negatives_loader.shutdown()
        shutdown_rpc()
        torch.distributed.destroy_process_group()
        results.put((rank, batches, counters))

    run_with_timeout(run, timeout_seconds=_RANK_TIMEOUT_SECONDS)


def _run_job(
    transport: str,
    sampler_options: SamplerOptions,
    rank_function: Callable[..., None] = _run_rank,
) -> tuple[dict[int, Any], dict[int, dict[str, int]]]:
    """Runs both ranks with one feature transport; returns each rank's batches and server counters.

    ``rank_function`` decides what a rank puts on the queue as its batches: the batches by seed of ``_run_rank``, or
    the batches by loader name of ``_run_training_rank``.
    """
    results = mp.get_context("spawn").Queue()
    with mock.patch.dict(os.environ, {FEATURE_TRANSPORT_ENV: transport}):
        mp.spawn(
            rank_function,
            args=(get_free_port(), sampler_options, results),
            nprocs=_WORLD_SIZE,
            join=True,
        )
    batches_by_rank: dict[int, Any] = {}
    counters_by_rank: dict[int, dict[str, int]] = {}
    for _ in range(_WORLD_SIZE):
        rank, encoded_batches, counters = results.get(timeout=60)
        if rank_function is _run_rank:
            batches_by_rank[rank] = {
                seed: _decode_batch(encoded)
                for seed, encoded in encoded_batches.items()
            }
        else:
            batches_by_rank[rank] = {
                loader_name: {
                    seed: _decode_batch(encoded) for seed, encoded in by_seed.items()
                }
                for loader_name, by_seed in encoded_batches.items()
            }
        counters_by_rank[rank] = counters
    return batches_by_rank, counters_by_rank


class NativeFeatureFetchLoaderTest(TestCase):
    @parameterized.expand(
        [
            param(
                "khop", sampler_options=KHopNeighborSamplerOptions([_NEIGHBOR_LIMIT])
            ),
            param("ppr", sampler_options=PPRSamplerOptions()),
        ]
    )
    def test_two_rank_loaders_give_the_same_batches_over_tcp_and_rpc_features(
        self, _name: str, sampler_options: SamplerOptions
    ) -> None:
        rpc_batches, _ = _run_job("rpc", sampler_options)
        tcp_batches, tcp_counters = _run_job("tcp", sampler_options)

        for rank in range(_WORLD_SIZE):
            self.assertEqual(
                set(tcp_batches[rank]), set(_SEEDS_BY_RANK[rank]), f"rank {rank}"
            )
            self.assertEqual(set(rpc_batches[rank]), set(_SEEDS_BY_RANK[rank]))
            for seed in _SEEDS_BY_RANK[rank]:
                batch = tcp_batches[rank][seed]
                # The feature tensors are in the batch, so the comparison is not vacuous.
                self.assertTrue(any(key.endswith("/x") for key in batch), batch.keys())
                assert_sample_messages_equal(self, batch, rpc_batches[rank][seed])

        # The comparison above would also pass if no row ever crossed partitions, so check the servers' traffic.
        for rank in range(_WORLD_SIZE):
            self.assertGreater(
                tcp_counters[rank]["feature_rows"],
                0,
                f"rank {rank} served no feature rows",
            )

    def test_the_training_shape_gives_the_same_batches_over_tcp_and_rpc_features(
        self,
    ) -> None:
        sampler_options = KHopNeighborSamplerOptions([_NEIGHBOR_LIMIT])
        rpc_batches, _ = _run_job("rpc", sampler_options, _run_training_rank)
        tcp_batches, tcp_counters = _run_job("tcp", sampler_options, _run_training_rank)

        for rank in range(_WORLD_SIZE):
            for loader_name in ("ablp", "negatives"):
                tcp_by_seed = tcp_batches[rank][loader_name]
                rpc_by_seed = rpc_batches[rank][loader_name]
                self.assertEqual(
                    set(tcp_by_seed), set(_SEEDS_BY_RANK[rank]), f"{loader_name} {rank}"
                )
                self.assertEqual(set(rpc_by_seed), set(_SEEDS_BY_RANK[rank]))
                for seed in _SEEDS_BY_RANK[rank]:
                    batch = tcp_by_seed[seed]
                    # The packed rows are dequantized into x next to the 3 raw columns, and y holds the labels,
                    # so the comparison is not vacuous.
                    self.assertGreater(batch["None/x"].shape[1], 3)
                    self.assertIn("None/y", batch)
                    assert_sample_messages_equal(self, batch, rpc_by_seed[seed])
            self.assertGreater(
                tcp_counters[rank]["feature_rows"],
                0,
                f"rank {rank} served no feature rows",
            )


if __name__ == "__main__":
    absltest.main()
