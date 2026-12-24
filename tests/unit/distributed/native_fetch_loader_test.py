"""Loader-level test of the TCP neighbor transport with two ranks.

Two processes play two machines. Each starts its native neighbor server, builds a ``DistNeighborLoader`` with PPR
sampler options and two sampling workers, and iterates it. The sampling workers are spawned processes that receive the
dataset (and with it the address of the server) through ``share_ipc``, find the other rank's server through the
peer-discovery gather, and fetch the rows of the other partition from it.

The job runs once with ``GIGL_PPR_NEIGHBOR_TRANSPORT=rpc`` and once with ``tcp``. Every batch must be identical,
because no node has more neighbors than the PPR neighbor limit.

Rank 0 has fewer seeds and finishes iterating first, and rank 1 starts iterating only after that. Like the example
trainers and inferencers, each rank then waits at a barrier before it shuts down, so rank 0's server must keep
answering rank 1's sampling workers while rank 0 waits. The test checks that it did, from the server's counters.
"""

import os
import tempfile
import time
from typing import Any, Final
from unittest import mock

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import shutdown_rpc
from torch_geometric.data import HeteroData

from gigl.distributed.constants import (
    FEATURE_TRANSPORT_ENV,
    PPR_NEIGHBOR_TRANSPORT_ENV,
    SAMPLING_RPC_INIT_TIMEOUT_ENV,
)
from gigl.distributed.distributed_neighborloader import DistNeighborLoader
from gigl.distributed.native_neighbor_server import (
    start_native_neighbor_server,
    stop_native_neighbor_server,
)
from gigl.distributed.sampler_options import (
    KHopNeighborSamplerOptions,
    PPRSamplerOptions,
)
from gigl.distributed.utils import get_free_port
from tests.test_assets.distributed.multi_partition_graph import (
    USER,
    build_featured_partition,
    build_heterogeneous_partition,
    native_neighbor_server_if_tcp,
    run_with_timeout,
)
from tests.test_assets.test_case import TestCase
from tests.unit.distributed.native_fetch_differential_test import (
    assert_sample_messages_equal,
)

_WORLD_SIZE: Final[int] = 2
_NUM_SAMPLING_WORKERS: Final[int] = 2
# Users of the heterogeneous test graph; users 0 to 4 live on partition 0, and the walks cross partitions.
_SEEDS_BY_RANK: Final[dict[int, list[int]]] = {0: [0, 2], 1: [1, 3, 5, 7]}
# How long rank 1 waits before it starts iterating, so that rank 0 has finished by then.
_RANK_ONE_START_DELAY_SECONDS: Final[float] = 6.0
_RANK_TIMEOUT_SECONDS: Final[int] = 400
# Loopback addresses that all reach this machine, one per rank.
_FAKE_MACHINE_ADDRESSES: Final[list[str]] = ["127.0.0.1", "127.0.0.2"]

# (dtype name, values) of one tensor, as plain Python objects so that they cross the process boundary safely.
_EncodedTensor = tuple[str, list[Any]]


def _encode_batch(batch: HeteroData) -> dict[str, _EncodedTensor]:
    """Every tensor of the batch, keyed by its path (for example ``user/node``)."""
    encoded: dict[str, _EncodedTensor] = {}
    for store in batch.stores:
        for key, value in store.items():
            if isinstance(value, torch.Tensor):
                path = f"{store._key}/{key}"
                encoded[path] = (
                    str(value.dtype).removeprefix("torch."),
                    value.tolist(),
                )
    return encoded


def _decode_batch(encoded: dict[str, _EncodedTensor]) -> dict[str, torch.Tensor]:
    decoded: dict[str, torch.Tensor] = {}
    for key, (dtype_name, values) in encoded.items():
        decoded[key] = torch.tensor(values, dtype=getattr(torch, dtype_name))
    return decoded


def _run_rank(
    rank: int,
    init_port: int,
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
        dataset = build_heterogeneous_partition(rank, _WORLD_SIZE)
        batches: dict[int, dict[str, _EncodedTensor]] = {}
        counters_at_finish: dict[str, int] = {}
        counters_at_end: dict[str, int] = {}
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
                    num_neighbors=[],
                    input_nodes=(
                        USER,
                        torch.tensor(_SEEDS_BY_RANK[rank], dtype=torch.int64),
                    ),
                    num_workers=_NUM_SAMPLING_WORKERS,
                    batch_size=1,
                    sampler_options=PPRSamplerOptions(),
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
                counters_at_finish = server.take_counters()
            # The barrier keeps this rank's server running until every rank has finished sampling.
            torch.distributed.barrier()
            if server is not None:
                counters_at_end = server.take_counters()
            loader.shutdown()
        shutdown_rpc()
        torch.distributed.destroy_process_group()
        results.put(
            (
                rank,
                batches,
                {"at_finish": counters_at_finish, "after_finish": counters_at_end},
            )
        )

    run_with_timeout(run, timeout_seconds=_RANK_TIMEOUT_SECONDS)


def _run_job(
    transport: str,
) -> tuple[dict[int, dict[int, dict[str, torch.Tensor]]], Any]:
    """Runs both ranks with one transport; returns each rank's batches by seed and each rank's server counters."""
    results = mp.get_context("spawn").Queue()
    with mock.patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: transport}):
        mp.spawn(
            _run_rank,
            args=(get_free_port(), results),
            nprocs=_WORLD_SIZE,
            join=True,
        )
    batches_by_rank: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
    counters_by_rank: dict[int, dict[str, dict[str, int]]] = {}
    for _ in range(_WORLD_SIZE):
        rank, encoded_batches, counters = results.get(timeout=60)
        batches_by_rank[rank] = {
            seed: _decode_batch(encoded) for seed, encoded in encoded_batches.items()
        }
        counters_by_rank[rank] = counters
    return batches_by_rank, counters_by_rank


class NativeFetchLoaderTest(TestCase):
    def test_two_rank_loaders_give_the_same_batches_over_tcp_and_rpc(self) -> None:
        rpc_batches, _ = _run_job("rpc")
        tcp_batches, tcp_counters = _run_job("tcp")

        for rank in range(_WORLD_SIZE):
            self.assertEqual(
                set(tcp_batches[rank]), set(_SEEDS_BY_RANK[rank]), f"rank {rank}"
            )
            self.assertEqual(set(rpc_batches[rank]), set(_SEEDS_BY_RANK[rank]))
            for seed in _SEEDS_BY_RANK[rank]:
                assert_sample_messages_equal(
                    self, tcp_batches[rank][seed], rpc_batches[rank][seed]
                )

        # The comparison above would also pass if no row ever crossed partitions, so check the servers' traffic.
        for rank in range(_WORLD_SIZE):
            received_frames = (
                tcp_counters[rank]["at_finish"]["frames"]
                + tcp_counters[rank]["after_finish"]["frames"]
            )
            self.assertGreater(received_frames, 0, f"rank {rank} served no frames")
        # Rank 0 finished iterating before rank 1 started, so these frames came from rank 1's sampling workers while
        # rank 0 was only waiting at the barrier: a rank that finishes early keeps serving the others.
        self.assertGreater(tcp_counters[0]["after_finish"]["frames"], 0)


# A sampling worker that fails dies before the producer's init barrier, and the parent notices only when the barrier
# times out, at three times this value. The default (600) would make that 1800 s, so the test shortens it.
_MISMATCH_RPC_INIT_TIMEOUT_SECONDS: Final[int] = 60
# Above the 180 s barrier it sets; a rank still running after this is hung and the test fails.
_MISMATCH_RANK_TIMEOUT_SECONDS: Final[int] = 300
_TRANSPORT_BY_RANK: Final[dict[int, str]] = {0: "tcp", 1: "rpc"}


def _run_mismatched_rank(
    rank: int, init_port: int, stderr_directory: str, results: Any
) -> None:
    """Builds a loader whose ``GIGL_FEATURE_TRANSPORT`` is ``tcp`` on rank 0 and ``rpc`` on rank 1.

    The parent's error is only the generic init-barrier failure; the mismatch message is raised inside the sampling
    workers and ends up in their stderr. The sampling workers are spawned from this process and inherit its file
    descriptor 2, so that descriptor is pointed at a file before the loader starts, and the test reads the file.

    Puts ``(rank, name of the exception the loader raised or "", its message)`` on ``results``.
    """
    raised_name = ""
    raised_message = ""
    stderr_file = open(os.path.join(stderr_directory, f"rank_{rank}.txt"), "w")
    os.dup2(stderr_file.fileno(), 2)

    def run() -> None:
        nonlocal raised_name, raised_message
        os.environ[FEATURE_TRANSPORT_ENV] = _TRANSPORT_BY_RANK[rank]
        os.environ[SAMPLING_RPC_INIT_TIMEOUT_ENV] = str(
            _MISMATCH_RPC_INIT_TIMEOUT_SECONDS
        )
        torch.distributed.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{init_port}",
            rank=rank,
            world_size=_WORLD_SIZE,
        )
        dataset = build_featured_partition(rank, _WORLD_SIZE, "heterogeneous")
        if _TRANSPORT_BY_RANK[rank] == "tcp":
            start_native_neighbor_server(
                dataset, serve_features=False, advertised_host="127.0.0.1"
            )
        try:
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
                try:
                    DistNeighborLoader(
                        dataset=dataset,
                        num_neighbors=[2],
                        input_nodes=(USER, torch.tensor([rank], dtype=torch.int64)),
                        num_workers=1,
                        batch_size=1,
                        sampler_options=KHopNeighborSamplerOptions(num_neighbors=[2]),
                        pin_memory_device=torch.device("cpu"),
                        process_start_gap_seconds=0,
                    )
                except Exception as error:
                    raised_name = type(error).__name__
                    raised_message = str(error)
        finally:
            if _TRANSPORT_BY_RANK[rank] == "tcp":
                stop_native_neighbor_server(dataset)

    try:
        run_with_timeout(run, timeout_seconds=_MISMATCH_RANK_TIMEOUT_SECONDS)
    except TimeoutError:
        raised_name = "TimeoutError"
    stderr_file.flush()
    results.put((rank, raised_name, raised_message))


class FeatureTransportMismatchTest(TestCase):
    def test_a_tcp_rank_and_an_rpc_rank_both_raise_and_neither_hangs(self) -> None:
        results = mp.get_context("spawn").Queue()
        with tempfile.TemporaryDirectory() as stderr_directory:
            mp.spawn(
                _run_mismatched_rank,
                args=(get_free_port(), stderr_directory, results),
                nprocs=_WORLD_SIZE,
                join=True,
            )
            raised_by_rank = {}
            for _ in range(_WORLD_SIZE):
                rank, raised_name, raised_message = results.get(timeout=60)
                raised_by_rank[rank] = (raised_name, raised_message)
            stderr_by_rank: dict[int, str] = {}
            for rank in range(_WORLD_SIZE):
                with open(os.path.join(stderr_directory, f"rank_{rank}.txt")) as file:
                    stderr_by_rank[rank] = file.read()
            stderr_tails = "".join(
                f"\n--- end of rank {rank}'s captured stderr ---\n{stderr[-3000:]}"
                for rank, stderr in stderr_by_rank.items()
            )
            for rank in range(_WORLD_SIZE):
                raised_name, raised_message = raised_by_rank[rank]
                self.assertEqual(raised_name, "RuntimeError", f"rank {rank}")
                # The parent only sees that its worker died before the init barrier.
                self.assertIn("dead workers", raised_message, f"rank {rank}")
                # Only the worker's mismatch raise writes this phrase; the parent's own log line on the tcp rank
                # says "must be identical in every process", so it cannot satisfy this assertion.
                mismatch_phrase = (
                    f"{FEATURE_TRANSPORT_ENV} must be identical on every process; got "
                )
                accepted_phrases = [mismatch_phrase]
                if rank == 0:
                    # Rank 0's worker leads the sampling workers' all_gather. In about two runs of five, the rank 1
                    # worker (a follower) raises the mismatch error and exits as soon as it has the gathered values, and
                    # the leader, which was still finishing the gather, then fails with GLT's timeout instead of
                    # raising the mismatch error itself. Rank 1's assertion below still proves the mismatch was
                    # detected from the values this leader contributed.
                    accepted_phrases.append("timed out in all_gather")
                self.assertTrue(
                    any(phrase in stderr_by_rank[rank] for phrase in accepted_phrases),
                    f"rank {rank} has none of {accepted_phrases}{stderr_tails}",
                )


if __name__ == "__main__":
    absltest.main()
