"""Tests that the opt-in sampling statistics hooks are inert when off and report the expected fields when on.

The loader tests run a small in-memory PPR graph through ``DistNeighborLoader`` with the statistics off and on, and
compare the sampled batches. The sampling worker is a child process, so its log lines are read from a file that
the test process's stderr is redirected to. The neighbor-round test runs one process per partition, as
``merged_edge_type_rpc_test`` does, so frontiers really route to a remote partition.
"""

import json
import os
import re
import tempfile
import time
from unittest import mock

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import barrier, shutdown_rpc

from gigl.distributed.constants import (
    NATIVE_NEIGHBOR_LOOKUP_ENV,
    SAMPLING_FRONTIER_STATS_ENV,
    SAMPLING_RPC_STATS_ENV,
    SAMPLING_STATS_EVERY_N_BATCHES_ENV,
    SAMPLING_STATS_TAGS_ENV,
)
from gigl.distributed.distributed_neighborloader import DistNeighborLoader
from gigl.distributed.sampler_options import PPRSamplerOptions
from gigl.distributed.utils import get_free_port
from tests.test_assets.distributed.test_dataset import create_homogeneous_dataset
from tests.test_assets.distributed.utils import create_test_process_group
from tests.test_assets.test_case import TestCase
from tests.unit.distributed.dist_ppr_sampler_test import (
    _NUM_TEST_NODES,
    _TEST_ALPHA,
    _TEST_EDGE_INDEX,
    _TEST_EPS,
    _TEST_MAX_PPR_NODES,
)
from tests.unit.distributed.merged_edge_type_rpc_test import (
    _EDGE_TYPES,
    _NUM_NEIGHBORS,
    _build_sampler,
    _frontiers,
    _init_rpc,
    _run_with_timeout,
)

_EVERY_N_BATCHES = 2
_LOG_WAIT_SECONDS = 30
_STATS_KEYS_PER_BATCH_PHASE = (
    "sample_ms",
    "collate_ms",
    "send_ms",
    "batch_ms",
    "msg_mb",
    "collate_wait_ms",
    "nbr_issue_ms",
    "nbr_wait_ms",
    "nbr_rounds",
    "ppr_state_init_ms",
    "ppr_drain_ms",
    "ppr_push_ms",
    "ppr_extract_ms",
    "ppr_neighbor_fetch_ms",
    "ppr_iterations",
    "ppr_walks",
    "induce_init_ms",
    "induce_ms",
    "nodes_per_batch",
    "ppr_edges_per_batch",
    "seeds_per_batch",
)
_RPC_STATS_KEYS = (
    "ppr_exec_calls",
    "ppr_exec_queue_ms",
    "ppr_exec_run_ms",
    "ppr_exec_resume_ms",
    "nbr_local_ms",
    "loop_cpu_s",
)


def _read_lines(path: str, prefix: str, count: int) -> list[str]:
    """Waits until the file at ``path`` has ``count`` lines containing ``prefix``, and returns them."""
    deadline = time.time() + _LOG_WAIT_SECONDS
    while True:
        with open(path) as log_file:
            lines = [line for line in log_file if prefix in line]
        if len(lines) >= count or time.time() > deadline:
            return lines
        time.sleep(0.2)


def _fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"(\S+)=(\S+)", line))


def _run_loader(_: int, enabled: bool, batches_path: str, log_path: str) -> None:
    """Runs a PPR loader over the 5-node graph and writes its batches as JSON to ``batches_path``."""
    log_fd = os.open(log_path, os.O_WRONLY | os.O_APPEND)
    os.dup2(log_fd, 2)
    environment = {
        SAMPLING_STATS_EVERY_N_BATCHES_ENV: str(_EVERY_N_BATCHES),
        SAMPLING_FRONTIER_STATS_ENV: "1",
        SAMPLING_RPC_STATS_ENV: "1",
        SAMPLING_STATS_TAGS_ENV: "phase=test",
    }
    with mock.patch.dict(os.environ, environment if enabled else {}):
        if not enabled:
            for name in environment:
                os.environ.pop(name, None)
        create_test_process_group()
        dataset = create_homogeneous_dataset(
            edge_index=_TEST_EDGE_INDEX, edge_dir="out"
        )
        loader = DistNeighborLoader(
            dataset=dataset,
            num_neighbors=[],
            sampler_options=PPRSamplerOptions(
                alpha=_TEST_ALPHA, eps=_TEST_EPS, max_ppr_nodes=_TEST_MAX_PPR_NODES
            ),
            pin_memory_device=torch.device("cpu"),
            batch_size=1,
        )
        assert (loader._loader_stats is None) == (not enabled)
        # The loader shuffles seeds, and local node order depends on that, so each batch is recorded as its
        # seed and its PPR neighbors by global id.
        batches = []
        for datum in loader:
            neighbors = sorted(
                [datum.node[destination].item(), *attributes]
                for destination, attributes in zip(
                    datum.edge_index[1].tolist(), datum.edge_attr.tolist()
                )
            )
            batches.append({"seed": datum.batch[0].item(), "neighbors": neighbors})
        batches.sort(key=lambda batch: batch["seed"])
        assert len(batches) == _NUM_TEST_NODES
        if enabled:
            report = loader._loader_stats.last_report
            assert report is not None
            assert report.startswith("GLT_LOADER_STATS rank=0 local_rank=0 ")
            assert "phase=test" in report
            loader_fields = _fields(report)
            assert loader_fields["batches"] == str(_EVERY_N_BATCHES)
            for key in ("recv_wait_ms", "collate_ms", "msg_mb", "wall_s"):
                assert key in loader_fields, key
    with open(batches_path, "w") as batches_file:
        json.dump(batches, batches_file)
    shutdown_rpc()


def _run_two_partition_neighbor_round(
    rank: int, master_port: int, log_path: str
) -> None:
    """One merged neighbor round on two partitions with every statistic on; checks the recorded frontier sizes."""
    log_fd = os.open(log_path, os.O_WRONLY | os.O_APPEND)
    os.dup2(log_fd, 2)

    def check() -> None:
        environment = {
            SAMPLING_STATS_EVERY_N_BATCHES_ENV: "1",
            SAMPLING_FRONTIER_STATS_ENV: "1",
            SAMPLING_RPC_STATS_ENV: "1",
            NATIVE_NEIGHBOR_LOOKUP_ENV: "on",
        }
        with mock.patch.dict(os.environ, environment):
            _init_rpc(rank, master_port)
            sampler = _build_sampler(rank, native=True)
        barrier()
        assert sampler._stats is not None
        assert sampler._frontier_stats is not None
        frontier = _frontiers(rank)["mixed_local_and_remote"]
        sampler.run_task(sampler._sample_one_hop_multi_etype(frontier, _NUM_NEIGHBORS))
        # Odd ids are on partition 1, even ids on partition 0.
        num_odd = sum(int((ids % 2 == 1).sum()) for ids in frontier.values())
        num_total = sum(ids.numel() for ids in frontier.values())
        num_remote = num_total - num_odd if rank == 1 else num_odd
        num_local = num_total - num_remote
        line = sampler._stats.batch_done()
        assert line is not None
        stats_fields = _fields(line)
        assert stats_fields["nbr_rounds"] == "1.00"
        assert stats_fields["nbr_rpc_count"] == "1.00"
        for key in (
            "nbr_issue_ms",
            "nbr_wait_ms",
            "nbr_local_ms",
            "nbr_stitch_ms",
            "nbr_req_mb",
            "nbr_reply_mb",
        ):
            assert key in stats_fields, key
        frontier_fields = _fields(sampler._frontier_stats.last_report or "")
        assert (
            frontier_fields["request_ids"] == f"{(1 << num_remote.bit_length()) - 1}:1"
        )
        assert frontier_fields["round_remote_partitions"] == "1:1"
        assert (
            frontier_fields["round_local_ids"]
            == f"{(1 << num_local.bit_length()) - 1}:1"
        )
        barrier()
        sampler.shutdown_loop()
        shutdown_rpc()

    _run_with_timeout(check)


class SamplingStatsHooksTest(TestCase):
    def setUp(self) -> None:
        super().setUp()
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)

    def _path(self, name: str) -> str:
        path = os.path.join(self._directory.name, name)
        open(path, "a").close()
        return path

    def _run(self, enabled: bool) -> tuple[list[dict], str]:
        batches_path = self._path(f"batches_{enabled}.json")
        log_path = self._path(f"log_{enabled}.txt")
        mp.spawn(_run_loader, args=(enabled, batches_path, log_path), nprocs=1)
        with open(batches_path) as batches_file:
            return json.load(batches_file), log_path

    def test_statistics_off_log_nothing_and_on_leave_batches_unchanged(self) -> None:
        batches_off, log_off = self._run(enabled=False)
        batches_on, log_on = self._run(enabled=True)

        self.assertEqual(batches_on, batches_off)
        with open(log_off) as log_file:
            log_text = log_file.read()
        for tag in ("GLT_SAMPLING_STATS", "GLT_LOADER_STATS", "GLT_FRONTIER_STATS"):
            self.assertNotIn(tag, log_text)

        expected_lines = _NUM_TEST_NODES // _EVERY_N_BATCHES
        worker_lines = _read_lines(log_on, "GLT_SAMPLING_STATS", expected_lines)
        self.assertEqual(len(worker_lines), expected_lines)
        # Batches overlap (worker concurrency is above 1), so an early phase of a later batch can land in the previous
        # window; each key is therefore only required somewhere in the run.
        keys_seen: set[str] = set()
        for line in worker_lines:
            fields = _fields(line)
            self.assertEqual(fields["batches"], str(_EVERY_N_BATCHES))
            self.assertEqual(fields["phase"], "test")
            keys_seen.update(fields)
        for key in _STATS_KEYS_PER_BATCH_PHASE + _RPC_STATS_KEYS:
            self.assertIn(key, keys_seen)
        frontier_lines = _read_lines(log_on, "GLT_FRONTIER_STATS", expected_lines)
        self.assertEqual(len(frontier_lines), expected_lines)
        for key in (
            "iteration_frontier",
            "iteration_frontier.0",
            "walk_iterations",
            "round_local_ids",
        ):
            self.assertIn(key, _fields(frontier_lines[0]))
        self.assertEqual(
            len(_read_lines(log_on, "GLT_LOADER_STATS", expected_lines)), expected_lines
        )


class NeighborRoundStatsTest(TestCase):
    def test_remote_request_sizes_and_round_timings_on_two_partitions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, "log.txt")
            open(log_path, "a").close()
            mp.spawn(
                _run_two_partition_neighbor_round,
                args=(get_free_port(), log_path),
                nprocs=2,
            )
        self.assertEqual(len(_EDGE_TYPES), 3)


if __name__ == "__main__":
    absltest.main()
