import contextlib
import multiprocessing as std_mp
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any, Callable, Final, Optional
from unittest import mock

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import all_gather, barrier, shutdown_rpc
from graphlearn_torch.sampler import HeteroSamplerOutput, NodeSamplerInput

from gigl.distributed.constants import (
    DEFAULT_SAMPLING_RPC_INIT_TIMEOUT_SECONDS,
    FEATURE_TRANSPORT_ENV,
    NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS_ENV,
    PPR_NEIGHBOR_TRANSPORT_ENV,
    SAMPLING_RPC_INIT_TIMEOUT_ENV,
    SAMPLING_STEADY_STATE_RPC_TIMEOUT_SECONDS,
    SAMPLING_WORKER_INIT_TIMEOUT_MULTIPLIER,
    FeatureTransport,
    sampling_rpc_init_timeout_seconds,
    sampling_worker_init_timeout_seconds,
)
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.dist_neighbor_sampler import DistNeighborSampler
from gigl.distributed.dist_sampling_producer import (
    DistSamplingProducer,
    _narrow_rpc_timeout_after_init,
    _sampling_worker_loop,
)
from gigl.distributed.native_fetch_ppr_sampler import NativeFetchDistPPRNeighborSampler
from gigl.distributed.native_neighbor_server import (
    start_native_neighbor_server,
    stop_native_neighbor_server,
)
from gigl.distributed.utils import get_free_port
from gigl.distributed.utils.sampling_errors import (
    SAMPLING_ERROR_KEY,
    raise_if_sampling_error,
)
from tests.test_assets.distributed.multi_partition_graph import (
    HETEROGENEOUS_EDGE_TYPES,
    USER,
    build_featured_partition,
    build_heterogeneous_partition,
    init_partition_rpc,
    native_neighbor_server_if_tcp,
    run_with_timeout,
    total_degree_tensors,
)
from tests.test_assets.test_case import TestCase


class _ExitedWorker:
    """Stands in for a sampling worker process that died before the barrier."""

    def __init__(self, exitcode: int) -> None:
        self.exitcode = exitcode

    def is_alive(self) -> bool:
        return False

    def join(self, timeout: float | None = None) -> None:
        pass

    def terminate(self) -> None:
        pass


class _EnvRestoringTestCase(TestCase):
    def setUp(self) -> None:
        super().setUp()
        self._saved = os.environ.pop(SAMPLING_RPC_INIT_TIMEOUT_ENV, None)

    def tearDown(self) -> None:
        os.environ.pop(SAMPLING_RPC_INIT_TIMEOUT_ENV, None)
        if self._saved is not None:
            os.environ[SAMPLING_RPC_INIT_TIMEOUT_ENV] = self._saved
        super().tearDown()


class SamplingTimeoutConstantsTest(_EnvRestoringTestCase):
    def test_defaults_apply_when_the_environment_is_unset(self) -> None:
        self.assertEqual(
            sampling_rpc_init_timeout_seconds(),
            DEFAULT_SAMPLING_RPC_INIT_TIMEOUT_SECONDS,
        )
        self.assertEqual(
            sampling_worker_init_timeout_seconds(),
            SAMPLING_WORKER_INIT_TIMEOUT_MULTIPLIER
            * DEFAULT_SAMPLING_RPC_INIT_TIMEOUT_SECONDS,
        )

    def test_the_barrier_bound_scales_with_the_environment_override(self) -> None:
        os.environ[SAMPLING_RPC_INIT_TIMEOUT_ENV] = "1200"

        self.assertEqual(sampling_rpc_init_timeout_seconds(), 1200)
        self.assertEqual(
            sampling_worker_init_timeout_seconds(),
            SAMPLING_WORKER_INIT_TIMEOUT_MULTIPLIER * 1200,
        )

    def test_invalid_values_fall_back_to_the_default(self) -> None:
        for bad in ("not-a-number", "0", "-5", ""):
            os.environ[SAMPLING_RPC_INIT_TIMEOUT_ENV] = bad
            self.assertEqual(
                sampling_rpc_init_timeout_seconds(),
                DEFAULT_SAMPLING_RPC_INIT_TIMEOUT_SECONDS,
                msg=f"for value {bad!r}",
            )


class SteadyStateNarrowingTest(TestCase):
    def test_a_mismatched_bringup_timeout_is_narrowed_to_steady_state(self) -> None:
        with mock.patch("torch.distributed.rpc._set_rpc_timeout") as set_rpc_timeout:
            _narrow_rpc_timeout_after_init(rank=0, bringup_rpc_timeout=3600)

        set_rpc_timeout.assert_called_once_with(
            float(SAMPLING_STEADY_STATE_RPC_TIMEOUT_SECONDS)
        )

    def test_equal_timeouts_leave_the_agent_untouched(self) -> None:
        with mock.patch("torch.distributed.rpc._set_rpc_timeout") as set_rpc_timeout:
            _narrow_rpc_timeout_after_init(
                rank=0,
                bringup_rpc_timeout=SAMPLING_STEADY_STATE_RPC_TIMEOUT_SECONDS,
            )

        set_rpc_timeout.assert_not_called()


class WorkerInitBarrierTest(_EnvRestoringTestCase):
    def _producer_with_workers(self, workers: list) -> DistSamplingProducer:
        producer = DistSamplingProducer.__new__(DistSamplingProducer)
        producer._workers = workers
        # The timeout path calls GLT's shutdown(), which reads these
        producer._shutdown = False
        producer._task_queues = []
        return producer

    def test_a_worker_that_never_arrives_raises_instead_of_hanging(self) -> None:
        os.environ[SAMPLING_RPC_INIT_TIMEOUT_ENV] = "1"
        producer = self._producer_with_workers([_ExitedWorker(exitcode=1)])
        # 2 parties and only this process waiting = the dead worker's slot never fills
        barrier = std_mp.get_context("spawn").Barrier(2)

        with self.assertRaisesRegex(RuntimeError, r"rank -> exitcode.*\{0: 1\}"):
            producer._wait_for_workers_at_barrier(barrier)

    def test_a_full_barrier_passes_without_raising(self) -> None:
        os.environ[SAMPLING_RPC_INIT_TIMEOUT_ENV] = "5"
        producer = self._producer_with_workers([])
        barrier = std_mp.get_context("spawn").Barrier(1)

        producer._wait_for_workers_at_barrier(barrier)


class AllToAllRejectionTest(TestCase):
    def test_worker_loop_rejects_all_to_all(self) -> None:
        worker_options = mock.MagicMock()
        worker_options.worker_world_size = 1
        worker_options.worker_ranks = [0]
        worker_options.use_all2all = True

        with (
            mock.patch("gigl.distributed.dist_sampling_producer.init_worker_group"),
            mock.patch("gigl.distributed.dist_sampling_producer.shutdown_rpc"),
        ):
            with self.assertRaises(ValueError):
                _sampling_worker_loop(
                    0,
                    mock.MagicMock(),
                    mock.MagicMock(),
                    None,
                    mock.MagicMock(),
                    worker_options,
                    mock.MagicMock(),
                    mock.MagicMock(),
                    mock.MagicMock(),
                    mock.MagicMock(),
                    mock.MagicMock(),
                    None,
                )


# The deadline of one native fetch request in the failure tests below, set in every rank process.
_FAILURE_TEST_REQUEST_TIMEOUT_SECONDS: Final[int] = 2
# A rank stuck waiting for a stopped or failed peer fails the test after this long instead of hanging.
_FAILURE_TEST_RANK_LIMIT_SECONDS: Final[int] = 120
# A helper process resumes a stopped rank after this long, even if every other safeguard failed.
_STOPPED_RANK_DEADMAN_SECONDS: Final[int] = 60
_PROCESS_STOPPED_STATE: Final[str] = "T"
# A failure that must come from the request deadline cannot arrive earlier than the deadline minus this margin.
_DEADLINE_MARGIN_SECONDS: Final[float] = 0.25
# The text of the error when a peer does not answer in time (see the client's deadline check).
_DEADLINE_ERROR_FRAGMENT: Final[str] = "no reply within the"
# The error of a fetch that the client's shutdown ended.
_SHUTDOWN_ERROR_FRAGMENT: Final[str] = "neighbor fetch client shut down"
# How long a fetch to the stopped peer is given to be in flight before the sampler is shut down.
_IN_FLIGHT_SETTLE_SECONDS: Final[float] = 0.5


class _RecordingChannel:
    """Stands in for the shared-memory channel and records every message sent to it."""

    def __init__(self) -> None:
        self.messages: list[dict[str, torch.Tensor]] = []

    def send(self, message: dict[str, torch.Tensor]) -> None:
        self.messages.append(message)


def _failure_test_sampler_kwargs(dataset: DistDataset, channel: Any) -> dict[str, Any]:
    return dict(
        data=dataset,
        num_neighbors={edge_type: [5] for edge_type in HETEROGENEOUS_EDGE_TYPES},
        with_edge=True,
        concurrency=1,
        device=torch.device("cpu"),
        degree_tensors=total_degree_tensors("heterogeneous"),
        num_neighbors_per_hop=100,
        include_sampled_edges=True,
        channel=channel,
    )


@contextlib.contextmanager
def _native_sampler(
    rank: int, master_port: int, channel: Any = None, start_server: bool = True
) -> Iterator[tuple[NativeFetchDistPPRNeighborSampler, DistDataset]]:
    """The native sampler of this rank over the 2-partition heterogeneous graph, with everything stopped on exit.

    Sets the transport and the request deadline in this process, the same in both ranks.
    The server is started with the TCP helper unless ``start_server`` is false, and then it is the caller's to stop.
    """
    os.environ[PPR_NEIGHBOR_TRANSPORT_ENV] = "tcp"
    os.environ[NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS_ENV] = str(
        _FAILURE_TEST_REQUEST_TIMEOUT_SECONDS
    )
    dataset = build_heterogeneous_partition(rank, 2)
    server_context = contextlib.nullcontext()
    if start_server:
        server_context = native_neighbor_server_if_tcp(dataset)
    sampler: Optional[NativeFetchDistPPRNeighborSampler] = None
    try:
        with server_context:
            if not start_server:
                start_native_neighbor_server(
                    dataset, serve_features=False, advertised_host="127.0.0.1"
                )
            init_partition_rpc(rank, 2, master_port)
            try:
                sampler = NativeFetchDistPPRNeighborSampler(
                    **_failure_test_sampler_kwargs(dataset, channel)
                )
                sampler.start_loop()
                yield sampler, dataset
            finally:
                if sampler is not None:
                    sampler.shutdown_loop()
                shutdown_rpc()
    finally:
        stop_native_neighbor_server(dataset)


def _process_state(process_id: int) -> str:
    """The state letter of a process from ``/proc/<pid>/stat`` (``T`` is stopped)."""
    with open(f"/proc/{process_id}/stat") as stat_file:
        stat = stat_file.read()
    # The command name is in parentheses and may contain spaces; the state follows the last ")".
    return stat.rsplit(")", 1)[1].split()[0]


def _process_start_time(process_id: int) -> str:
    """The start time of a process in clock ticks since boot (field 22 of ``/proc/<pid>/stat``)."""
    with open(f"/proc/{process_id}/stat") as stat_file:
        stat = stat_file.read()
    # Fields 3 onward follow the last ")", so field 22 is at index 19.
    return stat.rsplit(")", 1)[1].split()[19]


def _wait_until_stopped(process_id: int, limit_seconds: float) -> None:
    deadline = time.monotonic() + limit_seconds
    while _process_state(process_id) != _PROCESS_STOPPED_STATE:
        if time.monotonic() > deadline:
            raise AssertionError(f"Process {process_id} did not stop.")
        time.sleep(0.05)


def _stop_this_process_until_resumed() -> None:
    """Sends ``SIGSTOP`` to this process and returns once something sends ``SIGCONT``.

    A helper process sends ``SIGCONT`` after ``_STOPPED_RANK_DEADMAN_SECONDS`` whatever else happens, and is reaped here.
    It signals only if the pid still has the start time recorded here, so a recycled pid is never signalled.
    """
    process_id = os.getpid()
    start_time = _process_start_time(process_id)
    deadman = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import os, signal, sys, time\n"
            "pid, seconds, start_time = sys.argv[1:4]\n"
            "time.sleep(float(seconds))\n"
            "try:\n"
            "    stat = open('/proc/' + pid + '/stat').read()\n"
            "except OSError:\n"
            "    sys.exit(0)\n"
            "if stat.rsplit(')', 1)[1].split()[19] == start_time:\n"
            "    os.kill(int(pid), signal.SIGCONT)\n",
            str(process_id),
            str(_STOPPED_RANK_DEADMAN_SECONDS),
            start_time,
        ]
    )
    try:
        os.kill(process_id, signal.SIGSTOP)
    finally:
        deadman.kill()
        deadman.wait()


def _peer_process_id(rank: int) -> int:
    """Swaps process ids with the other rank (a collective) and returns the other rank's."""
    gathered = all_gather((rank, os.getpid()))
    for other_rank, process_id in gathered.values():
        if other_rank != rank:
            return process_id
    raise AssertionError("No other rank answered.")


def _time_failing_batch(
    sampler: NativeFetchDistPPRNeighborSampler,
    seeds: list[int],
    limit_seconds: float,
    minimum_seconds: float = 0.0,
    required_message_fragment: Optional[str] = None,
) -> float:
    """Runs one batch that must fail with ``RuntimeError`` within ``limit_seconds``; returns the elapsed seconds.

    Also fails if it fails sooner than ``minimum_seconds`` or if the error text lacks ``required_message_fragment``,
    so that a failure for another reason (a refused connection, a broken setup) is not mistaken for the deadline.
    """
    return _time_failing_call(
        lambda: _run_batch(sampler, seeds),
        f"The batch for {seeds}",
        limit_seconds,
        minimum_seconds,
        required_message_fragment,
    )


def _time_failing_call(
    call: Callable[[], None],
    description: str,
    limit_seconds: float,
    minimum_seconds: float = 0.0,
    required_message_fragment: Optional[str] = None,
) -> float:
    """Runs ``call``, which must fail with ``RuntimeError`` within ``limit_seconds``; returns the elapsed seconds.

    Also fails if it fails sooner than ``minimum_seconds`` or if the error text lacks ``required_message_fragment``.
    """
    start = time.monotonic()
    try:
        call()
    except RuntimeError as error:
        elapsed = time.monotonic() - start
        if required_message_fragment is not None:
            assert required_message_fragment in str(error), str(error)
    else:
        raise AssertionError(f"{description} did not fail.")
    print(
        f"FAILING_BATCH_ELAPSED_SECONDS {elapsed:.3f} limit {limit_seconds}", flush=True
    )
    assert elapsed < limit_seconds, (
        f"Failed after {elapsed:.1f}s, limit {limit_seconds}s"
    )
    assert elapsed >= minimum_seconds, (
        f"Failed after {elapsed:.3f}s, sooner than the {minimum_seconds}s minimum"
    )
    return elapsed


def _run_batch(sampler: NativeFetchDistPPRNeighborSampler, seeds: list[int]) -> None:
    sampler.run_task(
        sampler._sample_from_nodes(
            NodeSamplerInput(node=torch.tensor(seeds), input_type=USER)
        )
    )


def _check_then_release_peer(
    check: Callable[[], None], peer_process_id: int
) -> Optional[BaseException]:
    """Runs this rank's check and always resumes the peer afterwards, also when the check fails.

    Returns the failure instead of raising it, so the caller can pass the next barrier first and the other rank is
    not left waiting for the whole alarm.
    """
    failure: Optional[BaseException] = None
    try:
        check()
    except BaseException as error:
        failure = error
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(peer_process_id, signal.SIGCONT)
    return failure


def _rank_for_a_stopped_peer(rank: int, master_port: int) -> None:
    def run() -> None:
        channel = _RecordingChannel() if rank == 0 else None
        with _native_sampler(rank, master_port, channel) as (sampler, _):
            peer_process_id = _peer_process_id(rank)
            barrier()
            failure: Optional[BaseException] = None
            if rank == 1:
                _stop_this_process_until_resumed()
            else:

                def check() -> None:
                    _wait_until_stopped(peer_process_id, limit_seconds=10)
                    assert channel is not None
                    start = time.monotonic()
                    sampler.sample_from_nodes(
                        NodeSamplerInput(node=torch.tensor([5, 7]), input_type=USER)
                    )
                    sampler.wait_all()
                    elapsed = time.monotonic() - start
                    print(
                        f"WAIT_ALL_ELAPSED_SECONDS {elapsed:.3f} limit 15", flush=True
                    )
                    assert elapsed < 15, f"wait_all took {elapsed:.1f}s"
                    assert (
                        elapsed
                        >= _FAILURE_TEST_REQUEST_TIMEOUT_SECONDS
                        - _DEADLINE_MARGIN_SECONDS
                    ), (
                        f"wait_all returned after {elapsed:.3f}s, sooner than the deadline"
                    )
                    assert len(channel.messages) == 1, len(channel.messages)
                    message = channel.messages[0]
                    assert SAMPLING_ERROR_KEY in message
                    try:
                        raise_if_sampling_error(message)
                    except RuntimeError as error:
                        assert _DEADLINE_ERROR_FRAGMENT in str(error), str(error)
                    else:
                        raise AssertionError("raise_if_sampling_error did not raise.")
                    # The deadline failed the peer for good: a batch for user 8, which the peer owns, fails at once with
                    # that first cause, although the peer runs again.
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(peer_process_id, signal.SIGCONT)
                    _time_failing_batch(
                        sampler,
                        [8],
                        limit_seconds=1,
                        required_message_fragment=_DEADLINE_ERROR_FRAGMENT,
                    )

                failure = _check_then_release_peer(check, peer_process_id)
            barrier()
            if failure is not None:
                raise failure

    run_with_timeout(run, _FAILURE_TEST_RANK_LIMIT_SECONDS)


def _rank_for_shutdown_with_a_fetch_in_flight(rank: int, master_port: int) -> None:
    def run() -> None:
        with _native_sampler(rank, master_port) as (sampler, _):
            peer_process_id = _peer_process_id(rank)
            barrier()
            failure: Optional[BaseException] = None
            if rank == 1:
                _stop_this_process_until_resumed()
            else:

                def check() -> None:
                    _wait_until_stopped(peer_process_id, limit_seconds=10)
                    outcomes: list[BaseException] = []

                    def fetch_from_the_stopped_peer() -> None:
                        try:
                            _run_batch(sampler, [5, 7])
                        except BaseException as error:
                            outcomes.append(error)

                    fetching_thread = threading.Thread(
                        target=fetch_from_the_stopped_peer
                    )
                    fetching_thread.start()
                    # The peer is stopped, so the fetch cannot be answered: it stays in flight until something ends it.
                    time.sleep(_IN_FLIGHT_SETTLE_SECONDS)
                    assert fetching_thread.is_alive(), outcomes
                    start = time.monotonic()
                    sampler.shutdown_loop()
                    fetching_thread.join(timeout=_FAILURE_TEST_REQUEST_TIMEOUT_SECONDS)
                    elapsed = time.monotonic() - start
                    assert not fetching_thread.is_alive(), "the fetch is still pending"
                    assert len(outcomes) == 1, outcomes
                    assert isinstance(outcomes[0], RuntimeError), repr(outcomes[0])
                    # The shutdown ended the fetch, not its deadline.
                    assert _SHUTDOWN_ERROR_FRAGMENT in str(outcomes[0]), str(
                        outcomes[0]
                    )
                    assert _DEADLINE_ERROR_FRAGMENT not in str(outcomes[0])
                    assert elapsed < _FAILURE_TEST_REQUEST_TIMEOUT_SECONDS, elapsed

                failure = _check_then_release_peer(check, peer_process_id)
            barrier()
            if failure is not None:
                raise failure

    run_with_timeout(run, _FAILURE_TEST_RANK_LIMIT_SECONDS)


def _rank_for_a_stopped_server(rank: int, master_port: int) -> None:
    def run() -> None:
        with _native_sampler(rank, master_port, start_server=False) as (
            sampler,
            dataset,
        ):
            failure: Optional[BaseException] = None
            if rank == 0:
                try:
                    _run_batch(sampler, [5, 7])
                except BaseException as error:
                    failure = error
            barrier()
            if rank == 1:
                stop_native_neighbor_server(dataset)
            barrier()
            if rank == 0 and failure is None:
                try:
                    _time_failing_batch(sampler, [1, 3], limit_seconds=5)
                    _time_failing_batch(sampler, [1, 3], limit_seconds=1)
                except BaseException as error:
                    failure = error
            barrier()
            if failure is not None:
                raise failure

    run_with_timeout(run, _FAILURE_TEST_RANK_LIMIT_SECONDS)


class NativeFetchFailureTest(TestCase):
    def test_a_failed_fetch_reaches_the_loader_as_a_sampling_error(self) -> None:
        mp.spawn(
            _rank_for_a_stopped_peer,
            args=(get_free_port(),),
            nprocs=2,
        )

    def test_a_stopped_server_fails_later_batches_quickly(self) -> None:
        mp.spawn(_rank_for_a_stopped_server, args=(get_free_port(),), nprocs=2)

    def test_shutting_the_sampler_down_with_a_fetch_in_flight_fails_it(self) -> None:
        mp.spawn(
            _rank_for_shutdown_with_a_fetch_in_flight,
            args=(get_free_port(),),
            nprocs=2,
        )


# The error names the partition that did not answer, as "partition 1 (host:port)".
_PARTITION_ONE_FRAGMENT: Final[str] = "partition 1 ("


@contextlib.contextmanager
def _feature_fetch_sampler(
    rank: int, master_port: int, channel: Any = None, start_server: bool = True
) -> Iterator[tuple[DistNeighborSampler, DistDataset]]:
    """The k-hop sampler of this rank with the tcp feature transport and the rpc neighbor transport.

    The graph is the 2-partition featured heterogeneous graph; everything is stopped on exit.
    Sets the transports and the request deadline in this process, the same in both ranks.
    The server is started with the TCP helper unless ``start_server`` is false, and then it is the caller's to stop.
    """
    os.environ.pop(PPR_NEIGHBOR_TRANSPORT_ENV, None)
    os.environ[FEATURE_TRANSPORT_ENV] = "tcp"
    os.environ[NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS_ENV] = str(
        _FAILURE_TEST_REQUEST_TIMEOUT_SECONDS
    )
    dataset = build_featured_partition(rank, 2, "heterogeneous")
    server_context = contextlib.nullcontext()
    if start_server:
        server_context = native_neighbor_server_if_tcp(dataset)
    sampler: Optional[DistNeighborSampler] = None
    try:
        with server_context:
            if not start_server:
                start_native_neighbor_server(
                    dataset, serve_features=True, advertised_host="127.0.0.1"
                )
            init_partition_rpc(rank, 2, master_port)
            try:
                sampler = DistNeighborSampler(
                    data=dataset,
                    num_neighbors={
                        edge_type: [5] for edge_type in HETEROGENEOUS_EDGE_TYPES
                    },
                    with_edge=False,
                    collect_features=True,
                    concurrency=1,
                    device=torch.device("cpu"),
                    channel=channel,
                    feature_transport=FeatureTransport.TCP,
                )
                sampler.start_loop()
                yield sampler, dataset
            finally:
                if sampler is not None:
                    sampler.shutdown_loop()
                shutdown_rpc()
    finally:
        stop_native_neighbor_server(dataset)


def _users_output(user_ids: list[int]) -> HeteroSamplerOutput:
    """A sampler output with only these users: it needs no neighbor request, only their features."""
    return HeteroSamplerOutput(
        node={USER: torch.tensor(user_ids)},
        row={},
        col={},
        edge=None,
        input_type=USER,
    )


def _collate_users(sampler: DistNeighborSampler, user_ids: list[int]) -> None:
    sampler.run_task(sampler._collate_fn(_users_output(user_ids)))


def _rank_for_a_stopped_feature_peer(rank: int, master_port: int) -> None:
    def run() -> None:
        channel = _RecordingChannel() if rank == 0 else None
        with _feature_fetch_sampler(rank, master_port, channel) as (sampler, _):
            peer_process_id = _peer_process_id(rank)
            barrier()
            failure: Optional[BaseException] = None
            if rank == 1:
                _stop_this_process_until_resumed()
            else:

                def check() -> None:
                    _wait_until_stopped(peer_process_id, limit_seconds=10)
                    minimum = (
                        _FAILURE_TEST_REQUEST_TIMEOUT_SECONDS - _DEADLINE_MARGIN_SECONDS
                    )
                    assert channel is not None

                    # The sampler output is built by hand, so that no neighbor request is needed.
                    async def sample_users(_: Any) -> HeteroSamplerOutput:
                        return _users_output([0, 5, 7])

                    start = time.monotonic()
                    with mock.patch.object(sampler, "_sample_from_nodes", sample_users):
                        sampler.sample_from_nodes(
                            NodeSamplerInput(node=torch.tensor([0]), input_type=USER)
                        )
                        sampler.wait_all()
                    elapsed = time.monotonic() - start
                    print(
                        f"WAIT_ALL_ELAPSED_SECONDS {elapsed:.3f} limit 15", flush=True
                    )
                    assert minimum <= elapsed < 15, f"wait_all took {elapsed:.3f}s"
                    assert len(channel.messages) == 1, len(channel.messages)
                    message = channel.messages[0]
                    assert SAMPLING_ERROR_KEY in message
                    try:
                        raise_if_sampling_error(message)
                    except RuntimeError as error:
                        assert _PARTITION_ONE_FRAGMENT in str(error), str(error)
                    else:
                        raise AssertionError("raise_if_sampling_error did not raise.")
                    os.kill(peer_process_id, signal.SIGCONT)
                    # Users 0 and 2 are this rank's: no fetch. The deadline failed the peer for good, so a remote fetch
                    # fails at once with that first cause, although the peer runs again.
                    _collate_users(sampler, [0, 2])
                    _time_failing_call(
                        lambda: _collate_users(sampler, [5, 7]),
                        "The collate of users 5 and 7",
                        limit_seconds=1,
                        required_message_fragment=_DEADLINE_ERROR_FRAGMENT,
                    )

                failure = _check_then_release_peer(check, peer_process_id)
            barrier()
            if failure is not None:
                raise failure

    run_with_timeout(run, _FAILURE_TEST_RANK_LIMIT_SECONDS)


def _rank_for_a_stopped_feature_server(rank: int, master_port: int) -> None:
    def run() -> None:
        with _feature_fetch_sampler(rank, master_port, start_server=False) as (
            sampler,
            dataset,
        ):
            failure: Optional[BaseException] = None
            if rank == 0:
                try:
                    _collate_users(sampler, [0, 5, 7])
                    # The first batch really went over the wire.
                    assert sampler._feature_fetch_client is not None
                    counters = sampler._feature_fetch_client.client.take_counters()
                    assert counters["tcp_feature_ids_sent"] > 0, counters
                except BaseException as error:
                    failure = error
            barrier()
            if rank == 1:
                stop_native_neighbor_server(dataset)
            barrier()
            if rank == 0 and failure is None:
                try:
                    for limit_seconds in (5, 1):
                        _time_failing_call(
                            lambda: _collate_users(sampler, [0, 5, 7]),
                            "The collate of users 0, 5 and 7",
                            limit_seconds=limit_seconds,
                            required_message_fragment=_PARTITION_ONE_FRAGMENT,
                        )
                except BaseException as error:
                    failure = error
            barrier()
            if failure is not None:
                raise failure

    run_with_timeout(run, _FAILURE_TEST_RANK_LIMIT_SECONDS)


class NativeFeatureFetchFailureTest(TestCase):
    def test_a_failed_feature_fetch_reaches_the_loader_as_a_sampling_error(
        self,
    ) -> None:
        mp.spawn(
            _rank_for_a_stopped_feature_peer,
            args=(get_free_port(),),
            nprocs=2,
        )

    def test_a_stopped_server_fails_later_feature_fetches_quickly(self) -> None:
        mp.spawn(_rank_for_a_stopped_feature_server, args=(get_free_port(),), nprocs=2)


if __name__ == "__main__":
    absltest.main()
