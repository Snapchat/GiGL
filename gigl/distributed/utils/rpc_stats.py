"""Opt-in client-side RPC statistics for the sampling workers.

Set ``GIGL_SAMPLING_RPC_STATS=1`` together with ``GIGL_SAMPLING_STATS_EVERY_N_BATCHES=<N>``. On top of the
``GLT_SAMPLING_STATS`` fields, the sampling workers then report:

- ``ppr_exec_calls``, ``ppr_exec_queue_ms``, ``ppr_exec_run_ms``, ``ppr_exec_resume_ms``: the hand-off of each PPR C++
  call to the default executor. ``queue`` is the time from submitting a call to the executor thread starting it, ``run``
  the time the function ran on that thread, and ``resume`` the time from the function returning to the awaiting coroutine
  resuming on the event loop. Calls of concurrent coroutines are each counted in full.
- ``loop_lag_samples``, ``loop_lag_mean_ms``, ``loop_lag_p50_ms``, ``loop_lag_p99_ms``, ``loop_lag_max_ms``: how late a
  5 ms timer on the sampler's event loop fires, which is how long the loop was busy or blocked.
- ``nbr_local_ms``, ``nbr_stitch_ms``, ``nbr_rpc_count``, ``nbr_req_mb``, ``nbr_reply_mb``: the local lookups, the
  stitching of the partial results, and the number and tensor payload sizes of the neighbor RPCs of each batch.

The event-loop thread's CPU time is ``loop_cpu_s`` of the stats line, which is always reported. Only client-side work is
timed; nothing is measured on the serving side.
"""

import asyncio
import math
import os
import threading
import time
from typing import Any, Callable, Final, Optional

import torch
from graphlearn_torch.sampler import NeighborOutput

from gigl.distributed.constants import SAMPLING_RPC_STATS_ENV
from gigl.distributed.utils.sampling_stats import (
    SamplingStats,
    sampling_stats_every_n_batches,
)

# The requested sleep of each event-loop lag sample.
LOOP_LAG_INTERVAL_SECONDS: Final[float] = 0.005

# Per window, at most this many lag samples are kept for the percentiles; the mean and maximum cover all of them.
LOOP_LAG_MAX_RETAINED_SAMPLES: Final[int] = 100_000

LOOP_LAG_STOP_TIMEOUT_SECONDS: Final[float] = 1.0


def sampling_rpc_stats_enabled() -> bool:
    """Whether ``GIGL_SAMPLING_RPC_STATS`` is ``1`` or ``true`` and the stats window is positive."""
    raw = os.environ.get(SAMPLING_RPC_STATS_ENV, "")
    if raw.strip().lower() not in ("1", "true"):
        return False
    return sampling_stats_every_n_batches() > 0


def payload_bytes(value: object) -> int:
    """Tensor bytes in a request or reply made of tensors, ``NeighborOutput`` and tuples or lists of them.

    Example:
        >>> payload_bytes([torch.zeros(3, dtype=torch.int64), (torch.zeros(2, dtype=torch.int32),)])
        32
    """
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, NeighborOutput):
        return payload_bytes((value.nbr, value.nbr_num, value.edge))
    if isinstance(value, (tuple, list)):
        return sum(payload_bytes(item) for item in value)
    return 0


def _nearest_rank(sorted_values: list[float], fraction: float) -> float:
    """The nearest-rank percentile of a non-empty ascending list; ``fraction`` is in ``(0, 1]``.

    Example:
        >>> _nearest_rank([1.0, 2.0, 3.0, 4.0], 0.5)
        2.0
        >>> _nearest_rank([1.0, 2.0, 3.0, 4.0], 0.99)
        4.0
    """
    rank = math.ceil(fraction * len(sorted_values))
    return sorted_values[rank - 1]


class EventLoopLagProbe:
    """Reports how late a periodic timer on an event loop fires, as window gauges.

    Registers itself as a reporter of ``stats``. ``start`` schedules a coroutine on the loop that repeatedly sleeps
    ``interval_seconds`` and records ``actual - requested`` in milliseconds. ``stop`` cancels it and waits until it has
    exited, so the loop can be stopped without a pending task.

    Args:
        stats: The statistics whose window-close line gets the gauges.
        interval_seconds: The requested sleep of each sample.
    """

    def __init__(
        self,
        stats: SamplingStats,
        interval_seconds: float = LOOP_LAG_INTERVAL_SECONDS,
    ) -> None:
        self._interval_seconds = interval_seconds
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._task: Optional["asyncio.Task[None]"] = None
        self._exited = threading.Event()
        self._reset_window_locked()
        stats.register_reporter(self.report_window)

    def _reset_window_locked(self) -> None:
        self._samples = 0
        self._sum_ms = 0.0
        self._max_ms = 0.0
        self._retained_ms: list[float] = []

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        """Schedules the probe on ``loop``, which must be running or about to run."""
        if self._loop is not None:
            return
        self._loop = loop
        loop.call_soon_threadsafe(self._create_task)

    def _create_task(self) -> None:
        self._task = asyncio.ensure_future(self._run())

    def stop(self) -> None:
        """Cancels the probe and waits for it to exit."""
        if self._loop is None or not self._loop.is_running():
            return
        self._loop.call_soon_threadsafe(self._cancel_task)
        self._exited.wait(LOOP_LAG_STOP_TIMEOUT_SECONDS)

    def _cancel_task(self) -> None:
        assert self._task is not None
        self._task.cancel()

    async def _run(self) -> None:
        try:
            while True:
                start = time.perf_counter()
                await asyncio.sleep(self._interval_seconds)
                elapsed_seconds = time.perf_counter() - start
                self.record((elapsed_seconds - self._interval_seconds) * 1e3)
        finally:
            self._exited.set()

    def record(self, overshoot_ms: float) -> None:
        """Adds one sample, the milliseconds by which a sleep overshot its requested time."""
        with self._lock:
            self._samples += 1
            self._sum_ms += overshoot_ms
            self._max_ms = max(self._max_ms, overshoot_ms)
            if len(self._retained_ms) < LOOP_LAG_MAX_RETAINED_SAMPLES:
                self._retained_ms.append(overshoot_ms)

    def report_window(self) -> dict[str, str]:
        """Returns the gauges of the window and starts a new window."""
        with self._lock:
            if self._samples == 0:
                return {}
            retained = sorted(self._retained_ms)
            fields = {
                "loop_lag_samples": str(self._samples),
                "loop_lag_mean_ms": f"{self._sum_ms / self._samples:.3f}",
                "loop_lag_p50_ms": f"{_nearest_rank(retained, 0.50):.3f}",
                "loop_lag_p99_ms": f"{_nearest_rank(retained, 0.99):.3f}",
                "loop_lag_max_ms": f"{self._max_ms:.3f}",
            }
            self._reset_window_locked()
        return fields


async def timed_run_in_executor(
    stats: SamplingStats,
    loop: asyncio.AbstractEventLoop,
    func: Callable[..., Any],
    *args: Any,
) -> Any:
    """Runs ``func`` on the loop's default executor and adds its hand-off timings to ``stats``.

    Adds, in milliseconds, ``ppr_exec_queue_ms`` (submit to ``func`` starting on the executor thread),
    ``ppr_exec_run_ms`` (``func`` running) and ``ppr_exec_resume_ms`` (``func`` returning to this coroutine
    resuming), and ``ppr_exec_calls`` as 1. Nothing is added for a call cancelled before ``func`` finished.
    """
    submitted = time.perf_counter()
    started: Optional[float] = None
    finished: Optional[float] = None

    def timed_func() -> Any:
        nonlocal started, finished
        started = time.perf_counter()
        try:
            return func(*args)
        finally:
            finished = time.perf_counter()

    try:
        return await loop.run_in_executor(None, timed_func)
    finally:
        resumed = time.perf_counter()
        if started is not None and finished is not None:
            stats.add("ppr_exec_calls", 1)
            stats.add("ppr_exec_queue_ms", (started - submitted) * 1e3)
            stats.add("ppr_exec_run_ms", (finished - started) * 1e3)
            stats.add("ppr_exec_resume_ms", (resumed - finished) * 1e3)
