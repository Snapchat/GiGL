"""Opt-in, aggregated timing counters for the GLT sampling pipeline.

Set ``GIGL_SAMPLING_STATS_EVERY_N_BATCHES=<N>`` on the process that builds a loader. Every
sampling worker it spawns inherits the variable and logs one ``GLT_SAMPLING_STATS`` line per
``N`` batches it produces; the loader logs one ``GLT_LOADER_STATS`` line per ``N`` batches it
consumes. Each line reports per-batch means over its window together with the window's wall
time and CPU time, so throughput and saturation can be read off the line without per-batch
log spam. Unset or ``0`` keeps every hook on its zero-cost path.

``GIGL_SAMPLING_STATS_TAGS`` holds comma-separated ``key=value`` pairs (for example
``phase=baseline_a,seed=3``) that are appended to the scope of every line, so lines from
different runs inside one log can be told apart.

Timers are wall clocks measured per coroutine call and summed into the window, never a shared start/stop
state. Waits that overlap (the two concurrent PPR walks of one batch, or batches that overlap when
``worker_concurrency`` is above 1) are therefore each counted in full, so the phase sums of a line can exceed
the batch wall time.

The ``feat_*`` and ``tcp_feature_*`` keys that appear when remote features are fetched are documented in
``gigl/distributed/utils/feature_fetch_timings.py``.
"""

import os
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Callable, Final, Optional

import torch

from gigl.common.logger import Logger
from gigl.distributed.constants import (
    SAMPLING_FRONTIER_STATS_ENV,
    SAMPLING_STATS_EVERY_N_BATCHES_ENV,
    SAMPLING_STATS_TAGS_ENV,
)

logger = Logger()

_TAG_PAIR: Final = re.compile(r"[A-Za-z0-9_.-]+=[A-Za-z0-9_.-]+")


def parse_sampling_stats_tags(raw: str) -> str:
    """Validates a comma-separated ``key=value`` tag string and returns it space-separated.

    Empty input yields an empty string; invalid input logs a warning and yields an empty string.

    Example:
        >>> parse_sampling_stats_tags("phase=baseline_a,seed=3")
        'phase=baseline_a seed=3'
        >>> parse_sampling_stats_tags("phase=a b")
        ''
    """
    if not raw:
        return ""
    pairs = raw.split(",")
    for pair in pairs:
        if not _TAG_PAIR.fullmatch(pair):
            logger.warning(
                f"{SAMPLING_STATS_TAGS_ENV}={raw!r} is not comma-separated key=value pairs "
                "of [A-Za-z0-9_.-]; ignoring it"
            )
            return ""
    return " ".join(pairs)


def sampling_stats_every_n_batches() -> int:
    """Window length for sampling statistics, in batches; ``0`` means disabled.

    Unset, empty, non-integer and negative values all mean disabled.
    """
    raw = os.environ.get(SAMPLING_STATS_EVERY_N_BATCHES_ENV)
    if not raw:
        return 0
    try:
        parsed = int(raw)
    except ValueError:
        logger.warning(
            f"{SAMPLING_STATS_EVERY_N_BATCHES_ENV}={raw!r} is not an integer; ignoring it"
        )
        return 0
    if parsed < 0:
        logger.warning(
            f"{SAMPLING_STATS_EVERY_N_BATCHES_ENV}={parsed} is negative; ignoring it"
        )
        return 0
    return parsed


def tensor_map_bytes(tensors: dict) -> int:
    """Total storage bytes of the tensors in a ``SampleMessage``-like dict."""
    return sum(
        value.numel() * value.element_size()
        for value in tensors.values()
        if isinstance(value, torch.Tensor)
    )


class SamplingStats:
    """Thread-safe windowed accumulator that emits one summary line every ``every_n_batches``.

    ``add`` accumulates a float per key; ``timer`` adds elapsed milliseconds. ``batch_done``
    advances the window and, at the boundary, logs and resets it. Keys are reported as per-batch
    means, so a value added once per batch reads as its mean and a value added once per RPC
    reads as the per-batch total.

    Example:
        >>> stats = SamplingStats("GLT_SAMPLING_STATS", every_n_batches=2, scope="worker=0")
        >>> stats.add("rpc_count", 3)
        >>> stats.batch_done() is None
        True
        >>> stats.add("rpc_count", 5)
        >>> line = stats.batch_done()
        >>> "rpc_count=4.00" in line and "batches=2" in line
        True
    """

    def __init__(
        self,
        prefix: str,
        every_n_batches: int,
        scope: str,
        log_fn: Callable[[str], None] = logger.info,
    ) -> None:
        if every_n_batches <= 0:
            raise ValueError(f"every_n_batches must be positive, got {every_n_batches}")
        self._prefix = prefix
        self._every_n_batches = every_n_batches
        self._scope = scope
        tags = parse_sampling_stats_tags(os.environ.get(SAMPLING_STATS_TAGS_ENV, ""))
        if tags:
            self._scope = f"{scope} {tags}"
        self._log_fn = log_fn
        self._lock = threading.Lock()
        self._values: dict[str, float] = {}
        self._reporters: list[Callable[[], dict[str, str]]] = []
        self._batches = 0
        # The most recent window report, kept so callers (tests, notebooks) can read it back
        # without capturing logs.
        self.last_report: Optional[str] = None
        # The reporting thread's CPU clock is only meaningful on that thread, so the first
        # window's baseline is taken at its first ``batch_done`` rather than here.
        self._window_thread_cpu: Optional[float] = None
        self._reset_window_clocks()

    @property
    def scope(self) -> str:
        """The scope of every line, with the ``GIGL_SAMPLING_STATS_TAGS`` tags."""
        return self._scope

    def _reset_window_clocks(self) -> None:
        self._window_start = time.perf_counter()
        self._window_start_epoch = time.time()
        times = os.times()
        self._window_proc_cpu = times.user + times.system

    def add(self, key: str, value: float) -> None:
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + value

    def register_reporter(self, reporter: Callable[[], dict[str, str]]) -> None:
        """Adds window-close fields that are not per-batch means.

        ``reporter`` is called under this object's lock at every window close and returns preformatted
        ``key -> value`` fields appended to the line. It must not call ``add`` or ``batch_done``.
        """
        with self._lock:
            self._reporters.append(reporter)

    @contextmanager
    def timer(self, key: str) -> Iterator[None]:
        """Adds the elapsed wall time of the block to ``key`` in milliseconds."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(key, (time.perf_counter() - start) * 1e3)

    def batch_done(self) -> Optional[str]:
        """Counts one finished batch; at a window boundary logs the report and resets.

        Call this from the thread whose CPU time should be reported as ``loop_cpu_s``; the
        very first window's ``loop_cpu_s`` excludes the batch that establishes that baseline.

        Returns:
            The report line when a window closed, else ``None``.
        """
        with self._lock:
            if self._window_thread_cpu is None:
                self._window_thread_cpu = time.thread_time()
            self._batches += 1
            if self._batches < self._every_n_batches:
                return None
            line = self._format_report_locked()
            self._values.clear()
            self._batches = 0
            self._reset_window_clocks()
            self._window_thread_cpu = time.thread_time()
            self.last_report = line
        self._log_fn(line)
        return line

    def _format_report_locked(self) -> str:
        batches = self._batches
        wall_s = time.perf_counter() - self._window_start
        times = os.times()
        proc_cpu_s = times.user + times.system - self._window_proc_cpu
        assert self._window_thread_cpu is not None
        loop_cpu_s = time.thread_time() - self._window_thread_cpu
        batches_per_s = 0.0
        if wall_s > 0:
            batches_per_s = batches / wall_s
        fields = [
            f"{self._prefix} {self._scope} batches={batches}",
            f"wall_s={wall_s:.2f}",
            f"batches_per_s={batches_per_s:.3f}",
            f"proc_cpu_s={proc_cpu_s:.2f}",
            f"loop_cpu_s={loop_cpu_s:.2f}",
            f"t_start={self._window_start_epoch:.3f}",
            f"t_end={time.time():.3f}",
        ]
        fields.extend(
            f"{key}={total / batches:.2f}"
            for key, total in sorted(self._values.items())
        )
        for reporter in self._reporters:
            fields.extend(f"{key}={value}" for key, value in reporter().items())
        return " ".join(fields)


# PPR iteration indices at or above this share one per-iteration histogram.
FRONTIER_MAX_ITERATION_INDEX: Final[int] = 30


def sampling_frontier_stats_enabled() -> bool:
    """Whether ``GIGL_SAMPLING_FRONTIER_STATS`` is ``1`` or ``true`` and the stats window is positive."""
    raw = os.environ.get(SAMPLING_FRONTIER_STATS_ENV, "")
    if raw.strip().lower() not in ("1", "true"):
        return False
    return sampling_stats_every_n_batches() > 0


def power_of_two_bucket(count: int) -> int:
    """The power-of-two bucket of a count: 0 for 0, else ``count.bit_length()``, so bucket ``b`` holds ``[2**(b-1), 2**b - 1]``.

    Example:
        >>> power_of_two_bucket(0), power_of_two_bucket(1), power_of_two_bucket(5), power_of_two_bucket(1024)
        (0, 1, 3, 11)
    """
    return count.bit_length()


class FrontierStats:
    """Window histograms of the sizes of the sampler's neighbor requests and PPR frontiers.

    Every ``record_*`` call increments one power-of-two bucket. At each window close of ``stats`` one
    ``GLT_FRONTIER_STATS`` line with ``<name>=<bucket upper bound>:<count>,...`` fields is logged and the histograms
    are reset.

    Example:
        >>> stats = SamplingStats("GLT_SAMPLING_STATS", every_n_batches=1, scope="worker=0")
        >>> frontier = FrontierStats(stats)
        >>> frontier.record_request(5)
        >>> frontier.record_iteration(0, 100)
        >>> frontier.record_walk(3)
        >>> _ = stats.batch_done()
        >>> "request_ids=7:1" in frontier.last_report
        True
    """

    def __init__(self, stats: SamplingStats) -> None:
        self._scope = stats.scope
        self._lock = threading.Lock()
        self._histograms: dict[str, dict[int, int]] = {}
        self.last_report: Optional[str] = None
        stats.register_reporter(self.report_window)

    def _increment(self, name: str, count: int) -> None:
        bucket = power_of_two_bucket(count)
        with self._lock:
            histogram = self._histograms.setdefault(name, {})
            histogram[bucket] = histogram.get(bucket, 0) + 1

    def record_request(self, num_ids: int) -> None:
        """One neighbor request to one remote partition holding ``num_ids`` node ids."""
        self._increment("request_ids", num_ids)

    def record_round(self, num_remote_partitions: int, num_local_ids: int) -> None:
        """One neighbor round: remote partitions contacted and ids served by the own partition."""
        self._increment("round_remote_partitions", num_remote_partitions)
        self._increment("round_local_ids", num_local_ids)

    def record_iteration(self, iteration_index: int, frontier_size: int) -> None:
        """One PPR iteration with ``frontier_size`` node ids drained over all edge types."""
        self._increment("iteration_frontier", frontier_size)
        capped_index = min(iteration_index, FRONTIER_MAX_ITERATION_INDEX)
        self._increment(f"iteration_frontier.{capped_index}", frontier_size)

    def record_walk(self, num_iterations: int) -> None:
        """One finished PPR walk that ran ``num_iterations`` iterations."""
        self._increment("walk_iterations", num_iterations)

    def report_window(self) -> dict[str, str]:
        """Logs the window's histograms as their own line, resets them and adds no fields to the stats line."""
        with self._lock:
            histograms = self._histograms
            self._histograms = {}
        fields = [f"GLT_FRONTIER_STATS {self._scope}"]
        for name, histogram in sorted(histograms.items()):
            buckets: list[str] = []
            for bucket, count in sorted(histogram.items()):
                buckets.append(f"{(1 << bucket) - 1}:{count}")
            fields.append(f"{name}={','.join(buckets)}")
        self.last_report = " ".join(fields)
        logger.info(self.last_report)
        return {}
