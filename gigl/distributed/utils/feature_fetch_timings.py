"""Per-component timings of the torch RPC feature path, reported under the same keys as the tcp transport.

``FeatureFetchTimings`` collects what ``FusedDistFeature.async_get`` does for one batch's feature lookups.

The tcp transport computes the same keys in C++ (``FeatureFetchCompletion.stats``).
The keys have the same names and units on both transports, but a few of them measure different spans of work.
Compare them as the table says, not key by key.

All times are wall times in milliseconds, none is CPU time.
Sizes are in MiB (2^20 bytes).
``collate_wait_ms`` is the wall time of the await of all of the batch's lookups, on both transports.
The issue and local reads happen before that await starts, so ``feat_issue_ms`` and ``feat_local_ms`` are outside it.
``feat_issue_ms + feat_wait_ms + feat_copy_ms`` can exceed ``collate_wait_ms``, as described below.

``feat_issue_ms``
    RPC: the sum over lookups of ``_remote_selecting_get`` on the event loop thread, which is routing and sending.

    RPC includes the waits for the GIL that RPC threads stitching earlier lookups cause.

    TCP: ``submit`` entry to the last request frame handed to the IO thread, minus ``feat_local_ms``.

    TCP includes allocating the outputs, and ``submit`` runs without the GIL.

``feat_local_ms``
    RPC: the sum of ``_local_selecting_get``.

    TCP: the sum of the local gathers, which write straight into the outputs.

``feat_wait_ms``
    RPC: the end of the issue to the arrival of the last reply, before that reply is stitched.

    RPC measures only the tail after the issue, so network time that overlapped the issue is not in it, and it can be 0
    with remote rows.

    TCP: the end of ``submit`` to the IO thread having read AND copied the last remote chunk, so it INCLUDES
    ``feat_copy_ms``.

    Both are 0 with no remote rows.

``feat_copy_ms``
    RPC: the sum of ``_stitch_fused`` over lookups with remote rows, which is allocating the outputs, placing local
    rows, concatenating, decoding and scattering remote rows.

    RPC stitches run on RPC threads, so lookups overlap and the sum can exceed the elapsed time.

    TCP: the sum of the copies of remote rows from the receive buffer into the outputs, on the one IO thread.

    TCP allocation is in ``feat_issue_ms`` and TCP local placement is in ``feat_local_ms``.

``feat_reply_mb``
    RPC: the reply tensors, which hold every store of the type including labels and padding.

    TCP: the response frames, which hold the requested stores plus the small frame overhead.

``feat_remote_rows``, ``feat_local_rows``, ``feat_requests``
    Equal on both transports for the same batch.

    On TCP, ``feat_remote_rows.<node type>`` and ``feat_hot_rows.<node type>`` split the node rows per node type: the
    rows requested from other partitions, and the rows the cached copy serves. The node type of homogeneous data is
    ``homogeneous``.

    ``feat_requests`` counts one per (peer, feature type) of a batch: the sampler submits one item per node or edge
    type per batch, and the native client counts sub-requests per (peer, item) before any frame-limit split.

To compare the network wait of the transports, use ``feat_wait_ms - feat_copy_ms`` on tcp against ``feat_wait_ms`` on
RPC.

Never add ``feat_wait_ms`` and ``feat_copy_ms`` on tcp, because that counts the copy twice.

The end-to-end comparison that does not depend on where each transport overlaps its work is
``feat_issue_ms + feat_local_ms + collate_wait_ms``.
"""

import threading
from typing import Final

from gigl.distributed.utils.sampling_stats import SamplingStats

FEATURE_STATS_KEYS: Final[tuple[str, ...]] = (
    "feat_issue_ms",
    "feat_local_ms",
    "feat_wait_ms",
    "feat_copy_ms",
    "feat_remote_rows",
    "feat_local_rows",
    "feat_reply_mb",
    "feat_requests",
)
# ``feat_wait_ms`` is derived by ``report``, the others are added while the lookups run.
_ADDED_KEYS: Final[frozenset[str]] = frozenset(FEATURE_STATS_KEYS) - {"feat_wait_ms"}


class FeatureFetchTimings:
    """Per-batch accumulator of the RPC feature path's components; safe to add to from RPC callback threads.

    Example:
        >>> timings = FeatureFetchTimings()
        >>> timings.add("feat_local_rows", 3)
        >>> timings.add("feat_local_rows", 4)
        >>> timings.mark_remote_done(10.0)
        >>> timings.mark_remote_done(9.0)
        >>> timings.latest_remote_done_seconds
        10.0
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: dict[str, float] = {}
        self._latest_remote_done_seconds: float = 0.0

    @property
    def latest_remote_done_seconds(self) -> float:
        """The latest ``time.perf_counter`` value passed to ``mark_remote_done``, 0 if none."""
        with self._lock:
            return self._latest_remote_done_seconds

    def add(self, key: str, value: float) -> None:
        """Adds ``value`` to ``key``.

        Args:
            key: One of ``FEATURE_STATS_KEYS`` other than ``feat_wait_ms``, which ``report`` derives.
            value: The amount to add, in the key's unit.

        Raises:
            ValueError: If ``key`` is not a key that is added during a lookup.
        """
        if key not in _ADDED_KEYS:
            raise ValueError(
                f"Unknown feature timing key {key!r}; expected one of {sorted(_ADDED_KEYS)}"
            )
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + value

    def mark_remote_done(self, time_seconds: float) -> None:
        """Records that a remote reply arrived, keeping the latest such time.

        Args:
            time_seconds: ``time.perf_counter`` at the arrival.
        """
        with self._lock:
            self._latest_remote_done_seconds = max(
                self._latest_remote_done_seconds, time_seconds
            )

    def report(self, stats: SamplingStats, issue_end_seconds: float) -> None:
        """Adds every ``feat_*`` key to ``stats`` once, with 0 for a component that did not happen.

        Args:
            stats: The sampling statistics of the sampler.
            issue_end_seconds: ``time.perf_counter`` when the batch's last lookup was issued.
        """
        with self._lock:
            values = dict(self._values)
            latest_remote_done_seconds = self._latest_remote_done_seconds
        wait_ms = 0.0
        if latest_remote_done_seconds > 0.0:
            wait_ms = max(0.0, (latest_remote_done_seconds - issue_end_seconds) * 1e3)
        values["feat_wait_ms"] = wait_ms
        for key in FEATURE_STATS_KEYS:
            stats.add(key, values.get(key, 0.0))
