import os
from enum import Enum
from typing import Final, Optional

from gigl.common.logger import Logger

logger = Logger()

# TODO (mkolodner-sc): Set these ports dynamically while ensuring no overlap
# Ports for various purposes, we need to make sure they do not overlap.
# Note that [master_port_for_inference, master_port_for_inference + num_inference_processes).
# ports are used. Same for master port for sampling.
DEFAULT_MASTER_INFERENCE_PORT = 10_000
DEFAULT_MASTER_SAMPLING_PORT = 20_000
DEFAULT_MASTER_DATA_BUILDING_PORT = 30_000

# --------------------------------------------------------------------------------------------
# Loader bring-up skew tolerance.
#
# Constructing a distributed loader is a cluster-wide rendezvous: every sampling worker on every
# rank must complete GLT's ``init_rpc``, which gathers all ``num_workers x world_size`` of them,
# and only then does each rank's parent pass its local init barrier. NOTHING synchronises ranks
# between the end of dataset building and the FIRST loader construction (the barriers in the
# applied trainers come *after* each loader), so any skew accumulated during partitioning or CSR
# assembly is spent here.
#
# Two mechanisms bound that wait; both derive from the single env var below so they cannot be
# mis-set relative to each other:
#   * the RPC gather tolerance -- exceeded, a worker dies
#   * ``DistSamplingProducer``'s init barrier, bounded at a multiple of the gather tolerance --
#     previously unbounded, so a dead worker left its parent wedged forever while healthy peers
#     blocked in collectives until the training process group's own timeout fired.
# --------------------------------------------------------------------------------------------
SAMPLING_RPC_INIT_TIMEOUT_ENV: Final[str] = "GIGL_SAMPLING_RPC_INIT_TIMEOUT_SECONDS"
# GLT's own default
DEFAULT_SAMPLING_RPC_INIT_TIMEOUT_SECONDS: Final[int] = 600

# Comma-separated TensorPipe channels for the RPC agent of sampling workers, the dataset-building
# process and colocated loader workers, highest priority first. Unset means "basic", which differs
# from GLT's default of "mpt_uv,basic"; set "mpt_uv,basic" to use GLT's channels. Use the same value
# on every node of a job.
#
# A channel moves tensor payloads; control messages always use the "uv" (libuv TCP) transport.
# TensorPipe uses the first channel both peers list and can use, so "basic" is required: every
# process can use it, which guarantees a shared channel. The values are TensorPipe's channel
# names and are passed to it unchanged.
#
# References:
#   PyTorch registers these channel names. basic is at line 243, cma at line 258, and mpt_uv at
#   lines 285-288. The comment above mpt_uv explains it: 16 UV (libuv TCP) connections, each with
#   its own thread, and each tensor split into equal chunks across them.
#     https://github.com/pytorch/pytorch/blob/v2.8.0/torch/csrc/distributed/rpc/tensorpipe_agent.cpp#L243-L288
#   TensorPipe overview of transports and channels:
#     https://github.com/pytorch/tensorpipe#transports-and-channels
#   TensorPipe channel sources (basic/, cma/, mpt/):
#     https://github.com/pytorch/tensorpipe/tree/main/tensorpipe/channel
#
# Allowed values:
#   basic:  Sends each payload over the pair's one TCP connection, served by one libuv I/O
#           thread. Lowest cost per message, which suits the small payloads of sampling RPCs. The
#           default.
#   mpt_uv: "Multiplexed transport over libuv". Splits each payload across 16 extra TCP
#           connections, each with its own I/O thread. About 2-5x faster than basic for
#           multi-megabyte payloads, about 25% slower per message for small ones.
#   cma:    Linux "cross-memory attach". The receiver copies the payload out of the sender's
#           memory with process_vm_readv, in one thread. Faster than basic only for
#           multi-megabyte payloads. Limits:
#             - Same host and PID namespace only; for other peers TensorPipe uses the next channel.
#             - Needs ptrace access between the processes. TensorPipe skips cma when Yama's
#               ptrace_scope is 3, when it is 2 and the process lacks CAP_SYS_PTRACE, or when a
#               seccomp profile blocks process_vm_readv.
#
# Not allowed:
#   xth: Copies between threads of one process; RPC peers are separate processes.
#   cuda_basic, cuda_ipc, cuda_gdr, cuda_xth: For CUDA tensors; sampling payloads are CPU tensors.
SAMPLING_RPC_CHANNELS_ENV: Final[str] = "GIGL_SAMPLING_RPC_CHANNELS"

# GLT's ``rpc_timeout`` is not init-only: it becomes the RPC agent's default request timeout for
# EVERY sampling and feature-collection RPC. Raising it to tolerate bring-up skew would therefore
# also mean a genuinely stuck steady-state request takes that long to surface -- trading a fast,
# diagnosable stall for a slow one. So the worker resets the agent's timeout back to this value
# (GLT's default) immediately after it passes the init barrier, which is exactly the boundary
# between the two regimes. Deliberately not configurable: steady-state sampling keeps today's
# behaviour no matter how far bring-up tolerance is raised.
SAMPLING_STEADY_STATE_RPC_TIMEOUT_SECONDS: Final[int] = 600

# The init barrier must outlive the RPC gather: a worker that loses the gather is already dead,
# and the barrier should report that death rather than time out first and blame the wrong thing.
# 3x leaves margin for post-gather worker setup, and 3 x 600 reproduces the previous 1800 s bound.
SAMPLING_WORKER_INIT_TIMEOUT_MULTIPLIER: Final[int] = 3


def _positive_int_from_env(name: str, default: int) -> int:
    """Read a positive integer from the environment, warning and defaulting on anything else."""
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        logger.warning(f"{name}={raw!r} is not an integer; using {default}")
        return default
    if parsed <= 0:
        logger.warning(f"{name}={parsed} is not positive; using {default}")
        return default
    return parsed


def _on_off_from_env(env_name: str) -> bool:
    """Read an on/off switch from the environment.

    Unset, empty or ``on`` (case-insensitive) is ``True``; ``off`` is ``False``.

    Raises:
        ValueError: If the value is anything else.
    """
    raw_value = os.environ.get(env_name, "").lower()
    if raw_value in ("", "on"):
        return True
    if raw_value == "off":
        return False
    raise ValueError(f"{env_name}={raw_value!r} is not one of ['on', 'off']")


def sampling_rpc_init_timeout_seconds() -> int:
    """Tolerance for GLT's cross-rank sampling-worker RPC gather, in seconds.

    Raise this when ranks can legitimately reach loader construction more than the default apart
    -- e.g. a run whose CSR assembly has a slow single-rank fallback path.
    """
    return _positive_int_from_env(
        SAMPLING_RPC_INIT_TIMEOUT_ENV, DEFAULT_SAMPLING_RPC_INIT_TIMEOUT_SECONDS
    )


def sampling_worker_init_timeout_seconds() -> int:
    """Bound on how long a rank waits for its own sampling workers to reach the init barrier.

    Derived from the gather tolerance rather than configured separately, so raising
    ``GIGL_SAMPLING_RPC_INIT_TIMEOUT_SECONDS`` moves both bounds coherently.
    """
    return SAMPLING_WORKER_INIT_TIMEOUT_MULTIPLIER * sampling_rpc_init_timeout_seconds()


# Whether a range-partitioned dataset build stores only each rank's CSR rows.
# Allowed values (case-insensitive): "on" or "off". Unset or empty means "on".
#   on:  Stores each rank's rows from the start of its range, and records that start as the
#        topology's ``compressed_id_offset``. GiGL's samplers translate global seed ids to those rows.
#   off: Stores a row for every id below the end of the rank's range, with an offset of 0, so callers
#        that sample with global ids, such as GLT's own samplers, find the rows they expect.
# Read once when the dataset is built; sampling processes need not see it. Must be identical on every
# node of a job, and must be set before ``build_dataset``.
RANK_LOCAL_CSR_ROWS_ENV: Final[str] = "GIGL_RANK_LOCAL_CSR_ROWS"


def resolve_rank_local_csr_rows() -> bool:
    """Whether range-partitioned builds store only each rank's rows, from ``GIGL_RANK_LOCAL_CSR_ROWS``.

    See the comment above ``RANK_LOCAL_CSR_ROWS_ENV`` for what each value does.

    Raises:
        ValueError: If the value is not ``on`` or ``off``.
    """
    return _on_off_from_env(RANK_LOCAL_CSR_ROWS_ENV)


# This switch turns on two native lookups together: the neighbor lookup described below, and the feature lookup.
# The feature lookup serves remote node feature, node label and edge feature requests with a C++ row gather, sent
# as a TorchScript RPC function (see ``gigl/distributed/utils/native_feature_lookup.py``). Fetched rows are
# identical with the switch on or off. As with the neighbor lookup, if any rank cannot serve native feature requests
# for its node or edge features (a store layout, dtype or id mapping the gather does not support), every rank raises a
# RuntimeError that names the failed ranks and their reasons; set "off" to run without the native lookups.
#
# Whether one-hop neighbor lookups, for local and remote nodes, use a native lookup: a C++ operator over the
# partition's CSR (see ``gigl/distributed/utils/native_neighbor_lookup.py``). Remote requests are sent as a
# TorchScript RPC function that calls the operator, so the serving process does not take the Python interpreter
# lock per request. Local lookups call the operator from Python, which releases the lock while it runs.
# With it on, one hop uses one kernel and one random stream for local and remote nodes.
# Allowed values (case-insensitive): "on" or "off". Unset or empty means "on".
#   on:  Samplers use the native lookup for local nodes and send native neighbor requests for remote
#        ones. If any rank cannot serve them (a non-CPU sampler device or graph, or a CSR layout the
#        lookup does not support), every rank raises a RuntimeError that names
#        the failed ranks and their reasons. There is no automatic fallback; set "off" to run
#        without the native lookup.
#   off: GLT's sampler serves local nodes and GLT's Python RPC callee serves remote requests.
# Sampled neighbors are identical on both paths whenever no neighbor list is longer than the
# requested fan-out; longer lists are sampled with replacement on both paths (by edge weight when
# sampling by weight, else uniformly), from different random generators.
# Read when each sampler is constructed. Must be identical on every process of a job that
# exchanges sampling RPCs (all ranks and all sampling workers).
NATIVE_NEIGHBOR_LOOKUP_ENV: Final[str] = "GIGL_NATIVE_NEIGHBOR_LOOKUP"


def resolve_native_neighbor_lookup() -> bool:
    """Whether samplers use the native neighbor and feature lookups, from ``GIGL_NATIVE_NEIGHBOR_LOOKUP``.

    See the comment above ``NATIVE_NEIGHBOR_LOOKUP_ENV`` for what each value does.

    Raises:
        ValueError: If the value is not ``on`` or ``off``.
    """
    return _on_off_from_env(NATIVE_NEIGHBOR_LOOKUP_ENV)


# Whether each PPR fetch round sends one neighbor RPC per remote partition, carrying the frontier of every edge type,
# instead of one RPC per edge type and remote partition. Fewer, larger RPCs are faster on graphs with many edge types.
# Allowed values (case-insensitive): "on" or "off". Unset or empty means "on".
#   on:  one RPC per remote partition per fetch round.
#   off: one RPC per edge type and remote partition.
# The sampling distribution is the same either way. Neighbors, counts and edge ids are identical when
# ``num_neighbors_per_hop`` is at least every frontier node's degree; below that, both paths draw a random subset,
# and the draws differ because the server answers a merged request's edge types one after another.
# Read when each PPR sampler is constructed. May differ between processes: every process serves merged requests.
PPR_MERGE_EDGE_TYPE_RPCS_ENV: Final[str] = "GIGL_PPR_MERGE_EDGE_TYPE_RPCS"


def resolve_ppr_merge_edge_type_rpcs() -> bool:
    """Whether PPR fetch rounds send one RPC per remote partition, from ``GIGL_PPR_MERGE_EDGE_TYPE_RPCS``.

    See the comment above ``PPR_MERGE_EDGE_TYPE_RPCS_ENV`` for what each value does.

    Raises:
        ValueError: If the value is not ``on`` or ``off``.
    """
    return _on_off_from_env(PPR_MERGE_EDGE_TYPE_RPCS_ENV)


# Window length, in batches, of the opt-in sampling statistics (see ``gigl/distributed/utils/sampling_stats.py``).
# With a positive value N, every sampling worker logs one ``GLT_SAMPLING_STATS`` line per N batches it produces and every
# loader logs one ``GLT_LOADER_STATS`` line per N batches it consumes. Each line holds per-batch means of the phase
# times and counts over the window, plus the window's wall and CPU time.
# Allowed values: a non-negative integer. Unset, empty, "0", negative and non-integer values (the last two with a
# warning) mean off, and then no statistics object is created and each hook costs one ``is None`` check.
# The variable must be set on the process that builds the loader: sampling workers inherit it. Read per process, so it
# needs no agreement between nodes.
SAMPLING_STATS_EVERY_N_BATCHES_ENV: Final[str] = "GIGL_SAMPLING_STATS_EVERY_N_BATCHES"

# Comma-separated ``key=value`` pairs (for example ``phase=baseline_a,seed=3``) appended to the scope of every stats line,
# so that lines of different runs in one log can be told apart. Keys and values may only contain ``[A-Za-z0-9_.-]``; any
# other value is ignored with a warning. Unset or empty means no tags. Read per process, so it needs no agreement between
# nodes.
SAMPLING_STATS_TAGS_ENV: Final[str] = "GIGL_SAMPLING_STATS_TAGS"

# Opt-in client-side RPC statistics of the sampling workers, added to the ``GLT_SAMPLING_STATS`` line: per neighbor round
# local-lookup, stitch and payload sizes, the executor hand-off times of the PPR C++ calls (queue, run, resume), and an
# event-loop lag probe. Truthy values are "1" and "true" (case-insensitive); anything else, or unset, means off. It only
# has an effect when ``GIGL_SAMPLING_STATS_EVERY_N_BATCHES`` is positive. It only times client-side work, so it is per
# process and needs no agreement between nodes.
SAMPLING_RPC_STATS_ENV: Final[str] = "GIGL_SAMPLING_RPC_STATS"

# Opt-in frontier-size histograms of the sampling workers (see ``FrontierStats`` in
# ``gigl/distributed/utils/sampling_stats.py``): node ids per neighbor request to a remote partition, total frontier size per
# PPR iteration (overall and by iteration index), remote partitions and local ids per neighbor round, and PPR iterations
# per walk. They are logged as one ``GLT_FRONTIER_STATS`` line per window. Truthy values are "1" and "true"
# (case-insensitive); anything else, or unset, means off. It only has an effect when
# ``GIGL_SAMPLING_STATS_EVERY_N_BATCHES`` is positive. It only records client-side sizes, so it is per process and needs no
# agreement between nodes.
SAMPLING_FRONTIER_STATS_ENV: Final[str] = "GIGL_SAMPLING_FRONTIER_STATS"


class NeighborTransport(str, Enum):
    """How a PPR sampler fetches neighbor rows of nodes owned by other partitions."""

    RPC = "rpc"
    TCP = "tcp"


# How the PPR sampler fetches neighbor rows from other partitions in colocated mode.
# Allowed values (case-insensitive): "rpc" or "tcp". Unset or empty means "rpc".
#   rpc: GLT's torch RPC.
#   tcp: a native C++ client talks to one native C++ neighbor server per machine over framed TCP. ``build_dataset``
#        starts that server in the parent process for any colocated job, and its address travels in the ``DistDataset``.
#        Graph Store mode never starts the server.
#        It needs range partitioning, which is what GiGL's partitioner builds.
# The sampler output is identical for both values when ``num_neighbors_per_hop`` is at least every frontier node's
# degree. Above it, both draw a uniform sample of the same size and the draws differ: under "tcp" remote rows come from
# the one server per machine, not from the remote sampling process. The same holds between two runs under "rpc".
# Read when the dataset is built (``build_dataset``, which starts the server) and when each loader builds its producer,
# in the process that creates the loader; the sampling workers receive the value from the loader. It must be set before
# ``build_dataset`` and identical on every process of a job: a "tcp" sampler needs a server on every machine.
PPR_NEIGHBOR_TRANSPORT_ENV: Final[str] = "GIGL_PPR_NEIGHBOR_TRANSPORT"


def resolve_ppr_neighbor_transport() -> NeighborTransport:
    """The neighbor transport selected by ``GIGL_PPR_NEIGHBOR_TRANSPORT``.

    See the comment above ``PPR_NEIGHBOR_TRANSPORT_ENV`` for what each value does.

    Returns:
        NeighborTransport: ``RPC`` when the variable is unset or empty.

    Raises:
        ValueError: If the value is not ``rpc`` or ``tcp``.
    """
    raw_value = os.environ.get(PPR_NEIGHBOR_TRANSPORT_ENV, "").strip().lower()
    if raw_value == "":
        return NeighborTransport.RPC
    try:
        return NeighborTransport(raw_value)
    except ValueError:
        raise ValueError(
            f"{PPR_NEIGHBOR_TRANSPORT_ENV}={raw_value!r} is not one of "
            f"{[transport.value for transport in NeighborTransport]}"
        ) from None


# Deadline, in seconds, of one native fetch to a peer: one neighbor fetch request, or one whole feature fetch (every
# feature type of a batch, all peers). A peer that has not answered by then fails the fetch. Allowed values: a positive
# integer; anything else is ignored with a warning. Default: 600, the steady-state RPC timeout
# (``SAMPLING_STEADY_STATE_RPC_TIMEOUT_SECONDS``). Only has an effect when ``GIGL_PPR_NEIGHBOR_TRANSPORT`` or
# ``GIGL_FEATURE_TRANSPORT`` is "tcp". Read per sampling process, so it needs no agreement between nodes.
NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS_ENV: Final[str] = (
    "GIGL_NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS"
)


def native_fetch_request_timeout_seconds() -> int:
    """Deadline of one native neighbor fetch request, from ``GIGL_NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS``.

    Returns:
        int: The deadline in seconds; the default when the variable is unset, empty, not an integer or not positive.
    """
    return _positive_int_from_env(
        NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS_ENV,
        SAMPLING_STEADY_STATE_RPC_TIMEOUT_SECONDS,
    )


# How long, in microseconds, the native neighbor fetch client holds small requests to one peer so that it can merge
# them into one frame.
# Allowed values: a non-negative integer. Anything else is ignored with a warning and means unset.
#   unset or empty: adaptive. The client merges what is queued while the connection is busy and sends at once when it is
#                   idle. This is the production setting.
#   0:              send every request at once, with no merging window.
#   > 0:            a fixed window that flushes only when the window ends or the byte limit is reached. Meant for
#                   benchmarking, not production.
# Only has an effect when ``GIGL_PPR_NEIGHBOR_TRANSPORT`` is "tcp". Read per sampling process, so it needs no agreement
# between nodes.
NATIVE_FETCH_MERGE_WINDOW_US_ENV: Final[str] = "GIGL_NATIVE_FETCH_MERGE_WINDOW_US"


def native_fetch_merge_window_microseconds() -> Optional[int]:
    """The merge window from ``GIGL_NATIVE_FETCH_MERGE_WINDOW_US``, or ``None`` for the adaptive default.

    Returns:
        Optional[int]: The window in microseconds, or ``None`` when the variable is unset, empty, not an integer or
            negative.
    """
    raw = os.environ.get(NATIVE_FETCH_MERGE_WINDOW_US_ENV)
    if not raw:
        return None
    try:
        parsed = int(raw)
    except ValueError:
        logger.warning(
            f"{NATIVE_FETCH_MERGE_WINDOW_US_ENV}={raw!r} is not an integer; using the adaptive window"
        )
        return None
    if parsed < 0:
        logger.warning(
            f"{NATIVE_FETCH_MERGE_WINDOW_US_ENV}={parsed} is negative; using the adaptive window"
        )
        return None
    return parsed


# Number of lookup threads of the native neighbor fetch server, which runs once per machine in the process that built
# the dataset. Allowed values: a positive integer; anything else is ignored with a warning. Default: 16. Only has an
# effect when ``GIGL_PPR_NEIGHBOR_TRANSPORT`` is "tcp". Read once per machine when the server starts, so it needs no
# agreement between nodes.
NATIVE_SERVER_LOOKUP_THREADS_ENV: Final[str] = "GIGL_NATIVE_SERVER_LOOKUP_THREADS"


def native_server_lookup_threads() -> int:
    """Lookup thread count of the native neighbor fetch server, from ``GIGL_NATIVE_SERVER_LOOKUP_THREADS``.

    Returns:
        int: The thread count; 16 when the variable is unset, empty, not an integer or not positive.
    """
    return _positive_int_from_env(NATIVE_SERVER_LOOKUP_THREADS_ENV, 16)


# Number of socket IO threads of the native neighbor fetch server, which runs once per machine in the process that
# built the dataset. They read and write the sockets of every connection, neighbor and feature alike; lookups run on the
# lookup threads (neighbors) and the feature threads (features). Allowed values: a positive integer; anything else is
# ignored with a warning. Default: 4. Only has an effect when ``GIGL_PPR_NEIGHBOR_TRANSPORT`` or
# ``GIGL_FEATURE_TRANSPORT`` is "tcp". Read once per machine when the server starts, so it needs no agreement between
# nodes.
NATIVE_SERVER_IO_THREADS_ENV: Final[str] = "GIGL_NATIVE_SERVER_IO_THREADS"


def native_server_io_threads() -> int:
    """Socket IO thread count of the native neighbor fetch server, from ``GIGL_NATIVE_SERVER_IO_THREADS``.

    Returns:
        int: The thread count; 4 when the variable is unset, empty, not an integer or not positive.
    """
    return _positive_int_from_env(NATIVE_SERVER_IO_THREADS_ENV, 4)


# The largest frame payload, in bytes, of the native neighbor fetch protocol. A server rejects a request frame over it,
# a client splits its requests so that none is over the server's limit, and a client fails every fetch of a reply
# frame over its own limit. One reply frame carries every neighbor list that the requests of one merge window asked of
# one peer, so a frame can hold many hub nodes with up to ``num_neighbors_per_hop`` neighbors each.
# Allowed values: a positive integer; anything else is ignored with a warning. Default: 2147483648 (2 GiB). The wire
# format stores lengths as 64-bit integers, so it does not limit the value; the limit bounds the memory that one
# connection can allocate for one frame, on both sides.
# Applies to neighbor frames and feature frames alike. Only has an effect when ``GIGL_PPR_NEIGHBOR_TRANSPORT`` or
# ``GIGL_FEATURE_TRANSPORT`` is "tcp". Read when the server starts and when each sampling process builds its client. It must be identical on every node of a job: a client uses its own value for replies and
# the server's value (sent in the handshake) for requests, and a feature client fails a peer whose handshake reports a
# smaller limit than its own.
NATIVE_FETCH_MAX_FRAME_BYTES_ENV: Final[str] = "GIGL_NATIVE_FETCH_MAX_FRAME_BYTES"
DEFAULT_NATIVE_FETCH_MAX_FRAME_BYTES: Final[int] = 2 << 30


def native_fetch_max_frame_bytes() -> int:
    """The frame size limit of the native neighbor fetch, from ``GIGL_NATIVE_FETCH_MAX_FRAME_BYTES``.

    Returns:
        int: The limit in bytes; 2 GiB when the variable is unset, empty, not an integer or not positive.
    """
    return _positive_int_from_env(
        NATIVE_FETCH_MAX_FRAME_BYTES_ENV, DEFAULT_NATIVE_FETCH_MAX_FRAME_BYTES
    )


class FeatureTransport(str, Enum):
    """How a sampler fetches feature rows of nodes and edges owned by other partitions."""

    RPC = "rpc"
    TCP = "tcp"


# How colocated k-hop and PPR samplers fetch feature rows from other partitions.
# Allowed values (case-insensitive): "rpc" or "tcp". Unset or empty means "rpc".
#   rpc: ``FusedDistFeature`` over torch RPC.
#   tcp: one native feature fetch per batch to the per-machine native servers, over TCP connections that are separate
#        from the neighbor connections. Requires ``GIGL_NATIVE_NEIGHBOR_LOOKUP`` on (the default) and a CPU sampling
#        device. ``build_dataset`` starts the native server when this or ``GIGL_PPR_NEIGHBOR_TRANSPORT`` is "tcp".
#        It needs range partitioning, which is what GiGL's partitioner builds.
# Read when the dataset is built (``build_dataset``, which starts the server) and when each loader builds its producer.
# It must be identical on every process of a job: a mismatch makes every rank raise when its samplers are built.
FEATURE_TRANSPORT_ENV: Final[str] = "GIGL_FEATURE_TRANSPORT"


def resolve_feature_transport() -> FeatureTransport:
    """The feature transport selected by ``GIGL_FEATURE_TRANSPORT``.

    See the comment above ``FEATURE_TRANSPORT_ENV`` for what each value does.

    Returns:
        FeatureTransport: ``RPC`` when the variable is unset or empty.

    Raises:
        ValueError: If the value is not ``rpc`` or ``tcp``.
    """
    raw_value = os.environ.get(FEATURE_TRANSPORT_ENV, "").strip().lower()
    if raw_value == "":
        return FeatureTransport.RPC
    try:
        return FeatureTransport(raw_value)
    except ValueError:
        raise ValueError(
            f"{FEATURE_TRANSPORT_ENV}={raw_value!r} is not one of "
            f"{[transport.value for transport in FeatureTransport]}"
        ) from None


def _int_in_range_from_env(
    name: str, default: int, minimum: int, maximum: Optional[int] = None
) -> int:
    """Read an integer in ``[minimum, maximum]`` from the environment.

    Raises:
        ValueError: If the value is not an integer or is out of range.
    """
    raw = os.environ.get(name, "").strip()
    if raw == "":
        return default
    try:
        parsed = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None
    if parsed < minimum or (maximum is not None and parsed > maximum):
        upper_bound = "" if maximum is None else f" and at most {maximum}"
        raise ValueError(f"{name}={parsed} must be at least {minimum}{upper_bound}")
    return parsed


# Number of feature connections that each sampling process opens to each peer machine. Allowed values: an integer from
# 1 to 8; anything else raises ``ValueError``. Default: 1. Only has an effect when ``GIGL_FEATURE_TRANSPORT`` is "tcp".
# Read per sampling process when it builds its feature client, so it need not be identical on every node.
NATIVE_FEATURE_CONNECTIONS_PER_PEER_ENV: Final[str] = (
    "GIGL_NATIVE_FEATURE_CONNECTIONS_PER_PEER"
)


def native_feature_connections_per_peer() -> int:
    """Feature connections per peer per sampling process, from ``GIGL_NATIVE_FEATURE_CONNECTIONS_PER_PEER``.

    Returns:
        int: The connection count; 1 when the variable is unset or empty.

    Raises:
        ValueError: If the value is not an integer from 1 to 8.
    """
    return _int_in_range_from_env(
        NATIVE_FEATURE_CONNECTIONS_PER_PEER_ENV, default=1, minimum=1, maximum=8
    )


# Number of feature gather threads of the native server, which runs once per machine in the process that built the
# dataset. Allowed values: an integer of at least 1; anything else raises ``ValueError``. Default: 8. Only has an effect
# when the server serves features, that is when ``GIGL_FEATURE_TRANSPORT`` is "tcp" on the clients. Read once per
# machine when the server starts, so it need not be identical on every node.
NATIVE_SERVER_FEATURE_THREADS_ENV: Final[str] = "GIGL_NATIVE_SERVER_FEATURE_THREADS"


def native_server_feature_threads() -> int:
    """Feature gather thread count of the native server, from ``GIGL_NATIVE_SERVER_FEATURE_THREADS``.

    Returns:
        int: The thread count; 8 when the variable is unset or empty.

    Raises:
        ValueError: If the value is not an integer of at least 1.
    """
    return _int_in_range_from_env(
        NATIVE_SERVER_FEATURE_THREADS_ENV, default=8, minimum=1
    )


# The largest total of feature response bytes that the native server holds at once, gathered or waiting to be written,
# across all connections. A response larger than the budget is still served when nothing else is in flight. Allowed
# values: an integer of at least 1; anything else raises ``ValueError``. Default: 2147483648 (2 GiB). Read once per
# machine when the server starts, so it need not be identical on every node.
NATIVE_SERVER_FEATURE_BUDGET_BYTES_ENV: Final[str] = (
    "GIGL_NATIVE_SERVER_FEATURE_BUDGET_BYTES"
)


def native_server_feature_budget_bytes() -> int:
    """Feature response byte budget of the native server, from ``GIGL_NATIVE_SERVER_FEATURE_BUDGET_BYTES``.

    Returns:
        int: The budget in bytes; 2 GiB when the variable is unset or empty.

    Raises:
        ValueError: If the value is not an integer of at least 1.
    """
    return _int_in_range_from_env(
        NATIVE_SERVER_FEATURE_BUDGET_BYTES_ENV, default=2 << 30, minimum=1
    )


# Seconds that a feature connection of the native server may hold queued responses without any write progress before
# the server closes it. It applies to feature connections only; a peer that reads slowly but keeps reading is not
# affected. Allowed values: an integer of at least 1; anything else raises ``ValueError``. Default: 60. Read once per
# machine when the server starts, so it need not be identical on every node.
NATIVE_SERVER_WRITE_STALL_TIMEOUT_SECONDS_ENV: Final[str] = (
    "GIGL_NATIVE_SERVER_WRITE_STALL_TIMEOUT_SECONDS"
)


def native_server_write_stall_timeout_seconds() -> int:
    """Write stall timeout of the native server's feature connections, from
    ``GIGL_NATIVE_SERVER_WRITE_STALL_TIMEOUT_SECONDS``.

    Returns:
        int: The timeout in seconds; 60 when the variable is unset or empty.

    Raises:
        ValueError: If the value is not an integer of at least 1.
    """
    return _int_in_range_from_env(
        NATIVE_SERVER_WRITE_STALL_TIMEOUT_SECONDS_ENV, default=60, minimum=1
    )
