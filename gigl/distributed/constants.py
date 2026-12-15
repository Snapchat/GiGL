import os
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


# Node feature rows that every machine keeps a copy of, so that the sampler reads them from local shared memory instead
# of asking the machine that owns them. Format: comma-separated "<node type>=<K or all>", for example
# "item=1000000,category=all". K keeps the K nodes of the type with the highest global in-degree (ties go to the lower
# node id); "all" keeps every node of the type. For a homogeneous dataset the only valid name is the default homogeneous
# node type. Allowed values: node types of the dataset that have node features, each at most once, with a positive
# integer or "all"; a malformed value, a name that is not such a node type, or the lack of a process group raises
# ValueError in build_dataset before the build starts. Default: unset or empty (off). Colocated mode only:
# build_storage_dataset (Graph Store) raises when it is set. Used only by samplers built with collect_features=True.
# Costs, per machine, (8 + served row bytes) per kept node in /dev/shm and, in private memory while the nodes are
# chosen, 4 bytes per node of each type with a count, up to 20 bytes per kept node (selected ids, owners, and the
# in-degrees read for the edge share), and about 320 MB of fixed chunk temporaries when any type has a count. Read once,
# by the process that calls build_dataset. Must be identical on every node of a job; build_dataset checks this and
# raises on every node if not. The check works when every node has the setting set: a node with it unset skips the hot
# rows steps, so a job with the setting on only some nodes waits until the process group timeout.
HOT_FEATURE_ROWS_ENV: Final[str] = "GIGL_HOT_FEATURE_ROWS"


def resolve_hot_feature_rows() -> dict[str, Optional[int]]:
    """Node types whose feature rows every machine keeps, from ``GIGL_HOT_FEATURE_ROWS``.

    See the comment above ``HOT_FEATURE_ROWS_ENV`` for what the setting does.

    Example:
        >>> import os
        >>> os.environ["GIGL_HOT_FEATURE_ROWS"] = "item=1000000, category=all"
        >>> resolve_hot_feature_rows()
        {'item': 1000000, 'category': None}
        >>> del os.environ["GIGL_HOT_FEATURE_ROWS"]

    Returns:
        Per node type name, in the order given, the number of nodes to keep, or ``None`` for all of them; empty when
        the variable is unset or empty.

    Raises:
        ValueError: If an entry is not ``<name>=<positive integer or all>``, or a name appears twice.
    """
    raw = os.environ.get(HOT_FEATURE_ROWS_ENV, "")
    hot_rows: dict[str, Optional[int]] = {}
    for entry in raw.split(","):
        stripped = entry.strip()
        if not stripped:
            continue
        name, separator, count_text = stripped.partition("=")
        name = name.strip()
        count_text = count_text.strip().lower()
        if not separator or not name or not count_text:
            raise ValueError(
                f"{HOT_FEATURE_ROWS_ENV} entry {stripped!r} is not '<node type>=<count or all>'"
            )
        if name in hot_rows:
            raise ValueError(f"{HOT_FEATURE_ROWS_ENV} names {name!r} twice")
        if count_text == "all":
            hot_rows[name] = None
            continue
        if not count_text.isascii() or not count_text.isdigit():
            raise ValueError(
                f"{HOT_FEATURE_ROWS_ENV} entry {stripped!r}: {count_text!r} is not a positive integer or 'all'"
            )
        count = int(count_text)
        if count < 1:
            raise ValueError(
                f"{HOT_FEATURE_ROWS_ENV} entry {stripped!r}: the count must be at least 1"
            )
        hot_rows[name] = count
    return hot_rows
