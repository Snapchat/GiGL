"""Starts and stops the native neighbor fetch server of a colocated job.

One server runs per machine, in the process that built the dataset:

    build_dataset (parent) -> start_native_neighbor_server -> dataset.native_neighbor_server_address
    dataset IPC handle -> spawned sampling processes read the address and connect with their own clients

The server lives in the starting process only. Forked children never stop it.
"""

import atexit
import ipaddress
import os
import socket
import threading
import weakref
from typing import TYPE_CHECKING, Final, Optional

from gigl.common.logger import Logger
from gigl.distributed.constants import (
    native_fetch_max_frame_bytes,
    native_server_feature_budget_bytes,
    native_server_feature_threads,
    native_server_io_threads,
    native_server_lookup_threads,
    native_server_write_stall_timeout_seconds,
)
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.utils.sampling_stats import sampling_stats_every_n_batches

if TYPE_CHECKING:
    from gigl_core import neighbor_fetch

logger = Logger()

_COUNTER_LOG_INTERVAL_SECONDS: Final[float] = 60.0


def _log_counters_until_stopped(
    server: "neighbor_fetch.FetchServer", stop_event: threading.Event
) -> None:
    """Logs the server's counters every minute until ``stop_event`` is set."""
    while not stop_event.wait(_COUNTER_LOG_INTERVAL_SECONDS):
        logger.info(f"NATIVE_NEIGHBOR_SERVER_STATS {server.take_counters()}")


def _stop_in_starting_process(
    dataset_reference: "weakref.ReferenceType[DistDataset]", starting_process_id: int
) -> None:
    """The atexit hook: stops the dataset's server, but only in the process that started it.

    Holds the dataset weakly, so the hook does not keep a dataset alive after a stop.
    """
    if os.getpid() != starting_process_id:
        return
    dataset = dataset_reference()
    if dataset is not None:
        stop_native_neighbor_server(dataset)


def start_native_neighbor_server(
    dataset: DistDataset,
    *,
    serve_features: bool,
    advertised_host: Optional[str] = None,
    seed: Optional[int] = None,
) -> tuple[str, int]:
    """Starts this machine's native fetch server over the dataset's graph partition and feature stores.

    The server answers neighbor requests and, when ``serve_features`` is set, over separate connections, feature
    requests. The feature stores are referenced, not copied.

    Without ``serve_features`` no feature store is read or validated, and the server answers no feature requests.

    Stores the advertised address in ``dataset.native_neighbor_server_address``, which the dataset's IPC handle carries.

    Keeps the server on the dataset object, not in its IPC handle.

    Registers one atexit stop that does nothing in any process other than the starter.

    When sampling stats are on, also logs the server's counters every 60 seconds.

    Imports the native extension only when called, so jobs that never start a server never load it.

    Without ``advertised_host``, the host is the address this machine's hostname resolves to, like the rank addresses in
    ``gigl/distributed/utils/networking.py``.
    If that address is loopback or unspecified (for example ``127.0.1.1`` from ``/etc/hosts``), logs a warning and
    starts anyway: servers on other machines cannot reach such an address, so it is only correct for a single-machine run.

    Args:
        dataset (DistDataset): A built dataset.
        serve_features (bool): Whether to serve the dataset's feature stores; set it only when the feature transport
            is tcp.
        advertised_host (Optional[str]): The host other machines use to reach the server. Defaults to the IP address
            this machine's hostname resolves to.
        seed (Optional[int]): Seeds the sub-sampling of rows longer than the fan-out, or ``None``.

    Returns:
        tuple[str, int]: The advertised host and the port the server listens on.

    Raises:
        ValueError: If the dataset has no graph, a feature setting is invalid, or the dataset is not range
            partitioned: a node partition book is not a ``RangePartitionBook``, or, with ``serve_features``, a feature
            partition book is missing or not a ``RangePartitionBook``, or a feature store's ``id2index`` is not an
            ``OffsetId2Index``.
        RuntimeError: If the dataset already has a server.
    """
    # The native extension must be loaded after torch; this module may be imported first.
    import torch  # noqa: F401
    from gigl_core import neighbor_fetch

    from gigl.distributed.utils.native_feature_fetch import (
        _check_node_partition_books,
        local_feature_types,
        served_feature_types,
    )
    from gigl.distributed.utils.native_neighbor_fetch import (
        raise_open_file_limit,
        served_edge_types,
    )

    if dataset.graph is None:
        raise ValueError(
            "Cannot start a native neighbor server on a dataset without a graph."
        )
    if dataset._native_neighbor_server is not None:
        raise RuntimeError("This dataset already has a native neighbor server.")
    # The clients need range partitioning. Checked here so that a job without it fails at start on every machine.
    _check_node_partition_books(dataset.node_pb)
    if serve_features:
        local_feature_types(dataset)
    # A server accepts one connection per sampling process of every other machine.
    raise_open_file_limit()
    server = neighbor_fetch.FetchServer(
        partition_index=dataset.partition_idx,
        num_partitions=dataset.num_partitions,
        edge_direction=dataset.edge_dir,
        edge_types=served_edge_types(dataset.graph),
        io_threads=native_server_io_threads(),
        lookup_threads=native_server_lookup_threads(),
        seed=seed,
        max_frame_bytes=native_fetch_max_frame_bytes(),
        feature_types=served_feature_types(dataset) if serve_features else [],
        feature_threads=native_server_feature_threads(),
        max_in_flight_feature_response_bytes=native_server_feature_budget_bytes(),
        write_stall_timeout_seconds=native_server_write_stall_timeout_seconds(),
    )
    host = advertised_host
    if host is None:
        hostname = socket.gethostname()
        host = socket.gethostbyname(hostname)
        resolved_address = ipaddress.ip_address(host)
        if resolved_address.is_loopback or resolved_address.is_unspecified:
            logger.warning(
                f"The hostname {hostname!r} resolves to {host}, so the native neighbor server advertises that address. "
                + "Servers on other machines cannot reach it; this is only correct for a single-machine run."
            )
    address = (host, server.port())
    dataset._native_neighbor_server = server
    dataset.native_neighbor_server_address = address
    atexit.register(_stop_in_starting_process, weakref.ref(dataset), os.getpid())
    if sampling_stats_every_n_batches() > 0:
        stop_event = threading.Event()
        dataset._native_neighbor_server_stop_event = stop_event
        threading.Thread(
            target=_log_counters_until_stopped,
            args=(server, stop_event),
            name="native-neighbor-server-stats",
            daemon=True,
        ).start()
    logger.info(
        f"Started the native server (neighbors and features) at {host}:{address[1]}"
    )
    return address


def stop_native_neighbor_server(dataset: DistDataset) -> None:
    """Stops the dataset's native neighbor fetch server and clears its address.

    Does nothing without a server.

    In a forked child of the process that started the server, the server keeps running; only the child's dataset
    forgets it.

    Args:
        dataset (DistDataset): The dataset the server was started for.
    """
    server = dataset._native_neighbor_server
    if server is None:
        return
    stop_event = dataset._native_neighbor_server_stop_event
    if stop_event is not None:
        stop_event.set()
    server.stop()
    dataset._native_neighbor_server = None
    dataset._native_neighbor_server_stop_event = None
    dataset.native_neighbor_server_address = None
