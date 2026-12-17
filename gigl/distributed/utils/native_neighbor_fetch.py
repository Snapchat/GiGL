"""Python side of the native neighbor fetch over TCP.

``served_edge_types`` and ``edge_type_keys`` describe a partition's graph to ``gigl_core.neighbor_fetch``.
``AsyncNeighborFetchClient`` turns the client's completion file descriptor into awaitable fetches on one asyncio loop:

    fetch (loop thread) -> client.submit (GIL released, never waits for the network)
    IO thread (C++) -> completion queue + eventfd write (no GIL, no Python)
    loop thread: add_reader callback -> client.take_completions -> future.set_result
"""

import asyncio
import itertools
import resource
from typing import (
    Any,
    Callable,
    Final,
    Generic,
    Optional,
    Protocol,
    TypeVar,
    Union,
)

import torch
from gigl_core import neighbor_fetch
from graphlearn_torch.data import Graph
from graphlearn_torch.typing import EdgeType

from gigl.common.logger import Logger
from gigl.distributed.utils.native_neighbor_lookup import (
    _HOMOGENEOUS_EDGE_TYPE_KEY,
    _edge_type_key,
)
from gigl.utils.csr import get_compressed_id_offset

logger = Logger()


class _CompletionSource(Protocol):
    """What the completion reader needs of a native fetch client."""

    def completion_file_descriptor(self) -> int: ...

    def take_completions(self) -> list[Any]: ...

    def shutdown(self) -> None: ...


class _Completion(Protocol):
    """What the completion reader needs of a completion."""

    @property
    def token(self) -> int: ...

    @property
    def error_message(self) -> Optional[str]: ...


ClientT = TypeVar("ClientT", bound=_CompletionSource)
CompletionT = TypeVar("CompletionT", bound=_Completion)

# A server accepts one neighbor connection and, with the feature transport on, up to
# ``GIGL_NATIVE_FEATURE_CONNECTIONS_PER_PEER`` feature connections per sampling process of every other machine, plus its
# own files and sockets. At 150 machines with 2 feature connections per peer it needs up to 14,304 descriptors.
_RECOMMENDED_OPEN_FILE_LIMIT: Final[int] = 32768
_has_raised_open_file_limit: bool = False


def raise_open_file_limit() -> None:
    """Raises this process's soft open file limit to its hard limit, and logs both once per process.

    Never lowers a limit.
    A native neighbor server needs one descriptor per inbound connection and a client one per peer, and running out
    makes accepts and connects fail.
    If the hard limit is below 32768, logs a warning with both numbers and carries on.
    If the limit cannot be raised, logs a warning and carries on.
    """
    global _has_raised_open_file_limit
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit < hard_limit:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (hard_limit, hard_limit))
        except (ValueError, OSError) as error:
            logger.warning(
                f"Could not raise the open file limit from {soft_limit} to the hard limit {hard_limit}: {error}"
            )
            return
    if _has_raised_open_file_limit:
        return
    _has_raised_open_file_limit = True
    logger.info(
        f"Open file limit for the native neighbor fetch: soft {soft_limit} -> {max(soft_limit, hard_limit)}, "
        f"hard {hard_limit}"
    )
    if (
        hard_limit != resource.RLIM_INFINITY
        and hard_limit < _RECOMMENDED_OPEN_FILE_LIMIT
    ):
        logger.warning(
            f"The hard open file limit is {hard_limit}, below the {_RECOMMENDED_OPEN_FILE_LIMIT} that a native "
            f"neighbor server may need (soft limit was {soft_limit}). Raise the hard limit of the job's containers."
        )


def _graphs_by_key(
    local_graph: Union[Graph, dict[EdgeType, Graph]],
) -> dict[str, Graph]:
    """The graphs keyed by ``_edge_type_key``, sorted by key."""
    graphs: dict[str, Graph] = {}
    if isinstance(local_graph, dict):
        for etype, graph in local_graph.items():
            graphs[_edge_type_key(etype)] = graph
    else:
        graphs[_HOMOGENEOUS_EDGE_TYPE_KEY] = local_graph
    return dict(sorted(graphs.items()))


def served_edge_types(
    local_graph: Union[Graph, dict[EdgeType, Graph]],
) -> list[neighbor_fetch.ServedEdgeType]:
    """Describes a partition's edge types for a ``NeighborFetchServer``, sorted by registry key.

    The tensors are referenced, not copied, so the caller must keep them unchanged while the server runs.

    Args:
        local_graph (Union[Graph, dict[EdgeType, Graph]]): The partition's graph, or one graph per edge type.

    Returns:
        list[neighbor_fetch.ServedEdgeType]: One entry per edge type, sorted by ``_edge_type_key``.
    """
    served: list[neighbor_fetch.ServedEdgeType] = []
    for key, graph in _graphs_by_key(local_graph).items():
        topo = graph.topo
        served.append(
            neighbor_fetch.ServedEdgeType(
                key=key,
                indptr=topo.indptr,
                indices=topo.indices,
                edge_ids=topo.edge_ids,
                compressed_id_offset=get_compressed_id_offset(topo),
            )
        )
    return served


def edge_type_keys(local_graph: Union[Graph, dict[EdgeType, Graph]]) -> list[str]:
    """The registry keys of a partition's edge types, sorted; the order the server and client number them in.

    Args:
        local_graph (Union[Graph, dict[EdgeType, Graph]]): The partition's graph, or one graph per edge type.

    Returns:
        list[str]: The sorted ``_edge_type_key`` of every edge type.
    """
    return list(_graphs_by_key(local_graph))


def resolve_peer_addresses(
    addresses_by_worker: dict[str, tuple[int, Optional[tuple[str, int]]]],
    own_partition_index: int,
    num_partitions: int,
    flag_name: str,
) -> list[neighbor_fetch.PeerAddress]:
    """The server address of every partition other than this one, checked against what every worker advertised.

    Args:
        addresses_by_worker (dict[str, tuple[int, Optional[tuple[str, int]]]]): Per worker name, the partition it serves
            and the ``(host, port)`` of its server, or ``None`` if it has none.
        own_partition_index (int): This process's partition, which is left out of the result.
        num_partitions (int): The number of partitions.
        flag_name (str): The environment variable that selects the transport; named in the error.

    Returns:
        list[neighbor_fetch.PeerAddress]: One peer per other partition, sorted by partition.

    Raises:
        RuntimeError: If a worker has no address, a partition has no address, or a partition has two.
    """
    addresses: dict[int, set[tuple[str, int]]] = {}
    problems: list[str] = []
    for worker_name, (partition_index, address) in addresses_by_worker.items():
        if address is None:
            problems.append(
                f"{worker_name} (partition {partition_index}) has no native neighbor server address"
            )
            continue
        addresses.setdefault(partition_index, set()).add(tuple(address))
    for partition_index in range(num_partitions):
        if partition_index not in addresses:
            problems.append(f"partition {partition_index} has no address")
        elif len(addresses[partition_index]) > 1:
            problems.append(
                f"partition {partition_index} has several addresses: {sorted(addresses[partition_index])}"
            )
    if problems:
        raise RuntimeError(
            "Cannot build the native fetch client: "
            + "; ".join(problems)
            + f". {flag_name} must be identical in every process of the job, and the dataset must have been built with "
            "it so that its server is running."
        )
    peers: list[neighbor_fetch.PeerAddress] = []
    for partition_index in range(num_partitions):
        if partition_index == own_partition_index:
            continue
        (host, port) = next(iter(addresses[partition_index]))
        peers.append(
            neighbor_fetch.PeerAddress(
                host=host, port=port, partition_index=partition_index
            )
        )
    return peers


class AsyncNativeFetchClient(Generic[ClientT, CompletionT]):
    """The hardened completion reader of the native fetch clients, resolved on one asyncio loop.

    Every method must run on the loop thread (``close`` may also run after the loop has stopped).
    The C++ transport threads only write the completion file descriptor; futures are resolved by the loop's reader
    callback, so no future is ever touched from another thread.
    """

    def __init__(self, client: ClientT, description: str) -> None:
        """Wraps a client; the loop is picked up on the first ``start``.

        Args:
            client (ClientT): The client to wrap.
            description (str): Names the client in errors and logs, for example ``"neighbor fetch client"``.
        """
        self.client = client
        self._description = description
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._futures_by_token: dict[int, asyncio.Future[CompletionT]] = {}
        self._tokens = itertools.count()
        self._is_closed = False
        self._reader_failure: Optional[BaseException] = None

    def start(self, submit: Callable[[int], None]) -> "asyncio.Future[CompletionT]":
        """Allocates a token, calls ``submit`` with it and returns the future of the fetch's completion.

        Must run on the loop thread. Registers the completion file descriptor with ``loop.add_reader`` on first use.

        Args:
            submit (Callable[[int], None]): Called synchronously with the token; it must submit the fetch to the client.

        Returns:
            asyncio.Future[CompletionT]: Resolves to the completion, or raises ``RuntimeError`` with the completion's
                ``error_message`` for an error completion.

        Raises:
            RuntimeError: If the client was closed, or the completion reader failed earlier (the client is unusable
                from then on).
            Exception: Whatever ``submit`` raises, unchanged; the future is removed first.
        """
        if self._is_closed:
            raise RuntimeError(f"the {self._description} is closed")
        if self._reader_failure is not None:
            raise RuntimeError(
                f"the {self._description} is unusable: its completion reader failed"
            ) from self._reader_failure
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
            self._loop.add_reader(
                self.client.completion_file_descriptor(), self._resolve_completions
            )
        token = next(self._tokens)
        future: asyncio.Future[CompletionT] = self._loop.create_future()
        self._futures_by_token[token] = future
        try:
            submit(token)
        except Exception:
            del self._futures_by_token[token]
            raise
        return future

    def _resolve_completions(self) -> None:
        """The loop's reader callback: takes every waiting completion and resolves its future.

        The decision to drain comes only from the file descriptor being readable, never from the pending count, which
        can read 0 while the last completion is not yet queued.

        A completion with an unknown token is logged and skipped, so the rest of its batch is still resolved.
        Any other exception fails every pending fetch with it and leaves the client unusable, because asyncio would
        otherwise drop the rest of the batch and leave those futures unresolved forever.
        """
        try:
            for completion in self.client.take_completions():
                future = self._futures_by_token.pop(completion.token, None)
                if future is None:
                    logger.error(
                        f"The native {self._description} returned a completion for the unknown token {completion.token}"
                    )
                    continue
                if future.done():
                    continue
                if completion.error_message is not None:
                    future.set_exception(RuntimeError(completion.error_message))
                else:
                    future.set_result(completion)
        except Exception as error:
            self._fail_all_pending(error)

    def _fail_all_pending(self, error: Exception) -> None:
        """Fails every pending fetch with ``error``, stops reading completions and marks the client unusable."""
        logger.error(
            f"The native {self._description} completion reader failed: {error!r}"
        )
        self._reader_failure = error
        pending = list(self._futures_by_token.values())
        self._futures_by_token.clear()
        for future in pending:
            if not future.done():
                future.set_exception(error)
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.remove_reader(self.client.completion_file_descriptor())

    def close(self) -> None:
        """Shuts the client down, resolves what is still pending as errors, and removes the reader.

        Call from the loop thread, or after the loop has stopped.
        """
        if self._is_closed:
            return
        self._is_closed = True
        self.client.shutdown()
        loop = self._loop
        if loop is None:
            return
        if not loop.is_closed():
            self._resolve_completions()
            loop.remove_reader(self.client.completion_file_descriptor())


class AsyncNeighborFetchClient(
    AsyncNativeFetchClient[
        neighbor_fetch.NeighborFetchClient, neighbor_fetch.FetchCompletion
    ]
):
    """Awaitable fetches over a ``NeighborFetchClient``, resolved on one asyncio loop."""

    def __init__(self, client: neighbor_fetch.NeighborFetchClient) -> None:
        """Wraps a client; the loop is picked up on the first ``fetch``.

        Args:
            client (neighbor_fetch.NeighborFetchClient): The client to wrap.
        """
        super().__init__(client, "neighbor fetch client")

    async def fetch(
        self,
        ids_by_edge_type_index: list[tuple[int, torch.Tensor]],
        requested_neighbors_per_id: int,
    ) -> neighbor_fetch.FetchCompletion:
        """Fetches the neighbors of ids, per edge type, and waits for the result.

        Must run on the loop thread. Registers the completion file descriptor with ``loop.add_reader`` on first use.

        Args:
            ids_by_edge_type_index (list[tuple[int, torch.Tensor]]): ``(edge type index, int64 CPU ids)`` pairs.
            requested_neighbors_per_id (int): The fan-out; a negative value means all neighbors.

        Returns:
            neighbor_fetch.FetchCompletion: The completed fetch, with its rows and stats.

        Raises:
            RuntimeError: If the fetch failed (the message is the completion's ``error_message``), the client was
                closed, or the completion reader failed earlier (the client is unusable from then on).
            ValueError: As raised, unchanged, by ``NeighborFetchClient.submit`` for invalid input.
        """
        return await self.start(
            lambda token: self.client.submit(
                token=token,
                ids_by_edge_type_index=ids_by_edge_type_index,
                requested_neighbors_per_id=requested_neighbors_per_id,
            )
        )
