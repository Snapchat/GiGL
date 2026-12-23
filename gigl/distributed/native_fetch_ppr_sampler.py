"""A PPR sampler whose neighbor fetches go to native neighbor servers over TCP.

``NativeFetchDistPPRNeighborSampler`` replaces ``_batch_fetch_neighbors`` of ``DistPPRNeighborSampler``, which routes
ids by partition, reads local rows, sends torch RPC requests and stitches the replies, with one awaitable call to a
``gigl_core.neighbor_fetch.NeighborFetchClient``. It reuses the Python PPR driver, the push kernel and the inducer.

How the client finds the servers:

    every sampler -> all_gather((tag, partition index, address of this machine's server))
    the address comes from ``DistDataset.native_neighbor_server_address``, set by ``start_native_neighbor_server``
    in the process that built the dataset, and carried to spawned sampling processes by the dataset's IPC handle
    the client connects to the address of every partition other than its own
"""

import time
from typing import Any, Final, Optional

import torch
from gigl_core import NeighborFetchTensors, neighbor_fetch
from graphlearn_torch.distributed.rpc import all_gather
from graphlearn_torch.typing import EdgeType, NodeType
from graphlearn_torch.utils import default_id_select

from gigl.common.logger import Logger
from gigl.distributed.constants import (
    PPR_NEIGHBOR_TRANSPORT_ENV,
    native_fetch_max_frame_bytes,
    native_fetch_merge_window_microseconds,
    native_fetch_request_timeout_seconds,
    resolve_ppr_merge_edge_type_rpcs,
)
from gigl.distributed.dist_ppr_sampler import DistPPRNeighborSampler
from gigl.distributed.utils.native_feature_fetch import (
    _check_node_partition_books,
    _partition_book_view,
)
from gigl.distributed.utils.native_neighbor_fetch import (
    AsyncNeighborFetchClient,
    edge_type_keys,
    raise_open_file_limit,
    resolve_peer_addresses,
)
from gigl.distributed.utils.native_neighbor_lookup import (
    _HOMOGENEOUS_EDGE_TYPE_KEY,
    _edge_type_key,
)
from gigl.utils.csr import get_compressed_id_offset

logger = Logger()

_NATIVE_NEIGHBOR_FETCH_GATHER_TAG: Final[str] = "gigl_native_neighbor_fetch"


class NativeFetchDistPPRNeighborSampler(DistPPRNeighborSampler):
    """``DistPPRNeighborSampler`` whose neighbor fetches go to native neighbor servers over TCP.

    Constructing it is a collective over the sampling RPC group, like constructing any sampler: it runs one more
    ``all_gather`` after the base class's, to learn every partition's server address.
    Every process must build the same samplers in the same order.

    ``GIGL_PPR_NEIGHBOR_TRANSPORT`` must be identical in every process of a job.
    A mismatch is detected only when another process makes a different gather call at the same point; a process that
    builds the plain sampler makes no extra gather, so the job can instead wait.

    The output is identical to ``DistPPRNeighborSampler``, for every tensor, when no frontier node has more neighbors
    than the per-hop neighbor limit (``num_neighbors_per_hop``).

    When a node has more neighbors than the limit, both samplers draw a uniform sample of the same size, but the random
    draws differ, because remote rows come from the one server per machine and not from the remote sampling process.

    The same holds between two runs of ``DistPPRNeighborSampler``: its lookups draw from a per-thread random engine
    that advances with every request the thread serves, and which thread serves which request varies from run to run.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Builds the sampler and its native fetch client.

        Args:
            *args: As ``DistPPRNeighborSampler``.
            **kwargs: As ``DistPPRNeighborSampler``.

        Raises:
            ValueError: If ``with_weight`` is set (PPR samples uniformly), or on any rank if the sampler device is not
                the CPU, the dataset uses graph caching or a custom ``id_select``, or a node partition book is not a
                ``RangePartitionBook``.
            RuntimeError: On every rank, if any rank's dataset has no native neighbor server address, a partition has
                no address or two, or a rank sent something other than this check's value.
        """
        # Before the base class: its native lookup registration would otherwise fail first, with a different error,
        # on a graph without weights.
        if kwargs.get("with_weight", False):
            raise ValueError(
                "NativeFetchDistPPRNeighborSampler does not support weighted sampling: PPR samples uniformly."
            )
        super().__init__(*args, **kwargs)
        try:
            self._build_neighbor_fetch_client()
        except Exception:
            # The base class may have built a feature client, whose IO thread would otherwise outlive the failed sampler.
            if self._feature_fetch_client is not None:
                self._feature_fetch_client.close()
            raise

    def _build_neighbor_fetch_client(self) -> None:
        """Checks the sampler's setup and builds the native neighbor fetch client, after the base class is built.

        Raises:
            ValueError: As ``__init__``, for an unsupported device, graph caching, ``id_select`` or partition book.
            RuntimeError: As ``__init__``, from the peer discovery.
        """
        # These checks come out the same on every rank, so no rank is left waiting in the collective below.
        if self.device != torch.device("cpu"):
            raise ValueError(
                f"The native neighbor fetch needs a CPU sampler, got the device {self.device}."
            )
        if self.data.graph_caching:
            raise ValueError(
                "The native neighbor fetch does not support graph caching."
            )
        if self.data.id_select is not default_id_select:
            raise ValueError("The native neighbor fetch needs the default id_select.")
        _check_node_partition_books(self.dist_graph.node_pb)
        peers = self._discover_peers()
        if resolve_ppr_merge_edge_type_rpcs():
            logger.debug(
                "GIGL_PPR_MERGE_EDGE_TYPE_RPCS is ignored under the tcp neighbor transport: one fetch already covers "
                "every edge type."
            )
        self._fetch_client = AsyncNeighborFetchClient(self._build_client(peers))
        keys = edge_type_keys(self.dist_graph.local_graph)
        index_by_key = {key: index for index, key in enumerate(keys)}
        self._fetch_index_by_edge_type_id: dict[int, int] = {}
        for edge_type_id, edge_type in enumerate(self._etype_id_to_etype):
            key = _edge_type_key(self._rpc_edge_type(edge_type))
            self._fetch_index_by_edge_type_id[edge_type_id] = index_by_key[key]

    def _discover_peers(self) -> list[neighbor_fetch.PeerAddress]:
        """The native server address of every partition other than this one, learned with one ``all_gather``.

        The ``all_gather`` runs on every rank before any rank raises, because GLT's ``all_gather`` waits with no
        timeout and a rank that raised early would leave the others hanging.

        Raises:
            RuntimeError: On every rank, if a value is not tagged, any address is ``None``, a partition is missing or a
                partition has two addresses.
        """
        gathered = all_gather(
            (
                _NATIVE_NEIGHBOR_FETCH_GATHER_TAG,
                self.data.partition_idx,
                self.data.native_neighbor_server_address,
            )
        )
        addresses_by_worker: dict[str, tuple[int, Optional[tuple[str, int]]]] = {}
        problems: list[str] = []
        for worker_name, value in gathered.items():
            if not (
                isinstance(value, tuple)
                and len(value) == 3
                and value[0] == _NATIVE_NEIGHBOR_FETCH_GATHER_TAG
            ):
                problems.append(f"{worker_name} sent {value!r}")
                continue
            _, partition_index, address = value
            addresses_by_worker[worker_name] = (partition_index, address)
        if problems:
            raise RuntimeError(
                "Cannot build the native neighbor fetch client: "
                + "; ".join(problems)
                + f". {PPR_NEIGHBOR_TRANSPORT_ENV} must be identical in every process of the job. A process that built the "
                "plain sampler makes no gather call here, so a mismatch is reported only if another process makes a "
                "different gather call; otherwise the job waits."
            )
        return resolve_peer_addresses(
            addresses_by_worker,
            self.data.partition_idx,
            self.data.num_partitions,
            PPR_NEIGHBOR_TRANSPORT_ENV,
        )

    def _build_client(
        self, peers: list[neighbor_fetch.PeerAddress]
    ) -> neighbor_fetch.NeighborFetchClient:
        """The native client over this partition's graph, in the edge type order every server uses.

        Raises the process's open file limit first, because the client opens one socket per other partition.

        Args:
            peers (list[neighbor_fetch.PeerAddress]): The server of every other partition.

        Returns:
            neighbor_fetch.NeighborFetchClient: The client, with its IO thread running.
        """
        raise_open_file_limit()
        local_graph = self.dist_graph.local_graph
        node_pb = self.dist_graph.node_pb
        node_type_index: dict[NodeType, int] = {}
        books: list[neighbor_fetch.PartitionBookView] = []
        if isinstance(node_pb, dict):
            for index, node_type in enumerate(sorted(node_pb)):
                node_type_index[node_type] = index
                books.append(_partition_book_view(node_pb[node_type]))
        else:
            books = [_partition_book_view(node_pb)]
        edge_types_by_key: dict[str, tuple[Optional[EdgeType], Any]] = {}
        if isinstance(local_graph, dict):
            for edge_type, graph in local_graph.items():
                edge_types_by_key[_edge_type_key(edge_type)] = (edge_type, graph)
        else:
            edge_types_by_key[_HOMOGENEOUS_EDGE_TYPE_KEY] = (None, local_graph)
        local_edge_types: list[neighbor_fetch.LocalEdgeType] = []
        for key in edge_type_keys(local_graph):
            edge_type, graph = edge_types_by_key[key]
            source_node_type = self._hop_src_ntype(edge_type)
            source_index = 0
            if source_node_type is not None:
                source_index = node_type_index[source_node_type]
            topo = graph.topo
            local_edge_types.append(
                neighbor_fetch.LocalEdgeType(
                    key=key,
                    indptr=topo.indptr,
                    indices=topo.indices,
                    edge_ids=topo.edge_ids,
                    compressed_id_offset=get_compressed_id_offset(topo),
                    source_node_type_index=source_index,
                )
            )
        return neighbor_fetch.NeighborFetchClient(
            partition_index=self.data.partition_idx,
            num_partitions=self.data.num_partitions,
            edge_direction=self.edge_dir,
            edge_types=local_edge_types,
            partition_book_by_node_type_index=books,
            peers=peers,
            with_edge=self.with_edge,
            request_timeout_seconds=float(native_fetch_request_timeout_seconds()),
            merge_window_microseconds=native_fetch_merge_window_microseconds(),
            seed=self.seed,
            max_frame_bytes=native_fetch_max_frame_bytes(),
        )

    async def _batch_fetch_neighbors(
        self,
        nodes_by_edge_type_id: dict[int, torch.Tensor],
    ) -> dict[int, NeighborFetchTensors]:
        """Fetches the neighbors of nodes grouped by integer edge type ID, with one native fetch.

        With sampling statistics on, it reports the keys of the RPC path that have a TCP equivalent (``nbr_rounds``,
        ``nbr_rpc_count``, ``nbr_issue_ms``, ``nbr_local_ms``, ``nbr_stitch_ms``, ``nbr_reply_mb`` and ``nbr_wait_ms``)
        and the client's ``tcp_*`` counters.

        ``nbr_wait_ms`` on the TCP path is measured from submit to the result.
        It includes the merge-window delay, the local reads and the stitch.
        It is not the same quantity as the RPC path's ``nbr_wait_ms``, which is the wait for remote replies only.
        Compare the fetch total across transports: ``ppr_neighbor_fetch_ms``, or on the RPC path issue + local + wait +
        stitch.

        ``nbr_issue_ms`` on the TCP path covers routing and the local reads (so it contains ``nbr_local_ms``) and ends
        before the requests are handed to the IO thread; on the RPC path it ends before the local reads and includes
        creating the RPC requests.

        The ``tcp_*`` counters are deltas since the previous successful fetch on this client.
        With several fetches in flight they are meaningful per stats window, not per fetch.
        The counters of a failed fetch land on the next successful one.

        The RPC path reports ``nbr_rpc_count``, ``nbr_local_ms``, ``nbr_stitch_ms`` and ``nbr_reply_mb`` only with
        ``GIGL_SAMPLING_RPC_STATS=1``; the TCP path reports them always.

        There is no ``nbr_req_mb`` (the client does not measure it) and no frontier histogram records: the ids per
        remote request and the local ids per round are not visible in Python.

        Each node's neighbor list is capped at ``self._num_neighbors_per_hop``.
        The result equals ``DistPPRNeighborSampler``'s when no node has more neighbors than that limit; above it the
        sample has the same size but different random draws (see the class docstring).
        As in ``DistPPRNeighborSampler._batch_fetch_neighbors``, ``counts[i]`` is the neighbor count of
        ``node_ids[i]``, and ``flat_neighbor_ids`` is the concatenation of the neighbor lists in the order of
        ``node_ids``; the client stitches the rows of the own and of remote partitions back into input order.

        Args:
            nodes_by_edge_type_id: Edge type ID to a 1-D int64 CPU tensor of node IDs.

        Returns:
            Edge type ID to the fetched rows, keyed like the input. ``edge_ids`` is set only when the sampler includes
            sampled edges.

        Raises:
            RuntimeError: If the fetch fails (a deadline, a failed peer or a shutdown); the batch fails loudly.
        """
        ids_by_edge_type_index: list[tuple[int, torch.Tensor]] = []
        edge_type_id_by_index: dict[int, int] = {}
        for edge_type_id, nodes in nodes_by_edge_type_id.items():
            index = self._fetch_index_by_edge_type_id[edge_type_id]
            ids_by_edge_type_index.append((index, nodes))
            edge_type_id_by_index[index] = edge_type_id
        stats = self._stats
        submit_time = time.perf_counter()
        completion = await self._fetch_client.fetch(
            ids_by_edge_type_index, self._num_neighbors_per_hop
        )
        if stats is not None:
            stats.add("nbr_wait_ms", (time.perf_counter() - submit_time) * 1e3)
            for key, value in completion.stats.items():
                stats.add(key, value)
            for key, count in self._fetch_client.client.take_counters().items():
                stats.add(key, count)
        fetched: dict[int, NeighborFetchTensors] = {}
        for index, (neighbors, counts, edge_ids) in completion.rows_by_edge_type_index:
            edge_type_id = edge_type_id_by_index[index]
            fetched[edge_type_id] = NeighborFetchTensors(
                node_ids=nodes_by_edge_type_id[edge_type_id],
                flat_neighbor_ids=neighbors,
                counts=counts,
                edge_ids=edge_ids if self._include_sampled_edges else None,
            )
        return fetched

    def shutdown_loop(self) -> None:
        """Fails the pending fetches, stops the loop, then closes the client.

        The client is shut down first, from this thread (``shutdown`` is thread-safe): its pending fetches complete as
        errors, which the loop's reader turns into exceptions.
        Only then can GLT's ``wait_all`` in ``super().shutdown_loop()`` finish, since it could not wait on a fetch that
        never completes.
        The reader is removed last, after the loop has stopped.
        """
        self._fetch_client.client.shutdown()
        super().shutdown_loop()
        self._fetch_client.close()
