from typing import Optional

import torch

def schema_fingerprint(
    edge_type_keys: list[str], edge_direction: str, num_partitions: int
) -> int:
    """The 64-bit fingerprint of the ordered edge type keys, the edge direction and the partition count.

    Servers and clients exchange it in their handshake; a mismatch fails the connection.

    Args:
        edge_type_keys (list[str]): The edge type keys, in the order that numbers the edge types.
        edge_direction (str): ``"in"`` or ``"out"``.
        num_partitions (int): The number of partitions.

    Returns:
        int: The fingerprint.
    """

class ServedEdgeType:
    """One edge type of the partition a server serves. The tensors are referenced, not copied."""

    key: str
    def __init__(
        self,
        *,
        key: str,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        edge_ids: Optional[torch.Tensor],
        compressed_id_offset: int,
    ) -> None:
        """
        Args:
            key (str): The edge type's registry key.
            indptr (torch.Tensor): Contiguous int32 or int64 CPU row pointers.
            indices (torch.Tensor): Contiguous int32 or int64 CPU column ids.
            edge_ids (Optional[torch.Tensor]): Contiguous int64 CPU edge ids, or ``None``.
            compressed_id_offset (int): The global id of row 0.
        """

FEATURE_STORE_NODE_LABELS: int
"""The store mask bit of the node labels."""
FEATURE_STORE_RAW: int
"""The store mask bit of the raw feature store."""
FEATURE_STORE_PACKED: int
"""The store mask bit of the packed ``uint8`` sidecar."""

class FeatureStoreColumns:
    """One feature store of a node or edge type: its values and how an id maps to a row. The tensors are referenced,
    not copied."""

    values: torch.Tensor
    id_to_row: Optional[torch.Tensor]
    id_offset: Optional[int]
    def __init__(
        self,
        *,
        values: torch.Tensor,
        id_to_row: Optional[torch.Tensor],
        id_offset: Optional[int],
    ) -> None:
        """
        Args:
            values (torch.Tensor): The 2-D CPU feature matrix, one row per entity held by this partition.
            id_to_row (Optional[torch.Tensor]): A table that maps a global id to a row of ``values``.
            id_offset (Optional[int]): For a range-partitioned type, the global id of row 0.

        Exactly one of ``id_to_row`` and ``id_offset`` must be set.

        Raises:
            RuntimeError: If the store is rejected when a server or client is built from it.
        """

class ServedFeatureType:
    """The stores of one node or edge type on one partition."""

    key: str
    node_labels: Optional[FeatureStoreColumns]
    raw: Optional[FeatureStoreColumns]
    packed: Optional[FeatureStoreColumns]
    def __init__(
        self,
        *,
        key: str,
        node_labels: Optional[FeatureStoreColumns],
        raw: Optional[FeatureStoreColumns],
        packed: Optional[FeatureStoreColumns],
    ) -> None:
        """
        Args:
            key (str): ``"node/<entity key>"`` or ``"edge/<entity key>"``.
            node_labels (Optional[FeatureStoreColumns]): The ``int64`` node label store, or ``None``.
            raw (Optional[FeatureStoreColumns]): The raw store of any dtype, or ``None``.
            packed (Optional[FeatureStoreColumns]): The ``uint8`` packed sidecar, or ``None``.

        At least one store must be set.
        """

def feature_schema_fingerprint(
    feature_types: list[ServedFeatureType], num_partitions: int
) -> int:
    """The 64-bit fingerprint of the feature schema (keys, store dtypes and widths) and the partition count.

    Feature servers and clients exchange it in their handshake; a mismatch fails the connection.

    Args:
        feature_types (list[ServedFeatureType]): The feature types, strictly sorted by key.
        num_partitions (int): The number of partitions.

    Returns:
        int: The fingerprint.

    Raises:
        ValueError: For unsorted or duplicate keys, or a type with no store.
        RuntimeError: If a store is rejected.
    """

class NeighborFetchServer:
    """A TCP server that answers neighbor requests from other machines. It runs its own threads, without the GIL.

    It also serves feature rows over separate feature connections when ``feature_types`` is given.
    """

    def __init__(
        self,
        *,
        partition_index: int,
        num_partitions: int,
        edge_direction: str,
        edge_types: list[ServedEdgeType],
        bind_host: str = "0.0.0.0",
        port: int = 0,
        io_threads: int = 4,
        lookup_threads: int = 16,
        seed: Optional[int] = None,
        max_frame_bytes: int = 2147483648,
        feature_types: list[ServedFeatureType] = [],
        feature_threads: int = 8,
        max_in_flight_feature_response_bytes: int = 2147483648,
        write_stall_timeout_seconds: int = 60,
    ) -> None:
        """Starts the server. Releases the GIL, only around the construction itself.

        Args:
            partition_index (int): The partition this server serves.
            num_partitions (int): The number of partitions.
            edge_direction (str): ``"in"`` or ``"out"``.
            edge_types (list[ServedEdgeType]): The edge types, strictly sorted by key; the index is the wire id.
            bind_host (str): The address to listen on.
            port (int): The port to listen on; 0 picks a free one.
            io_threads (int): The number of socket IO threads.
            lookup_threads (int): The number of lookup threads.
            seed (Optional[int]): Seeds the sub-sampling of rows longer than the fan-out, or ``None``.
            max_frame_bytes (int): The largest frame payload the server accepts, and the limit it tells every client in
                its handshake to split requests by. Must be the same on every node and at least 1.
                ``GIGL_NATIVE_FETCH_MAX_FRAME_BYTES`` must be identical on every node: a feature client fails a peer
                whose limit is below its own.
            feature_types (list[ServedFeatureType]): The feature types served, strictly sorted by key; may be empty.
                The index is the wire id.
            feature_threads (int): The number of threads that gather feature rows; at least 1.
            max_in_flight_feature_response_bytes (int): The budget of feature response bytes gathered or being written
                at once; at least 1. A response larger than the budget is still served when nothing else is in flight.
            write_stall_timeout_seconds (int): How long a feature connection may have queued responses without any
                write progress before the server closes it; at least 1. Applies to feature connections only.

        Raises:
            ValueError: For unsorted or duplicate keys (edge or feature), a partition index out of range, a thread
                count below 1, a ``max_frame_bytes`` or feature budget of 0, an invalid edge direction or an invalid
                port.
            RuntimeError: If a CSR or a feature store is rejected or binding fails.
        """
    def port(self) -> int:
        """The port the server listens on (the real one when the port argument was 0)."""
    def stop(self) -> None:
        """Closes every connection, stops accepting and joins every thread. Idempotent; releases the GIL.

        Raises:
            RuntimeError: In a process other than the one that created the server (a forked child).
        """
    def take_counters(self) -> dict[str, int]:
        """The counters since the last call: frames, sub_requests, ids, lookup_us, bytes_sent, bytes_received,
        open_connections (a current value), protocol_errors and accept_errors (failed accepts, for example out of file
        descriptors), and for the feature connections: feature_frames, feature_sub_requests, feature_rows,
        feature_gather_us, feature_bytes_sent, feature_budget_waits (gathers that had to wait for the budget),
        feature_gathers_skipped (gathers dropped because their connection had closed), feature_budget_bytes_in_use (a
        current value), write_stall_closes (connections closed by the write deadline) and request_buffer_bytes (a
        current value). Every other value is a delta; do not sum the current values."""

class PartitionBookView:
    """Maps a global node id to the index of the partition that owns it."""

    @staticmethod
    def from_tensor(node_to_partition: torch.Tensor) -> PartitionBookView:
        """A view over a dense table with one entry per node.

        Args:
            node_to_partition (torch.Tensor): A 1-D contiguous CPU tensor of uint8, int8, int16, int32 or int64.

        Raises:
            ValueError: For any other tensor.
        """
    @staticmethod
    def from_range_bounds(upper_bounds: list[int]) -> PartitionBookView:
        """A view over range bounds, like GLT's RangePartitionBook.

        Args:
            upper_bounds (list[int]): The exclusive upper node id of each partition; non-empty and non-decreasing;
                equal adjacent bounds are an empty partition.

        Raises:
            ValueError: If the bounds are empty, decrease or start below 0.
        """
    def partition_of(self, global_node_id: int) -> int:
        """The partition that owns a node.

        Raises:
            IndexError: For an id that is negative or past the book, or a table entry that is invalid.
        """

class LocalEdgeType:
    """One edge type of the client's own partition. The tensors are referenced, not copied."""

    key: str
    def __init__(
        self,
        *,
        key: str,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        edge_ids: Optional[torch.Tensor],
        compressed_id_offset: int,
        source_node_type_index: int,
    ) -> None:
        """
        Args:
            key (str): The edge type's registry key.
            indptr (torch.Tensor): Contiguous int32 or int64 CPU row pointers.
            indices (torch.Tensor): Contiguous int32 or int64 CPU column ids.
            edge_ids (Optional[torch.Tensor]): Contiguous int64 CPU edge ids, or ``None``.
            compressed_id_offset (int): The global id of row 0.
            source_node_type_index (int): The index into the client's partition books of the node type whose rows
                this edge type stores.
        """

class PeerAddress:
    """Where the server of one other partition listens."""

    host: str
    port: int
    partition_index: int
    def __init__(self, *, host: str, port: int, partition_index: int) -> None:
        """
        Args:
            host (str): The server's host.
            port (int): The server's port.
            partition_index (int): The partition the server serves.

        Raises:
            ValueError: If the port is outside [0, 65535].
        """

class FetchCompletion:
    """The result of one fetch. All fields are read-only."""

    token: int
    error_message: Optional[str]
    rows_by_edge_type_index: list[
        tuple[int, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]
    ]
    """``(edge type index, (neighbors, counts, edge ids))`` in submit order; empty on error. All tensors are int64."""
    stats: dict[str, float]

class _SubmitGate:
    """Tests only: holds ``NeighborFetchClient.submit`` inside C++ until it is opened."""

    def __init__(self) -> None: ...
    def open(self) -> None:
        """Lets every waiting and later submit continue. Idempotent."""
    def is_waiting(self) -> bool:
        """True while a submit is blocked on this gate."""

class NeighborFetchClient:
    """Fetches neighbors from the servers of other partitions; runs one IO thread, without the GIL."""

    def __init__(
        self,
        *,
        partition_index: int,
        num_partitions: int,
        edge_direction: str,
        edge_types: list[LocalEdgeType],
        partition_book_by_node_type_index: list[PartitionBookView],
        peers: list[PeerAddress],
        with_edge: bool,
        request_timeout_seconds: float,
        merge_window_microseconds: Optional[int],
        seed: Optional[int],
        max_frame_bytes: int = 2147483648,
        _test_submit_gate: Optional[_SubmitGate] = None,
    ) -> None:
        """
        Args:
            partition_index (int): This process's partition.
            num_partitions (int): The number of partitions.
            edge_direction (str): ``"in"`` or ``"out"``.
            edge_types (list[LocalEdgeType]): The edge types, strictly sorted by key, as on every server.
            partition_book_by_node_type_index (list[PartitionBookView]): One book per node type.
            peers (list[PeerAddress]): Exactly one per partition other than ``partition_index``.
            with_edge (bool): Whether fetches return edge ids.
            request_timeout_seconds (float): The deadline of one fetch; positive.
            merge_window_microseconds (Optional[int]): ``None`` for the adaptive window, 0 to send every submit at
                once, or a fixed window.
            seed (Optional[int]): Seeds the local sub-sampling, or ``None``.
            max_frame_bytes (int): The largest reply payload the client accepts; a bigger reply fails the fetches of
                its frame. Must be the same on every node and at least 1.
            _test_submit_gate (Optional[_SubmitGate]): Tests only.

        Raises:
            ValueError: For unsorted keys, a missing, duplicate or own-partition peer, an out-of-range node type
                index, a non-positive timeout, a ``max_frame_bytes`` of 0 or a negative window.
            RuntimeError: If a CSR is rejected.
        """
    def submit(
        self,
        *,
        token: int,
        ids_by_edge_type_index: list[tuple[int, torch.Tensor]],
        requested_neighbors_per_id: int,
    ) -> None:
        """Starts a fetch and returns without waiting for the network. Releases the GIL.

        Every accepted fetch ends in exactly one ``FetchCompletion`` with this token.

        Args:
            token (int): A caller-chosen id, unique among the fetches in flight.
            ids_by_edge_type_index (list[tuple[int, torch.Tensor]]): ``(edge type index, ids)`` pairs; each index at
                most once, each ``ids`` a 1-D int64 CPU tensor. The ids are copied.
            requested_neighbors_per_id (int): The fan-out; a negative value means all neighbors.

        Raises:
            ValueError: For a non-int64, non-1-D or non-CPU tensor, an edge type index out of range or repeated.
            RuntimeError: After ``shutdown``, from another process, or for a token already in flight.
        """
    def completion_file_descriptor(self) -> int:
        """An eventfd that is readable while completions are waiting."""
    def take_completions(self) -> list[FetchCompletion]:
        """Takes every finished fetch and resets the eventfd. Never blocks; releases the GIL.

        Raises:
            RuntimeError: From another process.
        """
    def shutdown(self) -> None:
        """Fails every pending fetch (as completions), closes the sockets and joins the IO thread. Idempotent;
        releases the GIL.

        Raises:
            RuntimeError: From another process.
        """
    def num_pending_fetches(self) -> int:
        """The number of fetches without a completion queued yet.

        It can read 0 while the last completion is not yet in the queue; drive draining from the eventfd instead.
        """
    def take_counters(self) -> dict[str, int]:
        """Deltas since the last call: tcp_frames_sent, tcp_sub_requests_sent, tcp_ids_sent, tcp_bytes_sent,
        tcp_bytes_received and tcp_merge_delay_us."""
    def flush_now(self) -> None:
        """Sends every peer's queued sub-requests now. Releases the GIL."""

class LocalFeatureType:
    """One feature type of the client's own partition, with its partition book."""

    def __init__(
        self, *, served: ServedFeatureType, partition_book: PartitionBookView
    ) -> None:
        """
        Args:
            served (ServedFeatureType): This partition's stores of the type, as the server of this partition holds
                them.
            partition_book (PartitionBookView): The type's feature partition book (``node_feat_pb`` or
                ``edge_feat_pb``).
        """

class FeatureFetchCompletion:
    """The result of one feature fetch. All fields are read-only."""

    token: int
    error_message: Optional[str]
    rows_by_item: list[
        tuple[
            Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]
        ]
    ]
    """``(node labels, raw, packed)`` per submitted item, in submit order; empty on error. A store that the item's
    mask did not ask for is ``None``. Each tensor is ``[len(ids), columns]`` with the store's dtype."""
    stats: dict[str, float]
    """Empty on error. Otherwise feat_issue_ms, feat_local_ms, feat_wait_ms, feat_copy_ms, feat_remote_rows,
    feat_local_rows, feat_reply_mb and feat_requests."""

class FeatureFetchClient:
    """Fetches feature rows from the servers of other partitions over its own connections and IO thread."""

    def __init__(
        self,
        *,
        partition_index: int,
        num_partitions: int,
        feature_types: list[LocalFeatureType],
        peers: list[PeerAddress],
        request_timeout_seconds: float,
        max_frame_bytes: int = 2147483648,
        connections_per_peer: int = 1,
        _test_submit_gate: Optional[_SubmitGate] = None,
    ) -> None:
        """Starts the client's IO thread. Releases the GIL, only around the construction itself.

        Args:
            partition_index (int): This process's partition.
            num_partitions (int): The number of partitions.
            feature_types (list[LocalFeatureType]): The feature types, strictly sorted by key, with the same keys and
                schemas as every server's.
            peers (list[PeerAddress]): Exactly one per partition other than ``partition_index``.
            request_timeout_seconds (float): The deadline of one fetch; positive. A fetch that misses it fails and the
                peer is kept.
            max_frame_bytes (int): The largest frame payload the client accepts and sends. A peer whose
                ``max_frame_bytes`` is below this one is failed at its handshake, so
                ``GIGL_NATIVE_FETCH_MAX_FRAME_BYTES`` must be identical on every node.
            connections_per_peer (int): Feature connections to each peer, in [1, 8].
            _test_submit_gate (Optional[_SubmitGate]): Tests only.

        Raises:
            ValueError: For unsorted keys, a missing, duplicate or own-partition peer, a non-positive timeout, a
                ``connections_per_peer`` outside [1, 8], a ``max_frame_bytes`` of 0 or a partition index out of
                range.
            RuntimeError: If a store is rejected.
        """
    def submit(
        self,
        *,
        token: int,
        items: list[tuple[int, int, torch.Tensor]],
    ) -> None:
        """Starts a fetch and returns without waiting for the network. Releases the GIL.

        Every accepted fetch ends in exactly one ``FeatureFetchCompletion`` with this token. The ids are copied.
        An id outside its partition book, or a row wider than the frame limit allows, completes the fetch with an
        error.

        Args:
            token (int): A caller-chosen id, unique among the fetches in flight.
            items (list[tuple[int, int, torch.Tensor]]): ``(feature type index, store mask, ids)``; the mask is made of
                ``FEATURE_STORE_*`` bits that the type has, and ``ids`` is a 1-D int64 CPU tensor.

        Raises:
            ValueError: For a non-int64, non-1-D or non-CPU ids tensor, a type index out of range, or an empty,
                unknown or unavailable store mask.
            RuntimeError: After ``shutdown``, from another process, or for a token already in flight.
        """
    def completion_file_descriptor(self) -> int:
        """An eventfd that is readable while completions are waiting."""
    def take_completions(self) -> list[FeatureFetchCompletion]:
        """Takes every finished fetch and resets the eventfd. Never blocks; releases the GIL.

        Raises:
            RuntimeError: From another process.
        """
    def shutdown(self) -> None:
        """Fails every pending fetch (as completions), says goodbye, closes the sockets and joins the IO thread.
        Idempotent; releases the GIL.

        Raises:
            RuntimeError: From another process.
        """
    def num_pending_fetches(self) -> int:
        """The number of fetches without a completion queued yet.

        It can read 0 while the last completion is not yet in the queue; drive draining from the eventfd instead.
        """
    def take_counters(self) -> dict[str, int]:
        """Deltas since the last call: tcp_feature_frames_sent, tcp_feature_sub_requests_sent (after any split),
        tcp_feature_ids_sent, tcp_feature_bytes_sent (headers and the hello frame included) and tcp_feature_bytes_received (every byte
        read from the feature sockets). Releases the GIL."""
