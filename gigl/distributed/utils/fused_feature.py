"""Fetching a raw feature matrix, its packed sidecar and node labels with one request per partition.

A node or edge type can store its columns in a raw float matrix, in a packed ``uint8`` sidecar (feature quantization),
or in both, and a node type can also have integer node labels. Fetching each store through its own ``DistFeature`` costs one
RPC per store per remote partition for every batch. ``FusedFeatureStore`` serves whichever stores a type has as one row
of bytes (the node label columns, the float columns reinterpreted as bytes, then the sidecar columns) and
``FusedDistFeature`` is a ``DistFeature`` over such stores, so one lookup is one request per partition for every type.
``FusedDistFeature.async_get`` resolves to the raw matrix, the sidecar rows and the node label rows, the latter two
``None`` for a type without them.

All stores are CPU stores: GiGL builds every ``Feature`` with ``with_gpu=False``.
"""

import time
from dataclasses import dataclass
from typing import Final, Iterator, Optional, Union

import torch
from graphlearn_torch.data import Feature
from graphlearn_torch.distributed.dist_feature import (
    DistFeature,
    RpcFeatureLookupCallee,
)
from graphlearn_torch.distributed.rpc import (
    RpcDataPartitionRouter,
    rpc_register,
    rpc_request_async,
)
from graphlearn_torch.partition import GLTPartitionBook, PartitionBook
from graphlearn_torch.typing import EdgeType, NodeType
from graphlearn_torch.utils import ensure_device, get_available_device
from jaxtyping import Float, Int64, Integer, UInt8

from gigl.distributed.utils.feature_fetch_timings import FeatureFetchTimings
from gigl.distributed.utils.native_feature_lookup import (
    lookup_remote,
    register_type_rows,
    unregister_lookup,
)
from gigl.distributed.utils.partition_routing import group_by_partition

_NODE_LABEL_DTYPE: Final = torch.int64


@dataclass(frozen=True)
class CachedFeatureRows:
    """Feature rows of one entity type that a machine keeps a local copy of, though other machines own them.

    The rows are grouped by owner, and by id within an owner, so each owner's rows are one contiguous block.

    Attributes:
        keys: ``owner * num_nodes + id`` of each row, sorted ascending.
        rows: Row ``i`` is the served row (``FusedFeatureStore.cpu_get``) of the id in ``keys[i]``.
        num_nodes: The number of entities of the type, over all partitions.
    """

    keys: Int64[torch.Tensor, "num_cached"]
    rows: UInt8[torch.Tensor, "num_cached row_bytes"]
    num_nodes: int


def _find_cached_rows(
    cached: CachedFeatureRows,
    ids: torch.Tensor,
    partition_ids: torch.Tensor,
    is_candidate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions in ``ids`` of the candidate ids that are cached, and the row of each in ``cached``.

    Example:
        >>> cached = CachedFeatureRows(
        ...     keys=torch.tensor([2, 11, 15]), rows=torch.zeros(3, 1, dtype=torch.uint8), num_nodes=10
        ... )
        >>> positions, rows = _find_cached_rows(
        ...     cached, torch.tensor([5, 2, 1]), torch.tensor([1, 0, 1]), torch.tensor([True, True, True])
        ... )
        >>> positions.tolist(), rows.tolist()
        ([0, 1, 2], [2, 0, 1])
    """
    candidate_positions = torch.nonzero(is_candidate).flatten()
    candidate_keys = (
        partition_ids[candidate_positions].to(torch.int64) * cached.num_nodes
        + ids[candidate_positions]
    )
    row_index = torch.searchsorted(cached.keys, candidate_keys).clamp_(
        max=cached.keys.numel() - 1
    )
    is_hit = cached.keys[row_index] == candidate_keys
    return candidate_positions[is_hit], row_index[is_hit]


class FusedFeatureStore:
    """A raw float store, a packed sidecar and/or node labels, served to other partitions as one ``uint8`` row per entity.

    A served row holds the node label columns (``int64``) as bytes, then the raw float columns as bytes, then the
    sidecar columns, then zero padding up to a multiple of the widest dtype's size (the raw dtype, or 8 bytes with node
    labels). The node labels come first and the padding keeps every row aligned, so the node label and raw columns of a
    received row can be read without a copy.

    A missing or zero-width store contributes no columns. Without a raw store the raw dtype is ``float32``, the dtype
    the raw matrix is later rebuilt as. Without a sidecar the row is the raw bytes alone, which need no padding. A row
    is never narrower than one raw element, so a type with no columns at all is served as one zero element.

    All stores must be CPU stores.

    Example:
        A ``float32`` raw store with 3 columns (12 bytes) and a 2-column ``uint8`` sidecar make 14 bytes, padded to 16.
        Bytes 0-11 are the raw floats, bytes 12-13 the sidecar and bytes 14-15 zero padding.

        >>> raw = Feature(torch.ones(4, 3), id2index=torch.arange(4), with_gpu=False)
        >>> packed = Feature(
        ...     torch.full((4, 2), 7, dtype=torch.uint8),
        ...     id2index=torch.arange(4),
        ...     with_gpu=False,
        ...     dtype=torch.uint8,
        ... )
        >>> store = FusedFeatureStore(raw, packed)
        >>> rows = store.cpu_get(torch.tensor([0, 2]))
        >>> rows.shape
        torch.Size([2, 16])
        >>> rows[0, 12:].tolist()
        [7, 7, 0, 0]
        >>> raw_rows, packed_rows, node_label_rows = store.split(rows)
        >>> raw_rows.shape, packed_rows.shape, node_label_rows.shape
        (torch.Size([2, 3]), torch.Size([2, 2]), torch.Size([2, 0]))

        With one ``int64`` node label column the row grows by 8 bytes, and the node label bytes come first.

        >>> node_labels = Feature(
        ...     torch.arange(4).unsqueeze(1),
        ...     id2index=torch.arange(4),
        ...     with_gpu=False,
        ...     dtype=torch.int64,
        ... )
        >>> rows = FusedFeatureStore(raw, packed, node_labels).cpu_get(torch.tensor([0, 2]))
        >>> rows.shape
        torch.Size([2, 24])
        >>> FusedFeatureStore(raw, packed, node_labels).split(rows)[2].tolist()
        [[0], [2]]

    Args:
        raw: Raw float feature store, or ``None`` if the type has none.
        packed: Packed ``uint8`` sidecar store with the same ids and id mapping as ``raw``, or ``None``.
        node_labels: ``int64`` node label store with the same ids and id mapping as ``raw``, or ``None``.

    Raises:
        ValueError: If all stores are ``None``.
    """

    def __init__(
        self,
        raw: Optional[Feature],
        packed: Optional[Feature],
        node_labels: Optional[Feature] = None,
    ) -> None:
        if raw is None and packed is None and node_labels is None:
            raise ValueError(
                "A fused feature store needs a raw store, a sidecar or node labels."
            )
        self._raw = raw
        self._packed = packed
        self._node_labels = node_labels

    def lazy_init_with_ipc_handle(self) -> None:
        """Materializes the stores after an IPC transfer."""
        for store in (self._raw, self._packed, self._node_labels):
            if store is not None:
                store.lazy_init_with_ipc_handle()

    @property
    def raw_store(self) -> Optional[Feature]:
        """The raw float store, or ``None`` if the type has none."""
        return self._raw

    @property
    def packed_store(self) -> Optional[Feature]:
        """The packed ``uint8`` sidecar store, or ``None`` if the type has none."""
        return self._packed

    @property
    def node_label_store(self) -> Optional[Feature]:
        """The ``int64`` node label store, or ``None`` if the type has none."""
        return self._node_labels

    @property
    def has_features(self) -> bool:
        """Whether the store has a raw or packed feature store, rather than node labels alone."""
        return self._raw is not None or self._packed is not None

    @property
    def _node_label_row_bytes(self) -> int:
        if self._node_labels is None:
            return 0
        return self._node_labels.shape[1] * _NODE_LABEL_DTYPE.itemsize

    @property
    def _raw_dtype(self) -> torch.dtype:
        if self._raw is None:
            return torch.float32
        self._raw.lazy_init_with_ipc_handle()
        return self._raw.feature_tensor.dtype

    @property
    def _raw_row_bytes(self) -> int:
        if self._raw is None:
            return 0
        return self._raw.shape[1] * self._raw_dtype.itemsize

    @property
    def _packed_dim(self) -> int:
        if self._packed is None:
            return 0
        return self._packed.shape[1]

    @property
    def _row_bytes(self) -> int:
        itemsize = self._raw_dtype.itemsize
        if self._node_labels is not None:
            itemsize = max(itemsize, _NODE_LABEL_DTYPE.itemsize)
        unpadded = self._node_label_row_bytes + self._raw_row_bytes + self._packed_dim
        # A row is at least one element wide, as a zero-width byte view cannot be read as floats.
        return max(itemsize, (unpadded + itemsize - 1) // itemsize * itemsize)

    def served_columns(self) -> tuple[list[tuple[Feature, int, torch.dtype]], int]:
        """Each store of a served row with the byte offset of its columns and the dtype the layout reads it as.

        This is the layout ``cpu_get`` writes and ``split`` reads; the native feature lookup is registered with it.

        Example:
            >>> raw = Feature(torch.ones(4, 3), id2index=torch.arange(4), with_gpu=False)
            >>> columns, row_bytes = FusedFeatureStore(raw, None).served_columns()
            >>> [(offset, dtype) for _, offset, dtype in columns], row_bytes
            ([(0, torch.float32)], 12)

        Returns:
            tuple[list[tuple[Feature, int, torch.dtype]], int]: ``(store, byte offset, dtype)`` of the node labels, the
            raw store and the sidecar, whichever exist, in that order, and the width of a served row.
        """
        columns: list[tuple[Feature, int, torch.dtype]] = []
        if self._node_labels is not None:
            columns.append((self._node_labels, 0, _NODE_LABEL_DTYPE))
        if self._raw is not None:
            columns.append((self._raw, self._node_label_row_bytes, self._raw_dtype))
        if self._packed is not None:
            columns.append(
                (
                    self._packed,
                    self._node_label_row_bytes + self._raw_row_bytes,
                    torch.uint8,
                )
            )
        return columns, self._row_bytes

    def __getitem__(
        self, ids: Int64[torch.Tensor, "num_ids"]
    ) -> tuple[
        Float[torch.Tensor, "num_ids raw_dim"],
        Optional[UInt8[torch.Tensor, "num_ids packed_dim"]],
        Optional[Int64[torch.Tensor, "num_ids label_dim"]],
    ]:
        """Returns the raw float, packed sidecar and node label rows of ids that are local to this store.

        The raw rows have zero columns without a raw store. The sidecar and node label rows are ``None`` without
        those stores.
        """
        if self._raw is None:
            raw_rows = torch.empty(len(ids), 0, dtype=torch.float32)
        else:
            raw_rows = self._raw[ids]
        if self._packed is None:
            packed_rows = None
        else:
            packed_rows = self._packed[ids]
        if self._node_labels is None:
            node_label_rows = None
        else:
            node_label_rows = self._node_labels[ids]
        return raw_rows, packed_rows, node_label_rows

    def cpu_get(
        self, ids: Int64[torch.Tensor, "num_ids"]
    ) -> UInt8[torch.Tensor, "num_ids row_bytes"]:
        """Served rows of ids from the CPU tensors, as ``[len(ids), row_bytes]`` bytes, for answering remote requests.

        Each store is gathered straight into its columns of the output, so every value is copied once.
        """
        rows = torch.empty(len(ids), self._row_bytes, dtype=torch.uint8)
        raw_rows, packed_rows, node_label_rows = self.split(rows)
        for store, out in (
            (self._raw, raw_rows),
            (self._packed, packed_rows),
            (self._node_labels, node_label_rows),
        ):
            if store is None:
                continue
            store.lazy_init_with_ipc_handle()
            index = ids.to("cpu")
            if store.id2index is not None:
                index = store.id2index[index]
            torch.index_select(store.feature_tensor, 0, index, out=out)
        rows[
            :, self._node_label_row_bytes + self._raw_row_bytes + self._packed_dim :
        ] = 0
        return rows

    def split(
        self, rows: UInt8[torch.Tensor, "num_rows row_bytes"]
    ) -> tuple[
        Float[torch.Tensor, "num_rows raw_dim"],
        UInt8[torch.Tensor, "num_rows packed_dim"],
        Int64[torch.Tensor, "num_rows label_dim"],
    ]:
        """Views served byte rows as the raw float matrix, the sidecar rows and the node label rows, without copying.

        The views have zero columns for a missing store.
        """
        node_label_bytes = self._node_label_row_bytes
        raw_end = node_label_bytes + self._raw_row_bytes
        if node_label_bytes > 0:
            node_label_rows = rows[:, :node_label_bytes].view(_NODE_LABEL_DTYPE)
        else:
            # A zero-width byte view cannot be reinterpreted when the row width is not a multiple of 8 bytes.
            node_label_rows = torch.empty(len(rows), 0, dtype=_NODE_LABEL_DTYPE)
        return (
            rows[:, node_label_bytes:raw_end].view(self._raw_dtype),
            rows[:, raw_end : raw_end + self._packed_dim],
            node_label_rows,
        )


class FusedDistFeature(DistFeature):
    """A ``DistFeature`` whose local stores are ``FusedFeatureStore`` objects.

    GLT's ``DistFeature`` looks up local rows and answers remote requests by indexing its local stores with ids, which
    ``FusedFeatureStore`` supports; only the constructor checks the store type, so it is repeated here without that
    check.

    ``async_get`` resolves to the raw float matrix, the packed sidecar rows and the ``int64`` node label rows, stitched
    straight from the local rows and the received byte rows. The sidecar and node label rows are ``None`` for a
    type without them.

    Args:
        num_partitions: Number of data partitions.
        partition_idx: Data partition of the current process.
        local_feature: A fused store, or one per node/edge type for heterogeneous data.
        feature_pb: Partition book of the entities, or one per type for heterogeneous data.
        rpc_router: Router used to reach the other partitions.
        device: Device used for computing.
    """

    def __init__(
        self,
        num_partitions: int,
        partition_idx: int,
        local_feature: Union[
            FusedFeatureStore, dict[Union[NodeType, EdgeType], FusedFeatureStore]
        ],
        feature_pb: Union[
            PartitionBook, dict[Union[NodeType, EdgeType], PartitionBook]
        ],
        rpc_router: RpcDataPartitionRouter,
        device: Optional[torch.device] = None,
    ) -> None:
        self.num_partitions = num_partitions
        self.partition_idx = partition_idx
        self.device = get_available_device(device)
        ensure_device(self.device)

        self.local_feature = local_feature
        if isinstance(local_feature, FusedFeatureStore):
            self.data_cls = "homo"
            local_feature.lazy_init_with_ipc_handle()
        else:
            self.data_cls = "hetero"
            for store in local_feature.values():
                store.lazy_init_with_ipc_handle()

        self.feature_pb = feature_pb
        if isinstance(feature_pb, dict):
            assert self.data_cls == "hetero"
            for key, book in feature_pb.items():
                if not isinstance(book, PartitionBook):
                    feature_pb[key] = GLTPartitionBook(book)
        elif isinstance(feature_pb, torch.Tensor):
            assert self.data_cls == "homo"
            self.feature_pb = GLTPartitionBook(feature_pb)
        else:
            assert self.data_cls == "homo"

        self.rpc_router = rpc_router
        self.rpc_callee_id = rpc_register(RpcFeatureLookupCallee(self))
        # Whether remote requests are native feature requests (``native_feature_lookup.py``) rather than requests to
        # GLT's Python callee. Set by the sampler once every rank registered this lookup (``register_native_lookup``).
        self.native_lookup = False
        # Rows served from local memory instead of asking their owners, keyed like ``_stores_by_type``.
        self._cached_rows: dict[Optional[NodeType], CachedFeatureRows] = {}

    def attach_cached_rows(
        self, cached_rows: Union[CachedFeatureRows, dict[NodeType, CachedFeatureRows]]
    ) -> None:
        """Serves the remote ids in ``cached_rows`` from those rows instead of asking their owners.

        Args:
            cached_rows: The rows, shaped like the dataset's node features: one ``CachedFeatureRows`` for homogeneous
                data, or one per node type.

        Raises:
            ValueError: If a type has no local store, or its cached rows are not as wide as the rows it serves.
        """
        if isinstance(cached_rows, CachedFeatureRows):
            rows_by_type: dict[Optional[NodeType], CachedFeatureRows] = {
                None: cached_rows
            }
        else:
            rows_by_type = dict(cached_rows)
        stores = self._stores_by_type()
        for entity_type, rows in rows_by_type.items():
            if entity_type not in stores:
                raise ValueError(f"Cached rows of {entity_type} have no local store.")
            _, row_bytes = stores[entity_type].served_columns()
            if rows.rows.shape[1] != row_bytes:
                raise ValueError(
                    f"Cached rows of {entity_type} are {rows.rows.shape[1]} bytes wide, but the store serves "
                    f"{row_bytes} bytes."
                )
        self._cached_rows = rows_by_type

    @property
    def has_cached_rows(self) -> bool:
        """Whether rows of other partitions are attached with ``attach_cached_rows``."""
        return bool(self._cached_rows)

    def route_with_cached_rows(
        self,
        ids: Int64[torch.Tensor, "num_ids"],
        input_type: Optional[Union[NodeType, EdgeType]] = None,
    ) -> tuple[
        Integer[torch.Tensor, "num_ids"],
        Optional[
            tuple[
                UInt8[torch.Tensor, "_num_cached row_bytes"],
                Int64[torch.Tensor, "_num_cached"],
            ]
        ],
    ]:
        """The owning partition of each id, with the remote ids whose rows are cached routed to this partition.

        Both feature transports call this, so an id with a cached row is never requested from its owner.

        Args:
            ids: Ids to look up.
            input_type: Node or edge type of the ids for heterogeneous data.

        Returns:
            The CPU partition of each id, and the cached served byte rows with their positions in ``ids``, or ``None``
            if no remote id is cached.
        """
        _, pb = self._get_local_store(input_type)
        partition_ids: Integer[torch.Tensor, "num_ids"] = pb[ids.to(pb.device)].cpu()
        cached_rows = self._cached_rows.get(input_type)
        if cached_rows is None or cached_rows.keys.numel() == 0:
            return partition_ids, None
        hit_positions, cached_index = _find_cached_rows(
            cached_rows,
            ids.cpu(),
            partition_ids,
            partition_ids != self.partition_idx,
        )
        if hit_positions.numel() == 0:
            return partition_ids, None
        partition_ids[hit_positions] = self.partition_idx
        return partition_ids, (cached_rows.rows[cached_index], hit_positions)

    def _stores_by_type(
        self,
    ) -> dict[Optional[Union[NodeType, EdgeType]], FusedFeatureStore]:
        """This partition's fused store of every entity type, keyed by ``None`` for homogeneous data."""
        if isinstance(self.local_feature, FusedFeatureStore):
            return {None: self.local_feature}
        return dict(self.local_feature)

    def register_native_lookup(self) -> Optional[str]:
        """Registers every entity type's stores for native feature requests addressed to this lookup's callee id.

        Never raises: a failure is returned as a reason, with nothing left registered, so that the caller's
        ``all_gather`` across ranks still runs on every rank. It does not turn the native path on; the caller sets
        ``native_lookup`` once every rank registered.

        Returns:
            Optional[str]: ``None`` if every entity type was registered, else why this rank cannot serve native
            feature requests.
        """
        # Reading a malformed store's layout can raise too, so it is inside the try.
        input_type: Optional[Union[NodeType, EdgeType]] = None
        try:
            for input_type, store in self._stores_by_type().items():
                columns, served_row_bytes = store.served_columns()
                register_type_rows(
                    self.rpc_callee_id, input_type, columns, served_row_bytes
                )
        except Exception as e:
            # The reason reaches the sampler's all-ranks check, which raises it on every rank.
            unregister_lookup(self.rpc_callee_id)
            return f"type {input_type!r}: registration raised {type(e).__name__}: {e}"
        return None

    def _group_remote_ids_by_partition(
        self,
        ids: Int64[torch.Tensor, "num_ids"],
        partition_ids: Integer[torch.Tensor, "num_ids"],
    ) -> Iterator[
        tuple[
            int,
            Int64[torch.Tensor, "_num_selected"],
            Int64[torch.Tensor, "_num_selected"],
        ]
    ]:
        """Yields ``(partition, ids, positions)`` of each other partition that owns some of ``ids``.

        Args:
            ids: Ids of the request.
            partition_ids: Owning partition of each id.

        Returns:
            An iterator over the partitions other than this one that own at least one id, in partition order.
            ``positions`` are the indices of the partition's ids in ``ids``.
        """
        ids_by_partition, index_by_partition = group_by_partition(
            ids, partition_ids, self.num_partitions
        )
        for pidx in range(self.num_partitions):
            if pidx == self.partition_idx:
                continue
            remote_ids = ids_by_partition[pidx]
            if remote_ids.shape[0] > 0:
                yield pidx, remote_ids, index_by_partition[pidx]

    def _remote_selecting_get(
        self,
        ids: Int64[torch.Tensor, "num_ids"],
        input_type: Optional[Union[NodeType, EdgeType]] = None,
        timings: Optional[FeatureFetchTimings] = None,
    ) -> torch.futures.Future[
        list[
            tuple[
                UInt8[torch.Tensor, "_num_selected row_bytes"],
                Int64[torch.Tensor, "_num_selected"],
            ]
        ]
    ]:
        """Fetches the rows of the ids that other partitions own.

        This is ``DistFeature._remote_selecting_get`` with the per-partition mask loop replaced by
        ``group_by_partition``.

        Cached ids are served from the attached rows; only the others are sent.

        Lines marked ``# GiGL:`` differ from GLT 0.2.4; everything else is copied.

        Args:
            ids: Ids to look up.
            input_type: Node or edge type of the ids for heterogeneous data.
            timings: If given, receives the issue time, the remote rows and requests, the reply bytes and the time the
                replies arrived. With ``None`` no clock is read.

        Returns:
            A future of one ``(rows, positions)`` pair per remote partition that owns some of ``ids``, in partition
            order. ``rows`` are the served byte rows of the partition and ``positions`` their indices in ``ids``.
        """
        assert self.rpc_callee_id is not None, (
            "Remote feature lookup is disabled in 'local_only' mode."
        )
        issue_start = 0.0
        if timings is not None:
            issue_start = time.perf_counter()
        _, pb = self._get_local_store(input_type)
        ids = ids.to(pb.device)
        # GiGL: remote ids whose rows are cached locally are routed as local, so they are not requested, and are
        # answered from the cached rows.
        partition_ids, cached_reply = self.route_with_cached_rows(ids, input_type)
        futs: list[
            torch.futures.Future[UInt8[torch.Tensor, "_num_selected row_bytes"]]
        ] = []
        indexes: list[Int64[torch.Tensor, "_num_selected"]] = []
        # GiGL: one grouped routing call replaces GLT's per-partition mask loop. The positions come from
        # group_by_partition, so GLT's ``input_order = torch.arange(...)`` is gone.
        for pidx, remote_ids, remote_index in self._group_remote_ids_by_partition(
            ids, partition_ids
        ):
            to_worker = self.rpc_router.get_to_worker(pidx)
            # GiGL: a native request is served in C++, without the interpreter lock, and replies with the same rows.
            if self.native_lookup:
                futs.append(
                    lookup_remote(
                        to_worker, self.rpc_callee_id, input_type, remote_ids.cpu()
                    )
                )
            else:
                args = (remote_ids.cpu(), input_type)
                futs.append(rpc_request_async(to_worker, self.rpc_callee_id, args=args))
            indexes.append(remote_index)
            if timings is not None:
                timings.add("feat_remote_rows", remote_ids.shape[0])
                timings.add("feat_requests", 1)
        if timings is not None:
            timings.add("feat_issue_ms", (time.perf_counter() - issue_start) * 1e3)
        collect_fut = torch.futures.collect_all(futs)
        res_fut: torch.futures.Future[
            list[
                tuple[
                    UInt8[torch.Tensor, "_num_selected row_bytes"],
                    Int64[torch.Tensor, "_num_selected"],
                ]
            ]
        ] = torch.futures.Future()

        def on_done(*_: object) -> None:
            try:
                # GiGL: a comprehension instead of GLT's for loop. Same behavior.
                result = [
                    (fut.wait(), indexes[i]) for i, fut in enumerate(collect_fut.wait())
                ]
                if timings is not None and result:
                    timings.mark_remote_done(time.perf_counter())
                    for reply_rows, _reply_positions in result:
                        timings.add(
                            "feat_reply_mb",
                            reply_rows.numel() * reply_rows.element_size() / 2**20,
                        )
                # GiGL: the cached rows are one more reply, stitched like any remote one.
                if cached_reply is not None:
                    result.append(cached_reply)
            except Exception as e:
                # torch types set_exception as taking the result type, not an exception.
                res_fut.set_exception(e)  # ty: ignore[invalid-argument-type]
            else:
                res_fut.set_result(result)

        collect_fut.add_done_callback(on_done)
        return res_fut

    def async_get(
        self,
        ids: Int64[torch.Tensor, "num_ids"],
        input_type: Optional[Union[NodeType, EdgeType]] = None,
        timings: Optional[FeatureFetchTimings] = None,
    ) -> torch.futures.Future[
        tuple[
            Float[torch.Tensor, "num_ids raw_dim"],
            Optional[UInt8[torch.Tensor, "num_ids packed_dim"]],
            Optional[Int64[torch.Tensor, "num_ids label_dim"]],
        ]
    ]:
        """Looks up the raw float rows, packed sidecar rows and node label rows of ids.

        Args:
            ids: Ids to look up.
            input_type: Node or edge type of the ids for heterogeneous data.
            timings: If given, receives the components of this lookup (see ``FeatureFetchTimings``).
                With ``None`` no clock is read.

        Returns:
            A future of the ``[len(ids), raw_dim]`` raw matrix, the ``[len(ids), packed_dim]`` sidecar rows and the
            ``[len(ids), label_dim]`` node label rows. The sidecar rows are ``None`` if the type has no sidecar and the
            node label rows are ``None`` if it has no labels.
        """
        remote_future = self._remote_selecting_get(ids, input_type, timings)
        local_start = 0.0
        if timings is not None:
            local_start = time.perf_counter()
        local_rows, local_index = self._local_selecting_get(ids, input_type)
        if timings is not None:
            timings.add("feat_local_ms", (time.perf_counter() - local_start) * 1e3)
            timings.add("feat_local_rows", local_index.numel())
        result_future: torch.futures.Future[
            tuple[
                Float[torch.Tensor, "num_ids raw_dim"],
                Optional[UInt8[torch.Tensor, "num_ids packed_dim"]],
                Optional[Int64[torch.Tensor, "num_ids label_dim"]],
            ]
        ] = torch.futures.Future()

        def on_done(*_: object) -> None:
            try:
                remotes = remote_future.wait()
                if timings is None or not remotes:
                    result = self._stitch_fused(ids, local_rows, local_index, remotes)
                else:
                    stitch_start = time.perf_counter()
                    result = self._stitch_fused(ids, local_rows, local_index, remotes)
                    timings.add(
                        "feat_copy_ms", (time.perf_counter() - stitch_start) * 1e3
                    )
            except Exception as e:
                # torch types set_exception as taking the result type, not an exception.
                result_future.set_exception(e)  # ty: ignore[invalid-argument-type]
            else:
                result_future.set_result(result)

        remote_future.add_done_callback(on_done)
        return result_future

    def _stitch_fused(
        self,
        ids: Int64[torch.Tensor, "num_ids"],
        local_rows: tuple[
            Float[torch.Tensor, "num_local raw_dim"],
            Optional[UInt8[torch.Tensor, "num_local packed_dim"]],
            Optional[Int64[torch.Tensor, "num_local label_dim"]],
        ],
        local_index: Int64[torch.Tensor, "num_local"],
        remotes: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[
        Float[torch.Tensor, "num_ids raw_dim"],
        Optional[UInt8[torch.Tensor, "num_ids packed_dim"]],
        Optional[Int64[torch.Tensor, "num_ids label_dim"]],
    ]:
        """Puts the local rows and the received byte rows into the raw, sidecar and node label outputs.

        The sidecar and node label outputs are ``None``, and cost nothing, if the local rows have none.
        """
        local_raw_rows, local_packed_rows, local_node_label_rows = local_rows
        if local_index.numel() == ids.numel():
            # Every id is local, so the local rows are already complete and in order.
            packed_result = None
            if local_packed_rows is not None:
                packed_result = local_packed_rows.to(self.device)
            node_label_result = None
            if local_node_label_rows is not None:
                node_label_result = local_node_label_rows.to(self.device)
            return local_raw_rows.to(self.device), packed_result, node_label_result
        raw_output = torch.empty(
            ids.shape[0],
            local_raw_rows.shape[1],
            dtype=local_raw_rows.dtype,
            device=self.device,
        )
        packed_output = None
        if local_packed_rows is not None:
            packed_output = torch.empty(
                ids.shape[0],
                local_packed_rows.shape[1],
                dtype=local_packed_rows.dtype,
                device=self.device,
            )
        node_label_output = None
        if local_node_label_rows is not None:
            node_label_output = torch.empty(
                ids.shape[0],
                local_node_label_rows.shape[1],
                dtype=local_node_label_rows.dtype,
                device=self.device,
            )
        local_index = local_index.to(self.device)
        raw_output[local_index] = local_raw_rows.to(self.device)
        if packed_output is not None and local_packed_rows is not None:
            packed_output[local_index] = local_packed_rows.to(self.device)
        if node_label_output is not None and local_node_label_rows is not None:
            node_label_output[local_index] = local_node_label_rows.to(self.device)
        # Each remote partition answered with byte rows that hold every store the type has: the node label columns, then
        # the raw columns, then the sidecar columns. The layout is the one of FusedFeatureStore.split, read here
        # without its per-call lookups.
        node_label_bytes = 0
        if node_label_output is not None:
            node_label_bytes = (
                node_label_output.shape[1] * node_label_output.element_size()
            )
        raw_end = (
            node_label_bytes + local_raw_rows.shape[1] * local_raw_rows.element_size()
        )
        # The replies are concatenated and scattered once. Most torch ops (index writes, dtype views, concatenation,
        # device copies) release the interpreter lock, and getting it back can wait for other Python threads for up to
        # the switch interval (5 ms by default); scattering each reply separately takes five to seven such ops per
        # reply, so on a busy sampler the stitch would be mostly waiting. The concatenation costs one extra copy of
        # the reply bytes, and on a GPU device holds every reply there at once.
        remote_rows = torch.cat([rows for rows, _ in remotes]).to(self.device)
        remote_index = torch.cat([index for _, index in remotes]).to(self.device)
        raw_output[remote_index] = remote_rows[:, node_label_bytes:raw_end].view(
            local_raw_rows.dtype
        )
        if packed_output is not None:
            packed_output[remote_index] = remote_rows[
                :, raw_end : raw_end + packed_output.shape[1]
            ]
        if node_label_output is not None:
            node_label_output[remote_index] = remote_rows[:, :node_label_bytes].view(
                node_label_output.dtype
            )
        return raw_output, packed_output, node_label_output


def build_fused_dist_feature(
    num_partitions: int,
    partition_idx: int,
    raw_features: Optional[Union[Feature, dict[Union[NodeType, EdgeType], Feature]]],
    packed_features: Optional[Union[Feature, dict[Union[NodeType, EdgeType], Feature]]],
    feature_pb: Union[PartitionBook, dict[Union[NodeType, EdgeType], PartitionBook]],
    rpc_router: RpcDataPartitionRouter,
    device: Optional[torch.device] = None,
    node_labels: Optional[
        Union[Feature, dict[Union[NodeType, EdgeType], Feature]]
    ] = None,
) -> Optional[FusedDistFeature]:
    """Builds a ``FusedDistFeature`` over every entity type that has a raw store, a packed sidecar, node labels, or
    any mix.

    Args:
        num_partitions: Number of data partitions.
        partition_idx: Data partition of the current process.
        raw_features: Raw float store, or one per type.
        packed_features: Packed sidecar store, or one per type.
        feature_pb: Partition book of the entities, or one per type.
        rpc_router: Router used to reach the other partitions.
        device: Device used for computing.
        node_labels: ``int64`` node label store, or one per type, with the same ids and id mapping as the features.

    Returns:
        ``None`` if there are no stores at all.
    """
    if raw_features is None and packed_features is None and node_labels is None:
        return None
    local_feature: Union[
        FusedFeatureStore, dict[Union[NodeType, EdgeType], FusedFeatureStore]
    ]
    if (
        isinstance(raw_features, Feature)
        or isinstance(packed_features, Feature)
        or isinstance(node_labels, Feature)
    ):
        assert raw_features is None or isinstance(raw_features, Feature)
        assert packed_features is None or isinstance(packed_features, Feature)
        assert node_labels is None or isinstance(node_labels, Feature)
        local_feature = FusedFeatureStore(raw_features, packed_features, node_labels)
    else:
        raw_by_type = raw_features or {}
        packed_by_type = packed_features or {}
        node_labels_by_type = node_labels or {}
        local_feature = {}
        for key in (
            raw_by_type.keys() | packed_by_type.keys() | node_labels_by_type.keys()
        ):
            local_feature[key] = FusedFeatureStore(
                raw_by_type.get(key),
                packed_by_type.get(key),
                node_labels_by_type.get(key),
            )
        if not local_feature:
            return None
    return FusedDistFeature(
        num_partitions,
        partition_idx,
        local_feature,
        feature_pb,
        rpc_router,
        device,
    )
