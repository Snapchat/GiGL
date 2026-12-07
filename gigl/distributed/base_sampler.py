import asyncio
import queue
import traceback
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Final, Iterator, Literal, Optional, Union, cast

import torch
from graphlearn_torch.channel import ChannelBase, SampleMessage
from graphlearn_torch.data import Feature, Graph
from graphlearn_torch.distributed import DistDataset
from graphlearn_torch.distributed import DistNeighborSampler as GLTDistNeighborSampler
from graphlearn_torch.distributed.dist_feature import DistFeature
from graphlearn_torch.distributed.dist_graph import DistGraph
from graphlearn_torch.distributed.dist_neighbor_sampler import (
    PartialNeighborOutput,
    RpcSamplingCallee,
    RpcSubGraphCallee,
)
from graphlearn_torch.distributed.event_loop import (
    ConcurrentEventLoop,
    wrap_torch_future,
)
from graphlearn_torch.distributed.rpc import (
    RpcCalleeBase,
    RpcDataPartitionRouter,
    all_gather,
    rpc_register,
    rpc_request_async,
    rpc_sync_data_partitions,
)
from graphlearn_torch.partition import RangePartitionBook
from graphlearn_torch.sampler import (
    HeteroSamplerOutput,
    NeighborOutput,
    NeighborSampler,
    NodeSamplerInput,
    SamplerOutput,
)
from graphlearn_torch.typing import EdgeType, NodeType, NumNeighbors, as_str
from graphlearn_torch.utils import (
    default_id_select,
    ensure_device,
    get_available_device,
    reverse_edge_type,
)
from jaxtyping import Int64, Integer

from gigl.common.logger import Logger
from gigl.distributed.constants import (
    NATIVE_NEIGHBOR_LOOKUP_ENV,
    resolve_native_neighbor_lookup,
)
from gigl.distributed.sampler import (
    EDGE_PACKED_FEATURES_METADATA_KEY,
    NEGATIVE_LABEL_METADATA_KEY,
    NODE_PACKED_FEATURES_METADATA_KEY,
    POSITIVE_LABEL_METADATA_KEY,
    ABLPNodeSamplerInput,
)
from gigl.distributed.sampler_options import DEFAULT_MERGE_EDGE_TYPE_RPC_MAX_BYTES
from gigl.distributed.utils.fused_feature import (
    FusedDistFeature,
    build_fused_dist_feature,
)
from gigl.distributed.utils.native_neighbor_lookup import (
    NativeLookupReply,
    lookup_local,
    lookup_remote,
    lookup_remote_multi,
    register_partition_csr,
)
from gigl.distributed.utils.partition_routing import group_by_partition
from gigl.distributed.utils.sampling_errors import (
    SAMPLING_ERROR_KEY,
    encode_sampling_error,
)
from gigl.utils.csr import (
    CompactTopology,
    get_compressed_id_offset,
    to_local_compressed_ids,
)
from gigl.utils.data_splitters import PADDING_NODE

logger = Logger()


def _stable_unique_preserve_order(nodes: torch.Tensor) -> torch.Tensor:
    """Return unique 1-D values while preserving first-occurrence order.

    Args:
        nodes: A 1-D tensor of node IDs (may contain duplicates).

    Returns:
        A 1-D tensor of unique node IDs in first-occurrence order.

    Raises:
        ValueError: If ``nodes`` is not 1-D.
    """
    if nodes.dim() != 1:
        raise ValueError(
            f"Expected a 1-D tensor of node ids, got shape {tuple(nodes.shape)}."
        )
    if nodes.numel() <= 1:
        return nodes

    unique_nodes, inverse = torch.unique(nodes, sorted=False, return_inverse=True)
    first_positions = torch.full(
        (unique_nodes.numel(),),
        fill_value=nodes.numel(),
        dtype=torch.long,
        device=nodes.device,
    )
    positions = torch.arange(nodes.numel(), device=nodes.device)
    first_positions.scatter_reduce_(
        0,
        inverse,
        positions,
        reduce="amin",
        include_self=True,
    )
    stable_order = torch.argsort(first_positions)
    return unique_nodes[stable_order]


@dataclass
class SampleLoopInputs:
    """Inputs prepared for the neighbor sampling loop in _sample_from_nodes.

    This dataclass holds the processed inputs that are passed to the core
    sampling loop. It allows _prepare_sample_loop_inputs to customize what nodes
    are sampled from and what metadata is attached to the output, without
    duplicating the sampling loop logic.

    Attributes:
        nodes_to_sample: For homogeneous graphs, a tensor of node IDs. For
            heterogeneous graphs, a dict mapping node types to tensors.
            For ABLP, this also includes supervision nodes (positive/negative labels).
        metadata: Metadata dict to attach to the sampler output (e.g., label tensors).
    """

    nodes_to_sample: Union[torch.Tensor, dict[NodeType, torch.Tensor]]
    metadata: dict[str, torch.Tensor]


def _is_range_partitioned_compact(data: DistDataset) -> bool:
    """Whether ``data`` uses the compact build under a range partition book.

    Each rank's topology then stores only the rows for the node ids in its range of the partition book.

    GiGL's compact build (:class:`gigl.utils.csr.CompactTopology`) under a range partition book
    stores rows from the rank's range start, as recorded in ``compressed_id_offset``.
    This holds on every rank, including rank 0, whose offset is 0, so all ranks agree.
    It stays true under ``GIGL_RANK_LOCAL_CSR_ROWS=off``, where every offset is 0 and each rank stores a
    row for every id below its range end; negative sampling and subgraph extraction in GiGL's samplers
    still raise.
    Graphs that fall back to GLT's build, and tensor partition books, keep a row per id.

    Args:
        data: The dataset the sampler reads.

    Returns:
        bool: Whether the topologies store only the rows in each rank's range.
    """
    if isinstance(data.node_pb, dict):
        partition_books = list(data.node_pb.values())
    else:
        partition_books = [data.node_pb]
    graphs: list[Graph]
    if isinstance(data.graph, dict):
        graphs = list(data.graph.values())
    else:
        graphs = [data.graph]
    range_partitioned = any(
        isinstance(book, RangePartitionBook) for book in partition_books
    )
    compact = any(isinstance(graph.topo, CompactTopology) for graph in graphs)
    return range_partitioned and compact


_BYTES_PER_ID: Final[int] = (
    8  # Node ids, neighbor ids, edge ids and counts are all int64.
)


class _RpcMultiEdgeTypeSamplingCallee(RpcCalleeBase):
    """Serves one hop for several edge types in a single RPC.

    ``call(ids_per_etype, num_nbr, etypes)`` runs GLT's :class:`RpcSamplingCallee` once for each
    ``(ids, etype)`` pair, in order, and returns the CPU ``NeighborOutput`` of each in the same order.
    Delegating keeps the merged Python path identical to the unmerged one, which sends each pair to that
    same callee.
    """

    def __init__(self, single_edge_type_callee: RpcSamplingCallee) -> None:
        super().__init__()
        self._single_edge_type_callee = single_edge_type_callee

    def call(
        self,
        ids_per_etype: list[torch.Tensor],
        num_nbr: int,
        etypes: list[Optional[EdgeType]],
    ) -> list[NeighborOutput]:
        outputs: list[NeighborOutput] = []
        for ids, etype in zip(ids_per_etype, etypes, strict=True):
            outputs.append(self._single_edge_type_callee.call(ids, num_nbr, etype))
        return outputs


def _split_requests_by_byte_budget(
    request_sizes: list[int],
    reply_neighbor_bounds: list[Optional[int]],
    with_edge: bool,
    max_bytes: int,
) -> list[list[int]]:
    """Groups consecutive requests so each group's estimated request or response stays within ``max_bytes``.

    A request is estimated as the ids sent.
    Its response is estimated as one count per id plus the request's bound on the neighbors it returns, twice
    when ``with_edge`` because each neighbor then also carries an edge id.
    A request that alone exceeds the budget gets its own group, which is what the unmerged path would send.
    A request whose neighbor bound is ``None`` has no bound, so it gets its own group.

    Args:
        request_sizes: The number of ids of each request, in send order.
        reply_neighbor_bounds: For each request, an upper bound on the neighbors its reply holds, or ``None``.
        with_edge: Whether the response also carries edge ids.
        max_bytes: Byte budget of one group's request and of one group's response.

    Returns:
        Groups of indices into ``request_sizes``; concatenated they are ``0..len(request_sizes) - 1`` in order.
    """
    neighbor_ids_per_neighbor = 2 if with_edge else 1
    groups: list[list[int]] = []
    request_bytes = 0
    response_bytes = 0
    # Set when the last group holds an unbounded request, so the next request starts a new group.
    last_group_is_closed = False
    for index, (num_ids, neighbor_bound) in enumerate(
        zip(request_sizes, reply_neighbor_bounds, strict=True)
    ):
        next_request_bytes = num_ids * _BYTES_PER_ID
        if neighbor_bound is None:
            groups.append([index])
            last_group_is_closed = True
            continue
        next_response_bytes = (
            num_ids + neighbor_bound * neighbor_ids_per_neighbor
        ) * _BYTES_PER_ID
        if (
            not groups
            or last_group_is_closed
            or request_bytes + next_request_bytes > max_bytes
            or response_bytes + next_response_bytes > max_bytes
        ):
            groups.append([])
            request_bytes = 0
            response_bytes = 0
            last_group_is_closed = False
        groups[-1].append(index)
        request_bytes += next_request_bytes
        response_bytes += next_response_bytes
    return groups


class _GlobalIdNeighborSampler(NeighborSampler):
    """GLT's ``NeighborSampler``, taking global seed ids.

    Under range partitioning a rank's topology stores rows only for the ids the rank owns (see
    ``compressed_id_offset`` of :class:`gigl.utils.csr.CompactTopology`), but GLT's kernels index ``indptr``
    by the seed id.
    ``sample_one_hop`` translates seeds to local rows first, on every topology: with a row offset
    of 0 the translation only maps ids past the last row to the row count.
    Neighbor ids and edge ids are stored as global ids, so the output needs no translation.

    Negative sampling and subgraph extraction read ``indptr`` without ``sample_one_hop``, so they
    raise when the topologies store only the owned rows.

    Args:
        *args: Positional arguments of GLT's ``NeighborSampler``.
        is_range_partitioned_compact: Whether the topologies store only the rows the rank owns, as
            :func:`_is_range_partitioned_compact` returns.
        **kwargs: Keyword arguments of GLT's ``NeighborSampler``.
    """

    def __init__(self, *args, is_range_partitioned_compact: bool, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._is_range_partitioned_compact = is_range_partitioned_compact

    def sample_one_hop(
        self,
        input_seeds: torch.Tensor,
        req_num: int,
        etype: Optional[EdgeType] = None,
    ) -> NeighborOutput:
        """Sample one hop from global seed ids.

        Args:
            input_seeds: Global ids of the nodes to sample from.
            req_num: The number of neighbors to sample per seed.
            etype: The edge type to sample, or ``None`` on a homogeneous graph.

        Returns:
            NeighborOutput: The sampled neighbors, as GLT's ``sample_one_hop`` returns them.
        """
        graph = self.graph if etype is None else self.graph[etype]
        # ``to_local_compressed_ids`` takes the number of stored rows, not the global id bound.
        local_seeds = to_local_compressed_ids(
            input_seeds,
            compressed_id_offset=get_compressed_id_offset(graph.topo),
            num_rows=graph.topo.row_count,
        )
        return super().sample_one_hop(local_seeds, req_num, etype)

    def lazy_init_neg_sampler(self) -> None:
        """Build GLT's negative sampler when negative sampling is on.

        Raises:
            ValueError: If negative sampling is on and the topologies store only the owned rows.
        """
        if self.with_neg and self._is_range_partitioned_compact:
            raise ValueError(
                "Negative sampling is not supported on a range-partitioned compact topology"
            )
        super().lazy_init_neg_sampler()

    def lazy_init_subgraph_op(self) -> None:
        """Build GLT's subgraph operator.

        Raises:
            ValueError: If the topologies store only the owned rows.
        """
        if self._is_range_partitioned_compact:
            raise ValueError(
                "Subgraph extraction is not supported on a range-partitioned compact topology"
            )
        super().lazy_init_subgraph_op()


_NATIVE_NEIGHBOR_LOOKUP_GATHER_TAG: Final[str] = "gigl_native_neighbor_lookup"


class BaseDistNeighborSampler(GLTDistNeighborSampler):
    """Base class for GiGL distributed samplers.

    Extends GLT's DistNeighborSampler with shared utilities for preparing
    sampling inputs, including ABLP (anchor-based link prediction) support.

    Subclasses must override ``_sample_from_nodes`` with their specific
    sampling strategy (e.g., k-hop neighbor sampling, PPR-based sampling).
    """

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the sampler, its fused feature lookups, and the one-time sampling-error guard.

        Every node or edge type that has features, whether a raw float store, a packed ``uint8`` sidecar, or both, is
        fetched through one ``FusedDistFeature`` per entity kind, with one request per partition per type. Node labels
        ride in the same request as the node features. The lookups are stored in GLT's ``dist_node_feature`` and
        ``dist_edge_feature`` attributes.

        GLT's constructor runs as :meth:`_init_glt_sampler`, a copy that builds ``self.sampler`` as a
        ``_GlobalIdNeighborSampler``.

        ``GLTDistNeighborSampler`` has no GiGL-owned state; we only add
        ``_sampling_error_sent`` so ``_send_adapter`` can forward at most one
        poison pill per sampler instance. Initializing it here (rather than
        lazily) guarantees the failure handler never raises ``AttributeError``,
        which GLT's event loop would swallow the same way it swallows the
        original sampling exception.
        """
        collect_features = kwargs.get("collect_features", False)
        data = kwargs.get("data")
        # GLT would otherwise build its own DistFeature objects, and register an RPC callee for each, that this class
        # never uses. Re-check this against GLT's constructor on upgrades:
        # https://github.com/alibaba/graphlearn-for-pytorch/blob/88ff111ac0d9e45c6c9d2d18cfc5883dca07e9f9/graphlearn_torch/python/distributed/dist_neighbor_sampler.py#L159-L172
        self._init_glt_sampler(*args, **{**kwargs, "collect_features": False})
        self.collect_features = collect_features
        self._sampling_error_sent: bool = False

        self.dist_node_feature: Optional[FusedDistFeature] = None
        self.dist_edge_feature: Optional[FusedDistFeature] = None
        # GLT built its own label DistFeature that this class never uses, since labels travel in the fused node lookup.
        # Its RPC callee stays registered so callee ids match on every rank.
        self.dist_node_labels = None
        if data is not None:
            # GLT always fetches node labels and gates only features on collect_features, so the fused node lookup is
            # built whenever there is data and holds just the labels when features are off.
            node_features = None
            node_packed_features = None
            if collect_features:
                node_features = data.node_features
                node_packed_features = data.node_packed_features
            self.dist_node_feature = build_fused_dist_feature(
                data.num_partitions,
                data.partition_idx,
                node_features,
                node_packed_features,
                data.node_feat_pb,
                self.rpc_router,
                self.device,
                node_labels=data.node_labels,
            )
        if collect_features and data is not None:
            if self.with_edge:
                self.dist_edge_feature = build_fused_dist_feature(
                    data.num_partitions,
                    data.partition_idx,
                    data.edge_features,
                    data.edge_packed_features,
                    data.edge_feat_pb,
                    self.rpc_router,
                    self.device,
                )

    def _init_glt_sampler(
        self,
        data: DistDataset,
        num_neighbors: Optional[NumNeighbors] = None,
        with_edge: bool = False,
        with_neg: bool = False,
        with_weight: bool = False,
        edge_dir: Literal["in", "out"] = "out",
        collect_features: bool = False,
        channel: Optional[ChannelBase] = None,
        use_all2all: bool = False,
        concurrency: int = 1,
        device: Optional[torch.device] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Set up GLT's sampler state, building ``self.sampler`` as a ``_GlobalIdNeighborSampler``.

        Copied from ``graphlearn_torch/distributed/dist_neighbor_sampler.py``,
        ``DistNeighborSampler.__init__`` (GLT 0.2.4):
        https://github.com/alibaba/graphlearn-for-pytorch/blob/88ff111ac0d9e45c6c9d2d18cfc5883dca07e9f9/graphlearn_torch/python/distributed/dist_neighbor_sampler.py#L120-L216

        GLT's constructor builds a ``NeighborSampler`` and hands that object to the RPC callees
        that serve other ranks' requests in the same call, so a subclass cannot be passed in.
        Two lines differ from GLT:

        - ``self.sampler`` is a ``_GlobalIdNeighborSampler``, so this rank's own sampling and the
          requests other ranks send it both translate seeds to local rows.
        - The final ``super().__init__`` call names GLT's base, ``ConcurrentEventLoop``, because
          ``super()`` here resolves to GLT's ``DistNeighborSampler``.

        The callees are registered in GLT's order; callee ids must match on every rank.

        Args:
            data: The graph and feature data with partition info.
            num_neighbors: The number of neighbors to sample on each hop.
            with_edge: Whether to sample with edge ids.
            with_neg: Whether to do negative sampling.
            with_weight: Whether to sample by edge weight.
            edge_dir: The edge direction to sample along, ``"in"`` or ``"out"``.
            collect_features: Whether to build GLT's feature lookups for sampled results.
            channel: The channel to send sampled results to, or ``None`` to return them.
            use_all2all: Whether to use all2all to collect cross-node features.
            concurrency: The max number of seed batches sampled at once.
            device: The device to sample on, or ``None`` for GLT's default.
            seed: The random seed for the sampler, or ``None`` to leave it unset.

        Raises:
            ValueError: If ``data`` is not a GLT ``DistDataset``.
        """
        self.data = data
        self.use_all2all = use_all2all
        self.num_neighbors = num_neighbors
        self.max_input_size = 0
        self.with_edge = with_edge
        self.with_neg = with_neg
        self.with_weight = with_weight
        self.edge_dir = edge_dir
        self.collect_features = collect_features
        self.channel = channel
        self.concurrency = concurrency
        self.device = get_available_device(device)
        self.seed = seed

        if isinstance(data, DistDataset):
            partition2workers = rpc_sync_data_partitions(
                num_data_partitions=self.data.num_partitions,
                current_partition_idx=self.data.partition_idx,
            )
            self.rpc_router = RpcDataPartitionRouter(partition2workers)

            self.dist_graph = DistGraph(
                data.num_partitions,
                data.partition_idx,
                data.graph,
                data.node_pb,
                data.edge_pb,
            )

            self.dist_node_feature = None
            self.dist_edge_feature = None
            if self.collect_features:
                if data.node_features is not None:
                    self.dist_node_feature = DistFeature(
                        data.num_partitions,
                        data.partition_idx,
                        data.node_features,
                        data.node_feat_pb,
                        local_only=False,
                        rpc_router=self.rpc_router,
                        device=self.device,
                    )
                if self.with_edge and data.edge_features is not None:
                    self.dist_edge_feature = DistFeature(
                        data.num_partitions,
                        data.partition_idx,
                        data.edge_features,
                        data.edge_feat_pb,
                        local_only=False,
                        rpc_router=self.rpc_router,
                        device=self.device,
                    )
            # dist_node_labels should is initialized as a DistFeature object in the v6d case
            self.dist_node_labels = self.data.node_labels
            if self.dist_graph.data_cls == "homo":
                if self.dist_node_labels is not None and not isinstance(
                    self.dist_node_labels, torch.Tensor
                ):
                    self.dist_node_labels = DistFeature(
                        self.data.num_partitions,
                        self.data.partition_idx,
                        self.dist_node_labels,
                        self.data.node_feat_pb,
                        local_only=False,
                        rpc_router=self.rpc_router,
                        device=self.device,
                    )
            else:
                assert self.dist_node_labels is None or isinstance(
                    self.dist_node_labels, Dict
                )
                if self.dist_node_labels is not None and all(
                    isinstance(value, Feature)
                    for value in self.dist_node_labels.values()
                ):
                    self.dist_node_labels = DistFeature(
                        self.data.num_partitions,
                        self.data.partition_idx,
                        self.data.node_labels,
                        self.data.node_feat_pb,
                        local_only=False,
                        rpc_router=self.rpc_router,
                        device=self.device,
                    )
        else:
            raise ValueError(
                f"'{self.__class__.__name__}': found invalid input "
                f"data type '{type(data)}'"
            )

        self.sampler = _GlobalIdNeighborSampler(
            self.dist_graph.local_graph,
            self.num_neighbors,
            self.device,
            self.with_edge,
            self.with_neg,
            self.with_weight,
            self.edge_dir,
            seed=self.seed,
            is_range_partitioned_compact=_is_range_partitioned_compact(data),
        )
        self.inducer_pool = queue.Queue(maxsize=self.concurrency)

        # rpc register
        rpc_sample_callee = RpcSamplingCallee(self.sampler, self.device)
        self.rpc_sample_callee_id = rpc_register(rpc_sample_callee)
        # GiGL: serve local and remote one-hop lookups with the native neighbor lookup unless turned off. If any rank
        # cannot serve it, every rank raises.
        # How registration, local reads and remote reads fit together: gigl/distributed/utils/native_neighbor_lookup.py.
        self._native_neighbor_lookup = False
        if resolve_native_neighbor_lookup():
            self._enable_native_neighbor_lookup_on_all_ranks()
            self._native_neighbor_lookup = True
        rpc_subgraph_callee = RpcSubGraphCallee(self.sampler, self.device)
        self.rpc_subgraph_callee_id = rpc_register(rpc_subgraph_callee)
        # Registered after the GLT callees, on every rank in the same order, whether or not it is used, so a rank
        # serves merged requests whatever its own ``merge_edge_type_rpcs`` setting is.
        self.rpc_multi_etype_callee_id = rpc_register(
            _RpcMultiEdgeTypeSamplingCallee(rpc_sample_callee)
        )

        if self.dist_graph.data_cls == "hetero":
            self.num_neighbors = self.sampler.num_neighbors
            self.num_hops = self.sampler.num_hops
            self.edge_types = self.sampler.edge_types

        ConcurrentEventLoop.__init__(self, self.concurrency)
        self._loop.call_soon_threadsafe(ensure_device, self.device)

    def _prepare_sample_loop_inputs(
        self,
        inputs: NodeSamplerInput,
    ) -> SampleLoopInputs:
        """Prepare inputs for the sampling loop.

        Handles both standard NodeSamplerInput and ABLPNodeSamplerInput.
        For ABLP inputs, adds supervision nodes to the sampling seeds and
        builds label metadata.

        Args:
            inputs: Either a NodeSamplerInput or ABLPNodeSamplerInput.

        Returns:
            SampleLoopInputs containing the nodes to sample from and any
            metadata related to the task (e.g., label tensors for ABLP).
        """
        input_seeds = inputs.node.to(self.device)
        input_type = inputs.input_type

        if isinstance(inputs, ABLPNodeSamplerInput):
            return self._prepare_ablp_inputs(inputs, input_seeds, input_type)

        # For homogeneous graphs (input_type is None), return tensor directly.
        # For heterogeneous graphs, return dict mapping node type to tensor.
        if input_type is None:
            return SampleLoopInputs(
                nodes_to_sample=input_seeds,
                metadata={},
            )
        return SampleLoopInputs(
            nodes_to_sample={input_type: input_seeds},
            metadata={},
        )

    def _prepare_ablp_inputs(
        self,
        inputs: ABLPNodeSamplerInput,
        input_seeds: Int64[torch.Tensor, "{inputs.node.shape[0]}"],
        input_type: NodeType,
    ) -> SampleLoopInputs:
        """Prepare ABLP inputs with supervision nodes and label metadata.

        Args:
            inputs: The ABLPNodeSamplerInput containing label information.
            input_seeds: The anchor node seeds (already moved to device).
            input_type: The node type of the anchor seeds.

        Returns:
            SampleLoopInputs with supervision nodes included in nodes_to_sample
            and label tensors in metadata.
        """
        # Since GLT swaps src/dst for edge_dir = "out",
        # and GiGL assumes that supervision edge types are always
        # (anchor_node_type, to, supervision_node_type),
        # we need to index into supervision edge types accordingly.
        label_edge_index = 0 if self.edge_dir == "in" else 2

        # Build metadata and input nodes from positive/negative labels.
        # We need to sample from the supervision nodes as well, and ensure
        # that we are sampling from the correct node type.
        metadata: dict[str, torch.Tensor] = {}
        input_seeds_builder: dict[Union[str, NodeType], list[torch.Tensor]] = (
            defaultdict(list)
        )
        input_seeds_builder[input_type].append(input_seeds)

        for edge_type, label_tensor in inputs.positive_label_by_edge_types.items():
            filtered_label_tensor = label_tensor[label_tensor != PADDING_NODE].to(
                self.device
            )
            input_seeds_builder[edge_type[label_edge_index]].append(
                filtered_label_tensor
            )
            # Update the metadata per positive label edge type.
            # We do this because GLT only supports dict[str, torch.Tensor] for metadata.
            metadata[f"{POSITIVE_LABEL_METADATA_KEY}{str(tuple(edge_type))}"] = (
                label_tensor
            )

        for edge_type, label_tensor in inputs.negative_label_by_edge_types.items():
            filtered_label_tensor = label_tensor[label_tensor != PADDING_NODE].to(
                self.device
            )
            input_seeds_builder[edge_type[label_edge_index]].append(
                filtered_label_tensor
            )
            # Update the metadata per negative label edge type.
            # We do this because GLT only supports dict[str, torch.Tensor] for metadata.
            metadata[f"{NEGATIVE_LABEL_METADATA_KEY}{str(tuple(edge_type))}"] = (
                label_tensor
            )

        nodes_to_sample: dict[Union[str, NodeType], torch.Tensor] = {
            # Keep first-occurrence order so anchor seeds remain at the front of
            # their node type; graph-transformer paths rely on that convention.
            node_type: _stable_unique_preserve_order(
                torch.cat(seeds, dim=0).to(self.device)
            )
            for node_type, seeds in input_seeds_builder.items()
        }

        return SampleLoopInputs(
            nodes_to_sample=nodes_to_sample,
            metadata=metadata,
        )

    async def _send_adapter(
        self,
        async_func,
        *args,
        **kwargs,
    ) -> Optional[SampleMessage]:
        """Override GLT's ``_send_adapter`` to call ``_collate_fn`` (corrected spelling).

        GLT's original calls ``self._colloate_fn`` (typo). This override is the
        only place in GiGL that references the typo — everything else uses
        ``_collate_fn``.

        Copied from ``graphlearn_torch.distributed.DistNeighborSampler._send_adapter``
        (GLT 0.2.4) with the single change of ``_colloate_fn`` → ``_collate_fn``.

        Additionally, any exception raised while sampling or collating is caught
        and surfaced instead of swallowed. GLT's ``ConcurrentEventLoop`` logs a
        failed coroutine as a one-line ``str(e)`` and drops the batch, so the
        channel never receives a message and the loader hangs forever. Here we
        log the full traceback and forward a one-time poison-pill ``SampleMessage``
        (in channel mode) so the consumer raises promptly, or re-raise (in
        channel-less mode, where GLT's ``run_task`` / torch RPC propagates it).

        Lines marked ``# GiGL:`` differ from GLT 0.2.4; everything else is copied.
        """
        # GiGL: the try/except surfaces failures instead of hanging the loader. GLT has no error handling here.
        try:
            sampler_output = await async_func(*args, **kwargs)
            # GiGL: GLT calls the misspelled _colloate_fn here.
            res = await self._collate_fn(sampler_output)
        except Exception:
            logger.exception(
                "Sampling coroutine failed; forwarding error to the loader."
            )
            if self.channel is not None:
                # Send at most one poison pill per sampler instance. The consumer
                # raises on the first pill anyway, and ``ShmChannel.send`` blocks;
                # a failure storm into a bounded channel that nobody drains would
                # wedge the sampler-side event loop.
                if not self._sampling_error_sent:
                    self._sampling_error_sent = True
                    self.channel.send(
                        {
                            SAMPLING_ERROR_KEY: encode_sampling_error(
                                traceback.format_exc()
                            )
                        }
                    )
                return None
            raise  # channel-less mode: propagates via run_task / torch RPC
        if self.channel is None:
            return res
        self.channel.send(res)
        return None

    async def _collate_fn(
        self,
        output: Union[SamplerOutput, HeteroSamplerOutput],
    ) -> SampleMessage:
        """Collect labels and features for the sampled subgraph into a SampleMessage.

        Copied from ``graphlearn_torch.distributed.DistNeighborSampler._colloate_fn``
        (GLT 0.2.4).  The method name preserves GLT's original typo so that this
        override is matched correctly at runtime.

        Labels are fetched in the same fused request as the node features, so a batch makes one request per partition
        per node type. GLT writes ``nlabels.T[0]``, which silently discards all label columns beyond the first and
        breaks multi-label node classification. This override writes the full ``nlabels`` tensor, squeezed to 1-D only
        when there is a single label column.

        This method also issues all independent ``async_get`` requests before
        awaiting them, so node and edge fetches can overlap.

        Features come from the fused lookups, one request per partition per type.
        A type that has features always gets ``nfeats`` / ``efeats``, which have zero
        columns if the type has only a packed sidecar. Its packed sidecar rows go to
        the ``#META.node_packed_features`` / ``#META.edge_packed_features`` keys, and only
        for types that have a sidecar.

        # TODO (mkolodner-sc): Now that GiGL owns this method, investigate whether
        # post-processing steps in DistNeighborLoader._collate_fn can be folded in
        # here and simplified — e.g. set_missing_features (populating empty tensors
        # for node/edge features not fanned out to) and extract_metadata (stripping
        # #META. keys before to_hetero_data to work around a GLT bug where those
        # keys are misinterpreted as edge types).

        Lines marked ``# GiGL:`` differ from GLT 0.2.4; everything else is copied.

        Args:
            output: The ``SamplerOutput`` or ``HeteroSamplerOutput`` returned by
                ``_sample_from_nodes``.

        Returns:
            A ``SampleMessage`` (``dict[str, torch.Tensor]``) ready to be sent
            over the sampling channel or returned directly to the loader.
        """
        result_map: SampleMessage = {}
        is_hetero = self.dist_graph.data_cls == "hetero"
        result_map["#IS_HETERO"] = torch.LongTensor([int(is_hetero)])
        if isinstance(output.metadata, dict):
            for k, v in output.metadata.items():
                result_map[f"#META.{k}"] = v

        # GiGL: futs, node_label_keys, packed_keys and request_features issue the lookups together.
        # GLT awaits each inline.
        futs: dict[str, asyncio.Future[torch.Tensor]] = {}
        # Result key of each fused lookup's raw matrix -> result key of its node label rows, for lookups that return
        # node labels.
        node_label_keys: dict[str, str] = {}
        # Result key of each fused lookup's raw matrix -> result key of its packed sidecar rows.
        packed_keys: dict[str, str] = {}

        def request_features(
            feature: FusedDistFeature,
            ids: torch.Tensor,
            entity_type: Optional[Union[NodeType, EdgeType]],
            raw_key: str,
            packed_key: str,
            node_labels_key: Optional[str] = None,
        ) -> None:
            futs[raw_key] = wrap_torch_future(
                feature.async_get(ids.to(torch.long), entity_type)
            )
            packed_keys[raw_key] = packed_key
            if node_labels_key is not None:
                node_label_keys[raw_key] = node_labels_key

        if is_hetero:
            for ntype, nodes in output.node.items():
                result_map[f"{as_str(ntype)}.ids"] = nodes
                if output.num_sampled_nodes is not None:
                    if ntype in output.num_sampled_nodes:
                        result_map[f"{as_str(ntype)}.num_sampled_nodes"] = torch.tensor(
                            output.num_sampled_nodes[ntype], device=self.device
                        )
            for etype, rows in output.row.items():
                etype_str = as_str(etype)
                result_map[f"{etype_str}.rows"] = rows
                result_map[f"{etype_str}.cols"] = output.col[etype]
                if self.with_edge:
                    result_map[f"{etype_str}.eids"] = output.edge[etype]
                if output.num_sampled_edges is not None:
                    if etype in output.num_sampled_edges:
                        result_map[f"{etype_str}.num_sampled_edges"] = torch.tensor(
                            output.num_sampled_edges[etype], device=self.device
                        )
            input_type = output.input_type
            assert input_type is not None
            # GiGL: node labels ride in the fused node lookup below. GLT fetches them with a separate await.
            # GiGL: node features only for types with local features, through request_features. GLT's use_all2all
            # branch is dropped.
            if self.dist_node_feature is not None:
                for ntype, nodes in output.node.items():
                    if ntype in self.dist_node_feature.local_feature:
                        # Batches carry labels for the seed node type only. A fused row always includes the type's
                        # label bytes, so a non-seed type with labels but no features is not requested at all.
                        node_labels_key = None
                        if ntype == input_type:
                            node_labels_key = f"{as_str(ntype)}.nlabels"
                        elif not self.dist_node_feature.local_feature[
                            ntype
                        ].has_features:
                            continue
                        request_features(
                            self.dist_node_feature,
                            nodes,
                            ntype,
                            f"{as_str(ntype)}.nfeats",
                            f"#META.{NODE_PACKED_FEATURES_METADATA_KEY}.{as_str(ntype)}",
                            node_labels_key,
                        )
            # GiGL: edge features only for types with local features, through request_features. The packed sidecar
            # metadata is keyed by the output edge type.
            if self.dist_edge_feature is not None:
                for etype in self.edge_types:
                    if etype not in self.dist_edge_feature.local_feature:
                        continue
                    result_edge_type = (
                        reverse_edge_type(etype) if self.edge_dir == "in" else etype
                    )
                    eids = result_map.get(f"{as_str(result_edge_type)}.eids")
                    if eids is None:
                        continue
                    # GLT maps wire edge types to output stores during collation.
                    # Metadata bypasses that mapping, so key it by the output store.
                    output_edge_type = (
                        reverse_edge_type(etype) if self.edge_dir == "out" else etype
                    )
                    request_features(
                        self.dist_edge_feature,
                        eids,
                        etype,
                        f"{as_str(result_edge_type)}.efeats",
                        f"#META.{EDGE_PACKED_FEATURES_METADATA_KEY}.{output_edge_type}",
                    )
            if output.batch is not None:
                for ntype, batch in output.batch.items():
                    result_map[f"{as_str(ntype)}.batch"] = batch
        else:
            result_map["ids"] = output.node
            result_map["rows"] = output.row
            result_map["cols"] = output.col
            if output.num_sampled_nodes is not None:
                result_map["num_sampled_nodes"] = torch.tensor(
                    output.num_sampled_nodes, device=self.device
                )
                result_map["num_sampled_edges"] = torch.tensor(
                    output.num_sampled_edges, device=self.device
                )
            if self.with_edge:
                result_map["eids"] = output.edge
            # GiGL: homogeneous node labels, node features and edge features go through request_features.
            if self.dist_node_feature is not None:
                request_features(
                    self.dist_node_feature,
                    output.node,
                    None,
                    "nfeats",
                    f"#META.{NODE_PACKED_FEATURES_METADATA_KEY}",
                    "nlabels",
                )
            if self.dist_edge_feature is not None:
                request_features(
                    self.dist_edge_feature,
                    result_map["eids"],
                    None,
                    "efeats",
                    f"#META.{EDGE_PACKED_FEATURES_METADATA_KEY}",
                )
            if output.batch is not None:
                result_map["batch"] = output.batch

        # GiGL: one gather over all requests. Packed sidecar rows go to their #META. keys.
        values = await asyncio.gather(*futs.values())
        for result_key, value in zip(futs, values):
            value, packed, node_labels = value
            if packed is not None:
                result_map[packed_keys[result_key]] = packed
            if node_labels is not None and result_key in node_label_keys:
                # The fused lookup always returns [N, K]. We collapse K=1 to 1-D
                # [N] to match GLT's convention and what downstream code
                # (e.g. CrossEntropyLoss) expects for data.y. Multi-label
                # (K>1) keeps the full 2-D matrix.
                # TODO (mkolodner-sc): Consider investigating always returning
                # 2-D — this may be a breaking change for single-label
                # training pipelines (e.g. CrossEntropyLoss expects 1-D data.y).
                # GiGL: GLT always takes nlabels.T[0], which drops every label column after the first.
                if node_labels.shape[1] == 1:
                    node_labels = node_labels.T[0]
                result_map[node_label_keys[result_key]] = node_labels
            if value.shape[1] > 0 or packed is not None:
                result_map[result_key] = value

        return result_map

    def _group_hop_srcs_by_partition(
        self,
        srcs: Int64[torch.Tensor, "num_srcs"],
        orders: Int64[torch.Tensor, "num_srcs"],
        partition_ids: Integer[torch.Tensor, "num_srcs"],
        node_pb: object,
    ) -> Iterator[
        tuple[
            int,
            Int64[torch.Tensor, "_num_selected"],
            Int64[torch.Tensor, "_num_selected"],
        ]
    ]:
        """Yields ``(partition, ids, positions)`` of each partition that owns some of ``srcs``.

        Partitions come in order starting at this process's own partition. With GLT's default ``id_select``, one
        stable sort routes all partitions. A custom ``id_select`` selects the ids of each partition from a mask,
        as GLT does.

        Args:
            srcs: Source node ids of the hop.
            orders: Positions of ``srcs``, ``arange(len(srcs))``.
            partition_ids: Owning partition of each source node.
            node_pb: Node partition book, passed to a custom ``id_select``.

        Returns:
            An iterator over the partitions that own at least one source node. ``positions`` are the indices of
            the partition's ids in ``srcs``.
        """
        num_partitions: int = self.data.num_partitions
        if self.data.id_select is default_id_select:
            ids_by_partition, index_by_partition = group_by_partition(
                srcs, partition_ids, num_partitions
            )
            for i in range(num_partitions):
                pidx = (self.data.partition_idx + i) % num_partitions
                if ids_by_partition[pidx].shape[0] > 0:
                    yield pidx, ids_by_partition[pidx], index_by_partition[pidx]
            return
        for i in range(num_partitions):
            pidx = (self.data.partition_idx + i) % num_partitions
            p_mask = partition_ids == pidx
            p_ids = self.data.id_select(srcs, p_mask, node_pb)
            if p_ids.shape[0] > 0:
                yield pidx, p_ids, torch.masked_select(orders, p_mask)

    def _enable_native_neighbor_lookup_on_all_ranks(self) -> None:
        """Registers this partition's CSR for native neighbor lookups, and raises on every rank if any rank cannot.

        Each rank registers its own CSR, then sends its status (``None``, or the reason it cannot register) with one
        ``all_gather`` over the sampling RPC group. If any rank sent a reason, every rank raises one ``RuntimeError``
        that names each failed rank and its reason. There is no fallback to GLT's Python callee; to run without the
        native lookup, set ``GIGL_NATIVE_NEIGHBOR_LOOKUP=off``.

        A rank never raises before the ``all_gather``, because GLT's ``all_gather`` waits with no timeout and the other
        ranks would hang.
        The ``all_gather`` also orders every rank's registration before any rank's first request.

        This runs once per sampler, from ``__init__``, right after ``rpc_register`` of the sampling callee.
        In colocated mode that is once per sampling worker process per loader.
        In graph-store mode it is once per registered channel, because each ``REGISTER_INPUT`` builds a new sampler in
        the long-lived worker process (the ``create_dist_sampler`` call in ``_handle_command``,
        ``gigl/distributed/graph_store/shared_dist_sampling_producer.py:716``).

        It is a collective: every process in the sampling RPC group must call it in the same order, like
        ``rpc_register``.
        It is never on the per-batch path.

        Example:
            With 4 ranks, if rank 2 uses weighted sampling, all 4 ranks raise a ``RuntimeError`` that names rank 2 and
            "weighted sampling is on".

        Raises:
            RuntimeError: If any rank cannot register its CSR, or if a process in the group has
                ``GIGL_NATIVE_NEIGHBOR_LOOKUP`` set differently.
        """
        failure_reason = register_partition_csr(
            self.rpc_sample_callee_id,
            self.dist_graph.local_graph,
            with_edge=self.with_edge,
            with_weight=self.with_weight,
            device=self.device,
            seed=self.seed,
        )
        # Tagged, so a process with the flag off (whose next collective is ``rpc_register``) fails loudly here.
        gathered = all_gather((_NATIVE_NEIGHBOR_LOOKUP_GATHER_TAG, failure_reason))
        for worker_name, value in gathered.items():
            if not (
                isinstance(value, tuple)
                and value[0] == _NATIVE_NEIGHBOR_LOOKUP_GATHER_TAG
            ):
                raise RuntimeError(
                    f"{NATIVE_NEIGHBOR_LOOKUP_ENV} must be set identically on every process; {worker_name} sent "
                    f"{value!r} to the native neighbor lookup all-ranks check"
                )
        failures: list[str] = []
        for worker_name, value in gathered.items():
            if value[1] is not None:
                failures.append(f"{worker_name}: {value[1]}")
        if failures:
            raise RuntimeError(
                f"The native neighbor lookup cannot be used for sampler {self.rpc_sample_callee_id}; "
                f"failed ranks and reasons: {'; '.join(failures)}. "
                f"Set {NATIVE_NEIGHBOR_LOOKUP_ENV}=off to run without it."
            )

    def _hop_src_ntype(self, etype: Optional[EdgeType]) -> Optional[NodeType]:
        """The node type of a hop's source nodes: the edge type's anchor end for ``edge_dir``, ``None`` if homogeneous."""
        # GiGL: src_ntype starts as None. GLT leaves it unbound when edge_dir is neither "out" nor "in".
        src_ntype: Optional[NodeType] = None
        if etype is not None:
            if self.edge_dir == "out":
                src_ntype = etype[0]
            elif self.edge_dir == "in":
                src_ntype = etype[-1]
        return src_ntype

    def _local_one_hop(
        self,
        ids: Int64[torch.Tensor, "num_ids"],
        num_nbr: int,
        etype: Optional[EdgeType],
    ) -> NeighborOutput:
        """Samples one hop for nodes this partition owns.

        With the native neighbor lookup on, this is ``lookup_local``, the same C++ kernel remote requests run, so one
        hop uses one kernel and one random stream. With it off, this is ``self.sampler.sample_one_hop``.
        """
        if self._native_neighbor_lookup:
            return lookup_local(self.rpc_sample_callee_id, etype, ids, num_nbr)
        return self.sampler.sample_one_hop(ids, num_nbr, etype)

    def _reply_neighbor_bound(
        self,
        ids: Int64[torch.Tensor, "num_ids"],
        num_nbr: int,
        etype: Optional[EdgeType],
    ) -> Optional[int]:
        """An upper bound on the neighbors a one-hop reply for ``ids`` holds, or ``None`` if there is none.

        ``_sample_one_hop_multi_etype`` uses it to size merged requests. This default knows only the fan-out, so it
        charges every id ``num_nbr`` neighbors, and a negative ``num_nbr`` (all neighbors) has no bound. Samplers
        that know node degrees override it with a tighter bound.

        Args:
            ids: The ids of the request.
            num_nbr: Requested neighbors per id; negative means all.
            etype: The edge type of the request, or ``None`` on a homogeneous graph.

        Returns:
            The bound, or ``None``.
        """
        if num_nbr < 0:
            return None
        return ids.numel() * num_nbr

    async def _sample_one_hop(
        self,
        srcs: Int64[torch.Tensor, "num_srcs"],
        num_nbr: int,
        etype: Optional[EdgeType],
    ) -> NeighborOutput:
        """Samples one hop of neighbors for ``srcs`` across all partitions.

        This is ``graphlearn_torch.distributed.DistNeighborSampler._sample_one_hop`` (GLT 0.2.4) with the
        per-partition mask loop replaced by ``_group_hop_srcs_by_partition``. A unit test hashes GLT's source so that
        a change to it is noticed.

        Lines marked ``# GiGL:`` differ from GLT 0.2.4; everything else is copied.

        ``_sample_one_hop_multi_etype`` runs the same routing, local call and stitching for several edge types at once;
        keep the two in sync. They share ``_hop_src_ntype`` and ``_local_one_hop``.

        With the native neighbor lookup on, local and remote nodes go through the same C++ kernel, so one hop uses
        one kernel and one random stream. The local lookup is a torch operator call, which releases the interpreter
        lock. With it off, local nodes use ``self.sampler.sample_one_hop`` and remote nodes use GLT's Python callee.

        Args:
            srcs: Source node ids for this hop.
            num_nbr: Requested neighbors per source node.
            etype: Edge type to sample along, or ``None`` for homogeneous graphs.

        Returns:
            The sampled neighbors of ``srcs`` in input order. As in GLT, an empty ``int64`` tensor stands in
            when no partition owns any of ``srcs``.
        """
        device: torch.device = self.device
        # GiGL: no redundant ``srcs is not None`` check; GLT repeats it right after srcs.to(device).
        srcs = srcs.to(device)
        if self.data.graph_caching:
            nbr_out: Optional[NeighborOutput] = None
            if srcs.numel() > 0:
                # GiGL: with the native lookup on, local nodes use the same C++ kernel as remote ones.
                nbr_out = self._local_one_hop(srcs, num_nbr, etype)
            return nbr_out  # type: ignore[return-value]

        orders: Int64[torch.Tensor, "num_srcs"] = torch.arange(
            srcs.size(0), dtype=torch.long, device=device
        )
        # GiGL: src_ntype is resolved by a helper shared with _sample_one_hop_multi_etype.
        src_ntype = self._hop_src_ntype(etype)
        partition_ids: Integer[torch.Tensor, "num_srcs"] = (
            self.dist_graph.get_node_partitions(srcs, src_ntype).to(device)
        )
        # GiGL: resolve the node partition book once, not once per partition.
        node_pb = self.dist_graph.node_pb
        if isinstance(node_pb, dict):
            node_pb = node_pb[src_ntype]
        partition_results: list[PartialNeighborOutput] = []
        remote_orders_list: list[Int64[torch.Tensor, "_num_selected"]] = []
        # GLT's futures resolve to ``NeighborOutput``; native ones to the tuple of its fields.
        futs: list[
            Union[
                torch.futures.Future[NeighborOutput],
                torch.futures.Future[NativeLookupReply],
            ]
        ] = []
        # GiGL: one grouped routing call replaces GLT's per-partition mask loop.
        for pidx, p_ids, p_orders in self._group_hop_srcs_by_partition(
            srcs, orders, partition_ids, node_pb
        ):
            if pidx == self.data.partition_idx:
                # GiGL: with the native lookup on, local nodes use the same C++ kernel as remote ones.
                p_nbr_out = self._local_one_hop(p_ids, num_nbr, etype)
                partition_results.append(PartialNeighborOutput(p_orders, p_nbr_out))
            else:
                remote_orders_list.append(p_orders)
                to_worker = self.rpc_router.get_to_worker(pidx)
                # GiGL: a native request is served without the interpreter lock.
                if self._native_neighbor_lookup:
                    futs.append(
                        lookup_remote(
                            to_worker,
                            self.rpc_sample_callee_id,
                            etype,
                            p_ids.cpu(),
                            num_nbr,
                        )
                    )
                else:
                    futs.append(
                        rpc_request_async(
                            to_worker,
                            self.rpc_sample_callee_id,
                            args=(p_ids.cpu(), num_nbr, etype),
                        )
                    )
        if len(remote_orders_list) == 0:
            if len(partition_results) > 0:
                return partition_results[0].output
            return torch.tensor([], device=device, dtype=torch.int64)  # type: ignore[return-value]
        # GiGL: GLT's ``if not len(futs) == 0`` guard is dropped; it is always true here.
        res_fut_list: list[
            Union[
                torch.futures.Future[NeighborOutput],
                torch.futures.Future[NativeLookupReply],
            ]
        ] = await wrap_torch_future(torch.futures.collect_all(futs))
        for i, res_fut in enumerate(res_fut_list):
            reply = res_fut.wait()
            # GiGL: a native reply is the tuple of ``NeighborOutput``'s fields; GLT's callee returns a
            # ``NeighborOutput``.
            if self._native_neighbor_lookup:
                reply = NeighborOutput(*reply)
            partition_results.append(
                PartialNeighborOutput(
                    index=remote_orders_list[i], output=reply.to(device)
                )
            )
        return self._stitch_sample_results(srcs, partition_results)

    async def _sample_one_hop_multi_etype(
        self,
        srcs_by_etype: dict[Optional[EdgeType], Int64[torch.Tensor, "num_srcs"]],
        num_nbr: int,
        max_rpc_bytes: int = DEFAULT_MERGE_EDGE_TYPE_RPC_MAX_BYTES,
    ) -> dict[Optional[EdgeType], NeighborOutput]:
        """Samples one hop for several edge types with one RPC per remote partition.

        Equivalent to running ``_sample_one_hop(srcs, num_nbr, etype)`` for every entry: routing, the local
        call, the per-edge-type server calls and the stitching are the same, and each edge type's partial
        results are stitched in the same order (own partition first, then remote partitions in routing order).
        Only the transport differs: a remote partition gets one request holding the ids of every edge type
        that routes to it, instead of one request per edge type.

        When the estimated request or response of that request would exceed ``max_rpc_bytes``, the partition's edge
        types are split, in order, into several requests (see ``_split_requests_by_byte_budget``). The response
        estimate comes from ``_reply_neighbor_bound``.

        Every edge type is routed first and every remote request is sent before any local lookup runs, so the remote
        partitions work while this one serves its own nodes.

        With the native neighbor lookup on, local nodes use ``lookup_local`` and a remote request is the TorchScript
        function behind ``lookup_remote_multi``, as in ``_sample_one_hop``. Otherwise local nodes use
        ``self.sampler.sample_one_hop`` and a remote request is the Python callee ``_RpcMultiEdgeTypeSamplingCallee``.

        Args:
            srcs_by_etype: Source node ids per edge type.
            num_nbr: Requested neighbors per source node.
            max_rpc_bytes: Byte budget of one request and of one response.

        Returns:
            The ``NeighborOutput`` of each edge type, keyed like ``srcs_by_etype``. As in ``_sample_one_hop``, an
            empty ``int64`` tensor stands in for an edge type when no partition owns any of its sources.
        """
        if self.data.graph_caching or len(srcs_by_etype) <= 1:
            etypes = list(srcs_by_etype)
            outputs = await asyncio.gather(
                *[
                    self._sample_one_hop(srcs_by_etype[etype], num_nbr, etype)
                    for etype in etypes
                ]
            )
            return dict(zip(etypes, outputs))

        device: torch.device = self.device
        node_pb_all = self.dist_graph.node_pb
        srcs_by_etype_on_device: dict[Optional[EdgeType], torch.Tensor] = {}
        # The (edge type, ids, orders) of each local lookup, run after the remote requests are sent.
        local_requests: list[tuple[Optional[EdgeType], torch.Tensor, torch.Tensor]] = []
        # Per edge type, the remote (partition, orders) pairs in routing order.
        remote_routes: dict[Optional[EdgeType], list[tuple[int, torch.Tensor]]] = {}
        # Per remote partition, the (edge type, ids) requests in edge type order.
        requests_by_partition: dict[
            int, list[tuple[Optional[EdgeType], torch.Tensor]]
        ] = {}
        for etype, raw_srcs in srcs_by_etype.items():
            srcs = raw_srcs.to(device)
            srcs_by_etype_on_device[etype] = srcs
            remote_routes[etype] = []
            src_ntype = self._hop_src_ntype(etype)
            orders = torch.arange(srcs.size(0), dtype=torch.long, device=device)
            partition_ids = self.dist_graph.get_node_partitions(srcs, src_ntype).to(
                device
            )
            node_pb = node_pb_all
            if isinstance(node_pb_all, dict):
                node_pb = node_pb_all[src_ntype]
            for pidx, p_ids, p_orders in self._group_hop_srcs_by_partition(
                srcs, orders, partition_ids, node_pb
            ):
                if pidx == self.data.partition_idx:
                    local_requests.append((etype, p_ids, p_orders))
                else:
                    remote_routes[etype].append((pidx, p_orders))
                    requests_by_partition.setdefault(pidx, []).append(
                        (etype, p_ids.cpu())
                    )

        # One RPC per (partition, group); each entry keeps the requests it carries.
        rpc_requests: list[
            tuple[int, list[tuple[Optional[EdgeType], torch.Tensor]]]
        ] = []
        for pidx, requests in requests_by_partition.items():
            request_sizes: list[int] = []
            reply_neighbor_bounds: list[Optional[int]] = []
            for etype, ids in requests:
                request_sizes.append(ids.numel())
                reply_neighbor_bounds.append(
                    self._reply_neighbor_bound(ids, num_nbr, etype)
                )
            groups = _split_requests_by_byte_budget(
                request_sizes, reply_neighbor_bounds, self.with_edge, max_rpc_bytes
            )
            if len(groups) > 1:
                logger.debug(
                    f"Merged one-hop request to partition {pidx} split into {len(groups)} RPCs for "
                    f"{len(requests)} edge types under a budget of {max_rpc_bytes} bytes."
                )
            for group in groups:
                rpc_requests.append((pidx, [requests[index] for index in group]))

        # GLT's callee replies with ``NeighborOutput``s; the native lookup with the tuples of their fields.
        futs: list[
            Union[
                torch.futures.Future[list[NeighborOutput]],
                torch.futures.Future[list[NativeLookupReply]],
            ]
        ] = []
        for pidx, requests in rpc_requests:
            to_worker = self.rpc_router.get_to_worker(pidx)
            etypes = [etype for etype, _ in requests]
            ids_per_etype = [ids for _, ids in requests]
            # GiGL: a native request is served without the interpreter lock, one lookup per edge type.
            if self._native_neighbor_lookup:
                futs.append(
                    lookup_remote_multi(
                        to_worker,
                        self.rpc_sample_callee_id,
                        etypes,
                        ids_per_etype,
                        num_nbr,
                    )
                )
            else:
                futs.append(
                    rpc_request_async(
                        to_worker,
                        self.rpc_multi_etype_callee_id,
                        args=(ids_per_etype, num_nbr, etypes),
                    )
                )

        # The local lookups run while the remote requests are in flight.
        local_results: dict[Optional[EdgeType], list[PartialNeighborOutput]] = (
            defaultdict(list)
        )
        for etype, p_ids, p_orders in local_requests:
            local_results[etype].append(
                PartialNeighborOutput(
                    p_orders, self._local_one_hop(p_ids, num_nbr, etype)
                )
            )

        remote_outputs: dict[tuple[int, Optional[EdgeType]], NeighborOutput] = {}
        if futs:
            res_fut_list = await wrap_torch_future(torch.futures.collect_all(futs))
            for (pidx, requests), res_fut in zip(rpc_requests, res_fut_list):
                # ``wait`` re-raises a failed remote call, so a failure surfaces here instead of hanging.
                replies = res_fut.wait()
                for (etype, _), reply in zip(requests, replies, strict=True):
                    # GiGL: a native reply is the tuple of ``NeighborOutput``'s fields.
                    if self._native_neighbor_lookup:
                        reply = NeighborOutput(*reply)
                    remote_outputs[(pidx, etype)] = reply

        results: dict[Optional[EdgeType], NeighborOutput] = {}
        for etype, srcs in srcs_by_etype_on_device.items():
            partition_results = list(local_results[etype])
            if not remote_routes[etype]:
                # As in _sample_one_hop: only the own partition (or nothing) owns the sources.
                if partition_results:
                    results[etype] = partition_results[0].output
                else:
                    results[etype] = cast(
                        NeighborOutput,
                        torch.tensor([], device=device, dtype=torch.int64),
                    )
                continue
            for pidx, p_orders in remote_routes[etype]:
                partition_results.append(
                    PartialNeighborOutput(
                        index=p_orders, output=remote_outputs[(pidx, etype)].to(device)
                    )
                )
            results[etype] = self._stitch_sample_results(srcs, partition_results)
        return results

    async def _sample_from_nodes(
        self,
        inputs: NodeSamplerInput,
    ) -> Union[SamplerOutput, HeteroSamplerOutput]:
        """Sample subgraph from seed nodes.

        Subclasses must override this method with their specific sampling
        strategy.

        Args:
            inputs: The seed nodes to sample from.

        Raises:
            NotImplementedError: Always — subclasses must override.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must override _sample_from_nodes."
        )
