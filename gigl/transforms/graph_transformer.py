"""
Transform HeteroData to Graph Transformer sequence input.

This module provides functionality to convert PyG HeteroData objects (typically
batched 2-hop subgraphs) into sequence format suitable for Graph Transformers.

For each anchor node in the batch, the transform extracts its k-hop neighborhood
and creates a fixed-length sequence of node features with padding.

Example Usage:
    >>> from torch_geometric.data import HeteroData
    >>> from gigl.transforms.graph_transformer import heterodata_to_graph_transformer_input
    >>>
    >>> # Create batched HeteroData (e.g., from NeighborLoader)
    >>> # First batch_size nodes in each node type are anchor nodes
    >>> data = HeteroData()
    >>> data['user'].x = torch.randn(100, 64)  # 100 users, first N are anchors
    >>> data['item'].x = torch.randn(50, 32)
    >>> data['user', 'buys', 'item'].edge_index = ...
    >>>
    >>> # Transform to Graph Transformer input
    >>> sequences, valid_mask, attention_bias_data = heterodata_to_graph_transformer_input(
    ...     data=data,
    ...     batch_size=32,
    ...     max_seq_len=128,
    ...     anchor_node_type='user',
    ... )
    >>> # sequences: (batch_size, max_seq_len, feature_dim)
    >>> # valid_mask: (batch_size, max_seq_len)

    ``tensors_to_graph_transformer_input`` takes the same arguments with the
    batch's ``x_dict`` / ``edge_index_dict`` (and optional ``edge_attr_dict``,
    ``graph_attr_dict``) instead of a ``HeteroData``.

    With Relative Encodings:
    Relative encodings stored as sparse graph-level attributes can be returned as
    raw attention-bias features:

    >>> from torch_geometric.transforms import Compose
    >>> from gigl.transforms.add_positional_encodings import (
    ...     AddHeteroRandomWalkEncodings,
    ...     AddHeteroHopDistanceEncoding,
    ... )
    >>>
    >>> # First apply PE transforms to the data
    >>> pe_transform = Compose([
    ...     AddHeteroRandomWalkEncodings(walk_length=8),
    ...     AddHeteroHopDistanceEncoding(h_max=5),
    ... ])
    >>> data = pe_transform(data)
    >>>
    >>> # Transform to sequences with relative bias features
    >>> sequences, valid_mask, attention_bias_data = heterodata_to_graph_transformer_input(
    ...     data=data,
    ...     batch_size=32,
    ...     max_seq_len=128,
    ...     anchor_node_type='user',
    ...     anchor_based_attention_bias_attr_names=['hop_distance'],
    ... )
    >>> # sequences: (batch_size, max_seq_len, feature_dim)
    >>> # attention_bias_data['anchor_bias']: (batch_size, max_seq_len, 1)
"""

from typing import Literal, NamedTuple, Optional, TypedDict

import torch
from jaxtyping import Bool, Float, Float32, Int, Int64
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.typing import EdgeType, NodeType
from torch_geometric.utils import to_torch_sparse_tensor

from gigl.common.logger import Logger
from gigl.src.common.types.graph_data import EdgeType as GiGLEdgeType
from gigl.transforms.sequence_layout import select_sequences

logger = Logger()

# PPR destination node types already warned about for missing global ids, so the
# batch-local tie-break fallback is logged once per node type, not once per batch.
_node_types_warned_without_global_ids: set[NodeType] = set()

TokenInputData = dict[str, Tensor]


class SequenceAuxiliaryData(TypedDict):
    anchor_bias: Optional[Float[Tensor, "anchors sequence"]]
    pairwise_bias: Optional[Float[Tensor, "anchors sequence sequence"]]
    pairwise_relation_indices: Optional[Int64[Tensor, "relation_edges 4"]]
    pairwise_nonmissing_indices: Optional[Int64[Tensor, "nonmissing_edges 3"]]
    token_input: Optional[TokenInputData]


HOP_DISTANCE_FEATURE_NAME = "hop_distance"
PPR_WEIGHT_FEATURE_NAME = "ppr_weight"
PPR_RELATION_FEATURES_NAME = "ppr_relation_features"
PPR_EXPANDED_FEATURE_NAME = "ppr_is_expanded"


def validate_reserved_anchor_feature_usage(
    pairwise_bias_attr_names: list[str],
    anchor_bias_attr_names: list[str],
    anchor_input_attr_names: list[str],
    sequence_construction_method: str,
) -> None:
    """Validate placement of the reserved PPR anchor-relative features.

    ``ppr_weight`` and ``ppr_relation_features`` are produced per (anchor,
    neighbor) edge, so they may only be requested as anchor-relative token
    inputs (and, for the scalar ``ppr_weight``, as a scalar bias) under
    ``sequence_construction_method='ppr'``. Shared by
    ``heterodata_to_graph_transformer_input`` and ``GraphTransformerEncoder`` so
    the rules stay defined in one place.

    Args:
        pairwise_bias_attr_names: Names requested as pairwise attention biases.
        anchor_bias_attr_names: Names requested as anchor-relative scalar biases.
        anchor_input_attr_names: Names requested as anchor-relative token inputs.
        sequence_construction_method: Sequence construction method in use.

    Raises:
        ValueError: If a reserved PPR feature is placed where it is not allowed.
    """
    # Neither reserved PPR feature may be used as a pairwise attention bias;
    # both are anchor-relative (produced per (anchor, neighbor) edge).
    for name in (PPR_WEIGHT_FEATURE_NAME, PPR_RELATION_FEATURES_NAME):
        if name in pairwise_bias_attr_names:
            raise ValueError(
                f"'{name}' is an anchor-relative feature and cannot be used as "
                "pairwise attention bias."
            )

    # ppr_relation_features is multi-column, so it can only be a token input,
    # never a scalar attention bias.
    if PPR_RELATION_FEATURES_NAME in anchor_bias_attr_names:
        raise ValueError(
            f"'{PPR_RELATION_FEATURES_NAME}' is multi-column token input and "
            "cannot be used as scalar attention bias."
        )

    # Either reserved feature, used as any anchor feature (scalar bias or token
    # input), requires the PPR sequence path.
    for name in (PPR_WEIGHT_FEATURE_NAME, PPR_RELATION_FEATURES_NAME):
        if (
            name in anchor_bias_attr_names + anchor_input_attr_names
            and sequence_construction_method != "ppr"
        ):
            raise ValueError(
                f"The reserved anchor-relative feature '{name}' requires "
                "sequence_construction_method='ppr'."
            )


class _TokenOccurrenceIndex(NamedTuple):
    batch_indices: Tensor
    positions: Tensor
    node_indices: Tensor
    sorted_node_indices: Tensor
    node_sort_perm: Tensor
    sorted_batch_node_keys: Tensor
    batch_node_sort_perm: Tensor


def heterodata_to_graph_transformer_input(
    data: HeteroData,
    batch_size: int,
    max_seq_len: int,
    anchor_node_type: NodeType,
    anchor_node_ids: Optional[Int64[Tensor, "anchors"]] = None,
    hop_distance: int = 2,
    sequence_construction_method: Literal["khop", "ppr"] = "khop",
    include_anchor_first: bool = True,
    padding_value: float = 0.0,
    anchor_based_attention_bias_attr_names: Optional[list[str]] = None,
    anchor_based_input_attr_names: Optional[list[str]] = None,
    pairwise_attention_bias_attr_names: Optional[list[str]] = None,
    relation_edge_types: Optional[list[GiGLEdgeType]] = None,
    sampling_direction: Literal["in", "out"] = "out",
    prioritize_hop_order: bool = False,
) -> tuple[
    Float[Tensor, "anchors sequence feature_dim"],
    Bool[Tensor, "anchors sequence"],
    SequenceAuxiliaryData,
]:
    """
    Transform a HeteroData object to Graph Transformer sequence input.

    Given a batched HeteroData object where the first `batch_size` nodes of
    `anchor_node_type` are anchor nodes, this function extracts the k-hop
    neighborhood for each anchor and creates padded sequences.

    Uses sparse matrix operations for efficient batched k-hop neighbor extraction.

    Args:
        data: HeteroData object containing node features and edge indices.
            Expected to have node features as `data[node_type].x`.
            All node types must have the same feature dimension.
        batch_size: Number of anchor nodes (first batch_size nodes of anchor_node_type).
            Ignored if anchor_node_ids is provided.
        max_seq_len: Maximum sequence length (neighbors beyond this are truncated).
        anchor_node_type: The node type of anchor nodes.
        anchor_node_ids: Optional tensor of local node indices within anchor_node_type
            to use as anchors. If None, uses first batch_size nodes. (default: None)
        hop_distance: Number of hops to consider for neighborhood when
            ``sequence_construction_method="khop"``. (default: 2)
        sequence_construction_method: Strategy used to build per-anchor sequences.
            ``"khop"`` performs the existing k-hop expansion over the sampled graph.
            ``"ppr"`` uses outgoing ``(anchor_type, "ppr", neighbor_type)`` edges,
            sorted by descending PPR weight from ``edge_attr``. (default: ``"khop"``)
        include_anchor_first: If True, anchor node is always first in sequence.
        padding_value: Value to use for padding (default: 0.0).
        anchor_based_attention_bias_attr_names: List of anchor-relative feature
            names used as attention bias. Sparse graph-level attributes are
            looked up from ``data`` and the reserved name ``"ppr_weight"``
            resolves to PPR edge weights in PPR sequence mode.
            Example: ['hop_distance', 'ppr_weight'].
        anchor_based_input_attr_names: List of anchor-relative attribute names
            returned as token-aligned model-input features. Sparse graph-level
            attributes are looked up from ``data`` and ``"ppr_weight"`` resolves
            to PPR edge weights in PPR sequence mode.
            Example: ['hop_distance', 'ppr_weight'].
        pairwise_attention_bias_attr_names: List of pairwise feature names used
            as attention bias. These must correspond to sparse graph-level
            attributes on ``data``. Example: ['pairwise_distance'].
        relation_edge_types: Optional ordered edge types used to materialize sparse
            relation coordinates. Each output relation index corresponds to one
            edge type in this list. Directed edges are stored as
            ``(batch_idx, query_pos=dst_token, key_pos=src_token, relation_idx)``.
        sampling_direction: Direction used for token construction.
            ``"out"`` preserves the existing k-hop reachability expansion.
            ``"in"`` expands over reversed edges and is supported only
            with ``sequence_construction_method="khop"``. Directed relative
            encodings such as ``"hop_distance"`` should be computed with the
            same direction.
        prioritize_hop_order: If True, k-hop sequence construction fills tokens
            by hop depth before truncating to ``max_seq_len``. The default False
            preserves existing homogeneous-node-id ordering.

    Returns:
        (sequences, valid_mask, attention_bias_data), where:
            sequences: (batch_size, max_seq_len, feature_dim) padded node features
                taken directly from ``data[node_type].x`` in homogeneous order.
            valid_mask: (batch_size, max_seq_len) bool tensor indicating which
                sequence positions correspond to real nodes.
            sequence_auxiliary_data: dictionary of raw token-aligned and
                attention-bias features with:
                ``"anchor_bias"`` shaped ``(batch, seq, num_anchor_attrs)`` or None
                ``"pairwise_bias"`` shaped
                ``(batch, seq, seq, num_pairwise_attrs)`` or None
                ``"pairwise_relation_indices"`` shaped
                ``(num_relation_edges, 4)`` or None, storing
                ``(batch_idx, query_pos, key_pos, relation_idx)`` coordinates
                ``"pairwise_nonmissing_indices"`` shaped ``(num_pairs, 3)`` or None,
                storing ``(batch_idx, row_pos, col_pos)`` coordinates for
                nonmissing pairwise entries
                ``"token_input"`` as a dict mapping attribute name to a
                ``(batch, seq, 1)`` tensor, or None

    Raises:
        ValueError: If node types have different feature dimensions.
        ValueError: If no node features exist in the data.
    """
    x_dict: dict[NodeType, Tensor] = {}
    for nt in data.node_types:
        if not hasattr(data[nt], "x") or data[nt].x is None:
            raise ValueError(
                f"Node type '{nt}' has no features (x is None or missing). "
                "Graph Transformer input requires node features for all node types."
            )
        x_dict[nt] = data[nt].x
    node_global_ids_dict = get_node_global_ids_dict(data)
    edge_index_dict: dict[EdgeType, Tensor] = {}
    edge_attr_dict: dict[EdgeType, Tensor] = {}
    ppr_is_expanded_dict: dict[EdgeType, Tensor] = {}
    for edge_type in data.edge_types:
        edge_store = data[edge_type]
        if "edge_index" not in edge_store:
            continue
        edge_index_dict[edge_type] = edge_store.edge_index
        if getattr(edge_store, "edge_attr", None) is not None:
            edge_attr_dict[edge_type] = edge_store.edge_attr
        if getattr(edge_store, PPR_EXPANDED_FEATURE_NAME, None) is not None:
            ppr_is_expanded_dict[edge_type] = getattr(
                edge_store, PPR_EXPANDED_FEATURE_NAME
            )
    graph_attr_names = set(anchor_based_attention_bias_attr_names or [])
    graph_attr_names.update(anchor_based_input_attr_names or [])
    graph_attr_names.update(pairwise_attention_bias_attr_names or [])
    graph_attr_dict = {
        attr_name: getattr(data, attr_name)
        for attr_name in sorted(graph_attr_names)
        if hasattr(data, attr_name)
    }
    return tensors_to_graph_transformer_input(
        x_dict=x_dict,
        edge_index_dict=edge_index_dict,
        edge_attr_dict=edge_attr_dict,
        graph_attr_dict=graph_attr_dict,
        ppr_is_expanded_dict=ppr_is_expanded_dict,
        ppr_relation_channel_masks=getattr(data, "ppr_relation_channel_masks", None),
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        anchor_node_type=anchor_node_type,
        anchor_node_ids=anchor_node_ids,
        hop_distance=hop_distance,
        sequence_construction_method=sequence_construction_method,
        include_anchor_first=include_anchor_first,
        padding_value=padding_value,
        anchor_based_attention_bias_attr_names=anchor_based_attention_bias_attr_names,
        anchor_based_input_attr_names=anchor_based_input_attr_names,
        pairwise_attention_bias_attr_names=pairwise_attention_bias_attr_names,
        relation_edge_types=relation_edge_types,
        sampling_direction=sampling_direction,
        prioritize_hop_order=prioritize_hop_order,
        node_global_ids_dict=node_global_ids_dict,
    )


def get_node_global_ids_dict(data: HeteroData) -> dict[NodeType, Tensor]:
    """Returns each node type's global node ids (``data[node_type].node``).

    PPR sequence building breaks exact score ties by these ids, so a seed's token
    order does not depend on which other seeds share its batch.

    Node types without a ``node`` attribute are left out. Their ties fall back to
    the batch-local index, which is NOT batch-independent.

    Args:
        data: The batch.

    Returns:
        Global ids by node type.

    Raises:
        ValueError: If a node type has both ``node`` and ``x`` and their row
            counts differ, so the ids cannot index the node rows.
    """
    node_global_ids_dict: dict[NodeType, Tensor] = {}
    for node_type in data.node_types:
        node_store = data[node_type]
        if "node" not in node_store:
            continue
        global_ids = node_store["node"]
        if "x" in node_store and global_ids.size(0) != node_store["x"].size(0):
            raise ValueError(
                f"Node type {node_type!r} has {global_ids.size(0)} global ids but "
                f"{node_store['x'].size(0)} feature rows."
            )
        node_global_ids_dict[node_type] = global_ids
    return node_global_ids_dict


def tensors_to_graph_transformer_input(
    x_dict: dict[NodeType, Tensor],
    edge_index_dict: dict[EdgeType, Tensor],
    batch_size: int,
    max_seq_len: int,
    anchor_node_type: NodeType,
    edge_attr_dict: Optional[dict[EdgeType, Tensor]] = None,
    graph_attr_dict: Optional[dict[str, Tensor]] = None,
    ppr_is_expanded_dict: Optional[dict[EdgeType, Tensor]] = None,
    ppr_relation_channel_masks: Optional[dict[EdgeType, int]] = None,
    anchor_node_ids: Optional[Int64[Tensor, "anchors"]] = None,
    hop_distance: int = 2,
    sequence_construction_method: Literal["khop", "ppr"] = "khop",
    include_anchor_first: bool = True,
    padding_value: float = 0.0,
    anchor_based_attention_bias_attr_names: Optional[list[str]] = None,
    anchor_based_input_attr_names: Optional[list[str]] = None,
    pairwise_attention_bias_attr_names: Optional[list[str]] = None,
    relation_edge_types: Optional[list[GiGLEdgeType]] = None,
    sampling_direction: Literal["in", "out"] = "out",
    prioritize_hop_order: bool = False,
    node_global_ids_dict: Optional[dict[NodeType, Tensor]] = None,
) -> tuple[
    Float[Tensor, "anchors sequence feature_dim"],
    Bool[Tensor, "anchors sequence"],
    SequenceAuxiliaryData,
]:
    """Transform a batch's tensors to Graph Transformer sequence input.

    Same as ``heterodata_to_graph_transformer_input``, but takes the tensors a
    ``HeteroData`` batch holds instead of the batch itself, so ``torch.compile``
    can trace it without building PyG containers.

    Homogeneous node ids follow ``x_dict``'s key order and edges follow
    ``edge_index_dict``'s key order, matching ``HeteroData.to_homogeneous`` for a
    batch with the same node and edge type order.

    Example:
        >>> sequences, valid_mask, attention_bias_data = tensors_to_graph_transformer_input(
        ...     x_dict={"user": user_x},
        ...     edge_index_dict={("user", "to", "user"): edge_index},
        ...     batch_size=32,
        ...     max_seq_len=128,
        ...     anchor_node_type="user",
        ... )

    Args:
        x_dict: Node features per node type, in the batch's node type order.
            All node types must have the same feature dimension.
        edge_index_dict: Edge indices per edge type, in the batch's edge type order.
        edge_attr_dict: Edge attributes per edge type. Only PPR sequences read
            them. (default: None)
        graph_attr_dict: Graph-level sparse relative-encoding matrices, by
            attribute name (e.g. ``"hop_distance"``). (default: None)
        ppr_is_expanded_dict: Per-edge ``ppr_is_expanded`` flags (or typed-PPR
            channel bitmasks) per ``"ppr"`` edge type. When every ``"ppr"`` edge
            type has one, PPR relation edges are kept only when the anchor
            expanded the edge's owner. (default: None)
        ppr_relation_channel_masks: Typed-PPR channel bitmask per relation edge
            type; a relation edge is kept only when the anchor pushed its owner
            in one of those channels. (default: None)
        batch_size: Number of anchor nodes (first batch_size nodes of anchor_node_type).
            Ignored if anchor_node_ids is provided.
        max_seq_len: Maximum sequence length (neighbors beyond this are truncated).
        anchor_node_type: The node type of anchor nodes.
        anchor_node_ids: Optional tensor of local node indices within anchor_node_type
            to use as anchors. If None, uses first batch_size nodes. (default: None)
        hop_distance: Number of hops to consider for neighborhood when
            ``sequence_construction_method="khop"``. (default: 2)
        sequence_construction_method: Strategy used to build per-anchor sequences.
            ``"khop"`` performs the existing k-hop expansion over the sampled graph.
            ``"ppr"`` uses outgoing ``(anchor_type, "ppr", neighbor_type)`` edges,
            sorted by descending PPR weight from ``edge_attr``. (default: ``"khop"``)
        include_anchor_first: If True, anchor node is always first in sequence.
        padding_value: Value to use for padding (default: 0.0).
        anchor_based_attention_bias_attr_names: List of anchor-relative feature
            names used as attention bias. Sparse graph-level attributes are
            looked up from ``graph_attr_dict`` and the reserved name
            ``"ppr_weight"`` resolves to PPR edge weights in PPR sequence mode.
            Example: ['hop_distance', 'ppr_weight'].
        anchor_based_input_attr_names: List of anchor-relative attribute names
            returned as token-aligned model-input features. Sparse graph-level
            attributes are looked up from ``graph_attr_dict`` and
            ``"ppr_weight"`` resolves to PPR edge weights in PPR sequence mode.
            Example: ['hop_distance', 'ppr_weight'].
        pairwise_attention_bias_attr_names: List of pairwise feature names used
            as attention bias. These must correspond to sparse graph-level
            entries of ``graph_attr_dict``. Example: ['pairwise_distance'].
        relation_edge_types: Optional ordered edge types used to materialize sparse
            relation coordinates. Each output relation index corresponds to one
            edge type in this list. Directed edges are stored as
            ``(batch_idx, query_pos=dst_token, key_pos=src_token, relation_idx)``.
        sampling_direction: Direction used for token construction.
            ``"out"`` preserves the existing k-hop reachability expansion.
            ``"in"`` expands over reversed edges and is supported only
            with ``sequence_construction_method="khop"``. Directed relative
            encodings such as ``"hop_distance"`` should be computed with the
            same direction.
        prioritize_hop_order: If True, k-hop sequence construction fills tokens
            by hop depth before truncating to ``max_seq_len``. The default False
            preserves existing homogeneous-node-id ordering.
        node_global_ids_dict: Global node ids by node type, aligned with
            ``x_dict``. PPR sequences break exact weight ties by
            ``(destination node type, global id)`` so the layout is independent
            of the batch.
            Without them, ties fall back to the batch-local index, which is NOT
            batch-independent: a seed's tied tokens can land in different slots
            depending on its batch mates. A warning is logged once per node type.
            (default: None)

    Returns:
        (sequences, valid_mask, attention_bias_data); see
        ``heterodata_to_graph_transformer_input``.

    Raises:
        ValueError: If node types have different feature dimensions.
    """
    edge_attr_dict = edge_attr_dict or {}
    graph_attr_dict = graph_attr_dict or {}
    ppr_is_expanded_dict = ppr_is_expanded_dict or {}
    # Check each node type for valid features
    feature_dims: dict[str, int] = {}
    for nt, x in x_dict.items():
        if x.dim() < 2:
            raise ValueError(
                f"Node type '{nt}' has invalid feature shape {x.shape}. "
                "Expected 2D tensor (num_nodes, feature_dim)."
            )
        feat_dim = x.size(1)
        if feat_dim == 0:
            raise ValueError(
                f"Node type '{nt}' has zero feature dimension (shape {x.shape}). "
                "Graph Transformer input requires non-zero feature dimension."
            )
        feature_dims[nt] = feat_dim

    # Check all node types have the same feature dimension
    unique_dims = set(feature_dims.values())
    if len(unique_dims) > 1:
        raise ValueError(
            f"All node types must have the same feature dimension for Graph Transformer input. "
            f"Please project features to equal dimensions. "
            f"Found different dimensions: {feature_dims}"
        )

    anchor_bias_attr_names = anchor_based_attention_bias_attr_names or []
    anchor_input_attr_names = anchor_based_input_attr_names or []
    pairwise_bias_attr_names = pairwise_attention_bias_attr_names or []

    validate_reserved_anchor_feature_usage(
        pairwise_bias_attr_names=pairwise_bias_attr_names,
        anchor_bias_attr_names=anchor_bias_attr_names,
        anchor_input_attr_names=anchor_input_attr_names,
        sequence_construction_method=sequence_construction_method,
    )

    if sampling_direction not in {"in", "out"}:
        raise ValueError(
            "sampling_direction must be one of {'in', 'out'}, "
            f"got '{sampling_direction}'."
        )

    if sequence_construction_method == "ppr" and sampling_direction != "out":
        raise ValueError(
            "sequence_construction_method='ppr' supports only sampling_direction='out'."
        )

    if prioritize_hop_order and sequence_construction_method != "khop":
        raise ValueError(
            "prioritize_hop_order=True is supported only with "
            "sequence_construction_method='khop'."
        )

    if (
        PPR_WEIGHT_FEATURE_NAME in anchor_bias_attr_names + anchor_input_attr_names
        and sequence_construction_method != "ppr"
    ):
        raise ValueError(
            "The reserved anchor-relative feature 'ppr_weight' requires "
            "sequence_construction_method='ppr'."
        )

    if sequence_construction_method == "ppr":
        validate_ppr_sequence_input(edge_index_dict, edge_attr_dict)

    device = x_dict[anchor_node_type].device

    # Concatenate into one homogeneous id space for neighborhood extraction.
    node_type_offsets = get_node_type_offsets(x_dict)
    homo_x = concat_tensors(list(x_dict.values()), dim=0)
    num_nodes = homo_x.size(0)

    # Find offset for anchor_node_type in homogeneous graph
    # Nodes are ordered by the homogeneous node-type order, then by original index.
    offset = node_type_offsets[anchor_node_type]

    # Determine anchor indices in homogeneous graph
    if anchor_node_ids is not None:
        # Use provided local indices, convert to homogeneous indices
        anchor_local_indices = anchor_node_ids.to(device)
    else:
        # Default: first batch_size nodes of anchor_node_type
        anchor_local_indices = torch.arange(batch_size, device=device)
    anchor_indices = offset + anchor_local_indices

    ppr_weight_sequences: Optional[Tensor] = None
    ppr_relation_feature_sequences: Optional[Tensor] = None
    ppr_expanded_token_mask: Optional[Tensor] = None
    frontier_batch_node_keys: Optional[Tensor] = None
    if sequence_construction_method == "khop":
        homo_edge_index = to_homogeneous_edge_index(
            edge_index_dict=edge_index_dict,
            node_type_offsets=node_type_offsets,
            device=device,
        )  # (2, num_edges)
        if sampling_direction == "in":
            homo_edge_index = homo_edge_index.flip(0)
        if relation_edge_types:
            # Keep only the relation edges the anchor's own k-hop sample
            # contains: those whose expanded endpoint (the target for
            # sampling_direction="in", the source for "out") is fewer than
            # hop_distance hops from the anchor. Edges into last-hop tokens
            # exist only because another seed in the batch expanded that node.
            # In link-prediction batches that seed is often the anchor's
            # positive label, so keeping them would leak the label.
            frontier_batch_node_keys = _get_sampled_frontier_batch_node_keys(
                anchor_indices=anchor_indices,
                edge_index=homo_edge_index,
                num_nodes=num_nodes,
                hop_distance=hop_distance,
                device=device,
            )
        if prioritize_hop_order:
            node_index_sequences, valid_mask = (
                _build_hop_ordered_sequence_layout_from_sparse_edges(
                    anchor_indices=anchor_indices,
                    edge_index=homo_edge_index,
                    num_nodes=num_nodes,
                    hop_distance=hop_distance,
                    max_seq_len=max_seq_len,
                    include_anchor_first=include_anchor_first,
                    device=device,
                )
            )
        else:
            # Use sparse matrix operations for efficient k-hop neighbor extraction
            # Returns: (batch_size, num_nodes) sparse matrix where non-zero entries are reachable
            reachable = _get_k_hop_neighbors_sparse(
                anchor_indices=anchor_indices,
                edge_index=homo_edge_index,
                num_nodes=num_nodes,
                k=hop_distance,
                device=device,
            )
            node_index_sequences, valid_mask = (
                _build_sequence_layout_from_sparse_neighbors(
                    reachable=reachable,
                    anchor_indices=anchor_indices,
                    max_seq_len=max_seq_len,
                    include_anchor_first=include_anchor_first,
                    device=device,
                )
            )
    elif sequence_construction_method == "ppr":
        (
            node_index_sequences,
            valid_mask,
            ppr_weight_sequences,
            ppr_relation_feature_sequences,
            ppr_expanded_token_mask,
        ) = build_ppr_sequence_grids(
            edge_index_dict=edge_index_dict,
            edge_attr_dict=edge_attr_dict,
            ppr_is_expanded_dict=ppr_is_expanded_dict,
            node_type_offsets=node_type_offsets,
            anchor_indices=anchor_indices,
            num_nodes=num_nodes,
            max_seq_len=max_seq_len,
            include_anchor_first=include_anchor_first,
            device=device,
            node_global_ids_dict=node_global_ids_dict,
            return_edge_weights=(
                PPR_WEIGHT_FEATURE_NAME
                in anchor_bias_attr_names + anchor_input_attr_names
            ),
            return_relation_features=(
                PPR_RELATION_FEATURES_NAME in anchor_input_attr_names
            ),
            return_expanded_token_mask=bool(relation_edge_types),
        )
    else:
        raise ValueError(
            "sequence_construction_method must be one of ['khop', 'ppr'], "
            f"got '{sequence_construction_method}'."
        )

    anchor_matrix_attr_names = list(
        {
            attr_name
            for attr_name in (anchor_bias_attr_names + anchor_input_attr_names)
            if attr_name not in {PPR_WEIGHT_FEATURE_NAME, PPR_RELATION_FEATURES_NAME}
        }
    )
    anchor_based_matrices = get_sparse_feature_matrices(
        graph_attr_dict=graph_attr_dict,
        attr_names=anchor_matrix_attr_names,
        missing_attr_error_prefix="Anchor-based attribute",
    )

    pairwise_pe_matrices = get_sparse_feature_matrices(
        graph_attr_dict=graph_attr_dict,
        attr_names=pairwise_bias_attr_names,
        missing_attr_error_prefix="Pairwise PE attribute",
    )

    node_feature_sequences = _gather_sequences_from_node_indices(
        node_index_sequences=node_index_sequences,
        node_features=homo_x,
        valid_mask=valid_mask,
        padding_value=padding_value,
    )

    anchor_relative_feature_sequences = _lookup_anchor_relative_features(
        anchor_indices=anchor_indices,
        node_index_sequences=node_index_sequences,
        valid_mask=valid_mask,
        csr_matrices=anchor_based_matrices if anchor_based_matrices else None,
        device=device,
    )

    pairwise_feature_sequences, pairwise_nonmissing_indices = (
        lookup_pairwise_relative_features(
            node_index_sequences=node_index_sequences,
            valid_mask=valid_mask,
            csr_matrices=pairwise_pe_matrices if pairwise_pe_matrices else None,
            attr_names=pairwise_bias_attr_names,
            device=device,
        )
    )
    pairwise_relation_indices = lookup_pairwise_relation_indices(
        edge_index_dict=edge_index_dict,
        node_index_sequences=node_index_sequences,
        valid_mask=valid_mask,
        relation_edge_types=relation_edge_types,
        node_type_offsets=node_type_offsets,
        num_nodes=num_nodes,
        device=device,
        expanded_token_mask=ppr_expanded_token_mask,
        relation_channel_masks=ppr_relation_channel_masks,
        frontier_batch_node_keys=frontier_batch_node_keys,
        sampling_direction=sampling_direction,
    )

    anchor_bias_features = _compose_anchor_feature_tensor(
        anchor_relative_feature_sequences=anchor_relative_feature_sequences,
        available_anchor_attr_names=anchor_matrix_attr_names,
        requested_anchor_attr_names=anchor_bias_attr_names,
        ppr_weight_sequences=ppr_weight_sequences,
        ppr_relation_feature_sequences=ppr_relation_feature_sequences,
    )
    token_input_features = _compose_anchor_feature_dict(
        anchor_relative_feature_sequences=anchor_relative_feature_sequences,
        available_anchor_attr_names=anchor_matrix_attr_names,
        requested_anchor_attr_names=anchor_input_attr_names,
        ppr_weight_sequences=ppr_weight_sequences,
        ppr_relation_feature_sequences=ppr_relation_feature_sequences,
    )

    return (
        node_feature_sequences,
        valid_mask,
        {
            "anchor_bias": anchor_bias_features,
            "pairwise_bias": pairwise_feature_sequences,
            "pairwise_relation_indices": pairwise_relation_indices,
            "pairwise_nonmissing_indices": pairwise_nonmissing_indices,
            "token_input": token_input_features,
        },
    )


def get_node_type_offsets(x_dict: dict[NodeType, Tensor]) -> dict[NodeType, int]:
    """Returns the row offset of each node type in the concatenated node features.

    Args:
        x_dict: Node features by node type, in concatenation order.

    Returns:
        The offset of each node type's first row.
    """
    offsets: dict[NodeType, int] = {}
    offset = 0
    for node_type, x in x_dict.items():
        offsets[node_type] = offset
        offset += x.size(0)
    return offsets


def concat_tensors(parts: list[Tensor], dim: int) -> Tensor:
    """``torch.cat`` that returns a single part as is, without a copy."""
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=dim)


def to_homogeneous_edge_index(
    edge_index_dict: dict[EdgeType, Tensor],
    node_type_offsets: dict[NodeType, int],
    device: torch.device,
) -> Tensor:
    """Concatenates edge indices the way ``HeteroData.to_homogeneous`` does.

    Each edge type's ids are shifted by its node type offsets, and edge types
    keep ``edge_index_dict``'s order. The edge indices' dtype is kept.

    Args:
        edge_index_dict: ``[2, num_edges]`` local edge index by edge type.
        node_type_offsets: Offsets from ``get_node_type_offsets``.
        device: Device of the result.

    Returns:
        ``[2, num_edges]`` edge index on ``device``; a long ``[2, 0]`` if there
        are no edges.
    """
    edge_index_parts: list[Tensor] = []
    for (src_type, _, dst_type), edge_index in edge_index_dict.items():
        src_offset = node_type_offsets[src_type]
        dst_offset = node_type_offsets[dst_type]
        if src_offset or dst_offset:
            edge_index = torch.stack(
                [edge_index[0] + src_offset, edge_index[1] + dst_offset]
            )
        edge_index_parts.append(edge_index)
    if not edge_index_parts:
        return torch.zeros((2, 0), dtype=torch.long, device=device)
    return concat_tensors(edge_index_parts, dim=1).to(device)


def validate_ppr_sequence_input(
    edge_index_dict: dict[EdgeType, Tensor],
    edge_attr_dict: dict[EdgeType, Tensor],
) -> None:
    """Validates that a batch can build PPR sequences.

    Args:
        edge_index_dict: Edge indices of the batch, keyed by edge type.
        edge_attr_dict: Edge weights of the batch, keyed by edge type.

    Raises:
        ValueError: If there is no PPR edge type, or a PPR edge type has no
            edge weights.
    """
    # The batch may also contain original relation edge types when
    # include_sampled_edges is on (they feed the relation-message channel via
    # lookup_pairwise_relation_indices); only the "ppr" edges drive the sequence.
    ppr_edge_types = [et for et in edge_index_dict if et[1] == "ppr"]
    if not ppr_edge_types:
        raise ValueError(
            "sequence_construction_method='ppr' requires at least one PPR edge type."
        )

    for edge_type in ppr_edge_types:
        if edge_type not in edge_attr_dict:
            raise ValueError(
                "sequence_construction_method='ppr' requires every PPR edge type to "
                f"have edge_attr weights, but {edge_type} is missing them."
            )


def get_sparse_feature_matrices(
    graph_attr_dict: dict[str, Tensor],
    attr_names: Optional[list[str]],
    missing_attr_error_prefix: str,
) -> list[Tensor]:
    """Collects the sparse feature matrices for the requested attribute names.

    Args:
        graph_attr_dict: Sparse matrices keyed by attribute name.
        attr_names: Names to collect, in order; ``None`` collects nothing.
        missing_attr_error_prefix: Prefix of the error raised for a missing name.

    Returns:
        The matrices in the order of ``attr_names``.

    Raises:
        ValueError: If a requested name is not in ``graph_attr_dict``.
    """
    matrices: list[Tensor] = []
    for attr_name in attr_names or []:
        if attr_name not in graph_attr_dict:
            raise ValueError(
                f"{missing_attr_error_prefix} '{attr_name}' not found in data. "
                "Make sure to apply the corresponding transform first."
            )
        matrices.append(graph_attr_dict[attr_name])
    return matrices


def _compose_anchor_feature_tensor(
    anchor_relative_feature_sequences: Optional[Tensor],
    available_anchor_attr_names: list[str],
    requested_anchor_attr_names: list[str],
    ppr_weight_sequences: Optional[Tensor],
    ppr_relation_feature_sequences: Optional[Tensor],
) -> Optional[Tensor]:
    if not requested_anchor_attr_names:
        return None

    feature_parts: list[Tensor] = []
    feature_index_by_name = {
        attr_name: idx for idx, attr_name in enumerate(available_anchor_attr_names)
    }

    for attr_name in requested_anchor_attr_names:
        if attr_name == PPR_WEIGHT_FEATURE_NAME:
            if ppr_weight_sequences is None:
                raise ValueError(
                    f"Requested '{PPR_WEIGHT_FEATURE_NAME}' but it was not computed."
                )
            feature_parts.append(ppr_weight_sequences)
            continue
        if attr_name == PPR_RELATION_FEATURES_NAME:
            if ppr_relation_feature_sequences is None:
                raise ValueError(
                    f"Requested '{PPR_RELATION_FEATURES_NAME}' but it was not computed."
                )
            feature_parts.append(ppr_relation_feature_sequences)
            continue

        if anchor_relative_feature_sequences is None:
            raise ValueError(
                "Anchor-relative features were requested but not computed."
            )
        if attr_name not in feature_index_by_name:
            raise ValueError(
                f"Anchor-relative feature '{attr_name}' was requested but not found."
            )
        feature_idx = feature_index_by_name[attr_name]
        feature_parts.append(
            anchor_relative_feature_sequences[..., feature_idx : feature_idx + 1]
        )

    return torch.cat(feature_parts, dim=-1)


def _compose_anchor_feature_dict(
    anchor_relative_feature_sequences: Optional[Tensor],
    available_anchor_attr_names: list[str],
    requested_anchor_attr_names: list[str],
    ppr_weight_sequences: Optional[Tensor],
    ppr_relation_feature_sequences: Optional[Tensor],
) -> Optional[TokenInputData]:
    if not requested_anchor_attr_names:
        return None

    feature_dict: TokenInputData = {}
    feature_index_by_name = {
        attr_name: idx for idx, attr_name in enumerate(available_anchor_attr_names)
    }

    for attr_name in requested_anchor_attr_names:
        if attr_name == PPR_WEIGHT_FEATURE_NAME:
            if ppr_weight_sequences is None:
                raise ValueError(
                    f"Requested '{PPR_WEIGHT_FEATURE_NAME}' but it was not computed."
                )
            feature_dict[attr_name] = ppr_weight_sequences
            continue
        if attr_name == PPR_RELATION_FEATURES_NAME:
            if ppr_relation_feature_sequences is None:
                raise ValueError(
                    f"Requested '{PPR_RELATION_FEATURES_NAME}' but it was not computed."
                )
            feature_dict[attr_name] = ppr_relation_feature_sequences
            continue

        if anchor_relative_feature_sequences is None:
            raise ValueError(
                "Anchor-relative features were requested but not computed."
            )
        if attr_name not in feature_index_by_name:
            raise ValueError(
                f"Anchor-relative feature '{attr_name}' was requested but not found."
            )
        feature_idx = feature_index_by_name[attr_name]
        feature_dict[attr_name] = anchor_relative_feature_sequences[
            ..., feature_idx : feature_idx + 1
        ]

    return feature_dict


def _build_sequence_layout_from_sparse_neighbors(
    reachable: Tensor,
    anchor_indices: Tensor,
    max_seq_len: int,
    include_anchor_first: bool,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """
    Build padded node-index sequences and a validity mask from reachability data.

    Returns:
        node_index_sequences: (batch_size, max_seq_len) long tensor with -1 padding
        valid_mask: (batch_size, max_seq_len) bool tensor
    """
    batch_size = anchor_indices.size(0)
    node_index_sequences = torch.full(
        (batch_size, max_seq_len),
        fill_value=-1,
        dtype=torch.long,
        device=device,
    )
    valid_mask = torch.zeros(
        (batch_size, max_seq_len),
        dtype=torch.bool,
        device=device,
    )

    indices = reachable.indices()
    batch_idx = indices[0]
    node_idx = indices[1]

    if include_anchor_first and max_seq_len > 0:
        node_index_sequences[:, 0] = anchor_indices
        valid_mask[:, 0] = True

        if batch_idx.numel() > 0:
            keep = node_idx != anchor_indices[batch_idx]
            batch_idx = batch_idx[keep]
            node_idx = node_idx[keep]
        start_pos = 1
    else:
        start_pos = 0

    if batch_idx.numel() == 0 or start_pos >= max_seq_len:
        return node_index_sequences, valid_mask

    # Compute within-anchor sequence positions for each neighbor node.
    #
    # After extracting from the sparse tensor, we have flattened arrays:
    #   batch_idx = [0, 0, 0, 1, 1, 2, 2, 2, 2]  <- which anchor each node belongs to
    #   node_idx  = [5, 7, 9, 3, 8, 1, 4, 6, 10] <- the reachable neighbor node IDs
    #
    # We need to compute sequence positions (1, 2, 3, ...) for each anchor's neighbors:
    #   positions = [1, 2, 3, 1, 2, 1, 2, 3, 4]
    #                ^anchor0^  ^a1^  ^--anchor2--^
    #
    # This allows scattering into the 2D output:
    #   node_index_sequences[anchor_idx, position] = node_idx

    n = batch_idx.size(0)

    # Step 1: Mark where each anchor's neighbor group starts
    # is_group_start = [1, 0, 0, 1, 0, 1, 0, 0, 0]
    #                   ^        ^     ^
    #                anchor0  anchor1  anchor2 starts here
    is_group_start = torch.zeros(n, dtype=torch.long, device=device)
    is_group_start[0] = 1
    if n > 1:
        is_group_start[1:] = (batch_idx[1:] != batch_idx[:-1]).long()

    # Step 2: Assign each node to its anchor group (0-indexed)
    # group_id = [0, 0, 0, 1, 1, 2, 2, 2, 2]
    group_id = is_group_start.cumsum(0) - 1

    # Step 3: Find the starting index of each group in the flattened array
    # group_starts = [0, 3, 5]  (indices where each anchor's neighbors begin)
    group_starts = torch.nonzero(is_group_start, as_tuple=True)[0]

    # Step 4: Compute position = (global_index - group_start) + start_pos
    # This gives within-group position offset by start_pos (usually 1 for anchor at pos 0)
    # positions = [1, 2, 3, 1, 2, 1, 2, 3, 4]
    positions = torch.arange(n, device=device) - group_starts[group_id] + start_pos

    # Step 5: Filter out positions that exceed max_seq_len (truncation)
    valid = positions < max_seq_len
    valid_batch_idx = batch_idx[valid]
    valid_positions = positions[valid]
    valid_node_idx = node_idx[valid]

    # Step 6: Scatter valid nodes into the output tensors
    node_index_sequences[valid_batch_idx, valid_positions] = valid_node_idx
    valid_mask[valid_batch_idx, valid_positions] = True

    return node_index_sequences, valid_mask


def _build_hop_ordered_sequence_layout_from_sparse_edges(
    anchor_indices: Tensor,
    edge_index: Tensor,
    num_nodes: int,
    hop_distance: int,
    max_seq_len: int,
    include_anchor_first: bool,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """
    Build sequences by visiting lower-hop neighbors before higher-hop neighbors.

    The implementation keeps only the current sparse frontier and a sorted set
    of visited ``(batch, node)`` keys. It avoids a dense
    ``batch_size x num_nodes`` distance matrix and stops once all sequences are
    full.
    """
    batch_size = anchor_indices.size(0)
    node_index_sequences = torch.full(
        (batch_size, max_seq_len),
        fill_value=-1,
        dtype=torch.long,
        device=device,
    )
    valid_mask = torch.zeros(
        (batch_size, max_seq_len),
        dtype=torch.bool,
        device=device,
    )
    if max_seq_len == 0:
        return node_index_sequences, valid_mask

    next_positions = torch.zeros(batch_size, dtype=torch.long, device=device)
    if include_anchor_first and max_seq_len > 0:
        node_index_sequences[:, 0] = anchor_indices
        valid_mask[:, 0] = True
        next_positions.fill_(1)

    if hop_distance <= 0 or (next_positions >= max_seq_len).all().item():
        return node_index_sequences, valid_mask

    visited_batch_node_keys = (
        torch.arange(batch_size, device=device, dtype=torch.long) * num_nodes
        + anchor_indices
    ).sort()[0]
    current_frontier = torch.sparse_coo_tensor(
        torch.stack(
            [
                torch.arange(batch_size, device=device),
                anchor_indices,
            ]
        ),
        torch.ones(batch_size, dtype=torch.float, device=device),
        size=(batch_size, num_nodes),
        is_coalesced=True,
    )

    adj = _binarize_sparse_tensor(
        sparse_tensor=to_torch_sparse_tensor(
            edge_index,
            size=(num_nodes, num_nodes),
        ),
        device=device,
    )

    for _ in range(hop_distance):
        active_batch_mask = next_positions < max_seq_len
        current_frontier = _filter_sparse_frontier_by_batch(
            frontier=current_frontier,
            active_batch_mask=active_batch_mask,
            device=device,
        )
        if current_frontier._nnz() == 0:
            break

        current_frontier = torch.sparse.mm(current_frontier, adj)
        if current_frontier._nnz() == 0:
            break
        current_frontier = _binarize_sparse_tensor(
            sparse_tensor=current_frontier,
            device=device,
        )

        visited_batch_node_keys, current_frontier = (
            _append_frontier_tokens_to_sequences(
                frontier=current_frontier,
                visited_batch_node_keys=visited_batch_node_keys,
                next_positions=next_positions,
                node_index_sequences=node_index_sequences,
                valid_mask=valid_mask,
                num_nodes=num_nodes,
                device=device,
            )
        )
        if (next_positions >= max_seq_len).all().item():
            break

    return node_index_sequences, valid_mask


def _empty_sparse_tensor_like(
    sparse_tensor: Tensor,
    device: torch.device,
) -> Tensor:
    return torch.sparse_coo_tensor(
        torch.zeros((2, 0), dtype=torch.long, device=device),
        torch.zeros(0, dtype=torch.float, device=device),
        size=sparse_tensor.shape,
        is_coalesced=True,
    )


def _binarize_sparse_tensor(
    sparse_tensor: Tensor,
    device: torch.device,
) -> Tensor:
    sparse_tensor = sparse_tensor.coalesce()
    return torch.sparse_coo_tensor(
        sparse_tensor.indices(),
        torch.ones(sparse_tensor._nnz(), device=device, dtype=torch.float),
        size=sparse_tensor.shape,
        is_coalesced=True,
    )


def _filter_sparse_frontier_by_batch(
    frontier: Tensor,
    active_batch_mask: Tensor,
    device: torch.device,
) -> Tensor:
    if not frontier.is_coalesced():
        frontier = frontier.coalesce()
    indices = frontier.indices()
    if indices.size(1) == 0:
        return frontier

    keep = active_batch_mask[indices[0]]
    if not keep.any().item():
        return _empty_sparse_tensor_like(sparse_tensor=frontier, device=device)

    kept_indices = indices[:, keep]
    return torch.sparse_coo_tensor(
        kept_indices,
        torch.ones(kept_indices.size(1), dtype=torch.float, device=device),
        size=frontier.shape,
        is_coalesced=True,
    )


def _append_frontier_tokens_to_sequences(
    frontier: Tensor,
    visited_batch_node_keys: Tensor,
    next_positions: Tensor,
    node_index_sequences: Tensor,
    valid_mask: Tensor,
    num_nodes: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    if not frontier.is_coalesced():
        frontier = frontier.coalesce()
    indices = frontier.indices()
    if indices.size(1) == 0:
        return visited_batch_node_keys, frontier

    batch_idx = indices[0]
    node_idx = indices[1]
    batch_node_keys = batch_idx.long() * num_nodes + node_idx.long()

    if visited_batch_node_keys.numel() > 0:
        insert_pos = torch.searchsorted(visited_batch_node_keys, batch_node_keys)
        insert_pos_clamped = insert_pos.clamp(max=visited_batch_node_keys.size(0) - 1)
        is_visited = visited_batch_node_keys[insert_pos_clamped] == batch_node_keys
        is_new = ~is_visited
    else:
        is_new = torch.ones_like(batch_node_keys, dtype=torch.bool)

    if not is_new.any().item():
        return visited_batch_node_keys, _empty_sparse_tensor_like(
            sparse_tensor=frontier,
            device=device,
        )

    new_batch_idx = batch_idx[is_new]
    new_node_idx = node_idx[is_new]
    new_batch_node_keys = batch_node_keys[is_new]

    has_space = next_positions[new_batch_idx] < node_index_sequences.size(1)
    if not has_space.any().item():
        return visited_batch_node_keys, _empty_sparse_tensor_like(
            sparse_tensor=frontier,
            device=device,
        )

    candidate_batch_idx = new_batch_idx[has_space]
    candidate_node_idx = new_node_idx[has_space]
    candidate_batch_node_keys = new_batch_node_keys[has_space]

    node_order = torch.argsort(candidate_node_idx, stable=True)
    candidate_batch_idx = candidate_batch_idx[node_order]
    candidate_node_idx = candidate_node_idx[node_order]
    candidate_batch_node_keys = candidate_batch_node_keys[node_order]

    batch_order = torch.argsort(candidate_batch_idx, stable=True)
    sorted_batch_idx = candidate_batch_idx[batch_order]
    sorted_node_idx = candidate_node_idx[batch_order]
    sorted_batch_node_keys = candidate_batch_node_keys[batch_order]

    n = sorted_batch_idx.size(0)
    is_group_start = torch.zeros(n, dtype=torch.long, device=device)
    is_group_start[0] = 1
    if n > 1:
        is_group_start[1:] = (sorted_batch_idx[1:] != sorted_batch_idx[:-1]).long()
    group_id = is_group_start.cumsum(0) - 1
    group_starts = torch.nonzero(is_group_start, as_tuple=True)[0]
    positions = (
        torch.arange(n, device=device)
        - group_starts[group_id]
        + next_positions[sorted_batch_idx]
    )

    valid = positions < node_index_sequences.size(1)
    if not valid.any().item():
        return visited_batch_node_keys, _empty_sparse_tensor_like(
            sparse_tensor=frontier,
            device=device,
        )

    valid_batch_idx = sorted_batch_idx[valid]
    valid_positions = positions[valid]
    valid_node_idx = sorted_node_idx[valid]

    node_index_sequences[valid_batch_idx, valid_positions] = valid_node_idx
    valid_mask[valid_batch_idx, valid_positions] = True

    inserted_counts = torch.zeros_like(next_positions)
    inserted_counts.scatter_add_(
        0,
        valid_batch_idx,
        torch.ones_like(valid_batch_idx, dtype=torch.long),
    )
    next_positions += inserted_counts

    valid_batch_node_keys = sorted_batch_node_keys[valid]
    valid_frontier = torch.sparse_coo_tensor(
        torch.stack([valid_batch_idx, valid_node_idx]),
        torch.ones(valid_node_idx.size(0), dtype=torch.float, device=device),
        size=frontier.shape,
        is_coalesced=True,
    )
    return (
        torch.cat([visited_batch_node_keys, valid_batch_node_keys]).sort()[0],
        valid_frontier,
    )


class PprSequenceGrids(NamedTuple):
    """Per-anchor PPR sequences on the padded ``[num_anchors, max_seq_len]`` grid.

    Attributes:
        node_index: Homogeneous node id of each token, -1 at padding.
        valid_mask: True at real tokens; each row is a prefix.
        ppr_weight: ``[num_anchors, max_seq_len, 1]`` PPR weight of each token's
            edge, or None if not requested. The anchor and padding have 0.
        ppr_relation_features: ``[num_anchors, max_seq_len, num_features]``
            relation features of each token's edge, or None if not requested.
        expanded_token_mask: Per-token bitmask of the PPR channels in which the
            anchor pushed the token's node, or None when not requested or without
            ``ppr_is_expanded`` flags. The anchor has every bit set.
    """

    node_index: Tensor
    valid_mask: Tensor
    ppr_weight: Optional[Tensor]
    ppr_relation_features: Optional[Tensor]
    expanded_token_mask: Optional[Tensor]


def build_ppr_sequence_grids(
    edge_index_dict: dict[EdgeType, Tensor],
    edge_attr_dict: dict[EdgeType, Tensor],
    ppr_is_expanded_dict: dict[EdgeType, Tensor],
    node_type_offsets: dict[NodeType, int],
    anchor_indices: Tensor,
    num_nodes: int,
    max_seq_len: int,
    include_anchor_first: bool,
    device: torch.device,
    return_edge_weights: bool,
    return_relation_features: bool,
    return_expanded_token_mask: bool,
    node_global_ids_dict: Optional[dict[NodeType, Tensor]] = None,
) -> PprSequenceGrids:
    """Builds each anchor's PPR sequence from the batch's ``"ppr"`` edges.

    The padded and packed encoder paths both use these grids, so both see the
    same tokens, PPR features and relation-filter mask.

    Tokens are ranked by descending PPR weight.

    Exact ties are common: forward push splits residual equally, so hop-1
    neighbours of different node types often share a score. They are broken by
    ``(destination node type name, global node id)``. That key does not depend
    on the batch, so a seed gets the same tokens in the same slots whether it is
    sampled in an ABLP batch or a node-only batch. Without ties the order is the
    descending-weight order, unchanged.

    The tie-break is deterministic but not neutral. When ``max_seq_len`` cuts
    inside a tie, the node type whose name sorts first wins, and within a type
    the lower global id wins. Renaming a node type can therefore change which
    tied tokens are kept.

    Only bit-identical weights tie. If two batches compute the same seed's score
    with a different float accumulation order, the weights can differ in the
    last bit and are then ordered by weight, not by this key.

    Args:
        edge_index_dict: Batch edges by edge type; only ``"ppr"`` relations are read.
        edge_attr_dict: Edge features by edge type; a ``"ppr"`` edge's first column
            is its weight and the rest are its relation features.
        ppr_is_expanded_dict: Per-edge ``ppr_is_expanded`` flags (or typed-PPR
            channel bitmasks) by edge type.
        node_type_offsets: Offset of each node type in the homogeneous ids.
        anchor_indices: Homogeneous node id of each anchor.
        num_nodes: Number of nodes over all node types.
        max_seq_len: Tokens per sequence, the anchor included.
        include_anchor_first: Whether each sequence starts with its anchor.
        device: Device of the returned tensors.
        return_edge_weights: Whether to return ``ppr_weight``.
        return_relation_features: Whether to return ``ppr_relation_features``.
        return_expanded_token_mask: Whether to build ``expanded_token_mask``.
            Only the relation edge lookup uses it, so callers without relation
            edge types can skip its construction.
        node_global_ids_dict: Global node ids by node type, for the canonical
            tie-break.
            A PPR destination type with edges but no ids falls back to the
            batch-local index, which is NOT batch-independent; a warning is
            logged once per node type.
            (default: None)

    Returns:
        The grids, see ``PprSequenceGrids``.
    """
    ppr_expanded_token_mask: Optional[Tensor] = None
    # Build the PPR sequence from the "ppr" edges only. When
    # include_sampled_edges is on, the batch also carries the original
    # relation edge types; those feed the relation-message channel via
    # lookup_pairwise_relation_indices and must not leak into the sequence.
    #
    # Gather just the "ppr" edges and remap their endpoints with the SAME
    # node_type_offsets the caller used for the node features, so the indices
    # line up with anchor_indices and num_nodes (both computed over every node
    # type).
    #
    # Canonical order: edge types sorted (an anchor's edges share its source
    # type, so this orders them by destination type name), and each type's
    # edges stably sorted by destination global id. The sequence builder breaks
    # equal weights by this edge order, so ties no longer depend on the batch's
    # edge type insertion order or local node numbering.
    ppr_edge_types = sorted(et for et in edge_index_dict if et[1] == "ppr")
    # Cast each destination type's global ids once, even when several source
    # types point at it.
    tie_key_ids_by_node_type: dict[NodeType, Tensor] = {}
    for ppr_edge_type in ppr_edge_types:
        destination_type = ppr_edge_type[2]
        if destination_type in tie_key_ids_by_node_type:
            continue
        if (
            node_global_ids_dict is not None
            and destination_type in node_global_ids_dict
        ):
            tie_key_ids_by_node_type[destination_type] = node_global_ids_dict[
                destination_type
            ].to(device=device, dtype=torch.long)
        elif (
            edge_index_dict[ppr_edge_type].size(1) > 0
            and destination_type not in _node_types_warned_without_global_ids
        ):
            _node_types_warned_without_global_ids.add(destination_type)
            logger.warning(
                f"PPR destination node type {destination_type!r} has no global node "
                "ids; exact PPR weight ties fall back to batch-local order, so its "
                "tokens' slots can depend on the batch."
            )
    ppr_edge_perms: dict[EdgeType, Optional[Tensor]] = {}
    ppr_source_indices: list[Tensor] = []
    ppr_target_indices: list[Tensor] = []
    ppr_edge_features: list[Tensor] = []
    for ppr_edge_type in ppr_edge_types:
        edge_index = edge_index_dict[ppr_edge_type].to(device=device, dtype=torch.long)
        edge_features = edge_attr_dict[ppr_edge_type].to(device)
        tie_keys = edge_index[1]
        if ppr_edge_type[2] in tie_key_ids_by_node_type:
            tie_keys = tie_key_ids_by_node_type[ppr_edge_type[2]][edge_index[1]]
        perm: Optional[Tensor] = None
        if tie_keys.numel() > 1:
            perm = torch.argsort(tie_keys, stable=True)
            edge_index = edge_index[:, perm]
            edge_features = edge_features[perm]
        ppr_edge_perms[ppr_edge_type] = perm
        ppr_source_indices.append(edge_index[0] + node_type_offsets[ppr_edge_type[0]])
        ppr_target_indices.append(edge_index[1] + node_type_offsets[ppr_edge_type[2]])
        ppr_edge_features.append(edge_features)
    ppr_edge_index = torch.stack(
        [torch.cat(ppr_source_indices), torch.cat(ppr_target_indices)]
    )
    (
        node_index_sequences,
        valid_mask,
        ppr_weight_sequences,
        ppr_relation_feature_sequences,
    ) = _build_sequence_layout_from_ppr_edges(
        edge_index=ppr_edge_index,
        edge_attr=torch.cat(ppr_edge_features, dim=0),
        anchor_indices=anchor_indices,
        max_seq_len=max_seq_len,
        include_anchor_first=include_anchor_first,
        num_nodes=num_nodes,
        device=device,
        return_edge_weights=return_edge_weights,
        return_relation_features=return_relation_features,
    )
    # Drop relation edges whose source token the anchor did not expand.
    # With include_sampled_edges, a co-seeded ABLP positive enters the
    # anchor's sequence as a residual top-up node the anchor never expanded;
    # its own push then supplies edges the anchor's solo sample never would.
    # The per-edge ppr_is_expanded flag marks which tokens the anchor pushed.
    # Each edge type's flags get its canonical permutation, so they stay aligned
    # with ppr_edge_index.
    permuted_is_expanded_parts: list[Tensor] = []
    if return_expanded_token_mask:
        for ppr_edge_type in ppr_edge_types:
            if ppr_edge_type not in ppr_is_expanded_dict:
                continue
            part = ppr_is_expanded_dict[ppr_edge_type].to(device=device)
            perm = ppr_edge_perms[ppr_edge_type]
            if perm is not None:
                part = part[perm]
            permuted_is_expanded_parts.append(part)
    if return_expanded_token_mask and len(permuted_is_expanded_parts) == len(
        ppr_edge_types
    ):
        ppr_edge_is_expanded = torch.cat(permuted_is_expanded_parts, dim=0).to(
            torch.long
        )
        anchor_batch_by_homo_idx = torch.full(
            (num_nodes,), -1, dtype=torch.long, device=device
        )
        anchor_batch_by_homo_idx[anchor_indices] = torch.arange(
            anchor_indices.size(0), device=device
        )
        edge_anchor_batch = anchor_batch_by_homo_idx[ppr_edge_index[0]]
        anchored = edge_anchor_batch >= 0
        # Membership via searchsorted over sorted (anchor, node) edge keys,
        # avoiding a dense (batch * num_nodes) scratch tensor.
        edge_keys = (
            edge_anchor_batch[anchored] * num_nodes + ppr_edge_index[1][anchored]
        )
        sorted_edge_keys, edge_sort_perm = torch.sort(edge_keys)
        sorted_edge_vals = ppr_edge_is_expanded[anchored][edge_sort_perm]
        ppr_expanded_token_mask = torch.zeros(
            valid_mask.shape, dtype=torch.long, device=device
        )
        token_batch, token_pos = torch.nonzero(valid_mask, as_tuple=True)
        token_nodes = node_index_sequences[token_batch, token_pos]
        if sorted_edge_keys.numel() > 0:
            token_keys = token_batch * num_nodes + token_nodes
            search = torch.searchsorted(sorted_edge_keys, token_keys).clamp(
                max=sorted_edge_keys.numel() - 1
            )
            matched = sorted_edge_keys[search] == token_keys
            token_expanded = torch.zeros_like(token_keys, dtype=torch.long)
            token_expanded[matched] = sorted_edge_vals[search[matched]]
            ppr_expanded_token_mask[token_batch, token_pos] = token_expanded
        if include_anchor_first and max_seq_len > 0:
            # The anchor pushes itself in every channel, so mark all bits set.
            ppr_expanded_token_mask[:, 0] = valid_mask[:, 0].to(torch.long) * -1
    return PprSequenceGrids(
        node_index=node_index_sequences,
        valid_mask=valid_mask,
        ppr_weight=ppr_weight_sequences,
        ppr_relation_features=ppr_relation_feature_sequences,
        expanded_token_mask=ppr_expanded_token_mask,
    )


def _build_sequence_layout_from_ppr_edges(
    edge_index: Tensor,
    edge_attr: Tensor,
    anchor_indices: Tensor,
    max_seq_len: int,
    include_anchor_first: bool,
    num_nodes: int,
    device: torch.device,
    return_edge_weights: bool = False,
    return_relation_features: bool = False,
) -> tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
    """Build sequences directly from outgoing PPR edges for each anchor.

    The sequence order is:
    1. Anchor node first, when ``include_anchor_first`` is True.
    2. Destination nodes reachable by outgoing ``"ppr"`` edges from that anchor,
       sorted by descending PPR weight, with equal weights in edge order.
    """
    batch_size = anchor_indices.size(0)
    valid_mask = torch.zeros(
        (batch_size, max_seq_len),
        dtype=torch.bool,
        device=device,
    )
    ppr_weight_sequences = None
    if return_edge_weights:
        ppr_weight_sequences = torch.zeros(
            (batch_size, max_seq_len, 1),
            dtype=torch.float,
            device=device,
        )
    ppr_relation_feature_sequences = None

    if include_anchor_first and max_seq_len > 0:
        start_pos = 1
    else:
        start_pos = 0

    if start_pos >= max_seq_len:
        node_index_sequences = torch.full(
            (batch_size, max_seq_len),
            fill_value=-1,
            dtype=torch.long,
            device=device,
        )
        if start_pos > 0:
            node_index_sequences[:, 0] = anchor_indices
            valid_mask[:, 0] = True
        return (
            node_index_sequences,
            valid_mask,
            ppr_weight_sequences,
            ppr_relation_feature_sequences,
        )

    edge_features = edge_attr.float()
    if edge_features.dim() == 1:
        edge_features = edge_features.unsqueeze(1)
    elif edge_features.dim() != 2:
        raise ValueError(
            f"PPR edge features must be 1D or 2D, got {tuple(edge_features.shape)}."
        )
    if edge_features.size(1) < 1:
        raise ValueError("PPR edge features must contain at least one weight column.")
    if return_relation_features:
        if edge_features.size(1) == 1:
            raise ValueError(
                f"Requested '{PPR_RELATION_FEATURES_NAME}' but PPR edge_attr only "
                "contains the scalar weight column."
            )

    anchor_batch_index_by_homo_idx = torch.full(
        (num_nodes,),
        fill_value=-1,
        dtype=torch.long,
        device=device,
    )
    anchor_batch_index_by_homo_idx[anchor_indices] = torch.arange(
        batch_size, device=device
    )
    anchor_batch_idx = anchor_batch_index_by_homo_idx[edge_index[0]]
    keep = anchor_batch_idx >= 0
    anchor_batch_idx = anchor_batch_idx[keep]
    dst_idx = edge_index[1][keep]
    edge_features = edge_features[keep]

    # Pad each anchor's edges, in edge order, into one row of a ``[batch_size,
    # num_candidates]`` table; at least one column, so the gathers below have
    # something to index.
    batch_order = torch.argsort(anchor_batch_idx, stable=True)
    sorted_batch_idx = anchor_batch_idx[batch_order]
    edge_counts = torch.bincount(sorted_batch_idx, minlength=batch_size)
    num_candidates = 1
    if edge_counts.numel() > 0:
        num_candidates = max(1, int(edge_counts.max()))
    group_starts = torch.cumsum(edge_counts, dim=0) - edge_counts
    column = (
        torch.arange(sorted_batch_idx.numel(), device=device)
        - group_starts[sorted_batch_idx].long()
    )
    candidates = torch.full(
        (batch_size, num_candidates), -1, dtype=torch.long, device=device
    )
    candidates[sorted_batch_idx, column] = dst_idx[batch_order]
    padded_features = edge_features.new_zeros(
        (batch_size, num_candidates, edge_features.size(1))
    )
    padded_features[sorted_batch_idx, column] = edge_features[batch_order]

    node_index_sequences, source, lengths = select_sequences(
        anchor_indices,
        candidates,
        max_seq_len,
        priority=-padded_features[:, :, 0],
        ties_by_column=True,
        include_anchor=include_anchor_first,
    )
    valid_mask = torch.arange(max_seq_len, device=device) < lengths.unsqueeze(1)
    # Anchor and padding tokens have no source edge; their payload is zero.
    has_edge = (source >= 0).unsqueeze(-1)
    token_features = padded_features.gather(
        1,
        source.clamp(min=0).unsqueeze(-1).expand(-1, -1, padded_features.size(-1)),
    ).masked_fill(~has_edge, 0.0)
    if return_edge_weights:
        ppr_weight_sequences = token_features[:, :, :1]
    if return_relation_features:
        ppr_relation_feature_sequences = token_features[:, :, 1:]

    return (
        node_index_sequences,
        valid_mask,
        ppr_weight_sequences,
        ppr_relation_feature_sequences,
    )


def _gather_sequences_from_node_indices(
    node_index_sequences: Tensor,
    node_features: Tensor,
    valid_mask: Tensor,
    padding_value: float,
) -> Tensor:
    """Gather node features into padded sequences using precomputed node indices.

    Args:
        node_index_sequences: (batch_size, max_seq_len) node indices
        node_features: (num_nodes, feature_dim) node features
        valid_mask: (batch_size, max_seq_len) bool tensor indicating valid positions
        padding_value: Value to use for padding

    Returns:
        (batch_size, max_seq_len, feature_dim) padded sequences.
    """
    batch_size, max_seq_len = node_index_sequences.shape
    feature_dim = node_features.size(-1)

    if feature_dim == 0 or node_features.size(0) == 0:
        return torch.full(
            (batch_size, max_seq_len, feature_dim),
            padding_value,
            dtype=node_features.dtype,
            device=node_features.device,
        )

    # A masked gather instead of bool-mask indexing: no nonzero, no host sync.
    # Padding positions read rows spread over the whole table rather than one
    # row, so the gather's backward does not pile every padding gradient (all
    # zero) onto a single row.
    spread_indices = (
        torch.arange(batch_size * max_seq_len, device=node_index_sequences.device)
        .view(batch_size, max_seq_len)
        .remainder(node_features.size(0))
    )
    gathered = node_features[
        torch.where(valid_mask, node_index_sequences, spread_indices)
    ]
    return gathered.masked_fill(~valid_mask.unsqueeze(-1), padding_value)


def _lookup_anchor_relative_features(
    anchor_indices: Tensor,
    node_index_sequences: Tensor,
    valid_mask: Tensor,
    csr_matrices: Optional[list[Tensor]],
    device: torch.device,
) -> Optional[Tensor]:
    """
    Look up anchor-relative sparse values for each valid token in the sequence.

    For each node in the sequence, this looks up the value PE[anchor_idx, node_idx]
    from each provided sparse CSR matrix. This captures the relationship between
    each sequence token and its anchor node (e.g., hop distance from anchor).

    Args:
        anchor_indices: (batch_size,) anchor node indices in homogeneous graph
        node_index_sequences: (batch_size, max_seq_len) node indices for each sequence position
        valid_mask: (batch_size, max_seq_len) bool tensor indicating valid positions
        csr_matrices: List of sparse CSR matrices, each (num_nodes, num_nodes)
        device: Device for output tensor

    Returns:
        features: (batch_size, max_seq_len, num_attrs) tensor where
            features[b, i, k] = csr_matrices[k][anchor_indices[b], node_index_sequences[b, i]]
            for valid positions, 0.0 for padding positions.
        Returns None if csr_matrices is empty or None.

    Example:
        # batch_size=2, max_seq_len=4, num_attrs=1 (e.g., hop_distance)
        # anchor_indices = [10, 20]  (anchor nodes)
        # node_index_sequences = [[10, 5, 7, -1],   # anchor 10's sequence
        #                         [20, 3, 8, 9]]    # anchor 20's sequence
        # valid_mask = [[T, T, T, F], [T, T, T, T]]
        #
        # Output shape: (2, 4, 1)
        # features[0, :, 0] = [hop_dist[10,10], hop_dist[10,5], hop_dist[10,7], 0.0]
        # features[1, :, 0] = [hop_dist[20,20], hop_dist[20,3], hop_dist[20,8], hop_dist[20,9]]
    """
    if not csr_matrices:
        return None

    batch_size, max_seq_len = node_index_sequences.shape
    num_attrs = len(csr_matrices)
    features = torch.zeros(
        (batch_size, max_seq_len, num_attrs),
        dtype=torch.float,
        device=device,
    )

    if not valid_mask.any():
        return features

    valid_batch_idx, valid_pos_idx = torch.nonzero(valid_mask, as_tuple=True)
    valid_node_idx = node_index_sequences[valid_mask]
    anchor_for_entry = anchor_indices[valid_batch_idx]

    for attr_idx, pe_matrix in enumerate(csr_matrices):
        pe_values = lookup_csr_values(
            csr_matrix=pe_matrix,
            row_indices=anchor_for_entry,
            col_indices=valid_node_idx,
        )
        features[valid_batch_idx, valid_pos_idx, attr_idx] = pe_values

    return features


def lookup_pairwise_relative_features(
    node_index_sequences: Int[Tensor, "batch seq"],
    valid_mask: Bool[Tensor, "batch seq"],
    csr_matrices: Optional[list[Tensor]],
    attr_names: Optional[list[str]],
    device: torch.device,
) -> tuple[
    Optional[Float32[Tensor, "batch seq seq num_attrs"]],
    Optional[Int64[Tensor, "num_nonmissing_pairs 3"]],
]:
    """
    Look up pairwise sparse values for each valid token pair in the sequence.

    For each pair of nodes (i, j) in the sequence, this looks up the value
    PE[node_i, node_j] from each provided sparse CSR matrix. This captures
    pairwise relationships between all sequence tokens (e.g., random walk
    structural encoding between any two nodes).

    The output is typically used as attention bias in Graph Transformers,
    added to attention scores before softmax.

    Args:
        node_index_sequences: (batch_size, max_seq_len) node indices for each sequence position
        valid_mask: (batch_size, max_seq_len) bool tensor indicating valid positions
        csr_matrices: List of sparse CSR matrices, each (num_nodes, num_nodes)
        attr_names: Optional names for the pairwise attributes. Used only to
            produce clearer error messages when multiple attrs disagree on
            sparse support.
        device: Device for output tensor

    Returns:
        features: (batch_size, max_seq_len, max_seq_len, num_attrs) tensor where
            features[b, i, j, k] = csr_matrices[k][node_index_sequences[b, i], node_index_sequences[b, j]]
            for valid (i, j) pairs, 0.0 for padding positions.
        nonmissing_indices: (num_nonmissing_pairs, 3) long tensor containing
            ``(batch_idx, row_pos, col_pos)`` coordinates for valid diagonal
            self pairs and valid sparse entries. Missing non-self pairs and
            padding are omitted.
        Returns (None, None) if csr_matrices is empty.

    Example:
        # batch_size=2, max_seq_len=3, num_attrs=1 (e.g., random_walk_se)
        # node_index_sequences = [[10, 5, 7],   # anchor 0's sequence
        #                         [20, 3, -1]]  # anchor 1's sequence (padded)
        # valid_mask = [[T, T, T], [T, T, F]]
        #
        # Output shape: (2, 3, 3, 1)
        #
        # For batch 0 (all valid), features[0, :, :, 0] is a 3x3 matrix:
        #        node 10    node 5    node 7
        # node 10 [PE[10,10], PE[10,5], PE[10,7]]
        # node 5  [PE[5,10],  PE[5,5],  PE[5,7]]
        # node 7  [PE[7,10],  PE[7,5],  PE[7,7]]
        #
        # For batch 1 (position 2 is padding), features[1, :, :, 0]:
        #        node 20    node 3    (pad)
        # node 20 [PE[20,20], PE[20,3], 0.0]
        # node 3  [PE[3,20],  PE[3,3],  0.0]
        # (pad)   [0.0,       0.0,      0.0]
    """
    if not csr_matrices:
        return None, None

    batch_size, max_seq_len = node_index_sequences.shape
    num_attrs = len(csr_matrices)
    features = torch.zeros(
        (batch_size, max_seq_len, max_seq_len, num_attrs),
        dtype=torch.float,
        device=device,
    )

    pair_valid_mask = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
    if not pair_valid_mask.any():
        return features, torch.zeros((0, 3), dtype=torch.long, device=device)

    valid_batch_indices, valid_row_positions, valid_col_positions = torch.nonzero(
        pair_valid_mask,
        as_tuple=True,
    )
    valid_row_indices = node_index_sequences[
        valid_batch_indices,
        valid_row_positions,
    ]
    valid_col_indices = node_index_sequences[
        valid_batch_indices,
        valid_col_positions,
    ]
    self_pair_mask = valid_row_positions == valid_col_positions

    first_attr_name = attr_names[0] if attr_names else "attr_0"
    nonmissing_support: Optional[Tensor] = None
    for attr_idx, pe_matrix in enumerate(csr_matrices):
        pe_values, found_mask = _lookup_csr_values_and_found(
            csr_matrix=pe_matrix,
            row_indices=valid_row_indices,
            col_indices=valid_col_indices,
        )
        features[
            valid_batch_indices,
            valid_row_positions,
            valid_col_positions,
            attr_idx,
        ] = pe_values
        attr_nonmissing_support = found_mask | self_pair_mask
        if attr_idx == 0:
            nonmissing_support = attr_nonmissing_support
            continue
        if nonmissing_support is None or not torch.equal(
            nonmissing_support,
            attr_nonmissing_support,
        ):
            attr_name = attr_names[attr_idx] if attr_names else f"attr_{attr_idx}"
            raise ValueError(
                "Pairwise attention bias attributes must share identical "
                "nonmissing support after treating valid diagonal self pairs "
                f"as nonmissing, but '{first_attr_name}' and '{attr_name}' "
                "differ."
            )

    assert nonmissing_support is not None
    pairwise_nonmissing_indices = torch.stack(
        [
            valid_batch_indices[nonmissing_support],
            valid_row_positions[nonmissing_support],
            valid_col_positions[nonmissing_support],
        ],
        dim=1,
    )
    return features, pairwise_nonmissing_indices


def lookup_pairwise_relation_indices(
    edge_index_dict: dict[EdgeType, Tensor],
    node_index_sequences: Int[Tensor, "batch seq"],
    valid_mask: Bool[Tensor, "batch seq"],
    relation_edge_types: Optional[list[GiGLEdgeType]],
    node_type_offsets: dict[NodeType, int],
    num_nodes: int,
    device: torch.device,
    expanded_token_mask: Optional[Int[Tensor, "batch seq"]] = None,
    relation_channel_masks: Optional[dict[EdgeType, int]] = None,
    frontier_batch_node_keys: Optional[Int[Tensor, "num_frontier_keys"]] = None,
    sampling_direction: Literal["in", "out"] = "out",
) -> Optional[Int64[Tensor, "num_relation_edges 4"]]:
    """Build sparse relation coordinates for valid token pairs.

    For a directed edge ``source -> target``, attention uses ``query=target`` and
    ``key=source`` so relation-aware attention follows message-passing
    orientation.

    If ``frontier_batch_node_keys`` is given (sorted ``batch_idx * num_nodes +
    node_idx`` keys), an edge is kept only when its expanded endpoint is in
    that anchor's frontier. K-hop sequences pass this so relation edges match
    the anchor's own sample; PPR sequences pass ``None``.

    If ``expanded_token_mask`` is given (a per-token bitmask of the PPR channels
    that pushed each token's node), an edge is kept only when the anchor expanded
    its owner -- the query/target position, since GLT reverses sampled edges in
    collation. For typed PPR, ``relation_channel_masks`` maps an edge type to the
    channels allowed to fetch it, so the edge is kept only when the owner was
    pushed in one of those channels. PPR sequences pass these; k-hop passes
    ``None``.

    Args:
        edge_index_dict: Edge index tensors keyed by edge type tuple.
        node_index_sequences: Node ids of each sequence token.
        valid_mask: True for real (non-padding) tokens.
        relation_edge_types: Edge types that define the relation ids, in order.
        node_type_offsets: Offset of each node type in the homogeneous node id
            space.
        num_nodes: Total number of nodes in the homogeneous node id space.
        device: Device for the returned tensor.
        expanded_token_mask: Optional per-token bitmask of the PPR channels that
            pushed each token's node.
        relation_channel_masks: Optional map from edge type to the allowed PPR
            channel bitmask.
        frontier_batch_node_keys: Optional sorted ``batch_idx * num_nodes +
            node_idx`` keys of the anchor frontier.
        sampling_direction: Whether sampled edges point ``"out"`` from or ``"in"``
            to the expanded node.

    Returns:
        ``[N, 4]`` unique ``(batch, query, key, relation)`` rows sorted by
        relation, then ``(batch, query, key)``; ``[0, 4]`` if there are none, and
        ``None`` without relation edge types.
    """
    if not relation_edge_types:
        return None

    token_occurrences = _build_token_occurrence_index(
        node_index_sequences=node_index_sequences,
        valid_mask=valid_mask,
        num_nodes=num_nodes,
        device=device,
    )
    if token_occurrences.batch_indices.numel() == 0:
        return torch.zeros((0, 4), dtype=torch.long, device=device)

    # All relation edges go through the matcher together, so the host syncs do not
    # grow with the number of relations. This holds every relation's intermediates
    # at once instead of one relation's at a time.
    source_parts: list[Tensor] = []
    target_parts: list[Tensor] = []
    edge_relation_parts: list[Tensor] = []
    for relation_idx, edge_type in enumerate(relation_edge_types):
        edge_type_tuple = edge_type.tuple_repr()
        if edge_type_tuple not in edge_index_dict:
            continue

        edge_index = edge_index_dict[edge_type_tuple].to(
            device=device,
            dtype=torch.long,
        )
        if edge_index.numel() == 0:
            continue

        src_offset = int(node_type_offsets[edge_type.src_node_type])
        dst_offset = int(node_type_offsets[edge_type.dst_node_type])
        source_parts.append(edge_index[0] + src_offset)
        target_parts.append(edge_index[1] + dst_offset)
        edge_relation_parts.append(
            torch.full(
                (edge_index.size(1),), relation_idx, dtype=torch.long, device=device
            )
        )

    if not source_parts:
        return torch.zeros((0, 4), dtype=torch.long, device=device)
    edge_relations = torch.cat(edge_relation_parts)
    (
        edge_indices,
        batch_indices,
        query_positions,
        key_positions,
    ) = _match_directed_edges_to_token_pairs(
        source_indices=torch.cat(source_parts),
        target_indices=torch.cat(target_parts),
        token_occurrences=token_occurrences,
        num_nodes=num_nodes,
        device=device,
    )
    matched_relations = edge_relations[edge_indices]
    keep = torch.ones_like(edge_indices, dtype=torch.bool)
    if frontier_batch_node_keys is not None:
        expanded_positions = key_positions
        if sampling_direction == "in":
            expanded_positions = query_positions
        keep &= _sorted_contains(
            sorted_values=frontier_batch_node_keys,
            values=batch_indices * num_nodes
            + node_index_sequences[batch_indices, expanded_positions],
        )
    if expanded_token_mask is not None:
        # Keep a relation only when the anchor's own push expanded the OWNER --
        # the fetched node, which ppr_is_expanded describes. GLT reverses sampled
        # edges in collation, so the owner is the target (query) position, not
        # the source/key. For typed PPR the mask is a per-node channel bitmask:
        # keep the edge only if the anchor pushed the owner in a channel whose
        # allowlist contains this edge type (relation_channel_mask). Untyped PPR
        # has no channel mask, so any nonzero (pushed) owner passes.
        owner_mask = expanded_token_mask[batch_indices, query_positions]
        # -1 sets every channel bit, so a relation without a channel mask keeps
        # any pushed owner.
        channel_masks: list[int] = []
        for edge_type in relation_edge_types:
            channel_mask = -1
            if (
                relation_channel_masks is not None
                and edge_type.tuple_repr() in relation_channel_masks
            ):
                channel_mask = relation_channel_masks[edge_type.tuple_repr()]
            channel_masks.append(channel_mask)
        relation_channel_mask_values = torch.tensor(
            channel_masks, dtype=torch.long, device=device
        )
        keep &= (owner_mask & relation_channel_mask_values[matched_relations]) != 0
    matches = torch.stack(
        [matched_relations, batch_indices, query_positions, key_positions],
        dim=1,
    )[keep]
    if matches.size(0) == 0:
        return torch.zeros((0, 4), dtype=torch.long, device=device)
    # Unique rows ordered by relation, then (batch, query, key).
    return torch.unique(matches, dim=0)[:, [1, 2, 3, 0]]


def _get_sampled_frontier_batch_node_keys(
    anchor_indices: Tensor,
    edge_index: Tensor,
    num_nodes: int,
    hop_distance: int,
    device: torch.device,
) -> Tensor:
    """Return sorted ``batch_idx * num_nodes + node_idx`` keys for nodes fewer
    than ``hop_distance`` hops from each anchor.

    These are the nodes a k-hop sampler expands for that anchor, so their
    sampled edges match the anchor's own sample. ``edge_index`` must already
    point in the traversal direction.
    """
    if hop_distance <= 0:
        return torch.zeros((0,), dtype=torch.long, device=device)
    frontier = _get_k_hop_neighbors_sparse(
        anchor_indices=anchor_indices,
        edge_index=edge_index,
        num_nodes=num_nodes,
        k=hop_distance - 1,
        device=device,
    )
    batch_idx, node_idx = frontier.indices()
    # Coalesced COO indices are row-major sorted, so the keys are sorted too.
    return batch_idx * num_nodes + node_idx


def _sorted_contains(sorted_values: Tensor, values: Tensor) -> Tensor:
    """Return a bool mask of which ``values`` appear in ``sorted_values``."""
    if sorted_values.numel() == 0:
        return torch.zeros_like(values, dtype=torch.bool)
    positions = torch.searchsorted(sorted_values, values).clamp(
        max=sorted_values.numel() - 1
    )
    return sorted_values[positions] == values


def _build_token_occurrence_index(
    node_index_sequences: Tensor,
    valid_mask: Tensor,
    num_nodes: int,
    device: torch.device,
) -> _TokenOccurrenceIndex:
    """Index valid sequence tokens for sparse directed-edge to token matching."""
    token_batch_indices, token_positions = torch.nonzero(valid_mask, as_tuple=True)
    token_batch_indices = token_batch_indices.to(device=device, dtype=torch.long)
    token_positions = token_positions.to(device=device, dtype=torch.long)
    token_node_indices = node_index_sequences[token_batch_indices, token_positions].to(
        device=device,
        dtype=torch.long,
    )

    sorted_token_node_indices, node_sort_perm = torch.sort(token_node_indices)
    token_batch_node_keys = token_batch_indices * num_nodes + token_node_indices
    sorted_token_batch_node_keys, batch_node_sort_perm = torch.sort(
        token_batch_node_keys
    )

    return _TokenOccurrenceIndex(
        batch_indices=token_batch_indices,
        positions=token_positions,
        node_indices=token_node_indices,
        sorted_node_indices=sorted_token_node_indices,
        node_sort_perm=node_sort_perm,
        sorted_batch_node_keys=sorted_token_batch_node_keys,
        batch_node_sort_perm=batch_node_sort_perm,
    )


def _match_directed_edges_to_token_pairs(
    source_indices: Tensor,
    target_indices: Tensor,
    token_occurrences: _TokenOccurrenceIndex,
    num_nodes: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Map ``source -> target`` graph edges onto valid sequence coordinates.

    Returns the matched edge index, batch index, query position and key position,
    one entry per matched token pair.
    """
    empty = torch.zeros((0,), dtype=torch.long, device=device)
    if source_indices.numel() == 0 or token_occurrences.batch_indices.numel() == 0:
        return empty, empty, empty, empty

    source_indices = source_indices.to(device=device, dtype=torch.long)
    target_indices = target_indices.to(device=device, dtype=torch.long)

    target_lower_bounds = torch.searchsorted(
        token_occurrences.sorted_node_indices,
        target_indices,
        right=False,
    )
    target_upper_bounds = torch.searchsorted(
        token_occurrences.sorted_node_indices,
        target_indices,
        right=True,
    )
    target_match_counts = target_upper_bounds - target_lower_bounds
    matched_edge_mask = target_match_counts > 0
    if not matched_edge_mask.any():
        return empty, empty, empty, empty

    matched_edge_indices = torch.nonzero(matched_edge_mask, as_tuple=True)[0]
    matched_target_counts = target_match_counts[matched_edge_indices]
    total_target_matches = int(matched_target_counts.sum().item())
    repeated_target_edge_indices = torch.repeat_interleave(
        matched_edge_indices,
        matched_target_counts,
        output_size=total_target_matches,
    )
    repeated_target_lower_bounds = torch.repeat_interleave(
        target_lower_bounds[matched_edge_indices],
        matched_target_counts,
        output_size=total_target_matches,
    )
    target_group_start_offsets = torch.repeat_interleave(
        torch.cumsum(matched_target_counts, dim=0) - matched_target_counts,
        matched_target_counts,
        output_size=total_target_matches,
    )
    target_sorted_positions = (
        repeated_target_lower_bounds
        + torch.arange(total_target_matches, device=device, dtype=torch.long)
        - target_group_start_offsets
    )
    target_token_indices = token_occurrences.node_sort_perm[target_sorted_positions]
    target_batch_indices = token_occurrences.batch_indices[target_token_indices]
    target_query_positions = token_occurrences.positions[target_token_indices]

    source_query_keys = (
        target_batch_indices * num_nodes + source_indices[repeated_target_edge_indices]
    )
    source_lower_bounds = torch.searchsorted(
        token_occurrences.sorted_batch_node_keys,
        source_query_keys,
        right=False,
    )
    source_upper_bounds = torch.searchsorted(
        token_occurrences.sorted_batch_node_keys,
        source_query_keys,
        right=True,
    )
    source_match_counts = source_upper_bounds - source_lower_bounds
    matched_target_mask = source_match_counts > 0
    if not matched_target_mask.any():
        return empty, empty, empty, empty

    matched_target_indices = torch.nonzero(matched_target_mask, as_tuple=True)[0]
    matched_source_counts = source_match_counts[matched_target_indices]
    total_source_matches = int(matched_source_counts.sum().item())
    repeated_target_indices = torch.repeat_interleave(
        matched_target_indices,
        matched_source_counts,
        output_size=total_source_matches,
    )
    repeated_source_lower_bounds = torch.repeat_interleave(
        source_lower_bounds[matched_target_indices],
        matched_source_counts,
        output_size=total_source_matches,
    )
    source_group_start_offsets = torch.repeat_interleave(
        torch.cumsum(matched_source_counts, dim=0) - matched_source_counts,
        matched_source_counts,
        output_size=total_source_matches,
    )
    source_sorted_positions = (
        repeated_source_lower_bounds
        + torch.arange(total_source_matches, device=device, dtype=torch.long)
        - source_group_start_offsets
    )
    source_token_indices = token_occurrences.batch_node_sort_perm[
        source_sorted_positions
    ]

    return (
        repeated_target_edge_indices[repeated_target_indices],
        target_batch_indices[repeated_target_indices],
        target_query_positions[repeated_target_indices],
        token_occurrences.positions[source_token_indices],
    )


def _get_k_hop_neighbors_sparse(
    anchor_indices: Tensor,
    edge_index: Tensor,
    num_nodes: int,
    k: int,
    device: torch.device,
) -> Tensor:
    """
    Get k-hop reachable nodes for all anchors using sparse matrix multiplication.

    Follows the same efficient pattern as AddHeteroRandomWalkPE: simple sparse
    matrix powers to accumulate reachability without expensive membership checks.

    Args:
        anchor_indices: (batch_size,) anchor node indices
        edge_index: (2, num_edges) edge index
        num_nodes: Total number of nodes
        k: Number of hops
        device: Device for tensors

    Returns:
        reachable: (batch_size, num_nodes) sparse tensor, non-zero if node is reachable within k hops
    """
    batch_size = anchor_indices.size(0)

    # Build sparse adjacency matrix (binarized) - coalesce once
    adj = _binarize_sparse_tensor(
        sparse_tensor=to_torch_sparse_tensor(edge_index, size=(num_nodes, num_nodes)),
        device=device,
    )

    # Initialize: sparse matrix where row i has a 1 at column anchor_indices[i]
    reachable = torch.sparse_coo_tensor(
        torch.stack(
            [
                torch.arange(batch_size, device=device),
                anchor_indices,
            ]
        ),
        torch.ones(batch_size, device=device, dtype=torch.float),
        size=(batch_size, num_nodes),
        is_coalesced=True,
    )

    current = reachable

    for _ in range(k):
        # Expand: current @ adj gives nodes reachable in one more hop
        current = torch.sparse.mm(current, adj)

        if current._nnz() == 0:
            break

        # Accumulate into reachable
        reachable = reachable + current

    # Coalesce and binarize final result
    return _binarize_sparse_tensor(sparse_tensor=reachable, device=device)


def lookup_csr_values(
    csr_matrix: Tensor,
    row_indices: Int[Tensor, "num_lookups"],
    col_indices: Int[Tensor, "num_lookups"],
    default_value: float = 0.0,
) -> Float32[Tensor, "num_lookups"]:
    """
    Look up values in a CSR sparse matrix for given (row, col) pairs.

    Vectorized CSR lookup: for each query, slice the row and search for the column.
    Time complexity: O(n * avg_nnz_per_row), typically O(n) for sparse matrices.

    Args:
        csr_matrix: (num_rows, num_cols) sparse CSR tensor
        row_indices: (n,) row indices to look up
        col_indices: (n,) column indices to look up
        default_value: Value for missing entries (default: 0.0)

    Returns:
        (n,) values from csr_matrix[row, col], or default_value if not present
    """
    values, _ = _lookup_csr_values_and_found(
        csr_matrix=csr_matrix,
        row_indices=row_indices,
        col_indices=col_indices,
        default_value=default_value,
    )
    return values


def lookup_csr_values_without_host_sync(
    csr_matrix: Tensor,
    row_indices: Tensor,
    col_indices: Tensor,
) -> Tensor:
    """Looks up ``csr_matrix[row, col]`` for each (row, col) pair, with no host read.

    Gives the same values as ``lookup_csr_values``, which reads the longest
    queried row's length back from the device. This version sorts the matrix's
    ``row * num_cols + col`` keys and binary-searches them instead, so it costs
    no host read and its output shape does not depend on the data.

    Example:
        >>> matrix = torch.tensor([[0.0, 2.0], [3.0, 0.0]]).to_sparse_csr()
        >>> lookup_csr_values_without_host_sync(
        ...     matrix, torch.tensor([0, 1, 1]), torch.tensor([1, 0, 1])
        ... ).tolist()
        [2.0, 3.0, 0.0]

    Args:
        csr_matrix: ``[num_rows, num_cols]`` sparse CSR tensor.
        row_indices: ``[n]`` row of each query.
        col_indices: ``[n]`` column of each query.

    Returns:
        ``[n]`` float values, 0 where the matrix has no entry.
    """
    values = csr_matrix.values()
    num_entries = values.numel()
    if num_entries == 0:
        return torch.zeros(row_indices.shape, dtype=torch.float, device=values.device)
    num_rows, num_cols = csr_matrix.shape
    crow_indices = csr_matrix.crow_indices().long()
    entry_rows = torch.repeat_interleave(
        torch.arange(num_rows, device=values.device),
        crow_indices.diff(),
        output_size=num_entries,
    )
    # Sorting keeps the search valid when a row's columns are not sorted.
    entry_keys, entry_order = torch.sort(
        entry_rows * num_cols + csr_matrix.col_indices().long()
    )
    query_keys = row_indices.long() * num_cols + col_indices.long()
    positions = torch.searchsorted(entry_keys, query_keys).clamp(max=num_entries - 1)
    found = entry_keys[positions] == query_keys
    return torch.where(found, values[entry_order[positions]].float(), 0.0)


def _lookup_csr_values_and_found(
    csr_matrix: Tensor,
    row_indices: Tensor,
    col_indices: Tensor,
    default_value: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """
    Look up values in a CSR sparse matrix and report which entries were present.

    Returns both the looked-up values and a boolean found-mask so callers can
    distinguish missing sparse entries from explicit zero-valued entries.
    """
    n = row_indices.size(0)
    device = row_indices.device

    if n == 0:
        return (
            torch.zeros(0, device=device, dtype=torch.float),
            torch.zeros(0, device=device, dtype=torch.bool),
        )

    crow_indices = csr_matrix.crow_indices()
    col_indices_csr = csr_matrix.col_indices()
    values_csr = csr_matrix.values()

    # Get row start/end pointers
    row_starts = crow_indices[row_indices]
    row_ends = crow_indices[row_indices + 1]
    row_lengths = row_ends - row_starts
    max_row_len = row_lengths.max().item()

    if max_row_len == 0:
        return (
            torch.full((n,), default_value, device=device, dtype=torch.float),
            torch.zeros((n,), device=device, dtype=torch.bool),
        )

    # Build offset matrix: (n, max_row_len)
    offsets = row_starts.unsqueeze(1) + torch.arange(max_row_len, device=device)
    valid_mask = offsets < row_ends.unsqueeze(1)

    # Safe indexing with clamping
    nnz = col_indices_csr.size(0)
    offsets_clamped = offsets.clamp(max=max(nnz - 1, 0))

    # Get columns at offsets and find matches
    cols_at_offsets = col_indices_csr[offsets_clamped]
    col_matches = (cols_at_offsets == col_indices.unsqueeze(1)) & valid_mask

    # Find which queries have matches
    found = col_matches.any(dim=1)

    # Initialize output
    result = torch.full((n,), default_value, device=device, dtype=torch.float)

    if found.any():
        # Get match positions and retrieve values
        match_offsets = col_matches.float().argmax(dim=1)
        value_indices = row_starts[found] + match_offsets[found]
        result[found] = values_csr[value_indices].float()

    return result, found
