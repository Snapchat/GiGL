"""Graph Transformer encoder for heterogeneous graphs.

Adapted from RelGT's LocalModule (https://github.com/snap-stanford/relgt).
Converts heterogeneous graph data into fixed-length sequences via
``heterodata_to_graph_transformer_input``, processes through a stack of pre-norm
transformer encoder layers, then produces per-node embeddings via configurable
anchor or anchor-neighbor readout.

Conforms to the same forward interface as ``HGT`` and ``SimpleHGN`` in
``gigl.src.common.models.pyg.heterogeneous``, making it a drop-in
replacement as the encoder in ``LinkPredictionGNN``.
"""

import math
from typing import Callable, Final, Literal, Optional, Sequence, Union, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.data.hetero_data
from jaxtyping import Bool, Float, Int64
from torch import Tensor
from torch_geometric.utils import softmax

from gigl.common.logger import Logger
from gigl.nn.packed_attention import (
    PackedAttentionBias,
    layout_buckets,
    packed_attention,
    per_pair_bias_num_cells,
    per_pair_linear_index,
    per_pair_sequence_offsets,
)
from gigl.src.common.types.graph_data import EdgeType, NodeType
from gigl.transforms.graph_transformer import (
    HOP_DISTANCE_FEATURE_NAME,
    PPR_EXPANDED_FEATURE_NAME,
    PPR_RELATION_FEATURES_NAME,
    PPR_WEIGHT_FEATURE_NAME,
    SequenceAuxiliaryData,
    TokenInputData,
    build_ppr_sequence_grids,
    concat_tensors,
    get_node_global_ids_dict,
    get_node_type_offsets,
    get_sparse_feature_matrices,
    lookup_csr_values,
    lookup_csr_values_without_host_sync,
    lookup_pairwise_relation_indices,
    lookup_pairwise_relative_features,
    tensors_to_graph_transformer_input,
    to_homogeneous_edge_index,
    validate_ppr_sequence_input,
    validate_reserved_anchor_feature_usage,
)
from gigl.transforms.sequence_layout import (
    PackedLayout,
    PackedRelationEdges,
    RelationSegment,
    pack_sequences,
)
from gigl.transforms.static_khop import KhopLayoutTooLargeError, pack_khop_layout

logger = Logger()

# The dtypes the CUDA varlen attention kernel supports.
_PACKED_KERNEL_DTYPES: Final[tuple[torch.dtype, ...]] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def _get_node_type_positional_encodings(
    data: torch_geometric.data.hetero_data.HeteroData,
    node_type: NodeType,
    pe_attr_names: list[str],
    device: torch.device,
) -> Tensor:
    """Collect concatenated node-level PE for a single node type."""
    pe_parts = []
    sorted_node_types = sorted(data.node_types)
    node_store = data[node_type]

    for attr_name in pe_attr_names:
        if hasattr(node_store, attr_name):
            pe_parts.append(getattr(node_store, attr_name).to(device))
            continue

        attr_dim = None
        for other_node_type in sorted_node_types:
            other_store = data[other_node_type]
            if hasattr(other_store, attr_name):
                attr_dim = getattr(other_store, attr_name).size(-1)
                break
        if attr_dim is None:
            raise ValueError(
                f"Positional encoding '{attr_name}' not found in any node type."
            )
        pe_parts.append(torch.zeros(node_store.num_nodes, attr_dim, device=device))

    return torch.cat(pe_parts, dim=-1)


def _build_sinusoidal_sequence_position_table(
    max_seq_len: int,
    hid_dim: int,
) -> Tensor:
    """Build a standard sinusoidal absolute position table."""
    positions = torch.arange(max_seq_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, hid_dim, 2, dtype=torch.float) * (-math.log(10000.0) / hid_dim)
    )

    position_table = torch.zeros(max_seq_len, hid_dim, dtype=torch.float)
    position_table[:, 0::2] = torch.sin(positions * div_term)
    if hid_dim > 1:
        position_table[:, 1::2] = torch.cos(
            positions * div_term[: position_table[:, 1::2].shape[1]]
        )
    return position_table


# Supported activation functions for FeedForwardNetwork
_ACTIVATION_FNS = {
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "silu": nn.SiLU,  # Also known as Swish
    "tanh": nn.Tanh,
}

# XGLU activations use a gating mechanism: activation(xW) * xV
# where W and V are separate linear projections
_XGLU_BASE_ACTIVATIONS = {
    "geglu": F.gelu,
    "swiglu": F.silu,
    "reglu": F.relu,
}


class FeedForwardNetwork(nn.Module):
    """Two-layer feed-forward network with configurable activation.

    Supports standard activations (GELU, ReLU, SiLU) and XGLU family
    (SwiGLU, GeGLU, ReGLU) which use a gating mechanism.

    Note: This module does NOT include LayerNorm. Normalization should be
    applied externally (e.g., pre-norm in the transformer layer).

    Adapted from RelGT's FeedForwardNetwork.

    Args:
        model_dim: Model (input and output) dimension of the FFN.
        feedforward_dim: Inner dimension of the two-layer MLP.
        dropout_rate: Dropout probability applied after each linear layer.
        activation: Activation function name. Supported values:
            - Standard: "gelu" (default), "relu", "silu", "tanh"
            - XGLU family: "geglu", "swiglu", "reglu"
            XGLU activations use gating: activation(xW) * xV, which requires
            projecting to 2x feedforward_dim internally.
    """

    def __init__(
        self,
        model_dim: int,
        feedforward_dim: int,
        dropout_rate: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self._activation_name = activation.lower()

        # Validate activation
        if (
            self._activation_name not in _ACTIVATION_FNS
            and self._activation_name not in _XGLU_BASE_ACTIVATIONS
        ):
            supported = sorted(
                set(_ACTIVATION_FNS.keys()) | set(_XGLU_BASE_ACTIVATIONS.keys())
            )
            raise ValueError(
                f"Unsupported activation '{activation}'. Supported: {supported}"
            )

        self._is_xglu = self._activation_name in _XGLU_BASE_ACTIVATIONS

        # Type declarations for optional attributes
        self._xglu_base_activation: Optional[Callable[..., Tensor]] = None
        self._linear_in: Optional[nn.Linear] = None
        self._dropout_in: Optional[nn.Dropout] = None
        self._linear_out: Optional[nn.Linear] = None
        self._dropout_out: Optional[nn.Dropout] = None
        self._ffn: Optional[nn.Sequential] = None

        if self._is_xglu:
            # XGLU: project to 2x feedforward_dim, split, apply gating
            self._xglu_base_activation = cast(
                Callable[..., Tensor], _XGLU_BASE_ACTIVATIONS[self._activation_name]
            )
            self._linear_in = nn.Linear(model_dim, feedforward_dim * 2)
            self._dropout_in = nn.Dropout(dropout_rate)
            self._linear_out = nn.Linear(feedforward_dim, model_dim)
            self._dropout_out = nn.Dropout(dropout_rate)
        else:
            # Standard activation
            activation_fn = _ACTIVATION_FNS[self._activation_name]
            self._ffn = nn.Sequential(
                nn.Linear(model_dim, feedforward_dim),
                activation_fn(),
                nn.Dropout(dropout_rate),
                nn.Linear(feedforward_dim, model_dim),
                nn.Dropout(dropout_rate),
            )

    def reset_parameters(self) -> None:
        """Reinitialize all learnable parameters."""
        if self._is_xglu:
            assert self._linear_in is not None
            assert self._linear_out is not None
            nn.init.xavier_uniform_(self._linear_in.weight)
            nn.init.zeros_(self._linear_in.bias)
            nn.init.xavier_uniform_(self._linear_out.weight)
            nn.init.zeros_(self._linear_out.bias)
        else:
            # Use xavier + zero bias for consistency with XGLU path and
            # GraphTransformerEncoderLayer (standard Transformer practice)
            assert self._ffn is not None
            for layer in self._ffn:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(
        self, x: Float[Tensor, "*tokens model_dim"]
    ) -> Float[Tensor, "*tokens model_dim"]:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(..., model_dim)``. The network applies per
                token, so padded ``(batch, seq, model_dim)`` and packed
                ``(tokens, model_dim)`` inputs both work.

        Returns:
            Output tensor with the same shape as ``x``.
        """
        if self._is_xglu:
            # XGLU gating: activation(x @ W1) * (x @ W2)
            # where W1 and W2 are the two halves of linear_in
            assert self._xglu_base_activation is not None
            assert self._linear_in is not None
            assert self._dropout_in is not None
            assert self._linear_out is not None
            assert self._dropout_out is not None
            x_proj = self._linear_in(x)  # (batch, seq, feedforward_dim * 2)
            x_gate, x_value = x_proj.chunk(
                2, dim=-1
            )  # Each: (batch, seq, feedforward_dim)
            x = self._xglu_base_activation(x_gate) * x_value
            x = self._dropout_in(x)
            x = self._linear_out(x)
            x = self._dropout_out(x)
        else:
            assert self._ffn is not None
            x = self._ffn(x)

        return x


def _get_relation_segments_from_bounds(
    bounds: Sequence[int],
) -> tuple[RelationSegment, ...]:
    """Returns a ``(relation, start, end)`` segment for every relation.

    ``bounds[r]`` to ``bounds[r + 1]`` is relation ``r``'s edge range. A relation
    without edges keeps an empty segment, so the number of segments is the number
    of relations whatever the batch; no segments at all means no edges.
    """
    if bounds[-1] == 0:
        return ()
    return tuple(
        RelationSegment(relation, bounds[relation], bounds[relation + 1])
        for relation in range(len(bounds) - 1)
    )


def _get_relation_segments(
    relation_indices: Int64[Tensor, "num_edges"],
) -> tuple[RelationSegment, ...]:
    """Returns the ``(relation, start, end)`` runs of equal consecutive relations.

    Costs one host read.
    """
    relations, counts = torch.unique_consecutive(relation_indices, return_counts=True)
    segments: list[RelationSegment] = []
    start = 0
    for relation, count in torch.stack([relations, counts]).t().tolist():
        segments.append(RelationSegment(relation, start, start + count))
        start += count
    return tuple(segments)


def _sort_anchor_relation_edges(
    layout: PackedLayout,
    target: Tensor,
    relation: Tensor,
    num_relations: int,
) -> tuple[Tensor, Tensor]:
    """Sorts the edges so the ones into each sequence's anchor token come first.

    Edges that do not reach an anchor sort after every relation. The sort is stable,
    so each relation's edges keep their order. Reads nothing on the host.

    Args:
        layout: Layout of the packed tokens.
        target: ``[num_edges]`` long packed token row of each edge's target.
        relation: ``[num_edges]`` long relation of each edge.
        num_relations: Number of relations.

    Returns:
        The sorted keys and the order of the edges, both ``[num_edges]``. The keys'
        bounds for ``arange(num_relations + 1)`` are the anchor edges' relation
        bounds.
    """
    into_anchor = layout.position[target] == 0
    sort_keys = torch.where(
        into_anchor, relation, torch.full_like(relation, num_relations)
    )
    return torch.sort(sort_keys, stable=True)


def _anchor_relation_edges(
    edges: PackedRelationEdges,
    layout: PackedLayout,
    order: Tensor,
    bounds: Sequence[int],
) -> PackedRelationEdges:
    """The edges into each sequence's anchor token, as they feed a last layer that
    computes only the anchors.

    ``target`` becomes the sequence index. The edges keep their relation order.

    Args:
        edges: All the relation edges.
        layout: Layout of the packed tokens.
        order: Edge order from ``_sort_anchor_relation_edges``.
        bounds: Relation bounds of the sorted anchor edges, as host values.
    """
    anchor_order = order[: bounds[-1]]
    return PackedRelationEdges(
        target=layout.sequence_id[edges.target[anchor_order]],
        source=edges.source[anchor_order],
        relation=edges.relation[anchor_order],
        segments=_get_relation_segments_from_bounds(bounds),
    )


class GraphTransformerEncoderLayer(nn.Module):
    """Pre-norm transformer encoder layer with multi-head self-attention.

    Uses ``F.scaled_dot_product_attention`` which automatically selects the
    most efficient attention implementation (flash, memory-efficient, or
    math-based) based on input properties and hardware.

    Adapted from RelGT's EncoderLayer.

    Args:
        model_dim: Model dimension (d_model).
        num_heads: Number of attention heads. Must evenly divide model_dim.
        feedforward_dim: Inner dimension of the feed-forward network.
        dropout_rate: Dropout probability for feed-forward layers.
        attention_dropout_rate: Dropout probability for attention weights.
        activation: Activation function for the feed-forward network.
            Supported values: "gelu" (default), "relu", "silu", "tanh",
            "geglu", "swiglu", "reglu".
        relation_attention_mode: Optional relation-aware augmentation strategy
            for attention scores. ``"none"`` preserves the default shared
            self-attention path. ``"edge_type_bilinear"`` adds a learned
            per-edge-type bilinear term for sampled directed graph edges. This
            changes attention weights, not value/message content.
            ``"edge_type_hgt"`` replaces the base query/key score on relation
            edges with an HGT-style relation transform and relation prior.
        relation_message_mode: Optional relation-aware message channel run in
            parallel with self-attention. ``"none"`` preserves the default
            layer. ``"edge_type_linear"`` adds, for every sampled directed graph
            edge, a per-edge-type linear transform of the source token
            (mean-aggregated per target and relation) into the attention
            residual — the message analog of HGT's per-relation value transform
            (``v_rel``) and per-edge-type GATv2 weights. ``"edge_type_attention"``
            replaces the mean with a per-head softmax over each target's
            relation neighbors, scored HGT-style from the layer's own query/key
            projections with per-(relation, head) transforms and priors —
            coupling attention weighting with relation-transformed content.
            Either way compute scales with the number of relation edges, not
            seq^2, and message weights are zero-initialized so startup behavior
            matches the plain layer.
        num_relations: Number of relation channels expected in
            ``pairwise_relation_indices`` when relation-aware attention or
            messages are enabled.

    Raises:
        ValueError: If model_dim is not divisible by num_heads.
    """

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        feedforward_dim: int,
        dropout_rate: float = 0.1,
        attention_dropout_rate: float = 0.0,
        activation: str = "gelu",
        relation_attention_mode: Literal[
            "none",
            "edge_type_bilinear",
            "edge_type_hgt",
        ] = "none",
        relation_message_mode: Literal[
            "none",
            "edge_type_linear",
            "edge_type_attention",
        ] = "none",
        num_relations: int = 0,
    ) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError(
                f"model_dim ({model_dim}) must be divisible by num_heads ({num_heads})"
            )
        if relation_attention_mode not in {
            "none",
            "edge_type_bilinear",
            "edge_type_hgt",
        }:
            raise ValueError(
                "relation_attention_mode must be one of "
                "{'none', 'edge_type_bilinear', 'edge_type_hgt'}, "
                f"got '{relation_attention_mode}'"
            )
        if relation_attention_mode != "none" and num_relations <= 0:
            raise ValueError(
                "Relation-aware attention mode requires num_relations > 0."
            )
        if relation_message_mode not in {
            "none",
            "edge_type_linear",
            "edge_type_attention",
        }:
            raise ValueError(
                "relation_message_mode must be one of "
                "{'none', 'edge_type_linear', 'edge_type_attention'}, "
                f"got '{relation_message_mode}'"
            )
        if relation_message_mode != "none" and num_relations <= 0:
            raise ValueError("Relation-aware message mode requires num_relations > 0.")

        self._num_heads = num_heads
        self._head_dim = model_dim // num_heads
        self._attention_dropout_rate = attention_dropout_rate
        self._relation_attention_mode = relation_attention_mode
        self._relation_message_mode = relation_message_mode
        self._num_relations = num_relations

        self._attention_norm = nn.LayerNorm(model_dim)
        self._query_projection = nn.Linear(model_dim, model_dim)
        self._key_projection = nn.Linear(model_dim, model_dim)
        self._value_projection = nn.Linear(model_dim, model_dim)
        self._output_projection = nn.Linear(model_dim, model_dim)
        self._dropout = nn.Dropout(dropout_rate)
        self._relation_attention_matrices: Optional[nn.Parameter] = None
        if relation_attention_mode == "edge_type_bilinear":
            # score(target, source, relation) += q_target^T W_relation k_source
            # Zero init keeps startup behavior identical to shared attention.
            self._relation_attention_matrices = nn.Parameter(
                torch.zeros(num_relations, num_heads, self._head_dim, self._head_dim)
            )
        self._relation_hgt_attention_matrices: Optional[nn.Parameter] = None
        self._relation_hgt_attention_priors: Optional[nn.Parameter] = None
        if relation_attention_mode == "edge_type_hgt":
            # Replaces the base score on relation edges with
            # mu_relation * q_target^T W_relation k_source. Identity/one init
            # preserves the base query/key score at startup.
            self._relation_hgt_attention_matrices = nn.Parameter(
                torch.empty(num_relations, self._head_dim, self._head_dim)
            )
            self._relation_hgt_attention_priors = nn.Parameter(
                torch.empty(num_relations)
            )
            self._reset_hgt_relation_attention_parameters()
        self._relation_message_matrices: Optional[nn.Parameter] = None
        if relation_message_mode in {"edge_type_linear", "edge_type_attention"}:
            # message(target <- source, relation) = W_relation @ x_norm[source],
            # aggregated per (target, relation) and added to the attention
            # residual. This is the per-relation value/message transform of HGT
            # (``v_rel``) / per-edge-type GATv2 weights, applied sparsely over
            # sampled graph edges. Zero init keeps startup behavior identical to
            # the plain layer regardless of the aggregation weights.
            self._relation_message_matrices = nn.Parameter(
                torch.zeros(num_relations, model_dim, model_dim)
            )
        self._relation_message_attention_matrices: Optional[nn.Parameter] = None
        self._relation_message_attention_priors: Optional[nn.Parameter] = None
        if relation_message_mode == "edge_type_attention":
            # HGT-style per-(relation, head) score transform and per-head
            # relation priors for the message-channel softmax:
            # score = prior * <q_target, W_relation k_source> / sqrt(head_dim).
            # Identity/one init makes the initial scores the plain query/key
            # dot product.
            self._relation_message_attention_matrices = nn.Parameter(
                torch.empty(num_relations, num_heads, self._head_dim, self._head_dim)
            )
            self._relation_message_attention_priors = nn.Parameter(
                torch.empty(num_relations, num_heads)
            )
            self._reset_relation_message_attention_parameters()

        self._ffn_norm = nn.LayerNorm(model_dim)
        self._ffn = FeedForwardNetwork(
            model_dim, feedforward_dim, dropout_rate, activation=activation
        )

    def reset_parameters(self) -> None:
        """Reinitialize all learnable parameters."""
        self._attention_norm.reset_parameters()
        for projection in [
            self._query_projection,
            self._key_projection,
            self._value_projection,
            self._output_projection,
        ]:
            nn.init.xavier_uniform_(projection.weight)
            if projection.bias is not None:
                nn.init.zeros_(projection.bias)
        if self._relation_attention_matrices is not None:
            nn.init.zeros_(self._relation_attention_matrices)
        self._reset_hgt_relation_attention_parameters()
        if self._relation_message_matrices is not None:
            nn.init.zeros_(self._relation_message_matrices)
        self._reset_relation_message_attention_parameters()
        self._ffn_norm.reset_parameters()
        self._ffn.reset_parameters()

    def _reset_hgt_relation_attention_parameters(self) -> None:
        if self._relation_hgt_attention_matrices is None:
            return
        if self._relation_hgt_attention_priors is None:
            raise ValueError("Relation HGT attention priors are not initialized.")

        with torch.no_grad():
            relation_identity = torch.eye(
                self._head_dim,
                dtype=self._relation_hgt_attention_matrices.dtype,
                device=self._relation_hgt_attention_matrices.device,
            )
            self._relation_hgt_attention_matrices.copy_(
                relation_identity.expand(self._num_relations, -1, -1)
            )
            self._relation_hgt_attention_priors.fill_(1.0)

    def _reset_relation_message_attention_parameters(self) -> None:
        if self._relation_message_attention_matrices is None:
            return
        if self._relation_message_attention_priors is None:
            raise ValueError("Relation message attention priors are not initialized.")

        with torch.no_grad():
            relation_identity = torch.eye(
                self._head_dim,
                dtype=self._relation_message_attention_matrices.dtype,
                device=self._relation_message_attention_matrices.device,
            )
            self._relation_message_attention_matrices.copy_(
                relation_identity.expand(self._num_relations, self._num_heads, -1, -1)
            )
            self._relation_message_attention_priors.fill_(1.0)

    def forward(
        self,
        x: Float[Tensor, "batch sequence model_dim"],
        attn_bias: Optional[
            Union[Float[Tensor, ""], Float[Tensor, "... #sequence"]]
        ] = None,
        valid_mask: Optional[Bool[Tensor, "batch sequence"]] = None,
        pairwise_relation_indices: Optional[Int64[Tensor, "relation_edges 4"]] = None,
        query_seq_len: Optional[int] = None,
    ) -> Float[Tensor, "batch query_sequence model_dim"]:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(batch, seq, model_dim)``.
            attn_bias: Optional attention bias of shape
                ``(batch, num_heads, seq, seq)`` or broadcastable.
                Added as an additive mask to attention scores.
            valid_mask: Optional boolean tensor of shape ``(batch, seq)`` used
                to zero out padded token states after each residual block.
            pairwise_relation_indices: Optional long tensor of shape
                ``(num_relation_edges, 4)`` with sparse
                ``(batch_idx, query_pos, key_pos, relation_idx)`` coordinates.
            query_seq_len: Number of leading query positions to compute. Defaults
                to the full input sequence length.

        Returns:
            Output tensor of shape ``(batch, query_seq_len, model_dim)``.
        """
        return self._forward_query_prefix(
            x=x,
            seq_len=x.size(1) if query_seq_len is None else query_seq_len,
            attn_bias=attn_bias,
            valid_mask=valid_mask,
            pairwise_relation_indices=pairwise_relation_indices,
        )

    def forward_packed(
        self,
        x: Float[Tensor, "tokens model_dim"],
        layout: PackedLayout,
        first_token_output: bool = False,
        bias: Optional[PackedAttentionBias] = None,
    ) -> Float[Tensor, "outputs model_dim"]:
        """Runs the layer on packed tokens (see ``gigl.nn.packed_attention``).

        The tokens of each sequence sit back to back in ``x``. Each token attends
        only to tokens of its own sequence.

        With a relation attention mode, the layer adds the per-edge relation scores
        to a per-layer copy of the ragged ``bias.per_pair``, so attention runs SDPA
        per length bucket in training. At inference (no gradient) a per-pair bias,
        pairwise or relation, runs the varlen kernel once per length bucket when
        the bucket lengths are multiples of 8. With ``first_token_output`` it adds
        them to the per-key bias instead, and the kernel runs. At inference a
        per-key-only bias runs the kernel with a stride-0 bias, and training folds
        it into q and k.

        In training, attention dropout runs SDPA per length bucket, not the varlen
        kernel.

        Args:
            x: ``(tokens, model_dim)`` packed token states.
            layout: Layout of the sequences in ``x``. With a relation attention or
                message mode, ``layout.relation_edges`` is required. Its ``target``
                indexes the output rows, so with ``first_token_output`` it is the
                sequence index and the edges into later tokens are left out.
            first_token_output: Compute only each sequence's first token.
            bias: Optional additive attention bias.

        Returns:
            ``(tokens, model_dim)``, or ``(num_sequences, model_dim)`` with
            ``first_token_output``.

        Raises:
            ValueError: If ``layout.relation_edges`` is missing with a relation
                attention or message mode.
        """
        relation_edges = layout.relation_edges
        uses_relation_attention = self._relation_attention_mode != "none"
        uses_relation_messages = self._relation_message_mode != "none"
        if (uses_relation_attention or uses_relation_messages) and (
            relation_edges is None
        ):
            raise ValueError(
                "layout.relation_edges is required for relation attention or messages."
            )
        x_norm = self._attention_norm(x)
        key = self._key_projection(x_norm).view(-1, self._num_heads, self._head_dim)
        value = self._value_projection(x_norm).view(-1, self._num_heads, self._head_dim)
        if first_token_output:
            first_tokens = layout.cu_seqlens[:-1].long()
            residual = x[first_tokens]
            query_input = x_norm[first_tokens]
        else:
            residual = x
            query_input = x_norm
        query = self._query_projection(query_input).view(
            -1, self._num_heads, self._head_dim
        )
        if (
            uses_relation_attention
            and relation_edges is not None
            and relation_edges.segments
        ):
            bias = self._relation_attention_pair_bias(
                query, key, layout, relation_edges, bias, first_token_output
            )
        if self.training:
            dropout_p = self._attention_dropout_rate
        else:
            dropout_p = 0.0
        attention_output = packed_attention(
            query,
            key,
            value,
            layout,
            query_is_first_token=first_token_output,
            bias=bias,
            dropout_p=dropout_p,
        ).reshape(-1, self._num_heads * self._head_dim)
        x = residual + self._dropout(self._output_projection(attention_output))
        if relation_edges is not None:
            if relation_edges.segments and uses_relation_messages:
                edge_queries = None
                edge_keys = None
                if self._relation_message_mode == "edge_type_attention":
                    edge_queries = query[relation_edges.target]
                    edge_keys = key[relation_edges.source]
                messages = self._aggregate_relation_messages(
                    source_features=x_norm[relation_edges.source],
                    edge_queries=edge_queries,
                    edge_keys=edge_keys,
                    relation_indices=relation_edges.relation,
                    relation_segments=relation_edges.segments,
                    target_rows=relation_edges.target,
                    num_target_rows=x.size(0),
                )
                x = x + self._dropout(messages)
            elif self.training:
                # No relation messages ran (no edges, or anchor filtering dropped
                # them all). Keep the relation parameters in the graph, as the
                # padded path does, so their gradients are zero rather than None
                # (which breaks DDP on the next iteration).
                x = x + self._zero_relation_parameter_dependency(x)
        return x + self._ffn(self._ffn_norm(x))

    def _relation_attention_pair_bias(
        self,
        query: Tensor,
        key: Tensor,
        layout: PackedLayout,
        relation_edges: PackedRelationEdges,
        bias: Optional[PackedAttentionBias],
        first_token_output: bool,
    ) -> PackedAttentionBias:
        """Adds the relation attention scores of the edges to the attention bias.

        Each edge adds its per-head score at (target query, source key) of its
        sequence, on top of ``bias`` when that is set.

        The incoming ``bias`` is never written. It is shared by every layer, and the
        per-layer recompute of ``GraphTransformerEncoder._run_packed_layer`` runs
        the layer twice on it. A write into ``bias`` would carry this layer's
        scores into the next layers and into the recompute, which gives wrong
        outputs and gradients without any autograd error. Scores are summed out
        of place onto ``bias.per_pair``, and in place only onto a buffer this
        method allocated.

        With ``first_token_output`` the only query row that is read is row 0 of
        each sequence's block, which is a per-key bias. The scores then go into a
        new ``per_key`` and no per-pair buffer is built. ``packed_attention`` folds
        row 0 of ``bias.per_pair`` into the per-key bias itself.

        Args:
            query: ``(query rows, num_heads, head_dim)`` queries. Rows are indexed
                by ``relation_edges.target``.
            key: ``(tokens, num_heads, head_dim)`` keys, indexed by
                ``relation_edges.source``.
            layout: Layout of the sequences.
            relation_edges: Non-empty relation edges.
            bias: Optional incoming bias. It is not modified.
            first_token_output: Whether only each sequence's first token is queried;
                ``relation_edges.target`` is then the sequence index.

        Returns:
            With ``first_token_output``, a bias whose ``per_key`` includes the
            scores and whose ``per_pair`` is ``bias.per_pair``. Otherwise a bias
            whose ``per_pair`` is a new flat tensor with the scores added, and
            whose ``per_key`` is ``bias.per_key``.
        """
        target = relation_edges.target
        source = relation_edges.source
        scores = self._relation_attention_scores(
            query[target], key[source], relation_edges.segments
        )  # [num_edges, num_heads]
        per_key = None
        per_pair = None
        if bias is not None:
            per_key = bias.per_key
            per_pair = bias.per_pair
        if first_token_output:
            score_dtype = query.dtype
            if per_key is not None:
                score_dtype = per_key.dtype
            relation_per_key = query.new_zeros(
                layout.flat_index.numel(), self._num_heads, dtype=score_dtype
            ).index_add_(0, source, scores.to(score_dtype))
            if per_key is not None:
                relation_per_key = relation_per_key + per_key
            return PackedAttentionBias(per_key=relation_per_key, per_pair=per_pair)
        sequence_offset, sequence_bucket_len = per_pair_sequence_offsets(
            layout, self._num_heads
        )
        heads = torch.arange(self._num_heads, device=query.device)
        cells = per_pair_linear_index(
            sequence_offset,
            sequence_bucket_len,
            layout.sequence_id[target].unsqueeze(1),
            heads.unsqueeze(0),
            layout.position[target].unsqueeze(1),
            layout.position[source].unsqueeze(1),
        )  # [num_edges, num_heads]
        if per_pair is None:
            per_pair = query.new_zeros(per_pair_bias_num_cells(layout, self._num_heads))
            per_pair.index_add_(0, cells.flatten(), scores.to(per_pair.dtype).flatten())
        else:
            per_pair = per_pair.index_add(
                0, cells.flatten(), scores.to(per_pair.dtype).flatten()
            )
        return PackedAttentionBias(per_key=per_key, per_pair=per_pair)

    def _relation_attention_scores(
        self,
        selected_query: Float[Tensor, "num_edges num_heads head_dim"],
        selected_key: Float[Tensor, "num_edges num_heads head_dim"],
        segments: Sequence[RelationSegment],
    ) -> Float[Tensor, "num_edges num_heads"]:
        """Scores every edge's query and key under its relation.

        Args:
            selected_query: ``(num_edges, num_heads, head_dim)`` query of each
                edge's target, grouped by relation.
            selected_key: ``(num_edges, num_heads, head_dim)`` key of each edge's
                source, in the same order.
            segments: ``(relation, start, end)`` edge range of every relation.

        Returns:
            ``(num_edges, num_heads)`` per-head score of each edge.
        """
        # ``split`` rather than slicing: the gradient of a slice is a full-size
        # zero tensor per relation, while split's gradient is one concatenation.
        segment_sizes = [end - start for _, start, end in segments]
        scores: list[Tensor] = []
        for (relation, _, _), relation_query, relation_key in zip(
            segments,
            selected_query.split(segment_sizes),
            selected_key.split(segment_sizes),
        ):
            scores.append(
                self._compute_relation_attention_scores(
                    relation_query, relation_key, relation
                )
            )
        return torch.cat(scores)

    def _forward_query_prefix(
        self,
        x: Tensor,
        seq_len: int,
        attn_bias: Optional[Tensor],
        valid_mask: Optional[Tensor],
        pairwise_relation_indices: Optional[Tensor],
    ) -> Tensor:
        """Compute layer outputs for a prefix of query positions.

        Keys and values retain the full sequence so every token can contribute
        to each requested query output.

        Args:
            x: Input tensor of shape ``(batch, seq, model_dim)``.
            seq_len: Number of leading sequence positions to compute.
            attn_bias: Optional attention bias broadcastable to
                ``(batch, num_heads, seq_len, input_seq_len)``.
            valid_mask: Optional boolean tensor of shape ``(batch, seq)``.
            pairwise_relation_indices: Optional sparse relation coordinates
                shaped ``(num_relation_edges, 4)``.

        Returns:
            Output tensor of shape ``(batch, seq_len, model_dim)``.

        Raises:
            ValueError: If ``seq_len`` is outside ``[1, input_seq_len]`` or relation
                coordinates are invalid.
        """
        batch_size, input_seq_len, model_dim = x.shape
        if seq_len < 1 or seq_len > input_seq_len:
            raise ValueError(f"seq_len must be in [1, {input_seq_len}], got {seq_len}.")

        valid_mask = (
            valid_mask[:, :seq_len] if valid_mask is not None else None
        )  # [batch, seq_len] or None
        residual = x[:, :seq_len, :]  # [batch, seq_len, model_dim]

        selected_relation_indices = pairwise_relation_indices
        all_relation_edges_filtered = False
        if (
            self._relation_attention_mode != "none"
            or self._relation_message_mode != "none"
        ):
            if pairwise_relation_indices is None:
                raise ValueError(
                    "pairwise_relation_indices is required for relation-aware "
                    "attention or messages."
                )
            if (
                pairwise_relation_indices.dim() != 2
                or pairwise_relation_indices.size(-1) != 4
            ):
                raise ValueError(
                    "pairwise_relation_indices must have shape (num_relation_edges, 4)."
                )
            selected_relation_indices = pairwise_relation_indices.to(
                device=x.device,
                dtype=torch.long,
            )  # [num_relation_edges, 4]
            if selected_relation_indices.numel() > 0:
                relation_indices = selected_relation_indices[:, 3]
                if (
                    relation_indices.min().item() < 0
                    or relation_indices.max().item() >= self._num_relations
                ):
                    raise ValueError(
                        "pairwise_relation_indices contains relation ids outside "
                        f"[0, {self._num_relations})."
                    )
            if seq_len < input_seq_len:
                selected_relation_indices = selected_relation_indices[
                    selected_relation_indices[:, 1] < seq_len
                ]  # [num_selected_relation_edges, 4]
            all_relation_edges_filtered = (
                pairwise_relation_indices.numel() > 0
                and selected_relation_indices.numel() == 0
            )

        x_norm = self._attention_norm(x)  # [batch, input_seq_len, model_dim]
        query = self._query_projection(
            x_norm[:, :seq_len, :]
        )  # [batch, seq_len, model_dim]
        key = self._key_projection(x_norm)  # [batch, input_seq_len, model_dim]
        value = self._value_projection(x_norm)  # [batch, input_seq_len, model_dim]

        query = query.view(
            batch_size, seq_len, self._num_heads, self._head_dim
        ).transpose(1, 2)  # [batch, num_heads, seq_len, head_dim]
        key = key.view(
            batch_size,
            input_seq_len,
            self._num_heads,
            self._head_dim,
        ).transpose(1, 2)  # [batch, num_heads, input_seq_len, head_dim]
        value = value.view(
            batch_size,
            input_seq_len,
            self._num_heads,
            self._head_dim,
        ).transpose(1, 2)  # [batch, num_heads, input_seq_len, head_dim]

        if attn_bias is not None and attn_bias.dim() >= 2:
            attn_bias = attn_bias[..., :seq_len, :]  # [..., seq_len, input_seq_len]
        attention_output = self._run_attention(
            query=query,
            key=key,
            value=value,
            attn_bias=attn_bias,
            pairwise_relation_indices=selected_relation_indices,
        )  # [batch, num_heads, seq_len, head_dim]
        attention_output = attention_output.transpose(1, 2).reshape(
            batch_size, seq_len, model_dim
        )  # [batch, seq_len, model_dim]
        attention_output = self._dropout(
            self._output_projection(attention_output)
        )  # [batch, seq_len, model_dim]
        x = residual + attention_output  # [batch, seq_len, model_dim]

        if self._relation_message_mode == "edge_type_attention":
            x = x + self._dropout(
                self._compute_relation_attention_messages(
                    x_norm=x_norm,
                    query=query,
                    key=key,
                    pairwise_relation_indices=cast(
                        Tensor,
                        selected_relation_indices,
                    ),
                    batch_size=batch_size,
                    seq_len=seq_len,
                )
            )
        elif self._relation_message_mode != "none":
            x = x + self._dropout(
                self._compute_relation_messages(
                    x_norm=x_norm,
                    pairwise_relation_indices=cast(
                        Tensor,
                        selected_relation_indices,
                    ),
                    batch_size=batch_size,
                    seq_len=seq_len,
                )
            )
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)  # [batch, seq_len, model_dim]

        # The full-sequence path still touches relation parameters for edges outside
        # this prefix, producing zero gradients. Filtering all such edges would leave
        # those parameters with grad=None instead, changing DDP/optimizer behavior;
        # retain a zero-valued dependency to preserve the original training semantics.
        if self.training and all_relation_edges_filtered:
            x = x + self._zero_relation_parameter_dependency(x)

        residual = x
        x = residual + self._ffn(self._ffn_norm(x))  # [batch, seq_len, model_dim]
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)  # [batch, seq_len, model_dim]

        return x

    def _zero_relation_parameter_dependency(self, reference: Tensor) -> Tensor:
        """Keep relation parameters in the training graph after anchor filtering."""
        zero_dependency = reference.new_zeros(())
        relation_parameters = [
            self._relation_attention_matrices,
            self._relation_hgt_attention_matrices,
            self._relation_hgt_attention_priors,
            self._relation_message_matrices,
            self._relation_message_attention_matrices,
            self._relation_message_attention_priors,
        ]
        for parameter in relation_parameters:
            if parameter is not None:
                zero_dependency = zero_dependency + (
                    parameter.reshape(-1)[0].to(dtype=reference.dtype) * 0.0
                )
        return zero_dependency

    def _run_attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_bias: Optional[Tensor],
        pairwise_relation_indices: Optional[Tensor],
    ) -> Tensor:
        if self._relation_attention_mode in {"edge_type_bilinear", "edge_type_hgt"}:
            attn_bias = self._add_relation_attention_bias(
                attn_bias=attn_bias,
                query=query,
                key=key,
                pairwise_relation_indices=cast(
                    Tensor,
                    pairwise_relation_indices,
                ),
            )

        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_bias,
            dropout_p=self._attention_dropout_rate if self.training else 0.0,
            is_causal=False,
        )

    def _add_relation_attention_bias(
        self,
        attn_bias: Optional[Tensor],
        query: Tensor,
        key: Tensor,
        pairwise_relation_indices: Tensor,
    ) -> Optional[Tensor]:
        batch_size, _, query_len, _ = query.shape
        key_len = key.size(2)
        if pairwise_relation_indices.numel() == 0:
            return attn_bias
        batch_indices = pairwise_relation_indices[:, 0]
        query_indices = pairwise_relation_indices[:, 1]
        key_indices = pairwise_relation_indices[:, 2]
        relation_indices = pairwise_relation_indices[:, 3]

        bias_shape = (self._num_heads, query_len, key_len)
        if attn_bias is None:
            attn_bias = query.new_zeros((batch_size, *bias_shape))
        elif attn_bias.shape[1:] != bias_shape:
            attn_bias = attn_bias.expand(
                batch_size,
                *bias_shape,
            ).clone()
        else:
            attn_bias = attn_bias.clone()

        query_by_position = query.transpose(1, 2)
        key_by_position = key.transpose(1, 2)
        scores = self._relation_attention_scores(
            query_by_position[batch_indices, query_indices],
            key_by_position[batch_indices, key_indices],
            _get_relation_segments(relation_indices),
        )
        attn_bias.permute(0, 2, 3, 1).index_put_(
            (batch_indices, query_indices, key_indices),
            scores.to(attn_bias.dtype),
            accumulate=True,
        )
        return attn_bias

    def _compute_relation_attention_scores(
        self,
        selected_query: Tensor,
        selected_key: Tensor,
        relation_idx: int,
    ) -> Tensor:
        if self._relation_attention_mode == "edge_type_bilinear":
            if self._relation_attention_matrices is None:
                raise ValueError("Relation attention matrices are not initialized.")
            relation_matrices = self._relation_attention_matrices.to(
                dtype=selected_query.dtype
            )
            relation_scores = (
                (selected_query.transpose(0, 1) @ relation_matrices[relation_idx])
                .transpose(0, 1)
                .mul(selected_key)
                .sum(dim=-1)
            )
        elif self._relation_attention_mode == "edge_type_hgt":
            if self._relation_hgt_attention_matrices is None:
                raise ValueError("Relation HGT attention matrices are not initialized.")
            if self._relation_hgt_attention_priors is None:
                raise ValueError("Relation HGT attention priors are not initialized.")
            relation_matrices = self._relation_hgt_attention_matrices.to(
                dtype=selected_query.dtype
            )
            relation_priors = self._relation_hgt_attention_priors.to(
                dtype=selected_query.dtype
            )
            hgt_scores = (
                (selected_query @ relation_matrices[relation_idx])
                .mul(selected_key)
                .sum(dim=-1)
            )
            base_scores = (selected_query * selected_key).sum(dim=-1)
            relation_scores = relation_priors[relation_idx] * hgt_scores - base_scores
        else:
            raise ValueError(
                "Relation attention scores requested when relation_attention_mode "
                f"is '{self._relation_attention_mode}'."
            )
        return relation_scores / math.sqrt(self._head_dim)

    def _compute_relation_messages(
        self,
        x_norm: Tensor,
        pairwise_relation_indices: Tensor,
        batch_size: int,
        seq_len: int,
    ) -> Tensor:
        """Aggregate per-relation linear messages over sampled directed edges.

        For every relation edge ``(batch_idx, query_pos=target, key_pos=source,
        relation_idx)`` the target token receives
        ``W_relation @ x_norm[source]``, mean-aggregated per (target, relation)
        and summed across relations.

        Compute scales with the number of relation edges (not seq^2) and never
        materializes any (seq, seq) tensor, so the scaled-dot-product attention
        path and its memory profile are unaffected.

        Returns:
            Message tensor of shape ``(batch_size, seq_len, model_dim)``.
        """
        if self._relation_message_matrices is None:
            raise ValueError("Relation message matrices are not initialized.")
        if pairwise_relation_indices.numel() == 0:
            return x_norm.new_zeros((batch_size, seq_len, x_norm.size(-1)))
        batch_indices, target_indices, source_indices, relation_indices = (
            pairwise_relation_indices.unbind(dim=1)
        )
        return self._aggregate_relation_messages(
            source_features=x_norm[batch_indices, source_indices],
            edge_queries=None,
            edge_keys=None,
            relation_indices=relation_indices,
            relation_segments=_get_relation_segments(relation_indices),
            target_rows=batch_indices * seq_len + target_indices,
            num_target_rows=batch_size * seq_len,
        ).view(batch_size, seq_len, -1)

    def _compute_relation_attention_messages(
        self,
        x_norm: Tensor,
        query: Tensor,
        key: Tensor,
        pairwise_relation_indices: Tensor,
        batch_size: int,
        seq_len: int,
    ) -> Tensor:
        """Aggregate per-relation messages weighted by renormalized attention.

        Like ``_compute_relation_messages`` but each edge is weighted by a
        per-head softmax over the target's relation-``r`` neighbors instead of a
        uniform mean, with HGT-style scores
        ``prior * <q_target, W_relation k_source> / sqrt(head_dim)`` computed
        from the layer's own query/key projections. This couples attention
        weighting with relation-transformed message content (HGT's ``v_rel``
        semantics) while keeping every tensor edge-sparse: no (seq, seq)
        buffer is ever materialized.

        Args:
            x_norm: Pre-norm token states of shape
                ``(batch_size, seq_len, model_dim)``.
            query: Projected queries of shape
                ``(batch_size, num_heads, seq_len, head_dim)``.
            key: Projected keys of the same shape as ``query``.
            pairwise_relation_indices: Sparse relation coordinates shaped
                ``(num_relation_edges, 4)`` storing
                ``(batch_idx, query_pos=target, key_pos=source, relation_idx)``.
            batch_size: Number of sequences in the batch.
            seq_len: Sequence length.

        Returns:
            Message tensor of shape ``(batch_size, seq_len, model_dim)``.
        """
        if pairwise_relation_indices.numel() == 0:
            return x_norm.new_zeros((batch_size, seq_len, x_norm.size(-1)))
        batch_indices, target_indices, source_indices, relation_indices = (
            pairwise_relation_indices.unbind(dim=1)
        )
        return self._aggregate_relation_messages(
            source_features=x_norm[batch_indices, source_indices],
            edge_queries=query[batch_indices, :, target_indices],
            edge_keys=key[batch_indices, :, source_indices],
            relation_indices=relation_indices,
            relation_segments=_get_relation_segments(relation_indices),
            target_rows=batch_indices * seq_len + target_indices,
            num_target_rows=batch_size * seq_len,
        ).view(batch_size, seq_len, -1)

    def _aggregate_relation_messages(
        self,
        source_features: Tensor,
        edge_queries: Optional[Tensor],
        edge_keys: Optional[Tensor],
        relation_indices: Tensor,
        relation_segments: Sequence[RelationSegment],
        target_rows: Tensor,
        num_target_rows: int,
    ) -> Tensor:
        """Sums each target's per-relation messages from its incoming edges.

        This is the layout-independent core of ``_compute_relation_messages`` and
        ``_compute_relation_attention_messages`` and of the packed path. Edge
        ``e`` sends ``W_relation[e] @ source_features[e]``, weighted per head by
        a softmax of the relation-transformed query/key scores over the target's
        edges of that relation (``edge_queries`` and ``edge_keys`` given) or by
        the mean over them (both ``None``).

        Args:
            source_features: ``(num_edges, model_dim)`` source token states.
            edge_queries: ``(num_edges, num_heads, head_dim)`` target queries,
                or ``None`` for mean aggregation.
            edge_keys: ``(num_edges, num_heads, head_dim)`` source keys, or
                ``None`` for mean aggregation.
            relation_indices: ``(num_edges,)`` relation of each edge.
            relation_segments: ``(relation, start, end)`` edge ranges covering
                ``[0, num_edges)`` in order, empty ranges allowed; the
                per-relation transforms run on these slices.
            target_rows: ``(num_edges,)`` output row of each edge's target.
            num_target_rows: Number of output rows.

        The edge counts, the softmax sums and the message buffer accumulate in
        FP32 (FP64 for FP64 inputs), as a BF16 running sum stops growing at 256.

        Returns:
            ``(num_target_rows, model_dim)`` messages in ``source_features``'
            dtype; zero rows for targets without edges.
        """
        if self._relation_message_matrices is None:
            raise ValueError("Relation message matrices are not initialized.")
        num_edges, model_dim = source_features.shape
        # The per-relation transforms run on ``split`` pieces rather than slices:
        # the gradient of a slice is a full-size zero tensor per relation, while
        # split's gradient is one concatenation.
        segment_sizes = [end - start for _, start, end in relation_segments]
        # One group per (relation, target) and head.
        group_indices = relation_indices * num_target_rows + target_rows
        head_group_indices = group_indices.unsqueeze(-1).expand(-1, self._num_heads)
        num_groups = self._num_relations * num_target_rows
        # FP32 for BF16 and FP16 inputs; FP64 inputs stay FP64.
        accumulation_dtype = torch.promote_types(source_features.dtype, torch.float32)

        if edge_queries is None or edge_keys is None:
            group_degrees = source_features.new_zeros(
                num_groups, dtype=accumulation_dtype
            ).index_add_(
                0,
                group_indices,
                source_features.new_ones(num_edges, dtype=accumulation_dtype),
            )
            edge_weights = (1.0 / group_degrees[group_indices]).unsqueeze(-1)
        else:
            if self._relation_message_attention_matrices is None:
                raise ValueError(
                    "Relation message attention matrices are not initialized."
                )
            if self._relation_message_attention_priors is None:
                raise ValueError(
                    "Relation message attention priors are not initialized."
                )
            relation_attention_matrices = self._relation_message_attention_matrices.to(
                dtype=edge_queries.dtype
            )
            relation_attention_priors = self._relation_message_attention_priors.to(
                dtype=edge_queries.dtype
            )
            score_parts: list[Tensor] = []
            for (relation_idx, _, _), relation_queries, relation_keys in zip(
                relation_segments,
                edge_queries.split(segment_sizes),
                edge_keys.split(segment_sizes),
            ):
                transformed_keys = torch.einsum(
                    "ehd,hdf->ehf",
                    relation_keys,
                    relation_attention_matrices[relation_idx],
                )
                score_parts.append(
                    (relation_queries * transformed_keys).sum(dim=-1)
                    * relation_attention_priors[relation_idx]
                    / math.sqrt(self._head_dim)
                )
            scores = torch.cat(score_parts, dim=0)  # (num_edges, num_heads)

            # Numerically stable scatter-softmax per group and head. Group buffers
            # are (num_relations * num_target_rows, num_heads) -- tiny compared
            # to any (seq, seq) tensor.
            group_score_max = scores.new_full(
                (num_groups, self._num_heads), torch.finfo(scores.dtype).min
            )
            group_score_max.scatter_reduce_(
                0, head_group_indices, scores.detach(), reduce="amax", include_self=True
            )
            normalized_scores = torch.exp(
                (scores - group_score_max.gather(0, head_group_indices)).to(
                    accumulation_dtype
                )
            )
            group_denominators = normalized_scores.new_zeros(
                (num_groups, self._num_heads)
            ).scatter_add(0, head_group_indices, normalized_scores)
            # Sums to 1 per (relation, target) and head.
            edge_weights = normalized_scores / group_denominators.gather(
                0, head_group_indices
            )

        relation_matrices = self._relation_message_matrices.to(
            dtype=source_features.dtype
        )
        edge_message_parts: list[Tensor] = []
        for (relation_idx, _, _), relation_features in zip(
            relation_segments, source_features.split(segment_sizes)
        ):
            edge_message_parts.append(
                relation_features @ relation_matrices[relation_idx].t()
            )
        edge_messages = torch.cat(edge_message_parts, dim=0)  # (num_edges, model_dim)
        weighted_messages = (
            edge_messages.view(num_edges, -1, model_dim // self._num_heads)
            * edge_weights.unsqueeze(-1)
        ).reshape(num_edges, model_dim)
        messages = source_features.new_zeros(
            (num_target_rows, model_dim), dtype=accumulation_dtype
        )
        return messages.index_put_(
            (target_rows,), weighted_messages.to(accumulation_dtype), accumulate=True
        ).to(source_features.dtype)


class GraphTransformerEncoder(nn.Module):
    """Graph Transformer encoder for heterogeneous graphs.

    Converts heterogeneous graph data into fixed-length sequences via
    ``heterodata_to_graph_transformer_input``, processes through pre-norm
    transformer encoder layers, and produces per-node embeddings via configurable
    anchor or anchor-neighbor readout.

    Conforms to the same forward interface as ``HGT`` and ``SimpleHGN``,
    making it a drop-in encoder for ``LinkPredictionGNN``.

    To compile, compile the whole encoder with ``torch.compile(encoder)``, or
    compile each layer's ``forward`` and ``forward_packed`` in place, for example
    ``layer.forward_packed = torch.compile(layer.forward_packed)``.

    Replacing ``_encoder_layers`` entries with ``torch.compile``d modules is not
    supported on the packed path, because those modules compile only ``forward``.

    Args:
        node_type_to_feat_dim_map: Dictionary mapping node types to their
            input feature dimensions.
        edge_type_to_feat_dim_map: Dictionary mapping edge types to their
            feature dimensions. Accepted for interface conformance with
            ``HGT``/``SimpleHGN``; edge features are not used by the
            graph transformer.
        hid_dim: Hidden dimension for transformer layers. All node types
            are projected to this dimension before processing.
        out_dim: Output embedding dimension.
        num_layers: Number of transformer encoder layers.
        num_heads: Number of attention heads per layer. Must evenly divide
            ``hid_dim``.
        max_seq_len: Maximum sequence length for the graph-to-sequence
            transform. Neighborhoods are truncated to this length.
        hop_distance: Number of hops for neighborhood extraction in the
            graph-to-sequence transform when using ``"khop"`` sequence construction.
        sequence_construction_method: Sequence builder used to create tokens for
            each anchor. ``"khop"`` expands the sampled graph by hop distance,
            while ``"ppr"`` consumes outgoing ``"ppr"`` edges sorted by weight.
        sequence_positional_encoding_type: Optional sequence-level positional
            encoding applied after sequence construction. Supported values are
            ``None`` and ``"sinusoidal"``. Lower-cost future extensions could
            add learned absolute position embeddings here, while attention-level
            options like RoPE or ALiBi would require changes inside the
            attention block.
        readout_mode: Strategy used to turn encoded sequence tokens into one
            embedding per anchor. ``"anchor_neighbor_attention"`` preserves the
            existing behavior by adding the encoded anchor token to an
            attention-weighted neighbor aggregation. ``"anchor_only"`` returns
            only the encoded anchor token. Both run on the packed backend, but
            ``"anchor_only"`` lets the last layer skip the neighbor tokens, so it
            is cheaper there.
        dropout_rate: Dropout probability for feed-forward layers.
        attention_dropout_rate: Dropout probability for attention weights.
        should_l2_normalize_embedding_layer_output: Whether to L2 normalize
            output embeddings.
        pe_attr_names: List of node-level positional encoding attribute names.
            In ``"concat"`` mode these are concatenated to sequence features.
            In ``"add"`` mode they are projected to ``hid_dim`` and added to
            node features before sequence construction.
        anchor_based_attention_bias_attr_names: List of anchor-relative feature
            names used as additive attention bias for sequence keys. Sparse
            graph-level attributes are looked up from ``data`` and the reserved
            name ``"ppr_weight"`` resolves to PPR edge weights in PPR mode.
            Example: ``['hop_distance', 'ppr_weight']`` where ``hop_distance``
            is a sparse matrix attribute on ``data`` and ``ppr_weight`` is
            extracted from PPR edge weights.
        anchor_based_input_attr_names: List of anchor-relative attribute names
            used as token-aligned input features. Sparse graph-level attributes
            are looked up from ``data`` and ``"ppr_weight"`` resolves to PPR
            edge weights in PPR mode. These are projected to ``hid_dim`` and
            added to the sequence tokens after sequence construction.
            Example: ``['hop_distance', 'ppr_weight']`` for continuous features,
            or ``['hop_distance']`` when ``hop_distance`` will be embedded via
            ``anchor_based_input_embedding_dict``.
            Both paths read the ``hop_distance`` attribute that
            ``AddHeteroHopDistanceEncoding`` stored on ``data``, so they give the
            same hops for any transform settings.

            Without the attribute, the padded path raises. With ``"khop"``
            sequences, the packed path then computes the hop from the sequence
            layout, which equals ``AddHeteroHopDistanceEncoding(is_undirected=False,
            sampling_direction=<this encoder's>, h_max >= hop_distance)``. With
            ``"ppr"`` sequences the layout holds no hop, so the packed path also
            raises.

            A batch whose k-hop layout is too large falls back to the padded
            path, and that batch raises if the attribute is missing. Add the
            transform to the pipeline unless every batch is sure to fit the
            layout budget.

            With ``"khop"`` sequences, an embedding for ``hop_distance`` needs
            more than ``hop_distance`` entries. With ``"ppr"`` sequences the
            values come from the batch and the size is not checked.
        anchor_based_input_embedding_dict: Optional ModuleDict mapping a subset
            of ``anchor_based_input_attr_names`` to per-attribute embedding
            layers. These attributes are treated as discrete indices and their
            embedded contributions are added to the sequence tokens. Padding is
            masked out using the sequence valid mask.
            Example: ``nn.ModuleDict({'hop_distance': nn.Embedding(10, hid_dim)})``
            to embed hop distances 0-9 into ``hid_dim``-dimensional vectors.
            The embedding output dimension must match ``hid_dim``.
        pairwise_attention_bias_attr_names: List of pairwise feature names used
            as additive attention bias. These must correspond to sparse
            graph-level attributes on ``data``.
        sampling_direction: Direction used for sequence token construction.
            ``"out"`` preserves the existing k-hop reachability expansion.
            ``"in"`` expands over reversed edges and is supported only
            when ``sequence_construction_method="khop"``. Directed relative
            encodings such as ``"hop_distance"`` should be computed with the
            same direction.
        prioritize_hop_order: If True, k-hop sequence construction fills tokens
            by hop depth before truncating to ``max_seq_len``. The default False
            preserves existing homogeneous-node-id ordering.
        feature_embedding_layer_dict: Optional ModuleDict mapping node types to
            feature embedding layers. If provided, these are applied to node
            features before node projection. (default: None)
        pe_integration_mode: How to fuse positional encodings into the model
            input. ``"concat"`` preserves the current behavior by concatenating
            node-level PE to token features. ``"add"`` uses node-level additive
            PE before sequence construction and attention bias for relative
            encodings.
        activation: Activation function for the feed-forward network in each
            transformer layer. Supported values:
            - Standard: "gelu" (default), "relu", "silu", "tanh"
            - XGLU family: "geglu", "swiglu", "reglu"
            XGLU activations use gating: activation(xW) * xV.
        feedforward_ratio: Ratio of feedforward dimension to hidden dimension
            (feedforward_dim = hid_dim * feedforward_ratio). If None (default),
            uses 4.0 for standard activations and 8/3 (~2.67) for XGLU variants,
            following the convention that XGLU's gating doubles the effective
            parameters, so a smaller ratio maintains similar parameter count.
        relation_attention_mode: Optional relation-aware augmentation for
            attention scores. ``"none"`` preserves the current transformer path.
            ``"edge_type_bilinear"`` adds a learned per-edge-type bilinear score
            term for sampled directed edges. ``"edge_type_hgt"`` replaces base
            query/key scores on relation edges with an HGT-style relation
            transform and relation prior. Both change attention weights only,
            not value/message content.
        relation_message_mode: Optional relation-aware message channel run in
            parallel with self-attention in every layer. ``"none"`` preserves
            the current path. ``"edge_type_linear"`` adds, for every sampled
            directed graph edge, a per-edge-type linear transform of the source
            token (mean-aggregated per target and relation) into the attention
            residual — the message analog of HGT's per-relation value transform
            (``v_rel``) and of per-edge-type GATv2 weights.
            ``"edge_type_attention"`` replaces the mean with a per-head softmax
            over each target's relation neighbors, scored HGT-style from each
            layer's own query/key projections with per-(relation, head)
            transforms and priors — the full coupled HGT message semantics.
            Either way compute scales with the number of relation edges (never
            seq^2) and message weights are zero-initialized, so startup behavior
            matches ``"none"``. Composes with ``relation_attention_mode``, and
            with ``relation_attention_mode="none"`` keeps the dense attention
            bias broadcastable (no per-layer (seq, seq) bias materialization).

    Notes:
        Packed backend: on CUDA, the encoder runs on packed tokens (one
        ``[tokens, hid_dim]`` buffer and a varlen attention kernel, so no FLOPs go
        to padding) unless ``sequence_construction_method="khop"`` and
        ``hop_distance > 4``. PPR sequences, their ``ppr_weight`` and
        ``ppr_relation_features``, and sinusoidal sequence positions all run on
        packed tokens.

        Below, "training" means that autograd is recording, that is, gradients are
        enabled and an input requires grad. It is not ``module.training``, except
        for attention dropout, which is active only in ``module.training``.

        With ``attention_dropout_rate > 0``, training attention runs SDPA per length
        bucket on the GPU, and eval attention runs the varlen kernel. With pairwise
        attention biases, training attention runs SDPA per length bucket on every
        layer that queries all tokens. At inference those layers run the varlen
        kernel once per length bucket with that bucket's bias, when the bucket
        lengths are multiples of 8. The last ``anchor_only`` layer runs the kernel
        with row 0 of the bias as a per-key bias. Relation attention
        (``edge_type_bilinear``, ``edge_type_hgt``) adds the per-edge relation
        scores to a per-layer copy of the length-bucketed per-pair bias, so in
        training those layers also run SDPA per length bucket, and at inference
        the kernel per bucket. The last ``anchor_only`` layer adds the scores to the
        per-key bias instead and runs the kernel. A per-key-only bias runs the
        kernel with a stride-0 bias at inference, without widening the head dim.
        Training folds it into q and k.

        Every other config uses padded sequences. So does every CPU run, and
        every CUDA run in a dtype other than float16, bfloat16 and float32, which
        the varlen kernel needs. A batch whose k-hop candidate set is too large for the packed layout also runs padded;
        these batches are counted, and a warning is logged on the 1st, 2nd, 4th,
        ... occurrence. The reasons a config cannot be packed are logged at
        construction.

        Both paths give the same embeddings and gradients up to float error. With
        ``dropout_rate > 0`` or ``attention_dropout_rate > 0`` the train-mode
        dropout masks differ between paths, but follow the same distribution.

        The packed path reads ``hop_distance`` from the batch attribute, like the
        padded path. Only when a ``"khop"`` batch has no attribute does it compute
        the hop from the layout (the first-reach directed hop in
        ``sampling_direction``).

        Host reads: a ``"khop"`` config with no anchor attribute other than
        ``hop_distance``, no pairwise bias and no relation messages keeps a fixed
        number of host reads per batch, also when it reads the batch's
        ``hop_distance``. Relation messages add reads. Each anchor attribute
        other than ``hop_distance`` is looked up in its sparse CSR matrix, which
        adds a host read and data-dependent shapes. Each pairwise attention bias
        adds an ``.any()`` and a ``nonzero`` host read, also with data-dependent
        shapes. The PPR sequence builder reads the longest candidate list and uses
        boolean masks. Such configs, and every ``"ppr"`` config, do not
        whole-encoder compile and have no fixed host-read count.

        This encoder uses ``nn.LazyLinear`` for node-level PE fusion. If you wrap
        it with ``DistributedDataParallel``, run one representative no-grad
        forward first, passing ``anchor_node_ids``/``anchor_node_type`` for the
        graph-transformer path, or load a checkpoint before DDP so all ranks see
        initialized weights.

        TODO: Pairwise relative bias is currently materialized densely for the selected
            sequence. That is fine for moderate ``max_seq_len``, but a chunked or
            sparse LPFormer-style path is still future work for larger sequences.

    Example:
        >>> from gigl.nn.graph_transformer import GraphTransformerEncoder
        >>> encoder = GraphTransformerEncoder(
        ...     node_type_to_feat_dim_map={NodeType("user"): 64, NodeType("item"): 32},
        ...     edge_type_to_feat_dim_map={},
        ...     hid_dim=128,
        ...     out_dim=64,
        ...     num_layers=2,
        ...     num_heads=4,
        ... )
        >>> embeddings = encoder(data, anchor_node_type=NodeType("user"), device=device)
    """

    def __init__(
        self,
        node_type_to_feat_dim_map: dict[NodeType, int],
        edge_type_to_feat_dim_map: dict[EdgeType, int],
        hid_dim: int,
        out_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 2,
        max_seq_len: int = 128,
        hop_distance: int = 2,
        sequence_construction_method: Literal["khop", "ppr"] = "khop",
        sequence_positional_encoding_type: Optional[str] = None,
        readout_mode: Literal[
            "anchor_neighbor_attention",
            "anchor_only",
        ] = "anchor_neighbor_attention",
        dropout_rate: float = 0.1,
        attention_dropout_rate: float = 0.0,
        should_l2_normalize_embedding_layer_output: bool = False,
        pe_attr_names: Optional[list[str]] = None,
        anchor_based_attention_bias_attr_names: Optional[list[str]] = None,
        anchor_based_input_attr_names: Optional[list[str]] = None,
        anchor_based_input_embedding_dict: Optional[nn.ModuleDict] = None,
        pairwise_attention_bias_attr_names: Optional[list[str]] = None,
        sampling_direction: Literal["in", "out"] = "out",
        prioritize_hop_order: bool = False,
        feature_embedding_layer_dict: Optional[nn.ModuleDict] = None,
        pe_integration_mode: Literal["concat", "add"] = "concat",
        activation: str = "gelu",
        feedforward_ratio: Optional[float] = None,
        relation_attention_mode: Literal[
            "none",
            "edge_type_bilinear",
            "edge_type_hgt",
        ] = "none",
        relation_message_mode: Literal[
            "none",
            "edge_type_linear",
            "edge_type_attention",
        ] = "none",
        **kwargs: object,
    ) -> None:
        super().__init__()
        del kwargs

        if pe_integration_mode not in {"concat", "add"}:
            raise ValueError(
                "pe_integration_mode must be one of {'concat', 'add'}, "
                f"got '{pe_integration_mode}'"
            )
        if readout_mode not in {"anchor_neighbor_attention", "anchor_only"}:
            raise ValueError(
                "readout_mode must be one of "
                "{'anchor_neighbor_attention', 'anchor_only'}, "
                f"got '{readout_mode}'"
            )

        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be at least 1, got {max_seq_len}")
        if hop_distance < 0:
            raise ValueError(f"hop_distance must be non-negative, got {hop_distance}")

        self._hid_dim = hid_dim
        self._out_dim = out_dim
        self._max_seq_len = max_seq_len
        self._hop_distance = hop_distance
        self._readout_mode = readout_mode
        if sequence_construction_method not in {"khop", "ppr"}:
            raise ValueError(
                "sequence_construction_method must be one of {'khop', 'ppr'}, "
                f"got '{sequence_construction_method}'"
            )
        if sampling_direction not in {"in", "out"}:
            raise ValueError(
                "sampling_direction must be one of {'in', 'out'}, "
                f"got '{sampling_direction}'"
            )
        if sequence_construction_method == "ppr" and sampling_direction != "out":
            raise ValueError(
                "sequence_construction_method='ppr' supports only "
                "sampling_direction='out'."
            )
        if prioritize_hop_order and sequence_construction_method != "khop":
            raise ValueError(
                "prioritize_hop_order=True is supported only with "
                "sequence_construction_method='khop'."
            )
        if sequence_positional_encoding_type is not None:
            sequence_positional_encoding_type = (
                sequence_positional_encoding_type.lower()
            )
            if sequence_positional_encoding_type == "none":
                sequence_positional_encoding_type = None
        if sequence_positional_encoding_type not in {None, "sinusoidal"}:
            raise ValueError(
                "sequence_positional_encoding_type must be one of "
                "{None, 'sinusoidal'}, "
                f"got '{sequence_positional_encoding_type}'"
            )
        if (
            sequence_construction_method == "khop"
            and sequence_positional_encoding_type is not None
        ):
            raise ValueError(
                "sequence_positional_encoding_type requires "
                "sequence_construction_method='ppr' because khop sequences do not "
                "enforce a stable token order."
            )
        if relation_attention_mode not in {
            "none",
            "edge_type_bilinear",
            "edge_type_hgt",
        }:
            raise ValueError(
                "relation_attention_mode must be one of "
                "{'none', 'edge_type_bilinear', 'edge_type_hgt'}, "
                f"got '{relation_attention_mode}'"
            )
        if relation_message_mode not in {
            "none",
            "edge_type_linear",
            "edge_type_attention",
        }:
            raise ValueError(
                "relation_message_mode must be one of "
                "{'none', 'edge_type_linear', 'edge_type_attention'}, "
                f"got '{relation_message_mode}'"
            )
        # Config loaders may pass OmegaConf ListConfig objects, which TorchDynamo cannot
        # trace. Plain lists iterate identically and keep the forward path traceable.
        pe_attr_names = list(pe_attr_names or ())
        anchor_based_attention_bias_attr_names = list(
            anchor_based_attention_bias_attr_names or ()
        )
        anchor_based_input_attr_names = list(anchor_based_input_attr_names or ())
        pairwise_attention_bias_attr_names = list(
            pairwise_attention_bias_attr_names or ()
        )
        anchor_bias_attr_names = anchor_based_attention_bias_attr_names
        anchor_input_attr_names = anchor_based_input_attr_names
        pairwise_bias_attr_names = pairwise_attention_bias_attr_names
        validate_reserved_anchor_feature_usage(
            pairwise_bias_attr_names=pairwise_bias_attr_names,
            anchor_bias_attr_names=anchor_bias_attr_names,
            anchor_input_attr_names=anchor_input_attr_names,
            sequence_construction_method=sequence_construction_method,
        )
        self._sequence_construction_method = sequence_construction_method
        self._sampling_direction = sampling_direction
        self._prioritize_hop_order = prioritize_hop_order
        self._sequence_positional_encoding_type = sequence_positional_encoding_type
        self._should_l2_normalize_embedding_layer_output = (
            should_l2_normalize_embedding_layer_output
        )
        self._pe_attr_names = pe_attr_names
        self._anchor_based_attention_bias_attr_names = (
            anchor_based_attention_bias_attr_names
        )
        self._anchor_based_input_attr_names = anchor_based_input_attr_names
        self._anchor_based_input_embedding_dict = anchor_based_input_embedding_dict
        self._pairwise_attention_bias_attr_names = pairwise_attention_bias_attr_names
        self._feature_embedding_layer_dict = feature_embedding_layer_dict
        self._pe_integration_mode = pe_integration_mode
        self._num_heads = num_heads
        self._relation_attention_mode = relation_attention_mode
        self._relation_message_mode = relation_message_mode
        self._edge_type_to_feat_dim_map = {
            edge_type: edge_type_to_feat_dim_map[edge_type]
            for edge_type in sorted(edge_type_to_feat_dim_map.keys())
        }
        # Relation vocabulary shared by relation-aware attention and messages;
        # each output relation index corresponds to one edge type in this list.
        self._relation_attention_edge_types = (
            list(self._edge_type_to_feat_dim_map.keys())
            if relation_attention_mode in {"edge_type_bilinear", "edge_type_hgt"}
            or relation_message_mode != "none"
            else []
        )
        anchor_input_embedding_attr_names = (
            set(anchor_based_input_embedding_dict.keys())
            if anchor_based_input_embedding_dict is not None
            else set()
        )
        invalid_anchor_input_embedding_attr_names = (
            anchor_input_embedding_attr_names - set(anchor_input_attr_names)
        )
        if invalid_anchor_input_embedding_attr_names:
            raise ValueError(
                "anchor_based_input_embedding_dict keys must be a subset of "
                "anchor_based_input_attr_names, got unexpected keys "
                f"{sorted(invalid_anchor_input_embedding_attr_names)}."
            )
        self._continuous_anchor_input_attr_names = [
            attr_name
            for attr_name in anchor_input_attr_names
            if attr_name not in anchor_input_embedding_attr_names
        ]
        if self._sequence_positional_encoding_type == "sinusoidal":
            self.register_buffer(
                "_sequence_positional_encoding_table",
                _build_sinusoidal_sequence_position_table(
                    max_seq_len=max_seq_len,
                    hid_dim=hid_dim,
                ),
                persistent=False,
            )
        else:
            self.register_buffer(
                "_sequence_positional_encoding_table",
                None,
                persistent=False,
            )

        # Per-node-type input projection to hid_dim (like HGT's lin_dict)
        self._node_projection_dict = nn.ModuleDict(
            {
                str(node_type): nn.Linear(feat_dim, hid_dim)
                for node_type, feat_dim in node_type_to_feat_dim_map.items()
            }
        )

        # PE fusion layers for node-level positional encodings.
        # In "concat" mode: projects [node_features || PE] → hid_dim
        # In "add" mode: projects PE → hid_dim, then adds to node features
        self._concat_pe_fusion_projection: Optional[nn.Module] = None
        has_node_level_pe = bool(pe_attr_names)
        if pe_integration_mode == "concat" and has_node_level_pe:
            self._concat_pe_fusion_projection = nn.LazyLinear(hid_dim)

        self._pe_projection: Optional[nn.Module] = None
        if pe_integration_mode == "add" and has_node_level_pe:
            self._pe_projection = nn.LazyLinear(hid_dim, bias=False)

        self._token_input_projection: Optional[nn.Module] = None
        if self._continuous_anchor_input_attr_names:
            self._token_input_projection = nn.LazyLinear(hid_dim, bias=False)

        self._anchor_pe_attention_bias_projection: Optional[nn.Linear] = None
        num_anchor_bias_attrs = len(self._anchor_based_attention_bias_attr_names or [])
        if num_anchor_bias_attrs > 0:
            self._anchor_pe_attention_bias_projection = nn.Linear(
                num_anchor_bias_attrs,
                num_heads,
                bias=False,
            )

        self._pairwise_pe_attention_bias_projection: Optional[nn.Linear] = None
        self._pairwise_nonmissing_attention_bias: Optional[nn.Parameter] = None
        if self._pairwise_attention_bias_attr_names:
            self._pairwise_pe_attention_bias_projection = nn.Linear(
                len(self._pairwise_attention_bias_attr_names),
                num_heads,
                bias=False,
            )
            self._pairwise_nonmissing_attention_bias = nn.Parameter(
                torch.zeros(num_heads)
            )

        # Transformer encoder layers
        # Default feedforward ratio: 4.0 for standard activations, 8/3 for XGLU
        # XGLU's gating mechanism doubles effective parameters, so smaller ratio
        # maintains similar parameter count to standard activations with ratio 4.
        is_xglu = activation.lower() in _XGLU_BASE_ACTIVATIONS
        if feedforward_ratio is None:
            feedforward_ratio = 8.0 / 3.0 if is_xglu else 4.0
        feedforward_dim = int(hid_dim * feedforward_ratio)
        self._encoder_layers = nn.ModuleList(
            [
                GraphTransformerEncoderLayer(
                    model_dim=hid_dim,
                    num_heads=num_heads,
                    feedforward_dim=feedforward_dim,
                    dropout_rate=dropout_rate,
                    attention_dropout_rate=attention_dropout_rate,
                    activation=activation,
                    relation_attention_mode=relation_attention_mode,
                    relation_message_mode=relation_message_mode,
                    num_relations=len(self._relation_attention_edge_types),
                )
                for _ in range(num_layers)
            ]
        )

        self._final_norm = nn.LayerNorm(hid_dim)

        # Readout attention: projects concatenated (anchor, neighbor) to score
        self._readout_attention: Optional[nn.Linear] = None
        if self._readout_mode == "anchor_neighbor_attention":
            self._readout_attention = nn.Linear(2 * hid_dim, 1)

        # Output projection: hid_dim -> out_dim
        self._output_projection = nn.Linear(hid_dim, out_dim)

        self._attention_dropout_rate = attention_dropout_rate
        unsupported_reasons = self._packed_unsupported_reasons()
        self._supports_packed_backend = not unsupported_reasons
        if unsupported_reasons:
            logger.info(
                "GraphTransformerEncoder will run on padded sequences, not packed "
                "tokens, because: " + "; ".join(unsupported_reasons)
            )
        self._packed_fallback_count = 0
        # A khop sequence holds hops 0 to ``hop_distance``, so the embedding needs
        # ``hop_distance + 1`` entries. PPR sequences take their hops from the
        # batch, so there is nothing to check.
        if (
            self._sequence_construction_method == "khop"
            and self._anchor_based_input_embedding_dict is not None
            and HOP_DISTANCE_FEATURE_NAME in self._anchor_based_input_embedding_dict
        ):
            num_embeddings = getattr(
                self._anchor_based_input_embedding_dict[HOP_DISTANCE_FEATURE_NAME],
                "num_embeddings",
                None,
            )
            if num_embeddings is not None and num_embeddings <= self._hop_distance:
                raise ValueError(
                    f"The '{HOP_DISTANCE_FEATURE_NAME}' embedding has {num_embeddings} "
                    f"entries, but hop_distance={self._hop_distance} needs at least "
                    f"{self._hop_distance + 1} (hops 0 to {self._hop_distance})."
                )

    def _packed_unsupported_reasons(self) -> list[str]:
        """Lists why this config cannot run on packed tokens; empty if it can."""
        unsupported_reasons: list[str] = []
        # Packed k-hop memory is O(anchors * width ** hop_distance), and the
        # candidate budget sends batches over it to the padded path. Past four
        # hops nearly every batch would exceed it. PPR sequences do not grow
        # with hop_distance.
        if self._sequence_construction_method == "khop" and self._hop_distance > 4:
            unsupported_reasons.append("hop_distance is above 4")
        return unsupported_reasons

    def _use_packed_backend(self, device: torch.device, dtype: torch.dtype) -> bool:
        """Returns whether this forward runs on packed tokens.

        Needs a supported config, CUDA, and a dtype the varlen kernel supports.
        """
        return (
            self._supports_packed_backend
            and device.type == "cuda"
            and dtype in _PACKED_KERNEL_DTYPES
        )

    def forward(
        self,
        data: torch_geometric.data.hetero_data.HeteroData,
        anchor_node_type: Optional[NodeType] = None,
        anchor_node_ids: Optional[Int64[Tensor, "anchors"]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Float[torch.Tensor, "anchors output_dim"]:
        """Run the forward pass of the Graph Transformer encoder.

        Args:
            data: Input HeteroData object with node features (``x_dict``)
                and edge indices (``edge_index_dict``).
            anchor_node_type: Node type for which to compute embeddings.
                If None, uses the first node type in data.
            anchor_node_ids: Optional tensor of local node indices within
                anchor_node_type to use as anchors. If None, uses the first
                batch_size nodes (seed nodes from neighbor sampling).
            device: Torch device for output tensors. If None, inferred from data.

        Returns:
            Embeddings tensor of shape ``(num_anchor_nodes, out_dim)``.
        """
        # Infer device from data if not provided
        if device is None:
            device = data[data.node_types[0]].x.device
        else:
            device = torch.device(device)

        # Use first node type if not specified
        if anchor_node_type is None:
            anchor_node_type = list(data.node_types)[0]

        # 0. Apply feature embedding if provided (without modifying original data)
        # 1. Project all node features to hid_dim
        # Build a new x_dict with processed features to avoid in-place
        # modifications. ``data.x_dict`` is avoided: it resolves through a regex
        # in ``HeteroData.__getattr__``, and ``torch.compile`` guards on the
        # global ``re`` cache, which other code mutates.
        projected_x_dict: dict[NodeType, torch.Tensor] = {}
        for node_type in data.node_types:
            x_processed = data[node_type].x.to(device)
            feature_embedding_layer = None
            if (
                self._feature_embedding_layer_dict is not None
                and node_type in self._feature_embedding_layer_dict
            ):
                feature_embedding_layer = self._feature_embedding_layer_dict[node_type]
            # Apply feature embedding if available for this node type
            if feature_embedding_layer is not None:
                x_processed = feature_embedding_layer(x_processed)
            # Project to hid_dim
            x_projected = self._node_projection_dict[str(node_type)](x_processed)
            node_pe_parts = []
            if self._pe_attr_names:
                node_pe_parts.append(
                    _get_node_type_positional_encodings(
                        data=data,
                        node_type=node_type,
                        pe_attr_names=self._pe_attr_names,
                        device=device,
                    )
                )
            if node_pe_parts:
                node_pe = torch.cat(node_pe_parts, dim=-1)
                if self._pe_integration_mode == "add":
                    if self._pe_projection is None:
                        raise ValueError("PE projection layer is not initialized.")
                    x_projected = x_projected + self._pe_projection(node_pe)
                else:
                    if self._concat_pe_fusion_projection is None:
                        raise ValueError(
                            "Concat PE fusion projection layer is not initialized."
                        )
                    x_projected = self._concat_pe_fusion_projection(
                        torch.cat([x_projected, node_pe], dim=-1)
                    )
            projected_x_dict[node_type] = x_projected

        # Plain dicts of the batch's edges, in the batch's edge type order.
        edge_index_dict: dict[tuple[str, str, str], Tensor] = {}
        edge_attr_dict: dict[tuple[str, str, str], Tensor] = {}
        ppr_is_expanded_dict: dict[tuple[str, str, str], Tensor] = {}
        for edge_type in data.edge_types:
            edge_store = data[edge_type]
            if "edge_index" not in edge_store:
                continue
            edge_index_dict[edge_type] = edge_store.edge_index
            if getattr(edge_store, "edge_attr", None) is not None:
                edge_attr_dict[edge_type] = edge_store.edge_attr
            # PPR expansion provenance lets the relation filter drop a
            # co-seeded positive's leaked edges.
            if getattr(edge_store, PPR_EXPANDED_FEATURE_NAME, None) is not None:
                ppr_is_expanded_dict[edge_type] = getattr(
                    edge_store, PPR_EXPANDED_FEATURE_NAME
                )
        # 2. Build sequences and run transformer
        # If anchor_node_ids provided, use those; otherwise use first batch_size nodes
        if anchor_node_ids is not None:
            num_anchor_nodes = anchor_node_ids.size(0)
        else:
            anchor_store = data[anchor_node_type]
            if hasattr(anchor_store, "batch_size"):
                num_anchor_nodes = anchor_store.batch_size
            else:
                num_anchor_nodes = projected_x_dict[anchor_node_type].size(0)

        if self._use_packed_backend(device, projected_x_dict[anchor_node_type].dtype):
            packed_embeddings = self._encode_packed(
                projected_x_dict=projected_x_dict,
                edge_index_dict=edge_index_dict,
                edge_attr_dict=edge_attr_dict,
                ppr_is_expanded_dict=ppr_is_expanded_dict,
                anchor_node_type=anchor_node_type,
                num_anchor_nodes=num_anchor_nodes,
                anchor_node_ids=anchor_node_ids,
                device=device,
                data=data,
            )
            if packed_embeddings is not None:
                return packed_embeddings
            hop_distance_is_used = (
                HOP_DISTANCE_FEATURE_NAME in self._anchor_based_input_attr_names
                or HOP_DISTANCE_FEATURE_NAME
                in self._anchor_based_attention_bias_attr_names
            )
            if hop_distance_is_used and not hasattr(data, HOP_DISTANCE_FEATURE_NAME):
                raise ValueError(
                    "This batch's k-hop layout is too large for the packed path, "
                    "so it runs on padded sequences, which read the "
                    f"'{HOP_DISTANCE_FEATURE_NAME}' attribute, and the batch has "
                    "none. Add AddHeteroHopDistanceEncoding(is_undirected=False, "
                    f"sampling_direction='{self._sampling_direction}', "
                    f"h_max>={self._hop_distance}) to the pipeline, or sample fewer "
                    "neighbours per node so every batch fits the layout budget "
                    "(gigl.transforms.static_khop.MAX_LAYOUT_CANDIDATES)."
                )

        # Relative-encoding attributes (e.g., hop_distance stored as sparse matrix)
        relative_pe_attr_names = {
            attr_name
            for attr_name in (self._anchor_based_attention_bias_attr_names or [])
            if attr_name != PPR_WEIGHT_FEATURE_NAME
        }
        relative_pe_attr_names.update(self._anchor_based_input_attr_names or [])
        relative_pe_attr_names.update(self._pairwise_attention_bias_attr_names or [])
        relative_pe_attr_names.discard(PPR_WEIGHT_FEATURE_NAME)
        relative_pe_attr_names.discard(PPR_RELATION_FEATURES_NAME)
        graph_attr_dict = {
            attr_name: getattr(data, attr_name)
            for attr_name in sorted(relative_pe_attr_names)
            if hasattr(data, attr_name)
        }

        (
            sequences,
            valid_mask,
            sequence_auxiliary_data,
        ) = tensors_to_graph_transformer_input(
            x_dict=projected_x_dict,
            edge_index_dict=edge_index_dict,
            edge_attr_dict=edge_attr_dict,
            graph_attr_dict=graph_attr_dict,
            ppr_is_expanded_dict=ppr_is_expanded_dict,
            # Typed-PPR per-edge-type channel masks drive the relation filter.
            # Check membership first: a missing-attribute lookup on HeteroData
            # runs a regex, which torch.compile guards on.
            ppr_relation_channel_masks=(
                data.ppr_relation_channel_masks
                if "ppr_relation_channel_masks" in data
                else None
            ),
            batch_size=num_anchor_nodes,
            max_seq_len=self._max_seq_len,
            anchor_node_type=anchor_node_type,
            anchor_node_ids=anchor_node_ids,
            hop_distance=self._hop_distance,
            sequence_construction_method=self._sequence_construction_method,
            sampling_direction=self._sampling_direction,
            prioritize_hop_order=self._prioritize_hop_order,
            node_global_ids_dict=(
                get_node_global_ids_dict(data)
                if self._sequence_construction_method == "ppr"
                else None
            ),
            anchor_based_attention_bias_attr_names=self._anchor_based_attention_bias_attr_names,
            anchor_based_input_attr_names=self._anchor_based_input_attr_names,
            pairwise_attention_bias_attr_names=self._pairwise_attention_bias_attr_names,
            relation_edge_types=(
                self._relation_attention_edge_types
                if self._relation_attention_mode
                in {"edge_type_bilinear", "edge_type_hgt"}
                or self._relation_message_mode != "none"
                else None
            ),
        )

        # Free memory after sequences are built
        del projected_x_dict

        if sequences.size(-1) != self._hid_dim:
            raise ValueError(
                f"Expected sequence dim {self._hid_dim} after node projection, "
                f"got {sequences.size(-1)}."
            )

        token_input_features = sequence_auxiliary_data["token_input"]
        if token_input_features is not None:
            sequences = sequences + self._build_token_input_contribution(
                token_input_features=token_input_features,
                sequences=sequences,
                valid_mask=valid_mask,
            )

        sequence_positional_encoding = self._get_sequence_positional_encoding(
            valid_mask=valid_mask,
            sequences=sequences,
        )
        if sequence_positional_encoding is not None:
            sequences = sequences + sequence_positional_encoding

        attn_bias = self._build_attention_bias(
            valid_mask=valid_mask,
            sequences=sequences,
            attention_bias_data=sequence_auxiliary_data,
        )

        embeddings = self._encode_and_readout(
            sequences=sequences,
            valid_mask=valid_mask,
            attn_bias=attn_bias,
            pairwise_relation_indices=sequence_auxiliary_data[
                "pairwise_relation_indices"
            ],
        )
        return self._project_output(embeddings)

    def _project_output(self, embeddings: Tensor) -> Tensor:
        """Projects encoder outputs to ``out_dim`` and optionally L2-normalizes."""
        embeddings = self._output_projection(embeddings)
        if self._should_l2_normalize_embedding_layer_output:
            embeddings = F.normalize(embeddings, p=2, dim=-1)
        return embeddings

    @torch.compiler.disable
    def _record_packed_fallback(self, error: KhopLayoutTooLargeError) -> None:
        """Counts a batch that fell back to padded sequences; warns on the 1st, 2nd, 4th, ...

        Excluded from ``torch.compile``: Dynamo guards on the value of a Python
        counter, so compiling this would recompile every time the count changes.
        """
        self._packed_fallback_count += 1
        count = self._packed_fallback_count
        if count & (count - 1) == 0:
            logger.warning(
                f"Running a batch on padded sequences ({count} so far) because "
                f"the packed k-hop layout is too large: {error}"
            )

    @torch.compiler.disable
    def _packed_batch_hop_distance(
        self,
        data: torch_geometric.data.hetero_data.HeteroData,
        token_anchor: Tensor,
        token_node: Tensor,
    ) -> Optional[Tensor]:
        """Looks up each packed token's hop in the batch's ``hop_distance`` attribute.

        The padded path reads the same attribute, so both paths give the same
        hops, also when the attribute is undirected or has a smaller ``h_max``.

        Excluded from ``torch.compile``, so the sparse CSR attribute stays out of
        the traced graph.

        Args:
            data: The batch.
            token_anchor: ``[num_tokens]`` homogeneous node id of each token's anchor.
            token_node: ``[num_tokens]`` homogeneous node id of each token.

        Returns:
            ``[num_tokens]`` long hops, 0 where the matrix has no entry, or None if
            the batch has no ``hop_distance`` attribute.
        """
        if HOP_DISTANCE_FEATURE_NAME not in data:
            return None
        return lookup_csr_values_without_host_sync(
            getattr(data, HOP_DISTANCE_FEATURE_NAME), token_anchor, token_node
        ).long()

    def _encode_packed(
        self,
        projected_x_dict: dict[NodeType, Tensor],
        edge_index_dict: dict[tuple[str, str, str], Tensor],
        edge_attr_dict: dict[tuple[str, str, str], Tensor],
        ppr_is_expanded_dict: dict[tuple[str, str, str], Tensor],
        anchor_node_type: NodeType,
        num_anchor_nodes: int,
        anchor_node_ids: Optional[Tensor],
        device: torch.device,
        data: torch_geometric.data.hetero_data.HeteroData,
    ) -> Optional[Tensor]:
        """Encodes the anchors on packed tokens.

        With ``sequence_construction_method="ppr"``, ``_build_packed_ppr_layout``
        builds the layout from the batch's PPR edges instead, and the rest is the
        same. The example below is the k-hop case.

        ``_build_packed_layout`` calls ``pack_khop_layout``
        (``gigl.transforms.static_khop``), which decides which nodes each anchor
        sees and packs them into one flat token buffer described by a
        ``PackedLayout``. Packed attention (``gigl.nn.packed_attention``) then
        keeps every anchor's tokens apart using only ``cu_seqlens``.

        Worked example, run on CPU. A graph of 6 nodes with edges
        ``0->1, 0->2, 1->3, 2->3, 3->4, 4->5``, sampling direction ``"out"``,
        anchors ``[0, 3]``, ``hop_distance=2``, ``max_seq_len=4``.

        Each anchor's sequence is the anchor, then its neighbours in ascending
        node id. Anchor 0 sees node 0 (hop 0), nodes 1 and 2 (hop 1) and node 3
        (hop 2). Anchor 3 sees node 4 in one hop and node 5 in two, so its fourth
        grid cell is padding::

            >>> from gigl.transforms.static_khop import pack_khop_layout
            >>> edge_index = torch.tensor([[0, 0, 1, 2, 3, 4], [1, 2, 3, 3, 4, 5]])
            >>> layout = pack_khop_layout(
            ...     edge_index,
            ...     num_nodes=6,
            ...     anchor_indices=torch.tensor([0, 3]),
            ...     hop_distance=2,
            ...     max_seq_len=4,
            ... )
            >>> layout.cu_seqlens.tolist(), layout.max_seq_len
            ([0, 4, 7], 4)
            >>> layout.node_index.tolist()
            [0, 1, 2, 3, 3, 4, 5]
            >>> layout.token_attrs["hop_distance"].tolist()
            [0, 1, 1, 2, 0, 1, 2]
            >>> layout.sequence_id.tolist()
            [0, 0, 0, 0, 1, 1, 1]
            >>> layout.position.tolist()
            [0, 1, 2, 3, 0, 1, 2]

        ``flat_index`` selects the valid cells of the flattened
        ``[num_anchors, max_seq_len]`` grid. With 8 grid cells and 7 valid ones it
        is ``[0, 1, 2, 3, 4, 5, 6]``, and the cell ``[1, 3]`` (index 7) is the only
        one dropped. In a real batch most of the grid is padding.

        The token buffer ``x = node_features[layout.node_index]`` has shape
        ``[7, hidden]``. Rows 0 to 3 are anchor 0's tokens and rows 4 to 6 are
        anchor 3's. The hop embedding is added per token from the batch's
        ``hop_distance`` attribute when it has one, else from
        ``token_attrs["hop_distance"]``.

        Every layer then runs on ``[num_tokens, hidden]``. The norm, the q/k/v
        projections, the output projection and the FFN act on each row alone, so
        they never see sequence boundaries. Attention gets
        ``cu_seqlens=[0, 4, 7]`` and calls the varlen kernel, so rows 0 to 3 only
        attend to each other and rows 4 to 6 only to each other.

        The first token of each sequence is the anchor, at row
        ``cu_seqlens[:-1]``, here rows ``[0, 4]``. The last layer needs only those
        rows as queries. It projects just those two rows and passes
        ``cu_seqlens_q=arange(num_sequences + 1)`` (``[0, 1, 2]``) with one query
        per sequence, while keys and values still cover all 7 tokens. Its output
        is ``[num_anchors, hidden]`` and goes straight to the final norm.
        With ``readout_mode="anchor_neighbor_attention"`` the last layer runs on all
        tokens instead, and ``_packed_neighbor_readout`` adds each anchor's
        attention-weighted neighbors to it.

        With no anchors, returns an empty ``[0, out_dim]`` tensor before building a
        layout.

        The layout sorts the sequences by length, so the anchors are permuted to
        match and ``_packed_readout`` restores the caller's order.

        Returns:
            ``[num_anchor_nodes, out_dim]`` embeddings in anchor order after the final
            norm, the readout and the output projection, or None if the batch's k-hop
            candidate set is too large to lay out. The caller then runs the padded
            path.
        """
        node_features = concat_tensors(list(projected_x_dict.values()), dim=0)
        if num_anchor_nodes == 0:
            return self._project_output(
                node_features.new_empty(0, node_features.size(-1))
            )
        node_type_offsets = get_node_type_offsets(projected_x_dict)
        if anchor_node_ids is not None:
            anchor_local_indices = anchor_node_ids.to(device)
        else:
            anchor_local_indices = torch.arange(num_anchor_nodes, device=device)
        anchor_node_index = node_type_offsets[anchor_node_type] + anchor_local_indices
        if self._sequence_construction_method == "ppr":
            layout: Optional[PackedLayout] = self._build_packed_ppr_layout(
                edge_index_dict=edge_index_dict,
                edge_attr_dict=edge_attr_dict,
                ppr_is_expanded_dict=ppr_is_expanded_dict,
                node_type_offsets=node_type_offsets,
                num_nodes=node_features.size(0),
                anchor_indices=anchor_node_index,
                data=data,
            )
        else:
            edge_index = to_homogeneous_edge_index(
                edge_index_dict=edge_index_dict,
                node_type_offsets=node_type_offsets,
                device=device,
            )
            layout = self._build_packed_layout(
                edge_index=edge_index,
                num_nodes=node_features.size(0),
                anchor_indices=anchor_node_index,
                edge_index_dict=edge_index_dict,
                node_type_offsets=node_type_offsets,
            )
        if layout is None:
            return None
        if layout.sequence_order is not None:
            anchor_node_index = anchor_node_index[layout.sequence_order]
        x = self._packed_token_inputs(
            node_features[layout.node_index], layout, anchor_node_index, data
        )
        if self._sequence_positional_encoding_table is not None:
            position_table = cast(Tensor, self._sequence_positional_encoding_table)
            x = x + position_table[layout.position].to(x.dtype)
        bias = self._packed_attention_bias(layout, anchor_node_index, data)
        x = self._run_packed_layers(x, layout, bias)
        return self._project_output(self._packed_readout(x, layout))

    def _build_packed_layout(
        self,
        edge_index: Tensor,
        num_nodes: int,
        anchor_indices: Tensor,
        edge_index_dict: dict[tuple[str, str, str], Tensor],
        node_type_offsets: dict[NodeType, int],
    ) -> Optional[PackedLayout]:
        """Builds the packed k-hop layout of the anchors.

        Args:
            edge_index: ``[2, num_edges]`` homogeneous batch edges.
            num_nodes: Number of nodes over all node types.
            anchor_indices: Homogeneous node id of each anchor.
            edge_index_dict: Batch edges by edge type.
            node_type_offsets: Offset of each node type in the homogeneous ids.

        Returns:
            The layout, with ``relation_edges`` set when a relation attention or
            message mode is on, or None if the batch's k-hop candidate set is too
            large to lay out.
        """
        if self._prioritize_hop_order:
            ordering = "hop"
        else:
            ordering = "node_id"
        try:
            layout = pack_khop_layout(
                edge_index,
                num_nodes=num_nodes,
                anchor_indices=anchor_indices,
                hop_distance=self._hop_distance,
                max_seq_len=self._max_seq_len,
                sampling_direction=self._sampling_direction,
                ordering=ordering,
                sort_by_length=True,
            )
        except KhopLayoutTooLargeError as error:
            self._record_packed_fallback(error)
            return None
        if not self._relation_attention_edge_types:
            return layout
        return layout._replace(
            relation_edges=self._build_packed_relation_edges(
                edge_index_dict=edge_index_dict,
                node_type_offsets=node_type_offsets,
                num_nodes=num_nodes,
                layout=layout,
            )
        )

    def _build_packed_ppr_layout(
        self,
        edge_index_dict: dict[tuple[str, str, str], Tensor],
        edge_attr_dict: dict[tuple[str, str, str], Tensor],
        ppr_is_expanded_dict: dict[tuple[str, str, str], Tensor],
        node_type_offsets: dict[NodeType, int],
        num_nodes: int,
        anchor_indices: Tensor,
        data: torch_geometric.data.hetero_data.HeteroData,
    ) -> PackedLayout:
        """Builds the packed PPR layout of the anchors.

        ``build_ppr_sequence_grids`` picks each anchor's tokens, as on the padded
        path, so both paths see the same sequences, PPR features and relation
        filter. ``pack_sequences`` then packs the grids, sorted by length like the
        k-hop layout. The PPR weight and relation features go into ``token_attrs``.
        The per-token expansion bitmask goes to the relation edge lookup, which uses
        it to filter the relation edges.

        Args:
            edge_index_dict: Batch edges by edge type.
            edge_attr_dict: Edge features by edge type.
            ppr_is_expanded_dict: Per-edge ``ppr_is_expanded`` flags by edge type.
            node_type_offsets: Offset of each node type in the homogeneous ids.
            num_nodes: Number of nodes over all node types.
            anchor_indices: Homogeneous node id of each anchor.
            data: The batch, read for ``ppr_relation_channel_masks``.

        Returns:
            The layout, with ``relation_edges`` set when a relation attention or
            message mode is on.
        """
        validate_ppr_sequence_input(edge_index_dict, edge_attr_dict)
        token_attr_names = set(self._anchor_based_attention_bias_attr_names) | set(
            self._anchor_based_input_attr_names
        )
        grids = build_ppr_sequence_grids(
            edge_index_dict=edge_index_dict,
            edge_attr_dict=edge_attr_dict,
            ppr_is_expanded_dict=ppr_is_expanded_dict,
            node_type_offsets=node_type_offsets,
            anchor_indices=anchor_indices,
            num_nodes=num_nodes,
            max_seq_len=self._max_seq_len,
            include_anchor_first=True,
            device=anchor_indices.device,
            return_edge_weights=PPR_WEIGHT_FEATURE_NAME in token_attr_names,
            return_relation_features=PPR_RELATION_FEATURES_NAME in token_attr_names,
            return_expanded_token_mask=bool(self._relation_attention_edge_types),
            node_global_ids_dict=get_node_global_ids_dict(data),
        )
        attr_grids: dict[str, Tensor] = {}
        if grids.ppr_weight is not None:
            attr_grids[PPR_WEIGHT_FEATURE_NAME] = grids.ppr_weight
        if grids.ppr_relation_features is not None:
            attr_grids[PPR_RELATION_FEATURES_NAME] = grids.ppr_relation_features
        layout = pack_sequences(
            grids.valid_mask.sum(dim=1),
            self._max_seq_len,
            node_grid=grids.node_index,
            attr_grids=attr_grids,
            sort_by_length=True,
        )
        if not self._relation_attention_edge_types:
            return layout
        # The layout sorts the sequences by length, so its grid rows are in packed
        # order, while the mask is still in anchor order. The relation edge lookup
        # indexes the mask by grid row, so permute it to match.
        expanded_token_mask = grids.expanded_token_mask
        if expanded_token_mask is not None and layout.sequence_order is not None:
            expanded_token_mask = expanded_token_mask[layout.sequence_order]
        relation_channel_masks = None
        # Check membership first: a missing-attribute lookup on HeteroData runs
        # a regex, which torch.compile guards on.
        if "ppr_relation_channel_masks" in data:
            relation_channel_masks = data.ppr_relation_channel_masks
        return layout._replace(
            relation_edges=self._build_packed_relation_edges(
                edge_index_dict=edge_index_dict,
                node_type_offsets=node_type_offsets,
                num_nodes=num_nodes,
                layout=layout,
                expanded_token_mask=expanded_token_mask,
                relation_channel_masks=relation_channel_masks,
            )
        )

    def _packed_anchor_relative_features(
        self,
        attr_names: Sequence[str],
        layout: PackedLayout,
        anchor_node_index: Int64[Tensor, "num_sequences"],
        data: torch_geometric.data.hetero_data.HeteroData,
    ) -> Float[Tensor, "num_tokens num_columns"]:
        """Looks up each token's value of the anchor-relative attributes.

        The hop distance comes from the batch's ``hop_distance`` attribute when it
        has one, with no host read. Any other attribute in ``layout.token_attrs``
        comes from the layout: the hop distance of a k-hop layout when the batch
        has no attribute, and ``ppr_weight`` and ``ppr_relation_features`` of a
        PPR layout. Any other attribute is a sparse CSR matrix on the batch,
        indexed by (anchor, token node). It is looked up with
        ``lookup_csr_values``, which reads the longest row's length back from the
        device and has data-dependent shapes.

        Args:
            attr_names: Attributes to look up, one output column each.
            layout: Layout of the sequences.
            anchor_node_index: Homogeneous node id of each sequence's anchor.
            data: The batch holding the sparse attributes.

        Returns:
            ``[num_tokens, num_columns]`` values, one column per attribute and
            ``num_features`` columns for ``ppr_relation_features``. 0 where a
            matrix has no entry.

        Raises:
            ValueError: If a sparse attribute is not on ``data``, or if a PPR
                attribute was not computed for the layout.
        """
        if self._sequence_construction_method == "ppr":
            for name in (PPR_WEIGHT_FEATURE_NAME, PPR_RELATION_FEATURES_NAME):
                if name in attr_names and name not in layout.token_attrs:
                    raise ValueError(
                        f"'{name}' has no values: with max_seq_len="
                        f"{self._max_seq_len} the PPR sequences have no room for "
                        "neighbors beyond the anchor. Use max_seq_len > 1 or drop "
                        f"'{name}' from the anchor-based attributes."
                    )
        sparse_attr_names = [
            name for name in attr_names if name not in layout.token_attrs
        ]
        matrices: dict[str, Tensor] = {}
        if sparse_attr_names:
            graph_attr_dict = {
                name: getattr(data, name) for name in sparse_attr_names if name in data
            }
            matrices = dict(
                zip(
                    sparse_attr_names,
                    get_sparse_feature_matrices(
                        graph_attr_dict=graph_attr_dict,
                        attr_names=sparse_attr_names,
                        missing_attr_error_prefix="Anchor-based attribute",
                    ),
                )
            )
        columns: list[Tensor] = []
        for name in attr_names:
            batch_hop: Optional[Tensor] = None
            if name == HOP_DISTANCE_FEATURE_NAME:
                batch_hop = self._packed_batch_hop_distance(
                    data, anchor_node_index[layout.sequence_id], layout.node_index
                )
            if batch_hop is not None:
                values = batch_hop.float()
            elif name in layout.token_attrs:
                values = layout.token_attrs[name].float()
            else:
                values = lookup_csr_values(
                    csr_matrix=matrices[name],
                    row_indices=anchor_node_index[layout.sequence_id],
                    col_indices=layout.node_index,
                )
            if values.dim() == 1:
                values = values.unsqueeze(-1)
            columns.append(values)
        return torch.cat(columns, dim=-1)

    def _packed_token_inputs(
        self,
        x: Float[Tensor, "tokens hid_dim"],
        layout: PackedLayout,
        anchor_node_index: Int64[Tensor, "num_sequences"],
        data: torch_geometric.data.hetero_data.HeteroData,
    ) -> Float[Tensor, "tokens hid_dim"]:
        """Adds the anchor-relative inputs to the packed token features.

        Attributes with an embedding add the embedding of their value. The others
        are concatenated and go through the token projection.

        Args:
            x: Token features.
            layout: Layout of the sequences.
            anchor_node_index: Homogeneous node id of each sequence's anchor.
            data: The batch holding the sparse attributes.

        Returns:
            ``x`` plus the anchor-relative input contributions, same shape.
        """
        embedding_dict = self._anchor_based_input_embedding_dict
        if embedding_dict is not None:
            for attr_name, embedding_layer in embedding_dict.items():
                indices = self._packed_anchor_relative_features(
                    [attr_name], layout, anchor_node_index, data
                )
                x = x + embedding_layer(indices.squeeze(-1).long()).to(x.dtype)
        if self._continuous_anchor_input_attr_names:
            continuous = self._packed_anchor_relative_features(
                self._continuous_anchor_input_attr_names,
                layout,
                anchor_node_index,
                data,
            )
            token_projection = cast(nn.Module, self._token_input_projection)
            x = x + token_projection(continuous.to(x.dtype))
        return x

    def _packed_attention_bias(
        self,
        layout: PackedLayout,
        anchor_node_index: Int64[Tensor, "num_sequences"],
        data: torch_geometric.data.hetero_data.HeteroData,
    ) -> Optional[PackedAttentionBias]:
        """The attention bias shared by every layer, or None for no bias.

        Args:
            layout: Layout of the sequences.
            anchor_node_index: Homogeneous node id of each sequence's anchor.
            data: The batch holding the sparse attributes.

        Returns:
            A per-key bias from the anchor-relative attention-bias attributes and
            a per-pair bias from the pairwise attention-bias attributes, each None
            when there are no such attributes, or None when there is neither.

        Raises:
            ValueError: If a pairwise attention-bias attribute is not on ``data``.
        """
        per_key = None
        projection = self._anchor_pe_attention_bias_projection
        if projection is not None:
            features = self._packed_anchor_relative_features(
                self._anchor_based_attention_bias_attr_names,
                layout,
                anchor_node_index,
                data,
            )
            per_key = projection(features.to(projection.weight.dtype))
        per_pair = None
        if self._pairwise_pe_attention_bias_projection is not None:
            per_pair = self._packed_pairwise_bias(layout, data)
        if per_key is None and per_pair is None:
            return None
        return PackedAttentionBias(per_key=per_key, per_pair=per_pair)

    def _packed_pairwise_bias(
        self,
        layout: PackedLayout,
        data: torch_geometric.data.hetero_data.HeteroData,
    ) -> Float[Tensor, "num_pair_cells"]:
        """The pairwise attention bias of every sequence, one block per length bucket.

        Each bucket's block is built from that bucket's node grid, so the cost
        follows the bucket lengths and not ``max_seq_len``.
        The block keeps the projection's output dtype.

        Args:
            layout: Layout of the sequences.
            data: The batch holding the sparse attributes.

        Returns:
            The flat ``PackedAttentionBias.per_pair`` bias: for each bucket in
            order, its row-major ``[bucket_sequences, num_heads, bucket_len,
            bucket_len]`` block.

        Raises:
            ValueError: If a pairwise attention-bias attribute is not on ``data``,
                or no pairwise features were found.
        """
        projection = cast(nn.Linear, self._pairwise_pe_attention_bias_projection)
        names = self._pairwise_attention_bias_attr_names
        matrices = get_sparse_feature_matrices(
            graph_attr_dict={
                name: getattr(data, name) for name in names if name in data
            },
            attr_names=names,
            missing_attr_error_prefix="Pairwise attention bias attribute",
        )
        node_grid, valid_mask = self._layout_grids(layout)
        blocks: list[Tensor] = []
        for bucket in layout_buckets(layout):
            bucket_len = bucket.bucket_len
            features, nonmissing_indices = lookup_pairwise_relative_features(
                node_index_sequences=node_grid[
                    bucket.first_sequence : bucket.end_sequence, :bucket_len
                ],
                valid_mask=valid_mask[
                    bucket.first_sequence : bucket.end_sequence, :bucket_len
                ],
                csr_matrices=matrices,
                attr_names=names,
                device=layout.node_index.device,
            )
            if features is None:
                raise ValueError(
                    "Pairwise attention biases are configured, but no pairwise "
                    "features were found."
                )
            projected = projection(features.to(projection.weight.dtype))
            block = projected.permute(0, 3, 1, 2).reshape(-1)
            if nonmissing_indices is not None and nonmissing_indices.numel() > 0:
                nonmissing_bias = cast(Tensor, self._pairwise_nonmissing_attention_bias)
                num_pairs = nonmissing_indices.size(0)
                heads = torch.arange(self._num_heads, device=block.device)
                rows = (
                    nonmissing_indices[:, 0:1] * self._num_heads + heads
                ) * bucket_len + nonmissing_indices[:, 1:2]
                cells = rows * bucket_len + nonmissing_indices[:, 2:3]
                block = block.index_add(
                    0,
                    cells.flatten(),
                    nonmissing_bias.to(block.dtype)
                    .expand(num_pairs, self._num_heads)
                    .flatten(),
                )
            blocks.append(block)
        if len(blocks) == 1:
            # Every block is already flat; skip the copy torch.cat would make.
            per_pair = blocks[0]
        else:
            per_pair = torch.cat(blocks)
        expected_cells = per_pair_bias_num_cells(layout, self._num_heads)
        if per_pair.numel() != expected_cells:
            raise ValueError(
                f"Pairwise bias has {per_pair.numel()} cells but the layout needs "
                f"{expected_cells}."
            )
        return per_pair

    def _run_packed_layers(
        self,
        x: Float[Tensor, "tokens hid_dim"],
        layout: PackedLayout,
        bias: Optional[PackedAttentionBias],
    ) -> Float[Tensor, "rows hid_dim"]:
        """Runs the encoder layers on packed tokens.

        Only the anchor token is read out with ``anchor_only``, so the last layer
        computes just those rows. The neighbour readout needs every token.

        Returns:
            ``[num_sequences, hid_dim]`` anchor states for ``readout_mode``
            ``"anchor_only"``, including with no layers, and
            ``[num_tokens, hid_dim]`` otherwise.
        """
        anchor_only = self._readout_mode == "anchor_only"
        num_layers = len(self._encoder_layers)
        for layer_index, encoder_layer in enumerate(self._encoder_layers):
            if isinstance(encoder_layer, torch._dynamo.eval_frame.OptimizedModule):
                raise ValueError(
                    f"Encoder layer {layer_index} is a torch.compile'd module. "
                    "torch.compile(layer) compiles only forward(), so the packed "
                    "path would run it eagerly. Compile the whole encoder with "
                    "torch.compile(encoder), or compile each layer's methods in "
                    "place:\n"
                    "    for layer in encoder._encoder_layers:\n"
                    "        layer.forward = torch.compile(layer.forward)\n"
                    "        layer.forward_packed = torch.compile(layer.forward_packed)"
                )
            first_token_output = anchor_only and layer_index == num_layers - 1
            relation_edges = layout.relation_edges
            if first_token_output and relation_edges is not None:
                relation_edges = relation_edges.anchor_edges
            x = self._run_packed_layer(
                cast(GraphTransformerEncoderLayer, encoder_layer),
                x,
                layout,
                first_token_output,
                relation_edges,
                bias=bias,
            )
        if anchor_only and num_layers == 0:
            return x[layout.cu_seqlens[:-1].long()]
        return x

    def _packed_readout(
        self,
        x: Float[Tensor, "rows hid_dim"],
        layout: PackedLayout,
    ) -> Float[Tensor, "sequences hid_dim"]:
        """Applies the final norm, then the readout.

        Args:
            x: Output of ``_run_packed_layers``.
            layout: Layout of the sequences in ``x``.

        Returns:
            One embedding per sequence, in the caller's anchor order.
        """
        x = self._final_norm(x)
        if self._readout_mode != "anchor_only":
            x = self._packed_neighbor_readout(x, layout)
        if layout.sequence_order is None:
            return x
        return x.new_empty(x.shape).index_copy(0, layout.sequence_order, x)

    def _packed_neighbor_readout(
        self,
        x: Float[Tensor, "tokens hid_dim"],
        layout: PackedLayout,
    ) -> Float[Tensor, "sequences hid_dim"]:
        """Packed version of the ``anchor_neighbor_attention`` readout.

        Each anchor gets itself plus the sum of its neighbors weighted by a softmax
        over its own sequence. Boolean indexing and the softmax's default node count
        would read sizes back from the GPU, so the anchor tokens are masked out of
        the softmax instead of dropped, and the softmax is given ``num_nodes``.

        Args:
            x: Final-normed token states, the anchor first in each sequence.
            layout: Layout of the sequences in ``x``.

        Returns:
            One embedding per sequence. A sequence with no neighbors gives its anchor.
        """
        if self._readout_attention is None:
            raise ValueError("Readout attention layer is not initialized.")
        num_sequences = layout.cu_seqlens.numel() - 1
        sequence_id = layout.sequence_id
        is_neighbor = layout.position != 0
        anchor = x[layout.cu_seqlens[:-1].long()]
        scores = self._readout_attention(
            torch.cat([anchor[sequence_id], x], dim=-1)
        ).squeeze(-1)
        # A finite fill keeps a sequence with only its anchor free of NaN.
        scores = scores.masked_fill(~is_neighbor, torch.finfo(scores.dtype).min)
        weights = softmax(scores, index=sequence_id, num_nodes=num_sequences)
        weights = weights * is_neighbor.to(weights.dtype)
        return anchor.index_add(0, sequence_id, x * weights.unsqueeze(-1))

    def _run_packed_layer(
        self,
        layer: GraphTransformerEncoderLayer,
        x: Tensor,
        layout: PackedLayout,
        first_token_output: bool,
        relation_edges: Optional[PackedRelationEdges],
        bias: Optional[PackedAttentionBias] = None,
    ) -> Tensor:
        """Runs one layer on packed tokens.

        A subclass can override this to wrap the call, for example in
        ``torch.utils.checkpoint.checkpoint``. The layer reads no host values,
        so it can be recomputed.

        Args:
            layer: The layer to run.
            x: Packed token states.
            layout: Layout of the sequences in ``x``.
            first_token_output: Compute only each sequence's first token.
            relation_edges: The relation edges for this layer, which replace
                ``layout.relation_edges``.
            bias: Optional additive attention bias.
        """
        return layer.forward_packed(
            x,
            layout._replace(relation_edges=relation_edges),
            first_token_output=first_token_output,
            bias=bias,
        )

    def _layout_grids(
        self, layout: PackedLayout
    ) -> tuple[Int64[Tensor, "num_sequences max_seq_len"], Tensor]:
        """The layout's tokens on the padded grid.

        Returns:
            ``[num_sequences, max_seq_len]`` homogeneous node ids, -1 in padding,
            and the boolean mask of the non-padding positions.
        """
        device = layout.node_index.device
        num_sequences = layout.cu_seqlens.numel() - 1
        node_index = torch.full(
            (num_sequences * layout.max_seq_len,), -1, dtype=torch.long, device=device
        )
        node_index[layout.flat_index] = layout.node_index
        node_index = node_index.view(num_sequences, layout.max_seq_len)
        lengths = layout.cu_seqlens[1:] - layout.cu_seqlens[:-1]
        valid_mask = torch.arange(
            layout.max_seq_len, device=device
        ) < lengths.unsqueeze(1)
        return node_index, valid_mask

    def _build_packed_relation_edges(
        self,
        edge_index_dict: dict[tuple[str, str, str], Tensor],
        node_type_offsets: dict[NodeType, int],
        num_nodes: int,
        layout: PackedLayout,
        expanded_token_mask: Optional[Tensor] = None,
        relation_channel_masks: Optional[dict[tuple[str, str, str], int]] = None,
    ) -> PackedRelationEdges:
        """Matches the batch's edges to packed token pairs.

        Uses the padded path's edge matcher on the layout, so the edges are the
        ones it would give the padded sequences. For k-hop sequences these are
        the edges between two kept tokens whose target (``"in"`` sampling) or
        source (``"out"``) is fewer than ``hop_distance`` hops from the anchor.
        For PPR sequences, ``expanded_token_mask`` and ``relation_channel_masks``
        drop the edges of tokens the anchor did not expand.

        Args:
            edge_index_dict: Batch edges by edge type.
            node_type_offsets: Offset of each node type in the homogeneous ids.
            num_nodes: Number of nodes over all node types.
            layout: Layout of the packed tokens. A k-hop layout has
                ``hop_distance`` in ``token_attrs``.
            expanded_token_mask: PPR only: ``[num_sequences, max_seq_len]``
                bitmask of the channels in which the anchor pushed each token.
            relation_channel_masks: PPR only: the channels allowed to fetch each
                edge type, for typed PPR.

        Returns:
            The edges into every token, grouped by relation.
        """
        device = layout.node_index.device
        node_index, valid_mask = self._layout_grids(layout)
        frontier_keys = None
        if self._sequence_construction_method == "khop":
            frontier_keys = self._packed_khop_frontier_keys(
                layout, node_index, valid_mask, num_nodes
            )
        # The callers return early when there are no relation edge types, so the
        # lookup returns a tensor.
        relation_edges = cast(
            Tensor,
            lookup_pairwise_relation_indices(
                edge_index_dict=edge_index_dict,
                node_index_sequences=node_index,
                valid_mask=valid_mask,
                relation_edge_types=self._relation_attention_edge_types,
                node_type_offsets=node_type_offsets,
                num_nodes=num_nodes,
                device=device,
                expanded_token_mask=expanded_token_mask,
                relation_channel_masks=relation_channel_masks,
                frontier_batch_node_keys=frontier_keys,
                sampling_direction=self._sampling_direction,
            ),
        )
        first_tokens = layout.cu_seqlens[:-1].long()
        batch_indices, target_positions, source_positions, relations = (
            relation_edges.unbind(dim=1)
        )
        relations = relations.contiguous()
        edge_first_tokens = first_tokens[batch_indices]
        # Each relation's edges are contiguous, so one host read of the relation
        # boundaries gives all the segments. A last layer that computes only the
        # anchors reads the anchor edges' boundaries in the same host read.
        num_relations = len(self._relation_attention_edge_types)
        relation_ids = torch.arange(num_relations + 1, device=relations.device)
        edges = PackedRelationEdges(
            target=edge_first_tokens + target_positions,
            source=edge_first_tokens + source_positions,
            relation=relations,
            segments=(),
        )
        bounds_tensor = torch.searchsorted(relations, relation_ids)
        if self._readout_mode != "anchor_only" or len(self._encoder_layers) == 0:
            return edges._replace(
                segments=_get_relation_segments_from_bounds(bounds_tensor.tolist())
            )
        anchor_sorted_keys, anchor_order = _sort_anchor_relation_edges(
            layout, edges.target, relations, num_relations
        )
        anchor_bounds_tensor = torch.searchsorted(anchor_sorted_keys, relation_ids)
        bounds, anchor_bounds = torch.stack(
            [bounds_tensor, anchor_bounds_tensor]
        ).tolist()
        return edges._replace(
            segments=_get_relation_segments_from_bounds(bounds),
            anchor_edges=_anchor_relation_edges(
                edges, layout, anchor_order, anchor_bounds
            ),
        )

    def _packed_khop_frontier_keys(
        self,
        layout: PackedLayout,
        node_index: Tensor,
        valid_mask: Tensor,
        num_nodes: int,
    ) -> Tensor:
        """Builds the sorted frontier keys of the k-hop tokens.

        A frontier token is fewer than ``hop_distance`` hops out. Its key is
        ``sequence * num_nodes + node``. The other grid cells, padding included,
        sort last as a key that no edge has.

        Args:
            layout: Layout of the packed tokens, with ``hop_distance`` in
                ``token_attrs``.
            node_index: ``[num_sequences, max_seq_len]`` node id grid.
            valid_mask: ``[num_sequences, max_seq_len]`` real-token mask.
            num_nodes: Number of nodes over all node types.

        Returns:
            ``[num_sequences * max_seq_len]`` sorted keys, one per grid cell.
        """
        device = layout.node_index.device
        num_sequences = layout.cu_seqlens.numel() - 1
        hop_index = torch.zeros(
            num_sequences * layout.max_seq_len, dtype=torch.long, device=device
        )
        hop_index[layout.flat_index] = layout.token_attrs[HOP_DISTANCE_FEATURE_NAME]
        hop_index = hop_index.view(num_sequences, layout.max_seq_len)
        batch_node_keys = (
            torch.arange(num_sequences, device=device).unsqueeze(1) * num_nodes
            + node_index
        )
        frontier_keys, _ = (
            torch.where(
                valid_mask & (hop_index < self._hop_distance),
                batch_node_keys,
                torch.iinfo(torch.long).max,
            )
            .flatten()
            .sort()
        )
        return frontier_keys

    def _get_sequence_positional_encoding(
        self,
        valid_mask: Tensor,
        sequences: Tensor,
    ) -> Optional[Tensor]:
        if self._sequence_positional_encoding_type is None:
            return None
        if self._sequence_positional_encoding_type != "sinusoidal":
            raise ValueError(
                "Unsupported sequence_positional_encoding_type "
                f"'{self._sequence_positional_encoding_type}'."
            )
        if self._sequence_positional_encoding_table is None:
            raise ValueError("Sequence positional encoding table is not initialized.")
        position_table = cast(Tensor, self._sequence_positional_encoding_table)

        seq_len = sequences.size(1)
        if seq_len > position_table.size(0):
            raise ValueError(
                f"Sequence length {seq_len} exceeds configured max_seq_len "
                f"{position_table.size(0)}."
            )

        position_encoding = position_table[:seq_len]
        position_encoding = position_encoding.to(
            device=sequences.device,
            dtype=sequences.dtype,
        )
        position_encoding = position_encoding.unsqueeze(0).expand(
            sequences.size(0), -1, -1
        )
        return position_encoding * valid_mask.unsqueeze(-1).to(sequences.dtype)

    def _build_token_input_contribution(
        self,
        token_input_features: TokenInputData,
        sequences: Tensor,
        valid_mask: Tensor,
    ) -> Tensor:
        token_contribution = torch.zeros_like(sequences)
        valid_token_mask = valid_mask.unsqueeze(-1).to(sequences.dtype)

        if self._anchor_based_input_embedding_dict is not None:
            for (
                attr_name,
                embedding_layer,
            ) in self._anchor_based_input_embedding_dict.items():
                if attr_name not in token_input_features:
                    raise ValueError(
                        f"Token-input feature '{attr_name}' is missing from the "
                        "sequence auxiliary data."
                    )
                indices = token_input_features[attr_name]
                if indices.size(-1) != 1:
                    raise ValueError(
                        f"Embedded token-input feature '{attr_name}' must have "
                        f"shape (batch, seq, 1), got {indices.shape}."
                    )
                embedded_attr = embedding_layer(indices.squeeze(-1).long())
                if embedded_attr.shape != sequences.shape:
                    raise ValueError(
                        f"Embedded token-input feature '{attr_name}' must produce "
                        f"shape {sequences.shape}, got {embedded_attr.shape}."
                    )
                token_contribution = token_contribution + (
                    embedded_attr.to(sequences.dtype) * valid_token_mask
                )

        if self._continuous_anchor_input_attr_names:
            if self._token_input_projection is None:
                raise ValueError("Token-input projection is not initialized.")
            continuous_feature_parts: list[Tensor] = []
            for attr_name in self._continuous_anchor_input_attr_names:
                if attr_name not in token_input_features:
                    raise ValueError(
                        f"Token-input feature '{attr_name}' is missing from the "
                        "sequence auxiliary data."
                    )
                continuous_feature_parts.append(token_input_features[attr_name])
            token_contribution = token_contribution + (
                self._token_input_projection(
                    torch.cat(continuous_feature_parts, dim=-1).to(sequences.dtype)
                )
                * valid_token_mask
            )

        return token_contribution

    def _build_attention_bias(
        self,
        valid_mask: Tensor,
        sequences: Tensor,
        attention_bias_data: SequenceAuxiliaryData,
    ) -> Tensor:
        """Build additive attention bias from padding mask and learned relative PE projections.

        This function constructs a combined attention bias tensor that is added to
        attention scores before softmax. The bias has three components:

        1. **Padding mask bias**: Sets padded positions to a large negative value
           (``finfo.min / 2``, leaving additive headroom in low-precision dtypes)
           so they receive exactly zero attention weight after softmax.
           Shape: (batch, 1, 1, seq) broadcasts to (batch, num_heads, seq, seq)
           for key masking.

        2. **Anchor-relative bias** (optional): For each sequence position, looks up
           the PE value relative to the anchor (e.g., hop distance from anchor).
           Input shape: (batch, seq, num_anchor_attrs)
           After projection: (batch, num_heads, 1, seq) - same bias for all query positions.

        3. **Pairwise bias** (optional): For each (query, key) pair, looks up the PE
           value between those two nodes (e.g., random walk structural encoding).
           Input shape: (batch, seq, seq, num_pairwise_attrs)
           After projection: (batch, num_heads, seq, seq) - unique bias per query-key pair.

        Args:
            valid_mask: Boolean mask of shape (batch_size, seq_len) indicating
                valid (non-padding) positions.
            sequences: Input sequences of shape (batch_size, seq_len, hid_dim),
                used only to infer dtype and device.
            attention_bias_data: Dictionary containing optional PE tensors:
                - "anchor_bias": (batch, seq, num_anchor_attrs) or None
                - "pairwise_bias": (batch, seq, seq, num_pairwise_attrs) or None
                - "pairwise_nonmissing_indices": (num_pairs, 3) or None

        Returns:
            Combined attention bias tensor of shape (batch_size, num_heads, seq_len, seq_len)
            or broadcastable shape. Added to attention scores before softmax.

        Example:
            # With batch_size=2, seq_len=4, num_heads=8
            # valid_mask = [[T, T, T, F], [T, T, F, F]]
            #
            # Output attn_bias shape: (2, 8, 4, 4)
            # - Positions where valid_mask is False get -inf
            # - Anchor bias adds per-key bias (same for all queries)
            # - Pairwise bias adds unique bias for each (query, key) pair
        """
        batch_size, seq_len = valid_mask.shape
        dtype = sequences.dtype
        device = sequences.device
        # Large negative fill for padded key positions. finfo.min / 2 (rather
        # than finfo.min) leaves headroom so later ADDITIVE bias terms
        # (anchor-relative / pairwise projections) cannot overflow to -inf in
        # low-precision dtypes (fp16 min is only -65504) and yield NaNs in the
        # softmax. Half the dtype minimum still zeroes the attention weight
        # exactly after softmax.
        negative_inf = torch.finfo(dtype).min / 2.0

        # Step 1: Initialize with padding mask bias
        # Shape: (batch, 1, 1, seq) - broadcasts to mask invalid keys for all queries/heads
        attn_bias = torch.zeros(
            (batch_size, 1, 1, seq_len),
            dtype=dtype,
            device=device,
        )
        attn_bias = attn_bias.masked_fill(
            ~valid_mask.unsqueeze(1).unsqueeze(2),  # (batch, 1, 1, seq)
            negative_inf,
        )

        # Step 2: Add anchor-relative bias (optional)
        # Projects (batch, seq, num_attrs) → (batch, seq, num_heads)
        # Then reshapes to (batch, num_heads, 1, seq) for key-side bias
        anchor_bias_features = attention_bias_data.get("anchor_bias")
        if anchor_bias_features is not None:
            if self._anchor_pe_attention_bias_projection is None:
                raise ValueError("Anchor attention-bias projection is not initialized.")
            anchor_bias = self._anchor_pe_attention_bias_projection(
                anchor_bias_features.to(dtype)
            )  # (batch, seq, num_heads)
            anchor_bias = anchor_bias.permute(0, 2, 1).unsqueeze(
                2
            )  # (batch, num_heads, 1, seq)
            attn_bias = attn_bias + anchor_bias

        # Step 3: Add pairwise bias (optional)
        # Projects (batch, seq, seq, num_attrs) → (batch, seq, seq, num_heads)
        # Then reshapes to (batch, num_heads, seq, seq)
        pairwise_bias_features = attention_bias_data.get("pairwise_bias")
        if pairwise_bias_features is not None:
            if self._pairwise_pe_attention_bias_projection is None:
                raise ValueError(
                    "Pairwise attention-bias projection is not initialized."
                )
            pairwise_bias = self._pairwise_pe_attention_bias_projection(
                pairwise_bias_features.to(dtype)
            )  # (batch, seq, seq, num_heads)
            pairwise_bias = pairwise_bias.permute(
                0, 3, 1, 2
            )  # (batch, num_heads, seq, seq)
            attn_bias = attn_bias + pairwise_bias

        pairwise_nonmissing_indices = attention_bias_data.get(
            "pairwise_nonmissing_indices"
        )
        if pairwise_nonmissing_indices is not None:
            if self._pairwise_nonmissing_attention_bias is None:
                raise ValueError(
                    "Pairwise nonmissing attention bias is not initialized."
                )
            if pairwise_nonmissing_indices.numel() > 0:
                if attn_bias.shape[1:] != (self._num_heads, seq_len, seq_len):
                    attn_bias = attn_bias.expand(
                        batch_size,
                        self._num_heads,
                        seq_len,
                        seq_len,
                    ).clone()
                pairwise_nonmissing_indices = pairwise_nonmissing_indices.to(
                    device=device,
                    dtype=torch.long,
                )
                attn_bias_by_position = attn_bias.permute(0, 2, 3, 1)
                nonmissing_bias = self._pairwise_nonmissing_attention_bias.to(
                    dtype=attn_bias.dtype
                ).view(1, -1)
                attn_bias_by_position.index_put_(
                    (
                        pairwise_nonmissing_indices[:, 0],
                        pairwise_nonmissing_indices[:, 1],
                        pairwise_nonmissing_indices[:, 2],
                    ),
                    nonmissing_bias.expand(pairwise_nonmissing_indices.size(0), -1),
                    accumulate=True,
                )

        return attn_bias

    def _encode_and_readout(
        self,
        sequences: Tensor,
        valid_mask: Tensor,
        attn_bias: Optional[Tensor] = None,
        pairwise_relation_indices: Optional[Tensor] = None,
    ) -> Tensor:
        """Process sequences through transformer layers and attention readout.

        Args:
            sequences: Input tensor of shape ``(batch_size, max_seq_len, hid_dim)``.
            valid_mask: Boolean mask of shape ``(batch_size, max_seq_len)``.
            attn_bias: Optional additive attention bias broadcastable to
                ``(batch_size, num_heads, seq, seq)``.
            pairwise_relation_indices: Optional sparse relation coordinates shaped
                ``(num_relation_edges, 4)``.

        Returns:
            Output embeddings of shape ``(batch_size, hid_dim)``.
        """
        x = sequences * valid_mask.unsqueeze(-1).to(sequences.dtype)

        encoder_layers = self._encoder_layers
        use_anchor_only_final_layer = (
            self._readout_mode == "anchor_only" and len(encoder_layers) > 0
        )
        final_encoder_layer = (
            cast(GraphTransformerEncoderLayer, encoder_layers[-1])
            if use_anchor_only_final_layer
            else None
        )
        normal_encoder_layer_count = len(encoder_layers) - int(
            final_encoder_layer is not None
        )
        for encoder_layer_index in range(normal_encoder_layer_count):
            encoder_layer = cast(
                GraphTransformerEncoderLayer,
                encoder_layers[encoder_layer_index],
            )
            x = encoder_layer(
                x,
                attn_bias=attn_bias,
                pairwise_relation_indices=pairwise_relation_indices,
                valid_mask=valid_mask,
            )

        # ``anchor_only`` readout returns only position zero. In the final layer,
        # non-anchor outputs cannot affect that result, but the anchor still
        # attends over the full sequence as keys and values. Compute only the
        # anchor query/output and shorten the mask to match that one-token result.
        output_valid_mask = valid_mask
        if final_encoder_layer is not None:
            x = final_encoder_layer(
                x,
                attn_bias=attn_bias,
                pairwise_relation_indices=pairwise_relation_indices,
                valid_mask=valid_mask,
                query_seq_len=1,
            )
            output_valid_mask = valid_mask[:, :1]

        x = self._final_norm(x)
        x = x * output_valid_mask.unsqueeze(-1).to(x.dtype)

        # Readout: anchor (position 0) + attention-weighted neighbor aggregation
        anchor = x[:, 0, :].unsqueeze(1)  # (batch, 1, hid_dim)
        if self._readout_mode == "anchor_only":
            return anchor.squeeze(1)

        neighbors = x[:, 1:, :]  # (batch, seq-1, hid_dim)
        neighbor_valid_mask = valid_mask[:, 1:]
        seq_minus_one = neighbors.size(1)

        if seq_minus_one == 0:
            return anchor.squeeze(1)

        # Expand anchor to match neighbor dimension for concatenation
        anchor_expanded = anchor.expand(-1, seq_minus_one, -1)

        # Compute attention scores over neighbors
        if self._readout_attention is None:
            raise ValueError("Readout attention layer is not initialized.")
        readout_scores = self._readout_attention(
            torch.cat([anchor_expanded, neighbors], dim=-1)
        )  # (batch, seq-1, 1)
        readout_scores = readout_scores.masked_fill(
            ~neighbor_valid_mask.unsqueeze(-1),
            torch.finfo(readout_scores.dtype).min,
        )
        readout_weights = F.softmax(readout_scores, dim=1)  # (batch, seq-1, 1)
        readout_weights = torch.nan_to_num(readout_weights, nan=0.0)
        readout_weights = readout_weights * neighbor_valid_mask.unsqueeze(-1).to(
            readout_weights.dtype
        )

        neighbor_aggregation = (neighbors * readout_weights).sum(
            dim=1, keepdim=True
        )  # (batch, 1, hid_dim)

        output = (anchor + neighbor_aggregation).squeeze(1)  # (batch, hid_dim)

        return output
