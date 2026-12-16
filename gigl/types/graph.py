import gc
from collections import abc
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Final, Literal, Optional, TypeVar, Union, overload

import torch
from graphlearn_torch.partition import PartitionBook

from gigl.common.data.loader_types import SerializedTFRecordInfo
from gigl.common.logger import Logger
from gigl.common.utils.feature_quantization import SUPPORTED_QUANTIZATION_BITS
from gigl.common.utils.feature_quantization.lossless import FeatureCodec

# TODO(kmonte) - we should move gigl.src.common.types.graph_data to this file.
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation

logger = Logger()

DEFAULT_HOMOGENEOUS_NODE_TYPE = NodeType("default_homogeneous_node_type")
DEFAULT_HOMOGENEOUS_EDGE_TYPE = EdgeType(
    src_node_type=DEFAULT_HOMOGENEOUS_NODE_TYPE,
    relation=Relation("to"),
    dst_node_type=DEFAULT_HOMOGENEOUS_NODE_TYPE,
)

# The relation of the edges a PPR sampler emits, ``(seed_type, PPR_RELATION, neighbor_type)``: one edge per seed and
# PPR-selected neighbor, carrying the PPR weight. The graph transformer reads its PPR sequences from these edges.
PPR_RELATION: Final[Relation] = Relation("ppr")

_POSITIVE_LABEL_TAG = "_gigl_positive"
_NEGATIVE_LABEL_TAG = "_gigl_negative"

# We really should support PyG EdgeType natively but since we type ignore it that's not ideal atm...
# We can use this TypeVar to try and stem the bleeding (hopefully).
_EdgeType = TypeVar("_EdgeType", EdgeType, tuple[str, str, str])


# TODO(kmonte, mkolodner): Move SerializedGraphMetadata and maybe convert_pb_to_serialized_graph_metadata here.


@dataclass(frozen=True)
class FeaturePartitionData:
    """Data and indexing info of a node/edge feature partition."""

    # node/edge feature tensor
    feats: torch.Tensor
    # node/edge ids tensor corresponding to `feats`. This is Optional since we do not need this field for range-based partitioning
    ids: Optional[torch.Tensor]


@dataclass(frozen=True)
class GraphPartitionData:
    """Data and indexing info of a graph partition."""

    # edge index (rows, cols)
    edge_index: torch.Tensor
    # edge ids tensor corresponding to `edge_index`. This should only be `None` if there are no edge features to partition, removing the need for storing edge ids.
    edge_ids: Optional[torch.Tensor]
    # weights tensor corresponding to `edge_index`
    weights: Optional[torch.Tensor] = None


# This dataclass should not be frozen, as we are expected to delete partition outputs once they have been registered inside of GLT DistDataset
# in order to save memory.
@dataclass
class PartitionOutput:
    # Node partition book
    node_partition_book: Union[PartitionBook, dict[NodeType, PartitionBook]]

    # Edge partition book
    edge_partition_book: Optional[Union[PartitionBook, dict[EdgeType, PartitionBook]]]

    # Partitioned edge index on current rank. This field will always be populated after partitioning. However, we may set this
    # field to None during dataset.build() in order to minimize the peak memory usage, and as a result type this as Optional.
    partitioned_edge_index: Optional[
        Union[GraphPartitionData, dict[EdgeType, GraphPartitionData]]
    ]

    # Node features on current rank, May be None if node features are not partitioned
    partitioned_node_features: Optional[
        Union[FeaturePartitionData, dict[NodeType, FeaturePartitionData]]
    ]

    # Edge features on current rank, May be None if edge features are not partitioned
    partitioned_edge_features: Optional[
        Union[FeaturePartitionData, dict[EdgeType, FeaturePartitionData]]
    ]

    # Positive edge indices on current rank, May be None if positive edge labels are not partitioned
    partitioned_positive_labels: Optional[
        Union[torch.Tensor, dict[EdgeType, torch.Tensor]]
    ]

    # Negative edge indices on current rank, May be None if negative edge labels are not partitioned
    partitioned_negative_labels: Optional[
        Union[torch.Tensor, dict[EdgeType, torch.Tensor]]
    ]

    # Partitioned node labels, May be None if node labels are not partitioned.
    # In practice, we require the IDS of the partitioned node labels field to be equal to the ids of the partitioned node features field, if it exists.
    # This is because the partitioned node labels should be partitioned along with the node features so that we don't need to track two separate node ID stores,
    # which saves a lot of memory.
    partitioned_node_labels: Optional[
        Union[FeaturePartitionData, dict[NodeType, FeaturePartitionData]]
    ]

    # Quantized node features on current rank. These are packed uint8 features
    # aligned by node id and dequantized/scattered in the sampler collate path.
    partitioned_node_packed_features: Optional[
        Union[FeaturePartitionData, dict[NodeType, FeaturePartitionData]]
    ] = None
    partitioned_edge_packed_features: Optional[
        Union[FeaturePartitionData, dict[EdgeType, FeaturePartitionData]]
    ] = None


@dataclass(frozen=True)
class FeatureInfo:
    """Data class containing information about the feature dimension and feature data type for a particular feature"""

    dim: int
    dtype: torch.dtype


@dataclass(frozen=True)
class FeatureQuantizationIndexTensors:
    """Device-local indices used to scatter decoded packed and raw features."""

    quantized: torch.Tensor
    raw: torch.Tensor


@dataclass(frozen=True)
class FeatureQuantizationMetadata:
    """Metadata needed to unpack/decode/scatter packed features.

    The packed ``uint8`` row of an entity holds up to two regions, in this order:

    1. ``quantized_feature_indices`` columns, n-bit quantized and packed ``8 // bits`` per byte (lossy). Padded to a
       multiple of four bytes when a lossless region follows.
    2. ``lossless_feature_indices`` columns, stored as the narrow types in ``lossless_column_encodings`` (see
       ``gigl.common.utils.feature_quantization.lossless.FeatureCodec``; lossless except for ``bfloat16``).

    Every other logical column stays in the raw float matrix.

    Attributes:
        bits: Bit width of the quantized region; ``None`` when there are no quantized columns.
        feature_dim: Number of logical feature columns.
        quantized_feature_indices: Logical columns of the quantized region, in storage order.
        clip_min: Clipping range of multi-bit quantization.
        clip_max: Clipping range of multi-bit quantization.
        neg_mean: Reconstruction value of 1-bit quantization.
        pos_mean: Reconstruction value of 1-bit quantization.
        lossless_feature_indices: Logical columns of the lossless region, in storage order.
        lossless_column_encodings: Encoding of each lossless column, aligned with ``lossless_feature_indices``.
    """

    bits: Optional[int]
    feature_dim: int
    quantized_feature_indices: tuple[int, ...] = ()
    clip_min: Optional[float] = None
    clip_max: Optional[float] = None
    neg_mean: Optional[float] = None
    pos_mean: Optional[float] = None
    lossless_feature_indices: tuple[int, ...] = ()
    lossless_column_encodings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.bits is None:
            if self.quantized_feature_indices:
                raise ValueError("Quantized feature indices require a bit width")
        elif self.bits not in SUPPORTED_QUANTIZATION_BITS:
            raise ValueError(
                f"bits must be one of {SUPPORTED_QUANTIZATION_BITS}, got {self.bits}"
            )
        if self.lossless_column_encodings:
            # Fails on an unknown encoding now instead of when a batch is first decoded.
            FeatureCodec(self.lossless_column_encodings)
        if len(self.lossless_feature_indices) != len(self.lossless_column_encodings):
            raise ValueError(
                "lossless_feature_indices and lossless_column_encodings must have the same length"
            )
        packed_indices = self.packed_feature_indices
        if any(i < 0 or i >= self.feature_dim for i in packed_indices):
            raise ValueError(
                f"packed feature indices must be in [0, {self.feature_dim}), got {packed_indices}"
            )
        if len(set(packed_indices)) != len(packed_indices):
            raise ValueError(
                f"packed feature indices contain duplicates: {packed_indices}"
            )

    @property
    def quantized_feature_dim(self) -> int:
        """Number of logical features stored in n-bit quantized form."""
        return len(self.quantized_feature_indices)

    @property
    def lossless_feature_dim(self) -> int:
        """Number of logical features stored in the lossless region."""
        return len(self.lossless_feature_indices)

    @cached_property
    def lossless_codec(self) -> Optional[FeatureCodec]:
        """Codec of the lossless region, or ``None`` if there is none."""
        if not self.lossless_feature_indices:
            return None
        return FeatureCodec(self.lossless_column_encodings)

    @property
    def quantized_packed_dim(self) -> int:
        """Number of uint8 columns taken by the quantized region (before alignment padding)."""
        if self.bits is None:
            return 0
        per_byte = 8 // self.bits
        return (self.quantized_feature_dim + per_byte - 1) // per_byte

    @property
    def lossless_byte_offset(self) -> int:
        """Byte offset of the lossless region; the quantized region is padded to a multiple of four."""
        return (self.quantized_packed_dim + 3) // 4 * 4

    @property
    def packed_feature_dim(self) -> int:
        """Number of uint8 columns of a packed row."""
        codec = self.lossless_codec
        if codec is None:
            return self.quantized_packed_dim
        return self.lossless_byte_offset + codec.row_bytes

    @property
    def packed_feature_indices(self) -> tuple[int, ...]:
        """Logical positions of every packed column, in decode order (quantized, then lossless)."""
        return self.quantized_feature_indices + self.lossless_feature_indices

    @cached_property
    def raw_feature_indices(self) -> tuple[int, ...]:
        """Logical feature positions that remain in raw form."""
        packed_indices = set(self.packed_feature_indices)
        return tuple(i for i in range(self.feature_dim) if i not in packed_indices)

    @property
    def raw_feature_dim(self) -> int:
        """Number of logical features that remain in raw form."""
        return len(self.raw_feature_indices)

    # One cache entry matches the expected single-device dataloader call path.
    @lru_cache(maxsize=1)
    def scatter_index_tensors(
        self, device: torch.device
    ) -> FeatureQuantizationIndexTensors:
        """Device-local scatter indices for the single-device hot path."""
        # The logical indices never change across batches, so cache their
        # device-local tensors for repeated packed/raw feature scatter writes.
        quantized = torch.tensor(
            self.packed_feature_indices, dtype=torch.long, device=device
        )
        raw = torch.tensor(self.raw_feature_indices, dtype=torch.long, device=device)
        return FeatureQuantizationIndexTensors(quantized=quantized, raw=raw)


def _get_label_edges(
    labeled_edge_index: torch.Tensor,
    edge_dir: Literal["in", "out"],
    labeled_edge_type: EdgeType,
) -> tuple[EdgeType, torch.Tensor]:
    """
    If edge direction is `out`, return the provided edge type and edge index. Otherwise, reverse the edge type and flip the edge index rows
    so that the labeled edge index may be the same direction as the rest of the edges.
    Args:
        labeled_edge_index (torch.Tensor): Edge index containing positive or negative labels for supervision
        edge_dir (Literal["in", "out"]): Direction of edges in the graph
        labeled_edge_type (EdgeType): Edge type used for the positive or negative labeled edges
    Returns:
        EdgeType: Labeled edge type, which has been reversed if edge_dir = "in"
        torch.Tensor: Labeled edge index, which has its rows flipped if edge_dir = "in"
    """
    if edge_dir == "in":
        rev_edge_type = reverse_edge_type(labeled_edge_type)
        rev_labeled_edge_index = labeled_edge_index.flip(0)
        return rev_edge_type, rev_labeled_edge_index
    else:
        return labeled_edge_type, labeled_edge_index


# This dataclass should not be frozen, as we are expected to delete its members once they have been registered inside of the partitioner
# in order to save memory.
@dataclass
class LoadedGraphTensors:
    # Unpartitioned Node Ids
    node_ids: Union[torch.Tensor, dict[NodeType, torch.Tensor]]
    # Unpartitioned Node Features
    node_features: Optional[Union[torch.Tensor, dict[NodeType, torch.Tensor]]]
    # Unpartitioned Node Labels
    node_labels: Optional[Union[torch.Tensor, dict[NodeType, torch.Tensor]]]
    # Unpartitioned Edge Index
    edge_index: Union[torch.Tensor, dict[EdgeType, torch.Tensor]]
    # Unpartitioned Edge Features
    edge_features: Optional[Union[torch.Tensor, dict[EdgeType, torch.Tensor]]]
    # Unpartitioned Positive Edge Label
    positive_label: Optional[Union[torch.Tensor, dict[EdgeType, torch.Tensor]]]
    # Unpartitioned Negative Edge Label
    negative_label: Optional[Union[torch.Tensor, dict[EdgeType, torch.Tensor]]]
    # Unpartitioned Edge Weights (per-edge sampling weights, one scalar per edge)
    edge_weights: Optional[Union[torch.Tensor, dict[EdgeType, torch.Tensor]]] = None
    # Unpartitioned packed uint8 node features.
    node_packed_features: Optional[
        Union[torch.Tensor, dict[NodeType, torch.Tensor]]
    ] = None
    edge_packed_features: Optional[
        Union[torch.Tensor, dict[EdgeType, torch.Tensor]]
    ] = None
    # Describes the packed node features, after any build-time compression.
    node_quantization_metadata: Optional[
        Union[FeatureQuantizationMetadata, dict[NodeType, FeatureQuantizationMetadata]]
    ] = None
    # Describes the packed edge features, after any build-time compression.
    # Excludes the sampling-weight column, which is returned in ``edge_weights``.
    edge_quantization_metadata: Optional[
        Union[FeatureQuantizationMetadata, dict[EdgeType, FeatureQuantizationMetadata]]
    ] = None

    def treat_labels_as_edges(self, edge_dir: Literal["in", "out"]) -> None:
        """
        Convert positive and negative labels to edges. Converts this object in-place to a "heterogeneous" representation.
        If the edge direction is "in", we must reverse the supervision edge type. This is because we assume that provided labels are directed
        outwards in form (`anchor_node_type`, `relation`, `supervision_node_type`), and all edges in the edge index must be in the same direction.

        This function requires the following conditions and will throw if they are not met:
            1. The positive_label is not None

        Args:
            edge_dir: The edge direction of the graph.

        """
        if self.positive_label is None:
            raise ValueError(
                "Cannot treat labels as edges when positive label is None."
            )

        edge_index_with_labels = to_heterogeneous_edge(self.edge_index)

        if len(edge_index_with_labels) == 1:
            main_edge_type = next(iter(edge_index_with_labels.keys()))
            logger.info(
                f"Basing positive and negative labels on edge types on edge type: {main_edge_type}."
            )
        else:
            main_edge_type = None

        if isinstance(self.positive_label, torch.Tensor):
            if main_edge_type is None:
                raise ValueError(
                    "Detected multiple edge types in provided edge_index, but no edge types specified for provided positive label."
                )
            positive_label_edge_type = message_passing_to_positive_label(main_edge_type)
            labeled_edge_type, edge_index = _get_label_edges(
                labeled_edge_index=self.positive_label,
                edge_dir=edge_dir,
                labeled_edge_type=positive_label_edge_type,
            )
            edge_index_with_labels[labeled_edge_type] = edge_index
            logger.info(
                f"Treating homogeneous positive labels as edge type {positive_label_edge_type}."
            )

        elif isinstance(self.positive_label, dict):
            for (
                positive_label_type,
                positive_label_tensor,
            ) in self.positive_label.items():
                positive_label_edge_type = message_passing_to_positive_label(
                    positive_label_type
                )
                labeled_edge_type, edge_index = _get_label_edges(
                    labeled_edge_index=positive_label_tensor,
                    edge_dir=edge_dir,
                    labeled_edge_type=positive_label_edge_type,
                )
                edge_index_with_labels[labeled_edge_type] = edge_index
                logger.info(
                    f"Treating heterogeneous positive labels {positive_label_type} as edge type {positive_label_edge_type}."
                )

        if isinstance(self.negative_label, torch.Tensor):
            if main_edge_type is None:
                raise ValueError(
                    "Detected multiple edge types in provided edge_index, but no edge types specified for provided negative label."
                )
            negative_label_edge_type = message_passing_to_negative_label(main_edge_type)
            labeled_edge_type, edge_index = _get_label_edges(
                labeled_edge_index=self.negative_label,
                edge_dir=edge_dir,
                labeled_edge_type=negative_label_edge_type,
            )
            edge_index_with_labels[labeled_edge_type] = edge_index
            logger.info(
                f"Treating homogeneous negative labels as edge type {negative_label_edge_type}."
            )
        elif isinstance(self.negative_label, dict):
            for (
                negative_label_type,
                negative_label_tensor,
            ) in self.negative_label.items():
                negative_label_edge_type = message_passing_to_negative_label(
                    negative_label_type
                )
                labeled_edge_type, edge_index = _get_label_edges(
                    labeled_edge_index=negative_label_tensor,
                    edge_dir=edge_dir,
                    labeled_edge_type=negative_label_edge_type,
                )
                edge_index_with_labels[labeled_edge_type] = edge_index
                logger.info(
                    f"Treating heterogeneous negative labels {negative_label_type} as edge type {negative_label_edge_type}."
                )

        self.node_ids = to_heterogeneous_node(self.node_ids)
        self.node_features = to_heterogeneous_node(self.node_features)
        self.node_packed_features = to_heterogeneous_node(self.node_packed_features)
        self.edge_packed_features = to_heterogeneous_edge(self.edge_packed_features)
        self.edge_index = edge_index_with_labels
        self.edge_features = to_heterogeneous_edge(self.edge_features)
        self.edge_weights = to_heterogeneous_edge(self.edge_weights)
        self.positive_label = None
        self.negative_label = None
        gc.collect()


def message_passing_to_positive_label(
    message_passing_edge_type: _EdgeType,
) -> _EdgeType:
    """Convert a message passing edge type to a positive label edge type.

    Args:
        message_passing_edge_type (EdgeType): The message passing edge type.

    Returns:
        EdgeType: The positive label edge type.
    """
    edge_type = (
        str(message_passing_edge_type[0]),
        f"{message_passing_edge_type[1]}{_POSITIVE_LABEL_TAG}",
        str(message_passing_edge_type[2]),
    )
    if isinstance(message_passing_edge_type, EdgeType):
        return EdgeType(
            NodeType(edge_type[0]), Relation(edge_type[1]), NodeType(edge_type[2])
        )
    else:
        return edge_type  # ty: ignore[invalid-return-type]


def message_passing_to_negative_label(
    message_passing_edge_type: _EdgeType,
) -> _EdgeType:
    """Convert a message passing edge type to a negative label edge type.

    Args:
        message_passing_edge_type (EdgeType): The message passing edge type.

    Returns:
        EdgeType: The negative label edge type.
    """
    edge_type = (
        str(message_passing_edge_type[0]),
        f"{message_passing_edge_type[1]}{_NEGATIVE_LABEL_TAG}",
        str(message_passing_edge_type[2]),
    )
    if isinstance(message_passing_edge_type, EdgeType):
        return EdgeType(
            NodeType(edge_type[0]), Relation(edge_type[1]), NodeType(edge_type[2])
        )
    else:
        return edge_type  # ty: ignore[invalid-return-type]


def is_label_edge_type(
    edge_type: _EdgeType,
) -> bool:
    """Check if an edge type is a label edge type.

    Args:
        edge_type (EdgeType): The edge type to check.

    Returns:
        bool: True if the edge type is a label edge type, False otherwise.
    """
    relation = str(edge_type[1])
    return relation.endswith(_POSITIVE_LABEL_TAG) or relation.endswith(
        _NEGATIVE_LABEL_TAG
    )


def label_edge_type_to_message_passing_edge_type(
    label_edge_type: _EdgeType,
) -> _EdgeType:
    """Convert a label edge type to a message passing edge type."""
    if not is_label_edge_type(label_edge_type):
        raise ValueError(f"Edge type {label_edge_type} is not a label edge type.")
    relation = str(label_edge_type[1])
    if relation.endswith(_POSITIVE_LABEL_TAG):
        relation = relation.removesuffix(_POSITIVE_LABEL_TAG)
    elif relation.endswith(_NEGATIVE_LABEL_TAG):
        relation = relation.removesuffix(_NEGATIVE_LABEL_TAG)
    else:
        raise ValueError(f"Edge type {label_edge_type} is not a label edge type.")

    if isinstance(label_edge_type, EdgeType):
        return EdgeType(label_edge_type[0], Relation(relation), label_edge_type[2])
    else:
        return (
            label_edge_type[0],
            relation,
            label_edge_type[2],
        )  # ty: ignore[invalid-return-type]


def select_label_edge_types(
    message_passing_edge_type: _EdgeType, edge_entities: abc.Iterable[_EdgeType]
) -> tuple[_EdgeType, Optional[_EdgeType]]:
    """Select label edge types for a given message passing edge type.

    Args:
        message_passing_edge_type (EdgeType): The message passing edge type.
        edge_entities (abc.Iterable[EdgeType]): The edge entities to select from.

    Returns:
        tuple[EdgeType, Optional[EdgeType]]: A tuple containing the positive label edge type and optionally the negative label edge type.
    """
    positive_label_type = None
    negative_label_type = None
    for edge_type in edge_entities:
        if message_passing_to_positive_label(message_passing_edge_type) == edge_type:
            positive_label_type = edge_type
        if message_passing_to_negative_label(message_passing_edge_type) == edge_type:
            negative_label_type = edge_type
    if positive_label_type is None:
        raise ValueError(
            f"Could not find positive label edge type for message passing edge type {message_passing_to_positive_label(message_passing_edge_type)} from edge entities {edge_entities}."
        )
    return positive_label_type, negative_label_type


# Entities that represent a graph, somehow.
# Ideally, this would be anything, e.g. `_T = TypeVar("_T")`, but we need to be more specific.
# As if we type `to_homogeneous(x: _T | dict[NodeType, _T] | dict[EdgeType, _T]) -> _T`,
# then `_T` captures the "dict" types, and the output type is not correctly narrowed.
# e.g. `reveal_type(to_homogeneous(d: Tensor | dict[..., Tensor] | None]))` is `object`
# Instead, we enumerate these types, as MyPy does not allow "not" in a TypeVar.
# We should extend this as necessary, just make sure *never* add any Mapping types.
# NOTE: We have `Optional[SerializedTFRecordInfo]` in the type,
# As adding `None` and `SerializedTFRecordInfo` separately do not accomplish the equivalent thing.
# I believe this is due to the fact that the contraints on a `TypeVar` are not
# are not treated as a union of the types, but rather each as their own case.
_GraphEntity = TypeVar(
    "_GraphEntity",
    torch.Tensor,
    GraphPartitionData,
    FeaturePartitionData,
    SerializedTFRecordInfo,
    Optional[SerializedTFRecordInfo],
    list,
    str,
    int,
    PartitionBook,
)


@overload
def to_heterogeneous_node(x: None) -> None: ...


@overload
def to_heterogeneous_node(
    x: Union[_GraphEntity, dict[NodeType, _GraphEntity]],
) -> dict[NodeType, _GraphEntity]: ...


def to_heterogeneous_node(
    x: Optional[Union[_GraphEntity, dict[NodeType, _GraphEntity]]],
) -> Optional[dict[NodeType, _GraphEntity]]:
    """Convert a value to a heterogeneous node representation.

    If the input is None, return None.
    If the input is a dictionary, return it as is.
    If the input is a single value, return it as a dictionary with the default homogeneous node type as the key.

    Args:
        x (Optional[Union[_GraphEntity, dict[NodeType, _GraphEntity]]]): The input value to convert.

    Returns:
        Optional[dict[NodeType, _GraphEntity]]: The converted heterogeneous node representation.
    """
    if x is None:
        return None
    if isinstance(x, dict):
        return x  # ty: ignore[invalid-return-type]
    return {DEFAULT_HOMOGENEOUS_NODE_TYPE: x}


@overload
def to_heterogeneous_edge(x: None) -> None: ...


@overload
def to_heterogeneous_edge(
    x: Union[_GraphEntity, dict[EdgeType, _GraphEntity]],
) -> dict[EdgeType, _GraphEntity]: ...


def to_heterogeneous_edge(
    x: Optional[Union[_GraphEntity, dict[EdgeType, _GraphEntity]]],
) -> Optional[dict[EdgeType, _GraphEntity]]:
    """Convert a value to a heterogeneous edge representation.

    If the input is None, return None.
    If the input is a dictionary, return it as is.
    If the input is a single value, return it as a dictionary with the default homogeneous edge type as the key.

    Args:
        x (Optional[Union[_GraphEntity, dict[EdgeType, _GraphEntity]]]): The input value to convert.

    Returns:
        Optional[dict[EdgeType, _GraphEntity]]: The converted heterogeneous edge representation.
    """
    if x is None:
        return None
    if isinstance(x, dict):
        return x  # ty: ignore[invalid-return-type]
    return {DEFAULT_HOMOGENEOUS_EDGE_TYPE: x}


@overload
def to_homogeneous(x: None) -> None: ...


@overload
def to_homogeneous(x: abc.Mapping[NodeType, _GraphEntity]) -> _GraphEntity: ...


@overload
def to_homogeneous(x: abc.Mapping[EdgeType, _GraphEntity]) -> _GraphEntity: ...


@overload
def to_homogeneous(x: _GraphEntity) -> _GraphEntity: ...


def to_homogeneous(
    x: Optional[
        Union[
            _GraphEntity,
            abc.Mapping[NodeType, _GraphEntity],
            abc.Mapping[EdgeType, _GraphEntity],
        ]
    ],
) -> Optional[_GraphEntity]:
    """Convert a value to a homogeneous representation.

    If the input is None, return None.
    If the input is a dictionary, return the single value in the dictionary.
    If the input is a single value, return it as is.

    Args:
        x (Optional[Union[_T, dict[Union[NodeType, EdgeType], _T]]]): The input value to convert.

    Returns:
        Optional[_T]: The converted homogeneous representation.
    """
    if x is None:
        return None
    if isinstance(x, abc.Mapping):
        if len(x) != 1:
            raise ValueError(
                f"Expected a single value in the dictionary, but got multiple keys: {x.keys()}"
            )
        n = next(iter(x.values()))
        return n  # ty: ignore[invalid-return-type] TODO(ty-torch-container-shapes): fix ty false positives for torch container and return shapes.
    return x


def reverse_edge_type(edge_type: _EdgeType) -> _EdgeType:
    """
    Reverses the source and destination node types of the provided edge type
    Args:
        edge_type (EdgeType): The target edge to have its source and destinated node types reversed
    Returns:
        EdgeType: The reversed edge type
    """
    if isinstance(edge_type, EdgeType):
        return EdgeType(edge_type[2], edge_type[1], edge_type[0])
    else:
        return (
            edge_type[2],
            edge_type[1],
            edge_type[0],
        )  # ty: ignore[invalid-return-type]


def entity_type_key(entity_type: Union[str, tuple[str, str, str]]) -> str:
    """An unambiguous string key of a node or edge type: each name prefixed by its length.

    A length prefix keeps two different types from sharing a key, whatever characters their names contain.

    Every key contains ``:``, so a key without one cannot equal any type's key.

    Example:
        >>> entity_type_key("user")
        '4:user'
        >>> entity_type_key(("user", "to", "story"))
        '4:user2:to5:story'
        >>> entity_type_key(("a-b", "c", "d")) == entity_type_key(("a", "b-c", "d"))
        False

    Args:
        entity_type (Union[str, tuple[str, str, str]]): A node type, or an edge type as a GiGL ``EdgeType`` or a
            plain tuple.

    Returns:
        str: The key.
    """
    names: list[str] = []
    if isinstance(entity_type, str):
        names.append(entity_type)
    else:
        names.extend(entity_type)
    return "".join(f"{len(name)}:{name}" for name in names)
