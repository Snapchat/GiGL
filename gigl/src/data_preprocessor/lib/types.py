from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Final, Mapping, NamedTuple, Optional

import apache_beam as beam
import tensorflow as tf
from apache_beam import PCollection
from tensorflow_metadata.proto.v0.schema_pb2 import Feature
from tensorflow_transform import common_types

from gigl.common import Uri
from gigl.common.utils.feature_quantization import SUPPORTED_QUANTIZATION_BITS

# TODO (mkolodner-sc): Move these variables to a more general location, as they are used even outside of context of data preprocessor

InstanceDict = dict[str, Any]
TFTensorDict = dict[str, common_types.TensorType]
FeatureSpecDict = dict[str, common_types.FeatureSpecType]
FeatureIndexDict = dict[str, tuple[int, int]]  # feature_name -> (start, end) index
FeatureSchemaDict = dict[str, Feature]
FeatureVocabDict = dict[str, list[str]]


# Only these 3 dtypes are supported in TFTransform
# See https://www.tensorflow.org/tfx/guide/transform#understanding_the_inputs_to_the_preprocessing_fn
DEFAULT_TF_INT_DTYPE = tf.int64
DEFAULT_TF_FLOAT_DTYPE = tf.float32
DEFAULT_TF_STRING_DTYPE = tf.string


# Task config feature flag that selects the data preprocessor output format.
DATA_PREPROCESSOR_OUTPUT_FORMAT_FLAG: Final[str] = "data_preprocessor_output_format"

# Task config feature flag that selects the order in which the data preprocessor enumerates node ids.
# "true" (the default) orders nodes by a hash of the original id; "false" orders them by the original id.
DATA_PREPROCESSOR_HASHED_NODE_ENUMERATION_FLAG: Final[str] = (
    "data_preprocessor_hashed_node_enumeration"
)


def parse_hashed_node_enumeration_flag(feature_flags: Mapping[str, str]) -> bool:
    """Reads the ``data_preprocessor_hashed_node_enumeration`` feature flag.

    Args:
        feature_flags: The ``feature_flags`` of the task config.

    Returns:
        True if the flag is absent or ``true``; False if it is ``false``. Case is ignored.

    Raises:
        ValueError: If the flag has any other value.
    """
    value = feature_flags.get(DATA_PREPROCESSOR_HASHED_NODE_ENUMERATION_FLAG, "true")
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    raise ValueError(
        f"Feature flag {DATA_PREPROCESSOR_HASHED_NODE_ENUMERATION_FLAG} must be 'true' or 'false', got '{value}'."
    )


class DataPreprocessorOutputFormat(str, Enum):
    """Storage format of the transformed features written by the data preprocessor.

    Selected with the ``data_preprocessor_output_format`` feature flag, which defaults to ``parquet``.

    Configs that do not use the GLT backend must set it to ``tfrecord``, because the subgraph sampler reads only TFRecords.
    """

    TFRECORD = "tfrecord"
    PARQUET = "parquet"


class FeatureSchema(NamedTuple):
    """
    FeatureSchema stores the following
    1. tf schema: a dict of feature name -> Feature (tensorflow_metadata.proto.v0.schema_pb2.Feature)
    2. feature_spec: a dict of feature name -> FeatureSpec (eg. FixedLenFeature, VarlenFeature, SparseFeature, RaggedFeature)
    3. feature_index: a dict of feature name -> (start, end) index
    4. feature_vocab: a dict of feature name -> list of vocab values
    """

    schema: FeatureSchemaDict
    feature_spec: FeatureSpecDict
    feature_index: FeatureIndexDict
    feature_vocab: FeatureVocabDict


class NodeOutputIdentifier(str):
    """
    References the TFTransform output field / column name for a node identifier.
    e.g. for Cora, this would be "paper_id".
    """


@dataclass(frozen=True)
class FeatureQuantizationSpec:
    """Selects logical feature fields to pack at a fixed bit width."""

    feature_keys: list[str]
    bits: int

    def __post_init__(self) -> None:
        if not self.feature_keys:
            raise ValueError("Feature quantization expects at least one feature key.")
        if len(set(self.feature_keys)) != len(self.feature_keys):
            raise ValueError(
                f"Feature quantization feature_keys contains duplicates: {self.feature_keys}"
            )
        if self.bits not in SUPPORTED_QUANTIZATION_BITS:
            raise ValueError(
                f"bits must be one of {SUPPORTED_QUANTIZATION_BITS}, got {self.bits}."
            )


class EdgeOutputIdentifier(NamedTuple):
    """
    References the TFTransform output fields / column names for src and dst node ids of an edge.
    e.g. for Cora, this would be "from_paper_id" and "to_paper_id".
    """

    src_node: NodeOutputIdentifier
    dst_node: NodeOutputIdentifier


class NodeDataPreprocessingSpec(NamedTuple):
    """
    `feature_spec_fn` should reflect that the `identifier_output` field is designated as tf.int64.
    `preprocessing_fn` should not manipulate the type of `identifier_output`.

    These caveats are to support enumeration of node / edge data.
    """

    feature_spec_fn: Callable[[], FeatureSpecDict]
    preprocessing_fn: Callable[[TFTensorDict], TFTensorDict]
    identifier_output: NodeOutputIdentifier
    pretrained_tft_model_uri: Optional[Uri] = None
    features_outputs: Optional[list[str]] = None
    labels_outputs: Optional[list[str]] = None
    feature_quantization_spec: Optional[FeatureQuantizationSpec] = None

    def __repr__(self) -> str:
        return f"""NodeDataPreprocessingSpec(
            identifier_output={self.identifier_output},
            feature_spec={self.feature_spec_fn()},
            preprocessing_fn={self.preprocessing_fn},
            pretrained_tft_model_uri={self.pretrained_tft_model_uri},
            features_outputs={self.features_outputs},
            labels_outputs={self.labels_outputs},
            feature_quantization_spec={self.feature_quantization_spec})
        """


class EdgeDataPreprocessingSpec(NamedTuple):
    """
    `feature_spec_fn` should reflect that the `identifier_output` fields are designated as tf.int64.
    `preprocessing_fn` should not manipulate the types of fields in `identifier_output`.
    """

    feature_spec_fn: Callable[[], FeatureSpecDict]
    preprocessing_fn: Callable[[TFTensorDict], TFTensorDict]
    identifier_output: EdgeOutputIdentifier
    pretrained_tft_model_uri: Optional[Uri] = None
    features_outputs: Optional[list[str]] = None
    labels_outputs: Optional[list[str]] = None
    feature_quantization_spec: Optional[FeatureQuantizationSpec] = None

    def __repr__(self) -> str:
        return f"""EdgeDataPreprocessingSpec(
            identifier_output={self.identifier_output},
            feature_spec={self.feature_spec_fn()},
            preprocessing_fn={self.preprocessing_fn},
            pretrained_tft_model_uri={self.pretrained_tft_model_uri},
            features_outputs={self.features_outputs},
            labels_outputs={self.labels_outputs})
        """


class InstanceDictPTransform(beam.PTransform, ABC):
    @abstractmethod
    def expand(self, input_or_inputs: PCollection[Any]) -> PCollection[InstanceDict]:
        raise NotImplementedError
