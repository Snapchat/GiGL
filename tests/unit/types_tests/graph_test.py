from typing import Literal, Union, cast

import torch
from absl.testing import absltest
from parameterized import param, parameterized

from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.types.graph import (
    DEFAULT_HOMOGENEOUS_EDGE_TYPE,
    DEFAULT_HOMOGENEOUS_NODE_TYPE,
    FeatureQuantizationIndexTensors,
    FeatureQuantizationMetadata,
    LoadedGraphTensors,
    entity_type_key,
    is_label_edge_type,
    label_edge_type_to_message_passing_edge_type,
    message_passing_to_negative_label,
    message_passing_to_positive_label,
    select_label_edge_types,
    to_heterogeneous_edge,
    to_heterogeneous_node,
    to_homogeneous,
)
from tests.test_assets.test_case import TestCase


class GraphTypesTyest(TestCase):
    @parameterized.expand(
        [
            param("none_input", None, None),
            param(
                "custom_node_type",
                {"custom_node_type": "value"},
                {"custom_node_type": "value"},
            ),
            param(
                "default_node_type", "value", {DEFAULT_HOMOGENEOUS_NODE_TYPE: "value"}
            ),
        ]
    )
    def test_to_hetergeneous_node(self, _, input_value, expected_output):
        self.assertEqual(to_heterogeneous_node(input_value), expected_output)

    @parameterized.expand(
        [
            param("none_input", None, None),
            param(
                "custom_edge_type",
                {EdgeType(NodeType("src"), Relation("rel"), NodeType("dst")): "value"},
                {EdgeType(NodeType("src"), Relation("rel"), NodeType("dst")): "value"},
            ),
            param(
                "default_edge_type", "value", {DEFAULT_HOMOGENEOUS_EDGE_TYPE: "value"}
            ),
        ]
    )
    def test_to_hetergeneous_edge(self, _, input_value, expected_output):
        self.assertEqual(to_heterogeneous_edge(input_value), expected_output)

    @parameterized.expand(
        [
            param("none_input", None, None),
            param(
                "single_value_input",
                {EdgeType(NodeType("src"), Relation("rel"), NodeType("dst")): "value"},
                "value",
            ),
            param("direct_value_input", "value", "value"),
        ]
    )
    def test_from_heterogeneous(self, _, input_value, expected_output):
        self.assertEqual(to_homogeneous(input_value), expected_output)

    @parameterized.expand(
        [
            param(
                "multiple_keys_input",
                {NodeType("src"): "src_value", NodeType("dst"): "dst_value"},
            ),
            param(
                "empty_dict_input",
                {},
            ),
        ]
    )
    def test_from_heterogeneous_invalid(self, _, input_value):
        with self.assertRaises(ValueError):
            to_homogeneous(input_value)

    def test_feature_quantization_metadata_counts_packed_features(self) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=2, feature_dim=6, quantized_feature_indices=(1, 3, 4)
        )
        self.assertEqual(metadata.quantized_feature_dim, 3)

    def test_feature_quantization_metadata_defaults_to_no_packed_features(
        self,
    ) -> None:
        metadata = FeatureQuantizationMetadata(bits=8, feature_dim=3)

        self.assertEqual(metadata.quantized_feature_indices, ())
        self.assertEqual(metadata.quantized_feature_dim, 0)
        self.assertEqual(metadata.packed_feature_dim, 0)
        self.assertEqual(metadata.raw_feature_indices, (0, 1, 2))
        self.assertEqual(metadata.raw_feature_dim, 3)

    def test_feature_quantization_metadata_packed_dim_without_padding(self) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=2, feature_dim=4, quantized_feature_indices=(0, 1, 2, 3)
        )
        self.assertEqual(metadata.packed_feature_dim, 1)

    def test_feature_quantization_metadata_packed_dim_with_padding(self) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=2, feature_dim=5, quantized_feature_indices=(0, 1, 2, 3, 4)
        )
        self.assertEqual(metadata.packed_feature_dim, 2)

    def test_feature_quantization_metadata_raw_feature_indices(self) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=4, feature_dim=6, quantized_feature_indices=(0, 2, 5)
        )
        self.assertEqual(metadata.raw_feature_indices, (1, 3, 4))

    def test_feature_quantization_metadata_raw_feature_dim(self) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=4, feature_dim=6, quantized_feature_indices=(0, 2, 5)
        )
        self.assertEqual(metadata.raw_feature_dim, 3)

    def test_feature_quantization_metadata_scatter_index_tensors(self) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=4, feature_dim=6, quantized_feature_indices=(0, 2, 5)
        )
        index_tensors = metadata.scatter_index_tensors(torch.device("cpu"))

        self.assertIsInstance(index_tensors, FeatureQuantizationIndexTensors)
        self.assertEqual(index_tensors.quantized.device, torch.device("cpu"))
        self.assertEqual(index_tensors.raw.device, torch.device("cpu"))
        self.assertEqual(index_tensors.quantized.dtype, torch.long)
        self.assertEqual(index_tensors.raw.dtype, torch.long)
        torch.testing.assert_close(
            index_tensors.quantized, torch.tensor([0, 2, 5], dtype=torch.long)
        )
        torch.testing.assert_close(
            index_tensors.raw, torch.tensor([1, 3, 4], dtype=torch.long)
        )

    def test_feature_quantization_metadata_rejects_invalid_bit_width(self) -> None:
        with self.assertRaises(ValueError):
            FeatureQuantizationMetadata(
                bits=3, feature_dim=2, quantized_feature_indices=(0, 1)
            )

    def test_feature_quantization_metadata_rejects_negative_index(self) -> None:
        with self.assertRaises(ValueError):
            FeatureQuantizationMetadata(
                bits=2, feature_dim=2, quantized_feature_indices=(-1, 1)
            )

    def test_feature_quantization_metadata_rejects_index_at_feature_dim(self) -> None:
        with self.assertRaises(ValueError):
            FeatureQuantizationMetadata(
                bits=2, feature_dim=2, quantized_feature_indices=(0, 2)
            )

    def test_feature_quantization_metadata_rejects_duplicate_indices(self) -> None:
        with self.assertRaises(ValueError):
            FeatureQuantizationMetadata(
                bits=2, feature_dim=3, quantized_feature_indices=(0, 1, 1)
            )

    def test_feature_quantization_metadata_lossless_region_layout(self) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=4,
            feature_dim=8,
            quantized_feature_indices=(0, 1, 2),
            lossless_feature_indices=(4, 6, 7),
            lossless_column_encodings=("int16", "int8", "bit"),
        )
        # 3 four-bit columns take 2 bytes, padded to 4; the lossless region is 2 + 1 + 1 bytes (the
        # bit column takes one byte).
        self.assertEqual(metadata.quantized_packed_dim, 2)
        self.assertEqual(metadata.lossless_byte_offset, 4)
        self.assertEqual(metadata.packed_feature_dim, 8)
        self.assertEqual(metadata.packed_feature_indices, (0, 1, 2, 4, 6, 7))
        self.assertEqual(metadata.raw_feature_indices, (3, 5))
        index_tensors = metadata.scatter_index_tensors(torch.device("cpu"))
        torch.testing.assert_close(
            index_tensors.quantized, torch.tensor([0, 1, 2, 4, 6, 7], dtype=torch.long)
        )

    def test_feature_quantization_metadata_lossless_only_has_no_quantized_region(
        self,
    ) -> None:
        metadata = FeatureQuantizationMetadata(
            bits=None,
            feature_dim=3,
            lossless_feature_indices=(1,),
            lossless_column_encodings=("int8",),
        )
        self.assertEqual(metadata.quantized_packed_dim, 0)
        self.assertEqual(metadata.lossless_byte_offset, 0)
        self.assertEqual(metadata.packed_feature_dim, 4)

    def test_feature_quantization_metadata_rejects_inconsistent_fields(self) -> None:
        metadata = FeatureQuantizationMetadata(bits=None, feature_dim=3)
        self.assertEqual(metadata.packed_feature_dim, 0)
        with self.assertRaises(ValueError):  # quantized columns need bits
            FeatureQuantizationMetadata(
                bits=None, feature_dim=3, quantized_feature_indices=(0,)
            )
        with self.assertRaises(ValueError):  # unknown lossless encoding
            FeatureQuantizationMetadata(
                bits=None,
                feature_dim=3,
                lossless_feature_indices=(0,),
                lossless_column_encodings=("int12",),
            )
        with self.assertRaises(ValueError):  # column both quantized and lossless
            FeatureQuantizationMetadata(
                bits=4,
                feature_dim=7,
                quantized_feature_indices=(0,),
                lossless_feature_indices=(0,),
                lossless_column_encodings=("int8",),
            )
        with self.assertRaises(
            ValueError
        ):  # encodings do not match the lossless columns
            FeatureQuantizationMetadata(
                bits=4,
                feature_dim=7,
                lossless_feature_indices=(1, 2),
                lossless_column_encodings=("int8",),
            )

    @parameterized.expand(
        [
            param(
                "valid_inputs, edge_dir=in",
                node_ids=torch.tensor([0, 1, 2]),
                node_features=torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
                edge_index=torch.tensor([[0, 1], [1, 2]]),
                edge_features=torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
                positive_label=torch.tensor([[0], [2]]),
                negative_label=torch.tensor([[1], [0]]),
                expected_edge_index={
                    DEFAULT_HOMOGENEOUS_EDGE_TYPE: torch.tensor([[0, 1], [1, 2]]),
                    message_passing_to_positive_label(
                        DEFAULT_HOMOGENEOUS_EDGE_TYPE
                    ): torch.tensor([[2], [0]]),
                    message_passing_to_negative_label(
                        DEFAULT_HOMOGENEOUS_EDGE_TYPE
                    ): torch.tensor([[0], [1]]),
                },
                edge_dir="in",
            ),
            param(
                "valid_inputs, edge_dir=out",
                node_ids=torch.tensor([0, 1, 2]),
                node_features=torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
                edge_index=torch.tensor([[0, 1], [1, 2]]),
                edge_features=torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
                positive_label=torch.tensor([[0], [2]]),
                negative_label=torch.tensor([[1], [0]]),
                expected_edge_index={
                    DEFAULT_HOMOGENEOUS_EDGE_TYPE: torch.tensor([[0, 1], [1, 2]]),
                    message_passing_to_positive_label(
                        DEFAULT_HOMOGENEOUS_EDGE_TYPE
                    ): torch.tensor([[0], [2]]),
                    message_passing_to_negative_label(
                        DEFAULT_HOMOGENEOUS_EDGE_TYPE
                    ): torch.tensor([[1], [0]]),
                },
                edge_dir="out",
            ),
            param(
                "heterogeneous_inputs, positive and negative provided, edge_dir=out",
                node_ids={
                    NodeType("foo"): torch.tensor([0, 1]),
                    NodeType("bar"): torch.tensor([2, 3]),
                },
                node_features={
                    NodeType("foo"): torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                    NodeType("bar"): torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
                },
                edge_index={
                    EdgeType(
                        NodeType("foo"), Relation("to"), NodeType("bar")
                    ): torch.tensor([[0, 1], [2, 3]]),
                    EdgeType(
                        NodeType("bar"), Relation("to"), NodeType("foo")
                    ): torch.tensor([[2, 3], [0, 1]]),
                },
                edge_features={
                    EdgeType(
                        NodeType("foo"), Relation("to"), NodeType("bar")
                    ): torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
                    EdgeType(
                        NodeType("bar"), Relation("to"), NodeType("foo")
                    ): torch.tensor([[0.5, 0.6], [0.7, 0.8]]),
                },
                positive_label={
                    EdgeType(
                        NodeType("foo"), Relation("labels"), NodeType("bar")
                    ): torch.tensor([[0], [2]])
                },
                negative_label={
                    EdgeType(
                        NodeType("bar"), Relation("labels"), NodeType("foo")
                    ): torch.tensor([[1], [0]])
                },
                expected_edge_index={
                    EdgeType(
                        NodeType("foo"), Relation("to"), NodeType("bar")
                    ): torch.tensor([[0, 1], [2, 3]]),
                    EdgeType(
                        NodeType("bar"), Relation("to"), NodeType("foo")
                    ): torch.tensor([[2, 3], [0, 1]]),
                    message_passing_to_positive_label(
                        EdgeType(NodeType("foo"), Relation("labels"), NodeType("bar"))
                    ): torch.tensor([[0], [2]]),
                    message_passing_to_negative_label(
                        EdgeType(NodeType("bar"), Relation("labels"), NodeType("foo"))
                    ): torch.tensor([[1], [0]]),
                },
                edge_dir="out",
            ),
            param(
                "heterogeneous_inputs, positive and negative provided, edge_dir=in",
                node_ids={
                    NodeType("foo"): torch.tensor([0, 1]),
                    NodeType("bar"): torch.tensor([2, 3]),
                },
                node_features={
                    NodeType("foo"): torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                    NodeType("bar"): torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
                },
                edge_index={
                    EdgeType(
                        NodeType("foo"), Relation("to"), NodeType("bar")
                    ): torch.tensor([[0, 1], [2, 3]]),
                    EdgeType(
                        NodeType("bar"), Relation("to"), NodeType("foo")
                    ): torch.tensor([[2, 3], [0, 1]]),
                },
                edge_features={
                    EdgeType(
                        NodeType("foo"), Relation("to"), NodeType("bar")
                    ): torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
                    EdgeType(
                        NodeType("bar"), Relation("to"), NodeType("foo")
                    ): torch.tensor([[0.5, 0.6], [0.7, 0.8]]),
                },
                positive_label={
                    EdgeType(
                        NodeType("foo"), Relation("labels"), NodeType("bar")
                    ): torch.tensor([[0], [2]])
                },
                negative_label={
                    EdgeType(
                        NodeType("bar"), Relation("labels"), NodeType("foo")
                    ): torch.tensor([[1], [0]])
                },
                expected_edge_index={
                    EdgeType(
                        NodeType("foo"), Relation("to"), NodeType("bar")
                    ): torch.tensor([[0, 1], [2, 3]]),
                    EdgeType(
                        NodeType("bar"), Relation("to"), NodeType("foo")
                    ): torch.tensor([[2, 3], [0, 1]]),
                    message_passing_to_positive_label(
                        EdgeType(NodeType("bar"), Relation("labels"), NodeType("foo"))
                    ): torch.tensor([[2], [0]]),
                    message_passing_to_negative_label(
                        EdgeType(NodeType("foo"), Relation("labels"), NodeType("bar"))
                    ): torch.tensor([[0], [1]]),
                },
                edge_dir="in",
            ),
            param(
                "heterogeneous_inputs, only positive label provided, edge_dir=out",
                node_ids={
                    NodeType("foo"): torch.tensor([0, 1]),
                    NodeType("bar"): torch.tensor([2, 3]),
                },
                node_features={
                    NodeType("foo"): torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                    NodeType("bar"): torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
                },
                edge_index={
                    EdgeType(
                        NodeType("foo"), Relation("to"), NodeType("bar")
                    ): torch.tensor([[0, 1], [2, 3]]),
                    EdgeType(
                        NodeType("bar"), Relation("to"), NodeType("foo")
                    ): torch.tensor([[2, 3], [0, 1]]),
                },
                edge_features={
                    EdgeType(
                        NodeType("foo"), Relation("to"), NodeType("bar")
                    ): torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
                    EdgeType(
                        NodeType("bar"), Relation("to"), NodeType("foo")
                    ): torch.tensor([[0.5, 0.6], [0.7, 0.8]]),
                },
                positive_label={
                    EdgeType(
                        NodeType("foo"), Relation("labels"), NodeType("bar")
                    ): torch.tensor([[0], [2]])
                },
                negative_label=None,
                expected_edge_index={
                    EdgeType(
                        NodeType("foo"), Relation("to"), NodeType("bar")
                    ): torch.tensor([[0, 1], [2, 3]]),
                    EdgeType(
                        NodeType("bar"), Relation("to"), NodeType("foo")
                    ): torch.tensor([[2, 3], [0, 1]]),
                    message_passing_to_positive_label(
                        EdgeType(NodeType("foo"), Relation("labels"), NodeType("bar"))
                    ): torch.tensor([[0], [2]]),
                },
                edge_dir="out",
            ),
        ]
    )
    def test_treat_supervision_edges_as_graph_edges(
        self,
        _,
        node_ids: Union[torch.Tensor, dict[NodeType, torch.Tensor]],
        node_features: Union[torch.Tensor, dict[NodeType, torch.Tensor]],
        edge_index: Union[torch.Tensor, dict[EdgeType, torch.Tensor]],
        edge_features: Union[torch.Tensor, dict[EdgeType, torch.Tensor]],
        positive_label: Union[torch.Tensor, dict[EdgeType, torch.Tensor]],
        negative_label: Union[torch.Tensor, dict[EdgeType, torch.Tensor]],
        expected_edge_index: dict[EdgeType, torch.Tensor],
        edge_dir: Literal["in", "out"],
    ):
        graph_tensors = LoadedGraphTensors(
            node_ids=node_ids,
            node_features=node_features,
            node_labels=None,
            edge_index=edge_index,
            edge_features=edge_features,
            positive_label=positive_label,
            negative_label=negative_label,
        )
        graph_tensors.treat_labels_as_edges(edge_dir=edge_dir)
        self.assertIsNone(graph_tensors.positive_label)
        self.assertIsNone(graph_tensors.negative_label)
        assert isinstance(graph_tensors.edge_index, dict)
        self.assertEqual(graph_tensors.edge_index.keys(), expected_edge_index.keys())
        for edge_type, expected_tensor in expected_edge_index.items():
            torch.testing.assert_close(
                graph_tensors.edge_index[edge_type],  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
                expected_tensor,
            )

    def test_treat_labels_as_edges_converts_homogeneous_edge_weights(self) -> None:
        """treat_labels_as_edges() must convert homogeneous edge_weights to heterogeneous form.

        Regression: edge_weights was previously left as a raw tensor while all other fields
        were converted to heterogeneous dicts. DistPartitioner rejects that mixed-mode input,
        so weighted homogeneous ABLP dataset construction would fail.
        """
        weights = torch.tensor([0.5, 1.0])
        graph_tensors = LoadedGraphTensors(
            node_ids=torch.tensor([0, 1, 2]),
            node_features=torch.tensor([[1.0], [2.0], [3.0]]),
            node_labels=None,
            edge_index=torch.tensor([[0, 1], [1, 2]]),
            edge_features=None,
            positive_label=torch.tensor([[0], [2]]),
            negative_label=None,
            edge_weights=weights,
        )
        graph_tensors.treat_labels_as_edges(edge_dir="out")

        edge_weights = graph_tensors.edge_weights
        self.assertIsInstance(
            edge_weights,
            dict,
            "edge_weights must be a heterogeneous dict after treat_labels_as_edges()",
        )
        assert not isinstance(edge_weights, torch.Tensor) and edge_weights is not None
        self.assertIn(DEFAULT_HOMOGENEOUS_EDGE_TYPE, edge_weights)
        torch.testing.assert_close(edge_weights[DEFAULT_HOMOGENEOUS_EDGE_TYPE], weights)

    def test_treat_labels_as_edges_converts_quantized_node_features(self) -> None:
        packed_features = torch.tensor([[1], [2], [3]], dtype=torch.uint8)
        graph_tensors = LoadedGraphTensors(
            node_ids=torch.tensor([0, 1, 2]),
            node_features=None,
            node_labels=None,
            edge_index=torch.tensor([[0, 1], [1, 2]]),
            edge_features=None,
            positive_label=torch.tensor([[0], [2]]),
            negative_label=None,
            node_packed_features=packed_features,
        )

        graph_tensors.treat_labels_as_edges(edge_dir="out")

        heterogeneous_packed_features = cast(
            dict[NodeType, torch.Tensor], graph_tensors.node_packed_features
        )
        self.assertIsInstance(heterogeneous_packed_features, dict)
        torch.testing.assert_close(
            heterogeneous_packed_features[DEFAULT_HOMOGENEOUS_NODE_TYPE],
            packed_features,
        )

    def test_select_label_edge_types(self):
        message_passing_edge_type = DEFAULT_HOMOGENEOUS_EDGE_TYPE
        edge_types = [
            message_passing_edge_type,
            message_passing_to_positive_label(message_passing_edge_type),
            message_passing_to_negative_label(message_passing_edge_type),
            EdgeType(NodeType("foo"), Relation("bar"), NodeType("baz")),
            EdgeType(
                DEFAULT_HOMOGENEOUS_NODE_TYPE,
                Relation("bar"),
                DEFAULT_HOMOGENEOUS_NODE_TYPE,
            ),
        ]

        self.assertEqual(
            (
                message_passing_to_positive_label(message_passing_edge_type),
                message_passing_to_negative_label(message_passing_edge_type),
            ),
            select_label_edge_types(message_passing_edge_type, edge_types),
        )

    def test_select_label_edge_types_pyg(self):
        message_passing_edge_type = ("node", "to", "node")
        edge_types = [
            message_passing_edge_type,
            message_passing_to_positive_label(message_passing_edge_type),
            message_passing_to_negative_label(message_passing_edge_type),
            ("other", "to", "node"),
            ("other", "to", "other"),
        ]

        self.assertEqual(
            (
                message_passing_to_positive_label(message_passing_edge_type),
                message_passing_to_negative_label(message_passing_edge_type),
            ),
            select_label_edge_types(message_passing_edge_type, edge_types),
        )

    @parameterized.expand(
        [
            param(
                "valid positive label edge type",
                input_edge_type=EdgeType(
                    NodeType("foo"), Relation("to_gigl_positive"), NodeType("bar")
                ),
                is_expected_label=True,
            ),
            param(
                "valid negative label edge type",
                input_edge_type=EdgeType(
                    NodeType("bar"), Relation("to_gigl_negative"), NodeType("foo")
                ),
                is_expected_label=True,
            ),
            param(
                "invalid label edge type",
                input_edge_type=EdgeType(
                    NodeType("foo"), Relation("to"), NodeType("bar")
                ),
                is_expected_label=False,
            ),
        ]
    )
    def test_is_label_edge_type(
        self, _, input_edge_type: EdgeType, is_expected_label: bool
    ):
        if is_expected_label:
            self.assertTrue(is_label_edge_type(edge_type=input_edge_type))
        else:
            self.assertFalse(is_label_edge_type(edge_type=input_edge_type))

    @parameterized.expand(
        [
            param(
                "non_label_edge_type_tuple",
                input_edge_type=("foo", "regular_relation", "bar"),
            ),
            param(
                "non_label_edge_type_edgetype",
                input_edge_type=EdgeType(
                    NodeType("foo"), Relation("regular_relation"), NodeType("bar")
                ),
            ),
        ]
    )
    def test_label_edge_type_to_message_passing_edge_type_error_cases(
        self, _, input_edge_type
    ):
        """Test that the function raises ValueError for non-label edge types."""
        with self.assertRaises(ValueError, msg="is not a label edge type"):
            label_edge_type_to_message_passing_edge_type(input_edge_type)

    @parameterized.expand(
        [
            param(
                "positive_label_tuple",
                input_edge_type=("foo", "relation_gigl_positive", "bar"),
                expected_output=("foo", "relation", "bar"),
            ),
            param(
                "negative_label_tuple",
                input_edge_type=("foo", "relation_gigl_negative", "bar"),
                expected_output=("foo", "relation", "bar"),
            ),
            param(
                "positive_label_edgetype",
                input_edge_type=EdgeType(
                    NodeType("foo"), Relation("relation_gigl_positive"), NodeType("bar")
                ),
                expected_output=EdgeType(
                    NodeType("foo"), Relation("relation"), NodeType("bar")
                ),
            ),
            param(
                "negative_label_edgetype",
                input_edge_type=EdgeType(
                    NodeType("foo"), Relation("relation_gigl_negative"), NodeType("bar")
                ),
                expected_output=EdgeType(
                    NodeType("foo"), Relation("relation"), NodeType("bar")
                ),
            ),
        ]
    )
    def test_label_edge_type_to_message_passing_edge_type_valid_cases(
        self, _, input_edge_type, expected_output
    ):
        """Test that the function correctly converts label edge types to message passing edge types."""
        result = label_edge_type_to_message_passing_edge_type(input_edge_type)
        self.assertEqual(result, expected_output)

        # Ensure the result type matches the input type
        self.assertEqual(type(result), type(expected_output))


class EntityTypeKeyTest(TestCase):
    def test_no_two_types_share_a_key(self) -> None:
        types: list[Union[str, tuple[str, str, str]]] = [
            "",
            "a",
            "a-b",
            "1:a",
            "1",
            "a:1",
            "1:a1:b1:c",
            ("a", "b", "c"),
            ("a-b", "c", "d"),
            ("a", "b-c", "d"),
            ("1:a", "b", "c"),
            ("1", "a:b", "c"),
            ("", "a", "b"),
            ("a", "", "b"),
            ("a", "b", ""),
            ("", "", ""),
            ("1", ":a", "b"),
            ("1:", "a", "b"),
        ]
        keys = [entity_type_key(entity_type) for entity_type in types]
        self.assertEqual(len(set(keys)), len(types))
        for key in keys:
            self.assertIn(":", key)

    def test_gigl_edge_type_and_plain_tuple_share_a_key(self) -> None:
        edge_type = EdgeType(NodeType("user"), Relation("to"), NodeType("story"))
        self.assertEqual(entity_type_key(edge_type), "4:user2:to5:story")
        self.assertEqual(entity_type_key(("user", "to", "story")), "4:user2:to5:story")


if __name__ == "__main__":
    absltest.main()
