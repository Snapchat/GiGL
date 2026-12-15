import dataclasses
import os
from collections import abc
from unittest import mock

import torch
from absl.testing import absltest
from parameterized import param, parameterized

from gigl.common.data.load_torch_tensors import SerializedGraphMetadata
from gigl.common.utils.feature_quantization.lossless_compression import (
    FEATURE_COMPRESSION_ENV,
)
from gigl.distributed.constants import (
    FEATURE_TRANSPORT_ENV,
    NATIVE_SERVER_FEATURE_THREADS_ENV,
    PPR_NEIGHBOR_TRANSPORT_ENV,
)
from gigl.distributed.dataset_factory import (
    _exclude_edge_types,
    build_dataset,
    build_dataset_from_task_config_uri,
)
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.src.mocking.lib.versioning import get_mocked_dataset_artifact_metadata
from gigl.src.mocking.mocking_assets.mocked_datasets_for_pipeline_tests import (
    CORA_USER_DEFINED_NODE_ANCHOR_MOCKED_DATASET_INFO,
)
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE, FeatureQuantizationMetadata
from gigl.utils.data_splitters import DistNodeAnchorLinkSplitter
from tests.test_assets.distributed.utils import create_test_process_group
from tests.test_assets.test_case import TestCase


# TODO(kmonte, mkolodner): Add more tests for heterogeneous datasets.
class TestDatasetFactory(TestCase):
    def setUp(self) -> None:
        # A process group on a free port lets the factory pick free dataset building ports.
        create_test_process_group()

    def tearDown(self) -> None:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def test_build_dataset_starts_the_server_only_when_asked(self) -> None:
        fake_dataset = mock.Mock()
        manager_dict = {"dataset": fake_dataset}
        metadata = mock.Mock()
        for transport, native_neighbor_server, should_start in [
            ("tcp", None, True),
            (None, None, False),
            ("tcp", False, False),
        ]:
            with mock.patch.dict(os.environ):
                os.environ.pop(PPR_NEIGHBOR_TRANSPORT_ENV, None)
                os.environ.pop(FEATURE_TRANSPORT_ENV, None)
                if transport is not None:
                    os.environ[PPR_NEIGHBOR_TRANSPORT_ENV] = transport
                with (
                    mock.patch("gigl.distributed.dataset_factory.mp.spawn"),
                    mock.patch(
                        "gigl.distributed.dataset_factory.mp.Manager"
                    ) as manager,
                    mock.patch(
                        "gigl.distributed.dataset_factory.start_native_neighbor_server"
                    ) as start_server,
                ):
                    manager.return_value.__enter__.return_value.dict.return_value = (
                        manager_dict
                    )
                    manager.return_value.dict.return_value = manager_dict
                    result = build_dataset(
                        serialized_graph_metadata=metadata,
                        sample_edge_direction="out",
                        native_neighbor_server=native_neighbor_server,
                    )
                self.assertIs(result, fake_dataset)
                if should_start:
                    start_server.assert_called_once()
                    self.assertIs(start_server.call_args.args[0], fake_dataset)
                else:
                    start_server.assert_not_called()

    def test_build_dataset_starts_the_server_for_either_flag(self) -> None:
        fake_dataset = mock.Mock()
        manager_dict = {"dataset": fake_dataset}
        for neighbor_transport, feature_transport, should_start, serves_features in [
            (None, "tcp", True, True),
            ("tcp", None, True, False),
            ("tcp", "rpc", True, False),
            ("tcp", "tcp", True, True),
            (None, None, False, False),
            (None, "rpc", False, False),
        ]:
            with mock.patch.dict(os.environ):
                os.environ.pop(PPR_NEIGHBOR_TRANSPORT_ENV, None)
                os.environ.pop(FEATURE_TRANSPORT_ENV, None)
                if neighbor_transport is not None:
                    os.environ[PPR_NEIGHBOR_TRANSPORT_ENV] = neighbor_transport
                if feature_transport is not None:
                    os.environ[FEATURE_TRANSPORT_ENV] = feature_transport
                with (
                    mock.patch("gigl.distributed.dataset_factory.mp.spawn"),
                    mock.patch(
                        "gigl.distributed.dataset_factory.mp.Manager"
                    ) as manager,
                    mock.patch(
                        "gigl.distributed.dataset_factory.start_native_neighbor_server"
                    ) as start_server,
                ):
                    manager.return_value.dict.return_value = manager_dict
                    build_dataset(
                        serialized_graph_metadata=mock.Mock(),
                        sample_edge_direction="out",
                    )
                if should_start:
                    start_server.assert_called_once()
                    self.assertIs(start_server.call_args.args[0], fake_dataset)
                    self.assertEqual(
                        start_server.call_args.kwargs["serve_features"],
                        serves_features,
                    )
                else:
                    start_server.assert_not_called()

    def test_build_dataset_rejects_a_bad_feature_transport_before_building_anything(
        self,
    ) -> None:
        with (
            mock.patch.dict(os.environ, {FEATURE_TRANSPORT_ENV: "native"}),
            mock.patch("gigl.distributed.dataset_factory.mp.spawn") as spawn,
        ):
            with self.assertRaises(ValueError):
                build_dataset(
                    serialized_graph_metadata=mock.Mock(),
                    sample_edge_direction="out",
                )
            spawn.assert_not_called()

    def test_build_dataset_rejects_a_bad_feature_transport_even_when_the_neighbor_flag_is_tcp(
        self,
    ) -> None:
        with (
            mock.patch.dict(
                os.environ,
                {PPR_NEIGHBOR_TRANSPORT_ENV: "tcp", FEATURE_TRANSPORT_ENV: "native"},
            ),
            mock.patch("gigl.distributed.dataset_factory.mp.spawn") as spawn,
        ):
            with self.assertRaises(ValueError):
                build_dataset(
                    serialized_graph_metadata=mock.Mock(),
                    sample_edge_direction="out",
                )
            spawn.assert_not_called()

    def test_build_dataset_rejects_a_bad_server_setting_before_building_anything(
        self,
    ) -> None:
        with (
            mock.patch.dict(
                os.environ,
                {FEATURE_TRANSPORT_ENV: "tcp", NATIVE_SERVER_FEATURE_THREADS_ENV: "0"},
            ),
            mock.patch("gigl.distributed.dataset_factory.mp.spawn") as spawn,
        ):
            with self.assertRaises(ValueError):
                build_dataset(
                    serialized_graph_metadata=mock.Mock(),
                    sample_edge_direction="out",
                )
            spawn.assert_not_called()

    def test_build_dataset_rejects_a_bad_transport_before_building_anything(
        self,
    ) -> None:
        with (
            mock.patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "native_tcp"}),
            mock.patch("gigl.distributed.dataset_factory.mp.spawn") as spawn,
        ):
            with self.assertRaises(ValueError):
                build_dataset(
                    serialized_graph_metadata=mock.Mock(),
                    sample_edge_direction="out",
                )
            spawn.assert_not_called()

    @parameterized.expand(
        [
            param("training", is_inference=False),
            param("inference", is_inference=True),
        ]
    )
    def test_build_dataset_from_task_config_uri_homogeneous(
        self, _, is_inference: bool
    ):
        # Test with a valid task config URI
        task_config_uri = get_mocked_dataset_artifact_metadata()[
            CORA_USER_DEFINED_NODE_ANCHOR_MOCKED_DATASET_INFO.name
        ].frozen_gbml_config_uri

        dataset = build_dataset_from_task_config_uri(
            task_config_uri,
            is_inference=is_inference,
            _tfrecord_uri_pattern=".*data.tfrecord$",
        )

        if is_inference:
            self.assertIsNone(dataset.train_node_ids)
            self.assertIsNone(dataset.val_node_ids)
            self.assertIsNone(dataset.test_node_ids)
        else:
            # Mapping despite being "homogeneous" as ABLP uses labels as edge types.
            # Use assert isinstance instead of self.assertIsInstance to type narrow.
            assert isinstance(dataset.train_node_ids, abc.Mapping)
            self.assertTrue(
                dataset.train_node_ids.keys() == set([DEFAULT_HOMOGENEOUS_NODE_TYPE])
            )
            assert isinstance(dataset.val_node_ids, abc.Mapping)
            self.assertTrue(
                dataset.val_node_ids.keys() == set([DEFAULT_HOMOGENEOUS_NODE_TYPE])
            )
            assert isinstance(dataset.test_node_ids, abc.Mapping)
            self.assertTrue(
                dataset.val_node_ids.keys() == set([DEFAULT_HOMOGENEOUS_NODE_TYPE])
            )

    def test_node_and_edge_features_are_compressed_by_default_and_off_keeps_float32(
        self,
    ) -> None:
        task_config_uri = get_mocked_dataset_artifact_metadata()[
            CORA_USER_DEFINED_NODE_ANCHOR_MOCKED_DATASET_INFO.name
        ].frozen_gbml_config_uri
        with mock.patch.dict(os.environ):
            os.environ.pop(FEATURE_COMPRESSION_ENV, None)
            compressed = build_dataset_from_task_config_uri(
                task_config_uri,
                is_inference=False,
                _tfrecord_uri_pattern=".*data.tfrecord$",
            )
        with mock.patch.dict(os.environ, {FEATURE_COMPRESSION_ENV: "OFF"}):
            uncompressed = build_dataset_from_task_config_uri(
                task_config_uri,
                is_inference=False,
                _tfrecord_uri_pattern=".*data.tfrecord$",
            )

        # Cora's features are all 0/1, so every column is inferred as a lossless bit column.
        metadata = compressed.node_quantization_metadata
        assert isinstance(metadata, FeatureQuantizationMetadata)
        self.assertEqual(
            metadata.lossless_feature_indices, tuple(range(metadata.feature_dim))
        )
        self.assertEqual(
            metadata.lossless_column_encodings, ("bit",) * metadata.feature_dim
        )
        self.assertIsNone(compressed.node_features)
        self.assertIsNone(uncompressed.node_quantization_metadata)
        self.assertIsNotNone(uncompressed.node_features)

        edge_metadata = compressed.edge_quantization_metadata
        assert isinstance(edge_metadata, FeatureQuantizationMetadata)
        self.assertEqual(edge_metadata.feature_dim, 4)
        self.assertEqual(
            edge_metadata.lossless_feature_indices,
            tuple(range(edge_metadata.feature_dim)),
        )
        self.assertIsNone(compressed.edge_features)
        self.assertIsNone(uncompressed.edge_quantization_metadata)
        self.assertIsNotNone(uncompressed.edge_features)


_USER = NodeType("user")
_STORY = NodeType("story")
_HUB = NodeType("hub")
_USER_TO_STORY = EdgeType(_USER, Relation("to"), _STORY)
_USER_TO_HUB = EdgeType(_USER, Relation("to"), _HUB)
_HUB_TO_USER = EdgeType(_HUB, Relation("to"), _USER)


def _heterogeneous_metadata() -> SerializedGraphMetadata:
    # The entity infos are only passed through, so sentinels stand in for TFRecord infos.
    return SerializedGraphMetadata(
        node_entity_info={_USER: "user", _STORY: "story", _HUB: "hub"},  # ty: ignore[invalid-argument-type] Sentinels.
        edge_entity_info={
            _USER_TO_STORY: "user_to_story",
            _USER_TO_HUB: "user_to_hub",
            _HUB_TO_USER: "hub_to_user",
        },  # ty: ignore[invalid-argument-type] Sentinels.
        positive_label_entity_info={_USER_TO_STORY: "labels"},  # ty: ignore[invalid-argument-type] Sentinels.
        edge_quantization_metadata={
            _USER_TO_HUB: "quantized_user_to_hub",
            _HUB_TO_USER: "quantized_hub_to_user",
        },  # ty: ignore[invalid-argument-type] Sentinels.
    )


class ExcludeEdgeTypesTest(TestCase):
    def test_excluded_edge_types_are_dropped_from_everything_loaded_per_edge_type(
        self,
    ) -> None:
        metadata, weights = _exclude_edge_types(
            serialized_graph_metadata=_heterogeneous_metadata(),
            excluded_edge_types=[("user", "to", "hub")],  # ty: ignore[invalid-argument-type] A plain tuple, which is converted to an EdgeType.
            splitter=None,
            weight_edge_feat_name={_USER_TO_HUB: "w", _HUB_TO_USER: "w"},
        )
        self.assertEqual(
            metadata.edge_entity_info,
            {_USER_TO_STORY: "user_to_story", _HUB_TO_USER: "hub_to_user"},
        )
        self.assertEqual(
            metadata.edge_quantization_metadata,
            {_HUB_TO_USER: "quantized_hub_to_user"},
        )
        self.assertEqual(weights, {_HUB_TO_USER: "w"})
        # Node types, including one only reachable through the excluded edge type, are kept.
        self.assertEqual(
            metadata.node_entity_info, _heterogeneous_metadata().node_entity_info
        )
        self.assertEqual(
            metadata.positive_label_entity_info, {_USER_TO_STORY: "labels"}
        )

    def test_no_exclusions_return_the_metadata_unchanged(self) -> None:
        original = _heterogeneous_metadata()
        for excluded in (None, []):
            metadata, weights = _exclude_edge_types(original, excluded, None, "w")
            self.assertIs(metadata, original)
            self.assertEqual(weights, "w")

    def test_invalid_exclusions_raise(self) -> None:
        splitter = DistNodeAnchorLinkSplitter(
            sampling_direction="out", supervision_edge_types=[_USER_TO_HUB]
        )
        homogeneous = SerializedGraphMetadata(
            node_entity_info="nodes",  # ty: ignore[invalid-argument-type] Sentinels.
            edge_entity_info="edges",  # ty: ignore[invalid-argument-type] Sentinels.
        )
        cases = [
            ("heterogeneous", homogeneous, [_USER_TO_HUB], None),
            (
                "Unknown excluded_edge_types",
                _heterogeneous_metadata(),
                [EdgeType(_USER, Relation("unknown"), _HUB)],
                None,
            ),
            ("supervision", _heterogeneous_metadata(), [_USER_TO_STORY], None),
            ("supervision", _heterogeneous_metadata(), [_USER_TO_HUB], splitter),
            (
                "every edge type",
                dataclasses.replace(
                    _heterogeneous_metadata(), positive_label_entity_info=None
                ),
                [_USER_TO_HUB, _HUB_TO_USER, _USER_TO_STORY],
                None,
            ),
            ("(src, relation, dst)", _heterogeneous_metadata(), ["user"], None),
        ]
        for message, metadata, excluded, case_splitter in cases:
            with self.subTest(message=message, excluded=excluded):
                with self.assertRaisesRegex(ValueError, message):
                    _exclude_edge_types(metadata, excluded, case_splitter, None)  # ty: ignore[invalid-argument-type] Includes an intentionally malformed edge type.


if __name__ == "__main__":
    absltest.main()
