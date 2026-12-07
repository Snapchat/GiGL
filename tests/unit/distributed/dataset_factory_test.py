import datetime
import inspect
import os
from collections import abc
from typing import Optional
from unittest import mock

import torch
from absl.testing import absltest
from parameterized import param, parameterized

from gigl.common.utils.feature_quantization.lossless_compression import (
    FEATURE_COMPRESSION_ENV,
)
from gigl.distributed.constants import DATASET_BUILD_PROCESS_GROUP_TIMEOUT_ENV
from gigl.distributed.dataset_factory import (
    _build_dataset_process,
    build_dataset,
    build_dataset_from_task_config_uri,
)
from gigl.src.mocking.lib.versioning import get_mocked_dataset_artifact_metadata
from gigl.src.mocking.mocking_assets.mocked_datasets_for_pipeline_tests import (
    CORA_USER_DEFINED_NODE_ANCHOR_MOCKED_DATASET_INFO,
)
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE, FeatureQuantizationMetadata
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

    def test_process_group_timeout_reaches_the_env_process_group(self) -> None:
        # With no caller process group, build_dataset creates one; the timeout must reach it.
        torch.distributed.destroy_process_group()
        timeout = datetime.timedelta(minutes=90)
        with (
            mock.patch("gigl.distributed.dataset_factory.mp.Manager"),
            mock.patch.object(
                torch.distributed,
                "init_process_group",
                side_effect=RuntimeError("stop after init"),
            ) as init_process_group,
        ):
            with self.assertRaisesRegex(RuntimeError, "stop after init"):
                build_dataset(
                    serialized_graph_metadata=mock.MagicMock(),
                    sample_edge_direction="out",
                    process_group_timeout=timeout,
                )
        init_process_group.assert_called_once_with(backend="gloo", timeout=timeout)

    @parameterized.expand(
        [
            param(
                "argument",
                process_group_timeout=datetime.timedelta(minutes=90),
                env_value=None,
                expected_timeout=datetime.timedelta(minutes=90),
            ),
            param(
                "argument_wins_over_environment",
                process_group_timeout=datetime.timedelta(minutes=90),
                env_value="60",
                expected_timeout=datetime.timedelta(minutes=90),
            ),
            param(
                "environment",
                process_group_timeout=None,
                env_value="5400",
                expected_timeout=datetime.timedelta(seconds=5400),
            ),
            param(
                "torch_default",
                process_group_timeout=None,
                env_value=None,
                expected_timeout=None,
            ),
        ]
    )
    def test_process_group_timeout_reaches_the_splitter_process(
        self,
        _,
        process_group_timeout: Optional[datetime.timedelta],
        env_value: Optional[str],
        expected_timeout: Optional[datetime.timedelta],
    ) -> None:
        # The splitter group is created in the spawned process, so check the timeout it is handed,
        # bound by parameter name so the check survives reordering of the spawn arguments.
        env_overrides: dict[str, str] = {}
        if env_value is not None:
            env_overrides[DATASET_BUILD_PROCESS_GROUP_TIMEOUT_ENV] = env_value
        with (
            mock.patch.dict(os.environ, env_overrides),
            mock.patch("gigl.distributed.dataset_factory.mp.Manager"),
            mock.patch(
                "gigl.distributed.dataset_factory.mp.spawn",
                side_effect=RuntimeError("stop at spawn"),
            ) as spawn,
        ):
            if env_value is None:
                os.environ.pop(DATASET_BUILD_PROCESS_GROUP_TIMEOUT_ENV, None)
            with self.assertRaisesRegex(RuntimeError, "stop at spawn"):
                build_dataset(
                    serialized_graph_metadata=mock.MagicMock(),
                    sample_edge_direction="out",
                    process_group_timeout=process_group_timeout,
                )
        spawn_args = spawn.call_args.kwargs["args"]
        bound_arguments = inspect.signature(_build_dataset_process).bind(0, *spawn_args)
        self.assertEqual(
            bound_arguments.arguments["process_group_timeout"], expected_timeout
        )

    @parameterized.expand(
        [
            param(
                "non_positive_argument",
                process_group_timeout=datetime.timedelta(0),
                env_value=None,
            ),
            param(
                "non_integer_environment", process_group_timeout=None, env_value="soon"
            ),
            param(
                "non_positive_environment", process_group_timeout=None, env_value="0"
            ),
        ]
    )
    def test_invalid_process_group_timeout_raises(
        self,
        _,
        process_group_timeout: Optional[datetime.timedelta],
        env_value: Optional[str],
    ) -> None:
        env_overrides: dict[str, str] = {}
        if env_value is not None:
            env_overrides[DATASET_BUILD_PROCESS_GROUP_TIMEOUT_ENV] = env_value
        with mock.patch.dict(os.environ, env_overrides):
            with self.assertRaises(ValueError):
                build_dataset(
                    serialized_graph_metadata=mock.MagicMock(),
                    sample_edge_direction="out",
                    process_group_timeout=process_group_timeout,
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


if __name__ == "__main__":
    absltest.main()
