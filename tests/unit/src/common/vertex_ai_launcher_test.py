"""Unit tests for vertex_ai_launcher module."""

from unittest.mock import Mock, patch

from absl.testing import absltest
from google.cloud.aiplatform_v1.types import env_var

from gigl.common import Uri
from gigl.common.constants import (
    DEFAULT_GIGL_RELEASE_SRC_IMAGE_CPU,
    DEFAULT_GIGL_RELEASE_SRC_IMAGE_CUDA,
)
from gigl.env.constants import (
    GIGL_APPLIED_TASK_IDENTIFIER_ENV_KEY,
    GIGL_COMPONENT_ENV_KEY,
    GIGL_CPU_DOCKER_URI_ENV_KEY,
    GIGL_CUDA_DOCKER_URI_ENV_KEY,
    GIGL_RESOURCE_CONFIG_URI_ENV_KEY,
    GIGL_TASK_CONFIG_URI_ENV_KEY,
)
from gigl.env.distributed import COMPUTE_CLUSTER_LOCAL_WORLD_SIZE_ENV_KEY
from gigl.src.common.constants.components import GiGLComponents
from gigl.src.common.types.pb_wrappers.gigl_resource_config import (
    GiglResourceConfigWrapper,
)
from gigl.src.common.vertex_ai_launcher import (
    launch_graph_store_enabled_job,
    launch_single_pool_job,
)
from snapchat.research.gbml import gigl_resource_config_pb2
from tests.test_assets.test_case import TestCase


def _create_shared_resource_config(
    cost_resource_group: str = "gigl_test",
) -> gigl_resource_config_pb2.SharedResourceConfig:
    """Create a SharedResourceConfig protobuf for testing."""
    common_compute_config = (
        gigl_resource_config_pb2.SharedResourceConfig.CommonComputeConfig(
            project="test-project",
            region="us-central1",
            temp_assets_bucket="gs://test-temp-bucket",
            temp_regional_assets_bucket="gs://test-temp-regional-bucket",
            perm_assets_bucket="gs://test-perm-bucket",
            temp_assets_bq_dataset_name="test_temp_dataset",
            embedding_bq_dataset_name="test_embeddings_dataset",
            gcp_service_account_email="test-sa@test-project.iam.gserviceaccount.com",
            dataflow_runner="DataflowRunner",
        )
    )
    return gigl_resource_config_pb2.SharedResourceConfig(
        resource_labels={
            "env": "test",
            "cost_resource_group_tag": "unittest_COMPONENT",
            "cost_resource_group": cost_resource_group,
        },
        common_compute_config=common_compute_config,
    )


def _create_gigl_resource_config_with_graph_store(
    cost_resource_group: str = "gigl_test",
) -> gigl_resource_config_pb2.GiglResourceConfig:
    """Create a GiglResourceConfig with graph store training config for testing."""
    shared_resource_config = _create_shared_resource_config(cost_resource_group)

    # Define compute and storage pool configs for graph store
    compute_pool = gigl_resource_config_pb2.VertexAiResourceConfig(
        machine_type="n1-standard-16",
        gpu_type="NVIDIA_TESLA_V100",
        gpu_limit=4,
        num_replicas=1,
        gcp_region_override="us-west1",
        timeout=10800,
        scheduling_strategy="STANDARD",
    )
    storage_pool = gigl_resource_config_pb2.VertexAiResourceConfig(
        machine_type="n1-highmem-32",
        num_replicas=1,
    )
    graph_store_config = gigl_resource_config_pb2.VertexAiGraphStoreConfig(
        compute_pool=compute_pool,
        graph_store_pool=storage_pool,
        compute_cluster_local_world_size=4,
    )

    # Create TrainerResourceConfig with graph store config
    trainer_resource_config = gigl_resource_config_pb2.TrainerResourceConfig(
        vertex_ai_graph_store_trainer_config=graph_store_config,
    )

    return gigl_resource_config_pb2.GiglResourceConfig(
        shared_resource_config=shared_resource_config,
        trainer_resource_config=trainer_resource_config,
    )


def _create_gigl_resource_config_with_single_pool_inference(
    cost_resource_group: str = "gigl_test",
) -> gigl_resource_config_pb2.GiglResourceConfig:
    """Create a GiglResourceConfig with single pool CPU inference config for testing."""
    shared_resource_config = _create_shared_resource_config(cost_resource_group)

    # Define single pool CPU config for inference
    vertex_ai_config = gigl_resource_config_pb2.VertexAiResourceConfig(
        machine_type="n1-standard-8",
        num_replicas=1,
        timeout=7200,
    )

    # Create InferencerResourceConfig with single pool vertex AI config
    inferencer_resource_config = gigl_resource_config_pb2.InferencerResourceConfig(
        vertex_ai_inferencer_config=vertex_ai_config,
    )

    return gigl_resource_config_pb2.GiglResourceConfig(
        shared_resource_config=shared_resource_config,
        inferencer_resource_config=inferencer_resource_config,
    )


def _env_vars_to_dict(
    environment_variables: list[env_var.EnvVar] | None,
) -> dict[str, str]:
    """Convert Vertex AI EnvVar objects to a name/value dictionary."""
    if environment_variables is None:
        return {}
    return {
        environment_variable.name: environment_variable.value
        for environment_variable in environment_variables
    }


def _assert_common_gigl_env_vars(
    test_case: TestCase,
    environment_variables: list[env_var.EnvVar] | None,
    applied_task_identifier: str,
    task_config_uri: Uri,
    resource_config_uri: Uri,
    cpu_docker_uri: str,
    cuda_docker_uri: str,
    component: GiGLComponents,
) -> None:
    """Assert Vertex AI job env vars include the common GiGL launcher context."""
    env_vars = _env_vars_to_dict(environment_variables)
    test_case.assertEqual(
        env_vars[GIGL_APPLIED_TASK_IDENTIFIER_ENV_KEY], applied_task_identifier
    )
    test_case.assertEqual(env_vars[GIGL_TASK_CONFIG_URI_ENV_KEY], str(task_config_uri))
    test_case.assertEqual(
        env_vars[GIGL_RESOURCE_CONFIG_URI_ENV_KEY], str(resource_config_uri)
    )
    test_case.assertEqual(env_vars[GIGL_CPU_DOCKER_URI_ENV_KEY], cpu_docker_uri)
    test_case.assertEqual(env_vars[GIGL_CUDA_DOCKER_URI_ENV_KEY], cuda_docker_uri)
    test_case.assertEqual(env_vars[GIGL_COMPONENT_ENV_KEY], component.name)


class TestVertexAILauncher(TestCase):
    """Test suite for vertex_ai_launcher module."""

    @patch("gigl.src.common.vertex_ai_launcher.VertexAIService")
    def test_launch_training_graph_store_cuda(self, mock_vertex_ai_service_class):
        """Test launching a training job with graph store enabled and GPU/CUDA configuration."""
        # Define test inputs
        job_name = "test-training-task"
        expected_vertex_ai_job_name = f"gigl_train_{job_name}"
        task_config_uri = Uri("gs://bucket/task_config.yaml")
        resource_config_uri = Uri("gs://bucket/resource_config.yaml")
        process_command = "python -m gigl.src.training.v2.glt_trainer"
        process_runtime_args = {"learning_rate": "0.001", "epochs": "10"}
        cpu_docker_uri = "gcr.io/project/cpu-image:tag"
        cuda_docker_uri = "gcr.io/project/cuda-image:tag"
        component = GiGLComponents.Trainer

        # Create GiglResourceConfig and wrapper
        gigl_resource_config_proto = _create_gigl_resource_config_with_graph_store(
            cost_resource_group="gigl_train"
        )
        resource_config_wrapper = GiglResourceConfigWrapper(
            resource_config=gigl_resource_config_proto
        )

        # Get the graph store config and its sub-configs for the launcher
        graph_store_config = gigl_resource_config_proto.trainer_resource_config.vertex_ai_graph_store_trainer_config
        compute_pool = graph_store_config.compute_pool
        storage_pool = graph_store_config.graph_store_pool
        shared_config = gigl_resource_config_proto.shared_resource_config

        # Setup mock service
        mock_service_instance = Mock()
        mock_vertex_ai_service_class.return_value = mock_service_instance

        launch_graph_store_enabled_job(
            vertex_ai_graph_store_config=graph_store_config,
            job_name=job_name,
            task_config_uri=task_config_uri,
            resource_config_uri=resource_config_uri,
            compute_commmand=process_command,
            compute_runtime_args=process_runtime_args,
            resource_config_wrapper=resource_config_wrapper,
            storage_command="python -m gigl.distributed.graph_store.storage_main",
            storage_args={},
            cpu_docker_uri=cpu_docker_uri,
            cuda_docker_uri=cuda_docker_uri,
            component=component,
        )

        # Assert - verify VertexAIService was instantiated correctly
        mock_vertex_ai_service_class.assert_called_once_with(
            project=shared_config.common_compute_config.project,
            location=compute_pool.gcp_region_override,
            service_account=shared_config.common_compute_config.gcp_service_account_email,
            staging_bucket=shared_config.common_compute_config.temp_regional_assets_bucket,
        )

        # Verify launch_graph_store_job was called
        mock_service_instance.launch_graph_store_job.assert_called_once()

        # Verify the job configs
        call_args = mock_service_instance.launch_graph_store_job.call_args
        compute_job_config = call_args.kwargs["compute_pool_job_config"]
        storage_job_config = call_args.kwargs["storage_pool_job_config"]

        # Verify compute pool config uses CUDA
        self.assertEqual(compute_job_config.container_uri, cuda_docker_uri)
        self.assertEqual(compute_job_config.machine_type, compute_pool.machine_type)
        self.assertEqual(compute_job_config.accelerator_type, compute_pool.gpu_type)
        self.assertEqual(compute_job_config.accelerator_count, compute_pool.gpu_limit)
        self.assertEqual(compute_job_config.job_name, expected_vertex_ai_job_name)

        # Verify compute pool command and args
        self.assertEqual(
            compute_job_config.command,
            process_command.split(),
        )
        self.assertIsNotNone(compute_job_config.args)
        assert (
            compute_job_config.args is not None
        )  # Type narrowing for the type checker
        self.assertIn(f"--job_name={job_name}", compute_job_config.args)
        self.assertIn(
            f"--learning_rate={process_runtime_args['learning_rate']}",
            compute_job_config.args,
        )
        self.assertIn(
            f"--epochs={process_runtime_args['epochs']}", compute_job_config.args
        )
        self.assertIn("--use_cuda", compute_job_config.args)

        # Verify storage pool config
        self.assertEqual(storage_job_config.machine_type, storage_pool.machine_type)
        self.assertEqual(storage_job_config.container_uri, cpu_docker_uri)
        self.assertEqual(storage_job_config.job_name, expected_vertex_ai_job_name)
        self.assertIn(
            "gigl.distributed.graph_store.storage_main",
            " ".join(storage_job_config.command),
        )
        self.assertIsNotNone(storage_job_config.args)
        assert storage_job_config.args is not None  # Type narrowing for mypy
        self.assertNotIn("--use_cuda", storage_job_config.args)

        # Verify environment variables
        compute_env_vars = {
            ev.name: ev.value for ev in compute_job_config.environment_variables
        }
        self.assertEqual(
            compute_env_vars[COMPUTE_CLUSTER_LOCAL_WORLD_SIZE_ENV_KEY],
            str(graph_store_config.compute_cluster_local_world_size),
        )
        _assert_common_gigl_env_vars(
            test_case=self,
            environment_variables=compute_job_config.environment_variables,
            applied_task_identifier=job_name,
            task_config_uri=task_config_uri,
            resource_config_uri=resource_config_uri,
            cpu_docker_uri=cpu_docker_uri,
            cuda_docker_uri=cuda_docker_uri,
            component=component,
        )
        _assert_common_gigl_env_vars(
            test_case=self,
            environment_variables=storage_job_config.environment_variables,
            applied_task_identifier=job_name,
            task_config_uri=task_config_uri,
            resource_config_uri=resource_config_uri,
            cpu_docker_uri=cpu_docker_uri,
            cuda_docker_uri=cuda_docker_uri,
            component=component,
        )

        # Verify resource labels
        expected_labels = {
            "env": "test",
            "cost_resource_group_tag": "unittest_tra",
            "cost_resource_group": "gigl_train",
        }
        self.assertEqual(compute_job_config.labels, expected_labels)

    @patch("gigl.src.common.vertex_ai_launcher.VertexAIService")
    def test_launch_inference_single_pool_cpu(self, mock_vertex_ai_service_class):
        """Test launching an inference job with single pool and CPU-only configuration."""
        # Define test inputs
        job_name = "test-inference-task"
        expected_vertex_ai_job_name = f"gigl_infer_{job_name}"
        task_config_uri = Uri("gs://bucket/inference_config.yaml")
        resource_config_uri = Uri("gs://bucket/resource_config.yaml")
        process_command = "python -m gigl.src.inference.v2.glt_inferencer"
        process_runtime_args = {
            "batch_size": "128",
            "output_path": "gs://bucket/output",
        }
        cpu_docker_uri = "gcr.io/project/cpu-image:tag"
        cuda_docker_uri = "gcr.io/project/cuda-image:tag"
        component = GiGLComponents.Inferencer
        vertex_ai_region = "us-central1"

        # Create GiglResourceConfig and wrapper
        gigl_resource_config_proto = (
            _create_gigl_resource_config_with_single_pool_inference(
                cost_resource_group="gigl_inference"
            )
        )
        resource_config_wrapper = GiglResourceConfigWrapper(
            resource_config=gigl_resource_config_proto
        )

        # Get the vertex AI config for the launcher
        vertex_ai_config = gigl_resource_config_proto.inferencer_resource_config.vertex_ai_inferencer_config
        shared_config = gigl_resource_config_proto.shared_resource_config

        # Setup mock service
        mock_service_instance = Mock()
        mock_vertex_ai_service_class.return_value = mock_service_instance

        launch_single_pool_job(
            vertex_ai_resource_config=vertex_ai_config,
            job_name=job_name,
            task_config_uri=task_config_uri,
            resource_config_uri=resource_config_uri,
            process_command=process_command,
            process_runtime_args=process_runtime_args,
            resource_config_wrapper=resource_config_wrapper,
            cpu_docker_uri=cpu_docker_uri,
            cuda_docker_uri=cuda_docker_uri,
            component=component,
            vertex_ai_region=vertex_ai_region,
        )

        # Assert - verify VertexAIService was instantiated correctly
        mock_vertex_ai_service_class.assert_called_once_with(
            project=shared_config.common_compute_config.project,
            location=vertex_ai_region,
            service_account=shared_config.common_compute_config.gcp_service_account_email,
            staging_bucket=shared_config.common_compute_config.temp_regional_assets_bucket,
        )

        # Verify launch_job was called (not launch_graph_store_job)
        mock_service_instance.launch_job.assert_called_once()
        mock_service_instance.launch_graph_store_job.assert_not_called()

        # Verify the job config
        call_args = mock_service_instance.launch_job.call_args
        job_config = call_args.kwargs["job_config"]

        # Verify CPU execution settings
        self.assertEqual(job_config.container_uri, cpu_docker_uri)
        self.assertEqual(job_config.machine_type, vertex_ai_config.machine_type)
        self.assertEqual(job_config.job_name, expected_vertex_ai_job_name)
        self.assertEqual(job_config.accelerator_count, 0)
        self.assertEqual(job_config.accelerator_type, "")
        self.assertEqual(job_config.timeout_s, vertex_ai_config.timeout)
        self.assertEqual(job_config.replica_count, vertex_ai_config.num_replicas)

        # Verify command and args
        self.assertEqual(job_config.command, process_command.split())
        self.assertIsNotNone(job_config.args)
        assert job_config.args is not None  # Type narrowing for the type checker
        self.assertIn(f"--job_name={job_name}", job_config.args)
        self.assertIn(f"--task_config_uri={task_config_uri}", job_config.args)
        self.assertIn(f"--resource_config_uri={resource_config_uri}", job_config.args)
        self.assertIn(
            f"--batch_size={process_runtime_args['batch_size']}", job_config.args
        )
        self.assertIn(
            f"--output_path={process_runtime_args['output_path']}", job_config.args
        )
        self.assertNotIn("--use_cuda", job_config.args)
        _assert_common_gigl_env_vars(
            test_case=self,
            environment_variables=job_config.environment_variables,
            applied_task_identifier=job_name,
            task_config_uri=task_config_uri,
            resource_config_uri=resource_config_uri,
            cpu_docker_uri=cpu_docker_uri,
            cuda_docker_uri=cuda_docker_uri,
            component=component,
        )

        # Verify resource labels
        expected_labels = {
            "env": "test",
            "cost_resource_group_tag": "unittest_inf",
            "cost_resource_group": "gigl_inference",
        }
        self.assertEqual(job_config.labels, expected_labels)

    @patch("gigl.src.common.vertex_ai_launcher.VertexAIService")
    def test_launch_single_pool_defaults_docker_uri_env_vars(
        self, mock_vertex_ai_service_class
    ):
        """Test Vertex AI env vars expose default Docker URIs when inputs are unset."""
        job_name = "test-default-image-task"
        task_config_uri = Uri("gs://bucket/task_config.yaml")
        resource_config_uri = Uri("gs://bucket/resource_config.yaml")
        component = GiGLComponents.Trainer

        gigl_resource_config_proto = (
            _create_gigl_resource_config_with_single_pool_inference()
        )
        resource_config_wrapper = GiglResourceConfigWrapper(
            resource_config=gigl_resource_config_proto
        )
        vertex_ai_config = gigl_resource_config_pb2.VertexAiResourceConfig(
            machine_type="n1-standard-8",
            num_replicas=1,
        )

        mock_service_instance = Mock()
        mock_vertex_ai_service_class.return_value = mock_service_instance

        launch_single_pool_job(
            vertex_ai_resource_config=vertex_ai_config,
            job_name=job_name,
            task_config_uri=task_config_uri,
            resource_config_uri=resource_config_uri,
            process_command="python -m gigl.src.training.v2.glt_trainer",
            process_runtime_args={},
            resource_config_wrapper=resource_config_wrapper,
            cpu_docker_uri=None,
            cuda_docker_uri=None,
            component=component,
            vertex_ai_region="us-central1",
        )

        job_config = mock_service_instance.launch_job.call_args.kwargs["job_config"]
        _assert_common_gigl_env_vars(
            test_case=self,
            environment_variables=job_config.environment_variables,
            applied_task_identifier=job_name,
            task_config_uri=task_config_uri,
            resource_config_uri=resource_config_uri,
            cpu_docker_uri=DEFAULT_GIGL_RELEASE_SRC_IMAGE_CPU,
            cuda_docker_uri=DEFAULT_GIGL_RELEASE_SRC_IMAGE_CUDA,
            component=component,
        )

    @patch("gigl.src.common.vertex_ai_launcher.VertexAIService")
    def test_launch_single_pool_includes_user_environment_variables(
        self, mock_vertex_ai_service_class
    ):
        """Test user env vars from the resource config reach the job config."""
        vertex_ai_config = gigl_resource_config_pb2.VertexAiResourceConfig(
            machine_type="n1-standard-8",
            num_replicas=1,
            environment_variables={"MY_FLAG": "1"},
        )
        mock_service_instance = Mock()
        mock_vertex_ai_service_class.return_value = mock_service_instance

        launch_single_pool_job(
            vertex_ai_resource_config=vertex_ai_config,
            job_name="test-user-env-vars",
            task_config_uri=Uri("gs://bucket/task_config.yaml"),
            resource_config_uri=Uri("gs://bucket/resource_config.yaml"),
            process_command="python -m gigl.src.training.v2.glt_trainer",
            process_runtime_args={},
            resource_config_wrapper=GiglResourceConfigWrapper(
                resource_config=_create_gigl_resource_config_with_single_pool_inference()
            ),
            cpu_docker_uri=None,
            cuda_docker_uri=None,
            component=GiGLComponents.Trainer,
            vertex_ai_region="us-central1",
        )

        job_config = mock_service_instance.launch_job.call_args.kwargs["job_config"]
        env_vars = _env_vars_to_dict(job_config.environment_variables)
        self.assertEqual(env_vars["MY_FLAG"], "1")
        self.assertIn(GIGL_TASK_CONFIG_URI_ENV_KEY, env_vars)

    @patch("gigl.src.common.vertex_ai_launcher.VertexAIService")
    def test_launch_single_pool_user_environment_variable_overrides_launcher_var(
        self, mock_vertex_ai_service_class
    ):
        """Test a user env var replaces a GiGL env var of the same name."""
        vertex_ai_config = gigl_resource_config_pb2.VertexAiResourceConfig(
            machine_type="n1-standard-8",
            num_replicas=1,
            environment_variables={"TF_CPP_MIN_LOG_LEVEL": "0"},
        )
        mock_service_instance = Mock()
        mock_vertex_ai_service_class.return_value = mock_service_instance

        launch_single_pool_job(
            vertex_ai_resource_config=vertex_ai_config,
            job_name="test-user-env-override",
            task_config_uri=Uri("gs://bucket/task_config.yaml"),
            resource_config_uri=Uri("gs://bucket/resource_config.yaml"),
            process_command="python -m gigl.src.training.v2.glt_trainer",
            process_runtime_args={},
            resource_config_wrapper=GiglResourceConfigWrapper(
                resource_config=_create_gigl_resource_config_with_single_pool_inference()
            ),
            cpu_docker_uri=None,
            cuda_docker_uri=None,
            component=GiGLComponents.Trainer,
            vertex_ai_region="us-central1",
        )

        job_config = mock_service_instance.launch_job.call_args.kwargs["job_config"]
        matching = [
            variable
            for variable in job_config.environment_variables
            if variable.name == "TF_CPP_MIN_LOG_LEVEL"
        ]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0].value, "0")

    @patch("gigl.src.common.vertex_ai_launcher.VertexAIService")
    def test_launch_graph_store_user_environment_variables_are_per_pool(
        self, mock_vertex_ai_service_class
    ):
        """Test each graph store pool gets only its own user env vars."""
        gigl_resource_config_proto = _create_gigl_resource_config_with_graph_store()
        graph_store_config = gigl_resource_config_proto.trainer_resource_config.vertex_ai_graph_store_trainer_config
        graph_store_config.compute_pool.environment_variables["COMPUTE_ONLY"] = "c"
        graph_store_config.graph_store_pool.environment_variables["STORAGE_ONLY"] = "s"
        mock_service_instance = Mock()
        mock_vertex_ai_service_class.return_value = mock_service_instance

        launch_graph_store_enabled_job(
            vertex_ai_graph_store_config=graph_store_config,
            job_name="test-graph-store-env",
            task_config_uri=Uri("gs://bucket/task_config.yaml"),
            resource_config_uri=Uri("gs://bucket/resource_config.yaml"),
            compute_commmand="python -m gigl.src.training.v2.glt_trainer",
            compute_runtime_args={},
            resource_config_wrapper=GiglResourceConfigWrapper(
                resource_config=gigl_resource_config_proto
            ),
            storage_command="python -m gigl.distributed.graph_store.storage_main",
            storage_args={},
            cpu_docker_uri="gcr.io/project/cpu-image:tag",
            cuda_docker_uri="gcr.io/project/cuda-image:tag",
            component=GiGLComponents.Trainer,
        )

        call_kwargs = mock_service_instance.launch_graph_store_job.call_args.kwargs
        compute_env = _env_vars_to_dict(
            call_kwargs["compute_pool_job_config"].environment_variables
        )
        storage_env = _env_vars_to_dict(
            call_kwargs["storage_pool_job_config"].environment_variables
        )
        self.assertEqual(compute_env["COMPUTE_ONLY"], "c")
        self.assertNotIn("STORAGE_ONLY", compute_env)
        self.assertEqual(storage_env["STORAGE_ONLY"], "s")
        self.assertNotIn("COMPUTE_ONLY", storage_env)


if __name__ == "__main__":
    absltest.main()
