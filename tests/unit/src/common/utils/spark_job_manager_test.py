from unittest.mock import patch

from google.cloud.dataproc_v1.types import Cluster

from gigl.src.common.utils.spark_job_manager import (
    DataprocClusterInitData,
    SparkJobManager,
    build_split_generator_cluster_name,
    build_subgraph_sampler_cluster_name,
)
from tests.test_assets.test_case import TestCase


class ClusterNameTest(TestCase):
    def test_subgraph_sampler_name_replaces_underscores_and_prefixes(self) -> None:
        self.assertEqual(
            build_subgraph_sampler_cluster_name("cora_nalp_test_on_20261026_183748"),
            "sgs-cora-nalp-test-on-20261026-183748",
        )

    def test_split_generator_name(self) -> None:
        self.assertEqual(build_split_generator_cluster_name("a_b"), "split-a-b")

    def test_cuts_to_50_and_fixes_trailing_dash(self) -> None:
        name = SparkJobManager.get_sanitized_dataproc_cluster_name("a" * 49 + "_x")

        self.assertEqual(len(name), 50)
        self.assertEqual(name, "a" * 49 + "z")


class CreateDataprocClusterTest(TestCase):
    def _create_cluster(self, use_spark35: bool) -> Cluster:
        with patch(
            "gigl.src.common.utils.spark_job_manager.DataprocService"
        ) as dataproc_service:
            dataproc_service.return_value.does_cluster_exist.return_value = False
            SparkJobManager(
                project="test-project", region="us-central1", cluster_name="test"
            ).create_dataproc_cluster(
                cluster_init_data=DataprocClusterInitData(
                    project="test-project",
                    region="us-central1",
                    service_account="test-sa@test-project.iam.gserviceaccount.com",
                    temp_assets_bucket="gs://test-bucket",
                    cluster_name="test",
                    num_workers=2,
                    machine_type="n2-standard-4",
                    num_local_ssds=0,
                    is_debug_mode=False,
                ),
                use_spark35=use_spark35,
            )
            return dataproc_service.return_value.create_cluster.call_args.kwargs[
                "cluster_spec"
            ]

    def test_spark35_cluster_uses_dataproc_2_3(self) -> None:
        cluster = self._create_cluster(use_spark35=True)

        self.assertEqual(
            cluster.config.software_config.image_version, "2.3.39-ubuntu22"
        )

    def test_spark31_cluster_stays_on_dataproc_2_0(self) -> None:
        cluster = self._create_cluster(use_spark35=False)

        self.assertEqual(
            cluster.config.software_config.image_version, "2.0.47-ubuntu18"
        )
