# Resource Config Guide

GiGL Resource Config is a yaml file that is passed in at runtime and specifies the resource and environment
configurations for each component in the GiGL. The proto definition for GiGL Resource Config can be seen
[here](https://github.com/Snapchat/GiGL/blob/main/proto/snapchat/research/gbml/gigl_resource_config.proto)

Resource configs can be split into Hydra config groups. See
[composing task and resource configs with Hydra](./hydra_composition.md).

## Prerequisites

If you don't have cloud assets already setup i.e. a GCP project. See [guide](../getting_started/cloud_setup_guide.md)

## Resource Config Breakdown

### Choosing machine types

The machine types in GiGL's own CI configs under `deployment/configs/` (for example `e2e_cicd_resource_config.yaml` and
`e2e_glt_gs_resource_config.yaml`) are chosen for availability in the CI region, not for speed. CPU-only pools use E2
shapes and the legacy pipelines train on CPU, because N1 and N2 pools and T4 GPUs in `us-central1` were often out of
capacity. In practice, pick more performant types for your own workloads: N2 or C3 with local SSD for samplers and
storage pools, and A100 or L4 GPUs for training and inference.

## Example: Full Template for Resource Config

<details>
<summary>See Full Template Resource Config</summary>
    <code>
        <pre>
shared_resource_config:
  resource_labels:
    cost_resource_group_tag: ""
    cost_resource_group: ""
  common_compute_config:
    project: "project_id"
    region: "gcp_region_here"
    temp_assets_bucket: "gs://"
    temp_regional_assets_bucket: "gs://"
    perm_assets_bucket: "gs://"
    temp_assets_bq_dataset_name: "bq_dataset_name_here"
    embedding_bq_dataset_name: "bq_dataset_name_here"
    gcp_service_account_email: "service_account_email_here"
    k8_service_account: "service_account_name_here"
    dataflow_worker_harness_image: "gcr.io/..."
    dataflow_runner: "" # DataflowRunner or DirectRunner
preprocessor_config:
  edge_preprocessor_config:
    num_workers: 1
    max_num_workers: 2
    machine_type: "" # e.g. n1-highmem-32
    disk_size_gb: 100
  node_preprocessor_config:
    num_workers: 1
    max_num_workers: 2
    machine_type: "" # e.g. n1-highmem-64
    disk_size_gb: 100
subgraph_sampler_config:
  machine_type: "" # e.g. n1-highmem-32
  num_local_ssds: 1
  num_replicas: 1
split_generator_config:
  machine_type: "" # e.g. n1-highmem-32
  num_local_ssds: 1
  num_replicas: 1
trainer_config:
  vertex_ai_trainer_config:
    machine_type: "" # e.g. n1-highmem-16
    gpu_type: "" # e.g. NVIDIA_TESLA_T4
    gpu_limit: 1
    num_replicas: 1
inferencer_config:
  num_workers: 1
  max_num_workers: 2
  machine_type: "" # e.g. n1-highmem-16
  disk_size_gb: 100
        </pre>
    </code>
</details>

**Shared Resource Config**

The `shared_resource_config` field includes settings that apply across all GiGL components. You need to customize this
section according to your GCP project specifics.

- **Resource Labels**: Resource labels help you manage costs and organzie resources. Modify the `resource_labels`
  section to fit your project's labeling scheme.

- **Common Compute Config**: This section includes important project specifications. Fill out the fields with your
  project ID, region, asset buckets, and service account email.

```yaml
common_compute_config:
  project: "your-gcp-project-id"
  region: "your-region"
  temp_assets_bucket: "gs://your-temp-bucket"
  perm_assets_bucket: "gs://your-permanent-bucket"
  gcp_service_account_email: "your-service-account-email"
```

**[Preprocessor](../overview/components/data_preprocessor.md) Config**

The `preprocessor_config` specifies settings for the Dataflow preprocessor component, includes number of workers,
machine type, and disk size. You must specify both the `node_preprocessor_config` and `edge_preprocessor_config`. See
example:

```yaml
preprocessor_config:
  edge_preprocessor_config:
    num_workers: 1
    max_num_workers: 2
    machine_type: "n1-highmem-32"
    disk_size_gb: 100
  node_preprocessor_config:
    num_workers: 1
    max_num_workers: 2
    machine_type: "n1-highmem-32"
    disk_size_gb: 100
```

**[Trainer](../overview/components/trainer.md) Config**

The `trainer_config` specifies settings for the trainer config, currently supporting Vertex AI training or Local
Training.

- **Vertex AI Trainer Config**: The `vertex_ai_trainer_config` field of the trainer config requires a machine type, GPU
  type, GPU limit, and number of replicas. See example:

  ```yaml
  trainer_resource_config:
    vertex_ai_trainer_config:
      machine_type: "n1-standard-8"
      gpu_type: "nvidia-tesla-t4"
      gpu_limit: 1
      num_replicas: 1
  ```

  Optionally, `reservation_affinity` lets a job consume a Compute Engine reservation instead of on-demand capacity. Set
  `type` to one of `NO_RESERVATION`, `ANY_RESERVATION`, or `SPECIFIC_RESERVATION`. When using `SPECIFIC_RESERVATION`,
  list full reservation resource names in `reservation_resource_names`. See
  [Use reservations with Vertex AI training](https://docs.cloud.google.com/vertex-ai/docs/training/use-reservations).

  ```yaml
  trainer_resource_config:
    vertex_ai_trainer_config:
      machine_type: "a2-highgpu-1g"
      gpu_type: "NVIDIA_TESLA_A100"
      gpu_limit: 1
      num_replicas: 1
      reservation_affinity:
        type: "SPECIFIC_RESERVATION"
        reservation_resource_names:
          - "projects/my-project/zones/us-central1-a/reservations/my-reservation"
  ```

  Optionally, `environment_variables` sets extra environment variables on every replica of the job. Names must match
  `[A-Za-z_][A-Za-z0-9_]*`. If a name matches an environment variable that GiGL sets, your value replaces it. This field
  works the same way in `vertex_ai_inferencer_config`. For a graph store config, set it on `compute_pool` and
  `graph_store_pool` separately.

  ```yaml
  trainer_resource_config:
    vertex_ai_trainer_config:
      machine_type: "n1-standard-8"
      num_replicas: 1
      environment_variables:
        MY_FLAG: "1"
  ```

- **Local Trainer Config**: The `local_trainer_config` field of the trainer config just requires `num_workers` which can
  be used for data loaders.

### Custom Launcher Config

`custom_trainer_config` and `custom_inferencer_config` delegate component execution to a launcher command. The custom
launcher owns resource compatibility for its component, including whether its graph store configuration is supported.

**[Inferencer](../overview/components/inferencer.md) Config**

The `inferencer_config` specifies settings for the Dataflow preprocessor component, includes number of workers, machine
type, and disk size. See example:

```yaml
inferencer_config:
  num_workers: 1
  max_num_workers: 256
  machine_type: "c2-standard-16"
  disk_size_gb: 100
```

**[Subgraph Sampler](../overview/deprecated_tabularized/subgraph_sampler.md) Config (legacy tabularized pipeline)**

The `subgraph_sampler_config` specifies settings for the Spark subgraph sampler component, includes machine type, local
SSDs, and number of replicas. See example:

```yaml
subgraph_sampler_config:
  machine_type: "n1-standard-4"
  num_local_ssds: 1
  num_replicas: 2
```

**[Split Generator](../overview/deprecated_tabularized/split_generator.md) Config (legacy tabularized pipeline)**

The `split_generator_config` specifies settings for the Spark split generator component, includes machine type, local
SSDs, and number of replicas

```yaml
split_generator_config:
  machine_type: "n1-standard-4"
  num_local_ssds: 1
  num_replicas: 2
```
