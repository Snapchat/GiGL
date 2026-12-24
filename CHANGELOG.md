# GiGL Changelog

All notable changes to this repository will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

### Added

- Add `GIGL_FEATURE_TRANSPORT=tcp`, which makes the samplers fetch remote node and edge features over GiGL's native TCP
  servers instead of torch RPC (the default). It needs range partitioning, which is what GiGL's partitioner builds, and
  raises `ValueError` on a tensor partition book by @kmontemayor2-sc
- Add `GIGL_PPR_NEIGHBOR_TRANSPORT=tcp`, which makes PPR sampling fetch remote neighbors over GiGL's native TCP servers
  instead of torch RPC (the default). It needs range partitioning, which is what GiGL's partitioner builds, and raises
  `ValueError` on a tensor partition book by @kmontemayor2-sc
- Add `PPRSamplerOptions.traversal_options` (`PPRTraversalOptions`), which groups options that change how a
  heterogeneous PPR walk moves, and its first option, `terminal_node_types`. It defaults to empty, which leaves sampling
  unchanged. A terminal node type receives PPR mass but never propagates it: its nodes still appear as tokens with their
  features, but their adjacency rows are never fetched, so a hub node type can be a one-hop token without becoming a
  bridge between the nodes around it. Seed node types, including ABLP supervision node types, cannot be terminal by
  @mkolodner-sc
- Add `excluded_edge_types` to `build_dataset`, which leaves heterogeneous edge types out of the dataset: their
  TFRecords are never read, so they cost no memory, no sampler walks them, and node degrees (including those PPR uses
  for its requeue threshold) do not count them. Their node types are still loaded. Supervision and label edge types
  cannot be excluded by @mkolodner-sc
- `build_dataset` and `build_dataset_from_task_config_uri` take an optional `process_group_timeout`
  (`datetime.timedelta`) for the gloo process groups dataset building creates. `None` keeps torch's default. RPC
  timeouts are unaffected by @mkolodner-sc
- PPR fetch rounds send one RPC per remote partition, carrying every edge type's frontier, instead of one RPC per edge
  type and partition; about 1.6x faster end to end on graphs with many edge types. `GIGL_PPR_MERGE_EDGE_TYPE_RPCS=off`
  restores one RPC per edge type. The sampling distribution is unchanged, and neighbors, counts and edge ids are
  identical when `num_neighbors_per_hop` covers every frontier node's degree; below that, the random draws differ. With
  the native neighbor lookup on, a request is a TorchScript RPC that runs the C++ lookup once per edge type; with
  `GIGL_NATIVE_NEIGHBOR_LOOKUP=off` it is a Python callee that delegates to GLT's. Single-edge-type hops (k-hop
  sampling, and PPR with merging off) send the same request with one edge type, so every remote one-hop lookup uses one
  code path by @mkolodner-sc
- Add the `data_preprocessor_hashed_node_enumeration` feature flag. When it is `true`, the data preprocessor enumerates
  node ids in the order of a hash of the original id, so each partition holds a pseudo-random sample of the nodes. It
  defaults to `false`, which keeps the sorted order of the original ids. Enumerated ids differ between the two orders:
  retrain models with one learned embedding per node (for example `LightGCN`) when you turn the flag on by
  @kmontemayor2-sc
- Add `num_cached_node_feature_rows` to `build_dataset` and `build_storage_dataset` (an int for homogeneous data, or a
  dict of node type to count), which makes every machine keep a copy of the feature rows of the most-sampled nodes that
  other machines own, so samplers read them from local shared memory instead of requesting them from the machine that
  owns them. Batches are identical with and without it; the rows are on `DistDataset.cached_node_features` by
  @kmontemayor2-sc

### Changed

- **Breaking:** the `should_run_glt_backend` feature flag defaults to `"True"`, so task configs that leave it unset run
  the in-memory (GLT) trainer, inferencer and post-processing. Tabularized pipelines (Subgraph Sampler, Split Generator,
  V1 trainer and inferencer) must set `should_run_glt_backend: "False"` explicitly by @kmontemayor2-sc
- Building gigl-core from source needs the standalone Asio headers: `libasio-dev` on Ubuntu or Debian, `asio` on
  Homebrew. `gigl-core/requirements/install_cpp_deps.sh` (run by `make install_dev_deps`) and every image install it;
  CMake fails at configure time, naming the package, when the headers are missing by @kmontemayor2-sc
- The CPU and CUDA images use jemalloc (`LD_PRELOAD` of the distro `libjemalloc2`, `MALLOC_CONF=background_thread:true`)
  instead of glibc malloc, so GLT sampler worker processes return freed memory to the OS rather than growing for the
  whole job. Set `LD_PRELOAD=` (empty) in the container environment to go back to glibc malloc. The Dataflow image is
  unchanged by @kmontemayor2-sc
- Store the compact CSR row pointers (`indptr`) as int32 when the partition's edge count for an edge type fits, in both
  the rank-local and the full-range row layout, halving the one array sized by the node-id range. Add
  `0003-glt-int32-indptr.patch` so the GLT build reads it; samplers it does not cover reject int32 rows with an error.
  Anything that reads `Topology.indptr` must not assume int64. GiGL's samplers raise `ValueError` when negative sampling
  or subgraph extraction is requested on int32 row pointers by @mkolodner-sc
- Add a "Conventions the Tools Do Not Enforce" section to `docs/cpp_style_guide.md` (switch bodies, binary-layout
  comments, header constants, comment style, output parameters last, optionals over nullable pointers, primitives by
  value, `std::string_view` parameters, argument comments) and point `CLAUDE.md` at the guide by @kmontemayor2-sc

### Fixed

- With `include_sampled_edges=True` and a binding `max_fetch_iterations`, a PPR anchor's relation edges no longer pick
  up edges from a co-seeded ABLP positive whose node type differs from the anchor's (that positive runs its own walk).
  Original edges are now extracted per seed-type walk and typed channel, and `ppr_is_expanded` keeps a node's channel
  bit only if that walk and channel fetched the node's neighbor row and the row has at least one selected neighbor.
  Without a fetch cap this also clears the bit for pushed nodes with no selected neighbors (for example degree-0 nodes).
  Seeds of the same node type (an anchor and a same-type positive, or the anchors of one batch) share one walk and its
  neighbor cache, so their relation edges and PPR scores can still depend on each other under a binding
  `max_fetch_iterations` by @mkolodner-sc
- Computing degree tensors no longer builds full-size int64 copies of the degrees on the host, and the degree all-reduce
  holds one int64 slice on the process-group device at a time, which lowers peak memory per rank on large graphs.
  Results are unchanged by @mkolodner-sc
- PPR graph transformer sequences break exact PPR-weight ties by destination node type instead of the batch's edge type
  insertion order. Within a node type, ties keep the PPR kernel's order (global node id), which was already
  batch-independent. Forward push splits residual equally, so a seed's hop-1 neighbors of different node types often
  tie; a seed sampled in an ABLP batch (with its co-seeded positive) and in a node-only batch (as a random negative, or
  at inference) could get its tied tokens in different slots, which positional encoding then exposes. Sequences without
  cross-type ties are unchanged. Retrain PPR graph transformer models trained before this change, since their tied
  tokens move to different slots. (by @mkolodner-sc)

## [0.4.0] - Nov 19, 2026

This release has been a long time coming, and there have been many people who worked on it. Thank you to everyone,
@mkolodner-sc, @dsaini2-sc, @yliu2-sc, @zfan3-sc, @svij-sc, and @kmontemayor2-sc.

Some highlights:

1. GiGL now has Graph Transformer architectures built in
2. GiGL now supports running on mulitple Python versions
3. GiGL Data Preprocessor now writes to Parquet by default (saving ~40% Dataflow CPU and RAM at scale)
4. GiGL can injest Parquet for live subgraph sampling (approx 14x faster than TFRecord)
5. GiGL can partition edges at scale ~10x faster
6. GiGL samples at scale > 2x faster

### Added

- The mocked test datasets also hold Parquet files, and their preprocessed metadata sets `parquet_uri_prefix` next to
  `tfrecord_uri_prefix`. All mocked datasets are regenerated with one new version, so GLT tests load them with
  `ParquetDataLoader` by @kmontemayor2-sc
- Add `GIGL_RANK_LOCAL_CSR_ROWS=off` to keep the full-range CSR layout under range partitioning (every rank stores a row
  for each id below its range end, offset 0) instead of the rank-local rows from #885. Callers that sample with global
  ids through GLT's own samplers get no neighbors on ranks above 0 with the rank-local layout. The variable is read once
  when the dataset is built and must be the same on every machine by @kmontemayor2-sc
- Add Parquet output to the data preprocessor, with one `node_id` / `src` / `dst` column per id, a fixed-width float32
  `features` column, one column per label, and a `FixedSizeBinary` column of packed bytes for quantized features. Each
  entity directory gets a `_row_counts.json` manifest and the metadata records `parquet_uri_prefix` by @kmontemayor2-sc
- Make the sampling-loader bring-up RPC timeout configurable via `GIGL_SAMPLING_RPC_INIT_TIMEOUT_SECONDS` (workers reset
  to the 600 s steady-state timeout once initialized, and the wait for workers to initialize is bounded at 3x the
  bring-up timeout); a sampling worker dying before its init barrier now fails the job with the dead workers' ranks and
  exit codes instead of hanging by @dsaini2 in https://github.com/Snapchat/GiGL/pull/760
- Apply local patches to the pinned GraphLearn-Torch build in `install_glt.sh` (`gigl/scripts/patches/`): an exact
  bitmap distinct-count in CPU graph init replacing `at::_unique`'s ~3x transient allocation, int32 CSR column-id
  support in the CPU samplers, and shared-memory queue unpin/cleanup on teardown. `verify_glt_patches.py` gates the
  build on the patches being live in the installed wheel by @dsaini2 in https://github.com/Snapchat/GiGL/pull/761
- Replace `coo_to_csr` on the dataset's graph-build path with a memory-lean two-pass counting sort
  (`gigl/utils/csr.py`), and build each edge type's topology with a `CompactTopology` subclass so GLT's unused `arange`
  edge-id array is never allocated. Graphs with edge weights or edge features keep GLT's build. Peak conversion memory
  drops from ~7.25x one int64 edge array to ~3x by @dsaini2 in https://github.com/Snapchat/GiGL/pull/768
- `GraphTransformerEncoder` runs supported configs on CUDA on packed tokens: k-hop sequences come from a fixed-shape
  layout (`gigl/transforms/static_khop.py`) and the layers run on one `[tokens, dim]` buffer with varlen attention
  (`gigl/nn/packed_attention.py`), so there are no padding FLOPs. Supported configs use `khop` sequences with
  `hop_distance <= 4`, or `ppr` sequences with `ppr_weight`, `ppr_relation_features` and sinusoidal sequence positions;
  `anchor_only` or `anchor_neighbor_attention` readout (the default, so default-configured encoders now run packed on
  CUDA), any `relation_attention_mode` (`none`, `edge_type_bilinear`, `edge_type_hgt`), any `relation_message_mode`, and
  either value of `prioritize_hop_order`. PPR sequences come from the same builder as the padded path, so both paths see
  the same tokens and the same `ppr_is_expanded` relation filter. Attention dropout in training runs SDPA per length
  bucket (sequences sorted by length, buckets of 32/64/128/256 tokens) instead of the varlen kernel; outputs are
  returned in anchor order. Anchor-relative attributes work as token inputs and as a per-key attention bias. Pairwise
  attention biases, including the learned non-missing bias, are supported: they are built per length bucket (about a
  third of the dense grid's cells on realistic batches) and run SDPA per bucket. At inference (no gradient), per-pair
  biases run the varlen kernel once per length bucket with that bucket's bias, and a per-key-only bias runs the kernel
  without widening the head dim. An attribute other than `hop_distance`, and every pairwise attention bias, is looked up
  in its sparse CSR matrix, which reads a value back from the device and has data-dependent shapes; the PPR sequence
  builder also reads values back. Such configs, and every `ppr` config, do not whole-encoder compile and have no fixed
  host-sync count. Everything else, CPU, CUDA runs in a dtype other than float16, bfloat16 and float32, and batches
  whose k-hop candidate set is too large keep the padded path; those batches are counted and warned about on the 1st,
  2nd, 4th, ... occurrence. Both paths give the same embeddings and gradients up to float error, except that train-mode
  `dropout_rate` and `attention_dropout_rate` draws differ (same distribution). Both paths read `hop_distance` from the
  batch attribute. Without the attribute, a `khop` batch on the packed path derives it from the layout (it equals the
  directed `AddHeteroHopDistanceEncoding` with the same sampling direction), but a batch that falls back to the padded
  path raises. The relation message modes `edge_type_linear` and `edge_type_attention` aggregate per-relation messages
  over the layout's edges with a fixed number of host syncs per forward, independent of the number of relations and
  layers. With relation attention, each layer adds the per-edge relation scores to its own copy of the length-bucketed
  per-pair bias and runs SDPA per bucket; the last `anchor_only` layer adds them to the per-key bias and runs the
  kernel. The padded path's relation scoring no longer reads one host value per relation. A `khop` config now raises a
  `ValueError` at construction if its `hop_distance` embedding has `hop_distance` or fewer entries. A `ppr` batch with
  no anchors now returns an empty embedding on both the packed and padded paths instead of raising by @kmontemayor2-sc
- Fetch every node or edge type that has features with one request per partition (`FusedFeatureStore` /
  `FusedDistFeature`), whether it has raw float features, packed quantized features, or both. Types with both stores
  used to need two requests per partition. The samplers register one feature lookup per entity kind instead of up to six
  by @kmontemayor2-sc
- Speed up `DistPartitioner` edge, feature, and label partitioning: each chunk is split by destination rank with one
  stable sort instead of one boolean-mask pass per rank, and `gc.freeze()` keeps the per-chunk `gc.collect()` from
  scanning long-lived objects while it holds the GIL. Each rank receives the same items in the same order as before by
  @kmontemayor2-sc
- Extend the packed feature sidecar used by feature quantization with a lossless region for categorical id columns
  (`gigl.common.utils.feature_quantization.lossless.FeatureCodec`), including a 1-bit encoding for 0/1 columns such as
  one-hot encodings. `FeatureQuantizationMetadata` describes it after the n-bit quantized columns and
  `dequantize_torch_tensor` decodes both, so the dataset, sampler and loaders carry it without further changes by
  @kmontemayor2-sc
- Add lossless compression of node feature columns, on by default. Every column that holds only whole numbers on all
  ranks (one-hot columns, categorical ids) is stored in the packed feature sidecar as the narrowest integer encoding
  that holds its values (1 bit for 0/1 columns), inferred from the data, so sampling, RPC and the host-to-device copy
  move fewer bytes. Other columns, and any column holding a `-0.0`, stay float32, so loaders return bit-identical
  float32 batches. `build_dataset`, `build_dataset_from_task_config_uri` and Graph Store storage nodes
  (`build_storage_dataset`) all read the `GIGL_FEATURE_COMPRESSION` environment variable: unset or `auto` compresses,
  `off` keeps every column float32, and any other value raises by @kmontemayor2-sc
- Add lossless compression of main edge feature columns, like the node one and on by default. Every column that holds
  only whole numbers on all ranks is stored in the packed feature sidecar as the narrowest integer encoding that holds
  its values, and other columns stay float32, so loaders return bit-identical float32 batches. The same
  `GIGL_FEATURE_COMPRESSION` variable switches it, and the sampling-weight feature is never compressed by
  @kmontemayor2-sc
- Convert the data preprocessor's list-typed Arrow columns to numpy arrays through the new `list_column_to_numpy`
  (`gigl/src/data_preprocessor/lib/transform/arrow_utils.py`), which reads the list offsets directly instead of going
  through `pyarrow.compute`, and use it in feature quantization by @kmontemayor2-sc
- GiGL's RPC initialization goes through a vendored copy of GraphLearn-Torch's `init_rpc`
  (`gigl/distributed/utils/rpc_init.py`) that can select the TensorPipe channels. Set `GIGL_SAMPLING_RPC_CHANNELS` to a
  comma-separated list of `basic`, `mpt_uv` and `cma` without repeats (first is highest priority; the list must include
  `basic`, the channel every process can use). `basic` sends each payload over one TCP connection and has the lowest
  cost per message; `mpt_uv` splits each payload across 16 extra TCP connections, which is 2-5x faster for
  multi-megabyte payloads and about 25% slower per small message; `cma` copies the payload straight out of the sender's
  memory (same host only, needs ptrace access) and is faster than `basic` only for multi-megabyte payloads. Each value
  is described at `SAMPLING_RPC_CHANNELS_ENV` in `gigl/distributed/constants.py`. Unset, the default is `basic`
  (GraphLearn-Torch's is `mpt_uv,basic`; set `GIGL_SAMPLING_RPC_CHANNELS=mpt_uv,basic` to use it). On an 80-machine
  colocated inference workload `basic` was about 1.8x faster per batch than `mpt_uv` and used about 4x less sampler CPU.
  Use the same value on every node of a job. A bad value fails in the parent process before workers are spawned for the
  colocated sampling producer and the graph-store sampling backend, and in the process that initializes RPC (the
  `mp.spawn` child, or each loader worker at startup) for the dataset-building process and the colocated loader worker.
  The colocated loader worker, the dataset-building process, the colocated sampling producer and the graph-store
  sampling worker subprocesses honor the variable. The graph-store `init_server` and `init_client` (which accept
  `is_dynamic`) and GraphLearn-Torch's own `init_server`/`init_client` keep GraphLearn-Torch's `init_rpc` and its
  channels (`mpt_uv,basic`); they still share `basic` with every other process. A unit test hashes the upstream source
  so a GraphLearn-Torch upgrade that changes it is noticed
- Route ids to partitions with one stable sort instead of a mask and two `masked_select` calls per partition, in the
  neighbor samplers' one-hop sampling and in `FusedDistFeature` remote lookups. GraphLearn-Torch's per-partition loop
  releases and reacquires the GIL in every torch op, so with many partitions it dominates the sampler's event-loop
  thread. For integer partition books the ids and their order are the same as before, including for ids no partition
  owns, which both routings drop; negative partition ids are now dropped like the mask drops them, and float partition
  ids are no longer supported. On a 60-machine k-hop sampling job (loader only, no model) it raised throughput by about
  30% per machine. A custom `id_select` on the dataset keeps GraphLearn-Torch's mask loop. Unit tests hash the copied
  upstream `_sample_one_hop` and `_remote_selecting_get` sources so a GraphLearn-Torch upgrade that changes them is
  noticed

### Changed

- `scripts/create_dev_instance.py` creates dev VMs from the Ubuntu 24.04 Deep Learning VM image
  `common-cu129-ubuntu-2404-nvidia-580-v20261111` (glibc 2.39, CUDA 12.9, NVIDIA driver 580) instead of the Ubuntu 22.04
  CUDA 12.8 image, whose support ended on August 1, 2026. The locked `tensorflow-data-validation` 1.21 has Linux wheels
  only for glibc 2.39 and later, so `install_py_deps.sh` fails on Ubuntu 22.04 by @kmontemayor2-sc
- `DistDataset.edge_feature_info` reports the full logical width (raw plus packed columns) of an edge type that has
  packed columns, as `node_feature_info` does, instead of the width of the raw float store alone by @kmontemayor2-sc
- The data preprocessor writes Parquet by default; set the `data_preprocessor_output_format` feature flag to `tfrecord`
  to keep writing TFRecords. Configs without the GLT backend (`should_run_glt_backend`) must set it to `tfrecord`,
  because the subgraph sampler reads only TFRecords, and the config validator rejects Parquet output for them. Parquet
  output leaves `tfrecord_uri_prefix` empty in the preprocessed metadata by @kmontemayor2-sc
- A node or edge type that has features always gets `x` / `edge_attr` from the samplers, with zero columns when it has
  only quantized features. The packed `#META` keys are emitted only for types with a quantized sidecar by
  @kmontemayor2-sc
- Fetch node labels in the same fused request as the node features, so a batch makes one feature request per remote
  partition per node type instead of two; the `y` labels in batches are unchanged by @kmontemayor2-sc
- `GraphTransformerEncoder.forward` passes the batch's tensors to the new `tensors_to_graph_transformer_input` instead
  of building an internal `HeteroData`, so `torch.compile` of the whole encoder traces a `HeteroData` batch. Outputs are
  unchanged; `heterodata_to_graph_transformer_input` wraps the new function by @kmontemayor2-sc
- Sampling-worker shutdown (`DistSamplingProducer` and the Graph Store `SharedDistSamplingBackend`) waits at most one
  `MP_STATUS_CHECK_INTERVAL` in total for workers to stop, instead of one interval per worker, before terminating the
  stragglers by @kmontemayor2-sc
- The partitioners store each edge type's edge index as int32 when every node id of both endpoint types fits, halving
  its memory; `partition()` then returns an int32 `GraphPartitionData.edge_index` by @dsaini2 in
  https://github.com/Snapchat/GiGL/pull/786
- The compact CSR build keeps int32 column ids when the edge index is int32, which the patched GLT samplers read
  directly; peak conversion memory drops from ~2x one int64 edge array to ~1.5x by @dsaini2 in
  https://github.com/Snapchat/GiGL/pull/788
- Cache built GraphLearn-Torch wheels per machine (`~/.cache/gigl/glt-wheels/`, override with
  `GIGL_GLT_WHEEL_CACHE_DIR`) in `post_install.py`, keyed on the pinned commit, patch contents, build script, CPU/CUDA
  variant, torch version, python version and platform, so only the first environment on a machine compiles GLT. The
  cache logs each wheel's sha256, can be disabled with `GIGL_GLT_WHEEL_CACHE=0`, and is off in CI and as root. Ninja for
  the build now comes from the PyPI `ninja` package (`glt-build-backend` dependency group) instead of `apt` by
  @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/805
- Add `SKIP_SCALA=1` to `make install_dev_deps` to skip the Scala toolchain download, and document the git worktree
  workflow in `CLAUDE.md` by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/805
- Add a `precondition_tests` check (`tests/config_tests/glt_patches_check.py`) that the local GLT patches apply to the
  pinned `GLT_COMMIT`, so a bumped pin or edited patch fails fast instead of in an image build by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/805
- The compact CSR build counts degrees, scatters edges and sorts rows with multi-threaded numba kernels when its output
  is in memory; column ids are unchanged, and a 200M-edge build on 32 threads drops from 34 s to 4 s. Adds `numba` as a
  dependency by @dsaini2 in https://github.com/Snapchat/GiGL/pull/800
- Replace every `distutils.util.strtobool` use with `gigl.common.utils.parse.str_to_bool`, which accepts the same
  spellings and returns a `bool`, because Python 3.12 removes `distutils` by @kmontemayor2-sc
- Support the Python minors listed in `SUPPORTED_PYTHON_VERSIONS` in `gigl/dep_vars.env` (3.11 to 3.13,
  `requires-python = ">=3.11,<3.14"`), and publish `gigl-core` wheels for each by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/845
  - 3.11 stays the default, and the full CI suite runs on Python 3.11.14. Each image runs a pinned patch: 3.11.14 (the
    `.python-version` value), 3.12.14 or 3.13.15.
  - **Breaking:** Docker images and the KFP pipeline are published once per Python minor, with a `-py311`, `-py312` or
    `-py313` suffix (for example `src-cpu:<version>-py312` and `gigl-pipeline-<version>-py312.yaml`). Starting with this
    release, unsuffixed refs such as `src-cpu:<version>` are not published; update any hand-written image or pipeline
    refs. `gigl.common.constants` picks the images and pipeline for the running Python minor, because Ray and Beam
    require one Python per job.
  - The dependency stack moves to:
    - TensorFlow 2.21
    - Apache Beam 2.76.0
    - `tfx-bsl`, `tensorflow-transform` and `tensorflow-data-validation` 1.21.0
    - protobuf 6, pyarrow 25 and numpy 2 (tested)
    - TensorBoard, now a declared dependency
  - All runtime images require glibc >= 2.39 (Ubuntu 24.04), and Dataflow images are published for `linux/amd64` only.
  - The CUDA base image is `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel`, which exports the NVIDIA driver mount paths
    (`/usr/local/nvidia/lib{,64}`) on `LD_LIBRARY_PATH`; the image build asserts them with
    `scripts/smoke_test_image.py`.
- `retain_edge_ids` now defaults to `False` in `build_dataset`, `DistDataset.build`, `CompactTopology`,
  `build_csr_from_coo`, and the `build_dataset_from_task_config_uri` runtime args. The memory-lean graph build is used
  only for graphs without edge features, ids, or weights, which GiGL loaders sample with `with_edge=False`, so the 8
  bytes per edge of implicit ids are no longer stored. Callers that need per-edge ids on such graphs must pass
  `retain_edge_ids=True` by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/877
- Rename `DistDataset.node_quantized_features` / `edge_quantized_features` (and the `node_quantized_feature_partition` /
  `edge_quantized_feature_partition` constructor args) to `node_packed_features` / `edge_packed_features` (and
  `node_packed_feature_partition` / `edge_packed_feature_partition`), because the packed sidecar is not only quantized
  columns by @kmontemayor2-sc
- Under a `RangePartitionBook`, each rank's compact CSR/CSC stores only the rows of the ids it owns, so `indptr` no
  longer grows with rank id. `CompactTopology` takes a required `compressed_id_offset`, the global id of its first row.
  GiGL's distributed samplers translate global seed ids to local rows, and degree tensors, label lookups and `to_coo`
  add the offset back. Negative sampling and subgraph extraction raise on such a graph, on every rank. Graphs built with
  GLT's `init_graph` (edge ids, weights or features) and tensor partition books are unchanged by @kmontemayor2-sc
- The GLT CSR patch (`0001`) counts distinct column ids in `Graph::InitCPUGraphFromCSR` with `std::thread` chunks and an
  atomic bitmap instead of two serial passes, because the extension is built without OpenMP and ATen's `parallel_for`
  would run serially. The count is the same and stays eager. GLT must be rebuilt (base images) to pick it up by
  @kmontemayor2-sc
- `DistPartitioner` writes each machine's node features and labels into a tensor allocated once, on disk when
  `GIGL_TENSOR_SPILL_DIR` is set, instead of joining the received chunks with `torch.cat`. It fills the tensor in node
  id order rather than sorting a joined copy; with spilling on, its peak anonymous memory drops from ~2x the features to
  ~1.2x and the features stay on disk by @dsaini2 in https://github.com/Snapchat/GiGL/pull/825

### Fixed

- The `transform` extra installs on macOS arm64: `tensorflow-data-validation`, `tensorflow-metadata`,
  `tensorflow-transform` and `tfx-bsl` are no longer excluded on darwin, so `make mock_assets` no longer fails with
  `ModuleNotFoundError: tensorflow_metadata` by @kmontemayor2-sc
- The `pyg27-torch28-cpu` extra installs `pyg_lib`, `torch_cluster`, `torch_scatter`, `torch_sparse` and
  `torch_spline_conv` on macOS arm64, so PyG's `NeighborLoader` works there by @kmontemayor2-sc
- `ty` is configured with `python-platform = "linux"`, so type checking no longer reports Linux-only APIs such as
  `os.posix_fallocate` when run on macOS by @kmontemayor2-sc
- `GraphTransformerEncoder` k-hop relation attention and messages no longer use sampled edges into an anchor's last-hop
  tokens. Those edges exist only because another seed in the batch, such as an ABLP positive label, was expanded, so
  they leaked the label at train time and made embeddings depend on batch composition
- PPR relation attention and messages no longer leak a co-seeded ABLP positive's sampled edges into an anchor's
  sequence. With `sequence_construction_method="ppr"` and `include_sampled_edges`, a relation edge whose source is a
  residual top-up node the anchor never expanded (e.g. the batch's positive label) appeared as a relation in the
  anchor's sequence -- a train-time label leak and train/serve skew (the PPR analog of #795). `gigl_core` now emits a
  per-node `is_expanded` flag, threaded to a `ppr_is_expanded` PPR edge attribute, and the graph-transformer relation
  channel drops edges whose source token the anchor did not push. Always on by @mkolodner-sc in
  https://github.com/Snapchat/GiGL/pull/799
- `gigl/scripts/post_install.py` now propagates `install_glt.sh`'s exit status as its own process exit code; previously
  a failed GLT build/install exited 0 when the file was invoked directly, as image builds do by @dsaini2 in
  https://github.com/Snapchat/GiGL/pull/761

### Removed

- Remove `DistRangePartitioner`; `DistPartitioner` is now range-based, so the `partitioner_class` default of
  `build_dataset` changes from a tensor-partition-book partitioner to a range-based one. Remove the
  `should_use_range_partitioning` task-config argument, which is now ignored if set by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/912
- Remove all-to-all feature collection from the samplers; GiGL never enabled it, and the sampler no longer receives
  `use_all2all`; the sampling producers raise `ValueError` if `use_all2all` is set by @kmontemayor2-sc
- Remove `GraphBackend`, `GnnModel`, and `GraphBuilderFactory`; instantiate `PygGraphBuilder()` directly, remove the
  dataloader `graph_backend` keyword, and remove the model `graph_backend` property by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/770
- Remove the deprecated `RESOURCE_CONFIG_PATH` environment variable; use `GIGL_RESOURCE_CONFIG_URI` instead by
  @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/710

## [0.3.1] - Jun 4, 2026

### Fixed

- Pass the resource config URI to graph store networking integration test workers so they can resolve graph store
  readiness paths by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/666

## [0.3.0] - Jun 1, 2026

### Deprecations

- Deprecate `ShardStrategy` and default distributed sharding to `CONTIGUOUS` by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/582 and https://github.com/Snapchat/GiGL/pull/545
- Migrate `RESOURCE_CONFIG_PATH` to `GIGL_RESOURCE_CONFIG_URI` by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/648

### Changed

- Replace mypy with [ty](https://github.com/astral-sh/ty) for static type checking and migrate formatting to Ruff by
  @svij-sc in https://github.com/Snapchat/GiGL/pull/585 and https://github.com/Snapchat/GiGL/pull/583
- Consolidate distributed loader and sampler abstractions, including `BaseDistLoader`, `BaseDistNeighborSampler`,
  sampler factory helpers, two-phase loader initialization, and shared sampling options by @mkolodner-sc and
  @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/495, https://github.com/Snapchat/GiGL/pull/532,
  https://github.com/Snapchat/GiGL/pull/536, https://github.com/Snapchat/GiGL/pull/570,
  https://github.com/Snapchat/GiGL/pull/576, https://github.com/Snapchat/GiGL/pull/579, and
  https://github.com/Snapchat/GiGL/pull/561
- Merge `testing/` into `tests/`, migrate tests to GiGL test case utilities, and improve graph store integration test
  coverage by @kmontemayor2-sc and @svij-sc in https://github.com/Snapchat/GiGL/pull/494,
  https://github.com/Snapchat/GiGL/pull/479, https://github.com/Snapchat/GiGL/pull/480,
  https://github.com/Snapchat/GiGL/pull/515, and https://github.com/Snapchat/GiGL/pull/547

### Added

- Enable GraphStore mode across storage and compute, including GiGL-owned `DistServer`, `DistABLPLoader` GraphStore
  mode, multiple GraphStore loaders, and homogeneous and heterogeneous examples by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/476, https://github.com/Snapchat/GiGL/pull/485,
  https://github.com/Snapchat/GiGL/pull/493, https://github.com/Snapchat/GiGL/pull/514, and
  https://github.com/Snapchat/GiGL/pull/526
- Add distributed and C++-based PPR sampling, including PPR sequence generation and new GiGL wheel builds with the
  `gigl-core` C++/CUDA extension package, by @mkolodner-sc and @yliu2-sc in https://github.com/Snapchat/GiGL/pull/538,
  https://github.com/Snapchat/GiGL/pull/560, https://github.com/Snapchat/GiGL/pull/558, and
  https://github.com/Snapchat/GiGL/pull/556
- Add shared multi-channel graph store sampling backend, remote channels with pinned-memory bulk transfer, and two-phase
  sampling APIs by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/577,
  https://github.com/Snapchat/GiGL/pull/565, and https://github.com/Snapchat/GiGL/pull/578
- Add weighted sampling, positional encoding transforms, Graph Transformer encoder, degree tensor computation for
  `DistDataset`, and max-label-per-anchor support in the data splitter by @mkolodner-sc and @yliu2-sc in
  https://github.com/Snapchat/GiGL/pull/635, https://github.com/Snapchat/GiGL/pull/509,
  https://github.com/Snapchat/GiGL/pull/537, https://github.com/Snapchat/GiGL/pull/517, and
  https://github.com/Snapchat/GiGL/pull/589
- Add `CustomResourceConfig` shell-command launchers, custom launcher subprocess dispatch, and GiGL env var propagation
  for custom and Vertex AI launchers by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/625,
  https://github.com/Snapchat/GiGL/pull/626, https://github.com/Snapchat/GiGL/pull/642, and
  https://github.com/Snapchat/GiGL/pull/653
- Add Vertex AI boot disk, reservation, and Data Preprocessor timeout controls by @zfan3-sc, @kmontemayor2-sc, and
  @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/521, https://github.com/Snapchat/GiGL/pull/590, and
  https://github.com/Snapchat/GiGL/pull/524
- Add GBML config wrapper maps for node and edge type metadata, unified metadata extraction, BigQuery latest-table
  utility, and SNC example code by @svij-sc, @mkolodner-sc, and @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/643, https://github.com/Snapchat/GiGL/pull/544,
  https://github.com/Snapchat/GiGL/pull/516, and https://github.com/Snapchat/GiGL/pull/641

### Fixed

- Fix PPR sampler output edges and memory behavior by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/562,
  https://github.com/Snapchat/GiGL/pull/566, and https://github.com/Snapchat/GiGL/pull/645
- Fix dataloading of multiple labels, missing anchor-node labels, dataset factory parallel tensor loading, test dataset
  edge direction, and `PreprocessedMetadataPbWrapper` `LocalUri` kwargs by @mkolodner-sc, @kmontemayor2-sc, and @svij-sc
  in https://github.com/Snapchat/GiGL/pull/612, https://github.com/Snapchat/GiGL/pull/571,
  https://github.com/Snapchat/GiGL/pull/606, https://github.com/Snapchat/GiGL/pull/552, and
  https://github.com/Snapchat/GiGL/pull/639
- Fix launcher image selection for graph store storage pools, default `should_use_glt_backend`, C++ installation, SBT
  dependency resolution, and types-protobuf v7 `ParseDict` compatibility by @kmontemayor2-sc, @mkolodner-sc, and
  @svij-sc in https://github.com/Snapchat/GiGL/pull/615, https://github.com/Snapchat/GiGL/pull/609,
  https://github.com/Snapchat/GiGL/pull/619, https://github.com/Snapchat/GiGL/pull/631, and
  https://github.com/Snapchat/GiGL/pull/638
- Make metric exporters fall back to NoOp when initialization fails and fix seeding utility behavior by @mkolodner-sc
  and @svij-sc in https://github.com/Snapchat/GiGL/pull/550 and https://github.com/Snapchat/GiGL/pull/644

### Misc

- Add and refine agent/development guidance, including `CLAUDE.md`, `AGENTS.md`, `/all_test`, `/codex-review`, and
  `/watch-action` workflow support by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/498,
  https://github.com/Snapchat/GiGL/pull/504, https://github.com/Snapchat/GiGL/pull/543,
  https://github.com/Snapchat/GiGL/pull/508, https://github.com/Snapchat/GiGL/pull/528, and
  https://github.com/Snapchat/GiGL/pull/563
- Update graph store and in-memory SGS documentation, supervision-edge direction docs, Vertex AI Agent Platform links,
  and presubmit whitespace checks by @mkolodner-sc and @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/553,
  https://github.com/Snapchat/GiGL/pull/593, https://github.com/Snapchat/GiGL/pull/595,
  https://github.com/Snapchat/GiGL/pull/608, and https://github.com/Snapchat/GiGL/pull/607

## [0.2.0] - Jan 30, 2025

### Added

- Improved testing by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/436 and
  https://github.com/Snapchat/GiGL/pull/433
- Expose boot disk size for VAI configs by @zfan3-sc in https://github.com/Snapchat/GiGL/pull/454
- [WIP] Server/Client mode where data is stored on seperate nodes than compute nodes by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/453, https://github.com/Snapchat/GiGL/pull/445,
  https://github.com/Snapchat/GiGL/pull/458, https://github.com/Snapchat/GiGL/pull/438
- Improved examples by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/447

### Fixed

- Process staggering logic to smooth out memory spikes by @zfan3-sc in https://github.com/Snapchat/GiGL/pull/451
- API doc generation by @svij-sc in https://github.com/Snapchat/GiGL/pull/465
- Make release whl installable by @svij-sc in https://github.com/Snapchat/GiGL/pull/455,
  https://github.com/Snapchat/GiGL/pull/449, https://github.com/Snapchat/GiGL/pull/464

### New Contributors

@zfan3-sc

## [0.1.0] - Dec 18, 2025

### Deprecations

- Update deps / python to latest supported version - use [UV](https://docs.astral.sh/uv/) for dep management by @svij-sc
  in https://github.com/Snapchat/GiGL/pull/414
  - **tl;dr** You will need to remove your old conda environments `conda remove --name gnn --all -y`, run
    `make install_dev_deps` from inside GiGL directory. Following you will need to do `uv run python -m ...` or
    `uv run black` (same with all other python tools i.e. `mypy`) instead of calling `python -m ...` or `black`
    directly.
  - We eliminate the need for using pip to manage/install deps; we also eliminate the need to maintain different
    requirements files, there is just one now `uv.lock`
  - **Deprecation:** As a result of this change, we have deprecated use of host managed python environments and we let
    `uv` manage the virtual env. Consequentially, we don't need to support `make` targets like `initialize_environment`,
    `generate_..._requirements`, etc. have been removed.

### Changed

- Update Vuln reporting process. by @svij-sc in https://github.com/Snapchat/GiGL/pull/272
- Update splitter names to have `Dist` prefix by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/378
- Update resource config wrapper / validation check to support graph store mode by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/383
- Remove GLT imports from our example code by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/389

### Added

- Enforce exported config is to GCS. by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/243
- Include script folder in the workbench image by @svij-sc in https://github.com/Snapchat/GiGL/pull/255
- Support / as an overload on Uri, like Pathlib by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/224
- Add `/help` command. by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/267
- Add HashedNodeSplitter by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/273
- Add ability to load, partition, and separate node labels with features by @mkolodner-sc in
  https://github.com/Snapchat/GiGL/pull/276
- Add KGE constants by @nshah171 in https://github.com/Snapchat/GiGL/pull/239
- Add some 'shared' KGE utils by @nshah171 in https://github.com/Snapchat/GiGL/pull/233
- Allow users to specifcy no accelerators when creating dev box by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/287
- Add custom datetime resolvers by @svij-sc in https://github.com/Snapchat/GiGL/pull/279
- Add experimental parsing libs to parse KGE configs by @nshah171 in https://github.com/Snapchat/GiGL/pull/235
- Use clamp with bincount approach by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/281
- Support GCP region override for vertex ai jobs by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/294
- Enable adding labels to VAI pipelines by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/300
- Enable Node Classification in Dataset and Dataloaders by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/283
- disable nb e2e tests on merge by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/308
- Add ability to resolve any yaml --> dataclass using utility + introduce ${git_hash:} resolver by @svij-sc in
  https://github.com/Snapchat/GiGL/pull/307
- e2e tests on python by @svij-sc in https://github.com/Snapchat/GiGL/pull/301
- Node Label Tech Debt \[1/2\]: TFRecord DataLoader returns labels separately by @mkolodner-sc in
  https://github.com/Snapchat/GiGL/pull/304
- Add google_cloud_pipeline_components package by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/324
- Migrate DistDataset to it's own file by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/309
- shutdown example inference loaders by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/326
- [KGE] Add core KGE modeling code by @nshah-sc in https://github.com/Snapchat/GiGL/pull/293
- Throw error in partitioner for re-registering by @swong3-sc in https://github.com/Snapchat/GiGL/pull/325
- Shard nodes before selecting labels in ABLPLoader by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/328
- Set cuda devices for example loops by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/329
- Create dist_ablp_neighborloader_test by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/332
- Add label_edge_type_to_message_passing_edge_type by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/333
- Unify handling of partitioning with no edge features by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/334
- Add assert_labels to check the expected label tensor is correct by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/335
- Bump GLT Version and add tests for fanning out around isolated nodes by @mkolodner-sc in
  https://github.com/Snapchat/GiGL/pull/280
- Simplify Dataset `build` function by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/315
- [KGE] add edge_dataset creation utils by @nshah-sc in https://github.com/Snapchat/GiGL/pull/323
- Allow users to be alerted when pipelines finish by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/320
- Add VertexAiGraphStoreConfig to support separate graph and compute clusters by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/337
- Add longer timeout to v1 trainer by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/348
- Allow users to specify custom master nodes for networking utils by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/339
- [KGE] Add checkpointing utils by @nshah-sc in https://github.com/Snapchat/GiGL/pull/342
- Add FeatureFlag for not populating embedding field by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/352
- Shard Data Preprocessor Enumeration by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/344
- Support multiple supervision edge types in ABLP Loader by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/336
- Locking Deps for Release by @svij-sc in https://github.com/Snapchat/GiGL/pull/322
- Add `VertexAIService.launch_graph_store_job` by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/350
- Add `get_cluster_spec` to get cluster spec on VAI by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/358
- LightGCN for homogenous graphs by @swong3-sc in https://github.com/Snapchat/GiGL/pull/338
- Add Prediction Exporter by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/366
- migrate gigl.module -> gigl.nn by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/359
- Properly set VAI env vars by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/373
- Add get_graph_store_info to determine "Graph cluster" info from environment by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/355
- support setting scheduling_strategy by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/371
- Add BqUtils.copy_table to enable (more efficient?) table copies by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/377
- Add Distributed Model Parallel Tests for models_test.py by @swong3-sc in https://github.com/Snapchat/GiGL/pull/363
- Manually log VAI pipeline runs by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/384
- Gowalla BigQuery loader script by @swong3-sc in https://github.com/Snapchat/GiGL/pull/381
- Add `compute_cluster_local_world_size` to `VertexAiGraphStoreConfig` and `GraphStoreInfo` by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/380
- Add `create_test_process_group` and swap Loader tests away from DistContext by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/376
- Break up unit tests into separate runners for python and scala by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/361
- Add types to SortedDict and add tests by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/391
- Add remote_dataset for graph store mode by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/386

### Fixed

- Allow installs from non-GiGL root by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/270
- Fix BQ Query by @svij-sc in https://github.com/Snapchat/GiGL/pull/263
- Fix cost association for glt/trainer by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/290
- Fail early if invalid Node IDs are found prior partitioning by @mkolodner-sc in
  https://github.com/Snapchat/GiGL/pull/284
- Fix Cursor Rule Resolution by @svij-sc in https://github.com/Snapchat/GiGL/pull/312
- Fix -- Remove sort of feature keys from preprocessed metadata `FeatureSpecDict` by @mkolodner-sc in
  https://github.com/Snapchat/GiGL/pull/306
- Fix small issue with train/testing examples by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/331

### Misc

- Update TFRecordDataLoader TODO by @mkolodner-sc in https://github.com/Snapchat/GiGL/pull/269
- Update Vuln reporting process. by @svij-sc in https://github.com/Snapchat/GiGL/pull/272
- Update comment to reflect code by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/278
- Update default image used in create_dev_instance script by @svij-sc in https://github.com/Snapchat/GiGL/pull/295
- nit: update error msg - unsupported image by @svij-sc in https://github.com/Snapchat/GiGL/pull/302
- Update Instructions - GiGL wheel is public by @svij-sc in https://github.com/Snapchat/GiGL/pull/349
- make README prettier by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/241
- Update Tut Readme w/ hook and presenter information by @svij-sc in https://github.com/Snapchat/GiGL/pull/254
- More detailed Toy Example by @svij-sc in https://github.com/Snapchat/GiGL/pull/260
- format md by @svij-sc in https://github.com/Snapchat/GiGL/pull/261
- Try Adding cursor rules for python dev. by @svij-sc in https://github.com/Snapchat/GiGL/pull/282
- Add new code owners by @svij-sc in https://github.com/Snapchat/GiGL/pull/286
- Actually use test file pattern by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/356
- Fossa Analyze show logs by @svij-sc in https://github.com/Snapchat/GiGL/pull/357
- Add NGCF to license by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/382
- Bump unit test and integration test timeout :( by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/375
- Fix spelling error in export_test by @swong3-sc in https://github.com/Snapchat/GiGL/pull/321
- Swap back to using docker build from scripts/ by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/256
- Prettify the graph visualizations by @svij-sc in https://github.com/Snapchat/GiGL/pull/238
- Tutorial assets by @yliu2-sc in https://github.com/Snapchat/GiGL/pull/265
- Use `typing.Dict` for Beam type annotations. by @kmontemayor2-sc in https://github.com/Snapchat/GiGL/pull/275
- Lock pip-compile version + follow up (#279 ) regen reqs / images by @svij-sc in
  https://github.com/Snapchat/GiGL/pull/289
- [KGE] Add hydra conf yamls by @nshah-sc in https://github.com/Snapchat/GiGL/pull/292
- Revert "Use `typing.Dict` for Beam type annotations. (#275)" by @kmontemayor2-sc in
  https://github.com/Snapchat/GiGL/pull/327

### New Contributors

- @nshah171, @swong3-sc
