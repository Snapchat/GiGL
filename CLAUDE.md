# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Coordination With AGENTS.md

- CLAUDE.md is the canonical source of truth for project context, architecture intent, and workflow conventions.
- AGENTS.md should direct agents to read CLAUDE.md and discover/use skills under `.claude/skills`.

## Custom Agents

- At the start of each session, discover repository-local custom agents in `.claude/agents/` and read the agent(s)
  relevant to the task before using them. Coding agents must follow these as repository guidance.
- Before opening a PR or requesting code review, invoke the `setup-pr` agent in `.claude/agents/setup-pr.md`.

## Project Overview

GiGL (GIgantic Graph Learning) is an open-source library for training and inference of Graph Neural Networks at
billion-scale. It supports node classification, link prediction, and both supervised and unsupervised learning. Python
3.11–3.13; images are published for every supported minor, and 3.11 is the default (the full CI suite runs on it, and so
does a Cloud Build job with no `python_version`). `uv` for package management.

## Common Commands

```bash
# Setup
make install_dev_deps              # Full dev setup (gcloud auth, uv, pre-commit)

# Testing
make unit_test_py                                    # All Python unit tests (includes type_check)
# NOTE: PY_TEST_FILES should *only* be the filename, *not* the full path.
# e.g. if you want to test `tests/unit/common/foo_test.py` then you should run `make unit_test_py PY_TEST_FILES="foo_test.py"
make unit_test_py PY_TEST_FILES="specific_test.py"   # Single test file
make integration_test PY_TEST_FILES="specific_test.py"  # Integration (run one at a time, slow; builds a fresh src-cpu image from current source so Vertex-AI-launching tests run against current code)
make integration_tests_spark                         # Spark integration tests (Subgraph Sampler, Split Generator); needs Scala toolchain

# Formatting & Linting
make format              # Auto-fix Python, Scala, Markdown
make format_py           # Auto-fix Python only
make format_scala        # Auto-fix Scala only
make format_md           # Auto-fix Markdown only
make check_format        # Check without fixing
make type_check          # ty static type checking

# Build
make compile_protos      # Regenerate protobuf code after .proto changes
make build_docs          # Sphinx documentation
```

## Architecture

### Pipeline Components (`gigl/src/`)

GiGL runs as a multi-stage pipeline. Each stage is a standalone runnable module:

1. **ConfigPopulator** (`config_populator/`) - Deserializes YAML task configs into protobuf
2. **DataPreprocessor** (`data_preprocessor/`) - Preprocesses raw graph data
3. **SplitGenerator** (`split_generator/`) - Creates train/val/test splits - Deprecated, do not consider for planning
   unless explicitly asked.
4. **SubgraphSampler** (`subgraph_sampler/`) - Samples subgraphs for training - Deprecated, do not consider for planning
   unless explicitly asked.
5. **Trainer** (`training/`) - V1 trainer and V2 GLT trainer
6. **Inferencer** (`inference/`) - Model inference
7. **PostProcessor** (`post_process/`) - Post-processing results

### Distributed Training (`gigl/distributed/`)

GiGL extends GraphLearn-for-PyTorch (GLT) for distributed GNN training. Key class hierarchy:

- **`DistDataset`** (extends `graphlearn_torch.distributed.DistDataset`) - Core data container adding link prediction
  labels, split metadata, and feature info
- **`DistNeighborLoader`** (extends GLT `DistLoader`) - Standard node-based sampling loader
- **`DistABLPLoader`** (extends GLT `DistLoader`) - Anchor-Based Link Prediction sampling loader
- **`BaseGiGLSampler`** (extends GLT `DistNeighborSampler`) - Base class with shared input preparation (ABLP support)
- **`DistNeighborSampler`** (extends `BaseGiGLSampler`) - K-hop neighbor sampling with ABLP support
- **`DistPPRNeighborSampler`** (extends `BaseGiGLSampler`) - PPR-based neighbor sampling with ABLP support

**Two deployment modes:**

- **Colocated**: Data and compute on same nodes. Each rank has a local partition of the graph/features.
- **Graph Store**: Separate storage and compute clusters. Storage nodes run `DistServer`, compute nodes use
  `RemoteDistDataset` via RPC. Scales to 100+ nodes using sequential per-node initialization to avoid GLT's
  ThreadPoolExecutor bottleneck.

**Data flow:**

```
dataset_factory.build_dataset()  →  DistDataset (partitioned via DistPartitioner)
    → DistNeighborLoader / DistABLPLoader  →  sampled subgraph batches (Data/HeteroData)
        → Model training loop
```

**Key files:**

- `dist_dataset.py` - Core dataset structure with IPC serialization
- `distributed_neighborloader.py` - DistNeighborLoader (both modes)
- `dist_ablp_neighborloader.py` - DistABLPLoader (both modes)
- `base_sampler.py` - BaseGiGLSampler with shared ABLP input preparation
- `dist_neighbor_sampler.py` - K-hop neighbor sampling (DistNeighborSampler)
- `dist_ppr_sampler.py` - PPR-based neighbor sampling (DistPPRNeighborSampler)
- `dataset_factory.py` - Dataset building and partitioning orchestration
- `graph_store/dist_server.py` - Storage server for Graph Store mode
- `graph_store/remote_dist_dataset.py` - Client-side dataset proxy
- `graph_store/compute.py` - RPC utilities (`request_server`, `async_request_server`)
- `utils/neighborloader.py` - `SamplingClusterSetup` enum, `DatasetSchema`

**Graph types:** Supports homogeneous, heterogeneous, and "labeled homogeneous" (heterogeneous with one default node
type + label edge types, treated as homogeneous for sampling).

### Other Key Packages

- **`gigl/common/`** - Shared utilities: `Uri` types (GcsUri, HttpUri, LocalUri), `Logger`, services, metrics
- **`gigl/orchestration/`** - Kubeflow pipeline compilation and local orchestration
- **`gigl/nn/`** - Neural network modules
- **`gigl/src/common/types/pb_wrappers/`** - Protobuf wrapper classes
- **`gigl/src/mocking/`** - Dataset asset mocking for tests

### Scala Components (Legacy)

Two Scala projects under `scala/` and `scala_spark35/`, built with SBT. These are legacy and not the focus of active
development.

### Configuration

- Task configs: YAML files defining the GNN pipeline (examples in `examples/`)
- Resource configs: YAML files for GCP resources (e.g., `deployment/configs/`)
- Test resource config: `deployment/configs/unittest_resource_config.yaml`

## Coding Standards

### Naming and Clarity

- Use explicit, unabbreviated variable names. When in doubt, spell it out. Shortened names are OK only for universally
  understood abbreviations (`i`, `e`, `url`, `id`, `config`) or to avoid shadowing.
- Use OOP for model architectures, functional style for data transforms/pipelines.
- Re-use and refactor existing code as a priority instead of implementing new code.

### Comprehensions and Ternaries

Use a comprehension or ternary only when it fits on one line and is easy to read. Use a plain `for` loop or `if`/`else`
block instead when the expression:

- Wraps across lines.
- Is nested (a comprehension inside a comprehension, or a ternary inside a ternary).
- Has complex logic in the element or the condition.

### Fail Fast on Invalid State

- Use `dict[key]` (bracket access) when the key **must** exist. Only use `.get(key, default)` when absence is a valid,
  expected case with a meaningful default.
- Validate preconditions at function entry. Raise explicit exceptions rather than silently continuing with bad data.

### Type Annotations

- Always use type annotations for function parameters and return values.
- Prefer native types (`dict[str, str]`, `list[int]`) over `typing.Dict`, `typing.List`.
- Use `Final` for constants. Use `@dataclass(frozen=True)` for immutable data containers when named fields and a stable
  shape add real clarity; do not introduce a dataclass for tiny internal-only plumbing.
- Always annotate empty containers: `names: list[str] = []` not `names = []`.
- A Shape Contract is a runtime-checkable Jaxtyping dtype and shape annotation at a stable API boundary.
- Use Jaxtyping annotations for tensors crossing loader or sampler boundaries, public model `forward` or `decode`
  methods, and loss interfaces. Do not add them to internal tensor operations, dynamic PyG or TorchRec keyed containers,
  or low-level message-passing operations unless they clarify a stable boundary.
- Use an exact dtype such as `Int64`, `Int32`, `Float32`, or `UInt8` only when the boundary guarantees it. Keep `Float`
  for model and loss boundaries that intentionally support mixed precision.
- Reuse axis names when dimensions must match across annotations. Use `_name` when a dimension must not bind to another
  annotation, `_` when its meaning is unknown, and `#name` when size `1` is valid because the dimension supports PyTorch
  broadcasting. Use numeric dimensions only when the size is guaranteed. Use `...` or `*name` only when variable rank is
  part of the boundary contract. Use `{expression}` for an exact dimension derived from a runtime argument or instance
  configuration only when it adds a useful boundary contract. Whitespace separates axes; do not add leading or trailing
  whitespace.
- Unit, integration, and end-to-end test launchers install runtime Shape Contract checking before test discovery.
  Typeguard checks every shape-bearing tensor value in annotated containers in `gigl` and `examples` when a contracted
  call executes. Arguments are checked before execution and returns afterwards; an uncaught `jaxtyping.TypeCheckError`
  fails the test command.

### Environment Variables

- Define environment variables read by `gigl/distributed/` code in `gigl/distributed/constants.py` as `Final[str]`
  constants. Document each one in a comment above it: what it controls, its allowed values, its default, and whether it
  must be identical on every node of a job.

### Docstrings

Add Google-style docstrings for all public functions and methods. Include: one-line summary, optional details, Example
with `>>>` for doctests, Args, Returns, and Raises. Docstrings should be Sphinx-compatible.

Separate independent statements in docstrings with blank lines. Each distinct idea (purpose, preconditions, side
effects, caveats) should be its own line. For example:

```python
# Bad
"""Computes the foo property of the baz object. Requires baz to be fooable."""

# Good
"""Computes the foo property of the baz object.
Requires baz to be fooable.
"""
```

### Logging

```python
from gigl.common.logger import Logger
logger = Logger()
```

### Protocol Buffers

- Proto definitions: `proto/snapchat/research/gbml/`. Import types from `snapchat.research.gbml`.
- Use wrapper classes for protobuf operations:
  - `GbmlConfigPbWrapper` for `gbml_config_pb2.GbmlConfig` (task config / template task config)
  - `GiglResourceConfigWrapper` for `gigl_resource_config_pb2.GiglResourceConfig`
- Deserialize protos into wrapper objects or explicit data classes **as early as possible** in entry-point files
  (ConfigPopulator, DataPreprocessor, SubgraphSampler, SplitGenerator, Trainer, Inferencer). Downstream code called by
  these entry points should NOT receive `GbmlConfigPbWrapper` or `GiglResourceConfigWrapper` directly.

### Performance

- Use generators for large data processing.
- Use `concurrent.futures.ProcessPoolExecutor` for CPU-bound parallel tasks.
- Use GiGL's timeout utilities: `from gigl.src.common.utils.timeout import timeout`
- Be mindful of memory in distributed settings. Delete intermediate tensors and call `gc.collect()` to prevent OOM.

### `__init__.py` Files

Define a minimal, consistent public API. Only expose stable, user-facing classes/functions through `__all__`. Keep
helpers/internal logic in private modules.

### C++

C++ code in `gigl-core/` follows `docs/cpp_style_guide.md`. Read it before writing or reviewing C++, and run the format
and lint commands it lists (`make format_cpp`, `make check_format_cpp`, `make check_lint_cpp`).

## Testing Conventions

### Base Class

Use `tests.test_assets.test_case.TestCase` as the base class, **NOT** `unittest.TestCase`.

### Test Organization

- **Unit tests**: `tests/unit/` - Fast, isolated tests
- **Integration tests**: `tests/integration/` - Component interaction tests, require cloud resources. Some tests launch
  real Vertex AI jobs. `make integration_test` builds a fresh `src-cpu` image from current source and points those tests
  at it (via `GIGL_CPU_DOCKER_URI`), so worker-side source changes are caught on the PR rather than only after a
  release.
- **Spark integration tests**: `tests/integration_tests_spark/` - Tests for the legacy Subgraph Sampler and Split
  Generator. Run with `make integration_tests_spark`. Optional in CI: the merge queue runs them but they are not a
  required check, and the PR comment command is `/spark_integration_tests`.
- **E2E tests**: Defined in `tests/e2e_tests/e2e_tests.yaml`
- **Test assets**: `tests/test_assets/` (configs in `configs/`, test graphs in `small_graph/`)

### Test Structure

```python
from tests.test_assets.test_case import TestCase

class TestMyComponent(TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Shared resources across tests
        ...

    def setUp(self) -> None:
        # Per-test setup
        ...

    def tearDown(self) -> None:
        # Per-test cleanup
        ...
```

### Error Testing

- Test error cases with `self.assertRaises`.
- Avoid asserting on exact error message strings **unless** the message is load-bearing: disambiguating multiple error
  paths in the same function, or structured error reporting used downstream.

### Mocking

Mock external services using `unittest.mock` (`Mock`, `patch`, `MagicMock`). Create minimal test configs in
`tests/test_assets/configs/`.

### Fixing Broken Tests

Before changing a broken test, understand both the intent of the test and what caused the breakage. The correct fix
depends on context:

- **Update expected values** when the production code changed intentionally and the test's old expectations are now
  stale (e.g., a function's output format changed by design).
- **Update the testing strategy** when the test was testing the wrong thing, or the code change reveals that the test's
  approach no longer makes sense (e.g., mocking internals that were refactored away).
- **Fix the production code** when the test is correct and the breakage reveals an actual bug.
- **Fix test infrastructure** when the failure is in setup, fixtures, mocks, or environment configuration rather than in
  the code under test (e.g., a mock that no longer matches the interface it doubles, or a missing cloud resource).

Do not blindly make tests pass. Read the test, read the diff that broke it, and choose the appropriate fix.

## Worktrees

When directed to work with worktrees, create them under `.worktrees/` (gitignored):

```bash
git worktree add .worktrees/<name> -b <user>/<name> main
cd .worktrees/<name>
make install_dev_deps SKIP_SCALA=1   # each worktree needs its own .venv — never run `uv sync` directly
```

`SKIP_SCALA=1` skips downloading the Spark/sbt toolchain, which only the legacy Scala components need; drop it if the
work touches `scala/` or `scala_spark35/`. GraphLearn-for-PyTorch wheels are cached per machine under
`~/.cache/gigl/glt-wheels/` (override with `GIGL_GLT_WHEEL_CACHE_DIR`), so after the first environment on a machine
`install_dev_deps` installs the cached wheel instead of recompiling. Set `GIGL_GLT_WHEEL_CACHE=0` to disable the cache;
it is off automatically when `CI` is set or when running as root. Every hit, miss and publish logs the wheel's sha256.

Cleanup: `git worktree remove .worktrees/<name>`.

## Plan Documents

Plan documents live in `docs/plans/` and must be date-prefixed using the format `YYYYMMDD-<short-description>.md` (e.g.,
`20260324-add-foo-factory.md`). Use today's date at the time of creation.

Ground every claim in a plan with a concrete reference: file paths with line numbers (e.g., `foo.py:42`), API
signatures, log output, or test results. Do not assert that code behaves a certain way without pointing to the evidence.
If a plan references a function, class, or config value, include where it is defined so readers can verify.

## Communicating With the User

In text the user reads (replies, summaries, plans, PR descriptions), do not refer to items by labels you invented, such
as "B11", "c2", or "option 3". Use a short descriptive name instead, such as "full-scale test (experiment)" or "small
test (model only)".

Short labels are fine in your own reasoning, scratch files, and prompts to subagents. Translate them to descriptive
names only when you write to the user.

Also define jargon and give context for numbers. For example, do not write only "5-10ms speedup". Write "5-10ms faster
per batch (about 3% of the 300ms batch time)".

## Additional instructions

- For a pre-submit checklist and formatting see .claude/formatting.md

- For general development and branch naming conventions see .claude/development.md

- When migrating code, make sure to migrate any doc comments or diagrams over to the new code.
