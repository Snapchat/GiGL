"""Differential test: the TCP feature fetch must give the same collated batch as the torch RPC feature fetch.

Every case samples once and hands the same sampler output to the ``_collate_fn`` of two samplers of partition 0: one
that reads remote feature rows from the other partitions' native servers over loopback TCP, and one that reads them
through the ``FusedDistFeature`` RPC path. Sampling randomness cannot hide or fake a difference, because both collations
see one output. The messages must have the same keys, and every tensor the same dtype, shape and values.

Everything runs in one process, so no case starts a loader or a sampling worker:

- The sampler output comes from a real sampler (k-hop, PPR or the native-neighbor-fetch PPR sampler) over the same graph
  held in one partition, so that sampling needs no remote partition. Node and edge ids are global, so the output is
  valid for any partitioning of the graph.
- The features come from the featured test partitions of the graph, built once per class: the TCP side reads the
  servers of the other partitions, and ``in_process_feature_rpc`` plays the RPC replies of those partitions.

Each node type is split into id ranges at different ids, and every table row is distinct per type and id, so a row
fetched from the wrong place shows up as a difference.
"""

import asyncio
import copy
from dataclasses import dataclass
from typing import Any, Callable, Final, Literal, Union

import torch
from absl.testing import absltest
from graphlearn_torch.sampler import NodeSamplerInput
from graphlearn_torch.typing import as_str
from graphlearn_torch.utils import reverse_edge_type
from parameterized import param, parameterized

from gigl.distributed.base_sampler import BaseDistNeighborSampler
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.dist_neighbor_sampler import DistNeighborSampler
from gigl.distributed.dist_ppr_sampler import DistPPRNeighborSampler
from gigl.distributed.native_fetch_ppr_sampler import NativeFetchDistPPRNeighborSampler
from gigl.distributed.native_neighbor_server import (
    start_native_neighbor_server,
    stop_native_neighbor_server,
)
from gigl.distributed.sampler import (
    EDGE_PACKED_FEATURES_METADATA_KEY,
    NODE_PACKED_FEATURES_METADATA_KEY,
    ABLPNodeSamplerInput,
)
from gigl.distributed.utils.fused_feature import CachedFeatureRows
from gigl.src.common.types.graph_data import NodeType
from gigl.types.graph import (
    DEFAULT_HOMOGENEOUS_EDGE_TYPE,
    DEFAULT_HOMOGENEOUS_NODE_TYPE,
    message_passing_to_negative_label,
    message_passing_to_positive_label,
)
from gigl.utils.data_splitters import PADDING_NODE
from tests.test_assets.distributed.feature_fetch_sampler import (
    FusedFeatures,
    build_fused_features,
    build_tcp_feature_client,
    collating_sampler,
    fused_stores,
    in_process_feature_rpc,
    recorded_feature_fetches,
)
from tests.test_assets.distributed.multi_partition_graph import (
    ITEM,
    NUM_NODES,
    USER,
    USER_BUYS_ITEM,
    build_featured_partition,
    expected_feature_tables,
    init_in_process_rpc,
    node_owners,
    total_degree_tensors,
)
from tests.test_assets.test_case import TestCase
from tests.unit.distributed.native_fetch_differential_test import (
    assert_sample_messages_equal,
)

_Kind = Literal["heterogeneous", "homogeneous", "labeled_homogeneous"]
_EdgeDirection = Literal["in", "out"]
_SamplerName = Literal["khop", "ppr", "native_ppr"]
_WAIT_SECONDS: Final[float] = 20.0
_NUM_NEIGHBORS: Final[int] = 5
_NUM_HOPS: Final[int] = 2
# Above every degree of the test graphs, so that PPR keeps every neighbor.
_NEIGHBOR_LIMIT_ABOVE_EVERY_DEGREE: Final[int] = 100


@dataclass(frozen=True)
class _DatasetSpec:
    """A graph with features, split into ``world_size`` partitions."""

    kind: _Kind
    world_size: int
    edge_dir: _EdgeDirection = "out"
    raw_dtype: torch.dtype = torch.float32
    node_label_columns: int = 1


# The featured datasets, each built once for the class.
_DATASETS: Final[dict[str, _DatasetSpec]] = {
    "heterogeneous_out": _DatasetSpec("heterogeneous", 2),
    "heterogeneous_in": _DatasetSpec("heterogeneous", 2, edge_dir="in"),
    "heterogeneous_3_partitions": _DatasetSpec("heterogeneous", 3),
    "homogeneous": _DatasetSpec("homogeneous", 2),
    "labeled_homogeneous": _DatasetSpec("labeled_homogeneous", 2),
    "float16_two_label_columns": _DatasetSpec(
        "heterogeneous", 2, raw_dtype=torch.float16, node_label_columns=2
    ),
}


def _users(*ids: int) -> NodeSamplerInput:
    return NodeSamplerInput(node=torch.tensor(list(ids)), input_type=USER)


def _users_0_1_5() -> NodeSamplerInput:
    return _users(0, 1, 5)


def _users_0_3_7() -> NodeSamplerInput:
    return _users(0, 3, 7)


def _isolated_user() -> NodeSamplerInput:
    return _users(8)


def _homogeneous_seeds() -> NodeSamplerInput:
    return NodeSamplerInput(node=torch.tensor([0, 1, 5]), input_type=None)


def _heterogeneous_anchors() -> NodeSamplerInput:
    return ABLPNodeSamplerInput(
        node=torch.tensor([0, 2]),
        input_type=USER,
        positive_label_by_edge_types={
            message_passing_to_positive_label(USER_BUYS_ITEM): torch.tensor(
                [[1, PADDING_NODE], [3, 5]]
            )
        },
        negative_label_by_edge_types={},
    )


def _labeled_homogeneous_anchors() -> NodeSamplerInput:
    return ABLPNodeSamplerInput(
        node=torch.tensor([0, 3]),
        input_type=DEFAULT_HOMOGENEOUS_NODE_TYPE,
        positive_label_by_edge_types={
            message_passing_to_positive_label(
                DEFAULT_HOMOGENEOUS_EDGE_TYPE
            ): torch.tensor([[1], [4]])
        },
        negative_label_by_edge_types={
            message_passing_to_negative_label(
                DEFAULT_HOMOGENEOUS_EDGE_TYPE
            ): torch.tensor([[4], [7]])
        },
    )


@dataclass(frozen=True)
class _Case:
    """One differential case.

    Attributes:
        dataset: The key of the featured dataset in ``_DATASETS``.
        sampler: Which sampler produces the output.
        build_inputs: The seeds.
        expected_keys: Keys that the message must have, so that a comparison of empty messages cannot pass.
        absent_keys: Keys that the message must not have.
        has_edge_features: Whether the message must have edge features, from the sampled edges' ids.
        collect_features: The samplers' ``collect_features``.
        with_edge: The samplers' ``with_edge``.
        include_sampled_edges: PPR only: whether the output has the sampled edges.
        local_only: Whether every requested row is on the client's partition, so that no row crosses partitions.
        client_partitions: The partitions that collate the output, one test each. A partition other than 0 reads its
            rows with the id offset of its own ranges and has partition 0 as a peer.
    """

    dataset: str
    sampler: _SamplerName
    build_inputs: Callable[[], NodeSamplerInput]
    expected_keys: tuple[str, ...] = ()
    absent_keys: tuple[str, ...] = ()
    has_edge_features: bool = False
    collect_features: bool = True
    with_edge: bool = True
    include_sampled_edges: bool = False
    local_only: bool = False
    client_partitions: tuple[int, ...] = (0,)


_NODE_PACKED: Final[str] = f"#META.{NODE_PACKED_FEATURES_METADATA_KEY}"
_EDGE_PACKED: Final[str] = f"#META.{EDGE_PACKED_FEATURES_METADATA_KEY}"
_HETEROGENEOUS_NODE_KEYS: Final[tuple[str, ...]] = (
    "user.nfeats",
    "user.nlabels",
    "item.nfeats",
    f"{_NODE_PACKED}.user",
)

# The tag type has packed bytes only, so its message has an empty raw matrix and a packed sidecar.
_HETEROGENEOUS_OUT_KEYS: Final[tuple[str, ...]] = _HETEROGENEOUS_NODE_KEYS + (
    "tag.nfeats",
    f"{_NODE_PACKED}.tag",
)

_CASES: Final[dict[str, _Case]] = {
    "khop_heterogeneous_out": _Case(
        "heterogeneous_out",
        "khop",
        _users_0_1_5,
        _HETEROGENEOUS_OUT_KEYS,
        has_edge_features=True,
    ),
    "ppr_heterogeneous_3_partitions": _Case(
        "heterogeneous_3_partitions",
        "ppr",
        _users_0_3_7,
        _HETEROGENEOUS_OUT_KEYS,
        has_edge_features=True,
        include_sampled_edges=True,
        client_partitions=(0, 1, 2),
    ),
    "khop_heterogeneous_in": _Case(
        "heterogeneous_in",
        "khop",
        _users_0_1_5,
        _HETEROGENEOUS_NODE_KEYS,
        has_edge_features=True,
    ),
    "khop_heterogeneous_3_partitions": _Case(
        "heterogeneous_3_partitions",
        "khop",
        _users_0_1_5,
        _HETEROGENEOUS_OUT_KEYS,
        has_edge_features=True,
        client_partitions=(0, 1, 2),
    ),
    "khop_homogeneous": _Case(
        "homogeneous",
        "khop",
        _homogeneous_seeds,
        ("nfeats", "nlabels", "efeats"),
        has_edge_features=True,
    ),
    "khop_labeled_homogeneous_ablp": _Case(
        "labeled_homogeneous",
        "khop",
        _labeled_homogeneous_anchors,
        (
            f"{DEFAULT_HOMOGENEOUS_NODE_TYPE}.nfeats",
            f"{DEFAULT_HOMOGENEOUS_NODE_TYPE}.nlabels",
        ),
    ),
    "ppr_heterogeneous": _Case(
        "heterogeneous_out",
        "ppr",
        _users_0_1_5,
        _HETEROGENEOUS_NODE_KEYS,
        has_edge_features=True,
        include_sampled_edges=True,
    ),
    "ppr_heterogeneous_in": _Case(
        "heterogeneous_in",
        "ppr",
        _users_0_1_5,
        _HETEROGENEOUS_NODE_KEYS,
        has_edge_features=True,
        include_sampled_edges=True,
    ),
    "ppr_homogeneous": _Case(
        "homogeneous",
        "ppr",
        _homogeneous_seeds,
        ("nfeats", "nlabels"),
        has_edge_features=True,
    ),
    "ppr_labeled_homogeneous_ablp": _Case(
        "labeled_homogeneous",
        "ppr",
        _labeled_homogeneous_anchors,
        (
            f"{DEFAULT_HOMOGENEOUS_NODE_TYPE}.nfeats",
            f"{DEFAULT_HOMOGENEOUS_NODE_TYPE}.nlabels",
        ),
    ),
    "ablp_heterogeneous": _Case(
        "heterogeneous_out",
        "khop",
        _heterogeneous_anchors,
        _HETEROGENEOUS_OUT_KEYS,
        has_edge_features=True,
    ),
    "multi_column_labels_and_float16_raw_features": _Case(
        "float16_two_label_columns",
        "khop",
        _users_0_1_5,
        _HETEROGENEOUS_OUT_KEYS,
        has_edge_features=True,
    ),
    "labels_only_without_collect_features": _Case(
        "heterogeneous_out",
        "khop",
        _users_0_1_5,
        ("user.nlabels",),
        absent_keys=("user.nfeats", "item.nfeats"),
        collect_features=False,
    ),
    "edge_features_off": _Case(
        "heterogeneous_out",
        "khop",
        _users_0_1_5,
        _HETEROGENEOUS_OUT_KEYS,
        with_edge=False,
    ),
    "isolated_seed_local_only": _Case(
        "heterogeneous_out",
        "khop",
        _isolated_user,
        ("user.nfeats", "user.nlabels"),
        local_only=True,
        # The isolated user is on the last partition.
        client_partitions=(1,),
    ),
    "ppr_neighbor_and_feature_tcp": _Case(
        "heterogeneous_out", "native_ppr", _users_0_1_5, _HETEROGENEOUS_NODE_KEYS
    ),
}


def _cloned(value: Any) -> Any:
    """A copy of tensors inside dicts, lists and tuples that shares no storage with ``value``."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        cloned_dict: dict[Any, Any] = {}
        for key, item in value.items():
            cloned_dict[key] = _cloned(item)
        return cloned_dict
    if isinstance(value, (list, tuple)):
        cloned_items: list[Any] = []
        for item in value:
            cloned_items.append(_cloned(item))
        return type(value)(cloned_items)
    return value


def _cloned_output(output: Any) -> Any:
    """A sampler output whose tensors share no storage with the ones of ``output``."""
    clone = copy.copy(output)
    for name, value in vars(output).items():
        setattr(clone, name, _cloned(value))
    return clone


def _case_params() -> list[Any]:
    """One test per case and client partition."""
    params: list[Any] = []
    for name, case in _CASES.items():
        for client_partition in case.client_partitions:
            test_name = name
            if len(case.client_partitions) > 1:
                test_name = f"{name}_client_{client_partition}"
            params.append(
                param(test_name, case_name=name, client_partition=client_partition)
            )
    return params


class NativeFeatureFetchDifferentialTest(TestCase):
    _partitions: dict[str, list[DistDataset]]
    _sampling_datasets: dict[tuple[_Kind, _EdgeDirection], DistDataset]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # One process group of one: the samplers that produce the outputs see the whole graph in one partition.
        init_in_process_rpc()
        cls._partitions = {}
        for name, spec in _DATASETS.items():
            partitions: list[DistDataset] = []
            for rank in range(spec.world_size):
                partitions.append(
                    build_featured_partition(
                        rank,
                        spec.world_size,
                        spec.kind,
                        spec.edge_dir,
                        raw_dtype=spec.raw_dtype,
                        node_label_columns=spec.node_label_columns,
                    )
                )
                start_native_neighbor_server(
                    partitions[-1], serve_features=True, advertised_host="127.0.0.1"
                )
            cls._partitions[name] = partitions
        cls._sampling_datasets = {}
        for spec in _DATASETS.values():
            key = (spec.kind, spec.edge_dir)
            if key not in cls._sampling_datasets:
                dataset = build_featured_partition(
                    0, 1, spec.kind, spec.edge_dir, with_features=False
                )
                start_native_neighbor_server(
                    dataset, serve_features=True, advertised_host="127.0.0.1"
                )
                cls._sampling_datasets[key] = dataset

    @classmethod
    def tearDownClass(cls) -> None:
        for partitions in cls._partitions.values():
            for dataset in partitions:
                stop_native_neighbor_server(dataset)
        for dataset in cls._sampling_datasets.values():
            stop_native_neighbor_server(dataset)
        # Each dataset holds shared-memory descriptors open until it is freed.
        cls._partitions.clear()
        cls._sampling_datasets.clear()
        super().tearDownClass()

    def _sample(
        self, case: _Case, spec: _DatasetSpec
    ) -> tuple[BaseDistNeighborSampler, Any]:
        """Samples the case's seeds with the case's sampler class; returns the sampler and its output."""
        dataset = self._sampling_datasets[(spec.kind, spec.edge_dir)]
        num_neighbors: Union[list[int], dict[Any, list[int]]] = [
            _NUM_NEIGHBORS
        ] * _NUM_HOPS
        if isinstance(dataset.graph, dict):
            num_neighbors = {}
            for edge_type in dataset.graph:
                num_neighbors[edge_type] = [_NUM_NEIGHBORS] * _NUM_HOPS
        arguments: dict[str, Any] = dict(
            data=dataset,
            num_neighbors=num_neighbors,
            with_edge=case.with_edge,
            edge_dir=spec.edge_dir,
            concurrency=1,
            device=torch.device("cpu"),
            collect_features=False,
        )
        sampler: BaseDistNeighborSampler
        if case.sampler == "khop":
            sampler = DistNeighborSampler(**arguments)
        else:
            arguments.update(
                degree_tensors=total_degree_tensors(spec.kind, spec.edge_dir),
                num_neighbors_per_hop=_NEIGHBOR_LIMIT_ABOVE_EVERY_DEGREE,
                include_sampled_edges=case.include_sampled_edges,
            )
            if case.sampler == "ppr":
                sampler = DistPPRNeighborSampler(**arguments)
            else:
                sampler = NativeFetchDistPPRNeighborSampler(**arguments)
        sampler.start_loop()
        try:
            output = sampler.run_task(sampler._sample_from_nodes(case.build_inputs()))
        finally:
            sampler.shutdown_loop()
        return sampler, output

    def _collate(self, sampler: BaseDistNeighborSampler, output: Any) -> Any:
        return asyncio.run(asyncio.wait_for(sampler._collate_fn(output), _WAIT_SECONDS))

    def _assert_same_structure(self, expected: Any, actual: Any, path: str) -> None:
        """Asserts that two sampler outputs, or parts of them, hold equal tensors, dicts, lists and scalars."""
        if isinstance(expected, torch.Tensor):
            self.assertIsInstance(actual, torch.Tensor, path)
            self.assertEqual(actual.dtype, expected.dtype, path)
            self.assertTrue(torch.equal(actual, expected), path)
        elif isinstance(expected, dict):
            self.assertEqual(set(actual), set(expected), path)
            for key, value in expected.items():
                self._assert_same_structure(value, actual[key], f"{path}[{key}]")
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected), path)
            for position, value in enumerate(expected):
                self._assert_same_structure(
                    value, actual[position], f"{path}[{position}]"
                )
        else:
            self.assertEqual(actual, expected, path)

    def _assert_matches_global_tables(
        self, message: dict[str, torch.Tensor], case: _Case, spec: _DatasetSpec
    ) -> None:
        """Asserts that every feature, packed and label row of the message is the row of its id in the global table.

        The rows that the two transports return could be wrong in the same way; the tables are written out from the
        documented formulas of the test assets, so they cannot.
        """
        tables = expected_feature_tables(
            spec.kind, spec.raw_dtype, spec.node_label_columns, True
        )
        is_homogeneous = spec.kind == "homogeneous"
        node_types: set[Any] = set()
        for name in ("node_features", "node_packed_features", "node_labels"):
            node_types |= set(tables.get(name, {}))
        for node_type in node_types:
            prefix = ""
            packed_key = f"#META.{NODE_PACKED_FEATURES_METADATA_KEY}"
            if not is_homogeneous:
                prefix = f"{as_str(node_type)}."
                packed_key = f"{packed_key}.{as_str(node_type)}"
            if f"{prefix}ids" not in message:
                continue
            ids = message[f"{prefix}ids"]
            raw_table = tables.get("node_features", {}).get(node_type)
            packed_table = tables.get("node_packed_features", {}).get(node_type)
            labels_table = tables.get("node_labels", {}).get(node_type)
            if case.collect_features and raw_table is not None:
                self._assert_rows(message[f"{prefix}nfeats"], raw_table[ids], "nfeats")
            if case.collect_features and raw_table is None:
                # A type with only packed bytes has a raw matrix with no columns.
                self.assertEqual(message[f"{prefix}nfeats"].shape, (ids.numel(), 0))
            if case.collect_features and packed_table is not None:
                self._assert_rows(message[packed_key], packed_table[ids], "packed")
            if f"{prefix}nlabels" in message:
                assert labels_table is not None
                expected_labels = labels_table[ids]
                if expected_labels.shape[1] == 1:
                    expected_labels = expected_labels[:, 0]
                self._assert_rows(message[f"{prefix}nlabels"], expected_labels, "label")
        if not (case.collect_features and case.with_edge):
            return
        checked_edge_types = 0
        for edge_type, raw_table in tables.get("edge_features", {}).items():
            result_edge_type = edge_type
            output_edge_type = reverse_edge_type(edge_type)
            if spec.edge_dir == "in":
                result_edge_type = reverse_edge_type(edge_type)
                output_edge_type = edge_type
            prefix = ""
            packed_key = f"#META.{EDGE_PACKED_FEATURES_METADATA_KEY}"
            if not is_homogeneous:
                prefix = f"{as_str(result_edge_type)}."
                packed_key = f"{packed_key}.{output_edge_type}"
            if f"{prefix}eids" not in message:
                continue
            checked_edge_types += 1
            edge_ids = message[f"{prefix}eids"]
            self._assert_rows(message[f"{prefix}efeats"], raw_table[edge_ids], "efeats")
            packed_table = tables.get("edge_packed_features", {}).get(edge_type)
            if packed_table is not None:
                self._assert_rows(
                    message[packed_key], packed_table[edge_ids], "edge packed"
                )
        if case.has_edge_features:
            self.assertGreater(checked_edge_types, 0, "no edge type was checked")

    def _assert_rows(
        self, actual: torch.Tensor, expected: torch.Tensor, name: str
    ) -> None:
        self.assertEqual(actual.dtype, expected.dtype, name)
        self.assertEqual(actual.shape, expected.shape, name)
        self.assertTrue(torch.equal(actual, expected), name)

    @parameterized.expand(_case_params())
    def test_tcp_feature_fetch_matches_the_rpc_feature_fetch(
        self, _name: str, case_name: str, client_partition: int
    ) -> None:
        case = _CASES[case_name]
        spec = _DATASETS[case.dataset]
        partitions = self._partitions[case.dataset]
        template, output = self._sample(case, spec)
        # Each side collates a copy of its own, so a change in place by one side cannot reach the other, and each copy is
        # compared with the original afterwards.
        original_output = _cloned_output(output)
        rpc_output = _cloned_output(output)
        tcp_output = _cloned_output(output)
        features_by_partition: list[FusedFeatures] = []
        for dataset in partitions:
            features_by_partition.append(
                build_fused_features(dataset, case.collect_features, case.with_edge)
            )
        features = features_by_partition[client_partition]

        rpc_sampler = collating_sampler(
            template, partitions[client_partition], features
        )
        with in_process_feature_rpc(features_by_partition) as requested_partitions:
            rpc_message = self._collate(rpc_sampler, rpc_output)

        client, index_by_key = build_tcp_feature_client(partitions, client_partition)
        self.addCleanup(client.close)
        tcp_sampler = collating_sampler(
            template, partitions[client_partition], features, client, index_by_key
        )
        servers: dict[int, Any] = {}
        for partition_index, dataset in enumerate(partitions):
            if partition_index != client_partition:
                servers[partition_index] = dataset._native_neighbor_server
        for server in servers.values():
            server.take_counters()
        with recorded_feature_fetches(client) as completions:
            tcp_message = self._collate(tcp_sampler, tcp_output)
        served_rows: dict[int, int] = {}
        for partition_index, server in servers.items():
            served_rows[partition_index] = server.take_counters()["feature_rows"]

        assert_sample_messages_equal(self, tcp_message, rpc_message)
        self._assert_matches_global_tables(tcp_message, case, spec)
        self._assert_same_structure(vars(original_output), vars(rpc_output), "rpc")
        self._assert_same_structure(vars(original_output), vars(tcp_output), "tcp")
        for key in case.expected_keys:
            self.assertIn(key, tcp_message)
        for key in case.absent_keys:
            self.assertNotIn(key, tcp_message)
        has_edge_features = any(key.endswith("efeats") for key in tcp_message)
        self.assertEqual(has_edge_features, case.has_edge_features)
        self.assertEqual(len(completions), 1)
        remote_rows = completions[0].stats["feat_remote_rows"]
        if case.local_only:
            self.assertEqual(remote_rows, 0)
            self.assertEqual(sum(served_rows.values()), 0)
            self.assertEqual(requested_partitions, [])
        else:
            # Without remote traffic the equality above would hold for any routing, so require it on both sides.
            self.assertGreater(remote_rows, 0)
            self.assertGreater(sum(served_rows.values()), 0)
            self.assertGreater(len(requested_partitions), 0)
        if spec.world_size > 2 and not case.local_only:
            # Every remote partition has to answer, not just one of them.
            for partition_index, rows in served_rows.items():
                self.assertGreater(
                    rows, 0, f"partition {partition_index} served no rows"
                )
            self.assertEqual(set(requested_partitions), set(servers))

    def test_cached_rows_are_served_locally_and_match_the_rpc_fetch(self) -> None:
        case = _CASES["khop_heterogeneous_out"]
        spec = _DATASETS[case.dataset]
        partitions = self._partitions[case.dataset]
        client_partition = 0
        template, output = self._sample(case, spec)
        stores = [fused_stores(dataset)[0] for dataset in partitions]
        # Partition 1 owns the remote users and items. The client caches every other one of them. Tags have no cached
        # rows.
        cached_rows_by_type: dict[NodeType, CachedFeatureRows] = {}
        for node_type in (USER, ITEM):
            owners = node_owners(node_type, spec.world_size)
            cached_ids = torch.nonzero(owners == 1).flatten()[::2].tolist()
            rows = stores[1][node_type].cpu_get(torch.tensor(cached_ids))
            cached_rows_by_type[node_type] = CachedFeatureRows(
                keys=torch.tensor(cached_ids) + NUM_NODES[node_type],
                rows=rows,
                num_nodes=NUM_NODES[node_type],
            )

        messages: dict[bool, dict[str, torch.Tensor]] = {}
        served_rows: dict[bool, int] = {}
        for with_cache in (False, True):
            features_by_partition: list[FusedFeatures] = []
            for dataset in partitions:
                features_by_partition.append(
                    build_fused_features(dataset, case.collect_features, case.with_edge)
                )
            features = features_by_partition[client_partition]
            node_feature = features[0]
            assert node_feature is not None
            if with_cache:
                node_feature.attach_cached_rows(cached_rows_by_type)
            rpc_sampler = collating_sampler(
                template, partitions[client_partition], features
            )
            with in_process_feature_rpc(features_by_partition):
                rpc_message = self._collate(rpc_sampler, _cloned_output(output))
            client, index_by_key = build_tcp_feature_client(
                partitions, client_partition
            )
            self.addCleanup(client.close)
            tcp_sampler = collating_sampler(
                template, partitions[client_partition], features, client, index_by_key
            )
            server = partitions[1]._native_neighbor_server
            server.take_counters()
            tcp_message = self._collate(tcp_sampler, _cloned_output(output))
            served_rows[with_cache] = server.take_counters()["feature_rows"]
            assert_sample_messages_equal(self, tcp_message, rpc_message)
            self._assert_matches_global_tables(tcp_message, case, spec)
            messages[with_cache] = tcp_message

        # The cache changes where rows come from, not the batch.
        assert_sample_messages_equal(self, messages[True], messages[False])
        self.assertGreater(served_rows[False], 0)
        self.assertLess(served_rows[True], served_rows[False])


if __name__ == "__main__":
    absltest.main()
