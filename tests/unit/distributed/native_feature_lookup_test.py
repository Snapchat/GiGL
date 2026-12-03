"""The native feature lookup must serve exactly the rows GLT's Python callee serves.

The multi-process tests build one three-partition graph with raw and packed node features, node labels, and raw and
packed edge features, sample it from every rank with ``GIGL_NATIVE_NEIGHBOR_LOOKUP`` off and then on, and compare the
collated messages exactly. The single-process tests compare the C++ gather with ``FusedFeatureStore.cpu_get`` over every
combination of stores, dtypes and id mappings.
"""

import os
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Union, cast
from unittest import mock

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.data import Feature
from graphlearn_torch.distributed import (
    barrier,
    get_context,
    init_rpc,
    init_worker_group,
    shutdown_rpc,
)
from graphlearn_torch.distributed.rpc import RpcDataPartitionRouter
from graphlearn_torch.partition import RangePartitionBook
from graphlearn_torch.partition.partition_book import OffsetId2Index
from graphlearn_torch.sampler import NodeSamplerInput
from graphlearn_torch.typing import as_str, reverse_edge_type
from graphlearn_torch.utils import id2idx
from parameterized import param, parameterized

import gigl.distributed.base_sampler as base_sampler_module
import gigl.distributed.utils.fused_feature as fused_feature_module
from gigl.distributed.constants import NATIVE_NEIGHBOR_LOOKUP_ENV
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.dist_neighbor_sampler import DistNeighborSampler
from gigl.distributed.dist_ppr_sampler import DistPPRNeighborSampler
from gigl.distributed.sampler import (
    EDGE_PACKED_FEATURES_METADATA_KEY,
    NODE_PACKED_FEATURES_METADATA_KEY,
)
from gigl.distributed.utils import get_free_port
from gigl.distributed.utils import native_feature_lookup as native_feature_lookup_module
from gigl.distributed.utils.degree import compute_and_broadcast_degree_tensor
from gigl.distributed.utils.fused_feature import FusedDistFeature, FusedFeatureStore
from gigl.distributed.utils.native_feature_lookup import (
    _type_key,
    register_type_rows,
    unregister_lookup,
    unsupported_store_reason,
)
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.types.graph import (
    FeaturePartitionData,
    FeatureQuantizationMetadata,
    GraphPartitionData,
    PartitionOutput,
)
from tests.test_assets.test_case import TestCase

# The registered operator, given the types of its schema.
_lookup_features_op = cast(
    Callable[[int, str, torch.Tensor], torch.Tensor],
    torch.ops.gigl_core.lookup_features,
)

_NUM_PARTITIONS = 3
_NUM_NODES = 60
# Uneven ranges, so the second and third partitions start at non-zero offsets.
_NODE_RANGES = [(0, 17), (17, 41), (41, 60)]
# Larger than any degree in the graph, so the fanout returns every neighbor.
_LARGE_FANOUT = 1000

# Node and relation names contain "-", ":" and digits, as production names may. The edge types below do not collide under
# the neighbor lookup's "-".join key; the feature lookup's length-prefixed key is tested for collisions on its own.
_NODE_A = NodeType("a")
_NODE_AB = NodeType("a-b")
_NODE_D = NodeType("d")
_NODE_E = NodeType("1:e")
_NODE_TYPES = [_NODE_A, _NODE_AB, _NODE_D, _NODE_E]
# The first two are different edge types with different feature values and widths.
_EDGE_1 = EdgeType(_NODE_AB, Relation("c"), _NODE_D)
_EDGE_2 = EdgeType(_NODE_E, Relation("x-y"), _NODE_D)
_EDGE_3 = EdgeType(_NODE_D, Relation("to:1"), _NODE_A)
_EDGE_4 = EdgeType(_NODE_D, Relation("r"), _NODE_AB)
_EDGE_5 = EdgeType(_NODE_A, Relation("x2"), _NODE_E)
_EDGE_6 = EdgeType(_NODE_E, Relation("y"), _NODE_AB)
_EDGE_TYPES = [_EDGE_1, _EDGE_2, _EDGE_3, _EDGE_4, _EDGE_5, _EDGE_6]

# Entity type -> (base value, columns). Values are derived from the global id and the type's base, so a fetched row
# shows which id and type it belongs to.
_NODE_RAW = {_NODE_A: (0, 3), _NODE_AB: (100, 2), _NODE_E: (300, 4)}
_NODE_PACKED = {_NODE_A: (0, 4), _NODE_D: (200, 3), _NODE_E: (300, 2)}
# Node label columns. Batches carry the labels of the seed type only.
_NODE_LABELS = {_NODE_A: 2, _NODE_D: 1}
# The first two edge types have different values and widths.
_EDGE_RAW = {_EDGE_1: (1000, 3), _EDGE_2: (2000, 5), _EDGE_3: (3000, 2)}
_EDGE_PACKED = {_EDGE_1: (1000, 2), _EDGE_2: (2000, 4), _EDGE_4: (4000, 3)}
# Homogeneous data: (base, columns).
_HOMOGENEOUS_NODE_RAW = (0, 3)
_HOMOGENEOUS_NODE_PACKED = (0, 4)
_HOMOGENEOUS_NODE_LABEL_COLUMNS = 1
_HOMOGENEOUS_EDGE_RAW = (1000, 3)
_HOMOGENEOUS_EDGE_PACKED = (1000, 2)


def _raw_rows(ids: torch.Tensor, spec: tuple[int, int]) -> torch.Tensor:
    base, columns = spec
    return ids.float().unsqueeze(1) + base + 0.25 * torch.arange(columns)


def _packed_rows(ids: torch.Tensor, spec: tuple[int, int]) -> torch.Tensor:
    base, columns = spec
    values = ids.unsqueeze(1) * 7 + base + torch.arange(columns)
    return (values % 256).to(torch.uint8)


def _label_rows(ids: torch.Tensor, columns: int) -> torch.Tensor:
    return ids.unsqueeze(1) * 10 + 3 + torch.arange(columns)


def _edges(edge_type: Optional[EdgeType]) -> torch.Tensor:
    """Distinct (src, dst) pairs of an edge type, [2, num_edges]."""
    seed = 5
    if edge_type is not None:
        seed = _EDGE_TYPES.index(edge_type)
    generator = torch.Generator().manual_seed(seed)
    sources = torch.randint(0, _NUM_NODES, (150,), generator=generator)
    destinations = torch.randint(0, _NUM_NODES, (150,), generator=generator)
    return torch.unique(torch.stack([sources, destinations]), dim=1)


def _key_row(edge_dir: Literal["in", "out"]) -> int:
    """The row of an edge index that holds the compressed node, whose owner owns the edge."""
    if edge_dir == "in":
        return 1
    return 0


def _sorted_edges(
    edge_type: Optional[EdgeType], edge_dir: Literal["in", "out"]
) -> torch.Tensor:
    """The edges ordered by their compressed node, so that each partition owns a contiguous range of edge ids."""
    edges = _edges(edge_type)
    order = torch.sort(edges[_key_row(edge_dir)], stable=True).indices
    return edges[:, order]


def _edge_ranges(
    edge_type: Optional[EdgeType], edge_dir: Literal["in", "out"]
) -> list[tuple[int, int]]:
    keys = _sorted_edges(edge_type, edge_dir)[_key_row(edge_dir)]
    ranges: list[tuple[int, int]] = []
    for node_start, node_end in _NODE_RANGES:
        ranges.append((int((keys < node_start).sum()), int((keys < node_end).sum())))
    return ranges


def _book(
    ranges: list[tuple[int, int]], rank: int, range_partitioned: bool
) -> Union[RangePartitionBook, torch.Tensor]:
    if range_partitioned:
        return RangePartitionBook(partition_ranges=ranges, partition_idx=rank)
    book = torch.zeros(ranges[-1][1], dtype=torch.int64)
    for partition_index, (start, end) in enumerate(ranges):
        book[start:end] = partition_index
    return book


def _feature_data(
    ids: torch.Tensor,
    make_rows: Callable[[torch.Tensor], torch.Tensor],
    range_partitioned: bool,
) -> FeaturePartitionData:
    """A tensor partition book gets its rows in a shuffled order, so that its id-to-index tensor is not the identity."""
    if not range_partitioned:
        generator = torch.Generator().manual_seed(int(ids[0]))
        ids = ids[torch.randperm(len(ids), generator=generator)]
    return FeaturePartitionData(feats=make_rows(ids), ids=ids)


def _graph_data(
    edge_type: Optional[EdgeType],
    edge_dir: Literal["in", "out"],
    rank: int,
    range_partitioned: bool,
) -> GraphPartitionData:
    start, end = _edge_ranges(edge_type, edge_dir)[rank]
    edge_index = _sorted_edges(edge_type, edge_dir)[:, start:end]
    edge_ids = torch.arange(start, end)
    if not range_partitioned:
        order = torch.randperm(end - start, generator=torch.Generator().manual_seed(1))
        edge_index = edge_index[:, order]
        edge_ids = edge_ids[order]
    return GraphPartitionData(edge_index=edge_index, edge_ids=edge_ids)


def _owned_ids(ranges: list[tuple[int, int]], rank: int) -> torch.Tensor:
    return torch.arange(ranges[rank][0], ranges[rank][1])


def _partition_dataset(
    rank: int,
    edge_dir: Literal["in", "out"],
    range_nodes: bool,
    range_edges: bool,
    heterogeneous: bool,
) -> DistDataset:
    """The partition of ``rank``, built by ``DistDataset.build`` as production builds it."""
    node_ids = _owned_ids(_NODE_RANGES, rank)
    partition_output: PartitionOutput
    if heterogeneous:
        edge_ranges: dict[EdgeType, list[tuple[int, int]]] = {}
        for edge_type in _EDGE_TYPES:
            edge_ranges[edge_type] = _edge_ranges(edge_type, edge_dir)

        def edge_ids(edge_type: EdgeType) -> torch.Tensor:
            return _owned_ids(edge_ranges[edge_type], rank)

        node_partition_book: dict[
            NodeType, Union[RangePartitionBook, torch.Tensor]
        ] = {}
        for node_type in _NODE_TYPES:
            node_partition_book[node_type] = _book(_NODE_RANGES, rank, range_nodes)
        edge_partition_book: dict[
            EdgeType, Union[RangePartitionBook, torch.Tensor]
        ] = {}
        partitioned_edge_index: dict[EdgeType, GraphPartitionData] = {}
        for edge_type in _EDGE_TYPES:
            edge_partition_book[edge_type] = _book(
                edge_ranges[edge_type], rank, range_edges
            )
            partitioned_edge_index[edge_type] = _graph_data(
                edge_type, edge_dir, rank, range_edges
            )
        partitioned_node_features: dict[NodeType, FeaturePartitionData] = {}
        for node_type, spec in _NODE_RAW.items():
            partitioned_node_features[node_type] = _feature_data(
                node_ids, lambda ids, spec=spec: _raw_rows(ids, spec), range_nodes
            )
        partitioned_node_packed_features: dict[NodeType, FeaturePartitionData] = {}
        for node_type, spec in _NODE_PACKED.items():
            partitioned_node_packed_features[node_type] = _feature_data(
                node_ids, lambda ids, spec=spec: _packed_rows(ids, spec), range_nodes
            )
        partitioned_node_labels: dict[NodeType, FeaturePartitionData] = {}
        for node_type, columns in _NODE_LABELS.items():
            partitioned_node_labels[node_type] = _feature_data(
                node_ids,
                lambda ids, columns=columns: _label_rows(ids, columns),
                range_nodes,
            )
        partitioned_edge_features: dict[EdgeType, FeaturePartitionData] = {}
        for edge_type, spec in _EDGE_RAW.items():
            partitioned_edge_features[edge_type] = _feature_data(
                edge_ids(edge_type),
                lambda ids, spec=spec: _raw_rows(ids, spec),
                range_edges,
            )
        partitioned_edge_packed_features: dict[EdgeType, FeaturePartitionData] = {}
        for edge_type, spec in _EDGE_PACKED.items():
            partitioned_edge_packed_features[edge_type] = _feature_data(
                edge_ids(edge_type),
                lambda ids, spec=spec: _packed_rows(ids, spec),
                range_edges,
            )

        partition_output = PartitionOutput(
            node_partition_book=node_partition_book,
            edge_partition_book=edge_partition_book,
            partitioned_edge_index=partitioned_edge_index,
            partitioned_node_features=partitioned_node_features,
            partitioned_node_packed_features=partitioned_node_packed_features,
            partitioned_node_labels=partitioned_node_labels,
            partitioned_edge_features=partitioned_edge_features,
            partitioned_edge_packed_features=partitioned_edge_packed_features,
            partitioned_positive_labels=None,
            partitioned_negative_labels=None,
        )
    else:
        homogeneous_edge_ids = _owned_ids(_edge_ranges(None, edge_dir), rank)
        partition_output = PartitionOutput(
            node_partition_book=_book(_NODE_RANGES, rank, range_nodes),
            edge_partition_book=_book(_edge_ranges(None, edge_dir), rank, range_edges),
            partitioned_edge_index=_graph_data(None, edge_dir, rank, range_edges),
            partitioned_node_features=_feature_data(
                node_ids,
                lambda ids: _raw_rows(ids, _HOMOGENEOUS_NODE_RAW),
                range_nodes,
            ),
            partitioned_node_packed_features=_feature_data(
                node_ids,
                lambda ids: _packed_rows(ids, _HOMOGENEOUS_NODE_PACKED),
                range_nodes,
            ),
            partitioned_node_labels=_feature_data(
                node_ids,
                lambda ids: _label_rows(ids, _HOMOGENEOUS_NODE_LABEL_COLUMNS),
                range_nodes,
            ),
            partitioned_edge_features=_feature_data(
                homogeneous_edge_ids,
                lambda ids: _raw_rows(ids, _HOMOGENEOUS_EDGE_RAW),
                range_edges,
            ),
            partitioned_edge_packed_features=_feature_data(
                homogeneous_edge_ids,
                lambda ids: _packed_rows(ids, _HOMOGENEOUS_EDGE_PACKED),
                range_edges,
            ),
            partitioned_positive_labels=None,
            partitioned_negative_labels=None,
        )
    # A type with a packed store and no raw store needs this metadata for its feature info; the lookup ignores it.
    metadata = FeatureQuantizationMetadata(bits=None, feature_dim=8)
    dataset = DistDataset(
        rank=rank,
        world_size=_NUM_PARTITIONS,
        edge_dir=edge_dir,
        node_quantization_metadata=metadata,
        edge_quantization_metadata=metadata,
    )
    dataset.build(partition_output=partition_output, retain_edge_ids=True)
    return dataset


@dataclass(frozen=True)
class _Config:
    edge_dir: Literal["in", "out"]
    range_nodes: bool
    range_edges: bool
    heterogeneous: bool
    # "off" or "" (unset, which is on).
    flag_value: str
    # What goes wrong on rank 1 only: None, "noncontiguous_edge_store" or "raising_node_registration".
    rank_one_fault: Optional[str] = None


def _make_edge_store_non_contiguous(dataset: DistDataset) -> None:
    """Replaces one edge feature tensor with an equal-valued tensor that is not contiguous."""
    edge_features = dataset.edge_features
    assert isinstance(edge_features, dict)
    store = edge_features[_EDGE_2]
    assert store.feature_tensor.dim() == 2 and store.feature_tensor.shape[1] > 1
    store.feature_tensor = store.feature_tensor.t().contiguous().t()
    assert not store.feature_tensor.is_contiguous()


def _is_registered(lookup_id: int, input_type: Optional[Any]) -> bool:
    """Whether the process-global registry holds rows for the lookup and type. An empty request names no row."""
    try:
        _lookup_features_op(
            lookup_id, _type_key(input_type), torch.empty(0, dtype=torch.int64)
        )
    except RuntimeError:
        return False
    return True


def _sample_on_partition(
    rank: int,
    rpc_port: int,
    process_group_port: int,
    config: _Config,
    output: dict,
) -> None:
    """Samples every node type from this rank and records the collated messages and which path served the features."""
    os.environ[NATIVE_NEIGHBOR_LOOKUP_ENV] = config.flag_value
    base_sampler_module._logged_native_feature_fallbacks.clear()
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{process_group_port}",
        rank=rank,
        world_size=_NUM_PARTITIONS,
    )
    init_worker_group(world_size=_NUM_PARTITIONS, rank=rank)
    init_rpc(master_addr="127.0.0.1", master_port=rpc_port, num_rpc_threads=4)
    dataset = _partition_dataset(
        rank,
        config.edge_dir,
        config.range_nodes,
        config.range_edges,
        config.heterogeneous,
    )
    degrees = compute_and_broadcast_degree_tensor(dataset.graph, config.edge_dir)
    is_faulty_rank = rank == 1 and config.rank_one_fault is not None
    if is_faulty_rank and config.rank_one_fault == "noncontiguous_edge_store":
        _make_edge_store_non_contiguous(dataset)

    original_register = native_feature_lookup_module.native_lookup.register_feature_rows

    def raise_for_node_lookup(*args: Any, **kwargs: Any) -> None:
        # Node keys hold one name and edge keys three, so this fails the node lookup only.
        if kwargs["type_key"] in {_type_key(node_type) for node_type in _NODE_TYPES}:
            raise ValueError("registration failed")
        original_register(*args, **kwargs)

    warnings: list[str] = []
    original_warning = base_sampler_module.logger.warning

    def spy_warning(message: str, *args: Any, **kwargs: Any) -> None:
        warnings.append(message)
        original_warning(message, *args, **kwargs)

    python_requests: list[int] = []
    native_requests: list[int] = []
    original_python_request = fused_feature_module.rpc_request_async
    original_native_request = fused_feature_module.lookup_remote

    def spy_python_request(worker_name, callee_id, args=None, kwargs=None):
        python_requests.append(callee_id)
        return original_python_request(worker_name, callee_id, args=args, kwargs=kwargs)

    def spy_native_request(worker_name, lookup_id, input_type, ids):
        native_requests.append(lookup_id)
        return original_native_request(worker_name, lookup_id, input_type, ids)

    patches = [
        mock.patch.object(base_sampler_module.logger, "warning", spy_warning),
        mock.patch.object(
            fused_feature_module, "rpc_request_async", spy_python_request
        ),
        mock.patch.object(fused_feature_module, "lookup_remote", spy_native_request),
    ]
    if is_faulty_rank and config.rank_one_fault == "raising_node_registration":
        patches.append(
            mock.patch.object(
                native_feature_lookup_module.native_lookup,
                "register_feature_rows",
                raise_for_node_lookup,
            )
        )
    for patch in patches:
        patch.start()

    def build_samplers() -> tuple[DistNeighborSampler, DistPPRNeighborSampler]:
        k_hop_sampler = DistNeighborSampler(
            data=dataset,
            num_neighbors=[_LARGE_FANOUT, _LARGE_FANOUT],
            with_edge=True,
            collect_features=True,
            concurrency=1,
            device=torch.device("cpu"),
        )
        ppr_sampler = DistPPRNeighborSampler(
            data=dataset,
            num_neighbors=[-1],
            with_edge=True,
            collect_features=True,
            concurrency=1,
            device=torch.device("cpu"),
            degree_tensors=degrees,
            max_ppr_nodes=12,
            num_neighbors_per_hop=_LARGE_FANOUT,
        )
        return k_hop_sampler, ppr_sampler

    k_hop_sampler, ppr_sampler = build_samplers()
    samplers = [k_hop_sampler, ppr_sampler]
    # A second pair in the same process, for the once-per-process warning.
    second_k_hop_sampler, second_ppr_sampler = build_samplers()
    samplers.extend([second_k_hop_sampler, second_ppr_sampler])
    for sampler in samplers:
        sampler.start_loop()
    barrier()

    feature_lookups: dict[str, list[Any]] = {"node": [], "edge": []}
    for sampler in samplers:
        feature_lookups["node"].append(sampler.dist_node_feature)
        feature_lookups["edge"].append(sampler.dist_edge_feature)
    feature_callee_ids: set[int] = set()
    for lookups in feature_lookups.values():
        for lookup in lookups:
            feature_callee_ids.add(lookup.rpc_callee_id)

    seeds = torch.arange(_NUM_NODES)
    input_types: list[Optional[NodeType]] = [None]
    if config.heterogeneous:
        input_types = list(_NODE_TYPES)
    messages: dict[str, dict[str, torch.Tensor]] = {}
    for name, sampler in (("khop", k_hop_sampler), ("ppr", ppr_sampler)):
        for input_type in input_types:
            if name == "ppr" and input_type not in (None, _NODE_A):
                continue
            # PPR sampling of homogeneous "in" graphs does not return here, with the switch off too, so it is not
            # sampled.
            if name == "ppr" and not config.heterogeneous and config.edge_dir == "in":
                continue
            sampler_output = sampler.run_task(
                coro=sampler._sample_from_nodes(
                    NodeSamplerInput(node=seeds, input_type=input_type)
                )
            )
            message = sampler.run_task(coro=sampler._collate_fn(sampler_output))
            messages[f"{name}/{input_type}"] = dict(message)
    barrier()

    result: dict[str, Any] = {"messages": messages}
    python_feature_requests = 0
    for callee_id in python_requests:
        if callee_id in feature_callee_ids:
            python_feature_requests += 1
    native_feature_requests = 0
    for lookup_id in native_requests:
        if lookup_id in feature_callee_ids:
            native_feature_requests += 1
    result["python_feature_requests"] = python_feature_requests
    result["native_feature_requests"] = native_feature_requests
    for kind, lookups in feature_lookups.items():
        result[f"{kind}_native_lookup"] = [lookup.native_lookup for lookup in lookups]
    # Whether the process-global registry still holds each lookup's rows, for every type the lookup serves.
    for kind, lookups in feature_lookups.items():
        registered: list[bool] = []
        for lookup in lookups:
            served_types: list[Any] = [None]
            if isinstance(lookup.local_feature, dict):
                served_types = list(lookup.local_feature)
            for input_type in served_types:
                registered.append(_is_registered(lookup.rpc_callee_id, input_type))
        result[f"{kind}_registered"] = registered
    edge_fallback_warnings: list[str] = []
    node_fallback_warnings: list[str] = []
    for warning in warnings:
        if "edge features" in warning:
            edge_fallback_warnings.append(warning)
        if "node features" in warning:
            node_fallback_warnings.append(warning)
    result["edge_fallback_warnings"] = edge_fallback_warnings
    result["node_fallback_warnings"] = node_fallback_warnings
    result["worker_name"] = get_context().worker_name
    output[rank] = result
    barrier()
    for sampler in samplers:
        sampler.shutdown_loop()
    for patch in patches:
        patch.stop()
    shutdown_rpc()
    torch.distributed.destroy_process_group()


def _run(config: _Config) -> dict[int, Any]:
    output = mp.Manager().dict()
    mp.spawn(
        _sample_on_partition,
        args=(get_free_port(), get_free_port(), config, output),
        nprocs=_NUM_PARTITIONS,
    )
    return dict(output)


class NativeFeatureLookupParityTest(TestCase):
    def _assert_same_messages(
        self, python_result: dict[str, Any], native_result: dict[str, Any], rank: int
    ) -> None:
        python_messages = python_result["messages"]
        native_messages = native_result["messages"]
        self.assertEqual(python_messages.keys(), native_messages.keys())
        for name, python_message in python_messages.items():
            native_message = native_messages[name]
            self.assertEqual(
                python_message.keys(), native_message.keys(), f"rank {rank} {name}"
            )
            for key, python_value in python_message.items():
                native_value = native_message[key]
                self.assertEqual(
                    native_value.dtype, python_value.dtype, f"rank {rank} {name} {key}"
                )
                self.assertTrue(
                    torch.equal(native_value, python_value),
                    f"rank {rank} {name} {key}",
                )

    def _assert_message_values_follow_ids(
        self,
        message: dict[str, torch.Tensor],
        input_type: Optional[NodeType],
        heterogeneous: bool,
        edge_dir: Literal["in", "out"],
    ) -> None:
        """Every fetched row is the row its global id determines, so that equal results are not equally wrong."""
        if not heterogeneous:
            ids = message["ids"]
            self.assertTrue(
                torch.equal(message["nfeats"], _raw_rows(ids, _HOMOGENEOUS_NODE_RAW))
            )
            self.assertTrue(
                torch.equal(
                    message[f"#META.{NODE_PACKED_FEATURES_METADATA_KEY}"],
                    _packed_rows(ids, _HOMOGENEOUS_NODE_PACKED),
                )
            )
            self.assertTrue(
                torch.equal(
                    message["nlabels"],
                    _label_rows(ids, _HOMOGENEOUS_NODE_LABEL_COLUMNS).squeeze(1),
                )
            )
            edge_ids = message["eids"]
            self.assertTrue(
                torch.equal(
                    message["efeats"], _raw_rows(edge_ids, _HOMOGENEOUS_EDGE_RAW)
                )
            )
            self.assertTrue(
                torch.equal(
                    message[f"#META.{EDGE_PACKED_FEATURES_METADATA_KEY}"],
                    _packed_rows(edge_ids, _HOMOGENEOUS_EDGE_PACKED),
                )
            )
            return
        for node_type in _NODE_TYPES:
            if f"{node_type}.ids" not in message:
                continue
            ids = message[f"{node_type}.ids"]
            packed_key = f"#META.{NODE_PACKED_FEATURES_METADATA_KEY}.{node_type}"
            if node_type in _NODE_RAW:
                self.assertTrue(
                    torch.equal(
                        message[f"{node_type}.nfeats"],
                        _raw_rows(ids, _NODE_RAW[node_type]),
                    ),
                    f"{node_type} raw",
                )
            if node_type in _NODE_PACKED:
                self.assertTrue(
                    torch.equal(
                        message[packed_key], _packed_rows(ids, _NODE_PACKED[node_type])
                    ),
                    f"{node_type} packed",
                )
                if node_type not in _NODE_RAW:
                    self.assertEqual(
                        message[f"{node_type}.nfeats"].shape, (len(ids), 0)
                    )
            else:
                self.assertNotIn(packed_key, message)
            labels_key = f"{node_type}.nlabels"
            if node_type == input_type and node_type in _NODE_LABELS:
                expected_labels = _label_rows(ids, _NODE_LABELS[node_type])
                if _NODE_LABELS[node_type] == 1:
                    expected_labels = expected_labels.squeeze(1)
                self.assertTrue(
                    torch.equal(message[labels_key], expected_labels),
                    f"{node_type} labels",
                )
            else:
                self.assertNotIn(labels_key, message)
        for edge_type in _EDGE_TYPES:
            result_edge_type = edge_type
            output_edge_type = reverse_edge_type(edge_type)
            if edge_dir == "in":
                result_edge_type = reverse_edge_type(edge_type)
                output_edge_type = edge_type
            eids_key = f"{as_str(result_edge_type)}.eids"
            if eids_key not in message:
                continue
            edge_ids = message[eids_key]
            if edge_type in _EDGE_RAW:
                self.assertTrue(
                    torch.equal(
                        message[f"{as_str(result_edge_type)}.efeats"],
                        _raw_rows(edge_ids, _EDGE_RAW[edge_type]),
                    ),
                    f"{edge_type} raw",
                )
            if edge_type in _EDGE_PACKED:
                packed_key = (
                    f"#META.{EDGE_PACKED_FEATURES_METADATA_KEY}.{output_edge_type}"
                )
                self.assertTrue(
                    torch.equal(
                        message[packed_key],
                        _packed_rows(edge_ids, _EDGE_PACKED[edge_type]),
                    ),
                    f"{edge_type} packed",
                )

    @parameterized.expand(
        [
            param(
                "hetero_range_nodes_range_edges_out",
                edge_dir="out",
                range_nodes=True,
                range_edges=True,
                heterogeneous=True,
            ),
            param(
                "hetero_tensor_nodes_tensor_edges_out",
                edge_dir="out",
                range_nodes=False,
                range_edges=False,
                heterogeneous=True,
            ),
            param(
                "hetero_range_nodes_tensor_edges_in",
                edge_dir="in",
                range_nodes=True,
                range_edges=False,
                heterogeneous=True,
            ),
            param(
                "hetero_tensor_nodes_range_edges_in",
                edge_dir="in",
                range_nodes=False,
                range_edges=True,
                heterogeneous=True,
            ),
            param(
                "homo_range_out",
                edge_dir="out",
                range_nodes=True,
                range_edges=True,
                heterogeneous=False,
            ),
            param(
                "homo_tensor_in",
                edge_dir="in",
                range_nodes=False,
                range_edges=False,
                heterogeneous=False,
            ),
        ]
    )
    def test_native_path_serves_exactly_what_the_python_path_serves(
        self,
        _name: str,
        edge_dir: Literal["in", "out"],
        range_nodes: bool,
        range_edges: bool,
        heterogeneous: bool,
    ) -> None:
        python_path = _run(
            _Config(edge_dir, range_nodes, range_edges, heterogeneous, "off")
        )
        # Unset is on.
        native_path = _run(
            _Config(edge_dir, range_nodes, range_edges, heterogeneous, "")
        )
        for rank in range(_NUM_PARTITIONS):
            python_result = python_path[rank]
            native_result = native_path[rank]
            self.assertEqual(python_result["node_native_lookup"], [False] * 4)
            self.assertEqual(python_result["edge_native_lookup"], [False] * 4)
            self.assertEqual(native_result["node_native_lookup"], [True] * 4)
            self.assertEqual(native_result["edge_native_lookup"], [True] * 4)
            # Some ids were remote, and each path served them with its own requests only.
            self.assertGreater(python_result["python_feature_requests"], 0)
            self.assertEqual(python_result["native_feature_requests"], 0)
            self.assertEqual(native_result["python_feature_requests"], 0)
            self.assertGreater(native_result["native_feature_requests"], 0)
            self.assertEqual(native_result["node_fallback_warnings"], [])
            self.assertEqual(native_result["edge_fallback_warnings"], [])
            self._assert_same_messages(python_result, native_result, rank)
            for name, message in native_result["messages"].items():
                if not name.startswith("khop/"):
                    continue
                input_type = None
                if heterogeneous:
                    input_type = NodeType(name.split("/", 1)[1])
                self._assert_message_values_follow_ids(
                    message, input_type, heterogeneous, edge_dir
                )
        # The messages carry every kind of feature.
        message_name = "khop/None"
        if heterogeneous:
            message_name = "khop/a"
        message_keys = set(native_path[0]["messages"][message_name])
        for suffix in ("nfeats", "nlabels", "efeats"):
            self.assertTrue(any(key.endswith(suffix) for key in message_keys), suffix)
        for metadata_key in (
            NODE_PACKED_FEATURES_METADATA_KEY,
            EDGE_PACKED_FEATURES_METADATA_KEY,
        ):
            has_metadata = False
            for key in message_keys:
                if key.startswith(f"#META.{metadata_key}"):
                    has_metadata = True
            self.assertTrue(has_metadata, metadata_key)

    def test_one_rank_that_cannot_serve_edge_features_makes_every_rank_fall_back(
        self,
    ) -> None:
        python_path = _run(_Config("out", True, True, True, "off"))
        native_path = _run(
            _Config(
                "out",
                True,
                True,
                True,
                "",
                rank_one_fault="noncontiguous_edge_store",
            )
        )
        for rank in range(_NUM_PARTITIONS):
            result = native_path[rank]
            # Node features stay native everywhere, edge features use the Python callee everywhere.
            self.assertEqual(result["node_native_lookup"], [True] * 4)
            self.assertEqual(result["edge_native_lookup"], [False] * 4)
            self.assertEqual(result["node_fallback_warnings"], [])
            self.assertTrue(all(result["node_registered"]))
            self.assertFalse(any(result["edge_registered"]))
            self.assertGreater(result["native_feature_requests"], 0)
            self.assertGreater(result["python_feature_requests"], 0)
            # One warning per process, though the process built two sampler pairs.
            self.assertEqual(len(result["edge_fallback_warnings"]), 1)
            warning = result["edge_fallback_warnings"][0]
            self.assertIn(native_path[1]["worker_name"], warning)
            self.assertIn("not contiguous", warning)
            self.assertNotIn(native_path[0]["worker_name"], warning)
            NativeFeatureLookupParityTest._assert_same_messages(
                self, python_path[rank], result, rank
            )

    def test_one_rank_whose_node_registration_raises_makes_every_rank_fall_back(
        self,
    ) -> None:
        python_path = _run(_Config("out", True, True, True, "off"))
        native_path = _run(
            _Config(
                "out",
                True,
                True,
                True,
                "",
                rank_one_fault="raising_node_registration",
            )
        )
        for rank in range(_NUM_PARTITIONS):
            result = native_path[rank]
            self.assertEqual(result["node_native_lookup"], [False] * 4)
            self.assertEqual(result["edge_native_lookup"], [True] * 4)
            # Nothing of the failed lookup stays registered on any rank, including the one whose registration raised.
            self.assertFalse(any(result["node_registered"]))
            self.assertTrue(all(result["edge_registered"]))
            self.assertEqual(result["edge_fallback_warnings"], [])
            self.assertEqual(len(result["node_fallback_warnings"]), 1)
            self.assertIn(
                native_path[1]["worker_name"], result["node_fallback_warnings"][0]
            )
            self.assertGreater(result["python_feature_requests"], 0)
            self.assertGreater(result["native_feature_requests"], 0)
            self._assert_same_messages(python_path[rank], result, rank)


_STORE_ROWS = 40
_RAW_DTYPES: list[Optional[torch.dtype]] = [
    None,
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.float64,
]
_RAW_COLUMNS = 3
_PACKED_COLUMNS = 5


def _raw_matrix(rows: int, columns: int, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(rows + columns)
    return torch.randn(rows, columns, generator=generator).to(dtype)


def _build_store(
    raw_dtype: Optional[torch.dtype],
    raw_columns: int,
    packed: bool,
    label_columns: int,
    mapping_kind: str,
) -> tuple[FusedFeatureStore, torch.Tensor]:
    """A fused store over ``_STORE_ROWS`` ids, and the global ids it serves.

    ``tensor`` maps shuffled ids, ``offset`` maps ids from 7 with ``OffsetId2Index`` and ``none`` has no mapping.
    """
    ids = torch.arange(_STORE_ROWS)
    id2index: Any = None
    if mapping_kind == "tensor":
        ids = (
            torch.randperm(_STORE_ROWS, generator=torch.Generator().manual_seed(3))
            + 100
        )
        id2index = id2idx(ids)
    elif mapping_kind == "offset":
        ids = ids + 7
        id2index = OffsetId2Index(7)
    raw_store: Optional[Feature] = None
    if raw_dtype is not None:
        raw_store = Feature(
            _raw_matrix(_STORE_ROWS, raw_columns, raw_dtype),
            id2index=id2index,
            with_gpu=False,
            dtype=raw_dtype,
        )
    packed_store: Optional[Feature] = None
    if packed:
        packed_store = Feature(
            torch.randint(
                0,
                256,
                (_STORE_ROWS, _PACKED_COLUMNS),
                generator=torch.Generator().manual_seed(4),
                dtype=torch.uint8,
            ),
            id2index=id2index,
            with_gpu=False,
            dtype=torch.uint8,
        )
    label_store: Optional[Feature] = None
    if label_columns > 0:
        label_store = Feature(
            torch.randint(
                -(2**40),
                2**40,
                (_STORE_ROWS, label_columns),
                generator=torch.Generator().manual_seed(5),
            ),
            id2index=id2index,
            with_gpu=False,
            dtype=torch.int64,
        )
    return FusedFeatureStore(raw_store, packed_store, label_store), ids


def _register_store(
    lookup_id: int,
    input_type: Optional[Any],
    store: FusedFeatureStore,
) -> None:
    columns, row_bytes = store.served_columns()
    register_type_rows(
        lookup_id,
        input_type,
        [(column_store, offset) for column_store, offset, _ in columns],
        row_bytes,
    )


def _native_rows(
    lookup_id: int, input_type: Optional[Any], ids: torch.Tensor
) -> torch.Tensor:
    return _lookup_features_op(lookup_id, _type_key(input_type), ids)


class NativeLookupKernelTest(TestCase):
    """The C++ gather against ``FusedFeatureStore.cpu_get``, in one process."""

    def setUp(self) -> None:
        super().setUp()
        self._lookup_ids: list[int] = []

    def tearDown(self) -> None:
        for lookup_id in self._lookup_ids:
            unregister_lookup(lookup_id)
        super().tearDown()

    def _new_lookup_id(self) -> int:
        lookup_id = 7000 + len(self._lookup_ids)
        self._lookup_ids.append(lookup_id)
        return lookup_id

    def test_serves_the_bytes_of_cpu_get_for_every_store_dtype_and_id_mapping(
        self,
    ) -> None:
        for raw_dtype in _RAW_DTYPES:
            for raw_columns in (_RAW_COLUMNS, 0):
                if raw_dtype is None and raw_columns == 0:
                    continue
                for packed in (False, True):
                    for label_columns in (0, 1, 3):
                        if raw_dtype is None and not packed and label_columns == 0:
                            continue
                        for mapping_kind in ("tensor", "offset", "none"):
                            with self.subTest(
                                raw_dtype=raw_dtype,
                                raw_columns=raw_columns,
                                packed=packed,
                                label_columns=label_columns,
                                mapping_kind=mapping_kind,
                            ):
                                self._assert_native_equals_cpu_get(
                                    raw_dtype,
                                    raw_columns,
                                    packed,
                                    label_columns,
                                    mapping_kind,
                                )

    def _assert_native_equals_cpu_get(
        self,
        raw_dtype: Optional[torch.dtype],
        raw_columns: int,
        packed: bool,
        label_columns: int,
        mapping_kind: str,
    ) -> None:
        store, store_ids = _build_store(
            raw_dtype, raw_columns, packed, label_columns, mapping_kind
        )
        columns, _ = store.served_columns()
        for column_store, _, layout_dtype in columns:
            self.assertIsNone(unsupported_store_reason(column_store, layout_dtype))
        lookup_id = self._new_lookup_id()
        _register_store(lookup_id, None, store)
        generator = torch.Generator().manual_seed(9)
        # Shuffled and repeated ids, including the first and last of the store.
        positions = torch.cat(
            [
                torch.tensor([0, _STORE_ROWS - 1, 0]),
                torch.randint(0, _STORE_ROWS, (30,), generator=generator),
            ]
        )
        ids = store_ids[positions]
        self.assertTrue(
            torch.equal(_native_rows(lookup_id, None, ids), store.cpu_get(ids))
        )
        no_ids = torch.empty(0, dtype=torch.int64)
        self.assertEqual(
            _native_rows(lookup_id, None, no_ids).shape,
            store.cpu_get(no_ids).shape,
        )

    def test_types_with_colliding_names_are_served_from_their_own_stores(self) -> None:
        lookup_id = self._new_lookup_id()
        first_type = ("a-b", "c", "d")
        second_type = ("a", "b-c", "d")
        colon_type = ("1:a", "2", "b:3")
        stores: dict[tuple[str, str, str], FusedFeatureStore] = {}
        for index, input_type in enumerate((first_type, second_type, colon_type)):
            stores[input_type], _ = _build_store(
                torch.float32, 2 + index, index != 1, 0, "offset"
            )
            _register_store(lookup_id, input_type, stores[input_type])
        ids = torch.tensor([7, 46, 30, 7])
        served = {}
        for input_type in stores:
            served[input_type] = _native_rows(lookup_id, input_type, ids)
        for input_type, store in stores.items():
            self.assertTrue(torch.equal(served[input_type], store.cpu_get(ids)))
        self.assertNotEqual(served[first_type].shape, served[second_type].shape)
        # A type that was never registered is not served.
        with self.assertRaises(RuntimeError):
            _native_rows(lookup_id, ("a", "b", "c"), ids)

    def test_ids_outside_the_store_raise(self) -> None:
        store, _ = _build_store(torch.float32, _RAW_COLUMNS, True, 1, "offset")
        lookup_id = self._new_lookup_id()
        _register_store(lookup_id, None, store)
        for bad_id in (6, 7 + _STORE_ROWS):
            with self.assertRaises(RuntimeError):
                _native_rows(lookup_id, None, torch.tensor([8, bad_id]))

    def test_unregistered_lookups_raise(self) -> None:
        store, _ = _build_store(torch.float32, _RAW_COLUMNS, False, 0, "none")
        lookup_id = self._new_lookup_id()
        _register_store(lookup_id, None, store)
        ids = torch.tensor([1, 2])
        self.assertEqual(_native_rows(lookup_id, None, ids).shape[0], 2)
        unregister_lookup(lookup_id)
        with self.assertRaises(RuntimeError):
            _native_rows(lookup_id, None, ids)


class TypeKeyTest(TestCase):
    def test_matches_the_documented_examples(self) -> None:
        self.assertEqual(_type_key(None), "")
        self.assertEqual(_type_key("user"), "4:user")
        self.assertEqual(_type_key(("user", "to", "story")), "4:user2:to5:story")

    def test_no_two_types_share_a_key(self) -> None:
        types: list[Optional[Union[str, tuple[str, str, str]]]] = [
            None,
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
        keys = [_type_key(input_type) for input_type in types]
        self.assertEqual(len(set(keys)), len(types))


class UnsupportedStoreReasonTest(TestCase):
    def _store(
        self,
        tensor: torch.Tensor,
        id2index: Any = None,
        dtype: torch.dtype = torch.float32,
    ) -> Feature:
        return Feature(tensor, id2index=id2index, with_gpu=False, dtype=dtype)

    def test_supported_stores_have_no_reason(self) -> None:
        raw = torch.randn(10, 3)
        self.assertIsNone(unsupported_store_reason(self._store(raw), torch.float32))
        self.assertIsNone(
            unsupported_store_reason(self._store(raw, OffsetId2Index(5)), torch.float32)
        )
        self.assertIsNone(
            unsupported_store_reason(
                self._store(raw, id2idx(torch.randperm(10))), torch.float32
            )
        )
        # A 0-D integer tensor offset is as good as an int.
        self.assertIsNone(
            unsupported_store_reason(
                self._store(raw, OffsetId2Index(torch.tensor(5))), torch.float32
            )
        )

    def test_a_non_contiguous_tensor_is_unsupported(self) -> None:
        raw = torch.randn(10, 3).t().contiguous().t()
        self.assertFalse(raw.is_contiguous())
        store = self._store(raw)
        # Feature copies into shared memory, which may make it contiguous; keep the tensor under test.
        store.feature_tensor = raw
        self.assertIn(
            "contiguous", unsupported_store_reason(store, torch.float32) or ""
        )

    def test_a_layout_dtype_that_differs_from_the_tensor_is_unsupported(self) -> None:
        node_labels = self._store(
            torch.arange(20, dtype=torch.int32).reshape(10, 2), dtype=torch.int32
        )
        reason = unsupported_store_reason(node_labels, torch.int64)
        self.assertIsNotNone(reason)
        self.assertIn("int32", reason or "")

    def test_a_non_integer_range_offset_is_unsupported(self) -> None:
        raw = torch.randn(10, 3)
        for offset in (5.5, torch.tensor(5.5), torch.tensor([5, 6]), True):
            with self.subTest(offset=offset):
                self.assertIsNotNone(
                    unsupported_store_reason(
                        self._store(raw, OffsetId2Index(offset)), torch.float32
                    )
                )

    def test_an_id_to_index_tensor_that_is_not_int64_is_unsupported(self) -> None:
        raw = torch.randn(10, 3)
        store = self._store(raw, torch.arange(10))
        store.id2index = torch.arange(10, dtype=torch.int32)
        self.assertIsNotNone(unsupported_store_reason(store, torch.float32))


class RegisterNativeLookupTest(TestCase):
    def test_a_malformed_store_gives_a_reason_and_registers_nothing(self) -> None:
        # One rank raising here would leave the others waiting in the all-ranks check.
        owner = torch.zeros(4, dtype=torch.int64)
        node_labels = Feature(
            torch.arange(4).unsqueeze(1),
            id2index=torch.arange(4),
            with_gpu=False,
            dtype=torch.int64,
        )
        store = FusedFeatureStore(None, None, node_labels)
        with mock.patch.object(fused_feature_module, "rpc_register", return_value=8301):
            feature = FusedDistFeature(
                1,
                0,
                store,
                owner,
                mock.Mock(spec=RpcDataPartitionRouter),
                torch.device("cpu"),
            )
        # A 1-D label tensor, which reading the served layout cannot handle.
        node_labels.feature_tensor = torch.arange(4)

        reason = feature.register_native_lookup()

        self.assertIsNotNone(reason)
        self.assertFalse(_is_registered(8301, None))


if __name__ == "__main__":
    absltest.main()
