import asyncio
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, Mock, patch

import torch
from graphlearn_torch.data import Feature
from graphlearn_torch.distributed.rpc import RpcDataPartitionRouter
from graphlearn_torch.sampler import (
    HeteroSamplerOutput,
    NodeSamplerInput,
    SamplerOutput,
)
from graphlearn_torch.typing import as_str

from gigl.distributed.base_sampler import (
    BaseDistNeighborSampler,
    FeatureRequest,
    SampleLoopInputs,
    _stable_unique_preserve_order,
)
from gigl.distributed.sampler import (
    NEGATIVE_LABEL_METADATA_KEY,
    NODE_PACKED_FEATURES_METADATA_KEY,
    POSITIVE_LABEL_METADATA_KEY,
    ABLPNodeSamplerInput,
)
from gigl.distributed.utils.fused_feature import (
    FusedDistFeature,
    build_fused_dist_feature,
)
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from tests.test_assets.test_case import TestCase

_USER = NodeType("user")
_ITEM = NodeType("item")
_BUYS = Relation("buys")
_CLICKS = Relation("clicks")
_FRIEND = Relation("friend")
_USER_BUYS_ITEM = EdgeType(_USER, _BUYS, _ITEM)
_USER_CLICKS_ITEM = EdgeType(_USER, _CLICKS, _ITEM)
_USER_FRIEND_USER = EdgeType(_USER, _FRIEND, _USER)


def _build_sampler_input(
    num_nodes: int = 4,
) -> ABLPNodeSamplerInput:
    """Builds a simple ABLPNodeSamplerInput for testing with two edge types."""
    node = torch.arange(num_nodes)
    positive_label_by_edge_types = {
        _USER_BUYS_ITEM: torch.arange(100, 100 + num_nodes).unsqueeze(1),
        _USER_CLICKS_ITEM: torch.arange(200, 200 + num_nodes).unsqueeze(1),
    }
    negative_label_by_edge_types = {
        _USER_BUYS_ITEM: torch.arange(300, 300 + num_nodes).unsqueeze(1),
        _USER_CLICKS_ITEM: torch.arange(400, 400 + num_nodes).unsqueeze(1),
    }
    return ABLPNodeSamplerInput(
        node=node,
        input_type=_USER,
        positive_label_by_edge_types=positive_label_by_edge_types,
        negative_label_by_edge_types=negative_label_by_edge_types,
    )


class TestABLPNodeSamplerInput(TestCase):
    def test_construction_and_properties(self) -> None:
        node = torch.tensor([10, 20, 30])
        positive_labels = {_USER_BUYS_ITEM: torch.tensor([[1], [2], [3]])}
        negative_labels = {_USER_CLICKS_ITEM: torch.tensor([[4], [5], [6]])}

        sampler_input = ABLPNodeSamplerInput(
            node=node,
            input_type=_USER,
            positive_label_by_edge_types=positive_labels,
            negative_label_by_edge_types=negative_labels,
        )

        self.assert_tensor_equality(sampler_input.node, node)
        self.assertEqual(sampler_input.input_type, _USER)
        self.assertEqual(
            set(sampler_input.positive_label_by_edge_types.keys()),
            {_USER_BUYS_ITEM},
        )
        self.assert_tensor_equality(
            sampler_input.positive_label_by_edge_types[_USER_BUYS_ITEM],
            positive_labels[_USER_BUYS_ITEM],
        )
        self.assertEqual(
            set(sampler_input.negative_label_by_edge_types.keys()),
            {_USER_CLICKS_ITEM},
        )
        self.assert_tensor_equality(
            sampler_input.negative_label_by_edge_types[_USER_CLICKS_ITEM],
            negative_labels[_USER_CLICKS_ITEM],
        )

    def test_len(self) -> None:
        for num_nodes in (1, 4, 10):
            sampler_input = _build_sampler_input(num_nodes=num_nodes)
            self.assertEqual(len(sampler_input), num_nodes)

    def test_getitem_with_tensor_index(self) -> None:
        sampler_input = _build_sampler_input(num_nodes=4)
        index = torch.tensor([0, 2])
        sliced = sampler_input[index]

        self.assertIsInstance(sliced, ABLPNodeSamplerInput)
        self.assert_tensor_equality(sliced.node, torch.tensor([0, 2]))
        self.assertEqual(sliced.input_type, _USER)
        self.assert_tensor_equality(
            sliced.positive_label_by_edge_types[_USER_BUYS_ITEM],
            torch.tensor([[100], [102]]),
        )
        self.assert_tensor_equality(
            sliced.positive_label_by_edge_types[_USER_CLICKS_ITEM],
            torch.tensor([[200], [202]]),
        )
        self.assert_tensor_equality(
            sliced.negative_label_by_edge_types[_USER_BUYS_ITEM],
            torch.tensor([[300], [302]]),
        )
        self.assert_tensor_equality(
            sliced.negative_label_by_edge_types[_USER_CLICKS_ITEM],
            torch.tensor([[400], [402]]),
        )

    def test_getitem_with_list_index(self) -> None:
        sampler_input = _build_sampler_input(num_nodes=4)
        sliced = sampler_input[[1]]

        self.assertIsInstance(sliced, ABLPNodeSamplerInput)
        self.assertTrue(torch.equal(sliced.node, torch.tensor([1])))
        self.assert_tensor_equality(
            sliced.positive_label_by_edge_types[_USER_BUYS_ITEM], torch.tensor([[101]])
        )
        self.assert_tensor_equality(
            sliced.negative_label_by_edge_types[_USER_CLICKS_ITEM],
            torch.tensor([[401]]),
        )

    def test_share_memory(self) -> None:
        sampler_input = _build_sampler_input(num_nodes=3)
        result = sampler_input.share_memory()

        self.assertIs(result, sampler_input)
        self.assertTrue(sampler_input.node.is_shared())
        self.assertTrue(
            sampler_input.positive_label_by_edge_types[_USER_BUYS_ITEM].is_shared()
        )
        self.assertTrue(
            sampler_input.positive_label_by_edge_types[_USER_CLICKS_ITEM].is_shared()
        )
        self.assertTrue(
            sampler_input.negative_label_by_edge_types[_USER_BUYS_ITEM].is_shared()
        )
        self.assertTrue(
            sampler_input.negative_label_by_edge_types[_USER_CLICKS_ITEM].is_shared()
        )


def _build_sampler_stub(edge_dir: str = "out") -> BaseDistNeighborSampler:
    """Build a minimal BaseGiGLSampler stub for testing shared utilities."""
    sampler = BaseDistNeighborSampler.__new__(BaseDistNeighborSampler)
    sampler.device = torch.device("cpu")
    sampler.edge_dir = edge_dir
    # What the real constructor sets when sampling statistics are off.
    sampler._stats = None
    sampler._frontier_stats = None
    sampler._loop_lag_probe = None
    sampler._rpc_stats_enabled = False
    sampler._feature_fetch_client = None
    return sampler


class TestBaseGiGLSamplerPreparation(TestCase):
    def test_stable_unique_preserves_first_occurrence_order(self) -> None:
        self.assert_tensor_equality(
            _stable_unique_preserve_order(torch.tensor([7, 3, 7, 5, 3, 9])),
            torch.tensor([7, 3, 5, 9]),
        )

    def test_stable_unique_requires_one_dimensional_tensor(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected a 1-D tensor"):
            _stable_unique_preserve_order(torch.tensor([[1, 2], [3, 4]]))

    def test_prepare_ablp_inputs_dedupes_same_type_seeds_and_keeps_anchors_first(
        self,
    ) -> None:
        sampler = _build_sampler_stub(edge_dir="out")
        positive_labels = {
            _USER_FRIEND_USER: torch.tensor([[11, 12], [-1, 13], [-1, -1]])
        }
        negative_labels = {
            _USER_FRIEND_USER: torch.tensor([[13, 14], [10, -1], [-1, -1]])
        }
        sampler_input = ABLPNodeSamplerInput(
            node=torch.tensor([10, 11, 10]),
            input_type=_USER,
            positive_label_by_edge_types=positive_labels,
            negative_label_by_edge_types=negative_labels,
        )

        sample_loop_inputs = sampler._prepare_ablp_inputs(
            inputs=sampler_input,
            input_seeds=sampler_input.node,
            input_type=_USER,
        )

        nodes_to_sample = sample_loop_inputs.nodes_to_sample
        assert isinstance(nodes_to_sample, Mapping)
        self.assertEqual(set(nodes_to_sample.keys()), {_USER})
        self.assert_tensor_equality(
            nodes_to_sample[_USER],  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
            torch.tensor([10, 11, 12, 13, 14]),
        )
        self.assert_tensor_equality(
            sample_loop_inputs.metadata[
                f"{POSITIVE_LABEL_METADATA_KEY}{str(tuple(_USER_FRIEND_USER))}"
            ],
            positive_labels[_USER_FRIEND_USER],
        )
        self.assert_tensor_equality(
            sample_loop_inputs.metadata[
                f"{NEGATIVE_LABEL_METADATA_KEY}{str(tuple(_USER_FRIEND_USER))}"
            ],
            negative_labels[_USER_FRIEND_USER],
        )

    def test_prepare_ablp_inputs_dedupes_cross_type_supervision_nodes(self) -> None:
        sampler = _build_sampler_stub(edge_dir="out")
        sampler_input = ABLPNodeSamplerInput(
            node=torch.tensor([4, 5]),
            input_type=_USER,
            positive_label_by_edge_types={
                _USER_BUYS_ITEM: torch.tensor([[20, 21], [20, -1]])
            },
            negative_label_by_edge_types={
                _USER_BUYS_ITEM: torch.tensor([[21, 22], [-1, 20]])
            },
        )

        sample_loop_inputs = sampler._prepare_ablp_inputs(
            inputs=sampler_input,
            input_seeds=sampler_input.node,
            input_type=_USER,
        )

        nodes_to_sample = sample_loop_inputs.nodes_to_sample
        assert isinstance(nodes_to_sample, Mapping)
        self.assertEqual(set(nodes_to_sample.keys()), {_USER, _ITEM})
        self.assert_tensor_equality(
            nodes_to_sample[_USER],  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
            torch.tensor([4, 5]),
        )
        self.assert_tensor_equality(
            nodes_to_sample[_ITEM],  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
            torch.tensor([20, 21, 22]),
        )

    def test_prepare_sample_loop_inputs_homogeneous(self) -> None:
        """Standard NodeSamplerInput with no input_type returns a tensor."""
        sampler = _build_sampler_stub()
        inputs = NodeSamplerInput(
            node=torch.tensor([10, 20, 30]),
            input_type=None,
        )

        result = sampler._prepare_sample_loop_inputs(inputs)

        self.assertIsInstance(result, SampleLoopInputs)
        assert isinstance(result.nodes_to_sample, torch.Tensor)
        self.assert_tensor_equality(result.nodes_to_sample, torch.tensor([10, 20, 30]))
        self.assertEqual(result.metadata, {})

    def test_prepare_sample_loop_inputs_heterogeneous(self) -> None:
        """Standard NodeSamplerInput with input_type returns a dict."""
        sampler = _build_sampler_stub()
        inputs = NodeSamplerInput(
            node=torch.tensor([1, 2]),
            input_type=_USER,
        )

        result = sampler._prepare_sample_loop_inputs(inputs)

        self.assertIsInstance(result, SampleLoopInputs)
        assert isinstance(result.nodes_to_sample, Mapping)
        self.assertEqual(set(result.nodes_to_sample.keys()), {_USER})
        self.assert_tensor_equality(result.nodes_to_sample[_USER], torch.tensor([1, 2]))  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
        self.assertEqual(result.metadata, {})


class _CountingFusedDistFeature(FusedDistFeature):
    """Records the node types a batch requests."""

    requested_types: list[Optional[str]]

    def async_get(self, ids, input_type=None, timings=None):  # type: ignore[override]
        self.requested_types.append(input_type)
        return super().async_get(ids, input_type, timings)


def _fused_node_lookup(
    features: dict[str, torch.Tensor], node_labels: dict[str, torch.Tensor]
) -> FusedDistFeature:
    """A single-partition fused lookup over the given per-type features and node labels."""
    owner = torch.zeros(4, dtype=torch.long)

    def store(values: torch.Tensor, dtype: Optional[torch.dtype]) -> Feature:
        return Feature(values, id2index=torch.arange(4), with_gpu=False, dtype=dtype)

    with patch("gigl.distributed.utils.fused_feature.rpc_register"):
        lookup = build_fused_dist_feature(
            1,
            0,
            {key: store(value, None) for key, value in features.items()},
            None,
            {key: owner for key in features.keys() | node_labels.keys()},
            Mock(spec=RpcDataPartitionRouter),
            node_labels={
                key: store(value, torch.int64) for key, value in node_labels.items()
            },
        )
    assert lookup is not None
    lookup.__class__ = _CountingFusedDistFeature
    lookup.requested_types = []
    return lookup


class TestCollateFnNodeLabels(TestCase):
    def _collate(
        self,
        lookup: FusedDistFeature,
        output: "SamplerOutput | HeteroSamplerOutput",
        is_hetero: bool,
    ) -> dict[str, torch.Tensor]:
        sampler = _build_sampler_stub()
        sampler.dist_graph = SimpleNamespace(data_cls="hetero" if is_hetero else "homo")
        sampler.with_edge = False
        sampler.edge_types = []
        sampler.dist_node_feature = lookup
        sampler.dist_edge_feature = None
        return asyncio.run(sampler._collate_fn(output))

    def test_labels_are_kept_for_the_seed_type_only(self) -> None:
        # "item" has features and labels, "tag" has labels only; the seeds are "user".
        lookup = _fused_node_lookup(
            features={"user": torch.rand(4, 2), "item": torch.rand(4, 2)},
            node_labels={
                "user": torch.tensor([[1], [2], [3], [4]]),
                "item": torch.tensor([[5], [6], [7], [8]]),
                "tag": torch.tensor([[9], [9], [9], [9]]),
            },
        )
        nodes = torch.tensor([2, 0])
        output = HeteroSamplerOutput(
            node={"user": nodes, "item": nodes, "tag": nodes},
            row={},
            col={},
            edge=None,
            input_type="user",
        )

        result = self._collate(lookup, output, is_hetero=True)

        self.assertEqual(result["user.nlabels"].tolist(), [3, 1])
        self.assertEqual(result["user.nfeats"].shape, (2, 2))
        self.assertEqual(result["item.nfeats"].shape, (2, 2))
        self.assertNotIn("item.nlabels", result)
        self.assertNotIn("tag.nlabels", result)
        self.assertNotIn("tag.nfeats", result)
        self.assertCountEqual(lookup.requested_types, ["user", "item"])

    def test_a_label_only_seed_type_is_requested(self) -> None:
        lookup = _fused_node_lookup(
            features={},
            node_labels={"user": torch.tensor([[1, 5], [2, 6], [3, 7], [4, 8]])},
        )
        output = HeteroSamplerOutput(
            node={"user": torch.tensor([3, 1])},
            row={},
            col={},
            edge=None,
            input_type="user",
        )

        result = self._collate(lookup, output, is_hetero=True)

        self.assertEqual(result["user.nlabels"].tolist(), [[4, 8], [2, 6]])
        self.assertNotIn("user.nfeats", result)

    def test_homogeneous_labels_are_squeezed_to_one_dimension(self) -> None:
        lookup = _fused_node_lookup(
            features={}, node_labels={"user": torch.tensor([[1], [2], [3], [4]])}
        )
        # A homogeneous store is keyed by a single FusedFeatureStore rather than by type.
        lookup.local_feature = lookup.local_feature["user"]
        lookup.feature_pb = lookup.feature_pb["user"]
        lookup.data_cls = "homo"
        output = SamplerOutput(
            node=torch.tensor([3, 1]),
            row=torch.tensor([0]),
            col=torch.tensor([1]),
            edge=None,
        )

        result = self._collate(lookup, output, is_hetero=False)

        self.assertEqual(result["nlabels"].tolist(), [4, 2])


class TestCollateFnFeatureRequests(TestCase):
    def test_collate_fetches_every_feature_lookup_through_one_call(self) -> None:
        user_edge_type = EdgeType(_USER, Relation("buys"), NodeType("item"))
        sampler = _build_sampler_stub()
        sampler.dist_graph = SimpleNamespace(data_cls="hetero")
        sampler.with_edge = True
        sampler.edge_types = [user_edge_type]
        sampler.dist_node_feature = SimpleNamespace(
            local_feature={
                _USER: SimpleNamespace(has_features=True),
                NodeType("item"): SimpleNamespace(has_features=True),
            }
        )
        sampler.dist_edge_feature = SimpleNamespace(
            local_feature={user_edge_type: SimpleNamespace(has_features=True)}
        )
        user_rows = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        user_labels = torch.tensor([[7], [8]])
        # The item type has only a packed sidecar, so its raw matrix has no columns.
        item_rows = torch.zeros(2, 0)
        item_packed = torch.tensor([[5, 6], [7, 8]], dtype=torch.uint8)
        edge_rows = torch.tensor([[9.0], [10.0]])
        fetch = AsyncMock(
            return_value=[
                (user_rows, None, user_labels),
                (item_rows, item_packed, None),
                (edge_rows, None, None),
            ]
        )
        sampler._fetch_features = fetch  # ty: ignore[invalid-assignment]
        user_ids = torch.tensor([4, 2])
        item_ids = torch.tensor([3, 1])
        edge_ids = torch.tensor([0, 5])
        output = HeteroSamplerOutput(
            node={_USER: user_ids, NodeType("item"): item_ids},
            row={user_edge_type: torch.tensor([0, 1])},
            col={user_edge_type: torch.tensor([1, 0])},
            edge={user_edge_type: edge_ids},
            input_type=_USER,
        )

        result = asyncio.run(sampler._collate_fn(output))

        fetch.assert_awaited_once()
        assert fetch.await_args is not None
        requests = fetch.await_args.args[0]
        self.assertEqual(len(requests), 3)
        for request in requests:
            self.assertIsInstance(request, FeatureRequest)
            self.assertEqual(request.ids.dtype, torch.long)
        self.assertEqual(
            [(r.kind, r.entity_type, r.with_node_labels) for r in requests],
            [
                ("node", _USER, True),
                ("node", NodeType("item"), False),
                ("edge", user_edge_type, False),
            ],
        )
        self.assert_tensor_equality(requests[0].ids, user_ids)
        self.assert_tensor_equality(requests[1].ids, item_ids)
        self.assert_tensor_equality(requests[2].ids, edge_ids)
        self.assert_tensor_equality(result["user.nfeats"], user_rows)
        self.assert_tensor_equality(result["user.nlabels"], torch.tensor([7, 8]))
        self.assert_tensor_equality(result["item.nfeats"], item_rows)
        self.assert_tensor_equality(
            result[f"#META.{NODE_PACKED_FEATURES_METADATA_KEY}.item"], item_packed
        )
        self.assert_tensor_equality(
            result[f"{as_str(user_edge_type)}.efeats"], edge_rows
        )
        edge_prefix = as_str(user_edge_type)
        self.assertEqual(
            set(result),
            {
                "#IS_HETERO",
                "user.ids",
                "item.ids",
                f"{edge_prefix}.rows",
                f"{edge_prefix}.cols",
                f"{edge_prefix}.eids",
                f"{edge_prefix}.efeats",
                "user.nfeats",
                "user.nlabels",
                "item.nfeats",
                f"#META.{NODE_PACKED_FEATURES_METADATA_KEY}.item",
            },
        )


class _FakeFusedFeature:
    """Starts lookups without finishing them until the whole batch is started, then finishes them in reverse."""

    def __init__(self, expected_lookups: int) -> None:
        self.expected_lookups = expected_lookups
        self.started: list[torch.Tensor] = []
        self.futures: list[torch.futures.Future] = []

    def async_get(
        self, ids: torch.Tensor, entity_type: Optional[str]
    ) -> torch.futures.Future:
        future: torch.futures.Future = torch.futures.Future()
        self.started.append(ids)
        self.futures.append(future)
        if len(self.started) == self.expected_lookups:
            for position in reversed(range(len(self.futures))):
                self.futures[position].set_result(
                    (self.started[position].unsqueeze(1), None, None)
                )
        return future


class TestFetchFeaturesDefaultHook(TestCase):
    def test_every_lookup_is_started_before_any_is_awaited_and_results_keep_request_order(
        self,
    ) -> None:
        node_store = _FakeFusedFeature(expected_lookups=3)
        sampler = _build_sampler_stub()
        sampler.dist_node_feature = node_store
        sampler.dist_edge_feature = node_store
        requests = [
            FeatureRequest("node", _USER, torch.tensor([1, 2]), True),
            FeatureRequest("edge", None, torch.tensor([3]), False),
            FeatureRequest("node", None, torch.tensor([4, 5, 6]), False),
        ]

        async def run() -> list:
            # A hook that awaited each lookup before starting the next would never finish.
            return await asyncio.wait_for(sampler._fetch_features(requests), timeout=5)

        results = asyncio.run(run())

        self.assertEqual(len(results), 3)
        for request, (rows, packed, labels) in zip(requests, results):
            self.assert_tensor_equality(rows, request.ids.unsqueeze(1))
            self.assertIsNone(packed)
            self.assertIsNone(labels)
