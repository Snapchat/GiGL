"""
Tests for heterodata_to_graph_transformer_input transform.
"""

from typing import Literal, Optional, cast

import torch
import torch.nn as nn
from absl.testing import absltest
from parameterized import param, parameterized
from torch_geometric.data import HeteroData

from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.transforms.graph_transformer import (
    _build_sequence_layout_from_ppr_edges,
    _get_k_hop_neighbors_sparse,
    build_ppr_sequence_grids,
    get_node_global_ids_dict,
    heterodata_to_graph_transformer_input,
    lookup_csr_values,
    lookup_csr_values_without_host_sync,
    tensors_to_graph_transformer_input,
)
from tests.test_assets.test_case import TestCase


def create_simple_hetero_data() -> HeteroData:
    """Create a simple heterogeneous graph for testing.

    Graph structure:
        user0 -- item0
        user1 -- item0, item1
        user2 -- item1

    With reverse edges.
    """
    data = HeteroData()

    # Node features
    data["user"].x = torch.randn(3, 16)  # 3 users with 16-dim features
    data["item"].x = torch.randn(2, 16)  # 2 items with 16-dim features

    # Edges: user -> item
    data["user", "buys", "item"].edge_index = torch.tensor(
        [
            [0, 1, 1, 2],  # source (user)
            [0, 0, 1, 1],  # target (item)
        ]
    )

    # Reverse edges: item -> user
    data["item", "bought_by", "user"].edge_index = torch.tensor(
        [
            [0, 0, 1, 1],  # source (item)
            [0, 1, 1, 2],  # target (user)
        ]
    )

    return data


def create_larger_hetero_data(num_users: int = 10, num_items: int = 5) -> HeteroData:
    """Create a larger heterogeneous graph for testing."""
    data = HeteroData()

    # Node features
    data["user"].x = torch.randn(num_users, 32)
    data["item"].x = torch.randn(num_items, 32)

    # Create random edges (each user connects to ~2 items on average)
    num_edges = num_users * 2
    src = torch.randint(0, num_users, (num_edges,))
    dst = torch.randint(0, num_items, (num_edges,))

    data["user", "buys", "item"].edge_index = torch.stack([src, dst])
    data["item", "bought_by", "user"].edge_index = torch.stack([dst, src])

    return data


def create_ppr_sequence_hetero_data() -> HeteroData:
    """Create a graph with explicit PPR edges for sequence-construction tests."""
    data = HeteroData()

    data["user"].x = torch.tensor([[10.0, 0.0], [11.0, 0.0]])
    data["item"].x = torch.tensor([[0.0, 20.0], [0.0, 21.0]])

    data["user", "ppr", "item"].edge_index = torch.tensor(
        [
            [0, 0, 1],
            [1, 0, 0],
        ]
    )
    data["user", "ppr", "item"].edge_attr = torch.tensor([0.9, 0.6, 0.8])

    data["user", "ppr", "user"].edge_index = torch.tensor(
        [
            [0, 1],
            [1, 0],
        ]
    )
    data["user", "ppr", "user"].edge_attr = torch.tensor([0.4, 0.3])

    homo_data = data.to_homogeneous()
    node_type_order = list(getattr(homo_data, "_node_type_names", data.node_types))
    offsets = {}
    offset = 0
    for node_type in node_type_order:
        offsets[node_type] = offset
        offset += data[node_type].num_nodes

    total_nodes = homo_data.num_nodes
    hop_distance = torch.zeros((total_nodes, total_nodes), dtype=torch.float)

    user0_idx = offsets["user"] + 0
    user1_idx = offsets["user"] + 1
    item0_idx = offsets["item"] + 0
    item1_idx = offsets["item"] + 1

    hop_distance[user0_idx, user0_idx] = 0.0
    hop_distance[user0_idx, user1_idx] = 1.0
    hop_distance[user0_idx, item0_idx] = 2.0
    hop_distance[user0_idx, item1_idx] = 3.0

    hop_distance[user1_idx, user0_idx] = 1.0
    hop_distance[user1_idx, user1_idx] = 0.0
    hop_distance[user1_idx, item0_idx] = 4.0
    hop_distance[user1_idx, item1_idx] = 5.0

    data.hop_distance = hop_distance.to_sparse_csr()

    return data


def _dense_nonmissing_mask_from_indices(
    pairwise_nonmissing_indices: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    dense_mask = torch.zeros(
        (batch_size, seq_len, seq_len),
        dtype=torch.bool,
        device=device,
    )
    if pairwise_nonmissing_indices is None or pairwise_nonmissing_indices.numel() == 0:
        return dense_mask
    dense_mask[
        pairwise_nonmissing_indices[:, 0],
        pairwise_nonmissing_indices[:, 1],
        pairwise_nonmissing_indices[:, 2],
    ] = True
    return dense_mask


def create_directed_chain_data() -> HeteroData:
    """Create a directed chain 0 -> 1 -> 2 for sampling direction tests."""
    data = HeteroData()
    data["user"].x = torch.tensor([[10.0], [11.0], [12.0]])
    data["user", "to", "user"].edge_index = torch.tensor(
        [
            [0, 1],
            [1, 2],
        ]
    )
    return data


def create_hop_order_priority_data() -> HeteroData:
    """Create data where node-id ordering conflicts with hop ordering."""
    data = HeteroData()
    data["user"].x = torch.arange(6, dtype=torch.float).unsqueeze(1)
    data["user", "to", "user"].edge_index = torch.tensor(
        [
            [3, 3, 4, 5],
            [4, 5, 0, 1],
        ]
    )
    return data


def create_hop_order_priority_cycle_data() -> HeteroData:
    """Create data where traversal can cycle back to the anchor."""
    data = HeteroData()
    data["user"].x = torch.arange(6, dtype=torch.float).unsqueeze(1)
    data["user", "to", "user"].edge_index = torch.tensor(
        [
            [3, 3, 4, 4, 5, 5],
            [4, 5, 0, 3, 1, 3],
        ]
    )
    return data


class TestGetKHopNeighborsSparse(TestCase):
    """Tests for _get_k_hop_neighbors_sparse helper function."""

    def test_one_hop(self):
        """Test 1-hop neighbor extraction with sparse implementation."""
        # Simple chain: 0 -> 1 -> 2 -> 3
        edge_index = torch.tensor(
            [
                [0, 1, 2],
                [1, 2, 3],
            ]
        )
        anchor_indices = torch.tensor([0])

        reachable = _get_k_hop_neighbors_sparse(
            anchor_indices=anchor_indices,
            edge_index=edge_index,
            num_nodes=4,
            k=1,
            device=torch.device("cpu"),
        )

        # Should include anchor (0) and 1-hop neighbor (1)
        mask_indices = reachable.indices()
        nodes_reached = mask_indices[1].tolist()
        self.assertIn(0, nodes_reached)  # anchor
        self.assertIn(1, nodes_reached)  # 1-hop neighbor

    def test_two_hop(self):
        """Test 2-hop neighbor extraction with sparse implementation."""
        # Simple chain: 0 -> 1 -> 2 -> 3
        edge_index = torch.tensor(
            [
                [0, 1, 2],
                [1, 2, 3],
            ]
        )
        anchor_indices = torch.tensor([0])

        reachable = _get_k_hop_neighbors_sparse(
            anchor_indices=anchor_indices,
            edge_index=edge_index,
            num_nodes=4,
            k=2,
            device=torch.device("cpu"),
        )

        # Should include anchor (0), 1-hop (1), and 2-hop (2)
        mask_indices = reachable.indices()
        nodes_reached = mask_indices[1].tolist()
        self.assertIn(0, nodes_reached)  # anchor
        self.assertIn(1, nodes_reached)  # 1-hop
        self.assertIn(2, nodes_reached)  # 2-hop
        self.assertNotIn(3, nodes_reached)  # 3-hop, not reachable

    def test_batched_anchors(self):
        """Test sparse k-hop with multiple anchors."""
        # Star graph: center (0) connects to 1, 2, 3, 4
        edge_index = torch.tensor(
            [
                [0, 0, 0, 0, 1, 2, 3, 4],
                [1, 2, 3, 4, 0, 0, 0, 0],
            ]
        )
        anchor_indices = torch.tensor([1, 2])  # Two anchors

        reachable = _get_k_hop_neighbors_sparse(
            anchor_indices=anchor_indices,
            edge_index=edge_index,
            num_nodes=5,
            k=2,
            device=torch.device("cpu"),
        )

        # Both anchors should reach center (0) in 1 hop
        # And reach other leaf nodes in 2 hops
        self.assertTrue(reachable._nnz() > 0)

    def test_disconnected_node(self):
        """Test neighbor extraction for disconnected node."""
        edge_index = torch.tensor(
            [
                [1],
                [2],
            ]
        )
        anchor_indices = torch.tensor([0])  # Node 0 is disconnected

        reachable = _get_k_hop_neighbors_sparse(
            anchor_indices=anchor_indices,
            edge_index=edge_index,
            num_nodes=3,
            k=2,
            device=torch.device("cpu"),
        )

        # Only anchor itself should be reachable
        mask_indices = reachable.indices()
        nodes_reached = mask_indices[1].tolist()
        self.assertEqual(nodes_reached, [0])


class TestLookupCsrValuesWithoutHostSync(TestCase):
    def test_matches_lookup_csr_values(self) -> None:
        generator = torch.Generator().manual_seed(0)
        dense = torch.randint(1, 5, (30, 40), generator=generator).float()
        dense[torch.rand(30, 40, generator=generator) < 0.8] = 0.0
        matrix = dense.to_sparse_csr()
        rows = torch.randint(0, 30, (500,), generator=generator)
        cols = torch.randint(0, 40, (500,), generator=generator)
        actual = lookup_csr_values_without_host_sync(matrix, rows, cols)
        torch.testing.assert_close(actual, lookup_csr_values(matrix, rows, cols))
        torch.testing.assert_close(actual, dense[rows, cols])

    def test_unsorted_columns_within_a_row(self) -> None:
        matrix = torch.sparse_csr_tensor(
            crow_indices=torch.tensor([0, 2, 3]),
            col_indices=torch.tensor([2, 0, 1]),
            values=torch.tensor([5.0, 7.0, 9.0]),
            size=(2, 3),
        )
        actual = lookup_csr_values_without_host_sync(
            matrix, torch.tensor([0, 0, 0, 1, 1]), torch.tensor([0, 1, 2, 0, 1])
        )
        self.assertEqual(actual.tolist(), [7.0, 0.0, 5.0, 0.0, 9.0])

    def test_empty_matrix(self) -> None:
        matrix = torch.zeros(3, 3).to_sparse_csr()
        actual = lookup_csr_values_without_host_sync(
            matrix, torch.tensor([0, 2]), torch.tensor([1, 2])
        )
        self.assertEqual(actual.tolist(), [0.0, 0.0])


class TestHeteroToGraphTransformerInput(TestCase):
    """Tests for heterodata_to_graph_transformer_input function."""

    def test_basic_transform(self):
        """Test basic transformation with simple data."""
        data = create_simple_hetero_data()

        (
            sequences,
            valid_mask,
            attention_bias_data,
        ) = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=2,
            max_seq_len=10,
            anchor_node_type="user",
            hop_distance=2,
        )

        # Check output shapes
        self.assertEqual(sequences.shape[0], 2)  # batch_size
        self.assertEqual(sequences.shape[1], 10)  # max_seq_len
        self.assertEqual(sequences.shape[2], 16)  # feature_dim (inferred)

        self.assertEqual(valid_mask.shape, (2, 10))
        self.assertIsInstance(attention_bias_data, dict)
        self.assertIn("anchor_bias", attention_bias_data)
        self.assertIn("pairwise_bias", attention_bias_data)
        self.assertIn("pairwise_relation_indices", attention_bias_data)

    def test_attention_mask_validity(self):
        """Test that attention mask correctly identifies valid positions."""
        data = create_simple_hetero_data()

        (
            sequences,
            valid_mask,
            attention_bias_data,
        ) = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=20,
            anchor_node_type="user",
            hop_distance=2,
        )

        # Valid mask should be boolean with True for valid positions, False for padding
        num_valid = int(valid_mask[0].sum().item())
        self.assertGreater(num_valid, 0)  # At least anchor should be valid

        # Padding positions should have padding value (0.0)
        if num_valid < 20:
            padding_features = sequences[0, num_valid:]
            self.assertTrue(
                torch.allclose(padding_features, torch.zeros_like(padding_features))
            )

    def test_anchor_first(self):
        """Test that anchor node is first when include_anchor_first=True."""
        data = create_simple_hetero_data()

        # Get anchor node feature
        homo_data = data.to_homogeneous()
        node_type_order = list(getattr(homo_data, "_node_type_names", data.node_types))
        user_offset = 0
        for node_type in node_type_order:
            if node_type == "user":
                break
            user_offset += data[node_type].num_nodes
        anchor_feature = homo_data.x[user_offset]  # First user node

        sequences, _, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=10,
            anchor_node_type="user",
            include_anchor_first=True,
        )

        # First position should be anchor node
        self.assertTrue(torch.allclose(sequences[0, 0], anchor_feature))

    def test_pairwise_relation_indices_follow_order_direction_and_padding(self):
        """Sparse relation indices preserve edge-type labels before homogenization."""
        user = NodeType("user")
        likes = EdgeType(user, Relation("likes"), user)
        follows = EdgeType(user, Relation("follows"), user)
        missing = EdgeType(user, Relation("missing"), user)

        data = HeteroData()
        data["user"].x = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ]
        )
        data["user"].batch_size = 1
        data[likes.tuple_repr()].edge_index = torch.tensor([[0], [1]])
        data[follows.tuple_repr()].edge_index = torch.tensor([[0, 1], [1, 2]])

        _, valid_mask, auxiliary_data = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=4,
            anchor_node_type="user",
            hop_distance=2,
            relation_edge_types=[likes, follows, missing],
        )

        self.assertTrue(
            torch.equal(valid_mask[0], torch.tensor([True, True, True, False]))
        )
        pairwise_relation_indices = auxiliary_data["pairwise_relation_indices"]
        self.assertIsNotNone(pairwise_relation_indices)
        assert pairwise_relation_indices is not None
        self.assertEqual(pairwise_relation_indices.shape[1], 4)
        self.assertEqual(
            {tuple(coord) for coord in pairwise_relation_indices.tolist()},
            {
                (0, 1, 0, 0),  # likes: source 0 -> target 1
                (0, 1, 0, 1),  # follows: source 0 -> target 1
                (0, 2, 1, 1),  # follows: source 1 -> target 2
            },
        )
        self.assertFalse((pairwise_relation_indices[:, 1:3] == 3).any().item())
        self.assertFalse((pairwise_relation_indices[:, 3] == 2).any().item())

    def test_relation_indices_exclude_edges_into_last_hop_tokens(self):
        """Relations into the last hop come from other seeds and are dropped.

        Batch of seeds user0 (anchor) and user1 (its positive), sampled two hops
        over in-edges. user1 sits at hop 2 of user0's sequence; its in-edges
        (user3 -> user1, item0 -> user1) exist only because user1 is also a seed.
        For "out" every edge is reversed and the same relations must result.
        """
        for sampling_direction in ["in", "out"]:
            with self.subTest(sampling_direction=sampling_direction):
                direction = cast(Literal["in", "out"], sampling_direction)
                user = NodeType("user")
                item = NodeType("item")
                friends = EdgeType(user, Relation("friends"), user)
                engages = EdgeType(item, Relation("engages"), user)
                # (source_id, target_id) pairs, written as in-edges.
                friend_edges = [(2, 0), (1, 2), (3, 1)]
                engage_edges = [(0, 2), (0, 1)]
                if direction == "out":
                    engages = EdgeType(user, Relation("engages"), item)
                    friend_edges = [(dst, src) for src, dst in friend_edges]
                    engage_edges = [(dst, src) for src, dst in engage_edges]

                data = HeteroData()
                # Item first so user nodes get a nonzero homogeneous offset.
                # Each feature is a unique node id: items 10.., users 0...
                data["item"].x = torch.tensor([[10.0]])
                data["user"].x = torch.arange(4, dtype=torch.float).unsqueeze(1)
                data[friends.tuple_repr()].edge_index = torch.tensor(friend_edges).t()
                data[engages.tuple_repr()].edge_index = torch.tensor(engage_edges).t()

                sequences, _, auxiliary_data = heterodata_to_graph_transformer_input(
                    data=data,
                    batch_size=2,
                    max_seq_len=6,
                    anchor_node_type="user",
                    hop_distance=2,
                    sampling_direction=direction,
                    relation_edge_types=[friends, engages],
                )
                relation_indices = auxiliary_data["pairwise_relation_indices"]
                assert relation_indices is not None
                node_ids = sequences[..., 0].long()
                # (anchor, query node id, key node id, relation index)
                relation_node_triples = {
                    (b, int(node_ids[b, q]), int(node_ids[b, k]), r)
                    for b, q, k, r in relation_indices.tolist()
                }

                # "in": query is the edge target. "out" reverses every edge, so the
                # same token pairs appear with query and key swapped.
                expected = {
                    (0, 0, 2, 0),  # user2 -> user0 into hop 0
                    (0, 2, 1, 0),  # user1 -> user2 into hop 1
                    (0, 2, 10, 1),  # item0 -> user2 into hop 1
                    (1, 1, 3, 0),  # user3 -> user1 into user1's own anchor
                    (1, 1, 10, 1),  # item0 -> user1 into user1's own anchor
                }
                if direction == "out":
                    expected = {(b, k, q, r) for b, q, k, r in expected}

                # item0 -> user1 is a sampled edge into user0's last-hop token
                # user1 and must not appear as a relation for anchor user0.
                self.assertEqual(relation_node_triples, expected)

    def test_sampling_direction_defaults_to_out(self):
        """Out sampling preserves existing k-hop reachability."""
        data = create_directed_chain_data()

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=3,
            anchor_node_type="user",
            anchor_node_ids=torch.tensor([2]),
            hop_distance=2,
        )

        self.assertEqual(valid_mask[0].tolist(), [True, False, False])
        self.assertEqual(sequences[0, :, 0].tolist(), [12.0, 0.0, 0.0])

    def test_sampling_direction_in_uses_reverse_reachability(self):
        """In sampling includes upstream message-source nodes."""
        data = create_directed_chain_data()

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=3,
            anchor_node_type="user",
            anchor_node_ids=torch.tensor([2]),
            hop_distance=2,
            sampling_direction="in",
        )

        self.assertEqual(valid_mask[0].tolist(), [True, True, True])
        self.assertEqual(sequences[0, :, 0].tolist(), [12.0, 10.0, 11.0])

    def test_prioritize_hop_order_fills_first_hop_before_truncation(self):
        data = create_hop_order_priority_data()

        default_sequences, _, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=3,
            anchor_node_type="user",
            anchor_node_ids=torch.tensor([3]),
            hop_distance=2,
        )
        prioritized_sequences, prioritized_valid_mask, _ = (
            heterodata_to_graph_transformer_input(
                data=data,
                batch_size=1,
                max_seq_len=3,
                anchor_node_type="user",
                anchor_node_ids=torch.tensor([3]),
                hop_distance=2,
                prioritize_hop_order=True,
            )
        )

        self.assertEqual(default_sequences[0, :, 0].tolist(), [3.0, 0.0, 1.0])
        self.assertEqual(prioritized_valid_mask[0].tolist(), [True, True, True])
        self.assertEqual(
            prioritized_sequences[0, :, 0].tolist(),
            [3.0, 4.0, 5.0],
        )

    def test_prioritize_hop_order_uses_hop_then_node_id_ordering(self):
        data = create_hop_order_priority_data()

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=5,
            anchor_node_type="user",
            anchor_node_ids=torch.tensor([3]),
            hop_distance=2,
            prioritize_hop_order=True,
        )

        self.assertEqual(valid_mask[0].tolist(), [True, True, True, True, True])
        self.assertEqual(sequences[0, :, 0].tolist(), [3.0, 4.0, 5.0, 0.0, 1.0])

    def test_prioritize_hop_order_respects_in_sampling_direction(self):
        data = create_directed_chain_data()

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=3,
            anchor_node_type="user",
            anchor_node_ids=torch.tensor([2]),
            hop_distance=2,
            sampling_direction="in",
            prioritize_hop_order=True,
        )

        self.assertEqual(valid_mask[0].tolist(), [True, True, True])
        self.assertEqual(sequences[0, :, 0].tolist(), [12.0, 11.0, 10.0])

    def test_prioritize_hop_order_can_exclude_anchor_from_sequence(self):
        data = create_hop_order_priority_cycle_data()

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=4,
            anchor_node_type="user",
            anchor_node_ids=torch.tensor([3]),
            hop_distance=2,
            include_anchor_first=False,
            prioritize_hop_order=True,
        )

        self.assertEqual(valid_mask[0].tolist(), [True, True, True, True])
        self.assertEqual(sequences[0, :, 0].tolist(), [4.0, 5.0, 0.0, 1.0])

    def test_prioritize_hop_order_without_anchor_and_zero_hops_is_empty(self):
        data = create_hop_order_priority_cycle_data()

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=2,
            anchor_node_type="user",
            anchor_node_ids=torch.tensor([3]),
            hop_distance=0,
            include_anchor_first=False,
            prioritize_hop_order=True,
        )

        self.assertEqual(valid_mask[0].tolist(), [False, False])
        self.assertEqual(sequences[0, :, 0].tolist(), [0.0, 0.0])

    def _assert_prioritize_hop_order_sparse_mm_runs_on_device(
        self,
        device: torch.device,
    ) -> None:
        data = create_hop_order_priority_data().to(device)

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=5,
            anchor_node_type="user",
            anchor_node_ids=torch.tensor([3], device=device),
            hop_distance=2,
            prioritize_hop_order=True,
        )

        self.assertEqual(valid_mask[0].cpu().tolist(), [True, True, True, True, True])
        self.assertEqual(
            sequences[0, :, 0].cpu().tolist(),
            [3.0, 4.0, 5.0, 0.0, 1.0],
        )

    def test_prioritize_hop_order_sparse_sparse_mm_runs_on_cpu(self):
        self._assert_prioritize_hop_order_sparse_mm_runs_on_device(
            device=torch.device("cpu")
        )

    def test_prioritize_hop_order_sparse_sparse_mm_runs_on_cuda_when_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")

        self._assert_prioritize_hop_order_sparse_mm_runs_on_device(
            device=torch.device("cuda")
        )

    def test_sampling_direction_rejects_invalid_value(self):
        data = create_directed_chain_data()

        with self.assertRaisesRegex(ValueError, "sampling_direction"):
            heterodata_to_graph_transformer_input(
                data=data,
                batch_size=1,
                max_seq_len=3,
                anchor_node_type="user",
                sampling_direction=cast(
                    Literal["in", "out"],
                    "sideways",
                ),
            )

    def test_sampling_direction_in_requires_khop(self):
        data = create_ppr_sequence_hetero_data()

        with self.assertRaisesRegex(ValueError, "supports only"):
            heterodata_to_graph_transformer_input(
                data=data,
                batch_size=1,
                max_seq_len=3,
                anchor_node_type="user",
                sequence_construction_method="ppr",
                sampling_direction="in",
            )

    def test_prioritize_hop_order_requires_khop(self):
        data = create_ppr_sequence_hetero_data()

        with self.assertRaisesRegex(ValueError, "prioritize_hop_order"):
            heterodata_to_graph_transformer_input(
                data=data,
                batch_size=1,
                max_seq_len=3,
                anchor_node_type="user",
                sequence_construction_method="ppr",
                prioritize_hop_order=True,
            )

    def test_different_anchor_types(self):
        """Test with different anchor node types."""
        data = create_simple_hetero_data()

        # Test with 'item' as anchor
        (
            sequences,
            valid_mask,
            attention_bias_data,
        ) = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=10,
            anchor_node_type="item",
            hop_distance=2,
        )

        self.assertEqual(sequences.shape[0], 1)
        self.assertEqual(sequences.shape[2], 16)

    def test_larger_batch(self):
        """Test with larger batch size."""
        data = create_larger_hetero_data(num_users=20, num_items=10)

        (
            sequences,
            valid_mask,
            attention_bias_data,
        ) = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=8,
            max_seq_len=50,
            anchor_node_type="user",
            hop_distance=2,
        )

        self.assertEqual(sequences.shape[0], 8)
        self.assertEqual(sequences.shape[1], 50)
        self.assertEqual(valid_mask.shape, (8, 50))

    def test_truncation(self):
        """Test that sequences are truncated to max_seq_len."""
        data = create_larger_hetero_data(num_users=50, num_items=50)

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=5,
            max_seq_len=10,  # Small max_seq_len
            anchor_node_type="user",
            hop_distance=2,
        )

        # Output should respect max_seq_len
        self.assertEqual(sequences.shape[1], 10)

        # All valid counts should be <= 10
        self.assertTrue((valid_mask.sum(dim=1) <= 10).all())

    def test_custom_padding_value(self):
        """Test custom padding value."""
        data = create_simple_hetero_data()

        (
            sequences,
            valid_mask,
            attention_bias_data,
        ) = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=50,
            anchor_node_type="user",
            padding_value=-1.0,
        )

        num_valid = int(valid_mask[0].sum().item())
        if num_valid < 50:
            # Padding should be -1.0
            padding_features = sequences[0, num_valid:]
            expected_padding = torch.full_like(padding_features, -1.0)
            self.assertTrue(torch.allclose(padding_features, expected_padding))

    def test_ppr_sequence_construction_sorts_tokens_by_weight(self):
        """Test that PPR mode uses outgoing PPR edges ordered by descending weight."""
        data = create_ppr_sequence_hetero_data()

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=2,
            max_seq_len=4,
            anchor_node_type="user",
            sequence_construction_method="ppr",
        )

        expected_anchor_0 = torch.tensor(
            [
                [10.0, 0.0],  # anchor user0
                [0.0, 21.0],  # item1, weight 0.9
                [0.0, 20.0],  # item0, weight 0.6
                [11.0, 0.0],  # user1, weight 0.4
            ]
        )
        expected_anchor_1 = torch.tensor(
            [
                [11.0, 0.0],  # anchor user1
                [0.0, 20.0],  # item0, weight 0.8
                [10.0, 0.0],  # user0, weight 0.3
                [0.0, 0.0],  # padding
            ]
        )

        self.assertTrue(torch.allclose(sequences[0], expected_anchor_0))
        self.assertTrue(torch.allclose(sequences[1], expected_anchor_1))
        self.assertTrue(
            torch.equal(valid_mask[0], torch.tensor([True, True, True, True]))
        )
        self.assertTrue(
            torch.equal(valid_mask[1], torch.tensor([True, True, True, False]))
        )

    def test_ppr_sequence_construction_requires_at_least_one_ppr_relation(self):
        data = create_simple_hetero_data()

        with self.assertRaisesRegex(ValueError, "at least one PPR edge type"):
            heterodata_to_graph_transformer_input(
                data=data,
                batch_size=1,
                max_seq_len=4,
                anchor_node_type="user",
                sequence_construction_method="ppr",
            )

    def test_ppr_sequence_construction_ignores_non_ppr_edges(self):
        # With include_sampled_edges the batch also carries the original
        # (non-"ppr") relation edges; they must not leak into the PPR sequence.
        data = create_ppr_sequence_hetero_data()
        data["user", "buys", "item"].edge_index = torch.tensor([[0, 1], [0, 1]])

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=2,
            max_seq_len=4,
            anchor_node_type="user",
            sequence_construction_method="ppr",
        )

        expected_anchor_0 = torch.tensor(
            [[10.0, 0.0], [0.0, 21.0], [0.0, 20.0], [11.0, 0.0]]
        )
        expected_anchor_1 = torch.tensor(
            [[11.0, 0.0], [0.0, 20.0], [10.0, 0.0], [0.0, 0.0]]
        )
        self.assertTrue(torch.allclose(sequences[0], expected_anchor_0))
        self.assertTrue(torch.allclose(sequences[1], expected_anchor_1))
        self.assertTrue(
            torch.equal(valid_mask[0], torch.tensor([True, True, True, True]))
        )
        self.assertTrue(
            torch.equal(valid_mask[1], torch.tensor([True, True, True, False]))
        )

    def test_ppr_sequence_preserves_indices_with_non_ppr_node_types(self):
        # A node type absent from every PPR edge (inserted before the anchor
        # type) must not shift homogeneous indices. Regression test: the
        # PPR-only homogenization previously dropped/renumbered such node types
        # and lost otherwise-valid PPR edges.
        data = HeteroData()
        data["extra"].x = torch.zeros((3, 2))
        data["user"].x = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
        data["item"].x = torch.tensor([[0.0, 3.0], [0.0, 4.0]])
        data["user", "ppr", "item"].edge_index = torch.tensor([[0], [1]])
        data["user", "ppr", "item"].edge_attr = torch.tensor([0.9])

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=2,
            max_seq_len=4,
            anchor_node_type="user",
            sequence_construction_method="ppr",
        )

        # user0 -> item1 must survive: anchor at pos 0, item1 at pos 1.
        self.assertTrue(
            torch.equal(valid_mask[0], torch.tensor([True, True, False, False]))
        )
        self.assertTrue(torch.allclose(sequences[0, 0], torch.tensor([1.0, 0.0])))
        self.assertTrue(torch.allclose(sequences[0, 1], torch.tensor([0.0, 4.0])))

    def test_ppr_sequence_returns_relation_features_aligned_to_weight_order(self):
        # PPR edge_attr columns beyond the scalar weight (col 0) are exposed as
        # the ppr_relation_features token input, aligned to descending-weight
        # order.
        data = create_ppr_sequence_hetero_data()
        data["user", "ppr", "item"].edge_attr = torch.tensor(
            [[0.9, 0.91], [0.6, 0.61], [0.8, 0.81]]
        )
        data["user", "ppr", "user"].edge_attr = torch.tensor([[0.4, 0.41], [0.3, 0.31]])

        _, _, sequence_auxiliary_data = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=2,
            max_seq_len=4,
            anchor_node_type="user",
            sequence_construction_method="ppr",
            anchor_based_input_attr_names=["ppr_weight", "ppr_relation_features"],
        )
        token_input = sequence_auxiliary_data["token_input"]
        assert token_input is not None
        relation_features = token_input["ppr_relation_features"]

        self.assertEqual(relation_features.shape, (2, 4, 1))
        self.assertTrue(
            torch.allclose(
                relation_features[0],
                torch.tensor([[0.0], [0.91], [0.61], [0.41]]),
            )
        )
        self.assertTrue(
            torch.allclose(
                relation_features[1],
                torch.tensor([[0.0], [0.81], [0.31], [0.0]]),
            )
        )

    def test_ppr_sequence_can_return_token_input_and_attention_bias_features(self):
        data = create_ppr_sequence_hetero_data()

        _, valid_mask, sequence_auxiliary_data = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=2,
            max_seq_len=4,
            anchor_node_type="user",
            sequence_construction_method="ppr",
            anchor_based_attention_bias_attr_names=["hop_distance", "ppr_weight"],
            anchor_based_input_attr_names=["hop_distance", "ppr_weight"],
        )

        anchor_bias = sequence_auxiliary_data["anchor_bias"]
        token_input = sequence_auxiliary_data["token_input"]
        assert anchor_bias is not None
        assert token_input is not None

        expected_anchor_0 = torch.tensor(
            [
                [0.0, 0.0],
                [3.0, 0.9],
                [2.0, 0.6],
                [1.0, 0.4],
            ]
        )
        expected_anchor_1 = torch.tensor(
            [
                [0.0, 0.0],
                [4.0, 0.8],
                [1.0, 0.3],
                [0.0, 0.0],
            ]
        )

        self.assertEqual(anchor_bias.shape, (2, 4, 2))
        self.assertTrue(torch.allclose(anchor_bias[0], expected_anchor_0))
        self.assertTrue(torch.allclose(anchor_bias[1], expected_anchor_1))
        self.assertEqual(set(token_input.keys()), {"hop_distance", "ppr_weight"})
        self.assertTrue(
            torch.allclose(
                token_input["hop_distance"],
                anchor_bias[..., 0:1],
            )
        )
        self.assertTrue(
            torch.allclose(
                token_input["ppr_weight"],
                anchor_bias[..., 1:2],
            )
        )
        self.assertTrue(
            torch.equal(valid_mask[1], torch.tensor([True, True, True, False]))
        )


class TestBuildSequenceLayoutFromPprEdges(TestCase):
    """Anchor 0's edges, in edge order, are 0->5 (0.5), 0->3 (0.9), 0->0 (0.7, a
    self edge), 0->6 (0.5), 0->4 (0.9) and 0->7 (0.1), so by descending weight
    with ties in edge order it ranks 3, 4, 0, 5, 6, 7. Anchor 1 has the single
    edge 1->2. The edge 2->0 starts at a non-anchor and is ignored. The second
    edge feature column is the edge position plus one."""

    def _build(self, max_seq_len: int, include_anchor_first: bool):
        edge_index = torch.tensor([[0, 0, 0, 2, 0, 1, 0, 0], [5, 3, 0, 0, 6, 2, 4, 7]])
        weights = torch.tensor([0.5, 0.9, 0.7, 0.99, 0.5, 0.3, 0.9, 0.1])
        edge_attr = torch.stack([weights, torch.arange(8) + 1.0], dim=1)
        return _build_sequence_layout_from_ppr_edges(
            edge_index=edge_index,
            edge_attr=edge_attr,
            anchor_indices=torch.tensor([0, 1]),
            max_seq_len=max_seq_len,
            include_anchor_first=include_anchor_first,
            num_nodes=8,
            device=torch.device("cpu"),
            return_edge_weights=True,
            return_relation_features=True,
        )

    def test_anchor_first_drops_self_edge_and_orders_by_weight(self):
        nodes, valid_mask, weights, relation = self._build(6, True)
        self.assert_tensor_equality(
            nodes, torch.tensor([[0, 3, 4, 5, 6, 7], [1, 2, -1, -1, -1, -1]])
        )
        self.assert_tensor_equality(
            valid_mask,
            torch.tensor([[True] * 6, [True, True] + [False] * 4]),
        )
        self.assert_tensor_equality(
            weights[:, :, 0],
            torch.tensor(
                [[0.0, 0.9, 0.9, 0.5, 0.5, 0.1], [0.0, 0.3, 0.0, 0.0, 0.0, 0.0]]
            ),
        )
        self.assert_tensor_equality(
            relation[:, :, 0],
            torch.tensor([[0.0, 2.0, 7.0, 1.0, 5.0, 8.0], [0.0, 6.0, 0, 0, 0, 0]]),
        )

    def test_anchor_first_truncates_at_max_seq_len(self):
        nodes, valid_mask, _, _ = self._build(4, True)
        self.assert_tensor_equality(nodes, torch.tensor([[0, 3, 4, 5], [1, 2, -1, -1]]))
        self.assert_tensor_equality(
            valid_mask, torch.tensor([[True] * 4, [True, True, False, False]])
        )

    def test_without_anchor_first_keeps_self_edge(self):
        nodes, valid_mask, weights, relation = self._build(5, False)
        self.assert_tensor_equality(
            nodes, torch.tensor([[3, 4, 0, 5, 6], [2, -1, -1, -1, -1]])
        )
        self.assert_tensor_equality(
            valid_mask, torch.tensor([[True] * 5, [True] + [False] * 4])
        )
        self.assert_tensor_equality(
            weights[:, :, 0],
            torch.tensor([[0.9, 0.9, 0.7, 0.5, 0.5], [0.3, 0.0, 0.0, 0.0, 0.0]]),
        )
        self.assert_tensor_equality(
            relation[:, :, 0],
            torch.tensor([[2.0, 7.0, 3.0, 1.0, 5.0], [6.0, 0, 0, 0, 0]]),
        )


class TestPyTorchTransformerIntegration(TestCase):
    """Tests for integration with PyTorch TransformerEncoderLayer."""

    def test_transformer_encoder_layer_forward(self):
        """Test that transform output works with TransformerEncoderLayer."""
        data = create_larger_hetero_data(num_users=10, num_items=5)
        batch_size = 4
        max_seq_len = 20
        feature_dim = 32  # Must match the feature dim in create_larger_hetero_data

        # Transform HeteroData to sequences
        (
            sequences,
            valid_mask,
            attention_bias_data,
        ) = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            anchor_node_type="user",
            hop_distance=2,
        )

        # Verify shapes
        self.assertEqual(sequences.shape, (batch_size, max_seq_len, feature_dim))
        self.assertEqual(valid_mask.shape, (batch_size, max_seq_len))

        # Create a TransformerEncoderLayer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=4,  # feature_dim must be divisible by nhead
            dim_feedforward=128,
            batch_first=True,  # Important: we use (batch, seq, feature) format
        )

        # Convert valid_mask to the format expected by PyTorch Transformer
        # PyTorch expects: True = ignore (padding), False = attend
        # Our mask: True = valid, False = padding
        src_key_padding_mask = ~valid_mask  # Invert: True where padding

        # Forward pass through encoder layer
        output = encoder_layer(
            sequences,
            src_key_padding_mask=src_key_padding_mask,
        )

        # Output should have same shape as input
        self.assertEqual(output.shape, sequences.shape)

        # Output should not have NaN values
        self.assertFalse(torch.isnan(output).any())

    def test_transformer_encoder_full_stack(self):
        """Test with full TransformerEncoder (multiple layers)."""
        data = create_larger_hetero_data(num_users=10, num_items=5)
        batch_size = 4
        max_seq_len = 20
        feature_dim = 32

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            anchor_node_type="user",
            hop_distance=2,
        )

        # Create full TransformerEncoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=4,
            dim_feedforward=128,
            batch_first=True,
        )
        transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Convert mask: True = padding (ignore)
        src_key_padding_mask = ~valid_mask

        # Forward pass
        output = transformer_encoder(
            sequences,
            src_key_padding_mask=src_key_padding_mask,
        )

        self.assertEqual(output.shape, sequences.shape)
        self.assertFalse(torch.isnan(output).any())

    def test_transformer_with_custom_attention_mask(self):
        """Test with causal attention mask combined with padding mask."""
        data = create_larger_hetero_data(num_users=10, num_items=5)
        batch_size = 4
        max_seq_len = 20
        feature_dim = 32

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            anchor_node_type="user",
            hop_distance=2,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=4,
            dim_feedforward=128,
            batch_first=True,
        )

        # Create causal mask (optional for graph transformers, but test compatibility)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(max_seq_len)
        src_key_padding_mask = ~valid_mask

        # Forward pass with both masks
        output = encoder_layer(
            sequences,
            src_mask=causal_mask,
            src_key_padding_mask=src_key_padding_mask,
        )

        self.assertEqual(output.shape, sequences.shape)
        self.assertFalse(torch.isnan(output).any())

    def test_gradient_flow(self):
        """Test that gradients flow correctly through the transformer."""
        data = create_larger_hetero_data(num_users=10, num_items=5)
        batch_size = 4
        max_seq_len = 20
        feature_dim = 32

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            anchor_node_type="user",
            hop_distance=2,
        )

        # Make sequences require gradients
        sequences = sequences.clone().requires_grad_(True)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=4,
            dim_feedforward=128,
            batch_first=True,
        )

        src_key_padding_mask = ~valid_mask

        output = encoder_layer(
            sequences,
            src_key_padding_mask=src_key_padding_mask,
        )

        # Compute loss and backward
        loss = output.mean()
        loss.backward()

        # Check that gradients exist and are not NaN
        self.assertIsNotNone(sequences.grad)
        assert sequences.grad is not None  # Type narrowing for the type checker
        self.assertFalse(torch.isnan(sequences.grad).any())

    def test_transformer_with_classification_head(self):
        """Test end-to-end: transform -> transformer -> classification."""
        data = create_larger_hetero_data(num_users=10, num_items=5)
        batch_size = 4
        max_seq_len = 20
        feature_dim = 32
        num_classes = 5

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            anchor_node_type="user",
            hop_distance=2,
        )

        # Build a simple graph transformer classifier
        class SimpleGraphTransformerClassifier(nn.Module):
            def __init__(self, d_model, nhead, num_classes):
                super().__init__()
                self.encoder = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=128,
                    batch_first=True,
                )
                self.classifier = nn.Linear(d_model, num_classes)

            def forward(self, x, padding_mask):
                # x: (batch, seq, d_model)
                # padding_mask: (batch, seq) - True where padding
                encoded = self.encoder(x, src_key_padding_mask=padding_mask)
                # Use first token (anchor) for classification
                anchor_repr = encoded[:, 0, :]  # (batch, d_model)
                logits = self.classifier(anchor_repr)  # (batch, num_classes)
                return logits

        model = SimpleGraphTransformerClassifier(
            d_model=feature_dim,
            nhead=4,
            num_classes=num_classes,
        )

        src_key_padding_mask = ~valid_mask
        logits = model(sequences, src_key_padding_mask)

        # Check output shape
        self.assertEqual(logits.shape, (batch_size, num_classes))

        # Check no NaN
        self.assertFalse(torch.isnan(logits).any())

        # Check that we can compute loss and backward
        labels = torch.randint(0, num_classes, (batch_size,))
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()

        # Check gradients exist in model parameters
        for param in model.parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad)

    def test_batch_first_format(self):
        """Verify that output is in batch-first format (batch, seq, feature)."""
        data = create_larger_hetero_data(num_users=10, num_items=5)
        batch_size = 4
        max_seq_len = 20
        feature_dim = 32

        sequences, valid_mask, _ = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            anchor_node_type="user",
            hop_distance=2,
        )

        # Verify batch-first format
        self.assertEqual(sequences.dim(), 3)
        self.assertEqual(sequences.shape[0], batch_size)  # batch dimension
        self.assertEqual(sequences.shape[1], max_seq_len)  # sequence dimension
        self.assertEqual(sequences.shape[2], feature_dim)  # feature dimension

        # Verify mask is also batch-first
        self.assertEqual(valid_mask.dim(), 2)
        self.assertEqual(valid_mask.shape[0], batch_size)
        self.assertEqual(valid_mask.shape[1], max_seq_len)


def _create_hetero_data_with_relative_pe() -> HeteroData:
    data = HeteroData()

    data["user"].x = torch.tensor(
        [[1.0, 0.0, 0.5, 0.0], [0.0, 1.0, 0.5, 0.0], [0.0, 0.0, 1.0, 1.0]]
    )
    data["item"].x = torch.tensor([[2.0, 0.0, 0.0, 1.0], [0.0, 2.0, 1.0, 0.0]])

    data["user"].random_walk_pe = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    data["item"].random_walk_pe = torch.tensor([[1.0, 1.1], [1.2, 1.3]])

    data["user", "buys", "item"].edge_index = torch.tensor([[0, 1, 1, 2], [0, 0, 1, 1]])
    data["item", "bought_by", "user"].edge_index = torch.tensor(
        [[0, 0, 1, 1], [0, 1, 1, 2]]
    )

    hop_distance = torch.arange(25, dtype=torch.float).reshape(5, 5)
    data.hop_distance = hop_distance.to_sparse_csr()
    pairwise_distance = (torch.arange(25, dtype=torch.float).reshape(5, 5) + 1.0) / 10.0
    data.pairwise_distance = pairwise_distance.to_sparse_csr()

    return data


class TestGraphTransformerRelativeBiasAssembly(TestCase):
    def test_transform_returns_base_sequences_and_anchor_relative_bias(self) -> None:
        data = _create_hetero_data_with_relative_pe()

        (
            sequences,
            valid_mask,
            attention_bias_data,
        ) = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=4,
            anchor_node_type="user",
            hop_distance=2,
            anchor_based_attention_bias_attr_names=["hop_distance"],
        )

        self.assertEqual(sequences.shape, (1, 4, 4))
        anchor_bias = attention_bias_data["anchor_bias"]
        assert anchor_bias is not None
        self.assertEqual(anchor_bias.shape, (1, 4, 1))
        self.assertIsNone(attention_bias_data["pairwise_bias"])
        self.assertIsNone(attention_bias_data["pairwise_nonmissing_indices"])
        self.assertTrue(valid_mask[0, 0].item())

    def test_attention_bias_outputs_include_valid_mask_and_relative_features(
        self,
    ) -> None:
        data = _create_hetero_data_with_relative_pe()

        (
            sequences,
            valid_mask,
            attention_bias_data,
        ) = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=4,
            anchor_node_type="user",
            hop_distance=2,
            anchor_based_attention_bias_attr_names=["hop_distance"],
            pairwise_attention_bias_attr_names=["pairwise_distance"],
        )

        self.assertEqual(sequences.shape, (1, 4, 4))
        self.assertEqual(valid_mask.shape, (1, 4))
        anchor_bias = attention_bias_data["anchor_bias"]
        pairwise_bias = attention_bias_data["pairwise_bias"]
        pairwise_nonmissing_indices = attention_bias_data["pairwise_nonmissing_indices"]
        assert anchor_bias is not None
        assert pairwise_bias is not None
        assert pairwise_nonmissing_indices is not None
        pairwise_nonmissing_mask = _dense_nonmissing_mask_from_indices(
            pairwise_nonmissing_indices=pairwise_nonmissing_indices,
            batch_size=1,
            seq_len=4,
            device=pairwise_bias.device,
        )
        self.assertEqual(anchor_bias.shape, (1, 4, 1))
        self.assertEqual(pairwise_bias.shape, (1, 4, 4, 1))
        self.assertEqual(pairwise_nonmissing_indices.shape[1], 3)
        self.assertAlmostEqual(anchor_bias[0, 0, 0].item(), 0.0, places=5)
        self.assertAlmostEqual(anchor_bias[0, 1, 0].item(), 1.0, places=5)
        self.assertAlmostEqual(anchor_bias[0, 2, 0].item(), 3.0, places=5)
        self.assertAlmostEqual(pairwise_bias[0, 0, 0, 0].item(), 0.1, places=5)
        self.assertTrue(torch.all(pairwise_nonmissing_mask[0, :3, :3]))

        invalid_pair_mask = ~(valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1))
        self.assertTrue(torch.all(pairwise_bias[..., 0][invalid_pair_mask] == 0))
        self.assertTrue(torch.all(~pairwise_nonmissing_mask[invalid_pair_mask]))

    def test_pairwise_nonmissing_indices_distinguish_self_from_missing(self) -> None:
        data = _create_hetero_data_with_relative_pe()
        data.pairwise_distance = torch.sparse_csr_tensor(
            crow_indices=torch.tensor([0, 1, 1, 1, 2, 2]),
            col_indices=torch.tensor([3, 0]),
            values=torch.tensor([0.0, 0.7]),
            size=(5, 5),
        )

        _, valid_mask, attention_bias_data = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=4,
            anchor_node_type="user",
            hop_distance=2,
            pairwise_attention_bias_attr_names=["pairwise_distance"],
        )

        pairwise_bias = attention_bias_data["pairwise_bias"]
        pairwise_nonmissing_indices = attention_bias_data["pairwise_nonmissing_indices"]
        assert pairwise_bias is not None
        assert pairwise_nonmissing_indices is not None
        pairwise_nonmissing_mask = _dense_nonmissing_mask_from_indices(
            pairwise_nonmissing_indices=pairwise_nonmissing_indices,
            batch_size=1,
            seq_len=4,
            device=pairwise_bias.device,
        )

        self.assertTrue(
            torch.equal(valid_mask[0], torch.tensor([True, True, True, False]))
        )
        self.assertEqual(pairwise_bias[0, 0, 2, 0].item(), 0.0)
        self.assertTrue(pairwise_nonmissing_mask[0, 0, 0].item())
        self.assertTrue(pairwise_nonmissing_mask[0, 1, 1].item())
        self.assertTrue(pairwise_nonmissing_mask[0, 2, 2].item())
        self.assertTrue(pairwise_nonmissing_mask[0, 0, 2].item())
        self.assertTrue(pairwise_nonmissing_mask[0, 2, 0].item())
        self.assertFalse(pairwise_nonmissing_mask[0, 0, 1].item())
        self.assertFalse(pairwise_nonmissing_mask[0, 1, 0].item())
        self.assertFalse(pairwise_nonmissing_mask[0, 1, 2].item())
        self.assertFalse(pairwise_nonmissing_mask[0, 3, 3].item())

    def test_pairwise_attention_bias_attr_support_mismatch_raises(self) -> None:
        data = _create_hetero_data_with_relative_pe()
        data.pairwise_distance_sparse_mismatch = torch.sparse_csr_tensor(
            crow_indices=torch.tensor([0, 1, 1, 1, 1, 1]),
            col_indices=torch.tensor([0]),
            values=torch.tensor([1.0]),
            size=(5, 5),
        )

        with self.assertRaisesRegex(
            ValueError,
            "Pairwise attention bias attributes must share identical nonmissing support",
        ):
            heterodata_to_graph_transformer_input(
                data=data,
                batch_size=1,
                max_seq_len=4,
                anchor_node_type="user",
                hop_distance=2,
                pairwise_attention_bias_attr_names=[
                    "pairwise_distance",
                    "pairwise_distance_sparse_mismatch",
                ],
            )


class TestTensorsToGraphTransformerInput(TestCase):
    def test_matches_heterodata_input_on_two_node_types(self) -> None:
        data = create_simple_hetero_data()
        expected = heterodata_to_graph_transformer_input(
            data=data, batch_size=3, max_seq_len=4, anchor_node_type="user"
        )
        actual = tensors_to_graph_transformer_input(
            x_dict={"user": data["user"].x, "item": data["item"].x},
            edge_index_dict={
                edge_type: data[edge_type].edge_index for edge_type in data.edge_types
            },
            batch_size=3,
            max_seq_len=4,
            anchor_node_type="user",
        )
        self.assertTrue(torch.equal(actual[0], expected[0]))
        self.assertTrue(torch.equal(actual[1], expected[1]))

    def test_edgeless_batch_has_only_anchor_tokens(self) -> None:
        x = torch.arange(12.0).view(4, 3)
        sequences, valid_mask, _ = tensors_to_graph_transformer_input(
            x_dict={"user": x},
            edge_index_dict={},
            batch_size=2,
            max_seq_len=3,
            anchor_node_type="user",
            padding_value=-1.0,
        )
        self.assertEqual(valid_mask.tolist(), [[True, False, False]] * 2)
        self.assertEqual(
            sequences.tolist(),
            [
                [[0, 1, 2], [-1, -1, -1], [-1, -1, -1]],
                [[3, 4, 5], [-1, -1, -1], [-1, -1, -1]],
            ],
        )


class TestPprRelationExpandedSourceFilter(TestCase):
    """A relation edge is kept for an anchor only when the anchor's own PPR push
    expanded the edge's OWNER -- the node whose adjacency row was fetched, which
    ``ppr_is_expanded`` describes. GLT reverses sampled edges during collation, so
    in the batch the owner is the target (``edge_index[1]``) and the fetched
    neighbour is the source (``edge_index[0]``). A co-seeded ABLP positive reaches
    the anchor's sequence as a residual top-up node the anchor never expanded, so
    edges owned by it must be dropped.
    """

    def _build(self, with_expanded_flag: bool) -> tuple[HeteroData, list[EdgeType]]:
        user = NodeType("user")
        likes = EdgeType(user, Relation("likes"), user)
        data = HeteroData()
        # 0 = anchor A, 1 = shared neighbour n (A expanded), 2 = positive P (top-up).
        data["user"].x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        # A's PPR neighbourhood: A->n (0.9), A->P (0.6) -> sequence [A@0, n@1, P@2].
        data["user", "ppr", "user"].edge_index = torch.tensor([[0, 0], [1, 2]])
        data["user", "ppr", "user"].edge_attr = torch.tensor([0.9, 0.6])
        if with_expanded_flag:
            # n is finalized/expanded by A's push; P entered via residual top-up.
            data["user", "ppr", "user"].ppr_is_expanded = torch.tensor([True, False])
        # Sampled relation edges in collated [neighbour, owner] orientation
        # (edge_index[0]=neighbour/source, edge_index[1]=owner/target):
        #   column 0 (n -> P): owner P, from P's row -- A never expanded P (leak).
        #   column 1 (P -> n): owner n, from n's row -- A expanded n (legitimate).
        data[likes.tuple_repr()].edge_index = torch.tensor([[1, 2], [2, 1]])
        return data, [likes]

    def _coords(self, with_expanded_flag: bool) -> set[tuple[int, int, int, int]]:
        data, rel = self._build(with_expanded_flag)
        _, _, aux = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=4,
            anchor_node_type="user",
            sequence_construction_method="ppr",
            relation_edge_types=rel,
        )
        idx = aux["pairwise_relation_indices"]
        assert idx is not None
        return {tuple(c) for c in idx.tolist()}

    def test_leak_present_without_expanded_flag(self) -> None:
        coords = self._coords(with_expanded_flag=False)
        # (batch, query=target/owner pos, key=source/neighbour pos, relation_idx).
        self.assertIn((0, 1, 2, 0), coords)  # owner n (query@1): legitimate
        self.assertIn(
            (0, 2, 1, 0), coords
        )  # owner P (query@2): leaks, nothing to filter

    def test_leak_removed_with_expanded_flag(self) -> None:
        coords = self._coords(with_expanded_flag=True)
        self.assertIn((0, 1, 2, 0), coords)  # owner n expanded by A -> kept
        self.assertNotIn((0, 2, 1, 0), coords)  # owner P not expanded by A -> dropped

    def test_expanded_token_mask_built_only_when_requested(self) -> None:
        data, _ = self._build(with_expanded_flag=True)
        ppr_edge_type = ("user", "ppr", "user")

        def build(return_expanded_token_mask: bool) -> Optional[torch.Tensor]:
            return build_ppr_sequence_grids(
                edge_index_dict={ppr_edge_type: data[ppr_edge_type].edge_index},
                edge_attr_dict={ppr_edge_type: data[ppr_edge_type].edge_attr},
                ppr_is_expanded_dict={
                    ppr_edge_type: data[ppr_edge_type].ppr_is_expanded
                },
                node_type_offsets={NodeType("user"): 0},
                anchor_indices=torch.tensor([0]),
                num_nodes=3,
                max_seq_len=4,
                include_anchor_first=True,
                device=torch.device("cpu"),
                return_edge_weights=False,
                return_relation_features=False,
                return_expanded_token_mask=return_expanded_token_mask,
            ).expanded_token_mask

        self.assertIsNone(build(False))
        # Anchor has every bit set, n was expanded, P was not, padding is 0.
        expected = torch.tensor([[-1, 1, 0, 0]])
        torch.testing.assert_close(build(True), expected)

    def test_typed_channel_mask_drops_edge_type_not_fetched(self) -> None:
        # Typed PPR: the owner's ppr_is_expanded is a per-node *channel* bitmask.
        # Here A pushed owner n only in channel 0 (bit 0b01). A relation edge is
        # kept only if its edge type is covered by a channel A pushed n in.
        user = NodeType("user")
        r0 = EdgeType(user, Relation("r0"), user)  # covered by channel 0
        r1 = EdgeType(user, Relation("r1"), user)  # covered by channel 1 only
        data = HeteroData()
        data["user"].x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        data["user", "ppr", "user"].edge_index = torch.tensor([[0, 0], [1, 2]])
        data["user", "ppr", "user"].edge_attr = torch.tensor([0.9, 0.6])
        # Channel bitmask: n pushed in channel 0 (0b01); P not pushed by A (0b00).
        data["user", "ppr", "user"].ppr_is_expanded = torch.tensor([1, 0])
        # Both relation edges have owner n (edge_index[1] = 1), neighbour A.
        data[r0.tuple_repr()].edge_index = torch.tensor([[0], [1]])
        data[r1.tuple_repr()].edge_index = torch.tensor([[0], [1]])
        data.ppr_relation_channel_masks = {
            r0.tuple_repr(): 0b01,  # fetched by channel 0 (which pushed n)
            r1.tuple_repr(): 0b10,  # fetched only by channel 1 (A never pushed n there)
        }
        _, _, aux = heterodata_to_graph_transformer_input(
            data=data,
            batch_size=1,
            max_seq_len=4,
            anchor_node_type="user",
            sequence_construction_method="ppr",
            relation_edge_types=[r0, r1],
        )
        indices = aux["pairwise_relation_indices"]
        assert indices is not None
        coords = {tuple(c) for c in indices.tolist()}
        # owner n at query@1; r0 is relation_idx 0, r1 is relation_idx 1.
        self.assertIn((0, 1, 0, 0), coords)  # r0 kept: n pushed in channel 0
        self.assertNotIn((0, 1, 0, 1), coords)  # r1 dropped: n not pushed in channel 1


_PPR_PRODUCT: NodeType = NodeType("p")
_PPR_INTEREST: NodeType = NodeType("i")
_PRODUCT_TO_PRODUCT_PPR: EdgeType = EdgeType(
    _PPR_PRODUCT, Relation("ppr"), _PPR_PRODUCT
)
_PRODUCT_TO_INTEREST_PPR: EdgeType = EdgeType(
    _PPR_PRODUCT, Relation("ppr"), _PPR_INTEREST
)


class TestPprSequenceGridsCanonicalOrder(TestCase):
    """Tied PPR tokens are ordered by ``(destination node type, global id)``.

    The seed ``p:7`` has one stronger neighbour ``p:1`` and four tied neighbours,
    ``p:{3, 9}`` and ``i:{2, 5}``. Batch A inserts the edge types as ``(p, i)``
    with one local numbering; batch B inserts ``(i, p)`` with shuffled local ids.
    """

    _ANCHOR_GLOBAL_ID: int = 7
    # Destination global ids and PPR weights of the seed's edges, per edge type.
    _EDGES: dict[EdgeType, tuple[list[int], list[float]]] = {
        _PRODUCT_TO_PRODUCT_PPR: ([1, 9, 3], [0.5, 0.25, 0.25]),
        _PRODUCT_TO_INTEREST_PPR: ([2, 5], [0.25, 0.25]),
    }
    # Destinations the seed expanded; every other edge carries a 0 flag.
    _EXPANDED: set[tuple[str, int]] = {("p", 9), ("i", 5)}

    def _build_grids(
        self,
        edge_type_order: list[EdgeType],
        product_global_ids: list[int],
        interest_global_ids: list[int],
        max_seq_len: int,
    ) -> tuple[list[tuple[str, int]], dict[tuple[str, int], int]]:
        """Returns the seed's tokens and each token's expanded flag."""
        node_global_ids_dict = {
            _PPR_PRODUCT: torch.tensor(product_global_ids),
            _PPR_INTEREST: torch.tensor(interest_global_ids),
        }
        local_ids_by_node_type: dict[NodeType, dict[int, int]] = {}
        for node_type, global_ids in node_global_ids_dict.items():
            local_ids: dict[int, int] = {}
            for local_id, global_id in enumerate(global_ids.tolist()):
                local_ids[int(global_id)] = local_id
            local_ids_by_node_type[node_type] = local_ids
        anchor_local_id = local_ids_by_node_type[_PPR_PRODUCT][self._ANCHOR_GLOBAL_ID]
        edge_index_dict: dict[EdgeType, torch.Tensor] = {}
        edge_attr_dict: dict[EdgeType, torch.Tensor] = {}
        ppr_is_expanded_dict: dict[EdgeType, torch.Tensor] = {}
        for edge_type in edge_type_order:
            destination_global_ids, weights = self._EDGES[edge_type]
            destination_local_ids: list[int] = []
            expanded_flags: list[bool] = []
            for global_id in destination_global_ids:
                destination_local_ids.append(
                    local_ids_by_node_type[edge_type[2]][global_id]
                )
                expanded_flags.append((str(edge_type[2]), global_id) in self._EXPANDED)
            edge_index_dict[edge_type] = torch.tensor(
                [[anchor_local_id] * len(destination_local_ids), destination_local_ids]
            )
            edge_attr_dict[edge_type] = torch.tensor(weights).unsqueeze(1)
            ppr_is_expanded_dict[edge_type] = torch.tensor(expanded_flags)
        node_type_offsets: dict[NodeType, int] = {}
        token_names: list[tuple[str, int]] = []
        for node_type in (_PPR_PRODUCT, _PPR_INTEREST):
            node_type_offsets[node_type] = len(token_names)
            for global_id in node_global_ids_dict[node_type].tolist():
                token_names.append((str(node_type), int(global_id)))
        grids = build_ppr_sequence_grids(
            edge_index_dict=edge_index_dict,
            edge_attr_dict=edge_attr_dict,
            ppr_is_expanded_dict=ppr_is_expanded_dict,
            node_type_offsets=node_type_offsets,
            anchor_indices=torch.tensor(
                [node_type_offsets[_PPR_PRODUCT] + anchor_local_id]
            ),
            num_nodes=len(token_names),
            max_seq_len=max_seq_len,
            include_anchor_first=True,
            device=torch.device("cpu"),
            return_edge_weights=False,
            return_relation_features=False,
            return_expanded_token_mask=True,
            node_global_ids_dict=node_global_ids_dict,
        )
        assert grids.expanded_token_mask is not None
        valid = grids.valid_mask[0]
        tokens = [token_names[i] for i in grids.node_index[0][valid].tolist()]
        flags = grids.expanded_token_mask[0][valid].tolist()
        return tokens, dict(zip(tokens, flags))

    @parameterized.expand(
        [param("cut_inside_ties", max_seq_len=4), param("all", max_seq_len=8)]
    )
    def test_grids_ignore_edge_type_order_and_local_numbering(
        self, _name: str, max_seq_len: int
    ) -> None:
        tokens_a, flags_a = self._build_grids(
            [_PRODUCT_TO_PRODUCT_PPR, _PRODUCT_TO_INTEREST_PPR],
            product_global_ids=[7, 1, 3, 9],
            interest_global_ids=[2, 5],
            max_seq_len=max_seq_len,
        )
        tokens_b, flags_b = self._build_grids(
            [_PRODUCT_TO_INTEREST_PPR, _PRODUCT_TO_PRODUCT_PPR],
            product_global_ids=[9, 3, 7, 1],
            interest_global_ids=[5, 2],
            max_seq_len=max_seq_len,
        )
        self.assertEqual(tokens_a, tokens_b)
        # Canonical: weight desc, then node type name ("i" < "p"), then global id.
        expected = [("p", 7), ("p", 1), ("i", 2), ("i", 5), ("p", 3), ("p", 9)]
        self.assertEqual(tokens_a, expected[: min(max_seq_len, len(expected))])
        # The expanded flags follow their edges through the canonical permutation.
        self.assertEqual(flags_a, flags_b)
        for token, flag in flags_a.items():
            if token == ("p", self._ANCHOR_GLOBAL_ID):
                self.assertEqual(flag, -1)
            else:
                self.assertEqual(flag, int(token in self._EXPANDED), token)

    def test_grids_unchanged_without_ties(self) -> None:
        node_global_ids_dict = {
            _PPR_PRODUCT: torch.tensor([7, 1, 3]),
            _PPR_INTEREST: torch.tensor([5]),
        }
        grids = build_ppr_sequence_grids(
            edge_index_dict={
                _PRODUCT_TO_INTEREST_PPR: torch.tensor([[0], [0]]),
                _PRODUCT_TO_PRODUCT_PPR: torch.tensor([[0, 0], [2, 1]]),
            },
            edge_attr_dict={
                _PRODUCT_TO_INTEREST_PPR: torch.tensor([[0.2]]),
                _PRODUCT_TO_PRODUCT_PPR: torch.tensor([[0.1], [0.4]]),
            },
            ppr_is_expanded_dict={},
            node_type_offsets={_PPR_PRODUCT: 0, _PPR_INTEREST: 3},
            anchor_indices=torch.tensor([0]),
            num_nodes=4,
            max_seq_len=4,
            include_anchor_first=True,
            device=torch.device("cpu"),
            return_edge_weights=False,
            return_relation_features=False,
            return_expanded_token_mask=False,
            node_global_ids_dict=node_global_ids_dict,
        )
        token_names = [("p", 7), ("p", 1), ("p", 3), ("i", 5)]
        valid = grids.valid_mask[0]
        tokens = [token_names[i] for i in grids.node_index[0][valid].tolist()]
        self.assertEqual(tokens, [("p", 7), ("p", 1), ("i", 5), ("p", 3)])


class TestGetNodeGlobalIdsDict(TestCase):
    def test_returns_ids_of_node_types_that_have_them(self) -> None:
        data = HeteroData()
        data["user"].x = torch.zeros(2, 1)
        data["user"].node = torch.tensor([10, 4])
        data["story"].x = torch.zeros(1, 1)
        global_ids = get_node_global_ids_dict(data)
        self.assertEqual(set(global_ids), {"user"})
        torch.testing.assert_close(global_ids["user"], torch.tensor([10, 4]))

    def test_raises_when_ids_and_feature_rows_differ(self) -> None:
        data = HeteroData()
        data["user"].x = torch.zeros(3, 1)
        data["user"].node = torch.tensor([10, 4])
        with self.assertRaises(ValueError):
            get_node_global_ids_dict(data)


if __name__ == "__main__":
    absltest.main()
