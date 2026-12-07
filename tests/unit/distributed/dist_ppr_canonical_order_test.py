"""PPR GraphTransformer sequences must not depend on the batch a seed is sampled in.

Forward push splits a node's residual equally over its neighbours, so a seed's hop-1
neighbours of DIFFERENT node types tie exactly. Ties used to be broken by the batch's
edge type insertion order and local node numbering, which differ between an ABLP batch
(anchor + co-seeded positive) and a node-only ``DistNeighborLoader`` batch (random
negatives, inference). Sinusoidal positional encoding then turned that order into a
positive-vs-negative signature. These tests pin the canonical order
``(-weight, destination node type, global id)``.

Graph (edge_dir="out", every edge stored in both directions):

    story0 -- story1, story0 -- story2, story0 -- hub0, story0 -- hub1
        (all four are leaves, so they tie exactly across two node types)
    user0 -- story3, user0 -- hub2, story3 -- hub2, user0 -- user1, user1 -- story4
        (the anchor's walk registers story3/story4/hub2 first, shifting local ids)
    label: user0 -> story0 (supervision only)
"""

from dataclasses import dataclass
from typing import Final

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import shutdown_rpc
from graphlearn_torch.typing import reverse_edge_type
from torch_geometric.data import HeteroData
from torch_geometric.typing import EdgeType as PyGEdgeType

from gigl.distributed.dist_ablp_neighborloader import DistABLPLoader
from gigl.distributed.distributed_neighborloader import DistNeighborLoader
from gigl.distributed.sampler_options import PPRSamplerOptions
from gigl.nn.graph_transformer import GraphTransformerEncoder
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.transforms.graph_transformer import (
    PPR_EXPANDED_FEATURE_NAME,
    build_ppr_sequence_grids,
    get_node_global_ids_dict,
    get_node_type_offsets,
    lookup_pairwise_relation_indices,
)
from tests.test_assets.distributed.test_dataset import (
    STORY,
    STORY_TO_USER,
    USER,
    USER_TO_STORY,
    create_heterogeneous_dataset_for_ablp,
)
from tests.test_assets.distributed.utils import create_test_process_group
from tests.test_assets.test_case import TestCase

HUB: Final[NodeType] = NodeType("hub")
TO: Final[Relation] = Relation("to")
USER_TO_USER: Final[EdgeType] = EdgeType(USER, TO, USER)
STORY_TO_STORY: Final[EdgeType] = EdgeType(STORY, TO, STORY)
USER_TO_HUB: Final[EdgeType] = EdgeType(USER, TO, HUB)
HUB_TO_USER: Final[EdgeType] = EdgeType(HUB, TO, USER)
STORY_TO_HUB: Final[EdgeType] = EdgeType(STORY, TO, HUB)
HUB_TO_STORY: Final[EdgeType] = EdgeType(HUB, TO, STORY)

_MAX_SEQ_LEN: Final[int] = 6  # anchor + 5 tokens: cuts inside the tied hop-2 group
_FEATURE_DIM: Final[int] = 8


def _forward_and_reverse(
    pairs: list[tuple[int, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``pairs`` as a ``[2, E]`` edge index and its reverse."""
    forward = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    return forward, forward.flip(0).contiguous()


_STORY_TO_STORY_EDGES, _ = _forward_and_reverse([(0, 1), (0, 2)])
_STORY_TO_STORY_EDGES = torch.cat(
    [_STORY_TO_STORY_EDGES, _STORY_TO_STORY_EDGES.flip(0)], dim=1
)
_STORY_TO_HUB_EDGES, _HUB_TO_STORY_EDGES = _forward_and_reverse(
    [(0, 0), (0, 1), (3, 2)]
)
_USER_TO_STORY_EDGES, _STORY_TO_USER_EDGES = _forward_and_reverse([(0, 3), (1, 4)])
_USER_TO_HUB_EDGES, _HUB_TO_USER_EDGES = _forward_and_reverse([(0, 2)])
_USER_TO_USER_EDGES = torch.tensor([[0, 1], [1, 0]])

_EDGE_INDICES: Final[dict[EdgeType, torch.Tensor]] = {
    USER_TO_USER: _USER_TO_USER_EDGES,
    USER_TO_STORY: _USER_TO_STORY_EDGES,
    STORY_TO_USER: _STORY_TO_USER_EDGES,
    STORY_TO_STORY: _STORY_TO_STORY_EDGES,
    STORY_TO_HUB: _STORY_TO_HUB_EDGES,
    HUB_TO_STORY: _HUB_TO_STORY_EDGES,
    USER_TO_HUB: _USER_TO_HUB_EDGES,
    HUB_TO_USER: _HUB_TO_USER_EDGES,
}
_NUM_NODES: Final[dict[NodeType, int]] = {USER: 2, STORY: 5, HUB: 3}
# Relation vocabulary: the message edge types and the reversed types the sampler emits.
_RELATION_EDGE_TYPES: Final[list[EdgeType]] = sorted(
    set(_EDGE_INDICES) | {EdgeType(*reverse_edge_type(et)) for et in _EDGE_INDICES}
)


@dataclass(frozen=True)
class _SeedView:
    """A seed's sequence in batch-independent terms, plus its embedding."""

    tokens: list[tuple[str, int]]
    weights: list[float]
    relations: set[tuple[int, ...]]
    embedding: torch.Tensor


def _node_features() -> dict[NodeType, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    node_features: dict[NodeType, torch.Tensor] = {}
    for node_type, num_nodes in _NUM_NODES.items():
        node_features[node_type] = torch.randn(
            num_nodes, _FEATURE_DIM, generator=generator
        )
    return node_features


def _options() -> PPRSamplerOptions:
    # Residual top-up and sampled edges on, so a co-seeded ABLP positive can enter the batch.
    return PPRSamplerOptions(
        alpha=0.5,
        eps=1e-6,
        max_ppr_nodes=_MAX_SEQ_LEN - 1,
        enable_residual_topup=True,
        include_sampled_edges=True,
    )


def _encoder() -> GraphTransformerEncoder:
    torch.manual_seed(0)
    encoder = GraphTransformerEncoder(
        node_type_to_feat_dim_map={nt: _FEATURE_DIM for nt in _NUM_NODES},
        edge_type_to_feat_dim_map={et: 0 for et in _RELATION_EDGE_TYPES},
        hid_dim=16,
        out_dim=8,
        num_layers=2,
        num_heads=2,
        max_seq_len=_MAX_SEQ_LEN,
        sequence_construction_method="ppr",
        sequence_positional_encoding_type="sinusoidal",
        readout_mode="anchor_neighbor_attention",
        anchor_based_input_attr_names=["ppr_weight", "ppr_relation_features"],
        relation_message_mode="edge_type_attention",
        activation="swiglu",
        pe_integration_mode="add",
        dropout_rate=0.0,
        attention_dropout_rate=0.0,
        attention_backend="padded",
    )
    encoder.eval()
    return encoder


def _seed_view(datum: HeteroData, seed_type: str, seed_global_id: int) -> _SeedView:
    """Returns the seed's layout in batch-independent terms, plus its GT embedding."""
    local = (datum[seed_type].node == seed_global_id).nonzero().flatten()
    assert local.numel() == 1, (seed_type, seed_global_id, datum[seed_type].node)
    x_dict = {node_type: datum[node_type].x for node_type in datum.node_types}
    offsets = get_node_type_offsets(x_dict)
    num_nodes = sum(x.size(0) for x in x_dict.values())
    homogeneous_names: list[tuple[str, int]] = []
    for node_type in datum.node_types:
        if "node" in datum[node_type]:
            for global_id in datum[node_type].node.tolist():
                homogeneous_names.append((str(node_type), int(global_id)))
        else:  # a node type the batch never reached
            assert x_dict[node_type].size(0) == 0, (node_type, datum[node_type])
    edge_index_dict: dict[PyGEdgeType, torch.Tensor] = {}
    edge_attr_dict: dict[PyGEdgeType, torch.Tensor] = {}
    expanded_dict: dict[PyGEdgeType, torch.Tensor] = {}
    for edge_type in datum.edge_types:
        store = datum[edge_type]
        if "edge_index" not in store:
            continue
        edge_index_dict[edge_type] = store.edge_index
        if getattr(store, "edge_attr", None) is not None:
            edge_attr_dict[edge_type] = store.edge_attr
        if getattr(store, PPR_EXPANDED_FEATURE_NAME, None) is not None:
            expanded_dict[edge_type] = getattr(store, PPR_EXPANDED_FEATURE_NAME)
    anchor = offsets[seed_type] + local
    grids = build_ppr_sequence_grids(
        edge_index_dict=edge_index_dict,
        edge_attr_dict=edge_attr_dict,
        ppr_is_expanded_dict=expanded_dict,
        node_type_offsets=offsets,
        anchor_indices=anchor,
        num_nodes=num_nodes,
        max_seq_len=_MAX_SEQ_LEN,
        include_anchor_first=True,
        device=torch.device("cpu"),
        return_edge_weights=True,
        return_relation_features=True,
        return_expanded_token_mask=True,
        node_global_ids_dict=get_node_global_ids_dict(datum),
    )
    valid = grids.valid_mask[0]
    tokens = [homogeneous_names[i] for i in grids.node_index[0][valid].tolist()]
    assert grids.ppr_weight is not None
    weights = grids.ppr_weight[0][valid, 0].tolist()
    relations = lookup_pairwise_relation_indices(
        edge_index_dict=edge_index_dict,
        node_index_sequences=grids.node_index,
        valid_mask=grids.valid_mask,
        relation_edge_types=_RELATION_EDGE_TYPES,
        node_type_offsets=offsets,
        num_nodes=num_nodes,
        device=torch.device("cpu"),
        expanded_token_mask=grids.expanded_token_mask,
    )
    relation_set: set[tuple[int, ...]] = set()
    if relations is not None:
        relation_set = {tuple(row[1:]) for row in relations.tolist()}
    # The packed path (CUDA-only at run time) must lay the seed out the same way.
    packed = _encoder()._build_packed_ppr_layout(
        edge_index_dict=edge_index_dict,
        edge_attr_dict=edge_attr_dict,
        ppr_is_expanded_dict=expanded_dict,
        node_type_offsets=offsets,
        num_nodes=num_nodes,
        anchor_indices=anchor,
        data=datum,
    )
    packed_tokens = [homogeneous_names[i] for i in packed.node_index.tolist()]
    assert packed_tokens == tokens, (packed_tokens, tokens)
    with torch.no_grad():
        embedding = _encoder()(
            data=datum, anchor_node_type=NodeType(seed_type), anchor_node_ids=local
        )[0]
    return _SeedView(
        tokens=tokens, weights=weights, relations=relation_set, embedding=embedding
    )


def _assert_same(expected: _SeedView, actual: _SeedView, tag: str) -> None:
    assert expected.tokens == actual.tokens, (
        f"{tag}: tokens {expected.tokens} != {actual.tokens}"
    )
    assert expected.weights == actual.weights, (
        f"{tag}: weights {expected.weights} != {actual.weights}"
    )
    assert expected.relations == actual.relations, (
        f"{tag}: relations {sorted(expected.relations)} != {sorted(actual.relations)}"
    )
    assert torch.allclose(expected.embedding, actual.embedding, atol=1e-6, rtol=0), (
        f"{tag}: embedding {expected.embedding} != {actual.embedding}"
    )


def _run_ablp_vs_node_batches(_process_index: int) -> None:
    create_test_process_group()
    dataset = create_heterogeneous_dataset_for_ablp(
        positive_labels={0: [0], 1: [4]},
        train_node_ids=[0],
        val_node_ids=[1],
        test_node_ids=[],
        edge_indices=_EDGE_INDICES,
        node_features=_node_features(),
        edge_dir="out",
    )
    ablp = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[],
        # The dataset's one train anchor, user0.
        input_nodes=(USER, torch.tensor([0])),
        supervision_edge_type=USER_TO_STORY,
        sampler_options=_options(),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )
    ablp_batch = next(iter(ablp))
    assert isinstance(ablp_batch, HeteroData)
    # The co-seeded positive story0, as the trainer embeds it.
    reference = _seed_view(ablp_batch, str(STORY), 0)
    # story0's hop-1 neighbours span two node types and tie exactly.
    hop1_weights = [w for w in reference.weights[1:] if w == reference.weights[1]]
    assert len(hop1_weights) == 4, reference
    hop1_node_types = {node_type for node_type, _ in reference.tokens[1:]}
    assert hop1_node_types >= {str(STORY), str(HUB)}, reference

    for seeds in ([0], [2, 0, 4], [4, 3, 1, 0], [1, 0]):
        loader = DistNeighborLoader(
            dataset=dataset,
            input_nodes=(STORY, torch.tensor(seeds)),
            num_neighbors=[],
            sampler_options=_options(),
            pin_memory_device=torch.device("cpu"),
            batch_size=len(seeds),
        )
        node_batch = next(iter(loader))
        assert isinstance(node_batch, HeteroData)
        _assert_same(reference, _seed_view(node_batch, str(STORY), 0), f"seeds={seeds}")
    shutdown_rpc()


class PPRCanonicalOrderTest(TestCase):
    def tearDown(self) -> None:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        super().tearDown()

    def test_ablp_and_node_batches_embed_a_seed_identically(self) -> None:
        mp.spawn(fn=_run_ablp_vs_node_batches)


if __name__ == "__main__":
    absltest.main()
