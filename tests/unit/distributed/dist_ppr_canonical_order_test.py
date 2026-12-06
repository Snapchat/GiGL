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

from typing import Final

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import shutdown_rpc
from graphlearn_torch.typing import reverse_edge_type
from parameterized import param, parameterized
from torch_geometric.data import HeteroData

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

_MAX_SEQ_LEN = 6  # anchor + 5 tokens: cuts inside the tied hop-2 group
_FEAT_DIM = 8


def _both(pairs: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    fwd = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    return fwd, fwd.flip(0).contiguous()


_S2S, _ = _both([(0, 1), (0, 2)])
_S2S = torch.cat([_S2S, _S2S.flip(0)], dim=1)
_S2H, _H2S = _both([(0, 0), (0, 1), (3, 2)])
_U2S, _S2U = _both([(0, 3), (1, 4)])
_U2H, _H2U = _both([(0, 2)])
_U2U = torch.tensor([[0, 1], [1, 0]])

_EDGE_INDICES: dict[EdgeType, torch.Tensor] = {
    USER_TO_USER: _U2U,
    USER_TO_STORY: _U2S,
    STORY_TO_USER: _S2U,
    STORY_TO_STORY: _S2S,
    STORY_TO_HUB: _S2H,
    HUB_TO_STORY: _H2S,
    USER_TO_HUB: _U2H,
    HUB_TO_USER: _H2U,
}
_NUM_NODES = {USER: 2, STORY: 5, HUB: 3}
# Relation vocabulary: the message edge types and the reversed types the sampler emits.
_RELATION_EDGE_TYPES: list[EdgeType] = sorted(
    {et for et in _EDGE_INDICES}
    | {EdgeType(*reverse_edge_type(et)) for et in _EDGE_INDICES}
)


def _node_features() -> dict[NodeType, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    return {
        nt: torch.randn(n, _FEAT_DIM, generator=generator)
        for nt, n in _NUM_NODES.items()
    }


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
        node_type_to_feat_dim_map={nt: _FEAT_DIM for nt in _NUM_NODES},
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


def _seed_view(datum: HeteroData, seed_type: str, seed_gid: int) -> dict:
    """The seed's layout in batch-independent terms, plus its GT embedding."""
    local = (datum[seed_type].node == seed_gid).nonzero().flatten()
    assert local.numel() == 1, (seed_type, seed_gid, datum[seed_type].node)
    x_dict = {nt: datum[nt].x for nt in datum.node_types}
    offsets = get_node_type_offsets(x_dict)
    num_nodes = sum(x.size(0) for x in x_dict.values())
    homo_names: list[tuple[str, int]] = []
    for nt in datum.node_types:
        if "node" in datum[nt]:
            homo_names += [(str(nt), int(g)) for g in datum[nt].node.tolist()]
        else:  # a node type the batch never reached
            assert x_dict[nt].size(0) == 0, (nt, datum[nt])
    edge_index_dict, edge_attr_dict, expanded_dict = {}, {}, {}
    for et in datum.edge_types:
        store = datum[et]
        if "edge_index" not in store:
            continue
        edge_index_dict[et] = store.edge_index
        if getattr(store, "edge_attr", None) is not None:
            edge_attr_dict[et] = store.edge_attr
        if getattr(store, PPR_EXPANDED_FEATURE_NAME, None) is not None:
            expanded_dict[et] = getattr(store, PPR_EXPANDED_FEATURE_NAME)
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
    tokens = [homo_names[i] for i in grids.node_index[0][valid].tolist()]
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
    relation_set = (
        set() if relations is None else {tuple(row[1:]) for row in relations.tolist()}
    )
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
    packed_tokens = [homo_names[i] for i in packed.node_index.tolist()]
    assert packed_tokens == tokens, (packed_tokens, tokens)
    with torch.no_grad():
        embedding = _encoder()(
            data=datum, anchor_node_type=NodeType(seed_type), anchor_node_ids=local
        )[0]
    return dict(
        tokens=tokens, weights=weights, relations=relation_set, embedding=embedding
    )


def _assert_same(a: dict, b: dict, tag: str) -> None:
    assert a["tokens"] == b["tokens"], f"{tag}: tokens {a['tokens']} != {b['tokens']}"
    assert a["weights"] == b["weights"], (
        f"{tag}: weights {a['weights']} != {b['weights']}"
    )
    assert a["relations"] == b["relations"], (
        f"{tag}: relations {sorted(a['relations'])} != {sorted(b['relations'])}"
    )
    assert torch.allclose(a["embedding"], b["embedding"], atol=1e-6, rtol=0), (
        f"{tag}: embedding {a['embedding']} != {b['embedding']}"
    )


def _run_ablp_vs_node_batches(_: int) -> None:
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
    train_ids = dataset.train_node_ids
    assert isinstance(train_ids, dict)
    ablp = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[],
        input_nodes=(USER, train_ids[USER]),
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
    hop1 = [w for w in reference["weights"][1:] if w == reference["weights"][1]]
    assert len(hop1) == 4, reference
    assert {t for t, _ in reference["tokens"][1:]} >= {str(STORY), str(HUB)}, reference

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


def _grids_tokens(
    edge_index_dict: dict,
    edge_attr_dict: dict,
    node_ids: dict,
    x_counts: dict,
    max_seq_len: int,
    anchor_gid: int = 7,
) -> list[tuple[str, int]]:
    offsets, num_nodes, names = {}, 0, []
    for nt, n in x_counts.items():
        offsets[nt] = num_nodes
        num_nodes += n
        names += [(nt, int(g)) for g in node_ids[nt].tolist()]
    grids = build_ppr_sequence_grids(
        edge_index_dict=edge_index_dict,
        edge_attr_dict=edge_attr_dict,
        ppr_is_expanded_dict={},
        node_type_offsets=offsets,
        anchor_indices=torch.tensor([offsets["p"] + names.index(("p", anchor_gid))]),
        num_nodes=num_nodes,
        max_seq_len=max_seq_len,
        include_anchor_first=True,
        device=torch.device("cpu"),
        return_edge_weights=False,
        return_relation_features=False,
        return_expanded_token_mask=False,
        node_global_ids_dict=node_ids,
    )
    return [names[i] for i in grids.node_index[0][grids.valid_mask[0]].tolist()]


class PPRCanonicalOrderTest(TestCase):
    def tearDown(self) -> None:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        super().tearDown()

    def test_ablp_and_node_batches_embed_a_seed_identically(self) -> None:
        mp.spawn(fn=_run_ablp_vs_node_batches)

    @parameterized.expand(
        [param("cut_inside_ties", max_seq_len=4), param("all", max_seq_len=8)]
    )
    def test_grids_ignore_edge_type_order_and_local_numbering(
        self, _, max_seq_len
    ) -> None:
        # Seed p:7 with tied neighbours p:{3,9} and i:{5,2}, and one stronger p:1.
        # Batch A: types inserted (p,i), local ids in one order; batch B: (i,p), shuffled.
        def batch(type_order, p_ids, i_ids):
            node_ids = {"p": torch.tensor(p_ids), "i": torch.tensor(i_ids)}
            lp = {g: k for k, g in enumerate(p_ids)}
            li = {g: k for k, g in enumerate(i_ids)}
            parts = {
                ("p", "ppr", "p"): ([lp[1], lp[9], lp[3]], [0.5, 0.25, 0.25]),
                ("p", "ppr", "i"): ([li[2], li[5]], [0.25, 0.25]),
            }
            ei, ea = {}, {}
            for et in type_order:
                dst, w = parts[et]
                ei[et] = torch.tensor([[lp[7]] * len(dst), dst])
                ea[et] = torch.tensor(w).unsqueeze(1)
            return ei, ea, node_ids, {"p": len(p_ids), "i": len(i_ids)}

        a = _grids_tokens(
            *batch([("p", "ppr", "p"), ("p", "ppr", "i")], [7, 1, 3, 9], [2, 5]),
            max_seq_len,
        )
        b = _grids_tokens(
            *batch([("p", "ppr", "i"), ("p", "ppr", "p")], [9, 3, 7, 1], [5, 2]),
            max_seq_len,
        )
        self.assertEqual(a, b)
        # Canonical: weight desc, then node type name ("i" < "p"), then global id.
        expected = [("p", 7), ("p", 1), ("i", 2), ("i", 5), ("p", 3), ("p", 9)]
        self.assertEqual(a, expected[: min(max_seq_len, len(expected))])

    def test_grids_unchanged_without_ties(self) -> None:
        node_ids = {"p": torch.tensor([7, 1, 3]), "i": torch.tensor([5])}
        ei = {
            ("p", "ppr", "i"): torch.tensor([[0], [0]]),
            ("p", "ppr", "p"): torch.tensor([[0, 0], [2, 1]]),
        }
        ea = {
            ("p", "ppr", "i"): torch.tensor([[0.2]]),
            ("p", "ppr", "p"): torch.tensor([[0.1], [0.4]]),
        }
        tokens = _grids_tokens(ei, ea, node_ids, {"p": 3, "i": 1}, 4)
        self.assertEqual(tokens, [("p", 7), ("p", 1), ("i", 5), ("p", 3)])


if __name__ == "__main__":
    absltest.main()
