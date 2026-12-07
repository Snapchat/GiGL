"""Tests for ``PPRSamplerOptions.terminal_node_types`` (dead-end PPR node types).

Graph (edge_dir="out", every edge stored in both directions):

    user0 -- user1            (user <-> user, base path)
    user0 -- story0           (user <-> story)
    user1 -- story1
    user2 -- story2
    user0 -- hub0             (user <-> hub)
    user2 -- hub0
    story1 -- hub0            (story <-> hub)
    story2 -- hub0

With ``terminal_node_types={hub}`` a walk from user0 can enter hub0 but never leave it, so
user2 and story2 (reachable from user0 only THROUGH hub0) must not appear, while hub0 still
appears with the exact mass it receives.
"""

from collections import defaultdict
from typing import Final, Optional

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
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from tests.test_assets.distributed.test_dataset import (
    STORY,
    STORY_TO_USER,
    USER,
    USER_TO_STORY,
    create_heterogeneous_dataset,
    create_heterogeneous_dataset_for_ablp,
)
from tests.test_assets.distributed.utils import create_test_process_group
from tests.test_assets.test_case import TestCase

HUB: Final[NodeType] = NodeType("hub")
USER_TO_USER: Final[EdgeType] = EdgeType(USER, Relation("to"), USER)
USER_TO_HUB: Final[EdgeType] = EdgeType(USER, Relation("to"), HUB)
HUB_TO_USER: Final[EdgeType] = EdgeType(HUB, Relation("to"), USER)
STORY_TO_HUB: Final[EdgeType] = EdgeType(STORY, Relation("to"), HUB)
HUB_TO_STORY: Final[EdgeType] = EdgeType(HUB, Relation("to"), STORY)

_ALPHA = 0.5
_EPS = 1e-7
_MAX_PPR_NODES = 10
_ATOL = 1e-5


def _both(pairs: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    fwd = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    return fwd, fwd.flip(0).contiguous()


_U2U = torch.tensor([[0, 1], [1, 0]])
_U2S, _S2U = _both([(0, 0), (1, 1), (2, 2)])
_U2H, _H2U = _both([(0, 0), (2, 0)])
_S2H, _H2S = _both([(1, 0), (2, 0)])

_EDGE_INDICES: dict[EdgeType, torch.Tensor] = {
    USER_TO_USER: _U2U,
    USER_TO_STORY: _U2S,
    STORY_TO_USER: _S2U,
    USER_TO_HUB: _U2H,
    HUB_TO_USER: _H2U,
    STORY_TO_HUB: _S2H,
    HUB_TO_STORY: _H2S,
}


def _reference_scores(
    seed: tuple[str, int],
    terminal: set[str],
    edge_indices: dict[EdgeType, torch.Tensor],
) -> dict[str, dict[int, float]]:
    """Exact PPR of the kernel's push (edge_dir="out"): x = a*e_s + (1-a) * sum_u x(u)/deg(u)
    over NON-terminal u; terminal nodes absorb everything they receive."""
    out_nbrs: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
    for (src_t, _, dst_t), ei in edge_indices.items():
        for s, d in zip(ei[0].tolist(), ei[1].tolist()):
            out_nbrs[(str(src_t), s)].append((str(dst_t), d))
    nodes = set(out_nbrs) | {n for v in out_nbrs.values() for n in v} | {seed}
    x = {n: 0.0 for n in nodes}
    for _ in range(500):
        nxt = {n: 0.0 for n in nodes}
        nxt[seed] += _ALPHA
        for u, val in x.items():
            if u[0] in terminal or not out_nbrs.get(u):
                continue
            share = (1 - _ALPHA) * val / len(out_nbrs[u])
            for v in out_nbrs[u]:
                nxt[v] += share
        x = nxt
    out: dict[str, dict[int, float]] = defaultdict(dict)
    for (t, i), val in x.items():
        if val > 0:
            out[t][i] = val
    return out


def _sampler_scores(datum: HeteroData, seed_type: str) -> dict[str, dict[int, float]]:
    """Global-id PPR scores of batch seed 0 (batch_size=1) keyed by node type."""
    out: dict[str, dict[int, float]] = {}
    for edge_type in datum.edge_types:
        if edge_type[0] != seed_type or edge_type[1] != "ppr":
            continue
        ntype = edge_type[2]
        ei = datum[edge_type].edge_index
        w = datum[edge_type].edge_attr[:, 0]
        ids = datum[ntype].node
        out[str(ntype)] = {
            int(ids[ei[1, j]].item()): float(w[j].item())
            for j in range(ei.size(1))
            if int(ei[0, j].item()) == 0
        }
    return {k: v for k, v in out.items() if v}


def _assert_matches(got, want, tag: str) -> None:
    assert set(got) == set(want), f"{tag}: node types {sorted(got)} != {sorted(want)}"
    for t in want:
        assert set(got[t]) == set(want[t]), (
            f"{tag}: {t} ids {sorted(got[t])} != {sorted(want[t])}"
        )
        for i, v in want[t].items():
            assert abs(got[t][i] - v) < _ATOL, f"{tag}: {t}[{i}] {got[t][i]} != {v}"


def _options(terminal: Optional[tuple[str, ...]], **kw) -> PPRSamplerOptions:
    base = dict(alpha=_ALPHA, eps=_EPS, max_ppr_nodes=_MAX_PPR_NODES)
    base.update(kw)
    if terminal is not None:
        base["terminal_node_types"] = terminal
    return PPRSamplerOptions(**base)


def _neighbor_batch(dataset, seed: int, options: PPRSamplerOptions) -> HeteroData:
    loader = DistNeighborLoader(
        dataset=dataset,
        input_nodes=(USER, torch.tensor([seed])),
        num_neighbors=[],
        sampler_options=options,
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )
    datum = next(iter(loader))
    assert isinstance(datum, HeteroData)
    return datum


def _run_terminal_neighbor_loader(_: int, sampled_edges: bool) -> None:
    create_test_process_group()
    dataset = create_heterogeneous_dataset(edge_indices=_EDGE_INDICES, edge_dir="out")
    kw = dict(
        include_sampled_edges=sampled_edges,
    )
    for seed in (0, 1, 2):
        datum = _neighbor_batch(dataset, seed, _options((str(HUB),), **kw))
        got = _sampler_scores(datum, str(USER))
        want = _reference_scores((str(USER), seed), {str(HUB)}, _EDGE_INDICES)
        _assert_matches(got, want, f"seed={seed}")
        if seed == 0:
            # user2 / story2 are reachable from user0 only through hub0.
            assert 2 not in got.get(str(USER), {}), got
            assert 2 not in got.get(str(STORY), {}), got
            # hub0 itself still receives mass: from user0 (1/3 of user0's push) and story1.
            assert 0 in got[str(HUB)], got
            assert int(datum[USER].node.tolist().count(2)) == 0
            assert int(datum[STORY].node.tolist().count(2)) == 0
            assert 0 in datum[HUB].node.tolist()
        if sampled_edges:
            # No original edge may come from a hub-owned (never fetched) row. With edge_dir="out"
            # GLT emits a fetched (src -> dst) row under reverse_edge_type(src_type -> dst_type).
            for hub_owned in (HUB_TO_USER, HUB_TO_STORY):
                et = reverse_edge_type(hub_owned)
                assert (
                    et not in datum.edge_types or datum[et].edge_index.numel() == 0
                ), et
            # ...but the relation edge INTO the hub token (fetched from the user's row) is kept.
            if seed in (0, 2):
                et = reverse_edge_type(USER_TO_HUB)
                assert et in datum.edge_types and datum[et].edge_index.size(1) > 0, (
                    datum
                )
    shutdown_rpc()


def _run_terminal_ablp_loader(_: int) -> None:
    create_test_process_group()
    dataset = create_heterogeneous_dataset_for_ablp(
        positive_labels={0: [0], 1: [1], 2: [2]},
        train_node_ids=[0, 1],
        val_node_ids=[2],
        test_node_ids=[],
        edge_indices=_EDGE_INDICES,
        edge_dir="out",
    )
    train_ids = dataset.train_node_ids
    assert isinstance(train_ids, dict)
    loader = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[],
        input_nodes=(USER, train_ids[USER]),
        supervision_edge_type=USER_TO_STORY,
        sampler_options=_options((str(HUB),)),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )
    checked = 0
    for datum in loader:
        assert isinstance(datum, HeteroData)
        seed = int(datum[USER].batch[0].item())
        got = _sampler_scores(datum, str(USER))
        # ABLP drops label edges from traversal; the message-passing graph is unchanged here.
        want = _reference_scores((str(USER), seed), {str(HUB)}, _EDGE_INDICES)
        _assert_matches(got, want, f"ablp seed={seed}")
        if seed == 0:
            assert 2 not in got.get(str(USER), {}) and 2 not in got.get(
                str(STORY), {}
            ), got
            assert 0 in got[str(HUB)], got
        checked += 1
    assert checked == 2, checked
    shutdown_rpc()


def _flatten(datum: HeteroData) -> dict:
    out = {}
    for et in datum.edge_types:
        out[("ei",) + tuple(et)] = datum[et].edge_index
        if "edge_attr" in datum[et]:
            out[("ea",) + tuple(et)] = datum[et].edge_attr
    for nt in datum.node_types:
        out[("node", nt)] = datum[nt].node
    return out


def _run_empty_equals_default(_: int, sampled_edges: bool) -> None:
    create_test_process_group()
    dataset = create_heterogeneous_dataset(edge_indices=_EDGE_INDICES, edge_dir="out")
    for seed in (0, 1, 2):
        a = _flatten(
            _neighbor_batch(
                dataset, seed, _options(None, include_sampled_edges=sampled_edges)
            )
        )
        b = _flatten(
            _neighbor_batch(
                dataset, seed, _options((), include_sampled_edges=sampled_edges)
            )
        )
        assert set(a) == set(b), (sorted(a), sorted(b))
        for k in a:
            assert torch.equal(a[k], b[k]), (seed, k, a[k], b[k])
        # And the untouched walk does cross the hub (sanity: the option is what blocks it).
        got = _sampler_scores(_neighbor_batch(dataset, seed, _options(())), str(USER))
        want = _reference_scores((str(USER), seed), set(), _EDGE_INDICES)
        _assert_matches(got, want, f"no-terminal seed={seed}")
        if seed == 0:
            assert 2 in got[str(USER)]
    shutdown_rpc()


class DistPPRTerminalNodeTypesTest(TestCase):
    def tearDown(self) -> None:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        super().tearDown()

    @parameterized.expand(
        [
            param("plain", sampled_edges=False),
            param("sampled_edges", sampled_edges=True),
        ]
    )
    def test_terminal_hub_neighbor_loader(self, _, sampled_edges) -> None:
        mp.spawn(fn=_run_terminal_neighbor_loader, args=(sampled_edges,))

    def test_terminal_hub_ablp_loader(self) -> None:
        mp.spawn(fn=_run_terminal_ablp_loader)

    @parameterized.expand(
        [
            param("ppr_only", sampled_edges=False),
            param("sampled_edges", sampled_edges=True),
        ]
    )
    def test_empty_terminal_equals_default(self, _, sampled_edges) -> None:
        mp.spawn(fn=_run_empty_equals_default, args=(sampled_edges,))


if __name__ == "__main__":
    absltest.main()
