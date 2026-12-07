"""Tests for ``PPRSamplerOptions.excluded_edge_types`` (edge types the PPR walk never follows).

Graph (edge_dir="out", every edge stored in both directions):

    user0 -- user1            (user <-> user)
    user0 -- story0           (user <-> story)
    user1 -- story1
    user2 -- story2
    user0 -- grp0             (user <-> group)
    user2 -- grp0
    story1 -- grp0            (story <-> group)

Excluding every edge type INTO group (``user -> group`` and ``story -> group``) makes
group unreachable: no group tokens / nodes / sampled edges, and user2 / story2 (reachable
from user0 only THROUGH grp0) disappear. The PPR scores must equal exact PPR on the graph with the
excluded edge types deleted (the push normalizes by the neighbors it actually fetched).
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

GRP: Final[NodeType] = NodeType("group")
USER_TO_USER: Final[EdgeType] = EdgeType(USER, Relation("to"), USER)
USER_TO_GRP: Final[EdgeType] = EdgeType(USER, Relation("to"), GRP)
GRP_TO_USER: Final[EdgeType] = EdgeType(GRP, Relation("to"), USER)
STORY_TO_GRP: Final[EdgeType] = EdgeType(STORY, Relation("to"), GRP)
GRP_TO_STORY: Final[EdgeType] = EdgeType(GRP, Relation("to"), STORY)
INTO_GROUP: Final[tuple[EdgeType, ...]] = (USER_TO_GRP, STORY_TO_GRP)

_ALPHA = 0.5
_EPS = 1e-7
_MAX_PPR_NODES = 10
_ATOL = 1e-5


def _both(pairs: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    fwd = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    return fwd, fwd.flip(0).contiguous()


_U2U = torch.tensor([[0, 1], [1, 0]])
_U2S, _S2U = _both([(0, 0), (1, 1), (2, 2)])
_U2A, _A2U = _both([(0, 0), (2, 0)])
_S2A, _A2S = _both([(1, 0)])

_EDGE_INDICES: dict[EdgeType, torch.Tensor] = {
    USER_TO_USER: _U2U,
    USER_TO_STORY: _U2S,
    STORY_TO_USER: _S2U,
    USER_TO_GRP: _U2A,
    GRP_TO_USER: _A2U,
    STORY_TO_GRP: _S2A,
    GRP_TO_STORY: _A2S,
}


def _reference_scores(
    seed: tuple[str, int],
    excluded: tuple[EdgeType, ...],
    terminal: frozenset[str] = frozenset(),
) -> dict[str, dict[int, float]]:
    """Exact PPR (edge_dir="out") on the graph with the excluded edge types DELETED:
    x = a*e_s + (1-a) * sum_u x(u)/deg'(u) over non-terminal u, deg' = degree without excluded types."""
    excluded_keys = {tuple(map(str, et)) for et in excluded}
    out_nbrs: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
    for et, ei in _EDGE_INDICES.items():
        if tuple(map(str, et)) in excluded_keys:
            continue
        src_t, _, dst_t = et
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
        if (
            ei.numel() == 0
        ):  # an excluded/unreachable type may still appear as an EMPTY ppr edge type
            continue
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


def _assert_no_group(datum: HeteroData, tag: str) -> None:
    if GRP in datum.node_types and "node" in datum[GRP]:
        assert datum[GRP].node.numel() == 0, f"{tag}: group nodes {datum[GRP].node}"
    for et in datum.edge_types:
        if GRP in (et[0], et[-1]):
            assert datum[et].edge_index.numel() == 0, f"{tag}: group edges in {et}"


def _options(excluded: Optional[tuple[EdgeType, ...]], **kw) -> PPRSamplerOptions:
    base = dict(alpha=_ALPHA, eps=_EPS, max_ppr_nodes=_MAX_PPR_NODES)
    base.update(kw)
    if excluded is not None:
        base["excluded_edge_types"] = excluded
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


def _run_excluded_neighbor_loader(
    _: int, sampled_edges: bool, terminal: tuple[str, ...]
) -> None:
    create_test_process_group()
    dataset = create_heterogeneous_dataset(edge_indices=_EDGE_INDICES, edge_dir="out")
    kw = dict(
        include_sampled_edges=sampled_edges,
        terminal_node_types=terminal,
    )
    for seed in (0, 1, 2):
        datum = _neighbor_batch(dataset, seed, _options(INTO_GROUP, **kw))
        got = _sampler_scores(datum, str(USER))
        want = _reference_scores((str(USER), seed), INTO_GROUP, frozenset(terminal))
        _assert_matches(got, want, f"seed={seed}")
        assert str(GRP) not in got, got
        _assert_no_group(datum, f"seed={seed}")
        if seed == 0 and not terminal:
            # user2 / story2 are reachable from user0 only through grp0.
            assert 2 not in got.get(str(USER), {}), got
            assert 2 not in got.get(str(STORY), {}), got
            assert set(got[str(USER)]) == {0, 1} and set(got[str(STORY)]) == {0, 1}, got
        if sampled_edges:
            # No original edge of an excluded type: their rows are never fetched. With edge_dir="out"
            # GLT emits a fetched (src -> dst) row under reverse_edge_type(src_type -> dst_type).
            for excluded in INTO_GROUP:
                et = reverse_edge_type(excluded)
                assert (
                    et not in datum.edge_types or datum[et].edge_index.numel() == 0
                ), et
            # ...while non-excluded rows still produce original edges.
            et = reverse_edge_type(USER_TO_STORY)
            assert et in datum.edge_types and datum[et].edge_index.size(1) > 0, datum
    shutdown_rpc()


def _run_excluded_ablp_loader(_: int) -> None:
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
        sampler_options=_options(INTO_GROUP),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )
    checked = 0
    for datum in loader:
        assert isinstance(datum, HeteroData)
        seed = int(datum[USER].batch[0].item())
        got = _sampler_scores(datum, str(USER))
        want = _reference_scores((str(USER), seed), INTO_GROUP)
        _assert_matches(got, want, f"ablp seed={seed}")
        _assert_no_group(datum, f"ablp seed={seed}")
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
        # Sanity: without the option the walk DOES reach group (the option is what blocks it).
        got = _sampler_scores(_neighbor_batch(dataset, seed, _options(())), str(USER))
        want = _reference_scores((str(USER), seed), ())
        _assert_matches(got, want, f"no-exclusion seed={seed}")
        assert 0 in got[str(GRP)], got
    shutdown_rpc()


def _run_unknown_edge_type_raises(_: int) -> None:
    from gigl.distributed.dist_ppr_sampler import _edge_type_key

    # GiGL EdgeType NamedTuples and plain GLT tuples normalize to the same key.
    assert (
        _edge_type_key(USER_TO_GRP)
        == _edge_type_key(("user", "to", "group"))
        == ("user", "to", "group")
    )


class DistPPRExcludedEdgeTypesTest(TestCase):
    def tearDown(self) -> None:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        super().tearDown()

    @parameterized.expand(
        [
            param("plain", sampled_edges=False, terminal=()),
            param("sampled_edges", sampled_edges=True, terminal=()),
            param("with_terminal_story", sampled_edges=True, terminal=("story",)),
        ]
    )
    def test_excluded_neighbor_loader(self, _, sampled_edges, terminal) -> None:
        mp.spawn(fn=_run_excluded_neighbor_loader, args=(sampled_edges, terminal))

    def test_excluded_ablp_loader(self) -> None:
        mp.spawn(fn=_run_excluded_ablp_loader)

    @parameterized.expand(
        [
            param("ppr_only", sampled_edges=False),
            param("sampled_edges", sampled_edges=True),
        ]
    )
    def test_empty_excluded_equals_default(self, _, sampled_edges) -> None:
        mp.spawn(fn=_run_empty_equals_default, args=(sampled_edges,))

    def test_edge_type_key(self) -> None:
        _run_unknown_edge_type_raises(0)


if __name__ == "__main__":
    absltest.main()
