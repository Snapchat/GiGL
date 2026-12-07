"""Tests for ``PPRSamplerOptions.terminal_node_types`` and ``excluded_edge_types``.

Graph (every edge stored in both directions):

    user0 -- user1            (user <-> user)
    user0 -- story0           (user <-> story)
    user1 -- story1
    user2 -- story2
    user0 -- hub0             (user <-> hub)
    user2 -- hub0
    story1 -- hub0            (story <-> hub)
    story2 -- hub0

user2 and story2 are reachable from user0 only through hub0. Marking hub terminal keeps
hub0 as a token but stops walks through it. Excluding the edge types the walk takes into
hub makes hub unreachable.

The reference is a power iteration of the kernel's push rather than NetworkX's
``pagerank``: ``pagerank`` sends a dangling node's mass back to the personalization vector,
while a terminal node absorbs it.
"""

from collections import defaultdict
from typing import Final, Literal

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import shutdown_rpc
from graphlearn_torch.typing import reverse_edge_type
from parameterized import param, parameterized
from torch_geometric.data import HeteroData

from gigl.distributed.dist_ablp_neighborloader import DistABLPLoader
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.dist_ppr_sampler import (
    validate_ppr_seed_types_are_not_terminal,
    validate_ppr_traversal_filters,
)
from gigl.distributed.distributed_neighborloader import DistNeighborLoader
from gigl.distributed.sampler_options import PPRSamplerOptions
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.types.graph import (
    DEFAULT_HOMOGENEOUS_EDGE_TYPE,
    DEFAULT_HOMOGENEOUS_NODE_TYPE,
)
from tests.test_assets.distributed.test_dataset import (
    STORY,
    STORY_TO_USER,
    USER,
    USER_TO_STORY,
    create_heterogeneous_dataset,
    create_heterogeneous_dataset_for_ablp,
    create_homogeneous_dataset,
)
from tests.test_assets.distributed.utils import create_test_process_group
from tests.test_assets.test_case import TestCase

HUB: Final[NodeType] = NodeType("hub")
GROUP: Final[NodeType] = NodeType("group")
USER_TO_USER: Final[EdgeType] = EdgeType(USER, Relation("to"), USER)
USER_TO_HUB: Final[EdgeType] = EdgeType(USER, Relation("to"), HUB)
HUB_TO_USER: Final[EdgeType] = EdgeType(HUB, Relation("to"), USER)
STORY_TO_HUB: Final[EdgeType] = EdgeType(STORY, Relation("to"), HUB)
HUB_TO_STORY: Final[EdgeType] = EdgeType(HUB, Relation("to"), STORY)
USER_TO_GROUP: Final[EdgeType] = EdgeType(USER, Relation("to"), GROUP)
GROUP_TO_USER: Final[EdgeType] = EdgeType(GROUP, Relation("to"), USER)

_ALPHA: Final[float] = 0.5
_EPS: Final[float] = 1e-7
_MAX_PPR_NODES: Final[int] = 10
_ATOL: Final[float] = 1e-5

EdgeDirection = Literal["in", "out"]
# Node type -> global node id -> PPR score.
ScoresByNodeType = dict[str, dict[int, float]]


def _edges_both_directions(
    pairs: list[tuple[int, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(forward, reverse)`` COO edge indices for undirected ``pairs``."""
    forward = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    return forward, forward.flip(0).contiguous()


_USER_TO_USER_EDGES = torch.tensor([[0, 1], [1, 0]])
_USER_TO_STORY_EDGES, _STORY_TO_USER_EDGES = _edges_both_directions(
    [(0, 0), (1, 1), (2, 2)]
)
_USER_TO_HUB_EDGES, _HUB_TO_USER_EDGES = _edges_both_directions([(0, 0), (2, 0)])
_STORY_TO_HUB_EDGES, _HUB_TO_STORY_EDGES = _edges_both_directions([(1, 0), (2, 0)])

_EDGE_INDICES: Final[dict[EdgeType, torch.Tensor]] = {
    USER_TO_USER: _USER_TO_USER_EDGES,
    USER_TO_STORY: _USER_TO_STORY_EDGES,
    STORY_TO_USER: _STORY_TO_USER_EDGES,
    USER_TO_HUB: _USER_TO_HUB_EDGES,
    HUB_TO_USER: _HUB_TO_USER_EDGES,
    STORY_TO_HUB: _STORY_TO_HUB_EDGES,
    HUB_TO_STORY: _HUB_TO_STORY_EDGES,
}


def _anchor_node_type(edge_type: EdgeType, edge_dir: EdgeDirection) -> NodeType:
    """The node type whose adjacency row holds ``edge_type`` for ``edge_dir``."""
    if edge_dir == "out":
        return edge_type[0]
    return edge_type[-1]


def _output_edge_type(edge_type: EdgeType, edge_dir: EdgeDirection) -> EdgeType:
    """The batch edge type GLT emits for original edges of stored ``edge_type``."""
    if edge_dir == "out":
        return EdgeType(*reverse_edge_type(edge_type))
    return edge_type


def _edge_types_walked_into_hub(edge_dir: EdgeDirection) -> tuple[EdgeType, ...]:
    """Stored edge types a walk follows from a user or story into the hub."""
    if edge_dir == "out":
        return (USER_TO_HUB, STORY_TO_HUB)
    return (HUB_TO_USER, HUB_TO_STORY)


def _reference_scores(
    seed: tuple[str, int],
    edge_dir: EdgeDirection,
    edge_indices: dict[EdgeType, torch.Tensor] = _EDGE_INDICES,
    excluded_edge_types: tuple[EdgeType, ...] = (),
    terminal_node_types: tuple[NodeType, ...] = (),
) -> ScoresByNodeType:
    """Exact PPR of the kernel's push.

    Solves ``x = alpha * e_seed + (1 - alpha) * sum_u x(u) / deg(u)`` over non-terminal
    ``u``, where ``deg`` counts only non-excluded edges. Terminal nodes absorb everything
    they receive.
    """
    neighbors: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
    for edge_type, edge_index in edge_indices.items():
        if edge_type in excluded_edge_types:
            continue
        src_type, _, dst_type = edge_type
        for src, dst in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            if edge_dir == "out":
                neighbors[(str(src_type), src)].append((str(dst_type), dst))
            else:
                neighbors[(str(dst_type), dst)].append((str(src_type), src))
    nodes: set[tuple[str, int]] = {seed}
    for node, node_neighbors in neighbors.items():
        nodes.add(node)
        nodes.update(node_neighbors)
    terminal = {str(node_type) for node_type in terminal_node_types}
    scores = {node: 0.0 for node in nodes}
    for _ in range(500):
        next_scores = {node: 0.0 for node in nodes}
        next_scores[seed] += _ALPHA
        for node, score in scores.items():
            if node[0] in terminal or not neighbors.get(node):
                continue
            share = (1 - _ALPHA) * score / len(neighbors[node])
            for neighbor in neighbors[node]:
                next_scores[neighbor] += share
        scores = next_scores
    result: ScoresByNodeType = defaultdict(dict)
    for (node_type, node_id), score in scores.items():
        if score > 0:
            result[node_type][node_id] = score
    return dict(result)


def _sampler_scores(datum: HeteroData, seed_type: str) -> ScoresByNodeType:
    """Global-id PPR scores of batch seed 0 (``batch_size=1``) keyed by node type."""
    result: ScoresByNodeType = {}
    for edge_type in datum.edge_types:
        if edge_type[0] != seed_type or edge_type[1] != "ppr":
            continue
        node_type = edge_type[2]
        edge_index = datum[edge_type].edge_index
        if edge_index.numel() == 0:
            # An unreachable node type can still appear as an empty PPR edge type.
            continue
        weights = datum[edge_type].edge_attr[:, 0]
        global_ids = datum[node_type].node
        type_scores: dict[int, float] = {}
        for edge_position in range(edge_index.size(1)):
            if int(edge_index[0, edge_position].item()) != 0:
                continue
            global_id = int(global_ids[edge_index[1, edge_position]].item())
            type_scores[global_id] = float(weights[edge_position].item())
        if type_scores:
            result[str(node_type)] = type_scores
    return result


def _assert_scores_match(
    actual: ScoresByNodeType, expected: ScoresByNodeType, tag: str
) -> None:
    assert set(actual) == set(expected), (
        f"{tag}: node types {sorted(actual)} != {sorted(expected)}"
    )
    for node_type, expected_scores in expected.items():
        assert set(actual[node_type]) == set(expected_scores), (
            f"{tag}: {node_type} ids {sorted(actual[node_type])} != "
            f"{sorted(expected_scores)}"
        )
        for node_id, expected_score in expected_scores.items():
            actual_score = actual[node_type][node_id]
            assert abs(actual_score - expected_score) < _ATOL, (
                f"{tag}: {node_type}[{node_id}] {actual_score} != {expected_score}"
            )


def _assert_no_edges_of(
    datum: HeteroData, output_edge_types: list[EdgeType], tag: str
) -> None:
    for edge_type in output_edge_types:
        assert (
            edge_type not in datum.edge_types
            or datum[edge_type].edge_index.numel() == 0
        ), f"{tag}: unexpected edges of {edge_type}"


def _assert_has_edges_of(
    datum: HeteroData, output_edge_type: EdgeType, tag: str
) -> None:
    assert output_edge_type in datum.edge_types, f"{tag}: missing {output_edge_type}"
    assert datum[output_edge_type].edge_index.size(1) > 0, (
        f"{tag}: no edges of {output_edge_type}"
    )


def _neighbor_batch(
    dataset: DistDataset, seed: int, options: PPRSamplerOptions
) -> HeteroData:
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


def _flatten(datum: HeteroData) -> dict[tuple[str, ...], torch.Tensor]:
    flattened: dict[tuple[str, ...], torch.Tensor] = {}
    for edge_type in datum.edge_types:
        flattened[("edge_index",) + tuple(edge_type)] = datum[edge_type].edge_index
        if "edge_attr" in datum[edge_type]:
            flattened[("edge_attr",) + tuple(edge_type)] = datum[edge_type].edge_attr
    for node_type in datum.node_types:
        flattened[("node", node_type)] = datum[node_type].node
    return flattened


def _run_terminal_hub(_: int, edge_dir: EdgeDirection) -> None:
    create_test_process_group()
    dataset = create_heterogeneous_dataset(
        edge_indices=_EDGE_INDICES, edge_dir=edge_dir
    )
    hub_owned_output_edge_types: list[EdgeType] = []
    for edge_type in _EDGE_INDICES:
        if _anchor_node_type(edge_type, edge_dir) == HUB:
            hub_owned_output_edge_types.append(_output_edge_type(edge_type, edge_dir))
    user_row_into_hub = _output_edge_type(
        USER_TO_HUB if edge_dir == "out" else HUB_TO_USER, edge_dir
    )
    for include_sampled_edges in (False, True):
        options = PPRSamplerOptions(
            alpha=_ALPHA,
            eps=_EPS,
            max_ppr_nodes=_MAX_PPR_NODES,
            include_sampled_edges=include_sampled_edges,
            terminal_node_types=(HUB,),
        )
        for seed in (0, 1, 2):
            tag = (
                f"edge_dir={edge_dir} sampled_edges={include_sampled_edges} seed={seed}"
            )
            datum = _neighbor_batch(dataset, seed, options)
            actual = _sampler_scores(datum, str(USER))
            expected = _reference_scores(
                (str(USER), seed), edge_dir, terminal_node_types=(HUB,)
            )
            _assert_scores_match(actual, expected, tag)
            if seed == 0:
                assert 2 not in actual.get(str(USER), {}), (tag, actual)
                assert 2 not in actual.get(str(STORY), {}), (tag, actual)
                # hub0 still receives mass: from user0 and from story1.
                assert 0 in actual[str(HUB)], (tag, actual)
                assert 2 not in datum[USER].node.tolist(), tag
                assert 2 not in datum[STORY].node.tolist(), tag
                assert 0 in datum[HUB].node.tolist(), tag
            if include_sampled_edges:
                # A hub row is never fetched, so it yields no original edges...
                _assert_no_edges_of(datum, hub_owned_output_edge_types, tag)
                # ...but the edge into the hub token, fetched from the user's row, is kept.
                if seed in (0, 2):
                    _assert_has_edges_of(datum, user_row_into_hub, tag)

    if edge_dir == "out":
        # Terminal nodes compete for max_ppr_nodes, which caps each node type's tokens per
        # seed. From user0 one slot per type keeps hub0, user0 and story0 (story0 outscores
        # story1).
        expected = _reference_scores(
            (str(USER), 0), edge_dir, terminal_node_types=(HUB,)
        )
        assert expected[str(STORY)][1] < expected[str(STORY)][0], expected
        datum = _neighbor_batch(
            dataset,
            0,
            PPRSamplerOptions(
                alpha=_ALPHA,
                eps=_EPS,
                max_ppr_nodes=1,
                terminal_node_types=(HUB,),
            ),
        )
        actual = _sampler_scores(datum, str(USER))
        assert set(actual[str(HUB)]) == {0}, actual
        assert set(actual[str(USER)]) == {0}, actual
        assert set(actual[str(STORY)]) == {0}, actual

        # Typed channels: the hub channel reaches hub0, and no channel walks out of it.
        datum = _neighbor_batch(
            dataset,
            0,
            PPRSamplerOptions(
                alpha=_ALPHA,
                eps=_EPS,
                max_ppr_nodes=_MAX_PPR_NODES,
                terminal_node_types=(HUB,),
                typed_channel_ratios={
                    (USER_TO_USER, USER_TO_STORY, STORY_TO_USER): 0.5,
                    (USER_TO_HUB, STORY_TO_HUB): 0.5,
                },
            ),
        )
        assert 0 in datum[HUB].node.tolist(), datum
        assert 2 not in datum[USER].node.tolist(), datum
        assert 2 not in datum[STORY].node.tolist(), datum
    shutdown_rpc()


def _run_excluded_into_hub(_: int, edge_dir: EdgeDirection) -> None:
    create_test_process_group()
    dataset = create_heterogeneous_dataset(
        edge_indices=_EDGE_INDICES, edge_dir=edge_dir
    )
    excluded = _edge_types_walked_into_hub(edge_dir)
    user_row_into_story = _output_edge_type(
        USER_TO_STORY if edge_dir == "out" else STORY_TO_USER, edge_dir
    )
    for include_sampled_edges, terminal in (
        (False, ()),
        (True, ()),
        (True, (STORY,)),
    ):
        options = PPRSamplerOptions(
            alpha=_ALPHA,
            eps=_EPS,
            max_ppr_nodes=_MAX_PPR_NODES,
            include_sampled_edges=include_sampled_edges,
            terminal_node_types=terminal,
            excluded_edge_types=excluded,
        )
        for seed in (0, 1, 2):
            tag = (
                f"edge_dir={edge_dir} sampled_edges={include_sampled_edges} "
                f"terminal={terminal} seed={seed}"
            )
            datum = _neighbor_batch(dataset, seed, options)
            actual = _sampler_scores(datum, str(USER))
            expected = _reference_scores(
                (str(USER), seed),
                edge_dir,
                excluded_edge_types=excluded,
                terminal_node_types=terminal,
            )
            _assert_scores_match(actual, expected, tag)
            assert str(HUB) not in actual, (tag, actual)
            if HUB in datum.node_types and "node" in datum[HUB]:
                assert datum[HUB].node.numel() == 0, tag
            if seed == 0 and not terminal:
                # user2 and story2 are reachable from user0 only through hub0.
                assert set(actual[str(USER)]) == {0, 1}, (tag, actual)
                assert set(actual[str(STORY)]) == {0, 1}, (tag, actual)
            if include_sampled_edges:
                excluded_output_edge_types: list[EdgeType] = []
                for edge_type in excluded:
                    excluded_output_edge_types.append(
                        _output_edge_type(edge_type, edge_dir)
                    )
                _assert_no_edges_of(datum, excluded_output_edge_types, tag)
                _assert_has_edges_of(datum, user_row_into_story, tag)
    shutdown_rpc()


def _run_ablp_loader(_: int) -> None:
    create_test_process_group()
    dataset = create_heterogeneous_dataset_for_ablp(
        positive_labels={0: [0], 1: [1], 2: [2]},
        train_node_ids=[0, 1],
        val_node_ids=[2],
        test_node_ids=[],
        edge_indices=_EDGE_INDICES,
        edge_dir="out",
    )
    train_node_ids = dataset.train_node_ids
    assert isinstance(train_node_ids, dict)
    excluded = _edge_types_walked_into_hub("out")
    for terminal, excluded_edge_types in (((HUB,), ()), ((), excluded)):
        loader = DistABLPLoader(
            dataset=dataset,
            num_neighbors=[],
            input_nodes=(USER, train_node_ids[USER]),  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
            supervision_edge_type=USER_TO_STORY,
            sampler_options=PPRSamplerOptions(
                alpha=_ALPHA,
                eps=_EPS,
                max_ppr_nodes=_MAX_PPR_NODES,
                terminal_node_types=terminal,
                excluded_edge_types=excluded_edge_types,
            ),
            pin_memory_device=torch.device("cpu"),
            batch_size=1,
        )
        batches_checked = 0
        for datum in loader:
            assert isinstance(datum, HeteroData)
            seed = int(datum[USER].batch[0].item())
            tag = f"ablp terminal={terminal} excluded={excluded_edge_types} seed={seed}"
            actual = _sampler_scores(datum, str(USER))
            # Label edges are never walked, so the anchor's walk sees the graph above.
            expected = _reference_scores(
                (str(USER), seed),
                "out",
                excluded_edge_types=excluded_edge_types,
                terminal_node_types=terminal,
            )
            _assert_scores_match(actual, expected, tag)
            if seed == 0:
                assert 2 not in actual.get(str(USER), {}), (tag, actual)
                assert 2 not in actual.get(str(STORY), {}), (tag, actual)
            batches_checked += 1
        assert batches_checked == 2, batches_checked
    shutdown_rpc()


def _run_empty_options_equal_default(_: int) -> None:
    create_test_process_group()
    dataset = create_heterogeneous_dataset(edge_indices=_EDGE_INDICES, edge_dir="out")
    for include_sampled_edges in (False, True):
        default_options = PPRSamplerOptions(
            alpha=_ALPHA,
            eps=_EPS,
            max_ppr_nodes=_MAX_PPR_NODES,
            include_sampled_edges=include_sampled_edges,
        )
        empty_options = PPRSamplerOptions(
            alpha=_ALPHA,
            eps=_EPS,
            max_ppr_nodes=_MAX_PPR_NODES,
            include_sampled_edges=include_sampled_edges,
            terminal_node_types=(),
            excluded_edge_types=(),
        )
        for seed in (0, 1, 2):
            default_batch = _flatten(_neighbor_batch(dataset, seed, default_options))
            empty_batch = _flatten(_neighbor_batch(dataset, seed, empty_options))
            assert set(default_batch) == set(empty_batch), (
                sorted(default_batch),
                sorted(empty_batch),
            )
            for key, tensor in default_batch.items():
                assert torch.equal(tensor, empty_batch[key]), (seed, key)
    # Sanity: without the options the walk does cross the hub.
    actual = _sampler_scores(
        _neighbor_batch(
            dataset,
            0,
            PPRSamplerOptions(alpha=_ALPHA, eps=_EPS, max_ppr_nodes=_MAX_PPR_NODES),
        ),
        str(USER),
    )
    _assert_scores_match(actual, _reference_scores((str(USER), 0), "out"), "no filters")
    assert 2 in actual[str(USER)], actual
    shutdown_rpc()


def _run_excluded_edges_still_count_toward_the_requeue_threshold(_: int) -> None:
    """Pins down that excluded edges still raise the requeue threshold.

    user0 -- user1 -- story0, and user1 has ten (excluded) group edges. From user0, user1
    receives residual 0.25. Its requeue threshold is ``alpha * eps * degree``: with eps=0.1
    that is 0.6 with the stored degree of 12, but 0.1 with the traversable degree of 2. So
    with the group edges excluded user1 is never expanded and story0 is never found, while
    on the graph with the group edges deleted story0 is found.
    """
    create_test_process_group()
    eps = 0.1
    user_to_user_edges = torch.tensor([[0, 1], [1, 0]])
    user_to_story_edges, story_to_user_edges = _edges_both_directions([(1, 0)])
    user_to_group_edges, group_to_user_edges = _edges_both_directions(
        [(1, group_id) for group_id in range(10)]
    )
    edges_without_groups: dict[EdgeType, torch.Tensor] = {
        USER_TO_USER: user_to_user_edges,
        USER_TO_STORY: user_to_story_edges,
        STORY_TO_USER: story_to_user_edges,
    }
    edges_with_groups = dict(edges_without_groups)
    edges_with_groups[USER_TO_GROUP] = user_to_group_edges
    edges_with_groups[GROUP_TO_USER] = group_to_user_edges

    excluded_datum = _neighbor_batch(
        create_heterogeneous_dataset(edge_indices=edges_with_groups, edge_dir="out"),
        0,
        PPRSamplerOptions(
            alpha=_ALPHA,
            eps=eps,
            max_ppr_nodes=_MAX_PPR_NODES,
            excluded_edge_types=(USER_TO_GROUP,),
        ),
    )
    excluded_scores = _sampler_scores(excluded_datum, str(USER))
    assert str(STORY) not in excluded_scores, excluded_scores
    assert 1 in excluded_scores[str(USER)], excluded_scores

    deleted_datum = _neighbor_batch(
        create_heterogeneous_dataset(edge_indices=edges_without_groups, edge_dir="out"),
        0,
        PPRSamplerOptions(alpha=_ALPHA, eps=eps, max_ppr_nodes=_MAX_PPR_NODES),
    )
    deleted_scores = _sampler_scores(deleted_datum, str(USER))
    assert 0 in deleted_scores[str(STORY)], deleted_scores
    shutdown_rpc()


def _run_loaders_reject_invalid_filters(_: int) -> None:
    create_test_process_group()
    hetero_dataset = create_heterogeneous_dataset(
        edge_indices=_EDGE_INDICES, edge_dir="out"
    )
    invalid_options: list[tuple[PPRSamplerOptions, str]] = [
        (
            PPRSamplerOptions(terminal_node_types=(NodeType("unknown"),)),
            "Unknown PPR terminal_node_types",
        ),
        (
            PPRSamplerOptions(
                excluded_edge_types=(EdgeType(USER, Relation("unknown"), STORY),)
            ),
            "Unknown PPR excluded_edge_types",
        ),
        (PPRSamplerOptions(terminal_node_types=(USER,)), "seed node types"),
    ]
    for options, message in invalid_options:
        try:
            _neighbor_batch(hetero_dataset, 0, options)
        except ValueError as error:
            assert message in str(error), (message, error)
        else:
            raise AssertionError(f"Expected ValueError containing {message!r}")

    homogeneous_dataset = create_homogeneous_dataset(
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    )
    for options in (
        PPRSamplerOptions(terminal_node_types=(DEFAULT_HOMOGENEOUS_NODE_TYPE,)),
        PPRSamplerOptions(excluded_edge_types=(DEFAULT_HOMOGENEOUS_EDGE_TYPE,)),
    ):
        try:
            DistNeighborLoader(
                dataset=homogeneous_dataset,
                input_nodes=torch.tensor([0]),
                num_neighbors=[],
                sampler_options=options,
                pin_memory_device=torch.device("cpu"),
                batch_size=1,
            )
        except ValueError as error:
            assert "heterogeneous" in str(error), error
        else:
            raise AssertionError("Expected homogeneous graphs to be rejected")

    labeled_homogeneous_dataset = create_heterogeneous_dataset_for_ablp(
        positive_labels={0: [1], 1: [2], 2: [0]},
        train_node_ids=[0, 1],
        val_node_ids=[2],
        test_node_ids=[],
        edge_indices={
            DEFAULT_HOMOGENEOUS_EDGE_TYPE: torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
        },
        src_node_type=DEFAULT_HOMOGENEOUS_NODE_TYPE,
        dst_node_type=DEFAULT_HOMOGENEOUS_NODE_TYPE,
        supervision_edge_type=DEFAULT_HOMOGENEOUS_EDGE_TYPE,
        edge_dir="out",
    )
    labeled_train_node_ids = labeled_homogeneous_dataset.train_node_ids
    assert isinstance(labeled_train_node_ids, dict)
    try:
        DistABLPLoader(
            dataset=labeled_homogeneous_dataset,
            num_neighbors=[],
            input_nodes=labeled_train_node_ids[DEFAULT_HOMOGENEOUS_NODE_TYPE],  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
            sampler_options=PPRSamplerOptions(
                excluded_edge_types=(DEFAULT_HOMOGENEOUS_EDGE_TYPE,)
            ),
            pin_memory_device=torch.device("cpu"),
            batch_size=1,
        )
    except ValueError as error:
        assert "heterogeneous" in str(error), error
    else:
        raise AssertionError("Expected labeled-homogeneous graphs to be rejected")

    # Under ABLP the supervision node type is a seed, so it cannot be terminal.
    ablp_dataset = create_heterogeneous_dataset_for_ablp(
        positive_labels={0: [0], 1: [1], 2: [2]},
        train_node_ids=[0, 1],
        val_node_ids=[2],
        test_node_ids=[],
        edge_indices=_EDGE_INDICES,
        edge_dir="out",
    )
    ablp_train_node_ids = ablp_dataset.train_node_ids
    assert isinstance(ablp_train_node_ids, dict)
    try:
        DistABLPLoader(
            dataset=ablp_dataset,
            num_neighbors=[],
            input_nodes=(USER, ablp_train_node_ids[USER]),  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
            supervision_edge_type=USER_TO_STORY,
            sampler_options=PPRSamplerOptions(terminal_node_types=(STORY,)),
            pin_memory_device=torch.device("cpu"),
            batch_size=1,
        )
    except ValueError as error:
        assert "seed node types" in str(error), error
    else:
        raise AssertionError("Expected a terminal supervision node type to be rejected")
    shutdown_rpc()


class DistPPRTraversalFiltersTest(TestCase):
    def tearDown(self) -> None:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        super().tearDown()

    @parameterized.expand([param("edge_dir_out", "out"), param("edge_dir_in", "in")])
    def test_terminal_hub_neighbor_loader(
        self, _: str, edge_dir: EdgeDirection
    ) -> None:
        mp.spawn(fn=_run_terminal_hub, args=(edge_dir,))

    @parameterized.expand([param("edge_dir_out", "out"), param("edge_dir_in", "in")])
    def test_excluded_edge_types_neighbor_loader(
        self, _: str, edge_dir: EdgeDirection
    ) -> None:
        mp.spawn(fn=_run_excluded_into_hub, args=(edge_dir,))

    def test_ablp_loader(self) -> None:
        mp.spawn(fn=_run_ablp_loader)

    def test_empty_options_equal_default(self) -> None:
        mp.spawn(fn=_run_empty_options_equal_default)

    def test_excluded_edges_still_count_toward_the_requeue_threshold(self) -> None:
        mp.spawn(fn=_run_excluded_edges_still_count_toward_the_requeue_threshold)

    def test_loaders_reject_invalid_filters(self) -> None:
        mp.spawn(fn=_run_loaders_reject_invalid_filters)

    def test_validate_traversal_filters(self) -> None:
        graph_edge_types = list(_EDGE_INDICES.keys())
        validate_ppr_traversal_filters(
            terminal_node_types=(HUB,),
            excluded_edge_types=(USER_TO_HUB, ("story", "to", "hub")),
            graph_edge_types=graph_edge_types,
        )
        validate_ppr_traversal_filters(
            terminal_node_types=(), excluded_edge_types=(), graph_edge_types=None
        )
        with self.assertRaisesRegex(ValueError, "Unknown PPR terminal_node_types"):
            validate_ppr_traversal_filters(
                terminal_node_types=(NodeType("unknown"),),
                excluded_edge_types=(),
                graph_edge_types=graph_edge_types,
            )
        with self.assertRaisesRegex(ValueError, "Unknown PPR excluded_edge_types"):
            validate_ppr_traversal_filters(
                terminal_node_types=(),
                excluded_edge_types=(EdgeType(USER, Relation("unknown"), HUB),),
                graph_edge_types=graph_edge_types,
            )
        with self.assertRaisesRegex(ValueError, "heterogeneous"):
            validate_ppr_traversal_filters(
                terminal_node_types=(HUB,),
                excluded_edge_types=(),
                graph_edge_types=None,
            )
        with self.assertRaisesRegex(ValueError, "heterogeneous"):
            validate_ppr_traversal_filters(
                terminal_node_types=(),
                excluded_edge_types=(USER_TO_HUB,),
                graph_edge_types=None,
            )

    def test_validate_seed_types_are_not_terminal(self) -> None:
        validate_ppr_seed_types_are_not_terminal((USER, STORY), (HUB,))
        with self.assertRaisesRegex(ValueError, "seed node types"):
            validate_ppr_seed_types_are_not_terminal((USER, STORY), (STORY,))

    def test_options_reject_a_bare_string_or_edge_type(self) -> None:
        with self.assertRaises(ValueError):
            PPRSamplerOptions(terminal_node_types="hub")  # ty: ignore[invalid-argument-type] Intentionally wrong type.
        with self.assertRaises(ValueError):
            PPRSamplerOptions(excluded_edge_types=USER_TO_HUB)


if __name__ == "__main__":
    absltest.main()
