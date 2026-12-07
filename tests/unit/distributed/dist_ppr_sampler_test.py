"""Unit tests for DistPPRNeighborSampler correctness via DistNeighborLoader and DistABLPLoader.

Verifies that the PPR scores produced by the distributed sampler match
NetworkX's ``pagerank`` with personalization — a well-tested, independent
PPR implementation.

Note on compatability with NetworkX:

Both our forward push algorithm (Andersen et al., 2006) and NetworkX's
``pagerank`` (power iteration) compute Personalized PageRank — they are
different solvers for the same quantity.  With a small residual tolerance
(eps=1e-6), forward push converges close enough that per-node scores match
NetworkX within atol=1e-6 (observed deltas are ~1e-7).

Another note is that our ``alpha`` is the *restart* (teleport) probability — the probability of
jumping back to the seed at each step.  NetworkX's ``alpha`` is the *damping
factor* — the probability of following an edge.  These are complements::

    nx_alpha = 1 - our_alpha

Finally, with ``edge_dir="in"``, the PPR walk from node v follows *incoming* edges —
it moves to nodes u where edge (u, v) exists in the graph.  NetworkX's
``pagerank`` follows *outgoing* edges.  To make NetworkX traverse the same
neighbors as the sampler, we reverse the edges when building the reference
graph (add dst→src instead of src→dst).  When ``edge_dir="out"``, no
reversal is needed since both follow the original edge direction.
"""

import heapq
from collections import defaultdict
from typing import Literal, Optional

import networkx as nx
import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import shutdown_rpc
from graphlearn_torch.typing import reverse_edge_type
from parameterized import param, parameterized
from torch_geometric.data import Data, HeteroData

from gigl.distributed.dist_ablp_neighborloader import DistABLPLoader
from gigl.distributed.distributed_neighborloader import DistNeighborLoader
from gigl.distributed.sampler_options import PPRSamplerOptions
from gigl.distributed.utils.dist_typed_sampler import TypedPPRChannelKey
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

# ---------------------------------------------------------------------------
# Homogeneous test graph (5 nodes, undirected edges stored as bidirectional)
#
#     0 --- 1 --- 3
#     |     |
#     2 --- +
#     |
#     4
#
# Undirected edges: {0-1, 0-2, 1-2, 1-3, 2-4}
# ---------------------------------------------------------------------------
_TEST_EDGE_INDEX = torch.tensor(
    [
        [0, 1, 0, 2, 1, 2, 1, 3, 2, 4],
        [1, 0, 2, 0, 2, 1, 3, 1, 4, 2],
    ]
)
_NUM_TEST_NODES = 5

# ---------------------------------------------------------------------------
# Heterogeneous bipartite test graph (3 users, 3 stories)
#   USER_TO_STORY: user 0 -> {story 0, story 1}
#                  user 1 -> {story 1, story 2}
#                  user 2 -> {story 0, story 2}
#   STORY_TO_USER: reverse of USER_TO_STORY
# ---------------------------------------------------------------------------
_TEST_HETERO_EDGE_INDICES = {
    USER_TO_STORY: torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 0, 2]]),
    STORY_TO_USER: torch.tensor([[0, 0, 1, 1, 2, 2], [0, 2, 0, 1, 1, 2]]),
}
_NUM_TEST_USERS = 3
_NUM_TEST_STORIES = 3

_TEST_ALPHA = 0.5
_TEST_EPS = 1e-6
_TEST_MAX_PPR_NODES = 5


# ---------------------------------------------------------------------------
# Reference PPR implementations (NetworkX-based)
# ---------------------------------------------------------------------------
def _build_reference_graph(edge_dir: Literal["in", "out"] = "in") -> nx.DiGraph:
    """Build a NetworkX DiGraph matching the homogeneous test edge_index.

    With ``edge_dir="in"``, edges are reversed (dst→src) so that NetworkX's
    outgoing-edge traversal matches GLT's incoming-edge PPR walk.  With
    ``edge_dir="out"``, edges keep their original direction (src→dst).

    See the module docstring for a full explanation of why reversal is needed.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(range(_NUM_TEST_NODES))
    src = _TEST_EDGE_INDEX[0].tolist()
    dst = _TEST_EDGE_INDEX[1].tolist()
    if edge_dir == "in":
        graph.add_edges_from(zip(dst, src))
    else:
        graph.add_edges_from(zip(src, dst))
    return graph


def _reference_ppr(
    graph: nx.DiGraph,
    seed: int,
    alpha: float,
    max_ppr_nodes: int,
) -> dict[int, float]:
    """Compute reference PPR scores for a homogeneous graph using NetworkX.

    See the module docstring for the alpha mapping rationale.

    Args:
        graph: NetworkX DiGraph with edges oriented for the sampling direction.
        seed: Seed node ID.
        alpha: Restart probability (our convention).
        max_ppr_nodes: Maximum number of top-scoring nodes to return.

    Returns:
        Dict mapping node_id -> PPR score for the top-k nodes.
    """
    personalization = {n: 0.0 for n in graph.nodes()}
    personalization[seed] = 1.0

    scores = nx.pagerank(
        graph, alpha=1 - alpha, personalization=personalization, tol=1e-12
    )
    top_k = heapq.nlargest(max_ppr_nodes, scores.items(), key=lambda x: x[1])
    return dict(top_k)


def _build_hetero_reference_graph(edge_dir: Literal["in", "out"] = "in") -> nx.DiGraph:
    """Build a NetworkX DiGraph for the heterogeneous test graph.

    Nodes are ``(type_str, id)`` tuples.  Edge direction is handled the same
    way as :func:`_build_reference_graph` — see the module docstring for the
    full explanation of why reversal is needed for ``edge_dir="in"``.
    """
    graph = nx.DiGraph()
    for i in range(_NUM_TEST_USERS):
        graph.add_node((str(USER), i))
    for i in range(_NUM_TEST_STORIES):
        graph.add_node((str(STORY), i))

    for edge_type, edge_index in _TEST_HETERO_EDGE_INDICES.items():
        src_type, _, dst_type = edge_type
        src = edge_index[0].tolist()
        dst = edge_index[1].tolist()
        if edge_dir == "in":
            for s, d in zip(src, dst):
                graph.add_edge((str(dst_type), d), (str(src_type), s))
        else:
            for s, d in zip(src, dst):
                graph.add_edge((str(src_type), s), (str(dst_type), d))

    return graph


def _reference_ppr_hetero(
    graph: nx.DiGraph,
    seed: int,
    seed_type: str,
    alpha: float,
    max_ppr_nodes: int,
) -> dict[str, dict[int, float]]:
    """Compute reference PPR scores for a heterogeneous graph using NetworkX.

    See the module docstring for the alpha mapping rationale.

    Args:
        graph: NetworkX DiGraph with ``(type_str, id)`` tuple nodes.
        seed: Seed node ID.
        seed_type: Node type string of the seed.
        alpha: Restart probability (our convention).
        max_ppr_nodes: Maximum top-scoring nodes to return per node type.

    Returns:
        Dict mapping node_type_str -> {node_id: PPR score} for top-k per type.
    """
    personalization = {n: 0.0 for n in graph.nodes()}
    personalization[(seed_type, seed)] = 1.0

    scores = nx.pagerank(
        graph, alpha=1 - alpha, personalization=personalization, tol=1e-12
    )

    type_to_scores: dict[str, dict[int, float]] = defaultdict(dict)
    for (ntype, nid), score in scores.items():
        type_to_scores[ntype][nid] = score

    result: dict[str, dict[int, float]] = {}
    for ntype, type_scores in type_to_scores.items():
        top_k = heapq.nlargest(max_ppr_nodes, type_scores.items(), key=lambda x: x[1])
        result[ntype] = dict(top_k)

    return result


# ---------------------------------------------------------------------------
# Shared verification helpers
# ---------------------------------------------------------------------------
def _extract_hetero_ppr_scores(
    datum: HeteroData,
    seed_type: str,
    node_types: list[str],
) -> dict[str, dict[int, float]]:
    """Extract and validate PPR metadata from a HeteroData batch.

    Verifies tensor shapes and invariants (positive weights, valid indices),
    maps local indices to global IDs, and returns scores grouped by node type.

    Args:
        datum: A single HeteroData batch (batch_size=1).
        seed_type: The seed node type used to key PPR metadata attributes.
        node_types: Node types to extract PPR scores for.

    Returns:
        Dict mapping node_type_str -> {global_node_id: ppr_score}.
    """
    ntype_to_sampler_ppr: dict[str, dict[int, float]] = {}
    for ntype in node_types:
        ppr_edge_type = (seed_type, "ppr", ntype)
        assert ppr_edge_type in datum.edge_types, (
            f"Missing PPR edge type {ppr_edge_type} on HeteroData"
        )

        ppr_edge_index = datum[ppr_edge_type].edge_index
        ppr_edge_attr = datum[ppr_edge_type].edge_attr

        assert ppr_edge_index.dim() == 2 and ppr_edge_index.size(0) == 2, (
            f"Expected [2, X] edge_index, got shape {list(ppr_edge_index.shape)}"
        )
        assert ppr_edge_attr.dim() == 2
        assert ppr_edge_attr.size(1) == 2
        assert ppr_edge_index.size(1) == ppr_edge_attr.size(0)
        ppr_weights = ppr_edge_attr[:, 0]
        ppr_hop_proximities = ppr_edge_attr[:, 1]
        assert (ppr_weights > 0).all(), f"PPR weights for {ntype} must be positive"
        _assert_valid_hop_proximities(ppr_hop_proximities)
        assert (ppr_edge_index[0] == 0).all(), (
            "All src indices must be 0 for batch_size=1"
        )

        global_node_ids = datum[ntype].node
        type_ppr: dict[int, float] = {}
        for j in range(ppr_edge_index.size(1)):
            local_dst = ppr_edge_index[1, j].item()
            global_dst = global_node_ids[local_dst].item()
            type_ppr[global_dst] = ppr_weights[j].item()
        ntype_to_sampler_ppr[str(ntype)] = type_ppr

    return ntype_to_sampler_ppr


def _assert_valid_hop_proximities(hop_proximities: torch.Tensor) -> None:
    """Assert PPR hop proximity is bounded and invertible for emitted rows."""
    assert (hop_proximities > 0).all()
    assert (hop_proximities <= 1).all()
    recovered_hops = (1 - hop_proximities) / hop_proximities
    assert torch.allclose(recovered_hops, recovered_hops.round())


def _assert_typed_channel_hop_proximities(
    channel_hop_proximities: torch.Tensor,
    channel_presence: torch.Tensor,
) -> None:
    """Assert typed-channel hop proximity is bounded and zero when missing."""
    assert (channel_hop_proximities >= 0).all()
    assert (channel_hop_proximities <= 1).all()
    present_channel_mask = channel_presence == 1
    assert present_channel_mask.any(dim=1).all()
    assert (channel_hop_proximities[present_channel_mask] > 0).all()
    recovered_present_hops = (
        1 - channel_hop_proximities[present_channel_mask]
    ) / channel_hop_proximities[present_channel_mask]
    assert torch.allclose(recovered_present_hops, recovered_present_hops.round())
    assert (channel_hop_proximities[~present_channel_mask] == 0).all()


def _assert_ppr_scores_match_reference(
    ntype_to_sampler_ppr: dict[str, dict[int, float]],
    reference_ppr: dict[str, dict[int, float]],
    seed_id: int,
) -> None:
    """Assert sampler PPR scores match reference scores per node type.

    Checks that top-k node sets are identical and that per-node scores
    are within atol=2e-6.  The forward push error per node is bounded by
    the per-node requeue threshold alpha * eps * degree; for max degree 3,
    alpha=0.5, eps=1e-6 the per-node threshold is ~1.5e-6.  Tolerance is
    set to 2e-6 to provide a small margin above this bound.

    Args:
        ntype_to_sampler_ppr: Sampler output from :func:`_extract_hetero_ppr_scores`.
        reference_ppr: Reference output from :func:`_reference_ppr_hetero`.
        seed_id: Global seed node ID (for error messages).
    """
    for ntype_str in reference_ppr:
        assert set(ntype_to_sampler_ppr[ntype_str].keys()) == set(
            reference_ppr[ntype_str].keys()
        ), (
            f"{seed_id}, type {ntype_str}: top-k node sets differ.\n"
            f"  Sampler:   {sorted(ntype_to_sampler_ppr[ntype_str].keys())}\n"
            f"  Reference: {sorted(reference_ppr[ntype_str].keys())}"
        )

        for node_id in reference_ppr[ntype_str]:
            ref_score = reference_ppr[ntype_str][node_id]
            sam_score = ntype_to_sampler_ppr[ntype_str][node_id]
            assert abs(sam_score - ref_score) < 2e-6, (
                f"{seed_id}, type {ntype_str}, node {node_id}: "
                f"sampler={sam_score:.8f} vs reference={ref_score:.8f}"
            )


def _assert_typed_ppr_edge_attrs(
    datum: HeteroData,
    seed_type: str,
    node_types: list[str],
    num_channels: int,
) -> None:
    """Assert typed PPR edge attributes have the expected channel layout."""
    expected_width = 2 + (3 * num_channels)
    for node_type in node_types:
        ppr_edge_type = (seed_type, "ppr", node_type)
        assert ppr_edge_type in datum.edge_types, (
            f"Missing PPR edge type {ppr_edge_type} on HeteroData"
        )
        ppr_edge_index = datum[ppr_edge_type].edge_index
        ppr_edge_attr = datum[ppr_edge_type].edge_attr

        assert ppr_edge_index.dim() == 2 and ppr_edge_index.size(0) == 2, (
            f"Expected [2, X] edge_index, got shape {list(ppr_edge_index.shape)}"
        )
        assert ppr_edge_attr.dim() == 2, (
            f"Expected 2D typed PPR edge_attr, got {ppr_edge_attr.dim()}D"
        )
        assert ppr_edge_attr.size(0) == ppr_edge_index.size(1)
        assert ppr_edge_attr.size(1) == expected_width, (
            f"Expected typed PPR edge_attr width {expected_width}, "
            f"got {ppr_edge_attr.size(1)}"
        )

        if ppr_edge_attr.size(0) == 0:
            continue

        best_scores = ppr_edge_attr[:, 0]
        hop_proximities = ppr_edge_attr[:, 1]
        channel_features = ppr_edge_attr[:, 2:].reshape(
            ppr_edge_attr.size(0), num_channels, 3
        )
        channel_scores = channel_features[:, :, 0]
        channel_hop_proximities = channel_features[:, :, 1]
        channel_presence = channel_features[:, :, 2]
        assert (best_scores >= 0).all()
        assert (best_scores <= 1).all()
        _assert_valid_hop_proximities(hop_proximities)
        assert (channel_scores >= 0).all()
        assert (channel_scores <= 1).all()
        _assert_typed_channel_hop_proximities(channel_hop_proximities, channel_presence)
        if best_scores.size(0) > 1:
            assert (best_scores[:-1] >= best_scores[1:]).all()

        assert ((channel_presence == 0) | (channel_presence == 1)).all()


# ---------------------------------------------------------------------------
# Spawned process functions
# ---------------------------------------------------------------------------
def _run_ppr_loader_correctness_check(
    _: int,
    alpha: float,
    max_ppr_nodes: int,
    edge_dir: Literal["in", "out"],
) -> None:
    """Iterate homogeneous PPR loader and verify each batch against NetworkX PPR."""
    create_test_process_group()

    dataset = create_homogeneous_dataset(edge_index=_TEST_EDGE_INDEX, edge_dir=edge_dir)

    # This dataset has no edge features, so with_edge is derived as False. PPR
    # outputs come from metadata (ppr_edge_index/ppr_edge_attr), not sampled edge
    # ids, so with_edge must not affect the PPR results verified below.
    assert dataset.edge_features is None, (
        "PPR fixture must be edge-feature-free so with_edge is False."
    )

    loader = DistNeighborLoader(
        dataset=dataset,
        num_neighbors=[],  # Unused by PPR sampler; required by interface
        sampler_options=PPRSamplerOptions(
            alpha=alpha,
            eps=_TEST_EPS,
            max_ppr_nodes=max_ppr_nodes,
        ),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )

    reference_graph = _build_reference_graph(edge_dir)

    batches_checked = 0
    for datum in loader:
        assert isinstance(datum, Data)

        # PPR sampling does not count per-hop neighbors, so num_sampled_edges
        # should be absent or empty on all PPR output batches.
        assert (
            not hasattr(datum, "num_sampled_edges") or len(datum.num_sampled_edges) == 0
        ), (
            f"Expected empty num_sampled_edges for PPR output, got {datum.num_sampled_edges}"
        )

        assert hasattr(datum, "edge_index"), "Missing edge_index on Data"
        assert hasattr(datum, "edge_attr"), "Missing edge_attr on Data"

        ppr_edge_index = datum.edge_index
        ppr_edge_attr = datum.edge_attr

        assert ppr_edge_index.dim() == 2 and ppr_edge_index.size(0) == 2, (
            f"Expected [2, X] edge_index, got shape {list(ppr_edge_index.shape)}"
        )
        assert ppr_edge_attr.dim() == 2, (
            f"Expected 2D PPR edge_attr, got {ppr_edge_attr.dim()}D"
        )
        assert ppr_edge_attr.size(1) == 2
        assert ppr_edge_index.size(1) == ppr_edge_attr.size(0), (
            f"Edge count mismatch: {ppr_edge_index.size(1)} vs {ppr_edge_attr.size(0)}"
        )
        ppr_weights = ppr_edge_attr[:, 0]
        ppr_hop_proximities = ppr_edge_attr[:, 1]
        assert (ppr_weights > 0).all(), "PPR weights must be positive"
        _assert_valid_hop_proximities(ppr_hop_proximities)
        assert (ppr_edge_index[0] == 0).all(), (
            "All src indices must be 0 for batch_size=1"
        )

        # Map local indices to global IDs
        global_node_ids = datum.node
        seed_global_id = datum.batch[0].item()

        sampler_ppr: dict[int, float] = {}
        for j in range(ppr_edge_index.size(1)):
            local_dst = ppr_edge_index[1, j].item()
            global_dst = global_node_ids[local_dst].item()
            sampler_ppr[global_dst] = ppr_weights[j].item()

        # Compute reference PPR
        reference_ppr = _reference_ppr(
            graph=reference_graph,
            seed=seed_global_id,
            alpha=alpha,
            max_ppr_nodes=max_ppr_nodes,
        )

        # Verify same top-k node set
        assert set(sampler_ppr.keys()) == set(reference_ppr.keys()), (
            f"Seed {seed_global_id}: top-k node sets differ.\n"
            f"  Sampler:   {sorted(sampler_ppr.keys())}\n"
            f"  Reference: {sorted(reference_ppr.keys())}"
        )

        # Forward push is an approximation; with eps=1e-6 the per-node
        # requeue threshold is alpha * eps * degree.  For this test graph
        # (max degree 3, alpha=0.5, eps=1e-6) the per-node threshold is
        # ~1.5e-6.  Tolerance is set to 2e-6 to provide a small margin
        # above this bound.
        for node_id in reference_ppr:
            ref_score = reference_ppr[node_id]
            sam_score = sampler_ppr[node_id]
            assert abs(sam_score - ref_score) < 2e-6, (
                f"Seed {seed_global_id}, node {node_id}: "
                f"sampler={sam_score:.8f} vs reference={ref_score:.8f}"
            )

        batches_checked += 1

    assert batches_checked == _NUM_TEST_NODES, (
        f"Expected {_NUM_TEST_NODES} batches, got {batches_checked}"
    )
    shutdown_rpc()


def _run_ppr_hetero_loader_correctness_check(
    _: int,
    alpha: float,
    max_ppr_nodes: int,
    edge_dir: Literal["in", "out"],
) -> None:
    """Iterate heterogeneous PPR loader and verify each batch against NetworkX PPR."""
    create_test_process_group()

    dataset = create_heterogeneous_dataset(
        edge_indices=_TEST_HETERO_EDGE_INDICES, edge_dir=edge_dir
    )

    node_ids = dataset.node_ids
    assert isinstance(node_ids, dict)

    loader = DistNeighborLoader(
        dataset=dataset,
        input_nodes=(USER, node_ids[USER]),  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
        num_neighbors=[],  # Unused by PPR sampler; required by interface
        sampler_options=PPRSamplerOptions(
            alpha=alpha,
            eps=_TEST_EPS,
            max_ppr_nodes=max_ppr_nodes,
        ),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )

    reference_graph = _build_hetero_reference_graph(edge_dir)

    batches_checked = 0
    for datum in loader:
        assert isinstance(datum, HeteroData)

        # PPR sampling does not count per-hop neighbors, so num_sampled_edges
        # should be absent or empty on all PPR output batches.
        assert (
            not hasattr(datum, "num_sampled_edges") or len(datum.num_sampled_edges) == 0
        ), (
            f"Expected empty num_sampled_edges for PPR output, got {datum.num_sampled_edges}"
        )

        seed_global_id = datum[USER].batch[0].item()

        ntype_to_sampler_ppr = _extract_hetero_ppr_scores(
            datum, str(USER), [USER, STORY]
        )

        reference_ppr = _reference_ppr_hetero(
            graph=reference_graph,
            seed=seed_global_id,
            seed_type=str(USER),
            alpha=alpha,
            max_ppr_nodes=max_ppr_nodes,
        )

        _assert_ppr_scores_match_reference(
            ntype_to_sampler_ppr, reference_ppr, seed_global_id
        )

        for edge_type in datum.edge_types:
            assert edge_type[1] == "ppr", (
                f"Non-PPR edge type {edge_type} found in PPR sampler output"
            )

        batches_checked += 1

    assert batches_checked == _NUM_TEST_USERS, (
        f"Expected {_NUM_TEST_USERS} batches, got {batches_checked}"
    )
    shutdown_rpc()


def _run_typed_ppr_loader_shape_check(_: int) -> None:
    """Verify typed PPR runs through DistNeighborLoader into HeteroData."""
    create_test_process_group()

    dataset = create_heterogeneous_dataset(
        edge_indices=_TEST_HETERO_EDGE_INDICES,
        edge_dir="out",
    )
    node_ids = dataset.node_ids
    assert isinstance(node_ids, dict)

    loader = DistNeighborLoader(
        dataset=dataset,
        input_nodes=(USER, node_ids[USER]),  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
        num_neighbors=[],
        sampler_options=PPRSamplerOptions(
            alpha=_TEST_ALPHA,
            eps=_TEST_EPS,
            max_ppr_nodes=_TEST_MAX_PPR_NODES,
            typed_channel_ratios={
                USER_TO_STORY: 0.5,
                STORY_TO_USER: 0.5,
            },
        ),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )

    batches_checked = 0
    for datum in loader:
        assert isinstance(datum, HeteroData)
        _assert_typed_ppr_edge_attrs(
            datum=datum,
            seed_type=str(USER),
            node_types=[USER, STORY],
            num_channels=2,
        )
        for edge_type in datum.edge_types:
            assert edge_type[1] == "ppr", (
                f"Non-PPR edge type {edge_type} found in PPR sampler output"
            )
        batches_checked += 1
    assert batches_checked == _NUM_TEST_USERS, (
        f"Expected {_NUM_TEST_USERS} batches, got {batches_checked}"
    )

    empty_story_loader = DistNeighborLoader(
        dataset=dataset,
        input_nodes=(USER, node_ids[USER][:1]),  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
        num_neighbors=[],
        sampler_options=PPRSamplerOptions(
            alpha=_TEST_ALPHA,
            eps=_TEST_EPS,
            max_ppr_nodes=_TEST_MAX_PPR_NODES,
            typed_channel_ratios={
                STORY_TO_USER: 0.5,
                (STORY_TO_USER,): 0.5,
            },
        ),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )
    empty_story_datum = next(iter(empty_story_loader))
    assert isinstance(empty_story_datum, HeteroData)
    _assert_typed_ppr_edge_attrs(
        datum=empty_story_datum,
        seed_type=str(USER),
        node_types=[USER, STORY],
        num_channels=2,
    )
    empty_story_edge_attr = empty_story_datum[(str(USER), "ppr", STORY)].edge_attr
    assert tuple(empty_story_edge_attr.shape) == (0, 8)

    shutdown_rpc()


def _run_ppr_ablp_loader_correctness_check(
    _: int,
    alpha: float,
    max_ppr_nodes: int,
    edge_dir: Literal["in", "out"],
) -> None:
    """Iterate ABLP PPR loader and verify anchor-seed PPR against NetworkX reference.

    Checks both anchor (USER) seed PPR scores for correctness against NetworkX,
    and verifies that supervision (STORY) seed PPR metadata is present with
    valid shapes.  Also confirms that ABLP-specific output (y_positive) is
    produced alongside PPR metadata.

    The ABLP dataset is created inside this spawned process because the
    splitter requires torch.distributed to be initialized.
    """
    create_test_process_group()

    dataset = create_heterogeneous_dataset_for_ablp(
        positive_labels={0: [0, 1], 1: [1, 2], 2: [0, 2]},
        train_node_ids=[0, 1],
        val_node_ids=[2],
        test_node_ids=[],
        edge_indices=_TEST_HETERO_EDGE_INDICES,
        edge_dir=edge_dir,
    )

    train_node_ids = dataset.train_node_ids
    if train_node_ids is None or isinstance(train_node_ids, torch.Tensor):
        raise TypeError(
            f"Expected train_node_ids to be a dictionary, got {type(train_node_ids)}"
        )

    loader = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[],  # Unused by PPR sampler; required by interface
        input_nodes=(USER, train_node_ids[USER]),
        supervision_edge_type=USER_TO_STORY,
        sampler_options=PPRSamplerOptions(
            alpha=alpha,
            eps=_TEST_EPS,
            max_ppr_nodes=max_ppr_nodes,
        ),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )

    reference_graph = _build_hetero_reference_graph(edge_dir=edge_dir)

    batches_checked = 0
    for datum in loader:
        assert isinstance(datum, HeteroData)

        # PPR sampling does not count per-hop neighbors, so num_sampled_edges
        # should be absent or empty on all PPR output batches.
        assert (
            not hasattr(datum, "num_sampled_edges") or len(datum.num_sampled_edges) == 0
        ), (
            f"Expected empty num_sampled_edges for PPR output, got {datum.num_sampled_edges}"
        )

        # ABLP should produce positive labels alongside PPR metadata
        assert hasattr(datum, "y_positive"), "Missing y_positive on HeteroData"

        seed_global_id = datum[USER].batch[0].item()

        # --- Verify anchor (USER) seed PPR correctness against NetworkX ---
        ntype_to_sampler_ppr = _extract_hetero_ppr_scores(
            datum, str(USER), [USER, STORY]
        )

        reference_ppr = _reference_ppr_hetero(
            graph=reference_graph,
            seed=seed_global_id,
            seed_type=str(USER),
            alpha=alpha,
            max_ppr_nodes=max_ppr_nodes,
        )

        _assert_ppr_scores_match_reference(
            ntype_to_sampler_ppr, reference_ppr, seed_global_id
        )

        # --- Verify supervision (STORY) seed PPR metadata ---
        # ABLP adds supervision nodes as additional seeds, producing PPR metadata
        # keyed by the STORY seed type.  We only check shapes here (not correctness
        # against NetworkX) because the supervision seeds vary per batch depending
        # on the label edges, making deterministic reference computation complex.
        for ntype in [USER, STORY]:
            ppr_edge_type = (STORY, "ppr", ntype)
            assert ppr_edge_type in datum.edge_types, (
                f"Missing PPR edge type {ppr_edge_type} on HeteroData"
            )

            ppr_edge_index = datum[ppr_edge_type].edge_index
            ppr_edge_attr = datum[ppr_edge_type].edge_attr

            assert ppr_edge_index.dim() == 2 and ppr_edge_index.size(0) == 2
            assert ppr_edge_attr.dim() == 2
            assert ppr_edge_attr.size(1) == 2
            assert ppr_edge_index.size(1) == ppr_edge_attr.size(0)
            if ppr_edge_attr.numel() > 0:
                ppr_weights = ppr_edge_attr[:, 0]
                ppr_hop_proximities = ppr_edge_attr[:, 1]
                assert (ppr_weights > 0).all()
                _assert_valid_hop_proximities(ppr_hop_proximities)
            assert (ppr_edge_index[1] >= 0).all()
            assert (ppr_edge_index[1] < datum[ntype].node.size(0)).all()

        for edge_type in datum.edge_types:
            assert edge_type[1] == "ppr", (
                f"Non-PPR edge type {edge_type} found in PPR sampler output"
            )

        batches_checked += 1

    assert batches_checked > 0, "Expected at least one ABLP batch"
    shutdown_rpc()


def _run_ppr_labeled_homogeneous_ablp_loader_check(_: int) -> None:
    """Verify PPR works for labeled homogeneous DistABLPLoader inputs."""
    create_test_process_group()

    dataset = create_heterogeneous_dataset_for_ablp(
        positive_labels={0: [1], 1: [2], 2: [0]},
        negative_labels={0: [2], 1: [0], 2: [1]},
        train_node_ids=[0, 1],
        val_node_ids=[2],
        test_node_ids=[],
        edge_indices={DEFAULT_HOMOGENEOUS_EDGE_TYPE: _TEST_EDGE_INDEX},
        src_node_type=DEFAULT_HOMOGENEOUS_NODE_TYPE,
        dst_node_type=DEFAULT_HOMOGENEOUS_NODE_TYPE,
        supervision_edge_type=DEFAULT_HOMOGENEOUS_EDGE_TYPE,
        edge_dir="out",
    )

    train_node_ids = dataset.train_node_ids
    assert isinstance(train_node_ids, dict)

    loader = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[],
        input_nodes=train_node_ids[DEFAULT_HOMOGENEOUS_NODE_TYPE],  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
        sampler_options=PPRSamplerOptions(
            alpha=_TEST_ALPHA,
            eps=_TEST_EPS,
            max_ppr_nodes=_TEST_MAX_PPR_NODES,
        ),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )

    datum = next(iter(loader))
    assert isinstance(datum, Data)
    assert hasattr(datum, "edge_index"), "Missing PPR edge_index on Data"
    assert hasattr(datum, "edge_attr"), "Missing PPR edge_attr on Data"
    assert hasattr(datum, "y_positive"), "Missing y_positive on Data"
    assert hasattr(datum, "y_negative"), "Missing y_negative on Data"
    assert datum.edge_index.dim() == 2
    assert datum.edge_index.size(0) == 2
    assert datum.edge_attr.dim() == 2
    assert datum.edge_attr.size(1) == 2
    assert datum.edge_index.size(1) == datum.edge_attr.size(0)

    shutdown_rpc()


# ---------------------------------------------------------------------------
# Bug regression runners
# ---------------------------------------------------------------------------
def _run_ppr_destination_only_node_type(_: int) -> None:
    """Verify PPR output includes destination-only node types.

    Uses a one-directional USER->STORY graph (no STORY->USER edges) so that
    STORY is a destination-only type with no outgoing edges.  Asserts that
    STORY nodes appear in the PPR output despite having no outgoing edges and
    being absent from _node_type_to_edge_types.
    """
    create_test_process_group()

    # One-directional graph: USER->STORY only, so STORY is destination-only.
    # user 0 -> story 0, user 0 -> story 1, user 1 -> story 0
    edge_index = torch.tensor([[0, 0, 1], [0, 1, 0]])
    dataset = create_heterogeneous_dataset(
        edge_indices={USER_TO_STORY: edge_index},
        edge_dir="out",
    )

    loader = DistNeighborLoader(
        dataset=dataset,
        num_neighbors=[],
        input_nodes=(USER, torch.tensor([0])),
        sampler_options=PPRSamplerOptions(
            alpha=_TEST_ALPHA,
            eps=_TEST_EPS,
            max_ppr_nodes=_TEST_MAX_PPR_NODES,
        ),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )

    datum = next(iter(loader))
    assert isinstance(datum, HeteroData)

    # STORY must appear in the PPR output even though it has no outgoing edges.
    ppr_edge_type = (USER, "ppr", STORY)
    assert ppr_edge_type in datum.edge_types, (
        f"Missing PPR edge type {ppr_edge_type} — destination-only STORY was dropped"
    )
    assert datum[ppr_edge_type].edge_index.shape[1] > 0, (
        "Expected at least one PPR edge to STORY"
    )
    assert (datum[ppr_edge_type].edge_attr[:, 0] > 0).all()

    shutdown_rpc()


def _run_ppr_loader_preserves_original_edges_for_selected_nodes(_: int) -> None:
    """Verify opt-in hetero PPR output includes original edges over selected nodes."""
    create_test_process_group()

    edge_index = torch.tensor([[0, 0, 0], [0, 1, 2]])
    dataset = create_heterogeneous_dataset(
        edge_indices={USER_TO_STORY: edge_index},
        edge_dir="out",
    )
    node_ids = dataset.node_ids
    assert isinstance(node_ids, dict)

    loader = DistNeighborLoader(
        dataset=dataset,
        input_nodes=(USER, torch.tensor([0])),
        num_neighbors=[],
        sampler_options=PPRSamplerOptions(
            alpha=_TEST_ALPHA,
            eps=_TEST_EPS,
            max_ppr_nodes=2,
            include_sampled_edges=True,
        ),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )

    datum = next(iter(loader))
    assert isinstance(datum, HeteroData)

    ppr_edge_type = (USER, "ppr", STORY)
    original_output_edge_type = reverse_edge_type(USER_TO_STORY)
    assert ppr_edge_type in datum.edge_types
    # Original edges are emitted through GLT's regular sampled-edge path, so
    # they follow the same edge_dir="out" orientation convention as k-hop.
    assert original_output_edge_type in datum.edge_types

    ppr_story_edge_index = datum[ppr_edge_type].edge_index
    original_edge_index = datum[original_output_edge_type].edge_index
    story_node_ids = datum[STORY].node

    ppr_story_ids = {
        int(story_node_ids[local_dst].item())
        for local_dst in ppr_story_edge_index[1].tolist()
    }
    original_story_ids = {
        int(story_node_ids[local_src].item())
        for local_src in original_edge_index[0].tolist()
    }

    assert original_story_ids
    assert original_story_ids <= ppr_story_ids
    assert len(original_story_ids) < edge_index.size(1)
    assert [int(count) for count in datum.num_sampled_nodes[USER]] == [1, 0]
    assert [int(count) for count in datum.num_sampled_nodes[STORY]] == [
        0,
        story_node_ids.size(0),
    ]
    assert [
        int(count) for count in datum.num_sampled_edges[original_output_edge_type]
    ] == [original_edge_index.size(1)]

    shutdown_rpc()


def _run_ppr_ablp_label_edges_do_not_affect_anchor_ppr(_: int) -> None:
    """Verify that ABLP label edges are excluded from anchor-seed PPR walks.

    Uses a graph where user 0's positive label target (story 1) is NOT
    reachable via message-passing edges.  Asserts that story 1 does not appear
    in user 0's PPR neighborhood, confirming that label edge types are not
    traversed during PPR walks.
    """
    create_test_process_group()

    # Message-passing graph: user 0 <-> story 0, user 1 <-> story 2
    # Positive label edges: user 0 -> story 1 (NOT in message graph)
    dataset = create_heterogeneous_dataset_for_ablp(
        positive_labels={0: [1], 1: [2]},
        train_node_ids=[0],
        val_node_ids=[1],
        test_node_ids=[],
        edge_indices={
            USER_TO_STORY: torch.tensor([[0, 1], [0, 2]]),
            STORY_TO_USER: torch.tensor([[0, 2], [0, 1]]),
        },
        edge_dir="out",
    )

    train_node_ids = dataset.train_node_ids
    assert isinstance(train_node_ids, dict)

    loader = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[],
        input_nodes=(USER, train_node_ids[USER]),  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
        supervision_edge_type=USER_TO_STORY,
        sampler_options=PPRSamplerOptions(
            alpha=_TEST_ALPHA,
            eps=_TEST_EPS,
            max_ppr_nodes=_TEST_MAX_PPR_NODES,
        ),
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )

    datum = next(iter(loader))
    assert isinstance(datum, HeteroData)

    sampler_ppr = _extract_hetero_ppr_scores(datum, str(USER), [USER, STORY])

    # story 1 is reachable only via the positive label edge from user 0.
    # It must not appear in user 0's PPR neighborhood.
    assert 1 not in sampler_ppr[str(STORY)], (
        "story 1 appeared in user 0's PPR output — label edge was incorrectly traversed"
    )

    # story 0 is reachable via message-passing and must be present.
    assert 0 in sampler_ppr[str(STORY)], (
        "story 0 missing from user 0's PPR output — message-passing edge was not traversed"
    )

    shutdown_rpc()


def _raw_original_edges(
    datum: HeteroData,
) -> set[tuple[tuple[str, str, str], int, int]]:
    """Return every sampled original edge as ``(edge_type, source_id, owner_id)``.

    The owner is the node whose neighbor row produced the edge, i.e. the target
    of the collated edge. IDs are global.
    """
    raw_edges: set[tuple[tuple[str, str, str], int, int]] = set()
    for edge_type in datum.edge_types:
        if edge_type[1] == "ppr":
            continue
        edge_index = datum[edge_type].edge_index
        source_ids = datum[edge_type[0]].node[edge_index[0]].tolist()
        owner_ids = datum[edge_type[2]].node[edge_index[1]].tolist()
        raw_edges.update(
            (edge_type, source_id, owner_id)
            for source_id, owner_id in zip(source_ids, owner_ids)
        )
    return raw_edges


def _anchor_ppr_expanded_flags(
    datum: HeteroData, anchor_node_type: str, anchor_id: int
) -> dict[tuple[str, int], int]:
    """Return ``ppr_is_expanded`` for each PPR neighbor of one anchor.

    Returns:
        Map from ``(node_type, global_id)`` of the neighbor to its flag.
    """
    anchor_local = int((datum[anchor_node_type].node == anchor_id).nonzero()[0])
    flags: dict[tuple[str, int], int] = {}
    for edge_type in datum.edge_types:
        if edge_type[1] != "ppr" or edge_type[0] != anchor_node_type:
            continue
        edge_index = datum[edge_type].edge_index
        from_anchor = edge_index[0] == anchor_local
        neighbor_ids = datum[edge_type[2]].node[edge_index[1][from_anchor]].tolist()
        is_expanded = datum[edge_type].ppr_is_expanded[from_anchor].tolist()
        for neighbor_id, flag in zip(neighbor_ids, is_expanded):
            flags[(edge_type[2], neighbor_id)] = flag
    return flags


def _anchor_kept_relation_edges(
    datum: HeteroData, anchor_node_type: str, anchor_id: int
) -> set[tuple[tuple[str, str, str], int, int]]:
    """Return the relation edges the graph transformer would attach to one anchor.

    Mirrors the transformer's relation filter: an edge is kept when both of its
    endpoints are tokens of the anchor and its owner (the node whose neighbor row
    produced the edge, the target of the collated edge) was expanded by the
    anchor's walk. For typed PPR the owner's ``ppr_is_expanded`` bitmask is ANDed
    with the edge type's channel mask, which the loader attaches to the batch as
    ``ppr_relation_channel_masks``, so the bit must be set for a channel that
    traverses that edge type. The anchor counts as expanded in every channel.

    Returns:
        ``(edge_type, source_global_id, owner_global_id)`` tuples.
    """
    expanded_flags = _anchor_ppr_expanded_flags(datum, anchor_node_type, anchor_id)
    # The anchor pushes itself in every channel, so all of its bits are set.
    owner_flags: dict[tuple[str, int], int] = {
        **expanded_flags,
        (anchor_node_type, anchor_id): -1,
    }
    relation_channel_masks: Optional[dict[tuple[str, str, str], int]] = getattr(
        datum, "ppr_relation_channel_masks", None
    )
    kept_edges: set[tuple[tuple[str, str, str], int, int]] = set()
    for edge_type, source_id, owner_id in _raw_original_edges(datum):
        owner_token = (edge_type[2], owner_id)
        if (
            edge_type[0],
            source_id,
        ) not in owner_flags or owner_token not in owner_flags:
            continue
        owner_flag = owner_flags[owner_token]
        channel_mask: Optional[int] = None
        if relation_channel_masks is not None:
            channel_mask = relation_channel_masks.get(tuple(edge_type))
        if channel_mask is None:
            keep = owner_flag != 0
        else:
            keep = (owner_flag & channel_mask) != 0
        if keep:
            kept_edges.add((edge_type, source_id, owner_id))
    return kept_edges


def _run_ppr_ablp_co_seeded_positive_does_not_change_anchor_relation_edges(
    _: int,
    typed: bool,
    max_fetch_iterations: Optional[int],
    edge_dir: Literal["in", "out"],
    expected_story_1_flag: int,
) -> None:
    """Verify a co-seeded ABLP positive does not change its anchor's relation edges.

    The positive (story 1) has a different node type than the anchor (user 0),
    so it runs its own walk.

    With ``max_fetch_iterations=1`` the anchor's walk pushes story 1 but never
    fetches its row, while the positive's own walk (seeded at story 1) does. The
    anchor's relation edges must match those from sampling the anchor alone.

    With no fetch cap the anchor's walk fetches every row it pushes, so the
    co-seeded positive must change nothing either.

    ``expected_story_1_flag`` is the anchor's exact ``ppr_is_expanded`` value for
    story 1 in the ABLP batch.
    """
    create_test_process_group()

    dataset = create_heterogeneous_dataset_for_ablp(
        positive_labels={0: [1], 1: [0], 2: [1]},
        train_node_ids=[0],
        val_node_ids=[1],
        test_node_ids=[2],
        edge_indices={
            USER_TO_STORY: torch.tensor([[0, 0, 1, 2], [0, 1, 0, 1]]),
            STORY_TO_USER: torch.tensor([[0, 1, 0, 1], [0, 0, 1, 2]]),
        },
        edge_dir=edge_dir,
    )
    typed_channel_ratios: Optional[dict[TypedPPRChannelKey, float]] = None
    if typed:
        typed_channel_ratios = {
            (USER_TO_STORY, STORY_TO_USER): 0.5,
            (STORY_TO_USER,): 0.5,
        }
    sampler_options = PPRSamplerOptions(
        alpha=_TEST_ALPHA,
        eps=_TEST_EPS,
        max_ppr_nodes=_TEST_MAX_PPR_NODES,
        max_fetch_iterations=max_fetch_iterations,
        include_sampled_edges=True,
        typed_channel_ratios=typed_channel_ratios,
    )

    ablp_loader = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[],
        input_nodes=(USER, torch.tensor([0])),
        supervision_edge_type=USER_TO_STORY,
        sampler_options=sampler_options,
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )
    solo_loader = DistNeighborLoader(
        dataset=dataset,
        num_neighbors=[],
        input_nodes=(USER, torch.tensor([0])),
        sampler_options=sampler_options,
        pin_memory_device=torch.device("cpu"),
        batch_size=1,
    )

    ablp_datum = next(iter(ablp_loader))
    solo_datum = next(iter(solo_loader))
    assert isinstance(ablp_datum, HeteroData)
    assert isinstance(solo_datum, HeteroData)
    # The positive is sampled in the ABLP batch, so its walk can cache rows the
    # anchor's walk does not.
    assert 1 in ablp_datum[STORY].node.tolist()

    ablp_edges = _anchor_kept_relation_edges(ablp_datum, str(USER), 0)
    solo_edges = _anchor_kept_relation_edges(solo_datum, str(USER), 0)
    assert solo_edges, "Expected the solo anchor to keep at least one relation edge"
    assert ablp_edges == solo_edges, (
        "Co-seeded positive changed the anchor's relation edges: "
        f"extra={ablp_edges - solo_edges}, missing={solo_edges - ablp_edges}"
    )
    ablp_flags = _anchor_ppr_expanded_flags(ablp_datum, str(USER), 0)
    solo_flags = _anchor_ppr_expanded_flags(solo_datum, str(USER), 0)
    # Under the fetch cap the anchor's walk pushed story 1 without caching its
    # row, so its bits must be cleared even though the positive's walk cached it.
    assert ablp_flags[(str(STORY), 1)] == expected_story_1_flag, ablp_flags
    assert ablp_flags == solo_flags, (
        f"ABLP flags {ablp_flags} differ from solo flags {solo_flags}"
    )

    # The batch still emits the union of every walk's rows: the positive's walk
    # contributes rows the anchor-only batch lacks, and none are dropped.
    ablp_raw_edges = _raw_original_edges(ablp_datum)
    solo_raw_edges = _raw_original_edges(solo_datum)
    assert solo_raw_edges <= ablp_raw_edges
    if max_fetch_iterations is not None:
        assert ablp_raw_edges - solo_raw_edges, (
            "Expected the positive's walk to cache a row the anchor's walk never "
            "fetched; otherwise this test does not exercise the leak"
        )

    shutdown_rpc()


def _run_ppr_uncapped_extraction_matches_per_walk_extraction(
    _: int,
    typed: bool,
) -> None:
    """Verify the single-scan path without a fetch cap emits the per-walk path's edges.

    A cap far above the walk's fetch count never binds, so it samples the same
    walks but takes the per-walk extraction.

    Expanded flags are not compared: the per-walk path also clears the flag of a
    fetched node whose row has no edge into the batch.
    """
    create_test_process_group()

    dataset = create_heterogeneous_dataset_for_ablp(
        positive_labels={0: [1], 1: [0], 2: [1]},
        train_node_ids=[0],
        val_node_ids=[1],
        test_node_ids=[2],
        edge_indices={
            USER_TO_STORY: torch.tensor([[0, 0, 1, 2], [0, 1, 0, 1]]),
            STORY_TO_USER: torch.tensor([[0, 1, 0, 1], [0, 0, 1, 2]]),
        },
        edge_dir="in",
    )
    typed_channel_ratios: Optional[dict[TypedPPRChannelKey, float]] = None
    if typed:
        typed_channel_ratios = {
            (USER_TO_STORY, STORY_TO_USER): 0.5,
            (STORY_TO_USER,): 0.5,
        }

    def sample(max_fetch_iterations: Optional[int]) -> HeteroData:
        sampler_options = PPRSamplerOptions(
            alpha=_TEST_ALPHA,
            eps=_TEST_EPS,
            max_ppr_nodes=_TEST_MAX_PPR_NODES,
            max_fetch_iterations=max_fetch_iterations,
            include_sampled_edges=True,
            typed_channel_ratios=typed_channel_ratios,
        )
        loader = DistABLPLoader(
            dataset=dataset,
            num_neighbors=[],
            input_nodes=(USER, torch.tensor([0])),
            supervision_edge_type=USER_TO_STORY,
            sampler_options=sampler_options,
            pin_memory_device=torch.device("cpu"),
            batch_size=1,
        )
        datum = next(iter(loader))
        assert isinstance(datum, HeteroData)
        return datum

    uncapped = sample(None)
    capped = sample(1_000_000)
    assert _raw_original_edges(uncapped) == _raw_original_edges(capped)
    assert _anchor_kept_relation_edges(
        uncapped, str(USER), 0
    ) == _anchor_kept_relation_edges(capped, str(USER), 0)

    shutdown_rpc()


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------
class DistPPRSamplerTest(TestCase):
    def setUp(self) -> None:
        super().setUp()

    def tearDown(self) -> None:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        super().tearDown()

    @parameterized.expand(
        [
            param("edge_dir_in", edge_dir="in"),
            param("edge_dir_out", edge_dir="out"),
        ]
    )
    def test_ppr_sampler_correctness_homogeneous(self, _, edge_dir: str) -> None:
        """Verify PPR scores match NetworkX pagerank on a small homogeneous graph."""
        mp.spawn(
            fn=_run_ppr_loader_correctness_check,
            args=(_TEST_ALPHA, _TEST_MAX_PPR_NODES, edge_dir),
        )

    @parameterized.expand(
        [
            param("edge_dir_in", edge_dir="in"),
            param("edge_dir_out", edge_dir="out"),
        ]
    )
    def test_ppr_sampler_correctness_heterogeneous(self, _, edge_dir: str) -> None:
        """Verify PPR scores match NetworkX pagerank on a heterogeneous bipartite graph."""
        mp.spawn(
            fn=_run_ppr_hetero_loader_correctness_check,
            args=(_TEST_ALPHA, _TEST_MAX_PPR_NODES, edge_dir),
        )

    @parameterized.expand(
        [
            param("edge_dir_in", edge_dir="in"),
            param("edge_dir_out", edge_dir="out"),
        ]
    )
    def test_ppr_sampler_ablp_correctness(self, _, edge_dir: str) -> None:
        """Verify PPR scores through DistABLPLoader on a heterogeneous graph."""
        mp.spawn(
            fn=_run_ppr_ablp_loader_correctness_check,
            args=(_TEST_ALPHA, _TEST_MAX_PPR_NODES, edge_dir),
        )

    def test_ppr_sampler_destination_only_node_type(self) -> None:
        """Verify PPR output includes destination-only node types."""
        mp.spawn(fn=_run_ppr_destination_only_node_type, args=())

    def test_ppr_sampler_can_preserve_original_edges_for_selected_nodes(self) -> None:
        """Verify PPR can retain original hetero edges over selected nodes."""
        mp.spawn(
            fn=_run_ppr_loader_preserves_original_edges_for_selected_nodes,
            args=(),
        )

    def test_typed_ppr_sampler_loader_outputs_channel_attrs(self) -> None:
        """Verify typed PPR runs end-to-end through the loader."""
        mp.spawn(fn=_run_typed_ppr_loader_shape_check, args=())

    def test_ppr_sampler_ablp_ignores_label_edges_for_anchor_ppr(self) -> None:
        """Verify ABLP label edges are excluded from anchor-seed PPR walks."""
        mp.spawn(fn=_run_ppr_ablp_label_edges_do_not_affect_anchor_ppr, args=())

    @parameterized.expand(
        [
            param(
                "untyped_channels_when_the_fetch_cap_is_hit_edge_dir_in",
                typed=False,
                max_fetch_iterations=1,
                edge_dir="in",
                expected_story_1_flag=0,
            ),
            param(
                "untyped_channels_when_the_fetch_cap_is_hit_edge_dir_out",
                typed=False,
                max_fetch_iterations=1,
                edge_dir="out",
                expected_story_1_flag=0,
            ),
            param(
                "untyped_channels_without_a_fetch_cap_edge_dir_in",
                typed=False,
                max_fetch_iterations=None,
                edge_dir="in",
                expected_story_1_flag=1,
            ),
            param(
                "untyped_channels_without_a_fetch_cap_edge_dir_out",
                typed=False,
                max_fetch_iterations=None,
                edge_dir="out",
                expected_story_1_flag=1,
            ),
            param(
                "typed_channels_when_the_fetch_cap_is_hit_edge_dir_in",
                typed=True,
                max_fetch_iterations=1,
                edge_dir="in",
                expected_story_1_flag=0,
            ),
            param(
                "typed_channels_when_the_fetch_cap_is_hit_edge_dir_out",
                typed=True,
                max_fetch_iterations=1,
                edge_dir="out",
                expected_story_1_flag=0,
            ),
            param(
                "typed_channels_without_a_fetch_cap_edge_dir_in",
                typed=True,
                max_fetch_iterations=None,
                edge_dir="in",
                expected_story_1_flag=1,
            ),
            param(
                "typed_channels_without_a_fetch_cap_edge_dir_out",
                typed=True,
                max_fetch_iterations=None,
                edge_dir="out",
                expected_story_1_flag=1,
            ),
        ]
    )
    def test_ppr_sampler_ablp_co_seeded_positive_does_not_change_anchor_relation_edges(
        self,
        _: str,
        typed: bool,
        max_fetch_iterations: Optional[int],
        edge_dir: Literal["in", "out"],
        expected_story_1_flag: int,
    ) -> None:
        """Verify a co-seeded ABLP positive does not change its anchor's relation edges."""
        mp.spawn(
            fn=_run_ppr_ablp_co_seeded_positive_does_not_change_anchor_relation_edges,
            args=(typed, max_fetch_iterations, edge_dir, expected_story_1_flag),
        )

    @parameterized.expand(
        [
            param("untyped_channels", typed=False),
            param("typed_channels", typed=True),
        ]
    )
    def test_ppr_sampler_uncapped_extraction_matches_per_walk_extraction(
        self, _: str, typed: bool
    ) -> None:
        """Verify the uncapped single-scan extraction emits the per-walk extraction's edges."""
        mp.spawn(
            fn=_run_ppr_uncapped_extraction_matches_per_walk_extraction,
            args=(typed,),
        )

    def test_ppr_sampler_homogeneous_ablp(self) -> None:
        """Verify PPR handles homogeneous ABLP seed dictionaries."""
        mp.spawn(fn=_run_ppr_labeled_homogeneous_ablp_loader_check, args=())


if __name__ == "__main__":
    absltest.main()
