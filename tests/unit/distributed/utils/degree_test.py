from typing import Any, Literal, Optional
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from absl.testing import absltest
from parameterized import param, parameterized

from gigl.distributed.utils import degree
from gigl.distributed.utils.degree import (
    _clamp_to_int32,
    _compute_degrees_from_topology,
    _pad_to_size,
    all_reduce_in_degree,
    compute_and_broadcast_degree_tensor,
    count_local_in_degree,
    in_degree_bytes,
)
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE
from gigl.utils.csr import CompactTopology
from tests.test_assets.distributed.test_dataset import (
    DEFAULT_HETEROGENEOUS_EDGE_INDICES,
    DEFAULT_HOMOGENEOUS_EDGE_INDEX,
    STORY,
    STORY_TO_USER,
    USER,
    USER_TO_STORY,
    create_heterogeneous_dataset,
    create_homogeneous_dataset,
)
from tests.test_assets.distributed.utils import (
    assert_tensor_equality,
    create_test_process_group,
    get_process_group_init_method,
)
from tests.test_assets.test_case import TestCase


def _compute_expected_degrees_from_edge_index(
    edge_index: torch.Tensor, num_nodes: int, node_axis: int = 0
) -> torch.Tensor:
    """Compute expected degrees from a COO edge index along one endpoint axis."""
    nodes = edge_index[node_axis]
    degrees = torch.zeros(num_nodes, dtype=torch.int32)
    for node in nodes:
        degrees[node] += 1
    return degrees


class TestDegreeComputation(TestCase):
    """Tests for degree computation with torch.distributed initialized.

    These tests verify that the all-reduce path works correctly.
    Uses a single-node process group.
    """

    def setUp(self):
        """Set up distributed process group before each test."""
        super().setUp()
        create_test_process_group()

    def tearDown(self):
        """Clean up distributed process group after each test."""
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        super().tearDown()

    def test_homogeneous_graph(self):
        """Test degree computation for a homogeneous graph."""
        edge_index = DEFAULT_HOMOGENEOUS_EDGE_INDEX
        num_nodes = int(edge_index.max().item() + 1)

        dataset = create_homogeneous_dataset(edge_index=edge_index)
        assert dataset.graph is not None
        result = compute_and_broadcast_degree_tensor(dataset.graph, dataset.edge_dir)

        assert isinstance(result, torch.Tensor)
        expected = _compute_expected_degrees_from_edge_index(edge_index, num_nodes)
        self.assertEqual(result.shape[0], num_nodes)
        self.assert_tensor_equality(result, expected)

    def test_heterogeneous_graph(self):
        """Test degree computation for a heterogeneous graph."""
        edge_indices = DEFAULT_HETEROGENEOUS_EDGE_INDICES
        dataset = create_heterogeneous_dataset(edge_indices=edge_indices)

        assert dataset.graph is not None
        result = compute_and_broadcast_degree_tensor(dataset.graph, dataset.edge_dir)

        assert not isinstance(result, torch.Tensor)
        expected = {
            USER: torch.ones(5, dtype=torch.int32),
            STORY: torch.ones(5, dtype=torch.int32),
        }
        self.assertEqual(set(result.keys()), set(expected.keys()))

        for node_type, expected_degrees in expected.items():
            self.assert_tensor_equality(result[node_type], expected_degrees)

    def test_heterogeneous_graph_with_missing_topology(self):
        """Test that edge types with missing topology get empty tensors.

        This test creates a real heterogeneous dataset, then manually sets one
        edge type's topology to None to simulate the edge case where topology
        is unavailable.
        """
        edge_indices = DEFAULT_HETEROGENEOUS_EDGE_INDICES
        dataset = create_heterogeneous_dataset(edge_indices=edge_indices)

        assert dataset.graph is not None
        assert isinstance(dataset.graph, dict)

        original_graph = dataset.graph[USER_TO_STORY]
        assert original_graph.topo is not None

        # Manually set one graph's topology to None to test the edge case
        dataset.graph[STORY_TO_USER].topo = None

        result = compute_and_broadcast_degree_tensor(dataset.graph, dataset.edge_dir)

        assert not isinstance(result, torch.Tensor)
        self.assertEqual(set(result.keys()), {USER, STORY})

        # Edge type with topology should have computed degrees
        self.assert_tensor_equality(result[USER], torch.ones(5, dtype=torch.int32))

        # Edge type without topology should have empty tensor
        self.assertEqual(result[STORY].numel(), 0)


def _run_local_world_size_correction_homogeneous(
    rank: int,
    world_size: int,
    init_method: str,
    edge_index: torch.Tensor,
    expected_degrees: torch.Tensor,
) -> None:
    """Worker function for multi-process local_world_size correction test (homogeneous)."""
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        world_size=world_size,
        rank=rank,
    )
    try:
        dataset = create_homogeneous_dataset(edge_index=edge_index)
        assert dataset.graph is not None
        result = compute_and_broadcast_degree_tensor(dataset.graph, dataset.edge_dir)

        assert isinstance(result, torch.Tensor)
        assert_tensor_equality(result, expected_degrees)
    finally:
        dist.destroy_process_group()


def _run_local_world_size_correction_heterogeneous(
    rank: int,
    world_size: int,
    init_method: str,
    edge_indices: dict[EdgeType, torch.Tensor],
    expected_degrees: dict[NodeType, torch.Tensor],
) -> None:
    """Worker function for multi-process local_world_size correction test (heterogeneous)."""
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        world_size=world_size,
        rank=rank,
    )
    try:
        dataset = create_heterogeneous_dataset(edge_indices=edge_indices)
        assert dataset.graph is not None
        result = compute_and_broadcast_degree_tensor(dataset.graph, dataset.edge_dir)

        assert not isinstance(result, torch.Tensor)
        assert set(result.keys()) == set(expected_degrees.keys())
        for node_type, expected in expected_degrees.items():
            assert_tensor_equality(result[node_type], expected)
    finally:
        dist.destroy_process_group()


class TestLocalWorldSizeCorrection(TestCase):
    """Tests for over-counting correction with multiple processes on the same machine.

    These tests spawn 2 real processes that share the same graph data, simulating
    the scenario where multiple training processes on one machine share a partition.
    The all-reduce should correctly divide by local_world_size=2.
    """

    def test_local_world_size_correction_homogeneous(self):
        """Test over-counting correction with 2 processes sharing the same data."""
        edge_index = DEFAULT_HOMOGENEOUS_EDGE_INDEX
        num_nodes = int(edge_index.max().item() + 1)

        raw_degrees = _compute_expected_degrees_from_edge_index(edge_index, num_nodes)
        expected_degrees = raw_degrees  # After correction: (2*raw) / 2 = raw

        init_method = get_process_group_init_method()
        mp.spawn(
            fn=_run_local_world_size_correction_homogeneous,
            args=(2, init_method, edge_index, expected_degrees),
            nprocs=2,
        )

    def test_local_world_size_correction_heterogeneous(self):
        """Test over-counting correction for heterogeneous graphs with 2 processes."""
        edge_indices = DEFAULT_HETEROGENEOUS_EDGE_INDICES

        expected_degrees = {
            USER: torch.ones(5, dtype=torch.int32),
            STORY: torch.ones(5, dtype=torch.int32),
        }

        init_method = get_process_group_init_method()
        mp.spawn(
            fn=_run_local_world_size_correction_heterogeneous,
            args=(2, init_method, edge_indices, expected_degrees),
            nprocs=2,
        )


class TestDatasetDegreeProperty(TestCase):
    """Tests for DistDataset.degree_tensor property."""

    def setUp(self):
        """Set up distributed process group before each test."""
        super().setUp()
        create_test_process_group()

    def tearDown(self):
        """Clean up distributed process group after each test."""
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        super().tearDown()

    def test_degree_tensor_homogeneous(self):
        """Test degree_tensor property for a homogeneous graph."""
        edge_index = DEFAULT_HOMOGENEOUS_EDGE_INDEX
        num_nodes = int(edge_index.max().item() + 1)

        dataset = create_homogeneous_dataset(edge_index=edge_index)
        result = dataset.degree_tensor

        assert isinstance(result, torch.Tensor)
        expected = _compute_expected_degrees_from_edge_index(edge_index, num_nodes)
        self.assert_tensor_equality(result, expected)

    def test_degree_tensor_caches_result(self):
        """Test that degree_tensor property caches the result."""
        dataset = create_homogeneous_dataset(edge_index=DEFAULT_HOMOGENEOUS_EDGE_INDEX)

        result1 = dataset.degree_tensor
        result2 = dataset.degree_tensor

        self.assertIs(result1, result2)

    def test_degree_tensor_heterogeneous(self):
        """Test degree_tensor property for a heterogeneous graph."""
        edge_indices = DEFAULT_HETEROGENEOUS_EDGE_INDICES
        dataset = create_heterogeneous_dataset(edge_indices=edge_indices)

        result = dataset.degree_tensor

        assert not isinstance(result, torch.Tensor)
        expected = {
            USER: torch.ones(5, dtype=torch.int32),
            STORY: torch.ones(5, dtype=torch.int32),
        }
        self.assertEqual(set(result.keys()), set(expected.keys()))

        for node_type, expected_degrees in expected.items():
            self.assert_tensor_equality(result[node_type], expected_degrees)


class TestHelperFunctions(TestCase):
    """Tests for internal helper functions."""

    @parameterized.expand(
        [
            param(
                "pad_smaller_tensor",
                tensor=torch.tensor([1, 2, 3], dtype=torch.int32),
                target_size=5,
                expected=torch.tensor([1, 2, 3, 0, 0], dtype=torch.int32),
            ),
            param(
                "no_padding_needed",
                tensor=torch.tensor([1, 2, 3], dtype=torch.int32),
                target_size=3,
                expected=torch.tensor([1, 2, 3], dtype=torch.int32),
            ),
            param(
                "tensor_larger_than_target",
                tensor=torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32),
                target_size=3,
                expected=torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32),
            ),
        ]
    )
    def test_pad_to_size(self, _, tensor, target_size, expected):
        """Test _pad_to_size helper function."""
        result = _pad_to_size(tensor, target_size)
        self.assert_tensor_equality(result, expected)

    def test_compute_degrees_from_topology(self):
        """Test _compute_degrees_from_topology helper function."""
        rows = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 3, 3])
        coo = torch.stack([rows, torch.arange(rows.numel())])
        topology = CompactTopology(coo, layout="CSR", compressed_id_offset=0)
        expected = torch.tensor([3, 2, 5, 2], dtype=torch.int32)
        result = _compute_degrees_from_topology(topology)
        self.assert_tensor_equality(result, expected)

    @parameterized.expand(
        [
            param("middle_rank", row_start=4, num_rows=9),
            # A last rank whose final nodes have no edges keeps their zero degrees.
            param("last_rank_with_trailing_zero_degrees", row_start=4, num_rows=12),
        ]
    )
    def test_degrees_with_a_compressed_id_offset_are_indexed_by_global_id(
        self, _, row_start: int, num_rows: int
    ):
        coo = torch.tensor([[4, 4, 6, 8, 8, 8], [0, 1, 2, 0, 1, 3]])
        full = CompactTopology(
            coo, layout="CSR", num_rows=num_rows, compressed_id_offset=0
        )
        shifted = coo.clone()
        shifted[0] -= row_start
        offset_topology = CompactTopology(
            shifted,
            layout="CSR",
            num_rows=num_rows - row_start,
            compressed_id_offset=row_start,
        )

        self.assert_tensor_equality(
            _compute_degrees_from_topology(offset_topology),
            _compute_degrees_from_topology(full),
        )

    def test_clamp_to_int32(self):
        """Test that large degree values clamp before conversion."""
        int32_max = torch.iinfo(torch.int32).max
        tensor = torch.tensor([0, int32_max, int32_max + 1], dtype=torch.int64)
        expected = torch.tensor([0, int32_max, int32_max], dtype=torch.int32)

        result = _clamp_to_int32(tensor)

        self.assert_tensor_equality(result, expected)

    def test_compute_degrees_from_topology_all_zeros(self):
        """Test _compute_degrees_from_topology with all-zero indptr (no edges)."""
        # No edges for any of the 4 nodes
        topology = CompactTopology(
            torch.empty((2, 0), dtype=torch.int64),
            layout="CSR",
            num_rows=4,
            compressed_id_offset=0,
        )
        expected = torch.tensor([0, 0, 0, 0], dtype=torch.int32)
        result = _compute_degrees_from_topology(topology)
        self.assert_tensor_equality(result, expected)

    def test_compute_degrees_from_topology_empty(self):
        """Test _compute_degrees_from_topology with empty indptr (no nodes)."""
        # An indptr of [0] means 0 nodes
        topology = CompactTopology(
            torch.empty((2, 0), dtype=torch.int64),
            layout="CSR",
            num_rows=0,
            compressed_id_offset=0,
        )
        expected = torch.empty(0, dtype=torch.int32)
        result = _compute_degrees_from_topology(topology)
        self.assert_tensor_equality(result, expected)
        self.assertEqual(result.numel(), 0)


USER_FOLLOWS_USER: EdgeType = EdgeType(USER, Relation("follows"), USER)
USER_TO_STORY_POSITIVE_LABEL: EdgeType = EdgeType(
    USER, Relation("to_gigl_positive"), STORY
)

# Users 0-5 and stories 0-3. User 5 and story 3 each appear only as a far end. The label edges must not be counted.
_IN_DEGREE_EDGE_INDICES: dict[EdgeType, torch.Tensor] = {
    USER_TO_STORY: torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2], [0, 0, 0, 1, 2, 2, 3, 0]]),
    STORY_TO_USER: torch.tensor([[0, 1, 2, 3, 1, 0], [5, 5, 1, 1, 0, 0]]),
    USER_FOLLOWS_USER: torch.tensor([[0, 1, 2, 3, 4], [1, 1, 1, 0, 5]]),
}
_IN_DEGREE_NUM_NODES: dict[NodeType, int] = {USER: 6, STORY: 4}
_HOMOGENEOUS_EDGE_INDEX: torch.Tensor = torch.tensor(
    [[0, 1, 2, 3, 0, 4, 1], [1, 2, 1, 1, 3, 1, 0]]
)


def compute_global_in_degree(
    graph: Any,
    edge_dir: Literal["in", "out"],
    node_types: list[NodeType],
    num_nodes_per_type: dict[NodeType, int],
) -> dict[NodeType, torch.Tensor]:
    """The two phases of the global in-degree, one after the other."""
    return all_reduce_in_degree(
        count_local_in_degree(graph, edge_dir, node_types, num_nodes_per_type)
    )


def _brute_force_in_degree(
    edge_indices: dict[EdgeType, torch.Tensor],
    node_type: NodeType,
    num_nodes: int,
    edge_dir: str,
) -> torch.Tensor:
    """Counts, one edge at a time, the edges whose far end in the sampling direction is each node of ``node_type``."""
    expected = torch.zeros(num_nodes, dtype=torch.int32)
    for edge_type, edge_index in edge_indices.items():
        far_type = edge_type[0] if edge_dir == "in" else edge_type[-1]
        if far_type != node_type:
            continue
        far_ids = edge_index[0] if edge_dir == "in" else edge_index[1]
        for node in far_ids.tolist():
            expected[node] += 1
    return expected


def _rank_partition(
    edge_index: torch.Tensor, rank: int, world_size: int, contiguous: bool
) -> torch.Tensor:
    """The edges of ``edge_index`` that ``rank`` holds: a contiguous block, or every ``world_size``-th edge."""
    if not contiguous:
        return edge_index[:, rank::world_size]
    block = -(-edge_index.size(1) // world_size)
    return edge_index[:, rank * block : (rank + 1) * block]


def _in_degree_scenario(
    rank: int,
    world_size: int,
    edge_dir: Literal["in", "out"],
    homogeneous: bool,
    contiguous: bool,
    chunk: Optional[int],
    node_types: list[NodeType],
) -> dict[NodeType, tuple[torch.Tensor, bool]]:
    """Holds this rank's partition of the edges and returns the global in-degree and whether it is shared."""
    if homogeneous:
        dataset = create_homogeneous_dataset(
            edge_index=_rank_partition(
                _HOMOGENEOUS_EDGE_INDEX, rank, world_size, contiguous
            ),
            edge_dir=edge_dir,
        )
    else:
        edge_indices = {
            edge_type: _rank_partition(edge_index, rank, world_size, contiguous)
            for edge_type, edge_index in _IN_DEGREE_EDGE_INDICES.items()
        }
        edge_indices[USER_TO_STORY_POSITIVE_LABEL] = torch.tensor([[0, 1], [3, 3]])
        dataset = create_heterogeneous_dataset(
            edge_indices=edge_indices, edge_dir=edge_dir
        )
    assert dataset.graph is not None
    num_nodes = (
        {DEFAULT_HOMOGENEOUS_NODE_TYPE: 5} if homogeneous else _IN_DEGREE_NUM_NODES
    )
    with patch(
        "gigl.distributed.utils.degree._IN_DEGREE_CHUNK",
        chunk or degree._IN_DEGREE_CHUNK,
    ):
        result = compute_global_in_degree(
            dataset.graph, edge_dir, node_types, num_nodes
        )
    return {
        node_type: (tensor.clone(), tensor.is_shared())
        for node_type, tensor in result.items()
    }


def _in_degree_worker(
    rank: int,
    world_size: int,
    init_method: str,
    scenarios: list[dict[str, Any]],
    results: dict,
) -> None:
    """Worker: runs every scenario, one after another, in one process group."""
    dist.init_process_group(
        backend="gloo", init_method=init_method, world_size=world_size, rank=rank
    )
    try:
        for index, scenario in enumerate(scenarios):
            results[(rank, index)] = _in_degree_scenario(rank, world_size, **scenario)
    finally:
        dist.destroy_process_group()


_WORLD_SIZE = 2
# The scenarios the tests below read; they run together in one spawn of two ranks.
_SCENARIOS: list[dict[str, Any]] = [
    {
        "edge_dir": "out",
        "homogeneous": False,
        "contiguous": False,
        "chunk": None,
        "node_types": [USER, STORY],
    },
    {
        "edge_dir": "in",
        "homogeneous": False,
        "contiguous": False,
        "chunk": None,
        "node_types": [USER, STORY],
    },
    {
        "edge_dir": "out",
        "homogeneous": True,
        "contiguous": False,
        "chunk": None,
        "node_types": [DEFAULT_HOMOGENEOUS_NODE_TYPE],
    },
    {
        "edge_dir": "in",
        "homogeneous": True,
        "contiguous": False,
        "chunk": None,
        "node_types": [DEFAULT_HOMOGENEOUS_NODE_TYPE],
    },
    {
        "edge_dir": "out",
        "homogeneous": False,
        "contiguous": False,
        "chunk": 3,
        "node_types": [USER, STORY],
    },
    {
        "edge_dir": "out",
        "homogeneous": False,
        "contiguous": True,
        "chunk": None,
        "node_types": [STORY],
    },
    {
        "edge_dir": "out",
        "homogeneous": False,
        "contiguous": False,
        "chunk": None,
        "node_types": [STORY],
    },
]
_RESULTS: dict[tuple[int, int], dict[NodeType, tuple[torch.Tensor, bool]]] = {}
_SPAWN_ERROR: list[BaseException] = []


def _run_in_degree(
    edge_dir: Literal["in", "out"] = "out",
    homogeneous: bool = False,
    contiguous: bool = False,
    chunk: Optional[int] = None,
    node_types: Optional[list[NodeType]] = None,
) -> dict[int, dict[NodeType, tuple[torch.Tensor, bool]]]:
    """The global in-degree of a scenario, computed on two gloo ranks that hold different partitions."""
    if node_types is None:
        node_types = [DEFAULT_HOMOGENEOUS_NODE_TYPE] if homogeneous else [USER, STORY]
    wanted = {
        "edge_dir": edge_dir,
        "homogeneous": homogeneous,
        "contiguous": contiguous,
        "chunk": chunk,
        "node_types": node_types,
    }
    if _SPAWN_ERROR:
        raise _SPAWN_ERROR[0]
    if not _RESULTS:
        try:
            with mp.Manager() as manager:
                results = manager.dict()
                mp.spawn(
                    fn=_in_degree_worker,
                    args=(
                        _WORLD_SIZE,
                        get_process_group_init_method(),
                        _SCENARIOS,
                        results,
                    ),
                    nprocs=_WORLD_SIZE,
                )
                _RESULTS.update(dict(results))
        except Exception as error:
            _SPAWN_ERROR.append(error)
            raise
    index = _SCENARIOS.index(wanted)
    return {rank: _RESULTS[(rank, index)] for rank in range(_WORLD_SIZE)}


class TestGlobalInDegree(TestCase):
    """Tests for the global in-degree of requested node types, over ranks that hold different partitions."""

    @parameterized.expand([param("out"), param("in")])
    def test_heterogeneous_in_degree_matches_brute_force(self, edge_dir):
        results = _run_in_degree(edge_dir=edge_dir)
        for rank_result in results.values():
            self.assertEqual(set(rank_result.keys()), {USER, STORY})
            for node_type in (USER, STORY):
                expected = _brute_force_in_degree(
                    _IN_DEGREE_EDGE_INDICES,
                    node_type,
                    _IN_DEGREE_NUM_NODES[node_type],
                    edge_dir,
                )
                tensor, _ = rank_result[node_type]
                self.assertEqual(tensor.dtype, torch.int32)
                self.assert_tensor_equality(tensor, expected)

    @parameterized.expand([param("out"), param("in")])
    def test_homogeneous_in_degree_matches_brute_force(self, edge_dir):
        results = _run_in_degree(homogeneous=True, edge_dir=edge_dir)
        # "out" counts the destinations of the edges, "in" their sources.
        far_ids = _HOMOGENEOUS_EDGE_INDEX[1 if edge_dir == "out" else 0]
        expected = torch.zeros(5, dtype=torch.int32)
        for node in far_ids.tolist():
            expected[node] += 1
        for rank_result in results.values():
            self.assertEqual(set(rank_result.keys()), {DEFAULT_HOMOGENEOUS_NODE_TYPE})
            self.assert_tensor_equality(
                rank_result[DEFAULT_HOMOGENEOUS_NODE_TYPE][0], expected
            )

    def test_many_chunks_match_one_chunk(self):
        one_chunk = _run_in_degree()
        many_chunks = _run_in_degree(chunk=3)
        for rank, rank_result in many_chunks.items():
            for node_type, (tensor, _) in rank_result.items():
                self.assert_tensor_equality(tensor, one_chunk[rank][node_type][0])

    def test_two_ranks_on_one_host_are_not_divided(self):
        # Both ranks run on 127.0.0.1 and hold disjoint blocks of the edges: the result is the plain sum.
        results = _run_in_degree(contiguous=True, node_types=[STORY])
        # Stories named by the edges are [0, 0, 0, 1, 2, 2, 3, 0] (the label edges are not counted).
        expected = torch.tensor([4, 1, 2, 1], dtype=torch.int32)
        for rank_result in results.values():
            self.assert_tensor_equality(rank_result[STORY][0], expected)

    def test_unrequested_types_are_absent(self):
        results = _run_in_degree(node_types=[STORY])
        for rank_result in results.values():
            self.assertEqual(set(rank_result.keys()), {STORY})

    def test_result_is_not_in_shared_memory(self):
        results = _run_in_degree()
        for rank_result in results.values():
            for _, is_shared in rank_result.values():
                self.assertFalse(is_shared)

    def test_unknown_type_raises(self):
        dataset = create_heterogeneous_dataset(edge_indices=_IN_DEGREE_EDGE_INDICES)
        assert dataset.graph is not None
        with self.assertRaises(ValueError):
            compute_global_in_degree(
                dataset.graph, "out", [USER, NodeType("missing")], _IN_DEGREE_NUM_NODES
            )

    def test_heterogeneous_topology_without_indices_raises(self):
        graph = {USER_TO_STORY: Mock(topo=Mock(indices=None))}
        with self.assertRaises(ValueError):
            compute_global_in_degree(graph, "out", [STORY], {STORY: 4})

    def test_homogeneous_graph_rejects_other_types(self):
        dataset = create_homogeneous_dataset(edge_index=_HOMOGENEOUS_EDGE_INDEX)
        assert dataset.graph is not None
        with self.assertRaises(ValueError):
            compute_global_in_degree(dataset.graph, "out", [USER], {USER: 5})

    def test_in_degree_bytes(self):
        self.assertEqual(
            in_degree_bytes(_IN_DEGREE_NUM_NODES, [USER, STORY]),
            4 * 10 + 20 * degree._IN_DEGREE_CHUNK,
        )


if __name__ == "__main__":
    absltest.main()
