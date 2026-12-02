from collections import defaultdict
from typing import Literal, Optional, Union, cast

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import shutdown_rpc
from graphlearn_torch.utils import reverse_edge_type
from parameterized import param, parameterized
from torch_geometric.data import Data, HeteroData

from gigl.distributed.dist_ablp_neighborloader import DistABLPLoader
from gigl.distributed.dist_dataset import DistDataset
from gigl.src.common.types.graph_data import EdgeType, NodeType, Relation
from gigl.types.graph import (
    DEFAULT_HOMOGENEOUS_EDGE_TYPE,
    DEFAULT_HOMOGENEOUS_NODE_TYPE,
    FeaturePartitionData,
    FeatureQuantizationMetadata,
    GraphPartitionData,
    LoadedGraphTensors,
    PartitionOutput,
    message_passing_to_negative_label,
    message_passing_to_positive_label,
    to_heterogeneous_node,
)
from tests.test_assets.distributed.utils import (
    Check,
    assert_tensor_equality,
    create_test_process_group,
)
from tests.test_assets.test_case import TestCase

_POSITIVE_EDGE_TYPE = message_passing_to_positive_label(DEFAULT_HOMOGENEOUS_EDGE_TYPE)
_NEGATIVE_EDGE_TYPE = message_passing_to_negative_label(DEFAULT_HOMOGENEOUS_EDGE_TYPE)

_A = NodeType("a")
_B = NodeType("b")
_C = NodeType("c")
_TO = Relation("to")
_LINK = Relation("link")
_A_TO_B = EdgeType(_A, _TO, _B)
_A_TO_C = EdgeType(_A, _TO, _C)
_A_LINK_B = EdgeType(_A, _LINK, _B)
_B_TO_A = EdgeType(_B, _TO, _A)
_C_TO_A = EdgeType(_C, _TO, _A)


# GLT requires subclasses of DistNeighborLoader to be run in a separate process. Otherwise, we may run into segmentation fault
# or other memory issues. Calling these functions in separate proceses also allows us to use shutdown_rpc() to ensure cleanup of
# ports, providing stronger guarantees of isolation between tests.


# We require each of these functions to accept local_rank as the first argument since we use mp.spawn with `nprocs=1`


def _assert_labels(
    anchor_nodes: torch.Tensor,
    supervision_nodes: torch.Tensor,
    y: dict[int, torch.Tensor],
    expected: dict[int, torch.Tensor],
):
    """
    Asserts that the given labels (y) match the expected labels (expected).
    The labels are in the *local* node space, but the expected labels are in the *global* node space.
    E.g expected_positive_labels = {10: torch.tensor([15])}
    But datum.y_positive = {0: torch.tensor([1])}
    So we need to convert, using `node`, the nodes in a batch.
    The local IDs are the index of a node in `node`, and the global IDs are the values of `node`.
    For example:
    node = torch.tensor([10, 11])
    y = {0: torch.tensor([1])}
    # y in global space is {10: torch.tensor([11])}
    expected = {10: torch.tensor([11])}
    _assert_labels(node, y, expected)

    Args:
        anchor_nodes (torch.Tensor): Tensor of nodes in the graph with the same type as the anchor node,
            shape [N] where N is the number of nodes in the batch with this node type
        supervision_nodes (torch.Tensor): Tensor of nodes in the graph with the same type as the supervision node,
            shape [M] where M is the number of nodes in the batch with this node type
        y (dict[int, torch.Tensor]): The labels in the local node space.
            The tensors are of shape [X], where X is the number of labels for the current anchor node.
        expected (dict[int, torch.Tensor]): The labels in the global node space.
            The tensors are of shape [X], where X is the number of labels for the current anchor node.
    Raises if:
    - The keys in `y` do not match the keys in `expected`
    - The values in `y` do not match the values in `expected`
    """
    supplied_global_nodes = anchor_nodes[list(y.keys())]
    assert set(supplied_global_nodes.tolist()) == set(expected.keys()), (
        f"Expected keys {expected.keys()} != {supplied_global_nodes.tolist()}"
    )
    for local_anchor in y:
        global_id = int(anchor_nodes[local_anchor].item())
        global_nodes = supervision_nodes[y[local_anchor]]
        expected_nodes = expected[global_id]
        assert_tensor_equality(global_nodes, expected_nodes, dim=0)


def _check_distributed_ablp_neighbor_loader(
    dataset: DistDataset,
    expected_node: torch.Tensor,
    expected_srcs: torch.Tensor,
    expected_dsts: torch.Tensor,
    expected_positive_labels: dict[int, torch.Tensor],
    expected_negative_labels: Optional[dict[int, torch.Tensor]],
):
    input_nodes = torch.tensor([10, 15])
    batch_size = 2

    loader = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[2, 2],
        input_nodes=input_nodes,
        batch_size=batch_size,
        pin_memory_device=torch.device("cpu"),
    )

    count = 0
    for datum in loader:
        assert isinstance(datum, Data)
        count += 1

    assert count == 1
    dsts, srcs, *_ = datum.coo()
    assert_tensor_equality(
        datum.node,
        expected_node,
        dim=0,
    )
    _assert_labels(datum.node, datum.node, datum.y_positive, expected_positive_labels)
    if expected_negative_labels is not None:
        # Pass is `datum.node` twice as this a homogenous object
        # and the anchor and supervision nodes are the same type.
        _assert_labels(
            datum.node, datum.node, datum.y_negative, expected_negative_labels
        )
    else:
        assert not hasattr(datum, "y_negative")
    dsts, srcs, *_ = datum.coo()
    assert_tensor_equality(datum.node[srcs], expected_srcs)
    assert_tensor_equality(datum.node[dsts], expected_dsts)

    # Check that the batch and batch_size attributes of the class are correct
    assert_tensor_equality(datum.batch, input_nodes)
    assert datum.batch_size == batch_size

    # GLT cannot re-init rpc after shutdown_rpc(), so only the loader is shut down here.
    loader.shutdown()


def _run_quantized_homogeneous_ablp_loader(
    _: int,
    dataset: DistDataset,
    expected_edge_features: dict[tuple[int, int], torch.Tensor],
) -> None:
    """Assert homogeneous ABLP materializes partial packed features."""
    create_test_process_group()
    loader = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[2],
        input_nodes=torch.tensor([0]),
        batch_size=1,
        pin_memory_device=torch.device("cpu"),
    )

    expected_features = torch.tensor(
        [[0.0, 10.0, 3.0, 20.0], [2.0, 30.0, 1.0, 40.0], [1.0, 50.0, 2.0, 60.0]]
    )
    batch_count = 0
    for batch in loader:
        assert isinstance(batch, Data)
        assert_tensor_equality(batch.x, expected_features[batch.node])
        for local_edge_index, edge_feature in zip(batch.edge_index.T, batch.edge_attr):
            source, destination = batch.node[local_edge_index]
            # Outward sampling reverses the batch edge for message passing while
            # preserving the original edge's feature payload.
            assert_tensor_equality(
                edge_feature,
                expected_edge_features[(destination.item(), source.item())],
            )
        assert _global_pair_set(batch.node, batch.node, batch.y_positive) == [(0, 1)]
        assert _global_pair_set(batch.node, batch.node, batch.y_negative) == [(0, 2)]
        batch_count += 1

    assert batch_count == 1
    shutdown_rpc()


def _check_distributed_ablp_neighbor_loader_multiple_supervision_edge_types(
    input_nodes: tuple[NodeType, torch.Tensor],
    dataset: DistDataset,
    supervision_edge_types: list[EdgeType],
    expected_node: dict[NodeType, torch.Tensor],
    expected_batch: dict[NodeType, torch.Tensor],
    expected_edges: dict[EdgeType, tuple[torch.Tensor, torch.Tensor]],
    expected_positive_labels: dict[EdgeType, dict[int, torch.Tensor]],
    expected_negative_labels: Optional[dict[EdgeType, dict[int, torch.Tensor]]],
):
    batch_size = 1

    loader = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[2, 2],
        input_nodes=input_nodes,
        batch_size=batch_size,
        pin_memory_device=torch.device("cpu"),
        supervision_edge_type=supervision_edge_types,
    )

    count = 0
    for datum in loader:
        assert isinstance(datum, HeteroData)
        count += 1

    assert count == 1
    assert set(datum.node_types) == set(expected_node.keys())
    for node_type in datum.node_types:
        assert_tensor_equality(
            datum[node_type].node,
            expected_node[node_type],
            dim=0,
        )
    assert hasattr(datum, "y_positive")
    assert set(datum.y_positive.keys()) == set(expected_positive_labels.keys()), (
        f"{datum.y_positive.keys()} != {expected_positive_labels.keys()}"
    )
    anchor_index = 0
    supervision_index = 2
    for edge_type in datum.y_positive.keys():
        _assert_labels(
            anchor_nodes=datum[edge_type[anchor_index]].node,
            supervision_nodes=datum[edge_type[supervision_index]].node,
            y=datum.y_positive[edge_type],
            expected=expected_positive_labels[edge_type],
        )
    if expected_negative_labels is not None:
        _assert_labels(
            anchor_nodes=datum[edge_type[anchor_index]].node,
            supervision_nodes=datum[edge_type[supervision_index]].node,
            y=datum.y_negative[edge_type],
            expected=expected_negative_labels[edge_type],
        )
    else:
        assert not hasattr(datum, "y_negative")

    # Reverse as the dataset edge dir is "out" so GLT reverses under the hood.
    if dataset.edge_dir == "out":
        expected_edges = {
            reverse_edge_type(edge_type): edges
            for edge_type, edges in expected_edges.items()
        }
    dsts, srcs, *_ = datum.coo()
    assert set(expected_edges.keys()) == set(dsts.keys()), (
        f"{expected_edges.keys()} != {dsts.keys()}"
    )
    assert set(expected_edges.keys()) == set(srcs.keys()), (
        f"{expected_edges.keys()} != {srcs.keys()}"
    )
    for edge_type in expected_edges.keys():
        assert_tensor_equality(
            datum[edge_type[0]].node[dsts[edge_type]],
            expected_edges[edge_type][1],
            dim=0,
        )
        assert_tensor_equality(
            datum[edge_type[2]].node[srcs[edge_type]],
            expected_edges[edge_type][0],
            dim=0,
        )

    # Check that the batch and batch_size attributes of the class are correct
    assert set(datum.node_types) == set(expected_node.keys())
    for node_type in datum.node_types:
        assert_tensor_equality(
            datum[node_type].node,
            expected_node[node_type],
            dim=0,
        )
    assert set(datum.node_types) == set(expected_batch.keys())
    for node_type in datum.node_types:
        if expected_batch[node_type] is not None:
            assert_tensor_equality(
                datum[node_type].batch,
                expected_batch[node_type],
                dim=0,
            )
        else:
            assert not hasattr(datum[node_type], "batch")

    # GLT cannot re-init rpc after shutdown_rpc(), so only the loader is shut down here.
    loader.shutdown()


def _global_pair_set(
    anchor_node: torch.Tensor,
    label_node: torch.Tensor,
    label_dict: dict[int, torch.Tensor],
) -> list[tuple[int, int]]:
    """Convert a label dictionary to sorted global-id pairs.

    Anchors and labels are looked up in separate node maps so this works for
    heterogeneous graphs, where the two live in different node stores. Pass the
    same tensor twice for a homogeneous graph.
    """
    pairs: list[tuple[int, int]] = []
    for local_anchor, local_labels in label_dict.items():
        global_anchor = int(anchor_node[local_anchor].item())
        for local_label in local_labels.tolist():
            pairs.append((global_anchor, int(label_node[local_label].item())))
    return sorted(pairs)


def _global_pair_set_from_edge_index(
    anchor_node: torch.Tensor,
    label_node: torch.Tensor,
    label_edge_index: torch.Tensor,
) -> list[tuple[int, int]]:
    """Convert a label edge index to sorted global-id pairs.

    Takes separate anchor and label node maps for the same reason as
    :func:`_global_pair_set`.
    """
    return sorted(
        (
            int(anchor_node[local_anchor].item()),
            int(label_node[local_label].item()),
        )
        for local_anchor, local_label in label_edge_index.t().tolist()
    )


def _collect_homogeneous_labels(
    use_label_edge_index_output: bool,
    dataset: DistDataset,
    input_nodes: torch.Tensor,
    batch_size: int,
    has_negatives: bool,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Run one loader format and return its sorted global-id label pairs."""
    loader = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[2, 2],
        input_nodes=input_nodes,
        batch_size=batch_size,
        pin_memory_device=torch.device("cpu"),
        use_label_edge_index_output=use_label_edge_index_output,
    )
    positive_pairs: list[tuple[int, int]] = []
    negative_pairs: list[tuple[int, int]] = []
    for datum in loader:
        assert isinstance(datum, Data)
        node = datum.node
        if use_label_edge_index_output:
            assert isinstance(datum.y_positive, torch.Tensor)
            assert datum.y_positive.size(0) == 2
            positive_pairs.extend(
                _global_pair_set_from_edge_index(node, node, datum.y_positive)
            )
        else:
            positive_pairs.extend(_global_pair_set(node, node, datum.y_positive))
        if has_negatives:
            if use_label_edge_index_output:
                assert isinstance(datum.y_negative, torch.Tensor)
                assert datum.y_negative.size(0) == 2
                negative_pairs.extend(
                    _global_pair_set_from_edge_index(node, node, datum.y_negative)
                )
            else:
                negative_pairs.extend(_global_pair_set(node, node, datum.y_negative))
        else:
            assert not hasattr(datum, "y_negative"), (
                f"expected no negatives, got {getattr(datum, 'y_negative', None)}"
            )
    # GLT cannot re-init rpc after shutdown_rpc(), so only the loader is shut down here.
    loader.shutdown()
    return sorted(positive_pairs), sorted(negative_pairs)


def _check_edge_index_matches_dict_homogeneous(
    dataset: DistDataset,
    input_nodes: torch.Tensor,
    batch_size: int,
    has_negatives: bool,
) -> None:
    """Runs the dict loader then the edge index loader and compares their pairs."""
    results = {}
    for use_label_edge_index_output in (False, True):
        results[use_label_edge_index_output] = _collect_homogeneous_labels(
            use_label_edge_index_output, dataset, input_nodes, batch_size, has_negatives
        )
    assert results[False][0] == results[True][0], (
        f"{results[False][0]} != {results[True][0]}"
    )
    assert results[False][1] == results[True][1], (
        f"{results[False][1]} != {results[True][1]}"
    )


def _edge_type_key(edge_type: EdgeType) -> tuple[str, ...]:
    """Canonical dict key for an edge type.

    Label edge types reach collation as plain tuples on some paths and as
    ``EdgeType`` on others, and the two stringify differently (``"('a', 'to',
    'b')"`` vs ``'a-to-b'``). Normalizing to plain strings keeps keys comparable
    across the process boundary regardless of which arrives.
    """
    return tuple(str(part) for part in edge_type)


def _accumulate_heterogeneous_pairs(
    data: HeteroData,
    labels_by_edge_type: dict[EdgeType, Union[torch.Tensor, dict[int, torch.Tensor]]],
    use_label_edge_index_output: bool,
    into: dict[tuple[str, ...], list[tuple[int, int]]],
) -> None:
    """Accumulate one batch's labels as global (anchor, label) id pairs.

    Anchors and supervision nodes are resolved through the node maps of the edge
    type's src and dst stores respectively, so a label remapped against the wrong
    node type surfaces as a wrong global id rather than passing silently.
    """
    anchor_index = 0
    supervision_index = 2
    for edge_type, labels in labels_by_edge_type.items():
        anchor_node = data[edge_type[anchor_index]].node
        label_node = data[edge_type[supervision_index]].node
        if use_label_edge_index_output:
            assert isinstance(labels, torch.Tensor), f"{edge_type}: {type(labels)}"
            assert labels.size(0) == 2
            pairs = _global_pair_set_from_edge_index(anchor_node, label_node, labels)
        else:
            assert not isinstance(labels, torch.Tensor), f"{edge_type}: {type(labels)}"
            pairs = _global_pair_set(anchor_node, label_node, labels)
        into[_edge_type_key(edge_type)].extend(pairs)


def _collect_heterogeneous_labels(
    use_label_edge_index_output: bool,
    dataset: DistDataset,
    input_nodes: tuple[NodeType, torch.Tensor],
    supervision_edge_types: list[EdgeType],
    batch_size: int,
) -> tuple[
    dict[tuple[str, ...], list[tuple[int, int]]],
    dict[tuple[str, ...], list[tuple[int, int]]],
]:
    """Run one loader format on a heterogeneous graph and return its label pairs.

    Results are keyed by ``_edge_type_key(edge_type)``.
    """
    loader = DistABLPLoader(
        dataset=dataset,
        num_neighbors=[2, 2],
        input_nodes=input_nodes,
        batch_size=batch_size,
        pin_memory_device=torch.device("cpu"),
        supervision_edge_type=supervision_edge_types,
        use_label_edge_index_output=use_label_edge_index_output,
    )
    positive_pairs: dict[tuple[str, ...], list[tuple[int, int]]] = defaultdict(list)
    negative_pairs: dict[tuple[str, ...], list[tuple[int, int]]] = defaultdict(list)
    for datum in loader:
        assert isinstance(datum, HeteroData)
        # Several supervision edge types keep y_positive / y_negative in their
        # dict-of-edge-type form rather than collapsing to a bare value.
        _accumulate_heterogeneous_pairs(
            datum, datum.y_positive, use_label_edge_index_output, positive_pairs
        )
        _accumulate_heterogeneous_pairs(
            datum, datum.y_negative, use_label_edge_index_output, negative_pairs
        )
    # GLT cannot re-init rpc after shutdown_rpc(), so only the loader is shut down here.
    loader.shutdown()
    return (
        {edge_type: sorted(pairs) for edge_type, pairs in positive_pairs.items()},
        {edge_type: sorted(pairs) for edge_type, pairs in negative_pairs.items()},
    )


def _check_edge_index_matches_dict_heterogeneous(
    dataset: DistDataset,
    input_nodes: tuple[NodeType, torch.Tensor],
    supervision_edge_types: list[EdgeType],
    batch_size: int,
    expected_positive_pairs: dict[tuple[str, ...], list[tuple[int, int]]],
    expected_negative_pairs: dict[tuple[str, ...], list[tuple[int, int]]],
) -> None:
    """Runs the dict loader then the edge index loader and compares their pairs."""
    results = {}
    for use_label_edge_index_output in (False, True):
        results[use_label_edge_index_output] = _collect_heterogeneous_labels(
            use_label_edge_index_output,
            dataset,
            input_nodes,
            supervision_edge_types,
            batch_size,
        )
    # Both formats resolve to the same global ids...
    assert results[False][0] == results[True][0], (
        f"{results[False][0]} != {results[True][0]}"
    )
    assert results[False][1] == results[True][1], (
        f"{results[False][1]} != {results[True][1]}"
    )
    # ...and did so over labels that actually exist, so equality above cannot
    # hold vacuously.
    assert results[True][0] == expected_positive_pairs, results[True][0]
    assert results[True][1] == expected_negative_pairs, results[True][1]


class DistABLPLoaderTest(TestCase):
    def tearDown(self):
        if torch.distributed.is_initialized():
            print("Destroying process group")
            # Ensure the process group is destroyed after each test
            # to avoid interference with subsequent tests
            torch.distributed.destroy_process_group()
        super().tearDown()

    def _build_ablp_dataloader_case(
        self,
        labeled_edges,
        expected_node,
        expected_srcs,
        expected_dsts,
        expected_positive_labels,
        expected_negative_labels,
        max_labels_per_anchor_node,
    ):
        # Graph looks like https://is.gd/w2oEVp:
        # Message passing
        # 10 -> {11, 12}
        # 11 -> {13, 17}
        # 15 -> {13, 14}
        # 16 -> {12, 14}
        # Positive labels
        # 10 -> 15
        # 15 -> 16
        # Negative labels
        # 10 -> {13, 16}
        # 11 -> 14

        edge_index = {
            DEFAULT_HOMOGENEOUS_EDGE_TYPE: torch.tensor(
                [
                    [10, 10, 11, 11, 15, 15, 16, 16],
                    [11, 12, 13, 17, 13, 14, 12, 14],
                ]
            ),
        }
        edge_index.update(labeled_edges)

        partition_output = PartitionOutput(
            node_partition_book=to_heterogeneous_node(
                torch.zeros(18, dtype=torch.int64)
            ),
            edge_partition_book={
                e_type: torch.zeros(int(e_idx.max().item() + 1), dtype=torch.int64)
                for e_type, e_idx in edge_index.items()
            },
            partitioned_edge_index={
                etype: GraphPartitionData(
                    edge_index=idx, edge_ids=torch.arange(idx.size(1))
                )
                for etype, idx in edge_index.items()
            },
            partitioned_edge_features=None,
            partitioned_node_features=None,
            partitioned_negative_labels=None,
            partitioned_positive_labels=None,
            partitioned_node_labels=None,
        )
        dataset = DistDataset(
            rank=0,
            world_size=1,
            edge_dir="out",
            max_labels_per_anchor_node=max_labels_per_anchor_node,
        )
        dataset.build(partition_output=partition_output)

        return (
            dataset,
            expected_node,
            expected_srcs,
            expected_dsts,
            expected_positive_labels,
            expected_negative_labels,
        )

    def test_ablp_dataloader(self) -> None:
        checks: list[Check] = [
            (
                "Positive and Negative edges",
                _check_distributed_ablp_neighbor_loader,
                self._build_ablp_dataloader_case(
                    labeled_edges={
                        _POSITIVE_EDGE_TYPE: torch.tensor([[10, 15], [15, 16]]),
                        _NEGATIVE_EDGE_TYPE: torch.tensor(
                            [[10, 10, 11, 15], [13, 16, 14, 17]]
                        ),
                    },
                    expected_node=torch.tensor([10, 11, 12, 13, 14, 15, 16, 17]),
                    expected_srcs=torch.tensor([10, 10, 15, 15, 16, 16, 11, 11]),
                    expected_dsts=torch.tensor([11, 12, 13, 14, 12, 14, 13, 17]),
                    expected_positive_labels={
                        10: torch.tensor([15]),
                        15: torch.tensor([16]),
                    },
                    expected_negative_labels={
                        10: torch.tensor([13, 16]),
                        15: torch.tensor([17]),
                    },
                    max_labels_per_anchor_node=None,
                ),
            ),
            (
                "Positive edges",
                _check_distributed_ablp_neighbor_loader,
                self._build_ablp_dataloader_case(
                    labeled_edges={
                        _POSITIVE_EDGE_TYPE: torch.tensor([[10, 15], [15, 16]])
                    },
                    expected_node=torch.tensor([10, 11, 12, 13, 14, 15, 16, 17]),
                    expected_srcs=torch.tensor([10, 10, 15, 15, 16, 16, 11, 11]),
                    expected_dsts=torch.tensor([11, 12, 13, 14, 12, 14, 13, 17]),
                    expected_positive_labels={
                        10: torch.tensor([15]),
                        15: torch.tensor([16]),
                    },
                    expected_negative_labels=None,
                    max_labels_per_anchor_node=None,
                ),
            ),
            (
                "Positive and Negative edges with label cap",
                _check_distributed_ablp_neighbor_loader,
                self._build_ablp_dataloader_case(
                    labeled_edges={
                        _POSITIVE_EDGE_TYPE: torch.tensor([[10, 15], [15, 16]]),
                        _NEGATIVE_EDGE_TYPE: torch.tensor(
                            [[10, 10, 11, 15], [13, 16, 14, 17]]
                        ),
                    },
                    expected_node=torch.tensor([10, 11, 12, 13, 14, 15, 16, 17]),
                    expected_srcs=torch.tensor([10, 10, 15, 15, 16, 16, 11, 11]),
                    expected_dsts=torch.tensor([11, 12, 13, 14, 12, 14, 13, 17]),
                    expected_positive_labels={
                        10: torch.tensor([15]),
                        15: torch.tensor([16]),
                    },
                    expected_negative_labels={
                        10: torch.tensor([13]),
                        15: torch.tensor([17]),
                    },
                    max_labels_per_anchor_node=1,
                ),
            ),
        ]
        self.run_checks_in_one_process(checks)

    def test_homogeneous_ablp_materializes_packed_features(self) -> None:
        """Scalar metadata supports quantized homogeneous ABLP batches."""
        loaded_graph_tensors = LoadedGraphTensors(
            node_ids=torch.arange(3),
            node_features=torch.tensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]),
            # High-order 2-bit codes unpack to [0, 3], [2, 1], and [1, 2].
            node_packed_features=torch.tensor([[48], [144], [96]], dtype=torch.uint8),
            node_labels=None,
            edge_index=torch.tensor([[0, 1], [1, 0]]),
            edge_features=None,
            edge_packed_features=torch.tensor([[48], [144]], dtype=torch.uint8),
            positive_label=torch.tensor([[0], [1]]),
            negative_label=torch.tensor([[0], [2]]),
        )
        quantization_metadata = FeatureQuantizationMetadata(
            bits=2,
            feature_dim=4,
            quantized_feature_indices=(0, 2),
            clip_min=0.0,
            clip_max=3.0,
        )

        loaded_graph_tensors.treat_labels_as_edges(edge_dir="out")

        assert isinstance(loaded_graph_tensors.edge_index, dict)
        assert isinstance(loaded_graph_tensors.node_features, dict)
        assert isinstance(loaded_graph_tensors.node_packed_features, dict)
        assert isinstance(loaded_graph_tensors.edge_packed_features, dict)
        edge_index = cast(dict[EdgeType, torch.Tensor], loaded_graph_tensors.edge_index)
        node_features = cast(
            dict[NodeType, torch.Tensor], loaded_graph_tensors.node_features
        )
        node_packed_features = cast(
            dict[NodeType, torch.Tensor], loaded_graph_tensors.node_packed_features
        )
        edge_packed_features = cast(
            dict[EdgeType, torch.Tensor], loaded_graph_tensors.edge_packed_features
        )
        partition_output = PartitionOutput(
            node_partition_book={
                DEFAULT_HOMOGENEOUS_NODE_TYPE: torch.zeros(3, dtype=torch.int64)
            },
            edge_partition_book={
                edge_type: torch.zeros(3, dtype=torch.int64) for edge_type in edge_index
            },
            partitioned_edge_index={
                edge_type: GraphPartitionData(
                    edge_tensor, torch.arange(edge_tensor.size(1))
                )
                for edge_type, edge_tensor in edge_index.items()
            },
            partitioned_node_features={
                DEFAULT_HOMOGENEOUS_NODE_TYPE: FeaturePartitionData(
                    feats=node_features[DEFAULT_HOMOGENEOUS_NODE_TYPE],
                    ids=torch.arange(3),
                )
            },
            partitioned_node_packed_features={
                DEFAULT_HOMOGENEOUS_NODE_TYPE: FeaturePartitionData(
                    feats=node_packed_features[DEFAULT_HOMOGENEOUS_NODE_TYPE],
                    ids=torch.arange(3),
                )
            },
            partitioned_edge_packed_features={
                DEFAULT_HOMOGENEOUS_EDGE_TYPE: FeaturePartitionData(
                    feats=edge_packed_features[DEFAULT_HOMOGENEOUS_EDGE_TYPE],
                    ids=torch.arange(2),
                )
            },
            partitioned_edge_features=None,
            partitioned_negative_labels=None,
            partitioned_positive_labels=None,
            partitioned_node_labels=None,
        )
        dataset = DistDataset(
            rank=0,
            world_size=1,
            edge_dir="out",
            node_quantization_metadata=quantization_metadata,
            edge_quantization_metadata=FeatureQuantizationMetadata(
                bits=2,
                feature_dim=2,
                quantized_feature_indices=(0, 1),
                clip_min=0.0,
                clip_max=3.0,
            ),
        )
        dataset.build(partition_output=partition_output)

        # The two packed edge bytes decode to [0, 3] for edge 0 -> 1 and
        # [2, 1] for edge 1 -> 0.
        expected_edge_features = {
            (0, 1): torch.tensor([0.0, 3.0]),
            (1, 0): torch.tensor([2.0, 1.0]),
        }
        mp.spawn(
            fn=_run_quantized_homogeneous_ablp_loader,
            args=(dataset, expected_edge_features),
        )

    def _build_edge_index_case(
        self, labeled_edges, input_nodes, batch_size, has_negatives
    ):
        """Both output formats contain the same global anchor-label pairs."""
        edge_index = {
            DEFAULT_HOMOGENEOUS_EDGE_TYPE: torch.tensor(
                [[10, 10, 11, 11, 15, 15, 16, 16], [11, 12, 13, 17, 13, 14, 12, 14]]
            ),
        }
        edge_index.update(labeled_edges)
        partition_output = PartitionOutput(
            node_partition_book=to_heterogeneous_node(
                torch.zeros(18, dtype=torch.int64)
            ),
            edge_partition_book={
                e_type: torch.zeros(int(e_idx.max().item() + 1), dtype=torch.int64)
                for e_type, e_idx in edge_index.items()
            },
            partitioned_edge_index={
                etype: GraphPartitionData(
                    edge_index=idx, edge_ids=torch.arange(idx.size(1))
                )
                for etype, idx in edge_index.items()
            },
            partitioned_edge_features=None,
            partitioned_node_features=None,
            partitioned_negative_labels=None,
            partitioned_positive_labels=None,
            partitioned_node_labels=None,
        )
        dataset = DistDataset(rank=0, world_size=1, edge_dir="out")
        dataset.build(partition_output=partition_output)

        return (dataset, input_nodes, batch_size, has_negatives)

    def test_edge_index_output_matches_dict_output(self) -> None:
        checks: list[Check] = [
            (
                "positive and negative",
                _check_edge_index_matches_dict_homogeneous,
                self._build_edge_index_case(
                    labeled_edges={
                        _POSITIVE_EDGE_TYPE: torch.tensor([[10, 15], [15, 16]]),
                        _NEGATIVE_EDGE_TYPE: torch.tensor(
                            [[10, 10, 11, 15], [13, 16, 14, 17]]
                        ),
                    },
                    input_nodes=torch.tensor([10, 15]),
                    batch_size=2,
                    has_negatives=True,
                ),
            ),
            (
                "positive only",
                _check_edge_index_matches_dict_homogeneous,
                self._build_edge_index_case(
                    labeled_edges={
                        _POSITIVE_EDGE_TYPE: torch.tensor([[10, 15], [15, 16]])
                    },
                    input_nodes=torch.tensor([10, 15]),
                    batch_size=2,
                    has_negatives=False,
                ),
            ),
            # Anchor 11 has message-passing edges (11 -> {13, 17}) but is the
            # source of NO positive-label edge, so its positive-label row is
            # all-padding and y_positive[11] is a guaranteed-empty tensor. This
            # exercises the empty-anchor branch end-to-end for both outputs.
            (
                "guaranteed empty positive anchor",
                _check_edge_index_matches_dict_homogeneous,
                self._build_edge_index_case(
                    labeled_edges={
                        _POSITIVE_EDGE_TYPE: torch.tensor([[10, 15], [15, 16]]),
                        _NEGATIVE_EDGE_TYPE: torch.tensor(
                            [[10, 10, 11, 15], [13, 16, 14, 17]]
                        ),
                    },
                    input_nodes=torch.tensor([10, 11, 15]),
                    batch_size=3,
                    has_negatives=True,
                ),
            ),
        ]
        self.run_checks_in_one_process(checks)

    def _build_heterogeneous_edge_index_case(
        self,
        edge_dir: Literal["in", "out"],
        edge_index: dict[EdgeType, torch.Tensor],
    ):
        """Both output formats agree on a heterogeneous graph, for either edge_dir.

        Anchors are node type ``a``; supervision nodes are ``b`` and ``c``. Because
        the anchor and supervision node maps are distinct, a label remapped against
        the wrong node type yields a wrong global id here instead of going unnoticed.
        """
        nodes: dict[NodeType, list[torch.Tensor]] = defaultdict(list)
        for edge_type, edge_idx in edge_index.items():
            nodes[edge_type[0]].append(edge_idx[0])
            nodes[edge_type[2]].append(edge_idx[1])
        partition_output = PartitionOutput(
            node_partition_book={
                node_type: torch.zeros(
                    int(torch.cat(node_ids).max().item() + 1), dtype=torch.int64
                )
                for node_type, node_ids in nodes.items()
            },
            edge_partition_book={
                e_type: torch.zeros(int(e_idx.max().item() + 1), dtype=torch.int64)
                for e_type, e_idx in edge_index.items()
            },
            partitioned_edge_index={
                etype: GraphPartitionData(
                    edge_index=idx, edge_ids=torch.arange(idx.size(1))
                )
                for etype, idx in edge_index.items()
            },
            partitioned_edge_features=None,
            partitioned_node_features=None,
            partitioned_negative_labels=None,
            partitioned_positive_labels=None,
            partitioned_node_labels=None,
        )
        dataset = DistDataset(rank=0, world_size=1, edge_dir=edge_dir)
        dataset.build(partition_output=partition_output)

        return (
            dataset,
            (_A, torch.tensor([10])),
            [_A_TO_B, _A_TO_C],
            1,  # batch_size
            {
                _edge_type_key(_A_TO_B): [(10, 13), (10, 14)],
                _edge_type_key(_A_TO_C): [(10, 22), (10, 23)],
            },
            {
                _edge_type_key(_A_TO_B): [(10, 15), (10, 16)],
                _edge_type_key(_A_TO_C): [(10, 24), (10, 25)],
            },
        )

    def test_heterogeneous_edge_index_output_matches_dict_output(self) -> None:
        checks: list[Check] = [
            (
                "edge_dir=out",
                _check_edge_index_matches_dict_heterogeneous,
                self._build_heterogeneous_edge_index_case(
                    edge_dir="out",
                    edge_index={
                        _A_TO_B: torch.tensor([[10, 10], [11, 12]]),
                        message_passing_to_positive_label(_A_TO_B): torch.tensor(
                            [[10, 10], [13, 14]]
                        ),
                        message_passing_to_negative_label(_A_TO_B): torch.tensor(
                            [[10, 10], [15, 16]]
                        ),
                        _A_TO_C: torch.tensor([[10, 10], [20, 21]]),
                        message_passing_to_positive_label(_A_TO_C): torch.tensor(
                            [[10, 10], [22, 23]]
                        ),
                        message_passing_to_negative_label(_A_TO_C): torch.tensor(
                            [[10, 10], [24, 25]]
                        ),
                    },
                ),
            ),
            # edge_dir="in" stores the supervision edge types reversed, so their
            # dst node type is the anchor type rather than the supervision type,
            # while the label edge types reaching collation stay outward-facing.
            # A loader that resolves supervision nodes off the former instead of
            # the latter fails here and passes the edge_dir="out" case above.
            (
                "edge_dir=in",
                _check_edge_index_matches_dict_heterogeneous,
                self._build_heterogeneous_edge_index_case(
                    edge_dir="in",
                    edge_index={
                        _B_TO_A: torch.tensor([[11, 12], [10, 10]]),
                        message_passing_to_positive_label(_B_TO_A): torch.tensor(
                            [[13, 14], [10, 10]]
                        ),
                        message_passing_to_negative_label(_B_TO_A): torch.tensor(
                            [[15, 16], [10, 10]]
                        ),
                        _C_TO_A: torch.tensor([[20, 21], [10, 10]]),
                        message_passing_to_positive_label(_C_TO_A): torch.tensor(
                            [[22, 23], [10, 10]]
                        ),
                        message_passing_to_negative_label(_C_TO_A): torch.tensor(
                            [[24, 25], [10, 10]]
                        ),
                    },
                ),
            ),
        ]
        self.run_checks_in_one_process(checks)

    def _build_multiple_supervision_case(
        self,
        edge_dir: Literal["in", "out"],
        edge_index: dict[EdgeType, torch.Tensor],
        supervision_edge_types: list[EdgeType],
        expected_node: dict[NodeType, torch.Tensor],
        expected_batch: dict[NodeType, Optional[torch.Tensor]],
        expected_edges: dict[EdgeType, tuple[torch.Tensor, torch.Tensor]],
        expected_positive_labels: dict[EdgeType, dict[int, torch.Tensor]],
        expected_negative_labels: Optional[dict[EdgeType, dict[int, torch.Tensor]]],
    ):
        nodes: dict[NodeType, list[torch.Tensor]] = defaultdict(list)
        for edge_type, edge_idx in edge_index.items():
            nodes[edge_type[0]].append(edge_idx[0])
            nodes[edge_type[2]].append(edge_idx[1])
        partition_output = PartitionOutput(
            node_partition_book={
                node_type: torch.zeros(
                    int(torch.cat(node_ids).max().item() + 1), dtype=torch.int64
                )
                for node_type, node_ids in nodes.items()
            },
            edge_partition_book={
                e_type: torch.zeros(int(e_idx.max().item() + 1), dtype=torch.int64)
                for e_type, e_idx in edge_index.items()
            },
            partitioned_edge_index={
                etype: GraphPartitionData(
                    edge_index=idx, edge_ids=torch.arange(idx.size(1))
                )
                for etype, idx in edge_index.items()
            },
            partitioned_edge_features=None,
            partitioned_node_features=None,
            partitioned_negative_labels=None,
            partitioned_positive_labels=None,
            partitioned_node_labels=None,
        )
        dataset = DistDataset(rank=0, world_size=1, edge_dir=edge_dir)
        dataset.build(partition_output=partition_output)
        return (
            (NodeType("a"), torch.tensor([10])),  # input_nodes
            dataset,
            supervision_edge_types,
            expected_node,
            expected_batch,
            expected_edges,
            expected_positive_labels,
            expected_negative_labels,
        )

    def test_ablp_dataloder_multiple_supervision_edge_types(self) -> None:
        checks: list[Check] = [
            # https://is.gd/zG8xIn
            (
                "positive edges",
                _check_distributed_ablp_neighbor_loader_multiple_supervision_edge_types,
                self._build_multiple_supervision_case(
                    edge_dir="out",
                    edge_index={
                        _A_TO_B: torch.tensor([[10, 10], [11, 12]]),
                        message_passing_to_positive_label(_A_TO_B): torch.tensor(
                            [[10, 10], [13, 14]]
                        ),
                        _A_TO_C: torch.tensor([[10, 10], [20, 21]]),
                        message_passing_to_positive_label(_A_TO_C): torch.tensor(
                            [[10, 10], [22, 23]]
                        ),
                        # Add an edge that isn't a supervision edge type
                        _A_LINK_B: torch.tensor([[10, 10], [20, 21]]),
                    },
                    supervision_edge_types=[_A_TO_B, _A_TO_C],
                    expected_node={
                        _A: torch.tensor([10]),
                        _B: torch.tensor(
                            [
                                11,
                                12,
                                13,
                                14,
                                20,
                                21,
                            ]
                        ),
                        _C: torch.tensor(
                            [
                                20,
                                21,
                                22,
                                23,
                            ]
                        ),
                    },
                    expected_batch={
                        _A: torch.tensor([10]),
                        _B: None,
                        _C: None,
                    },
                    expected_edges={
                        _A_TO_B: (torch.tensor([10, 10]), torch.tensor([11, 12])),
                        _A_TO_C: (torch.tensor([10, 10]), torch.tensor([20, 21])),
                        _A_LINK_B: (torch.tensor([10, 10]), torch.tensor([20, 21])),
                    },
                    expected_positive_labels={
                        _A_TO_B: {10: torch.tensor([13, 14])},
                        _A_TO_C: {10: torch.tensor([22, 23])},
                    },
                    expected_negative_labels=None,
                ),
            ),
            # https://is.gd/nTVBll
            (
                "positive and negative edges",
                _check_distributed_ablp_neighbor_loader_multiple_supervision_edge_types,
                self._build_multiple_supervision_case(
                    edge_dir="out",
                    edge_index={
                        _A_TO_B: torch.tensor([[10, 10], [11, 12]]),
                        message_passing_to_positive_label(_A_TO_B): torch.tensor(
                            [[10, 10], [13, 14]]
                        ),
                        message_passing_to_negative_label(_A_TO_B): torch.tensor(
                            [[10, 10], [15, 16]]
                        ),
                        _A_TO_C: torch.tensor([[10, 10], [20, 21]]),
                        message_passing_to_positive_label(_A_TO_C): torch.tensor(
                            [[10, 10], [22, 23]]
                        ),
                        message_passing_to_negative_label(_A_TO_C): torch.tensor(
                            [[10, 10], [24, 25]]
                        ),
                    },
                    supervision_edge_types=[_A_TO_B, _A_TO_C],
                    expected_node={
                        _A: torch.tensor([10]),
                        _B: torch.tensor([11, 12, 13, 14, 15, 16]),
                        _C: torch.tensor([20, 21, 22, 23, 24, 25]),
                    },
                    expected_batch={
                        _A: torch.tensor([10]),
                        _B: None,
                        _C: None,
                    },
                    expected_edges={
                        _A_TO_B: (torch.tensor([10, 10]), torch.tensor([11, 12])),
                        _A_TO_C: (torch.tensor([10, 10]), torch.tensor([20, 21])),
                    },
                    expected_positive_labels={
                        _A_TO_B: {10: torch.tensor([13, 14])},
                        _A_TO_C: {10: torch.tensor([22, 23])},
                    },
                    expected_negative_labels={
                        _A_TO_B: {10: torch.tensor([15, 16])},
                        _A_TO_C: {10: torch.tensor([24, 25])},
                    },
                ),
            ),
            # https://is.gd/mO5cpW
            (
                "same nodes, different relation",
                _check_distributed_ablp_neighbor_loader_multiple_supervision_edge_types,
                self._build_multiple_supervision_case(
                    edge_dir="out",
                    edge_index={
                        _A_TO_B: torch.tensor([[10, 10], [11, 12]]),
                        message_passing_to_positive_label(_A_TO_B): torch.tensor(
                            [[10, 10], [13, 14]]
                        ),
                        _A_LINK_B: torch.tensor([[10, 10], [20, 21]]),
                        message_passing_to_positive_label(_A_LINK_B): torch.tensor(
                            [[10, 10], [22, 23]]
                        ),
                    },
                    supervision_edge_types=[_A_TO_B, _A_LINK_B],
                    expected_node={
                        _A: torch.tensor([10]),
                        _B: torch.tensor([11, 12, 13, 14, 20, 21, 22, 23]),
                    },
                    expected_batch={
                        _A: torch.tensor([10]),
                        _B: None,
                    },
                    expected_edges={
                        _A_TO_B: (torch.tensor([10, 10]), torch.tensor([11, 12])),
                        _A_LINK_B: (torch.tensor([10, 10]), torch.tensor([20, 21])),
                    },
                    expected_positive_labels={
                        _A_TO_B: {10: torch.tensor([13, 14])},
                        _A_LINK_B: {10: torch.tensor([22, 23])},
                    },
                    expected_negative_labels=None,
                ),
            ),
            # https://is.gd/oxDB6C
            (
                "positive edges, edge_dir=in",
                _check_distributed_ablp_neighbor_loader_multiple_supervision_edge_types,
                self._build_multiple_supervision_case(
                    edge_dir="in",
                    edge_index={
                        _B_TO_A: torch.tensor([[11, 12], [10, 10]]),
                        message_passing_to_positive_label(_B_TO_A): torch.tensor(
                            [[13, 14], [10, 10]]
                        ),
                        _C_TO_A: torch.tensor([[20, 21], [10, 10]]),
                        message_passing_to_positive_label(_C_TO_A): torch.tensor(
                            [[22, 23], [10, 10]]
                        ),
                    },
                    supervision_edge_types=[_A_TO_B, _A_TO_C],
                    expected_node={
                        _A: torch.tensor([10]),
                        _B: torch.tensor(
                            [
                                11,
                                12,
                                13,
                                14,
                            ]
                        ),
                        _C: torch.tensor(
                            [
                                20,
                                21,
                                22,
                                23,
                            ]
                        ),
                    },
                    expected_batch={
                        _A: torch.tensor([10]),
                        _B: None,
                        _C: None,
                    },
                    expected_edges={
                        _B_TO_A: (torch.tensor([10, 10]), torch.tensor([11, 12])),
                        _C_TO_A: (torch.tensor([10, 10]), torch.tensor([20, 21])),
                    },
                    expected_positive_labels={
                        _A_TO_B: {10: torch.tensor([13, 14])},
                        _A_TO_C: {10: torch.tensor([22, 23])},
                    },
                    expected_negative_labels=None,
                ),
            ),
        ]
        self.run_checks_in_one_process(checks)

    @parameterized.expand(
        [
            param(
                "Empty list of supervision edge types",
                expected_error=ValueError,
                expected_error_message="supervision_edge_type must be a non-empty list when providing multiple supervision edge types.",
                dataset=DistDataset(
                    rank=0,
                    world_size=1,
                    edge_dir="out",
                    graph_partition={},
                    node_partition_book={},
                ),
                num_neighbors=[2, 2],
                input_nodes=(NodeType("a"), torch.tensor([10])),
                supervision_edge_type=[],
            ),
            param(
                "Homogenous dataset",
                expected_error=ValueError,
                expected_error_message="The dataset must be heterogeneous for ABLP",
                dataset=DistDataset(rank=0, world_size=1, edge_dir="out"),
                num_neighbors=[2, 2],
                input_nodes=(NodeType("a"), torch.tensor([10])),
                supervision_edge_type=[_A_TO_B],
            ),
            param(
                "No supervision edge type, heterogenous sampling",
                expected_error=ValueError,
                expected_error_message="When using heterogeneous ABLP, you must provide supervision_edge_types",
                dataset=DistDataset(
                    rank=0,
                    world_size=1,
                    edge_dir="out",
                    graph_partition={},
                    node_partition_book={},
                ),
                num_neighbors=[2, 2],
                input_nodes=(NodeType("a"), torch.tensor([10])),
                supervision_edge_type=None,
            ),
            param(
                "Mutiple supervision edge types, homogeneous sampling",
                expected_error=ValueError,
                expected_error_message="Expected supervision edge type to be None for homogeneous input nodes",
                dataset=DistDataset(
                    rank=0,
                    world_size=1,
                    edge_dir="out",
                    graph_partition={},
                    node_partition_book={},
                ),
                num_neighbors=[2, 2],
                input_nodes=torch.tensor([10]),
                supervision_edge_type=[_A_TO_B, _A_TO_C],
            ),
        ]
    )
    def test_ablp_dataloader_invalid_inputs(
        self,
        _: str,
        expected_error: type[BaseException],
        expected_error_message: str,
        **kwargs,
    ):
        create_test_process_group()
        with self.assertRaises(expected_error, msg=expected_error_message):
            DistABLPLoader(**kwargs)


if __name__ == "__main__":
    absltest.main()
