"""
Utility functions for computing node degrees in distributed graph settings.

This module provides functions to compute node out-degrees from graph partitions
and aggregate them across distributed machines. Degrees are computed from the
CSR (Compressed Sparse Row) topology stored in GraphLearn-Torch Graph objects.

For homogeneous graphs, callers receive a single ``torch.Tensor``. For
heterogeneous graphs, degrees are accumulated per anchor node type (summing
across all edge types incident to that node type) before the distributed
all-reduce, so callers receive ``dict[NodeType, torch.Tensor]``.

Requirements
============

torch.distributed must be initialized before calling these functions.

Usage
=====

Access dataset.degree_tensor to lazily compute and cache the degree tensor.

Over-counting correction is handled automatically in _all_reduce_degrees by
detecting how many processes share the same machine (and thus the same data).

Heterogeneous partitioned graphs are expected to materialize all registered
non-label edge types on every rank, even when a rank has no local edges for a
type. This keeps the per-node-type all-reduce order consistent across ranks.

Degree tensors are stored as int32 to stay aligned with the PPR C++ sampler's
total-degree tensor requirement while keeping memory lower than int64. We avoid
int16 because it has caused compatibility issues in this path: during the C++
PPR sampler migration, ``torch.distributed.all_reduce`` on an int16 tensor
produced ``RuntimeError: Invalid scalar type``. Values above the int32 maximum
are clamped before casting to avoid wraparound.
"""

from collections import Counter
from typing import Final, Literal, Union, overload

import torch
from graphlearn_torch.data import Graph, Topology
from graphlearn_torch.typing import NodeType
from torch_geometric.typing import EdgeType

from gigl.common.logger import Logger
from gigl.distributed.utils.device import get_device_from_process_group
from gigl.distributed.utils.networking import get_internal_ip_from_all_ranks
from gigl.types.graph import is_label_edge_type
from gigl.utils.csr import get_compressed_id_offset

logger = Logger()

_INT32_MAX: Final[int] = torch.iinfo(torch.int32).max

# All-reduce the degree tensor one slice at a time. The full padded int64
# tensor for a large graph is several GiB; materializing it (plus the collective
# buffer) on the process-group device OOMs small GPUs. Since the result is
# CPU-bound anyway, only one int64 slice (64M x 8 B = 512 MB) is on the device
# per collective. A chunked element-wise SUM is bit-identical to a whole-tensor
# SUM because every rank pads to the same size and uses identical slice bounds,
# so all ranks issue the same collectives in lockstep. This runs once at loader
# setup, so it adds no per-batch throughput cost.
_DEGREE_ALLREDUCE_CHUNK: Final[int] = 64_000_000

# Host-side slice size for taking indptr differences and for summing degrees
# across edge types. Every rank on a machine runs this at once, so each rank
# holds one int64 slice at a time (16M x 8 B = 128 MB).
_DEGREE_ACCUMULATE_CHUNK: Final[int] = 16_000_000


def compute_and_broadcast_degree_tensor(
    graph: Union[Graph, dict[EdgeType, Graph]],
    edge_dir: str,
) -> Union[torch.Tensor, dict[NodeType, torch.Tensor]]:
    """Compute node degrees from a graph and aggregate across all machines.

    For each non-label edge type, degrees are derived from the CSR row pointers
    (indptr).  For heterogeneous graphs, degrees are summed across all edge types
    incident to each anchor node type **locally** before the all-reduce, so the
    per-edge-type tensor is only a transient intermediate and is never stored,
    returned, or transmitted over RPC.

    Over-counting correction (for processes sharing the same data) is handled
    automatically by detecting the distributed topology.

    Args:
        graph: A Graph (homogeneous) or dict[EdgeType, Graph] (heterogeneous).
            For heterogeneous graphs, label edge types are automatically excluded
            — they are supervision edges and should not contribute to node degree
            for graph traversal algorithms like PPR.
        edge_dir: Sampling direction — ``"in"`` or ``"out"``.  Determines which
            end of each edge is the anchor node type for degree accumulation.

    Returns:
        Union[torch.Tensor, dict[NodeType, torch.Tensor]]: Aggregated degree
            tensors. For homogeneous graphs, returns an int32 tensor of shape
            ``[num_nodes]``. For heterogeneous graphs, returns int32 tensors
            keyed by node type with shape ``[num_nodes_of_that_type]``.

    Raises:
        RuntimeError: If torch.distributed is not initialized.
        ValueError: If topology is unavailable.
    """
    if not torch.distributed.is_initialized():
        raise RuntimeError(
            "compute_and_broadcast_degree_tensor requires torch.distributed to be initialized."
        )

    # Compute local degrees from graph topology.
    if isinstance(graph, Graph):
        topo = graph.topo
        if topo is None or topo.indptr is None:
            raise ValueError("Topology/indptr not available for graph.")

        # Homogeneous graphs keep the usual GiGL shape: a single tensor.
        result = _all_reduce_degrees(_compute_degrees_from_topology(topo))
        if result.numel() > 0:
            logger.info(
                f"{result.size(0)} nodes, max={result.max().item()}, min={result.min().item()}"
            )
        else:
            logger.info("Graph contained 0 nodes when computing degrees")
        return result

    local_dict: dict[NodeType, torch.Tensor] = {}
    for edge_type, edge_graph in graph.items():
        # Label edge types are supervision edges and should not contribute to
        # node degree for traversal algorithms like PPR.
        if is_label_edge_type(edge_type):
            continue
        anchor_type: NodeType = edge_type[-1] if edge_dir == "in" else edge_type[0]
        topo = edge_graph.topo
        if topo is None or topo.indptr is None:
            logger.warning(
                f"Topology/indptr not available for edge type {edge_type}, using empty tensor."
            )
            degrees = torch.empty(0, dtype=torch.int32)
        else:
            degrees = _compute_degrees_from_topology(topo)

        if anchor_type in local_dict:
            local_dict[anchor_type] = _accumulate_degrees_in_place(
                local_dict[anchor_type], degrees
            )
        else:
            local_dict[anchor_type] = degrees

    # All-reduce across ranks after local per-node-type aggregation.
    result = _all_reduce_degrees(local_dict)
    for node_type, degrees in result.items():
        if degrees.numel() > 0:
            logger.info(
                f"{node_type}: {degrees.size(0)} nodes, "
                f"max={degrees.max().item()}, min={degrees.min().item()}"
            )
        else:
            logger.info(
                f"Graph contained 0 nodes for node type {node_type} when computing degrees"
            )

    return result


def _accumulate_degrees_in_place(
    existing: torch.Tensor,
    degrees: torch.Tensor,
    chunk_size: int = _DEGREE_ACCUMULATE_CHUNK,
) -> torch.Tensor:
    """Add ``degrees`` into int32 ``existing`` slice by slice, saturating at int32 max.

    Only ``chunk_size``-sized int64 slices are live at a time, so summing a very
    large node type across edge types needs no full-size int64 temporaries.

    Args:
        existing: int32 running totals. Modified in place unless it is shorter
            than ``degrees``, in which case a zero-padded copy is modified.
        degrees: Degrees to add, indexed from node 0. May be shorter or longer
            than ``existing``.
        chunk_size: Number of nodes widened to int64 at a time.

    Returns:
        torch.Tensor: int32 totals with ``max(len(existing), len(degrees))`` entries.
    """
    if len(degrees) > len(existing):
        existing = _pad_to_size(existing, len(degrees))
    for start in range(0, len(degrees), chunk_size):
        end = min(start + chunk_size, len(degrees))
        segment = existing[start:end]
        widened = segment.to(torch.int64)
        widened.add_(degrees[start:end]).clamp_(max=_INT32_MAX)
        segment.copy_(widened)
    return existing


def _pad_to_size(tensor: torch.Tensor, target_size: int) -> torch.Tensor:
    """Pad tensor with zeros to reach target_size."""
    if tensor.size(0) >= target_size:
        return tensor
    padding = torch.zeros(
        target_size - tensor.size(0),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat([tensor, padding])


def _compute_degrees_from_topology(topo: Topology) -> torch.Tensor:
    """Compute int32 degrees indexed by global compressed id.

    A topology with a row offset stores no rows below it, so those ids get degree 0.

    The ``indptr`` differences are taken ``_DEGREE_ACCUMULATE_CHUNK`` rows at a time and written
    into one preallocated int32 output, so no full-size difference tensor (int64 for an int64
    ``indptr``) is built. Each slice is clamped so a degree above int32 max saturates.
    """
    indptr = topo.indptr
    num_rows = indptr.numel() - 1
    compressed_id_offset = get_compressed_id_offset(topo)
    degrees = torch.zeros(compressed_id_offset + num_rows, dtype=torch.int32)
    for start in range(0, num_rows, _DEGREE_ACCUMULATE_CHUNK):
        end = min(start + _DEGREE_ACCUMULATE_CHUNK, num_rows)
        degrees[compressed_id_offset + start : compressed_id_offset + end] = (
            indptr[start + 1 : end + 1] - indptr[start:end]
        ).clamp_(max=_INT32_MAX)
    return degrees


def _get_degree_reduce_context() -> tuple[int, torch.device]:
    """Return local-world-size correction factor and all-reduce device."""
    if not torch.distributed.is_initialized():
        raise RuntimeError(
            "_all_reduce_degrees requires torch.distributed to be initialized."
        )

    # Compute local_world_size: number of processes on the same machine sharing data.
    all_ips = get_internal_ip_from_all_ranks()
    my_rank = torch.distributed.get_rank()
    my_ip = all_ips[my_rank]
    local_world_size = Counter(all_ips)[my_ip]

    # NCCL backend requires CUDA tensors; Gloo works with CPU.
    device = get_device_from_process_group()
    return local_world_size, device


def _all_reduce_single_degree_tensor(
    tensor: torch.Tensor,
    local_world_size: int,
    device: torch.device,
    chunk_size: int = _DEGREE_ALLREDUCE_CHUNK,
) -> torch.Tensor:
    """All-reduce a single int32 degree tensor with size sync and over-counting correction.

    The reduction is chunked so only one ``chunk_size`` slice is resident on
    ``device`` at a time (see ``_DEGREE_ALLREDUCE_CHUNK``).

    The result is written into an int32 buffer on the host.
    When ``tensor`` needs no padding, that buffer is ``tensor`` itself, so its
    contents are overwritten with the reduced degrees.

    Args:
        tensor (torch.Tensor): int32 degrees on the host.
        local_world_size (int): Number of ranks on this machine, each of which
            contributes the same degrees.
        device (torch.device): Process-group device for the collectives.
        chunk_size (int): Number of nodes reduced per collective.

    Returns:
        torch.Tensor: int32 reduced degrees, saturated at int32 max.

    Raises:
        ValueError: If ``tensor`` is not int32.
    """
    if tensor.dtype != torch.int32:
        raise ValueError(f"Expected int32 degrees, got {tensor.dtype}.")
    # Synchronize max size across all ranks.
    local_size = torch.tensor([tensor.size(0)], dtype=torch.long, device=device)
    torch.distributed.all_reduce(local_size, op=torch.distributed.ReduceOp.MAX)
    max_size = int(local_size.item())

    # Pad on CPU in int32, so the host never holds a full int64 copy, which
    # every rank on the machine would multiply.
    padded = _pad_to_size(tensor, max_size)
    for start in range(0, max_size, chunk_size):
        end = min(start + chunk_size, max_size)
        # int64 on the device: the pre-correction sum counts each machine's
        # degrees local_world_size times and can exceed int32.
        chunk = padded[start:end].to(device=device, dtype=torch.int64)
        torch.distributed.all_reduce(chunk, op=torch.distributed.ReduceOp.SUM)
        # Correct for over-counting, then clamp so the int32 write-back
        # saturates instead of wrapping. In place, so the device holds one slice.
        # TODO(mkolodner-sc): Compute degrees once per machine in build_dataset, which
        # already runs one process per machine, so there is no over-count to divide out
        # and each rank no longer repeats the computation.
        chunk.div_(local_world_size, rounding_mode="floor").clamp_(max=_INT32_MAX)
        padded[start:end] = chunk.cpu()

    return padded


@overload
def _all_reduce_degrees(
    local_degrees: dict[NodeType, torch.Tensor],
) -> dict[NodeType, torch.Tensor]: ...


@overload
def _all_reduce_degrees(local_degrees: torch.Tensor) -> torch.Tensor: ...


def _all_reduce_degrees(
    local_degrees: Union[torch.Tensor, dict[NodeType, torch.Tensor]],
) -> Union[torch.Tensor, dict[NodeType, torch.Tensor]]:
    """All-reduce degree tensors across ranks.

    Moves tensors to GPU for the all-reduce if using NCCL backend (which
    requires CUDA), otherwise keeps tensors on CPU (for Gloo backend).

    Over-counting correction:
        In distributed training, multiple processes on the same machine often
        share the same graph partition data (via shared memory). When we
        all-reduce degrees, each process contributes its "local" degrees — but
        if 4 processes on one machine all read the same partition, that
        partition's degrees get summed 4 times instead of 1.

        Example: Machine A has 2 processes sharing partition with degrees [3, 5, 2].
                 Machine B has 2 processes sharing partition with degrees [1, 4, 6].

                 Without correction: all-reduce sums = [3+3+1+1, 5+5+4+4, 2+2+6+6]
                                                     = [8, 18, 16]  (wrong!)

                 With correction: divide by local_world_size (2 per machine)
                                  = [4, 9, 8]  (correct: [3+1, 5+4, 2+6])

        This function detects how many processes share the same machine by
        comparing IP addresses, then divides by that count to correct the
        over-counting.

    Args:
        local_degrees: Either a homogeneous degree tensor or a dict mapping
            NodeType to local degree tensors.

    Returns:
        Aggregated degree tensors matching the input shape.

    Raises:
        RuntimeError: If torch.distributed is not initialized.
    """
    local_world_size, device = _get_degree_reduce_context()

    if isinstance(local_degrees, torch.Tensor):
        return _all_reduce_single_degree_tensor(local_degrees, local_world_size, device)

    # Heterogeneous case: all-reduce each node type in deterministic order.
    result: dict[NodeType, torch.Tensor] = {}
    for node_type in sorted(local_degrees.keys()):
        result[node_type] = _all_reduce_single_degree_tensor(
            local_degrees[node_type], local_world_size, device
        )
    return result


# Neighbor ids scattered per step when counting neighbor occurrences; bounds the int32 ones buffer and the int64 index copy.
_IN_DEGREE_CHUNK: Final[int] = 16_000_000


@overload
def compute_global_neighbor_occurrences(
    graph: Graph, edge_dir: Literal["in", "out"], num_nodes: int
) -> torch.Tensor: ...


@overload
def compute_global_neighbor_occurrences(
    graph: dict[EdgeType, Graph],
    edge_dir: Literal["in", "out"],
    num_nodes: dict[NodeType, int],
) -> dict[NodeType, torch.Tensor]: ...


def compute_global_neighbor_occurrences(
    graph: Union[Graph, dict[EdgeType, Graph]],
    edge_dir: Literal["in", "out"],
    num_nodes: Union[int, dict[NodeType, int]],
) -> Union[torch.Tensor, dict[NodeType, torch.Tensor]]:
    """Counts, for every node, the stored edges that would pull it in as a sampled neighbor, summed over all ranks.

    ``occurrences[v]`` is the number of entries equal to ``v`` in the neighbor-id arrays of the sampling topology, over
    all non-label edge types whose neighbor end (the far end in the sampling direction) is of ``v``'s type.

    That is the in-degree for ``edge_dir="out"`` and the out-degree for ``edge_dir="in"``.

    It is the counterpart of ``compute_and_broadcast_degree_tensor``, which counts the neighbors of each anchor.

    Every rank of the default process group must hold a different partition and call this with the same ``num_nodes``,
    as the ranks of ``build_dataset`` do.

    The sum is not divided by the number of ranks on a machine (``local_world_size=1``), so ranks that share one
    partition would count it more than once.

    Args:
        graph: A Graph (homogeneous) or dict[EdgeType, Graph] (heterogeneous); label edge types are skipped.
        edge_dir: Sampling direction.
        num_nodes: The total number of nodes over all ranks: one count for a homogeneous graph, or one per node type
            to compute for a heterogeneous graph.

    Returns:
        int32 counts, one tensor for a homogeneous graph, or one per requested node type, saturated at the int32
        maximum.
    """
    device = get_device_from_process_group()
    if isinstance(graph, Graph):
        assert isinstance(num_nodes, int)
        assert graph.topo is not None and graph.topo.indices is not None
        counts = torch.zeros(num_nodes, dtype=torch.int32)
        _add_neighbor_counts(counts, graph.topo.indices)
        return _all_reduce_single_degree_tensor(counts, 1, device)
    assert isinstance(num_nodes, dict)
    result: dict[NodeType, torch.Tensor] = {}
    # Sorted, so every rank issues its collectives in the same order.
    for node_type in sorted(num_nodes):
        counts = torch.zeros(num_nodes[node_type], dtype=torch.int32)
        for edge_type, edge_graph in graph.items():
            neighbor_type = edge_type[0] if edge_dir == "in" else edge_type[-1]
            if is_label_edge_type(edge_type) or neighbor_type != node_type:
                continue
            assert edge_graph.topo is not None and edge_graph.topo.indices is not None
            _add_neighbor_counts(counts, edge_graph.topo.indices)
        result[node_type] = _all_reduce_single_degree_tensor(counts, 1, device)
    return result


def _add_neighbor_counts(counts: torch.Tensor, neighbor_ids: torch.Tensor) -> None:
    """Adds one to ``counts[id]`` for every id in ``neighbor_ids``, a chunk at a time, in place."""
    ones = torch.ones(min(_IN_DEGREE_CHUNK, neighbor_ids.numel()), dtype=torch.int32)
    for start in range(0, neighbor_ids.numel(), _IN_DEGREE_CHUNK):
        chunk = neighbor_ids[start : start + _IN_DEGREE_CHUNK].to(torch.int64)
        counts.scatter_add_(0, chunk, ones[: chunk.numel()])
