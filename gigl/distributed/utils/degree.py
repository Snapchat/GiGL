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

import time
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from typing import Final, Literal, Union, overload

import torch
from graphlearn_torch.data import Graph, Topology
from graphlearn_torch.typing import NodeType
from torch_geometric.typing import EdgeType

from gigl.common.logger import Logger
from gigl.distributed.utils.device import get_device_from_process_group
from gigl.distributed.utils.networking import get_internal_ip_from_all_ranks
from gigl.types.graph import DEFAULT_HOMOGENEOUS_NODE_TYPE, is_label_edge_type
from gigl.utils.csr import get_compressed_id_offset

logger = Logger()

_INT32_MAX: Final[int] = torch.iinfo(torch.int32).max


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
            existing = local_dict[anchor_type]
            max_len = max(len(existing), len(degrees))
            summed = _pad_to_size(existing, max_len).to(torch.int64)
            summed[: len(degrees)] += degrees.to(torch.int64)
            local_dict[anchor_type] = _clamp_to_int32(summed)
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


def _clamp_to_int32(tensor: torch.Tensor) -> torch.Tensor:
    """Clamp degree values to int32 range before converting dtype."""
    return tensor.clamp(max=_INT32_MAX).to(torch.int32)


def _compute_degrees_from_topology(topo: Topology) -> torch.Tensor:
    """Compute degrees indexed by global compressed id.

    A topology with a row offset stores no rows below it, so those ids get degree 0.
    """
    indptr = topo.indptr
    local_degrees = _clamp_to_int32(indptr[1:] - indptr[:-1])
    compressed_id_offset = get_compressed_id_offset(topo)
    if not compressed_id_offset:
        return local_degrees
    degrees = torch.zeros(
        compressed_id_offset + local_degrees.numel(), dtype=local_degrees.dtype
    )
    degrees[compressed_id_offset:] = local_degrees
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


# All-reduce the degree tensor one slice at a time. The full padded int64
# tensor for a large graph is several GiB; materializing it (plus the collective
# buffer) on the process-group device OOMs small GPUs. Since the result is
# CPU-bound anyway, only one slice is moved to the device per collective. A
# chunked element-wise SUM is bit-identical to a whole-tensor SUM (every rank
# pads to the same size and uses identical slice bounds). This runs once at
# loader setup, so it adds no per-batch throughput cost.
_DEGREE_ALLREDUCE_CHUNK = 64_000_000


def _all_reduce_single_degree_tensor(
    tensor: torch.Tensor,
    local_world_size: int,
    device: torch.device,
) -> torch.Tensor:
    """All-reduce a single tensor with size sync and over-counting correction.

    The reduction is chunked so only one ``_DEGREE_ALLREDUCE_CHUNK``-sized slice
    is resident on ``device`` at a time, keeping the (potentially multi-GiB)
    degree tensor off the GPU except for the slice currently being reduced.
    """
    # Synchronize max size across all ranks.
    local_size = torch.tensor([tensor.size(0)], dtype=torch.long, device=device)
    torch.distributed.all_reduce(local_size, op=torch.distributed.ReduceOp.MAX)
    max_size = int(local_size.item())

    # Pad and widen on CPU; keep the full tensor off the process-group device.
    padded = _pad_to_size(tensor, max_size).to(torch.int64)
    # Reduce the degree tensor one contiguous slice at a time. Every rank agreed
    # on max_size above, so all ranks iterate identical [start, end) bounds and
    # issue the same number of all_reduce calls -- the collective stays in
    # lockstep and cannot hang on a rank-count mismatch. Only the current slice is
    # copied to the device and each summed slice is written straight back to CPU,
    # so peak device memory is a single chunk rather than the whole (multi-GiB)
    # tensor. Summing per-slice is exact: each element belongs to exactly one
    # slice and is reduced across all ranks there.
    for start in range(0, max_size, _DEGREE_ALLREDUCE_CHUNK):
        end = min(start + _DEGREE_ALLREDUCE_CHUNK, max_size)
        chunk = padded[start:end].to(device)  # CPU -> device: just this slice
        torch.distributed.all_reduce(chunk, op=torch.distributed.ReduceOp.SUM)
        padded[start:end] = chunk.cpu()  # summed slice back to CPU, in place

    # Correct for over-counting. Clamp before casting so high-degree nodes
    # saturate instead of wrapping. Result stays on CPU.
    return _clamp_to_int32(padded // local_world_size)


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


# Entries of the neighbor-id array scattered per step, and entries all-reduced per collective, when computing in-degree.
# They bound the temporaries (an int32 ones buffer, an int64 index copy and an int64 collective buffer: 20 bytes per
# entry), so the whole computation holds the int32 result (4 bytes per node) plus well under 1 GB.
_IN_DEGREE_CHUNK: Final[int] = 16_000_000


def in_degree_bytes(
    num_nodes_per_type: dict[NodeType, int], node_types: Collection[NodeType]
) -> int:
    """Private memory the in-degree of ``node_types`` needs: 4 bytes per node plus the chunk temporaries.

    Args:
        num_nodes_per_type: The total number of nodes of every type.
        node_types: The node types to compute the in-degree of.

    Returns:
        The number of bytes.
    """
    result_bytes = 4 * sum(num_nodes_per_type[node_type] for node_type in node_types)
    return result_bytes + 20 * _IN_DEGREE_CHUNK


@dataclass
class LocalInDegree:
    """The per-rank in-degree counts of the requested types, ready to be summed across ranks.

    Attributes:
        counts: An int32 tensor ``[num_nodes]`` per requested type.
        buffer: The int64 tensor, on the process group's device, that the sums run through, one slice at a time.
    """

    counts: dict[NodeType, torch.Tensor]
    buffer: torch.Tensor


def count_local_in_degree(
    graph: Union[Graph, dict[EdgeType, Graph]],
    edge_dir: Literal["in", "out"],
    node_types: Collection[NodeType],
    num_nodes_per_type: dict[NodeType, int],
) -> LocalInDegree:
    """Counts, per requested type, the edges this rank stores that name each node as the neighbor of a sampled node.

    This is the local phase of ``compute_global_in_degree``: it does every check and allocation that can fail, and no
    collective, so that every rank can agree on its outcome before ``all_reduce_in_degree`` starts the collectives.

    Args:
        graph: A Graph (homogeneous) or dict[EdgeType, Graph] (heterogeneous); label edge types are skipped.
        edge_dir: Sampling direction.
        node_types: The node types to compute.
        num_nodes_per_type: The total number of nodes of every requested type, over all ranks.

    Returns:
        The local counts and the reduction buffer.

    Raises:
        RuntimeError: If torch.distributed is not initialized.
        ValueError: If a type has no node count, a homogeneous graph is asked for a type other than the default one, or
            a topology has no indices.
    """
    requested = sorted(set(node_types))
    for node_type in requested:
        if node_type not in num_nodes_per_type:
            raise ValueError(f"No node count for requested node type {node_type}.")
    local_sources: dict[NodeType, list[Topology]] = {}
    if isinstance(graph, Graph):
        if requested != [DEFAULT_HOMOGENEOUS_NODE_TYPE]:
            raise ValueError(
                f"A homogeneous graph has only the node type {DEFAULT_HOMOGENEOUS_NODE_TYPE}, got {requested}."
            )
        if graph.topo is None or graph.topo.indices is None:
            raise ValueError("Topology/indices not available for graph.")
        local_sources[DEFAULT_HOMOGENEOUS_NODE_TYPE] = [graph.topo]
    else:
        for edge_type, edge_graph in graph.items():
            if is_label_edge_type(edge_type):
                continue
            neighbor_type: NodeType = (
                edge_type[0] if edge_dir == "in" else edge_type[-1]
            )
            topology = edge_graph.topo
            if neighbor_type in requested and topology is not None:
                if topology.indices is None:
                    raise ValueError(
                        f"Topology/indices not available for edge type {edge_type}."
                    )
                local_sources.setdefault(neighbor_type, []).append(topology)
    if not torch.distributed.is_initialized():
        raise RuntimeError(
            "compute_global_in_degree requires torch.distributed to be initialized."
        )

    device = get_device_from_process_group()
    counts: dict[NodeType, torch.Tensor] = {}
    largest = 1
    for node_type in requested:
        counts[node_type] = torch.zeros(
            num_nodes_per_type[node_type], dtype=torch.int32
        )
        for topology in local_sources.get(node_type, []):
            assert topology.indices is not None
            _add_neighbor_counts(counts[node_type], topology.indices)
        largest = max(largest, counts[node_type].numel())
    buffer = torch.empty(
        min(_IN_DEGREE_CHUNK, largest), dtype=torch.int64, device=device
    )
    return LocalInDegree(counts=counts, buffer=buffer)


def all_reduce_in_degree(local: LocalInDegree) -> dict[NodeType, torch.Tensor]:
    """Sums the local counts over all ranks, in place, a slice at a time; the collective phase of the in-degree.

    Everything it needs is allocated by ``count_local_in_degree``, so only the collectives themselves can fail.
    Every rank must call it, with counts of the same sizes, so that all ranks issue the same collectives.
    A count that does not fit in int32 saturates at the int32 maximum.

    Args:
        local: The result of ``count_local_in_degree``.

    Returns:
        The summed counts, the same tensors as ``local.counts``.
    """
    # Sorted, so every rank issues its collectives in the same order.
    for node_type in sorted(local.counts):
        start_time = time.monotonic()
        counts = local.counts[node_type]
        for start in range(0, counts.numel(), local.buffer.numel()):
            end = min(start + local.buffer.numel(), counts.numel())
            reduced = local.buffer[: end - start]
            reduced.copy_(counts[start:end])
            torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM)
            reduced.clamp_(max=_INT32_MAX)
            counts[start:end].copy_(reduced)
        logger.info(
            f"In-degree of {node_type}: {counts.numel()} nodes, took {time.monotonic() - start_time:.1f} s"
        )
    return local.counts


def compute_global_in_degree(
    graph: Union[Graph, dict[EdgeType, Graph]],
    edge_dir: Literal["in", "out"],
    node_types: Collection[NodeType],
    num_nodes_per_type: dict[NodeType, int],
) -> dict[NodeType, torch.Tensor]:
    """Counts, per requested type, the edges over all ranks that name each node as the neighbor of a sampled node.

    ``in_degree[v]`` is the number of entries equal to ``v`` in the neighbor-id arrays of the sampling topology, over all
    non-label edge types whose neighbor end (the far end in the sampling direction) is of ``v``'s type: how many
    (anchor, edge) pairs would pull ``v`` in as a neighbor.
    It is the counterpart of ``compute_and_broadcast_degree_tensor``, which counts the neighbors of each anchor.

    Every rank of the default process group must hold a different partition and call this with the same arguments, so
    the per-rank counts are summed as they are. Unlike the out-degree, nothing is divided by the number of ranks on the
    same machine: ranks of ``build_dataset`` do not share data, whatever machine they run on.

    Each rank counts the edges it stores with a chunked scatter-add into one int32 tensor per node type, then every slice
    of it is all-reduced.
    Peak extra memory over the result is about ``_IN_DEGREE_CHUNK`` x 20 bytes; the result takes 4 bytes per node, in
    private memory, with no int64 copy of it.
    A count that does not fit in int32 saturates at the int32 maximum on summing across ranks; a single rank's count
    wraps beyond it, which needs one node with over 2 billion local in-edges.

    Example:
        >>> # Two ranks, each holding half of the edges 0->1, 1->2, 2->1, 3->1 (``edge_dir="out"``, one node type):
        >>> # compute_global_in_degree(graph, "out", [node_type], {node_type: 4})[node_type]
        >>> # tensor([0, 3, 1, 0], dtype=torch.int32) on both ranks.

    Args:
        graph: A Graph (homogeneous) or dict[EdgeType, Graph] (heterogeneous); label edge types are skipped.
        edge_dir: Sampling direction. ``"out"`` samples from the source to the destination, so an edge counts for its
            destination type; ``"in"`` for its source type.
        node_types: The node types to compute. For a homogeneous graph it must be
            ``{DEFAULT_HOMOGENEOUS_NODE_TYPE}``.
        num_nodes_per_type: The total number of nodes of every requested type, over all ranks.

    Returns:
        An int32 tensor of shape ``[num_nodes]`` per requested type; a homogeneous graph is keyed by
        ``DEFAULT_HOMOGENEOUS_NODE_TYPE``.

    Raises:
        RuntimeError: If torch.distributed is not initialized.
        ValueError: If a type has no node count, or a homogeneous graph is asked for a type other than the default one.
    """
    return all_reduce_in_degree(
        count_local_in_degree(graph, edge_dir, node_types, num_nodes_per_type)
    )


def _add_neighbor_counts(counts: torch.Tensor, neighbor_ids: torch.Tensor) -> None:
    """Adds one to ``counts[id]`` for every id in ``neighbor_ids``, a chunk at a time, in place."""
    ones = torch.ones(_IN_DEGREE_CHUNK, dtype=torch.int32)
    for start in range(0, neighbor_ids.numel(), _IN_DEGREE_CHUNK):
        chunk = neighbor_ids[start : start + _IN_DEGREE_CHUNK].to(torch.int64)
        counts.scatter_add_(0, chunk, ones[: chunk.numel()])
