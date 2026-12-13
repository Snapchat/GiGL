"""Benchmark for original-edge extraction from PPR caches (per-state loop as in dist_ppr_sampler).

Sizes are tunable with BENCH_EPS, BENCH_SEEDS, BENCH_TOPK. BENCH_BASE_PKG points at a copy of an older
site-packages/gigl_core directory to benchmark a previous build in a separate process.

Usage: python bench_extract_original_edges.py --mode old,new --repeats 5 [--with-edge 0|1] [--check]
"old" loops the single-call API once per state and "new" uses the batched per-state call. Both run the
same optimized kernel in a current build; to benchmark the pre-optimization kernel, pass BENCH_BASE_PKG
(a copy of an older site-packages/gigl_core) and use --mode old.
Builds a synthetic 2-node-type / 3-edge-type graph, runs real PPRForwardPush states
(2 walks x 2 typed channels = 4 states), then times the extraction call set.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

if os.environ.get("BENCH_BASE_PKG"):
    sys.meta_path = [f for f in sys.meta_path if "editable" not in repr(f).lower()]
    sys.path.insert(0, os.environ["BENCH_BASE_PKG"])

import gigl_core

print("gigl_core from", gigl_core.__file__)
from gigl_core import (
    NeighborFetchTensors,
    PPRForwardPush,
    extract_original_edges_from_ppr_caches,
)

NUM_NODES = 400_000  # per node type
AVG_DEGREE = 40
NUM_SEEDS = int(os.environ.get("BENCH_SEEDS", "512"))
# node type 0 = user, 1 = item. edge types: 0 user->item, 1 item->user, 2 user->user
EDGE_SRC = [0, 1, 0]
EDGE_DST = [1, 0, 0]
NODE_TYPE_TO_EDGE_TYPES = [[0, 2], [1]]
MAX_SELECTED_PER_SEED = int(os.environ.get("BENCH_TOPK", "16"))
ALPHA = 0.5
EPS = float(os.environ.get("BENCH_EPS", "3e-5"))


def build_graph(rng):
    graphs = []
    for src_type, dst_type in zip(EDGE_SRC, EDGE_DST):
        degrees = rng.poisson(AVG_DEGREE, NUM_NODES).astype(np.int64)
        indptr = np.concatenate([[0], np.cumsum(degrees)])
        # Use a small hot set for a fraction of edges so multi-edges occur.
        indices = rng.integers(0, NUM_NODES, indptr[-1])
        hot = rng.random(indptr[-1]) < 0.02
        indices[hot] = rng.integers(0, 50, hot.sum())
        graphs.append((indptr, indices, np.arange(indptr[-1], dtype=np.int64)))
    return graphs


def fetch(graph, node_ids):
    indptr, indices, edge_ids = graph
    starts = indptr[node_ids]
    counts = indptr[node_ids + 1] - starts
    total = int(counts.sum())
    offsets = np.repeat(starts - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts)
    flat = np.arange(total) + offsets
    return indices[flat], counts, edge_ids[flat]


def run_state(graphs, degree_tensors, seeds, seed_type, with_edge):
    state = PPRForwardPush(
        torch.from_numpy(seeds),
        seed_type,
        ALPHA,
        ALPHA * EPS,
        NODE_TYPE_TO_EDGE_TYPES,
        EDGE_DST,
        degree_tensors,
    )
    while True:
        frontier = state.drain_queue()
        if frontier is None:
            break
        fetched = {}
        for edge_type, node_ids in frontier.items():
            ids = node_ids.numpy()
            flat, counts, edge_ids = fetch(graphs[edge_type], ids)
            fetched[edge_type] = NeighborFetchTensors(
                node_ids,
                torch.from_numpy(flat),
                torch.from_numpy(counts),
                torch.from_numpy(edge_ids) if with_edge else None,
            )
        state.push_residuals(fetched)
    return state


def build(with_edge=True):
    rng = np.random.default_rng(0)
    graphs = build_graph(rng)
    degree_tensors = []
    for node_type in range(2):
        total = np.zeros(NUM_NODES, dtype=np.int64)
        for edge_type in NODE_TYPE_TO_EDGE_TYPES[node_type]:
            total += np.diff(graphs[edge_type][0])
        degree_tensors.append(torch.from_numpy(total.astype(np.int32)))
    states = []
    selected = {}
    for walk, seed_type in enumerate([0, 1]):
        seeds = rng.choice(NUM_NODES, NUM_SEEDS, replace=False).astype(np.int64)
        for _channel in range(2):
            states.append(
                run_state(graphs, degree_tensors, seeds, seed_type, with_edge)
            )
        result = states[-1].extract_top_k_with_residual_top_up(
            MAX_SELECTED_PER_SEED, True
        )
        for node_type, tensors in result.items():
            ids = tensors.ids
            selected[node_type] = (
                torch.cat([selected[node_type], ids]) if node_type in selected else ids
            )
    # Selected sets are unique ids per node type in the real caller (node_dict).
    selected = {k: torch.unique(v) for k, v in selected.items()}
    return states, selected


def old_loop(states, selected, with_edge):
    out = []
    for state in states:
        out.append(extract_original_edges_from_ppr_caches([state], selected, with_edge))
    return out


def new_loop(states, selected, with_edge):
    return gigl_core.extract_original_edges_from_ppr_caches_per_state(
        states, selected, with_edge
    )


def canonical(result):
    out = {}
    for edge_type, tensors in result.items():
        columns = [tensors.rows, tensors.cols]
        if tensors.edge_ids is not None:
            columns.append(tensors.edge_ids)
        out[edge_type] = sorted(map(tuple, torch.stack(columns, dim=1).tolist()))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="old")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--with-edge", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with_edge = bool(args.with_edge)
    torch.set_num_threads(1)
    states, selected = build(with_edge)
    print(
        "sizes: states=%d cache_rows=%s selected=%s"
        % (
            len(states),
            "n/a",
            {k: int(v.numel()) for k, v in selected.items()},
        )
    )
    fns = {"old": old_loop, "new": new_loop}
    for mode in args.mode.split(","):
        times = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            result = fns[mode](states, selected, with_edge)
            times.append(time.perf_counter() - start)
        total_edges = sum(t.rows.numel() for r in result for t in r.values())
        print(
            "%s: min %.1f ms  median %.1f ms  edges=%d"
            % (
                mode,
                1e3 * min(times),
                1e3 * sorted(times)[len(times) // 2],
                total_edges,
            )
        )
    if args.check:
        a = old_loop(states, selected, with_edge)
        b = new_loop(states, selected, with_edge)
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert canonical(x) == canonical(y)
        print("outputs equal (as sets per edge type, sorted)")


if __name__ == "__main__":
    main()
