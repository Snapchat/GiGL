"""Assert that the patches in ``gigl/scripts/patches/`` are live in the INSTALLED graphlearn_torch.

Run by ``post_install.py`` immediately after the GLT wheel is installed, and exits non-zero if
any patched behaviour is missing.

WHY THIS EXISTS
    ``install_glt.sh`` (the wheel build) already fails loudly if a patch file does not APPLY. That is a weaker
    guarantee than it looks: applying is a property of the source tree, while what ships is a
    compiled ``.so``. A patch can apply to a file the build then excludes, a stale build directory
    can be reused, or a wheel can be installed from somewhere other than the tree that was
    patched -- and every one of those failures is silent, because the unpatched code paths work.
    They can use 3x the memory (the bitmap count), reject an int32 topology, or crash when edge
    ids are requested from a graph that has none.

    The unit tests in ``tests/unit/utils/glt_int32_indices_test.py`` (column ids) and
    ``tests/unit/utils/glt_int32_indptr_test.py`` (row pointers) cover the same ground in far
    more detail. They run against the patched wheel ``install_glt.sh`` builds, in CI as well, and
    every ``CompactTopology`` graph needs that wheel. They cannot gate the image, though: the
    image build runs this script before the test dependencies are installed. So the test suite
    cannot be the gate for the image, and this script cannot be the detailed test. Both exist,
    deliberately.

    Deliberately dependency-free (torch and graphlearn_torch only): it runs inside the image build
    before the rest of the repo's test dependencies are necessarily importable.

TODO (dsaini2-sc): once a Snapchat-maintained GLT fork carries these changes as commits, this
    script outlives the patch files -- it verifies the installed wheel, wherever it was built
    from -- but its docstrings and failure messages should be reworded away from "patches".

Usage:
    python gigl/scripts/verify_glt_patches.py
"""

import os
import subprocess
import sys

import torch
from graphlearn_torch.data import Graph, Topology

# The CSR patch replaces at::_unique with a bitmap count; a column id beyond the id domain the bitmap can
# describe must fall back rather than allocate, and a negative id must raise rather than write out
# of bounds. Both are patch-only behaviours: upstream accepts them silently.
_NEGATIVE_COLUMN_ID = -1


def build_cpu_csr_graph(
    indptr: torch.Tensor,
    indices: torch.Tensor,
    edge_ids: torch.Tensor | None = None,
) -> Graph:
    """Build a CPU ``Graph`` over a ready-made CSR, bypassing ``Topology.__init__``.

    Populating the attributes directly avoids the ``arange(num_edges)`` edge ids
    ``Topology.__init__`` would attach. The CSR reaches the compiled extension exactly as
    given, including a dtype upstream's constructor would upcast.

    Lives here rather than in the test suite because this module must stay importable during an
    image build, before the test dependencies are installed.
    """
    topology = Topology.__new__(Topology)
    topology._layout = "CSR"
    topology._indptr = indptr
    topology._indices = indices
    topology._edge_ids = edge_ids
    topology._edge_weights = None
    graph = Graph.__new__(Graph)
    graph.topo = topology
    graph.mode = "CPU"
    graph.device = None
    graph._graph = None
    graph.lazy_init()
    return graph


def _probe_cpu_random_missing_edge_ids(index_dtype: torch.dtype) -> None:
    """Exercise both CPU random sampler entry points in an isolated process."""
    from graphlearn_torch import py_graphlearn_torch as pywrap

    indptr = torch.tensor([0, 2], dtype=torch.int64)
    indices = torch.tensor([4, 7], dtype=index_dtype)
    seeds = torch.tensor([0], dtype=torch.int64)

    graph_without_ids = build_cpu_csr_graph(indptr, indices)
    sampler = pywrap.CPURandomSampler(graph_without_ids.graph_handler)
    neighbors, counts = sampler.sample(seeds, 2)
    if neighbors.tolist() != [4, 7] or counts.tolist() != [2]:
        raise AssertionError("sampling without edge ids changed")
    try:
        sampler.sample_with_edge(seeds, 1)
    except RuntimeError as error:
        if "requires edge ids" not in str(error):
            raise
    else:
        raise AssertionError("sample_with_edge accepted a graph without edge ids")

    empty_neighbors, empty_counts, empty_ids = sampler.sample_with_edge(seeds, 0)
    if empty_neighbors.numel() or empty_counts.tolist() != [0] or empty_ids.numel():
        raise AssertionError("zero-fanout sampling should not need edge ids")

    empty_graph = build_cpu_csr_graph(
        torch.tensor([0, 0], dtype=torch.int64),
        torch.empty(0, dtype=index_dtype),
    )
    empty_neighbors, empty_counts, empty_ids = pywrap.CPURandomSampler(
        empty_graph.graph_handler
    ).sample_with_edge(seeds, 1)
    if empty_neighbors.numel() or empty_counts.tolist() != [0] or empty_ids.numel():
        raise AssertionError("empty-graph sampling should not need edge ids")

    edge_ids = torch.tensor([10, 11], dtype=torch.int64)
    graph_with_ids = build_cpu_csr_graph(indptr, indices, edge_ids)
    neighbors, counts, sampled_edge_ids = pywrap.CPURandomSampler(
        graph_with_ids.graph_handler
    ).sample_with_edge(seeds, 2)
    if (
        neighbors.tolist() != [4, 7]
        or counts.tolist() != [2]
        or sampled_edge_ids.tolist() != [10, 11]
    ):
        raise AssertionError("sampling with explicit edge ids changed")


def verify_cpu_random_missing_edge_ids() -> bool:
    """Only nonempty ID-less samples must raise without killing the verifier process."""
    results: list[bool] = []
    for dtype_name in ("int32", "int64"):
        result = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--probe-missing-edge-ids",
                dtype_name,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        detail = (
            result.stderr.splitlines()[-1]
            if result.stderr
            else f"child process exited with code {result.returncode}"
        )
        results.append(
            _check(
                f"CPU random sampler: {dtype_name} missing and explicit edge ids",
                result.returncode == 0,
                "" if result.returncode == 0 else detail,
            )
        )
    return all(results)


def _check(name: str, passed: bool, detail: str = "") -> bool:
    print(f"  [{'OK  ' if passed else 'FAIL'}] {name}{': ' + detail if detail else ''}")
    return passed


def verify_bitmap_col_count() -> bool:
    """The hardened distinct-count: exact on valid input, loud on invalid input."""
    indptr = torch.tensor([0, 2, 3, 5], dtype=torch.int64)
    indices = torch.tensor([7, 3, 7, 1, 4], dtype=torch.int64)
    graph = build_cpu_csr_graph(indptr, indices)
    exact = _check(
        "col_count: exact",
        graph.col_count == int(torch.unique(indices).numel()),
        f"{graph.col_count} vs {int(torch.unique(indices).numel())}",
    )

    # Upstream's _unique accepts a negative id; the patched count must reject it, because casting
    # it to an unsigned bitmap offset would write outside the allocation.
    rejects_negative = False
    try:
        build_cpu_csr_graph(
            torch.tensor([0, 1], dtype=torch.int64),
            torch.tensor([_NEGATIVE_COLUMN_ID], dtype=torch.int64),
        )
    except RuntimeError as error:
        rejects_negative = "non-negative" in str(error)
    rejected = _check(
        "col_count: rejects a negative column id",
        rejects_negative,
        "an unpatched wheel accepts this",
    )

    # Same reasoning for a strided view: every sampler reads the column array as flat storage.
    strided = torch.arange(8, dtype=torch.int64)[::2]
    rejects_strided = False
    try:
        build_cpu_csr_graph(torch.tensor([0, 2, 4], dtype=torch.int64), strided)
    except RuntimeError as error:
        rejects_strided = "contiguous" in str(error)
    contiguous = _check(
        "col_count: rejects non-contiguous indices",
        rejects_strided,
        "an unpatched wheel accepts this",
    )
    return exact and rejected and contiguous


def verify_int32_indices() -> bool:
    """int32 columns must be accepted AND sample identically to int64."""
    indptr = torch.tensor([0, 3, 3, 6], dtype=torch.int64)
    columns = [5, 2, 9, 1, 7, 4]
    indices64 = torch.tensor(columns, dtype=torch.int64)
    indices32 = torch.tensor(columns, dtype=torch.int32)

    try:
        graph32 = build_cpu_csr_graph(indptr, indices32)
    except RuntimeError as error:
        return _check("int32: accepts int32 indices", False, str(error).splitlines()[0])
    accepted = _check("int32: accepts int32 indices", True)

    graph64 = build_cpu_csr_graph(indptr, indices64)
    counts_match = _check(
        "int32: col_count matches the int64 graph",
        graph32.col_count == graph64.col_count,
        f"{graph32.col_count} vs {graph64.col_count}",
    )

    # Full fanout (req_num > max degree) makes UniformSample copy rather than draw, so the two
    # graphs are comparable id-by-id. This is the property whose failure is SILENT.
    from graphlearn_torch import py_graphlearn_torch as pywrap

    seeds = torch.tensor([0, 2], dtype=torch.int64)
    neighbors64, degrees64 = pywrap.CPURandomSampler(graph64.graph_handler).sample(
        seeds, 8
    )
    neighbors32, degrees32 = pywrap.CPURandomSampler(graph32.graph_handler).sample(
        seeds, 8
    )
    identical = _check(
        "int32: samples identically to the int64 graph",
        bool(torch.equal(neighbors64, neighbors32))
        and bool(torch.equal(degrees64, degrees32)),
        f"{neighbors32.tolist()} vs {neighbors64.tolist()}",
    )
    int64_out = _check(
        "int32: sampled ids stay int64",
        neighbors32.dtype == torch.int64,
        str(neighbors32.dtype),
    )

    # A sampler that was not taught the layout must raise, not read the nullptr col_idx_.
    rejects = False
    try:
        pywrap.CPUWeightedSampler(graph32.graph_handler).sample(seeds, 2)
    except RuntimeError as error:
        rejects = "int32" in str(error)
    guarded = _check(
        "int32: untaught samplers reject int32 loudly",
        rejects,
        "a silent nullptr read would be the alternative",
    )
    return accepted and counts_match and identical and int64_out and guarded


def _sysv_segments_created_by_this_process() -> int:
    # /proc/sysvipc/shm is system-wide; filtering on the creator pid keeps the count immune to
    # whatever else the build host is doing.
    own_pid = str(os.getpid())
    count = 0
    with open("/proc/sysvipc/shm") as shm_table:
        next(shm_table)
        for line in shm_table:
            fields = line.split()
            if len(fields) > 4 and fields[4] == own_pid:
                count += 1
    return count


def verify_queue_teardown() -> bool:
    """The teardown-unpin patch must be COMPILED IN, and teardown must stay leak-free.

    The runtime payload -- the deleter calling cudaHostUnregister for a mapping this process
    pinned -- cannot be exercised without a CUDA device, and image builds have none. Worse,
    ``pin_memory()`` on a driverless host does not raise: GLT's ``CUDACheckError`` calls
    ``exit(EXIT_FAILURE)``, which would kill this verifier and the build with it. So this
    check NEVER pins unless a device is actually available. Presence of the patched BINARY is
    proven by a compiled capability marker instead (``supports_unpin_on_teardown``, added by
    the same patch to the same .so as the deleter); the unregister BEHAVIOUR is proven by the
    GPU canary probe (pin -> destroy -> repin cycles), which fails on an unpatched wheel.

    What runs everywhere: the deleter still detaches and removes the SysV segment across
    repeated cycles, and the zero-copy ShmData path still holds the mapping open while a
    dequeued message is in flight.
    """
    import pickle

    from graphlearn_torch import py_graphlearn_torch as pywrap

    marker = getattr(pywrap.SampleQueue, "supports_unpin_on_teardown", None)
    compiled_in = _check(
        "teardown: teardown-unpin capability is compiled in",
        marker is not None and bool(marker()),
        "an unpatched wheel lacks this binding",
    )
    if not compiled_in:
        return False

    cuda_usable = torch.cuda.is_available()

    def one_cycle() -> None:
        queue = pywrap.SampleQueue(8, 1 << 20)
        if cuda_usable:
            queue.pin_memory()
            queue.pin_memory()  # second call must be a no-op, not a re-register error
        queue.send({"ids": torch.arange(64, dtype=torch.int64)})
        consumer = pickle.loads(pickle.dumps(queue))
        message = consumer.receive(5000)
        assert torch.equal(message["ids"], torch.arange(64, dtype=torch.int64))
        del message, consumer, queue

    # The leak check is only meaningful if the pid-filtered /proc view can SEE this
    # process's segments at all (an unusual /proc mount from another pid namespace would
    # count zero forever and report any leak as clean). Measure the DELTA the sentinel
    # causes, not an absolute count -- a pre-existing segment attributed to the same
    # numeric pid must not vouch for an invisible sentinel.
    count_before_sentinel = _sysv_segments_created_by_this_process()
    sentinel = pywrap.SampleQueue(8, 1 << 20)
    count_with_sentinel = _sysv_segments_created_by_this_process()
    del sentinel
    count_after_sentinel = _sysv_segments_created_by_this_process()
    observable = _check(
        "teardown: pid filter observes a live segment",
        count_with_sentinel == count_before_sentinel + 1
        and count_after_sentinel == count_before_sentinel,
        f"{count_before_sentinel} -> {count_with_sentinel} -> {count_after_sentinel}",
    )
    if not observable:
        return False

    one_cycle()  # torch lazily allocates a process-level shm singleton on first send
    baseline = _sysv_segments_created_by_this_process()
    for _ in range(20):
        one_cycle()
    leaked = _sysv_segments_created_by_this_process() - baseline
    no_leak = _check(
        "teardown: teardown cycles leak no shm segments",
        leaked <= 0,
        f"{leaked} leaked over 20 cycles"
        if leaked > 0
        else f"20 cycles clean ({'pinned' if cuda_usable else 'unpinned; no CUDA device'})",
    )

    # Dequeue is zero-copy: the received tensors view the segment through ShmData. Destroying
    # BOTH queue objects while the message is still held must leave the data readable -- this
    # ordering is exactly why the unpin lives in the shared_ptr deleter, not in ~ShmQueue.
    producer = pywrap.SampleQueue(8, 1 << 20)
    producer.send({"ids": torch.arange(64, dtype=torch.int64)})
    consumer = pickle.loads(pickle.dumps(producer))
    in_flight = consumer.receive(5000)
    del producer, consumer
    survives = _check(
        "teardown: in-flight message survives queue teardown",
        bool(torch.equal(in_flight["ids"], torch.arange(64, dtype=torch.int64))),
    )
    del in_flight
    return no_leak and survives


def verify_int32_indptr() -> bool:
    """An int32 indptr must be accepted and sample identically to an int64 one.

    ``indptr`` has one entry per row, so narrowing it to int32 halves the array that scales with
    the node-id range. Row and column widths narrow independently, so this checks int32 rows with
    int64 columns and the both-int32 layout GiGL builds. Identical sampling is the property whose
    failure is silent: a reader that mistook int32 offsets for int64 would sample the wrong rows.
    """
    from graphlearn_torch import py_graphlearn_torch as pywrap

    indptr_values = [0, 3, 3, 6]
    column_values = [5, 2, 9, 1, 7, 4]
    edge_id_values = [10, 11, 12, 13, 14, 15]
    indptr_int64 = torch.tensor(indptr_values, dtype=torch.int64)
    indptr_int32 = torch.tensor(indptr_values, dtype=torch.int32)
    columns_int64 = torch.tensor(column_values, dtype=torch.int64)
    columns_int32 = torch.tensor(column_values, dtype=torch.int32)
    edge_ids = torch.tensor(edge_id_values, dtype=torch.int64)
    seeds = torch.tensor([0, 1, 2], dtype=torch.int64)
    # Above the largest degree, so sampling copies each row instead of drawing from it.
    fanout = 8

    try:
        graph_int32_rows = build_cpu_csr_graph(
            indptr_int32, columns_int64, edge_ids=edge_ids
        )
    except RuntimeError as error:
        return _check(
            "int32 indptr: accepts int32 indptr", False, str(error).splitlines()[0]
        )
    accepted = _check("int32 indptr: accepts int32 indptr", True)

    graph_int64_rows = build_cpu_csr_graph(
        indptr_int64, columns_int64, edge_ids=edge_ids
    )
    expected_neighbors, expected_counts = pywrap.CPURandomSampler(
        graph_int64_rows.graph_handler
    ).sample(seeds, fanout)
    expected_with_edges = pywrap.CPURandomSampler(
        graph_int64_rows.graph_handler
    ).sample_with_edge(seeds, fanout)

    def matches_int64_rows(graph: Graph) -> tuple[bool, str]:
        sampler = pywrap.CPURandomSampler(graph.graph_handler)
        neighbors, counts = sampler.sample(seeds, fanout)
        with_edges = sampler.sample_with_edge(seeds, fanout)
        identical = (
            bool(torch.equal(neighbors, expected_neighbors))
            and bool(torch.equal(counts, expected_counts))
            and all(
                bool(torch.equal(actual, expected))
                for actual, expected in zip(with_edges, expected_with_edges)
            )
        )
        return identical, f"{neighbors.tolist()} vs {expected_neighbors.tolist()}"

    rows_identical = _check(
        "int32 indptr: int32 rows with int64 columns sample identically to int64 rows",
        *matches_int64_rows(graph_int32_rows),
    )
    graph_both_int32 = build_cpu_csr_graph(
        indptr_int32, columns_int32, edge_ids=edge_ids
    )
    both_identical = _check(
        "int32 indptr: int32 rows with int32 columns sample identically to int64 rows",
        *matches_int64_rows(graph_both_int32),
    )
    neighbors_int32_rows, _ = pywrap.CPURandomSampler(
        graph_int32_rows.graph_handler
    ).sample(seeds, fanout)
    ids_stay_int64 = _check(
        "int32 indptr: sampled ids stay int64",
        neighbors_int32_rows.dtype == torch.int64,
        str(neighbors_int32_rows.dtype),
    )

    # A sampler that was not taught the int32 row layout must raise rather than read the null int64
    # row pointer.
    rejects = False
    try:
        pywrap.CPUWeightedSampler(graph_int32_rows.graph_handler).sample(seeds, 2)
    except RuntimeError as error:
        # The 0003 guard's wording, so the 0001 column-id rejection cannot satisfy this check.
        rejects = "int32 row-pointer" in str(error)
    untaught_samplers_reject = _check(
        "int32 indptr: untaught samplers reject int32 rows loudly",
        rejects,
        "a silent null read would be the alternative",
    )
    return (
        accepted
        and rows_identical
        and both_identical
        and ids_stay_int64
        and untaught_samplers_reject
    )


def main() -> int:
    print(f"Verifying GLT patches against {Graph.__module__}")
    results = {
        "0001-glt-csr-col-count-and-int32-indices (col_count)": verify_bitmap_col_count(),
        "0001-glt-csr-col-count-and-int32-indices (int32)": verify_int32_indices(),
        "0001-glt-csr-col-count-and-int32-indices (missing edge ids)": verify_cpu_random_missing_edge_ids(),
        "0002-glt-unpin-shm-queue-on-teardown": verify_queue_teardown(),
        "0003-glt-int32-indptr": verify_int32_indptr(),
    }
    failed = [name for name, passed in results.items() if not passed]
    if failed:
        print(
            f"\nFATAL: {failed} did not take effect in the installed graphlearn_torch. The patch "
            f"files applied to the source tree, so the wheel that got INSTALLED is not the one "
            f"that was built from it -- check for a stale build directory or a second wheel on "
            f"the path. Shipping this image could OOM during graph initialization, reject an "
            f"int32 topology, or crash on a missing edge-id request."
        )
        return 1
    print("\nAll GLT patches verified live in the installed graphlearn_torch.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe-missing-edge-ids":
        _probe_cpu_random_missing_edge_ids(getattr(torch, sys.argv[2]))
    else:
        sys.exit(main())
