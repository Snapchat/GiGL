// Python bindings for PPRForwardPush.
//
// Pure C++ algorithm lives in ppr_forward_push.{h,cpp}; this file only handles
// type conversion between Python (pybind11) and C++ types, then delegates to
// the C++ implementation.

#include <pybind11/stl.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <unordered_map>

#include "ppr_forward_push.h"

namespace py = pybind11;

namespace gigl {

// pushResiduals receives Python-owned containers. pybind converts the
// dict[int, NeighborFetchTensors] argument into NeighborFetchMap while the GIL
// is held, before this wrapper runs; release only around the C++ state update.
static void pushResidualsWrapper(PPRForwardPush& state, const NeighborFetchMap& fetchedByEtypeId) {
    // C++ push only uses tensor accessor/data_ptr APIs — GIL-safe to release.
    // Releasing here lets the asyncio event loop process RPC completion callbacks
    // from other concurrent PPR coroutines while this push runs.
    // REQUIREMENT: no other thread may read or modify fetchedByEtypeId or the
    // underlying tensor data while the GIL is released.  The caller (Python) must
    // not alias or mutate the fetched map until push_residuals returns.
    {
        py::gil_scoped_release release;
        state.pushResiduals(fetchedByEtypeId);
    }
}

static std::optional<std::unordered_map<int32_t, torch::Tensor>> drainQueueWrapper(PPRForwardPush& state) {
    std::optional<std::unordered_map<int32_t, torch::Tensor>> queueDrainResult;
    // drainQueue mutates only this PPRForwardPush instance and materializes CPU
    // tensors for frontier node IDs. pybind converts those tensor handles back
    // to Python tensors after return without copying the underlying storage.
    {
        py::gil_scoped_release release;
        queueDrainResult = state.drainQueue();
    }
    return queueDrainResult;
}

static PPRExtractResult extractTopKWithResidualTopUpWrapper(PPRForwardPush& state,
                                                            int32_t maxPPRNodes,
                                                            bool enableResidualTopUp) {
    PPRExtractResult result;
    // Extraction walks C++ state and builds torch tensors. Returning through
    // pybind creates Python container/wrapper objects, not tensor data copies.
    {
        py::gil_scoped_release release;
        result = state.extractTopKWithResidualTopUp(maxPPRNodes, enableResidualTopUp);
    }
    return result;
}

static TypedPPRQueueDrainResult drainTypedPPRChannelQueuesWrapper(const py::sequence& states,
                                                                  const std::vector<int32_t>& fetchIterationCounts,
                                                                  int32_t maxFetchIterations) {
    std::vector<PPRForwardPush*> statePtrs;
    statePtrs.reserve(py::len(states));
    // Sequence iteration and casting touch Python objects, so keep the GIL
    // while copying raw C++ state pointers out of the Python container.
    for (py::handle stateObj : states) {
        statePtrs.push_back(&stateObj.cast<PPRForwardPush&>());
    }

    // C++ typed drain only reads/mutates PPRForwardPush states and builds C++
    // containers. Reacquire the GIL before pybind converts the returned struct.
    // REQUIREMENT: no other thread may read or mutate these channel states
    // while the GIL is released. The typed sampler drains and pushes each
    // channel in a single sequenced loop iteration.
    TypedPPRQueueDrainResult queueDrainResult;
    {
        py::gil_scoped_release release;
        queueDrainResult = drainTypedPPRChannelQueues(statePtrs, fetchIterationCounts, maxFetchIterations);
    }
    // Pybind converts the returned struct's C++ containers into Python objects.
    // Tensor values are handles, so this does not copy tensor storage across the
    // Python/C++ boundary.
    return queueDrainResult;
}

static PPRExtractResult extractTypedTopKWithResidualTopUpWrapper(const py::sequence& states,
                                                                 const std::vector<int32_t>& channelTargetCounts,
                                                                 bool enableResidualTopUp) {
    std::vector<PPRForwardPush*> statePtrs;
    statePtrs.reserve(py::len(states));
    // Sequence iteration and casting touch Python objects, so keep the GIL
    // while copying raw C++ state pointers out of the Python container.
    for (py::handle stateObj : states) {
        statePtrs.push_back(&stateObj.cast<PPRForwardPush&>());
    }

    // C++ extraction only reads the completed channel states and builds C++
    // tensors/containers. Reacquire the GIL before pybind converts the return.
    PPRExtractResult result;
    {
        py::gil_scoped_release release;
        result = extractTypedTopKWithResidualTopUp(statePtrs, channelTargetCounts, enableResidualTopUp);
    }
    return result;
}

static std::unordered_map<int32_t, torch::Tensor> selectedNodeTensorsFromDict(
    const py::dict& selectedNodeIdsByNodeTypeId) {
    std::unordered_map<int32_t, torch::Tensor> selectedNodeTensorsByNodeTypeId;
    for (auto item : selectedNodeIdsByNodeTypeId) {
        selectedNodeTensorsByNodeTypeId[item.first.cast<int32_t>()] = item.second.cast<torch::Tensor>();
    }
    return selectedNodeTensorsByNodeTypeId;
}

static std::vector<const PPRForwardPush*> statePointersFromSequence(const py::sequence& states) {
    std::vector<const PPRForwardPush*> statePtrs;
    statePtrs.reserve(py::len(states));
    for (py::handle stateObj : states) {
        statePtrs.push_back(&stateObj.cast<PPRForwardPush&>());
    }
    return statePtrs;
}

static OriginalEdgeExtractResult extractOriginalEdgesFromPPRCachesWrapper(const py::sequence& states,
                                                                          const py::dict& selectedNodeIdsByNodeTypeId,
                                                                          bool includeEdgeIds) {
    std::vector<const PPRForwardPush*> statePtrs = statePointersFromSequence(states);
    auto selectedNodeTensorsByNodeTypeId = selectedNodeTensorsFromDict(selectedNodeIdsByNodeTypeId);

    // Pybind converts the returned map into dict[int, OriginalEdgeExtractTensors];
    // the optional edge_ids field becomes None when absent. Tensor values are
    // handles, so no storage is copied across the Python/C++ boundary.
    OriginalEdgeExtractResult result;
    {
        py::gil_scoped_release release;
        result = extractOriginalEdgesFromPPRCaches(statePtrs, selectedNodeTensorsByNodeTypeId, includeEdgeIds);
    }
    return result;
}

static std::vector<OriginalEdgeExtractResult> extractOriginalEdgesFromPPRCachesPerStateWrapper(
    const py::sequence& states, const py::dict& selectedNodeIdsByNodeTypeId, bool includeEdgeIds) {
    std::vector<const PPRForwardPush*> statePtrs = statePointersFromSequence(states);
    auto selectedNodeTensorsByNodeTypeId = selectedNodeTensorsFromDict(selectedNodeIdsByNodeTypeId);

    std::vector<OriginalEdgeExtractResult> results;
    {
        py::gil_scoped_release release;
        results = extractOriginalEdgesFromPPRCachesPerState(statePtrs, selectedNodeTensorsByNodeTypeId, includeEdgeIds);
    }
    return results;
}

} // namespace gigl

// TORCH_EXTENSION_NAME is set by PyTorch's build system to match the Python
// module name derived from this file's path (e.g. "ppr_forward_push").
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // Input databag: one edge type's fetched neighbor payload. Constructible from
    // Python with edge_ids defaulting to None for callers that omit edge IDs.
    py::class_<gigl::NeighborFetchTensors>(m, "NeighborFetchTensors")
        .def(py::init([](torch::Tensor nodeIds,
                         torch::Tensor flatNeighborIds,
                         torch::Tensor counts,
                         std::optional<torch::Tensor> edgeIds) {
                 return gigl::NeighborFetchTensors{
                     std::move(nodeIds), std::move(flatNeighborIds), std::move(counts), std::move(edgeIds)};
             }),
             py::arg("node_ids"),
             py::arg("flat_neighbor_ids"),
             py::arg("counts"),
             py::arg("edge_ids") = py::none())
        .def_readonly("node_ids", &gigl::NeighborFetchTensors::nodeIds)
        .def_readonly("flat_neighbor_ids", &gigl::NeighborFetchTensors::flatNeighborIds)
        .def_readonly("counts", &gigl::NeighborFetchTensors::counts)
        .def_readonly("edge_ids", &gigl::NeighborFetchTensors::edgeIds);

    // Output databag: one node type's PPR extraction output.
    py::class_<gigl::PPRExtractTensors>(m, "PPRExtractTensors")
        .def_readonly("ids", &gigl::PPRExtractTensors::ids)
        .def_readonly("weights", &gigl::PPRExtractTensors::weights)
        .def_readonly("valid_counts", &gigl::PPRExtractTensors::validCounts)
        .def_readonly("is_expanded", &gigl::PPRExtractTensors::isExpanded);

    // Output databag: one edge type's original-edge extraction output.
    py::class_<gigl::OriginalEdgeExtractTensors>(m, "OriginalEdgeExtractTensors")
        .def_readonly("rows", &gigl::OriginalEdgeExtractTensors::rows)
        .def_readonly("cols", &gigl::OriginalEdgeExtractTensors::cols)
        .def_readonly("edge_ids", &gigl::OriginalEdgeExtractTensors::edgeIds);

    // Output databag: batched typed-PPR channel drain result.
    py::class_<gigl::TypedPPRQueueDrainResult>(m, "TypedPPRQueueDrainResult")
        .def_readonly("drained_channel_indices", &gigl::TypedPPRQueueDrainResult::drainedChannelIndices)
        .def_readonly("fetch_channel_indices", &gigl::TypedPPRQueueDrainResult::fetchChannelIndices)
        .def_readonly("edge_type_ids_by_fetch_channel", &gigl::TypedPPRQueueDrainResult::edgeTypeIdsByFetchChannel)
        .def_readonly("unioned_node_ids_by_edge_type_id", &gigl::TypedPPRQueueDrainResult::unionedNodeIdsByEdgeTypeId);

    py::class_<gigl::PPRForwardPush>(m, "PPRForwardPush")
        .def(py::init<torch::Tensor,
                      int32_t,
                      double,
                      double,
                      std::vector<std::vector<int32_t>>,
                      std::vector<int32_t>,
                      std::vector<torch::Tensor>>(),
             // Constructor argument conversion happens before the C++ body; the
             // body only initializes PPR state and can run without the GIL.
             py::call_guard<py::gil_scoped_release>())
        .def("drain_queue", gigl::drainQueueWrapper)
        .def("push_residuals", gigl::pushResidualsWrapper)
        .def("extract_top_k_with_residual_top_up",
             &gigl::extractTopKWithResidualTopUpWrapper,
             py::arg("max_ppr_nodes"),
             py::arg("enable_residual_topup"));
    m.def("drain_typed_ppr_channel_queues",
          &gigl::drainTypedPPRChannelQueuesWrapper,
          py::arg("states"),
          py::arg("fetch_iteration_counts"),
          py::arg("max_fetch_iterations") = -1);
    m.def("extract_typed_top_k_with_residual_top_up",
          &gigl::extractTypedTopKWithResidualTopUpWrapper,
          py::arg("states"),
          py::arg("channel_target_counts"),
          py::arg("enable_residual_topup"));
    m.def("extract_original_edges_from_ppr_caches",
          &gigl::extractOriginalEdgesFromPPRCachesWrapper,
          py::arg("states"),
          py::arg("selected_node_ids_by_node_type_id"),
          py::arg("include_edge_ids"));
    m.def("extract_original_edges_from_ppr_caches_per_state",
          &gigl::extractOriginalEdgesFromPPRCachesPerStateWrapper,
          py::arg("states"),
          py::arg("selected_node_ids_by_node_type_id"),
          py::arg("include_edge_ids"));
}
