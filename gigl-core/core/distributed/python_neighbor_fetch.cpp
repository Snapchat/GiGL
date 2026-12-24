// Python bindings for the native neighbor fetch server and client, and the native feature fetch client.
//
// Every binding that can block, or drop tensors, runs with the GIL released: the server constructor (only around the
// construction itself), stop and destructor path, and the client's submit, takeCompletions, shutdown, flushNow,
// takeCounters and destructor path. The transport threads never take the GIL and never call Python. Arguments are
// converted (and their tensors referenced) before the GIL is released, and results are converted after it is taken
// again, so no tensor reference is created or dropped by a Python object without the GIL.

#include <pybind11/stl.h>
#include <torch/extension.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "distributed/feature_fetch_client.h"
#include "distributed/feature_messages.h"
#include "distributed/fetch_server.h"
#include "distributed/neighbor_fetch_client.h"
#include "distributed/neighbor_messages.h"
#include "distributed/partition_routing.h"
#include "distributed/served_feature_types.h"
#include "networking/service_client.h"
#include "networking/wire_format.h"

namespace py = pybind11;

namespace {

// Deletes an object with the GIL released, so the destructor's joins and tensor releases never hold it.
template<typename T>
struct ReleaseGilDeleter {
    void operator()(T* object) const {
        py::gil_scoped_release release;
        delete object;
    }
};

template<typename T>
using ReleaseGilPtr = std::unique_ptr<T, ReleaseGilDeleter<T>>;

uint16_t toPort(int64_t port) {
    if (port < 0 || port > 65535) {
        throw std::invalid_argument("port must be in [0, 65535]");
    }
    return static_cast<uint16_t>(port);
}

py::object toPythonRows(const gigl::distributed::FetchRows& rows) {
    py::object edgeIds = py::none();
    if (rows.edgeIds.has_value()) {
        edgeIds = py::cast(*rows.edgeIds);
    }
    return py::make_tuple(rows.neighbors, rows.counts, edgeIds);
}

py::object toPythonFeatureRows(const gigl::distributed::FeatureRowsOutput& rows) {
    return py::make_tuple(rows.nodeLabels, rows.raw, rows.packed);
}

// Python holds a FeatureStoreMask as a plain int; these two functions are the only casts between the two.
uint32_t toPythonMask(gigl::distributed::FeatureStoreMask storeMask) {
    return static_cast<uint32_t>(storeMask);
}

gigl::distributed::FeatureStoreMask toStoreMask(uint32_t pythonMask) {
    return static_cast<gigl::distributed::FeatureStoreMask>(pythonMask);
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace gigl::distributed;
    using gigl::networking::kDefaultMaxFrameBytes;
    using gigl::networking::PeerAddress;

    m.doc() = "A TCP neighbor fetch server and client: remote one-hop neighbor lookups without the interpreter lock.";

    m.def(
        "schema_fingerprint",
        [](const std::vector<std::string>& edgeTypeKeys, const std::string& edgeDirection, int32_t numPartitions) {
            return schemaFingerprint(edgeTypeKeys, edgeDirection, numPartitions);
        },
        py::arg("edge_type_keys"),
        py::arg("edge_direction"),
        py::arg("num_partitions"));

    py::class_<ServedEdgeType>(m, "ServedEdgeType")
        .def(py::init([](std::string key,
                         torch::Tensor indptr,
                         torch::Tensor indices,
                         std::optional<torch::Tensor> edgeIds,
                         int64_t compressedIdOffset) {
                 return ServedEdgeType{
                     std::move(key), std::move(indptr), std::move(indices), std::move(edgeIds), compressedIdOffset};
             }),
             py::kw_only(),
             py::arg("key"),
             py::arg("indptr"),
             py::arg("indices"),
             py::arg("edge_ids"),
             py::arg("compressed_id_offset"))
        .def_readonly("key", &ServedEdgeType::key);

    m.attr("FEATURE_STORE_NODE_LABELS") = toPythonMask(FeatureStoreMask::NodeLabels);
    m.attr("FEATURE_STORE_RAW") = toPythonMask(FeatureStoreMask::Raw);
    m.attr("FEATURE_STORE_PACKED") = toPythonMask(FeatureStoreMask::Packed);

    py::class_<FeatureStoreColumns>(m, "FeatureStoreColumns")
        .def(py::init([](torch::Tensor values, int64_t idOffset) {
                 return FeatureStoreColumns{std::move(values), idOffset};
             }),
             py::kw_only(),
             py::arg("values"),
             py::arg("id_offset"))
        .def_readonly("values", &FeatureStoreColumns::values)
        .def_readonly("id_offset", &FeatureStoreColumns::idOffset);

    py::class_<ServedFeatureType>(m, "ServedFeatureType")
        .def(py::init([](std::string key,
                         std::optional<FeatureStoreColumns> nodeLabels,
                         std::optional<FeatureStoreColumns> raw,
                         std::optional<FeatureStoreColumns> packed) {
                 return ServedFeatureType{std::move(key), std::move(nodeLabels), std::move(raw), std::move(packed)};
             }),
             py::kw_only(),
             py::arg("key"),
             py::arg("node_labels"),
             py::arg("raw"),
             py::arg("packed"))
        .def_readonly("key", &ServedFeatureType::key)
        .def_readonly("node_labels", &ServedFeatureType::nodeLabels)
        .def_readonly("raw", &ServedFeatureType::raw)
        .def_readonly("packed", &ServedFeatureType::packed);

    m.def(
        "feature_schema_fingerprint",
        [](const std::vector<ServedFeatureType>& featureTypes, int32_t numPartitions) {
            return featureSchemaFingerprint(schemasOf(validateFeatureTypes(featureTypes)), numPartitions);
        },
        py::arg("feature_types"),
        py::arg("num_partitions"));

    py::class_<FetchServer, ReleaseGilPtr<FetchServer>>(m, "FetchServer")
        .def(py::init([](int32_t partitionIndex,
                         int32_t numPartitions,
                         std::string edgeDirection,
                         std::vector<ServedEdgeType> edgeTypes,
                         std::string bindHost,
                         int64_t port,
                         int32_t ioThreads,
                         int32_t lookupThreads,
                         std::optional<uint32_t> seed,
                         uint64_t maxFrameBytes,
                         std::vector<ServedFeatureType> featureTypes,
                         int32_t featureThreads,
                         uint64_t maxInFlightFeatureResponseBytes,
                         int32_t writeStallTimeoutSeconds) {
                 FetchServerConfig config;
                 config.partitionIndex = partitionIndex;
                 config.numPartitions = numPartitions;
                 config.edgeDirection = std::move(edgeDirection);
                 config.edgeTypes = std::move(edgeTypes);
                 config.bindHost = std::move(bindHost);
                 config.port = toPort(port);
                 config.ioThreads = ioThreads;
                 config.lookupThreads = lookupThreads;
                 config.seed = seed;
                 config.maxFrameBytes = maxFrameBytes;
                 config.featureTypes = std::move(featureTypes);
                 config.featureThreads = featureThreads;
                 config.maxInFlightFeatureResponseBytes = maxInFlightFeatureResponseBytes;
                 config.writeStallTimeoutSeconds = static_cast<double>(writeStallTimeoutSeconds);
                 // The GIL is released only around the construction, which binds sockets and starts threads. A
                 // call_guard on this py::init would also cover pybind11's own instance registration, which
                 // changes global state that only the GIL protects. Every Python argument was converted before
                 // this point and nothing in the scope touches a Python object. If the constructor throws, the
                 // GIL is taken again before the exception becomes a Python one, and nothing has been allocated.
                 FetchServer* server = nullptr;
                 {
                     py::gil_scoped_release release;
                     server = new FetchServer(std::move(config));
                 }
                 return ReleaseGilPtr<FetchServer>(server);
             }),
             py::kw_only(),
             py::arg("partition_index"),
             py::arg("num_partitions"),
             py::arg("edge_direction"),
             py::arg("edge_types"),
             py::arg("bind_host") = "0.0.0.0",
             py::arg("port") = 0,
             py::arg("io_threads") = 4,
             py::arg("lookup_threads") = 16,
             py::arg("seed") = py::none(),
             py::arg("max_frame_bytes") = kDefaultMaxFrameBytes,
             py::arg("feature_types") = std::vector<ServedFeatureType>(),
             py::arg("feature_threads") = 8,
             py::arg("max_in_flight_feature_response_bytes") = 2ULL << 30,
             py::arg("write_stall_timeout_seconds") = 60)
        .def("port", &FetchServer::port)
        .def("stop", &FetchServer::stop, py::call_guard<py::gil_scoped_release>())
        .def("take_counters", &FetchServer::takeCounters);

    py::class_<PartitionBookView>(m, "PartitionBookView").def(py::init<torch::Tensor>(), py::arg("upper_bounds"));

    py::class_<LocalEdgeType>(m, "LocalEdgeType")
        .def(py::init([](std::string key,
                         torch::Tensor indptr,
                         torch::Tensor indices,
                         std::optional<torch::Tensor> edgeIds,
                         int64_t compressedIdOffset,
                         int32_t sourceNodeTypeIndex) {
                 return LocalEdgeType{std::move(key),
                                      std::move(indptr),
                                      std::move(indices),
                                      std::move(edgeIds),
                                      compressedIdOffset,
                                      sourceNodeTypeIndex};
             }),
             py::kw_only(),
             py::arg("key"),
             py::arg("indptr"),
             py::arg("indices"),
             py::arg("edge_ids"),
             py::arg("compressed_id_offset"),
             py::arg("source_node_type_index"))
        .def_readonly("key", &LocalEdgeType::key);

    py::class_<PeerAddress>(m, "PeerAddress")
        .def(py::init([](std::string host, int64_t port, int32_t partitionIndex) {
                 return PeerAddress{std::move(host), toPort(port), partitionIndex};
             }),
             py::kw_only(),
             py::arg("host"),
             py::arg("port"),
             py::arg("partition_index"))
        .def_readonly("host", &PeerAddress::host)
        .def_readonly("port", &PeerAddress::port)
        .def_readonly("partition_index", &PeerAddress::partitionIndex);

    py::class_<FetchCompletion>(m, "FetchCompletion")
        .def_readonly("token", &FetchCompletion::token)
        .def_readonly("error_message", &FetchCompletion::errorMessage)
        .def_property_readonly("rows_by_edge_type_index",
                               [](const FetchCompletion& completion) {
                                   py::list rows;
                                   for (const auto& [edgeTypeIndex, edgeTypeRows] : completion.rowsByEdgeTypeIndex) {
                                       rows.append(py::make_tuple(edgeTypeIndex, toPythonRows(edgeTypeRows)));
                                   }
                                   return rows;
                               })
        .def_readonly("stats", &FetchCompletion::stats);

    py::class_<SubmitGate, std::shared_ptr<SubmitGate>>(m, "_SubmitGate")
        .def(py::init<>())
        .def("open", &SubmitGate::open)
        .def("is_waiting", &SubmitGate::isWaiting);

    py::class_<NeighborFetchClient, ReleaseGilPtr<NeighborFetchClient>>(m, "NeighborFetchClient")
        .def(py::init([](int32_t partitionIndex,
                         int32_t numPartitions,
                         std::string edgeDirection,
                         std::vector<LocalEdgeType> edgeTypes,
                         std::vector<PartitionBookView> partitionBookByNodeTypeIndex,
                         std::vector<PeerAddress> peers,
                         bool withEdge,
                         double requestTimeoutSeconds,
                         std::optional<int32_t> mergeWindowMicroseconds,
                         std::optional<uint32_t> seed,
                         uint64_t maxFrameBytes,
                         std::shared_ptr<SubmitGate> testSubmitGate) {
                 NeighborFetchClientConfig config;
                 config.partitionIndex = partitionIndex;
                 config.numPartitions = numPartitions;
                 config.edgeDirection = std::move(edgeDirection);
                 config.edgeTypes = std::move(edgeTypes);
                 config.partitionBookByNodeTypeIndex = std::move(partitionBookByNodeTypeIndex);
                 config.peers = std::move(peers);
                 config.withEdge = withEdge;
                 config.requestTimeoutSeconds = requestTimeoutSeconds;
                 config.mergeWindowMicroseconds = mergeWindowMicroseconds;
                 config.seed = seed;
                 config.maxFrameBytes = maxFrameBytes;
                 config.testSubmitGate = std::move(testSubmitGate);
                 return ReleaseGilPtr<NeighborFetchClient>(new NeighborFetchClient(std::move(config)));
             }),
             py::kw_only(),
             py::arg("partition_index"),
             py::arg("num_partitions"),
             py::arg("edge_direction"),
             py::arg("edge_types"),
             py::arg("partition_book_by_node_type_index"),
             py::arg("peers"),
             py::arg("with_edge"),
             py::arg("request_timeout_seconds"),
             py::arg("merge_window_microseconds"),
             py::arg("seed"),
             py::arg("max_frame_bytes") = kDefaultMaxFrameBytes,
             py::arg("_test_submit_gate") = py::none())
        .def(
            "submit",
            [](NeighborFetchClient& client,
               uint64_t token,
               const std::vector<std::pair<int32_t, torch::Tensor>>& idsByEdgeTypeIndex,
               int64_t requestedNeighborsPerId) { client.submit(token, idsByEdgeTypeIndex, requestedNeighborsPerId); },
            py::kw_only(),
            py::arg("token"),
            py::arg("ids_by_edge_type_index"),
            py::arg("requested_neighbors_per_id"),
            py::call_guard<py::gil_scoped_release>())
        .def("completion_file_descriptor", &NeighborFetchClient::completionFileDescriptor)
        .def("take_completions", &NeighborFetchClient::takeCompletions, py::call_guard<py::gil_scoped_release>())
        .def("shutdown", &NeighborFetchClient::shutdown, py::call_guard<py::gil_scoped_release>())
        .def("num_pending_fetches", &NeighborFetchClient::numPendingFetches)
        .def("take_counters", &NeighborFetchClient::takeCounters, py::call_guard<py::gil_scoped_release>())
        .def("flush_now", &NeighborFetchClient::flushNow, py::call_guard<py::gil_scoped_release>());

    py::class_<LocalFeatureType>(m, "LocalFeatureType")
        .def(py::init([](ServedFeatureType served, PartitionBookView partitionBook) {
                 return LocalFeatureType{std::move(served), std::move(partitionBook)};
             }),
             py::kw_only(),
             py::arg("served"),
             py::arg("partition_book"));

    py::class_<FeatureFetchCompletion>(m, "FeatureFetchCompletion")
        .def_readonly("token", &FeatureFetchCompletion::token)
        .def_readonly("error_message", &FeatureFetchCompletion::errorMessage)
        .def_property_readonly("rows_by_item",
                               [](const FeatureFetchCompletion& completion) {
                                   py::list rows;
                                   for (const FeatureRowsOutput& itemRows : completion.rowsByItem) {
                                       rows.append(toPythonFeatureRows(itemRows));
                                   }
                                   return rows;
                               })
        .def_readonly("stats", &FeatureFetchCompletion::stats);

    py::class_<FeatureFetchClient, ReleaseGilPtr<FeatureFetchClient>>(m, "FeatureFetchClient")
        .def(py::init([](int32_t partitionIndex,
                         int32_t numPartitions,
                         std::vector<LocalFeatureType> featureTypes,
                         std::vector<PeerAddress> peers,
                         double requestTimeoutSeconds,
                         uint64_t maxFrameBytes,
                         int32_t connectionsPerPeer,
                         std::shared_ptr<SubmitGate> testSubmitGate) {
                 FeatureFetchClientConfig config;
                 config.partitionIndex = partitionIndex;
                 config.numPartitions = numPartitions;
                 config.featureTypes = std::move(featureTypes);
                 config.peers = std::move(peers);
                 config.requestTimeoutSeconds = requestTimeoutSeconds;
                 config.maxFrameBytes = maxFrameBytes;
                 config.connectionsPerPeer = connectionsPerPeer;
                 config.testSubmitGate = std::move(testSubmitGate);
                 // As for the server: the GIL is released only around the construction, which starts a thread. If it
                 // throws, the GIL is taken again before the exception becomes a Python one.
                 FeatureFetchClient* client = nullptr;
                 {
                     py::gil_scoped_release release;
                     client = new FeatureFetchClient(std::move(config));
                 }
                 return ReleaseGilPtr<FeatureFetchClient>(client);
             }),
             py::kw_only(),
             py::arg("partition_index"),
             py::arg("num_partitions"),
             py::arg("feature_types"),
             py::arg("peers"),
             py::arg("request_timeout_seconds"),
             py::arg("max_frame_bytes") = kDefaultMaxFrameBytes,
             py::arg("connections_per_peer") = 1,
             py::arg("_test_submit_gate") = py::none())
        .def(
            "submit",
            [](FeatureFetchClient& client,
               uint64_t token,
               const std::vector<std::tuple<int32_t, uint32_t, torch::Tensor>>& items) {
                std::vector<FeatureFetchItem> fetchItems;
                fetchItems.reserve(items.size());
                for (const auto& [featureTypeIndex, storeMask, ids] : items) {
                    fetchItems.push_back(FeatureFetchItem{featureTypeIndex, toStoreMask(storeMask), ids});
                }
                client.submit(token, fetchItems);
            },
            py::kw_only(),
            py::arg("token"),
            py::arg("items"),
            py::call_guard<py::gil_scoped_release>())
        .def("completion_file_descriptor", &FeatureFetchClient::completionFileDescriptor)
        .def("take_completions", &FeatureFetchClient::takeCompletions, py::call_guard<py::gil_scoped_release>())
        .def("shutdown", &FeatureFetchClient::shutdown, py::call_guard<py::gil_scoped_release>())
        .def("num_pending_fetches", &FeatureFetchClient::numPendingFetches)
        .def("take_counters", &FeatureFetchClient::takeCounters, py::call_guard<py::gil_scoped_release>());
}
