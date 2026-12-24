#include "distributed/neighbor_service.h"

#include <chrono>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace gigl::distributed {
namespace {

std::vector<int64_t> toInt64Vector(const torch::Tensor& tensor) {
    const torch::Tensor contiguous = tensor.to(torch::kInt64).contiguous();
    const int64_t* begin = contiguous.data_ptr<int64_t>();
    return {begin, begin + contiguous.numel()};
}

} // namespace

NeighborService::NeighborService(const std::vector<ServedEdgeType>& edgeTypes,
                                 std::string_view edgeDirection,
                                 int32_t numPartitions) {
    std::vector<std::string> keys;
    keys.reserve(edgeTypes.size());
    _servedCsrs.reserve(edgeTypes.size());
    for (const ServedEdgeType& edgeType : edgeTypes) {
        if (!keys.empty() && !(keys.back() < edgeType.key)) {
            throw std::invalid_argument("FetchServer: edge type keys must be strictly sorted and unique");
        }
        keys.push_back(edgeType.key);
        _servedCsrs.push_back({gigl::makeRegisteredCsr(edgeType.indptr,
                                                       edgeType.indices,
                                                       edgeType.edgeIds,
                                                       /*edgeWeights=*/std::nullopt,
                                                       edgeType.compressedIdOffset,
                                                       /*withEdge=*/true),
                               gigl::makeRegisteredCsr(edgeType.indptr,
                                                       edgeType.indices,
                                                       edgeType.edgeIds,
                                                       /*edgeWeights=*/std::nullopt,
                                                       edgeType.compressedIdOffset,
                                                       /*withEdge=*/false)});
    }
    _schemaFingerprint = distributed::schemaFingerprint(keys, edgeDirection, numPartitions);
}

networking::PreparedReply NeighborService::prepare(const networking::FrameHeader& header,
                                                   networking::PayloadView payload) {
    // Shared, because the closure of a std::function must be copyable.
    const auto request = std::make_shared<NeighborRequest>(NeighborRequest::decode(header, payload));
    int64_t idCount = 0;
    for (const NeighborSubRequest& subRequest : request->subRequests) {
        if (subRequest.edgeTypeId >= _servedCsrs.size()) {
            throw networking::ProtocolError("edge type id out of range");
        }
        idCount += static_cast<int64_t>(subRequest.ids.size());
    }
    _frames.fetch_add(1);
    _subRequests.fetch_add(static_cast<int64_t>(request->subRequests.size()));
    _ids.fetch_add(idCount);
    return {/*budgetBytes=*/0, [this, request, requestId = header.requestId] {
                const auto start = std::chrono::steady_clock::now();
                networking::SendBuffer frame(lookup(*request).encode(requestId));
                const auto elapsed = std::chrono::steady_clock::now() - start;
                _lookupMicroseconds.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
                return frame;
            }};
}

NeighborResponse NeighborService::lookup(NeighborRequest& request) const {
    NeighborResponse response{request.withEdgeIds, {}};
    response.subResponses.reserve(request.subRequests.size());
    for (NeighborSubRequest& subRequest : request.subRequests) {
        const ServedCsr& served = _servedCsrs[subRequest.edgeTypeId];
        const gigl::RegisteredCsr& csr = request.withEdgeIds ? served.withEdgeIds : served.withoutEdgeIds;
        const auto idCount = static_cast<int64_t>(subRequest.ids.size());
        // from_blob rejects the null data pointer of an empty vector.
        const torch::Tensor ids = idCount == 0 ? torch::empty({0}, torch::kInt64) :
                                                 torch::from_blob(subRequest.ids.data(), {idCount}, torch::kInt64);
        const auto rows = gigl::lookupNeighbors(csr, ids, subRequest.requestedNeighborsPerId);
        NeighborSubResponse subResponse{
            toInt64Vector(std::get<1>(rows)), toInt64Vector(std::get<0>(rows)), /*edgeIds=*/{}};
        if (request.withEdgeIds) {
            const std::optional<torch::Tensor>& edgeIds = std::get<2>(rows);
            if (!edgeIds.has_value()) {
                throw std::runtime_error("the lookup returned no edge ids");
            }
            subResponse.edgeIds = toInt64Vector(*edgeIds);
        }
        response.subResponses.push_back(std::move(subResponse));
    }
    return response;
}

std::map<std::string, int64_t> NeighborService::takeCounters() {
    return {{"frames", _frames.exchange(0)},
            {"sub_requests", _subRequests.exchange(0)},
            {"ids", _ids.exchange(0)},
            {"lookup_us", _lookupMicroseconds.exchange(0)}};
}

} // namespace gigl::distributed
