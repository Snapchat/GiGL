#include "distributed/neighbor_messages.h"

#include <stdexcept>
#include <utility>

#include "networking/payload_codec.h"

namespace gigl::distributed {
namespace {

using networking::FrameHeader;
using networking::FrameWriter;
using networking::PayloadReader;
using networking::PayloadView;
using networking::ProtocolError;

struct WireNeighborSubRequest {
    uint32_t edgeTypeId;             // index into the sorted edge type keys of the schema fingerprint
    uint32_t reserved;               // must be zero; pads the next field to an 8-byte offset
    uint64_t idCount;                // number of ids of this sub-request
    int64_t requestedNeighborsPerId; // the most neighbors to return per id
};
static_assert(sizeof(WireNeighborSubRequest) == kNeighborSubRequestEntryBytes);

struct WireNeighborSubResponse {
    uint64_t idCount;       // number of counts of this sub-response, one per requested id
    uint64_t neighborCount; // number of neighbors of this sub-response; the counts sum to it
};
static_assert(sizeof(WireNeighborSubResponse) == 16);

} // namespace

std::vector<uint8_t> NeighborRequest::encode(uint64_t requestId) const {
    uint64_t payloadBytes = sizeof(WireNeighborSubRequest) * subRequests.size();
    for (const NeighborSubRequest& subRequest : subRequests) {
        payloadBytes += subRequest.ids.size() * sizeof(int64_t);
    }
    FrameWriter writer(kMessageType, withEdgeIds ? kWithEdgeIds : 0, subRequests.size(), requestId, payloadBytes);
    for (const NeighborSubRequest& subRequest : subRequests) {
        writer.put(WireNeighborSubRequest{
            subRequest.edgeTypeId, /*reserved=*/0, subRequest.ids.size(), subRequest.requestedNeighborsPerId});
    }
    for (const NeighborSubRequest& subRequest : subRequests) {
        writer.putInt64s(subRequest.ids);
    }
    return writer.release();
}

NeighborRequest NeighborRequest::decode(const FrameHeader& header, PayloadView payload) {
    networking::requireHeader(header, kMessageType, kWithEdgeIds, /*hasEntries=*/true, payload.size());
    PayloadReader reader(payload);
    const auto entries = reader.takeStructs<WireNeighborSubRequest>(header.entryCount);
    NeighborRequest request{(header.flags & kWithEdgeIds) != 0, {}};
    request.subRequests.reserve(entries.size());
    for (const WireNeighborSubRequest& entry : entries) {
        if (entry.reserved != 0) {
            throw ProtocolError("a neighbor request's reserved field is not zero");
        }
        request.subRequests.push_back(
            NeighborSubRequest{entry.edgeTypeId, entry.requestedNeighborsPerId, reader.takeInt64s(entry.idCount)});
    }
    reader.requireEnd();
    return request;
}

void NeighborRequest::check(const NeighborResponse& response) const {
    if (response.withEdgeIds != withEdgeIds) {
        throw ProtocolError("the neighbor response disagrees with its request about edge ids");
    }
    if (response.subResponses.size() != subRequests.size()) {
        throw ProtocolError("the neighbor response answers a different number of sub-requests");
    }
    for (size_t index = 0; index < subRequests.size(); ++index) {
        const NeighborSubResponse& subResponse = response.subResponses[index];
        if (subResponse.counts.size() != subRequests[index].ids.size()) {
            throw ProtocolError("a neighbor sub-response does not have one count per id");
        }
        if (subResponse.edgeIds.size() != (withEdgeIds ? subResponse.neighbors.size() : 0)) {
            throw ProtocolError("a neighbor sub-response has the wrong number of edge ids");
        }
        uint64_t countSum = 0;
        for (const int64_t count : subResponse.counts) {
            if (count < 0 || !networking::addWithoutOverflow(countSum, static_cast<uint64_t>(count), countSum)) {
                throw ProtocolError("a neighbor count is negative or the counts overflow");
            }
        }
        if (countSum != subResponse.neighbors.size()) {
            throw ProtocolError("the neighbor counts do not sum to the number of neighbors");
        }
    }
}

std::vector<uint8_t> NeighborResponse::encode(uint64_t requestId) const {
    uint64_t payloadBytes = sizeof(WireNeighborSubResponse) * subResponses.size();
    for (const NeighborSubResponse& subResponse : subResponses) {
        if (subResponse.edgeIds.size() != (withEdgeIds ? subResponse.neighbors.size() : 0)) {
            throw std::invalid_argument("a neighbor sub-response has the wrong number of edge ids");
        }
        payloadBytes +=
            (subResponse.counts.size() + subResponse.neighbors.size() + subResponse.edgeIds.size()) * sizeof(int64_t);
    }
    FrameWriter writer(kMessageType, withEdgeIds ? kWithEdgeIds : 0, subResponses.size(), requestId, payloadBytes);
    for (const NeighborSubResponse& subResponse : subResponses) {
        writer.put(WireNeighborSubResponse{subResponse.counts.size(), subResponse.neighbors.size()});
    }
    for (const NeighborSubResponse& subResponse : subResponses) {
        writer.putInt64s(subResponse.counts);
        writer.putInt64s(subResponse.neighbors);
        writer.putInt64s(subResponse.edgeIds);
    }
    return writer.release();
}

NeighborResponse NeighborResponse::decode(const FrameHeader& header, PayloadView payload) {
    networking::requireHeader(header, kMessageType, kWithEdgeIds, /*hasEntries=*/true, payload.size());
    PayloadReader reader(payload);
    const auto entries = reader.takeStructs<WireNeighborSubResponse>(header.entryCount);
    NeighborResponse response{(header.flags & kWithEdgeIds) != 0, {}};
    response.subResponses.reserve(entries.size());
    for (const WireNeighborSubResponse& entry : entries) {
        NeighborSubResponse subResponse;
        subResponse.counts = reader.takeInt64s(entry.idCount);
        subResponse.neighbors = reader.takeInt64s(entry.neighborCount);
        if (response.withEdgeIds) {
            subResponse.edgeIds = reader.takeInt64s(entry.neighborCount);
        }
        response.subResponses.push_back(std::move(subResponse));
    }
    reader.requireEnd();
    return response;
}

uint64_t schemaFingerprint(const std::vector<std::string>& edgeTypeKeys,
                           std::string_view edgeDirection,
                           int32_t numPartitions) {
    networking::Fnv1a64Hasher hash;
    for (const std::string& key : edgeTypeKeys) {
        hash.mixString(key);
    }
    hash.mixString(edgeDirection);
    hash.mixInteger(numPartitions);
    return hash.hash();
}

} // namespace gigl::distributed
