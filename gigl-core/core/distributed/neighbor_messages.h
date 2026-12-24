// The request and response of a neighbor fetch. All integers are little-endian, and every array holds int64 values.
//
//   NeighborRequest:  one entry per sub-request, then each sub-request's ids.
//   NeighborResponse: one entry per sub-response, then, for each sub-response in turn, its counts, its neighbor ids
//                     and, with the WithEdgeIds flag, its edge ids.
//
// A response answers the sub-requests of its request in order. The header's entryCount is the number of entries.

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "distributed/message_types.h"
#include "networking/wire_format.h"

namespace gigl::distributed {

// Frame flag of both messages. Request: return the edge id of every neighbor. Response: the edge ids are there.
inline constexpr uint32_t kWithEdgeIds = 1U << 0;

// The bytes of one entry of a NeighborRequest, per sub-request. The payload is these, then 8 bytes per id.
inline constexpr uint64_t kNeighborSubRequestEntryBytes = 24;

// The neighbors of some ids along one edge type.
struct NeighborSubRequest {
    uint32_t edgeTypeId;             // index into the sorted edge type keys of the schema fingerprint
    int64_t requestedNeighborsPerId; // the most neighbors to return per id (lookupNeighbors' reqNum)
    std::vector<int64_t> ids;        // the ids to look up
};

struct NeighborSubResponse {
    std::vector<int64_t> counts;    // neighbors returned for each requested id, in request order
    std::vector<int64_t> neighbors; // the neighbors of every id, concatenated in request order
    std::vector<int64_t> edgeIds;   // one per neighbor with edge ids, else empty
};

struct NeighborResponse {
    static constexpr networking::MessageType kMessageType = kNeighborResponseType;

    bool withEdgeIds;
    std::vector<NeighborSubResponse> subResponses;

    // The whole frame. std::invalid_argument unless each sub-response has one edge id per neighbor with edge ids, and
    // none without.
    std::vector<uint8_t> encode(uint64_t requestId) const;
    static NeighborResponse decode(const networking::FrameHeader& header, networking::PayloadView payload);
};

struct NeighborRequest {
    static constexpr networking::MessageType kMessageType = kNeighborRequestType;

    bool withEdgeIds;
    std::vector<NeighborSubRequest> subRequests;

    // The whole frame.
    std::vector<uint8_t> encode(uint64_t requestId) const;
    static NeighborRequest decode(const networking::FrameHeader& header, networking::PayloadView payload);

    // ProtocolError unless `response` answers this request: one sub-response per sub-request, one count per id, edge
    // ids exactly when asked, and counts that are not negative and sum to the number of neighbors.
    void check(const NeighborResponse& response) const;
};

// The fingerprint that a neighbor client and server compare in their handshake: 64-bit FNV-1a over each key followed
// by '\0', then edgeDirection, '\0', then the 4 little-endian bytes of numPartitions.
uint64_t schemaFingerprint(const std::vector<std::string>& edgeTypeKeys,
                           std::string_view edgeDirection,
                           int32_t numPartitions);

} // namespace gigl::distributed
