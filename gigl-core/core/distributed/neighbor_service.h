// The server side of a neighbor fetch: answers each NeighborRequest with lookupNeighbors over the CSR tensors of the
// served partition.

#pragma once

#include <torch/torch.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "distributed/neighbor_messages.h"
#include "networking/service_server.h"
#include "sampling/neighbor_lookup.h"

namespace gigl::distributed {

// One edge type of the served partition. The tensors are referenced, not copied; the caller may drop its own
// references after construction.
struct ServedEdgeType {
    std::string key;                      // _edge_type_key(etype) in native_neighbor_lookup.py
    torch::Tensor indptr;                 // int32 or int64
    torch::Tensor indices;                // int32 or int64
    std::optional<torch::Tensor> edgeIds; // int64, or none
    int64_t compressedIdOffset;           // get_compressed_id_offset(topo) in gigl/utils/csr.py
};

class NeighborService : public networking::Service {
public:
    // edgeTypes must be strictly sorted by key (std::invalid_argument); the index of a type is its wire edgeTypeId.
    // Throws c10::Error for a CSR that makeRegisteredCsr rejects.
    NeighborService(const std::vector<ServedEdgeType>& edgeTypes,
                    std::string_view edgeDirection,
                    int32_t numPartitions);

    std::string_view name() const override {
        return "neighbor";
    }
    networking::MessageType requestType() const override {
        return NeighborRequest::kMessageType;
    }
    uint64_t schemaFingerprint() const override {
        return _schemaFingerprint;
    }

    // Throws ProtocolError for a request that does not decode or names an unknown edge type.
    networking::PreparedReply prepare(const networking::FrameHeader& header, networking::PayloadView payload) override;

    // Deltas since the last call: frames, sub_requests, ids, lookup_us.
    std::map<std::string, int64_t> takeCounters() override;

private:
    // The lookup structures of one edge type. Both CSRs reference the same tensors.
    struct ServedCsr {
        gigl::RegisteredCsr withEdgeIds;
        gigl::RegisteredCsr withoutEdgeIds;
    };

    // On the lookup pool. The request is not const because its ids are wrapped in tensors without a copy.
    NeighborResponse lookup(NeighborRequest& request) const;

    std::vector<ServedCsr> _servedCsrs;
    uint64_t _schemaFingerprint;
    std::atomic<int64_t> _frames{0};
    std::atomic<int64_t> _subRequests{0};
    std::atomic<int64_t> _ids{0};
    std::atomic<int64_t> _lookupMicroseconds{0};
};

} // namespace gigl::distributed
