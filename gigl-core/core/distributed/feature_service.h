// The server side of a feature fetch: answers each FeatureRequest with the rows of its ids, gathered from the served
// stores straight into the reply frame.

#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "distributed/feature_messages.h"
#include "distributed/served_feature_types.h"
#include "networking/service_server.h"

namespace gigl::distributed {

class FeatureService : public networking::Service {
public:
    // maxFrameBytes is the server's limit on the payload of a reply. The index of a type in featureTypes is its wire
    // featureTypeId. Throws as validateFeatureTypes does.
    FeatureService(const std::vector<ServedFeatureType>& featureTypes, int32_t numPartitions, uint64_t maxFrameBytes);

    std::string_view name() const override {
        return "feature";
    }
    networking::MessageType requestType() const override {
        return FeatureRequest::kMessageType;
    }
    uint64_t schemaFingerprint() const override {
        return _schemaFingerprint;
    }

    // The reply's budgetBytes is the size of the reply frame. Throws ProtocolError for a request that does not decode,
    // has no sub-requests, names an unknown feature type or a store the type lacks, or whose reply would exceed the
    // frame limit. An id outside the partition fails `build`, so it fails only its own request.
    networking::PreparedReply prepare(const networking::FrameHeader& header, networking::PayloadView payload) override;

    // Deltas since the last call: feature_frames, feature_sub_requests, feature_rows, feature_gather_us.
    std::map<std::string, int64_t> takeCounters() override;

private:
    // A request that prepare() has checked and sized.
    struct Gather {
        uint64_t requestId;
        FeatureRequest request;
        std::vector<FeatureSubResponse> entries; // one per sub-request, in order
    };

    // On the feature pool.
    networking::SendBuffer gather(const Gather& work) const;

    const std::vector<ValidatedFeatureType> _featureTypes;
    const uint64_t _schemaFingerprint;
    const uint64_t _maxFrameBytes;
    std::atomic<int64_t> _frames{0};
    std::atomic<int64_t> _subRequests{0};
    std::atomic<int64_t> _rows{0};
    std::atomic<int64_t> _gatherMicroseconds{0};
};

} // namespace gigl::distributed
