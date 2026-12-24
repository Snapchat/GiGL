#include <gtest/gtest.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "distributed/neighbor_messages.h"

namespace gigl::distributed {
namespace {

using networking::decodeFrameHeader;
using networking::FrameHeader;
using networking::kDefaultMaxFrameBytes;
using networking::kFrameHeaderBytes;
using networking::PayloadView;
using networking::ProtocolError;

constexpr int64_t kMaxInt64 = std::numeric_limits<int64_t>::max();

FrameHeader headerOf(const std::vector<uint8_t>& frame) {
    return decodeFrameHeader(std::span(frame).first<kFrameHeaderBytes>(), kDefaultMaxFrameBytes);
}

template<typename Message>
Message decodeFrame(const std::vector<uint8_t>& frame) {
    return Message::decode(headerOf(frame), PayloadView(frame).subspan(kFrameHeaderBytes));
}

// Decodes the first `payloadBytes` payload bytes from a heap block of exactly that size, so that AddressSanitizer
// reports any read past them. A ProtocolError is a valid outcome.
template<typename Message>
void decodeOrReject(FrameHeader header, const std::vector<uint8_t>& frame, size_t payloadBytes) {
    const auto copy = std::make_unique<uint8_t[]>(payloadBytes);
    std::copy_n(frame.data() + kFrameHeaderBytes, payloadBytes, copy.get());
    try {
        static_cast<void>(Message::decode(header, PayloadView(copy.get(), payloadBytes)));
    } catch (const ProtocolError&) {
    }
}

template<typename Message>
void expectDamageIsHandled(const std::vector<uint8_t>& frame) {
    const size_t payloadBytes = frame.size() - kFrameHeaderBytes;
    for (size_t index = 0; index < frame.size(); ++index) {
        for (const uint8_t mask : {0x01, 0x80, 0xFF}) {
            std::vector<uint8_t> damaged = frame;
            damaged[index] ^= mask;
            FrameHeader header{};
            try {
                header = headerOf(damaged);
            } catch (const ProtocolError&) {
                continue;
            }
            decodeOrReject<Message>(header, damaged, payloadBytes);
        }
    }
    for (size_t length = 0; length < payloadBytes; ++length) {
        FrameHeader header = headerOf(frame);
        decodeOrReject<Message>(header, frame, length); // the header still announces the whole payload
        header.payloadBytes = length;
        decodeOrReject<Message>(header, frame, length);
    }
}

NeighborRequest sampleRequest(bool withEdgeIds) {
    return NeighborRequest{withEdgeIds,
                           {{/*edgeTypeId=*/2, /*requestedNeighborsPerId=*/-1, {5, kMaxInt64, 0}},
                            {/*edgeTypeId=*/std::numeric_limits<uint32_t>::max(), kMaxInt64, {}},
                            {/*edgeTypeId=*/0, /*requestedNeighborsPerId=*/10, {7}}}};
}

NeighborResponse sampleResponse(bool withEdgeIds) {
    NeighborResponse response{withEdgeIds,
                              {{{2, 0, 1}, {11, 12, kMaxInt64}, {101, 102, 103}}, {}, {{2}, {13, 14}, {104, 105}}}};
    if (!withEdgeIds) {
        for (NeighborSubResponse& subResponse : response.subResponses) {
            subResponse.edgeIds.clear();
        }
    }
    return response;
}

TEST(NeighborMessagesTest, RoundTrips) {
    for (const bool withEdgeIds : {false, true}) {
        const NeighborRequest request = sampleRequest(withEdgeIds);
        const std::vector<uint8_t> requestFrame = request.encode(/*requestId=*/9);
        EXPECT_EQ(headerOf(requestFrame).requestId, 9U);
        const auto decodedRequest = decodeFrame<NeighborRequest>(requestFrame);
        EXPECT_EQ(decodedRequest.withEdgeIds, withEdgeIds);
        ASSERT_EQ(decodedRequest.subRequests.size(), request.subRequests.size());
        for (size_t index = 0; index < request.subRequests.size(); ++index) {
            const NeighborSubRequest& decoded = decodedRequest.subRequests[index];
            const NeighborSubRequest& original = request.subRequests[index];
            EXPECT_EQ(decoded.edgeTypeId, original.edgeTypeId);
            EXPECT_EQ(decoded.requestedNeighborsPerId, original.requestedNeighborsPerId);
            EXPECT_EQ(decoded.ids, original.ids);
        }

        const NeighborResponse response = sampleResponse(withEdgeIds);
        const auto decodedResponse = decodeFrame<NeighborResponse>(response.encode(/*requestId=*/9));
        EXPECT_EQ(decodedResponse.withEdgeIds, withEdgeIds);
        ASSERT_EQ(decodedResponse.subResponses.size(), response.subResponses.size());
        for (size_t index = 0; index < response.subResponses.size(); ++index) {
            EXPECT_EQ(decodedResponse.subResponses[index].counts, response.subResponses[index].counts);
            EXPECT_EQ(decodedResponse.subResponses[index].neighbors, response.subResponses[index].neighbors);
            EXPECT_EQ(decodedResponse.subResponses[index].edgeIds, response.subResponses[index].edgeIds);
        }
        EXPECT_NO_THROW(request.check(decodedResponse));
    }
}

TEST(NeighborMessagesTest, DamagedFramesAreDecodedOrRejected) {
    for (const bool withEdgeIds : {false, true}) {
        expectDamageIsHandled<NeighborRequest>(sampleRequest(withEdgeIds).encode(/*requestId=*/1));
        expectDamageIsHandled<NeighborResponse>(sampleResponse(withEdgeIds).encode(/*requestId=*/1));
    }
}

TEST(NeighborMessagesTest, CheckRejectsEachWayOfNotAnsweringTheRequest) {
    const NeighborRequest request = sampleRequest(/*withEdgeIds=*/true);
    const std::vector<std::function<void(NeighborResponse&)>> breakages = {
        [](NeighborResponse& response) { response.subResponses.pop_back(); },
        [](NeighborResponse& response) { response.subResponses.push_back({}); },
        [](NeighborResponse& response) {
            response.subResponses[0].counts = {2, 1};
        },
        [](NeighborResponse& response) { response.withEdgeIds = false; },
        [](NeighborResponse& response) { response.subResponses[0].edgeIds.pop_back(); },
        [](NeighborResponse& response) {
            response.subResponses[0].counts = {4, -1, 0};
        },
        [](NeighborResponse& response) {
            response.subResponses[0].counts = {2, 0, 2};
        },
    };
    for (size_t index = 0; index < breakages.size(); ++index) {
        NeighborResponse response = sampleResponse(/*withEdgeIds=*/true);
        breakages[index](response);
        EXPECT_THROW(request.check(response), ProtocolError) << "breakage " << index;
    }
    // Edge ids that were not asked for.
    EXPECT_THROW(sampleRequest(/*withEdgeIds=*/false).check(sampleResponse(/*withEdgeIds=*/true)), ProtocolError);
}

TEST(NeighborMessagesTest, FingerprintChangesWithEachSchemaProperty) {
    const uint64_t fingerprint = schemaFingerprint({"a__to__b", "b__to__a"}, "out", /*numPartitions=*/2);
    EXPECT_EQ(fingerprint, 15467121518086054045ULL);
    EXPECT_NE(schemaFingerprint({"a__to__b"}, "out", /*numPartitions=*/2), fingerprint);
    EXPECT_NE(schemaFingerprint({"a__to__bb", "__to__a"}, "out", /*numPartitions=*/2), fingerprint);
    EXPECT_NE(schemaFingerprint({"a__to__b", "b__to__a"}, "in", /*numPartitions=*/2), fingerprint);
    EXPECT_NE(schemaFingerprint({"a__to__b", "b__to__a"}, "out", /*numPartitions=*/3), fingerprint);
}

} // namespace
} // namespace gigl::distributed
