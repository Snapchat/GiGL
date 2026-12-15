#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <vector>

#include "sampling/transport/wire_format.h"
#include "wire_format_test_corpus.h"

namespace gigl::transport {
namespace {

constexpr uint64_t kMaxFrameBytes = 1ULL << 20;

// Frames captured from the codec before the feature messages were added (commit bcb89c42 behavior): the
// neighbor request and response encodings must never change.
constexpr uint8_t kGoldenNeighborRequest[160] = {
    0x47, 0x47, 0x53, 0x31, 0x01, 0x00, 0x0a, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x05, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x50, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

constexpr uint8_t kGoldenNeighborResponse[208] = {
    0x47, 0x47, 0x53, 0x31, 0x01, 0x00, 0x0b, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0xb0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x04, 0x00,
    0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x10,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

std::vector<uint8_t> payloadOf(const std::vector<uint8_t>& frame) {
    return std::vector<uint8_t>(frame.begin() + kFrameHeaderBytes, frame.end());
}

FrameHeader headerOf(const std::vector<uint8_t>& frame) {
    FrameHeader header{};
    const DecodeResult result = decodeFrameHeader(frame.data(), frame.size(), kMaxFrameBytes, header);
    EXPECT_EQ(result.status, DecodeStatus::Ok) << result.errorMessage;
    return header;
}

// Decodes a whole frame the way a server would: header, then the payload decoder of its type, on exactly
// payloadBytes heap bytes so AddressSanitizer sees any over-read.
DecodeResult decodeWholeFrame(const std::vector<uint8_t>& frame, uint64_t maxFrameBytes) {
    FrameHeader header{};
    const DecodeResult headerResult = decodeFrameHeader(frame.data(), frame.size(), maxFrameBytes, header);
    if (headerResult.status != DecodeStatus::Ok) {
        return headerResult;
    }
    const std::vector<uint8_t> payload(frame.begin() + kFrameHeaderBytes, frame.end());
    switch (header.messageType) {
        case MessageType::Hello: {
            HelloMessage out{};
            return decodeHello(header, payload.data(), payload.size(), out);
        }
        case MessageType::HelloAck: {
            HelloAckMessage out{};
            return decodeHelloAck(header, payload.data(), payload.size(), out);
        }
        case MessageType::NeighborRequest: {
            std::vector<NeighborSubRequest> out;
            return decodeNeighborRequest(header, payload.data(), payload.size(), out);
        }
        case MessageType::NeighborResponse: {
            std::vector<NeighborSubResponse> out;
            return decodeNeighborResponse(header, payload.data(), payload.size(), out);
        }
        case MessageType::Error: {
            ErrorMessage out{};
            return decodeError(header, payload.data(), payload.size(), out);
        }
        case MessageType::FeatureHello: {
            HelloMessage out{};
            return decodeHello(header, payload.data(), payload.size(), out);
        }
        case MessageType::FeatureRequest: {
            std::vector<FeatureSubRequest> out;
            return decodeFeatureRequest(header, payload.data(), payload.size(), out);
        }
        case MessageType::FeatureResponse: {
            std::vector<FeatureSubResponseEntry> out;
            const uint8_t* rows = nullptr;
            return decodeFeatureResponse(header, payload.data(), payload.size(), out, rows);
        }
        case MessageType::Goodbye:
            return headerResult;
    }
    return headerResult;
}

TEST(WireFormat, HelloRoundTrips) {
    const HelloMessage hello{/*schemaFingerprint=*/0x1122334455667788ULL,
                             /*clientPartitionIndex=*/3,
                             /*clientProcessId=*/4242};
    const std::vector<uint8_t> frame = encodeHello(/*requestId=*/9, hello);
    EXPECT_EQ(frame.size() % 8, 0u);
    const FrameHeader header = headerOf(frame);
    EXPECT_EQ(header.messageType, MessageType::Hello);
    EXPECT_EQ(header.requestId, 9u);
    EXPECT_EQ(header.sectionCount, 1u);
    const std::vector<uint8_t> payload = payloadOf(frame);
    EXPECT_EQ(header.payloadBytes, payload.size());
    HelloMessage decoded{};
    const DecodeResult result = decodeHello(header, payload.data(), payload.size(), decoded);
    ASSERT_EQ(result.status, DecodeStatus::Ok) << result.errorMessage;
    EXPECT_EQ(decoded.schemaFingerprint, hello.schemaFingerprint);
    EXPECT_EQ(decoded.clientPartitionIndex, hello.clientPartitionIndex);
    EXPECT_EQ(decoded.clientProcessId, hello.clientProcessId);
}

TEST(WireFormat, HelloAckRoundTrips) {
    const HelloAckMessage ack{/*serverPartitionIndex=*/1, /*maxFrameBytes=*/1ULL << 30};
    const std::vector<uint8_t> frame = encodeHelloAck(/*requestId=*/9, ack);
    const FrameHeader header = headerOf(frame);
    const std::vector<uint8_t> payload = payloadOf(frame);
    // Payload = one 16-byte table entry, then the struct: partition (4), reserved (4), maxFrameBytes (8).
    ASSERT_EQ(payload.size(), kSectionEntryBytes + 16);
    for (size_t byteIndex = 4; byteIndex < 8; ++byteIndex) {
        EXPECT_EQ(payload[kSectionEntryBytes + byteIndex], 0) << byteIndex;
    }
    HelloAckMessage decoded{};
    const DecodeResult result = decodeHelloAck(header, payload.data(), payload.size(), decoded);
    ASSERT_EQ(result.status, DecodeStatus::Ok) << result.errorMessage;
    EXPECT_EQ(decoded.serverPartitionIndex, ack.serverPartitionIndex);
    EXPECT_EQ(decoded.maxFrameBytes, ack.maxFrameBytes);
}

TEST(WireFormat, ErrorRoundTrips) {
    const ErrorMessage error{/*requestId=*/31, kErrorCodeProtocol, "bad frame"};
    const std::vector<uint8_t> frame = encodeError(error);
    EXPECT_EQ(frame.size() % 8, 0u);
    const FrameHeader header = headerOf(frame);
    EXPECT_EQ(header.messageType, MessageType::Error);
    const std::vector<uint8_t> payload = payloadOf(frame);
    ErrorMessage decoded{};
    const DecodeResult result = decodeError(header, payload.data(), payload.size(), decoded);
    ASSERT_EQ(result.status, DecodeStatus::Ok) << result.errorMessage;
    EXPECT_EQ(decoded.requestId, error.requestId);
    EXPECT_EQ(decoded.errorCode, error.errorCode);
    EXPECT_EQ(decoded.message, error.message);
}

TEST(WireFormat, GoodbyeRoundTrips) {
    const std::vector<uint8_t> frame = encodeGoodbye(/*requestId=*/5);
    ASSERT_EQ(frame.size(), kFrameHeaderBytes);
    const FrameHeader header = headerOf(frame);
    EXPECT_EQ(header.messageType, MessageType::Goodbye);
    EXPECT_EQ(header.requestId, 5u);
    EXPECT_EQ(header.sectionCount, 0u);
    EXPECT_EQ(header.payloadBytes, 0u);
}

TEST(WireFormat, NeighborRequestRoundTrips) {
    const std::vector<uint8_t> frame = test::makeValidNeighborRequestFrame();
    EXPECT_EQ(frame.size() % 8, 0u);
    const FrameHeader header = headerOf(frame);
    EXPECT_EQ(header.messageType, MessageType::NeighborRequest);
    EXPECT_EQ(header.requestId, 77u);
    EXPECT_EQ(header.sectionCount, 2u);
    const std::vector<uint8_t> payload = payloadOf(frame);
    std::vector<NeighborSubRequest> decoded;
    const DecodeResult result = decodeNeighborRequest(header, payload.data(), payload.size(), decoded);
    ASSERT_EQ(result.status, DecodeStatus::Ok) << result.errorMessage;
    ASSERT_EQ(decoded.size(), 3u);
    const std::vector<uint64_t> expectedSubRequestIds = {10, 11, 12};
    const std::vector<uint32_t> expectedEdgeTypeIds = {0, 2, 1};
    const std::vector<int64_t> expectedPerId = {5, 5, 100};
    const std::vector<std::vector<int64_t>> expectedIds = {{1, 2, 3}, {}, {9}};
    for (size_t index = 0; index < decoded.size(); ++index) {
        EXPECT_EQ(decoded[index].subRequestId, expectedSubRequestIds[index]);
        EXPECT_EQ(decoded[index].edgeTypeId, expectedEdgeTypeIds[index]);
        EXPECT_EQ(decoded[index].requestedNeighborsPerId, expectedPerId[index]);
        EXPECT_EQ(decoded[index].ids, expectedIds[index]);
    }
}

TEST(WireFormat, NeighborResponseRoundTripsWithAndWithoutEdgeIds) {
    const std::vector<int64_t> counts = {2, 0, 1};
    const std::vector<int64_t> neighbors = {4, 5, 6};
    const std::vector<int64_t> edgeIds = {10, 11, 12};
    for (bool withEdgeIds : {true, false}) {
        const std::vector<NeighborSubResponse> subResponses = {
            NeighborSubResponse{
                /*subRequestId=*/3, /*status=*/0, counts, neighbors, withEdgeIds ? edgeIds : std::vector<int64_t>{}},
        };
        const std::vector<uint8_t> frame = encodeNeighborResponse(/*requestId=*/8, withEdgeIds, subResponses);
        EXPECT_EQ(frame.size() % 8, 0u);
        const FrameHeader header = headerOf(frame);
        EXPECT_EQ(header.sectionCount, withEdgeIds ? 4u : 3u);
        EXPECT_EQ((header.flags & kFlagWithEdgeIds) != 0, withEdgeIds);
        const std::vector<uint8_t> payload = payloadOf(frame);
        std::vector<NeighborSubResponse> decoded;
        const DecodeResult result = decodeNeighborResponse(header, payload.data(), payload.size(), decoded);
        ASSERT_EQ(result.status, DecodeStatus::Ok) << result.errorMessage;
        ASSERT_EQ(decoded.size(), 1u);
        EXPECT_EQ(decoded[0].subRequestId, 3u);
        EXPECT_EQ(decoded[0].status, 0u);
        EXPECT_EQ(decoded[0].counts, counts);
        EXPECT_EQ(decoded[0].neighbors, neighbors);
        if (withEdgeIds) {
            EXPECT_EQ(decoded[0].edgeIds, edgeIds);
        } else {
            EXPECT_TRUE(decoded[0].edgeIds.empty());
        }
    }
}

TEST(WireFormat, NeighborResponseSplitsAcrossSeveralSubResponses) {
    const std::vector<NeighborSubResponse> subResponses = {
        NeighborSubResponse{/*subRequestId=*/1, /*status=*/0, {1, 2}, {7, 8, 9}, {}},
        NeighborSubResponse{/*subRequestId=*/2, /*status=*/3, {}, {}, {}},
        NeighborSubResponse{/*subRequestId=*/3, /*status=*/0, {0}, {}, {}},
    };
    const std::vector<uint8_t> frame = encodeNeighborResponse(/*requestId=*/8, /*withEdgeIds=*/false, subResponses);
    const FrameHeader header = headerOf(frame);
    const std::vector<uint8_t> payload = payloadOf(frame);
    std::vector<NeighborSubResponse> decoded;
    const DecodeResult result = decodeNeighborResponse(header, payload.data(), payload.size(), decoded);
    ASSERT_EQ(result.status, DecodeStatus::Ok) << result.errorMessage;
    ASSERT_EQ(decoded.size(), 3u);
    EXPECT_EQ(decoded[0].counts, (std::vector<int64_t>{1, 2}));
    EXPECT_EQ(decoded[0].neighbors, (std::vector<int64_t>{7, 8, 9}));
    EXPECT_EQ(decoded[1].status, 3u);
    EXPECT_TRUE(decoded[1].counts.empty());
    EXPECT_EQ(decoded[2].counts, (std::vector<int64_t>{0}));
    EXPECT_TRUE(decoded[2].neighbors.empty());
}

TEST(WireFormat, HeaderNeedsThirtyTwoBytes) {
    const std::vector<uint8_t> frame = encodeGoodbye(/*requestId=*/1);
    for (size_t size = 0; size < kFrameHeaderBytes; ++size) {
        const std::vector<uint8_t> prefix(frame.begin(), frame.begin() + size);
        FrameHeader header{};
        EXPECT_EQ(decodeFrameHeader(prefix.data(), prefix.size(), kMaxFrameBytes, header).status,
                  DecodeStatus::NeedMoreBytes)
            << size;
    }
}

TEST(WireFormat, MalformedCorpusNeverCrashesOrOverReads) {
    for (const test::MalformedFrame which : test::allMalformedFrames()) {
        const std::vector<uint8_t> frame = test::makeMalformedFrame(which);
        const DecodeResult result = decodeWholeFrame(frame, test::kCorpusMaxFrameBytes);
        EXPECT_EQ(result.status, DecodeStatus::ProtocolError) << static_cast<int>(which);
        EXPECT_FALSE(result.errorMessage.empty()) << static_cast<int>(which);
    }
}

TEST(WireFormat, EveryTruncationIsRejected) {
    const std::vector<uint8_t> frame = test::makeValidNeighborRequestFrame();
    const FrameHeader header = headerOf(frame);
    for (size_t cut = kFrameHeaderBytes; cut < frame.size(); ++cut) {
        const std::vector<uint8_t> truncated(frame.begin() + kFrameHeaderBytes, frame.begin() + cut);
        std::vector<NeighborSubRequest> decoded;
        EXPECT_EQ(decodeNeighborRequest(header, truncated.data(), truncated.size(), decoded).status,
                  DecodeStatus::ProtocolError)
            << cut;
    }
}

TEST(WireFormat, SectionCountMustMatchTheMessageType) {
    using namespace test::corpus_detail;
    RawFrameFields helloFields = fieldsFor(MessageType::Hello);
    const std::vector<uint8_t> helloWithTwoSections =
        buildRawFrame(helloFields,
                      {section(SectionKind::HelloStruct, kStructElement, std::vector<uint8_t>(16, 0)),
                       section(SectionKind::HelloStruct, kStructElement, std::vector<uint8_t>(16, 0))});
    const std::vector<uint8_t> requestWithThreeSections =
        buildRawFrame(fieldsFor(MessageType::NeighborRequest),
                      {section(SectionKind::SubRequestTable, kStructElement, {}),
                       section(SectionKind::Ids, kInt64Element, {}),
                       section(SectionKind::Ids, kInt64Element, {})});
    RawFrameFields responseFields = fieldsFor(MessageType::NeighborResponse);
    responseFields.flags = kFlagWithEdgeIds;
    const std::vector<uint8_t> flaggedResponseWithThreeSections =
        buildRawFrame(responseFields,
                      {section(SectionKind::SubResponseTable, kStructElement, {}),
                       section(SectionKind::Counts, kInt64Element, {}),
                       section(SectionKind::Neighbors, kInt64Element, {})});
    for (const std::vector<uint8_t>& frame :
         {helloWithTwoSections, requestWithThreeSections, flaggedResponseWithThreeSections}) {
        FrameHeader header{};
        EXPECT_EQ(decodeFrameHeader(frame.data(), frame.size(), kMaxFrameBytes, header).status,
                  DecodeStatus::ProtocolError);
    }
}

TEST(WireFormat, ZeroLengthArraysAreValid) {
    const std::vector<NeighborSubRequest> subRequests = {
        NeighborSubRequest{/*subRequestId=*/1, /*edgeTypeId=*/0, /*requestedNeighborsPerId=*/5, {}}};
    const std::vector<uint8_t> requestFrame =
        encodeNeighborRequest(/*requestId=*/1, /*withEdgeIds=*/false, subRequests);
    EXPECT_EQ(decodeWholeFrame(requestFrame, kMaxFrameBytes).status, DecodeStatus::Ok);

    const std::vector<NeighborSubResponse> subResponses = {
        NeighborSubResponse{/*subRequestId=*/1, /*status=*/0, {}, {}, {}}};
    const std::vector<uint8_t> responseFrame =
        encodeNeighborResponse(/*requestId=*/1, /*withEdgeIds=*/false, subResponses);
    EXPECT_EQ(decodeWholeFrame(responseFrame, kMaxFrameBytes).status, DecodeStatus::Ok);
}

TEST(WireFormat, SchemaFingerprintDependsOnOrderDirectionAndPartitions) {
    const std::vector<std::string> keys = {"a__to__b", "b__to__c"};
    const uint64_t base = schemaFingerprint(keys, "out", /*numPartitions=*/2);
    EXPECT_EQ(base, schemaFingerprint(keys, "out", /*numPartitions=*/2));
    EXPECT_NE(base, schemaFingerprint({"b__to__c", "a__to__b"}, "out", /*numPartitions=*/2));
    EXPECT_NE(base, schemaFingerprint(keys, "in", /*numPartitions=*/2));
    EXPECT_NE(base, schemaFingerprint(keys, "out", /*numPartitions=*/3));
}

TEST(WireFormat, FeatureHelloRoundTripsThroughDecodeHello) {
    const HelloMessage hello{/*schemaFingerprint=*/0x0123456789ABCDEFULL,
                             /*clientPartitionIndex=*/2,
                             /*clientProcessId=*/777};
    const std::vector<uint8_t> frame = encodeFeatureHello(/*requestId=*/12, hello);
    EXPECT_EQ(frame.size() % 8, 0u);
    const FrameHeader header = headerOf(frame);
    EXPECT_EQ(header.messageType, MessageType::FeatureHello);
    EXPECT_EQ(header.requestId, 12u);
    EXPECT_EQ(header.flags, 0u);
    EXPECT_EQ(header.sectionCount, 1u);
    const std::vector<uint8_t> payload = payloadOf(frame);
    HelloMessage decoded{};
    const DecodeResult result = decodeHello(header, payload.data(), payload.size(), decoded);
    ASSERT_EQ(result.status, DecodeStatus::Ok) << result.errorMessage;
    EXPECT_EQ(decoded.schemaFingerprint, hello.schemaFingerprint);
    EXPECT_EQ(decoded.clientPartitionIndex, hello.clientPartitionIndex);
    EXPECT_EQ(decoded.clientProcessId, hello.clientProcessId);
}

TEST(WireFormat, DecodeHelloRejectsOtherMessageTypes) {
    const std::vector<uint8_t> frame = encodeHelloAck(/*requestId=*/1, HelloAckMessage{0, 1ULL << 20});
    FrameHeader header = headerOf(frame);
    const std::vector<uint8_t> payload = payloadOf(frame);
    HelloMessage decoded{};
    EXPECT_EQ(decodeHello(header, payload.data(), payload.size(), decoded).status, DecodeStatus::ProtocolError);
}

TEST(WireFormat, FeatureRequestRoundTrips) {
    const std::vector<FeatureSubRequest> subRequests = {
        FeatureSubRequest{/*subRequestId=*/7, /*featureTypeId=*/0, /*storeMask=*/7, {5, 0, 7}},
        FeatureSubRequest{/*subRequestId=*/8, /*featureTypeId=*/2, /*storeMask=*/4, {}},
        FeatureSubRequest{/*subRequestId=*/9, /*featureTypeId=*/1, /*storeMask=*/2, {11}},
    };
    const std::vector<uint8_t> frame = encodeFeatureRequest(/*requestId=*/31, subRequests);
    EXPECT_EQ(frame.size() % 8, 0u);
    const FrameHeader header = headerOf(frame);
    EXPECT_EQ(header.messageType, MessageType::FeatureRequest);
    EXPECT_EQ(header.requestId, 31u);
    EXPECT_EQ(header.flags, 0u);
    EXPECT_EQ(header.sectionCount, 2u);
    const std::vector<uint8_t> payload = payloadOf(frame);
    std::vector<FeatureSubRequest> decoded;
    const DecodeResult result = decodeFeatureRequest(header, payload.data(), payload.size(), decoded);
    ASSERT_EQ(result.status, DecodeStatus::Ok) << result.errorMessage;
    ASSERT_EQ(decoded.size(), subRequests.size());
    for (size_t index = 0; index < decoded.size(); ++index) {
        EXPECT_EQ(decoded[index].subRequestId, subRequests[index].subRequestId);
        EXPECT_EQ(decoded[index].featureTypeId, subRequests[index].featureTypeId);
        EXPECT_EQ(decoded[index].storeMask, subRequests[index].storeMask);
        EXPECT_EQ(decoded[index].ids, subRequests[index].ids);
    }
}

TEST(WireFormat, FeatureResponseRoundTripsThroughTheWholeAndTheStagedDecoders) {
    const std::vector<uint8_t> frame = test::makeValidFeatureResponseFrame();
    EXPECT_EQ(frame.size() % 8, 0u);
    const FrameHeader header = headerOf(frame);
    EXPECT_EQ(header.messageType, MessageType::FeatureResponse);
    EXPECT_EQ(header.flags, 0u);
    EXPECT_EQ(header.sectionCount, 2u);
    const std::vector<uint8_t> payload = payloadOf(frame);
    const std::vector<uint8_t> expectedRows = test::validFeatureResponseRows();

    std::vector<FeatureSubResponseEntry> wholeEntries;
    const uint8_t* rows = nullptr;
    const DecodeResult wholeResult = decodeFeatureResponse(header, payload.data(), payload.size(), wholeEntries, rows);
    ASSERT_EQ(wholeResult.status, DecodeStatus::Ok) << wholeResult.errorMessage;
    ASSERT_EQ(wholeEntries.size(), 2u);
    EXPECT_EQ(wholeEntries[0].subRequestId, 21u);
    EXPECT_EQ(wholeEntries[0].status, 0u);
    EXPECT_EQ(wholeEntries[0].storeMask, 7u);
    EXPECT_EQ(wholeEntries[0].rowCount, 3u);
    EXPECT_EQ(wholeEntries[0].rowBytes, 12u);
    EXPECT_EQ(wholeEntries[1].subRequestId, 22u);
    EXPECT_EQ(wholeEntries[1].storeMask, 2u);
    EXPECT_EQ(wholeEntries[1].rowCount, 1u);
    EXPECT_EQ(wholeEntries[1].rowBytes, 5u);
    EXPECT_EQ(rows, payload.data() + kFeatureResponseSectionTableBytes + 2 * 32);
    EXPECT_EQ(std::vector<uint8_t>(rows, rows + expectedRows.size()), expectedRows);

    FeatureResponseLayout layout{};
    const DecodeResult sectionResult =
        decodeFeatureResponseSectionTable(header, payload.data(), kFeatureResponseSectionTableBytes, layout);
    ASSERT_EQ(sectionResult.status, DecodeStatus::Ok) << sectionResult.errorMessage;
    EXPECT_EQ(layout.subResponseTableBytes, 64u);
    EXPECT_EQ(layout.rowsBytes, 41u);
    EXPECT_EQ(layout.rowsPaddingBytes, 7u);
    std::vector<FeatureSubResponseEntry> stagedEntries;
    const DecodeResult tableResult = decodeFeatureSubResponseTable(
        layout, payload.data() + kFeatureResponseSectionTableBytes, layout.subResponseTableBytes, stagedEntries);
    ASSERT_EQ(tableResult.status, DecodeStatus::Ok) << tableResult.errorMessage;
    ASSERT_EQ(stagedEntries.size(), wholeEntries.size());
    for (size_t index = 0; index < stagedEntries.size(); ++index) {
        EXPECT_EQ(stagedEntries[index].subRequestId, wholeEntries[index].subRequestId);
        EXPECT_EQ(stagedEntries[index].status, wholeEntries[index].status);
        EXPECT_EQ(stagedEntries[index].storeMask, wholeEntries[index].storeMask);
        EXPECT_EQ(stagedEntries[index].rowCount, wholeEntries[index].rowCount);
        EXPECT_EQ(stagedEntries[index].rowBytes, wholeEntries[index].rowBytes);
    }
    EXPECT_EQ(featureResponseHeadBytes(2), kFrameHeaderBytes + kFeatureResponseSectionTableBytes + 64);
    EXPECT_EQ(featureResponseFrameBytes(2, 41), frame.size());
}

TEST(WireFormat, StagedFeatureResponseDecodersRejectBadTables) {
    const std::vector<uint8_t> frame = test::makeValidFeatureResponseFrame();
    const FrameHeader header = headerOf(frame);
    const std::vector<uint8_t> payload = payloadOf(frame);
    FeatureResponseLayout layout{};
    for (size_t size = 0; size < kFeatureResponseSectionTableBytes; ++size) {
        const std::vector<uint8_t> shortTable(payload.begin(), payload.begin() + size);
        EXPECT_EQ(decodeFeatureResponseSectionTable(header, shortTable.data(), shortTable.size(), layout).status,
                  DecodeStatus::ProtocolError)
            << size;
    }
    ASSERT_EQ(
        decodeFeatureResponseSectionTable(header, payload.data(), kFeatureResponseSectionTableBytes, layout).status,
        DecodeStatus::Ok);
    // A sub-response table of the wrong size, and a table whose rows disagree with the section table.
    std::vector<FeatureSubResponseEntry> entries;
    const std::vector<uint8_t> shortSubTable(payload.begin() + kFeatureResponseSectionTableBytes,
                                             payload.begin() + kFeatureResponseSectionTableBytes + 32);
    EXPECT_EQ(decodeFeatureSubResponseTable(layout, shortSubTable.data(), shortSubTable.size(), entries).status,
              DecodeStatus::ProtocolError);
    layout.rowsBytes += 8;
    const std::vector<uint8_t> subTable(payload.begin() + kFeatureResponseSectionTableBytes,
                                        payload.begin() + kFeatureResponseSectionTableBytes + 64);
    EXPECT_EQ(decodeFeatureSubResponseTable(layout, subTable.data(), subTable.size(), entries).status,
              DecodeStatus::ProtocolError);
}

TEST(WireFormat, WriteFeatureResponseHeadRejectsAWrongFrameSize) {
    const std::vector<FeatureSubResponseEntry> entries = {
        FeatureSubResponseEntry{/*subRequestId=*/1, /*status=*/0, /*storeMask=*/2, /*rowCount=*/2, /*rowBytes=*/3}};
    const uint64_t rowsBytes = 6;
    const uint64_t frameBytes = featureResponseFrameBytes(entries.size(), rowsBytes);
    EXPECT_EQ(frameBytes % 8, 0u);
    std::vector<uint8_t> frame(frameBytes + 8, 0xAB);
    EXPECT_THROW(writeFeatureResponseHead(frame.data(), frameBytes + 8, /*requestId=*/1, entries),
                 std::invalid_argument);
    EXPECT_THROW(writeFeatureResponseHead(frame.data(), frameBytes - 8, /*requestId=*/1, entries),
                 std::invalid_argument);
    frame.resize(frameBytes);
    EXPECT_NO_THROW(writeFeatureResponseHead(frame.data(), frameBytes, /*requestId=*/1, entries));
    // The rows are the caller's: the head writer leaves them alone and zeroes only the padding after them.
    const size_t rowsStart = featureResponseHeadBytes(entries.size());
    for (size_t index = rowsStart; index < rowsStart + rowsBytes; ++index) {
        EXPECT_EQ(frame[index], 0xAB) << index;
    }
    for (size_t index = rowsStart + rowsBytes; index < frameBytes; ++index) {
        EXPECT_EQ(frame[index], 0) << index;
    }
}

TEST(WireFormat, FeatureResponseFrameBytesThrowsOnOverflow) {
    EXPECT_THROW(featureResponseFrameBytes(/*subResponseCount=*/1, UINT64_MAX), std::overflow_error);
    EXPECT_THROW(featureResponseFrameBytes(/*subResponseCount=*/1, UINT64_MAX - 70), std::overflow_error);
    EXPECT_THROW(featureResponseFrameBytes(SIZE_MAX / 16, /*rowsBytes=*/0), std::overflow_error);
}

TEST(WireFormat, MalformedFeatureCorpusNeverCrashesOrOverReads) {
    for (const test::MalformedFrame which : test::allMalformedFeatureFrames()) {
        const std::vector<uint8_t> frame = test::makeMalformedFrame(which);
        const DecodeResult result = decodeWholeFrame(frame, test::kCorpusMaxFrameBytes);
        EXPECT_EQ(result.status, DecodeStatus::ProtocolError) << static_cast<int>(which);
        EXPECT_FALSE(result.errorMessage.empty()) << static_cast<int>(which);
    }
}

TEST(WireFormat, EveryTruncatedFeatureResponseIsRejected) {
    const std::vector<uint8_t> frame = test::makeValidFeatureResponseFrame();
    const FrameHeader header = headerOf(frame);
    for (size_t cut = kFrameHeaderBytes; cut < frame.size(); ++cut) {
        const std::vector<uint8_t> truncated(frame.begin() + kFrameHeaderBytes, frame.begin() + cut);
        std::vector<FeatureSubResponseEntry> entries;
        const uint8_t* rows = nullptr;
        EXPECT_EQ(decodeFeatureResponse(header, truncated.data(), truncated.size(), entries, rows).status,
                  DecodeStatus::ProtocolError)
            << cut;
    }
}

TEST(WireFormat, EveryTruncatedFeatureRequestIsRejected) {
    const std::vector<uint8_t> frame = encodeFeatureRequest(
        /*requestId=*/1, {FeatureSubRequest{/*subRequestId=*/1, /*featureTypeId=*/0, /*storeMask=*/1, {4, 5, 6}}});
    const FrameHeader header = headerOf(frame);
    for (size_t cut = kFrameHeaderBytes; cut < frame.size(); ++cut) {
        const std::vector<uint8_t> truncated(frame.begin() + kFrameHeaderBytes, frame.begin() + cut);
        std::vector<FeatureSubRequest> decoded;
        EXPECT_EQ(decodeFeatureRequest(header, truncated.data(), truncated.size(), decoded).status,
                  DecodeStatus::ProtocolError)
            << cut;
    }
}

TEST(WireFormat, FeatureSchemaFingerprintDependsOnEveryField) {
    const FeatureStoreSchema absent{/*present=*/false, /*scalarType=*/0, /*columns=*/0, /*rowBytes=*/0};
    const FeatureStoreSchema labels{/*present=*/true, /*scalarType=*/4, /*columns=*/1, /*rowBytes=*/8};
    const FeatureStoreSchema raw{/*present=*/true, /*scalarType=*/6, /*columns=*/16, /*rowBytes=*/64};
    const FeatureStoreSchema packed{/*present=*/true, /*scalarType=*/5, /*columns=*/16, /*rowBytes=*/32};
    const std::vector<FeatureTypeSchema> base = {
        FeatureTypeSchema{"node__a", labels, raw, packed},
        FeatureTypeSchema{"node__b", absent, raw, absent},
    };
    const uint64_t baseValue = featureSchemaFingerprint(base, /*numPartitions=*/2);
    EXPECT_EQ(baseValue, featureSchemaFingerprint(base, /*numPartitions=*/2));
    EXPECT_NE(baseValue, featureSchemaFingerprint(base, /*numPartitions=*/3));

    std::vector<FeatureTypeSchema> changed = base;
    changed[0].key = "node__0";
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));

    changed = base;
    changed[1].nodeLabels.present = true;
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));
    changed = base;
    changed[0].packed.present = false;
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));
    changed = base;
    changed[0].raw.scalarType += 1;
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));
    changed = base;
    changed[0].raw.columns += 1;
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));
    changed = base;
    changed[0].raw.rowBytes += 1;
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));
    // Types must be strictly sorted by key.
    changed = {base[1], base[0]};
    EXPECT_THROW(featureSchemaFingerprint(changed, /*numPartitions=*/2), std::invalid_argument);
    changed = {base[0], base[0]};
    EXPECT_THROW(featureSchemaFingerprint(changed, /*numPartitions=*/2), std::invalid_argument);
}

TEST(WireFormat, NeighborFramesAreByteIdenticalToTheGoldenVectors) {
    const std::vector<uint8_t> request = encodeNeighborRequest(
        /*requestId=*/5,
        /*withEdgeIds=*/true,
        {NeighborSubRequest{/*subRequestId=*/1, /*edgeTypeId=*/0, /*requestedNeighborsPerId=*/3, {4, 5}},
         NeighborSubRequest{/*subRequestId=*/2, /*edgeTypeId=*/1, /*requestedNeighborsPerId=*/-1, {}}});
    EXPECT_EQ(request, std::vector<uint8_t>(std::begin(kGoldenNeighborRequest), std::end(kGoldenNeighborRequest)));
    const std::vector<uint8_t> response = encodeNeighborResponse(
        /*requestId=*/5,
        /*withEdgeIds=*/true,
        {NeighborSubResponse{/*subRequestId=*/1, /*status=*/0, {2, 0}, {9, 8}, {100, 101}},
         NeighborSubResponse{/*subRequestId=*/2, /*status=*/1, {}, {}, {}}});
    EXPECT_EQ(response, std::vector<uint8_t>(std::begin(kGoldenNeighborResponse), std::end(kGoldenNeighborResponse)));
}

// The worked example of the frame limit: payload bytes are counted without the 32-byte header.
TEST(WireFormat, FrameLimitWorkedExampleNumbers) {
    constexpr uint64_t kMaxFrameBytes = 8192;
    // One sub-response of 1,024-byte rows: 7 rows fit, 8 do not.
    EXPECT_EQ(featureResponseFrameBytes(/*subResponseCount=*/1, /*rowsBytes=*/7 * 1024) - kFrameHeaderBytes, 7232U);
    EXPECT_LE(7232U, kMaxFrameBytes);
    EXPECT_EQ(featureResponseFrameBytes(/*subResponseCount=*/1, /*rowsBytes=*/8 * 1024) - kFrameHeaderBytes, 8256U);
    EXPECT_GT(8256U, kMaxFrameBytes);

    // One sub-request: payloadBytes = 56 + 8 I, so 1,017 ids give exactly the limit.
    const std::vector<int64_t> ids(1017, 1);
    const std::vector<uint8_t> request = encodeFeatureRequest(
        /*requestId=*/1, {FeatureSubRequest{/*subRequestId=*/1, /*featureTypeId=*/0, /*storeMask=*/2, ids}});
    EXPECT_EQ(request.size() - kFrameHeaderBytes, kMaxFrameBytes);
}

} // namespace
} // namespace gigl::transport
