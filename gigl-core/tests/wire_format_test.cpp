#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "networking/wire_format.h"
#include "wire_format_test_corpus.h"

namespace gigl::networking {
namespace {

constexpr uint64_t kMaxFrameBytes = 1ULL << 20;

FrameHeader headerOf(const std::vector<uint8_t>& frame) {
    FrameHeader header{};
    const DecodeResult result = decodeFrameHeader(frame.data(), frame.size(), kMaxFrameBytes, header);
    EXPECT_EQ(result.status, DecodeStatus::Ok) << result.errorMessage;
    EXPECT_EQ(header.payloadBytes, frame.size() - kFrameHeaderBytes);
    EXPECT_EQ(frame.size() % 8, 0u);
    return header;
}

// Decodes a whole frame the way a server would: the header, then the payload decoder of its type. Both run on
// exact-size heap copies, so AddressSanitizer sees any read past the end.
DecodeResult decodeWholeFrame(const std::vector<uint8_t>& frame, uint64_t maxFrameBytes) {
    const std::vector<uint8_t> headerBytes(frame.begin(), frame.begin() + std::min(frame.size(), kFrameHeaderBytes));
    FrameHeader header{};
    const DecodeResult headerResult = decodeFrameHeader(headerBytes.data(), headerBytes.size(), maxFrameBytes, header);
    if (headerResult.status != DecodeStatus::Ok) {
        return headerResult;
    }
    const std::vector<uint8_t> payload(frame.begin() + kFrameHeaderBytes, frame.end());
    switch (header.messageType) {
        case MessageType::Hello: {
            HelloMessage out{};
            return decodeHello(header, payload.data(), payload.size(), out);
        }
        case MessageType::FeatureHello: {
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
        case MessageType::FeatureRequest: {
            std::vector<FeatureSubRequest> out;
            return decodeFeatureRequest(header, payload.data(), payload.size(), out);
        }
        case MessageType::FeatureResponse: {
            std::vector<FeatureSubResponse> out;
            const uint8_t* rows = nullptr;
            return test::decodeFeatureResponse(header, payload.data(), payload.size(), out, rows);
        }
        case MessageType::Error: {
            ErrorMessage out{};
            return decodeError(header, payload.data(), payload.size(), out);
        }
        case MessageType::Goodbye:
            return headerResult;
    }
    return headerResult;
}

std::vector<uint8_t> featureResponseFrame(uint64_t requestId,
                                          const std::vector<FeatureSubResponse>& entries,
                                          const std::vector<uint8_t>& rows) {
    std::vector<uint8_t> frame(featureResponseFrameBytes(entries.size(), rows.size()), /*value=*/0xEE);
    writeFeatureResponseHead(frame.data(), frame.size(), requestId, entries); // must overwrite the padding with zeros
    std::memcpy(frame.data() + featureResponseHeadBytes(entries.size()), rows.data(), rows.size());
    return frame;
}

std::vector<uint8_t> rowBytesOf(size_t count) {
    std::vector<uint8_t> rows(count);
    for (size_t index = 0; index < count; ++index) {
        rows[index] = static_cast<uint8_t>(index * 7 + 1);
    }
    return rows;
}

// One message of the round-trip table: the frame, what its header says, and a check that decodes it and compares.
struct RoundTripCase {
    std::string name;
    std::vector<uint8_t> frame;
    MessageType type;
    uint32_t entryCount;
    std::function<void(const FrameHeader&, const uint8_t* payload, size_t size)> checkDecoded;
    uint64_t requestId = 0; // what the header must carry
};

std::vector<RoundTripCase> makeRoundTripCases() {
    std::vector<RoundTripCase> cases;
    const std::vector<NeighborSubRequest> requests = {
        {/*subRequestId=*/11, /*edgeTypeId=*/2, /*requestedNeighborsPerId=*/5, {1, 2, 3}},
        {/*subRequestId=*/12, /*edgeTypeId=*/0, /*requestedNeighborsPerId=*/-1, {}},
        {/*subRequestId=*/13, /*edgeTypeId=*/7, /*requestedNeighborsPerId=*/9, {40}},
    };
    for (const bool withEdgeIds : {false, true}) {
        cases.push_back({withEdgeIds ? "NeighborRequestWithEdgeIdFlag" : "NeighborRequest",
                         encodeNeighborRequest(/*requestId=*/77, withEdgeIds, requests),
                         MessageType::NeighborRequest,
                         3,
                         [requests](const FrameHeader& header, const uint8_t* payload, size_t size) {
                             std::vector<NeighborSubRequest> decoded;
                             ASSERT_EQ(decodeNeighborRequest(header, payload, size, decoded).status, DecodeStatus::Ok);
                             ASSERT_EQ(decoded.size(), requests.size());
                             for (size_t index = 0; index < requests.size(); ++index) {
                                 EXPECT_EQ(decoded[index].subRequestId, requests[index].subRequestId);
                                 EXPECT_EQ(decoded[index].edgeTypeId, requests[index].edgeTypeId);
                                 EXPECT_EQ(decoded[index].requestedNeighborsPerId,
                                           requests[index].requestedNeighborsPerId);
                                 EXPECT_EQ(decoded[index].ids, requests[index].ids);
                             }
                         }});
    }
    for (const bool withEdgeIds : {false, true}) {
        // A normal sub-response, a failed one and an empty one.
        std::vector<NeighborSubResponse> responses = {
            {/*subRequestId=*/11, /*status=*/0, {2, 0, 1}, {100, 101, 102}, {}},
            {/*subRequestId=*/12, /*status=*/3, {}, {}, {}},
            {/*subRequestId=*/13, /*status=*/0, {0}, {}, {}},
        };
        if (withEdgeIds) {
            responses[0].edgeIds = {900, 901, 902};
        }
        cases.push_back({withEdgeIds ? "NeighborResponseWithEdgeIds" : "NeighborResponse",
                         encodeNeighborResponse(/*requestId=*/78, withEdgeIds, responses),
                         MessageType::NeighborResponse,
                         3,
                         [responses](const FrameHeader& header, const uint8_t* payload, size_t size) {
                             std::vector<NeighborSubResponse> decoded;
                             ASSERT_EQ(decodeNeighborResponse(header, payload, size, decoded).status, DecodeStatus::Ok);
                             ASSERT_EQ(decoded.size(), responses.size());
                             for (size_t index = 0; index < responses.size(); ++index) {
                                 EXPECT_EQ(decoded[index].subRequestId, responses[index].subRequestId);
                                 EXPECT_EQ(decoded[index].status, responses[index].status);
                                 EXPECT_EQ(decoded[index].counts, responses[index].counts);
                                 EXPECT_EQ(decoded[index].neighbors, responses[index].neighbors);
                                 EXPECT_EQ(decoded[index].edgeIds, responses[index].edgeIds);
                             }
                         }});
    }
    const std::vector<FeatureSubRequest> featureRequests = {
        {/*subRequestId=*/21, /*featureTypeId=*/0, kFeatureStoreRaw, {5, 6}},
        {/*subRequestId=*/22, /*featureTypeId=*/1, kFeatureStoreMaskAll, {}},
        {/*subRequestId=*/23, /*featureTypeId=*/1, kFeatureStorePacked, {9, 8, 7}},
    };
    cases.push_back({"FeatureRequest",
                     encodeFeatureRequest(/*requestId=*/79, featureRequests),
                     MessageType::FeatureRequest,
                     3,
                     [featureRequests](const FrameHeader& header, const uint8_t* payload, size_t size) {
                         std::vector<FeatureSubRequest> decoded;
                         ASSERT_EQ(decodeFeatureRequest(header, payload, size, decoded).status, DecodeStatus::Ok);
                         ASSERT_EQ(decoded.size(), featureRequests.size());
                         for (size_t index = 0; index < featureRequests.size(); ++index) {
                             EXPECT_EQ(decoded[index].subRequestId, featureRequests[index].subRequestId);
                             EXPECT_EQ(decoded[index].featureTypeId, featureRequests[index].featureTypeId);
                             EXPECT_EQ(decoded[index].storeMask, featureRequests[index].storeMask);
                             EXPECT_EQ(decoded[index].ids, featureRequests[index].ids);
                         }
                     }});
    // Rows of 3 and 5 bytes, so the frame needs padding; a failed and a zero-width sub-response.
    const std::vector<FeatureSubResponse> entries = {
        {/*subRequestId=*/21, /*status=*/0, kFeatureStoreRaw, /*rowCount=*/2, /*rowBytes=*/3},
        {/*subRequestId=*/22, /*status=*/4, kFeatureStoreRaw, /*rowCount=*/0, /*rowBytes=*/0},
        {/*subRequestId=*/23, /*status=*/0, kFeatureStorePacked, /*rowCount=*/1, /*rowBytes=*/5},
        {/*subRequestId=*/24, /*status=*/0, kFeatureStoreNodeLabels, /*rowCount=*/6, /*rowBytes=*/0},
    };
    const std::vector<uint8_t> rows = rowBytesOf(2 * 3 + 5);
    cases.push_back(
        {"FeatureResponse",
         featureResponseFrame(/*requestId=*/80, entries, rows),
         MessageType::FeatureResponse,
         4,
         [entries, rows](const FrameHeader& header, const uint8_t* payload, size_t size) {
             std::vector<FeatureSubResponse> decoded;
             const uint8_t* decodedRows = nullptr;
             ASSERT_EQ(test::decodeFeatureResponse(header, payload, size, decoded, decodedRows).status,
                       DecodeStatus::Ok);
             ASSERT_EQ(decoded.size(), entries.size());
             EXPECT_EQ(std::memcmp(decoded.data(), entries.data(), size_t{32} * entries.size()), 0);
             EXPECT_EQ(std::memcmp(decodedRows, rows.data(), rows.size()), 0);
             // The staged decoder reads the entries alone and learns the row bytes from them.
             uint64_t rowsBytes = 0;
             ASSERT_EQ(
                 decodeFeatureSubResponseTable(header, payload, size_t{32} * entries.size(), decoded, rowsBytes).status,
                 DecodeStatus::Ok);
             EXPECT_EQ(rowsBytes, rows.size());
         }});
    const HelloMessage hello{/*schemaFingerprint=*/0x1122334455667788ULL,
                             /*clientPartitionIndex=*/3,
                             /*clientProcessId=*/4242};
    for (const MessageType type : {MessageType::Hello, MessageType::FeatureHello}) {
        cases.push_back({type == MessageType::Hello ? "Hello" : "FeatureHello",
                         encodeHello(/*requestId=*/9, hello, type),
                         type,
                         0,
                         [hello](const FrameHeader& header, const uint8_t* payload, size_t size) {
                             HelloMessage decoded{};
                             ASSERT_EQ(decodeHello(header, payload, size, decoded).status, DecodeStatus::Ok);
                             EXPECT_EQ(decoded.schemaFingerprint, hello.schemaFingerprint);
                             EXPECT_EQ(decoded.clientPartitionIndex, hello.clientPartitionIndex);
                             EXPECT_EQ(decoded.clientProcessId, hello.clientProcessId);
                         }});
    }
    cases.push_back({"HelloAck",
                     encodeHelloAck(/*requestId=*/9, HelloAckMessage{/*serverPartitionIndex=*/5, 1ULL << 31}),
                     MessageType::HelloAck,
                     0,
                     [](const FrameHeader& header, const uint8_t* payload, size_t size) {
                         HelloAckMessage decoded{};
                         ASSERT_EQ(decodeHelloAck(header, payload, size, decoded).status, DecodeStatus::Ok);
                         // The reserved word (payload bytes 4 to 7) is written as zero.
                         uint32_t reserved = 1;
                         std::memcpy(&reserved, payload + 4, sizeof(reserved));
                         EXPECT_EQ(reserved, 0u);
                         EXPECT_EQ(decoded.serverPartitionIndex, 5u);
                         EXPECT_EQ(decoded.maxFrameBytes, 1ULL << 31);
                     }});
    for (const std::string text : {"", "x", "lookup failed: 12345"}) {
        cases.push_back(
            {"Error:" + text,
             encodeError(ErrorMessage{/*requestId=*/31, static_cast<uint32_t>(ErrorCode::LookupFailed), text}),
             MessageType::Error,
             0,
             [text](const FrameHeader& header, const uint8_t* payload, size_t size) {
                 ErrorMessage decoded{};
                 ASSERT_EQ(decodeError(header, payload, size, decoded).status, DecodeStatus::Ok);
                 EXPECT_EQ(decoded.requestId, 31u);
                 EXPECT_EQ(decoded.errorCode, static_cast<uint32_t>(ErrorCode::LookupFailed));
                 EXPECT_EQ(decoded.message, text);
             }});
    }
    cases.push_back({"Goodbye", encodeGoodbye(/*requestId=*/5), MessageType::Goodbye, 0, nullptr});
    // The request id each case above was encoded with.
    for (RoundTripCase& roundTrip : cases) {
        if (roundTrip.name.rfind("NeighborRequest", 0) == 0) {
            roundTrip.requestId = 77;
        } else if (roundTrip.name.rfind("NeighborResponse", 0) == 0) {
            roundTrip.requestId = 78;
        } else if (roundTrip.name == "FeatureRequest") {
            roundTrip.requestId = 79;
        } else if (roundTrip.name == "FeatureResponse") {
            roundTrip.requestId = 80;
        } else if (roundTrip.name == "Hello" || roundTrip.name == "FeatureHello" || roundTrip.name == "HelloAck") {
            roundTrip.requestId = 9;
        } else if (roundTrip.name.rfind("Error:", 0) == 0) {
            roundTrip.requestId = 31;
        } else if (roundTrip.name == "Goodbye") {
            roundTrip.requestId = 5;
        }
    }
    return cases;
}

TEST(WireFormat, EveryMessageRoundTrips) {
    for (const RoundTripCase& roundTrip : makeRoundTripCases()) {
        SCOPED_TRACE(roundTrip.name);
        const FrameHeader header = headerOf(roundTrip.frame);
        EXPECT_EQ(header.messageType, roundTrip.type);
        EXPECT_EQ(header.entryCount, roundTrip.entryCount);
        EXPECT_EQ(header.requestId, roundTrip.requestId);
        EXPECT_EQ(decodeWholeFrame(roundTrip.frame, kMaxFrameBytes).status, DecodeStatus::Ok);
        if (roundTrip.checkDecoded) {
            const std::vector<uint8_t> payload(roundTrip.frame.begin() + kFrameHeaderBytes, roundTrip.frame.end());
            roundTrip.checkDecoded(header, payload.data(), payload.size());
        }
    }
}

TEST(WireFormat, TheEdgeIdFlagIsSetOnlyWhenEdgeIdsAreCarried) {
    const std::vector<NeighborSubResponse> responses = {{/*subRequestId=*/1, /*status=*/0, {1}, {5}, {6}}};
    EXPECT_EQ(headerOf(encodeNeighborResponse(/*requestId=*/1, /*withEdgeIds=*/true, responses)).flags,
              kFlagWithEdgeIds);
    EXPECT_EQ(headerOf(encodeNeighborResponse(/*requestId=*/1, /*withEdgeIds=*/false, responses)).flags, 0u);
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

TEST(WireFormat, AFrameOverTheLimitIsRejectedFromItsHeaderAlone) {
    const std::vector<uint8_t> frame = encodeNeighborRequest(
        /*requestId=*/1,
        /*withEdgeIds=*/false,
        {{/*subRequestId=*/1, /*edgeTypeId=*/0, /*requestedNeighborsPerId=*/1, {1, 2, 3}}});
    const uint64_t payloadBytes = frame.size() - kFrameHeaderBytes; // 32-byte entry + 3 ids
    ASSERT_EQ(payloadBytes, 56u);
    FrameHeader header{};
    // Only the header bytes are given, so nothing of the payload can have been looked at.
    EXPECT_EQ(decodeFrameHeader(frame.data(), kFrameHeaderBytes, payloadBytes - 1, header).status,
              DecodeStatus::ProtocolError);
    EXPECT_EQ(decodeFrameHeader(frame.data(), kFrameHeaderBytes, payloadBytes, header).status, DecodeStatus::Ok);
}

TEST(WireFormat, BigArraysAreEightByteAlignedAndFeatureRowsPointIntoTheFrame) {
    const std::vector<NeighborSubResponse> responses = {
        {/*subRequestId=*/1, /*status=*/0, {2, 1}, {10, 11, 12}, {20, 21, 22}},
        {/*subRequestId=*/2, /*status=*/0, {0}, {}, {}},
    };
    const std::vector<uint8_t> frame = encodeNeighborResponse(/*requestId=*/1, /*withEdgeIds=*/true, responses);
    // Entries, then every count (3), every neighbor (3), every edge id (3), each array int64 at an 8-byte offset.
    const size_t countsOffset = kFrameHeaderBytes + 2 * 32;
    const std::vector<int64_t> expected = {2, 1, 0, 10, 11, 12, 20, 21, 22};
    ASSERT_EQ(frame.size(), countsOffset + expected.size() * 8);
    EXPECT_EQ(countsOffset % 8, 0u);
    std::vector<int64_t> actual(expected.size());
    std::memcpy(actual.data(), frame.data() + countsOffset, frame.size() - countsOffset);
    EXPECT_EQ(actual, expected);

    const std::vector<FeatureSubResponse> entries = {
        {/*subRequestId=*/1, /*status=*/0, kFeatureStoreRaw, /*rowCount=*/2, /*rowBytes=*/3}};
    const std::vector<uint8_t> rows = rowBytesOf(6);
    const std::vector<uint8_t> featureFrame = featureResponseFrame(/*requestId=*/1, entries, rows);
    const FrameHeader header = headerOf(featureFrame);
    std::vector<FeatureSubResponse> decoded;
    const uint8_t* decodedRows = nullptr;
    ASSERT_EQ(test::decodeFeatureResponse(
                  header, featureFrame.data() + kFrameHeaderBytes, header.payloadBytes, decoded, decodedRows)
                  .status,
              DecodeStatus::Ok);
    EXPECT_EQ(decodedRows, featureFrame.data() + featureResponseHeadBytes(entries.size()));
    EXPECT_EQ((decodedRows - featureFrame.data()) % 8, 0);
}

TEST(WireFormat, AnEntryCountOfTwoToTheThirtyTwoMinusOneAllocatesNothingAndIsRejected) {
    const std::vector<uint8_t> frame = test::makeMalformedFrame(test::MalformedFrame::EntryCountMaxUint32);
    const FrameHeader header = headerOf(frame);
    ASSERT_EQ(header.entryCount, UINT32_MAX);
    const std::vector<uint8_t> payload(frame.begin() + kFrameHeaderBytes, frame.end());
    std::vector<NeighborSubRequest> decoded;
    EXPECT_EQ(decodeNeighborRequest(header, payload.data(), payload.size(), decoded).status,
              DecodeStatus::ProtocolError);
    EXPECT_EQ(decoded.capacity(), 0u);

    const std::vector<uint8_t> featureFrame =
        test::makeMalformedFrame(test::MalformedFrame::FeatureRequestEntryCountMaxUint32);
    const std::vector<uint8_t> featurePayload(featureFrame.begin() + kFrameHeaderBytes, featureFrame.end());
    std::vector<FeatureSubRequest> featureDecoded;
    EXPECT_EQ(decodeFeatureRequest(headerOf(featureFrame), featurePayload.data(), featurePayload.size(), featureDecoded)
                  .status,
              DecodeStatus::ProtocolError);
    EXPECT_EQ(featureDecoded.capacity(), 0u);
}

TEST(WireFormat, AFeatureRequestWithTooManySubRequestsIsRejectedBeforeAnythingIsAllocated) {
    FrameHeader header{};
    header.messageType = MessageType::FeatureRequest;
    header.entryCount = static_cast<uint32_t>(kMaxFeatureSubRequestsPerFrame + 1);
    header.payloadBytes = 0;
    std::vector<FeatureSubRequest> decoded;
    EXPECT_EQ(decodeFeatureRequest(header, /*payload=*/nullptr, /*size=*/0, decoded).status,
              DecodeStatus::ProtocolError);
    EXPECT_EQ(decoded.capacity(), 0u);
}

TEST(WireFormat, MalformedCorpusNeverCrashesOrOverReads) {
    std::vector<test::MalformedFrame> all = test::allMalformedFrames();
    for (const test::MalformedFrame which : test::allMalformedFeatureFrames()) {
        all.push_back(which);
    }
    for (const test::MalformedFrame which : all) {
        const std::vector<uint8_t> frame = test::makeMalformedFrame(which);
        const DecodeResult result = decodeWholeFrame(frame, test::kCorpusMaxFrameBytes);
        EXPECT_EQ(result.status, DecodeStatus::ProtocolError) << static_cast<int>(which);
        EXPECT_FALSE(result.errorMessage.empty()) << static_cast<int>(which);
    }
    // A well-formed frame of the wrong type for the decoder is malformed too.
    const std::vector<uint8_t> ack = encodeHelloAck(/*requestId=*/1, HelloAckMessage{0, 1ULL << 20});
    HelloMessage decodedHello{};
    EXPECT_EQ(
        decodeHello(headerOf(ack), ack.data() + kFrameHeaderBytes, ack.size() - kFrameHeaderBytes, decodedHello).status,
        DecodeStatus::ProtocolError);
}

// Every truncation, several values at every byte position and thousands of random 8-byte overwrites of every valid
// frame must decode to Ok or a protocol error (or "need more bytes" for a short header), and never read outside the
// bytes given: each decode runs on an exact-size heap copy.
TEST(WireFormat, CorruptedAndTruncatedFramesNeverCrashOrOverRead) {
    std::mt19937_64 random(/*seed=*/12345);
    for (const RoundTripCase& roundTrip : makeRoundTripCases()) {
        SCOPED_TRACE(roundTrip.name);
        const std::vector<uint8_t>& frame = roundTrip.frame;
        for (size_t length = 0; length < frame.size(); ++length) {
            const std::vector<uint8_t> truncated(frame.begin(), frame.begin() + length);
            const DecodeStatus expected =
                length < kFrameHeaderBytes ? DecodeStatus::NeedMoreBytes : DecodeStatus::ProtocolError;
            EXPECT_EQ(decodeWholeFrame(truncated, kMaxFrameBytes).status, expected) << length;
        }
        for (size_t index = 0; index < frame.size(); ++index) {
            for (const uint8_t value : {uint8_t{0x00}, uint8_t{0x01}, uint8_t{0x7F}, uint8_t{0x80}, uint8_t{0xFF}}) {
                std::vector<uint8_t> changed = frame;
                changed[index] = value;
                EXPECT_NE(decodeWholeFrame(changed, kMaxFrameBytes).status, DecodeStatus::NeedMoreBytes);
            }
        }
        // Aimed at the counts: huge values must be rejected by the overflow checks, not by running out of memory.
        for (int round = 0; round < 2000; ++round) {
            std::vector<uint8_t> changed = frame;
            const size_t offset = (random() % (changed.size() / 8)) * 8;
            const uint64_t value = (round % 2 == 0) ? random() : ~uint64_t{0} >> (random() % 8);
            std::memcpy(changed.data() + offset, &value, sizeof(value));
            EXPECT_NE(decodeWholeFrame(changed, kMaxFrameBytes).status, DecodeStatus::NeedMoreBytes);
        }
    }
}

TEST(WireFormat, SchemaFingerprintDependsOnOrderDirectionAndPartitions) {
    const std::vector<std::string> keys = {"a__to__b", "b__to__c"};
    const uint64_t base = schemaFingerprint(keys, "out", /*numPartitions=*/2);
    EXPECT_EQ(base, schemaFingerprint(keys, "out", /*numPartitions=*/2));
    EXPECT_NE(base, schemaFingerprint({"b__to__c", "a__to__b"}, "out", /*numPartitions=*/2));
    EXPECT_NE(base, schemaFingerprint({"a__to__b", "b__to__d"}, "out", /*numPartitions=*/2));
    EXPECT_NE(base, schemaFingerprint(keys, "in", /*numPartitions=*/2));
    EXPECT_NE(base, schemaFingerprint(keys, "out", /*numPartitions=*/3));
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

} // namespace
} // namespace gigl::networking
