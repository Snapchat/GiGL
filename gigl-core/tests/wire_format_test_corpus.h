// Malformed-frame corpus for the neighbor fetch wire format, shared by the codec test and the server test.
//
// Header-only and torch-free. Each case is a complete byte string as a peer would send it: decodeFrameHeader, or the
// payload decoder of the header's message type run on exactly the bytes after the header, returns ProtocolError.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "networking/wire_format.h"

namespace gigl::networking::test {

enum class MalformedFrame {
    WrongMagic,
    WrongVersion,
    UnknownMessageType,
    PayloadOverMaxFrameBytes,
    PayloadBytesMax,
    GoodbyeWithPayload,             // Goodbye with payloadBytes 8
    EntryCountPastPayload,          // request whose header says 5 entries and whose payload holds 1
    EntryCountMaxUint32,            // request whose header says 2^32 - 1 entries
    HandshakeWithEntryCount,        // a valid Handshake whose header says 1 entry
    IdCountPastPayload,             // request whose entry claims 131072 ids and carries 16
    IdCountOverflows,               // idCount = 2^61, so idCount * 8 overflows
    IdCountsSumOverflow,            // two entries of idCount 2^63 each, so their sum overflows uint64_t
    IdsWithoutEntries,              // no entries, but 8 bytes of ids
    ExtraZeroBytesAfterIds,         // a valid request followed by 8 zero bytes
    RequestReservedNonZero,         // request entry with a non-zero reserved field
    NegativeCount,                  // response with a count of -1
    CountsExceedNeighbors,          // counts sum to 3, neighborCount is 1
    FailedSubResponseCarriesData,   // status 1 with idCount 1 and neighborCount 1
    ResponseReservedNonZero,        // response entry with a non-zero reserved field
    EdgeIdFlagWithoutEdgeIds,       // response flag bit 0 set and no edge id array
    ResponseEntryWithoutArrays,     // response entry with idCount 1 and no arrays
    HandshakeAckReservedNonZero,    // HandshakeAck with a non-zero reserved field
    HandshakeAckWithEntryCount,     // a valid HandshakeAck whose header says 1 entry
    ErrorWithEntryCount,            // a valid Error whose header says 1 entry
    ErrorNonZeroPadding,            // Error text of 3 bytes whose padding holds a non-zero byte
    ErrorTextLengthPastPayload,     // Error whose text length says 100 and whose payload carries 3 bytes
    HandshakeWithFlags,             // a valid neighbor Handshake with header flag bit 0 set
    FeatureHandshakeWithFlags,      // a valid feature Handshake with header flag bit 0 set
    FeatureResponseWithFlags,       // a valid FeatureResponse with header flag bit 0 set
    HandshakeReservedNonZero,       // Handshake with a non-zero reserved field
    HandshakeConnectionKindZero,    // Handshake with connectionKind 0
    HandshakeUnknownConnectionKind, // Handshake with connectionKind 3
    // Feature messages. These are listed by allMalformedFeatureFrames(), not allMalformedFrames().
    FeatureRequestEmptyStoreMask,                  // storeMask 0
    FeatureRequestUnknownStoreMaskBit,             // storeMask 8
    FeatureRequestIdCountOverflows,                // idCount = 2^61, so idCount * 8 overflows
    FeatureRequestWithEdgeIdFlag,                  // a valid request with header flag bit 0 set
    FeatureRequestEntryCountMaxUint32,             // header says 2^32 - 1 entries
    FeatureResponseEntryCountPastPayload,          // header says 2 entries, the payload holds 1
    FeatureResponseRowsLengthMismatch,             // entries sum to 96 row bytes, the payload carries 64
    FeatureResponseRowCountTimesRowBytesOverflows, // rowCount 2^40, rowBytes 2^40
    FeatureResponseStatusWithRows,                 // status 1 with rowCount 1
    FeatureResponseNonZeroPadding,                 // 5 row bytes whose last padding byte is 0xFF
    FeatureResponseInvalidStoreMask,               // storeMask 0
};

// The maxFrameBytes the corpus is built against.
inline constexpr uint64_t kCorpusMaxFrameBytes = 1ULL << 20;

namespace corpus_detail {

inline void appendBytes(const void* source, size_t byteCount, std::vector<uint8_t>& out) {
    const auto* bytes = static_cast<const uint8_t*>(source);
    out.insert(out.end(), bytes, bytes + byteCount);
}

template<typename Integer>
inline void appendInteger(Integer value, std::vector<uint8_t>& out) {
    appendBytes(&value, sizeof(value), out);
}

struct RawFrameFields {
    uint32_t magic = kFrameMagic;
    uint16_t protocolVersion = kProtocolVersion;
    uint16_t messageType = 0;
    uint32_t flags = 0;
    uint32_t entryCount = 0;
    uint64_t requestId = 1;
    bool overridePayloadBytes = false;
    uint64_t payloadBytes = 0;
};

inline RawFrameFields fieldsFor(MessageType type, uint32_t entryCount = 0) {
    RawFrameFields fields;
    fields.messageType = static_cast<uint16_t>(type);
    fields.entryCount = entryCount;
    return fields;
}

inline uint64_t alignEight(uint64_t value) {
    return (value + 7) & ~uint64_t{7};
}

// Writes the header, then `payload` zero-padded to a multiple of 8. Unless overridden, payloadBytes is the padded size.
inline std::vector<uint8_t> buildRawFrame(const RawFrameFields& fields, std::vector<uint8_t> payload = {}) {
    payload.resize(alignEight(payload.size()), 0);
    std::vector<uint8_t> frame;
    appendInteger<uint32_t>(fields.magic, frame);
    appendInteger<uint16_t>(fields.protocolVersion, frame);
    appendInteger<uint16_t>(fields.messageType, frame);
    appendInteger<uint32_t>(fields.flags, frame);
    appendInteger<uint32_t>(fields.entryCount, frame);
    appendInteger<uint64_t>(fields.requestId, frame);
    appendInteger<uint64_t>(fields.overridePayloadBytes ? fields.payloadBytes : payload.size(), frame);
    appendBytes(payload.data(), payload.size(), frame);
    return frame;
}

inline std::vector<uint8_t> concat(std::vector<uint8_t> first, const std::vector<uint8_t>& second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

inline std::vector<uint8_t> int64Bytes(const std::vector<int64_t>& values) {
    std::vector<uint8_t> bytes;
    for (int64_t value : values) {
        appendInteger<int64_t>(value, bytes);
    }
    return bytes;
}

// Every table entry is subRequestId = 1, two uint32 fields, a uint64 count, and for the 32-byte entries a last uint64.
inline std::vector<uint8_t> entry(uint32_t first,
                                  uint32_t second,
                                  uint64_t count,
                                  std::optional<uint64_t> last = std::nullopt) {
    std::vector<uint8_t> bytes;
    appendInteger<uint64_t>(/*subRequestId=*/1, bytes);
    appendInteger<uint32_t>(first, bytes);
    appendInteger<uint32_t>(second, bytes);
    appendInteger<uint64_t>(count, bytes);
    if (last) {
        appendInteger<uint64_t>(*last, bytes);
    }
    return bytes;
}

// 32 bytes: edgeTypeId 0, reserved, idCount, requestedNeighborsPerId 5.
inline std::vector<uint8_t> subRequestEntry(uint64_t idCount, uint32_t reserved = 0) {
    return entry(/*first=*/0, reserved, idCount, /*last=*/5);
}

// 32 bytes: status, reserved, idCount, neighborCount.
inline std::vector<uint8_t> subResponseEntry(uint32_t status,
                                             uint64_t idCount,
                                             uint64_t neighborCount,
                                             uint32_t reserved = 0) {
    return entry(status, reserved, idCount, neighborCount);
}

// 24 bytes: featureTypeId 0, storeMask, idCount.
inline std::vector<uint8_t> featureSubRequestEntry(uint32_t storeMask, uint64_t idCount) {
    return entry(/*first=*/0, storeMask, idCount);
}

// 32 bytes: status, storeMask, rowCount, rowBytes.
inline std::vector<uint8_t> featureSubResponseEntry(uint32_t status,
                                                    uint32_t storeMask,
                                                    uint64_t rowCount,
                                                    uint64_t rowBytes) {
    return entry(status, storeMask, rowCount, rowBytes);
}

// An Error payload: request id 1, error code 1, the given text length, then the text bytes.
inline std::vector<uint8_t> errorPayload(uint32_t textBytes, const std::string& text) {
    std::vector<uint8_t> payload;
    appendInteger<uint64_t>(/*requestId=*/1, payload);
    appendInteger<uint32_t>(/*errorCode=*/1, payload);
    appendInteger<uint32_t>(textBytes, payload);
    appendBytes(text.data(), text.size(), payload);
    return payload;
}

// A Handshake payload: schema fingerprint 0, the connection kind, client partition 0, process 0, the reserved field.
inline std::vector<uint8_t> handshakePayload(uint32_t connectionKind, uint32_t reserved = 0) {
    std::vector<uint8_t> payload;
    appendInteger<uint64_t>(/*schemaFingerprint=*/0, payload);
    appendInteger<uint32_t>(connectionKind, payload);
    appendInteger<uint32_t>(/*clientPartitionIndex=*/0, payload);
    appendInteger<uint32_t>(/*clientProcessId=*/0, payload);
    appendInteger<uint32_t>(reserved, payload);
    return payload;
}

} // namespace corpus_detail

inline std::vector<uint8_t> makeMalformedFrame(MalformedFrame which) {
    using namespace corpus_detail;
    switch (which) {
        case MalformedFrame::WrongMagic: {
            RawFrameFields fields = fieldsFor(MessageType::Goodbye);
            fields.magic = 0xDEADBEEF;
            return buildRawFrame(fields);
        }
        case MalformedFrame::WrongVersion: {
            RawFrameFields fields = fieldsFor(MessageType::Goodbye);
            fields.protocolVersion = kProtocolVersion + 1;
            return buildRawFrame(fields);
        }
        case MalformedFrame::UnknownMessageType: {
            RawFrameFields fields;
            fields.messageType = 99;
            return buildRawFrame(fields);
        }
        case MalformedFrame::PayloadOverMaxFrameBytes: {
            RawFrameFields fields = fieldsFor(MessageType::NeighborRequest);
            fields.overridePayloadBytes = true;
            fields.payloadBytes = kCorpusMaxFrameBytes + 1;
            return buildRawFrame(fields);
        }
        case MalformedFrame::PayloadBytesMax: {
            RawFrameFields fields = fieldsFor(MessageType::NeighborRequest);
            fields.overridePayloadBytes = true;
            fields.payloadBytes = UINT64_MAX;
            return buildRawFrame(fields);
        }
        case MalformedFrame::GoodbyeWithPayload:
            return buildRawFrame(fieldsFor(MessageType::Goodbye), std::vector<uint8_t>(8, 0));
        case MalformedFrame::EntryCountPastPayload:
            return buildRawFrame(fieldsFor(MessageType::NeighborRequest, /*entryCount=*/5),
                                 subRequestEntry(/*idCount=*/0));
        case MalformedFrame::EntryCountMaxUint32:
            return buildRawFrame(fieldsFor(MessageType::NeighborRequest, /*entryCount=*/UINT32_MAX),
                                 subRequestEntry(/*idCount=*/0));
        case MalformedFrame::HandshakeWithEntryCount:
            return buildRawFrame(fieldsFor(MessageType::Handshake, /*entryCount=*/1),
                                 handshakePayload(/*connectionKind=*/1));
        case MalformedFrame::IdCountPastPayload:
            return buildRawFrame(fieldsFor(MessageType::NeighborRequest, /*entryCount=*/1),
                                 concat(subRequestEntry(/*idCount=*/131072), int64Bytes({1, 2})));
        case MalformedFrame::IdCountOverflows:
            return buildRawFrame(fieldsFor(MessageType::NeighborRequest, /*entryCount=*/1),
                                 subRequestEntry(/*idCount=*/1ULL << 61));
        case MalformedFrame::IdCountsSumOverflow:
            return buildRawFrame(
                fieldsFor(MessageType::NeighborRequest, /*entryCount=*/2),
                concat(subRequestEntry(/*idCount=*/1ULL << 63), subRequestEntry(/*idCount=*/1ULL << 63)));
        case MalformedFrame::IdsWithoutEntries:
            return buildRawFrame(fieldsFor(MessageType::NeighborRequest, /*entryCount=*/0), int64Bytes({7}));
        case MalformedFrame::ExtraZeroBytesAfterIds:
            return buildRawFrame(fieldsFor(MessageType::NeighborRequest, /*entryCount=*/1),
                                 concat(concat(subRequestEntry(/*idCount=*/1), int64Bytes({7})), int64Bytes({0})));
        case MalformedFrame::RequestReservedNonZero:
            return buildRawFrame(fieldsFor(MessageType::NeighborRequest, /*entryCount=*/1),
                                 subRequestEntry(/*idCount=*/0, /*reserved=*/1));
        case MalformedFrame::NegativeCount:
            // Counts {-1, 1} sum to 0 = neighborCount, so only the sign is wrong.
            return buildRawFrame(
                fieldsFor(MessageType::NeighborResponse, /*entryCount=*/1),
                concat(subResponseEntry(/*status=*/0, /*idCount=*/2, /*neighborCount=*/0), int64Bytes({-1, 1})));
        case MalformedFrame::CountsExceedNeighbors:
            return buildRawFrame(
                fieldsFor(MessageType::NeighborResponse, /*entryCount=*/1),
                concat(subResponseEntry(/*status=*/0, /*idCount=*/1, /*neighborCount=*/1), int64Bytes({3, 5})));
        case MalformedFrame::FailedSubResponseCarriesData:
            return buildRawFrame(
                fieldsFor(MessageType::NeighborResponse, /*entryCount=*/1),
                concat(subResponseEntry(/*status=*/1, /*idCount=*/1, /*neighborCount=*/1), int64Bytes({1, 5})));
        case MalformedFrame::ResponseReservedNonZero:
            return buildRawFrame(fieldsFor(MessageType::NeighborResponse, /*entryCount=*/1),
                                 subResponseEntry(/*status=*/0, /*idCount=*/0, /*neighborCount=*/0, /*reserved=*/1));
        case MalformedFrame::EdgeIdFlagWithoutEdgeIds: {
            RawFrameFields fields = fieldsFor(MessageType::NeighborResponse, /*entryCount=*/1);
            fields.flags = static_cast<uint32_t>(FrameFlags::WithEdgeIds);
            return buildRawFrame(
                fields, concat(subResponseEntry(/*status=*/0, /*idCount=*/1, /*neighborCount=*/1), int64Bytes({1, 5})));
        }
        case MalformedFrame::ResponseEntryWithoutArrays:
            return buildRawFrame(fieldsFor(MessageType::NeighborResponse, /*entryCount=*/1),
                                 subResponseEntry(/*status=*/0, /*idCount=*/1, /*neighborCount=*/0));
        case MalformedFrame::HandshakeAckReservedNonZero: {
            std::vector<uint8_t> payload;
            appendInteger<uint32_t>(/*serverPartitionIndex=*/0, payload);
            appendInteger<uint32_t>(/*reserved=*/1, payload);
            appendInteger<uint64_t>(/*maxFrameBytes=*/1 << 20, payload);
            return buildRawFrame(fieldsFor(MessageType::HandshakeAck), payload);
        }
        case MalformedFrame::HandshakeAckWithEntryCount: {
            std::vector<uint8_t> payload;
            appendInteger<uint32_t>(/*serverPartitionIndex=*/0, payload);
            appendInteger<uint32_t>(/*reserved=*/0, payload);
            appendInteger<uint64_t>(/*maxFrameBytes=*/1 << 20, payload);
            return buildRawFrame(fieldsFor(MessageType::HandshakeAck, /*entryCount=*/1), payload);
        }
        case MalformedFrame::ErrorWithEntryCount:
            return buildRawFrame(fieldsFor(MessageType::Error, /*entryCount=*/1), errorPayload(/*textBytes=*/3, "abc"));
        case MalformedFrame::ErrorNonZeroPadding: {
            std::vector<uint8_t> frame =
                buildRawFrame(fieldsFor(MessageType::Error), errorPayload(/*textBytes=*/3, "abc"));
            frame.back() = 0x7F; // the last of the 5 padding bytes after the text
            return frame;
        }
        case MalformedFrame::ErrorTextLengthPastPayload:
            return buildRawFrame(fieldsFor(MessageType::Error), errorPayload(/*textBytes=*/100, "abc"));
        case MalformedFrame::HandshakeWithFlags: {
            RawFrameFields fields = fieldsFor(MessageType::Handshake);
            fields.flags = 1;
            return buildRawFrame(fields, handshakePayload(/*connectionKind=*/1));
        }
        case MalformedFrame::FeatureHandshakeWithFlags: {
            RawFrameFields fields = fieldsFor(MessageType::Handshake);
            fields.flags = 1;
            return buildRawFrame(fields, handshakePayload(/*connectionKind=*/2));
        }
        case MalformedFrame::HandshakeReservedNonZero:
            return buildRawFrame(fieldsFor(MessageType::Handshake),
                                 handshakePayload(/*connectionKind=*/1, /*reserved=*/1));
        case MalformedFrame::HandshakeConnectionKindZero:
            return buildRawFrame(fieldsFor(MessageType::Handshake), handshakePayload(/*connectionKind=*/0));
        case MalformedFrame::HandshakeUnknownConnectionKind:
            return buildRawFrame(fieldsFor(MessageType::Handshake), handshakePayload(/*connectionKind=*/3));
        case MalformedFrame::FeatureResponseWithFlags: {
            RawFrameFields fields = fieldsFor(MessageType::FeatureResponse, /*entryCount=*/1);
            fields.flags = 1;
            return buildRawFrame(
                fields, featureSubResponseEntry(/*status=*/0, /*storeMask=*/7, /*rowCount=*/0, /*rowBytes=*/0));
        }
        case MalformedFrame::FeatureRequestEmptyStoreMask:
            return buildRawFrame(fieldsFor(MessageType::FeatureRequest, /*entryCount=*/1),
                                 featureSubRequestEntry(/*storeMask=*/0, /*idCount=*/0));
        case MalformedFrame::FeatureRequestUnknownStoreMaskBit:
            return buildRawFrame(fieldsFor(MessageType::FeatureRequest, /*entryCount=*/1),
                                 featureSubRequestEntry(/*storeMask=*/8, /*idCount=*/0));
        case MalformedFrame::FeatureRequestIdCountOverflows:
            return buildRawFrame(fieldsFor(MessageType::FeatureRequest, /*entryCount=*/1),
                                 featureSubRequestEntry(/*storeMask=*/7, /*idCount=*/1ULL << 61));
        case MalformedFrame::FeatureRequestWithEdgeIdFlag: {
            RawFrameFields fields = fieldsFor(MessageType::FeatureRequest, /*entryCount=*/1);
            fields.flags = static_cast<uint32_t>(FrameFlags::WithEdgeIds);
            return buildRawFrame(fields,
                                 concat(featureSubRequestEntry(/*storeMask=*/7, /*idCount=*/1), int64Bytes({3})));
        }
        case MalformedFrame::FeatureRequestEntryCountMaxUint32:
            return buildRawFrame(fieldsFor(MessageType::FeatureRequest, /*entryCount=*/UINT32_MAX),
                                 featureSubRequestEntry(/*storeMask=*/7, /*idCount=*/0));
        case MalformedFrame::FeatureResponseEntryCountPastPayload:
            return buildRawFrame(
                fieldsFor(MessageType::FeatureResponse, /*entryCount=*/2),
                featureSubResponseEntry(/*status=*/0, /*storeMask=*/7, /*rowCount=*/0, /*rowBytes=*/0));
        case MalformedFrame::FeatureResponseRowsLengthMismatch:
            return buildRawFrame(
                fieldsFor(MessageType::FeatureResponse, /*entryCount=*/1),
                concat(featureSubResponseEntry(/*status=*/0, /*storeMask=*/7, /*rowCount=*/8, /*rowBytes=*/12),
                       std::vector<uint8_t>(64, 1)));
        case MalformedFrame::FeatureResponseRowCountTimesRowBytesOverflows:
            return buildRawFrame(fieldsFor(MessageType::FeatureResponse, /*entryCount=*/1),
                                 featureSubResponseEntry(/*status=*/0, /*storeMask=*/7, 1ULL << 40, 1ULL << 40));
        case MalformedFrame::FeatureResponseStatusWithRows:
            return buildRawFrame(
                fieldsFor(MessageType::FeatureResponse, /*entryCount=*/1),
                concat(featureSubResponseEntry(/*status=*/1, /*storeMask=*/7, /*rowCount=*/1, /*rowBytes=*/8),
                       std::vector<uint8_t>(8, 1)));
        case MalformedFrame::FeatureResponseNonZeroPadding: {
            std::vector<uint8_t> frame = buildRawFrame(
                fieldsFor(MessageType::FeatureResponse, /*entryCount=*/1),
                concat(featureSubResponseEntry(/*status=*/0, /*storeMask=*/2, /*rowCount=*/1, /*rowBytes=*/5),
                       std::vector<uint8_t>(5, 1)));
            frame.back() = 0xFF; // the last of the 3 padding bytes after the rows
            return frame;
        }
        case MalformedFrame::FeatureResponseInvalidStoreMask:
            return buildRawFrame(
                fieldsFor(MessageType::FeatureResponse, /*entryCount=*/1),
                featureSubResponseEntry(/*status=*/0, /*storeMask=*/0, /*rowCount=*/0, /*rowBytes=*/0));
    }
    return {};
}

inline std::vector<MalformedFrame> allMalformedFrames() {
    return {
        MalformedFrame::WrongMagic,
        MalformedFrame::WrongVersion,
        MalformedFrame::UnknownMessageType,
        MalformedFrame::PayloadOverMaxFrameBytes,
        MalformedFrame::PayloadBytesMax,
        MalformedFrame::GoodbyeWithPayload,
        MalformedFrame::EntryCountPastPayload,
        MalformedFrame::EntryCountMaxUint32,
        MalformedFrame::HandshakeWithEntryCount,
        MalformedFrame::IdCountPastPayload,
        MalformedFrame::IdCountOverflows,
        MalformedFrame::IdCountsSumOverflow,
        MalformedFrame::IdsWithoutEntries,
        MalformedFrame::ExtraZeroBytesAfterIds,
        MalformedFrame::RequestReservedNonZero,
        MalformedFrame::NegativeCount,
        MalformedFrame::CountsExceedNeighbors,
        MalformedFrame::FailedSubResponseCarriesData,
        MalformedFrame::ResponseReservedNonZero,
        MalformedFrame::EdgeIdFlagWithoutEdgeIds,
        MalformedFrame::ResponseEntryWithoutArrays,
        MalformedFrame::HandshakeAckReservedNonZero,
        MalformedFrame::HandshakeAckWithEntryCount,
        MalformedFrame::ErrorWithEntryCount,
        MalformedFrame::ErrorNonZeroPadding,
        MalformedFrame::ErrorTextLengthPastPayload,
        MalformedFrame::HandshakeReservedNonZero,
        MalformedFrame::HandshakeConnectionKindZero,
        MalformedFrame::HandshakeUnknownConnectionKind,
    };
}

// The malformed frames a server can receive in a NeighborRequest frame: the cases that go through its payload decoder
// with a request-shaped payload.
inline std::vector<MalformedFrame> malformedNeighborRequests() {
    return {
        MalformedFrame::EntryCountPastPayload,
        MalformedFrame::EntryCountMaxUint32,
        MalformedFrame::IdCountPastPayload,
        MalformedFrame::IdCountOverflows,
        MalformedFrame::IdCountsSumOverflow,
        MalformedFrame::IdsWithoutEntries,
        MalformedFrame::ExtraZeroBytesAfterIds,
        MalformedFrame::RequestReservedNonZero,
    };
}

// The feature cases only; allMalformedFrames() above stays the neighbor list.
inline std::vector<MalformedFrame> allMalformedFeatureFrames() {
    return {
        MalformedFrame::FeatureRequestEmptyStoreMask,
        MalformedFrame::FeatureRequestUnknownStoreMaskBit,
        MalformedFrame::FeatureRequestIdCountOverflows,
        MalformedFrame::FeatureRequestWithEdgeIdFlag,
        MalformedFrame::FeatureRequestEntryCountMaxUint32,
        MalformedFrame::FeatureResponseEntryCountPastPayload,
        MalformedFrame::FeatureResponseRowsLengthMismatch,
        MalformedFrame::FeatureResponseRowCountTimesRowBytesOverflows,
        MalformedFrame::FeatureResponseStatusWithRows,
        MalformedFrame::FeatureResponseNonZeroPadding,
        MalformedFrame::FeatureResponseInvalidStoreMask,
        MalformedFrame::HandshakeWithFlags,
        MalformedFrame::FeatureHandshakeWithFlags,
        MalformedFrame::FeatureResponseWithFlags,
    };
}

// Whole-payload decode of a FeatureResponse (the client streams rows with the staged decoder; only tests read a whole
// payload): the entries, then the zero padding after the rows. `rows` points into `payload`.
inline DecodeResult decodeFeatureResponse(const FrameHeader& header,
                                          const uint8_t* payload,
                                          size_t size,
                                          std::vector<FeatureSubResponse>& entries,
                                          const uint8_t*& rows) {
    const uint64_t tableBytes = kFeatureSubResponseEntryBytes * static_cast<uint64_t>(header.entryCount);
    if (size != header.payloadBytes || tableBytes > size) {
        return DecodeResult{DecodeStatus::ProtocolError, "the sub-response entries run past the payload"};
    }
    uint64_t rowsBytes = 0;
    const DecodeResult result = decodeFeatureSubResponseTable(header, payload, tableBytes, entries, rowsBytes);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    rows = payload + tableBytes;
    for (uint64_t index = tableBytes + rowsBytes; index < size; ++index) {
        if (payload[index] != 0) {
            return DecodeResult{DecodeStatus::ProtocolError, "alignment padding is not zero"};
        }
    }
    return result;
}

} // namespace gigl::networking::test
