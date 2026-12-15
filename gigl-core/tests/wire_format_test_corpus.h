// Malformed-frame corpus for the neighbor fetch wire format, shared by the codec test and the server test.
//
// Header-only and torch-free. Each case is a complete byte string as a peer would send it: decodeFrameHeader, or the
// payload decoder of the header's message type run on exactly the bytes after the header, returns ProtocolError.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "sampling/transport/wire_format.h"

namespace gigl::transport::test {

enum class MalformedFrame {
    WrongMagic,
    WrongVersion,
    UnknownMessageType,
    PayloadOverMaxFrameBytes,
    PayloadBytesMax,
    IdSectionPastPayload,            // request whose table claims a 1 MiB id section in a 200-byte payload
    IdCountOverflows,                // idCount = 2^61, so idCount * 8 overflows
    SectionLengthsOverflow,          // byteLengths whose sum overflows uint64_t
    NoSubRequestsButIds,             // empty sub-request table, non-empty id section
    NegativeCount,                   // response with a count of -1
    CountsExceedNeighbors,           // per-entry counts sum past neighborCount
    EdgeIdFlagWithoutSection,        // response flag bit 0 set, 3 sections
    ResponseTableEntryWithoutArrays, // response table of 1 entry with idCount 1, zero-length arrays
    GoodbyeWithPayload,              // Goodbye with payloadBytes 8
    // Feature messages. These are listed by allMalformedFeatureFrames(), not allMalformedFrames().
    FeatureRequestEmptyStoreMask,                  // storeMask 0
    FeatureRequestUnknownStoreMaskBit,             // storeMask 8
    FeatureRequestIdCountOverflows,                // idCount = 2^61, so idCount * 8 overflows
    FeatureRequestWithEdgeIdFlag,                  // a valid request with header flag bit 0 set
    FeatureResponseRowsLengthMismatch,             // table sums to 96 row bytes, the rows section says 64
    FeatureResponseRowCountTimesRowBytesOverflows, // rowCount 2^40, rowBytes 2^40
    FeatureResponseStatusWithRows,                 // status 1 with rowCount 1
    FeatureResponseNonZeroPadding,                 // 5 row bytes whose last padding byte is 0xFF
    FeatureResponseThreeSections,                  // a feature response with three sections
};

// The maxFrameBytes the corpus is built against.
inline constexpr uint64_t kCorpusMaxFrameBytes = 1ULL << 20;

namespace corpus_detail {

inline void appendBytes(std::vector<uint8_t>& out, const void* source, size_t byteCount) {
    const auto* bytes = static_cast<const uint8_t*>(source);
    out.insert(out.end(), bytes, bytes + byteCount);
}

template<typename Integer>
inline void appendInteger(std::vector<uint8_t>& out, Integer value) {
    appendBytes(out, &value, sizeof(value));
}

struct RawSection {
    uint32_t kind;
    uint32_t elementType;
    uint64_t declaredByteLength;
    std::vector<uint8_t> bytes; // what is actually sent; may differ from declaredByteLength
};

struct RawFrameFields {
    uint32_t magic = kFrameMagic;
    uint16_t protocolVersion = kProtocolVersion;
    uint16_t messageType = 0;
    uint32_t flags = 0;
    uint64_t requestId = 1;
    bool overridePayloadBytes = false;
    uint64_t payloadBytes = 0;
};

inline uint64_t alignEight(uint64_t value) {
    return (value + 7) & ~uint64_t{7};
}

// Writes header, section table (using each declaredByteLength) and each section's bytes padded to 8. Unless
// overridden, payloadBytes is the real size of everything after the header.
inline std::vector<uint8_t> buildRawFrame(const RawFrameFields& fields, const std::vector<RawSection>& sections) {
    std::vector<uint8_t> body;
    for (const RawSection& section : sections) {
        appendInteger<uint32_t>(body, section.kind);
        appendInteger<uint32_t>(body, section.elementType);
        appendInteger<uint64_t>(body, section.declaredByteLength);
    }
    for (const RawSection& section : sections) {
        appendBytes(body, section.bytes.data(), section.bytes.size());
        body.resize(alignEight(body.size()), 0);
    }
    std::vector<uint8_t> frame;
    appendInteger<uint32_t>(frame, fields.magic);
    appendInteger<uint16_t>(frame, fields.protocolVersion);
    appendInteger<uint16_t>(frame, fields.messageType);
    appendInteger<uint32_t>(frame, fields.flags);
    appendInteger<uint32_t>(frame, static_cast<uint32_t>(sections.size()));
    appendInteger<uint64_t>(frame, fields.requestId);
    appendInteger<uint64_t>(frame, fields.overridePayloadBytes ? fields.payloadBytes : body.size());
    appendBytes(frame, body.data(), body.size());
    return frame;
}

inline std::vector<uint8_t> int64Bytes(const std::vector<int64_t>& values) {
    std::vector<uint8_t> bytes;
    for (int64_t value : values) {
        appendInteger<int64_t>(bytes, value);
    }
    return bytes;
}

// One 40-byte sub-request table entry.
inline std::vector<uint8_t> subRequestEntry(uint64_t idCount) {
    std::vector<uint8_t> bytes;
    appendInteger<uint64_t>(bytes, /*subRequestId=*/1);
    appendInteger<uint32_t>(bytes, /*edgeTypeId=*/0);
    appendInteger<uint32_t>(bytes, /*reserved=*/0);
    appendInteger<uint64_t>(bytes, idCount);
    appendInteger<int64_t>(bytes, /*requestedNeighborsPerId=*/5);
    appendInteger<uint64_t>(bytes, /*randomStreamKey=*/0);
    return bytes;
}

// One 32-byte sub-response table entry.
inline std::vector<uint8_t> subResponseEntry(uint32_t hasEdgeIds, uint64_t idCount, uint64_t neighborCount) {
    std::vector<uint8_t> bytes;
    appendInteger<uint64_t>(bytes, /*subRequestId=*/1);
    appendInteger<uint32_t>(bytes, /*status=*/0);
    appendInteger<uint32_t>(bytes, hasEdgeIds);
    appendInteger<uint64_t>(bytes, idCount);
    appendInteger<uint64_t>(bytes, neighborCount);
    return bytes;
}

// One 24-byte feature sub-request table entry.
inline std::vector<uint8_t> featureSubRequestEntry(uint32_t storeMask, uint64_t idCount) {
    std::vector<uint8_t> bytes;
    appendInteger<uint64_t>(bytes, /*subRequestId=*/1);
    appendInteger<uint32_t>(bytes, /*featureTypeId=*/0);
    appendInteger<uint32_t>(bytes, storeMask);
    appendInteger<uint64_t>(bytes, idCount);
    return bytes;
}

// One 32-byte feature sub-response table entry.
inline std::vector<uint8_t> featureSubResponseEntry(uint32_t status,
                                                    uint32_t storeMask,
                                                    uint64_t rowCount,
                                                    uint64_t rowBytes) {
    std::vector<uint8_t> bytes;
    appendInteger<uint64_t>(bytes, /*subRequestId=*/1);
    appendInteger<uint32_t>(bytes, status);
    appendInteger<uint32_t>(bytes, storeMask);
    appendInteger<uint64_t>(bytes, rowCount);
    appendInteger<uint64_t>(bytes, rowBytes);
    return bytes;
}

constexpr uint32_t kStructElement = 4;
constexpr uint32_t kInt64Element = 1;
constexpr uint32_t kUint8Element = 2;

inline RawSection section(SectionKind kind, uint32_t elementType, std::vector<uint8_t> bytes) {
    const uint64_t length = bytes.size();
    return RawSection{static_cast<uint32_t>(kind), elementType, length, std::move(bytes)};
}

inline RawFrameFields fieldsFor(MessageType type) {
    RawFrameFields fields;
    fields.messageType = static_cast<uint16_t>(type);
    return fields;
}

} // namespace corpus_detail

inline std::vector<uint8_t> makeMalformedFrame(MalformedFrame which) {
    using namespace corpus_detail;
    switch (which) {
        case MalformedFrame::WrongMagic: {
            RawFrameFields fields = fieldsFor(MessageType::Goodbye);
            fields.magic = 0xDEADBEEF;
            return buildRawFrame(fields, {});
        }
        case MalformedFrame::WrongVersion: {
            RawFrameFields fields = fieldsFor(MessageType::Goodbye);
            fields.protocolVersion = 2;
            return buildRawFrame(fields, {});
        }
        case MalformedFrame::UnknownMessageType: {
            RawFrameFields fields;
            fields.messageType = 99;
            return buildRawFrame(fields, {});
        }
        case MalformedFrame::PayloadOverMaxFrameBytes: {
            RawFrameFields fields = fieldsFor(MessageType::NeighborRequest);
            fields.overridePayloadBytes = true;
            fields.payloadBytes = kCorpusMaxFrameBytes + 1;
            return buildRawFrame(fields, {});
        }
        case MalformedFrame::PayloadBytesMax: {
            RawFrameFields fields = fieldsFor(MessageType::NeighborRequest);
            fields.overridePayloadBytes = true;
            fields.payloadBytes = UINT64_MAX;
            return buildRawFrame(fields, {});
        }
        case MalformedFrame::IdSectionPastPayload: {
            // Table (32) + one entry (40) + 128 bytes of ids = 200 payload bytes; the table claims 1 MiB of ids.
            RawSection table =
                section(SectionKind::SubRequestTable, kStructElement, subRequestEntry(/*idCount=*/131072));
            RawSection ids = section(SectionKind::Ids, kInt64Element, std::vector<uint8_t>(128, 0));
            ids.declaredByteLength = 1ULL << 20;
            return buildRawFrame(fieldsFor(MessageType::NeighborRequest), {table, ids});
        }
        case MalformedFrame::IdCountOverflows: {
            RawSection table =
                section(SectionKind::SubRequestTable, kStructElement, subRequestEntry(/*idCount=*/1ULL << 61));
            RawSection ids = section(SectionKind::Ids, kInt64Element, {});
            return buildRawFrame(fieldsFor(MessageType::NeighborRequest), {table, ids});
        }
        case MalformedFrame::SectionLengthsOverflow: {
            RawSection table = section(SectionKind::SubRequestTable, kStructElement, {});
            table.declaredByteLength = 1ULL << 63;
            RawSection ids = section(SectionKind::Ids, kInt64Element, {});
            ids.declaredByteLength = 1ULL << 63;
            // 32 table bytes are really sent; the declared lengths sum past 2^64.
            return buildRawFrame(fieldsFor(MessageType::NeighborRequest), {table, ids});
        }
        case MalformedFrame::NoSubRequestsButIds: {
            RawSection table = section(SectionKind::SubRequestTable, kStructElement, {});
            RawSection ids = section(SectionKind::Ids, kInt64Element, int64Bytes({7}));
            return buildRawFrame(fieldsFor(MessageType::NeighborRequest), {table, ids});
        }
        case MalformedFrame::NegativeCount: {
            // Counts {-1, 1} sum to 0 = neighborCount, so only the sign is wrong.
            RawSection table = section(SectionKind::SubResponseTable,
                                       kStructElement,
                                       subResponseEntry(/*hasEdgeIds=*/0, /*idCount=*/2, /*neighborCount=*/0));
            RawSection counts = section(SectionKind::Counts, kInt64Element, int64Bytes({-1, 1}));
            RawSection neighbors = section(SectionKind::Neighbors, kInt64Element, {});
            return buildRawFrame(fieldsFor(MessageType::NeighborResponse), {table, counts, neighbors});
        }
        case MalformedFrame::CountsExceedNeighbors: {
            RawSection table = section(SectionKind::SubResponseTable,
                                       kStructElement,
                                       subResponseEntry(/*hasEdgeIds=*/0, /*idCount=*/1, /*neighborCount=*/1));
            RawSection counts = section(SectionKind::Counts, kInt64Element, int64Bytes({3}));
            RawSection neighbors = section(SectionKind::Neighbors, kInt64Element, int64Bytes({5}));
            return buildRawFrame(fieldsFor(MessageType::NeighborResponse), {table, counts, neighbors});
        }
        case MalformedFrame::EdgeIdFlagWithoutSection: {
            RawFrameFields fields = fieldsFor(MessageType::NeighborResponse);
            fields.flags = kFlagWithEdgeIds;
            RawSection table = section(SectionKind::SubResponseTable,
                                       kStructElement,
                                       subResponseEntry(/*hasEdgeIds=*/1, /*idCount=*/1, /*neighborCount=*/1));
            RawSection counts = section(SectionKind::Counts, kInt64Element, int64Bytes({1}));
            RawSection neighbors = section(SectionKind::Neighbors, kInt64Element, int64Bytes({5}));
            return buildRawFrame(fields, {table, counts, neighbors});
        }
        case MalformedFrame::ResponseTableEntryWithoutArrays: {
            RawSection table = section(SectionKind::SubResponseTable,
                                       kStructElement,
                                       subResponseEntry(/*hasEdgeIds=*/0, /*idCount=*/1, /*neighborCount=*/0));
            RawSection counts = section(SectionKind::Counts, kInt64Element, {});
            RawSection neighbors = section(SectionKind::Neighbors, kInt64Element, {});
            return buildRawFrame(fieldsFor(MessageType::NeighborResponse), {table, counts, neighbors});
        }
        case MalformedFrame::GoodbyeWithPayload: {
            RawFrameFields fields = fieldsFor(MessageType::Goodbye);
            fields.overridePayloadBytes = true;
            fields.payloadBytes = 8;
            std::vector<uint8_t> frame = buildRawFrame(fields, {});
            frame.resize(kFrameHeaderBytes + 8, 0);
            return frame;
        }
        case MalformedFrame::FeatureRequestEmptyStoreMask: {
            RawSection table = section(
                SectionKind::FeatureSubRequestTable, kStructElement, featureSubRequestEntry(/*storeMask=*/0, 0));
            return buildRawFrame(fieldsFor(MessageType::FeatureRequest),
                                 {table, section(SectionKind::Ids, kInt64Element, {})});
        }
        case MalformedFrame::FeatureRequestUnknownStoreMaskBit: {
            RawSection table = section(
                SectionKind::FeatureSubRequestTable, kStructElement, featureSubRequestEntry(/*storeMask=*/8, 0));
            return buildRawFrame(fieldsFor(MessageType::FeatureRequest),
                                 {table, section(SectionKind::Ids, kInt64Element, {})});
        }
        case MalformedFrame::FeatureRequestIdCountOverflows: {
            RawSection table = section(SectionKind::FeatureSubRequestTable,
                                       kStructElement,
                                       featureSubRequestEntry(/*storeMask=*/7, /*idCount=*/1ULL << 61));
            return buildRawFrame(fieldsFor(MessageType::FeatureRequest),
                                 {table, section(SectionKind::Ids, kInt64Element, {})});
        }
        case MalformedFrame::FeatureRequestWithEdgeIdFlag: {
            RawFrameFields fields = fieldsFor(MessageType::FeatureRequest);
            fields.flags = kFlagWithEdgeIds;
            RawSection table = section(SectionKind::FeatureSubRequestTable,
                                       kStructElement,
                                       featureSubRequestEntry(/*storeMask=*/7, /*idCount=*/1));
            return buildRawFrame(fields, {table, section(SectionKind::Ids, kInt64Element, int64Bytes({3}))});
        }
        case MalformedFrame::FeatureResponseRowsLengthMismatch: {
            RawSection table = section(SectionKind::FeatureSubResponseTable,
                                       kStructElement,
                                       featureSubResponseEntry(/*status=*/0, /*storeMask=*/7, /*rowCount=*/8, 12));
            RawSection rows = section(SectionKind::FeatureRows, kUint8Element, std::vector<uint8_t>(64, 1));
            return buildRawFrame(fieldsFor(MessageType::FeatureResponse), {table, rows});
        }
        case MalformedFrame::FeatureResponseRowCountTimesRowBytesOverflows: {
            RawSection table =
                section(SectionKind::FeatureSubResponseTable,
                        kStructElement,
                        featureSubResponseEntry(/*status=*/0, /*storeMask=*/7, 1ULL << 40, /*rowBytes=*/1ULL << 40));
            RawSection rows = section(SectionKind::FeatureRows, kUint8Element, {});
            return buildRawFrame(fieldsFor(MessageType::FeatureResponse), {table, rows});
        }
        case MalformedFrame::FeatureResponseStatusWithRows: {
            RawSection table = section(SectionKind::FeatureSubResponseTable,
                                       kStructElement,
                                       featureSubResponseEntry(/*status=*/1, /*storeMask=*/7, /*rowCount=*/1, 8));
            RawSection rows = section(SectionKind::FeatureRows, kUint8Element, std::vector<uint8_t>(8, 1));
            return buildRawFrame(fieldsFor(MessageType::FeatureResponse), {table, rows});
        }
        case MalformedFrame::FeatureResponseNonZeroPadding: {
            RawSection table = section(SectionKind::FeatureSubResponseTable,
                                       kStructElement,
                                       featureSubResponseEntry(/*status=*/0, /*storeMask=*/2, /*rowCount=*/1, 5));
            RawSection rows = section(SectionKind::FeatureRows, kUint8Element, std::vector<uint8_t>(5, 1));
            std::vector<uint8_t> frame = buildRawFrame(fieldsFor(MessageType::FeatureResponse), {table, rows});
            frame.back() = 0xFF; // the last of the 3 padding bytes after the rows
            return frame;
        }
        case MalformedFrame::FeatureResponseThreeSections: {
            RawSection table = section(SectionKind::FeatureSubResponseTable,
                                       kStructElement,
                                       featureSubResponseEntry(/*status=*/0, /*storeMask=*/2, /*rowCount=*/1, 8));
            RawSection rows = section(SectionKind::FeatureRows, kUint8Element, std::vector<uint8_t>(8, 1));
            return buildRawFrame(fieldsFor(MessageType::FeatureResponse), {table, rows, rows});
        }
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
        MalformedFrame::IdSectionPastPayload,
        MalformedFrame::IdCountOverflows,
        MalformedFrame::SectionLengthsOverflow,
        MalformedFrame::NoSubRequestsButIds,
        MalformedFrame::NegativeCount,
        MalformedFrame::CountsExceedNeighbors,
        MalformedFrame::EdgeIdFlagWithoutSection,
        MalformedFrame::ResponseTableEntryWithoutArrays,
        MalformedFrame::GoodbyeWithPayload,
    };
}

// The feature cases only; allMalformedFrames() above stays the neighbor list.
inline std::vector<MalformedFrame> allMalformedFeatureFrames() {
    return {
        MalformedFrame::FeatureRequestEmptyStoreMask,
        MalformedFrame::FeatureRequestUnknownStoreMaskBit,
        MalformedFrame::FeatureRequestIdCountOverflows,
        MalformedFrame::FeatureRequestWithEdgeIdFlag,
        MalformedFrame::FeatureResponseRowsLengthMismatch,
        MalformedFrame::FeatureResponseRowCountTimesRowBytesOverflows,
        MalformedFrame::FeatureResponseStatusWithRows,
        MalformedFrame::FeatureResponseNonZeroPadding,
        MalformedFrame::FeatureResponseThreeSections,
    };
}

// A valid 3-sub-request NeighborRequest frame, the input of the NeighborRequestRoundTrips test.
inline std::vector<uint8_t> makeValidNeighborRequestFrame() {
    const std::vector<NeighborSubRequest> subRequests = {
        NeighborSubRequest{/*subRequestId=*/10, /*edgeTypeId=*/0, /*requestedNeighborsPerId=*/5, {1, 2, 3}},
        NeighborSubRequest{/*subRequestId=*/11, /*edgeTypeId=*/2, /*requestedNeighborsPerId=*/5, {}},
        NeighborSubRequest{/*subRequestId=*/12, /*edgeTypeId=*/1, /*requestedNeighborsPerId=*/100, {9}},
    };
    return encodeNeighborRequest(/*requestId=*/77, /*withEdgeIds=*/false, subRequests);
}

// The 41 row bytes of makeValidFeatureResponseFrame(): 3 rows x 12 bytes, then 1 row x 5 bytes.
inline std::vector<uint8_t> validFeatureResponseRows() {
    std::vector<uint8_t> rows(41);
    for (size_t index = 0; index < rows.size(); ++index) {
        rows[index] = static_cast<uint8_t>(index * 7 + 1);
    }
    return rows;
}

// A valid 2-sub-response FeatureResponse frame with 41 row bytes, so 7 padding bytes follow the rows.
inline std::vector<uint8_t> makeValidFeatureResponseFrame() {
    const std::vector<FeatureSubResponseEntry> entries = {
        FeatureSubResponseEntry{/*subRequestId=*/21, /*status=*/0, /*storeMask=*/7, /*rowCount=*/3, /*rowBytes=*/12},
        FeatureSubResponseEntry{/*subRequestId=*/22, /*status=*/0, /*storeMask=*/2, /*rowCount=*/1, /*rowBytes=*/5},
    };
    const std::vector<uint8_t> rows = validFeatureResponseRows();
    const uint64_t frameBytes = featureResponseFrameBytes(entries.size(), rows.size());
    std::vector<uint8_t> frame(frameBytes, 0xEE); // the head writer must overwrite the padding with zeros
    writeFeatureResponseHead(frame.data(), frameBytes, /*requestId=*/88, entries);
    std::memcpy(frame.data() + featureResponseHeadBytes(entries.size()), rows.data(), rows.size());
    return frame;
}

} // namespace gigl::transport::test
