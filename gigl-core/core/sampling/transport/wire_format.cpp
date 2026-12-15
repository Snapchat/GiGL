#include "sampling/transport/wire_format.h"

#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gigl::transport {
namespace {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the wire format is little-endian and copies fields as is");

constexpr uint32_t kElementInt64 = 1;
constexpr uint32_t kElementUint8 = 2;
constexpr uint32_t kElementStruct = 4;

constexpr uint32_t kReservedZero = 0;
constexpr uint64_t kRandomStreamKeyUnused = 0;

constexpr size_t kHelloStructBytes = 16;
constexpr size_t kHelloAckStructBytes = 16;
constexpr size_t kSubRequestEntryBytes = 40;
constexpr size_t kSubResponseEntryBytes = 32;
constexpr size_t kErrorStructBytes = 16;
constexpr size_t kFeatureSubRequestEntryBytes = 24;
constexpr size_t kFeatureSubResponseEntryBytes = 32;

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

uint64_t alignEight(uint64_t value) {
    return (value + 7) & ~uint64_t{7};
}

template<typename Integer>
Integer readInteger(const uint8_t* source) {
    Integer value;
    std::memcpy(&value, source, sizeof(value));
    return value;
}

// Appends to a frame under construction.
class FrameWriter {
public:
    template<typename Integer>
    void write(Integer value) {
        const size_t offset = _bytes.size();
        _bytes.resize(offset + sizeof(value));
        std::memcpy(_bytes.data() + offset, &value, sizeof(value));
    }

    void writeBytes(const void* source, size_t byteCount) {
        if (byteCount == 0) {
            return;
        }
        const size_t offset = _bytes.size();
        _bytes.resize(offset + byteCount);
        std::memcpy(_bytes.data() + offset, source, byteCount);
    }

    void padToEight() {
        _bytes.resize(alignEight(_bytes.size()), 0);
    }

    std::vector<uint8_t> release() {
        return std::move(_bytes);
    }

private:
    std::vector<uint8_t> _bytes;
};

struct SectionData {
    SectionKind kind;
    uint32_t elementType;
    std::vector<uint8_t> bytes;
};

template<typename Integer>
std::vector<uint8_t> toBytes(const std::vector<Integer>& values) {
    std::vector<uint8_t> bytes(values.size() * sizeof(Integer));
    if (!values.empty()) {
        std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    return bytes;
}

std::vector<uint8_t> buildFrame(MessageType type,
                                uint32_t flags,
                                uint64_t requestId,
                                const std::vector<SectionData>& sections) {
    uint64_t payloadBytes = kSectionEntryBytes * sections.size();
    for (const SectionData& section : sections) {
        payloadBytes += alignEight(section.bytes.size());
    }
    FrameWriter writer;
    writer.write<uint32_t>(kFrameMagic);
    writer.write<uint16_t>(kProtocolVersion);
    writer.write<uint16_t>(static_cast<uint16_t>(type));
    writer.write<uint32_t>(flags);
    writer.write<uint32_t>(static_cast<uint32_t>(sections.size()));
    writer.write<uint64_t>(requestId);
    writer.write<uint64_t>(payloadBytes);
    for (const SectionData& section : sections) {
        writer.write<uint32_t>(static_cast<uint32_t>(section.kind));
        writer.write<uint32_t>(section.elementType);
        writer.write<uint64_t>(section.bytes.size());
    }
    for (const SectionData& section : sections) {
        writer.writeBytes(section.bytes.data(), section.bytes.size());
        writer.padToEight();
    }
    return writer.release();
}

DecodeResult ok() {
    return DecodeResult{DecodeStatus::Ok, {}};
}

DecodeResult protocolError(std::string message) {
    return DecodeResult{DecodeStatus::ProtocolError, std::move(message)};
}

// What a message type must carry in one section slot.
struct ExpectedSection {
    SectionKind kind;
    uint32_t elementType;
};

// A validated section: where it is in the payload, and its byte length.
struct SectionView {
    const uint8_t* data;
    uint64_t byteLength;
};

bool addWithoutOverflow(uint64_t left, uint64_t right, uint64_t& sum) {
    if (left > std::numeric_limits<uint64_t>::max() - right) {
        return false;
    }
    sum = left + right;
    return true;
}

bool multiplyWithoutOverflow(uint64_t left, uint64_t right, uint64_t& product) {
    if (right != 0 && left > std::numeric_limits<uint64_t>::max() / right) {
        return false;
    }
    product = left * right;
    return true;
}

// alignEight for a length that came off the wire and was not yet checked against a buffer.
bool alignEightWithoutOverflow(uint64_t value, uint64_t& aligned) {
    if (value > std::numeric_limits<uint64_t>::max() - 7) {
        return false;
    }
    aligned = alignEight(value);
    return true;
}

bool isValidFeatureStoreMask(uint32_t storeMask) {
    return storeMask != 0 && (storeMask & ~kFeatureStoreMaskAll) == 0;
}

// Checks the section table of a payload against the expected sections and returns a view of each section.
// Nothing is read from a section until the table, every length, every padding byte and the total are valid.
DecodeResult parseSections(const FrameHeader& header,
                           const uint8_t* payload,
                           size_t size,
                           MessageType expectedType,
                           const std::vector<ExpectedSection>& expectedSections,
                           std::vector<SectionView>& views) {
    if (header.messageType != expectedType) {
        return protocolError("decoder called for a different message type");
    }
    if (header.sectionCount != expectedSections.size()) {
        return protocolError("unexpected section count");
    }
    if (size != header.payloadBytes) {
        return protocolError("payload size does not match payloadBytes");
    }
    const uint64_t tableBytes = kSectionEntryBytes * expectedSections.size();
    if (size < tableBytes) {
        return protocolError("payload is smaller than the section table");
    }
    std::vector<uint64_t> byteLengths;
    uint64_t offset = tableBytes;
    std::vector<uint64_t> offsets;
    for (size_t index = 0; index < expectedSections.size(); ++index) {
        const uint8_t* entry = payload + index * kSectionEntryBytes;
        const auto kind = readInteger<uint32_t>(entry);
        const auto elementType = readInteger<uint32_t>(entry + 4);
        const auto byteLength = readInteger<uint64_t>(entry + 8);
        if (kind != static_cast<uint32_t>(expectedSections[index].kind) ||
            elementType != expectedSections[index].elementType) {
            return protocolError("section kind or element type does not match the message type");
        }
        if (byteLength > size) {
            return protocolError("section is longer than the payload");
        }
        const uint64_t paddedLength = alignEight(byteLength);
        uint64_t end = 0;
        if (!addWithoutOverflow(offset, paddedLength, end) || end > size) {
            return protocolError("sections run past the payload");
        }
        offsets.push_back(offset);
        byteLengths.push_back(byteLength);
        offset = end;
    }
    if (offset != size) {
        return protocolError("section lengths do not add up to payloadBytes");
    }
    for (size_t index = 0; index < expectedSections.size(); ++index) {
        for (uint64_t padding = offsets[index] + byteLengths[index];
             padding < alignEight(offsets[index] + byteLengths[index]);
             ++padding) {
            if (payload[padding] != 0) {
                return protocolError("alignment padding is not zero");
            }
        }
        views.push_back(SectionView{payload + offsets[index], byteLengths[index]});
    }
    return ok();
}

std::vector<int64_t> readInt64Array(const SectionView& view, uint64_t firstElement, uint64_t elementCount) {
    std::vector<int64_t> values(elementCount);
    if (elementCount != 0) {
        std::memcpy(values.data(), view.data + firstElement * sizeof(int64_t), elementCount * sizeof(int64_t));
    }
    return values;
}

} // namespace

std::vector<uint8_t> encodeHello(uint64_t requestId, const HelloMessage& hello) {
    FrameWriter body;
    body.write<uint64_t>(hello.schemaFingerprint);
    body.write<uint32_t>(hello.clientPartitionIndex);
    body.write<uint32_t>(hello.clientProcessId);
    return buildFrame(MessageType::Hello,
                      /*flags=*/0,
                      requestId,
                      {SectionData{SectionKind::HelloStruct, kElementStruct, body.release()}});
}

std::vector<uint8_t> encodeFeatureHello(uint64_t requestId, const HelloMessage& hello) {
    FrameWriter body;
    body.write<uint64_t>(hello.schemaFingerprint);
    body.write<uint32_t>(hello.clientPartitionIndex);
    body.write<uint32_t>(hello.clientProcessId);
    return buildFrame(MessageType::FeatureHello,
                      /*flags=*/0,
                      requestId,
                      {SectionData{SectionKind::HelloStruct, kElementStruct, body.release()}});
}

std::vector<uint8_t> encodeHelloAck(uint64_t requestId, const HelloAckMessage& ack) {
    FrameWriter body;
    body.write<uint32_t>(ack.serverPartitionIndex);
    body.write<uint32_t>(kReservedZero);
    body.write<uint64_t>(ack.maxFrameBytes);
    return buildFrame(MessageType::HelloAck,
                      /*flags=*/0,
                      requestId,
                      {SectionData{SectionKind::HelloAckStruct, kElementStruct, body.release()}});
}

std::vector<uint8_t> encodeNeighborRequest(uint64_t requestId,
                                           bool withEdgeIds,
                                           const std::vector<NeighborSubRequest>& subRequests) {
    FrameWriter table;
    std::vector<int64_t> allIds;
    for (const NeighborSubRequest& subRequest : subRequests) {
        table.write<uint64_t>(subRequest.subRequestId);
        table.write<uint32_t>(subRequest.edgeTypeId);
        table.write<uint32_t>(kReservedZero);
        table.write<uint64_t>(subRequest.ids.size());
        table.write<int64_t>(subRequest.requestedNeighborsPerId);
        table.write<uint64_t>(kRandomStreamKeyUnused);
        allIds.insert(allIds.end(), subRequest.ids.begin(), subRequest.ids.end());
    }
    return buildFrame(MessageType::NeighborRequest,
                      withEdgeIds ? kFlagWithEdgeIds : 0,
                      requestId,
                      {SectionData{SectionKind::SubRequestTable, kElementStruct, table.release()},
                       SectionData{SectionKind::Ids, kElementInt64, toBytes(allIds)}});
}

std::vector<uint8_t> encodeNeighborResponse(uint64_t requestId,
                                            bool withEdgeIds,
                                            const std::vector<NeighborSubResponse>& subResponses) {
    FrameWriter table;
    std::vector<int64_t> allCounts;
    std::vector<int64_t> allNeighbors;
    std::vector<int64_t> allEdgeIds;
    for (const NeighborSubResponse& subResponse : subResponses) {
        table.write<uint64_t>(subResponse.subRequestId);
        table.write<uint32_t>(subResponse.status);
        table.write<uint32_t>(withEdgeIds ? 1U : 0U);
        table.write<uint64_t>(subResponse.counts.size());
        table.write<uint64_t>(subResponse.neighbors.size());
        allCounts.insert(allCounts.end(), subResponse.counts.begin(), subResponse.counts.end());
        allNeighbors.insert(allNeighbors.end(), subResponse.neighbors.begin(), subResponse.neighbors.end());
        allEdgeIds.insert(allEdgeIds.end(), subResponse.edgeIds.begin(), subResponse.edgeIds.end());
    }
    std::vector<SectionData> sections = {
        SectionData{SectionKind::SubResponseTable, kElementStruct, table.release()},
        SectionData{SectionKind::Counts, kElementInt64, toBytes(allCounts)},
        SectionData{SectionKind::Neighbors, kElementInt64, toBytes(allNeighbors)},
    };
    if (withEdgeIds) {
        sections.push_back(SectionData{SectionKind::EdgeIds, kElementInt64, toBytes(allEdgeIds)});
    }
    return buildFrame(MessageType::NeighborResponse, withEdgeIds ? kFlagWithEdgeIds : 0, requestId, sections);
}

std::vector<uint8_t> encodeFeatureRequest(uint64_t requestId, const std::vector<FeatureSubRequest>& subRequests) {
    FrameWriter table;
    std::vector<int64_t> allIds;
    for (const FeatureSubRequest& subRequest : subRequests) {
        table.write<uint64_t>(subRequest.subRequestId);
        table.write<uint32_t>(subRequest.featureTypeId);
        table.write<uint32_t>(subRequest.storeMask);
        table.write<uint64_t>(subRequest.ids.size());
        allIds.insert(allIds.end(), subRequest.ids.begin(), subRequest.ids.end());
    }
    return buildFrame(MessageType::FeatureRequest,
                      /*flags=*/0,
                      requestId,
                      {SectionData{SectionKind::FeatureSubRequestTable, kElementStruct, table.release()},
                       SectionData{SectionKind::Ids, kElementInt64, toBytes(allIds)}});
}

size_t featureResponseHeadBytes(size_t subResponseCount) {
    return kFrameHeaderBytes + kFeatureResponseSectionTableBytes + kFeatureSubResponseEntryBytes * subResponseCount;
}

uint64_t featureResponseFrameBytes(size_t subResponseCount, uint64_t rowsBytes) {
    uint64_t tableBytes = 0;
    uint64_t frameBytes = kFrameHeaderBytes + kFeatureResponseSectionTableBytes;
    if (!multiplyWithoutOverflow(subResponseCount, kFeatureSubResponseEntryBytes, tableBytes) ||
        !addWithoutOverflow(frameBytes, tableBytes, frameBytes) ||
        !addWithoutOverflow(frameBytes, rowsBytes, frameBytes) || !alignEightWithoutOverflow(frameBytes, frameBytes)) {
        throw std::overflow_error("feature response frame size overflows");
    }
    return frameBytes;
}

void writeFeatureResponseHead(uint8_t* frame,
                              uint64_t frameBytes,
                              uint64_t requestId,
                              const std::vector<FeatureSubResponseEntry>& entries) {
    uint64_t rowsBytes = 0;
    for (const FeatureSubResponseEntry& entry : entries) {
        uint64_t entryRowBytes = 0;
        if (!multiplyWithoutOverflow(entry.rowCount, entry.rowBytes, entryRowBytes) ||
            !addWithoutOverflow(rowsBytes, entryRowBytes, rowsBytes)) {
            throw std::overflow_error("feature response row bytes overflow");
        }
    }
    if (frameBytes != featureResponseFrameBytes(entries.size(), rowsBytes)) {
        throw std::invalid_argument("frameBytes does not match the feature response entries");
    }
    // Header and section table, then the sub-response table; the rows start at featureResponseHeadBytes.
    FrameWriter head;
    head.write<uint32_t>(kFrameMagic);
    head.write<uint16_t>(kProtocolVersion);
    head.write<uint16_t>(static_cast<uint16_t>(MessageType::FeatureResponse));
    const uint32_t flags = 0;
    const uint32_t sectionCount = 2;
    head.write<uint32_t>(flags);
    head.write<uint32_t>(sectionCount);
    head.write<uint64_t>(requestId);
    head.write<uint64_t>(frameBytes - kFrameHeaderBytes);
    head.write<uint32_t>(static_cast<uint32_t>(SectionKind::FeatureSubResponseTable));
    head.write<uint32_t>(kElementStruct);
    head.write<uint64_t>(kFeatureSubResponseEntryBytes * entries.size());
    head.write<uint32_t>(static_cast<uint32_t>(SectionKind::FeatureRows));
    head.write<uint32_t>(kElementUint8);
    head.write<uint64_t>(rowsBytes);
    for (const FeatureSubResponseEntry& entry : entries) {
        head.write<uint64_t>(entry.subRequestId);
        head.write<uint32_t>(entry.status);
        head.write<uint32_t>(entry.storeMask);
        head.write<uint64_t>(entry.rowCount);
        head.write<uint64_t>(entry.rowBytes);
    }
    const std::vector<uint8_t> headBytes = head.release();
    std::memcpy(frame, headBytes.data(), headBytes.size());
    const uint64_t paddingStart = headBytes.size() + rowsBytes;
    if (frameBytes > paddingStart) {
        std::memset(frame + paddingStart, 0, frameBytes - paddingStart);
    }
}

std::vector<uint8_t> encodeError(const ErrorMessage& error) {
    FrameWriter body;
    body.write<uint64_t>(error.requestId);
    body.write<uint32_t>(error.errorCode);
    body.write<uint32_t>(static_cast<uint32_t>(error.message.size()));
    std::vector<uint8_t> text(error.message.begin(), error.message.end());
    return buildFrame(MessageType::Error,
                      /*flags=*/0,
                      error.requestId,
                      {SectionData{SectionKind::ErrorStruct, kElementStruct, body.release()},
                       SectionData{SectionKind::ErrorText, kElementUint8, std::move(text)}});
}

std::vector<uint8_t> encodeGoodbye(uint64_t requestId) {
    return buildFrame(MessageType::Goodbye, /*flags=*/0, requestId, {});
}

DecodeResult decodeFrameHeader(const uint8_t* data, size_t size, uint64_t maxFrameBytes, FrameHeader& out) {
    if (size < kFrameHeaderBytes) {
        return DecodeResult{DecodeStatus::NeedMoreBytes, {}};
    }
    FrameHeader header{};
    header.magic = readInteger<uint32_t>(data);
    header.protocolVersion = readInteger<uint16_t>(data + 4);
    header.messageType = static_cast<MessageType>(readInteger<uint16_t>(data + 6));
    header.flags = readInteger<uint32_t>(data + 8);
    header.sectionCount = readInteger<uint32_t>(data + 12);
    header.requestId = readInteger<uint64_t>(data + 16);
    header.payloadBytes = readInteger<uint64_t>(data + 24);
    if (header.magic != kFrameMagic) {
        return protocolError("wrong frame magic");
    }
    if (header.protocolVersion != kProtocolVersion) {
        return protocolError("unsupported protocol version");
    }
    if ((header.flags & ~kFlagWithEdgeIds) != 0) {
        return protocolError("unknown flag bits");
    }
    if (header.payloadBytes > maxFrameBytes) {
        return protocolError("payloadBytes exceeds maxFrameBytes");
    }
    const bool withEdgeIds = (header.flags & kFlagWithEdgeIds) != 0;
    uint32_t allowedSectionCount = 0;
    switch (header.messageType) {
        case MessageType::Hello:
        case MessageType::HelloAck:
            allowedSectionCount = 1;
            break;
        case MessageType::FeatureHello:
            allowedSectionCount = 1;
            if (header.flags != 0) {
                return protocolError("a feature message carries flags");
            }
            break;
        case MessageType::NeighborRequest:
        case MessageType::Error:
            allowedSectionCount = 2;
            break;
        case MessageType::FeatureRequest:
        case MessageType::FeatureResponse:
            allowedSectionCount = 2;
            if (header.flags != 0) {
                return protocolError("a feature message carries flags");
            }
            break;
        case MessageType::NeighborResponse:
            allowedSectionCount = withEdgeIds ? 4 : 3;
            break;
        case MessageType::Goodbye:
            allowedSectionCount = 0;
            if (header.payloadBytes != 0) {
                return protocolError("Goodbye carries a payload");
            }
            break;
        default:
            return protocolError("unknown message type");
    }
    if (header.sectionCount != allowedSectionCount) {
        return protocolError("section count is not allowed for the message type");
    }
    out = header;
    return ok();
}

DecodeResult decodeHello(const FrameHeader& header, const uint8_t* payload, size_t size, HelloMessage& out) {
    std::vector<SectionView> views;
    const MessageType expectedType =
        header.messageType == MessageType::FeatureHello ? MessageType::FeatureHello : MessageType::Hello;
    DecodeResult result =
        parseSections(header, payload, size, expectedType, {{SectionKind::HelloStruct, kElementStruct}}, views);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    if (views[0].byteLength != kHelloStructBytes) {
        return protocolError("Hello struct has the wrong length");
    }
    out.schemaFingerprint = readInteger<uint64_t>(views[0].data);
    out.clientPartitionIndex = readInteger<uint32_t>(views[0].data + 8);
    out.clientProcessId = readInteger<uint32_t>(views[0].data + 12);
    return ok();
}

DecodeResult decodeHelloAck(const FrameHeader& header, const uint8_t* payload, size_t size, HelloAckMessage& out) {
    std::vector<SectionView> views;
    DecodeResult result = parseSections(
        header, payload, size, MessageType::HelloAck, {{SectionKind::HelloAckStruct, kElementStruct}}, views);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    if (views[0].byteLength != kHelloAckStructBytes) {
        return protocolError("HelloAck struct has the wrong length");
    }
    if (readInteger<uint32_t>(views[0].data + 4) != 0) {
        return protocolError("HelloAck reserved field is not zero");
    }
    out.serverPartitionIndex = readInteger<uint32_t>(views[0].data);
    out.maxFrameBytes = readInteger<uint64_t>(views[0].data + 8);
    return ok();
}

DecodeResult decodeNeighborRequest(const FrameHeader& header,
                                   const uint8_t* payload,
                                   size_t size,
                                   std::vector<NeighborSubRequest>& out) {
    std::vector<SectionView> views;
    DecodeResult result =
        parseSections(header,
                      payload,
                      size,
                      MessageType::NeighborRequest,
                      {{SectionKind::SubRequestTable, kElementStruct}, {SectionKind::Ids, kElementInt64}},
                      views);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    const SectionView& table = views[0];
    const SectionView& ids = views[1];
    if (table.byteLength % kSubRequestEntryBytes != 0 || ids.byteLength % sizeof(int64_t) != 0) {
        return protocolError("request section length is not a whole number of entries");
    }
    const uint64_t entryCount = table.byteLength / kSubRequestEntryBytes;
    uint64_t totalIdCount = 0;
    for (uint64_t entry = 0; entry < entryCount; ++entry) {
        const uint8_t* fields = table.data + entry * kSubRequestEntryBytes;
        if (readInteger<uint32_t>(fields + 12) != 0 || readInteger<uint64_t>(fields + 32) != 0) {
            return protocolError("request reserved field is not zero");
        }
        if (!addWithoutOverflow(totalIdCount, readInteger<uint64_t>(fields + 16), totalIdCount)) {
            return protocolError("idCount overflows");
        }
    }
    uint64_t totalIdBytes = 0;
    if (!multiplyWithoutOverflow(totalIdCount, sizeof(int64_t), totalIdBytes) || totalIdBytes != ids.byteLength) {
        return protocolError("idCount does not match the id section length");
    }
    out.clear();
    uint64_t firstId = 0;
    for (uint64_t entry = 0; entry < entryCount; ++entry) {
        const uint8_t* fields = table.data + entry * kSubRequestEntryBytes;
        const auto idCount = readInteger<uint64_t>(fields + 16);
        out.push_back(NeighborSubRequest{readInteger<uint64_t>(fields),
                                         readInteger<uint32_t>(fields + 8),
                                         readInteger<int64_t>(fields + 24),
                                         readInt64Array(ids, firstId, idCount)});
        firstId += idCount;
    }
    return ok();
}

DecodeResult decodeNeighborResponse(const FrameHeader& header,
                                    const uint8_t* payload,
                                    size_t size,
                                    std::vector<NeighborSubResponse>& out) {
    const bool withEdgeIds = (header.flags & kFlagWithEdgeIds) != 0;
    std::vector<ExpectedSection> expected = {{SectionKind::SubResponseTable, kElementStruct},
                                             {SectionKind::Counts, kElementInt64},
                                             {SectionKind::Neighbors, kElementInt64}};
    if (withEdgeIds) {
        expected.push_back({SectionKind::EdgeIds, kElementInt64});
    }
    std::vector<SectionView> views;
    DecodeResult result = parseSections(header, payload, size, MessageType::NeighborResponse, expected, views);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    const SectionView& table = views[0];
    const SectionView& counts = views[1];
    const SectionView& neighbors = views[2];
    if (table.byteLength % kSubResponseEntryBytes != 0 || counts.byteLength % sizeof(int64_t) != 0 ||
        neighbors.byteLength % sizeof(int64_t) != 0) {
        return protocolError("response section length is not a whole number of entries");
    }
    if (withEdgeIds && views[3].byteLength != neighbors.byteLength) {
        return protocolError("edge id section length differs from the neighbor section length");
    }
    const uint64_t entryCount = table.byteLength / kSubResponseEntryBytes;
    uint64_t totalIdCount = 0;
    uint64_t totalNeighborCount = 0;
    for (uint64_t entry = 0; entry < entryCount; ++entry) {
        const uint8_t* fields = table.data + entry * kSubResponseEntryBytes;
        const auto status = readInteger<uint32_t>(fields + 8);
        const auto hasEdgeIds = readInteger<uint32_t>(fields + 12);
        const auto idCount = readInteger<uint64_t>(fields + 16);
        const auto neighborCount = readInteger<uint64_t>(fields + 24);
        if (hasEdgeIds != (withEdgeIds ? 1U : 0U)) {
            return protocolError("hasEdgeIds does not match the flag");
        }
        if (status != 0 && (idCount != 0 || neighborCount != 0)) {
            return protocolError("a failed sub-response carries data");
        }
        if (!addWithoutOverflow(totalIdCount, idCount, totalIdCount) ||
            !addWithoutOverflow(totalNeighborCount, neighborCount, totalNeighborCount)) {
            return protocolError("response counts overflow");
        }
    }
    uint64_t totalCountBytes = 0;
    uint64_t totalNeighborBytes = 0;
    if (!multiplyWithoutOverflow(totalIdCount, sizeof(int64_t), totalCountBytes) ||
        !multiplyWithoutOverflow(totalNeighborCount, sizeof(int64_t), totalNeighborBytes) ||
        totalCountBytes != counts.byteLength || totalNeighborBytes != neighbors.byteLength) {
        return protocolError("table counts do not match the array section lengths");
    }
    out.clear();
    uint64_t firstCount = 0;
    uint64_t firstNeighbor = 0;
    for (uint64_t entry = 0; entry < entryCount; ++entry) {
        const uint8_t* fields = table.data + entry * kSubResponseEntryBytes;
        const auto idCount = readInteger<uint64_t>(fields + 16);
        const auto neighborCount = readInteger<uint64_t>(fields + 24);
        NeighborSubResponse subResponse{readInteger<uint64_t>(fields),
                                        readInteger<uint32_t>(fields + 8),
                                        readInt64Array(counts, firstCount, idCount),
                                        readInt64Array(neighbors, firstNeighbor, neighborCount),
                                        {}};
        uint64_t countSum = 0;
        for (const int64_t count : subResponse.counts) {
            if (count < 0) {
                return protocolError("negative count");
            }
            if (!addWithoutOverflow(countSum, static_cast<uint64_t>(count), countSum)) {
                return protocolError("counts overflow");
            }
        }
        if (countSum != neighborCount) {
            return protocolError("counts do not sum to neighborCount");
        }
        if (withEdgeIds) {
            subResponse.edgeIds = readInt64Array(views[3], firstNeighbor, neighborCount);
        }
        out.push_back(std::move(subResponse));
        firstCount += idCount;
        firstNeighbor += neighborCount;
    }
    return ok();
}

DecodeResult decodeError(const FrameHeader& header, const uint8_t* payload, size_t size, ErrorMessage& out) {
    std::vector<SectionView> views;
    DecodeResult result =
        parseSections(header,
                      payload,
                      size,
                      MessageType::Error,
                      {{SectionKind::ErrorStruct, kElementStruct}, {SectionKind::ErrorText, kElementUint8}},
                      views);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    if (views[0].byteLength != kErrorStructBytes) {
        return protocolError("Error struct has the wrong length");
    }
    const auto messageBytes = readInteger<uint32_t>(views[0].data + 12);
    if (messageBytes != views[1].byteLength) {
        return protocolError("messageBytes does not match the error text length");
    }
    out.requestId = readInteger<uint64_t>(views[0].data);
    out.errorCode = readInteger<uint32_t>(views[0].data + 8);
    out.message.assign(reinterpret_cast<const char*>(views[1].data), messageBytes);
    return ok();
}

DecodeResult decodeFeatureRequest(const FrameHeader& header,
                                  const uint8_t* payload,
                                  size_t size,
                                  std::vector<FeatureSubRequest>& out) {
    if (header.flags != 0) {
        return protocolError("a feature message carries flags");
    }
    std::vector<SectionView> views;
    DecodeResult result =
        parseSections(header,
                      payload,
                      size,
                      MessageType::FeatureRequest,
                      {{SectionKind::FeatureSubRequestTable, kElementStruct}, {SectionKind::Ids, kElementInt64}},
                      views);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    const SectionView& table = views[0];
    const SectionView& ids = views[1];
    if (table.byteLength % kFeatureSubRequestEntryBytes != 0 || ids.byteLength % sizeof(int64_t) != 0) {
        return protocolError("feature request section length is not a whole number of entries");
    }
    const uint64_t entryCount = table.byteLength / kFeatureSubRequestEntryBytes;
    uint64_t totalIdCount = 0;
    for (uint64_t entry = 0; entry < entryCount; ++entry) {
        const uint8_t* fields = table.data + entry * kFeatureSubRequestEntryBytes;
        if (!isValidFeatureStoreMask(readInteger<uint32_t>(fields + 12))) {
            return protocolError("feature request storeMask is not valid");
        }
        if (!addWithoutOverflow(totalIdCount, readInteger<uint64_t>(fields + 16), totalIdCount)) {
            return protocolError("idCount overflows");
        }
    }
    uint64_t totalIdBytes = 0;
    if (!multiplyWithoutOverflow(totalIdCount, sizeof(int64_t), totalIdBytes) || totalIdBytes != ids.byteLength) {
        return protocolError("idCount does not match the id section length");
    }
    out.clear();
    uint64_t firstId = 0;
    for (uint64_t entry = 0; entry < entryCount; ++entry) {
        const uint8_t* fields = table.data + entry * kFeatureSubRequestEntryBytes;
        const auto idCount = readInteger<uint64_t>(fields + 16);
        out.push_back(FeatureSubRequest{readInteger<uint64_t>(fields),
                                        readInteger<uint32_t>(fields + 8),
                                        readInteger<uint32_t>(fields + 12),
                                        readInt64Array(ids, firstId, idCount)});
        firstId += idCount;
    }
    return ok();
}

DecodeResult decodeFeatureResponseSectionTable(const FrameHeader& header,
                                               const uint8_t* table,
                                               size_t size,
                                               FeatureResponseLayout& out) {
    if (header.messageType != MessageType::FeatureResponse) {
        return protocolError("decoder called for a different message type");
    }
    if (header.flags != 0) {
        return protocolError("a feature message carries flags");
    }
    if (header.sectionCount != 2) {
        return protocolError("unexpected section count");
    }
    if (size < kFeatureResponseSectionTableBytes) {
        return protocolError("feature response section table is truncated");
    }
    const uint8_t* subResponseEntry = table;
    const uint8_t* rowsEntry = table + kSectionEntryBytes;
    if (readInteger<uint32_t>(subResponseEntry) != static_cast<uint32_t>(SectionKind::FeatureSubResponseTable) ||
        readInteger<uint32_t>(subResponseEntry + 4) != kElementStruct ||
        readInteger<uint32_t>(rowsEntry) != static_cast<uint32_t>(SectionKind::FeatureRows) ||
        readInteger<uint32_t>(rowsEntry + 4) != kElementUint8) {
        return protocolError("section kind or element type does not match the message type");
    }
    const auto subResponseTableBytes = readInteger<uint64_t>(subResponseEntry + 8);
    const auto rowsBytes = readInteger<uint64_t>(rowsEntry + 8);
    if (subResponseTableBytes % kFeatureSubResponseEntryBytes != 0) {
        return protocolError("sub-response table length is not a whole number of entries");
    }
    uint64_t paddedTableBytes = 0;
    uint64_t paddedRowsBytes = 0;
    uint64_t payloadBytes = kFeatureResponseSectionTableBytes;
    if (!alignEightWithoutOverflow(subResponseTableBytes, paddedTableBytes) ||
        !alignEightWithoutOverflow(rowsBytes, paddedRowsBytes) ||
        !addWithoutOverflow(payloadBytes, paddedTableBytes, payloadBytes) ||
        !addWithoutOverflow(payloadBytes, paddedRowsBytes, payloadBytes)) {
        return protocolError("sections run past the payload");
    }
    if (payloadBytes != header.payloadBytes) {
        return protocolError("section lengths do not add up to payloadBytes");
    }
    out = FeatureResponseLayout{subResponseTableBytes, rowsBytes, paddedRowsBytes - rowsBytes};
    return ok();
}

DecodeResult decodeFeatureSubResponseTable(const FeatureResponseLayout& layout,
                                           const uint8_t* table,
                                           size_t size,
                                           std::vector<FeatureSubResponseEntry>& out) {
    if (size != layout.subResponseTableBytes || size % kFeatureSubResponseEntryBytes != 0) {
        return protocolError("sub-response table size does not match the section table");
    }
    const uint64_t entryCount = size / kFeatureSubResponseEntryBytes;
    std::vector<FeatureSubResponseEntry> entries;
    entries.reserve(entryCount);
    uint64_t totalRowBytes = 0;
    for (uint64_t entry = 0; entry < entryCount; ++entry) {
        const uint8_t* fields = table + entry * kFeatureSubResponseEntryBytes;
        const FeatureSubResponseEntry parsed{readInteger<uint64_t>(fields),
                                             readInteger<uint32_t>(fields + 8),
                                             readInteger<uint32_t>(fields + 12),
                                             readInteger<uint64_t>(fields + 16),
                                             readInteger<uint64_t>(fields + 24)};
        if (!isValidFeatureStoreMask(parsed.storeMask)) {
            return protocolError("feature response storeMask is not valid");
        }
        if (parsed.status != 0 && (parsed.rowCount != 0 || parsed.rowBytes != 0)) {
            return protocolError("a failed sub-response carries rows");
        }
        uint64_t entryRowBytes = 0;
        if (!multiplyWithoutOverflow(parsed.rowCount, parsed.rowBytes, entryRowBytes) ||
            !addWithoutOverflow(totalRowBytes, entryRowBytes, totalRowBytes)) {
            return protocolError("row bytes overflow");
        }
        entries.push_back(parsed);
    }
    if (totalRowBytes != layout.rowsBytes) {
        return protocolError("table row bytes do not match the rows section length");
    }
    out = std::move(entries);
    return ok();
}

DecodeResult decodeFeatureResponse(const FrameHeader& header,
                                   const uint8_t* payload,
                                   size_t size,
                                   std::vector<FeatureSubResponseEntry>& entries,
                                   const uint8_t*& rows) {
    if (size != header.payloadBytes) {
        return protocolError("payload size does not match payloadBytes");
    }
    FeatureResponseLayout layout{};
    DecodeResult result = decodeFeatureResponseSectionTable(header, payload, size, layout);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    // The section table check made 32 + align8(table) + align8(rows) == size, so everything below is inside payload.
    const uint8_t* subResponseTable = payload + kFeatureResponseSectionTableBytes;
    result = decodeFeatureSubResponseTable(layout, subResponseTable, layout.subResponseTableBytes, entries);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    const uint8_t* rowsStart = subResponseTable + layout.subResponseTableBytes;
    for (uint64_t padding = 0; padding < layout.rowsPaddingBytes; ++padding) {
        if (rowsStart[layout.rowsBytes + padding] != 0) {
            return protocolError("alignment padding is not zero");
        }
    }
    rows = rowsStart;
    return ok();
}

uint64_t schemaFingerprint(const std::vector<std::string>& edgeTypeKeys,
                           const std::string& edgeDirection,
                           int32_t numPartitions) {
    uint64_t hash = kFnvOffsetBasis;
    const auto mixByte = [&hash](uint8_t byte) {
        hash ^= byte;
        hash *= kFnvPrime;
    };
    const auto mixString = [&mixByte](const std::string& text) {
        for (const char character : text) {
            mixByte(static_cast<uint8_t>(character));
        }
        mixByte(/*byte=*/0);
    };
    for (const std::string& key : edgeTypeKeys) {
        mixString(key);
    }
    mixString(edgeDirection);
    std::array<uint8_t, sizeof(numPartitions)> partitionBytes{};
    std::memcpy(partitionBytes.data(), &numPartitions, sizeof(numPartitions));
    for (const uint8_t byte : partitionBytes) {
        mixByte(byte);
    }
    return hash;
}

uint64_t featureSchemaFingerprint(const std::vector<FeatureTypeSchema>& types, int32_t numPartitions) {
    for (size_t index = 1; index < types.size(); ++index) {
        if (!(types[index - 1].key < types[index].key)) {
            throw std::invalid_argument("feature types must be strictly sorted by key");
        }
    }
    uint64_t hash = kFnvOffsetBasis;
    const auto mixByte = [&hash](uint8_t byte) {
        hash ^= byte;
        hash *= kFnvPrime;
    };
    const auto mixBytes = [&mixByte](const void* source, size_t byteCount) {
        const auto* bytes = static_cast<const uint8_t*>(source);
        for (size_t index = 0; index < byteCount; ++index) {
            mixByte(bytes[index]);
        }
    };
    const auto mixStore = [&mixByte, &mixBytes](const FeatureStoreSchema& store) {
        mixByte(store.present ? 1 : 0);
        mixBytes(&store.scalarType, sizeof(store.scalarType));
        mixBytes(&store.columns, sizeof(store.columns));
        mixBytes(&store.rowBytes, sizeof(store.rowBytes));
    };
    for (const FeatureTypeSchema& type : types) {
        mixBytes(type.key.data(), type.key.size());
        mixByte(/*byte=*/0);
        mixStore(type.nodeLabels);
        mixStore(type.raw);
        mixStore(type.packed);
    }
    mixBytes(&numPartitions, sizeof(numPartitions));
    return hash;
}

} // namespace gigl::transport
