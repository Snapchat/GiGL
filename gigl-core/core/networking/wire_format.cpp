#include "networking/wire_format.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace gigl::networking {
namespace {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the wire format is little-endian and copies fields as is");

// The payload layouts that only this file reads and writes. Every wire struct is copied as is, so it must have no
// padding of its own: the size in each static_assert is the sum of the fields. Every `reserved` field must be zero.
struct WireHandshake {
    uint64_t schemaFingerprint;    // the server refuses the connection unless it equals its own
    ConnectionKind connectionKind; // which schema fingerprint the client sends
    uint32_t clientPartitionIndex; // identifies the client in the server's error messages
    uint32_t clientProcessId;      // identifies the client in the server's error messages
    uint32_t reserved;             // must be zero; pads the struct to a multiple of 8 bytes
};
static_assert(sizeof(WireHandshake) == 24);

struct WireHandshakeAck {
    uint32_t serverPartitionIndex; // the client checks it against the partition it dialed
    uint32_t reserved;             // must be zero; pads the next field to an 8-byte offset
    uint64_t maxFrameBytes; // the server's frame size limit, in bytes; the client checks that its request frames fit
};
static_assert(sizeof(WireHandshakeAck) == 16);

struct WireError {
    uint64_t requestId; // the request the error answers
    uint32_t errorCode; // an ErrorCode, or any value the peer sent
    uint32_t textBytes; // bytes of the message text that follows
};
static_assert(sizeof(WireError) == 16);

// FNV-1a 64-bit parameters, as published by Fowler, Noll and Vo.
constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;
constexpr uint64_t kInt64Bytes = sizeof(int64_t);

// What a message type may carry in its header. Each field is a property of the payload layout the type fixes.
struct MessageTypeRules {
    bool hasEntries;         // entryCount may be non-zero
    FrameFlags allowedFlags; // flags the type may set
    bool hasPayload;         // payloadBytes may be non-zero
};

// One case per enumerator, so that the compiler reports a missing one; several types have the same rules.
// NOLINTBEGIN(bugprone-branch-clone)
// Empty for a value off the wire that is not a MessageType.
std::optional<MessageTypeRules> rulesOf(MessageType type) {
    switch (type) {
        case MessageType::Handshake:
            return MessageTypeRules{/*hasEntries=*/false, /*allowedFlags=*/FrameFlags::None, /*hasPayload=*/true};
        case MessageType::HandshakeAck:
            return MessageTypeRules{/*hasEntries=*/false, /*allowedFlags=*/FrameFlags::None, /*hasPayload=*/true};
        case MessageType::NeighborRequest:
            return MessageTypeRules{/*hasEntries=*/true, /*allowedFlags=*/FrameFlags::WithEdgeIds, /*hasPayload=*/true};
        case MessageType::NeighborResponse:
            return MessageTypeRules{/*hasEntries=*/true, /*allowedFlags=*/FrameFlags::WithEdgeIds, /*hasPayload=*/true};
        case MessageType::FeatureRequest:
            return MessageTypeRules{/*hasEntries=*/true, /*allowedFlags=*/FrameFlags::None, /*hasPayload=*/true};
        case MessageType::FeatureResponse:
            return MessageTypeRules{/*hasEntries=*/true, /*allowedFlags=*/FrameFlags::None, /*hasPayload=*/true};
        case MessageType::Error:
            return MessageTypeRules{/*hasEntries=*/false, /*allowedFlags=*/FrameFlags::None, /*hasPayload=*/true};
        case MessageType::Goodbye:
            return MessageTypeRules{/*hasEntries=*/false, /*allowedFlags=*/FrameFlags::None, /*hasPayload=*/false};
    }
    return std::nullopt;
}
// NOLINTEND(bugprone-branch-clone)

bool addWithoutOverflow(uint64_t left, uint64_t right, uint64_t& sum) {
    return !__builtin_add_overflow(left, right, &sum);
}

bool multiplyWithoutOverflow(uint64_t left, uint64_t right, uint64_t& product) {
    return !__builtin_mul_overflow(left, right, &product);
}

bool isValidFeatureStoreMask(FeatureStoreMask storeMask) {
    return storeMask != FeatureStoreMask::None && (storeMask & FeatureStoreMask::All) == storeMask;
}

// False for a value off the wire that is not a ConnectionKind.
bool isConnectionKind(ConnectionKind kind) {
    return kind == ConnectionKind::Neighbor || kind == ConnectionKind::Feature;
}

DecodeResult ok() {
    return DecodeResult{DecodeStatus::Ok, {}};
}

DecodeResult protocolError(std::string message) {
    return DecodeResult{DecodeStatus::ProtocolError, std::move(message)};
}

// Builds a frame whose payload size is known up front. The buffer starts zeroed, so padding is zero.
class FrameWriter {
public:
    FrameWriter(MessageType type, FrameFlags flags, size_t entryCount, uint64_t requestId, uint64_t payloadBytes)
        : _bytes(kFrameHeaderBytes + alignEight(payloadBytes)) {
        if (entryCount > UINT32_MAX) {
            throw std::invalid_argument("a frame cannot hold more than 2^32 - 1 entries");
        }
        put(FrameHeader{kFrameMagic,
                        kProtocolVersion,
                        type,
                        flags,
                        static_cast<uint32_t>(entryCount),
                        requestId,
                        alignEight(payloadBytes)});
    }

    template<typename Struct>
    void put(const Struct& value) {
        putBytes(&value, sizeof(value));
    }

    void putInt64s(const std::vector<int64_t>& values) {
        putBytes(values.data(), values.size() * kInt64Bytes);
    }

    void putBytes(const void* source, size_t byteCount) {
        if (byteCount > _bytes.size() - _offset) {
            throw std::logic_error("internal error: a frame is larger than its declared payload");
        }
        if (byteCount != 0) {
            std::memcpy(_bytes.data() + _offset, source, byteCount);
        }
        _offset += byteCount;
    }

    std::vector<uint8_t> release() {
        return std::move(_bytes);
    }

private:
    std::vector<uint8_t> _bytes;
    size_t _offset = 0;
};

// The one place that slices an untrusted payload. Each take checks its length against what is left, with
// overflow-checked arithmetic, before it returns anything. A take that does not fit returns empty and takes nothing.
class PayloadReader {
public:
    PayloadReader(const uint8_t* payload, uint64_t size) : _payload(payload), _size(size) {}

    // The start of the next `count` elements of `elementBytes` bytes, or empty if they do not fit in what is left.
    std::optional<const uint8_t*> take(uint64_t count, uint64_t elementBytes) {
        uint64_t byteCount = 0;
        if (!multiplyWithoutOverflow(count, elementBytes, byteCount) || byteCount > _size - _offset) {
            return std::nullopt;
        }
        const uint8_t* start = _payload + _offset;
        _offset += byteCount;
        return start;
    }

    // The next struct, copied out, or empty if it does not fit.
    template<typename Struct>
    std::optional<Struct> takeStruct() {
        const std::optional<const uint8_t*> source = take(/*count=*/1, sizeof(Struct));
        if (!source) {
            return std::nullopt;
        }
        Struct value{};
        std::memcpy(&value, *source, sizeof(Struct));
        return value;
    }

    // The next `count` structs, copied out, or empty if they do not fit. The count is checked against the payload
    // before anything is allocated.
    template<typename Struct>
    std::optional<std::vector<Struct>> takeStructs(uint64_t count) {
        const std::optional<const uint8_t*> source = take(count, sizeof(Struct));
        if (!source) {
            return std::nullopt;
        }
        std::vector<Struct> values(count);
        if (count != 0) {
            std::memcpy(values.data(), *source, count * sizeof(Struct));
        }
        return values;
    }

    // True if everything was taken except zero padding up to the next multiple of 8.
    [[nodiscard]] bool atEnd() const {
        if (_size != alignEight(_offset)) {
            return false;
        }
        for (uint64_t index = _offset; index < _size; ++index) {
            if (_payload[index] != 0) {
                return false;
            }
        }
        return true;
    }

private:
    const uint8_t* _payload;
    uint64_t _size;
    uint64_t _offset = 0;
};

// Copies the `count` int64s at `cursor` and moves `cursor` past them.
std::vector<int64_t> copyInt64s(uint64_t count, const uint8_t*& cursor) {
    std::vector<int64_t> values(count);
    if (count != 0) {
        std::memcpy(values.data(), cursor, count * kInt64Bytes);
    }
    cursor += count * kInt64Bytes;
    return values;
}

DecodeResult checkPayload(const FrameHeader& header, MessageType expectedType, size_t size) {
    if (header.messageType != expectedType) {
        return protocolError("decoder called for a different message type");
    }
    if (size != header.payloadBytes) {
        return protocolError("payload size does not match payloadBytes");
    }
    return ok();
}

// rowsBytes = sum(rowCount x rowBytes). False on overflow.
bool sumRowBytes(const std::vector<FeatureSubResponse>& entries, uint64_t& rowsBytes) {
    rowsBytes = 0;
    for (const FeatureSubResponse& entry : entries) {
        uint64_t entryRowBytes = 0;
        if (!multiplyWithoutOverflow(entry.rowCount, entry.rowBytes, entryRowBytes) ||
            !addWithoutOverflow(rowsBytes, entryRowBytes, rowsBytes)) {
            return false;
        }
    }
    return true;
}

// FNV-1a, 64-bit (Fowler-Noll-Vo): a fixed, published hash, so a fingerprint is the same on every machine, compiler and
// standard library, and in Python. std::hash is implementation-defined and is not. Used only to build the schema
// fingerprints, once when a server or client is created, over a few hundred bytes; the result is compared once per
// connection, never per request. Not a security check.
class Fnv1a64Hasher {
public:
    void mix(const void* source, size_t byteCount) {
        const auto* bytes = static_cast<const uint8_t*>(source);
        for (size_t index = 0; index < byteCount; ++index) {
            _hash = (_hash ^ bytes[index]) * kFnv1a64Prime;
        }
    }

    template<typename Integer>
    void mixInteger(Integer value) {
        mix(&value, sizeof(value));
    }

    void mixString(std::string_view text) {
        mix(text.data(), text.size());
        mixInteger<uint8_t>(/*value=*/0);
    }

    [[nodiscard]] uint64_t hash() const {
        return _hash;
    }

private:
    uint64_t _hash = kFnv1a64OffsetBasis;
};

} // namespace

uint64_t alignEight(uint64_t value) {
    return (value + 7) & ~uint64_t{7};
}

std::vector<uint8_t> encodeHandshake(uint64_t requestId, const HandshakeMessage& handshake) {
    FrameWriter writer(MessageType::Handshake, FrameFlags::None, /*entryCount=*/0, requestId, sizeof(WireHandshake));
    writer.put(WireHandshake{handshake.schemaFingerprint,
                             handshake.connectionKind,
                             handshake.clientPartitionIndex,
                             handshake.clientProcessId,
                             /*reserved=*/0});
    return writer.release();
}

std::vector<uint8_t> encodeHandshakeAck(uint64_t requestId, const HandshakeAckMessage& ack) {
    FrameWriter writer(
        MessageType::HandshakeAck, FrameFlags::None, /*entryCount=*/0, requestId, sizeof(WireHandshakeAck));
    writer.put(WireHandshakeAck{ack.serverPartitionIndex, /*reserved=*/0, ack.maxFrameBytes});
    return writer.release();
}

std::vector<uint8_t> encodeNeighborRequest(uint64_t requestId,
                                           bool withEdgeIds,
                                           const std::vector<NeighborSubRequest>& subRequests) {
    uint64_t payloadBytes = sizeof(WireNeighborSubRequest) * subRequests.size();
    for (const NeighborSubRequest& subRequest : subRequests) {
        payloadBytes += subRequest.ids.size() * kInt64Bytes;
    }
    const FrameFlags flags = withEdgeIds ? FrameFlags::WithEdgeIds : FrameFlags::None;
    FrameWriter writer(MessageType::NeighborRequest, flags, subRequests.size(), requestId, payloadBytes);
    for (const NeighborSubRequest& subRequest : subRequests) {
        writer.put(WireNeighborSubRequest{subRequest.subRequestId,
                                          subRequest.edgeTypeId,
                                          /*reserved=*/0,
                                          subRequest.ids.size(),
                                          subRequest.requestedNeighborsPerId});
    }
    for (const NeighborSubRequest& subRequest : subRequests) {
        writer.putInt64s(subRequest.ids);
    }
    return writer.release();
}

std::vector<uint8_t> encodeNeighborResponse(uint64_t requestId,
                                            bool withEdgeIds,
                                            const std::vector<NeighborSubResponse>& subResponses) {
    uint64_t payloadBytes = sizeof(WireNeighborSubResponse) * subResponses.size();
    for (const NeighborSubResponse& subResponse : subResponses) {
        if (withEdgeIds && subResponse.edgeIds.size() != subResponse.neighbors.size()) {
            throw std::invalid_argument("a sub-response has a different number of edge ids and neighbors");
        }
        payloadBytes +=
            (subResponse.counts.size() + subResponse.neighbors.size() * (withEdgeIds ? 2 : 1)) * kInt64Bytes;
    }
    const FrameFlags flags = withEdgeIds ? FrameFlags::WithEdgeIds : FrameFlags::None;
    FrameWriter writer(MessageType::NeighborResponse, flags, subResponses.size(), requestId, payloadBytes);
    for (const NeighborSubResponse& subResponse : subResponses) {
        writer.put(WireNeighborSubResponse{subResponse.subRequestId,
                                           subResponse.status,
                                           /*reserved=*/0,
                                           subResponse.counts.size(),
                                           subResponse.neighbors.size()});
    }
    for (const NeighborSubResponse& subResponse : subResponses) {
        writer.putInt64s(subResponse.counts);
    }
    for (const NeighborSubResponse& subResponse : subResponses) {
        writer.putInt64s(subResponse.neighbors);
    }
    if (withEdgeIds) {
        for (const NeighborSubResponse& subResponse : subResponses) {
            writer.putInt64s(subResponse.edgeIds);
        }
    }
    return writer.release();
}

std::vector<uint8_t> encodeFeatureRequest(uint64_t requestId, const std::vector<FeatureSubRequest>& subRequests) {
    uint64_t payloadBytes = sizeof(WireFeatureSubRequest) * subRequests.size();
    for (const FeatureSubRequest& subRequest : subRequests) {
        payloadBytes += subRequest.ids.size() * kInt64Bytes;
    }
    FrameWriter writer(MessageType::FeatureRequest, FrameFlags::None, subRequests.size(), requestId, payloadBytes);
    for (const FeatureSubRequest& subRequest : subRequests) {
        writer.put(WireFeatureSubRequest{
            subRequest.subRequestId, subRequest.featureTypeId, subRequest.storeMask, subRequest.ids.size()});
    }
    for (const FeatureSubRequest& subRequest : subRequests) {
        writer.putInt64s(subRequest.ids);
    }
    return writer.release();
}

size_t featureResponseHeadBytes(size_t subResponseCount) {
    return kFrameHeaderBytes + kFeatureSubResponseEntryBytes * subResponseCount;
}

uint64_t featureResponseFrameBytes(size_t subResponseCount, uint64_t rowsBytes) {
    uint64_t frameBytes = 0;
    if (!multiplyWithoutOverflow(subResponseCount, kFeatureSubResponseEntryBytes, frameBytes) ||
        !addWithoutOverflow(frameBytes, kFrameHeaderBytes, frameBytes) ||
        !addWithoutOverflow(frameBytes, rowsBytes, frameBytes) || !addWithoutOverflow(frameBytes, 7, frameBytes)) {
        throw std::overflow_error("feature response frame size overflows");
    }
    return frameBytes & ~uint64_t{7};
}

void writeFeatureResponseHead(uint64_t requestId,
                              const std::vector<FeatureSubResponse>& entries,
                              uint64_t frameBytes,
                              uint8_t* frame) {
    uint64_t rowsBytes = 0;
    if (!sumRowBytes(entries, rowsBytes)) {
        throw std::overflow_error("feature response row bytes overflow");
    }
    if (frameBytes != featureResponseFrameBytes(entries.size(), rowsBytes)) {
        throw std::invalid_argument("frameBytes does not match the feature response entries");
    }
    const FrameHeader header{kFrameMagic,
                             kProtocolVersion,
                             MessageType::FeatureResponse,
                             FrameFlags::None,
                             static_cast<uint32_t>(entries.size()),
                             requestId,
                             frameBytes - kFrameHeaderBytes};
    std::memcpy(frame, &header, sizeof(header));
    if (!entries.empty()) {
        std::memcpy(frame + kFrameHeaderBytes, entries.data(), entries.size() * kFeatureSubResponseEntryBytes);
    }
    const uint64_t paddingStart = featureResponseHeadBytes(entries.size()) + rowsBytes;
    std::memset(frame + paddingStart, 0, frameBytes - paddingStart);
}

std::vector<uint8_t> encodeError(const ErrorMessage& error) {
    if (error.message.size() > UINT32_MAX) {
        throw std::invalid_argument("an error message cannot be longer than 2^32 - 1 bytes");
    }
    FrameWriter writer(MessageType::Error,
                       FrameFlags::None,
                       /*entryCount=*/0,
                       error.requestId,
                       sizeof(WireError) + error.message.size());
    writer.put(WireError{error.requestId, error.errorCode, static_cast<uint32_t>(error.message.size())});
    writer.putBytes(error.message.data(), error.message.size());
    return writer.release();
}

std::vector<uint8_t> encodeGoodbye(uint64_t requestId) {
    return FrameWriter(MessageType::Goodbye, FrameFlags::None, /*entryCount=*/0, requestId, /*payloadBytes=*/0)
        .release();
}

DecodeResult decodeFrameHeader(const uint8_t* data, size_t size, uint64_t maxFrameBytes, FrameHeader& out) {
    if (size < kFrameHeaderBytes) {
        return DecodeResult{DecodeStatus::NeedMoreBytes, {}};
    }
    FrameHeader header{};
    std::memcpy(&header, data, sizeof(header));
    if (header.magic != kFrameMagic) {
        return protocolError("wrong frame magic");
    }
    if (header.protocolVersion != kProtocolVersion) {
        return protocolError("unsupported protocol version");
    }
    const std::optional<MessageTypeRules> rules = rulesOf(header.messageType);
    if (!rules) {
        return protocolError("unknown message type");
    }
    if ((header.flags & rules->allowedFlags) != header.flags) {
        return protocolError("flags are not allowed for the message type");
    }
    if (header.payloadBytes > maxFrameBytes) {
        return protocolError("payloadBytes exceeds maxFrameBytes");
    }
    if (!rules->hasEntries && header.entryCount != 0) {
        return protocolError("entry count is not allowed for the message type");
    }
    if (!rules->hasPayload && header.payloadBytes != 0) {
        return protocolError("payload is not allowed for the message type");
    }
    out = header;
    return ok();
}

DecodeResult decodeHandshake(const FrameHeader& header, const uint8_t* payload, size_t size, HandshakeMessage& out) {
    DecodeResult result = checkPayload(header, MessageType::Handshake, size);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    PayloadReader reader(payload, size);
    const std::optional<WireHandshake> wire = reader.takeStruct<WireHandshake>();
    if (!wire || !reader.atEnd()) {
        return protocolError("Handshake struct has the wrong length");
    }
    if (wire->reserved != 0) {
        return protocolError("Handshake reserved field is not zero");
    }
    if (!isConnectionKind(wire->connectionKind)) {
        return protocolError("Handshake connectionKind is unknown");
    }
    out = HandshakeMessage{
        wire->schemaFingerprint, wire->connectionKind, wire->clientPartitionIndex, wire->clientProcessId};
    return ok();
}

DecodeResult decodeHandshakeAck(const FrameHeader& header,
                                const uint8_t* payload,
                                size_t size,
                                HandshakeAckMessage& out) {
    DecodeResult result = checkPayload(header, MessageType::HandshakeAck, size);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    PayloadReader reader(payload, size);
    const std::optional<WireHandshakeAck> wire = reader.takeStruct<WireHandshakeAck>();
    if (!wire || !reader.atEnd()) {
        return protocolError("HandshakeAck struct has the wrong length");
    }
    if (wire->reserved != 0) {
        return protocolError("HandshakeAck reserved field is not zero");
    }
    out = HandshakeAckMessage{wire->serverPartitionIndex, wire->maxFrameBytes};
    return ok();
}

DecodeResult decodeNeighborRequest(const FrameHeader& header,
                                   const uint8_t* payload,
                                   size_t size,
                                   std::vector<NeighborSubRequest>& out) {
    DecodeResult result = checkPayload(header, MessageType::NeighborRequest, size);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    PayloadReader reader(payload, size);
    const std::optional<std::vector<WireNeighborSubRequest>> entries =
        reader.takeStructs<WireNeighborSubRequest>(header.entryCount);
    if (!entries) {
        return protocolError("the sub-request entries run past the payload");
    }
    uint64_t totalIdCount = 0;
    for (const WireNeighborSubRequest& entry : *entries) {
        if (entry.reserved != 0) {
            return protocolError("request reserved field is not zero");
        }
        if (!addWithoutOverflow(totalIdCount, entry.idCount, totalIdCount)) {
            return protocolError("idCount overflows");
        }
    }
    const std::optional<const uint8_t*> ids = reader.take(totalIdCount, kInt64Bytes);
    if (!ids || !reader.atEnd()) {
        return protocolError("idCount does not match the payload length");
    }
    const uint8_t* idCursor = *ids;
    out.clear();
    for (const WireNeighborSubRequest& entry : *entries) {
        out.push_back(NeighborSubRequest{
            entry.subRequestId, entry.edgeTypeId, entry.requestedNeighborsPerId, copyInt64s(entry.idCount, idCursor)});
    }
    return ok();
}

DecodeResult decodeNeighborResponse(const FrameHeader& header,
                                    const uint8_t* payload,
                                    size_t size,
                                    std::vector<NeighborSubResponse>& out) {
    DecodeResult result = checkPayload(header, MessageType::NeighborResponse, size);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    const bool withEdgeIds = hasFlag(header.flags, FrameFlags::WithEdgeIds);
    PayloadReader reader(payload, size);
    const std::optional<std::vector<WireNeighborSubResponse>> entries =
        reader.takeStructs<WireNeighborSubResponse>(header.entryCount);
    if (!entries) {
        return protocolError("the sub-response entries run past the payload");
    }
    uint64_t totalIdCount = 0;
    uint64_t totalNeighborCount = 0;
    for (const WireNeighborSubResponse& entry : *entries) {
        if (entry.reserved != 0) {
            return protocolError("response reserved field is not zero");
        }
        if (entry.status != 0 && (entry.idCount != 0 || entry.neighborCount != 0)) {
            return protocolError("a failed sub-response carries data");
        }
        if (!addWithoutOverflow(totalIdCount, entry.idCount, totalIdCount) ||
            !addWithoutOverflow(totalNeighborCount, entry.neighborCount, totalNeighborCount)) {
            return protocolError("response counts overflow");
        }
    }
    const std::optional<const uint8_t*> counts = reader.take(totalIdCount, kInt64Bytes);
    const std::optional<const uint8_t*> neighbors = reader.take(totalNeighborCount, kInt64Bytes);
    std::optional<const uint8_t*> edgeIds;
    if (withEdgeIds) {
        edgeIds = reader.take(totalNeighborCount, kInt64Bytes);
    }
    if (!counts || !neighbors || (withEdgeIds && !edgeIds) || !reader.atEnd()) {
        return protocolError("the entries' counts do not match the payload length");
    }
    const uint8_t* countCursor = *counts;
    const uint8_t* neighborCursor = *neighbors;
    const uint8_t* edgeIdCursor = edgeIds.value_or(nullptr);
    out.clear();
    for (const WireNeighborSubResponse& entry : *entries) {
        NeighborSubResponse subResponse{entry.subRequestId,
                                        entry.status,
                                        copyInt64s(entry.idCount, countCursor),
                                        copyInt64s(entry.neighborCount, neighborCursor),
                                        {}};
        uint64_t countSum = 0;
        for (const int64_t count : subResponse.counts) {
            if (count < 0 || !addWithoutOverflow(countSum, static_cast<uint64_t>(count), countSum)) {
                return protocolError("a count is negative or the counts overflow");
            }
        }
        if (countSum != entry.neighborCount) {
            return protocolError("counts do not sum to neighborCount");
        }
        if (withEdgeIds) {
            subResponse.edgeIds = copyInt64s(entry.neighborCount, edgeIdCursor);
        }
        out.push_back(std::move(subResponse));
    }
    return ok();
}

DecodeResult decodeError(const FrameHeader& header, const uint8_t* payload, size_t size, ErrorMessage& out) {
    DecodeResult result = checkPayload(header, MessageType::Error, size);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    PayloadReader reader(payload, size);
    const std::optional<WireError> wire = reader.takeStruct<WireError>();
    if (!wire) {
        return protocolError("the error text length does not match the payload length");
    }
    const std::optional<const uint8_t*> text = reader.take(wire->textBytes, /*elementBytes=*/1);
    if (!text || !reader.atEnd()) {
        return protocolError("the error text length does not match the payload length");
    }
    out = ErrorMessage{
        wire->requestId, wire->errorCode, std::string(reinterpret_cast<const char*>(*text), wire->textBytes)};
    return ok();
}

DecodeResult decodeFeatureRequest(const FrameHeader& header,
                                  const uint8_t* payload,
                                  size_t size,
                                  std::vector<FeatureSubRequest>& out) {
    DecodeResult result = checkPayload(header, MessageType::FeatureRequest, size);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    if (header.entryCount > kMaxFeatureSubRequestsPerFrame) {
        return protocolError("a feature request has too many sub-requests");
    }
    PayloadReader reader(payload, size);
    const std::optional<std::vector<WireFeatureSubRequest>> entries =
        reader.takeStructs<WireFeatureSubRequest>(header.entryCount);
    if (!entries) {
        return protocolError("the sub-request entries run past the payload");
    }
    uint64_t totalIdCount = 0;
    for (const WireFeatureSubRequest& entry : *entries) {
        if (!isValidFeatureStoreMask(entry.storeMask)) {
            return protocolError("feature request storeMask is not valid");
        }
        if (!addWithoutOverflow(totalIdCount, entry.idCount, totalIdCount)) {
            return protocolError("idCount overflows");
        }
    }
    const std::optional<const uint8_t*> ids = reader.take(totalIdCount, kInt64Bytes);
    if (!ids || !reader.atEnd()) {
        return protocolError("idCount does not match the payload length");
    }
    const uint8_t* idCursor = *ids;
    out.clear();
    for (const WireFeatureSubRequest& entry : *entries) {
        out.push_back(FeatureSubRequest{
            entry.subRequestId, entry.featureTypeId, entry.storeMask, copyInt64s(entry.idCount, idCursor)});
    }
    return ok();
}

DecodeResult decodeFeatureSubResponseTable(const FrameHeader& header,
                                           const uint8_t* table,
                                           size_t size,
                                           std::vector<FeatureSubResponse>& out,
                                           uint64_t& rowsBytes) {
    if (header.messageType != MessageType::FeatureResponse) {
        return protocolError("decoder called for a different message type");
    }
    PayloadReader reader(table, size);
    std::optional<std::vector<FeatureSubResponse>> entries = reader.takeStructs<FeatureSubResponse>(header.entryCount);
    if (!entries || !reader.atEnd()) {
        return protocolError("sub-response table size does not match the entry count");
    }
    for (const FeatureSubResponse& entry : *entries) {
        if (!isValidFeatureStoreMask(entry.storeMask)) {
            return protocolError("feature response storeMask is not valid");
        }
        if (entry.status != 0 && (entry.rowCount != 0 || entry.rowBytes != 0)) {
            return protocolError("a failed sub-response carries rows");
        }
    }
    uint64_t totalRowBytes = 0;
    uint64_t paddedPayloadBytes = 0;
    if (!sumRowBytes(*entries, totalRowBytes) || !addWithoutOverflow(size, totalRowBytes, paddedPayloadBytes) ||
        !addWithoutOverflow(paddedPayloadBytes, 7, paddedPayloadBytes) ||
        (paddedPayloadBytes & ~uint64_t{7}) != header.payloadBytes) {
        return protocolError("the entries' row bytes do not match payloadBytes");
    }
    out = std::move(*entries);
    rowsBytes = totalRowBytes;
    return ok();
}

uint64_t schemaFingerprint(const std::vector<std::string>& edgeTypeKeys,
                           std::string_view edgeDirection,
                           int32_t numPartitions) {
    Fnv1a64Hasher hash;
    for (const std::string& key : edgeTypeKeys) {
        hash.mixString(key);
    }
    hash.mixString(edgeDirection);
    hash.mixInteger(numPartitions);
    return hash.hash();
}

uint64_t featureSchemaFingerprint(const std::vector<FeatureTypeSchema>& types, int32_t numPartitions) {
    for (size_t index = 1; index < types.size(); ++index) {
        if (!(types[index - 1].key < types[index].key)) {
            throw std::invalid_argument("feature types must be strictly sorted by key");
        }
    }
    Fnv1a64Hasher hash;
    for (const FeatureTypeSchema& type : types) {
        hash.mixString(type.key);
        for (const FeatureStoreSchema* store : {&type.nodeLabels, &type.raw, &type.packed}) {
            hash.mixInteger<uint8_t>(store->present ? 1 : 0);
            hash.mixInteger(store->scalarType);
            hash.mixInteger(store->columns);
            hash.mixInteger(store->rowBytes);
        }
    }
    hash.mixInteger(numPartitions);
    return hash.hash();
}

} // namespace gigl::networking
