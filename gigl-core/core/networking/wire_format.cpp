#include "networking/wire_format.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace gigl::networking {
namespace {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the wire format is little-endian and copies fields as is");

// What is on the wire. Every struct is copied as is, so it must have no padding of its own: each static_assert below
// checks that the size is the sum of the fields. Every `reserved` field must be zero; it exists so that the next field
// sits at an 8-byte offset with no implicit padding.
struct WireHeader {
    uint32_t magic; // kFrameMagic: rejects a peer that does not speak this protocol or a stream that lost sync
    uint16_t protocolVersion; // kProtocolVersion: rejects a peer built with another wire format
    uint16_t messageType;     // a MessageType: fixes the payload layout
    uint32_t flags;           // kFlagWithEdgeIds on neighbor messages, else 0
    uint32_t entryCount;      // the number of sub-request or sub-response entries; 0 for other message types
    uint64_t requestId;       // pairs a response or Error with its request
    uint64_t payloadBytes;    // bytes after the header, a multiple of 8
};
// The payload of a Hello or FeatureHello is a HelloMessage, which is its own wire form.
struct WireHelloAck {
    uint32_t serverPartitionIndex; // the client checks it against the partition it dialed
    uint32_t reserved;             // must be zero; pads the next field to an 8-byte offset
    uint64_t maxFrameBytes; // the server's frame size limit, in bytes; the client checks that its request frames fit
};
struct WireNeighborSubRequest {
    uint64_t subRequestId;           // the client's id for this sub-request; the sub-response echoes it
    uint32_t edgeTypeId;             // index into the sorted edge type keys of the schema fingerprint
    uint32_t reserved;               // must be zero; pads the next field to an 8-byte offset
    uint64_t idCount;                // number of ids of this sub-request in the id array
    int64_t requestedNeighborsPerId; // the most neighbors to return per id (lookupNeighbors' reqNum)
};
struct WireNeighborSubResponse {
    uint64_t subRequestId;  // the subRequestId of the sub-request it answers
    uint32_t status;        // 0 = ok, else the sub-request failed and carries no data
    uint32_t reserved;      // must be zero; pads the next field to an 8-byte offset
    uint64_t idCount;       // number of counts of this sub-response (one per requested id)
    uint64_t neighborCount; // number of neighbors of this sub-response; the counts sum to it
};
struct WireFeatureSubRequest {
    uint64_t subRequestId;  // the client's id for this sub-request; the sub-response echoes it
    uint32_t featureTypeId; // index into the sorted feature type keys of the feature schema fingerprint
    uint32_t storeMask;     // which stores (node labels, raw, packed bits) to return
    uint64_t idCount;       // number of ids of this sub-request in the id array
};
struct WireError {
    uint64_t requestId; // the request the error answers
    uint32_t errorCode; // an ErrorCode, or any value the peer sent
    uint32_t textBytes; // bytes of the message text that follows
};
static_assert(sizeof(WireHeader) == kFrameHeaderBytes);
static_assert(sizeof(WireHelloAck) == 16 && sizeof(WireError) == 16);
static_assert(sizeof(WireNeighborSubRequest) == kNeighborSubRequestEntryBytes);
static_assert(sizeof(WireNeighborSubResponse) == 32);
static_assert(sizeof(WireFeatureSubRequest) == kFeatureSubRequestEntryBytes);
// HelloMessage and FeatureSubResponse are their own wire forms.
static_assert(sizeof(HelloMessage) == 16);
static_assert(std::is_trivially_copyable<HelloMessage>::value);
static_assert(sizeof(FeatureSubResponse) == kFeatureSubResponseEntryBytes);
static_assert(std::is_trivially_copyable<FeatureSubResponse>::value);

// FNV-1a 64-bit parameters, as published by Fowler, Noll and Vo.
constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;
constexpr uint64_t kInt64Bytes = sizeof(int64_t);

// What a message type may carry in its header.
struct MessageTypeRules {
    MessageType type;
    bool hasEntries;       // entryCount may be non-zero
    uint32_t allowedFlags; // flag bits the type may set
    bool hasPayload;       // payloadBytes may be non-zero
};

constexpr std::array<MessageTypeRules, 9> kMessageTypeRules{{
    {MessageType::Hello, /*hasEntries=*/false, /*allowedFlags=*/0, /*hasPayload=*/true},
    {MessageType::HelloAck, /*hasEntries=*/false, /*allowedFlags=*/0, /*hasPayload=*/true},
    {MessageType::FeatureHello, /*hasEntries=*/false, /*allowedFlags=*/0, /*hasPayload=*/true},
    {MessageType::NeighborRequest, /*hasEntries=*/true, /*allowedFlags=*/kFlagWithEdgeIds, /*hasPayload=*/true},
    {MessageType::NeighborResponse, /*hasEntries=*/true, /*allowedFlags=*/kFlagWithEdgeIds, /*hasPayload=*/true},
    {MessageType::FeatureRequest, /*hasEntries=*/true, /*allowedFlags=*/0, /*hasPayload=*/true},
    {MessageType::FeatureResponse, /*hasEntries=*/true, /*allowedFlags=*/0, /*hasPayload=*/true},
    {MessageType::Error, /*hasEntries=*/false, /*allowedFlags=*/0, /*hasPayload=*/true},
    {MessageType::Goodbye, /*hasEntries=*/false, /*allowedFlags=*/0, /*hasPayload=*/false},
}};

// Null for a value that is not a MessageType.
const MessageTypeRules* rulesOf(MessageType type) {
    for (const MessageTypeRules& rules : kMessageTypeRules) {
        if (rules.type == type) {
            return &rules;
        }
    }
    return nullptr;
}

bool addWithoutOverflow(uint64_t left, uint64_t right, uint64_t& sum) {
    return !__builtin_add_overflow(left, right, &sum);
}

bool multiplyWithoutOverflow(uint64_t left, uint64_t right, uint64_t& product) {
    return !__builtin_mul_overflow(left, right, &product);
}

bool isValidFeatureStoreMask(uint32_t storeMask) {
    return storeMask != 0 && (storeMask & ~kFeatureStoreMaskAll) == 0;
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
    FrameWriter(MessageType type, uint32_t flags, size_t entryCount, uint64_t requestId, uint64_t payloadBytes)
        : _bytes(kFrameHeaderBytes + alignEight(payloadBytes)) {
        if (entryCount > UINT32_MAX) {
            throw std::invalid_argument("a frame cannot hold more than 2^32 - 1 entries");
        }
        put(WireHeader{kFrameMagic,
                       kProtocolVersion,
                       static_cast<uint16_t>(type),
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

// The one place that slices an untrusted payload. Each take() checks its length against what is left, with
// overflow-checked arithmetic, before it returns a pointer.
class PayloadReader {
public:
    PayloadReader(const uint8_t* payload, uint64_t size) : _payload(payload), _size(size) {}

    // The next `count` elements of `elementBytes` bytes. False if they do not fit in what is left.
    bool take(uint64_t count, uint64_t elementBytes, const uint8_t*& out) {
        uint64_t byteCount = 0;
        if (!multiplyWithoutOverflow(count, elementBytes, byteCount) || byteCount > _size - _offset) {
            return false;
        }
        out = _payload + _offset;
        _offset += byteCount;
        return true;
    }

    template<typename Struct>
    bool takeStruct(Struct& out) {
        const uint8_t* source = nullptr;
        if (!take(/*count=*/1, sizeof(Struct), source)) {
            return false;
        }
        std::memcpy(&out, source, sizeof(Struct));
        return true;
    }

    // The next `count` structs, copied out. The count is checked against the payload before anything is allocated.
    template<typename Struct>
    bool takeStructs(uint64_t count, std::vector<Struct>& out) {
        const uint8_t* source = nullptr;
        if (!take(count, sizeof(Struct), source)) {
            return false;
        }
        out.resize(count);
        if (count != 0) {
            std::memcpy(out.data(), source, count * sizeof(Struct));
        }
        return true;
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

std::vector<int64_t> copyInt64s(const uint8_t*& source, uint64_t count) {
    std::vector<int64_t> values(count);
    if (count != 0) {
        std::memcpy(values.data(), source, count * kInt64Bytes);
    }
    source += count * kInt64Bytes;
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

    void mixString(const std::string& text) {
        mix(text.data(), text.size());
        mixInteger<uint8_t>(0);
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

std::vector<uint8_t> encodeHello(uint64_t requestId, const HelloMessage& hello, MessageType type) {
    if (type != MessageType::Hello && type != MessageType::FeatureHello) {
        throw std::invalid_argument("a hello must be of type Hello or FeatureHello");
    }
    FrameWriter writer(type, /*flags=*/0, /*entryCount=*/0, requestId, sizeof(HelloMessage));
    writer.put(hello);
    return writer.release();
}

std::vector<uint8_t> encodeHelloAck(uint64_t requestId, const HelloAckMessage& ack) {
    FrameWriter writer(MessageType::HelloAck, /*flags=*/0, /*entryCount=*/0, requestId, sizeof(WireHelloAck));
    writer.put(WireHelloAck{ack.serverPartitionIndex, /*reserved=*/0, ack.maxFrameBytes});
    return writer.release();
}

std::vector<uint8_t> encodeNeighborRequest(uint64_t requestId,
                                           bool withEdgeIds,
                                           const std::vector<NeighborSubRequest>& subRequests) {
    uint64_t payloadBytes = sizeof(WireNeighborSubRequest) * subRequests.size();
    for (const NeighborSubRequest& subRequest : subRequests) {
        payloadBytes += subRequest.ids.size() * kInt64Bytes;
    }
    FrameWriter writer(
        MessageType::NeighborRequest, withEdgeIds ? kFlagWithEdgeIds : 0, subRequests.size(), requestId, payloadBytes);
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
    FrameWriter writer(MessageType::NeighborResponse,
                       withEdgeIds ? kFlagWithEdgeIds : 0,
                       subResponses.size(),
                       requestId,
                       payloadBytes);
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
    FrameWriter writer(MessageType::FeatureRequest, /*flags=*/0, subRequests.size(), requestId, payloadBytes);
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

void writeFeatureResponseHead(uint8_t* frame,
                              uint64_t frameBytes,
                              uint64_t requestId,
                              const std::vector<FeatureSubResponse>& entries) {
    uint64_t rowsBytes = 0;
    if (!sumRowBytes(entries, rowsBytes)) {
        throw std::overflow_error("feature response row bytes overflow");
    }
    if (frameBytes != featureResponseFrameBytes(entries.size(), rowsBytes)) {
        throw std::invalid_argument("frameBytes does not match the feature response entries");
    }
    const WireHeader header{kFrameMagic,
                            kProtocolVersion,
                            static_cast<uint16_t>(MessageType::FeatureResponse),
                            /*flags=*/0,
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
                       /*flags=*/0,
                       /*entryCount=*/0,
                       error.requestId,
                       sizeof(WireError) + error.message.size());
    writer.put(WireError{error.requestId, error.errorCode, static_cast<uint32_t>(error.message.size())});
    writer.putBytes(error.message.data(), error.message.size());
    return writer.release();
}

std::vector<uint8_t> encodeGoodbye(uint64_t requestId) {
    return FrameWriter(MessageType::Goodbye, /*flags=*/0, /*entryCount=*/0, requestId, /*payloadBytes=*/0).release();
}

DecodeResult decodeFrameHeader(const uint8_t* data, size_t size, uint64_t maxFrameBytes, FrameHeader& out) {
    if (size < kFrameHeaderBytes) {
        return DecodeResult{DecodeStatus::NeedMoreBytes, {}};
    }
    WireHeader wire{};
    std::memcpy(&wire, data, sizeof(wire));
    const FrameHeader header{wire.magic,
                             wire.protocolVersion,
                             static_cast<MessageType>(wire.messageType),
                             wire.flags,
                             wire.entryCount,
                             wire.requestId,
                             wire.payloadBytes};
    if (header.magic != kFrameMagic) {
        return protocolError("wrong frame magic");
    }
    if (header.protocolVersion != kProtocolVersion) {
        return protocolError("unsupported protocol version");
    }
    const MessageTypeRules* rules = rulesOf(header.messageType);
    if (rules == nullptr) {
        return protocolError("unknown message type");
    }
    if ((header.flags & ~rules->allowedFlags) != 0) {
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

DecodeResult decodeHello(const FrameHeader& header, const uint8_t* payload, size_t size, HelloMessage& out) {
    const MessageType expectedType =
        header.messageType == MessageType::FeatureHello ? MessageType::FeatureHello : MessageType::Hello;
    DecodeResult result = checkPayload(header, expectedType, size);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    PayloadReader reader(payload, size);
    HelloMessage wire{};
    if (!reader.takeStruct(wire) || !reader.atEnd()) {
        return protocolError("Hello struct has the wrong length");
    }
    out = wire;
    return ok();
}

DecodeResult decodeHelloAck(const FrameHeader& header, const uint8_t* payload, size_t size, HelloAckMessage& out) {
    DecodeResult result = checkPayload(header, MessageType::HelloAck, size);
    if (result.status != DecodeStatus::Ok) {
        return result;
    }
    PayloadReader reader(payload, size);
    WireHelloAck wire{};
    if (!reader.takeStruct(wire) || !reader.atEnd()) {
        return protocolError("HelloAck struct has the wrong length");
    }
    if (wire.reserved != 0) {
        return protocolError("HelloAck reserved field is not zero");
    }
    out = HelloAckMessage{wire.serverPartitionIndex, wire.maxFrameBytes};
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
    std::vector<WireNeighborSubRequest> entries;
    if (!reader.takeStructs(header.entryCount, entries)) {
        return protocolError("the sub-request entries run past the payload");
    }
    uint64_t totalIdCount = 0;
    for (const WireNeighborSubRequest& entry : entries) {
        if (entry.reserved != 0) {
            return protocolError("request reserved field is not zero");
        }
        if (!addWithoutOverflow(totalIdCount, entry.idCount, totalIdCount)) {
            return protocolError("idCount overflows");
        }
    }
    const uint8_t* ids = nullptr;
    if (!reader.take(totalIdCount, kInt64Bytes, ids) || !reader.atEnd()) {
        return protocolError("idCount does not match the payload length");
    }
    out.clear();
    for (const WireNeighborSubRequest& entry : entries) {
        out.push_back(NeighborSubRequest{
            entry.subRequestId, entry.edgeTypeId, entry.requestedNeighborsPerId, copyInt64s(ids, entry.idCount)});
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
    const bool withEdgeIds = (header.flags & kFlagWithEdgeIds) != 0;
    PayloadReader reader(payload, size);
    std::vector<WireNeighborSubResponse> entries;
    if (!reader.takeStructs(header.entryCount, entries)) {
        return protocolError("the sub-response entries run past the payload");
    }
    uint64_t totalIdCount = 0;
    uint64_t totalNeighborCount = 0;
    for (const WireNeighborSubResponse& entry : entries) {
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
    const uint8_t* counts = nullptr;
    const uint8_t* neighbors = nullptr;
    const uint8_t* edgeIds = nullptr;
    if (!reader.take(totalIdCount, kInt64Bytes, counts) || !reader.take(totalNeighborCount, kInt64Bytes, neighbors) ||
        (withEdgeIds && !reader.take(totalNeighborCount, kInt64Bytes, edgeIds)) || !reader.atEnd()) {
        return protocolError("the entries' counts do not match the payload length");
    }
    out.clear();
    for (const WireNeighborSubResponse& entry : entries) {
        NeighborSubResponse subResponse{entry.subRequestId,
                                        entry.status,
                                        copyInt64s(counts, entry.idCount),
                                        copyInt64s(neighbors, entry.neighborCount),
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
            subResponse.edgeIds = copyInt64s(edgeIds, entry.neighborCount);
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
    WireError wire{};
    const uint8_t* text = nullptr;
    if (!reader.takeStruct(wire) || !reader.take(wire.textBytes, /*elementBytes=*/1, text) || !reader.atEnd()) {
        return protocolError("the error text length does not match the payload length");
    }
    out =
        ErrorMessage{wire.requestId, wire.errorCode, std::string(reinterpret_cast<const char*>(text), wire.textBytes)};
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
    std::vector<WireFeatureSubRequest> entries;
    if (!reader.takeStructs(header.entryCount, entries)) {
        return protocolError("the sub-request entries run past the payload");
    }
    uint64_t totalIdCount = 0;
    for (const WireFeatureSubRequest& entry : entries) {
        if (!isValidFeatureStoreMask(entry.storeMask)) {
            return protocolError("feature request storeMask is not valid");
        }
        if (!addWithoutOverflow(totalIdCount, entry.idCount, totalIdCount)) {
            return protocolError("idCount overflows");
        }
    }
    const uint8_t* ids = nullptr;
    if (!reader.take(totalIdCount, kInt64Bytes, ids) || !reader.atEnd()) {
        return protocolError("idCount does not match the payload length");
    }
    out.clear();
    for (const WireFeatureSubRequest& entry : entries) {
        out.push_back(FeatureSubRequest{
            entry.subRequestId, entry.featureTypeId, entry.storeMask, copyInt64s(ids, entry.idCount)});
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
    std::vector<FeatureSubResponse> entries;
    if (!reader.takeStructs(header.entryCount, entries) || !reader.atEnd()) {
        return protocolError("sub-response table size does not match the entry count");
    }
    for (const FeatureSubResponse& entry : entries) {
        if (!isValidFeatureStoreMask(entry.storeMask)) {
            return protocolError("feature response storeMask is not valid");
        }
        if (entry.status != 0 && (entry.rowCount != 0 || entry.rowBytes != 0)) {
            return protocolError("a failed sub-response carries rows");
        }
    }
    uint64_t totalRowBytes = 0;
    uint64_t paddedPayloadBytes = 0;
    if (!sumRowBytes(entries, totalRowBytes) || !addWithoutOverflow(size, totalRowBytes, paddedPayloadBytes) ||
        !addWithoutOverflow(paddedPayloadBytes, 7, paddedPayloadBytes) ||
        (paddedPayloadBytes & ~uint64_t{7}) != header.payloadBytes) {
        return protocolError("the entries' row bytes do not match payloadBytes");
    }
    out = std::move(entries);
    rowsBytes = totalRowBytes;
    return ok();
}

uint64_t schemaFingerprint(const std::vector<std::string>& edgeTypeKeys,
                           const std::string& edgeDirection,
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
