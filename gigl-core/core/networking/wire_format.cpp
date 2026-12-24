#include "networking/wire_format.h"

#include <cstring>
#include <stdexcept>

#include "networking/payload_codec.h"

namespace gigl::networking {
namespace {

// The payload layouts of the control messages. Each is copied as is, so it has no padding of its own: the size in each
// static_assert is the sum of the fields. Every `reserved` field must be zero.
struct WireHandshake {
    uint64_t schemaFingerprint;    // the server refuses the connection unless it equals its own
    MessageType requestType;       // the type of the requests that the connection will carry
    uint16_t reservedType;         // must be zero; pads the next field to a 4-byte offset
    uint32_t clientPartitionIndex; // identifies the client in the server's error messages
    uint32_t clientProcessId;      // identifies the client in the server's error messages
    uint32_t reserved;             // must be zero; pads the struct to a multiple of 8 bytes
};
static_assert(sizeof(WireHandshake) == 24);

struct WireHandshakeAck {
    uint32_t serverPartitionIndex; // the client checks it against the partition it dialed
    uint32_t reserved;             // must be zero; pads the next field to an 8-byte offset
    uint64_t maxFrameBytes;        // the server's payload size limit, in bytes
};
static_assert(sizeof(WireHandshakeAck) == 16);

// Followed by textBytes bytes of message text.
struct WireError {
    uint32_t errorCode; // an ErrorCode, or any value the peer sent
    uint32_t textBytes; // bytes of the message text that follows
};
static_assert(sizeof(WireError) == 8);

// The writer of a control message: no flags and no entries.
FrameWriter controlWriter(MessageType type, uint64_t requestId, uint64_t payloadBytes) {
    return {type, /*flags=*/0, /*entryCount=*/0, requestId, payloadBytes};
}

// The reader of a control message, once its header has passed.
PayloadReader controlReader(const FrameHeader& header, MessageType type, PayloadView payload) {
    requireHeader(header, type, /*allowedFlags=*/0, /*hasEntries=*/false, payload.size());
    return PayloadReader(payload);
}

} // namespace

FrameHeader decodeFrameHeader(std::span<const uint8_t, kFrameHeaderBytes> bytes, uint64_t maxFrameBytes) {
    FrameHeader header{};
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (header.magic != kFrameMagic) {
        throw ProtocolError("wrong frame magic");
    }
    if (header.protocolVersion != kProtocolVersion) {
        throw ProtocolError("unsupported protocol version");
    }
    if (header.payloadBytes > maxFrameBytes) {
        throw ProtocolError("a frame of " + std::to_string(header.payloadBytes) +
                            " payload bytes exceeds the limit of " + std::to_string(maxFrameBytes) +
                            " (GIGL_NATIVE_FETCH_MAX_FRAME_BYTES, the same on every node)");
    }
    if (header.payloadBytes % 8 != 0) {
        throw ProtocolError("payloadBytes is not a multiple of 8");
    }
    return header;
}

void requireHeader(
    const FrameHeader& header, MessageType type, uint32_t allowedFlags, bool hasEntries, size_t payloadSize) {
    if (header.messageType != type) {
        throw ProtocolError("expected message type " + std::to_string(static_cast<uint16_t>(type)) + ", got " +
                            std::to_string(static_cast<uint16_t>(header.messageType)));
    }
    if ((header.flags & ~allowedFlags) != 0) {
        throw ProtocolError("flags are not allowed for the message type");
    }
    if (!hasEntries && header.entryCount != 0) {
        throw ProtocolError("entry count is not allowed for the message type");
    }
    if (header.payloadBytes != payloadSize) {
        throw ProtocolError("payload size does not match payloadBytes");
    }
}

std::vector<uint8_t> Handshake::encode(uint64_t requestId) const {
    FrameWriter writer = controlWriter(kMessageType, requestId, sizeof(WireHandshake));
    writer.put(WireHandshake{schemaFingerprint,
                             requestType,
                             /*reservedType=*/0,
                             clientPartitionIndex,
                             clientProcessId,
                             /*reserved=*/0});
    return writer.release();
}

Handshake Handshake::decode(const FrameHeader& header, PayloadView payload) {
    PayloadReader reader = controlReader(header, kMessageType, payload);
    const auto wire = reader.takeStruct<WireHandshake>();
    reader.requireEnd();
    if (wire.reservedType != 0 || wire.reserved != 0) {
        throw ProtocolError("Handshake reserved field is not zero");
    }
    return {wire.schemaFingerprint, wire.requestType, wire.clientPartitionIndex, wire.clientProcessId};
}

std::vector<uint8_t> HandshakeAck::encode(uint64_t requestId) const {
    FrameWriter writer = controlWriter(kMessageType, requestId, sizeof(WireHandshakeAck));
    writer.put(WireHandshakeAck{serverPartitionIndex, /*reserved=*/0, maxFrameBytes});
    return writer.release();
}

HandshakeAck HandshakeAck::decode(const FrameHeader& header, PayloadView payload) {
    PayloadReader reader = controlReader(header, kMessageType, payload);
    const auto wire = reader.takeStruct<WireHandshakeAck>();
    reader.requireEnd();
    if (wire.reserved != 0) {
        throw ProtocolError("HandshakeAck reserved field is not zero");
    }
    return {wire.serverPartitionIndex, wire.maxFrameBytes};
}

std::vector<uint8_t> ErrorMessage::encode(uint64_t requestId) const {
    if (message.size() > UINT32_MAX) {
        throw std::invalid_argument("an error message cannot be longer than 2^32 - 1 bytes");
    }
    FrameWriter writer = controlWriter(kMessageType, requestId, sizeof(WireError) + message.size());
    writer.put(WireError{errorCode, static_cast<uint32_t>(message.size())});
    writer.putBytes({reinterpret_cast<const uint8_t*>(message.data()), message.size()});
    return writer.release();
}

ErrorMessage ErrorMessage::decode(const FrameHeader& header, PayloadView payload) {
    PayloadReader reader = controlReader(header, kMessageType, payload);
    const auto wire = reader.takeStruct<WireError>();
    const uint8_t* text = reader.take(wire.textBytes, /*elementBytes=*/1);
    reader.requireEnd();
    return {wire.errorCode, std::string(reinterpret_cast<const char*>(text), wire.textBytes)};
}

std::vector<uint8_t> Goodbye::encode(uint64_t requestId) {
    return controlWriter(kMessageType, requestId, /*payloadBytes=*/0).release();
}

} // namespace gigl::networking
