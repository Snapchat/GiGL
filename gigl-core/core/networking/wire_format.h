// The frames of the native TCP transport: a 32-byte header followed by a payload whose layout the header's message type
// fixes. All integers are little-endian. This file declares the header and the control messages, which every service
// shares.
//
// This file includes only the standard library, so a peer that is not linked against torch or Asio can use it.
//
// Decoders treat the bytes as untrusted and throw ProtocolError on anything that is not a valid message.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace gigl::networking {

inline constexpr uint32_t kFrameMagic = 0x31534747; // "GGS1"
inline constexpr uint16_t kProtocolVersion = 1;
// The payload size limit when none is configured: a memory bound, not a format bound. A client and the server it talks
// to must use the same limit.
inline constexpr uint64_t kDefaultMaxFrameBytes = 2ULL << 30;

// The control messages. A service's own message types are other values, from kFirstServiceMessageType on.
enum class MessageType : uint16_t { Handshake = 1, HandshakeAck = 2, Error = 3, Goodbye = 4 };
inline constexpr uint16_t kFirstServiceMessageType = 16;

// The bytes of a frame after its header, or a part of them.
using PayloadView = std::span<const uint8_t>;

// The peer sent bytes that are not a valid frame or message.
class ProtocolError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The header of every frame. This is also its wire layout.
struct FrameHeader {
    uint32_t magic; // kFrameMagic: rejects a peer that does not speak this protocol or a stream that lost sync
    uint16_t protocolVersion; // kProtocolVersion: rejects a peer built with another wire format
    MessageType messageType;  // fixes the payload layout
    uint32_t flags;           // meaning fixed by the message type
    uint32_t entryCount;      // meaning fixed by the message type
    uint64_t requestId;       // pairs a response or Error with its request; the sender chooses it
    uint64_t payloadBytes;    // bytes after the header, a multiple of 8
};
static_assert(sizeof(FrameHeader) == 32);
static_assert(std::is_trivially_copyable_v<FrameHeader>);
inline constexpr size_t kFrameHeaderBytes = sizeof(FrameHeader);

// Throws ProtocolError on a wrong magic or version, or a payloadBytes over maxFrameBytes or not a multiple of 8.
FrameHeader decodeFrameHeader(std::span<const uint8_t, kFrameHeaderBytes> bytes, uint64_t maxFrameBytes);

// Throws ProtocolError unless the header's type, flags, entry count and payload size are what the message allows, where
// payloadSize is the number of payload bytes at hand. Every decode calls it.
void requireHeader(
    const FrameHeader& header, MessageType type, uint32_t allowedFlags, bool hasEntries, size_t payloadSize);

// Values of ErrorMessage::errorCode.
enum class ErrorCode : uint32_t {
    Protocol = 1,       // the peer sent a frame that violates the protocol
    SchemaMismatch = 2, // the client's schema fingerprint is not the server's
    LookupFailed = 3,   // the server could not answer a request
};

// The first message of a connection.
struct Handshake {
    static constexpr MessageType kMessageType = MessageType::Handshake;

    uint64_t schemaFingerprint;    // the server refuses the connection unless it equals its own
    MessageType requestType;       // the type of the requests that the connection will carry
    uint32_t clientPartitionIndex; // identifies the client in the server's error messages
    uint32_t clientProcessId;      // identifies the client in the server's error messages

    // The whole frame.
    std::vector<uint8_t> encode(uint64_t requestId) const;
    static Handshake decode(const FrameHeader& header, PayloadView payload);
};

// The server's answer to a Handshake.
struct HandshakeAck {
    static constexpr MessageType kMessageType = MessageType::HandshakeAck;

    uint32_t serverPartitionIndex; // the client checks it against the partition it dialed
    // The server's payload size limit in bytes, for a client to check that its own request frames fit.
    uint64_t maxFrameBytes;

    std::vector<uint8_t> encode(uint64_t requestId) const;
    static HandshakeAck decode(const FrameHeader& header, PayloadView payload);
};

// Why a request or a connection failed. The header's requestId names the request.
struct ErrorMessage {
    static constexpr MessageType kMessageType = MessageType::Error;

    // The wire may carry any value; compare with static_cast<uint32_t>(ErrorCode::...).
    uint32_t errorCode;
    std::string message;

    std::vector<uint8_t> encode(uint64_t requestId) const;
    static ErrorMessage decode(const FrameHeader& header, PayloadView payload);
};

// The sender is about to close the connection on purpose. It has no payload, so a receiver only calls requireHeader,
// with a payloadSize of 0.
struct Goodbye {
    static constexpr MessageType kMessageType = MessageType::Goodbye;

    static std::vector<uint8_t> encode(uint64_t requestId);
};

} // namespace gigl::networking
