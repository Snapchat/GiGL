// Binary frame format of the neighbor and feature fetch TCP protocol, with bounds-checked decoding. A frame is a
// 32-byte header followed by a payload whose layout the header's message type fixes. All integers are little-endian.
//
// README.md in this directory describes the layout of every message, with a worked example and an API example.
//
// This file includes only the standard library, so a peer that is not linked against torch or Asio can use it.
//
// Decoders treat the bytes as untrusted: every array is sliced from the payload with overflow-checked arithmetic
// before it is read, the slices must use the payload exactly, and nothing outside [payload, payload + size) is read.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace gigl::networking {

inline constexpr uint32_t kFrameMagic = 0x31534747; // "GGS1"
inline constexpr uint16_t kProtocolVersion = 1;
// The frame size limit when none is configured: a memory bound, not a format bound. A client and the server it talks
// to must use the same limit.
inline constexpr uint64_t kDefaultMaxFrameBytes = 2ULL << 30;

// Values of ErrorMessage::errorCode.
enum class ErrorCode : uint32_t {
    Protocol = 1,       // the peer sent a frame that violates the protocol
    SchemaMismatch = 2, // the client's schema fingerprint is not the server's
    LookupFailed = 3,   // the server could not answer a request
};

// The most sub-requests one FeatureRequest frame may carry. decodeFeatureRequest refuses a larger table before
// expanding it, and the client splits its requests so that it never sends more.
inline constexpr uint64_t kMaxFeatureSubRequestsPerFrame = 65536;

// Number of feature stores of a feature type. The order is part of the wire format: 0 node labels, 1 raw, 2 packed.
inline constexpr int32_t kFeatureStoreCount = 3;

// Rounds up to a multiple of 8, the alignment of every payload array.
uint64_t alignEight(uint64_t value);

enum class MessageType : uint16_t {
    Handshake = 1,
    HandshakeAck = 2,
    NeighborRequest = 3,
    NeighborResponse = 4,
    FeatureRequest = 5,
    FeatureResponse = 6,
    Error = 7,
    Goodbye = 8,
};

// Options of a whole frame. Stored in FrameHeader::flags. Only NeighborRequest and NeighborResponse set a flag; every
// other message type carries None. Not to be confused with FeatureStoreMask, which a feature sub-request carries in its
// entry.
enum class FrameFlags : uint32_t {
    None = 0,
    // NeighborRequest: return the edge id of every neighbor. NeighborResponse: an edge id array (one int64 per
    // neighbor) follows the neighbors.
    WithEdgeIds = 1U << 0,
};

constexpr FrameFlags operator&(FrameFlags left, FrameFlags right) {
    return static_cast<FrameFlags>(static_cast<uint32_t>(left) & static_cast<uint32_t>(right));
}

constexpr bool hasFlag(FrameFlags flags, FrameFlags flag) {
    return (flags & flag) != FrameFlags::None;
}

// A set of the feature stores of a feature type. Stored in the storeMask of a sub-request entry of FeatureRequest and
// of a sub-response entry of FeatureResponse, never in the frame header (see FrameFlags). A mask on the wire is
// non-zero and has no bit outside All.
enum class FeatureStoreMask : uint32_t {
    None = 0,
    NodeLabels = 1U << 0,
    Raw = 1U << 1,
    Packed = 1U << 2,
    All = NodeLabels | Raw | Packed,
};

constexpr FeatureStoreMask operator|(FeatureStoreMask left, FeatureStoreMask right) {
    return static_cast<FeatureStoreMask>(static_cast<uint32_t>(left) | static_cast<uint32_t>(right));
}

constexpr FeatureStoreMask operator&(FeatureStoreMask left, FeatureStoreMask right) {
    return static_cast<FeatureStoreMask>(static_cast<uint32_t>(left) & static_cast<uint32_t>(right));
}

constexpr bool hasStore(FeatureStoreMask mask, FeatureStoreMask store) {
    return (mask & store) != FeatureStoreMask::None;
}

// What a connection fetches. Stored in the payload of a Handshake. No value is 0, so a zeroed payload is not valid.
enum class ConnectionKind : uint32_t {
    Neighbor = 1,
    Feature = 2,
};

// The header of every frame. This is also its wire layout.
struct FrameHeader {
    uint32_t magic; // kFrameMagic: rejects a peer that does not speak this protocol or a stream that lost sync
    uint16_t protocolVersion; // kProtocolVersion: rejects a peer built with another wire format
    MessageType messageType;  // fixes the payload layout
    FrameFlags flags;         // options of the frame
    uint32_t entryCount;      // the number of sub-request or sub-response entries; 0 for other message types
    // Pairs a response or Error with its request. The sender chooses it; the Handshake, HandshakeAck and Goodbye
    // encoders take it as an argument and the decoders do not check it.
    uint64_t requestId;
    uint64_t payloadBytes; // bytes after the header, a multiple of 8
};
static_assert(sizeof(FrameHeader) == 32);
static_assert(std::is_trivially_copyable_v<FrameHeader>);
inline constexpr size_t kFrameHeaderBytes = sizeof(FrameHeader);

enum class DecodeStatus { Ok, NeedMoreBytes, ProtocolError };

struct DecodeResult {
    DecodeStatus status;
    std::string errorMessage; // set if and only if status is ProtocolError
};

// The payload of a Handshake, the first message of a connection.
struct HandshakeMessage {
    uint64_t schemaFingerprint; // the server refuses the connection unless it equals its own
    // Tells the server which schema fingerprint the client sends: that of the edge types (Neighbor,
    // schemaFingerprint()) or that of the feature types (Feature, featureSchemaFingerprint()).
    ConnectionKind connectionKind;
    uint32_t clientPartitionIndex; // identifies the client in the server's error messages
    uint32_t clientProcessId;      // identifies the client in the server's error messages
};

// The payload of a HandshakeAck, the server's answer to a Handshake of either kind.
struct HandshakeAckMessage {
    uint32_t serverPartitionIndex; // the client checks it against the partition it dialed
    // The server's frame size limit in bytes, for a client to check that its own request frames fit.
    uint64_t maxFrameBytes;
};

struct NeighborSubRequest {
    uint64_t subRequestId;           // the client's id for this sub-request; the sub-response echoes it
    uint32_t edgeTypeId;             // index into the sorted edge type keys of the schema fingerprint
    int64_t requestedNeighborsPerId; // the most neighbors to return per id (lookupNeighbors' reqNum)
    std::vector<int64_t> ids;        // the ids to look up
};

// A sub-response with a non-zero status has no counts, neighbors or edge ids.
struct NeighborSubResponse {
    uint64_t subRequestId;          // the subRequestId of the sub-request it answers
    uint32_t status;                // 0 = ok
    std::vector<int64_t> counts;    // neighbors returned for each requested id, in request order
    std::vector<int64_t> neighbors; // the neighbors of every id, concatenated in request order
    std::vector<int64_t> edgeIds;   // empty unless the response carries edge ids
};

struct FeatureSubRequest {
    uint64_t subRequestId;      // the client's id for this sub-request; the sub-response echoes it
    uint32_t featureTypeId;     // index into the sorted feature type keys of the feature schema fingerprint
    FeatureStoreMask storeMask; // which stores to return
    std::vector<int64_t> ids;   // the ids to look up
};

// One sub-response of a FeatureResponse, as it is on the wire (32 bytes, no padding). A sub-response with a non-zero
// status has rowCount = rowBytes = 0. Its rows are rowCount x rowBytes bytes, the requested stores of each row in the
// order node labels, raw, packed, with no padding.
struct FeatureSubResponse {
    uint64_t subRequestId;      // the subRequestId of the sub-request it answers
    uint32_t status;            // 0 = ok, else the sub-request failed and carries no data
    FeatureStoreMask storeMask; // which stores each row holds, in the order node labels, raw, packed
    uint64_t rowCount;          // number of rows
    uint64_t rowBytes;          // bytes of one row
};
static_assert(sizeof(FeatureSubResponse) == 32);
static_assert(std::is_trivially_copyable_v<FeatureSubResponse>);

// The entry of one sub-request of a NeighborRequest, as it is on the wire.
struct WireNeighborSubRequest {
    uint64_t subRequestId;           // the client's id for this sub-request; the sub-response echoes it
    uint32_t edgeTypeId;             // index into the sorted edge type keys of the schema fingerprint
    uint32_t reserved;               // must be zero; pads the next field to an 8-byte offset
    uint64_t idCount;                // number of ids of this sub-request in the id array
    int64_t requestedNeighborsPerId; // the most neighbors to return per id (lookupNeighbors' reqNum)
};
static_assert(sizeof(WireNeighborSubRequest) == 32);

// The entry of one sub-response of a NeighborResponse, as it is on the wire.
struct WireNeighborSubResponse {
    uint64_t subRequestId;  // the subRequestId of the sub-request it answers
    uint32_t status;        // 0 = ok, else the sub-request failed and carries no data
    uint32_t reserved;      // must be zero; pads the next field to an 8-byte offset
    uint64_t idCount;       // number of counts of this sub-response (one per requested id)
    uint64_t neighborCount; // number of neighbors of this sub-response; the counts sum to it
};
static_assert(sizeof(WireNeighborSubResponse) == 32);

// The entry of one sub-request of a FeatureRequest, as it is on the wire.
struct WireFeatureSubRequest {
    uint64_t subRequestId;      // the client's id for this sub-request; the sub-response echoes it
    uint32_t featureTypeId;     // index into the sorted feature type keys of the feature schema fingerprint
    FeatureStoreMask storeMask; // which stores to return
    uint64_t idCount;           // number of ids of this sub-request in the id array
};
static_assert(sizeof(WireFeatureSubRequest) == 24);

// Bytes of one entry on the wire, as a peer sizes a frame.
inline constexpr size_t kNeighborSubRequestEntryBytes = sizeof(WireNeighborSubRequest);
inline constexpr size_t kFeatureSubRequestEntryBytes = sizeof(WireFeatureSubRequest);
inline constexpr size_t kFeatureSubResponseEntryBytes = sizeof(FeatureSubResponse);

// One store of a feature type, as it enters the schema fingerprint.
struct FeatureStoreSchema {
    bool present;
    int32_t scalarType; // c10::ScalarType as an int
    int64_t columns;
    int64_t rowBytes;
};

struct FeatureTypeSchema {
    std::string key;
    FeatureStoreSchema nodeLabels;
    FeatureStoreSchema raw;
    FeatureStoreSchema packed;
};

struct ErrorMessage {
    uint64_t requestId; // the request the error answers
    // The wire may carry any value; compare with static_cast<uint32_t>(ErrorCode::...).
    uint32_t errorCode;
    std::string message;
};

// Encoders return the full frame.
std::vector<uint8_t> encodeHandshake(uint64_t requestId, const HandshakeMessage& handshake);
std::vector<uint8_t> encodeHandshakeAck(uint64_t requestId, const HandshakeAckMessage& ack);
std::vector<uint8_t> encodeNeighborRequest(uint64_t requestId,
                                           bool withEdgeIds,
                                           const std::vector<NeighborSubRequest>& subRequests);
std::vector<uint8_t> encodeNeighborResponse(uint64_t requestId,
                                            bool withEdgeIds,
                                            const std::vector<NeighborSubResponse>& subResponses);
std::vector<uint8_t> encodeFeatureRequest(uint64_t requestId, const std::vector<FeatureSubRequest>& subRequests);
std::vector<uint8_t> encodeError(const ErrorMessage& error);
std::vector<uint8_t> encodeGoodbye(uint64_t requestId);

// A FeatureResponse is built in place so the server can gather rows straight into the frame. A frame is the head
// (header, sub-response entries), then the rows, then zero padding to 8 bytes.
// Bytes of header + entries (32 + 32 x n): where the rows start.
size_t featureResponseHeadBytes(size_t subResponseCount);
// The whole frame: head + rowsBytes + zero padding to 8. Throws std::overflow_error on overflow.
uint64_t featureResponseFrameBytes(size_t subResponseCount, uint64_t rowsBytes);
// Writes the head at frame[0, featureResponseHeadBytes(n)) and the zero padding after the rows; leaves the rows to the
// caller. `frame` holds frameBytes bytes. rowsBytes = sum(rowCount x rowBytes) of `entries`.
// Throws std::invalid_argument if frameBytes is not featureResponseFrameBytes(entries.size(), rowsBytes), and
// std::overflow_error if the sum overflows.
void writeFeatureResponseHead(uint64_t requestId,
                              const std::vector<FeatureSubResponse>& entries,
                              uint64_t frameBytes,
                              uint8_t* frame);

// Reads the 32-byte header from data[0, size). NeedMoreBytes if size < 32. ProtocolError on a wrong magic, a wrong
// version, an unknown message type, a flag bit the message type does not allow, payloadBytes > maxFrameBytes, a
// non-zero entryCount on a message without entries, or a payload on a message without one (Goodbye).
DecodeResult decodeFrameHeader(const uint8_t* data, size_t size, uint64_t maxFrameBytes, FrameHeader& out);

// `header` must come from decodeFrameHeader, which has checked its flags, entryCount and payloadBytes against the
// message type. Each decoder reads exactly payloadBytes bytes at `payload` (the bytes after the header). It returns
// ProtocolError if size != header.payloadBytes, so a truncated payload is rejected. It checks, before reading an array:
// the entries and arrays use the payload exactly (overflow-checked), reserved fields and padding are zero, counts are
// non-negative and sum to their sub-response's neighborCount, and a failed sub-response carries no data.
// decodeHandshake also rejects an unknown connectionKind.
DecodeResult decodeHandshake(const FrameHeader& header, const uint8_t* payload, size_t size, HandshakeMessage& out);
DecodeResult decodeHandshakeAck(const FrameHeader& header,
                                const uint8_t* payload,
                                size_t size,
                                HandshakeAckMessage& out);
DecodeResult decodeNeighborRequest(const FrameHeader& header,
                                   const uint8_t* payload,
                                   size_t size,
                                   std::vector<NeighborSubRequest>& out);
DecodeResult decodeNeighborResponse(const FrameHeader& header,
                                    const uint8_t* payload,
                                    size_t size,
                                    std::vector<NeighborSubResponse>& out);
DecodeResult decodeError(const FrameHeader& header, const uint8_t* payload, size_t size, ErrorMessage& out);

// Also: entryCount <= kMaxFeatureSubRequestsPerFrame, checked before anything is allocated, and every storeMask is
// non-zero with no bit outside FeatureStoreMask::All.
DecodeResult decodeFeatureRequest(const FrameHeader& header,
                                  const uint8_t* payload,
                                  size_t size,
                                  std::vector<FeatureSubRequest>& out);

// Staged decoding of a FeatureResponse for a client that streams the rows into their destination. The entries are the
// first kFeatureSubResponseEntryBytes x header.entryCount payload bytes; `size` must be exactly that. Checks every
// storeMask, that a non-zero status has rowCount == rowBytes == 0, and that the entries plus `rowsBytes` =
// sum(rowCount x rowBytes) (overflow-checked), padded to 8, are the whole payload.
DecodeResult decodeFeatureSubResponseTable(const FrameHeader& header,
                                           const uint8_t* table,
                                           size_t size,
                                           std::vector<FeatureSubResponse>& out,
                                           uint64_t& rowsBytes);
// 64-bit FNV-1a over: each key followed by '\0', then edgeDirection, '\0', then the 4 little-endian bytes of
// numPartitions.
uint64_t schemaFingerprint(const std::vector<std::string>& edgeTypeKeys,
                           std::string_view edgeDirection,
                           int32_t numPartitions);

// 64-bit FNV-1a over: for each type in order, its key and '\0', then for node labels, raw and packed: present (1 byte),
// scalarType, columns and rowBytes (little-endian, fixed width); then the 4 little-endian bytes of numPartitions.
// Throws std::invalid_argument unless the types are strictly sorted by key.
uint64_t featureSchemaFingerprint(const std::vector<FeatureTypeSchema>& types, int32_t numPartitions);

} // namespace gigl::networking
