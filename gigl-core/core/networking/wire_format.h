// Binary frame format of the neighbor fetch TCP protocol, with bounds-checked decoding.
//
// A frame is a 32-byte header and a payload whose layout is fixed by the message type:
//   Hello, FeatureHello   16-byte struct
//   HelloAck              16-byte struct
//   NeighborRequest       entryCount x 32-byte sub-request, then every id (int64)
//   NeighborResponse      entryCount x 32-byte sub-response, then every count, every neighbor and, with
//                         kFlagWithEdgeIds, every edge id (int64 each)
//   FeatureRequest        entryCount x 24-byte sub-request, then every id (int64)
//   FeatureResponse       entryCount x 32-byte sub-response, then every row, then zero padding to 8 bytes
//   Error                 16-byte struct, then the text, then zero padding to 8 bytes
//   Goodbye               nothing
// The lengths of the arrays are the sums of the counts in the entries, so nothing else describes the payload. Every
// array starts at an 8-byte-aligned offset from the start of the frame. All integers are little-endian. Both ends of
// a connection are the same build; the Hello's schema fingerprint and the header's version check that.
//
// Terms:
//   frame           The 32-byte header plus its payload; one message per frame.
//   message         The frame's type (MessageType) and the payload layout the type fixes.
//   fetch           One client submit() call: the ids of one batch.
//   sub-request     The part of a fetch that one server answers for one edge type or feature type, as an id list. A
//                   request frame holds many, often from several fetches; entryCount counts them.
//   sub-response    The answer to one sub-request, matched to it by subRequestId. A response frame holds one per
//                   sub-request of the request it answers, matched to that request by requestId.
// There is no NeighborRequest struct: a request is the header fields (requestId, the edge id flag) plus its list of
// sub-requests, which is what encodeNeighborRequest takes.
//
// This file includes only the standard library, so a peer that is not linked against torch or Asio can use it.
//
// Decoders treat the bytes as untrusted: every array is sliced from the payload with overflow-checked arithmetic
// before it is read, the slices must use the payload exactly, and nothing outside [payload, payload + size) is read.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gigl::networking {

inline constexpr uint32_t kFrameMagic = 0x31534747; // "GGS1"
inline constexpr uint16_t kProtocolVersion = 1;
inline constexpr size_t kFrameHeaderBytes = 32;
// The frame size limit when none is configured: a memory bound, not a format bound. A client and the server it talks
// to must use the same limit.
inline constexpr uint64_t kDefaultMaxFrameBytes = 2ULL << 30;
// Header flag of NeighborRequest and NeighborResponse. On a request: return the edge id of every neighbor. On a
// response: an edge id array (one int64 per neighbor) follows the neighbors. No other message type sets a flag.
inline constexpr uint32_t kFlagWithEdgeIds = 1;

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

// The bit of the store at `storeIndex` (0 node labels, 1 raw, 2 packed) in a storeMask.
inline constexpr uint32_t featureStoreBit(size_t storeIndex) {
    return 1U << storeIndex;
}

// Bits of a feature sub-request's or sub-response's storeMask, a combined bit set. A mask is non-zero and has no
// other bit.
inline constexpr uint32_t kFeatureStoreNodeLabels = featureStoreBit(0);
inline constexpr uint32_t kFeatureStoreRaw = featureStoreBit(1);
inline constexpr uint32_t kFeatureStorePacked = featureStoreBit(2);
inline constexpr uint32_t kFeatureStoreMaskAll = kFeatureStoreNodeLabels | kFeatureStoreRaw | kFeatureStorePacked;

// Bytes of one request entry on the wire, as a client sizes a request frame.
inline constexpr size_t kNeighborSubRequestEntryBytes = 32;
inline constexpr size_t kFeatureSubRequestEntryBytes = 24;
// Bytes of one FeatureSubResponse on the wire.
inline constexpr size_t kFeatureSubResponseEntryBytes = 32;

// Rounds up to a multiple of 8, the alignment of every payload array.
uint64_t alignEight(uint64_t value);

enum class MessageType : uint16_t {
    Hello = 1,
    HelloAck = 2,
    FeatureHello = 3,
    NeighborRequest = 10,
    NeighborResponse = 11,
    FeatureRequest = 20,
    FeatureResponse = 21,
    Error = 30,
    Goodbye = 50,
};

struct FrameHeader {
    uint32_t magic; // kFrameMagic: rejects a peer that does not speak this protocol or a stream that lost sync
    uint16_t protocolVersion; // kProtocolVersion: rejects a peer built with another wire format
    MessageType messageType;  // fixes the payload layout
    uint32_t flags;           // kFlagWithEdgeIds on neighbor messages, else 0
    uint32_t entryCount;      // the number of sub-request or sub-response entries; 0 for other message types
    // Pairs a response or Error with its request. The sender chooses it; the Hello, HelloAck and Goodbye encoders take
    // it as an argument and the decoders do not check it.
    uint64_t requestId;
    uint64_t payloadBytes; // bytes after the header, a multiple of 8
};

enum class DecodeStatus { Ok, NeedMoreBytes, ProtocolError };

struct DecodeResult {
    DecodeStatus status;
    std::string errorMessage; // set if and only if status is ProtocolError
};

// The payload of a Hello or FeatureHello. This is also its wire layout: 16 bytes, no padding.
struct HelloMessage {
    uint64_t schemaFingerprint;    // the server refuses the connection unless it equals its own
    uint32_t clientPartitionIndex; // identifies the client in the server's error messages
    uint32_t clientProcessId;      // identifies the client in the server's error messages
};

struct HelloAckMessage {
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
    uint64_t subRequestId;    // the client's id for this sub-request; the sub-response echoes it
    uint32_t featureTypeId;   // index into the sorted feature type keys of the feature schema fingerprint
    uint32_t storeMask;       // which stores (node labels, raw, packed bits) to return
    std::vector<int64_t> ids; // the ids to look up
};

// One sub-response of a FeatureResponse, as it is on the wire (32 bytes, no padding). A sub-response with a non-zero
// status has rowCount = rowBytes = 0. Its rows are rowCount x rowBytes bytes, the requested stores of each row in the
// order node labels, raw, packed, with no padding.
struct FeatureSubResponse {
    uint64_t subRequestId; // the subRequestId of the sub-request it answers
    uint32_t status;       // 0 = ok, else the sub-request failed and carries no data
    uint32_t storeMask;    // which stores (node labels, raw, packed bits) each row holds, in that order
    uint64_t rowCount;     // number of rows
    uint64_t rowBytes;     // bytes of one row
};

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
// `type` is Hello for a neighbor connection or FeatureHello for a feature connection; both carry the same struct and
// the server answers either with a HelloAck. Throws std::invalid_argument for any other type.
std::vector<uint8_t> encodeHello(uint64_t requestId, const HelloMessage& hello, MessageType type = MessageType::Hello);
std::vector<uint8_t> encodeHelloAck(uint64_t requestId, const HelloAckMessage& ack);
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
// caller. rowsBytes = sum(rowCount x rowBytes) of `entries`.
// Throws std::invalid_argument if frameBytes is not featureResponseFrameBytes(entries.size(), rowsBytes), and
// std::overflow_error if the sum overflows.
void writeFeatureResponseHead(uint8_t* frame,
                              uint64_t frameBytes,
                              uint64_t requestId,
                              const std::vector<FeatureSubResponse>& entries);

// Reads the 32-byte header from data[0, size). NeedMoreBytes if size < 32. ProtocolError on a wrong magic, a wrong
// version, an unknown message type, a flag bit the message type does not allow, payloadBytes > maxFrameBytes, a
// non-zero entryCount on a message without entries, or a payload on a message without one (Goodbye).
DecodeResult decodeFrameHeader(const uint8_t* data, size_t size, uint64_t maxFrameBytes, FrameHeader& out);

// `header` must come from decodeFrameHeader, which has checked its flags, entryCount and payloadBytes against the
// message type. Each decoder reads exactly payloadBytes bytes at `payload` (the bytes after the header). It returns
// ProtocolError if size != header.payloadBytes, so a truncated payload is rejected. It checks, before reading an array:
// the entries and arrays use the payload exactly (overflow-checked), reserved fields and padding are zero, counts are
// non-negative and sum to their sub-response's neighborCount, and a failed sub-response carries no data. decodeHello
// accepts a header of type Hello or FeatureHello, which carry the same struct.
DecodeResult decodeHello(const FrameHeader& header, const uint8_t* payload, size_t size, HelloMessage& out);
DecodeResult decodeHelloAck(const FrameHeader& header, const uint8_t* payload, size_t size, HelloAckMessage& out);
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
// non-zero with no bit above kFeatureStorePacked.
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
                           const std::string& edgeDirection,
                           int32_t numPartitions);

// 64-bit FNV-1a over: for each type in order, its key and '\0', then for node labels, raw and packed: present (1 byte),
// scalarType, columns and rowBytes (little-endian, fixed width); then the 4 little-endian bytes of numPartitions.
// Throws std::invalid_argument unless the types are strictly sorted by key.
uint64_t featureSchemaFingerprint(const std::vector<FeatureTypeSchema>& types, int32_t numPartitions);

} // namespace gigl::networking
