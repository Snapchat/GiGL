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
inline constexpr uint16_t kProtocolVersion = 2;
inline constexpr size_t kFrameHeaderBytes = 32;
// The frame size limit when none is configured: a memory bound, not a format bound. A client and the server it talks
// to must use the same limit.
inline constexpr uint64_t kDefaultMaxFrameBytes = 2ULL << 30;
inline constexpr uint32_t kFlagWithEdgeIds = 1;
inline constexpr uint32_t kErrorCodeProtocol = 1;
inline constexpr uint32_t kErrorCodeSchemaMismatch = 2;
inline constexpr uint32_t kErrorCodeLookupFailed = 3;

// The most sub-requests one FeatureRequest frame may carry. The server refuses a larger table before expanding it, and
// the client splits its requests so that it never sends more.
inline constexpr uint64_t kMaxFeatureSubRequestsPerFrame = 65536;

// Bits of a feature sub-request's or sub-response's storeMask. A mask is non-zero and has no other bit.
inline constexpr uint32_t kFeatureStoreNodeLabels = 1;
inline constexpr uint32_t kFeatureStoreRaw = 2;
inline constexpr uint32_t kFeatureStorePacked = 4;
inline constexpr uint32_t kFeatureStoreMaskAll = 7;
inline constexpr size_t kFeatureSubResponseEntryBytes = 32;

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
    uint32_t magic;
    uint16_t protocolVersion;
    MessageType messageType;
    uint32_t flags;
    uint32_t entryCount; // sub-requests or sub-responses; 0 for every other message type
    uint64_t requestId;
    uint64_t payloadBytes; // every byte after the header
};

enum class DecodeStatus { Ok, NeedMoreBytes, ProtocolError };

struct DecodeResult {
    DecodeStatus status;
    std::string errorMessage; // set if and only if status is ProtocolError
};

struct HelloMessage {
    uint64_t schemaFingerprint;
    uint32_t clientPartitionIndex;
    uint32_t clientProcessId;
};

struct HelloAckMessage {
    uint32_t serverPartitionIndex;
    uint64_t maxFrameBytes;
};

struct NeighborSubRequest {
    uint64_t subRequestId;
    uint32_t edgeTypeId;
    int64_t requestedNeighborsPerId;
    std::vector<int64_t> ids;
};

// A sub-response with a non-zero status has no counts, neighbors or edge ids.
struct NeighborSubResponse {
    uint64_t subRequestId;
    uint32_t status; // 0 = ok
    std::vector<int64_t> counts;
    std::vector<int64_t> neighbors;
    std::vector<int64_t> edgeIds; // empty unless the response carries edge ids
};

struct FeatureSubRequest {
    uint64_t subRequestId;
    uint32_t featureTypeId;
    uint32_t storeMask;
    std::vector<int64_t> ids;
};

// One entry of a FeatureResponse, as it is on the wire. A sub-response with a non-zero status has
// rowCount = rowBytes = 0. Its rows are rowCount x rowBytes bytes, the requested stores of each row in the order node
// labels, raw, packed, with no padding.
struct FeatureSubResponseEntry {
    uint64_t subRequestId;
    uint32_t status; // 0 = ok
    uint32_t storeMask;
    uint64_t rowCount;
    uint64_t rowBytes;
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
    uint64_t requestId;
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
                              const std::vector<FeatureSubResponseEntry>& entries);

// Reads the 32-byte header from data[0, size). NeedMoreBytes if size < 32. ProtocolError on a wrong magic, a wrong
// version, an unknown message type, unknown flag bits, flags on a feature message (they must be 0),
// payloadBytes > maxFrameBytes, a non-zero entryCount on a message without entries, or a Goodbye with a payload.
DecodeResult decodeFrameHeader(const uint8_t* data, size_t size, uint64_t maxFrameBytes, FrameHeader& out);

// Each decoder reads exactly payloadBytes bytes at `payload` (the bytes after the header). It returns ProtocolError if
// size != header.payloadBytes, so a truncated payload is rejected.
// It checks, before reading an array: the entries and arrays use the payload exactly (overflow-checked), reserved
// fields and padding are zero, counts are non-negative and sum to their sub-response's neighborCount, and a failed
// sub-response carries no data.
// decodeHello accepts a header of type Hello or FeatureHello, which carry the same struct.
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

// Also: every storeMask is non-zero with no bit above kFeatureStorePacked.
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
                                           std::vector<FeatureSubResponseEntry>& out,
                                           uint64_t& rowsBytes);
// FNV-1a 64 over: each key followed by '\0', then edgeDirection, '\0', then the 4 little-endian bytes of numPartitions.
uint64_t schemaFingerprint(const std::vector<std::string>& edgeTypeKeys,
                           const std::string& edgeDirection,
                           int32_t numPartitions);

// FNV-1a 64 over: for each type in order, its key and '\0', then for node labels, raw and packed: present (1 byte),
// scalarType, columns and rowBytes (little-endian, fixed width); then the 4 little-endian bytes of numPartitions.
// Throws std::invalid_argument unless the types are strictly sorted by key.
uint64_t featureSchemaFingerprint(const std::vector<FeatureTypeSchema>& types, int32_t numPartitions);

} // namespace gigl::networking
