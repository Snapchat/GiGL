// Frames of the neighbor and feature fetch TCP protocol: the messages are FlatBuffers generated from wire_format.fbs
// (which documents the layout and the terms); this file holds what a schema cannot say.
//
// A frame is a little-endian uint32 size prefix and one Frame FlatBuffer. Reading one: decodeFramePrefix() checks the
// size against the limits, the caller reads the whole frame into an 8-byte-aligned buffer, verifyFrame() runs the
// FlatBuffers Verifier (bounds, alignment, nesting) and returns the root, and the check*() functions apply the
// semantic rules (counts that must sum, failed sub-responses that must be empty, valid store masks). The caller then
// checks the entries against its own request.

#pragma once

#include <flatbuffers/flatbuffers.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "networking/wire_format_generated.h"

namespace gigl::networking {

inline constexpr size_t kFramePrefixBytes = sizeof(flatbuffers::uoffset_t);
// The largest frame the format allows: FlatBuffers offsets are 32-bit signed, so a buffer is below 2^31 bytes; the
// frame length is a multiple of 8.
inline constexpr uint64_t kMaxFrameBytes = (1ULL << 31) - 8;
// The frame size limit when none is configured: a memory bound, not a format bound. A client and the server it talks
// to must use the same limit. Limits above kMaxFrameBytes are clamped to it.
inline constexpr uint64_t kDefaultMaxFrameBytes = kMaxFrameBytes;

// Upper bounds of the bytes a frame spends besides its arrays, for sizing frames before building them:
// per frame (prefix, root, Frame and body tables, vector headers and padding), and per sub-request or sub-response
// table (vtable, fields, vector headers, padding to 8, its offset in the parent vector). wire_format_test checks them.
inline constexpr uint64_t kFrameOverheadBytes = 128;
inline constexpr uint64_t kEntryOverheadBytes = 96;

// Values of Error.error_code.
enum class ErrorCode : uint32_t {
    Protocol = 1,       // the peer sent a frame that violates the protocol
    SchemaMismatch = 2, // the client's schema fingerprint is not the server's
    LookupFailed = 3,   // the server could not answer a request
};

// The most sub-requests one FeatureRequest may carry.
inline constexpr uint64_t kMaxFeatureSubRequestsPerFrame = 65536;

// Number of feature stores of a feature type. The order is part of the wire format: 0 node labels, 1 raw, 2 packed.
inline constexpr int32_t kFeatureStoreCount = 3;

inline constexpr uint32_t featureStoreBit(size_t storeIndex) {
    return 1U << storeIndex;
}

// Bits of a storeMask. A mask is non-zero and has no other bit.
inline constexpr uint32_t kFeatureStoreNodeLabels = featureStoreBit(0);
inline constexpr uint32_t kFeatureStoreRaw = featureStoreBit(1);
inline constexpr uint32_t kFeatureStorePacked = featureStoreBit(2);
inline constexpr uint32_t kFeatureStoreMaskAll = kFeatureStoreNodeLabels | kFeatureStoreRaw | kFeatureStorePacked;

enum class DecodeStatus { Ok, ProtocolError };

struct DecodeResult {
    DecodeStatus status;
    std::string errorMessage; // set if and only if status is ProtocolError
};

// Encoder inputs.
struct HelloMessage {
    uint64_t schemaFingerprint;    // the server refuses the connection unless it equals its own
    uint32_t clientPartitionIndex; // identifies the client in the server's error messages
    uint32_t clientProcessId;      // identifies the client in the server's error messages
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

struct FeatureSubRequest {
    uint64_t subRequestId;
    uint32_t featureTypeId;
    uint32_t storeMask;
    std::vector<int64_t> ids;
};

struct ErrorMessage {
    uint64_t requestId;
    uint32_t errorCode; // compare with static_cast<uint32_t>(ErrorCode::...)
    std::string message;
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

// Encoders return the whole frame (prefix included).
// `feature` picks FeatureHello (a feature connection) over Hello.
flatbuffers::DetachedBuffer encodeHello(uint64_t requestId, const HelloMessage& hello, bool feature = false);
flatbuffers::DetachedBuffer encodeHelloAck(uint64_t requestId, const HelloAckMessage& ack);
flatbuffers::DetachedBuffer encodeNeighborRequest(uint64_t requestId,
                                                  bool withEdgeIds,
                                                  const std::vector<NeighborSubRequest>& subRequests);
flatbuffers::DetachedBuffer encodeFeatureRequest(uint64_t requestId, const std::vector<FeatureSubRequest>& subRequests);
flatbuffers::DetachedBuffer encodeError(const ErrorMessage& error);
flatbuffers::DetachedBuffer encodeGoodbye(uint64_t requestId);

// Finishes `builder` as a frame whose body is `body` of type `type`. For a caller that builds the body itself (the
// server's responses).
flatbuffers::DetachedBuffer finishFrame(flatbuffers::FlatBufferBuilder& builder,
                                        uint64_t requestId,
                                        wire::Body type,
                                        flatbuffers::Offset<void> body);

// An upper bound of the bytes of a frame with `entryCount` sub-requests or sub-responses and `arrayBytes` bytes of
// arrays (ids, counts, neighbors, edge ids, rows). Saturates instead of overflowing.
uint64_t frameBytesBound(uint64_t entryCount, uint64_t arrayBytes);

// Reads the size prefix at prefix[0, kFramePrefixBytes) and sets frameBytes to the whole frame's length. ProtocolError
// unless frameBytes is a multiple of 8, at least 16 and at most min(maxFrameBytes, kMaxFrameBytes).
DecodeResult decodeFramePrefix(const uint8_t* prefix, uint64_t maxFrameBytes, uint64_t& frameBytes);

// Verifies the frame at frame[0, frameBytes) (from decodeFramePrefix; `frame` 8-byte aligned) and returns its root, or
// nullptr with `error` set. A frame whose body is absent or of an unknown type is rejected.
const wire::Frame* verifyFrame(const uint8_t* frame, size_t frameBytes, std::string& error);

// Semantic checks of a verified body. Each also rejects an int64 vector that is not 8-byte aligned, which the
// FlatBuffers 2.0.8 Verifier lets through; callers must run the check before reading any int64 vector.
// Every sub-request is present.
DecodeResult checkNeighborRequest(const wire::NeighborRequest& request);
// Counts are non-negative and sum to the neighbors; edge ids are present exactly when with_edge_ids, one per neighbor;
// a sub-response with a non-zero status carries no data.
DecodeResult checkNeighborResponse(const wire::NeighborResponse& response);
// At most kMaxFeatureSubRequestsPerFrame sub-requests, every store_mask valid.
DecodeResult checkFeatureRequest(const wire::FeatureRequest& request);
// Every store_mask valid; rows hold exactly row_count x row_bytes bytes (overflow-checked); a non-zero status has no
// rows, row_count = row_bytes = 0.
DecodeResult checkFeatureResponse(const wire::FeatureResponse& response);

// The elements of a vector the sender may have left out (FlatBuffers omits an empty vector only if the sender does).
template<typename T>
size_t sizeOf(const flatbuffers::Vector<T>* vector) {
    return vector == nullptr ? 0 : vector->size();
}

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
