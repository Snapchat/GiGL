// The request and response of a feature fetch. All integers are little-endian.
//
//   FeatureRequest:  one entry per sub-request, then each sub-request's int64 ids.
//   FeatureResponse: one entry per sub-response, then each sub-response's rows, each block padded with zeros to a
//                    multiple of 8 bytes. A row holds the requested stores in the order node labels, raw, packed, with
//                    no padding between them.
//
// A response answers the sub-requests of its request in order. The header's entryCount is the number of entries.
//
// Rows are large, so a response is never a decoded object: the server gathers them into the frame it sends, and the
// client copies them from the socket into its output buffers.

#pragma once

#include <asio/awaitable.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "distributed/message_types.h"
#include "networking/send_buffer.h"
#include "networking/wire_format.h"

namespace gigl::networking {
class Connection;
} // namespace gigl::networking

namespace gigl::distributed {

// The most sub-requests one FeatureRequest frame may carry. A larger table is refused before it is expanded.
inline constexpr uint64_t kMaxFeatureSubRequestsPerFrame = 65536;

// Bytes of one entry on the wire, as a sender sizes a frame.
inline constexpr uint64_t kFeatureSubRequestEntryBytes = 16;
inline constexpr uint64_t kFeatureSubResponseEntryBytes = 24;

// Number of feature stores of a feature type. The order is part of the wire format: 0 node labels, 1 raw, 2 packed.
inline constexpr int32_t kFeatureStoreCount = 3;

// A set of the feature stores of a feature type. A mask on the wire is non-zero and has no bit outside All.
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

// The rows of some ids of one feature type.
struct FeatureSubRequest {
    uint32_t featureTypeId;     // index into the sorted feature type keys of the feature schema fingerprint
    FeatureStoreMask storeMask; // which stores to return
    std::vector<int64_t> ids;   // the ids to look up
};

struct FeatureRequest {
    static constexpr networking::MessageType kMessageType = kFeatureRequestType;

    std::vector<FeatureSubRequest> subRequests;

    // The whole frame.
    std::vector<uint8_t> encode(uint64_t requestId) const;
    static FeatureRequest decode(const networking::FrameHeader& header, networking::PayloadView payload);
};

// The shape of the rows that answer one sub-request.
struct FeatureSubResponse {
    FeatureStoreMask storeMask; // which stores each row holds
    uint64_t rowCount;          // number of rows
    uint64_t rowBytes;          // bytes of one row
};

// Bytes of the whole response frame, header included. std::overflow_error if it does not fit in 64 bits.
uint64_t featureResponseFrameBytes(std::span<const FeatureSubResponse> subResponses);

// A response frame whose rows are still to be written.
struct FeatureResponseFrame {
    networking::SendBuffer frame;
    // Into `frame`: where the rowCount * rowBytes bytes of each sub-response go. The frame is not zero-filled, so the
    // caller writes every one of them before it sends the frame.
    std::vector<uint8_t*> rowBlocks;
};

// Allocates the whole frame and writes its header, entries and padding. std::overflow_error as
// featureResponseFrameBytes.
FeatureResponseFrame writeFeatureResponseHead(uint64_t requestId, std::span<const FeatureSubResponse> subResponses);

// Where one store of a sub-response's rows goes.
struct FeatureColumnDestination {
    uint8_t* output;     // the first byte of output row 0
    uint64_t rowBytes;   // bytes of the store in one row; also the distance between output rows
    uint64_t wireOffset; // where those bytes start in a wire row
};

// Where the rows of one sub-response go, and the shape they must have.
struct FeatureSubResponseDestination {
    FeatureStoreMask storeMask;
    uint64_t wireRowBytes; // bytes of one wire row
    std::vector<FeatureColumnDestination> columns;
    std::vector<int64_t> positions; // the output row of each row of the sub-response, in wire order
};

// Where the rows of a response go.
struct FeatureDestination {
    std::vector<FeatureSubResponseDestination> subResponses; // one per sub-request, in request order
    std::shared_ptr<const void> owner;                       // keeps every column's output alive while rows are read
    uint64_t chunkBytes = 1ULL << 20; // the most row bytes per read, except for a single wider row
};

// What reading a response says about it. The rows are in the destination.
struct FeatureResponse {
    static constexpr networking::MessageType kMessageType = kFeatureResponseType;

    uint64_t payloadBytes;
    double copyMilliseconds; // spent copying rows from the read buffer to the output
    std::chrono::steady_clock::time_point lastRowsAt;

    // Reads the payload that follows `header` and places its rows. No row is placed unless every entry matches the
    // destination; a mismatch is a ProtocolError. Throws ConnectionClosed if the connection closes first.
    static asio::awaitable<FeatureResponse> read(networking::FrameHeader header,
                                                 std::shared_ptr<networking::Connection> connection,
                                                 FeatureDestination destination);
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

// The fingerprint that a feature client and server compare in their handshake: 64-bit FNV-1a over, for each type in
// order, its key and '\0', then for node labels, raw and packed: present (1 byte), scalarType, columns and rowBytes
// (little-endian, fixed width); then the 4 little-endian bytes of numPartitions.
// Throws std::invalid_argument unless the types are strictly sorted by key.
uint64_t featureSchemaFingerprint(const std::vector<FeatureTypeSchema>& types, int32_t numPartitions);

} // namespace gigl::distributed
