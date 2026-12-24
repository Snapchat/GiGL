#include "distributed/feature_messages.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "networking/connection.h"
#include "networking/payload_codec.h"

namespace gigl::distributed {
namespace {

using networking::FrameHeader;
using networking::FrameWriter;
using networking::PayloadReader;
using networking::PayloadView;
using networking::ProtocolError;
using SteadyClock = std::chrono::steady_clock;

struct WireFeatureSubRequest {
    uint32_t featureTypeId;     // index into the sorted feature type keys of the feature schema fingerprint
    FeatureStoreMask storeMask; // which stores to return
    uint64_t idCount;           // number of ids of this sub-request
};
static_assert(sizeof(WireFeatureSubRequest) == kFeatureSubRequestEntryBytes);

struct WireFeatureSubResponse {
    FeatureStoreMask storeMask; // which stores each row holds
    uint32_t reserved;          // must be zero; pads the next field to an 8-byte offset
    uint64_t rowCount;          // number of rows
    uint64_t rowBytes;          // bytes of one row
};
static_assert(sizeof(WireFeatureSubResponse) == kFeatureSubResponseEntryBytes);

bool isValidFeatureStoreMask(FeatureStoreMask storeMask) {
    return storeMask != FeatureStoreMask::None && (storeMask & FeatureStoreMask::All) == storeMask;
}

// Adds the bytes of one sub-response's entry and padded row block to payloadBytes. False on overflow.
bool addSubResponse(uint64_t rowCount, uint64_t rowBytes, uint64_t& payloadBytes) {
    uint64_t blockBytes = 0;
    return networking::multiplyWithoutOverflow(rowCount, rowBytes, blockBytes) &&
           networking::addWithoutOverflow(blockBytes, 7, blockBytes) &&
           networking::addWithoutOverflow(
               payloadBytes, kFeatureSubResponseEntryBytes + (blockBytes & ~uint64_t{7}), payloadBytes);
}

// The payload size of the response that the destination expects.
uint64_t expectedPayloadBytes(const FeatureDestination& destination) {
    uint64_t payloadBytes = 0;
    for (const FeatureSubResponseDestination& subResponse : destination.subResponses) {
        if (!addSubResponse(subResponse.positions.size(), subResponse.wireRowBytes, payloadBytes)) {
            throw std::overflow_error("feature response size overflows");
        }
    }
    return payloadBytes;
}

// Copies wire rows to their output rows: the rows of `source` are those at positions[0], positions[1], ...
void placeRows(const FeatureSubResponseDestination& destination,
               std::span<const int64_t> positions,
               PayloadView source) {
    const uint8_t* row = source.data();
    for (const int64_t position : positions) {
        for (const FeatureColumnDestination& column : destination.columns) {
            // A zero-width store has no bytes, and its output may be null.
            if (column.rowBytes != 0) {
                std::memcpy(column.output + static_cast<uint64_t>(position) * column.rowBytes,
                            row + column.wireOffset,
                            column.rowBytes);
            }
        }
        row += destination.wireRowBytes;
    }
}

} // namespace

std::vector<uint8_t> FeatureRequest::encode(uint64_t requestId) const {
    uint64_t payloadBytes = sizeof(WireFeatureSubRequest) * subRequests.size();
    for (const FeatureSubRequest& subRequest : subRequests) {
        payloadBytes += subRequest.ids.size() * sizeof(int64_t);
    }
    FrameWriter writer(kMessageType, /*flags=*/0, subRequests.size(), requestId, payloadBytes);
    for (const FeatureSubRequest& subRequest : subRequests) {
        writer.put(WireFeatureSubRequest{subRequest.featureTypeId, subRequest.storeMask, subRequest.ids.size()});
    }
    for (const FeatureSubRequest& subRequest : subRequests) {
        writer.putInt64s(subRequest.ids);
    }
    return writer.release();
}

FeatureRequest FeatureRequest::decode(const FrameHeader& header, PayloadView payload) {
    networking::requireHeader(header, kMessageType, /*allowedFlags=*/0, /*hasEntries=*/true, payload.size());
    if (header.entryCount > kMaxFeatureSubRequestsPerFrame) {
        throw ProtocolError("a feature request has too many sub-requests");
    }
    PayloadReader reader(payload);
    const auto entries = reader.takeStructs<WireFeatureSubRequest>(header.entryCount);
    FeatureRequest request;
    request.subRequests.reserve(entries.size());
    for (const WireFeatureSubRequest& entry : entries) {
        if (!isValidFeatureStoreMask(entry.storeMask)) {
            throw ProtocolError("a feature request's storeMask is not valid");
        }
        request.subRequests.push_back(
            FeatureSubRequest{entry.featureTypeId, entry.storeMask, reader.takeInt64s(entry.idCount)});
    }
    reader.requireEnd();
    return request;
}

uint64_t featureResponseFrameBytes(std::span<const FeatureSubResponse> subResponses) {
    uint64_t frameBytes = networking::kFrameHeaderBytes;
    for (const FeatureSubResponse& subResponse : subResponses) {
        if (!addSubResponse(subResponse.rowCount, subResponse.rowBytes, frameBytes)) {
            throw std::overflow_error("feature response size overflows");
        }
    }
    return frameBytes;
}

FeatureResponseFrame writeFeatureResponseHead(uint64_t requestId, std::span<const FeatureSubResponse> subResponses) {
    const uint64_t frameBytes = featureResponseFrameBytes(subResponses);
    FeatureResponseFrame response{networking::SendBuffer(static_cast<size_t>(frameBytes)), {}};
    response.rowBlocks.reserve(subResponses.size());
    uint8_t* const frame = response.frame.mutableData();
    const FrameHeader header{networking::kFrameMagic,
                             networking::kProtocolVersion,
                             FeatureResponse::kMessageType,
                             /*flags=*/0,
                             static_cast<uint32_t>(subResponses.size()),
                             requestId,
                             frameBytes - networking::kFrameHeaderBytes};
    std::memcpy(frame, &header, sizeof(header));
    uint8_t* entry = frame + networking::kFrameHeaderBytes;
    uint8_t* rows = entry + subResponses.size() * sizeof(WireFeatureSubResponse);
    for (const FeatureSubResponse& subResponse : subResponses) {
        const WireFeatureSubResponse wire{
            subResponse.storeMask, /*reserved=*/0, subResponse.rowCount, subResponse.rowBytes};
        std::memcpy(entry, &wire, sizeof(wire));
        entry += sizeof(wire);
        const uint64_t blockBytes = subResponse.rowCount * subResponse.rowBytes;
        const uint64_t paddedBytes = networking::alignEight(blockBytes);
        std::memset(rows + blockBytes, 0, paddedBytes - blockBytes);
        response.rowBlocks.push_back(rows);
        rows += paddedBytes;
    }
    return response;
}

asio::awaitable<FeatureResponse> FeatureResponse::read(FrameHeader header,
                                                       std::shared_ptr<networking::Connection> connection,
                                                       FeatureDestination destination) {
    // Every read size below comes from the destination, which these checks hold the response to.
    networking::requireHeader(
        header, kMessageType, /*allowedFlags=*/0, /*hasEntries=*/true, static_cast<size_t>(header.payloadBytes));
    if (header.entryCount != destination.subResponses.size()) {
        throw ProtocolError("the feature response answers a different number of sub-requests");
    }
    if (header.payloadBytes != expectedPayloadBytes(destination)) {
        throw ProtocolError("the feature response has a different size than its request needs");
    }
    const PayloadView table =
        co_await networking::receive(connection, destination.subResponses.size() * sizeof(WireFeatureSubResponse));
    PayloadReader reader(table);
    for (const FeatureSubResponseDestination& expected : destination.subResponses) {
        const auto entry = reader.takeStruct<WireFeatureSubResponse>();
        if (entry.storeMask != expected.storeMask || entry.reserved != 0 ||
            entry.rowCount != expected.positions.size() || entry.rowBytes != expected.wireRowBytes) {
            throw ProtocolError("a feature sub-response does not match its sub-request");
        }
    }

    FeatureResponse response{header.payloadBytes, /*copyMilliseconds=*/0, SteadyClock::now()};
    for (const FeatureSubResponseDestination& subResponse : destination.subResponses) {
        const uint64_t rowBytes = subResponse.wireRowBytes;
        if (rowBytes == 0) {
            continue;
        }
        const uint64_t chunkRows = std::max<uint64_t>(1, destination.chunkBytes / rowBytes);
        std::span<const int64_t> positions(subResponse.positions);
        const uint64_t blockBytes = positions.size() * rowBytes;
        while (!positions.empty()) {
            const auto rows = static_cast<size_t>(std::min<uint64_t>(positions.size(), chunkRows));
            const PayloadView chunk = co_await networking::receive(connection, rows * rowBytes);
            const auto start = SteadyClock::now();
            placeRows(subResponse, positions.first(rows), chunk);
            response.lastRowsAt = SteadyClock::now();
            response.copyMilliseconds += std::chrono::duration<double, std::milli>(response.lastRowsAt - start).count();
            positions = positions.subspan(rows);
        }
        const uint64_t paddingBytes = networking::alignEight(blockBytes) - blockBytes;
        if (paddingBytes != 0) {
            const PayloadView padding = co_await networking::receive(connection, paddingBytes);
            for (const uint8_t byte : padding) {
                if (byte != 0) {
                    throw ProtocolError("alignment padding is not zero");
                }
            }
        }
    }
    co_return response;
}

uint64_t featureSchemaFingerprint(const std::vector<FeatureTypeSchema>& types, int32_t numPartitions) {
    for (size_t index = 1; index < types.size(); ++index) {
        if (!(types[index - 1].key < types[index].key)) {
            throw std::invalid_argument("feature types must be strictly sorted by key");
        }
    }
    networking::Fnv1a64Hasher hash;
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

} // namespace gigl::distributed
