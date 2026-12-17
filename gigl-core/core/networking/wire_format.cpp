#include "networking/wire_format.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace gigl::networking {
namespace {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "int64 vectors are read in place as host integers");

// FNV-1a 64-bit parameters, as published by Fowler, Noll and Vo.
constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;
constexpr uint64_t kMinFrameBytes = 16;

DecodeResult ok() {
    return DecodeResult{DecodeStatus::Ok, {}};
}

DecodeResult protocolError(std::string message) {
    return DecodeResult{DecodeStatus::ProtocolError, std::move(message)};
}

bool isValidFeatureStoreMask(uint32_t storeMask) {
    return storeMask != 0 && (storeMask & ~kFeatureStoreMaskAll) == 0;
}

uint64_t saturatingAdd(uint64_t left, uint64_t right) {
    uint64_t sum = 0;
    return __builtin_add_overflow(left, right, &sum) ? UINT64_MAX : sum;
}

uint64_t saturatingMultiply(uint64_t left, uint64_t right) {
    uint64_t product = 0;
    return __builtin_mul_overflow(left, right, &product) ? UINT64_MAX : product;
}

// FlatBuffers 2.0.8's Verifier checks the alignment of a vector's 4-byte length, not of its 8-byte elements, so a
// hostile frame can place an int64 vector at 4 mod 8. Reading it in place would be undefined behavior. An empty
// vector has nothing to read (and the builder itself may leave it at 4 mod 8).
bool isAligned(const flatbuffers::Vector<int64_t>* vector) {
    return vector == nullptr || vector->size() == 0 ||
           reinterpret_cast<uintptr_t>(vector->data()) % alignof(int64_t) == 0;
}

flatbuffers::Offset<flatbuffers::Vector<int64_t>> createIds(flatbuffers::FlatBufferBuilder& builder,
                                                            const std::vector<int64_t>& ids) {
    return builder.CreateVector(ids.data(), ids.size());
}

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

flatbuffers::DetachedBuffer finishFrame(flatbuffers::FlatBufferBuilder& builder,
                                        uint64_t requestId,
                                        wire::Body type,
                                        flatbuffers::Offset<void> body) {
    // request_id is written even when it is 0, so every frame holds an 8-byte field and is padded to a multiple of 8.
    builder.ForceDefaults(true);
    wire::FrameBuilder frame(builder);
    frame.add_request_id(requestId);
    frame.add_body(body);
    frame.add_body_type(type);
    const flatbuffers::Offset<wire::Frame> root = frame.Finish();
    builder.ForceDefaults(false);
    builder.FinishSizePrefixed(root);
    if (builder.GetSize() % 8 != 0) {
        throw std::logic_error("a frame is not a multiple of 8 bytes");
    }
    return builder.Release();
}

flatbuffers::DetachedBuffer encodeHello(uint64_t requestId, const HelloMessage& hello, bool feature) {
    flatbuffers::FlatBufferBuilder builder(128);
    if (feature) {
        const auto body = wire::CreateFeatureHello(
            builder, hello.schemaFingerprint, hello.clientPartitionIndex, hello.clientProcessId);
        return finishFrame(builder, requestId, wire::Body::FeatureHello, body.Union());
    }
    const auto body =
        wire::CreateHello(builder, hello.schemaFingerprint, hello.clientPartitionIndex, hello.clientProcessId);
    return finishFrame(builder, requestId, wire::Body::Hello, body.Union());
}

flatbuffers::DetachedBuffer encodeHelloAck(uint64_t requestId, const HelloAckMessage& ack) {
    flatbuffers::FlatBufferBuilder builder(128);
    const auto body = wire::CreateHelloAck(builder, ack.serverPartitionIndex, ack.maxFrameBytes);
    return finishFrame(builder, requestId, wire::Body::HelloAck, body.Union());
}

flatbuffers::DetachedBuffer encodeNeighborRequest(uint64_t requestId,
                                                  bool withEdgeIds,
                                                  const std::vector<NeighborSubRequest>& subRequests) {
    uint64_t idCount = 0;
    for (const NeighborSubRequest& subRequest : subRequests) {
        idCount += subRequest.ids.size();
    }
    flatbuffers::FlatBufferBuilder builder(
        static_cast<size_t>(frameBytesBound(subRequests.size(), idCount * sizeof(int64_t))));
    std::vector<flatbuffers::Offset<wire::NeighborSubRequest>> entries;
    entries.reserve(subRequests.size());
    for (const NeighborSubRequest& subRequest : subRequests) {
        const auto ids = createIds(builder, subRequest.ids);
        entries.push_back(wire::CreateNeighborSubRequest(
            builder, subRequest.subRequestId, subRequest.edgeTypeId, subRequest.requestedNeighborsPerId, ids));
    }
    const auto body = wire::CreateNeighborRequest(builder, withEdgeIds, builder.CreateVector(entries));
    return finishFrame(builder, requestId, wire::Body::NeighborRequest, body.Union());
}

flatbuffers::DetachedBuffer encodeFeatureRequest(uint64_t requestId,
                                                 const std::vector<FeatureSubRequest>& subRequests) {
    uint64_t idCount = 0;
    for (const FeatureSubRequest& subRequest : subRequests) {
        idCount += subRequest.ids.size();
    }
    flatbuffers::FlatBufferBuilder builder(
        static_cast<size_t>(frameBytesBound(subRequests.size(), idCount * sizeof(int64_t))));
    std::vector<flatbuffers::Offset<wire::FeatureSubRequest>> entries;
    entries.reserve(subRequests.size());
    for (const FeatureSubRequest& subRequest : subRequests) {
        const auto ids = createIds(builder, subRequest.ids);
        entries.push_back(wire::CreateFeatureSubRequest(
            builder, subRequest.subRequestId, subRequest.featureTypeId, subRequest.storeMask, ids));
    }
    const auto body = wire::CreateFeatureRequest(builder, builder.CreateVector(entries));
    return finishFrame(builder, requestId, wire::Body::FeatureRequest, body.Union());
}

flatbuffers::DetachedBuffer encodeError(const ErrorMessage& error) {
    flatbuffers::FlatBufferBuilder builder(128 + error.message.size());
    const auto body = wire::CreateError(builder, error.errorCode, builder.CreateString(error.message));
    return finishFrame(builder, error.requestId, wire::Body::Error, body.Union());
}

flatbuffers::DetachedBuffer encodeGoodbye(uint64_t requestId) {
    flatbuffers::FlatBufferBuilder builder(64);
    const auto body = wire::CreateGoodbye(builder);
    return finishFrame(builder, requestId, wire::Body::Goodbye, body.Union());
}

uint64_t frameBytesBound(uint64_t entryCount, uint64_t arrayBytes) {
    return saturatingAdd(saturatingAdd(kFrameOverheadBytes, saturatingMultiply(entryCount, kEntryOverheadBytes)),
                         arrayBytes);
}

DecodeResult decodeFramePrefix(const uint8_t* prefix, uint64_t maxFrameBytes, uint64_t& frameBytes) {
    flatbuffers::uoffset_t size = 0;
    std::memcpy(&size, prefix, sizeof(size));
    frameBytes = kFramePrefixBytes + static_cast<uint64_t>(size);
    const uint64_t limit = std::min(maxFrameBytes, kMaxFrameBytes);
    if (frameBytes > limit) {
        return protocolError("a frame of " + std::to_string(frameBytes) + " bytes exceeds the frame limit of " +
                             std::to_string(limit) + " bytes");
    }
    if (frameBytes < kMinFrameBytes || frameBytes % 8 != 0) {
        return protocolError("a frame of " + std::to_string(frameBytes) +
                             " bytes is shorter than 16 bytes or not a multiple of 8");
    }
    return ok();
}

const wire::Frame* verifyFrame(const uint8_t* frame, size_t frameBytes, std::string& error) {
    if (reinterpret_cast<uintptr_t>(frame) % 8 != 0) {
        throw std::logic_error("verifyFrame needs an 8-byte-aligned frame");
    }
    flatbuffers::Verifier verifier(frame, frameBytes);
    if (!wire::VerifySizePrefixedFrameBuffer(verifier)) {
        error = "the frame does not verify";
        return nullptr;
    }
    const wire::Frame* root = wire::GetSizePrefixedFrame(frame);
    // The verifier accepts a union of an unknown type (a newer schema's member) and an absent body; neither is ours.
    if (root->body() == nullptr || root->body_type() == wire::Body::NONE || root->body_type() > wire::Body::MAX) {
        error = "the frame has no body or an unknown message type";
        return nullptr;
    }
    return root;
}

DecodeResult checkNeighborRequest(const wire::NeighborRequest& request) {
    if (request.sub_requests() == nullptr) {
        return ok();
    }
    for (const wire::NeighborSubRequest* subRequest : *request.sub_requests()) {
        if (subRequest == nullptr) {
            return protocolError("a neighbor request has an absent sub-request");
        }
        if (!isAligned(subRequest->ids())) {
            return protocolError("a misaligned id vector");
        }
    }
    return ok();
}

DecodeResult checkNeighborResponse(const wire::NeighborResponse& response) {
    if (response.sub_responses() == nullptr) {
        return ok();
    }
    for (const wire::NeighborSubResponse* subResponse : *response.sub_responses()) {
        if (subResponse == nullptr) {
            return protocolError("a neighbor response has an absent sub-response");
        }
        if (!isAligned(subResponse->counts()) || !isAligned(subResponse->neighbors()) ||
            !isAligned(subResponse->edge_ids())) {
            return protocolError("a misaligned int64 vector");
        }
        const size_t neighborCount = sizeOf(subResponse->neighbors());
        const size_t edgeIdCount = sizeOf(subResponse->edge_ids());
        if (subResponse->status() != 0) {
            if (sizeOf(subResponse->counts()) != 0 || neighborCount != 0 || edgeIdCount != 0) {
                return protocolError("a failed sub-response carries data");
            }
            continue;
        }
        uint64_t sum = 0;
        if (subResponse->counts() != nullptr) {
            for (const int64_t count : *subResponse->counts()) {
                if (count < 0) {
                    return protocolError("a negative neighbor count");
                }
                sum = saturatingAdd(sum, static_cast<uint64_t>(count));
            }
        }
        if (sum != neighborCount) {
            return protocolError("the neighbor counts do not sum to the neighbors");
        }
        if (edgeIdCount != (response.with_edge_ids() ? neighborCount : 0)) {
            return protocolError("the edge ids do not match the neighbors");
        }
    }
    return ok();
}

DecodeResult checkFeatureRequest(const wire::FeatureRequest& request) {
    if (sizeOf(request.sub_requests()) > kMaxFeatureSubRequestsPerFrame) {
        return protocolError("a feature request has more than " + std::to_string(kMaxFeatureSubRequestsPerFrame) +
                             " sub-requests");
    }
    if (request.sub_requests() == nullptr) {
        return ok();
    }
    for (const wire::FeatureSubRequest* subRequest : *request.sub_requests()) {
        if (subRequest == nullptr) {
            return protocolError("a feature request has an absent sub-request");
        }
        if (!isAligned(subRequest->ids())) {
            return protocolError("a misaligned id vector");
        }
        if (!isValidFeatureStoreMask(subRequest->store_mask())) {
            return protocolError("a feature sub-request has an invalid store mask");
        }
    }
    return ok();
}

DecodeResult checkFeatureResponse(const wire::FeatureResponse& response) {
    if (response.sub_responses() == nullptr) {
        return ok();
    }
    for (const wire::FeatureSubResponse* subResponse : *response.sub_responses()) {
        if (subResponse == nullptr) {
            return protocolError("a feature response has an absent sub-response");
        }
        if (!isValidFeatureStoreMask(subResponse->store_mask())) {
            return protocolError("a feature sub-response has an invalid store mask");
        }
        if (subResponse->status() != 0 &&
            (subResponse->row_count() != 0 || subResponse->row_bytes() != 0 || sizeOf(subResponse->rows()) != 0)) {
            return protocolError("a failed sub-response carries rows");
        }
        if (saturatingMultiply(subResponse->row_count(), subResponse->row_bytes()) != sizeOf(subResponse->rows())) {
            return protocolError("a sub-response's rows are not row_count x row_bytes bytes");
        }
    }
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
