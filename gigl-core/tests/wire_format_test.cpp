// Tests of what wire_format.h adds to the generated FlatBuffers code: the frame prefix limits, the aligned verify, the
// semantic checks, the size bounds and the fingerprints. Built torch-free under AddressSanitizer and UBSan.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "networking/wire_format.h"

namespace gigl::networking {
namespace {

constexpr uint64_t kTestLimit = 1ULL << 20;

// A copy of a frame in an exact-size, 8-byte-aligned heap block, so AddressSanitizer sees any read past the end.
class AlignedFrame {
public:
    AlignedFrame(const uint8_t* data, size_t bytes) : _bytes(bytes) {
        _block = static_cast<uint8_t*>(::operator new(bytes, std::align_val_t(8)));
        if (bytes > 0) {
            std::memcpy(_block, data, bytes);
        }
    }
    AlignedFrame(const AlignedFrame&) = delete;
    AlignedFrame& operator=(const AlignedFrame&) = delete;
    ~AlignedFrame() {
        ::operator delete(_block, std::align_val_t(8));
    }
    const uint8_t* data() const {
        return _block;
    }
    size_t bytes() const {
        return _bytes;
    }

private:
    uint8_t* _block;
    size_t _bytes;
};

std::vector<uint8_t> toBytes(const flatbuffers::DetachedBuffer& buffer) {
    return std::vector<uint8_t>(buffer.data(), buffer.data() + buffer.size());
}

// Reads the prefix, then verifies the frame; the bytes are the whole frame. Null if either step rejects it.
const wire::Frame* verifyBytes(const AlignedFrame& frame, std::string& error) {
    return verifyFrame(frame.data(), frame.bytes(), error);
}

// ---- Bodies the encoders do not offer (responses), built the way the server builds them. ----

struct NeighborSub {
    uint64_t subRequestId = 0;
    uint32_t status = 0;
    std::vector<int64_t> counts;
    std::vector<int64_t> neighbors;
    std::vector<int64_t> edgeIds; // absent on the wire when empty
};

struct FeatureSub {
    uint64_t subRequestId = 0;
    uint32_t status = 0;
    uint32_t storeMask = kFeatureStoreRaw;
    uint64_t rowCount = 0;
    uint64_t rowBytes = 0;
    std::vector<uint8_t> rows; // absent on the wire when empty
};

flatbuffers::Offset<wire::NeighborResponse> buildNeighborBody(flatbuffers::FlatBufferBuilder& builder,
                                                              bool withEdgeIds,
                                                              const std::vector<NeighborSub>& subs) {
    std::vector<flatbuffers::Offset<wire::NeighborSubResponse>> offsets;
    for (const NeighborSub& sub : subs) {
        const auto counts = sub.counts.empty() ? 0 : builder.CreateVector(sub.counts).o;
        const auto neighbors = sub.neighbors.empty() ? 0 : builder.CreateVector(sub.neighbors).o;
        const auto edgeIds = sub.edgeIds.empty() ? 0 : builder.CreateVector(sub.edgeIds).o;
        offsets.push_back(wire::CreateNeighborSubResponse(builder,
                                                          sub.subRequestId,
                                                          sub.status,
                                                          flatbuffers::Offset<flatbuffers::Vector<int64_t>>(counts),
                                                          flatbuffers::Offset<flatbuffers::Vector<int64_t>>(neighbors),
                                                          flatbuffers::Offset<flatbuffers::Vector<int64_t>>(edgeIds)));
    }
    return wire::CreateNeighborResponse(builder, withEdgeIds, builder.CreateVector(offsets));
}

flatbuffers::Offset<wire::FeatureResponse> buildFeatureBody(flatbuffers::FlatBufferBuilder& builder,
                                                            const std::vector<FeatureSub>& subs) {
    std::vector<flatbuffers::Offset<wire::FeatureSubResponse>> offsets;
    for (const FeatureSub& sub : subs) {
        const auto rows = sub.rows.empty() ? 0 : builder.CreateVector(sub.rows).o;
        offsets.push_back(wire::CreateFeatureSubResponse(builder,
                                                         sub.subRequestId,
                                                         sub.status,
                                                         sub.storeMask,
                                                         sub.rowCount,
                                                         sub.rowBytes,
                                                         flatbuffers::Offset<flatbuffers::Vector<uint8_t>>(rows)));
    }
    return wire::CreateFeatureResponse(builder, builder.CreateVector(offsets));
}

flatbuffers::DetachedBuffer encodeNeighborResponse(uint64_t requestId,
                                                   bool withEdgeIds,
                                                   const std::vector<NeighborSub>& subs) {
    flatbuffers::FlatBufferBuilder builder;
    const auto body = buildNeighborBody(builder, withEdgeIds, subs);
    return finishFrame(builder, requestId, wire::Body::NeighborResponse, body.Union());
}

flatbuffers::DetachedBuffer encodeFeatureResponse(uint64_t requestId, const std::vector<FeatureSub>& subs) {
    flatbuffers::FlatBufferBuilder builder;
    const auto body = buildFeatureBody(builder, subs);
    return finishFrame(builder, requestId, wire::Body::FeatureResponse, body.Union());
}

// Runs the check of the frame's body type; Ok for bodies with no semantic rule.
DecodeResult checkBody(const wire::Frame& frame) {
    switch (frame.body_type()) {
        case wire::Body::NeighborRequest:
            return checkNeighborRequest(*frame.body_as_NeighborRequest());
        case wire::Body::NeighborResponse:
            return checkNeighborResponse(*frame.body_as_NeighborResponse());
        case wire::Body::FeatureRequest:
            return checkFeatureRequest(*frame.body_as_FeatureRequest());
        case wire::Body::FeatureResponse:
            return checkFeatureResponse(*frame.body_as_FeatureResponse());
        default:
            return DecodeResult{DecodeStatus::Ok, {}};
    }
}

volatile uint64_t gWalkSink = 0;

// Counts verified vectors whose elements are not aligned to their size: flatbuffers 2.0.8's Verifier does not check
// the alignment of vector elements wider than 4 bytes, so a hostile frame can place an int64 vector at an offset that
// is 4 mod 8. Such elements are read with memcpy here so the walk itself stays defined.
uint64_t gMisalignedVectors = 0;

template<typename T>
uint64_t walkVector(const flatbuffers::Vector<T>* vector) {
    uint64_t sum = 0;
    if (vector == nullptr) {
        return sum;
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(vector->data());
    if (vector->size() > 0 && reinterpret_cast<uintptr_t>(bytes) % alignof(T) != 0) {
        ++gMisalignedVectors;
    }
    for (size_t index = 0; index < vector->size(); ++index) {
        T element;
        std::memcpy(&element, bytes + index * sizeof(T), sizeof(T));
        sum += static_cast<uint64_t>(element);
    }
    return sum;
}

// Reads every field and every vector element of a verified frame; under the sanitizers an unverified offset fails.
uint64_t walkFrame(const wire::Frame& frame) {
    uint64_t sum = frame.request_id();
    switch (frame.body_type()) {
        case wire::Body::Hello: {
            const auto* body = frame.body_as_Hello();
            sum += body->schema_fingerprint() + body->client_partition_index() + body->client_process_id();
            break;
        }
        case wire::Body::FeatureHello: {
            const auto* body = frame.body_as_FeatureHello();
            sum += body->schema_fingerprint() + body->client_partition_index() + body->client_process_id();
            break;
        }
        case wire::Body::HelloAck: {
            const auto* body = frame.body_as_HelloAck();
            sum += body->server_partition_index() + body->max_frame_bytes();
            break;
        }
        case wire::Body::NeighborRequest: {
            const auto* body = frame.body_as_NeighborRequest();
            sum += body->with_edge_ids();
            if (body->sub_requests() != nullptr) {
                for (const wire::NeighborSubRequest* sub : *body->sub_requests()) {
                    if (sub != nullptr) {
                        sum += sub->sub_request_id() + sub->edge_type_id() +
                               static_cast<uint64_t>(sub->requested_neighbors_per_id()) + walkVector(sub->ids());
                    }
                }
            }
            break;
        }
        case wire::Body::NeighborResponse: {
            const auto* body = frame.body_as_NeighborResponse();
            sum += body->with_edge_ids();
            if (body->sub_responses() != nullptr) {
                for (const wire::NeighborSubResponse* sub : *body->sub_responses()) {
                    if (sub != nullptr) {
                        sum += sub->sub_request_id() + sub->status() + walkVector(sub->counts()) +
                               walkVector(sub->neighbors()) + walkVector(sub->edge_ids());
                    }
                }
            }
            break;
        }
        case wire::Body::FeatureRequest: {
            const auto* body = frame.body_as_FeatureRequest();
            if (body->sub_requests() != nullptr) {
                for (const wire::FeatureSubRequest* sub : *body->sub_requests()) {
                    if (sub != nullptr) {
                        sum +=
                            sub->sub_request_id() + sub->feature_type_id() + sub->store_mask() + walkVector(sub->ids());
                    }
                }
            }
            break;
        }
        case wire::Body::FeatureResponse: {
            const auto* body = frame.body_as_FeatureResponse();
            if (body->sub_responses() != nullptr) {
                for (const wire::FeatureSubResponse* sub : *body->sub_responses()) {
                    if (sub != nullptr) {
                        sum += sub->sub_request_id() + sub->status() + sub->store_mask() + sub->row_count() +
                               sub->row_bytes() + walkVector(sub->rows());
                    }
                }
            }
            break;
        }
        case wire::Body::Error: {
            const auto* body = frame.body_as_Error();
            sum += body->error_code();
            if (body->message() != nullptr) {
                for (const char character : body->message()->str()) {
                    sum += static_cast<uint8_t>(character);
                }
            }
            break;
        }
        default:
            break;
    }
    gWalkSink = gWalkSink + sum;
    return sum;
}

// Asserts the frame's prefix is valid and its length a multiple of 8, and returns it verified in `aligned`.
const wire::Frame* verifiedRoot(const std::vector<uint8_t>& bytes, std::unique_ptr<AlignedFrame>& aligned) {
    EXPECT_EQ(bytes.size() % 8, 0u);
    uint64_t frameBytes = 0;
    const DecodeResult prefix = decodeFramePrefix(bytes.data(), kMaxFrameBytes, frameBytes);
    EXPECT_EQ(prefix.status, DecodeStatus::Ok) << prefix.errorMessage;
    EXPECT_EQ(frameBytes, bytes.size());
    aligned = std::make_unique<AlignedFrame>(bytes.data(), bytes.size());
    std::string error;
    const wire::Frame* root = verifyBytes(*aligned, error);
    EXPECT_NE(root, nullptr) << error;
    return root;
}

std::vector<NeighborSub> sampleNeighborSubs(bool withEdgeIds) {
    NeighborSub first{7, 0, {2, 0, 1}, {10, 11, 12}, {}};
    if (withEdgeIds) {
        first.edgeIds = {100, 101, 102};
    }
    NeighborSub failed{8, 3, {}, {}, {}};
    NeighborSub empty{9, 0, {}, {}, {}};
    return {first, failed, empty};
}

std::vector<FeatureSub> sampleFeatureSubs() {
    FeatureSub first{4, 0, kFeatureStoreRaw | kFeatureStorePacked, 3, 5, std::vector<uint8_t>(15, 0xAB)};
    FeatureSub failed{5, 2, kFeatureStoreRaw, 0, 0, {}};
    FeatureSub empty{6, 0, kFeatureStoreNodeLabels, 0, 8, {}};
    return {first, failed, empty};
}

std::vector<NeighborSubRequest> sampleNeighborSubRequests() {
    return {NeighborSubRequest{1, 0, 5, {1, 2, 3}}, NeighborSubRequest{2, 1, -1, {}}};
}

std::vector<FeatureSubRequest> sampleFeatureSubRequests() {
    return {FeatureSubRequest{1, 0, kFeatureStoreMaskAll, {9, 8, 7}}, FeatureSubRequest{2, 3, kFeatureStoreRaw, {}}};
}

// One valid frame of every body type.
std::vector<std::pair<std::string, std::vector<uint8_t>>> validFrames() {
    return {
        {"Hello", toBytes(encodeHello(11, HelloMessage{0x1122334455667788ULL, 3, 4242}))},
        {"FeatureHello", toBytes(encodeHello(12, HelloMessage{99, 1, 2}, /*feature=*/true))},
        {"HelloAck", toBytes(encodeHelloAck(13, HelloAckMessage{2, 1ULL << 30}))},
        {"NeighborRequest", toBytes(encodeNeighborRequest(14, true, sampleNeighborSubRequests()))},
        {"NeighborResponse", toBytes(encodeNeighborResponse(15, true, sampleNeighborSubs(true)))},
        {"FeatureRequest", toBytes(encodeFeatureRequest(16, sampleFeatureSubRequests()))},
        {"FeatureResponse", toBytes(encodeFeatureResponse(17, sampleFeatureSubs()))},
        {"Error", toBytes(encodeError(ErrorMessage{18, static_cast<uint32_t>(ErrorCode::Protocol), "bad frame"}))},
        {"Goodbye", toBytes(encodeGoodbye(19))},
    };
}

// ---- (a) Round trips. ----

TEST(WireFormat, EveryEncoderRoundTrips) {
    for (const uint64_t requestId : {uint64_t{0}, uint64_t{5}, std::numeric_limits<uint64_t>::max()}) {
        std::unique_ptr<AlignedFrame> aligned;

        for (const bool feature : {false, true}) {
            const HelloMessage hello{0x1122334455667788ULL, 3, 4242};
            const wire::Frame* root = verifiedRoot(toBytes(encodeHello(requestId, hello, feature)), aligned);
            ASSERT_NE(root, nullptr);
            EXPECT_EQ(root->request_id(), requestId);
            EXPECT_EQ(root->body_type(), feature ? wire::Body::FeatureHello : wire::Body::Hello);
            const uint64_t fingerprint = feature ? root->body_as_FeatureHello()->schema_fingerprint() :
                                                   root->body_as_Hello()->schema_fingerprint();
            const uint32_t partition = feature ? root->body_as_FeatureHello()->client_partition_index() :
                                                 root->body_as_Hello()->client_partition_index();
            const uint32_t process = feature ? root->body_as_FeatureHello()->client_process_id() :
                                               root->body_as_Hello()->client_process_id();
            EXPECT_EQ(fingerprint, hello.schemaFingerprint);
            EXPECT_EQ(partition, hello.clientPartitionIndex);
            EXPECT_EQ(process, hello.clientProcessId);
        }

        {
            const wire::Frame* root =
                verifiedRoot(toBytes(encodeHelloAck(requestId, HelloAckMessage{2, 1ULL << 40})), aligned);
            ASSERT_NE(root, nullptr);
            EXPECT_EQ(root->request_id(), requestId);
            ASSERT_EQ(root->body_type(), wire::Body::HelloAck);
            EXPECT_EQ(root->body_as_HelloAck()->server_partition_index(), 2u);
            EXPECT_EQ(root->body_as_HelloAck()->max_frame_bytes(), 1ULL << 40);
        }

        for (const bool withEdgeIds : {false, true}) {
            const std::vector<NeighborSubRequest> subRequests = sampleNeighborSubRequests();
            const wire::Frame* root =
                verifiedRoot(toBytes(encodeNeighborRequest(requestId, withEdgeIds, subRequests)), aligned);
            ASSERT_NE(root, nullptr);
            EXPECT_EQ(root->request_id(), requestId);
            ASSERT_EQ(root->body_type(), wire::Body::NeighborRequest);
            const wire::NeighborRequest& body = *root->body_as_NeighborRequest();
            EXPECT_EQ(checkNeighborRequest(body).status, DecodeStatus::Ok);
            EXPECT_EQ(body.with_edge_ids(), withEdgeIds);
            ASSERT_EQ(sizeOf(body.sub_requests()), subRequests.size());
            for (size_t index = 0; index < subRequests.size(); ++index) {
                const wire::NeighborSubRequest& sub = *body.sub_requests()->Get(index);
                EXPECT_EQ(sub.sub_request_id(), subRequests[index].subRequestId);
                EXPECT_EQ(sub.edge_type_id(), subRequests[index].edgeTypeId);
                EXPECT_EQ(sub.requested_neighbors_per_id(), subRequests[index].requestedNeighborsPerId);
                ASSERT_EQ(sizeOf(sub.ids()), subRequests[index].ids.size());
                for (size_t id = 0; id < subRequests[index].ids.size(); ++id) {
                    EXPECT_EQ(sub.ids()->Get(id), subRequests[index].ids[id]);
                }
            }
        }

        for (const bool withEdgeIds : {false, true}) {
            const std::vector<NeighborSub> subs = sampleNeighborSubs(withEdgeIds);
            const wire::Frame* root =
                verifiedRoot(toBytes(encodeNeighborResponse(requestId, withEdgeIds, subs)), aligned);
            ASSERT_NE(root, nullptr);
            EXPECT_EQ(root->request_id(), requestId);
            ASSERT_EQ(root->body_type(), wire::Body::NeighborResponse);
            const wire::NeighborResponse& body = *root->body_as_NeighborResponse();
            EXPECT_EQ(checkNeighborResponse(body).status, DecodeStatus::Ok);
            EXPECT_EQ(body.with_edge_ids(), withEdgeIds);
            ASSERT_EQ(sizeOf(body.sub_responses()), subs.size());
            for (size_t index = 0; index < subs.size(); ++index) {
                const wire::NeighborSubResponse& sub = *body.sub_responses()->Get(index);
                EXPECT_EQ(sub.sub_request_id(), subs[index].subRequestId);
                EXPECT_EQ(sub.status(), subs[index].status);
                ASSERT_EQ(sizeOf(sub.counts()), subs[index].counts.size());
                ASSERT_EQ(sizeOf(sub.neighbors()), subs[index].neighbors.size());
                ASSERT_EQ(sizeOf(sub.edge_ids()), subs[index].edgeIds.size());
                for (size_t i = 0; i < subs[index].counts.size(); ++i) {
                    EXPECT_EQ(sub.counts()->Get(i), subs[index].counts[i]);
                }
                for (size_t i = 0; i < subs[index].neighbors.size(); ++i) {
                    EXPECT_EQ(sub.neighbors()->Get(i), subs[index].neighbors[i]);
                }
                for (size_t i = 0; i < subs[index].edgeIds.size(); ++i) {
                    EXPECT_EQ(sub.edge_ids()->Get(i), subs[index].edgeIds[i]);
                }
            }
        }

        {
            const std::vector<FeatureSubRequest> subRequests = sampleFeatureSubRequests();
            const wire::Frame* root = verifiedRoot(toBytes(encodeFeatureRequest(requestId, subRequests)), aligned);
            ASSERT_NE(root, nullptr);
            EXPECT_EQ(root->request_id(), requestId);
            ASSERT_EQ(root->body_type(), wire::Body::FeatureRequest);
            const wire::FeatureRequest& body = *root->body_as_FeatureRequest();
            EXPECT_EQ(checkFeatureRequest(body).status, DecodeStatus::Ok);
            ASSERT_EQ(sizeOf(body.sub_requests()), subRequests.size());
            for (size_t index = 0; index < subRequests.size(); ++index) {
                const wire::FeatureSubRequest& sub = *body.sub_requests()->Get(index);
                EXPECT_EQ(sub.sub_request_id(), subRequests[index].subRequestId);
                EXPECT_EQ(sub.feature_type_id(), subRequests[index].featureTypeId);
                EXPECT_EQ(sub.store_mask(), subRequests[index].storeMask);
                ASSERT_EQ(sizeOf(sub.ids()), subRequests[index].ids.size());
                for (size_t id = 0; id < subRequests[index].ids.size(); ++id) {
                    EXPECT_EQ(sub.ids()->Get(id), subRequests[index].ids[id]);
                }
            }
        }

        {
            const std::vector<FeatureSub> subs = sampleFeatureSubs();
            const wire::Frame* root = verifiedRoot(toBytes(encodeFeatureResponse(requestId, subs)), aligned);
            ASSERT_NE(root, nullptr);
            EXPECT_EQ(root->request_id(), requestId);
            ASSERT_EQ(root->body_type(), wire::Body::FeatureResponse);
            const wire::FeatureResponse& body = *root->body_as_FeatureResponse();
            EXPECT_EQ(checkFeatureResponse(body).status, DecodeStatus::Ok);
            ASSERT_EQ(sizeOf(body.sub_responses()), subs.size());
            for (size_t index = 0; index < subs.size(); ++index) {
                const wire::FeatureSubResponse& sub = *body.sub_responses()->Get(index);
                EXPECT_EQ(sub.sub_request_id(), subs[index].subRequestId);
                EXPECT_EQ(sub.status(), subs[index].status);
                EXPECT_EQ(sub.store_mask(), subs[index].storeMask);
                EXPECT_EQ(sub.row_count(), subs[index].rowCount);
                EXPECT_EQ(sub.row_bytes(), subs[index].rowBytes);
                ASSERT_EQ(sizeOf(sub.rows()), subs[index].rows.size());
                for (size_t i = 0; i < subs[index].rows.size(); ++i) {
                    EXPECT_EQ(sub.rows()->Get(i), subs[index].rows[i]);
                }
            }
        }

        for (const std::string& message : {std::string(), std::string("lookup failed"), std::string(1000, 'x')}) {
            const ErrorMessage error{requestId, static_cast<uint32_t>(ErrorCode::LookupFailed), message};
            const wire::Frame* root = verifiedRoot(toBytes(encodeError(error)), aligned);
            ASSERT_NE(root, nullptr);
            EXPECT_EQ(root->request_id(), requestId);
            ASSERT_EQ(root->body_type(), wire::Body::Error);
            EXPECT_EQ(root->body_as_Error()->error_code(), error.errorCode);
            ASSERT_NE(root->body_as_Error()->message(), nullptr);
            EXPECT_EQ(root->body_as_Error()->message()->str(), message);
        }

        {
            const wire::Frame* root = verifiedRoot(toBytes(encodeGoodbye(requestId)), aligned);
            ASSERT_NE(root, nullptr);
            EXPECT_EQ(root->request_id(), requestId);
            EXPECT_EQ(root->body_type(), wire::Body::Goodbye);
        }
    }
}

TEST(WireFormat, EmptyRequestsAndResponsesRoundTrip) {
    std::unique_ptr<AlignedFrame> aligned;
    const wire::Frame* root = verifiedRoot(toBytes(encodeNeighborRequest(0, false, {})), aligned);
    ASSERT_NE(root, nullptr);
    EXPECT_EQ(sizeOf(root->body_as_NeighborRequest()->sub_requests()), 0u);
    root = verifiedRoot(toBytes(encodeFeatureRequest(0, {})), aligned);
    ASSERT_NE(root, nullptr);
    EXPECT_EQ(sizeOf(root->body_as_FeatureRequest()->sub_requests()), 0u);
    root = verifiedRoot(toBytes(encodeNeighborResponse(0, false, {})), aligned);
    ASSERT_NE(root, nullptr);
    root = verifiedRoot(toBytes(encodeFeatureResponse(0, {})), aligned);
    ASSERT_NE(root, nullptr);
}

// ---- (b) Lengths and size bounds. ----

TEST(WireFormat, FrameLengthsAreMultiplesOfEightAndWithinTheBound) {
    std::mt19937_64 random(20261217);
    const auto checkOne = [](const flatbuffers::DetachedBuffer& frame, uint64_t entryCount, uint64_t arrayBytes) {
        EXPECT_EQ(frame.size() % 8, 0u);
        EXPECT_LE(frame.size(), frameBytesBound(entryCount, arrayBytes))
            << entryCount << " entries, " << arrayBytes << " array bytes";
    };

    for (int round = 0; round < 25; ++round) {
        const uint64_t entryCount = round < 4 ? static_cast<uint64_t>(round) : random() % 301;

        std::vector<NeighborSubRequest> neighborRequests;
        std::vector<FeatureSubRequest> featureRequests;
        std::vector<NeighborSub> neighborSubs;
        uint64_t idCount = 0;
        uint64_t responseArrayBytes = 0;
        const bool withEdgeIds = random() % 2 == 0;
        for (uint64_t entry = 0; entry < entryCount; ++entry) {
            const uint64_t ids = random() % 5001;
            idCount += ids;
            NeighborSubRequest neighborRequest{entry, static_cast<uint32_t>(random()), 5, {}};
            FeatureSubRequest featureRequest{entry, static_cast<uint32_t>(random()), kFeatureStoreMaskAll, {}};
            NeighborSub neighborSub;
            neighborSub.subRequestId = entry;
            for (uint64_t id = 0; id < ids; ++id) {
                neighborRequest.ids.push_back(static_cast<int64_t>(random()));
                featureRequest.ids.push_back(static_cast<int64_t>(random()));
                const auto count = static_cast<int64_t>(random() % 4);
                neighborSub.counts.push_back(count);
                for (int64_t neighbor = 0; neighbor < count; ++neighbor) {
                    neighborSub.neighbors.push_back(static_cast<int64_t>(random()));
                    if (withEdgeIds) {
                        neighborSub.edgeIds.push_back(static_cast<int64_t>(random()));
                    }
                }
            }
            responseArrayBytes += sizeof(int64_t) * (neighborSub.counts.size() + neighborSub.neighbors.size() +
                                                     neighborSub.edgeIds.size());
            neighborRequests.push_back(std::move(neighborRequest));
            featureRequests.push_back(std::move(featureRequest));
            neighborSubs.push_back(std::move(neighborSub));
        }
        checkOne(encodeNeighborRequest(random(), withEdgeIds, neighborRequests), entryCount, idCount * sizeof(int64_t));
        checkOne(encodeFeatureRequest(random(), featureRequests), entryCount, idCount * sizeof(int64_t));
        checkOne(encodeNeighborResponse(random(), withEdgeIds, neighborSubs), entryCount, responseArrayBytes);

        // A feature response built like the server's gatherFrame: uninitialized row vectors in a sized builder.
        constexpr uint64_t kRowByteBudget = 16ULL << 20;
        uint64_t rowByteTotal = 0;
        std::vector<std::pair<uint64_t, uint64_t>> shapes; // rowCount, rowBytes
        for (uint64_t entry = 0; entry < entryCount; ++entry) {
            const uint64_t rowCount = random() % 2001;
            const uint64_t rowBytes = 1 + random() % 6000;
            const bool fits = rowByteTotal + rowCount * rowBytes <= kRowByteBudget;
            shapes.emplace_back(fits ? rowCount : 0, rowBytes);
            rowByteTotal += fits ? rowCount * rowBytes : 0;
        }
        flatbuffers::FlatBufferBuilder builder(static_cast<size_t>(frameBytesBound(entryCount, rowByteTotal)));
        std::vector<flatbuffers::Offset<wire::FeatureSubResponse>> offsets;
        for (uint64_t entry = 0; entry < entryCount; ++entry) {
            uint8_t* rows = nullptr;
            const auto rowVector =
                builder.CreateUninitializedVector<uint8_t>(shapes[entry].first * shapes[entry].second, &rows);
            if (shapes[entry].first * shapes[entry].second > 0) {
                std::memset(rows, 0x5A, shapes[entry].first * shapes[entry].second);
            }
            offsets.push_back(wire::CreateFeatureSubResponse(
                builder, entry, 0, kFeatureStoreRaw, shapes[entry].first, shapes[entry].second, rowVector));
        }
        const auto body = wire::CreateFeatureResponse(builder, builder.CreateVector(offsets));
        const flatbuffers::DetachedBuffer frame =
            finishFrame(builder, random(), wire::Body::FeatureResponse, body.Union());
        checkOne(frame, entryCount, rowByteTotal);
        const std::vector<uint8_t> bytes = toBytes(frame);
        std::unique_ptr<AlignedFrame> aligned;
        const wire::Frame* root = verifiedRoot(bytes, aligned);
        ASSERT_NE(root, nullptr);
        EXPECT_EQ(checkBody(*root).status, DecodeStatus::Ok);
    }
}

TEST(WireFormat, FrameBytesBoundSaturates) {
    EXPECT_EQ(frameBytesBound(0, 0), kFrameOverheadBytes);
    EXPECT_EQ(frameBytesBound(2, 10), kFrameOverheadBytes + 2 * kEntryOverheadBytes + 10);
    EXPECT_EQ(frameBytesBound(std::numeric_limits<uint64_t>::max(), 1), std::numeric_limits<uint64_t>::max());
    EXPECT_EQ(frameBytesBound(1, std::numeric_limits<uint64_t>::max()), std::numeric_limits<uint64_t>::max());
}

// ---- (c) Prefix limits. ----

DecodeResult decodePrefixOf(uint32_t sizeField, uint64_t limit, uint64_t& frameBytes) {
    uint8_t prefix[kFramePrefixBytes];
    std::memcpy(prefix, &sizeField, sizeof(sizeField));
    return decodeFramePrefix(prefix, limit, frameBytes);
}

TEST(WireFormat, DecodeFramePrefixAppliesTheLimits) {
    uint64_t frameBytes = 0;
    // The whole frame (size field + 4) is what is limited.
    EXPECT_EQ(decodePrefixOf(12, kTestLimit, frameBytes).status, DecodeStatus::Ok);
    EXPECT_EQ(frameBytes, 16u);
    EXPECT_EQ(decodePrefixOf(20, kTestLimit, frameBytes).status, DecodeStatus::Ok);
    EXPECT_EQ(frameBytes, 24u);
    for (const uint32_t tooShort : {0u, 4u, 8u}) { // 4, 8, 12 bytes
        EXPECT_EQ(decodePrefixOf(tooShort, kTestLimit, frameBytes).status, DecodeStatus::ProtocolError) << tooShort;
    }
    for (const uint32_t notMultipleOfEight : {13u, 14u, 15u, 16u, 17u, 19u, 21u, 1000u}) {
        EXPECT_EQ(decodePrefixOf(notMultipleOfEight, kTestLimit, frameBytes).status, DecodeStatus::ProtocolError)
            << notMultipleOfEight;
    }
    // Exactly the limit passes, one step over (a multiple of 8 again) does not.
    EXPECT_EQ(decodePrefixOf(static_cast<uint32_t>(kTestLimit - 4), kTestLimit, frameBytes).status, DecodeStatus::Ok);
    EXPECT_EQ(decodePrefixOf(static_cast<uint32_t>(kTestLimit + 4), kTestLimit, frameBytes).status,
              DecodeStatus::ProtocolError);
    EXPECT_EQ(decodePrefixOf(0xFFFFFFFFu, kTestLimit, frameBytes).status, DecodeStatus::ProtocolError);
    // The format's own limit applies even when the configured one is higher.
    const auto largest = static_cast<uint32_t>(kMaxFrameBytes - kFramePrefixBytes);
    EXPECT_EQ(decodePrefixOf(largest, std::numeric_limits<uint64_t>::max(), frameBytes).status, DecodeStatus::Ok);
    EXPECT_EQ(frameBytes, kMaxFrameBytes);
    EXPECT_EQ(decodePrefixOf(largest + 8, std::numeric_limits<uint64_t>::max(), frameBytes).status,
              DecodeStatus::ProtocolError);
    EXPECT_EQ(decodePrefixOf(0xFFFFFFFBu, std::numeric_limits<uint64_t>::max(), frameBytes).status,
              DecodeStatus::ProtocolError);
    EXPECT_EQ(decodePrefixOf(largest, kMaxFrameBytes - 8, frameBytes).status, DecodeStatus::ProtocolError);
}

// ---- (d) verifyFrame. ----

// Where the Frame table's vtable slot of a field (0 request_id, 1 body_type, 2 body) lives in a frame's bytes.
size_t frameSlotPosition(const std::vector<uint8_t>& frame, size_t fieldIndex) {
    uint32_t rootOffset = 0;
    std::memcpy(&rootOffset, frame.data() + kFramePrefixBytes, sizeof(rootOffset));
    const size_t tablePosition = kFramePrefixBytes + rootOffset;
    int32_t vtableDistance = 0;
    std::memcpy(&vtableDistance, frame.data() + tablePosition, sizeof(vtableDistance));
    return tablePosition - vtableDistance + 4 + 2 * fieldIndex;
}

size_t frameTablePosition(const std::vector<uint8_t>& frame) {
    uint32_t rootOffset = 0;
    std::memcpy(&rootOffset, frame.data() + kFramePrefixBytes, sizeof(rootOffset));
    return kFramePrefixBytes + rootOffset;
}

bool verifies(const std::vector<uint8_t>& bytes) {
    const AlignedFrame aligned(bytes.data(), bytes.size());
    std::string error;
    return verifyFrame(aligned.data(), aligned.bytes(), error) != nullptr;
}

TEST(WireFormat, VerifyFrameRejectsTruncatedFramesAndWrongPrefixes) {
    for (const auto& [name, frame] : validFrames()) {
        ASSERT_TRUE(verifies(frame)) << name;
        for (size_t length = 0; length < frame.size(); ++length) {
            const std::vector<uint8_t> truncated(frame.begin(), frame.begin() + length);
            EXPECT_FALSE(verifies(truncated)) << name << " truncated to " << length;
        }
        const uint32_t correct = static_cast<uint32_t>(frame.size() - kFramePrefixBytes);
        for (const uint32_t wrong : {0u, correct - 8, correct + 8, correct + 1, 0xFFFFFFFFu}) {
            std::vector<uint8_t> changed = frame;
            std::memcpy(changed.data(), &wrong, sizeof(wrong));
            EXPECT_FALSE(verifies(changed)) << name << " prefix " << wrong;
        }
    }
}

TEST(WireFormat, VerifyFrameRejectsAnAbsentBodyAndAnUnknownType) {
    const std::vector<uint8_t> frame = toBytes(encodeNeighborRequest(1, false, sampleNeighborSubRequests()));
    ASSERT_TRUE(verifies(frame));

    std::vector<uint8_t> noBody = frame; // the required body offset is missing
    const size_t bodySlot = frameSlotPosition(noBody, 2);
    noBody[bodySlot] = 0;
    noBody[bodySlot + 1] = 0;
    EXPECT_FALSE(verifies(noBody));

    std::vector<uint8_t> noType = frame; // body_type NONE with a body present
    noType[frameTablePosition(noType) + noType[frameSlotPosition(noType, 1)]] = 0;
    EXPECT_FALSE(verifies(noType));

    for (const uint8_t unknownType :
         {static_cast<uint8_t>(static_cast<uint8_t>(wire::Body::MAX) + 1), uint8_t{200}, uint8_t{255}}) {
        std::vector<uint8_t> unknown = frame; // the flatbuffers verifier lets a type from a newer schema through
        unknown[frameTablePosition(unknown) + unknown[frameSlotPosition(unknown, 1)]] = unknownType;
        EXPECT_FALSE(verifies(unknown)) << static_cast<int>(unknownType);
    }
}

TEST(WireFormat, VerifyFrameRejectsGarbage) {
    std::mt19937_64 random(7);
    for (int round = 0; round < 2000; ++round) {
        std::vector<uint8_t> bytes((1 + random() % 64) * 8);
        for (uint8_t& byte : bytes) {
            byte = static_cast<uint8_t>(random());
        }
        const auto size = static_cast<uint32_t>(bytes.size() - kFramePrefixBytes);
        std::memcpy(bytes.data(), &size, sizeof(size));
        const AlignedFrame aligned(bytes.data(), bytes.size());
        std::string error;
        const wire::Frame* root = verifyFrame(aligned.data(), aligned.bytes(), error);
        if (root != nullptr) {
            walkFrame(*root);
        }
    }
}

TEST(WireFormat, VerifyFrameRefusesAMisalignedFrame) {
    const std::vector<uint8_t> frame = toBytes(encodeGoodbye(1));
    const AlignedFrame aligned(frame.data(), frame.size());
    std::vector<uint8_t> shifted(frame.size() + 8);
    std::memcpy(shifted.data() + 1, frame.data(), frame.size());
    const AlignedFrame block(shifted.data(), shifted.size());
    std::string error;
    EXPECT_THROW(verifyFrame(block.data() + 1, frame.size(), error), std::logic_error);
}

std::vector<uint8_t> mutate(const std::vector<uint8_t>& frame, std::mt19937_64& random) {
    std::vector<uint8_t> changed = frame;
    switch (random() % 6) {
        case 0:
            changed[random() % changed.size()] ^= static_cast<uint8_t>(1U << (random() % 8));
            break;
        case 1:
            changed[random() % changed.size()] = static_cast<uint8_t>(random());
            break;
        case 2: { // an aligned 8 bytes: random, all ones, zero or small
            const size_t offset = (random() % (changed.size() / 8)) * 8;
            const uint64_t choices[] = {random(), ~uint64_t{0}, 0, random() % 64};
            const uint64_t value = choices[random() % 4];
            std::memcpy(changed.data() + offset, &value, sizeof(value));
            break;
        }
        case 3: { // an aligned 4 bytes holding a plausible offset
            const size_t offset = (random() % (changed.size() / 4)) * 4;
            const auto value = static_cast<uint32_t>(random() % (changed.size() + 16));
            std::memcpy(changed.data() + offset, &value, sizeof(value));
            break;
        }
        case 4: // truncate, keep the old prefix
            changed.resize((random() % (changed.size() / 8)) * 8);
            break;
        default: { // truncate and write a consistent prefix
            changed.resize(8 + (random() % (changed.size() / 8)) * 8);
            if (changed.size() >= kFramePrefixBytes) {
                const auto size = static_cast<uint32_t>(changed.size() - kFramePrefixBytes);
                std::memcpy(changed.data(), &size, sizeof(size));
            }
            break;
        }
    }
    return changed;
}

TEST(WireFormat, FuzzedFramesAreRejectedOrWalkSafely) {
    constexpr int kMutationsPerType = 20000;
    std::mt19937_64 random(0xF1A7B0FFULL);
    for (const auto& [name, frame] : validFrames()) {
        int rejectedByVerify = 0;
        int rejectedByCheck = 0;
        int accepted = 0;
        for (int round = 0; round < kMutationsPerType; ++round) {
            const std::vector<uint8_t> changed = mutate(frame, random);
            const AlignedFrame aligned(changed.data(), changed.size());
            std::string error;
            const wire::Frame* root = verifyFrame(aligned.data(), aligned.bytes(), error);
            if (root == nullptr) {
                ++rejectedByVerify;
                continue;
            }
            const uint64_t misalignedBefore = gMisalignedVectors;
            walkFrame(*root); // fully readable whatever the check says
            if (checkBody(*root).status != DecodeStatus::Ok) {
                ++rejectedByCheck;
            } else {
                ++accepted;
                // The checks reject the misaligned int64 vectors the 2.0.8 Verifier lets through.
                EXPECT_EQ(gMisalignedVectors, misalignedBefore) << name << " accepted a misaligned vector";
            }
        }
        std::cout << "fuzz " << name << ": " << kMutationsPerType << " mutations, rejected by verify "
                  << rejectedByVerify << ", by check " << rejectedByCheck << ", accepted " << accepted
                  << ", verified with a misaligned vector so far " << gMisalignedVectors << "\n";
        EXPECT_GT(rejectedByVerify, 0) << name;
        EXPECT_GT(accepted, 0) << name;
    }
}

// ---- (e) Semantic checks. ----

// Builds a response body alone and returns it as a root, so a check can run on a shape the encoders never write.
class BodyHolder {
public:
    const wire::NeighborResponse& neighbor(bool withEdgeIds, const std::vector<NeighborSub>& subs) {
        _builder.Finish(buildNeighborBody(_builder, withEdgeIds, subs));
        return *flatbuffers::GetRoot<wire::NeighborResponse>(_builder.GetBufferPointer());
    }
    const wire::FeatureResponse& feature(const std::vector<FeatureSub>& subs) {
        _builder.Finish(buildFeatureBody(_builder, subs));
        return *flatbuffers::GetRoot<wire::FeatureResponse>(_builder.GetBufferPointer());
    }
    const wire::FeatureRequest& featureRequest(uint64_t subRequestCount, uint32_t storeMask) {
        const auto sub = wire::CreateFeatureSubRequest(_builder, 1, 0, storeMask, 0);
        const std::vector<flatbuffers::Offset<wire::FeatureSubRequest>> subs(subRequestCount, sub);
        _builder.Finish(wire::CreateFeatureRequest(_builder, _builder.CreateVector(subs)));
        return *flatbuffers::GetRoot<wire::FeatureRequest>(_builder.GetBufferPointer());
    }

private:
    flatbuffers::FlatBufferBuilder _builder;
};

bool neighborResponseOk(bool withEdgeIds, const std::vector<NeighborSub>& subs) {
    BodyHolder holder;
    return checkNeighborResponse(holder.neighbor(withEdgeIds, subs)).status == DecodeStatus::Ok;
}

bool featureResponseOk(const std::vector<FeatureSub>& subs) {
    BodyHolder holder;
    return checkFeatureResponse(holder.feature(subs)).status == DecodeStatus::Ok;
}

TEST(WireFormat, CheckNeighborResponseRejectsSemanticViolations) {
    EXPECT_TRUE(neighborResponseOk(true, {NeighborSub{1, 0, {1, 2}, {5, 6, 7}, {1, 2, 3}}}));
    EXPECT_TRUE(neighborResponseOk(false, {NeighborSub{1, 0, {1, 2}, {5, 6, 7}, {}}}));
    EXPECT_TRUE(neighborResponseOk(true, {NeighborSub{1, 4, {}, {}, {}}}));
    // The counts do not sum to the neighbors.
    EXPECT_FALSE(neighborResponseOk(false, {NeighborSub{1, 0, {1, 2}, {5, 6}, {}}}));
    EXPECT_FALSE(neighborResponseOk(false, {NeighborSub{1, 0, {1, 1}, {5, 6, 7}, {}}}));
    EXPECT_FALSE(neighborResponseOk(false, {NeighborSub{1, 0, {}, {5}, {}}}));
    // A negative count, also one that cancels another.
    EXPECT_FALSE(neighborResponseOk(false, {NeighborSub{1, 0, {-1, 2}, {5}, {}}}));
    EXPECT_FALSE(neighborResponseOk(false, {NeighborSub{1, 0, {-1, 1}, {}, {}}}));
    EXPECT_FALSE(neighborResponseOk(false, {NeighborSub{1, 0, {std::numeric_limits<int64_t>::min()}, {}, {}}}));
    // A failed sub-response with data.
    EXPECT_FALSE(neighborResponseOk(false, {NeighborSub{1, 3, {1}, {}, {}}}));
    EXPECT_FALSE(neighborResponseOk(false, {NeighborSub{1, 3, {}, {5}, {}}}));
    EXPECT_FALSE(neighborResponseOk(true, {NeighborSub{1, 3, {}, {}, {9}}}));
    // Edge ids not matching.
    EXPECT_FALSE(neighborResponseOk(true, {NeighborSub{1, 0, {1}, {5}, {}}}));
    EXPECT_FALSE(neighborResponseOk(true, {NeighborSub{1, 0, {2}, {5, 6}, {1}}}));
    EXPECT_FALSE(neighborResponseOk(false, {NeighborSub{1, 0, {1}, {5}, {1}}}));
    // One bad sub-response among good ones.
    EXPECT_FALSE(neighborResponseOk(false, {NeighborSub{1, 0, {1}, {5}, {}}, NeighborSub{2, 0, {1}, {}, {}}}));
}

TEST(WireFormat, CheckFeatureResponseRejectsSemanticViolations) {
    const std::vector<uint8_t> sixBytes(6, 1);
    EXPECT_TRUE(featureResponseOk({FeatureSub{1, 0, kFeatureStoreRaw, 2, 3, sixBytes}}));
    EXPECT_TRUE(featureResponseOk({FeatureSub{1, 0, kFeatureStoreMaskAll, 0, 8, {}}}));
    EXPECT_TRUE(featureResponseOk({FeatureSub{1, 5, kFeatureStoreRaw, 0, 0, {}}}));
    // A bad store mask.
    for (const uint32_t badMask : {0u, 8u, 0x10u, 0xFFu, 0x80000000u, kFeatureStoreRaw | 8u}) {
        EXPECT_FALSE(featureResponseOk({FeatureSub{1, 0, badMask, 2, 3, sixBytes}})) << badMask;
    }
    // Rows that are not row_count x row_bytes.
    EXPECT_FALSE(featureResponseOk({FeatureSub{1, 0, kFeatureStoreRaw, 2, 4, sixBytes}}));
    EXPECT_FALSE(featureResponseOk({FeatureSub{1, 0, kFeatureStoreRaw, 1, 3, sixBytes}}));
    EXPECT_FALSE(featureResponseOk({FeatureSub{1, 0, kFeatureStoreRaw, 2, 3, {}}}));
    EXPECT_FALSE(featureResponseOk({FeatureSub{1, 0, kFeatureStoreRaw, 0, 8, sixBytes}}));
    // row_count x row_bytes wrapping around to the rows' size.
    EXPECT_FALSE(featureResponseOk({FeatureSub{1, 0, kFeatureStoreRaw, 1ULL << 63, 2, {}}}));
    EXPECT_FALSE(featureResponseOk({FeatureSub{1, 0, kFeatureStoreRaw, 1ULL << 32, 1ULL << 32, {}}}));
    EXPECT_FALSE(featureResponseOk({FeatureSub{1,
                                               0,
                                               kFeatureStoreRaw,
                                               std::numeric_limits<uint64_t>::max(),
                                               std::numeric_limits<uint64_t>::max(),
                                               sixBytes}}));
    // A failed sub-response with rows or sizes.
    EXPECT_FALSE(featureResponseOk({FeatureSub{1, 5, kFeatureStoreRaw, 0, 0, sixBytes}}));
    EXPECT_FALSE(featureResponseOk({FeatureSub{1, 5, kFeatureStoreRaw, 2, 3, {}}}));
    EXPECT_FALSE(featureResponseOk({FeatureSub{1, 5, kFeatureStoreRaw, 0, 3, {}}}));
}

TEST(WireFormat, CheckFeatureRequestRejectsSemanticViolations) {
    {
        BodyHolder holder;
        EXPECT_EQ(checkFeatureRequest(holder.featureRequest(3, kFeatureStoreMaskAll)).status, DecodeStatus::Ok);
    }
    {
        BodyHolder holder;
        EXPECT_EQ(checkFeatureRequest(holder.featureRequest(kMaxFeatureSubRequestsPerFrame, kFeatureStoreRaw)).status,
                  DecodeStatus::Ok);
    }
    {
        BodyHolder holder;
        EXPECT_EQ(
            checkFeatureRequest(holder.featureRequest(kMaxFeatureSubRequestsPerFrame + 1, kFeatureStoreRaw)).status,
            DecodeStatus::ProtocolError);
    }
    for (const uint32_t badMask : {0u, 8u, 0xFFu, 0xFFFFFFFFu}) {
        BodyHolder holder;
        EXPECT_EQ(checkFeatureRequest(holder.featureRequest(2, badMask)).status, DecodeStatus::ProtocolError)
            << badMask;
    }
}

// ---- (f) Fingerprints. ----

TEST(WireFormat, SchemaFingerprintDependsOnOrderDirectionAndPartitions) {
    const std::vector<std::string> keys = {"a__to__b", "b__to__c"};
    const uint64_t base = schemaFingerprint(keys, "out", /*numPartitions=*/2);
    EXPECT_EQ(base, schemaFingerprint(keys, "out", /*numPartitions=*/2));
    EXPECT_NE(base, schemaFingerprint({"b__to__c", "a__to__b"}, "out", /*numPartitions=*/2));
    EXPECT_NE(base, schemaFingerprint({"a__to__b", "b__to__d"}, "out", /*numPartitions=*/2));
    EXPECT_NE(base, schemaFingerprint(keys, "in", /*numPartitions=*/2));
    EXPECT_NE(base, schemaFingerprint(keys, "out", /*numPartitions=*/3));
}

TEST(WireFormat, FeatureSchemaFingerprintDependsOnEveryField) {
    const FeatureStoreSchema absent{/*present=*/false, /*scalarType=*/0, /*columns=*/0, /*rowBytes=*/0};
    const FeatureStoreSchema labels{/*present=*/true, /*scalarType=*/4, /*columns=*/1, /*rowBytes=*/8};
    const FeatureStoreSchema raw{/*present=*/true, /*scalarType=*/6, /*columns=*/16, /*rowBytes=*/64};
    const FeatureStoreSchema packed{/*present=*/true, /*scalarType=*/5, /*columns=*/16, /*rowBytes=*/32};
    const std::vector<FeatureTypeSchema> base = {
        FeatureTypeSchema{"node__a", labels, raw, packed},
        FeatureTypeSchema{"node__b", absent, raw, absent},
    };
    const uint64_t baseValue = featureSchemaFingerprint(base, /*numPartitions=*/2);
    EXPECT_EQ(baseValue, featureSchemaFingerprint(base, /*numPartitions=*/2));
    EXPECT_NE(baseValue, featureSchemaFingerprint(base, /*numPartitions=*/3));

    std::vector<FeatureTypeSchema> changed = base;
    changed[0].key = "node__0";
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));

    changed = base;
    changed[1].nodeLabels.present = true;
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));
    changed = base;
    changed[0].packed.present = false;
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));
    changed = base;
    changed[0].raw.scalarType += 1;
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));
    changed = base;
    changed[0].raw.columns += 1;
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));
    changed = base;
    changed[0].raw.rowBytes += 1;
    EXPECT_NE(baseValue, featureSchemaFingerprint(changed, /*numPartitions=*/2));
    // Types must be strictly sorted by key.
    changed = {base[1], base[0]};
    EXPECT_THROW(featureSchemaFingerprint(changed, /*numPartitions=*/2), std::invalid_argument);
    changed = {base[0], base[0]};
    EXPECT_THROW(featureSchemaFingerprint(changed, /*numPartitions=*/2), std::invalid_argument);
}

} // namespace
} // namespace gigl::networking
