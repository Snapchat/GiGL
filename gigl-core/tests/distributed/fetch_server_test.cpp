#include <gtest/gtest.h>

#include <sys/socket.h>
#include <sys/time.h>

#include <asio.hpp>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "distributed/feature_messages.h"
#include "distributed/fetch_server.h"
#include "distributed/neighbor_messages.h"
#include "sampling/neighbor_lookup.h"
#include "transport_test_util.h"

namespace gigl::distributed {
namespace {

using networking::ErrorCode;
using networking::ErrorMessage;
using networking::FrameHeader;
using networking::MessageType;

constexpr int32_t kPartitionIndex = 1;
constexpr int32_t kPartitionCount = 3;

// Wire feature type ids of the fixture.
constexpr uint32_t kEdgeType = 0;
constexpr uint32_t kNodeType = 1;
constexpr uint32_t kPackedOnlyType = 2;

struct Frame {
    FrameHeader header;
    std::vector<uint8_t> bytes; // the whole frame, header included

    networking::PayloadView payload() const {
        return networking::PayloadView(bytes).subspan(networking::kFrameHeaderBytes);
    }
};

// A blocking client connection. A read that gets nothing for 10 seconds throws.
class Client {
public:
    explicit Client(uint16_t port) {
        _socket.connect({asio::ip::make_address(/*str=*/"127.0.0.1"), port});
        const timeval timeout{/*tv_sec=*/10, /*tv_usec=*/0};
        ::setsockopt(_socket.native_handle(), SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    }

    void send(const std::vector<uint8_t>& frame) {
        asio::write(_socket, asio::buffer(frame));
    }

    // nullopt once the server has closed the connection.
    std::optional<Frame> read() {
        Frame frame{{}, std::vector<uint8_t>(networking::kFrameHeaderBytes)};
        if (!readExactly(frame.bytes.data(), frame.bytes.size())) {
            return std::nullopt;
        }
        std::memcpy(&frame.header, frame.bytes.data(), sizeof(frame.header));
        frame.bytes.resize(networking::kFrameHeaderBytes + frame.header.payloadBytes);
        if (!readExactly(frame.bytes.data() + networking::kFrameHeaderBytes, frame.header.payloadBytes)) {
            return std::nullopt;
        }
        return frame;
    }

    // Sends the handshake and returns the server's answer.
    Frame handshake(MessageType requestType, uint64_t fingerprint) {
        send(networking::Handshake{fingerprint, requestType, /*clientPartitionIndex=*/2, /*clientProcessId=*/77}.encode(
            /*requestId=*/0));
        return read().value();
    }

private:
    bool readExactly(uint8_t* destination, size_t byteCount) {
        while (byteCount > 0) {
            const ssize_t received = ::recv(_socket.native_handle(), destination, byteCount, 0);
            if (received == 0) {
                return false;
            }
            if (received < 0) {
                throw std::runtime_error(std::string("recv failed: ") + std::strerror(errno));
            }
            destination += received;
            byteCount -= static_cast<size_t>(received);
        }
        return true;
    }

    // On the heap, so that a Client can be returned by value.
    std::unique_ptr<asio::io_context> _ioContext = std::make_unique<asio::io_context>();
    asio::ip::tcp::socket _socket{*_ioContext};
};

uint64_t neighborFingerprint() {
    return schemaFingerprint({"a", "b"}, "out", kPartitionCount);
}

uint64_t featureFingerprint(const std::vector<ServedFeatureType>& types) {
    return featureSchemaFingerprint(schemasOf(validateFeatureTypes(types)), kPartitionCount);
}

FetchServerConfig makeConfig() {
    return test::makeTestServerConfig(kPartitionIndex, kPartitionCount);
}

Client neighborClient(const FetchServer& server) {
    Client client(server.port());
    const Frame ack = client.handshake(NeighborRequest::kMessageType, neighborFingerprint());
    EXPECT_EQ(ack.header.messageType, MessageType::HandshakeAck);
    return client;
}

Client featureClient(const FetchServer& server) {
    Client client(server.port());
    const Frame ack = client.handshake(FeatureRequest::kMessageType, featureFingerprint(makeConfig().featureTypes));
    EXPECT_EQ(ack.header.messageType, MessageType::HandshakeAck);
    return client;
}

std::vector<int64_t> toVector(const torch::Tensor& tensor) {
    return {tensor.data_ptr<int64_t>(), tensor.data_ptr<int64_t>() + tensor.numel()};
}

// The reply that lookupNeighbors over the served partition gives.
std::vector<uint8_t> expectedNeighborReply(uint64_t requestId, const NeighborRequest& request) {
    const std::vector<ServedEdgeType> partition = test::makeTestPartition(kPartitionIndex, kPartitionCount);
    NeighborResponse response{request.withEdgeIds, {}};
    for (const NeighborSubRequest& subRequest : request.subRequests) {
        const ServedEdgeType& edgeType = partition.at(subRequest.edgeTypeId);
        const gigl::RegisteredCsr csr = gigl::makeRegisteredCsr(edgeType.indptr,
                                                                edgeType.indices,
                                                                edgeType.edgeIds,
                                                                /*edgeWeights=*/std::nullopt,
                                                                edgeType.compressedIdOffset,
                                                                request.withEdgeIds);
        const auto [neighbors, counts, edgeIds] =
            gigl::lookupNeighbors(csr, torch::tensor(subRequest.ids, torch::kLong), subRequest.requestedNeighborsPerId);
        NeighborSubResponse subResponse{toVector(counts), toVector(neighbors), /*edgeIds=*/{}};
        if (request.withEdgeIds) {
            subResponse.edgeIds = toVector(*edgeIds);
        }
        response.subResponses.push_back(std::move(subResponse));
    }
    return response.encode(requestId);
}

// The reply frame built from the rows of the whole fixture, where row i belongs to id i.
std::vector<uint8_t> expectedFeatureReply(uint64_t requestId, const FeatureRequest& request) {
    const std::vector<ServedFeatureType> whole = test::makeTestFeaturePartition(/*partitionIndex=*/0,
                                                                                /*numPartitions=*/1);
    std::vector<FeatureSubResponse> entries;
    std::vector<std::vector<uint8_t>> rows;
    for (const FeatureSubRequest& subRequest : request.subRequests) {
        const ServedFeatureType& type = whole.at(subRequest.featureTypeId);
        const std::vector<std::pair<FeatureStoreMask, std::optional<FeatureStoreColumns>>> stores{
            {FeatureStoreMask::NodeLabels, type.nodeLabels},
            {FeatureStoreMask::Raw, type.raw},
            {FeatureStoreMask::Packed, type.packed}};
        std::vector<uint8_t> block;
        uint64_t rowBytes = 0;
        for (const int64_t id : subRequest.ids) {
            const size_t rowStart = block.size();
            for (const auto& [bit, store] : stores) {
                if (hasStore(subRequest.storeMask, bit)) {
                    const torch::Tensor row = store->values[id].contiguous();
                    const auto* bytes = static_cast<const uint8_t*>(row.data_ptr());
                    block.insert(block.end(), bytes, bytes + row.nbytes());
                }
            }
            rowBytes = block.size() - rowStart;
        }
        if (subRequest.ids.empty()) {
            rowBytes = static_cast<uint64_t>(
                wireRowBytes(validateFeatureTypes(whole)[subRequest.featureTypeId], subRequest.storeMask));
        }
        entries.push_back(FeatureSubResponse{subRequest.storeMask, subRequest.ids.size(), rowBytes});
        rows.push_back(std::move(block));
    }
    FeatureResponseFrame response = writeFeatureResponseHead(requestId, entries);
    for (size_t index = 0; index < rows.size(); ++index) {
        if (!rows[index].empty()) {
            std::memcpy(response.rowBlocks[index], rows[index].data(), rows[index].size());
        }
    }
    return {response.frame.data(), response.frame.data() + response.frame.size()};
}

// Every store mask of the type with all three stores, then the other dtypes and a sub-request with no ids.
FeatureRequest everyMaskRequest() {
    FeatureRequest request;
    for (uint32_t mask = 1; mask <= static_cast<uint32_t>(FeatureStoreMask::All); ++mask) {
        request.subRequests.push_back({kNodeType, static_cast<FeatureStoreMask>(mask), {6, 4, 7, 4, 5}});
    }
    request.subRequests.push_back({kEdgeType, FeatureStoreMask::Raw, {13, 7, 8}});
    request.subRequests.push_back({kPackedOnlyType, FeatureStoreMask::Packed, {7}});
    request.subRequests.push_back({kNodeType, FeatureStoreMask::Raw, {}});
    return request;
}

// The text of the Error frame that answers, after checking its code and request id.
std::string expectError(Client& client, ErrorCode code, uint64_t requestId) {
    const Frame frame = client.read().value();
    EXPECT_EQ(frame.header.messageType, MessageType::Error);
    EXPECT_EQ(frame.header.requestId, requestId);
    const ErrorMessage error = ErrorMessage::decode(frame.header, frame.payload());
    EXPECT_EQ(error.errorCode, static_cast<uint32_t>(code));
    return error.message;
}

// Polls for up to 10 seconds.
bool becomesZero(FetchServer& server, const std::string& counter) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        if (server.takeCounters().at(counter) == 0) {
            return true;
        }
        std::this_thread::yield();
    }
    return false;
}

bool contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

} // namespace

TEST(FetchServer, AnswersNeighborAndFeatureRequestsOfOneServer) {
    FetchServer server(makeConfig());
    Client neighbors = neighborClient(server);
    Client features = featureClient(server);

    // Partition 1 owns nodes 4 to 7. Nodes 0 and 8 have no neighbors here.
    NeighborRequest neighborRequest{/*withEdgeIds=*/true,
                                    {{/*edgeTypeId=*/0, /*requestedNeighborsPerId=*/5, {4, 0, 6, 8}},
                                     {/*edgeTypeId=*/1, /*requestedNeighborsPerId=*/5, {7, 4}},
                                     {/*edgeTypeId=*/0, /*requestedNeighborsPerId=*/5, {}}}};
    const FeatureRequest featureRequest = everyMaskRequest();
    features.send(featureRequest.encode(/*requestId=*/21));
    for (const bool withEdgeIds : {true, false}) {
        neighborRequest.withEdgeIds = withEdgeIds;
        neighbors.send(neighborRequest.encode(/*requestId=*/11));
        const Frame reply = neighbors.read().value();
        EXPECT_EQ(reply.bytes, expectedNeighborReply(/*requestId=*/11, neighborRequest));
        const NeighborResponse response = NeighborResponse::decode(reply.header, reply.payload());
        EXPECT_EQ(response.subResponses[0].counts, (std::vector<int64_t>{2, 0, 2, 0}));
        EXPECT_EQ(response.subResponses[0].neighbors, (std::vector<int64_t>{5, 7, 7, 9}));
    }
    EXPECT_EQ(features.read().value().bytes, expectedFeatureReply(/*requestId=*/21, featureRequest));

    const std::map<std::string, int64_t> counters = server.takeCounters();
    EXPECT_EQ(counters.at("frames"), 2);
    EXPECT_EQ(counters.at("sub_requests"), 6);
    EXPECT_EQ(counters.at("ids"), 12);
    EXPECT_EQ(counters.at("feature_frames"), 1);
    EXPECT_EQ(counters.at("feature_sub_requests"), 10);
    EXPECT_EQ(counters.at("feature_rows"), 39);
    EXPECT_EQ(counters.at("open_connections"), 2);
    EXPECT_EQ(counters.count("lookup_us") + counters.count("feature_gather_us"), 2U);
    EXPECT_EQ(counters.count("feature_budget_waits") + counters.count("feature_budget_bytes_in_use"), 2U);
}

TEST(FetchServer, ARequestForAnUnknownTypeClosesTheConnectionWithAnError) {
    FetchServer server(makeConfig());

    Client unknownEdgeType = neighborClient(server);
    unknownEdgeType.send(NeighborRequest{/*withEdgeIds=*/false, {{/*edgeTypeId=*/2, 5, {4}}}}.encode(/*requestId=*/1));
    EXPECT_EQ(expectError(unknownEdgeType, ErrorCode::Protocol, /*requestId=*/1), "edge type id out of range");
    EXPECT_FALSE(unknownEdgeType.read().has_value());

    const std::vector<std::pair<std::vector<FeatureSubRequest>, std::string>> cases{
        {{{/*featureTypeId=*/3, FeatureStoreMask::Raw, {4}}}, "feature type id out of range"},
        {{{kPackedOnlyType, FeatureStoreMask::Raw, {4}}}, "a store the type does not have"},
        {{}, "no sub-requests"}};
    for (const auto& [subRequests, text] : cases) {
        SCOPED_TRACE(text);
        Client client = featureClient(server);
        client.send(FeatureRequest{subRequests}.encode(/*requestId=*/2));
        EXPECT_TRUE(contains(expectError(client, ErrorCode::Protocol, /*requestId=*/2), text));
        EXPECT_FALSE(client.read().has_value());
    }
}

TEST(FetchServer, ARequestThatCannotBeLookedUpFailsAloneAndTheConnectionStays) {
    FetchServerConfig config = makeConfig();
    config.edgeTypes[1].edgeIds = std::nullopt;
    FetchServer server(std::move(config));

    Client features = featureClient(server);
    const FeatureRequest good{{{kNodeType, FeatureStoreMask::Raw, {4, 5}}}};
    // Ids 3 and 8 belong to partitions 0 and 2.
    const std::vector<std::pair<int64_t, std::string>> cases{{3, "id 3 is below the store's id offset 4"},
                                                             {8, "is out of range for a store of 4 rows"},
                                                             {-1, "id -1 is below the store's id offset 4"}};
    for (const auto& [id, text] : cases) {
        features.send(FeatureRequest{{{kNodeType, FeatureStoreMask::Raw, {4, id}}}}.encode(/*requestId=*/3));
        const std::string error = expectError(features, ErrorCode::LookupFailed, /*requestId=*/3);
        EXPECT_TRUE(contains(error, text)) << error;
    }
    features.send(good.encode(/*requestId=*/4));
    EXPECT_EQ(features.read().value().bytes, expectedFeatureReply(/*requestId=*/4, good));
    // Nothing is left of the budget, once the server has seen its write complete.
    EXPECT_TRUE(becomesZero(server, "feature_budget_bytes_in_use"));

    Client neighbors = neighborClient(server);
    neighbors.send(NeighborRequest{/*withEdgeIds=*/true, {{/*edgeTypeId=*/1, 5, {4}}}}.encode(/*requestId=*/5));
    EXPECT_TRUE(contains(expectError(neighbors, ErrorCode::LookupFailed, /*requestId=*/5), "the graph has none"));
    neighbors.send(NeighborRequest{/*withEdgeIds=*/false, {{/*edgeTypeId=*/1, 5, {4}}}}.encode(/*requestId=*/6));
    EXPECT_EQ(neighbors.read().value().header.messageType, NeighborResponse::kMessageType);
}

TEST(FetchServer, AFeatureReplyAtTheFrameLimitIsServedAndOneOverItIsRefused) {
    FetchServerConfig config = makeConfig();
    // 12-byte raw rows: one sub-response of 40 rows is a 24-byte entry and 480 bytes of rows.
    config.maxFrameBytes = 504;
    FetchServer server(std::move(config));
    const auto requestOfRows = [](size_t rowCount) {
        return FeatureRequest{{{kNodeType, FeatureStoreMask::Raw, std::vector<int64_t>(rowCount, 5)}}};
    };

    Client client = featureClient(server);
    client.send(requestOfRows(40).encode(/*requestId=*/1));
    EXPECT_EQ(client.read().value().bytes, expectedFeatureReply(/*requestId=*/1, requestOfRows(40)));
    client.send(requestOfRows(41).encode(/*requestId=*/2));
    const std::string error = expectError(client, ErrorCode::Protocol, /*requestId=*/2);
    EXPECT_TRUE(contains(error, "GIGL_NATIVE_FETCH_MAX_FRAME_BYTES")) << error;
    EXPECT_FALSE(client.read().has_value());
}

TEST(FetchServer, AHandshakeWithAnotherSchemaIsRefused) {
    FetchServer server(makeConfig());
    for (const MessageType requestType : {NeighborRequest::kMessageType, FeatureRequest::kMessageType}) {
        Client client(server.port());
        const Frame reply = client.handshake(requestType, /*fingerprint=*/1);
        const ErrorMessage error = ErrorMessage::decode(reply.header, reply.payload());
        EXPECT_EQ(error.errorCode, static_cast<uint32_t>(ErrorCode::SchemaMismatch));
        const std::string service = requestType == NeighborRequest::kMessageType ? "neighbor" : "feature";
        EXPECT_EQ(error.message,
                  "the client's schema of the " + service +
                      " service differs from the server's (client partition 2, process 77)");
    }
}

TEST(FetchServer, ServesOnlyEdgeTypesOrOnlyFeatureTypes) {
    FetchServerConfig edgesOnly = makeConfig();
    edgesOnly.featureTypes.clear();
    FetchServer neighborServer(std::move(edgesOnly));
    Client neighbors = neighborClient(neighborServer);
    const NeighborRequest neighborRequest{/*withEdgeIds=*/true, {{/*edgeTypeId=*/0, 5, {4}}}};
    neighbors.send(neighborRequest.encode(/*requestId=*/1));
    EXPECT_EQ(neighbors.read().value().bytes, expectedNeighborReply(/*requestId=*/1, neighborRequest));

    FetchServerConfig featuresOnly = makeConfig();
    featuresOnly.edgeTypes.clear();
    FetchServer featureServer(std::move(featuresOnly));
    Client features = featureClient(featureServer);
    const FeatureRequest featureRequest = everyMaskRequest();
    features.send(featureRequest.encode(/*requestId=*/2));
    EXPECT_EQ(features.read().value().bytes, expectedFeatureReply(/*requestId=*/2, featureRequest));
}

TEST(FetchServer, TheConstructorRejectsABadConfig) {
    const std::vector<std::function<void(FetchServerConfig&)>> breakages{
        [](FetchServerConfig& config) { std::swap(config.edgeTypes[0], config.edgeTypes[1]); },
        [](FetchServerConfig& config) { std::swap(config.featureTypes[0], config.featureTypes[1]); },
        [](FetchServerConfig& config) { config.partitionIndex = kPartitionCount; },
        [](FetchServerConfig& config) { config.edgeDirection = "sideways"; },
        [](FetchServerConfig& config) { config.ioThreads = 0; },
        [](FetchServerConfig& config) { config.lookupThreads = 0; },
        [](FetchServerConfig& config) { config.featureThreads = 0; },
        [](FetchServerConfig& config) { config.maxFrameBytes = 0; },
        [](FetchServerConfig& config) { config.maxInFlightFeatureResponseBytes = 0; },
        [](FetchServerConfig& config) { config.writeStallTimeoutSeconds = 0.0; }};
    for (size_t index = 0; index < breakages.size(); ++index) {
        SCOPED_TRACE(index);
        FetchServerConfig config = makeConfig();
        breakages[index](config);
        EXPECT_THROW(FetchServer server(std::move(config)), std::invalid_argument);
    }
}

} // namespace gigl::distributed
