#include <gtest/gtest.h>

#include "networking/neighbor_fetch_server.h"

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "features/feature_lookup.h"
#include "networking/transport_util.h"
#include "networking/wire_format.h"
#include "sampling/neighbor_lookup.h"
#include "transport_test_util.h"
#include "wire_format_test_corpus.h"

using namespace gigl::networking;
using gigl::networking::test::decodeFeatureResponse;
using gigl::networking::test::makeLargeTestFeaturePartition;
using gigl::networking::test::makeMalformedFrame;
using gigl::networking::test::makeRankLocalTestPartition;
using gigl::networking::test::makeTestFeaturePartition;
using gigl::networking::test::makeTestPartition;
using gigl::networking::test::makeWholeTestFeatureTypes;
using gigl::networking::test::MalformedFrame;
using gigl::networking::test::malformedNeighborRequests;
using gigl::networking::test::TestCsr;
using gigl::networking::test::testFeatureFingerprint;
using gigl::networking::test::testIdRange;
using gigl::networking::test::TestIdRange;
using gigl::networking::test::TestSocket;
using gigl::networking::test::toServedEdgeTypes;
namespace test_feature_detail = gigl::networking::test::test_feature_detail;
using gigl::networking::test::kTestFeatureNodeCount;

namespace {

constexpr int32_t kPartitionIndex = 1;
constexpr int32_t kPartitionCount = 3;
const std::chrono::milliseconds kReadTimeout{5000};
const std::string kEdgeDirection = "out";
const std::vector<std::string> kEdgeTypeKeys{"a", "b"};

NeighborFetchServerConfig makeConfig() {
    NeighborFetchServerConfig config;
    config.partitionIndex = kPartitionIndex;
    config.numPartitions = kPartitionCount;
    config.edgeDirection = kEdgeDirection;
    config.edgeTypes = toServedEdgeTypes(makeTestPartition(kPartitionIndex, kPartitionCount));
    config.bindHost = "127.0.0.1";
    config.ioThreads = 2;
    config.lookupThreads = 2;
    config.featureTypes = makeTestFeaturePartition(kPartitionIndex, kPartitionCount);
    config.featureThreads = 2;
    return config;
}

uint64_t correctFingerprint() {
    return schemaFingerprint(kEdgeTypeKeys, kEdgeDirection, kPartitionCount);
}

std::vector<uint8_t> handshakeFrame(uint64_t requestId, uint64_t fingerprint, ConnectionKind connectionKind) {
    return encodeHandshake(
        requestId, HandshakeMessage{fingerprint, connectionKind, /*clientPartitionIndex=*/0, /*clientProcessId=*/0});
}

std::vector<uint8_t> neighborHandshakeFrame(uint64_t requestId) {
    return handshakeFrame(requestId, correctFingerprint(), ConnectionKind::Neighbor);
}

// Sends the neighbor HANDSHAKE and checks the HANDSHAKE_ACK.
void handshakeNeighbor(TestSocket& socket, uint64_t maxFrameBytes = NeighborFetchServerConfig{}.maxFrameBytes) {
    socket.sendBytes(neighborHandshakeFrame(/*requestId=*/0));
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::HandshakeAck);
    HandshakeAckMessage ack{};
    ASSERT_EQ(decodeHandshakeAck(frame->first, frame->second.data(), frame->second.size(), ack).status,
              DecodeStatus::Ok);
    EXPECT_EQ(ack.serverPartitionIndex, static_cast<uint32_t>(kPartitionIndex));
    EXPECT_EQ(ack.maxFrameBytes, maxFrameBytes);
}

std::vector<NeighborSubRequest> twoSubRequests() {
    return {NeighborSubRequest{/*subRequestId=*/7, /*edgeTypeId=*/0, /*requestedNeighborsPerId=*/5, {4, 5, 6}},
            NeighborSubRequest{/*subRequestId=*/9, /*edgeTypeId=*/1, /*requestedNeighborsPerId=*/5, {7, 4}}};
}

std::vector<NeighborSubResponse> readSubResponses(
    TestSocket& socket,
    uint64_t expectedRequestId,
    std::optional<std::reference_wrapper<bool>> hasEdgeIds = std::nullopt) {
    const auto frame = socket.readFrame(kReadTimeout);
    EXPECT_TRUE(frame.has_value());
    if (!frame.has_value()) {
        return {};
    }
    EXPECT_EQ(frame->first.messageType, MessageType::NeighborResponse);
    EXPECT_EQ(frame->first.requestId, expectedRequestId);
    if (hasEdgeIds.has_value()) {
        hasEdgeIds->get() = hasFlag(frame->first.flags, FrameFlags::WithEdgeIds);
    }
    std::vector<NeighborSubResponse> subResponses;
    const DecodeResult result =
        decodeNeighborResponse(frame->first, frame->second.data(), frame->second.size(), subResponses);
    EXPECT_EQ(result.status, DecodeStatus::Ok);
    if (result.status != DecodeStatus::Ok) {
        return {};
    }
    return subResponses;
}

std::vector<int64_t> toVector(const torch::Tensor& tensor) {
    const torch::Tensor contiguous = tensor.contiguous();
    return std::vector<int64_t>(contiguous.data_ptr<int64_t>(), contiguous.data_ptr<int64_t>() + contiguous.numel());
}

// What lookupNeighbors gives over the served partition, as the wire carries it.
NeighborSubResponse referenceResponse(const NeighborSubRequest& subRequest, bool withEdgeIds) {
    const std::vector<TestCsr> partition = makeTestPartition(kPartitionIndex, kPartitionCount);
    const TestCsr& csr = partition.at(subRequest.edgeTypeId);
    const gigl::RegisteredCsr registered = gigl::makeRegisteredCsr(csr.indptr,
                                                                   csr.indices,
                                                                   csr.edgeIds,
                                                                   /*edgeWeights=*/std::nullopt,
                                                                   csr.compressedIdOffset,
                                                                   withEdgeIds);
    const torch::Tensor ids = torch::tensor(subRequest.ids, torch::kLong);
    auto [neighbors, counts, edgeIds] = gigl::lookupNeighbors(registered, ids, subRequest.requestedNeighborsPerId);
    NeighborSubResponse response{
        subRequest.subRequestId, /*status=*/0, toVector(counts), toVector(neighbors), /*edgeIds=*/{}};
    if (withEdgeIds) {
        response.edgeIds = toVector(*edgeIds);
    }
    return response;
}

void expectSameSubResponse(const NeighborSubResponse& actual, const NeighborSubResponse& expected) {
    EXPECT_EQ(actual.subRequestId, expected.subRequestId);
    EXPECT_EQ(actual.status, expected.status);
    EXPECT_EQ(actual.counts, expected.counts);
    EXPECT_EQ(actual.neighbors, expected.neighbors);
    EXPECT_EQ(actual.edgeIds, expected.edgeIds);
}

void expectErrorThenClose(TestSocket& socket, ErrorCode expectedErrorCode) {
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::Error);
    ErrorMessage error{};
    ASSERT_EQ(decodeError(frame->first, frame->second.data(), frame->second.size(), error).status, DecodeStatus::Ok);
    EXPECT_EQ(error.errorCode, static_cast<uint32_t>(expectedErrorCode));
    EXPECT_TRUE(socket.isClosedByPeer(kReadTimeout));
}

// A request on `socket` that must be answered correctly, to show the connection still works.
void expectWorkingConnection(TestSocket& socket) {
    const std::vector<NeighborSubRequest> subRequests = twoSubRequests();
    socket.sendBytes(encodeNeighborRequest(/*requestId=*/4242, /*withEdgeIds=*/true, subRequests));
    const std::vector<NeighborSubResponse> subResponses =
        readSubResponses(socket, /*expectedRequestId=*/4242, /*hasEdgeIds=*/std::nullopt);
    ASSERT_EQ(subResponses.size(), subRequests.size());
    for (size_t i = 0; i < subRequests.size(); ++i) {
        expectSameSubResponse(subResponses[i], referenceResponse(subRequests[i], /*withEdgeIds=*/true));
    }
}

} // namespace

TEST(NeighborFetchServer, AnswersAMergedRequestLikeLookupNeighbors) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socket);

    const std::vector<NeighborSubRequest> subRequests = twoSubRequests();
    socket.sendBytes(encodeNeighborRequest(/*requestId=*/11, /*withEdgeIds=*/true, subRequests));
    bool hasEdgeIds = false;
    const std::vector<NeighborSubResponse> subResponses =
        readSubResponses(socket, /*expectedRequestId=*/11, /*hasEdgeIds=*/hasEdgeIds);

    EXPECT_TRUE(hasEdgeIds);
    ASSERT_EQ(subResponses.size(), 2U);
    for (size_t i = 0; i < subRequests.size(); ++i) {
        expectSameSubResponse(subResponses[i], referenceResponse(subRequests[i], /*withEdgeIds=*/true));
    }
    // Node 4 of edge type "a" goes to 5 and 7 (edge ids 8 and 9), so the reference is not trivially empty.
    EXPECT_EQ(subResponses[0].counts, (std::vector<int64_t>{2, 2, 2}));
    EXPECT_EQ(subResponses[1].counts, (std::vector<int64_t>{1, 1}));

    // Without the edge-id flag the reply carries no edge ids.
    socket.sendBytes(encodeNeighborRequest(/*requestId=*/12, /*withEdgeIds=*/false, subRequests));
    const std::vector<NeighborSubResponse> withoutEdgeIds =
        readSubResponses(socket, /*expectedRequestId=*/12, /*hasEdgeIds=*/hasEdgeIds);
    EXPECT_FALSE(hasEdgeIds);
    ASSERT_EQ(withoutEdgeIds.size(), subRequests.size());
    for (size_t i = 0; i < subRequests.size(); ++i) {
        expectSameSubResponse(withoutEdgeIds[i], referenceResponse(subRequests[i], /*withEdgeIds=*/false));
    }
}

TEST(NeighborFetchServer, UnownedIdsHaveNoNeighbors) {
    // Rows indexed by global id, then rank-local rows with a non-zero compressedIdOffset.
    for (const bool rankLocalRows : {false, true}) {
        SCOPED_TRACE(rankLocalRows);
        NeighborFetchServerConfig config = makeConfig();
        if (rankLocalRows) {
            config.edgeTypes = toServedEdgeTypes(makeRankLocalTestPartition(kPartitionIndex, kPartitionCount));
        }
        NeighborFetchServer server(std::move(config));
        TestSocket socket(/*host=*/"127.0.0.1", server.port());
        handshakeNeighbor(socket);

        // Nodes 0 and 8 belong to partitions 0 and 2. Node 5 is owned.
        socket.sendBytes(encodeNeighborRequest(
            /*requestId=*/13,
            /*withEdgeIds=*/true,
            {NeighborSubRequest{/*subRequestId=*/1, /*edgeTypeId=*/0, /*requestedNeighborsPerId=*/5, {0, 8, 5}}}));
        const std::vector<NeighborSubResponse> subResponses =
            readSubResponses(socket, /*expectedRequestId=*/13, /*hasEdgeIds=*/std::nullopt);
        ASSERT_EQ(subResponses.size(), 1U);
        EXPECT_EQ(subResponses[0].counts, (std::vector<int64_t>{0, 0, 2}));
        EXPECT_EQ(subResponses[0].neighbors, (std::vector<int64_t>{6, 8}));
        EXPECT_EQ(subResponses[0].edgeIds, (std::vector<int64_t>{10, 11}));
    }
}

TEST(NeighborFetchServer, HandshakeWithAMismatchedFingerprintIsRejected) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    socket.sendBytes(handshakeFrame(/*requestId=*/0, correctFingerprint() + 1, ConnectionKind::Neighbor));
    expectErrorThenClose(socket, ErrorCode::SchemaMismatch);

    // Each connection kind is checked against its own fingerprint.
    TestSocket neighborFingerprintOnFeature(/*host=*/"127.0.0.1", server.port());
    neighborFingerprintOnFeature.sendBytes(
        handshakeFrame(/*requestId=*/0, correctFingerprint(), ConnectionKind::Feature));
    expectErrorThenClose(neighborFingerprintOnFeature, ErrorCode::SchemaMismatch);
}

TEST(NeighborFetchServer, MalformedFrameClosesOnlyThatConnection) {
    NeighborFetchServer server(makeConfig());
    TestSocket socketB(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socketB);
    server.takeCounters();

    const std::vector<MalformedFrame> malformed = malformedNeighborRequests();
    for (const MalformedFrame which : malformed) {
        TestSocket socketA(/*host=*/"127.0.0.1", server.port());
        handshakeNeighbor(socketA);
        socketA.sendBytes(makeMalformedFrame(which));
        expectErrorThenClose(socketA, ErrorCode::Protocol);
    }

    expectWorkingConnection(socketB);
    EXPECT_EQ(server.takeCounters().at("protocol_errors"), static_cast<int64_t>(malformed.size()));
}

TEST(NeighborFetchServer, ClientGoodbyeClosesOnlyThatConnection) {
    NeighborFetchServer server(makeConfig());
    TestSocket socketA(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socketA);
    TestSocket socketB(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socketB);
    EXPECT_EQ(server.takeCounters().at("open_connections"), 2);

    socketA.sendBytes(encodeGoodbye(/*requestId=*/0));
    EXPECT_TRUE(socketA.isClosedByPeer(std::chrono::seconds(2)));

    expectWorkingConnection(socketB);
    EXPECT_EQ(server.takeCounters().at("open_connections"), 1);
}

TEST(NeighborFetchServer, ConstructorRejectsDuplicateKeysBadPartitionBadThreadCountsAndBadDirection) {
    NeighborFetchServerConfig unsortedKeys = makeConfig();
    std::swap(unsortedKeys.edgeTypes[0], unsortedKeys.edgeTypes[1]);
    EXPECT_THROW(NeighborFetchServer server(std::move(unsortedKeys)), std::invalid_argument);

    NeighborFetchServerConfig duplicateKeys = makeConfig();
    duplicateKeys.edgeTypes[1].key = duplicateKeys.edgeTypes[0].key;
    EXPECT_THROW(NeighborFetchServer server(std::move(duplicateKeys)), std::invalid_argument);

    NeighborFetchServerConfig badPartition = makeConfig();
    badPartition.partitionIndex = kPartitionCount;
    EXPECT_THROW(NeighborFetchServer server(std::move(badPartition)), std::invalid_argument);

    NeighborFetchServerConfig noIoThreads = makeConfig();
    noIoThreads.ioThreads = 0;
    EXPECT_THROW(NeighborFetchServer server(std::move(noIoThreads)), std::invalid_argument);

    NeighborFetchServerConfig noLookupThreads = makeConfig();
    noLookupThreads.lookupThreads = 0;
    EXPECT_THROW(NeighborFetchServer server(std::move(noLookupThreads)), std::invalid_argument);

    NeighborFetchServerConfig badDirection = makeConfig();
    badDirection.edgeDirection = "sideways";
    EXPECT_THROW(NeighborFetchServer server(std::move(badDirection)), std::invalid_argument);

    NeighborFetchServerConfig zeroMaxFrameBytes = makeConfig();
    zeroMaxFrameBytes.maxFrameBytes = 0;
    EXPECT_THROW(NeighborFetchServer server(std::move(zeroMaxFrameBytes)), std::invalid_argument);
}

TEST(NeighborFetchServer, HandshakeAckReportsTheConfiguredMaxFrameBytes) {
    NeighborFetchServerConfig config = makeConfig();
    config.maxFrameBytes = 3ULL << 30; // above 2^31, to show that nothing narrows the limit
    NeighborFetchServer server(std::move(config));
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    socket.sendBytes(neighborHandshakeFrame(/*requestId=*/0));
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    HandshakeAckMessage ack{};
    ASSERT_EQ(decodeHandshakeAck(frame->first, frame->second.data(), frame->second.size(), ack).status,
              DecodeStatus::Ok);
    EXPECT_EQ(ack.maxFrameBytes, 3ULL << 30);
}

namespace {

int highestOpenDescriptor() {
    int highest = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        highest = std::max(highest, std::stoi(entry.path().filename().string()));
    }
    return highest;
}

// Lowers the soft descriptor limit for its lifetime.
class ScopedDescriptorLimit {
public:
    explicit ScopedDescriptorLimit(rlim_t softLimit) {
        ::getrlimit(RLIMIT_NOFILE, &_original);
        rlimit lowered = _original;
        lowered.rlim_cur = softLimit;
        ::setrlimit(RLIMIT_NOFILE, &lowered);
    }

    void restore() {
        ::setrlimit(RLIMIT_NOFILE, &_original);
    }

    ~ScopedDescriptorLimit() {
        restore();
    }

    ScopedDescriptorLimit(const ScopedDescriptorLimit&) = delete;
    ScopedDescriptorLimit& operator=(const ScopedDescriptorLimit&) = delete;

private:
    rlimit _original{};
};

} // namespace

TEST(NeighborFetchServer, RunningOutOfDescriptorsCountsAcceptErrorsAndRecoversWhenThereAreDescriptorsAgain) {
    NeighborFetchServer server(makeConfig());
    server.takeCounters();
    std::vector<std::unique_ptr<TestSocket>> sockets;
    int64_t acceptErrors = 0;
    {
        ScopedDescriptorLimit limit(static_cast<rlim_t>(highestOpenDescriptor() + 4));
        try {
            for (int i = 0; i < 16 && acceptErrors == 0; ++i) {
                sockets.push_back(std::make_unique<TestSocket>(/*host=*/"127.0.0.1", server.port()));
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
                while (acceptErrors == 0 && std::chrono::steady_clock::now() < deadline) {
                    acceptErrors += server.takeCounters().at("accept_errors");
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            }
        } catch (const std::runtime_error&) {
            // The test process itself ran out of descriptors; the server's failure is still counted below.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (acceptErrors == 0 && std::chrono::steady_clock::now() < deadline) {
                acceptErrors += server.takeCounters().at("accept_errors");
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        limit.restore();
    }
    EXPECT_GT(acceptErrors, 0);

    // The connections that waited in the backlog are accepted once there are descriptors again, and new ones work.
    sockets.clear();
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socket);
    expectWorkingConnection(socket);
}

// A forked child holds copies of the server's descriptors. close() alone then sends no FIN and leaves the port
// listening, so the server must shut the sockets down.
TEST(NeighborFetchServer, StopReachesPeersAndRefusesConnectsWhileAForkedChildHoldsTheDescriptors) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socket);

    int releasePipe[2];
    ASSERT_EQ(::pipe(releasePipe), 0);
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        // Only async-signal-safe calls: block until the parent releases us, then leave without running gtest teardown.
        ::close(releasePipe[1]);
        char byte = 0;
        const ssize_t ignored = ::read(releasePipe[0], &byte, 1);
        static_cast<void>(ignored);
        ::_exit(0);
    }
    ::close(releasePipe[0]);

    const uint16_t port = server.port();
    server.stop();

    const auto goodbye = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(goodbye.has_value());
    EXPECT_EQ(goodbye->first.messageType, MessageType::Goodbye);
    EXPECT_FALSE(socket.readFrame(kReadTimeout).has_value()); // EOF although the child still holds the descriptor
    EXPECT_THROW(TestSocket(/*host=*/"127.0.0.1", port), std::runtime_error);

    ::close(releasePipe[1]); // the child's read returns EOF and it exits
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, /*options=*/0), child);
    EXPECT_TRUE(WIFEXITED(status));
}

// ---------------------------------------------------------------------------------------------------------------------
// Feature connections
// ---------------------------------------------------------------------------------------------------------------------

namespace {

constexpr FeatureStoreMask kLabels = FeatureStoreMask::NodeLabels;
constexpr FeatureStoreMask kRaw = FeatureStoreMask::Raw;
constexpr FeatureStoreMask kPacked = FeatureStoreMask::Packed;
// Positions of the fixture's types, which are sorted by key.
constexpr uint32_t kEdgeType = 0;
constexpr uint32_t kNodeType = 1;
constexpr uint32_t kPackedOnlyType = 2;
constexpr uint64_t kMiB = 1ULL << 20;

uint64_t featureFingerprint() {
    return testFeatureFingerprint(makeTestFeaturePartition(kPartitionIndex, kPartitionCount), kPartitionCount);
}

void sendFeatureHandshake(TestSocket& socket, uint64_t fingerprint) {
    socket.sendBytes(handshakeFrame(/*requestId=*/0, fingerprint, ConnectionKind::Feature));
}

// Sends the feature HANDSHAKE and checks the HANDSHAKE_ACK.
void handshakeFeature(TestSocket& socket, uint64_t maxFrameBytes = NeighborFetchServerConfig{}.maxFrameBytes) {
    sendFeatureHandshake(socket, featureFingerprint());
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::HandshakeAck);
    HandshakeAckMessage ack{};
    ASSERT_EQ(decodeHandshakeAck(frame->first, frame->second.data(), frame->second.size(), ack).status,
              DecodeStatus::Ok);
    EXPECT_EQ(ack.serverPartitionIndex, static_cast<uint32_t>(kPartitionIndex));
    EXPECT_EQ(ack.maxFrameBytes, maxFrameBytes);
}

struct FeatureReply {
    FrameHeader header;
    std::vector<FeatureSubResponse> entries;
    std::vector<uint8_t> rows;
};

// Reads one FEATURE_RESPONSE; fails the test and returns nothing for any other frame.
std::optional<FeatureReply> readFeatureReply(TestSocket& socket, std::chrono::milliseconds timeout = kReadTimeout) {
    const auto frame = socket.readFrame(timeout);
    EXPECT_TRUE(frame.has_value());
    if (!frame.has_value()) {
        return std::nullopt;
    }
    EXPECT_EQ(frame->first.messageType, MessageType::FeatureResponse);
    if (frame->first.messageType != MessageType::FeatureResponse) {
        return std::nullopt;
    }
    FeatureReply reply{frame->first, {}, {}};
    const uint8_t* rows = nullptr;
    const DecodeResult result =
        decodeFeatureResponse(frame->first, frame->second.data(), frame->second.size(), reply.entries, rows);
    EXPECT_EQ(result.status, DecodeStatus::Ok);
    if (result.status != DecodeStatus::Ok) {
        return std::nullopt;
    }
    uint64_t rowsBytes = 0;
    for (const FeatureSubResponse& entry : reply.entries) {
        rowsBytes += entry.rowCount * entry.rowBytes;
    }
    reply.rows.assign(rows, rows + rowsBytes);
    return reply;
}

// The rows a correct server returns: for each id, the stores of the mask from the whole-graph fixture, in store order.
std::vector<uint8_t> referenceRows(const std::vector<FeatureSubRequest>& subRequests) {
    static const std::vector<ValidatedFeatureType> whole = validateFeatureTypes(makeWholeTestFeatureTypes());
    std::vector<uint8_t> rows;
    for (const FeatureSubRequest& subRequest : subRequests) {
        const ValidatedFeatureType& type = whole.at(subRequest.featureTypeId);
        const int64_t rowBytes = wireRowBytes(type, subRequest.storeMask);
        const auto idCount = static_cast<int64_t>(subRequest.ids.size());
        std::vector<uint8_t> subRows(static_cast<size_t>(idCount * rowBytes));
        int64_t storeOffset = 0;
        for (const FeatureStore featureStore : kFeatureStores) {
            if (!hasStore(subRequest.storeMask, storeMaskOf(featureStore))) {
                continue;
            }
            const gigl::RegisteredFeatureColumns& store = *type.stores[storeIndex(featureStore)];
            gigl::gatherFeatureColumns(store,
                                       subRequest.ids.data(),
                                       idCount,
                                       /*destinationRows=*/std::nullopt,
                                       subRows.data() + storeOffset,
                                       rowBytes);
            storeOffset += store.rowBytes;
        }
        rows.insert(rows.end(), subRows.begin(), subRows.end());
    }
    return rows;
}

void expectReplyMatches(const FeatureReply& reply,
                        uint64_t requestId,
                        const std::vector<FeatureSubRequest>& subRequests) {
    EXPECT_EQ(reply.header.requestId, requestId);
    ASSERT_EQ(reply.entries.size(), subRequests.size());
    for (size_t i = 0; i < subRequests.size(); ++i) {
        EXPECT_EQ(reply.entries[i].subRequestId, subRequests[i].subRequestId);
        EXPECT_EQ(reply.entries[i].status, 0U);
        EXPECT_EQ(reply.entries[i].storeMask, subRequests[i].storeMask);
        EXPECT_EQ(reply.entries[i].rowCount, subRequests[i].ids.size());
    }
    EXPECT_EQ(reply.rows, referenceRows(subRequests));
}

std::vector<FeatureSubRequest> threeFeatureSubRequests() {
    return {FeatureSubRequest{/*subRequestId=*/1, kNodeType, kLabels | kRaw | kPacked, {4, 5, 6}},
            FeatureSubRequest{/*subRequestId=*/2, kPackedOnlyType, kPacked, {7}},
            FeatureSubRequest{/*subRequestId=*/3, kEdgeType, kRaw, {7, 8}}};
}

// An error frame for `requestId` with `errorCode`, then a close if `thenClose`.
void expectError(TestSocket& socket, ErrorCode errorCode, uint64_t requestId, bool thenClose) {
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::Error);
    ErrorMessage error{};
    ASSERT_EQ(decodeError(frame->first, frame->second.data(), frame->second.size(), error).status, DecodeStatus::Ok);
    EXPECT_EQ(error.errorCode, static_cast<uint32_t>(errorCode));
    EXPECT_EQ(error.requestId, requestId);
    if (thenClose) {
        EXPECT_TRUE(socket.isClosedByPeer(kReadTimeout));
    }
}

// Polls takeCounters, summing the delta `key`, until the sum reaches `atLeast`. Returns the sum.
int64_t waitForCounter(NeighborFetchServer& server,
                       const std::string& key,
                       int64_t atLeast,
                       std::chrono::milliseconds timeout = std::chrono::seconds(20)) {
    int64_t total = 0;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (total < atLeast && std::chrono::steady_clock::now() < deadline) {
        total += server.takeCounters().at(key);
        if (total < atLeast) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    return total;
}

// Polls the current value `key` (open_connections, feature_budget_bytes_in_use) until `predicate` holds.
bool waitForValue(NeighborFetchServer& server,
                  const std::string& key,
                  const std::function<bool(int64_t)>& predicate,
                  std::chrono::milliseconds timeout = std::chrono::seconds(20)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate(server.takeCounters().at(key))) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}

} // namespace

TEST(NeighborFetchServer, AnswersAFeatureRequestWithTheGatheredRows) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeFeature(socket);

    const std::vector<FeatureSubRequest> subRequests = threeFeatureSubRequests();
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/31, subRequests));
    const auto reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    expectReplyMatches(*reply, /*requestId=*/31, subRequests);
    EXPECT_EQ(reply->entries[0].rowBytes, 33U); // labels 16 + raw 12 + packed 5
    EXPECT_EQ(reply->entries[1].rowBytes, 3U);
    EXPECT_EQ(reply->entries[2].rowBytes, 4U);
    // Node 4 is owned: its labels are {4, 104}, so the reference is not trivially zero.
    int64_t firstLabel = 0;
    std::memcpy(&firstLabel, reply->rows.data(), sizeof(firstLabel));
    EXPECT_EQ(firstLabel, 4);
}

TEST(NeighborFetchServer, StopSendsGoodbyeAndJoins) {
    NeighborFetchServer server(makeConfig());
    TestSocket socketA(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socketA);
    TestSocket socketB(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socketB);
    TestSocket featureSocket(/*host=*/"127.0.0.1", server.port());
    handshakeFeature(featureSocket);

    const auto start = std::chrono::steady_clock::now();
    server.stop();
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2));

    for (TestSocket* socket : {&socketA, &socketB, &featureSocket}) {
        const auto frame = socket->readFrame(kReadTimeout);
        ASSERT_TRUE(frame.has_value());
        EXPECT_EQ(frame->first.messageType, MessageType::Goodbye);
        EXPECT_FALSE(socket->readFrame(kReadTimeout).has_value());
    }
    server.stop(); // a no-op
}

TEST(NeighborFetchServer, FeatureRequestOnANeighborConnectionIsAProtocolError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socket);
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/5, threeFeatureSubRequests()));
    expectErrorThenClose(socket, ErrorCode::Protocol);
}

TEST(NeighborFetchServer, FirstFrameThatIsNotAHandshakeIsAProtocolError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/1, threeFeatureSubRequests()));
    expectErrorThenClose(socket, ErrorCode::Protocol);

    TestSocket goodbyeFirst(/*host=*/"127.0.0.1", server.port());
    goodbyeFirst.sendBytes(encodeGoodbye(/*requestId=*/1));
    expectErrorThenClose(goodbyeFirst, ErrorCode::Protocol);
}

TEST(NeighborFetchServer, AFirstFrameThatAnnouncesTooLongAHandshakeIsRefusedBeforeItsPayloadArrives) {
    NeighborFetchServer server(makeConfig());
    server.takeCounters();
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    std::vector<uint8_t> frame = neighborHandshakeFrame(/*requestId=*/1);
    const uint64_t announcedBytes = 1ULL << 30; // within the frame limit, so only the first-frame cap can refuse it
    std::memcpy(frame.data() + 24, &announcedBytes, sizeof(announcedBytes)); // the payloadBytes field
    frame.resize(kFrameHeaderBytes);                                         // the payload is never sent
    socket.sendBytes(frame);
    // The server answers from the header alone, so this holds only if it did not wait for the payload.
    EXPECT_TRUE(socket.isClosedByPeer(kReadTimeout));
    EXPECT_EQ(waitForCounter(server, "protocol_errors", /*atLeast=*/1), 1);
}

TEST(NeighborFetchServer, AFeatureRequestThatDoesNotMatchTheServedTypesIsAProtocolError) {
    NeighborFetchServer server(makeConfig());
    const std::vector<std::pair<std::string, std::vector<FeatureSubRequest>>> cases = {
        {"a mask naming a store the type does not have",
         {FeatureSubRequest{/*subRequestId=*/1, kPackedOnlyType, kRaw, {4}}}},
        {"a feature type id past the served types",
         {FeatureSubRequest{/*subRequestId=*/1, /*featureTypeId=*/3, kRaw, {4}}}},
        {"no sub-requests", {}},
        {"a repeated sub-request id",
         {FeatureSubRequest{/*subRequestId=*/5, kNodeType, kRaw, {4}},
          FeatureSubRequest{/*subRequestId=*/5, kPackedOnlyType, kPacked, {6}}}},
    };
    for (const auto& [name, subRequests] : cases) {
        SCOPED_TRACE(name);
        TestSocket socket(/*host=*/"127.0.0.1", server.port());
        handshakeFeature(socket);
        socket.sendBytes(encodeFeatureRequest(/*requestId=*/8, subRequests));
        expectError(socket, ErrorCode::Protocol, /*requestId=*/8, /*thenClose=*/true);
    }
}

TEST(NeighborFetchServer, IdOutsideTheStoreFailsOnlyThatFrame) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeFeature(socket);

    // Ids 3 and 8 belong to partitions 0 and 2, 12 is past the last node, and -1 is negative.
    for (const int64_t badId : {int64_t{3}, int64_t{8}, int64_t{12}, int64_t{-1}}) {
        socket.sendBytes(encodeFeatureRequest(
            /*requestId=*/40, {FeatureSubRequest{/*subRequestId=*/1, kNodeType, kRaw, {4, badId}}}));
        expectError(socket, ErrorCode::LookupFailed, /*requestId=*/40, /*thenClose=*/false);
    }

    const std::vector<FeatureSubRequest> subRequests = threeFeatureSubRequests();
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/41, subRequests));
    const auto reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    expectReplyMatches(*reply, /*requestId=*/41, subRequests);
    EXPECT_TRUE(waitForValue(server, "feature_budget_bytes_in_use", [](int64_t bytes) { return bytes == 0; }));
}

TEST(NeighborFetchServer, ManyFeatureFramesInFlightAreAllAnswered) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeFeature(socket);

    constexpr uint64_t kFrameCount = 200;
    const std::vector<FeatureSubRequest> subRequests = threeFeatureSubRequests();
    for (uint64_t requestId = 0; requestId < kFrameCount; ++requestId) {
        socket.sendBytes(encodeFeatureRequest(requestId, subRequests));
    }
    std::set<uint64_t> seen;
    for (uint64_t i = 0; i < kFrameCount; ++i) {
        const auto reply = readFeatureReply(socket);
        ASSERT_TRUE(reply.has_value());
        expectReplyMatches(*reply, reply->header.requestId, subRequests);
        seen.insert(reply->header.requestId);
    }
    std::set<uint64_t> expected;
    for (uint64_t requestId = 0; requestId < kFrameCount; ++requestId) {
        expected.insert(requestId);
    }
    EXPECT_EQ(seen, expected);
}

TEST(NeighborFetchServer, FeatureBudgetQueuesResponsesAndServesThemAll) {
    NeighborFetchServerConfig config = makeConfig();
    config.maxInFlightFeatureResponseBytes = 4096;
    NeighborFetchServer server(std::move(config));

    constexpr int kSocketCount = 4;
    constexpr uint64_t kFramesPerSocket = 10;
    constexpr size_t kIdsPerFrame = 90;
    const std::vector<int64_t> owned{4, 5, 6, 7};
    std::vector<std::unique_ptr<TestSocket>> sockets;
    for (int i = 0; i < kSocketCount; ++i) {
        sockets.push_back(std::make_unique<TestSocket>(/*host=*/"127.0.0.1", server.port()));
        handshakeFeature(*sockets.back());
    }
    std::vector<std::vector<FeatureSubRequest>> requestByFrame;
    for (uint64_t frameIndex = 0; frameIndex < kFramesPerSocket; ++frameIndex) {
        std::vector<int64_t> ids;
        for (size_t i = 0; i < kIdsPerFrame; ++i) {
            ids.push_back(owned[(i + frameIndex) % owned.size()]);
        }
        requestByFrame.push_back({FeatureSubRequest{/*subRequestId=*/1, kNodeType, kLabels | kRaw | kPacked, ids}});
    }
    // The budget level is watched all the while: it must never pass the limit, and queued responses are counted as
    // they wait (takeCounters resets that count, so the sampler adds it up).
    std::atomic<bool> sampling{true};
    std::atomic<int64_t> peakBytesInUse{0};
    std::atomic<int64_t> budgetWaits{0};
    std::thread sampler([&] {
        while (sampling) {
            const std::map<std::string, int64_t> counters = server.takeCounters();
            budgetWaits += counters.at("feature_budget_waits");
            int64_t peak = peakBytesInUse;
            const int64_t inUse = counters.at("feature_budget_bytes_in_use");
            while (inUse > peak && !peakBytesInUse.compare_exchange_weak(peak, inUse)) {
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    });
    for (uint64_t frameIndex = 0; frameIndex < kFramesPerSocket; ++frameIndex) {
        for (auto& socket : sockets) {
            socket->sendBytes(encodeFeatureRequest(frameIndex, requestByFrame[frameIndex]));
        }
    }
    for (auto& socket : sockets) {
        for (uint64_t frameIndex = 0; frameIndex < kFramesPerSocket; ++frameIndex) {
            const auto reply = readFeatureReply(*socket);
            ASSERT_TRUE(reply.has_value());
            // One socket's frames come back in the order they were sent, since the budget is FIFO and each frame
            // is gathered and written whole.
            expectReplyMatches(*reply, reply->header.requestId, requestByFrame[reply->header.requestId]);
        }
    }
    sampling = false;
    sampler.join();
    EXPECT_GT(budgetWaits, 0);
    EXPECT_GT(peakBytesInUse, 0);
    EXPECT_LE(peakBytesInUse, 4096); // each response fits the limit, so no two are ever in flight together
    EXPECT_TRUE(waitForValue(server, "feature_budget_bytes_in_use", [](int64_t bytes) { return bytes == 0; }));
}

TEST(NeighborFetchServer, AResponseLargerThanTheBudgetIsServedAlone) {
    NeighborFetchServerConfig config = makeConfig();
    config.maxInFlightFeatureResponseBytes = 1024;
    NeighborFetchServer server(std::move(config));
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeFeature(socket);

    const std::vector<int64_t> owned{4, 5, 6, 7};
    std::vector<int64_t> ids;
    for (size_t i = 0; i < 1000; ++i) {
        ids.push_back(owned[i % owned.size()]);
    }
    const std::vector<FeatureSubRequest> subRequests{
        FeatureSubRequest{/*subRequestId=*/1, kNodeType, kLabels | kRaw | kPacked, ids}};
    for (uint64_t requestId = 0; requestId < 3; ++requestId) {
        socket.sendBytes(encodeFeatureRequest(requestId, subRequests));
    }
    for (uint64_t requestId = 0; requestId < 3; ++requestId) {
        const auto reply = readFeatureReply(socket);
        ASSERT_TRUE(reply.has_value());
        expectReplyMatches(*reply, requestId, subRequests);
        EXPECT_GT(reply->rows.size(), 32000U);
    }
    EXPECT_TRUE(waitForValue(server, "feature_budget_bytes_in_use", [](int64_t bytes) { return bytes == 0; }));
}

TEST(NeighborFetchServer, AResponseOverTheFrameLimitIsAProtocolErrorAndOneExactlyAtTheLimitIsServed) {
    NeighborFetchServerConfig config = makeConfig();
    config.maxFrameBytes = 8192;
    NeighborFetchServer server(std::move(config));
    const std::vector<int64_t> owned{4, 5, 6, 7};
    auto subRequestsWithRows = [&](size_t rows) {
        std::vector<int64_t> ids;
        for (size_t i = 0; i < rows; ++i) {
            ids.push_back(owned[i % owned.size()]);
        }
        return std::vector<FeatureSubRequest>{FeatureSubRequest{/*subRequestId=*/1, kNodeType, kRaw, ids}};
    };

    // 12-byte raw rows, one sub-response: payloadBytes = 32 + align8(12 x rows). 680 rows give 8,160 and exactly 8,192;
    // 681 rows give 8,172 -> 8,176 and 8,208 (the 32-byte header is not counted).
    TestSocket fits(/*host=*/"127.0.0.1", server.port());
    handshakeFeature(fits, /*maxFrameBytes=*/8192);
    fits.sendBytes(encodeFeatureRequest(/*requestId=*/1, subRequestsWithRows(/*rows=*/680)));
    const auto reply = readFeatureReply(fits);
    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(reply->header.payloadBytes, 8192U);
    expectReplyMatches(*reply, /*requestId=*/1, subRequestsWithRows(/*rows=*/680));

    TestSocket oneRowOver(/*host=*/"127.0.0.1", server.port());
    handshakeFeature(oneRowOver, /*maxFrameBytes=*/8192);
    oneRowOver.sendBytes(encodeFeatureRequest(/*requestId=*/2, subRequestsWithRows(/*rows=*/681)));
    expectError(oneRowOver, ErrorCode::Protocol, /*requestId=*/2, /*thenClose=*/true);
}

TEST(NeighborFetchServer, ConstructorRejectsBadFeatureConfigs) {
    NeighborFetchServerConfig unsorted = makeConfig();
    std::swap(unsorted.featureTypes[0], unsorted.featureTypes[1]);
    EXPECT_THROW(NeighborFetchServer server(std::move(unsorted)), std::invalid_argument);

    NeighborFetchServerConfig duplicate = makeConfig();
    duplicate.featureTypes[1].key = duplicate.featureTypes[0].key;
    EXPECT_THROW(NeighborFetchServer server(std::move(duplicate)), std::invalid_argument);

    NeighborFetchServerConfig noStore = makeConfig();
    noStore.featureTypes.push_back(ServedFeatureType{/*key=*/"zzz", std::nullopt, std::nullopt, std::nullopt});
    EXPECT_THROW(NeighborFetchServer server(std::move(noStore)), std::invalid_argument);

    NeighborFetchServerConfig int32Labels = makeConfig();
    int32Labels.featureTypes[kNodeType].nodeLabels->values =
        int32Labels.featureTypes[kNodeType].nodeLabels->values.to(torch::kInt32);
    EXPECT_THROW(NeighborFetchServer server(std::move(int32Labels)), std::invalid_argument);

    NeighborFetchServerConfig floatPacked = makeConfig();
    floatPacked.featureTypes[kNodeType].packed->values =
        floatPacked.featureTypes[kNodeType].packed->values.to(torch::kFloat32);
    EXPECT_THROW(NeighborFetchServer server(std::move(floatPacked)), std::invalid_argument);

    NeighborFetchServerConfig noFeatureThreads = makeConfig();
    noFeatureThreads.featureThreads = 0;
    EXPECT_THROW(NeighborFetchServer server(std::move(noFeatureThreads)), std::invalid_argument);

    NeighborFetchServerConfig zeroBudget = makeConfig();
    zeroBudget.maxInFlightFeatureResponseBytes = 0;
    EXPECT_THROW(NeighborFetchServer server(std::move(zeroBudget)), std::invalid_argument);

    for (const double seconds : {0.0, -1.0}) {
        NeighborFetchServerConfig badWriteDeadline = makeConfig();
        badWriteDeadline.writeStallTimeoutSeconds = seconds;
        EXPECT_THROW(NeighborFetchServer server(std::move(badWriteDeadline)), std::invalid_argument);
    }

    NeighborFetchServerConfig nonContiguous = makeConfig();
    nonContiguous.featureTypes[kNodeType].raw->values =
        nonContiguous.featureTypes[kNodeType].raw->values.transpose(0, 1);
    EXPECT_THROW(NeighborFetchServer server(std::move(nonContiguous)), c10::Error);
}

TEST(NeighborFetchServer, AServerWithNoFeatureTypesStillServesNeighbors) {
    NeighborFetchServerConfig config = makeConfig();
    config.featureTypes.clear();
    NeighborFetchServer server(std::move(config));
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socket);
    expectWorkingConnection(socket);

    TestSocket featureSocket(/*host=*/"127.0.0.1", server.port());
    sendFeatureHandshake(featureSocket, testFeatureFingerprint(/*types=*/{}, kPartitionCount));
    const auto ack = featureSocket.readFrame(kReadTimeout);
    ASSERT_TRUE(ack.has_value());
    EXPECT_EQ(ack->first.messageType, MessageType::HandshakeAck);
    featureSocket.sendBytes(encodeFeatureRequest(
        /*requestId=*/1, {FeatureSubRequest{/*subRequestId=*/1, /*featureTypeId=*/0, kRaw, {4}}}));
    expectError(featureSocket, ErrorCode::Protocol, /*requestId=*/1, /*thenClose=*/true);
}

TEST(NeighborFetchServer, AHugeAnnouncedPayloadCostsOnlyOneReadChunkAndIsFreedWhenThePeerLeaves) {
    NeighborFetchServer server(makeConfig());
    {
        TestSocket socket(/*host=*/"127.0.0.1", server.port());
        handshakeFeature(socket);
        std::vector<uint8_t> frame = encodeFeatureRequest(/*requestId=*/1, threeFeatureSubRequests());
        const uint64_t announcedBytes = 1ULL << 30; // under the 2 GiB frame limit; the peer sends 100 bytes of it
        std::memcpy(frame.data() + 24, &announcedBytes, sizeof(announcedBytes)); // the payloadBytes field
        frame.resize(kFrameHeaderBytes + 100);
        socket.sendBytes(frame);
        // The server has taken the header and is reading the payload: its request buffer holds the first 1 MiB chunk.
        EXPECT_TRUE(waitForValue(
            server, "request_buffer_bytes", [](int64_t bytes) { return bytes >= static_cast<int64_t>(kMiB); }));
        // An implementation that allocates the announced size would show 1 GiB here.
        EXPECT_LE(server.takeCounters().at("request_buffer_bytes"), static_cast<int64_t>(2 * kMiB));
    }
    EXPECT_TRUE(waitForValue(server, "open_connections", [](int64_t count) { return count == 0; }));
    EXPECT_TRUE(waitForValue(server, "request_buffer_bytes", [](int64_t bytes) { return bytes == 0; }));
}

namespace {

// A server whose one feature type "node/big" has 1 KiB rows, and a request for `rowCount` of them (a response of about
// rowCount KiB). The ids owned by partition 1 start at kLargeFirstId.
constexpr int64_t kLargeRowsPerPartition = 40960;
constexpr int64_t kLargeRawColumns = 256; // 1 KiB per row
constexpr int64_t kLargeFirstId = kPartitionIndex * kLargeRowsPerPartition;

NeighborFetchServerConfig makeLargeFeatureConfig(uint64_t budgetBytes,
                                                 int32_t featureThreads,
                                                 double writeStallTimeoutSeconds = 60.0) {
    NeighborFetchServerConfig config = makeConfig();
    config.featureTypes =
        makeLargeTestFeaturePartition(kPartitionIndex, kPartitionCount, kLargeRowsPerPartition, kLargeRawColumns);
    config.maxInFlightFeatureResponseBytes = budgetBytes;
    config.featureThreads = featureThreads;
    config.writeStallTimeoutSeconds = writeStallTimeoutSeconds;
    return config;
}

std::vector<uint8_t> largeFeatureRequest(uint64_t requestId, int64_t rowCount) {
    std::vector<int64_t> ids;
    ids.reserve(static_cast<size_t>(rowCount));
    for (int64_t row = 0; row < rowCount; ++row) {
        ids.push_back(kLargeFirstId + row);
    }
    return encodeFeatureRequest(requestId, {FeatureSubRequest{/*subRequestId=*/1, /*featureTypeId=*/0, kRaw, ids}});
}

void handshakeLargeFeature(TestSocket& socket) {
    sendFeatureHandshake(
        socket,
        testFeatureFingerprint(
            makeLargeTestFeaturePartition(kPartitionIndex, kPartitionCount, /*rowsPerPartition=*/1, kLargeRawColumns),
            kPartitionCount));
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::HandshakeAck);
}

// A holder that asks for a 40 MiB response and never reads it (so it is half written: its receive buffer is 64 KiB and
// the server's send buffer is at most 4 MiB), against a 48 MiB budget.
class StalledHolder {
public:
    explicit StalledHolder(NeighborFetchServer& server) {
        constexpr int kSmallReceiveBufferBytes = 64 << 10;
        holder = std::make_unique<TestSocket>(/*host=*/"127.0.0.1", server.port(), kSmallReceiveBufferBytes);
        handshakeLargeFeature(*holder);
        holder->sendBytes(largeFeatureRequest(/*requestId=*/1, kLargeRowsPerPartition));
        const bool held = waitForValue(server, "feature_budget_bytes_in_use", [](int64_t bytes) {
            return bytes >= static_cast<int64_t>(40 * kMiB);
        });
        EXPECT_TRUE(held);
        // The server has started writing the response; the rest cannot fit in the buffers, so it stays half written.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (holder->availableBytes() < 4096 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        EXPECT_GE(holder->availableBytes(), 4096);
    }

    std::unique_ptr<TestSocket> holder;
};

// The holder, and a second socket whose 40 MiB request must wait for the budget.
class StalledHolderAndWaiter : public StalledHolder {
public:
    explicit StalledHolderAndWaiter(NeighborFetchServer& server) : StalledHolder(server) {
        waiter = std::make_unique<TestSocket>(/*host=*/"127.0.0.1", server.port());
        handshakeLargeFeature(*waiter);
        waiter->sendBytes(largeFeatureRequest(/*requestId=*/2, kLargeRowsPerPartition));
        EXPECT_GE(waitForCounter(server, "feature_budget_waits", /*atLeast=*/1), 1);
    }

    std::unique_ptr<TestSocket> waiter;
};

} // namespace

TEST(NeighborFetchServer, AWaitingGatherIsServedWhenThePeerHoldingTheBudgetCloses) {
    NeighborFetchServer server(makeLargeFeatureConfig(/*budgetBytes=*/48 * kMiB, /*featureThreads=*/2));
    StalledHolderAndWaiter peers(server);
    peers.holder.reset(); // the server's write to it fails and its budget goes back

    const auto reply = readFeatureReply(*peers.waiter, std::chrono::seconds(30));
    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(reply->header.requestId, 2U);
    ASSERT_EQ(reply->entries.size(), 1U);
    EXPECT_EQ(reply->entries[0].rowCount, static_cast<uint64_t>(kLargeRowsPerPartition));
    EXPECT_EQ(reply->rows.size(), static_cast<size_t>(kLargeRowsPerPartition * kLargeRawColumns * 4));
    // Row 5 is id kLargeFirstId + 5, and that is its first value.
    float value = 0;
    std::memcpy(&value, reply->rows.data() + 5 * kLargeRawColumns * 4, sizeof(value));
    EXPECT_EQ(value, static_cast<float>(kLargeFirstId + 5));
    EXPECT_TRUE(waitForValue(server, "feature_budget_bytes_in_use", [](int64_t bytes) { return bytes == 0; }));
}

TEST(NeighborFetchServer, StopCompletesWithAHalfWrittenResponseAndAGatherWaitingOnTheBudget) {
    NeighborFetchServer server(makeLargeFeatureConfig(/*budgetBytes=*/48 * kMiB, /*featureThreads=*/2));
    StalledHolderAndWaiter peers(server);

    const auto start = std::chrono::steady_clock::now();
    server.stop();
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(5));

    // The waiting request never ran, so the waiter's connection only has the GOODBYE to read.
    const auto frame = peers.waiter->readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    EXPECT_EQ(frame->first.messageType, MessageType::Goodbye);
    EXPECT_TRUE(peers.holder->isClosedByPeer(std::chrono::seconds(20)));
}

TEST(NeighborFetchServer, NeighborRequestsAreAnsweredWhileAFeatureResponseIsStalledOnAPeer) {
    NeighborFetchServer server(makeLargeFeatureConfig(/*budgetBytes=*/48 * kMiB, /*featureThreads=*/2));
    StalledHolder holder(server);

    TestSocket neighborSocket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(neighborSocket);
    const std::vector<NeighborSubRequest> subRequests = twoSubRequests();
    neighborSocket.sendBytes(encodeNeighborRequest(/*requestId=*/11, /*withEdgeIds=*/true, subRequests));
    const std::vector<NeighborSubResponse> subResponses =
        readSubResponses(neighborSocket, /*expectedRequestId=*/11, /*hasEdgeIds=*/std::nullopt);
    ASSERT_EQ(subResponses.size(), 2U);
    for (size_t i = 0; i < subRequests.size(); ++i) {
        expectSameSubResponse(subResponses[i], referenceResponse(subRequests[i], /*withEdgeIds=*/true));
    }
    EXPECT_EQ(subResponses[0].counts, (std::vector<int64_t>{2, 2, 2}));
    // The feature response is still stuck behind the peer that does not read: its budget is still held.
    EXPECT_GE(server.takeCounters().at("feature_budget_bytes_in_use"), static_cast<int64_t>(40 * kMiB));
}

// Neighbor lookups have a pool of their own: feature gathers that occupy every feature thread do not delay them.
TEST(NeighborFetchServer, NeighborRequestsAreAnsweredWhileEveryFeatureThreadIsBusy) {
    std::atomic<int32_t> busyThreads{0};
    std::promise<void> release;
    const std::shared_future<void> released = release.get_future().share();
    NeighborFetchServerConfig config = makeConfig();
    config.featureThreads = 2;
    NeighborFetchServer server(std::move(config));
    // Runs first on scope exit, so the feature threads are free again before the server stops.
    const std::unique_ptr<std::promise<void>, void (*)(std::promise<void>*)> releaseOnExit(
        &release, [](std::promise<void>* promise) { promise->set_value(); });
    for (int32_t i = 0; i < 2; ++i) {
        server.runOnFeaturePoolForTesting([&busyThreads, released] {
            busyThreads.fetch_add(1);
            released.wait();
        });
    }
    const auto deadline = std::chrono::steady_clock::now() + kReadTimeout;
    while (busyThreads.load() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(busyThreads.load(), 2);

    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socket);
    const std::vector<NeighborSubRequest> subRequests = twoSubRequests();
    socket.sendBytes(encodeNeighborRequest(/*requestId=*/11, /*withEdgeIds=*/true, subRequests));
    const std::vector<NeighborSubResponse> subResponses =
        readSubResponses(socket, /*expectedRequestId=*/11, /*hasEdgeIds=*/std::nullopt);
    ASSERT_EQ(subResponses.size(), 2U);
    for (size_t i = 0; i < subRequests.size(); ++i) {
        expectSameSubResponse(subResponses[i], referenceResponse(subRequests[i], /*withEdgeIds=*/true));
    }
}

// A connection that closes while its gather waits for the budget must not get that gather run when the budget frees.
TEST(NeighborFetchServer, AGatherWaitingOnTheBudgetIsDroppedWhenItsConnectionCloses) {
    NeighborFetchServer server(makeLargeFeatureConfig(/*budgetBytes=*/48 * kMiB, /*featureThreads=*/2));
    StalledHolderAndWaiter peers(server);
    peers.waiter.reset();
    ASSERT_TRUE(waitForValue(server, "open_connections", [](int64_t count) { return count == 1; }));
    server.takeCounters();
    peers.holder.reset(); // the 40 MiB it holds go back to the budget
    // A granted gather would hold 40 MiB until it has run and given them back, so the budget is idle only without one.
    // The counters reset when read, so the skipped gathers are added up as the budget is polled.
    int64_t skippedGathers = 0;
    int64_t openConnections = 1;
    int64_t budgetBytesInUse = 1;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while ((openConnections != 0 || budgetBytesInUse != 0) && std::chrono::steady_clock::now() < deadline) {
        const std::map<std::string, int64_t> counters = server.takeCounters();
        skippedGathers += counters.at("feature_gathers_skipped");
        openConnections = counters.at("open_connections");
        budgetBytesInUse = counters.at("feature_budget_bytes_in_use");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    EXPECT_EQ(openConnections, 0);
    EXPECT_EQ(budgetBytesInUse, 0);
    EXPECT_EQ(skippedGathers, 0);
}

// A connection the server closes ends for its peer at once, also when a forked child holds a copy of the descriptor.
TEST(NeighborFetchServer, AClosedConnectionEndsForItsPeerWhileAForkedChildHoldsTheDescriptors) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socket);

    int releasePipe[2];
    ASSERT_EQ(::pipe(releasePipe), 0);
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        // Only async-signal-safe calls: block until the parent releases us, then leave without running gtest teardown.
        ::close(releasePipe[1]);
        char byte = 0;
        const ssize_t ignored = ::read(releasePipe[0], &byte, 1);
        static_cast<void>(ignored);
        ::_exit(0);
    }
    ::close(releasePipe[0]);

    socket.sendBytes(encodeGoodbye(/*requestId=*/0));
    const bool ended = socket.isClosedByPeer(kReadTimeout);

    ::close(releasePipe[1]);
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, /*options=*/0), child);
    EXPECT_TRUE(WIFEXITED(status));
    EXPECT_TRUE(ended);
}

// Reads exactly `byteCount` bytes, at most `chunkBytes` at a time with `pause` between reads.
bool readSlowly(TestSocket& socket, size_t byteCount, size_t chunkBytes, std::chrono::milliseconds pause) {
    std::vector<uint8_t> buffer(chunkBytes);
    size_t received = 0;
    while (received < byteCount) {
        const std::optional<ssize_t> chunk = socket.readSome(
            /*timeout=*/std::chrono::seconds(20), buffer.data(), std::min(chunkBytes, byteCount - received));
        if (!chunk.has_value() || *chunk == 0) {
            return false;
        }
        received += static_cast<size_t>(*chunk);
        std::this_thread::sleep_for(pause); // pacing the reader, not ordering anything
    }
    return true;
}

TEST(NeighborFetchServer, AStalledPeerIsClosedAfterTheWriteDeadlineAndTheWaiterBehindItIsServed) {
    // The 5 s deadline is far longer than the setup below, so the setup's counter polls (which reset the delta
    // counters) cannot see the close; only the polling in this test does.
    constexpr double kStallTimeoutSeconds = 5.0;
    NeighborFetchServer server(makeLargeFeatureConfig(
        /*budgetBytes=*/48 * kMiB, /*featureThreads=*/2, /*writeStallTimeoutSeconds=*/kStallTimeoutSeconds));
    StalledHolderAndWaiter peers(server);
    const auto start = std::chrono::steady_clock::now();

    // Nothing closes the holder but the write deadline.
    EXPECT_EQ(waitForCounter(server, "write_stall_closes", /*atLeast=*/1), 1);
    // The close comes at the last progress plus one timeout (the progress stopped before `start`), not at twice that.
    const std::chrono::duration<double> closedAfter = std::chrono::steady_clock::now() - start;
    EXPECT_LT(closedAfter.count(), 1.8 * kStallTimeoutSeconds);
    const auto reply = readFeatureReply(*peers.waiter, std::chrono::seconds(30));
    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(reply->header.requestId, 2U);
    EXPECT_EQ(reply->rows.size(), static_cast<size_t>(kLargeRowsPerPartition * kLargeRawColumns * 4));
    EXPECT_TRUE(peers.holder->isClosedByPeer(std::chrono::seconds(20)));
    EXPECT_TRUE(waitForValue(server, "feature_budget_bytes_in_use", [](int64_t bytes) { return bytes == 0; }));
}

TEST(NeighborFetchServer, APeerThatReadsSlowlyButKeepsReadingIsNotClosedByTheWriteDeadline) {
    constexpr double kStallTimeoutSeconds = 2.0;
    NeighborFetchServer server(makeLargeFeatureConfig(
        /*budgetBytes=*/48 * kMiB, /*featureThreads=*/2, /*writeStallTimeoutSeconds=*/kStallTimeoutSeconds));
    constexpr int kSmallReceiveBufferBytes = 64 << 10;
    TestSocket socket(/*host=*/"127.0.0.1", server.port(), kSmallReceiveBufferBytes);
    handshakeLargeFeature(socket);
    constexpr int64_t kRowCount = kLargeRowsPerPartition; // a 40 MiB response
    socket.sendBytes(largeFeatureRequest(/*requestId=*/1, kRowCount));

    const auto start = std::chrono::steady_clock::now();
    const size_t responseBytes = 64 + static_cast<size_t>(kRowCount * kLargeRawColumns * 4);
    // At most 128 KiB per read (the receive buffer), 20 ms apart: about 320 reads and over 6 s in total, which is
    // three deadlines, but never a deadline without progress.
    EXPECT_TRUE(readSlowly(socket, responseBytes, /*chunkBytes=*/1 << 20, /*pause=*/std::chrono::milliseconds(20)));
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_GT(elapsed.count(), 2 * kStallTimeoutSeconds);
    EXPECT_EQ(server.takeCounters().at("write_stall_closes"), 0);
}

TEST(NeighborFetchServer, ANeighborConnectionWhosePeerDoesNotReadIsNotClosedByTheWriteDeadline) {
    constexpr double kStallTimeoutSeconds = 0.3;
    NeighborFetchServerConfig config = makeConfig();
    config.writeStallTimeoutSeconds = kStallTimeoutSeconds;
    NeighborFetchServer server(std::move(config));
    constexpr int kSmallReceiveBufferBytes = 64 << 10;
    TestSocket socket(/*host=*/"127.0.0.1", server.port(), kSmallReceiveBufferBytes);
    handshakeNeighbor(socket);
    // About 300,000 ids: a response of roughly 12 MB, more than the socket buffers hold.
    std::vector<NeighborSubRequest> subRequests{
        NeighborSubRequest{/*subRequestId=*/1, /*edgeTypeId=*/0, /*requestedNeighborsPerId=*/5, {}}};
    const std::vector<int64_t> owned{4, 5, 6, 7};
    for (size_t i = 0; i < 300000; ++i) {
        subRequests[0].ids.push_back(owned[i % owned.size()]);
    }
    socket.sendBytes(encodeNeighborRequest(/*requestId=*/1, /*withEdgeIds=*/true, subRequests));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (socket.availableBytes() < 4096 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    ASSERT_GE(socket.availableBytes(), 4096); // the server is writing and the rest cannot fit: the write is stalled

    // Let ten stall periods pass with the peer not reading. A feature connection would be closed after one.
    int64_t stallCloses = 0;
    const auto stallEnd = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < stallEnd) {
        stallCloses += server.takeCounters().at("write_stall_closes");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_EQ(stallCloses, 0);
    EXPECT_EQ(server.takeCounters().at("open_connections"), 1);

    // The peer now reads, and gets the whole response.
    const std::vector<NeighborSubResponse> subResponses =
        readSubResponses(socket, /*expectedRequestId=*/1, /*hasEdgeIds=*/std::nullopt);
    ASSERT_EQ(subResponses.size(), 1U);
    EXPECT_EQ(subResponses[0].counts.size(), subRequests[0].ids.size());
}

namespace {

// Partition 1 of 3 of the standard fixture plus "node/zero": a zero-column raw store and a 2-byte packed store.
std::vector<ServedFeatureType> zeroWidthFeatureTypes() {
    std::vector<ServedFeatureType> types = makeTestFeaturePartition(kPartitionIndex, kPartitionCount);
    const TestIdRange owned = testIdRange(kTestFeatureNodeCount, kPartitionIndex, kPartitionCount);
    ServedFeatureType zero;
    zero.key = "node/zero";
    zero.raw = FeatureStoreColumns{torch::zeros({owned.end - owned.begin, 0}, torch::kFloat32), owned.begin};
    zero.packed = FeatureStoreColumns{
        test_feature_detail::fillRows(owned,
                                      /*columns=*/2,
                                      torch::kUInt8,
                                      [](int64_t id, int64_t column) { return (5 * id + column) % 256; }),
        owned.begin};
    types.push_back(std::move(zero)); // "node/zero" sorts after "node/packed_only"
    return types;
}

constexpr uint32_t kZeroType = 3;

void handshakeZeroWidth(TestSocket& socket) {
    sendFeatureHandshake(socket, testFeatureFingerprint(zeroWidthFeatureTypes(), kPartitionCount));
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::HandshakeAck);
}

NeighborFetchServerConfig makeZeroWidthConfig() {
    NeighborFetchServerConfig config = makeConfig();
    config.featureTypes = zeroWidthFeatureTypes();
    return config;
}

} // namespace

TEST(NeighborFetchServer, AMaskOfOnlyAZeroWidthStoreIsAnsweredWithRowsOfNoBytes) {
    NeighborFetchServer server(makeZeroWidthConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeZeroWidth(socket);

    socket.sendBytes(encodeFeatureRequest(
        /*requestId=*/1, {FeatureSubRequest{/*subRequestId=*/9, kZeroType, kRaw, {4, 5, 6}}}));
    auto reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    ASSERT_EQ(reply->entries.size(), 1U);
    EXPECT_EQ(reply->entries[0].subRequestId, 9U);
    EXPECT_EQ(reply->entries[0].status, 0U);
    EXPECT_EQ(reply->entries[0].rowCount, 3U);
    EXPECT_EQ(reply->entries[0].rowBytes, 0U);
    EXPECT_TRUE(reply->rows.empty());
    EXPECT_EQ(reply->header.payloadBytes, 32U); // 32 x 1 sub-response, no rows

    // The ids of a zero-width store are still checked.
    socket.sendBytes(encodeFeatureRequest(
        /*requestId=*/2, {FeatureSubRequest{/*subRequestId=*/9, kZeroType, kRaw, {4, 12}}}));
    expectError(socket, ErrorCode::LookupFailed, /*requestId=*/2, /*thenClose=*/false);
}

TEST(NeighborFetchServer, ASubRequestWithNoIdsIsAnsweredWithNoRowsAloneAndNextToAFullOne) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeFeature(socket);

    const std::vector<FeatureSubRequest> alone{FeatureSubRequest{/*subRequestId=*/1, kNodeType, kRaw, {}}};
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/1, alone));
    auto reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(reply->entries.at(0).rowCount, 0U);
    EXPECT_EQ(reply->entries.at(0).rowBytes, 12U);
    EXPECT_TRUE(reply->rows.empty());

    const std::vector<FeatureSubRequest> mixed{FeatureSubRequest{/*subRequestId=*/1, kNodeType, kRaw, {}},
                                               FeatureSubRequest{/*subRequestId=*/2, kNodeType, kRaw, {4, 5}},
                                               FeatureSubRequest{/*subRequestId=*/3, kPackedOnlyType, kPacked, {}}};
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/2, mixed));
    reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    expectReplyMatches(*reply, /*requestId=*/2, mixed);
    EXPECT_EQ(reply->rows.size(), 24U);
}

// ---- Framing: the server reads into a per-connection buffer and handles every complete frame in it. ----------------

namespace {

constexpr size_t kServerInputBufferBytes = 64 * 1024; // kInputBufferBytes in neighbor_fetch_server.cpp
constexpr size_t kHandshakeAckFrameBytes = 48;

// A request for `idCount` copies of node 4 on edge type "a": 32 + 32 + 8 * idCount bytes.
std::vector<NeighborSubRequest> repeatedIdSubRequests(size_t idCount) {
    return {NeighborSubRequest{/*subRequestId=*/1,
                               /*edgeTypeId=*/0,
                               /*requestedNeighborsPerId=*/5,
                               std::vector<int64_t>(idCount, /*value=*/4)}};
}

std::vector<uint8_t> repeatedIdRequest(uint64_t requestId, size_t idCount) {
    return encodeNeighborRequest(requestId, /*withEdgeIds=*/false, repeatedIdSubRequests(idCount));
}

// Sends the first `splitAt` bytes, lets the server read them on their own, then sends the rest.
void sendSplit(TestSocket& socket, const std::vector<uint8_t>& bytes, size_t splitAt) {
    socket.sendBytes(std::vector<uint8_t>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(splitAt)));
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    socket.sendBytes(std::vector<uint8_t>(bytes.begin() + static_cast<std::ptrdiff_t>(splitAt), bytes.end()));
}

// Reads `count` NEIGHBOR_RESPONSE frames (they may arrive in any order) and checks each is the right answer to a
// request of `idCount` repeated ids; returns the request ids seen.
std::multiset<uint64_t> expectRepeatedIdResponses(TestSocket& socket, size_t count, size_t idCount) {
    const NeighborSubResponse expected = referenceResponse(repeatedIdSubRequests(idCount)[0], /*withEdgeIds=*/false);
    std::multiset<uint64_t> requestIds;
    for (size_t index = 0; index < count; ++index) {
        const auto frame = socket.readFrame(kReadTimeout);
        EXPECT_TRUE(frame.has_value());
        if (!frame.has_value()) {
            break;
        }
        EXPECT_EQ(frame->first.messageType, MessageType::NeighborResponse);
        requestIds.insert(frame->first.requestId);
        std::vector<NeighborSubResponse> subResponses;
        EXPECT_EQ(decodeNeighborResponse(frame->first, frame->second.data(), frame->second.size(), subResponses).status,
                  DecodeStatus::Ok);
        EXPECT_EQ(subResponses.size(), 1U);
        if (subResponses.size() == 1) {
            expectSameSubResponse(subResponses[0], expected);
        }
    }
    return requestIds;
}

} // namespace

TEST(NeighborFetchServerFraming, HandshakeSplitAtEveryByteOffsetIsAnswered) {
    NeighborFetchServer server(makeConfig());
    const std::vector<uint8_t> handshake = neighborHandshakeFrame(/*requestId=*/0);
    for (size_t splitAt = 1; splitAt < handshake.size(); ++splitAt) {
        SCOPED_TRACE(splitAt);
        TestSocket socket(/*host=*/"127.0.0.1", server.port());
        sendSplit(socket, handshake, splitAt);
        const auto ack = socket.readFrame(kReadTimeout);
        ASSERT_TRUE(ack.has_value());
        EXPECT_EQ(ack->first.messageType, MessageType::HandshakeAck);
        expectWorkingConnection(socket);
    }
    EXPECT_EQ(server.takeCounters().at("protocol_errors"), 0);
}

TEST(NeighborFetchServerFraming, RequestSplitAtEveryByteOffsetIsAnswered) {
    NeighborFetchServer server(makeConfig());
    const std::vector<NeighborSubRequest> subRequests = twoSubRequests();
    const std::vector<uint8_t> request = encodeNeighborRequest(/*requestId=*/11, /*withEdgeIds=*/true, subRequests);
    for (size_t splitAt = 1; splitAt < request.size(); ++splitAt) {
        SCOPED_TRACE(splitAt); // 32 is the end of the header
        TestSocket socket(/*host=*/"127.0.0.1", server.port());
        handshakeNeighbor(socket);
        sendSplit(socket, request, splitAt);
        const std::vector<NeighborSubResponse> subResponses =
            readSubResponses(socket, /*expectedRequestId=*/11, /*hasEdgeIds=*/std::nullopt);
        ASSERT_EQ(subResponses.size(), subRequests.size());
        for (size_t i = 0; i < subRequests.size(); ++i) {
            expectSameSubResponse(subResponses[i], referenceResponse(subRequests[i], /*withEdgeIds=*/true));
        }
    }
    EXPECT_EQ(server.takeCounters().at("protocol_errors"), 0);
}

TEST(NeighborFetchServerFraming, FeatureRequestSplitAtEveryByteOffsetIsAnswered) {
    NeighborFetchServer server(makeConfig());
    const std::vector<FeatureSubRequest> subRequests = threeFeatureSubRequests();
    const std::vector<uint8_t> request = encodeFeatureRequest(/*requestId=*/5, subRequests);
    for (size_t splitAt = 1; splitAt < request.size(); ++splitAt) {
        SCOPED_TRACE(splitAt);
        TestSocket socket(/*host=*/"127.0.0.1", server.port());
        handshakeFeature(socket);
        sendSplit(socket, request, splitAt);
        const auto reply = readFeatureReply(socket);
        ASSERT_TRUE(reply.has_value());
        expectReplyMatches(*reply, /*requestId=*/5, subRequests);
    }
    EXPECT_EQ(server.takeCounters().at("protocol_errors"), 0);
}

TEST(NeighborFetchServerFraming, RequestsAroundTheInputBufferSizeAreAnsweredWhereverTheyAreSplit) {
    NeighborFetchServer server(makeConfig());
    // A frame is 64 + 8 * idCount bytes: 8184 ids fill the buffer exactly, one id less leaves 8 bytes, one more does
    // not fit and its payload is read straight into its own buffer; 20000 ids is a request far over the buffer.
    for (const size_t idCount : {size_t{8183}, size_t{8184}, size_t{8185}, size_t{20000}}) {
        SCOPED_TRACE(idCount);
        const std::vector<uint8_t> request = repeatedIdRequest(/*requestId=*/21, idCount);
        const size_t expectedFrameBytes = 64 + 8 * idCount;
        ASSERT_EQ(request.size(), expectedFrameBytes);
        if (idCount == 8184) {
            ASSERT_EQ(request.size(), kServerInputBufferBytes);
        }
        const std::vector<size_t> splits{1,
                                         kFrameHeaderBytes - 1,
                                         kFrameHeaderBytes,
                                         kFrameHeaderBytes + 1,
                                         kServerInputBufferBytes - 1,
                                         kServerInputBufferBytes,
                                         kServerInputBufferBytes + 1,
                                         request.size() - 1};
        for (const size_t splitAt : splits) {
            SCOPED_TRACE(splitAt);
            if (splitAt >= request.size()) {
                continue;
            }
            TestSocket socket(/*host=*/"127.0.0.1", server.port());
            handshakeNeighbor(socket);
            sendSplit(socket, request, splitAt);
            EXPECT_EQ(expectRepeatedIdResponses(socket, /*count=*/1, idCount), std::multiset<uint64_t>{21});
            // Whole, in one write, and followed by a small request in the same write.
            std::vector<uint8_t> twoFrames = request;
            const std::vector<uint8_t> small = repeatedIdRequest(/*requestId=*/22, /*idCount=*/3);
            twoFrames.insert(twoFrames.end(), small.begin(), small.end());
            socket.sendBytes(twoFrames);
            const auto first = socket.readFrame(kReadTimeout);
            const auto second = socket.readFrame(kReadTimeout);
            ASSERT_TRUE(first.has_value());
            ASSERT_TRUE(second.has_value());
            EXPECT_EQ(std::multiset<uint64_t>({first->first.requestId, second->first.requestId}),
                      (std::multiset<uint64_t>{21, 22}));
        }
    }
    EXPECT_EQ(server.takeCounters().at("protocol_errors"), 0);
}

TEST(NeighborFetchServerFraming, ManyFramesInOneWriteAreAllAnswered) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socket);
    constexpr uint64_t kFrameCount = 300;
    std::vector<uint8_t> bytes;
    std::multiset<uint64_t> expectedIds;
    for (uint64_t requestId = 1; requestId <= kFrameCount; ++requestId) {
        const std::vector<uint8_t> frame = repeatedIdRequest(requestId, /*idCount=*/3);
        bytes.insert(bytes.end(), frame.begin(), frame.end());
        expectedIds.insert(requestId);
    }
    socket.sendBytes(bytes);
    EXPECT_EQ(expectRepeatedIdResponses(socket, kFrameCount, /*idCount=*/3), expectedIds);
    EXPECT_EQ(server.takeCounters().at("frames"), static_cast<int64_t>(kFrameCount));
}

TEST(NeighborFetchServerFraming, ALargeFrameBetweenSmallFramesInOneWriteIsAnsweredAndSoAreTheOthers) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socket);
    // The sub-request ids differ per frame size, so each reply is checked by its size.
    std::vector<uint8_t> bytes;
    const std::vector<std::pair<uint64_t, size_t>> frames{{1, 3}, {2, 20000}, {3, 5}, {4, 8185}, {5, 1}};
    for (const auto& [requestId, idCount] : frames) {
        const std::vector<uint8_t> frame = repeatedIdRequest(requestId, idCount);
        bytes.insert(bytes.end(), frame.begin(), frame.end());
    }
    sendSplit(socket, bytes, /*splitAt=*/kServerInputBufferBytes + 7);
    std::map<uint64_t, size_t> countsByRequestId;
    for (size_t index = 0; index < frames.size(); ++index) {
        const auto frame = socket.readFrame(kReadTimeout);
        ASSERT_TRUE(frame.has_value());
        std::vector<NeighborSubResponse> subResponses;
        ASSERT_EQ(decodeNeighborResponse(frame->first, frame->second.data(), frame->second.size(), subResponses).status,
                  DecodeStatus::Ok);
        ASSERT_EQ(subResponses.size(), 1U);
        countsByRequestId[frame->first.requestId] = subResponses[0].counts.size();
    }
    const std::map<uint64_t, size_t> expectedCounts{{1, 3}, {2, 20000}, {3, 5}, {4, 8185}, {5, 1}};
    EXPECT_EQ(countsByRequestId, expectedCounts);
}

TEST(NeighborFetchServerFraming, BufferedFramesStillHonorThePerConnectionLimits) {
    // With one frame in service at a time, or with almost no queued response bytes allowed, reading pauses after every
    // frame. The frames already in the buffer must be handled as the pause lifts, in the same write as they came.
    for (const bool limitFrames : {true, false}) {
        SCOPED_TRACE(limitFrames);
        NeighborFetchServerConfig config = makeConfig();
        if (limitFrames) {
            config.maxFramesInServicePerConnection = 1;
        } else {
            config.maxQueuedResponseBytesPerConnection = 1;
        }
        NeighborFetchServer server(std::move(config));
        TestSocket socket(/*host=*/"127.0.0.1", server.port());
        handshakeNeighbor(socket);
        constexpr uint64_t kFrameCount = 60;
        std::vector<uint8_t> bytes;
        std::multiset<uint64_t> expectedIds;
        for (uint64_t requestId = 1; requestId <= kFrameCount; ++requestId) {
            const std::vector<uint8_t> frame = repeatedIdRequest(requestId, /*idCount=*/3);
            bytes.insert(bytes.end(), frame.begin(), frame.end());
            expectedIds.insert(requestId);
        }
        socket.sendBytes(bytes);
        EXPECT_EQ(expectRepeatedIdResponses(socket, kFrameCount, /*idCount=*/3), expectedIds);
    }
}

TEST(NeighborFetchServerFraming, GoodbyeInTheMiddleOfBufferedFramesStopsHandlingTheRest) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socket);
    std::vector<uint8_t> bytes = encodeGoodbye(/*requestId=*/0);
    const std::vector<uint8_t> request = repeatedIdRequest(/*requestId=*/9, /*idCount=*/3);
    bytes.insert(bytes.end(), request.begin(), request.end());
    socket.sendBytes(bytes);
    EXPECT_TRUE(socket.isClosedByPeer(kReadTimeout));
    EXPECT_EQ(server.takeCounters().at("frames"), 0);
}

TEST(NeighborFetchServerFraming, ABadFrameAfterAGoodFrameInOneWriteFailsTheConnectionWithAnError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(socket);
    std::vector<uint8_t> bytes = repeatedIdRequest(/*requestId=*/1, /*idCount=*/3);
    const std::vector<uint8_t> bad = makeMalformedFrame(MalformedFrame::WrongMagic);
    bytes.insert(bytes.end(), bad.begin(), bad.end());
    socket.sendBytes(bytes);
    // The ERROR may or may not be preceded by the answer to the good frame, which races with the failure.
    std::set<MessageType> seen;
    while (const auto frame = socket.readFrame(kReadTimeout)) {
        seen.insert(frame->first.messageType);
    }
    EXPECT_EQ(seen.count(MessageType::Error), 1U);
    EXPECT_EQ(server.takeCounters().at("protocol_errors"), 1);
}

// ---- Gathered writes: small responses queued behind a write go out together. -------------------------------------

TEST(NeighborFetchServerGatheredWrites, ResponsesQueuedBehindAStalledWriteArriveIntactAndAreCounted) {
    NeighborFetchServer server(makeConfig());
    // A small receive buffer and no reading: the first write stalls and later responses queue behind it.
    TestSocket socket(/*host=*/"127.0.0.1", server.port(), /*receiveBufferBytes=*/4096);
    handshakeNeighbor(socket);
    constexpr uint64_t kFrameCount = 300;
    // Mostly 400-id requests (about 9.6 KB responses, gathered); one 40000-id request in the middle, a response too
    // large to be gathered (over 256 KiB of payload), which goes out alone.
    constexpr uint64_t kLargeRequestId = 150;
    std::vector<uint8_t> bytes;
    for (uint64_t requestId = 1; requestId <= kFrameCount; ++requestId) {
        const std::vector<uint8_t> frame =
            repeatedIdRequest(requestId, requestId == kLargeRequestId ? size_t{40000} : size_t{400});
        bytes.insert(bytes.end(), frame.begin(), frame.end());
    }
    socket.sendBytes(bytes);
    std::this_thread::sleep_for(std::chrono::milliseconds(300)); // the responses have queued up
    const NeighborSubResponse expectedSmall =
        referenceResponse(repeatedIdSubRequests(/*idCount=*/400)[0], /*withEdgeIds=*/false);
    const NeighborSubResponse expectedLarge =
        referenceResponse(repeatedIdSubRequests(/*idCount=*/40000)[0], /*withEdgeIds=*/false);
    std::multiset<uint64_t> requestIds;
    uint64_t bytesRead = 0;
    for (uint64_t index = 0; index < kFrameCount; ++index) {
        const auto frame = socket.readFrame(std::chrono::seconds(20));
        ASSERT_TRUE(frame.has_value());
        bytesRead += kFrameHeaderBytes + frame->second.size();
        requestIds.insert(frame->first.requestId);
        std::vector<NeighborSubResponse> subResponses;
        ASSERT_EQ(decodeNeighborResponse(frame->first, frame->second.data(), frame->second.size(), subResponses).status,
                  DecodeStatus::Ok);
        ASSERT_EQ(subResponses.size(), 1U);
        expectSameSubResponse(subResponses[0],
                              frame->first.requestId == kLargeRequestId ? expectedLarge : expectedSmall);
    }
    std::multiset<uint64_t> expectedIds;
    for (uint64_t requestId = 1; requestId <= kFrameCount; ++requestId) {
        expectedIds.insert(requestId);
    }
    EXPECT_EQ(requestIds, expectedIds);
    // Every byte the server wrote is counted once: the HANDSHAKE_ACK and the responses.
    int64_t bytesSent = 0;
    EXPECT_TRUE(waitForValue(server, "bytes_sent", [&](int64_t delta) {
        bytesSent += delta;
        return bytesSent >= static_cast<int64_t>(bytesRead + kHandshakeAckFrameBytes);
    }));
    EXPECT_EQ(bytesSent, static_cast<int64_t>(bytesRead + kHandshakeAckFrameBytes));
}

TEST(NeighborFetchServerGatheredWrites, FeatureResponsesGiveTheirBudgetBackWhenWrittenTogether) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port(), /*receiveBufferBytes=*/4096);
    handshakeFeature(socket);
    constexpr uint64_t kFrameCount = 100;
    const std::vector<FeatureSubRequest> subRequests = threeFeatureSubRequests();
    std::vector<uint8_t> bytes;
    for (uint64_t requestId = 1; requestId <= kFrameCount; ++requestId) {
        const std::vector<uint8_t> frame = encodeFeatureRequest(requestId, subRequests);
        bytes.insert(bytes.end(), frame.begin(), frame.end());
    }
    socket.sendBytes(bytes);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::set<uint64_t> requestIds;
    for (uint64_t index = 0; index < kFrameCount; ++index) {
        const auto reply = readFeatureReply(socket, std::chrono::seconds(20));
        ASSERT_TRUE(reply.has_value());
        requestIds.insert(reply->header.requestId);
        expectReplyMatches(*reply, reply->header.requestId, subRequests);
    }
    EXPECT_EQ(requestIds.size(), kFrameCount);
    EXPECT_TRUE(waitForValue(server, "feature_budget_bytes_in_use", [](int64_t bytes) { return bytes == 0; }));
}

// ---- Limits and process state ---------------------------------------------------------------------------------------

TEST(NeighborFetchServer, ARequestOverTheFrameLimitOnAnEstablishedConnectionClosesOnlyThatConnection) {
    constexpr uint64_t kLimitBytes = 8192;
    NeighborFetchServerConfig config = makeConfig();
    config.maxFrameBytes = kLimitBytes;
    NeighborFetchServer server(std::move(config));
    TestSocket healthy(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(healthy, kLimitBytes);
    TestSocket offender(/*host=*/"127.0.0.1", server.port());
    handshakeNeighbor(offender, kLimitBytes);
    expectWorkingConnection(offender);

    const std::vector<uint8_t> tooLarge = repeatedIdRequest(/*requestId=*/9, /*idCount=*/2000);
    ASSERT_GT(tooLarge.size() - kFrameHeaderBytes, kLimitBytes);
    offender.sendBytes(tooLarge);
    expectErrorThenClose(offender, ErrorCode::Protocol);
    expectWorkingConnection(healthy);
}

TEST(NeighborFetchServer, ServesAConnectionWhoseDescriptorNumberIsPast1024) {
    rlimit original{};
    ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &original), 0);
    constexpr rlim_t kNeededDescriptors = 1300;
    if (original.rlim_max < kNeededDescriptors) {
        GTEST_SKIP() << "the hard descriptor limit is below " << kNeededDescriptors;
    }
    rlimit raised = original;
    raised.rlim_cur = std::max(original.rlim_cur, kNeededDescriptors);
    ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &raised), 0);
    std::vector<int> filler;
    for (int i = 0; i < 1100; ++i) {
        const int descriptor = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
        ASSERT_GE(descriptor, 0);
        filler.push_back(descriptor);
    }
    {
        NeighborFetchServer server(makeConfig());
        TestSocket socket(/*host=*/"127.0.0.1", server.port());
        handshakeNeighbor(socket);
        expectWorkingConnection(socket);
    }
    for (const int descriptor : filler) {
        ::close(descriptor);
    }
    ::setrlimit(RLIMIT_NOFILE, &original);
}

// A forked child holds copies of the server's memory but not its threads: stopping the server there must throw, and
// destroying it must leak instead of joining threads that do not exist. The parent's server keeps working.
TEST(NeighborFetchServer, StopInAForkedChildThrowsAndTheParentsServerKeepsServing) {
    auto server = std::make_unique<NeighborFetchServer>(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server->port());
    handshakeNeighbor(socket);
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        // Leave without running gtest teardown; the alarm kills the child if the destructor hangs.
        ::alarm(20);
        try {
            server->stop();
            ::_exit(1); // stop did not throw
        } catch (const std::runtime_error&) {
        } catch (...) {
            ::_exit(2); // stop threw something else
        }
        server.reset();
        ::_exit(0);
    }
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, /*options=*/0), child);
    ASSERT_TRUE(WIFEXITED(status)) << "the child was killed, so the destructor probably hung";
    EXPECT_EQ(WEXITSTATUS(status), 0);
    expectWorkingConnection(socket);
}

namespace {

std::set<int> openDescriptors() {
    std::set<int> descriptors;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        descriptors.insert(std::stoi(entry.path().filename().string()));
    }
    return descriptors;
}

bool isListeningSocket(int descriptor) {
    int listening = 0;
    socklen_t length = sizeof(listening);
    return ::getsockopt(descriptor, SOL_SOCKET, SO_ACCEPTCONN, &listening, &length) == 0 && listening != 0;
}

} // namespace

// A descriptor that survives exec would be inherited by any program the process starts and keep the port open.
TEST(NeighborFetchServer, TheListeningSocketIsCloseOnExec) {
    const std::set<int> before = openDescriptors();
    NeighborFetchServer server(makeConfig());
    int listeners = 0;
    for (const int descriptor : openDescriptors()) {
        if (before.count(descriptor) == 0 && isListeningSocket(descriptor)) {
            ++listeners;
            EXPECT_NE(::fcntl(descriptor, F_GETFD) & FD_CLOEXEC, 0);
        }
    }
    EXPECT_EQ(listeners, 1);
}
