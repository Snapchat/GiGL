#include <gtest/gtest.h>

#include "sampling/transport/neighbor_fetch_server.h"

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "features/feature_lookup.h"
#include "sampling/neighbor_lookup.h"
#include "sampling/transport/transport_util.h"
#include "sampling/transport/wire_format.h"
#include "transport_test_util.h"
#include "wire_format_test_corpus.h"

using namespace gigl::transport;
using gigl::transport::test::DelayedTestServer;
using gigl::transport::test::makeLargeTestFeaturePartition;
using gigl::transport::test::makeMalformedFrame;
using gigl::transport::test::makeTestFeaturePartition;
using gigl::transport::test::makeTestPartition;
using gigl::transport::test::makeWholeTestFeatureTypes;
using gigl::transport::test::MalformedFrame;
using gigl::transport::test::TestCsr;
using gigl::transport::test::testFeatureFingerprint;
using gigl::transport::test::TestSocket;
using gigl::transport::test::toServedEdgeTypes;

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

// Sends HELLO and checks the HELLO_ACK.
void sayHello(TestSocket& socket) {
    socket.sendBytes(encodeHello(
        /*requestId=*/0, HelloMessage{correctFingerprint(), /*clientPartitionIndex=*/0, /*clientProcessId=*/0}));
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::HelloAck);
    HelloAckMessage ack{};
    ASSERT_EQ(decodeHelloAck(frame->first, frame->second.data(), frame->second.size(), ack).status, DecodeStatus::Ok);
    EXPECT_EQ(ack.serverPartitionIndex, static_cast<uint32_t>(kPartitionIndex));
    EXPECT_EQ(ack.maxFrameBytes, NeighborFetchServerConfig{}.maxFrameBytes);
}

std::vector<NeighborSubRequest> twoSubRequests() {
    return {NeighborSubRequest{/*subRequestId=*/7, /*edgeTypeId=*/0, /*requestedNeighborsPerId=*/5, {1, 4, 7}},
            NeighborSubRequest{/*subRequestId=*/9, /*edgeTypeId=*/1, /*requestedNeighborsPerId=*/5, {10, 1}}};
}

std::vector<NeighborSubResponse> readSubResponses(TestSocket& socket, uint64_t expectedRequestId, bool* hasEdgeIds) {
    const auto frame = socket.readFrame(kReadTimeout);
    EXPECT_TRUE(frame.has_value());
    if (!frame.has_value()) {
        return {};
    }
    EXPECT_EQ(frame->first.messageType, MessageType::NeighborResponse);
    EXPECT_EQ(frame->first.requestId, expectedRequestId);
    if (hasEdgeIds != nullptr) {
        *hasEdgeIds = (frame->first.flags & kFlagWithEdgeIds) != 0;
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
    NeighborSubResponse response{subRequest.subRequestId, /*status=*/0, toVector(counts), toVector(neighbors), {}};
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

void expectErrorThenClose(TestSocket& socket, uint32_t expectedErrorCode) {
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::Error);
    ErrorMessage error{};
    ASSERT_EQ(decodeError(frame->first, frame->second.data(), frame->second.size(), error).status, DecodeStatus::Ok);
    EXPECT_EQ(error.errorCode, expectedErrorCode);
    EXPECT_TRUE(socket.isClosedByPeer(kReadTimeout));
}

// A request on `socket` that must be answered correctly, to show the connection still works.
void expectWorkingConnection(TestSocket& socket) {
    const std::vector<NeighborSubRequest> subRequests = twoSubRequests();
    socket.sendBytes(encodeNeighborRequest(/*requestId=*/4242, /*withEdgeIds=*/true, subRequests));
    const std::vector<NeighborSubResponse> subResponses =
        readSubResponses(socket, /*expectedRequestId=*/4242, /*hasEdgeIds=*/nullptr);
    ASSERT_EQ(subResponses.size(), subRequests.size());
    for (size_t i = 0; i < subRequests.size(); ++i) {
        expectSameSubResponse(subResponses[i], referenceResponse(subRequests[i], /*withEdgeIds=*/true));
    }
}

} // namespace

TEST(NeighborFetchServer, AnswersAMergedRequestLikeLookupNeighbors) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayHello(socket);

    const std::vector<NeighborSubRequest> subRequests = twoSubRequests();
    socket.sendBytes(encodeNeighborRequest(/*requestId=*/11, /*withEdgeIds=*/true, subRequests));
    bool hasEdgeIds = false;
    const std::vector<NeighborSubResponse> subResponses =
        readSubResponses(socket, /*expectedRequestId=*/11, /*hasEdgeIds=*/&hasEdgeIds);

    EXPECT_TRUE(hasEdgeIds);
    ASSERT_EQ(subResponses.size(), 2U);
    for (size_t i = 0; i < subRequests.size(); ++i) {
        expectSameSubResponse(subResponses[i], referenceResponse(subRequests[i], /*withEdgeIds=*/true));
    }
    // Node 1 of edge type "a" goes to 2 and 4 (edge ids 2 and 3), so the reference is not trivially empty.
    EXPECT_EQ(subResponses[0].counts, (std::vector<int64_t>{2, 2, 2}));
    EXPECT_EQ(subResponses[1].counts, (std::vector<int64_t>{1, 1}));
}

TEST(NeighborFetchServer, WithoutEdgeIdFlagReturnsNoEdgeIds) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayHello(socket);

    const std::vector<NeighborSubRequest> subRequests = twoSubRequests();
    socket.sendBytes(encodeNeighborRequest(/*requestId=*/12, /*withEdgeIds=*/false, subRequests));
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    EXPECT_EQ(frame->first.flags, 0U);
    std::vector<NeighborSubResponse> subResponses;
    ASSERT_EQ(decodeNeighborResponse(frame->first, frame->second.data(), frame->second.size(), subResponses).status,
              DecodeStatus::Ok);
    ASSERT_EQ(subResponses.size(), 2U);
    for (size_t i = 0; i < subRequests.size(); ++i) {
        EXPECT_TRUE(subResponses[i].edgeIds.empty());
        expectSameSubResponse(subResponses[i], referenceResponse(subRequests[i], /*withEdgeIds=*/false));
    }
}

TEST(NeighborFetchServer, UnownedIdsHaveNoNeighbors) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayHello(socket);

    // Nodes 0 and 2 belong to partition 0.
    socket.sendBytes(encodeNeighborRequest(
        /*requestId=*/13,
        /*withEdgeIds=*/true,
        {NeighborSubRequest{/*subRequestId=*/1, /*edgeTypeId=*/0, /*requestedNeighborsPerId=*/5, {0, 2}}}));
    const std::vector<NeighborSubResponse> subResponses =
        readSubResponses(socket, /*expectedRequestId=*/13, /*hasEdgeIds=*/nullptr);
    ASSERT_EQ(subResponses.size(), 1U);
    EXPECT_EQ(subResponses[0].counts, (std::vector<int64_t>{0, 0}));
    EXPECT_TRUE(subResponses[0].neighbors.empty());
}

TEST(NeighborFetchServer, ManyFramesInFlightAreAllAnswered) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayHello(socket);

    constexpr uint64_t kFrameCount = 200;
    for (uint64_t requestId = 0; requestId < kFrameCount; ++requestId) {
        socket.sendBytes(encodeNeighborRequest(requestId, /*withEdgeIds=*/true, twoSubRequests()));
    }
    std::set<uint64_t> seen;
    for (uint64_t i = 0; i < kFrameCount; ++i) {
        const auto frame = socket.readFrame(kReadTimeout);
        ASSERT_TRUE(frame.has_value());
        ASSERT_EQ(frame->first.messageType, MessageType::NeighborResponse);
        seen.insert(frame->first.requestId);
    }
    std::set<uint64_t> expected;
    for (uint64_t requestId = 0; requestId < kFrameCount; ++requestId) {
        expected.insert(requestId);
    }
    EXPECT_EQ(seen, expected);
}

TEST(NeighborFetchServer, HelloWithAMismatchedFingerprintIsRejected) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    socket.sendBytes(encodeHello(
        /*requestId=*/0, HelloMessage{correctFingerprint() + 1, /*clientPartitionIndex=*/0, /*clientProcessId=*/0}));
    expectErrorThenClose(socket, kErrorCodeSchemaMismatch);
}

TEST(NeighborFetchServer, RequestBeforeHelloIsAProtocolError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    socket.sendBytes(encodeNeighborRequest(/*requestId=*/1, /*withEdgeIds=*/true, twoSubRequests()));
    expectErrorThenClose(socket, kErrorCodeProtocol);
}

TEST(NeighborFetchServer, MalformedFrameClosesOnlyThatConnection) {
    NeighborFetchServer server(makeConfig());
    TestSocket socketB(/*host=*/"127.0.0.1", server.port());
    sayHello(socketB);
    TestSocket socketA(/*host=*/"127.0.0.1", server.port());
    sayHello(socketA);
    server.takeCounters();

    socketA.sendBytes(makeMalformedFrame(MalformedFrame::IdSectionPastPayload));
    expectErrorThenClose(socketA, kErrorCodeProtocol);

    expectWorkingConnection(socketB);
    EXPECT_EQ(server.takeCounters().at("protocol_errors"), 1);
}

TEST(NeighborFetchServer, OutOfRangeEdgeTypeIdIsAProtocolError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayHello(socket);
    socket.sendBytes(encodeNeighborRequest(
        /*requestId=*/5,
        /*withEdgeIds=*/true,
        {NeighborSubRequest{/*subRequestId=*/1, /*edgeTypeId=*/7, /*requestedNeighborsPerId=*/5, {1}}}));
    expectErrorThenClose(socket, kErrorCodeProtocol);
}

TEST(NeighborFetchServer, ClientGoodbyeClosesOnlyThatConnection) {
    NeighborFetchServer server(makeConfig());
    TestSocket socketA(/*host=*/"127.0.0.1", server.port());
    sayHello(socketA);
    TestSocket socketB(/*host=*/"127.0.0.1", server.port());
    sayHello(socketB);
    EXPECT_EQ(server.takeCounters().at("open_connections"), 2);

    socketA.sendBytes(encodeGoodbye(/*requestId=*/0));
    EXPECT_TRUE(socketA.isClosedByPeer(std::chrono::seconds(2)));

    expectWorkingConnection(socketB);
    EXPECT_EQ(server.takeCounters().at("open_connections"), 1);
}

TEST(NeighborFetchServer, DelayedTestServerAnswersLikeTheServer) {
    NeighborFetchServer server(makeConfig());
    DelayedTestServer delayedServer(kPartitionIndex, kPartitionCount, std::chrono::milliseconds(50));
    TestSocket serverSocket(/*host=*/"127.0.0.1", server.port());
    TestSocket delayedSocket(/*host=*/"127.0.0.1", delayedServer.port());
    sayHello(serverSocket);
    sayHello(delayedSocket);

    for (const bool withEdgeIds : {true, false}) {
        const std::vector<NeighborSubRequest> subRequests = twoSubRequests();
        serverSocket.sendBytes(encodeNeighborRequest(/*requestId=*/21, withEdgeIds, subRequests));
        delayedSocket.sendBytes(encodeNeighborRequest(/*requestId=*/21, withEdgeIds, subRequests));
        const std::vector<NeighborSubResponse> fromServer =
            readSubResponses(serverSocket, /*expectedRequestId=*/21, /*hasEdgeIds=*/nullptr);
        const std::vector<NeighborSubResponse> fromDelayed =
            readSubResponses(delayedSocket, /*expectedRequestId=*/21, /*hasEdgeIds=*/nullptr);
        ASSERT_EQ(fromServer.size(), fromDelayed.size());
        for (size_t i = 0; i < fromServer.size(); ++i) {
            expectSameSubResponse(fromDelayed[i], fromServer[i]);
        }
    }
}

TEST(NeighborFetchServer, StopSendsGoodbyeAndJoins) {
    NeighborFetchServer server(makeConfig());
    TestSocket socketA(/*host=*/"127.0.0.1", server.port());
    sayHello(socketA);
    TestSocket socketB(/*host=*/"127.0.0.1", server.port());
    sayHello(socketB);

    const auto start = std::chrono::steady_clock::now();
    server.stop();
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2));

    for (TestSocket* socket : {&socketA, &socketB}) {
        const auto frame = socket->readFrame(kReadTimeout);
        ASSERT_TRUE(frame.has_value());
        EXPECT_EQ(frame->first.messageType, MessageType::Goodbye);
        EXPECT_FALSE(socket->readFrame(kReadTimeout).has_value());
    }
    server.stop(); // a no-op
}

TEST(NeighborFetchServer, TwoServersOnOneHostGetDifferentEphemeralPorts) {
    NeighborFetchServer first(makeConfig());
    NeighborFetchServer second(makeConfig());
    EXPECT_NE(first.port(), 0);
    EXPECT_NE(second.port(), 0);
    EXPECT_NE(first.port(), second.port());
}

TEST(NeighborFetchServer, ConstructorRejectsUnsortedKeys) {
    NeighborFetchServerConfig config = makeConfig();
    std::swap(config.edgeTypes[0], config.edgeTypes[1]);
    EXPECT_THROW(NeighborFetchServer server(std::move(config)), std::invalid_argument);
}

TEST(NeighborFetchServer, ConstructorRejectsDuplicateKeysBadPartitionBadThreadCountsAndBadDirection) {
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

TEST(NeighborFetchServer, HelloAckReportsTheConfiguredMaxFrameBytes) {
    NeighborFetchServerConfig config = makeConfig();
    config.maxFrameBytes = 3ULL << 30; // above 2^31, to show that nothing narrows the limit
    NeighborFetchServer server(std::move(config));
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    socket.sendBytes(encodeHello(
        /*requestId=*/0, HelloMessage{correctFingerprint(), /*clientPartitionIndex=*/0, /*clientProcessId=*/0}));
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    HelloAckMessage ack{};
    ASSERT_EQ(decodeHelloAck(frame->first, frame->second.data(), frame->second.size(), ack).status, DecodeStatus::Ok);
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
    sayHello(socket);
    expectWorkingConnection(socket);
}

TEST(NeighborFetchServer, CountersCountFramesAndIds) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayHello(socket);
    socket.sendBytes(encodeNeighborRequest(/*requestId=*/11, /*withEdgeIds=*/true, twoSubRequests()));
    readSubResponses(socket, /*expectedRequestId=*/11, /*hasEdgeIds=*/nullptr);

    const std::map<std::string, int64_t> counters = server.takeCounters();
    EXPECT_EQ(counters.at("frames"), 1);
    EXPECT_EQ(counters.at("sub_requests"), 2);
    EXPECT_EQ(counters.at("ids"), 5);
    EXPECT_EQ(counters.at("protocol_errors"), 0);
    EXPECT_GT(counters.at("bytes_received"), 0);
    EXPECT_EQ(counters.at("open_connections"), 1);
    EXPECT_EQ(server.takeCounters().at("frames"), 0);
}

// A forked child holds copies of the server's descriptors. close() alone then sends no FIN and leaves the port
// listening, so the server must shut the sockets down.
TEST(NeighborFetchServer, StopReachesPeersAndRefusesConnectsWhileAForkedChildHoldsTheDescriptors) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayHello(socket);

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

constexpr uint32_t kLabels = kFeatureStoreNodeLabels;
constexpr uint32_t kRaw = kFeatureStoreRaw;
constexpr uint32_t kPacked = kFeatureStorePacked;
// Positions of the fixture's types, which are sorted by key.
constexpr uint32_t kEdgeType = 0;
constexpr uint32_t kNodeType = 1;
constexpr uint32_t kPackedOnlyType = 2;
constexpr uint64_t kMiB = 1ULL << 20;

uint64_t featureFingerprint() {
    return testFeatureFingerprint(makeTestFeaturePartition(kPartitionIndex, kPartitionCount), kPartitionCount);
}

void sayFeatureHelloWith(TestSocket& socket, uint64_t fingerprint) {
    socket.sendBytes(encodeFeatureHello(
        /*requestId=*/0, HelloMessage{fingerprint, /*clientPartitionIndex=*/0, /*clientProcessId=*/0}));
}

// Sends FEATURE_HELLO and checks the HELLO_ACK.
void sayFeatureHello(TestSocket& socket, uint64_t maxFrameBytes = NeighborFetchServerConfig{}.maxFrameBytes) {
    sayFeatureHelloWith(socket, featureFingerprint());
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::HelloAck);
    HelloAckMessage ack{};
    ASSERT_EQ(decodeHelloAck(frame->first, frame->second.data(), frame->second.size(), ack).status, DecodeStatus::Ok);
    EXPECT_EQ(ack.serverPartitionIndex, static_cast<uint32_t>(kPartitionIndex));
    EXPECT_EQ(ack.maxFrameBytes, maxFrameBytes);
}

struct FeatureReply {
    FrameHeader header;
    std::vector<FeatureSubResponseEntry> entries;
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
    for (const FeatureSubResponseEntry& entry : reply.entries) {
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
        for (int32_t storeIndex = 0; storeIndex < kFeatureStoreCount; ++storeIndex) {
            if ((subRequest.storeMask & (1U << storeIndex)) == 0) {
                continue;
            }
            const gigl::RegisteredFeatureColumns& store = *type.stores[storeIndex];
            gigl::gatherFeatureColumns(store,
                                       subRequest.ids.data(),
                                       idCount,
                                       /*destinationRows=*/nullptr,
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
    return {FeatureSubRequest{/*subRequestId=*/1, kNodeType, kLabels | kRaw | kPacked, {1, 4, 7}},
            FeatureSubRequest{/*subRequestId=*/2, kPackedOnlyType, kPacked, {10}},
            FeatureSubRequest{/*subRequestId=*/3, kEdgeType, kRaw, {7, 8}}};
}

// An error frame for `requestId` with `errorCode`, then a close if `thenClose`.
void expectError(TestSocket& socket, uint32_t errorCode, uint64_t requestId, bool thenClose) {
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::Error);
    ErrorMessage error{};
    ASSERT_EQ(decodeError(frame->first, frame->second.data(), frame->second.size(), error).status, DecodeStatus::Ok);
    EXPECT_EQ(error.errorCode, errorCode);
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
    sayFeatureHello(socket);

    const std::vector<FeatureSubRequest> subRequests = threeFeatureSubRequests();
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/31, subRequests));
    const auto reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    expectReplyMatches(*reply, /*requestId=*/31, subRequests);
    EXPECT_EQ(reply->entries[0].rowBytes, 33U); // labels 16 + raw 12 + packed 5
    EXPECT_EQ(reply->entries[1].rowBytes, 3U);
    EXPECT_EQ(reply->entries[2].rowBytes, 4U);
    // Node 1 is owned: its labels are {1, 101}, so the reference is not trivially zero.
    int64_t firstLabel = 0;
    std::memcpy(&firstLabel, reply->rows.data(), sizeof(firstLabel));
    EXPECT_EQ(firstLabel, 1);
}

TEST(NeighborFetchServer, MaskSelectsTheStoresAndTheirOrder) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(socket);

    const std::vector<FeatureSubRequest> rawOnly{FeatureSubRequest{/*subRequestId=*/1, kNodeType, kRaw, {1}}};
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/1, rawOnly));
    auto reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(reply->rows.size(), 12U);
    expectReplyMatches(*reply, /*requestId=*/1, rawOnly);

    const std::vector<FeatureSubRequest> labelsAndPacked{
        FeatureSubRequest{/*subRequestId=*/2, kNodeType, kLabels | kPacked, {1}}};
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/2, labelsAndPacked));
    reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(reply->rows.size(), 21U);
    expectReplyMatches(*reply, /*requestId=*/2, labelsAndPacked);
}

TEST(NeighborFetchServer, FeatureHelloWithTheNeighborFingerprintIsRejected) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHelloWith(socket, correctFingerprint());
    expectErrorThenClose(socket, kErrorCodeSchemaMismatch);
}

TEST(NeighborFetchServer, NeighborHelloWithTheFeatureFingerprintIsRejected) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    socket.sendBytes(encodeHello(
        /*requestId=*/0, HelloMessage{featureFingerprint(), /*clientPartitionIndex=*/0, /*clientProcessId=*/0}));
    expectErrorThenClose(socket, kErrorCodeSchemaMismatch);
}

TEST(NeighborFetchServer, FeatureRequestOnANeighborConnectionIsAProtocolError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayHello(socket);
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/5, threeFeatureSubRequests()));
    expectErrorThenClose(socket, kErrorCodeProtocol);
}

TEST(NeighborFetchServer, NeighborRequestOnAFeatureConnectionIsAProtocolError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(socket);
    socket.sendBytes(encodeNeighborRequest(/*requestId=*/5, /*withEdgeIds=*/true, twoSubRequests()));
    expectErrorThenClose(socket, kErrorCodeProtocol);
}

TEST(NeighborFetchServer, FirstFrameThatIsNotAHelloIsAProtocolError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/1, threeFeatureSubRequests()));
    expectErrorThenClose(socket, kErrorCodeProtocol);

    TestSocket goodbyeFirst(/*host=*/"127.0.0.1", server.port());
    goodbyeFirst.sendBytes(encodeGoodbye(/*requestId=*/1));
    expectErrorThenClose(goodbyeFirst, kErrorCodeProtocol);
}

TEST(NeighborFetchServer, AFirstFrameThatAnnouncesTooLongAHelloIsRefusedBeforeItsPayloadArrives) {
    NeighborFetchServer server(makeConfig());
    server.takeCounters();
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    std::vector<uint8_t> frame = encodeHello(
        /*requestId=*/1, HelloMessage{correctFingerprint(), /*clientPartitionIndex=*/0, /*clientProcessId=*/0});
    const uint64_t announcedBytes = 1ULL << 30; // within the frame limit, so only the first-frame cap can refuse it
    std::memcpy(frame.data() + 24, &announcedBytes, sizeof(announcedBytes)); // the payloadBytes field
    frame.resize(kFrameHeaderBytes);                                         // the payload is never sent
    socket.sendBytes(frame);
    // The server answers from the header alone, so this holds only if it did not wait for the payload.
    EXPECT_TRUE(socket.isClosedByPeer(kReadTimeout));
    EXPECT_EQ(waitForCounter(server, "protocol_errors", /*atLeast=*/1), 1);
}

TEST(NeighborFetchServer, MaskNamingAnAbsentStoreIsAProtocolError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(socket);
    socket.sendBytes(encodeFeatureRequest(
        /*requestId=*/8, {FeatureSubRequest{/*subRequestId=*/1, kPackedOnlyType, kRaw, {1}}}));
    expectError(socket, kErrorCodeProtocol, /*requestId=*/8, /*thenClose=*/true);
}

TEST(NeighborFetchServer, FeatureTypeIdOutOfRangeIsAProtocolError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(socket);
    socket.sendBytes(encodeFeatureRequest(
        /*requestId=*/9, {FeatureSubRequest{/*subRequestId=*/1, /*featureTypeId=*/3, kRaw, {1}}}));
    expectError(socket, kErrorCodeProtocol, /*requestId=*/9, /*thenClose=*/true);
}

TEST(NeighborFetchServer, FeatureRequestWithNoSubRequestsIsAProtocolError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(socket);
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/10, {}));
    expectError(socket, kErrorCodeProtocol, /*requestId=*/10, /*thenClose=*/true);
}

TEST(NeighborFetchServer, RepeatedSubRequestIdsAreAProtocolError) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(socket);
    socket.sendBytes(encodeFeatureRequest(
        /*requestId=*/11,
        {FeatureSubRequest{/*subRequestId=*/5, kNodeType, kRaw, {1}},
         FeatureSubRequest{/*subRequestId=*/6, kNodeType, kRaw, {4}},
         FeatureSubRequest{/*subRequestId=*/5, kPackedOnlyType, kPacked, {7}}}));
    expectError(socket, kErrorCodeProtocol, /*requestId=*/11, /*thenClose=*/true);
}

TEST(NeighborFetchServer, IdOutsideTheStoreFailsOnlyThatFrame) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(socket);

    // Id 12 is past the 12-entry id-to-row table, and -1 is negative.
    for (const int64_t badId : {int64_t{12}, int64_t{-1}}) {
        socket.sendBytes(encodeFeatureRequest(
            /*requestId=*/40, {FeatureSubRequest{/*subRequestId=*/1, kNodeType, kRaw, {1, badId}}}));
        expectError(socket, kErrorCodeLookupFailed, /*requestId=*/40, /*thenClose=*/false);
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
    sayFeatureHello(socket);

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
    const std::vector<int64_t> owned{1, 4, 7, 10};
    std::vector<std::unique_ptr<TestSocket>> sockets;
    for (int i = 0; i < kSocketCount; ++i) {
        sockets.push_back(std::make_unique<TestSocket>(/*host=*/"127.0.0.1", server.port()));
        sayFeatureHello(*sockets.back());
    }
    std::vector<std::vector<FeatureSubRequest>> requestByFrame;
    for (uint64_t frameIndex = 0; frameIndex < kFramesPerSocket; ++frameIndex) {
        std::vector<int64_t> ids;
        for (size_t i = 0; i < kIdsPerFrame; ++i) {
            ids.push_back(owned[(i + frameIndex) % owned.size()]);
        }
        requestByFrame.push_back({FeatureSubRequest{/*subRequestId=*/1, kNodeType, kLabels | kRaw | kPacked, ids}});
    }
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
    EXPECT_GT(waitForCounter(server, "feature_budget_waits", /*atLeast=*/1, /*timeout=*/std::chrono::seconds(2)), 0);
    EXPECT_TRUE(waitForValue(server, "feature_budget_bytes_in_use", [](int64_t bytes) { return bytes == 0; }));
}

TEST(NeighborFetchServer, AResponseLargerThanTheBudgetIsServedAlone) {
    NeighborFetchServerConfig config = makeConfig();
    config.maxInFlightFeatureResponseBytes = 1024;
    NeighborFetchServer server(std::move(config));
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(socket);

    const std::vector<int64_t> owned{1, 4, 7, 10};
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
    const std::vector<int64_t> owned{1, 4, 7, 10};
    auto subRequestsWithRows = [&](size_t rows) {
        std::vector<int64_t> ids;
        for (size_t i = 0; i < rows; ++i) {
            ids.push_back(owned[i % owned.size()]);
        }
        return std::vector<FeatureSubRequest>{FeatureSubRequest{/*subRequestId=*/1, kNodeType, kRaw, ids}};
    };

    // 12-byte raw rows, one sub-response: payloadBytes = 32 + 32 + align8(12 x rows). 677 rows give 8,124 -> 8,128 and
    // exactly 8,192; 678 rows give 8,136 and 8,200 (the 32-byte header is not counted).
    TestSocket fits(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(fits, /*maxFrameBytes=*/8192);
    fits.sendBytes(encodeFeatureRequest(/*requestId=*/1, subRequestsWithRows(/*rows=*/677)));
    const auto reply = readFeatureReply(fits);
    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(reply->header.payloadBytes, 8192U);
    expectReplyMatches(*reply, /*requestId=*/1, subRequestsWithRows(/*rows=*/677));

    TestSocket oneRowOver(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(oneRowOver, /*maxFrameBytes=*/8192);
    oneRowOver.sendBytes(encodeFeatureRequest(/*requestId=*/2, subRequestsWithRows(/*rows=*/678)));
    expectError(oneRowOver, kErrorCodeProtocol, /*requestId=*/2, /*thenClose=*/true);
}

TEST(NeighborFetchServer, FeatureCountersCountFramesRowsAndBytes) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(socket);
    server.takeCounters();

    socket.sendBytes(encodeFeatureRequest(/*requestId=*/31, threeFeatureSubRequests()));
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    const auto frameBytes = static_cast<int64_t>(kFrameHeaderBytes + frame->first.payloadBytes);

    // The server counts a frame's bytes when its write completes, which can be just after the client has read them.
    std::map<std::string, int64_t> totals;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (totals["feature_bytes_sent"] < frameBytes && std::chrono::steady_clock::now() < deadline) {
        for (const auto& [key, value] : server.takeCounters()) {
            totals[key] += value;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    EXPECT_EQ(totals["feature_bytes_sent"], frameBytes);
    EXPECT_EQ(totals["feature_frames"], 1);
    EXPECT_EQ(totals["feature_sub_requests"], 3);
    EXPECT_EQ(totals["feature_rows"], 6);
    EXPECT_EQ(totals["frames"], 0);
    EXPECT_TRUE(waitForValue(server, "feature_budget_bytes_in_use", [](int64_t bytes) { return bytes == 0; }));
    EXPECT_EQ(server.takeCounters().at("open_connections"), 1);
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
    sayHello(socket);
    expectWorkingConnection(socket);

    TestSocket featureSocket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHelloWith(featureSocket, testFeatureFingerprint({}, kPartitionCount));
    const auto ack = featureSocket.readFrame(kReadTimeout);
    ASSERT_TRUE(ack.has_value());
    EXPECT_EQ(ack->first.messageType, MessageType::HelloAck);
    featureSocket.sendBytes(encodeFeatureRequest(
        /*requestId=*/1, {FeatureSubRequest{/*subRequestId=*/1, /*featureTypeId=*/0, kRaw, {1}}}));
    expectError(featureSocket, kErrorCodeProtocol, /*requestId=*/1, /*thenClose=*/true);
}

TEST(NeighborFetchServer, StopClosesFeatureConnectionsWithGoodbye) {
    NeighborFetchServer server(makeConfig());
    TestSocket featureSocket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(featureSocket);
    TestSocket neighborSocket(/*host=*/"127.0.0.1", server.port());
    sayHello(neighborSocket);

    const auto start = std::chrono::steady_clock::now();
    server.stop();
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2));

    for (TestSocket* socket : {&featureSocket, &neighborSocket}) {
        const auto frame = socket->readFrame(kReadTimeout);
        ASSERT_TRUE(frame.has_value());
        EXPECT_EQ(frame->first.messageType, MessageType::Goodbye);
        EXPECT_FALSE(socket->readFrame(kReadTimeout).has_value());
    }
    server.stop(); // a no-op
}

TEST(NeighborFetchServer, AHugeAnnouncedPayloadCostsOnlyOneReadChunkAndIsFreedWhenThePeerLeaves) {
    NeighborFetchServer server(makeConfig());
    {
        TestSocket socket(/*host=*/"127.0.0.1", server.port());
        sayFeatureHello(socket);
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
// rowCount KiB). Ids owned by partition 1 of 3 are 1 + 3 * row.
constexpr int64_t kLargeRowsPerPartition = 40960;
constexpr int64_t kLargeRawColumns = 256; // 1 KiB per row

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
        ids.push_back(kPartitionIndex + kPartitionCount * row);
    }
    return encodeFeatureRequest(requestId, {FeatureSubRequest{/*subRequestId=*/1, /*featureTypeId=*/0, kRaw, ids}});
}

void sayLargeFeatureHello(TestSocket& socket) {
    sayFeatureHelloWith(
        socket,
        testFeatureFingerprint(makeLargeTestFeaturePartition(kPartitionIndex, kPartitionCount, 1, kLargeRawColumns),
                               kPartitionCount));
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::HelloAck);
}

// A holder that asks for a 40 MiB response and never reads it (so it is half written: its receive buffer is 64 KiB and
// the server's send buffer is at most 4 MiB), against a 48 MiB budget.
class StalledHolder {
public:
    explicit StalledHolder(NeighborFetchServer& server) {
        constexpr int kSmallReceiveBufferBytes = 64 << 10;
        holder = std::make_unique<TestSocket>(/*host=*/"127.0.0.1", server.port(), kSmallReceiveBufferBytes);
        sayLargeFeatureHello(*holder);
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
        sayLargeFeatureHello(*waiter);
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
    // Row 5 is id 1 + 3 * 5 = 16: its first value is 16.0f.
    float value = 0;
    std::memcpy(&value, reply->rows.data() + 5 * kLargeRawColumns * 4, sizeof(value));
    EXPECT_EQ(value, 16.0F);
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
    sayHello(neighborSocket);
    const std::vector<NeighborSubRequest> subRequests = twoSubRequests();
    neighborSocket.sendBytes(encodeNeighborRequest(/*requestId=*/11, /*withEdgeIds=*/true, subRequests));
    const std::vector<NeighborSubResponse> subResponses =
        readSubResponses(neighborSocket, /*expectedRequestId=*/11, /*hasEdgeIds=*/nullptr);
    ASSERT_EQ(subResponses.size(), 2U);
    for (size_t i = 0; i < subRequests.size(); ++i) {
        expectSameSubResponse(subResponses[i], referenceResponse(subRequests[i], /*withEdgeIds=*/true));
    }
    EXPECT_EQ(subResponses[0].counts, (std::vector<int64_t>{2, 2, 2}));
    // The feature response is still stuck behind the peer that does not read: its budget is still held.
    EXPECT_GE(server.takeCounters().at("feature_budget_bytes_in_use"), static_cast<int64_t>(40 * kMiB));
}

TEST(NeighborFetchServer, StopSkipsTheGathersQueuedInThePoolBehindAHeldThread) {
    NeighborFetchServerConfig config = makeConfig();
    config.featureThreads = 1;
    NeighborFetchServer server(std::move(config));
    // Hold the pool's only thread, so every gather below queues behind this task.
    std::promise<void> poolIsHeld;
    std::promise<void> releasePool;
    const std::shared_future<void> releasePoolFuture = releasePool.get_future().share();
    server.runOnFeaturePoolForTesting([&poolIsHeld, releasePoolFuture] {
        poolIsHeld.set_value();
        releasePoolFuture.wait();
    });
    poolIsHeld.get_future().wait();

    constexpr int kSocketCount = 2;
    constexpr uint64_t kFramesPerSocket = 8;
    std::vector<std::unique_ptr<TestSocket>> sockets;
    for (int i = 0; i < kSocketCount; ++i) {
        sockets.push_back(std::make_unique<TestSocket>(/*host=*/"127.0.0.1", server.port()));
        sayFeatureHello(*sockets.back());
        for (uint64_t requestId = 0; requestId < kFramesPerSocket; ++requestId) {
            sockets.back()->sendBytes(encodeFeatureRequest(requestId, threeFeatureSubRequests()));
        }
    }
    // Three sub-responses of 99 + 3 + 8 = 110 row bytes. Every frame holds its budget from the grant, which is before
    // the gather runs, so this is reached with all of the gathers still queued.
    const auto frameBytes = static_cast<int64_t>(featureResponseFrameBytes(/*subResponseCount=*/3, /*rowsBytes=*/110));
    const int64_t expectedFrames = kSocketCount * kFramesPerSocket;
    EXPECT_TRUE(waitForValue(
        server, "feature_budget_bytes_in_use", [&](int64_t bytes) { return bytes >= expectedFrames * frameBytes; }));

    std::thread stopper([&server] { server.stop(); });
    // Stop closes the connections first (nothing is queued for writing but GOODBYE), then waits for the pool.
    EXPECT_TRUE(waitForValue(server, "open_connections", [](int64_t count) { return count == 0; }));
    releasePool.set_value();
    stopper.join();

    const std::map<std::string, int64_t> counters = server.takeCounters();
    EXPECT_EQ(counters.at("feature_gathers_skipped"), expectedFrames);
}

TEST(NeighborFetchServer, AGatherWaitingBehindAClosedWaiterRunsOnceThatWaiterIsGone) {
    NeighborFetchServer server(makeLargeFeatureConfig(/*budgetBytes=*/48 * kMiB, /*featureThreads=*/2));
    StalledHolderAndWaiter peers(server); // 40 of 48 MiB held by a stalled peer; the waiter wants 40 MiB more
    TestSocket latecomer(/*host=*/"127.0.0.1", server.port());
    sayLargeFeatureHello(latecomer);
    // 1 MiB would fit next to the holder, but the queue is FIFO, so it waits behind the 40 MiB waiter.
    latecomer.sendBytes(largeFeatureRequest(/*requestId=*/3, /*rowCount=*/1024));
    EXPECT_GE(waitForCounter(server, "feature_budget_waits", /*atLeast=*/1), 1);

    peers.waiter.reset(); // the head of the queue goes away; its request must leave the queue
    const auto reply = readFeatureReply(latecomer, std::chrono::seconds(30));
    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(reply->header.requestId, 3U);
    EXPECT_EQ(reply->rows.size(), static_cast<size_t>(1024 * kLargeRawColumns * 4));
    // The holder is still stuck, still holding its 40 MiB.
    EXPECT_GE(server.takeCounters().at("feature_budget_bytes_in_use"), static_cast<int64_t>(40 * kMiB));
}

// Reads exactly `byteCount` bytes, at most `chunkBytes` at a time with `pause` between reads.
bool readSlowly(TestSocket& socket, size_t byteCount, size_t chunkBytes, std::chrono::milliseconds pause) {
    std::vector<uint8_t> buffer(chunkBytes);
    size_t received = 0;
    while (received < byteCount) {
        const std::optional<ssize_t> chunk = socket.readSome(
            buffer.data(), std::min(chunkBytes, byteCount - received), /*timeout=*/std::chrono::seconds(20));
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
    sayLargeFeatureHello(socket);
    constexpr int64_t kRowCount = kLargeRowsPerPartition; // a 40 MiB response
    socket.sendBytes(largeFeatureRequest(/*requestId=*/1, kRowCount));

    const auto start = std::chrono::steady_clock::now();
    const size_t responseBytes = 64 + 32 + static_cast<size_t>(kRowCount * kLargeRawColumns * 4);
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
    sayHello(socket);
    // About 300,000 ids: a response of roughly 12 MB, more than the socket buffers hold.
    std::vector<NeighborSubRequest> subRequests{
        NeighborSubRequest{/*subRequestId=*/1, /*edgeTypeId=*/0, /*requestedNeighborsPerId=*/5, {}}};
    const std::vector<int64_t> owned{1, 4, 7, 10};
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
        readSubResponses(socket, /*expectedRequestId=*/1, /*hasEdgeIds=*/nullptr);
    ASSERT_EQ(subResponses.size(), 1U);
    EXPECT_EQ(subResponses[0].counts.size(), subRequests[0].ids.size());
}

TEST(NeighborFetchServer, ConstructorRejectsANonPositiveWriteDeadline) {
    for (const double seconds : {0.0, -1.0}) {
        NeighborFetchServerConfig config = makeConfig();
        config.writeStallTimeoutSeconds = seconds;
        EXPECT_THROW(NeighborFetchServer server(std::move(config)), std::invalid_argument);
    }
}

namespace {

// Partition 1 of 3 of the standard fixture plus "node/zero": a zero-column raw store and a 2-byte packed store.
std::vector<ServedFeatureType> zeroWidthFeatureTypes() {
    std::vector<ServedFeatureType> types = makeTestFeaturePartition(kPartitionIndex, kPartitionCount);
    const std::vector<int64_t> owned{1, 4, 7, 10};
    std::vector<int64_t> idToRowTable(12, 0);
    for (size_t row = 0; row < owned.size(); ++row) {
        idToRowTable[static_cast<size_t>(owned[row])] = static_cast<int64_t>(row);
    }
    const torch::Tensor idToRow = torch::tensor(idToRowTable, torch::kLong);
    std::vector<uint8_t> packedBytes;
    for (const int64_t id : owned) {
        for (int64_t column = 0; column < 2; ++column) {
            packedBytes.push_back(static_cast<uint8_t>((5 * id + column) % 256));
        }
    }
    ServedFeatureType zero;
    zero.key = "node/zero";
    zero.raw = FeatureStoreColumns{torch::zeros({4, 0}, torch::kFloat32), idToRow, std::nullopt};
    zero.packed =
        FeatureStoreColumns{torch::from_blob(packedBytes.data(), {4, 2}, torch::kUInt8).clone(), idToRow, std::nullopt};
    types.push_back(std::move(zero)); // "node/zero" sorts after "node/packed_only"
    return types;
}

constexpr uint32_t kZeroType = 3;

void sayZeroWidthHello(TestSocket& socket) {
    sayFeatureHelloWith(socket, testFeatureFingerprint(zeroWidthFeatureTypes(), kPartitionCount));
    const auto frame = socket.readFrame(kReadTimeout);
    ASSERT_TRUE(frame.has_value());
    ASSERT_EQ(frame->first.messageType, MessageType::HelloAck);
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
    sayZeroWidthHello(socket);

    socket.sendBytes(encodeFeatureRequest(
        /*requestId=*/1, {FeatureSubRequest{/*subRequestId=*/9, kZeroType, kRaw, {1, 4, 7}}}));
    auto reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    ASSERT_EQ(reply->entries.size(), 1U);
    EXPECT_EQ(reply->entries[0].subRequestId, 9U);
    EXPECT_EQ(reply->entries[0].status, 0U);
    EXPECT_EQ(reply->entries[0].rowCount, 3U);
    EXPECT_EQ(reply->entries[0].rowBytes, 0U);
    EXPECT_TRUE(reply->rows.empty());
    EXPECT_EQ(reply->header.payloadBytes, 64U); // 32 + 32 x 1 sub-response, no rows

    // The ids of a zero-width store are still checked.
    socket.sendBytes(encodeFeatureRequest(
        /*requestId=*/2, {FeatureSubRequest{/*subRequestId=*/9, kZeroType, kRaw, {1, 12}}}));
    expectError(socket, kErrorCodeLookupFailed, /*requestId=*/2, /*thenClose=*/false);
}

TEST(NeighborFetchServer, AZeroWidthStoreMixedWithAnotherStoreAddsNoBytesToTheRow) {
    NeighborFetchServer server(makeZeroWidthConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayZeroWidthHello(socket);

    socket.sendBytes(encodeFeatureRequest(
        /*requestId=*/1,
        {FeatureSubRequest{/*subRequestId=*/1, kZeroType, kRaw | kPacked, {1, 4}},
         FeatureSubRequest{/*subRequestId=*/2, kNodeType, kRaw, {7}}}));
    const auto reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    ASSERT_EQ(reply->entries.size(), 2U);
    EXPECT_EQ(reply->entries[0].rowBytes, 2U);
    // Ids 1 and 4: packed bytes (5 id + column) % 256, then the node row of id 7 from the standard fixture.
    std::vector<uint8_t> expected{5, 6, 20, 21};
    const std::vector<uint8_t> nodeRow = referenceRows({FeatureSubRequest{/*subRequestId=*/2, kNodeType, kRaw, {7}}});
    expected.insert(expected.end(), nodeRow.begin(), nodeRow.end());
    EXPECT_EQ(reply->rows, expected);
}

TEST(NeighborFetchServer, ASubRequestWithNoIdsIsAnsweredWithNoRowsAloneAndNextToAFullOne) {
    NeighborFetchServer server(makeConfig());
    TestSocket socket(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(socket);

    const std::vector<FeatureSubRequest> alone{FeatureSubRequest{/*subRequestId=*/1, kNodeType, kRaw, {}}};
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/1, alone));
    auto reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(reply->entries.at(0).rowCount, 0U);
    EXPECT_EQ(reply->entries.at(0).rowBytes, 12U);
    EXPECT_TRUE(reply->rows.empty());

    const std::vector<FeatureSubRequest> mixed{FeatureSubRequest{/*subRequestId=*/1, kNodeType, kRaw, {}},
                                               FeatureSubRequest{/*subRequestId=*/2, kNodeType, kRaw, {1, 4}},
                                               FeatureSubRequest{/*subRequestId=*/3, kPackedOnlyType, kPacked, {}}};
    socket.sendBytes(encodeFeatureRequest(/*requestId=*/2, mixed));
    reply = readFeatureReply(socket);
    ASSERT_TRUE(reply.has_value());
    expectReplyMatches(*reply, /*requestId=*/2, mixed);
    EXPECT_EQ(reply->rows.size(), 24U);
}

TEST(NeighborFetchServer, AFeatureRequestWithTooManySubRequestsIsRefusedAndOneAtTheCapIsServed) {
    NeighborFetchServer server(makeConfig());
    auto manySubRequests = [](uint64_t count) {
        std::vector<FeatureSubRequest> subRequests;
        subRequests.reserve(count);
        for (uint64_t id = 0; id < count; ++id) {
            subRequests.push_back(FeatureSubRequest{id, kNodeType, kRaw, {}});
        }
        return subRequests;
    };
    TestSocket atTheCap(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(atTheCap);
    atTheCap.sendBytes(encodeFeatureRequest(/*requestId=*/1, manySubRequests(/*count=*/65536)));
    const auto reply = readFeatureReply(atTheCap, std::chrono::seconds(20));
    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(reply->entries.size(), 65536U);

    TestSocket overTheCap(/*host=*/"127.0.0.1", server.port());
    sayFeatureHello(overTheCap);
    overTheCap.sendBytes(encodeFeatureRequest(/*requestId=*/2, manySubRequests(/*count=*/65537)));
    expectError(overTheCap, kErrorCodeProtocol, /*requestId=*/2, /*thenClose=*/true);
}

TEST(SendBuffer, AFrameVectorIsTakenOverWithoutACopy) {
    // What the neighbor path does with an encoded response: it must not copy it.
    std::vector<uint8_t> frame = encodeNeighborResponse(
        /*requestId=*/7,
        /*withEdgeIds=*/false,
        {NeighborSubResponse{/*subRequestId=*/1, /*status=*/0, {2}, {5, 6}, {}}});
    const std::vector<uint8_t> copyForComparison = frame;
    const uint8_t* const encodedBlock = frame.data();
    const SendBuffer buffer(std::move(frame));
    EXPECT_EQ(buffer.data(), encodedBlock);
    ASSERT_EQ(buffer.size(), copyForComparison.size());
    EXPECT_EQ(std::memcmp(buffer.data(), copyForComparison.data(), buffer.size()), 0);
}

TEST(SendBuffer, AnAllocatedBufferHasTheRequestedSizeAndIsWritable) {
    SendBuffer buffer(/*size=*/100);
    EXPECT_EQ(buffer.size(), 100U);
    std::memset(buffer.mutableData(), 0xAB, buffer.size());
    EXPECT_EQ(buffer.data()[99], 0xAB);
}
