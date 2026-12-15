#include <gtest/gtest.h>

#include "sampling/transport/neighbor_fetch_client.h"

#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "sampling/neighbor_lookup.h"
#include "sampling/transport/neighbor_fetch_server.h"
#include "sampling/transport/wire_format.h"
#include "transport_test_util.h"

using namespace gigl::transport;
using gigl::transport::test::closedLocalPort;
using gigl::transport::test::DelayedTestServer;
using gigl::transport::test::makeTestBook;
using gigl::transport::test::makeTestPartition;
using gigl::transport::test::makeWholeTestGraph;
using gigl::transport::test::SilentTestServer;
using gigl::transport::test::TestCsr;
using gigl::transport::test::toLocalEdgeTypes;
using gigl::transport::test::toServedEdgeTypes;
using gigl::transport::test::test_server_detail::TestConnection;
using gigl::transport::test::test_server_detail::TestFrameServer;

namespace {

constexpr int32_t kOwnPartitionIndex = 0;
constexpr int32_t kPartitionCount = 3;
constexpr int64_t kRequestedNeighborsPerId = 5;
constexpr int32_t kEdgeTypeA = 0;
constexpr int32_t kEdgeTypeB = 1;
const std::chrono::milliseconds kCompletionTimeout{5000};
const std::string kEdgeDirection = "out";
const std::vector<std::string> kEdgeTypeKeys{"a", "b"};

uint64_t correctFingerprint() {
    return schemaFingerprint(kEdgeTypeKeys, kEdgeDirection, kPartitionCount);
}

std::unique_ptr<NeighborFetchServer> startServer(int32_t partitionIndex,
                                                 std::vector<TestCsr> csrs,
                                                 const std::string& edgeDirection,
                                                 uint64_t maxFrameBytes = kDefaultMaxFrameBytes) {
    NeighborFetchServerConfig config;
    config.partitionIndex = partitionIndex;
    config.numPartitions = kPartitionCount;
    config.edgeDirection = edgeDirection;
    config.edgeTypes = toServedEdgeTypes(csrs);
    config.bindHost = "127.0.0.1";
    config.ioThreads = 1;
    config.lookupThreads = 2;
    config.maxFrameBytes = maxFrameBytes;
    return std::make_unique<NeighborFetchServer>(std::move(config));
}

std::unique_ptr<NeighborFetchServer> startServer(int32_t partitionIndex) {
    return startServer(partitionIndex, makeTestPartition(partitionIndex, kPartitionCount), kEdgeDirection);
}

PeerAddress peerAt(uint16_t port, int32_t partitionIndex) {
    return PeerAddress{/*host=*/"127.0.0.1", port, partitionIndex};
}

NeighborFetchClientConfig makeClientConfig(const std::vector<PeerAddress>& peers) {
    NeighborFetchClientConfig config;
    config.partitionIndex = kOwnPartitionIndex;
    config.numPartitions = kPartitionCount;
    config.edgeDirection = kEdgeDirection;
    config.edgeTypes = toLocalEdgeTypes(makeTestPartition(kOwnPartitionIndex, kPartitionCount));
    config.partitionBookByNodeTypeIndex.push_back(makeTestBook(kPartitionCount));
    config.peers = peers;
    config.withEdge = true;
    config.requestTimeoutSeconds = 30;
    config.mergeWindowMicroseconds = std::nullopt;
    return config;
}

torch::Tensor idTensor(const std::vector<int64_t>& values) {
    return torch::tensor(values, torch::kLong);
}

using IdsByEdgeType = std::vector<std::pair<int32_t, torch::Tensor>>;

IdsByEdgeType idsForEdgeTypeA(const std::vector<int64_t>& values) {
    return IdsByEdgeType{{kEdgeTypeA, idTensor(values)}};
}

// The rows of the whole graph, the reference for every comparison.
const std::vector<gigl::RegisteredCsr>& referenceCsrs() {
    static const std::vector<gigl::RegisteredCsr> csrs = [] {
        std::vector<gigl::RegisteredCsr> built;
        for (const TestCsr& csr : makeWholeTestGraph()) {
            built.push_back(gigl::makeRegisteredCsr(csr.indptr,
                                                    csr.indices,
                                                    csr.edgeIds,
                                                    /*edgeWeights=*/std::nullopt,
                                                    csr.compressedIdOffset,
                                                    /*withEdge=*/true));
        }
        return built;
    }();
    return csrs;
}

void expectRowsMatchReference(const FetchRows& actual, int32_t edgeTypeIndex, const torch::Tensor& ids) {
    const auto [neighbors, counts, edgeIds] =
        gigl::lookupNeighbors(referenceCsrs()[edgeTypeIndex], ids, kRequestedNeighborsPerId);
    EXPECT_TRUE(torch::equal(actual.neighbors, neighbors));
    EXPECT_TRUE(torch::equal(actual.counts, counts));
    ASSERT_TRUE(actual.edgeIds.has_value());
    ASSERT_TRUE(edgeIds.has_value());
    EXPECT_TRUE(torch::equal(*actual.edgeIds, *edgeIds));
}

void expectCompletionMatchesReference(const FetchCompletion& completion, const IdsByEdgeType& idsByEdgeType) {
    ASSERT_FALSE(completion.errorMessage.has_value()) << *completion.errorMessage;
    ASSERT_EQ(completion.rowsByEdgeTypeIndex.size(), idsByEdgeType.size());
    for (size_t i = 0; i < idsByEdgeType.size(); ++i) {
        EXPECT_EQ(completion.rowsByEdgeTypeIndex[i].first, idsByEdgeType[i].first);
        expectRowsMatchReference(
            completion.rowsByEdgeTypeIndex[i].second, idsByEdgeType[i].first, idsByEdgeType[i].second);
    }
}

// Waits on the eventfd until `expectedCount` completions have been taken or the timeout passes.
std::vector<FetchCompletion> waitForCompletions(NeighborFetchClient& client,
                                                size_t expectedCount,
                                                std::chrono::milliseconds timeout = kCompletionTimeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::vector<FetchCompletion> completions;
    while (completions.size() < expectedCount) {
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        if (remaining.count() <= 0) {
            break;
        }
        pollfd pollDescriptor{/*fd=*/client.completionFileDescriptor(), /*events=*/POLLIN, /*revents=*/0};
        ::poll(&pollDescriptor, /*nfds=*/1, static_cast<int>(remaining.count()));
        for (FetchCompletion& completion : client.takeCompletions()) {
            completions.push_back(std::move(completion));
        }
    }
    return completions;
}

bool completionFileDescriptorIsReadable(const NeighborFetchClient& client) {
    pollfd pollDescriptor{/*fd=*/client.completionFileDescriptor(), /*events=*/POLLIN, /*revents=*/0};
    return ::poll(&pollDescriptor, /*nfds=*/1, /*timeout=*/0) == 1;
}

// Condition polling with a deadline, for observing a counter; never used to order two threads.
bool waitUntil(const std::function<bool()>& predicate, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// Accumulates takeCounters() deltas.
class CounterTotals {
public:
    explicit CounterTotals(NeighborFetchClient& client) : _client(client) {}

    int64_t get(const std::string& name) {
        for (const auto& [counterName, delta] : _client.takeCounters()) {
            _totals[counterName] += delta;
        }
        return _totals[name];
    }

private:
    NeighborFetchClient& _client;
    std::map<std::string, int64_t> _totals;
};

// Opens the gate and joins the thread on scope exit, also when an assertion fails.
class SubmitterThread {
public:
    SubmitterThread(std::shared_ptr<SubmitGate> gate, std::function<void()> body)
        : _gate(std::move(gate)), _thread(std::move(body)) {}

    ~SubmitterThread() {
        _gate->open();
        _thread.join();
    }

private:
    std::shared_ptr<SubmitGate> _gate;
    std::thread _thread;
};

// Two real servers for partitions 1 and 2.
struct Cluster {
    Cluster() : server1(startServer(1)), server2(startServer(2)) {}

    std::vector<PeerAddress> peers() const {
        return {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)};
    }

    std::unique_ptr<NeighborFetchServer> server1;
    std::unique_ptr<NeighborFetchServer> server2;
};

} // namespace

TEST(NeighborFetchClient, ThreePartitionFetchMatchesDirectLookup) {
    Cluster cluster;
    NeighborFetchClient client(makeClientConfig(cluster.peers()));
    const IdsByEdgeType ids{{kEdgeTypeA, idTensor({5, 0, 7, 2, 4, 3, 11})}, {kEdgeTypeB, idTensor({1, 9})}};
    client.submit(/*token=*/1, ids, kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    EXPECT_EQ(completions[0].token, 1U);
    expectCompletionMatchesReference(completions[0], ids);
    EXPECT_EQ(completions[0].stats.at("nbr_rounds"), 1.0);
    EXPECT_EQ(completions[0].stats.at("nbr_rpc_count"), 2.0);
    EXPECT_EQ(client.numPendingFetches(), 0);
}

TEST(NeighborFetchClient, MergeWindowCoalescesFetchesToOnePeer) {
    Cluster cluster;
    NeighborFetchClientConfig config = makeClientConfig(cluster.peers());
    config.mergeWindowMicroseconds = INT32_MAX;
    NeighborFetchClient client(std::move(config));
    const IdsByEdgeType ids = idsForEdgeTypeA({1, 2});
    for (uint64_t token = 0; token < 10; ++token) {
        client.submit(token, ids, kRequestedNeighborsPerId);
    }
    client.flushNow();
    const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/10);
    ASSERT_EQ(completions.size(), 10U);
    for (const FetchCompletion& completion : completions) {
        expectCompletionMatchesReference(completion, ids);
    }
    CounterTotals counters(client);
    EXPECT_EQ(counters.get("tcp_frames_sent"), 2);
    EXPECT_EQ(counters.get("tcp_sub_requests_sent"), 20);
}

TEST(NeighborFetchClient, NoWindowSendsAtOnce) {
    Cluster cluster;
    NeighborFetchClientConfig config = makeClientConfig(cluster.peers());
    config.mergeWindowMicroseconds = 0;
    NeighborFetchClient client(std::move(config));
    const IdsByEdgeType ids = idsForEdgeTypeA({1, 2});
    for (uint64_t token = 0; token < 10; ++token) {
        client.submit(token, ids, kRequestedNeighborsPerId);
    }
    const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/10);
    ASSERT_EQ(completions.size(), 10U);
    for (const FetchCompletion& completion : completions) {
        expectCompletionMatchesReference(completion, ids);
    }
    CounterTotals counters(client);
    EXPECT_EQ(counters.get("tcp_frames_sent"), 20);
}

TEST(NeighborFetchClient, AdaptiveWindowFlushesALoneFetchAtOnce) {
    Cluster cluster;
    NeighborFetchClient client(makeClientConfig(cluster.peers()));
    const IdsByEdgeType ids = idsForEdgeTypeA({1, 2});
    client.submit(/*token=*/1, ids, kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectCompletionMatchesReference(completions[0], ids);
    CounterTotals counters(client);
    EXPECT_EQ(counters.get("tcp_frames_sent"), 2);
}

TEST(NeighborFetchClient, RepliesAreSplitBackPerFetch) {
    Cluster cluster;
    NeighborFetchClient client(makeClientConfig(cluster.peers()));
    constexpr int64_t kFetchCount = 50;
    std::map<uint64_t, IdsByEdgeType> idsByToken;
    for (int64_t i = 0; i < kFetchCount; ++i) {
        IdsByEdgeType ids{{kEdgeTypeA, idTensor({i % 12, (i * 5 + 1) % 12, (i * 7 + 3) % 12, (i * 11) % 12})},
                          {kEdgeTypeB, idTensor({(i * 3) % 12, (i + 4) % 12})}};
        idsByToken[static_cast<uint64_t>(100 + i)] = ids;
        client.submit(static_cast<uint64_t>(100 + i), ids, kRequestedNeighborsPerId);
    }
    const std::vector<FetchCompletion> completions = waitForCompletions(client, static_cast<size_t>(kFetchCount));
    ASSERT_EQ(completions.size(), static_cast<size_t>(kFetchCount));
    for (const FetchCompletion& completion : completions) {
        expectCompletionMatchesReference(completion, idsByToken.at(completion.token));
    }
}

TEST(NeighborFetchClient, LocalOnlyFetchCompletesWithoutTheNetwork) {
    NeighborFetchClient client(makeClientConfig(
        {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(closedLocalPort(), /*partitionIndex=*/2)}));
    const IdsByEdgeType ids = idsForEdgeTypeA({0, 3, 6});
    client.submit(/*token=*/1, ids, kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectCompletionMatchesReference(completions[0], ids);
    CounterTotals counters(client);
    EXPECT_EQ(counters.get("tcp_frames_sent"), 0);
}

TEST(NeighborFetchClient, EmptyIdTensorGivesEmptyRows) {
    Cluster cluster;
    NeighborFetchClient client(makeClientConfig(cluster.peers()));
    client.submit(/*token=*/1, IdsByEdgeType{{kEdgeTypeA, torch::empty({0}, torch::kLong)}}, kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_FALSE(completions[0].errorMessage.has_value()) << *completions[0].errorMessage;
    ASSERT_EQ(completions[0].rowsByEdgeTypeIndex.size(), 1U);
    EXPECT_EQ(completions[0].rowsByEdgeTypeIndex[0].second.counts.numel(), 0);
    EXPECT_EQ(completions[0].rowsByEdgeTypeIndex[0].second.neighbors.numel(), 0);
}

TEST(NeighborFetchClient, SilentPeerFailsTheFetchAtTheDeadline) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    SilentTestServer silentServer(/*answerHello=*/true, /*partitionIndex=*/2, correctFingerprint());
    NeighborFetchClientConfig config = makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(silentServer.port(), /*partitionIndex=*/2)});
    config.requestTimeoutSeconds = 0.2;
    NeighborFetchClient client(std::move(config));
    client.submit(/*token=*/1, idsForEdgeTypeA({1, 2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    EXPECT_NE(completions[0].errorMessage->find("partition 2"), std::string::npos) << *completions[0].errorMessage;
    EXPECT_TRUE(completions[0].rowsByEdgeTypeIndex.empty());

    const IdsByEdgeType healthyIds = idsForEdgeTypeA({1, 4});
    client.submit(/*token=*/2, healthyIds, kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> healthy = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(healthy.size(), 1U);
    expectCompletionMatchesReference(healthy[0], healthyIds);
}

TEST(NeighborFetchClient, LateReplyAfterDeadlineIsDropped) {
    DelayedTestServer delayedServer(/*partitionIndex=*/2, kPartitionCount, std::chrono::milliseconds(500));
    NeighborFetchClientConfig config = makeClientConfig(
        {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(delayedServer.port(), /*partitionIndex=*/2)});
    config.requestTimeoutSeconds = 0.1;
    NeighborFetchClient client(std::move(config));
    client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    // The server answers 500 ms after the request; wait past that so a late reply would have arrived.
    std::this_thread::sleep_for(std::chrono::milliseconds(700));
    EXPECT_TRUE(client.takeCompletions().empty());
    EXPECT_FALSE(completionFileDescriptorIsReadable(client));
}

TEST(NeighborFetchClient, ServerStoppedMidRequestFailsPendingAndThePeerStaysFailed) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    auto silentServer =
        std::make_unique<SilentTestServer>(/*answerHello=*/true, /*partitionIndex=*/2, correctFingerprint());
    NeighborFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(silentServer->port(), /*partitionIndex=*/2)}));
    CounterTotals counters(client);
    client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    // Wait until the request frame is on the wire, so the server is stopped while the request is pending.
    ASSERT_TRUE(waitUntil([&counters] { return counters.get("tcp_frames_sent") >= 1; }, kCompletionTimeout));
    EXPECT_TRUE(client.takeCompletions().empty());
    silentServer.reset();
    const std::vector<FetchCompletion> pending =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(pending.size(), 1U);
    ASSERT_TRUE(pending[0].errorMessage.has_value());

    const int64_t framesBefore = counters.get("tcp_frames_sent");
    const auto start = std::chrono::steady_clock::now();
    client.submit(/*token=*/2, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> failedAtOnce =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    ASSERT_EQ(failedAtOnce.size(), 1U);
    ASSERT_TRUE(failedAtOnce[0].errorMessage.has_value());
    EXPECT_LT(elapsed, std::chrono::milliseconds(100));
    EXPECT_EQ(counters.get("tcp_frames_sent"), framesBefore);
}

TEST(NeighborFetchClient, ConnectRefusedFailsTheFetch) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    NeighborFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(closedLocalPort(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
}

TEST(NeighborFetchClient, PeerAnsweringForAnotherPartitionFailsThePeer) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    NeighborFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server1->port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
}

TEST(NeighborFetchClient, SchemaMismatchFailsThePeer) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    std::vector<TestCsr> csrsWithOtherKeys = makeTestPartition(/*partitionIndex=*/2, kPartitionCount);
    csrsWithOtherKeys[1].key = "c";
    const auto server2 = startServer(/*partitionIndex=*/2, csrsWithOtherKeys, kEdgeDirection);
    NeighborFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
}

TEST(NeighborFetchClient, EdgeDirectionMismatchFailsThePeer) {
    Cluster cluster;
    NeighborFetchClientConfig config = makeClientConfig(cluster.peers());
    config.edgeDirection = "in";
    NeighborFetchClient client(std::move(config));
    client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
}

TEST(NeighborFetchClient, ProtocolErrorFromAPeerFailsThePeer) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    TestFrameServer misbehavingServer(
        [](const std::shared_ptr<TestConnection>& connection, const FrameHeader& header, std::vector<uint8_t>&) {
            if (header.messageType == MessageType::Hello) {
                connection->send(encodeHelloAck(
                    header.requestId, HelloAckMessage{/*serverPartitionIndex=*/2, /*maxFrameBytes=*/1ULL << 20}));
                return true;
            }
            connection->send(encodeError(ErrorMessage{header.requestId, kErrorCodeProtocol, "test protocol error"}));
            return false;
        });
    NeighborFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(misbehavingServer.port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> failed =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(failed.size(), 1U);
    ASSERT_TRUE(failed[0].errorMessage.has_value());
    EXPECT_NE(failed[0].errorMessage->find("test protocol error"), std::string::npos) << *failed[0].errorMessage;

    // The peer is marked failed: the next fetch to it fails without a reconnect.
    client.submit(/*token=*/2, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> failedAgain =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(failedAgain.size(), 1U);
    ASSERT_TRUE(failedAgain[0].errorMessage.has_value());
}

TEST(NeighborFetchClient, GoodbyeWithPendingSubRequestsFailsTheFetch) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    TestFrameServer leavingServer(
        [](const std::shared_ptr<TestConnection>& connection, const FrameHeader& header, std::vector<uint8_t>&) {
            if (header.messageType == MessageType::Hello) {
                connection->send(encodeHelloAck(
                    header.requestId, HelloAckMessage{/*serverPartitionIndex=*/2, /*maxFrameBytes=*/1ULL << 20}));
                return true;
            }
            connection->send(encodeGoodbye(/*requestId=*/0));
            return false;
        });
    NeighborFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(leavingServer.port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
}

TEST(NeighborFetchClient, ResponseLargerThanTheFrameLimitFailsOnlyThatFetch) {
    Cluster cluster;
    NeighborFetchClientConfig config = makeClientConfig(cluster.peers());
    // Large enough for HELLO_ACK and a one-id reply, too small for a four-id reply.
    config.maxFrameBytes = 200;
    NeighborFetchClient client(std::move(config));
    client.submit(/*token=*/1, idsForEdgeTypeA({1, 4, 7, 10}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> oversize =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(oversize.size(), 1U);
    ASSERT_TRUE(oversize[0].errorMessage.has_value());
    // The message tells the operator which setting to raise.
    EXPECT_NE(oversize[0].errorMessage->find("GIGL_NATIVE_FETCH_MAX_FRAME_BYTES"), std::string::npos)
        << *oversize[0].errorMessage;

    // The oversize payload is skipped and the connection keeps working.
    const IdsByEdgeType smallIds = idsForEdgeTypeA({1});
    client.submit(/*token=*/2, smallIds, kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> small = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(small.size(), 1U);
    expectCompletionMatchesReference(small[0], smallIds);
}

TEST(NeighborFetchClient, PeerThatNeverAnswersHelloFailsTheFetchAtTheDeadline) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    SilentTestServer silentServer(/*answerHello=*/false, /*partitionIndex=*/2, correctFingerprint());
    NeighborFetchClientConfig config = makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(silentServer.port(), /*partitionIndex=*/2)});
    config.requestTimeoutSeconds = 0.2;
    NeighborFetchClient client(std::move(config));
    client.submit(/*token=*/1, idsForEdgeTypeA({1, 2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    EXPECT_NE(completions[0].errorMessage->find("partition 2"), std::string::npos) << *completions[0].errorMessage;

    // The healthy peer is unaffected.
    const IdsByEdgeType healthyIds = idsForEdgeTypeA({1, 4});
    client.submit(/*token=*/2, healthyIds, kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> healthy = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(healthy.size(), 1U);
    expectCompletionMatchesReference(healthy[0], healthyIds);
}

TEST(NeighborFetchClient, LookupFailedErrorFailsOnlyTheFetchesOfItsOwnFrame) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    auto requestsSeen = std::make_shared<std::atomic<int>>(0);
    TestFrameServer flakyServer([requestsSeen](const std::shared_ptr<TestConnection>& connection,
                                               const FrameHeader& header,
                                               std::vector<uint8_t>& payload) {
        if (header.messageType == MessageType::Hello) {
            connection->send(encodeHelloAck(header.requestId,
                                            HelloAckMessage{/*serverPartitionIndex=*/2, /*maxFrameBytes=*/1ULL << 20}));
            return true;
        }
        if (header.messageType != MessageType::NeighborRequest) {
            return false; // the client's GOODBYE at shutdown
        }
        if (requestsSeen->fetch_add(1) == 0) {
            connection->send(
                encodeError(ErrorMessage{header.requestId, kErrorCodeLookupFailed, "test lookup failure"}));
            return true;
        }
        std::vector<NeighborSubRequest> subRequests;
        EXPECT_EQ(decodeNeighborRequest(header, payload.data(), payload.size(), subRequests).status, DecodeStatus::Ok);
        std::vector<NeighborSubResponse> subResponses;
        for (const NeighborSubRequest& subRequest : subRequests) {
            subResponses.push_back(NeighborSubResponse{subRequest.subRequestId,
                                                       /*status=*/0,
                                                       std::vector<int64_t>(subRequest.ids.size(), 0),
                                                       /*neighbors=*/{},
                                                       /*edgeIds=*/{}});
        }
        const bool withEdgeIds = (header.flags & kFlagWithEdgeIds) != 0;
        connection->send(encodeNeighborResponse(header.requestId, withEdgeIds, subResponses));
        return true;
    });
    NeighborFetchClientConfig config = makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(flakyServer.port(), /*partitionIndex=*/2)});
    config.mergeWindowMicroseconds = 0; // one frame per submit
    NeighborFetchClient client(std::move(config));
    client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    client.submit(/*token=*/2, idsForEdgeTypeA({5}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/2);
    ASSERT_EQ(completions.size(), 2U);
    std::map<uint64_t, const FetchCompletion*> byToken;
    for (const FetchCompletion& completion : completions) {
        byToken[completion.token] = &completion;
    }
    ASSERT_TRUE(byToken.at(1)->errorMessage.has_value());
    EXPECT_NE(byToken.at(1)->errorMessage->find("test lookup failure"), std::string::npos)
        << *byToken.at(1)->errorMessage;
    EXPECT_FALSE(byToken.at(2)->errorMessage.has_value());

    // The peer stays usable after a LookupFailed.
    client.submit(/*token=*/3, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> later = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(later.size(), 1U);
    EXPECT_FALSE(later[0].errorMessage.has_value());
}

TEST(NeighborFetchClient, RequestsAreSplitToTheServersMaxFrameBytes) {
    const IdsByEdgeType ids = idsForEdgeTypeA({1, 4, 7, 10});
    // The size of one request frame with a single four-id sub-request; two sub-requests do not fit in it.
    const uint64_t oneSubRequestFrameBytes =
        encodeNeighborRequest(
            /*requestId=*/1,
            /*withEdgeIds=*/true,
            {NeighborSubRequest{/*subRequestId=*/1, /*edgeTypeId=*/0, kRequestedNeighborsPerId, {1, 4, 7, 10}}})
            .size();
    const auto server1 = startServer(
        /*partitionIndex=*/1, makeTestPartition(1, kPartitionCount), kEdgeDirection, oneSubRequestFrameBytes + 8);
    const auto server2 = startServer(/*partitionIndex=*/2);
    NeighborFetchClientConfig config = makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)});
    config.mergeWindowMicroseconds = INT32_MAX;
    NeighborFetchClient client(std::move(config));
    for (uint64_t token = 0; token < 3; ++token) {
        client.submit(token, ids, kRequestedNeighborsPerId);
    }
    client.flushNow();
    const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/3);
    ASSERT_EQ(completions.size(), 3U);
    for (const FetchCompletion& completion : completions) {
        expectCompletionMatchesReference(completion, ids);
    }
    CounterTotals counters(client);
    EXPECT_EQ(counters.get("tcp_sub_requests_sent"), 3);
    EXPECT_EQ(counters.get("tcp_frames_sent"), 3); // one frame per sub-request, because two never fit in one
}

TEST(NeighborFetchClient, RequestLargerThanTheServersFrameLimitFailsWithoutBreakingThePeer) {
    const auto server1 = startServer(
        /*partitionIndex=*/1, makeTestPartition(1, kPartitionCount), kEdgeDirection, /*maxFrameBytes=*/300);
    const auto server2 = startServer(/*partitionIndex=*/2);
    NeighborFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)}));
    std::vector<int64_t> manyIds;
    for (int64_t id = 1; id < 600; id += 3) { // every id of partition 1
        manyIds.push_back(id % gigl::transport::test::kTestNodeCount);
    }
    client.submit(/*token=*/1, idsForEdgeTypeA(manyIds), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> oversize = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(oversize.size(), 1U);
    ASSERT_TRUE(oversize[0].errorMessage.has_value());
    EXPECT_NE(oversize[0].errorMessage->find("GIGL_NATIVE_FETCH_MAX_FRAME_BYTES"), std::string::npos)
        << *oversize[0].errorMessage;

    const IdsByEdgeType smallIds = idsForEdgeTypeA({1});
    client.submit(/*token=*/2, smallIds, kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> small = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(small.size(), 1U);
    expectCompletionMatchesReference(small[0], smallIds);
}

TEST(NeighborFetchClient, HugeRequestTimeoutDoesNotOverflowTheDeadline) {
    Cluster cluster;
    NeighborFetchClientConfig config = makeClientConfig(cluster.peers());
    config.requestTimeoutSeconds = 1e300;
    NeighborFetchClient client(std::move(config));
    const IdsByEdgeType ids = idsForEdgeTypeA({1, 2});
    client.submit(/*token=*/1, ids, kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectCompletionMatchesReference(completions[0], ids);
}

TEST(NeighborFetchClient, ShutdownWithFetchesInFlightFailsThemOnce) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    SilentTestServer silentServer(/*answerHello=*/true, /*partitionIndex=*/2, correctFingerprint());
    NeighborFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(silentServer.port(), /*partitionIndex=*/2)}));
    for (uint64_t token = 0; token < 5; ++token) {
        client.submit(token, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    }
    client.shutdown();
    const std::vector<FetchCompletion> completions = client.takeCompletions();
    ASSERT_EQ(completions.size(), 5U);
    for (const FetchCompletion& completion : completions) {
        ASSERT_TRUE(completion.errorMessage.has_value());
        EXPECT_EQ(*completion.errorMessage, "neighbor fetch client shut down");
    }
    EXPECT_THROW(client.submit(/*token=*/99, idsForEdgeTypeA({2}), kRequestedNeighborsPerId), std::runtime_error);
    client.shutdown();
    EXPECT_TRUE(client.takeCompletions().empty());
    EXPECT_EQ(client.numPendingFetches(), 0);
}

TEST(NeighborFetchClient, DestroyingTheClientWithFetchesInFlightDoesNotCrash) {
    for (int32_t iteration = 0; iteration < 20; ++iteration) {
        DelayedTestServer delayedServer(/*partitionIndex=*/2, kPartitionCount, std::chrono::milliseconds(200));
        auto client = std::make_unique<NeighborFetchClient>(makeClientConfig(
            {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(delayedServer.port(), /*partitionIndex=*/2)}));
        client->submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
        client.reset();
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
    }
}

TEST(NeighborFetchClient, SubmitGateBlocksSubmitUntilOpened) {
    Cluster cluster;
    NeighborFetchClientConfig config = makeClientConfig(cluster.peers());
    const auto gate = std::make_shared<SubmitGate>();
    config.testSubmitGate = gate;
    NeighborFetchClient client(std::move(config));
    const IdsByEdgeType ids = idsForEdgeTypeA({1, 2});
    std::atomic<bool> submitReturned{false};
    {
        SubmitterThread submitter(gate, [&client, &ids, &submitReturned] {
            client.submit(/*token=*/1, ids, kRequestedNeighborsPerId);
            submitReturned = true;
        });
        ASSERT_TRUE(waitUntil([&gate] { return gate->isWaiting(); }, kCompletionTimeout));
        EXPECT_FALSE(submitReturned.load());
        EXPECT_FALSE(completionFileDescriptorIsReadable(client));
        gate->open();
    }
    EXPECT_TRUE(submitReturned.load());
    const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectCompletionMatchesReference(completions[0], ids);
}

TEST(NeighborFetchClient, DuplicateTokenAndBadTensorsThrow) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    SilentTestServer silentServer(/*answerHello=*/true, /*partitionIndex=*/2, correctFingerprint());
    NeighborFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(silentServer.port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/7, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    EXPECT_THROW(client.submit(/*token=*/7, idsForEdgeTypeA({2}), kRequestedNeighborsPerId), std::runtime_error);

    const IdsByEdgeType int32Ids{{kEdgeTypeA, torch::tensor(std::vector<int32_t>{1, 2}, torch::kInt)}};
    EXPECT_THROW(client.submit(/*token=*/8, int32Ids, kRequestedNeighborsPerId), std::invalid_argument);
    const IdsByEdgeType twoDimensionalIds{{kEdgeTypeA, torch::zeros({2, 2}, torch::kLong)}};
    EXPECT_THROW(client.submit(/*token=*/8, twoDimensionalIds, kRequestedNeighborsPerId), std::invalid_argument);
    const IdsByEdgeType outOfRangeIndex{{/*edgeTypeIndex=*/2, idTensor({1})}};
    EXPECT_THROW(client.submit(/*token=*/8, outOfRangeIndex, kRequestedNeighborsPerId), std::invalid_argument);
    const IdsByEdgeType duplicateIndex{{kEdgeTypeA, idTensor({1})}, {kEdgeTypeA, idTensor({4})}};
    EXPECT_THROW(client.submit(/*token=*/8, duplicateIndex, kRequestedNeighborsPerId), std::invalid_argument);
    // A rejected submit leaves no fetch behind.
    EXPECT_EQ(client.numPendingFetches(), 1);
}

TEST(NeighborFetchClient, IdOutsideTheBookFailsOnlyThatFetch) {
    Cluster cluster;
    NeighborFetchClient client(makeClientConfig(cluster.peers()));
    client.submit(/*token=*/1, idsForEdgeTypeA({1, 12}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> failed = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(failed.size(), 1U);
    ASSERT_TRUE(failed[0].errorMessage.has_value());

    const IdsByEdgeType ids = idsForEdgeTypeA({1, 2});
    client.submit(/*token=*/2, ids, kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> succeeded = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(succeeded.size(), 1U);
    expectCompletionMatchesReference(succeeded[0], ids);
}

TEST(NeighborFetchClient, ConstructorRejectsInvalidConfigs) {
    const std::vector<PeerAddress> goodPeers{peerAt(closedLocalPort(), /*partitionIndex=*/1),
                                             peerAt(closedLocalPort(), /*partitionIndex=*/2)};

    NeighborFetchClientConfig zeroTimeout = makeClientConfig(goodPeers);
    zeroTimeout.requestTimeoutSeconds = 0;
    EXPECT_THROW(NeighborFetchClient{std::move(zeroTimeout)}, std::invalid_argument);

    NeighborFetchClientConfig unsortedKeys = makeClientConfig(goodPeers);
    std::swap(unsortedKeys.edgeTypes[0], unsortedKeys.edgeTypes[1]);
    EXPECT_THROW(NeighborFetchClient{std::move(unsortedKeys)}, std::invalid_argument);

    NeighborFetchClientConfig missingPeer = makeClientConfig({goodPeers[0]});
    EXPECT_THROW(NeighborFetchClient{std::move(missingPeer)}, std::invalid_argument);

    NeighborFetchClientConfig duplicatePeer = makeClientConfig({goodPeers[0], goodPeers[0]});
    EXPECT_THROW(NeighborFetchClient{std::move(duplicatePeer)}, std::invalid_argument);

    NeighborFetchClientConfig peerForOwnPartition =
        makeClientConfig({peerAt(closedLocalPort(), /*partitionIndex=*/0), goodPeers[0]});
    EXPECT_THROW(NeighborFetchClient{std::move(peerForOwnPartition)}, std::invalid_argument);

    NeighborFetchClientConfig zeroMaxFrameBytes = makeClientConfig(goodPeers);
    zeroMaxFrameBytes.maxFrameBytes = 0;
    EXPECT_THROW(NeighborFetchClient{std::move(zeroMaxFrameBytes)}, std::invalid_argument);

    NeighborFetchClientConfig sourceNodeTypeOutOfRange = makeClientConfig(goodPeers);
    sourceNodeTypeOutOfRange.edgeTypes =
        toLocalEdgeTypes(makeTestPartition(kOwnPartitionIndex, kPartitionCount), /*sourceNodeTypeIndex=*/5);
    EXPECT_THROW(NeighborFetchClient{std::move(sourceNodeTypeOutOfRange)}, std::invalid_argument);
}

namespace {

// Takes completions until one per token has arrived, waits `settle` for strays, and expects exactly one completion per
// token and nothing else, then that nothing is pending and the descriptor is quiet.
void expectExactlyOneCompletionPerToken(NeighborFetchClient& client,
                                        const std::set<uint64_t>& tokens,
                                        std::chrono::milliseconds settle) {
    std::map<uint64_t, int> completionsByToken;
    for (const FetchCompletion& completion : waitForCompletions(client, tokens.size())) {
        ++completionsByToken[completion.token];
    }
    std::this_thread::sleep_for(settle);
    for (const FetchCompletion& completion : client.takeCompletions()) {
        ++completionsByToken[completion.token];
    }
    for (const uint64_t token : tokens) {
        EXPECT_EQ(completionsByToken[token], 1) << "token " << token;
    }
    EXPECT_EQ(completionsByToken.size(), tokens.size());
    EXPECT_EQ(client.numPendingFetches(), 0);
    EXPECT_FALSE(completionFileDescriptorIsReadable(client));
}

constexpr std::chrono::milliseconds kShortSettle{200};

} // namespace

// Every way a fetch can end, each with its own client: one completion per fetch, and none afterwards.
TEST(NeighborFetchClient, EveryFetchEndsInExactlyOneCompletionOnEveryPath) {
    struct ExitPath {
        const char* name;
        std::function<void()> run;
    };
    const std::vector<ExitPath> exitPaths{
        {"success",
         [] {
             Cluster cluster;
             NeighborFetchClient client(makeClientConfig(cluster.peers()));
             client.submit(/*token=*/1, idsForEdgeTypeA({1, 2}), kRequestedNeighborsPerId);
             client.submit(/*token=*/2, idsForEdgeTypeA({4, 5, 0}), kRequestedNeighborsPerId);
             expectExactlyOneCompletionPerToken(client, {1, 2}, kShortSettle);
         }},
        {"local only",
         [] {
             NeighborFetchClient client(makeClientConfig(
                 {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(closedLocalPort(), /*partitionIndex=*/2)}));
             client.submit(/*token=*/1, idsForEdgeTypeA({0, 3}), kRequestedNeighborsPerId);
             client.submit(/*token=*/2, idsForEdgeTypeA({6}), kRequestedNeighborsPerId);
             expectExactlyOneCompletionPerToken(client, {1, 2}, kShortSettle);
         }},
        {"deadline, with the reply arriving after it",
         [] {
             DelayedTestServer delayedServer(/*partitionIndex=*/2, kPartitionCount, std::chrono::milliseconds(500));
             NeighborFetchClientConfig config = makeClientConfig(
                 {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(delayedServer.port(), /*partitionIndex=*/2)});
             config.requestTimeoutSeconds = 0.1;
             NeighborFetchClient client(std::move(config));
             client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
             client.submit(/*token=*/2, idsForEdgeTypeA({5}), kRequestedNeighborsPerId);
             expectExactlyOneCompletionPerToken(client, {1, 2}, std::chrono::milliseconds(700));
         }},
        {"peer death",
         [] {
             auto silentServer =
                 std::make_unique<SilentTestServer>(/*answerHello=*/true, /*partitionIndex=*/2, correctFingerprint());
             NeighborFetchClient client(makeClientConfig({peerAt(closedLocalPort(), /*partitionIndex=*/1),
                                                          peerAt(silentServer->port(), /*partitionIndex=*/2)}));
             CounterTotals counters(client);
             // Token 1 asks the same peer for two edge types, so the peer's failure reaches it twice.
             client.submit(/*token=*/1,
                           IdsByEdgeType{{kEdgeTypeA, idTensor({2})}, {kEdgeTypeB, idTensor({2})}},
                           kRequestedNeighborsPerId);
             client.submit(/*token=*/2, idsForEdgeTypeA({5}), kRequestedNeighborsPerId);
             ASSERT_TRUE(waitUntil([&counters] { return counters.get("tcp_frames_sent") >= 1; }, kCompletionTimeout));
             silentServer.reset();
             // A fetch submitted after the peer failed is failed at once, also once.
             expectExactlyOneCompletionPerToken(client, {1, 2}, kShortSettle);
             client.submit(/*token=*/3, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
             expectExactlyOneCompletionPerToken(client, {3}, kShortSettle);
         }},
        {"lookup failure reported by the server",
         [] {
             TestFrameServer failingServer([](const std::shared_ptr<TestConnection>& connection,
                                              const FrameHeader& header,
                                              std::vector<uint8_t>&) {
                 if (header.messageType == MessageType::Hello) {
                     connection->send(encodeHelloAck(
                         header.requestId, HelloAckMessage{/*serverPartitionIndex=*/2, /*maxFrameBytes=*/1ULL << 20}));
                     return true;
                 }
                 if (header.messageType != MessageType::NeighborRequest) {
                     return false; // the client's GOODBYE at shutdown
                 }
                 connection->send(
                     encodeError(ErrorMessage{header.requestId, kErrorCodeLookupFailed, "test lookup failure"}));
                 return true;
             });
             NeighborFetchClientConfig config = makeClientConfig(
                 {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(failingServer.port(), /*partitionIndex=*/2)});
             config.mergeWindowMicroseconds = 0; // one frame per submit
             NeighborFetchClient client(std::move(config));
             client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
             client.submit(/*token=*/2, idsForEdgeTypeA({5}), kRequestedNeighborsPerId);
             expectExactlyOneCompletionPerToken(client, {1, 2}, kShortSettle);
         }},
        {"shutdown",
         [] {
             SilentTestServer silentServer(/*answerHello=*/true, /*partitionIndex=*/2, correctFingerprint());
             NeighborFetchClient client(makeClientConfig(
                 {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(silentServer.port(), /*partitionIndex=*/2)}));
             for (uint64_t token = 1; token <= 3; ++token) {
                 client.submit(token, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
             }
             client.shutdown();
             expectExactlyOneCompletionPerToken(client, {1, 2, 3}, kShortSettle);
         }},
    };
    for (const ExitPath& exitPath : exitPaths) {
        SCOPED_TRACE(exitPath.name);
        exitPath.run();
    }
}

TEST(NeighborFetchClient, SubmitAfterShutdownThrowsAndReservesNoToken) {
    Cluster cluster;
    NeighborFetchClient client(makeClientConfig(cluster.peers()));
    client.shutdown();
    // One fetch that needs a remote peer and one that is answered locally: both are refused.
    EXPECT_THROW(client.submit(/*token=*/1, idsForEdgeTypeA({1, 2}), kRequestedNeighborsPerId), std::runtime_error);
    EXPECT_THROW(client.submit(/*token=*/2, idsForEdgeTypeA({0, 3}), kRequestedNeighborsPerId), std::runtime_error);
    EXPECT_EQ(client.numPendingFetches(), 0);
    EXPECT_TRUE(client.takeCompletions().empty());
    EXPECT_FALSE(completionFileDescriptorIsReadable(client));
}

// The gate holds a submit after it has reserved its token, so shutdown can overtake it: the submit must then throw
// and give the token back.
TEST(NeighborFetchClient, ASubmitThatShutdownOvertakesThrowsAndReleasesItsToken) {
    Cluster cluster;
    NeighborFetchClientConfig config = makeClientConfig(cluster.peers());
    const auto gate = std::make_shared<SubmitGate>();
    config.testSubmitGate = gate;
    NeighborFetchClient client(std::move(config));
    std::atomic<bool> submitThrew{false};
    {
        SubmitterThread submitter(gate, [&client, &submitThrew] {
            try {
                client.submit(/*token=*/1, idsForEdgeTypeA({1, 2}), kRequestedNeighborsPerId);
            } catch (const std::runtime_error&) {
                submitThrew = true;
            }
        });
        ASSERT_TRUE(waitUntil([&gate] { return gate->isWaiting(); }, kCompletionTimeout));
        EXPECT_EQ(client.numPendingFetches(), 1);
        client.shutdown();
        gate->open();
    }
    EXPECT_TRUE(submitThrew.load());
    EXPECT_EQ(client.numPendingFetches(), 0);
    EXPECT_TRUE(client.takeCompletions().empty());
}

TEST(NeighborFetchClient, TheCompletionDescriptorIsReadableExactlyWhileCompletionsWait) {
    Cluster cluster;
    NeighborFetchClient client(makeClientConfig(cluster.peers()));
    EXPECT_FALSE(completionFileDescriptorIsReadable(client));

    // A fetch answered locally completes before submit returns.
    client.submit(/*token=*/1, idsForEdgeTypeA({0, 3}), kRequestedNeighborsPerId);
    EXPECT_TRUE(completionFileDescriptorIsReadable(client));
    EXPECT_EQ(client.takeCompletions().size(), 1U);
    EXPECT_FALSE(completionFileDescriptorIsReadable(client));

    // A fetch answered by a peer: the descriptor becomes readable when the reply arrives.
    client.submit(/*token=*/2, idsForEdgeTypeA({1, 2}), kRequestedNeighborsPerId);
    pollfd pollDescriptor{/*fd=*/client.completionFileDescriptor(), /*events=*/POLLIN, /*revents=*/0};
    ASSERT_EQ(::poll(&pollDescriptor, /*nfds=*/1, static_cast<int>(kCompletionTimeout.count())), 1);
    EXPECT_EQ(client.takeCompletions().size(), 1U);
    EXPECT_FALSE(completionFileDescriptorIsReadable(client));
}

// A forked child holds copies of the client's memory but not its IO thread: using the client there must throw, and
// destroying it must leak instead of joining a thread that does not exist.
TEST(NeighborFetchClient, ASubmitInAForkedChildThrowsAndDestroyingTheClientThereDoesNotHang) {
    auto client = std::make_unique<NeighborFetchClient>(makeClientConfig(
        {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(closedLocalPort(), /*partitionIndex=*/2)}));
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        // Leave without running gtest teardown; the alarm kills the child if the destructor hangs.
        ::alarm(20);
        try {
            client->submit(/*token=*/1, idsForEdgeTypeA({1}), kRequestedNeighborsPerId);
            ::_exit(1); // submit did not throw
        } catch (const std::runtime_error&) {
        } catch (...) {
            ::_exit(2); // submit threw something else
        }
        client.reset();
        ::_exit(0);
    }
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, /*options=*/0), child);
    ASSERT_TRUE(WIFEXITED(status)) << "the child was killed, so the destructor probably hung";
    EXPECT_EQ(WEXITSTATUS(status), 0);
}
