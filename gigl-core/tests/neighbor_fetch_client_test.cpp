#include <gtest/gtest.h>

#include "networking/neighbor_fetch_client.h"

#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "networking/neighbor_fetch_server.h"
#include "networking/wire_format.h"
#include "sampling/neighbor_lookup.h"
#include "transport_test_util.h"

using namespace gigl::networking;
using gigl::networking::test::closedLocalPort;
using gigl::networking::test::DelayedTestServer;
using gigl::networking::test::encodeTestNeighborResponse;
using gigl::networking::test::makeTestBook;
using gigl::networking::test::makeTestPartition;
using gigl::networking::test::makeWholeTestGraph;
using gigl::networking::test::SilentTestServer;
using gigl::networking::test::TestCsr;
using gigl::networking::test::TestFrame;
using gigl::networking::test::TestNeighborSubResponse;
using gigl::networking::test::toBytes;
using gigl::networking::test::toLocalEdgeTypes;
using gigl::networking::test::toNeighborSubRequests;
using gigl::networking::test::toServedEdgeTypes;
using gigl::networking::test::test_server_detail::TestConnection;
using gigl::networking::test::test_server_detail::TestFrameServer;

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
    // The default window is adaptive: with no flush call, fetches that arrive together share request frames. Unmerged
    // there would be one frame per fetch and peer (100); only an upper bound is asserted because the split is timing.
    CounterTotals counters(client);
    EXPECT_LT(counters.get("tcp_frames_sent"), 2 * kFetchCount);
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
    // Wait until the late reply has arrived (past the HELLO_ACK of 48 bytes and a reply of at least 64), never for a
    // fixed time.
    CounterTotals counters(client);
    ASSERT_TRUE(waitUntil([&counters] { return counters.get("tcp_bytes_received") >= 48 + 64; }, kCompletionTimeout));
    EXPECT_TRUE(client.takeCompletions().empty());
    EXPECT_FALSE(completionFileDescriptorIsReadable(client));
}

namespace {

// Peer 1 is a healthy server and peer 2 is the port given. Fetch one needs peer 2: it must fail with `cause` in its
// message. A second fetch of peer 2's rows must fail at once, with no new request frame, and a fetch that needs only
// peer 1 must still succeed.
void expectPeerFailsAndStaysFailed(uint16_t peerTwoPort,
                                   const std::string& cause,
                                   const std::function<void(CounterTotals&)>& beforeFirstCompletion) {
    const auto server1 = startServer(/*partitionIndex=*/1);
    NeighborFetchClient client(
        makeClientConfig({peerAt(server1->port(), /*partitionIndex=*/1), peerAt(peerTwoPort, /*partitionIndex=*/2)}));
    CounterTotals counters(client);
    client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    beforeFirstCompletion(counters);
    const std::vector<FetchCompletion> first =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(first.size(), 1U);
    ASSERT_TRUE(first[0].errorMessage.has_value());
    EXPECT_NE(first[0].errorMessage->find(cause), std::string::npos) << *first[0].errorMessage;

    const int64_t framesBefore = counters.get("tcp_frames_sent");
    const auto start = std::chrono::steady_clock::now();
    client.submit(/*token=*/2, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> second =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(second.size(), 1U);
    ASSERT_TRUE(second[0].errorMessage.has_value());
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(1000));
    EXPECT_EQ(counters.get("tcp_frames_sent"), framesBefore);

    const IdsByEdgeType healthyIds = idsForEdgeTypeA({1, 4});
    client.submit(/*token=*/3, healthyIds, kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> healthy = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(healthy.size(), 1U);
    expectCompletionMatchesReference(healthy[0], healthyIds);
}

void doNothing(CounterTotals&) {}

} // namespace

// A peer that fails (refused, reset, protocol error, GOODBYE) fails the fetches waiting on it and stays failed, and
// the other peers are unaffected.
TEST(NeighborFetchClient, AFailedPeerFailsTheFetchesWaitingOnItAndStaysFailed) {
    {
        SCOPED_TRACE("protocol error");
        TestFrameServer server([](const std::shared_ptr<TestConnection>& connection, const TestFrame& frame) {
            if (frame.type() == wire::Body::Hello) {
                connection->send(encodeHelloAck(
                    frame.requestId(), HelloAckMessage{/*serverPartitionIndex=*/2, /*maxFrameBytes=*/1ULL << 20}));
                return true;
            }
            connection->send(encodeError(
                ErrorMessage{frame.requestId(), static_cast<uint32_t>(ErrorCode::Protocol), "test protocol error"}));
            return false;
        });
        expectPeerFailsAndStaysFailed(server.port(), "test protocol error", doNothing);
    }
    {
        SCOPED_TRACE("goodbye");
        TestFrameServer server([](const std::shared_ptr<TestConnection>& connection, const TestFrame& frame) {
            if (frame.type() == wire::Body::Hello) {
                connection->send(encodeHelloAck(
                    frame.requestId(), HelloAckMessage{/*serverPartitionIndex=*/2, /*maxFrameBytes=*/1ULL << 20}));
                return true;
            }
            connection->send(encodeGoodbye(/*requestId=*/0));
            return false;
        });
        expectPeerFailsAndStaysFailed(server.port(), "GOODBYE", doNothing);
    }
    {
        SCOPED_TRACE("connection refused");
        expectPeerFailsAndStaysFailed(closedLocalPort(), "partition 2", doNothing);
    }
    {
        SCOPED_TRACE("server stopped with the request pending");
        auto silentServer =
            std::make_unique<SilentTestServer>(/*answerHello=*/true, /*partitionIndex=*/2, correctFingerprint());
        expectPeerFailsAndStaysFailed(silentServer->port(), "partition 2", [&silentServer](CounterTotals& counters) {
            // The request frame is on the wire, so the server stops while the request is pending.
            ASSERT_TRUE(waitUntil([&counters] { return counters.get("tcp_frames_sent") >= 1; }, kCompletionTimeout));
            silentServer.reset();
        });
    }
}

// A reply that breaks the protocol fails the peer and names the cause: counts that do not sum to the neighbors, and
// bytes that are no FlatBuffer.
TEST(NeighborFetchClient, HostileRepliesFailThePeer) {
    for (const bool garbage : {false, true}) {
        SCOPED_TRACE(garbage);
        TestFrameServer server([garbage](const std::shared_ptr<TestConnection>& connection, const TestFrame& frame) {
            if (frame.type() == wire::Body::Hello) {
                connection->send(encodeHelloAck(
                    frame.requestId(), HelloAckMessage{/*serverPartitionIndex=*/2, /*maxFrameBytes=*/1ULL << 20}));
                return true;
            }
            if (frame.type() != wire::Body::NeighborRequest) {
                return false;
            }
            const auto& request = *frame.root().body_as_NeighborRequest();
            std::vector<TestNeighborSubResponse> subResponses;
            for (const NeighborSubRequest& subRequest : toNeighborSubRequests(request)) {
                // One count of 5 but no neighbors: the counts do not sum to the neighbors.
                subResponses.push_back({subRequest.subRequestId, /*status=*/0, {5}, {}, {}});
            }
            std::vector<uint8_t> bytes =
                toBytes(encodeTestNeighborResponse(frame.requestId(), request.with_edge_ids(), subResponses));
            if (garbage) {
                for (size_t index = 4; index < 12; ++index) {
                    bytes[index] = 0xFF; // the root offset points far outside the frame
                }
            }
            connection->send(std::move(bytes));
            return false;
        });
        expectPeerFailsAndStaysFailed(server.port(), "partition 2", doNothing);
    }
}

// The handshake refuses a server of another schema, and the peer's failure names the cause.
TEST(NeighborFetchClient, AServerOfAnotherSchemaFailsThePeerAndNamesTheCause) {
    {
        SCOPED_TRACE("another edge type key");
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
        EXPECT_NE(completions[0].errorMessage->find("schema mismatch"), std::string::npos)
            << *completions[0].errorMessage;
    }
    {
        SCOPED_TRACE("another edge direction");
        Cluster cluster;
        NeighborFetchClientConfig config = makeClientConfig(cluster.peers());
        config.edgeDirection = "in";
        NeighborFetchClient client(std::move(config));
        client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
        const std::vector<FetchCompletion> completions =
            waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
        ASSERT_EQ(completions.size(), 1U);
        ASSERT_TRUE(completions[0].errorMessage.has_value());
        EXPECT_NE(completions[0].errorMessage->find("schema mismatch"), std::string::npos)
            << *completions[0].errorMessage;
    }
}

// The reply of a fetch that already failed is read and dropped, and the connection stays aligned for the next fetch.
TEST(NeighborFetchClient, ALateReplyLeavesTheStreamAlignedForTheNextFetch) {
    struct Script {
        std::vector<uint8_t> heldReply; // the answer to the first request, kept until the second arrives
        int requestsSeen = 0;
    };
    // Every id gets one neighbor, id + 100, and edge id id + 200, so the right reply is told from any other.
    auto answerFor = [](const TestFrame& frame) {
        const std::vector<NeighborSubRequest> subRequests =
            toNeighborSubRequests(*frame.root().body_as_NeighborRequest());
        std::vector<TestNeighborSubResponse> subResponses;
        for (const NeighborSubRequest& subRequest : subRequests) {
            TestNeighborSubResponse response{subRequest.subRequestId, /*status=*/0, {}, {}, {}};
            for (const int64_t id : subRequest.ids) {
                response.counts.push_back(1);
                response.neighbors.push_back(id + 100);
                response.edgeIds.push_back(id + 200);
            }
            subResponses.push_back(std::move(response));
        }
        return toBytes(encodeTestNeighborResponse(frame.requestId(), /*withEdgeIds=*/true, subResponses));
    };
    auto script = std::make_shared<Script>();
    TestFrameServer server([script, answerFor](const std::shared_ptr<TestConnection>& connection,
                                               const TestFrame& frame) {
        if (frame.type() == wire::Body::Hello) {
            connection->send(encodeHelloAck(frame.requestId(),
                                            HelloAckMessage{/*serverPartitionIndex=*/2, /*maxFrameBytes=*/1ULL << 20}));
            return true;
        }
        if (frame.type() != wire::Body::NeighborRequest) {
            return false; // the client's GOODBYE at shutdown
        }
        if (script->requestsSeen++ == 0) {
            script->heldReply = answerFor(frame);
            return true;
        }
        connection->send(script->heldReply); // the late reply first, then the answer to this request
        connection->send(answerFor(frame));
        return true;
    });
    NeighborFetchClientConfig config = makeClientConfig(
        {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(server.port(), /*partitionIndex=*/2)});
    config.requestTimeoutSeconds = 0.2;
    NeighborFetchClient client(std::move(config));
    client.submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> first = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(first.size(), 1U);
    ASSERT_TRUE(first[0].errorMessage.has_value());

    client.submit(/*token=*/2, idsForEdgeTypeA({5, 8}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> second = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(second.size(), 1U);
    ASSERT_FALSE(second[0].errorMessage.has_value()) << *second[0].errorMessage;
    ASSERT_EQ(second[0].rowsByEdgeTypeIndex.size(), 1U);
    EXPECT_TRUE(torch::equal(second[0].rowsByEdgeTypeIndex[0].second.neighbors, idTensor({105, 108})));
    EXPECT_TRUE(client.takeCompletions().empty());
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
    EXPECT_NE(completions[0].errorMessage->find("serves partition 1, not partition 2"), std::string::npos)
        << *completions[0].errorMessage;
}

TEST(NeighborFetchClient, ResponseLargerThanTheFrameLimitFailsThePeer) {
    Cluster cluster;
    NeighborFetchClientConfig config = makeClientConfig(cluster.peers());
    // Room for the HELLO_ACK and a one-id reply, too small for a four-id reply.
    const std::vector<TestNeighborSubResponse> oneIdReply{{/*subRequestId=*/1, /*status=*/0, {2}, {0, 0}, {0, 0}}};
    config.maxFrameBytes = encodeTestNeighborResponse(/*requestId=*/1, /*withEdgeIds=*/true, oneIdReply).size() + 8;
    NeighborFetchClient client(std::move(config));
    client.submit(/*token=*/1, idsForEdgeTypeA({1, 4, 7, 10}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> oversize =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(oversize.size(), 1U);
    ASSERT_TRUE(oversize[0].errorMessage.has_value());
    // The message tells the operator which setting to raise.
    EXPECT_NE(oversize[0].errorMessage->find("GIGL_NATIVE_FETCH_MAX_FRAME_BYTES"), std::string::npos)
        << *oversize[0].errorMessage;

    // The peer failed: a later fetch of its ids fails too.
    client.submit(/*token=*/2, idsForEdgeTypeA({1}), kRequestedNeighborsPerId);
    const std::vector<FetchCompletion> later = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(later.size(), 1U);
    EXPECT_TRUE(later[0].errorMessage.has_value());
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
                                               const TestFrame& frame) {
        if (frame.type() == wire::Body::Hello) {
            connection->send(encodeHelloAck(frame.requestId(),
                                            HelloAckMessage{/*serverPartitionIndex=*/2, /*maxFrameBytes=*/1ULL << 20}));
            return true;
        }
        if (frame.type() != wire::Body::NeighborRequest) {
            return false; // the client's GOODBYE at shutdown
        }
        if (requestsSeen->fetch_add(1) == 0) {
            connection->send(encodeError(ErrorMessage{
                frame.requestId(), static_cast<uint32_t>(ErrorCode::LookupFailed), "test lookup failure"}));
            return true;
        }
        const auto& request = *frame.root().body_as_NeighborRequest();
        const std::vector<NeighborSubRequest> subRequests = toNeighborSubRequests(request);
        std::vector<TestNeighborSubResponse> subResponses;
        for (const NeighborSubRequest& subRequest : subRequests) {
            subResponses.push_back(TestNeighborSubResponse{subRequest.subRequestId,
                                                           /*status=*/0,
                                                           std::vector<int64_t>(subRequest.ids.size(), 0),
                                                           /*neighbors=*/{},
                                                           /*edgeIds=*/{}});
        }
        connection->send(encodeTestNeighborResponse(frame.requestId(), request.with_edge_ids(), subResponses));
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
    // An upper bound of one request frame with a single four-id sub-request; two sub-requests do not fit in it.
    const uint64_t oneSubRequestFrameBytes = frameBytesBound(/*entryCount=*/1, /*arrayBytes=*/4 * sizeof(int64_t));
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
        manyIds.push_back(id % gigl::networking::test::kTestNodeCount);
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
    // The timeout becomes a nanosecond duration at submit: 1e10 s and more overflows it, so it must be clamped. An
    // overflowed deadline lies in the past and fails the fetch at the next deadline check, so the reply is delayed
    // past several checks (10 ms apart).
    for (const double timeoutSeconds : {1e10, 1e300, std::numeric_limits<double>::infinity()}) {
        SCOPED_TRACE(timeoutSeconds);
        DelayedTestServer delayedServer(/*partitionIndex=*/2, kPartitionCount, std::chrono::milliseconds(100));
        NeighborFetchClientConfig config = makeClientConfig(
            {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(delayedServer.port(), /*partitionIndex=*/2)});
        config.requestTimeoutSeconds = timeoutSeconds;
        NeighborFetchClient client(std::move(config));
        const IdsByEdgeType ids = idsForEdgeTypeA({2, 5});
        client.submit(/*token=*/1, ids, kRequestedNeighborsPerId);
        const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
        ASSERT_EQ(completions.size(), 1U);
        expectCompletionMatchesReference(completions[0], ids);
    }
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
    std::set<uint64_t> tokens;
    for (const FetchCompletion& completion : completions) {
        ASSERT_TRUE(completion.errorMessage.has_value());
        EXPECT_EQ(*completion.errorMessage, "neighbor fetch client shut down");
        tokens.insert(completion.token);
    }
    EXPECT_EQ(tokens.size(), 5U); // each token once
    EXPECT_THROW(client.submit(/*token=*/99, idsForEdgeTypeA({2}), kRequestedNeighborsPerId), std::runtime_error);
    client.shutdown();
    EXPECT_TRUE(client.takeCompletions().empty());
    EXPECT_EQ(client.numPendingFetches(), 0);
}

TEST(NeighborFetchClient, DestroyingTheClientWithFetchesInFlightDoesNotCrash) {
    for (int32_t iteration = 0; iteration < 20; ++iteration) {
        DelayedTestServer delayedServer(/*partitionIndex=*/2, kPartitionCount, std::chrono::milliseconds(50));
        auto client = std::make_unique<NeighborFetchClient>(makeClientConfig(
            {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(delayedServer.port(), /*partitionIndex=*/2)}));
        client->submit(/*token=*/1, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
        client.reset();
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
    // A rejected submit leaves no fetch behind and reserves no token: token 8 is free for a good submit.
    EXPECT_EQ(client.numPendingFetches(), 1);
    client.submit(/*token=*/8, idsForEdgeTypeA({2}), kRequestedNeighborsPerId);
    EXPECT_EQ(client.numPendingFetches(), 2);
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

    for (const int32_t partitionIndex : {-1, kPartitionCount}) {
        NeighborFetchClientConfig badPartition = makeClientConfig(goodPeers);
        badPartition.partitionIndex = partitionIndex;
        EXPECT_THROW(NeighborFetchClient{std::move(badPartition)}, std::invalid_argument);
    }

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
                                              const TestFrame& frame) {
                 if (frame.type() == wire::Body::Hello) {
                     connection->send(encodeHelloAck(
                         frame.requestId(), HelloAckMessage{/*serverPartitionIndex=*/2, /*maxFrameBytes=*/1ULL << 20}));
                     return true;
                 }
                 if (frame.type() != wire::Body::NeighborRequest) {
                     return false; // the client's GOODBYE at shutdown
                 }
                 connection->send(encodeError(ErrorMessage{
                     frame.requestId(), static_cast<uint32_t>(ErrorCode::LookupFailed), "test lookup failure"}));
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

namespace {

// A loopback listener that accepts connections and never answers them, so the test sees what the client does to them.
class SilentListener {
public:
    SilentListener() {
        _listenDescriptor = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, /*protocol=*/0);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = 0;
        socklen_t length = sizeof(address);
        if (_listenDescriptor < 0 || ::bind(_listenDescriptor, reinterpret_cast<sockaddr*>(&address), length) != 0 ||
            ::listen(_listenDescriptor, /*backlog=*/4) != 0 ||
            ::getsockname(_listenDescriptor, reinterpret_cast<sockaddr*>(&address), &length) != 0) {
            throw std::runtime_error("SilentListener: cannot listen");
        }
        _port = ntohs(address.sin_port);
    }

    ~SilentListener() {
        ::close(_listenDescriptor);
        if (_acceptedDescriptor >= 0) {
            ::close(_acceptedDescriptor);
        }
    }

    SilentListener(const SilentListener&) = delete;
    SilentListener& operator=(const SilentListener&) = delete;

    uint16_t port() const {
        return _port;
    }

    bool acceptOne(std::chrono::milliseconds timeout) {
        pollfd pollDescriptor{/*fd=*/_listenDescriptor, /*events=*/POLLIN, /*revents=*/0};
        if (::poll(&pollDescriptor, /*nfds=*/1, static_cast<int>(timeout.count())) != 1) {
            return false;
        }
        _acceptedDescriptor = ::accept4(_listenDescriptor, nullptr, nullptr, SOCK_CLOEXEC);
        return _acceptedDescriptor >= 0;
    }

    // True when the accepted connection reaches EOF (or is reset) within the timeout; bytes that arrive first are read.
    bool acceptedConnectionEnds(std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        std::vector<uint8_t> discard(4096);
        while (std::chrono::steady_clock::now() < deadline) {
            pollfd pollDescriptor{/*fd=*/_acceptedDescriptor, /*events=*/POLLIN, /*revents=*/0};
            if (::poll(&pollDescriptor, /*nfds=*/1, /*timeout=*/50) != 1) {
                continue;
            }
            const ssize_t received = ::recv(_acceptedDescriptor, discard.data(), discard.size(), /*flags=*/0);
            if (received <= 0) {
                return true;
            }
        }
        return false;
    }

private:
    int _listenDescriptor = -1;
    int _acceptedDescriptor = -1;
    uint16_t _port = 0;
};

// Threads of this process, from /proc.
size_t currentThreadCount() {
    return static_cast<size_t>(
        std::distance(std::filesystem::directory_iterator("/proc/self/task"), std::filesystem::directory_iterator{}));
}

} // namespace

// shutdown() must reach a peer that has not finished its handshake, even when a forked child holds a copy of the
// descriptor: close() alone would not send the FIN then.
TEST(NeighborFetchClient, ShutdownEndsConnectionsWhileAForkedChildHoldsTheDescriptors) {
    SilentListener listener;
    NeighborFetchClient client(makeClientConfig(
        {peerAt(listener.port(), /*partitionIndex=*/1), peerAt(closedLocalPort(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, idsForEdgeTypeA({1}), kRequestedNeighborsPerId);
    ASSERT_TRUE(listener.acceptOne(kCompletionTimeout));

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

    client.shutdown();
    const bool ended = listener.acceptedConnectionEnds(kCompletionTimeout);

    ::close(releasePipe[1]); // the child's read returns EOF and it exits
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, /*options=*/0), child);
    EXPECT_TRUE(WIFEXITED(status));
    EXPECT_TRUE(ended) << "the peer never saw the connection end while the child held the descriptor";
}

TEST(NeighborFetchClient, ShutdownEndsTheIoThread) {
    constexpr size_t kClientCount = 10;
    const size_t threadsBefore = currentThreadCount();
    std::vector<std::unique_ptr<NeighborFetchClient>> clients;
    for (size_t i = 0; i < kClientCount; ++i) {
        clients.push_back(std::make_unique<NeighborFetchClient>(makeClientConfig(
            {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(closedLocalPort(), /*partitionIndex=*/2)})));
    }
    ASSERT_EQ(currentThreadCount(), threadsBefore + kClientCount);
    // Each client has one IO thread, and shutdown() ends it. /proc can still list a thread for a moment after
    // pthread_join returns, so the count is polled rather than read once.
    for (size_t i = 0; i < kClientCount; ++i) {
        clients[i]->shutdown();
        const size_t expected = threadsBefore + kClientCount - (i + 1);
        EXPECT_TRUE(waitUntil([expected] { return currentThreadCount() == expected; }, kCompletionTimeout))
            << "client " << i << ": " << currentThreadCount() << " threads, expected " << expected;
    }
}

// ---- Framing: the client reads replies through a per-connection buffer. A relay in front of a real server shapes how
// the reply bytes arrive.
// ----------------------------------------------------------------------------------------------

namespace {

using gigl::networking::test::ReplyShapingProxy;

// The first bytes of every reply stream.
size_t helloAckFrameBytes() {
    return encodeHelloAck(/*requestId=*/0, HelloAckMessage{/*serverPartitionIndex=*/1, /*maxFrameBytes=*/1ULL << 20})
        .size();
}
const size_t kHelloAckFrameBytes = helloAckFrameBytes();
constexpr size_t kClientInputBufferBytes = 64 * 1024; // kInputBufferBytes in fetch_client_base.h

// `count` ids owned by partition 1 (all of them node 1).
IdsByEdgeType repeatedNodeOne(size_t count) {
    return idsForEdgeTypeA(std::vector<int64_t>(count, 1));
}

// A client config whose peer 1 is reached through `proxy` and peer 2 directly; no edge ids.
NeighborFetchClientConfig proxiedConfig(const ReplyShapingProxy& proxy, const Cluster& cluster) {
    NeighborFetchClientConfig config = makeClientConfig(
        {peerAt(proxy.port(), /*partitionIndex=*/1), peerAt(cluster.server2->port(), /*partitionIndex=*/2)});
    config.withEdge = false;
    return config;
}

void expectNeighborsMatchReference(const FetchCompletion& completion, const IdsByEdgeType& ids) {
    ASSERT_FALSE(completion.errorMessage.has_value()) << *completion.errorMessage;
    ASSERT_EQ(completion.rowsByEdgeTypeIndex.size(), 1U);
    const auto [neighbors, counts, edgeIds] =
        gigl::lookupNeighbors(referenceCsrs()[ids[0].first], ids[0].second, kRequestedNeighborsPerId);
    EXPECT_TRUE(torch::equal(completion.rowsByEdgeTypeIndex[0].second.neighbors, neighbors));
    EXPECT_TRUE(torch::equal(completion.rowsByEdgeTypeIndex[0].second.counts, counts));
    EXPECT_FALSE(completion.rowsByEdgeTypeIndex[0].second.edgeIds.has_value());
}

} // namespace

TEST(NeighborFetchClientFraming, ReplySplitAtEveryByteOffsetCompletesTheFetch) {
    Cluster cluster;
    constexpr size_t kIdCount = 4;
    // Covers the HELLO_ACK and the whole reply (about 200 bytes); splits past the end of the stream do nothing.
    for (size_t splitAt = 1; splitAt < kHelloAckFrameBytes + 256; ++splitAt) {
        SCOPED_TRACE(splitAt);
        ReplyShapingProxy proxy(cluster.server1->port(), ReplyShapingProxy::Shape{/*splitAtByte=*/splitAt});
        NeighborFetchClient client(proxiedConfig(proxy, cluster));
        client.submit(/*token=*/1, repeatedNodeOne(kIdCount), kRequestedNeighborsPerId);
        const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
        ASSERT_EQ(completions.size(), 1U);
        expectNeighborsMatchReference(completions[0], repeatedNodeOne(kIdCount));
    }
}

TEST(NeighborFetchClientFraming, LargeRepliesCompleteWhereverTheyAreSplit) {
    Cluster cluster;
    // Replies of 5000 and 20000 ids are far over the client's 64 KiB read buffer; a frame is read whole.
    for (const size_t idCount : {size_t{1}, size_t{5000}, size_t{20000}}) {
        SCOPED_TRACE(idCount);
        for (const size_t relativeSplit :
             {size_t{1}, size_t{4}, size_t{5}, size_t{100}, kClientInputBufferBytes - 1, kClientInputBufferBytes + 1}) {
            SCOPED_TRACE(relativeSplit);
            ReplyShapingProxy proxy(cluster.server1->port(),
                                    ReplyShapingProxy::Shape{/*splitAtByte=*/kHelloAckFrameBytes + relativeSplit});
            NeighborFetchClient client(proxiedConfig(proxy, cluster));
            // Two fetches back to back, so the second reply's bytes can follow the first's in the same read.
            client.submit(/*token=*/1, repeatedNodeOne(idCount), kRequestedNeighborsPerId);
            client.submit(/*token=*/2, repeatedNodeOne(3), kRequestedNeighborsPerId);
            const std::vector<FetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/2);
            ASSERT_EQ(completions.size(), 2U);
            for (const FetchCompletion& completion : completions) {
                expectNeighborsMatchReference(completion, repeatedNodeOne(completion.token == 1 ? idCount : size_t{3}));
            }
        }
    }
}

TEST(NeighborFetchClientFraming, ManyRepliesInOneReadAllComplete) {
    Cluster cluster;
    // The relay holds the server's bytes for 30 ms and writes them together, so the client reads many replies at once.
    ReplyShapingProxy proxy(cluster.server1->port(),
                            ReplyShapingProxy::Shape{/*splitAtByte=*/0, /*coalesceFor=*/std::chrono::milliseconds(30)});
    NeighborFetchClientConfig config = proxiedConfig(proxy, cluster);
    config.mergeWindowMicroseconds = 0; // one request frame per fetch
    NeighborFetchClient client(std::move(config));
    constexpr uint64_t kFetchCount = 400; // more replies than the client nests continuations
    for (uint64_t token = 0; token < kFetchCount; ++token) {
        client.submit(token, repeatedNodeOne(3), kRequestedNeighborsPerId);
    }
    const std::vector<FetchCompletion> completions = waitForCompletions(client, kFetchCount);
    ASSERT_EQ(completions.size(), kFetchCount);
    std::set<uint64_t> tokens;
    for (const FetchCompletion& completion : completions) {
        tokens.insert(completion.token);
        expectNeighborsMatchReference(completion, repeatedNodeOne(3));
    }
    EXPECT_EQ(tokens.size(), kFetchCount);
}

TEST(NeighborFetchClientFraming, ShutdownWithBytesBufferedCompletesEveryFetchExactlyOnce) {
    Cluster cluster;
    // The relay stops after the HELLO_ACK and a part of the replies: some bytes are in the client's buffer and the
    // fetches are not complete.
    ReplyShapingProxy proxy(cluster.server1->port(),
                            ReplyShapingProxy::Shape{/*splitAtByte=*/0,
                                                     /*coalesceFor=*/std::chrono::milliseconds(0),
                                                     /*stallAtByte=*/kHelloAckFrameBytes + 100});
    NeighborFetchClientConfig config = proxiedConfig(proxy, cluster);
    config.mergeWindowMicroseconds = 0;
    NeighborFetchClient client(std::move(config));
    constexpr uint64_t kFetchCount = 6;
    for (uint64_t token = 0; token < kFetchCount; ++token) {
        client.submit(token, repeatedNodeOne(3), kRequestedNeighborsPerId);
    }
    // Reads have started once the client has taken bytes of the stalled stream.
    int64_t received = 0;
    ASSERT_TRUE(waitUntil(
        [&] {
            for (const auto& [name, delta] : client.takeCounters()) {
                if (name == "tcp_bytes_received") {
                    received += delta;
                }
            }
            return received >= static_cast<int64_t>(kHelloAckFrameBytes);
        },
        kCompletionTimeout));
    std::this_thread::sleep_for(std::chrono::milliseconds(100)); // the stalled bytes have reached the client
    client.shutdown();
    proxy.release();
    std::map<uint64_t, int> completionsByToken;
    for (const FetchCompletion& completion : client.takeCompletions()) {
        ++completionsByToken[completion.token];
        if (completion.errorMessage.has_value()) {
            EXPECT_EQ(*completion.errorMessage, "neighbor fetch client shut down");
        }
    }
    EXPECT_EQ(completionsByToken.size(), kFetchCount);
    for (const auto& [token, count] : completionsByToken) {
        EXPECT_EQ(count, 1) << token;
    }
    EXPECT_EQ(client.numPendingFetches(), 0);
    EXPECT_TRUE(client.takeCompletions().empty());
}

// ---- Gathered writes: request frames queued behind a write go out together. ----------------------------------------

TEST(NeighborFetchClientGatheredWrites, ManySmallRequestsQueuedBehindWritesAreAllDeliveredIntact) {
    Cluster cluster;
    NeighborFetchClientConfig config = makeClientConfig(cluster.peers());
    config.mergeWindowMicroseconds = 0; // one frame per fetch and peer, sent at once, so they queue behind a write
    NeighborFetchClient client(std::move(config));
    constexpr uint64_t kFetchCount = 3000;
    std::map<uint64_t, IdsByEdgeType> idsByToken;
    for (uint64_t token = 0; token < kFetchCount; ++token) {
        // Ids of both remote partitions, different per fetch, so a frame that is lost or reordered shows.
        const int64_t first = static_cast<int64_t>(token % 12);
        idsByToken[token] = idsForEdgeTypeA({first, (first + 1) % 12, (first + 5) % 12, (first + 7) % 12});
        client.submit(token, idsByToken[token], kRequestedNeighborsPerId);
    }
    const std::vector<FetchCompletion> completions = waitForCompletions(client, kFetchCount, std::chrono::seconds(30));
    ASSERT_EQ(completions.size(), kFetchCount);
    for (const FetchCompletion& completion : completions) {
        expectCompletionMatchesReference(completion, idsByToken.at(completion.token));
    }
    // The bytes the client wrote are the bytes the servers read: every request frame, once, and the two HELLOs.
    CounterTotals counters(client);
    int64_t bytesReceivedByServers = 0;
    for (NeighborFetchServer* server : {cluster.server1.get(), cluster.server2.get()}) {
        bytesReceivedByServers += server->takeCounters().at("bytes_received");
    }
    EXPECT_EQ(counters.get("tcp_bytes_sent"), bytesReceivedByServers);
    EXPECT_GE(counters.get("tcp_frames_sent"), static_cast<int64_t>(kFetchCount));
}
