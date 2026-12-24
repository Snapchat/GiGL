#include <gtest/gtest.h>

#include "distributed/neighbor_fetch_client.h"

#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

#include <asio.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "distributed/fetch_server.h"
#include "distributed/message_types.h"
#include "distributed/neighbor_messages.h"
#include "sampling/neighbor_lookup.h"
#include "transport_test_util.h"

namespace gigl::distributed {
namespace {

using networking::PeerAddress;
using IdsByEdgeType = std::vector<std::pair<int32_t, torch::Tensor>>;

constexpr int64_t kNodeCount = 12;
constexpr int64_t kRequestedNeighbors = 5;
constexpr int32_t kNoTimer = 2'000'000'000; // a window that no test waits for
const std::vector<std::string> kKeys{"a", "b"};

// The book of edge type "a" splits the nodes evenly, the one of "b" unevenly, so each edge type routes by its own.
std::vector<int64_t> upperBounds(int32_t edgeType, int32_t numPartitions) {
    if (edgeType == 1 && numPartitions > 1) {
        return numPartitions == 2 ? std::vector<int64_t>{3, 12} : std::vector<int64_t>{2, 5, 12};
    }
    std::vector<int64_t> bounds;
    for (int32_t partition = 0; partition < numPartitions; ++partition) {
        bounds.push_back(test::testIdRange(kNodeCount, partition, numPartitions).end);
    }
    return bounds;
}

// Partition `partition` of a graph of 12 nodes. Node i has i % 3 neighbors along "a" (none for 0, 3, 6, 9) and one
// along "b" if i is even.
std::vector<ServedEdgeType> makeGraph(int32_t partition, int32_t numPartitions) {
    std::vector<ServedEdgeType> edgeTypes;
    for (int32_t edgeType = 0; edgeType < 2; ++edgeType) {
        const std::vector<int64_t> bounds = upperBounds(edgeType, numPartitions);
        const int64_t begin = partition == 0 ? 0 : bounds[partition - 1];
        std::vector<int64_t> indptr{0};
        std::vector<int64_t> indices;
        std::vector<int64_t> edgeIds;
        for (int64_t node = 0; node < kNodeCount; ++node) {
            const int64_t degree = edgeType == 0 ? node % 3 : (node % 2 == 0 ? 1 : 0);
            for (int64_t i = 0; node >= begin && node < bounds[partition] && i < degree; ++i) {
                indices.push_back((node + 3 * i + 1) % kNodeCount);
                edgeIds.push_back(100 * edgeType + 10 * node + i);
            }
            indptr.push_back(static_cast<int64_t>(indices.size()));
        }
        edgeTypes.push_back(ServedEdgeType{kKeys[edgeType],
                                           torch::tensor(indptr, torch::kLong),
                                           torch::tensor(indices, torch::kLong),
                                           torch::tensor(edgeIds, torch::kLong),
                                           /*compressedIdOffset=*/0});
    }
    return edgeTypes;
}

std::unique_ptr<FetchServer> startServer(int32_t partition, int32_t numPartitions) {
    FetchServerConfig config = test::makeTestServerConfig(partition, numPartitions);
    config.edgeTypes = makeGraph(partition, numPartitions);
    config.featureTypes.clear();
    return std::make_unique<FetchServer>(std::move(config));
}

// The client of partition 0, with the servers of the other partitions.
NeighborFetchClientConfig makeConfig(const std::vector<PeerAddress>& peers, bool withEdge = true) {
    const auto numPartitions = static_cast<int32_t>(peers.size()) + 1;
    NeighborFetchClientConfig config;
    config.partitionIndex = 0;
    config.numPartitions = numPartitions;
    config.edgeDirection = "out";
    for (const ServedEdgeType& served : makeGraph(/*partition=*/0, numPartitions)) {
        const auto index = static_cast<int32_t>(config.edgeTypes.size());
        config.edgeTypes.push_back(
            LocalEdgeType{served.key, served.indptr, served.indices, served.edgeIds, /*compressedIdOffset=*/0, index});
        config.partitionBookByNodeTypeIndex.emplace_back(
            torch::tensor(upperBounds(index, numPartitions), torch::kLong));
    }
    config.peers = peers;
    config.withEdge = withEdge;
    config.requestTimeoutSeconds = 30;
    return config;
}

struct Cluster {
    explicit Cluster(int32_t numPartitions) {
        for (int32_t partition = 1; partition < numPartitions; ++partition) {
            servers.push_back(startServer(partition, numPartitions));
            peers.push_back({"127.0.0.1", servers.back()->port(), partition});
        }
    }
    std::vector<std::unique_ptr<FetchServer>> servers;
    std::vector<PeerAddress> peers;
};

// A peer that completes the handshake, reads requests and never answers them, until it is destroyed.
class SilentPeer {
public:
    explicit SilentPeer(int32_t partition)
        : _partition(partition), _acceptor(_context, {asio::ip::make_address(/*str=*/"127.0.0.1"), 0}) {
        accept();
        _thread = std::thread([this] { _context.run(); });
    }
    ~SilentPeer() {
        _context.stop();
        _thread.join();
    } // the sockets close with the members

    uint16_t port() const {
        return _acceptor.local_endpoint().port();
    }
    int64_t bytesRead() const {
        return _bytesRead;
    }

private:
    void accept() {
        _acceptor.async_accept([this](const asio::error_code& error, asio::ip::tcp::socket socket) {
            if (!error) {
                _socket.emplace(std::move(socket));
                const std::vector<uint8_t> ack =
                    networking::HandshakeAck{static_cast<uint32_t>(_partition), networking::kDefaultMaxFrameBytes}
                        .encode(/*requestId=*/0);
                asio::write(*_socket, asio::buffer(ack));
                read();
            }
        });
    }
    void read() {
        _socket->async_read_some(asio::buffer(_buffer), [this](const asio::error_code& error, size_t byteCount) {
            _bytesRead += static_cast<int64_t>(byteCount);
            if (!error) {
                read();
            }
        });
    }

    int32_t _partition;
    asio::io_context _context;
    asio::ip::tcp::acceptor _acceptor;
    std::optional<asio::ip::tcp::socket> _socket;
    std::array<uint8_t, 4096> _buffer{};
    std::atomic<int64_t> _bytesRead{0};
    std::thread _thread;
};

torch::Tensor idTensor(const std::vector<int64_t>& ids) {
    return torch::tensor(ids, torch::kLong);
}

bool readable(const NeighborFetchClient& client, int timeoutMilliseconds) {
    pollfd descriptor{client.completionFileDescriptor(), POLLIN, /*revents=*/0};
    return ::poll(&descriptor, /*nfds=*/1, timeoutMilliseconds) == 1;
}

// Waits on the eventfd until `count` completions have been taken, by token. Fails the test on a second completion of
// a token.
std::map<uint64_t, FetchCompletion> waitFor(NeighborFetchClient& client, size_t count) {
    std::map<uint64_t, FetchCompletion> completions;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (completions.size() < count && std::chrono::steady_clock::now() < deadline) {
        readable(client, /*timeoutMilliseconds=*/100);
        for (FetchCompletion& completion : client.takeCompletions()) {
            const uint64_t token = completion.token;
            EXPECT_TRUE(completions.emplace(token, std::move(completion)).second) << "token " << token << " twice";
        }
    }
    EXPECT_EQ(completions.size(), count);
    return completions;
}

// Every edge type's rows are those of lookupNeighbors over the unpartitioned graph.
void expectRows(const FetchCompletion& completion, const IdsByEdgeType& ids, bool withEdge = true) {
    ASSERT_FALSE(completion.errorMessage.has_value()) << *completion.errorMessage;
    ASSERT_EQ(completion.rowsByEdgeTypeIndex.size(), ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto& [edgeType, edgeTypeIds] = ids[i];
        const ServedEdgeType whole = makeGraph(/*partition=*/0, /*numPartitions=*/1)[edgeType];
        const auto csr = gigl::makeRegisteredCsr(whole.indptr,
                                                 whole.indices,
                                                 whole.edgeIds,
                                                 /*edgeWeights=*/std::nullopt,
                                                 /*compressedIdOffset=*/0,
                                                 /*withEdge=*/true);
        const auto [neighbors, counts, edgeIds] =
            gigl::lookupNeighbors(csr, edgeTypeIds.contiguous(), kRequestedNeighbors);
        EXPECT_EQ(completion.rowsByEdgeTypeIndex[i].first, edgeType);
        const FetchRows& rows = completion.rowsByEdgeTypeIndex[i].second;
        EXPECT_TRUE(torch::equal(rows.neighbors, neighbors)) << rows.neighbors;
        EXPECT_TRUE(torch::equal(rows.counts, counts)) << rows.counts;
        ASSERT_EQ(rows.edgeIds.has_value(), withEdge);
        if (withEdge) {
            EXPECT_TRUE(torch::equal(*rows.edgeIds, *edgeIds)) << *rows.edgeIds;
        }
    }
}

std::string errorOf(const FetchCompletion& completion) {
    EXPECT_TRUE(completion.errorMessage.has_value());
    EXPECT_TRUE(completion.rowsByEdgeTypeIndex.empty());
    return completion.errorMessage.value_or("");
}

bool contains(const std::string& text, const std::string& fragment) {
    return text.find(fragment) != std::string::npos;
}

TEST(NeighborFetchClient, RowsEqualASinglePartitionLookup) {
    for (const int32_t numPartitions : {2, 3}) {
        for (const bool withEdge : {true, false}) {
            SCOPED_TRACE(std::to_string(numPartitions) + (withEdge ? " with edge ids" : " without edge ids"));
            Cluster cluster(numPartitions);
            NeighborFetchClient client(makeConfig(cluster.peers, withEdge));
            const std::vector<IdsByEdgeType> fetches{
                // Unordered, repeated, and ids without neighbors, along two edge types in either order.
                {{0, idTensor({11, 2, 0, 7, 7, 5, 3, 11})}, {1, idTensor({8, 1, 4, 4, 10})}},
                {{1, idTensor({5, 3})}, {0, idTensor({9, 6})}},
                {{0, idTensor({})}, {1, idTensor({11})}},
                {{0, idTensor({1, 2, 3}).index({torch::indexing::Slice(0, 3, 2)})}}, // not contiguous
                {{0, idTensor({})}},
                {},
            };
            for (size_t token = 0; token < fetches.size(); ++token) {
                client.submit(token, fetches[token], kRequestedNeighbors);
            }
            const auto completions = waitFor(client, fetches.size());
            for (const auto& [token, completion] : completions) {
                SCOPED_TRACE(token);
                expectRows(completion, fetches[token], withEdge);
            }
            EXPECT_EQ(completions.at(0).stats.at("nbr_rounds"), 1.0);
            EXPECT_EQ(completions.at(0).stats.at("nbr_rpc_count"), numPartitions - 1);
            EXPECT_GT(completions.at(0).stats.at("nbr_reply_mb"), 0.0);
            EXPECT_EQ(client.numPendingFetches(), 0);
        }
    }
}

// Partition `partition` of a graph of 2 nodes and one edge type: node 0 has one neighbor, node 1, which partition 1
// owns, has none. So partition 1 has no edge of this type at all.
ServedEdgeType twoNodeEdgeType(int32_t partition, bool withEdgeIds) {
    const bool hasEdge = partition == 0;
    std::optional<torch::Tensor> edgeIds;
    if (withEdgeIds) {
        edgeIds = hasEdge ? idTensor({7}) : idTensor({});
    }
    return ServedEdgeType{"a",
                          hasEdge ? idTensor({0, 1, 1}) : idTensor({0, 0, 0}),
                          hasEdge ? idTensor({1}) : idTensor({}),
                          edgeIds,
                          /*compressedIdOffset=*/0};
}

// The answer to a fetch of `id` with edge ids, by the client of `ownPartition` whose peer is `server`.
FetchCompletion fetchFromTwoNodeGraph(int32_t ownPartition, const FetchServer& server, int64_t id, bool withEdgeIds) {
    const ServedEdgeType own = twoNodeEdgeType(ownPartition, withEdgeIds);
    NeighborFetchClientConfig config = makeConfig({{"127.0.0.1", server.port(), 1 - ownPartition}}, /*withEdge=*/true);
    config.partitionIndex = ownPartition;
    config.edgeTypes = {LocalEdgeType{
        own.key, own.indptr, own.indices, own.edgeIds, /*compressedIdOffset=*/0, /*sourceNodeTypeIndex=*/0}};
    config.partitionBookByNodeTypeIndex = {PartitionBookView(idTensor({1, 2}))};
    NeighborFetchClient client(std::move(config));
    client.submit(/*token=*/1, {{0, idTensor({id})}}, kRequestedNeighbors);
    return std::move(waitFor(client, /*count=*/1).at(1));
}

std::unique_ptr<FetchServer> startTwoNodeServer(int32_t partition, bool withEdgeIds) {
    FetchServerConfig config = test::makeTestServerConfig(partition, /*numPartitions=*/2);
    config.edgeTypes = {twoNodeEdgeType(partition, withEdgeIds)};
    config.featureTypes.clear();
    return std::make_unique<FetchServer>(std::move(config));
}

TEST(NeighborFetchClient, AnEdgeTypeWithoutEdgesOnAPartitionAnswersTheSameRemotelyAndLocally) {
    const auto server0 = startTwoNodeServer(/*partition=*/0, /*withEdgeIds=*/true);
    const auto server1 = startTwoNodeServer(/*partition=*/1, /*withEdgeIds=*/true);
    // Node 1 is remote for partition 0 and local for partition 1.
    for (const int32_t ownPartition : {0, 1}) {
        SCOPED_TRACE(ownPartition);
        const FetchServer& peer = ownPartition == 0 ? *server1 : *server0;
        const FetchCompletion completion = fetchFromTwoNodeGraph(ownPartition, peer, /*id=*/1, /*withEdgeIds=*/true);
        ASSERT_FALSE(completion.errorMessage.has_value()) << *completion.errorMessage;
        const FetchRows& rows = completion.rowsByEdgeTypeIndex.at(0).second;
        EXPECT_TRUE(torch::equal(rows.counts, idTensor({0}))) << rows.counts;
        EXPECT_EQ(rows.neighbors.numel(), 0);
        ASSERT_TRUE(rows.edgeIds.has_value());
        EXPECT_EQ(rows.edgeIds->numel(), 0);
    }
}

TEST(NeighborFetchClient, EdgeIdsOfEdgesThatHaveNoneFailTheLookup) {
    const auto server0 = startTwoNodeServer(/*partition=*/0, /*withEdgeIds=*/false);
    const std::string error =
        errorOf(fetchFromTwoNodeGraph(/*ownPartition=*/1, *server0, /*id=*/0, /*withEdgeIds=*/false));
    EXPECT_TRUE(contains(error, "partition 0 (")) << error;
    EXPECT_TRUE(contains(error, "lookup failed")) << error;
}

TEST(NeighborFetchClient, ConcurrentFetchesAreMergedAndEachGetsItsOwnRows) {
    Cluster cluster(3);
    NeighborFetchClient client(makeConfig(cluster.peers));
    constexpr uint64_t kThreads = 4;
    constexpr uint64_t kPerThread = 200;
    const auto idsOf = [](uint64_t token) {
        const auto seed = static_cast<int64_t>(token);
        return IdsByEdgeType{{0, idTensor({seed % 12, (seed * 5 + 1) % 12, (seed * 7 + 6) % 12})},
                             {1, idTensor({(seed * 3 + 2) % 12})}};
    };
    std::vector<std::thread> threads;
    for (uint64_t thread = 0; thread < kThreads; ++thread) {
        threads.emplace_back([&, thread] {
            for (uint64_t i = 0; i < kPerThread; ++i) {
                const uint64_t token = thread * kPerThread + i;
                client.submit(token, idsOf(token), kRequestedNeighbors);
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    const auto completions = waitFor(client, kThreads * kPerThread);
    for (const auto& [token, completion] : completions) {
        if (token % 7 == 0) { // the reference lookup is slow
            expectRows(completion, idsOf(token));
        } else {
            EXPECT_FALSE(completion.errorMessage.has_value());
        }
    }
    const std::map<std::string, int64_t> counters = client.takeCounters();
    EXPECT_LT(counters.at("tcp_frames_sent"), 2 * kThreads * kPerThread);
    EXPECT_GT(counters.at("tcp_sub_requests_sent"), counters.at("tcp_frames_sent"));
    EXPECT_GT(counters.at("tcp_bytes_sent"), 8 * counters.at("tcp_ids_sent"));
    EXPECT_GT(counters.at("tcp_bytes_received"), 0);
}

TEST(NeighborFetchClient, FlushNowSendsOneFrameForTheFetchesHeld) {
    Cluster cluster(3);
    NeighborFetchClientConfig config = makeConfig(cluster.peers);
    config.mergeWindowMicroseconds = kNoTimer;
    NeighborFetchClient client(std::move(config));
    const IdsByEdgeType ids{{0, idTensor({4, 8, 1})}};
    for (uint64_t token = 0; token < 10; ++token) {
        client.submit(token, ids, kRequestedNeighbors);
    }
    client.flushNow();
    for (const auto& [token, completion] : waitFor(client, /*count=*/10)) {
        expectRows(completion, ids);
    }
    const std::map<std::string, int64_t> counters = client.takeCounters();
    EXPECT_EQ(counters.at("tcp_frames_sent"), 2);
    EXPECT_EQ(counters.at("tcp_sub_requests_sent"), 20);
    EXPECT_EQ(counters.at("tcp_ids_sent"), 20);
}

TEST(NeighborFetchClient, ALocalFetchCompletesInSubmitAndAnIdOutsideTheBookFailsOnlyItsFetch) {
    NeighborFetchClient client(makeConfig({{"127.0.0.1", test::closedLocalPort(), 1}}));
    const IdsByEdgeType local{{0, idTensor({1, 2})}, {1, idTensor({0})}};
    client.submit(/*token=*/1, local, kRequestedNeighbors);
    ASSERT_TRUE(readable(client, /*timeoutMilliseconds=*/0));
    expectRows(waitFor(client, /*count=*/1).at(1), local);
    EXPECT_FALSE(readable(client, /*timeoutMilliseconds=*/0));

    client.submit(/*token=*/2, {{0, idTensor({1, 12})}}, kRequestedNeighbors);
    const std::string error = errorOf(waitFor(client, /*count=*/1).at(2));
    EXPECT_TRUE(contains(error, "neighbor fetch failed: edge type 'a'")) << error;
    EXPECT_EQ(client.takeCounters().at("tcp_frames_sent"), 0);
}

TEST(NeighborFetchClient, BadSubmitsThrowAndReserveNoToken) {
    SilentPeer silent(/*partition=*/1);
    NeighborFetchClient client(makeConfig({{"127.0.0.1", silent.port(), 1}}));
    client.submit(/*token=*/7, {{0, idTensor({8})}}, kRequestedNeighbors);
    EXPECT_THROW(client.submit(/*token=*/7, {{0, idTensor({8})}}, kRequestedNeighbors), std::runtime_error);
    const std::vector<IdsByEdgeType> bad{{{0, torch::zeros({2}, torch::kInt)}},
                                         {{0, torch::zeros({2, 2}, torch::kLong)}},
                                         {{2, idTensor({4})}},
                                         {{0, idTensor({4})}, {0, idTensor({5})}}};
    for (const IdsByEdgeType& ids : bad) {
        EXPECT_THROW(client.submit(/*token=*/8, ids, kRequestedNeighbors), std::invalid_argument);
    }
    EXPECT_EQ(client.numPendingFetches(), 1);
    client.submit(/*token=*/8, {{0, idTensor({1})}}, kRequestedNeighbors);
    waitFor(client, /*count=*/1);
}

TEST(NeighborFetchClient, ConstructorRejectsInvalidConfigs) {
    const std::vector<PeerAddress> peers{{"127.0.0.1", 1, 1}};
    const std::vector<std::function<void(NeighborFetchClientConfig&)>> breakages{
        [](auto& config) { std::swap(config.edgeTypes[0], config.edgeTypes[1]); },
        [](auto& config) { config.edgeTypes[0].sourceNodeTypeIndex = 5; },
        [](auto& config) { config.mergeWindowMicroseconds = -1; },
        [](auto& config) { config.requestTimeoutSeconds = 0; },
        [](auto& config) { config.partitionIndex = 2; },
        [](auto& config) { config.peers.clear(); },
        [](auto& config) { config.maxFrameBytes = 0; },
    };
    for (size_t index = 0; index < breakages.size(); ++index) {
        SCOPED_TRACE(index);
        NeighborFetchClientConfig config = makeConfig(peers);
        breakages[index](config);
        EXPECT_THROW(NeighborFetchClient{std::move(config)}, std::invalid_argument);
    }
}

TEST(NeighborFetchClient, APeerLostMidFetchFailsItsFetchesOnceAndTheOthersStillWork) {
    const auto server1 = startServer(/*partition=*/1, /*numPartitions=*/3);
    auto silent = std::make_unique<SilentPeer>(/*partition=*/2);
    const uint16_t silentPort = silent->port();
    NeighborFetchClientConfig config = makeConfig({{"127.0.0.1", server1->port(), 1}, {"127.0.0.1", silentPort, 2}});
    config.mergeWindowMicroseconds = 0;
    NeighborFetchClient client(std::move(config));
    // Partition 2 owns nodes 8..11 of "a" and 5..11 of "b"; every fetch also asks partition 1.
    for (uint64_t token = 0; token < 5; ++token) {
        client.submit(token, {{0, idTensor({4, 8})}, {1, idTensor({9})}}, kRequestedNeighbors);
    }
    // More than the handshake: the requests are with the peer.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (silent->bytesRead() < 300 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    ASSERT_GE(silent->bytesRead(), 300);
    silent.reset();
    const std::string expected =
        "neighbor fetch failed: edge types [a, b]: partition 2 (127.0.0.1:" + std::to_string(silentPort) + "): ";
    for (const auto& [token, completion] : waitFor(client, /*count=*/5)) {
        EXPECT_EQ(errorOf(completion).rfind(expected, 0), 0U) << errorOf(completion);
    }

    // The peer stays failed.
    client.submit(/*token=*/10, {{0, idTensor({9})}}, kRequestedNeighbors);
    const std::string again = errorOf(waitFor(client, /*count=*/1).at(10));
    EXPECT_TRUE(contains(again, "edge types [a]: partition 2 (")) << again;

    const IdsByEdgeType withoutPartitionTwo{{0, idTensor({1, 5, 7})}, {1, idTensor({3})}};
    client.submit(/*token=*/11, withoutPartitionTwo, kRequestedNeighbors);
    expectRows(waitFor(client, /*count=*/1).at(11), withoutPartitionTwo);
    EXPECT_TRUE(client.takeCompletions().empty());
    EXPECT_EQ(client.numPendingFetches(), 0);
}

TEST(NeighborFetchClient, ASilentPeerFailsTheFetchAtTheDeadline) {
    SilentPeer silent(/*partition=*/1);
    NeighborFetchClientConfig config = makeConfig({{"127.0.0.1", silent.port(), 1}});
    config.requestTimeoutSeconds = 0.2;
    NeighborFetchClient client(std::move(config));
    client.submit(/*token=*/1, {{0, idTensor({8})}}, kRequestedNeighbors);
    const std::string error = errorOf(waitFor(client, /*count=*/1).at(1));
    EXPECT_TRUE(contains(error, "partition 1 (")) << error;
    EXPECT_TRUE(contains(error, "no reply within the 0.2")) << error;
}

TEST(NeighborFetchClient, ShutdownCompletesEveryOpenFetchOnce) {
    constexpr uint64_t kBeforeShutdown = 8;
    SilentPeer silent(/*partition=*/2);
    const auto server1 = startServer(/*partition=*/1, /*numPartitions=*/3);
    for (int repetition = 0; repetition < 50; ++repetition) {
        SCOPED_TRACE(repetition);
        NeighborFetchClientConfig config =
            makeConfig({{"127.0.0.1", server1->port(), 1}, {"127.0.0.1", silent.port(), 2}});
        // Requests on the wire, held behind a window that never expires, and behind the adaptive one.
        if (repetition % 3 == 0) {
            config.mergeWindowMicroseconds = 0;
        } else if (repetition % 3 == 1) {
            config.mergeWindowMicroseconds = kNoTimer;
        }
        NeighborFetchClient client(std::move(config));
        const IdsByEdgeType ids{{0, idTensor({4, 8})}};
        for (uint64_t token = 0; token < kBeforeShutdown; ++token) {
            client.submit(token, ids, kRequestedNeighbors);
        }
        // Submits that race the shutdown: each throws, or ends in one completion.
        std::atomic<uint64_t> accepted{0};
        std::thread submitter([&] {
            try {
                for (uint64_t token = kBeforeShutdown; token < 1000; ++token) {
                    client.submit(token, ids, kRequestedNeighbors);
                    ++accepted;
                }
            } catch (const std::runtime_error&) {
            }
        });
        client.shutdown();
        submitter.join();
        const auto completions = waitFor(client, kBeforeShutdown + accepted);
        for (const auto& [token, completion] : completions) {
            const std::string error = errorOf(completion);
            EXPECT_TRUE(contains(error, "neighbor fetch client shut down")) << error;
        }
        EXPECT_EQ(client.numPendingFetches(), 0);
        EXPECT_THROW(client.submit(/*token=*/5000, ids, kRequestedNeighbors), std::runtime_error);
        EXPECT_THROW(client.submit(/*token=*/5001, {{0, idTensor({1})}}, kRequestedNeighbors), std::runtime_error);
        client.shutdown();
        client.flushNow();
        EXPECT_TRUE(client.takeCompletions().empty());
    }
}

TEST(NeighborFetchClient, DestroyingTheClientWithOpenFetchesReturns) {
    SilentPeer silent(/*partition=*/1);
    auto client = std::make_unique<NeighborFetchClient>(makeConfig({{"127.0.0.1", silent.port(), 1}}));
    client->submit(/*token=*/1, {{0, idTensor({8})}}, kRequestedNeighbors);
    client.reset();
}

TEST(NeighborFetchClient, TheTestGateHoldsSubmit) {
    NeighborFetchClientConfig config = makeConfig({{"127.0.0.1", test::closedLocalPort(), 1}});
    const auto gate = std::make_shared<SubmitGate>();
    config.testSubmitGate = gate;
    NeighborFetchClient client(std::move(config));
    std::thread submitter([&] { client.submit(/*token=*/1, {{0, idTensor({1})}}, kRequestedNeighbors); });
    while (!gate->isWaiting()) {
        std::this_thread::yield();
    }
    EXPECT_EQ(client.numPendingFetches(), 1);
    EXPECT_TRUE(client.takeCompletions().empty());
    gate->open();
    submitter.join();
    waitFor(client, /*count=*/1);
}

TEST(NeighborFetchClient, ASubmitThatThrowsLeavesNoFetchPending) {
    NeighborFetchClientConfig config = makeConfig({{"127.0.0.1", test::closedLocalPort(), 1}});
    const auto gate = std::make_shared<SubmitGate>();
    config.testSubmitGate = gate;
    NeighborFetchClient client(std::move(config));
    // Held between taking the token and handing the fetch to the IO thread, which is gone when it gets there.
    std::thread submitter([&] {
        EXPECT_THROW(client.submit(/*token=*/1, {{0, idTensor({8})}}, kRequestedNeighbors), std::runtime_error);
    });
    while (!gate->isWaiting()) {
        std::this_thread::yield();
    }
    client.shutdown();
    gate->open();
    submitter.join();
    EXPECT_EQ(client.numPendingFetches(), 0);
    EXPECT_TRUE(client.takeCompletions().empty());
}

TEST(NeighborFetchClient, AForkedChildCannotUseTheClientAndCanDestroyIt) {
    Cluster cluster(2);
    auto client = std::make_unique<NeighborFetchClient>(makeConfig(cluster.peers));
    const IdsByEdgeType ids{{0, idTensor({1, 8})}};
    client->submit(/*token=*/1, ids, kRequestedNeighbors);
    expectRows(waitFor(*client, /*count=*/1).at(1), ids);
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        ::alarm(20); // kills the child if a call or the destructor hangs
        int status = 0;
        const std::vector<std::function<void()>> calls{[&] { client->submit(2, ids, kRequestedNeighbors); },
                                                       [&] { client->takeCompletions(); },
                                                       [&] { client->flushNow(); },
                                                       [&] { client->takeCounters(); },
                                                       [&] { client->numPendingFetches(); },
                                                       [&] { client->shutdown(); }};
        for (const std::function<void()>& call : calls) {
            try {
                call();
                status = 1;
            } catch (const std::runtime_error&) {
            }
        }
        client.reset();
        ::_exit(status);
    }
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, /*options=*/0), child);
    ASSERT_TRUE(WIFEXITED(status)) << "the child was killed";
    EXPECT_EQ(WEXITSTATUS(status), 0);
    client->submit(/*token=*/3, ids, kRequestedNeighbors);
    expectRows(waitFor(*client, /*count=*/1).at(3), ids);
}

} // namespace
} // namespace gigl::distributed
