#include <gtest/gtest.h>

#include "distributed/feature_fetch_client.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <arpa/inet.h>
#include <netinet/in.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "transport_test_util.h"

using namespace gigl::distributed;
using gigl::distributed::test::closedLocalPort;
using gigl::distributed::test::kTestFeatureEdgeCount;
using gigl::distributed::test::kTestFeatureNodeCount;
using gigl::distributed::test::makeTestBook;
using gigl::distributed::test::makeTestFeaturePartition;
using gigl::distributed::test::makeTestServerConfig;
using gigl::distributed::test::testIdRange;
using gigl::networking::PeerAddress;

namespace {

constexpr int32_t kEdgeType = 0;       // "edge/e"
constexpr int32_t kNodeType = 1;       // "node/n"
constexpr int32_t kPackedOnlyType = 2; // "node/packed_only"
constexpr FeatureStoreMask kLabels = FeatureStoreMask::NodeLabels;
constexpr FeatureStoreMask kRaw = FeatureStoreMask::Raw;
constexpr FeatureStoreMask kPacked = FeatureStoreMask::Packed;
constexpr int64_t kBigColumns = 1024; // 4 KiB float32 rows
constexpr int64_t kBigRowsPerPartition = 1024;
constexpr size_t kStallBytes = 2ULL << 20; // inside the rows of a 4 MiB reply, past its first 1 MiB read
const std::chrono::seconds kTimeout{30};

PeerAddress peerAt(uint16_t port, int32_t partitionIndex) {
    return PeerAddress{/*host=*/"127.0.0.1", port, partitionIndex};
}

FeatureFetchItem makeItem(int32_t featureTypeIndex, FeatureStoreMask storeMask, const std::vector<int64_t>& ids) {
    return FeatureFetchItem{featureTypeIndex, storeMask, torch::tensor(ids, torch::kLong)};
}

std::vector<int64_t> idRange(int64_t begin, int64_t count) {
    std::vector<int64_t> ids;
    for (int64_t id = begin; id < begin + count; ++id) {
        ids.push_back(id);
    }
    return ids;
}

// Partition p of "node/big", of kBigRowsPerPartition rows per partition: raw float32 [owned, kBigColumns] and packed
// uint8 [owned, 3], whose 3-byte width leaves wire rows and row blocks unaligned.
std::vector<ServedFeatureType> makeBigPartition(int32_t partitionIndex, int32_t numPartitions, int64_t totalRows) {
    const auto owned = testIdRange(totalRows, partitionIndex, numPartitions);
    const int64_t rows = owned.end - owned.begin;
    ServedFeatureType type;
    type.key = "node/big";
    type.raw = FeatureStoreColumns{torch::arange(owned.begin * kBigColumns, owned.end * kBigColumns, torch::kInt64)
                                       .to(torch::kFloat32)
                                       .reshape({rows, kBigColumns}),
                                   owned.begin};
    type.packed = FeatureStoreColumns{
        torch::arange(owned.begin * 3, owned.end * 3, torch::kInt64).to(torch::kUInt8).reshape({rows, 3}), owned.begin};
    return {std::move(type)};
}

// Every row of "node/big" over numPartitions partitions, as one partition.
std::vector<ServedFeatureType> makeWholeBig(int32_t numPartitions) {
    return makeBigPartition(/*partitionIndex=*/0, /*numPartitions=*/1, kBigRowsPerPartition * numPartitions);
}

std::unique_ptr<FetchServer> startServer(int32_t partitionIndex, int32_t numPartitions, bool big = false) {
    FetchServerConfig config = makeTestServerConfig(partitionIndex, numPartitions);
    if (big) {
        config.featureTypes = makeBigPartition(partitionIndex, numPartitions, kBigRowsPerPartition * numPartitions);
    }
    return std::make_unique<FetchServer>(std::move(config));
}

// The config of the client of partition 0.
FeatureFetchClientConfig makeClientConfig(std::vector<PeerAddress> peers, bool big = false) {
    const auto numPartitions = static_cast<int32_t>(peers.size()) + 1;
    FeatureFetchClientConfig config;
    config.partitionIndex = 0;
    config.numPartitions = numPartitions;
    for (ServedFeatureType& type : big ? makeBigPartition(0, numPartitions, kBigRowsPerPartition * numPartitions) :
                                         makeTestFeaturePartition(0, numPartitions)) {
        int64_t idCount = kBigRowsPerPartition * numPartitions;
        if (!big) {
            idCount = type.key.rfind("edge/", 0) == 0 ? kTestFeatureEdgeCount : kTestFeatureNodeCount;
        }
        config.featureTypes.push_back(LocalFeatureType{std::move(type), makeTestBook(numPartitions, idCount)});
    }
    config.peers = std::move(peers);
    config.requestTimeoutSeconds = 30;
    return config;
}

// Waits on the eventfd until `count` completions have been taken or the timeout passes.
std::vector<FeatureFetchCompletion> waitFor(FeatureFetchClient& client, size_t count) {
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    std::vector<FeatureFetchCompletion> completions;
    while (completions.size() < count && std::chrono::steady_clock::now() < deadline) {
        pollfd descriptor{/*fd=*/client.completionFileDescriptor(), /*events=*/POLLIN, /*revents=*/0};
        ::poll(&descriptor, /*nfds=*/1, /*timeout=*/100);
        for (FeatureFetchCompletion& completion : client.takeCompletions()) {
            completions.push_back(std::move(completion));
        }
    }
    return completions;
}

// Returns once the client has read at least `bytes` from its sockets. A read is counted when it completes, so a test
// that waits at a stalled relay asks for less than the relay lets through.
bool waitForBytesReceived(FeatureFetchClient& client, int64_t bytes) {
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    int64_t received = 0;
    while (received < bytes && std::chrono::steady_clock::now() < deadline) {
        received += client.takeCounters().at("tcp_feature_bytes_received");
        std::this_thread::yield();
    }
    return received >= bytes;
}

// `whole` is the one-partition fixture: its row of an id is the id.
void expectRows(const FeatureFetchCompletion& completion,
                const std::vector<FeatureFetchItem>& items,
                const std::vector<ServedFeatureType>& whole) {
    ASSERT_FALSE(completion.errorMessage.has_value()) << *completion.errorMessage;
    ASSERT_EQ(completion.rowsByItem.size(), items.size());
    for (size_t index = 0; index < items.size(); ++index) {
        SCOPED_TRACE(index);
        const FeatureFetchItem& item = items[index];
        const ServedFeatureType& type = whole.at(static_cast<size_t>(item.featureTypeIndex));
        const FeatureRowsOutput& rows = completion.rowsByItem[index];
        const auto expectStore = [&item](const std::optional<torch::Tensor>& actual,
                                         const std::optional<FeatureStoreColumns>& store,
                                         FeatureStoreMask bit) {
            ASSERT_EQ(actual.has_value(), hasStore(item.storeMask, bit));
            if (actual) {
                const torch::Tensor expected = store->values.index_select(0, item.ids);
                EXPECT_EQ(actual->scalar_type(), expected.scalar_type());
                EXPECT_EQ(actual->sizes(), expected.sizes());
                EXPECT_TRUE(actual->is_contiguous());
                EXPECT_TRUE(torch::equal(*actual, expected));
            }
        };
        expectStore(rows.nodeLabels, type.nodeLabels, kLabels);
        expectStore(rows.raw, type.raw, kRaw);
        expectStore(rows.packed, type.packed, kPacked);
    }
}

// A TCP relay in front of a server. It forwards at most `stallAfter` reply bytes of each connection until release();
// cut() closes every connection, as a server that stops does.
class Relay {
public:
    Relay(uint16_t serverPort, size_t stallAfter)
        : _stallAfter(stallAfter), _listener(::socket(AF_INET, SOCK_STREAM, 0)) {
        sockaddr_in address = loopback(/*port=*/0);
        socklen_t length = sizeof(address);
        if (::bind(_listener, reinterpret_cast<sockaddr*>(&address), length) != 0 || ::listen(_listener, 8) != 0 ||
            ::getsockname(_listener, reinterpret_cast<sockaddr*>(&address), &length) != 0) {
            throw std::runtime_error("relay: cannot listen");
        }
        _port = ntohs(address.sin_port);
        _acceptor = std::thread([this, serverPort] { acceptLoop(serverPort); });
    }

    ~Relay() {
        cut();
        ::shutdown(_listener, SHUT_RDWR);
        _acceptor.join();
        for (std::thread& pump : _pumps) {
            pump.join();
        }
        for (const int descriptor : _descriptors) {
            ::close(descriptor);
        }
        ::close(_listener);
    }

    uint16_t port() const {
        return _port;
    }

    void release() {
        const std::lock_guard<std::mutex> lock(_mutex);
        _released = true;
        _changed.notify_all();
    }

    void cut() {
        const std::lock_guard<std::mutex> lock(_mutex);
        _cut = true;
        for (const int descriptor : _descriptors) {
            ::shutdown(descriptor, SHUT_RDWR);
        }
        _changed.notify_all();
    }

private:
    static sockaddr_in loopback(uint16_t port) {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(port);
        return address;
    }

    void acceptLoop(uint16_t serverPort) {
        while (true) {
            const int client = ::accept(_listener, nullptr, nullptr);
            if (client < 0) {
                return;
            }
            const int server = ::socket(AF_INET, SOCK_STREAM, 0);
            const sockaddr_in address = loopback(serverPort);
            const bool connected = ::connect(server, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0;
            const std::lock_guard<std::mutex> lock(_mutex);
            _descriptors.push_back(client);
            _descriptors.push_back(server);
            if (!connected || _cut) {
                ::shutdown(client, SHUT_RDWR);
                continue;
            }
            _pumps.emplace_back([this, client, server] { pump(client, server, /*stalls=*/false); });
            _pumps.emplace_back([this, client, server] { pump(server, client, /*stalls=*/true); });
        }
    }

    void pump(int from, int to, bool stalls) {
        std::array<char, 1 << 16> buffer{};
        size_t forwarded = 0;
        while (true) {
            size_t allowed = buffer.size();
            if (stalls) {
                std::unique_lock<std::mutex> lock(_mutex);
                _changed.wait(lock, [&] { return _released || _cut || forwarded < _stallAfter; });
                if (!_released && !_cut) {
                    allowed = std::min(allowed, _stallAfter - forwarded);
                }
            }
            const ssize_t received = ::recv(from, buffer.data(), allowed, 0);
            if (received <= 0 || ::send(to, buffer.data(), static_cast<size_t>(received), MSG_NOSIGNAL) != received) {
                break;
            }
            forwarded += static_cast<size_t>(received);
        }
        ::shutdown(to, SHUT_WR);
    }

    const size_t _stallAfter;
    const int _listener;
    uint16_t _port = 0;
    std::mutex _mutex; // guards everything below
    std::condition_variable _changed;
    bool _released = false;
    bool _cut = false;
    std::vector<int> _descriptors;
    std::vector<std::thread> _pumps;
    std::thread _acceptor;
};

std::string failurePrefix(const std::string& types, int32_t partitionIndex, uint16_t port) {
    return "feature fetch failed: feature types [" + types + "]: partition " + std::to_string(partitionIndex) +
           " (127.0.0.1:" + std::to_string(port) + "): ";
}

} // namespace

TEST(FeatureFetchClient, RowsOfTwoAndThreePartitionsEqualTheSourceRows) {
    const std::vector<ServedFeatureType> whole = makeTestFeaturePartition(0, 1);
    for (const int32_t numPartitions : {2, 3}) {
        SCOPED_TRACE(numPartitions);
        std::vector<std::unique_ptr<FetchServer>> servers;
        std::vector<PeerAddress> peers;
        for (int32_t partition = 1; partition < numPartitions; ++partition) {
            servers.push_back(startServer(partition, numPartitions));
            peers.push_back(peerAt(servers.back()->port(), partition));
        }
        FeatureFetchClient client(makeClientConfig(peers));
        std::vector<FeatureFetchItem> items;
        // Every store mask, over local and remote ids with duplicates.
        for (uint32_t mask = 1; mask <= static_cast<uint32_t>(FeatureStoreMask::All); ++mask) {
            items.push_back(makeItem(kNodeType, static_cast<FeatureStoreMask>(mask), {11, 0, 6, 11, 8, 0, 5, 6}));
        }
        items.push_back(makeItem(kEdgeType, kRaw, {19, 0, 7, 19, 13}));
        items.push_back(makeItem(kPackedOnlyType, kPacked, {0, 1, 1}));       // own partition only
        items.push_back(makeItem(kPackedOnlyType, kPacked, {11, 10, 9, 11})); // remote only
        items.push_back(makeItem(kNodeType, kLabels | kRaw | kPacked, {}));
        client.submit(/*token=*/7, items);
        const std::vector<FeatureFetchCompletion> completions = waitFor(client, 1);
        ASSERT_EQ(completions.size(), 1U);
        EXPECT_EQ(completions[0].token, 7U);
        expectRows(completions[0], items, whole);
        const std::map<std::string, double>& stats = completions[0].stats;
        EXPECT_EQ(stats.size(), 8U);
        EXPECT_EQ(stats.at("feat_local_rows") + stats.at("feat_remote_rows"), 7 * 8 + 5 + 3 + 4);
        for (const char* key : {"feat_issue_ms", "feat_local_ms", "feat_wait_ms", "feat_copy_ms", "feat_reply_mb"}) {
            EXPECT_GE(stats.at(key), 0.0) << key;
        }
        EXPECT_GT(stats.at("feat_requests"), 0.0);
        EXPECT_GT(stats.at("feat_reply_mb"), 0.0);

        // Own partition only, and nothing at all: both complete with no frame.
        client.takeCounters();
        const std::vector<FeatureFetchItem> local{makeItem(kNodeType, kRaw, {1, 0, 1})};
        client.submit(/*token=*/8, local);
        client.submit(/*token=*/9, {});
        const std::vector<FeatureFetchCompletion> immediate = waitFor(client, 2);
        ASSERT_EQ(immediate.size(), 2U);
        expectRows(immediate[0], local, whole);
        expectRows(immediate[1], {}, whole);
        EXPECT_EQ(immediate[0].stats.at("feat_wait_ms"), 0.0);
        EXPECT_EQ(client.takeCounters().at("tcp_feature_frames_sent"), 0);
        EXPECT_EQ(client.numPendingFetches(), 0);
    }
}

TEST(FeatureFetchClient, ManyFramesOverSeveralConnectionsGiveTheSameRows) {
    const auto server1 = startServer(1, 3, /*big=*/true);
    const auto server2 = startServer(2, 3, /*big=*/true);
    const std::vector<PeerAddress> peers{peerAt(server1->port(), 1), peerAt(server2->port(), 2)};
    const std::vector<ServedFeatureType> whole = makeWholeBig(3);
    std::vector<int64_t> ids;
    for (int64_t index = 0; index < 900; ++index) {
        ids.push_back((index * 1031) % (3 * kBigRowsPerPartition));
    }
    const std::vector<FeatureFetchItem> items{makeItem(0, kRaw | kPacked, ids), makeItem(0, kPacked, ids)};
    // One frame per peer with reads larger than the connection's input buffer, then many small frames and reads.
    for (const bool small : {false, true}) {
        SCOPED_TRACE(small);
        FeatureFetchClientConfig config = makeClientConfig(peers, /*big=*/true);
        if (small) {
            config.maxFrameBytes = 32768; // 7 rows of 4 KiB per response
            config.connectionsPerPeer = 3;
            config.receiveChunkBytes = 100; // less than one row
        }
        FeatureFetchClient client(std::move(config));
        client.submit(/*token=*/1, items);
        const std::vector<FeatureFetchCompletion> completions = waitFor(client, 1);
        ASSERT_EQ(completions.size(), 1U);
        expectRows(completions[0], items, whole);
        const std::map<std::string, int64_t> counters = client.takeCounters();
        if (small) {
            EXPECT_GT(counters.at("tcp_feature_frames_sent"), 50);
        } else {
            EXPECT_EQ(counters.at("tcp_feature_frames_sent"), 2);
        }
        EXPECT_GE(counters.at("tcp_feature_sub_requests_sent"), counters.at("tcp_feature_frames_sent"));
        EXPECT_EQ(counters.at("tcp_feature_ids_sent"), completions[0].stats.at("feat_remote_rows"));
        EXPECT_EQ(completions[0].stats.at("feat_requests"), 4.0); // before any split
    }
}

TEST(FeatureFetchClient, ConcurrentSubmitsFromSeveralThreads) {
    const auto server1 = startServer(1, 3);
    const auto server2 = startServer(2, 3);
    FeatureFetchClientConfig config = makeClientConfig({peerAt(server1->port(), 1), peerAt(server2->port(), 2)});
    config.connectionsPerPeer = 2;
    FeatureFetchClient client(std::move(config));
    constexpr uint64_t kThreads = 4;
    constexpr uint64_t kPerThread = 100;
    const auto itemsOf = [](uint64_t token) {
        const auto first = static_cast<int64_t>(token % kTestFeatureNodeCount);
        return std::vector<FeatureFetchItem>{makeItem(kNodeType, kLabels | kRaw, {first, 11 - first, first})};
    };
    std::vector<std::thread> threads;
    for (uint64_t thread = 0; thread < kThreads; ++thread) {
        threads.emplace_back([&client, &itemsOf, thread] {
            for (uint64_t index = 0; index < kPerThread; ++index) {
                const uint64_t token = thread * kPerThread + index;
                client.submit(token, itemsOf(token));
            }
        });
    }
    const std::vector<FeatureFetchCompletion> completions = waitFor(client, kThreads * kPerThread);
    for (std::thread& thread : threads) {
        thread.join();
    }
    ASSERT_EQ(completions.size(), kThreads * kPerThread);
    const std::vector<ServedFeatureType> whole = makeTestFeaturePartition(0, 1);
    for (const FeatureFetchCompletion& completion : completions) {
        expectRows(completion, itemsOf(completion.token), whole);
    }
}

TEST(FeatureFetchClient, ALostServerFailsItsOpenFetchesOnceAndStaysFailed) {
    const auto server1 = startServer(1, 3, /*big=*/true);
    const auto server2 = startServer(2, 3, /*big=*/true);
    Relay relay(server1->port(), kStallBytes);
    FeatureFetchClient client(makeClientConfig({peerAt(relay.port(), 1), peerAt(server2->port(), 2)}, /*big=*/true));
    // Both partitions in every fetch: partition 2 answers, partition 1 stops inside the first reply.
    const std::vector<FeatureFetchItem> items{
        makeItem(0, kRaw, idRange(kBigRowsPerPartition, 2 * kBigRowsPerPartition))};
    for (uint64_t token = 0; token < 3; ++token) {
        client.submit(token, items);
    }
    ASSERT_TRUE(waitForBytesReceived(client, static_cast<int64_t>(kStallBytes / 2)));
    relay.cut();
    std::vector<FeatureFetchCompletion> completions = waitFor(client, 3);
    ASSERT_EQ(completions.size(), 3U);
    const std::string prefix = failurePrefix("node/big", 1, relay.port());
    std::string cause;
    for (const FeatureFetchCompletion& completion : completions) {
        ASSERT_TRUE(completion.errorMessage.has_value());
        EXPECT_EQ(completion.errorMessage->rfind(prefix, 0), 0U) << *completion.errorMessage;
        EXPECT_TRUE(completion.rowsByItem.empty());
        EXPECT_TRUE(completion.stats.empty());
        cause = *completion.errorMessage;
    }
    client.submit(/*token=*/3, items);
    const std::vector<FeatureFetchCompletion> later = waitFor(client, 1);
    ASSERT_EQ(later.size(), 1U);
    ASSERT_TRUE(later[0].errorMessage.has_value());
    EXPECT_EQ(*later[0].errorMessage, cause);
    const std::vector<FeatureFetchItem> healthy{makeItem(0, kRaw, idRange(2 * kBigRowsPerPartition, 5))};
    client.submit(/*token=*/4, healthy);
    const std::vector<FeatureFetchCompletion> ok = waitFor(client, 1);
    ASSERT_EQ(ok.size(), 1U);
    expectRows(ok[0], healthy, makeWholeBig(3));
    EXPECT_TRUE(client.takeCompletions().empty());
    EXPECT_EQ(client.numPendingFetches(), 0);
}

TEST(FeatureFetchClient, RowsOfAFailedFetchArriveAfterItsCompletionIsDropped) {
    const auto server1 = startServer(1, 3, /*big=*/true);
    const auto server2 = startServer(2, 3, /*big=*/true);
    Relay slow(server1->port(), kStallBytes);
    Relay lost(server2->port(), /*stallAfter=*/0);
    FeatureFetchClient client(makeClientConfig({peerAt(slow.port(), 1), peerAt(lost.port(), 2)}, /*big=*/true));
    client.submit(/*token=*/1, {makeItem(0, kRaw | kPacked, idRange(kBigRowsPerPartition, 2 * kBigRowsPerPartition))});
    ASSERT_TRUE(waitForBytesReceived(client, static_cast<int64_t>(kStallBytes / 2)));
    lost.cut();
    {
        const std::vector<FeatureFetchCompletion> failed = waitFor(client, 1);
        ASSERT_EQ(failed.size(), 1U);
        ASSERT_TRUE(failed[0].errorMessage.has_value());
    }
    slow.release();
    // Replies on a connection are read in order, so this completes after the failed fetch's rows are all in.
    const std::vector<FeatureFetchItem> items{makeItem(0, kRaw, {kBigRowsPerPartition + 1})};
    client.submit(/*token=*/2, items);
    const std::vector<FeatureFetchCompletion> ok = waitFor(client, 1);
    ASSERT_EQ(ok.size(), 1U);
    expectRows(ok[0], items, makeWholeBig(3));
    EXPECT_TRUE(client.takeCompletions().empty());
}

TEST(FeatureFetchClient, ASilentPeerFailsTheFetchAtTheDeadline) {
    const auto server1 = startServer(1, 2);
    Relay relay(server1->port(), /*stallAfter=*/0);
    FeatureFetchClientConfig config = makeClientConfig({peerAt(relay.port(), 1)});
    config.requestTimeoutSeconds = 0.2;
    FeatureFetchClient client(std::move(config));
    client.submit(/*token=*/1, {makeItem(kNodeType, kRaw, {11})});
    const std::vector<FeatureFetchCompletion> completions = waitFor(client, 1);
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    const std::string& message = *completions[0].errorMessage;
    EXPECT_EQ(message.rfind(failurePrefix("node/n", 1, relay.port()), 0), 0U) << message;
    EXPECT_NE(message.find("no reply within the"), std::string::npos) << message;
}

TEST(FeatureFetchClient, ShutdownCompletesEveryOpenFetchExactlyOnce) {
    const auto server1 = startServer(1, 2, /*big=*/true);
    const std::vector<FeatureFetchItem> items{makeItem(0, kRaw, idRange(kBigRowsPerPartition, kBigRowsPerPartition))};
    for (int32_t iteration = 0; iteration < 50; ++iteration) {
        SCOPED_TRACE(iteration);
        // Stall before the handshake, after it, or inside the rows; every fifth time shut down without waiting.
        const std::array<size_t, 3> stalls{0, 100, kStallBytes};
        const size_t stallAfter = stalls[static_cast<size_t>(iteration) % stalls.size()];
        Relay relay(server1->port(), stallAfter);
        FeatureFetchClient client(makeClientConfig({peerAt(relay.port(), 1)}, /*big=*/true));
        for (uint64_t token = 0; token < 3; ++token) {
            client.submit(token, items);
        }
        if (iteration % 5 != 0) {
            ASSERT_TRUE(waitForBytesReceived(client, static_cast<int64_t>(stallAfter / 2)));
        }
        client.shutdown();
        client.shutdown();
        std::map<uint64_t, int32_t> completionsByToken;
        for (const FeatureFetchCompletion& completion : client.takeCompletions()) {
            ++completionsByToken[completion.token];
            ASSERT_TRUE(completion.errorMessage.has_value());
            EXPECT_NE(completion.errorMessage->find("feature fetch client shut down"), std::string::npos)
                << *completion.errorMessage;
        }
        EXPECT_EQ(completionsByToken, (std::map<uint64_t, int32_t>{{0, 1}, {1, 1}, {2, 1}}));
        EXPECT_EQ(client.numPendingFetches(), 0);
        EXPECT_THROW(client.submit(/*token=*/3, items), std::runtime_error);
    }
}

TEST(FeatureFetchClient, ARowWiderThanTheFrameLimitFailsTheFetchAndNamesTheSetting) {
    FeatureFetchClientConfig config = makeClientConfig({peerAt(closedLocalPort(), 1)}, /*big=*/true);
    config.maxFrameBytes = 512;
    FeatureFetchClient client(std::move(config));
    client.submit(/*token=*/1, {makeItem(0, kRaw, {kBigRowsPerPartition})});
    client.submit(/*token=*/2, {makeItem(0, kRaw, {0, 1})}); // own partition only
    const std::vector<FeatureFetchCompletion> completions = waitFor(client, 2);
    ASSERT_EQ(completions.size(), 2U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    EXPECT_NE(completions[0].errorMessage->find("GIGL_NATIVE_FETCH_MAX_FRAME_BYTES"), std::string::npos)
        << *completions[0].errorMessage;
    EXPECT_FALSE(completions[1].errorMessage.has_value());
    EXPECT_EQ(client.takeCounters().at("tcp_feature_frames_sent"), 0);
}

TEST(FeatureFetchClient, BadSubmitsThrowOrFailOnlyThatFetch) {
    const auto server1 = startServer(1, 2);
    Relay relay(server1->port(), /*stallAfter=*/0);
    FeatureFetchClient client(makeClientConfig({peerAt(relay.port(), 1)}));
    client.submit(/*token=*/1, {makeItem(kNodeType, kRaw, {11})});
    EXPECT_THROW(client.submit(/*token=*/1, {makeItem(kNodeType, kRaw, {0})}), std::runtime_error);
    EXPECT_THROW(client.submit(/*token=*/2, {FeatureFetchItem{kNodeType, kRaw, torch::tensor({1}, torch::kInt)}}),
                 std::invalid_argument);
    EXPECT_THROW(client.submit(/*token=*/2, {makeItem(/*featureTypeIndex=*/9, kRaw, {1})}), std::invalid_argument);
    EXPECT_THROW(client.submit(/*token=*/2, {makeItem(kNodeType, FeatureStoreMask::None, {1})}), std::invalid_argument);
    EXPECT_THROW(client.submit(/*token=*/2, {makeItem(kEdgeType, kLabels, {1})}), std::invalid_argument);
    EXPECT_EQ(client.numPendingFetches(), 1); // no rejected submit keeps its token

    client.submit(/*token=*/2, {makeItem(kNodeType, kRaw, {kTestFeatureNodeCount})});
    const std::vector<FeatureFetchCompletion> outside = waitFor(client, 1);
    ASSERT_EQ(outside.size(), 1U);
    ASSERT_TRUE(outside[0].errorMessage.has_value());
    EXPECT_NE(outside[0].errorMessage->find("node/n"), std::string::npos) << *outside[0].errorMessage;
    relay.release();
    const std::vector<FeatureFetchCompletion> first = waitFor(client, 1);
    ASSERT_EQ(first.size(), 1U);
    EXPECT_FALSE(first[0].errorMessage.has_value());
}

TEST(FeatureFetchClient, ASubmitThatThrowsLeavesNoFetchPending) {
    FeatureFetchClientConfig config = makeClientConfig({peerAt(closedLocalPort(), 1)});
    const auto gate = std::make_shared<SubmitGate>();
    config.testSubmitGate = gate;
    FeatureFetchClient client(std::move(config));
    // Held between taking the token and handing the fetch to the IO thread, which is gone when it gets there.
    std::thread submitter(
        [&] { EXPECT_THROW(client.submit(/*token=*/1, {makeItem(kNodeType, kRaw, {11})}), std::runtime_error); });
    while (!gate->isWaiting()) {
        std::this_thread::yield();
    }
    client.shutdown();
    gate->open();
    submitter.join();
    EXPECT_EQ(client.numPendingFetches(), 0);
    EXPECT_TRUE(client.takeCompletions().empty());
}

// A forked child holds copies of the client's memory but not its IO thread.
TEST(FeatureFetchClient, AForkedChildCannotUseTheClientAndDestroysItWithoutHanging) {
    const auto server1 = startServer(1, 2);
    auto client = std::make_unique<FeatureFetchClient>(makeClientConfig({peerAt(server1->port(), 1)}));
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kRaw, {11})};
    client->submit(/*token=*/1, items);
    ASSERT_EQ(waitFor(*client, 1).size(), 1U);
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        ::alarm(20); // kills the child if the destructor hangs
        try {
            client->submit(/*token=*/2, items);
            ::_exit(1);
        } catch (const std::runtime_error&) {
        }
        try {
            client->numPendingFetches();
            ::_exit(2);
        } catch (const std::runtime_error&) {
        }
        client.reset();
        ::_exit(0);
    }
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, /*options=*/0), child);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
    client->submit(/*token=*/3, items);
    const std::vector<FeatureFetchCompletion> completions = waitFor(*client, 1);
    ASSERT_EQ(completions.size(), 1U);
    expectRows(completions[0], items, makeTestFeaturePartition(0, 1));
}
