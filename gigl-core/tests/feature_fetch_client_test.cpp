#include <gtest/gtest.h>

#include "sampling/transport/feature_fetch_client.h"

#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "features/feature_lookup.h"
#include "sampling/transport/neighbor_fetch_client.h"
#include "sampling/transport/neighbor_fetch_server.h"
#include "sampling/transport/wire_format.h"
#include "transport_test_util.h"

using namespace gigl::transport;
using gigl::transport::test::closedLocalPort;
using gigl::transport::test::DelayedFeatureTestServer;
using gigl::transport::test::makeFeatureResponseFrame;
using gigl::transport::test::makeLargeTestFeaturePartition;
using gigl::transport::test::makeTestBook;
using gigl::transport::test::makeTestFeaturePartition;
using gigl::transport::test::makeTestPartition;
using gigl::transport::test::makeWholeTestFeatureTypes;
using gigl::transport::test::ScriptedFeatureTestServer;
using gigl::transport::test::SilentTestServer;
using gigl::transport::test::testFeatureFingerprint;
using gigl::transport::test::toLocalEdgeTypes;
using gigl::transport::test::toLocalFeatureTypes;
using gigl::transport::test::toServedEdgeTypes;

namespace {

constexpr int32_t kOwnPartitionIndex = 0;
constexpr int32_t kPartitionCount = 3;
constexpr int32_t kEdgeType = 0;       // "edge/e"
constexpr int32_t kNodeType = 1;       // "node/n"
constexpr int32_t kPackedOnlyType = 2; // "node/packed_only"
constexpr uint32_t kLabels = kFeatureStoreNodeLabels;
constexpr uint32_t kRaw = kFeatureStoreRaw;
constexpr uint32_t kPacked = kFeatureStorePacked;
constexpr uint32_t kAllStores = kFeatureStoreMaskAll;
constexpr uint64_t kMebibyte = 1ULL << 20;
const std::chrono::milliseconds kCompletionTimeout{5000};

PeerAddress peerAt(uint16_t port, int32_t partitionIndex) {
    return PeerAddress{/*host=*/"127.0.0.1", port, partitionIndex};
}

torch::Tensor idTensor(const std::vector<int64_t>& values) {
    return torch::tensor(values, torch::kLong);
}

FeatureFetchItem makeItem(int32_t featureTypeIndex, uint32_t storeMask, const std::vector<int64_t>& ids) {
    return FeatureFetchItem{featureTypeIndex, storeMask, idTensor(ids)};
}

std::unique_ptr<NeighborFetchServer> startFeatureServer(int32_t partitionIndex,
                                                        std::vector<ServedFeatureType> featureTypes,
                                                        uint64_t maxFrameBytes = kDefaultMaxFrameBytes,
                                                        int32_t numPartitions = kPartitionCount) {
    NeighborFetchServerConfig config;
    config.partitionIndex = partitionIndex;
    config.numPartitions = numPartitions;
    config.edgeDirection = "out";
    config.edgeTypes = toServedEdgeTypes(makeTestPartition(partitionIndex, numPartitions));
    config.bindHost = "127.0.0.1";
    config.ioThreads = 1;
    config.lookupThreads = 1;
    config.featureThreads = 2;
    config.maxFrameBytes = maxFrameBytes;
    config.featureTypes = std::move(featureTypes);
    return std::make_unique<NeighborFetchServer>(std::move(config));
}

FeatureFetchClientConfig makeClientConfig(
    const std::vector<PeerAddress>& peers,
    std::vector<ServedFeatureType> localTypes = makeTestFeaturePartition(kOwnPartitionIndex, kPartitionCount),
    int32_t numPartitions = kPartitionCount) {
    FeatureFetchClientConfig config;
    config.partitionIndex = kOwnPartitionIndex;
    config.numPartitions = numPartitions;
    config.featureTypes = toLocalFeatureTypes(localTypes, numPartitions);
    config.peers = peers;
    config.requestTimeoutSeconds = 30;
    return config;
}

// Two real servers for partitions 1 and 2 of the standard feature fixture.
struct Cluster {
    explicit Cluster(uint64_t maxFrameBytes = kDefaultMaxFrameBytes)
        : server1(startFeatureServer(1, makeTestFeaturePartition(1, kPartitionCount), maxFrameBytes)),
          server2(startFeatureServer(2, makeTestFeaturePartition(2, kPartitionCount), maxFrameBytes)) {}

    std::vector<PeerAddress> peers() const {
        return {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)};
    }

    std::unique_ptr<NeighborFetchServer> server1;
    std::unique_ptr<NeighborFetchServer> server2;
};

const std::vector<ValidatedFeatureType>& wholeTypes() {
    static const std::vector<ValidatedFeatureType> types = validateFeatureTypes(makeWholeTestFeatureTypes());
    return types;
}

// The rows of every requested store, gathered from the whole graph with the same kernel, into tensors of the store's
// dtype.
FeatureRowsOutput referenceRows(const std::vector<ValidatedFeatureType>& types, const FeatureFetchItem& item) {
    const ValidatedFeatureType& type = types[static_cast<size_t>(item.featureTypeIndex)];
    const torch::Tensor ids = item.ids.contiguous();
    const auto gatherStore = [&](int32_t storeIndex) {
        const auto slot = static_cast<size_t>(storeIndex);
        const gigl::RegisteredFeatureColumns& columns = *type.stores[slot];
        torch::Tensor rows =
            torch::empty({ids.numel(), type.columns[slot]}, torch::TensorOptions().dtype(type.scalarTypes[slot]));
        gigl::gatherFeatureColumns(columns,
                                   ids.data_ptr<int64_t>(),
                                   ids.numel(),
                                   /*destinationRows=*/nullptr,
                                   static_cast<uint8_t*>(rows.data_ptr()),
                                   columns.rowBytes);
        return rows;
    };
    FeatureRowsOutput output;
    if ((item.storeMask & kLabels) != 0) {
        output.nodeLabels = gatherStore(0);
    }
    if ((item.storeMask & kRaw) != 0) {
        output.raw = gatherStore(1);
    }
    if ((item.storeMask & kPacked) != 0) {
        output.packed = gatherStore(2);
    }
    return output;
}

void expectSameTensor(const std::optional<torch::Tensor>& actual, const std::optional<torch::Tensor>& expected) {
    ASSERT_EQ(actual.has_value(), expected.has_value());
    if (!actual.has_value()) {
        return;
    }
    EXPECT_EQ(actual->scalar_type(), expected->scalar_type());
    EXPECT_EQ(actual->sizes(), expected->sizes());
    EXPECT_TRUE(actual->is_contiguous());
    EXPECT_TRUE(torch::equal(*actual, *expected));
}

void expectMatchesReference(const FeatureFetchCompletion& completion,
                            const std::vector<FeatureFetchItem>& items,
                            const std::vector<ValidatedFeatureType>& types = wholeTypes()) {
    ASSERT_FALSE(completion.errorMessage.has_value()) << *completion.errorMessage;
    ASSERT_EQ(completion.rowsByItem.size(), items.size());
    for (size_t index = 0; index < items.size(); ++index) {
        const FeatureRowsOutput expected = referenceRows(types, items[index]);
        expectSameTensor(completion.rowsByItem[index].nodeLabels, expected.nodeLabels);
        expectSameTensor(completion.rowsByItem[index].raw, expected.raw);
        expectSameTensor(completion.rowsByItem[index].packed, expected.packed);
    }
}

// Waits on the eventfd until `expectedCount` completions have been taken or the timeout passes.
std::vector<FeatureFetchCompletion> waitForCompletions(FeatureFetchClient& client,
                                                       size_t expectedCount,
                                                       std::chrono::milliseconds timeout = kCompletionTimeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::vector<FeatureFetchCompletion> completions;
    while (completions.size() < expectedCount) {
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        if (remaining.count() <= 0) {
            break;
        }
        pollfd pollDescriptor{/*fd=*/client.completionFileDescriptor(), /*events=*/POLLIN, /*revents=*/0};
        ::poll(&pollDescriptor, /*nfds=*/1, static_cast<int>(remaining.count()));
        for (FeatureFetchCompletion& completion : client.takeCompletions()) {
            completions.push_back(std::move(completion));
        }
    }
    return completions;
}

bool completionFileDescriptorIsReadable(const FeatureFetchClient& client) {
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
    explicit CounterTotals(FeatureFetchClient& client) : _client(client) {}

    int64_t get(const std::string& name) {
        for (const auto& [counterName, delta] : _client.takeCounters()) {
            _totals[counterName] += delta;
        }
        return _totals[name];
    }

private:
    FeatureFetchClient& _client;
    std::map<std::string, int64_t> _totals;
};

// The part of a failure message after the "[types]: " prefix.
std::string causeOf(const std::string& message) {
    const size_t position = message.rfind("]: ");
    return position == std::string::npos ? message : message.substr(position + 3);
}

uint64_t helloAckFrameBytes(int32_t partitionIndex) {
    return encodeHelloAck(/*requestId=*/0,
                          HelloAckMessage{static_cast<uint32_t>(partitionIndex), kDefaultMaxFrameBytes})
        .size();
}

// A FeatureResponse frame with exactly these entries; every row byte is `fill`.
std::vector<uint8_t> buildReply(uint64_t requestId, const std::vector<FeatureSubResponseEntry>& entries, uint8_t fill) {
    uint64_t rowsBytes = 0;
    for (const FeatureSubResponseEntry& entry : entries) {
        rowsBytes += entry.rowCount * entry.rowBytes;
    }
    const uint64_t frameBytes = featureResponseFrameBytes(entries.size(), rowsBytes);
    std::vector<uint8_t> frame(frameBytes, 0);
    writeFeatureResponseHead(frame.data(), frameBytes, requestId, entries);
    if (fill != 0) {
        std::fill(frame.begin() + static_cast<int64_t>(featureResponseHeadBytes(entries.size())),
                  frame.begin() + static_cast<int64_t>(featureResponseHeadBytes(entries.size()) + rowsBytes),
                  fill);
    }
    return frame;
}

// What a correct server answers: one entry per sub-request, `rowBytesOf` bytes per row.
std::vector<FeatureSubResponseEntry> honestEntries(const std::vector<FeatureSubRequest>& subRequests,
                                                   const std::vector<ValidatedFeatureType>& types) {
    std::vector<FeatureSubResponseEntry> entries;
    for (const FeatureSubRequest& subRequest : subRequests) {
        entries.push_back(FeatureSubResponseEntry{
            subRequest.subRequestId,
            /*status=*/0,
            subRequest.storeMask,
            subRequest.ids.size(),
            static_cast<uint64_t>(wireRowBytes(types.at(subRequest.featureTypeId), subRequest.storeMask))});
    }
    return entries;
}

std::shared_ptr<const std::vector<ValidatedFeatureType>> typesOfPartition(int32_t partitionIndex) {
    return std::make_shared<const std::vector<ValidatedFeatureType>>(
        validateFeatureTypes(makeTestFeaturePartition(partitionIndex, kPartitionCount)));
}

ScriptedFeatureTestServer::Reply honestReply(int32_t partitionIndex) {
    const auto types = typesOfPartition(partitionIndex);
    return [types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
        return makeFeatureResponseFrame(header.requestId, *types, subRequests);
    };
}

// A reply of zero-filled rows of `rowBytes` bytes for every id, whatever the types are.
ScriptedFeatureTestServer::Reply zeroRowsReply(uint64_t rowBytes) {
    return [rowBytes](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
        std::vector<FeatureSubResponseEntry> entries;
        for (const FeatureSubRequest& subRequest : subRequests) {
            entries.push_back(FeatureSubResponseEntry{
                subRequest.subRequestId, /*status=*/0, subRequest.storeMask, subRequest.ids.size(), rowBytes});
        }
        return buildReply(header.requestId, entries, /*fill=*/0);
    };
}

// One type "node/big" with `columns` float32 columns: a single stored row, and an id-to-row table of `idCount` ids
// owned by i % n. Enough for a client's own partition and for the schema of a server it talks to.
std::vector<ServedFeatureType> makeSchemaOnlyBigType(int64_t idCount, int64_t columns) {
    ServedFeatureType type;
    type.key = "node/big";
    type.raw = FeatureStoreColumns{
        torch::zeros({1, columns}, torch::kFloat32), torch::zeros({idCount}, torch::kLong), std::nullopt};
    return {std::move(type)};
}

// A peer-failure test: the scripted server for partition 2 answers every request with `reply`.
struct FailedReplyResult {
    std::string firstError;
    std::string secondError;
    int64_t bytesReceived;
};

FailedReplyResult runBadReplyTest(ScriptedFeatureTestServer::Reply reply, const FeatureFetchItem& item) {
    ScriptedFeatureTestServer server(/*partitionIndex=*/2, std::move(reply));
    FeatureFetchClient client(makeClientConfig(
        {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(server.port(), /*partitionIndex=*/2)}));
    FailedReplyResult result;
    client.submit(/*token=*/1, {item});
    const std::vector<FeatureFetchCompletion> first = waitForCompletions(client, /*expectedCount=*/1);
    EXPECT_EQ(first.size(), 1U);
    if (first.size() != 1 || !first[0].errorMessage.has_value()) {
        ADD_FAILURE() << "the fetch did not fail";
        return result;
    }
    EXPECT_TRUE(first[0].rowsByItem.empty());
    result.firstError = *first[0].errorMessage;
    client.submit(/*token=*/2, {item});
    const std::vector<FeatureFetchCompletion> second = waitForCompletions(client, /*expectedCount=*/1);
    EXPECT_EQ(second.size(), 1U);
    if (second.size() == 1 && second[0].errorMessage.has_value()) {
        result.secondError = *second[0].errorMessage;
    }
    CounterTotals counters(client);
    result.bytesReceived = counters.get("tcp_feature_bytes_received");
    EXPECT_TRUE(client.takeCompletions().empty());
    return result;
}

// The bytes a client may have read before it found a reply wrong: the HelloAck, the reply's header, section table and
// sub-response table. A single row byte more means it read rows it had not validated.
uint64_t bytesBeforeAnyRow(size_t subResponseCount) {
    return helloAckFrameBytes(2) + kFrameHeaderBytes + kFeatureResponseSectionTableBytes + 32 * subResponseCount;
}

} // namespace

TEST(FeatureFetchClient, ThreePartitionFetchMatchesTheWholeGraph) {
    Cluster cluster;
    FeatureFetchClient client(makeClientConfig(cluster.peers()));
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {5, 0, 7, 2, 4, 3, 11}),
                                              makeItem(kPackedOnlyType, kPacked, {1, 2}),
                                              makeItem(kEdgeType, kRaw, {19, 0, 7})};
    client.submit(/*token=*/7, items);
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    EXPECT_EQ(completions[0].token, 7U);
    ASSERT_FALSE(completions[0].errorMessage.has_value()) << *completions[0].errorMessage;
    expectMatchesReference(completions[0], items);
    EXPECT_FALSE(completions[0].rowsByItem[1].nodeLabels.has_value());
    EXPECT_FALSE(completions[0].rowsByItem[1].raw.has_value());
    const std::map<std::string, double>& stats = completions[0].stats;
    EXPECT_EQ(stats.size(), 8U);
    EXPECT_EQ(stats.at("feat_remote_rows"), 9.0);
    EXPECT_EQ(stats.at("feat_local_rows"), 3.0);
    EXPECT_EQ(stats.at("feat_requests"), 6.0);
    // One frame per peer. Peer 1 answers 4 rows in 3 sub-responses (2 x 33 + 3 + 4 = 73 row bytes), peer 2 answers 7
    // rows (3 x 33 + 3 + 4 = 106 row bytes): payloads 32 + 96 + align8(73) and 32 + 96 + align8(106).
    EXPECT_DOUBLE_EQ(stats.at("feat_reply_mb"), static_cast<double>(208 + 240) / static_cast<double>(kMebibyte));
    EXPECT_GE(stats.at("feat_wait_ms"), 0.0);
    EXPECT_GE(stats.at("feat_copy_ms"), 0.0);
    EXPECT_GE(stats.at("feat_issue_ms"), 0.0);
    EXPECT_GE(stats.at("feat_local_ms"), 0.0);
    EXPECT_EQ(client.numPendingFetches(), 0);
}

TEST(FeatureFetchClient, EveryIdIsSentToTheServerThatOwnsIt) {
    // Scripted servers record the ids they receive and answer correctly from their own partition. A wrong route would
    // also give plausible rows from a server with an id-to-row store, so the ids themselves are checked.
    struct Received {
        std::mutex mutex;
        std::map<int32_t, std::set<int64_t>> nodeIds;
        std::map<int32_t, std::set<int64_t>> edgeIds;
    };
    auto received = std::make_shared<Received>();
    const auto makeRecordingReply = [received](int32_t partitionIndex) {
        const auto types = typesOfPartition(partitionIndex);
        return [received, partitionIndex, types](const FrameHeader& header,
                                                 const std::vector<FeatureSubRequest>& subRequests) {
            {
                const std::lock_guard<std::mutex> lock(received->mutex);
                for (const FeatureSubRequest& subRequest : subRequests) {
                    std::set<int64_t>& target = subRequest.featureTypeId == static_cast<uint32_t>(kEdgeType) ?
                                                    received->edgeIds[partitionIndex] :
                                                    received->nodeIds[partitionIndex];
                    target.insert(subRequest.ids.begin(), subRequest.ids.end());
                }
            }
            return makeFeatureResponseFrame(header.requestId, *types, subRequests);
        };
    };
    ScriptedFeatureTestServer server1(/*partitionIndex=*/1, makeRecordingReply(1));
    ScriptedFeatureTestServer server2(/*partitionIndex=*/2, makeRecordingReply(2));
    FeatureFetchClient client(
        makeClientConfig({peerAt(server1.port(), /*partitionIndex=*/1), peerAt(server2.port(), /*partitionIndex=*/2)}));
    std::vector<int64_t> allNodes;
    for (int64_t id = 0; id < 12; ++id) {
        allNodes.push_back(id);
    }
    std::vector<int64_t> allEdges;
    for (int64_t id = 0; id < 20; ++id) {
        allEdges.push_back(id);
    }
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, allNodes),
                                              makeItem(kEdgeType, kRaw, allEdges)};
    client.submit(/*token=*/1, items);
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectMatchesReference(completions[0], items);

    const std::lock_guard<std::mutex> lock(received->mutex);
    EXPECT_EQ(received->nodeIds[1], (std::set<int64_t>{1, 4, 7, 10}));
    EXPECT_EQ(received->nodeIds[2], (std::set<int64_t>{2, 5, 8, 11}));
    // Edges 0..6 belong to partition 0, 7..13 to partition 1 and 14..19 to partition 2.
    EXPECT_EQ(received->edgeIds[1], (std::set<int64_t>{7, 8, 9, 10, 11, 12, 13}));
    EXPECT_EQ(received->edgeIds[2], (std::set<int64_t>{14, 15, 16, 17, 18, 19}));
}

TEST(FeatureFetchClient, OneFramePerPeerPerFetchAndNoMergingAcrossFetches) {
    Cluster cluster;
    FeatureFetchClient client(makeClientConfig(cluster.peers()));
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {1, 2, 4, 5})};
    for (uint64_t token = 0; token < 10; ++token) {
        client.submit(token, items);
    }
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/10);
    ASSERT_EQ(completions.size(), 10U);
    for (const FeatureFetchCompletion& completion : completions) {
        expectMatchesReference(completion, items);
    }
    CounterTotals counters(client);
    EXPECT_EQ(counters.get("tcp_feature_frames_sent"), 20);
    EXPECT_EQ(counters.get("tcp_feature_sub_requests_sent"), 20);
    EXPECT_EQ(counters.get("tcp_feature_ids_sent"), 40);
    EXPECT_GT(counters.get("tcp_feature_bytes_sent"), 0);
    EXPECT_GT(counters.get("tcp_feature_bytes_received"), 0);
}

TEST(FeatureFetchClient, LocalOnlyFetchCompletesWithoutTheNetwork) {
    FeatureFetchClient client(makeClientConfig(
        {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(closedLocalPort(), /*partitionIndex=*/2)}));
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {0, 3, 6})};
    client.submit(/*token=*/1, items);
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectMatchesReference(completions[0], items);
    EXPECT_EQ(completions[0].stats.at("feat_remote_rows"), 0.0);
    EXPECT_EQ(completions[0].stats.at("feat_wait_ms"), 0.0);
    CounterTotals counters(client);
    EXPECT_EQ(counters.get("tcp_feature_frames_sent"), 0);
}

TEST(FeatureFetchClient, EmptyIdsGiveEmptyOutputsWithTheStoreShapes) {
    Cluster cluster;
    FeatureFetchClient client(makeClientConfig(cluster.peers()));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {})});
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_FALSE(completions[0].errorMessage.has_value()) << *completions[0].errorMessage;
    const FeatureRowsOutput& output = completions[0].rowsByItem.at(0);
    ASSERT_TRUE(output.nodeLabels.has_value());
    ASSERT_TRUE(output.raw.has_value());
    ASSERT_TRUE(output.packed.has_value());
    EXPECT_EQ(output.nodeLabels->sizes(), (std::vector<int64_t>{0, 2}));
    EXPECT_EQ(output.nodeLabels->scalar_type(), torch::kInt64);
    EXPECT_EQ(output.raw->sizes(), (std::vector<int64_t>{0, 3}));
    EXPECT_EQ(output.raw->scalar_type(), torch::kFloat32);
    EXPECT_EQ(output.packed->sizes(), (std::vector<int64_t>{0, 5}));
    EXPECT_EQ(output.packed->scalar_type(), torch::kUInt8);
}

TEST(FeatureFetchClient, ZeroWidthStoresRoundTrip) {
    // "node/zero": a zero-column raw store and a 2-byte packed store, ids owned by i % 3.
    const auto makeZeroPartition = [](int32_t partitionIndex) {
        std::vector<ServedFeatureType> types = makeTestFeaturePartition(partitionIndex, kPartitionCount);
        std::vector<int64_t> idToRowTable(12, 0);
        std::vector<uint8_t> packedBytes;
        int64_t rows = 0;
        for (int64_t id = 0; id < 12; ++id) {
            if (id % kPartitionCount != partitionIndex) {
                continue;
            }
            idToRowTable[static_cast<size_t>(id)] = rows++;
            packedBytes.push_back(static_cast<uint8_t>((5 * id) % 256));
            packedBytes.push_back(static_cast<uint8_t>((5 * id + 1) % 256));
        }
        const torch::Tensor idToRow = torch::tensor(idToRowTable, torch::kLong);
        ServedFeatureType zero;
        zero.key = "node/zero";
        zero.raw = FeatureStoreColumns{torch::zeros({rows, 0}, torch::kFloat32), idToRow, std::nullopt};
        zero.packed = FeatureStoreColumns{
            torch::from_blob(packedBytes.data(), {rows, 2}, torch::kUInt8).clone(), idToRow, std::nullopt};
        types.push_back(std::move(zero));
        return types;
    };
    const auto server1 = startFeatureServer(1, makeZeroPartition(1));
    const auto server2 = startFeatureServer(2, makeZeroPartition(2));
    FeatureFetchClient client(
        makeClientConfig({peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)},
                         makeZeroPartition(0)));
    const std::vector<ValidatedFeatureType> whole = [&] {
        std::vector<ServedFeatureType> wholeServed = makeWholeTestFeatureTypes();
        std::vector<int64_t> idToRowTable;
        std::vector<uint8_t> packedBytes;
        for (int64_t id = 0; id < 12; ++id) {
            idToRowTable.push_back(id);
            packedBytes.push_back(static_cast<uint8_t>((5 * id) % 256));
            packedBytes.push_back(static_cast<uint8_t>((5 * id + 1) % 256));
        }
        const torch::Tensor idToRow = torch::tensor(idToRowTable, torch::kLong);
        ServedFeatureType zero;
        zero.key = "node/zero";
        zero.raw = FeatureStoreColumns{torch::zeros({12, 0}, torch::kFloat32), idToRow, std::nullopt};
        zero.packed = FeatureStoreColumns{
            torch::from_blob(packedBytes.data(), {12, 2}, torch::kUInt8).clone(), idToRow, std::nullopt};
        wholeServed.push_back(std::move(zero));
        return validateFeatureTypes(wholeServed);
    }();
    constexpr int32_t kZeroType = 3;
    const std::vector<FeatureFetchItem> items{makeItem(kZeroType, kRaw, {1, 2, 3, 4, 5}),
                                              makeItem(kZeroType, kRaw | kPacked, {11, 0, 7, 8}),
                                              makeItem(kZeroType, kPacked, {5, 6})};
    client.submit(/*token=*/1, items);
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectMatchesReference(completions[0], items, whole);
    EXPECT_GT(completions[0].stats.at("feat_remote_rows"), 0.0);
}

TEST(FeatureFetchClient, RepliesAreSplitToTheFrameLimit) {
    constexpr uint64_t kLimit = 8192;
    constexpr int64_t kRowsPerPartition = 64;
    constexpr int64_t kColumns = 256; // 1 KiB rows: 7 rows per response frame
    const auto server1 =
        startFeatureServer(1, makeLargeTestFeaturePartition(1, kPartitionCount, kRowsPerPartition, kColumns), kLimit);
    const auto server2 =
        startFeatureServer(2, makeLargeTestFeaturePartition(2, kPartitionCount, kRowsPerPartition, kColumns), kLimit);
    FeatureFetchClientConfig config =
        makeClientConfig({peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)},
                         makeLargeTestFeaturePartition(0, kPartitionCount, kRowsPerPartition, kColumns));
    config.maxFrameBytes = kLimit;
    FeatureFetchClient client(std::move(config));
    const std::vector<ValidatedFeatureType> whole =
        validateFeatureTypes(makeLargeTestFeaturePartition(0, 1, kRowsPerPartition * kPartitionCount, kColumns));
    std::vector<int64_t> ids;
    for (int64_t id = 0; id < 60; ++id) {
        ids.push_back(id);
    }
    const std::vector<FeatureFetchItem> items{makeItem(/*featureTypeIndex=*/0, kRaw, ids)};
    client.submit(/*token=*/1, items);
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectMatchesReference(completions[0], items, whole);
    EXPECT_EQ(completions[0].stats.at("feat_remote_rows"), 40.0);
    EXPECT_EQ(completions[0].stats.at("feat_requests"), 2.0); // before any split
    CounterTotals counters(client);
    // 20 ids per peer, 7 rows per frame: 7 + 7 + 6.
    EXPECT_EQ(counters.get("tcp_feature_frames_sent"), 6);
}

TEST(FeatureFetchClient, RequestsAreSplitToTheFrameLimitToo) {
    // 3-byte rows: the reply of 1,017 ids is small, so the request (56 + 8 x ids <= 8192) is what limits a frame.
    constexpr uint64_t kLimit = 8192;
    auto maxRequestPayload = std::make_shared<std::atomic<uint64_t>>(0);
    auto types = typesOfPartition(1);
    ScriptedFeatureTestServer server(
        /*partitionIndex=*/1,
        [maxRequestPayload, types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
            uint64_t previous = maxRequestPayload->load();
            while (previous < header.payloadBytes &&
                   !maxRequestPayload->compare_exchange_weak(previous, header.payloadBytes)) {
            }
            return makeFeatureResponseFrame(header.requestId, *types, subRequests);
        });
    FeatureFetchClientConfig config = makeClientConfig(
        {peerAt(server.port(), /*partitionIndex=*/1), peerAt(closedLocalPort(), /*partitionIndex=*/2)});
    config.maxFrameBytes = kLimit;
    FeatureFetchClient client(std::move(config));
    const std::vector<FeatureFetchItem> items{makeItem(kPackedOnlyType, kPacked, std::vector<int64_t>(5000, 1))};
    client.submit(/*token=*/1, items);
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectMatchesReference(completions[0], items);
    CounterTotals counters(client);
    EXPECT_EQ(counters.get("tcp_feature_frames_sent"), 5); // 1017 x 4 + 932
    EXPECT_EQ(counters.get("tcp_feature_sub_requests_sent"), 5);
    EXPECT_EQ(counters.get("tcp_feature_ids_sent"), 5000);
    EXPECT_EQ(maxRequestPayload->load(), kLimit); // 56 + 8 x 1017, the largest that fits
}

TEST(FeatureFetchClient, ARowWiderThanTheFrameLimitFailsTheFetchAndNamesTheSetting) {
    constexpr uint64_t kLimit = 512;
    const auto server1 = startFeatureServer(1, makeLargeTestFeaturePartition(1, kPartitionCount, 64, 256), kLimit);
    const auto server2 = startFeatureServer(2, makeLargeTestFeaturePartition(2, kPartitionCount, 64, 256), kLimit);
    FeatureFetchClientConfig config =
        makeClientConfig({peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)},
                         makeLargeTestFeaturePartition(0, kPartitionCount, 64, 256));
    config.maxFrameBytes = kLimit;
    FeatureFetchClient client(std::move(config));
    client.submit(/*token=*/1, {makeItem(/*featureTypeIndex=*/0, kRaw, {1, 2, 3})});
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    // Load-bearing: it tells the operator which setting to change.
    EXPECT_NE(completions[0].errorMessage->find("GIGL_NATIVE_FETCH_MAX_FRAME_BYTES"), std::string::npos);
    CounterTotals counters(client);
    EXPECT_EQ(counters.get("tcp_feature_frames_sent"), 0);
    // A fetch of only local rows still works.
    client.submit(/*token=*/2, {makeItem(/*featureTypeIndex=*/0, kRaw, {0, 3})});
    const std::vector<FeatureFetchCompletion> local = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(local.size(), 1U);
    EXPECT_FALSE(local[0].errorMessage.has_value());
}

TEST(FeatureFetchClient, TwoConnectionsPerPeerAreBothUsed) {
    Cluster cluster;
    FeatureFetchClientConfig config = makeClientConfig(cluster.peers());
    config.connectionsPerPeer = 2;
    FeatureFetchClient client(std::move(config));
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {1, 2, 4, 5})};
    for (uint64_t token = 0; token < 4; ++token) {
        client.submit(token, items);
        const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
        ASSERT_EQ(completions.size(), 1U);
        expectMatchesReference(completions[0], items);
    }
    EXPECT_EQ(cluster.server1->takeCounters().at("open_connections"), 2);
    EXPECT_EQ(cluster.server2->takeCounters().at("open_connections"), 2);
}

TEST(FeatureFetchClient, SilentPeerFailsTheFetchAtTheDeadline) {
    const auto server1 = startFeatureServer(1, makeTestFeaturePartition(1, kPartitionCount));
    SilentTestServer silentServer(
        /*answerHello=*/true,
        /*partitionIndex=*/2,
        testFeatureFingerprint(makeTestFeaturePartition(2, kPartitionCount), kPartitionCount));
    FeatureFetchClientConfig config = makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(silentServer.port(), /*partitionIndex=*/2)});
    config.requestTimeoutSeconds = 0.2;
    FeatureFetchClient client(std::move(config));
    const auto start = std::chrono::steady_clock::now();
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {1, 2})});
    const std::vector<FeatureFetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    EXPECT_GE(elapsed, std::chrono::milliseconds(150));
    EXPECT_NE(completions[0].errorMessage->find("partition 2"), std::string::npos) << *completions[0].errorMessage;
    EXPECT_NE(completions[0].errorMessage->find("node/n"), std::string::npos) << *completions[0].errorMessage;
    EXPECT_TRUE(completions[0].rowsByItem.empty());

    const std::vector<FeatureFetchItem> healthy{makeItem(kNodeType, kAllStores, {1, 4})};
    client.submit(/*token=*/2, healthy);
    const std::vector<FeatureFetchCompletion> healthyCompletions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(healthyCompletions.size(), 1U);
    expectMatchesReference(healthyCompletions[0], healthy);
}

TEST(FeatureFetchClient, PeerThatNeverAnswersHelloFailsTheFetchAtTheDeadline) {
    SilentTestServer silentServer(/*answerHello=*/false, /*partitionIndex=*/2, /*schemaFingerprint=*/0);
    FeatureFetchClientConfig config = makeClientConfig(
        {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(silentServer.port(), /*partitionIndex=*/2)});
    config.requestTimeoutSeconds = 0.2;
    FeatureFetchClient client(std::move(config));
    const auto start = std::chrono::steady_clock::now();
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {2})});
    const std::vector<FeatureFetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(150));
    EXPECT_EQ(client.numPendingFetches(), 0);
}

TEST(FeatureFetchClient, LateReplyAfterTheDeadlineIsDrainedAndDropped) {
    const uint64_t replyBytes =
        makeFeatureResponseFrame(
            /*requestId=*/1,
            *typesOfPartition(2),
            {FeatureSubRequest{/*subRequestId=*/1, static_cast<uint32_t>(kNodeType), kAllStores, {2}}})
            .size();
    for (int32_t iteration = 0; iteration < 20; ++iteration) {
        DelayedFeatureTestServer delayedServer(/*partitionIndex=*/2, kPartitionCount, std::chrono::milliseconds(300));
        FeatureFetchClientConfig config = makeClientConfig(
            {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(delayedServer.port(), /*partitionIndex=*/2)});
        config.requestTimeoutSeconds = 0.1;
        FeatureFetchClient client(std::move(config));
        client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {2})});
        const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
        ASSERT_EQ(completions.size(), 1U);
        ASSERT_TRUE(completions[0].errorMessage.has_value());
        // The late reply must be read to its last byte and dropped: wait for the counter, never for a fixed time.
        CounterTotals counters(client);
        const int64_t wanted = static_cast<int64_t>(helloAckFrameBytes(2) + replyBytes);
        ASSERT_TRUE(
            waitUntil([&] { return counters.get("tcp_feature_bytes_received") >= wanted; }, kCompletionTimeout));
        EXPECT_TRUE(client.takeCompletions().empty());
        EXPECT_FALSE(completionFileDescriptorIsReadable(client));
        EXPECT_EQ(client.numPendingFetches(), 0);
    }
}

TEST(FeatureFetchClient, ADrainedLateReplyLeavesTheStreamAlignedForTheNextFetch) {
    // The first reply is held back until after the deadline, so the next fetch's reply follows it on the same stream.
    ScriptedFeatureTestServer server(/*partitionIndex=*/2, honestReply(2), /*stallAfterBytes=*/0);
    FeatureFetchClientConfig config = makeClientConfig(
        {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(server.port(), /*partitionIndex=*/2)});
    config.requestTimeoutSeconds = 0.2;
    FeatureFetchClient client(std::move(config));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {2, 5})});
    const std::vector<FeatureFetchCompletion> first = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(first.size(), 1U);
    ASSERT_TRUE(first[0].errorMessage.has_value());
    server.release();
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {8, 11, 2})};
    client.submit(/*token=*/2, items);
    const std::vector<FeatureFetchCompletion> second = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(second.size(), 1U);
    expectMatchesReference(second[0], items);
    EXPECT_TRUE(client.takeCompletions().empty());
}

TEST(FeatureFetchClient, ReplyWithTheWrongRowCountFailsThePeerAndWritesNothing) {
    const FeatureFetchItem item = makeItem(kNodeType, kRaw, {2, 5, 8});
    const auto types = typesOfPartition(2);
    for (int32_t iteration = 0; iteration < 20; ++iteration) {
        // The head claims 2 rows for 3 ids and 2 rows of bytes follow: the payload size already disagrees.
        const FailedReplyResult result = runBadReplyTest(
            [types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
                std::vector<FeatureSubResponseEntry> entries = honestEntries(subRequests, *types);
                entries[0].rowCount = 2;
                return buildReply(header.requestId, entries, /*fill=*/0x5A);
            },
            item);
        EXPECT_FALSE(result.firstError.empty());
        EXPECT_NE(result.secondError.find("unavailable"), std::string::npos) << result.secondError;
        EXPECT_NE(result.secondError.find(causeOf(result.firstError)), std::string::npos) << result.secondError;
        EXPECT_LE(static_cast<uint64_t>(result.bytesReceived), bytesBeforeAnyRow(/*subResponseCount=*/1));
    }
}

TEST(FeatureFetchClient, ReplyWithRowCountAndWidthWhoseProductMatchesStillFailsThePeerBeforeAnyRow) {
    // 3 rows of 12 bytes = 2 rows of 18 bytes: every size in the frame is consistent, only the entry disagrees.
    const FeatureFetchItem item = makeItem(kNodeType, kRaw, {2, 5, 8});
    const auto types = typesOfPartition(2);
    const FailedReplyResult result = runBadReplyTest(
        [types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
            std::vector<FeatureSubResponseEntry> entries = honestEntries(subRequests, *types);
            entries[0].rowCount = 2;
            entries[0].rowBytes = 18;
            return buildReply(header.requestId, entries, /*fill=*/0x5A);
        },
        item);
    EXPECT_FALSE(result.firstError.empty());
    EXPECT_NE(result.secondError.find("unavailable"), std::string::npos) << result.secondError;
    EXPECT_LE(static_cast<uint64_t>(result.bytesReceived), bytesBeforeAnyRow(/*subResponseCount=*/1));
    // The rows were never read: no row byte beyond the three tables.
}

TEST(FeatureFetchClient, ReplyWithZeroWidthRowsAndManyRowsFailsThePeerBeforeAnyRow) {
    // 0 bytes per row for any row count has the same row bytes as the (empty) frame promises only if nothing is
    // expected; here 36 bytes are expected, so the section table already disagrees.
    const FeatureFetchItem item = makeItem(kNodeType, kRaw, {2, 5, 8});
    const auto types = typesOfPartition(2);
    const FailedReplyResult result = runBadReplyTest(
        [types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
            std::vector<FeatureSubResponseEntry> entries = honestEntries(subRequests, *types);
            entries[0].rowCount = 1ULL << 60;
            entries[0].rowBytes = 0;
            return buildReply(header.requestId, entries, /*fill=*/0);
        },
        item);
    EXPECT_FALSE(result.firstError.empty());
    EXPECT_LE(static_cast<uint64_t>(result.bytesReceived), bytesBeforeAnyRow(/*subResponseCount=*/1));
}

TEST(FeatureFetchClient, ReplyWithTheWrongRowWidthFailsThePeer) {
    const FeatureFetchItem item = makeItem(kNodeType, kRaw, {2, 5, 8});
    const auto types = typesOfPartition(2);
    const FailedReplyResult result = runBadReplyTest(
        [types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
            std::vector<FeatureSubResponseEntry> entries = honestEntries(subRequests, *types);
            entries[0].rowBytes = 8;
            return buildReply(header.requestId, entries, /*fill=*/0x5A);
        },
        item);
    EXPECT_FALSE(result.firstError.empty());
    EXPECT_NE(result.secondError.find("unavailable"), std::string::npos) << result.secondError;
    EXPECT_LE(static_cast<uint64_t>(result.bytesReceived), bytesBeforeAnyRow(/*subResponseCount=*/1));
}

TEST(FeatureFetchClient, ReplyWithAnUnknownSubRequestIdFailsThePeer) {
    const FeatureFetchItem item = makeItem(kNodeType, kRaw, {2, 5, 8});
    const auto types = typesOfPartition(2);
    const FailedReplyResult result = runBadReplyTest(
        [types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
            std::vector<FeatureSubResponseEntry> entries = honestEntries(subRequests, *types);
            entries[0].subRequestId += 1000;
            return buildReply(header.requestId, entries, /*fill=*/0x5A);
        },
        item);
    EXPECT_FALSE(result.firstError.empty());
    EXPECT_NE(result.secondError.find("unavailable"), std::string::npos) << result.secondError;
    EXPECT_LE(static_cast<uint64_t>(result.bytesReceived), bytesBeforeAnyRow(/*subResponseCount=*/1));
}

TEST(FeatureFetchClient, ReplyWithAnotherStoreMaskFailsThePeer) {
    // The same row width (a raw row of 12 bytes) under the wrong mask: only the mask comparison can catch it.
    const FeatureFetchItem item = makeItem(kNodeType, kRaw, {2, 5, 8});
    const auto types = typesOfPartition(2);
    const FailedReplyResult result = runBadReplyTest(
        [types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
            std::vector<FeatureSubResponseEntry> entries = honestEntries(subRequests, *types);
            entries[0].storeMask = kLabels | kPacked; // 16 + 5 = 21 bytes; keep the 12-byte row of the real mask
            return buildReply(header.requestId, entries, /*fill=*/0x5A);
        },
        item);
    EXPECT_FALSE(result.firstError.empty());
    EXPECT_NE(result.secondError.find("unavailable"), std::string::npos) << result.secondError;
    EXPECT_LE(static_cast<uint64_t>(result.bytesReceived), bytesBeforeAnyRow(/*subResponseCount=*/1));
}

TEST(FeatureFetchClient, ReplyWithNonZeroPaddingFailsThePeer) {
    // 3 raw rows of 12 bytes = 36 row bytes, so 4 padding bytes follow; the last one is not zero.
    const FeatureFetchItem item = makeItem(kNodeType, kRaw, {2, 5, 8});
    const auto types = typesOfPartition(2);
    const FailedReplyResult result = runBadReplyTest(
        [types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
            std::vector<uint8_t> frame = makeFeatureResponseFrame(header.requestId, *types, subRequests);
            frame.back() = 1;
            return frame;
        },
        item);
    EXPECT_FALSE(result.firstError.empty());
    EXPECT_NE(result.firstError.find("padding"), std::string::npos) << result.firstError;
    EXPECT_NE(result.secondError.find("unavailable"), std::string::npos) << result.secondError;
}

TEST(FeatureFetchClient, ReplyForAnUnknownRequestIdFailsThePeer) {
    const FeatureFetchItem item = makeItem(kNodeType, kRaw, {2, 5, 8});
    const auto types = typesOfPartition(2);
    const FailedReplyResult result = runBadReplyTest(
        [types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
            return makeFeatureResponseFrame(header.requestId + 1, *types, subRequests);
        },
        item);
    EXPECT_FALSE(result.firstError.empty());
    EXPECT_NE(result.secondError.find("unavailable"), std::string::npos) << result.secondError;
}

TEST(FeatureFetchClient, ReplyOverTheFrameLimitFailsThePeer) {
    const FeatureFetchItem item = makeItem(kNodeType, kRaw, {2, 5, 8});
    // A header that promises 4 GiB of payload, over the client's 2 GiB default limit.
    const FailedReplyResult result = runBadReplyTest(
        [](const FrameHeader& header, const std::vector<FeatureSubRequest>&) {
            std::vector<uint8_t> frame = buildReply(header.requestId, {}, /*fill=*/0);
            const uint64_t payloadBytes = 4096 * kMebibyte;
            std::memcpy(frame.data() + 24, &payloadBytes, sizeof(payloadBytes));
            return frame;
        },
        item);
    EXPECT_FALSE(result.firstError.empty());
    EXPECT_NE(result.secondError.find("unavailable"), std::string::npos) << result.secondError;
}

TEST(FeatureFetchClient, GoodbyeWithAFetchPendingFailsTheFetch) {
    const FailedReplyResult result = runBadReplyTest(
        [](const FrameHeader&, const std::vector<FeatureSubRequest>&) { return encodeGoodbye(/*requestId=*/0); },
        makeItem(kNodeType, kRaw, {2}));
    EXPECT_NE(result.firstError.find("GOODBYE"), std::string::npos) << result.firstError;
}

TEST(FeatureFetchClient, ProtocolErrorFromAPeerFailsThePeer) {
    const FailedReplyResult result = runBadReplyTest(
        [](const FrameHeader& header, const std::vector<FeatureSubRequest>&) {
            return encodeError(ErrorMessage{header.requestId, kErrorCodeProtocol, "bad frame"});
        },
        makeItem(kNodeType, kRaw, {2}));
    EXPECT_NE(result.firstError.find("bad frame"), std::string::npos) << result.firstError;
    EXPECT_NE(result.secondError.find("unavailable"), std::string::npos) << result.secondError;
}

TEST(FeatureFetchClient, LookupFailedErrorFailsOnlyTheFetchOfItsFrame) {
    const auto server1 = startFeatureServer(1, makeTestFeaturePartition(1, kPartitionCount));
    ScriptedFeatureTestServer failingServer(
        /*partitionIndex=*/2, [](const FrameHeader& header, const std::vector<FeatureSubRequest>&) {
            return encodeError(ErrorMessage{header.requestId, kErrorCodeLookupFailed, "no such row"});
        });
    FeatureFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(failingServer.port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {1, 2})});
    const std::vector<FeatureFetchCompletion> failed = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(failed.size(), 1U);
    ASSERT_TRUE(failed[0].errorMessage.has_value());
    EXPECT_NE(failed[0].errorMessage->find("no such row"), std::string::npos) << *failed[0].errorMessage;

    // The peer is not failed: a fetch of partition 1 only succeeds, and one to partition 2 reaches it again.
    const std::vector<FeatureFetchItem> healthy{makeItem(kNodeType, kAllStores, {1, 4})};
    client.submit(/*token=*/2, healthy);
    const std::vector<FeatureFetchCompletion> ok = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(ok.size(), 1U);
    expectMatchesReference(ok[0], healthy);
    client.submit(/*token=*/3, {makeItem(kNodeType, kAllStores, {2})});
    const std::vector<FeatureFetchCompletion> again = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(again.size(), 1U);
    ASSERT_TRUE(again[0].errorMessage.has_value());
    EXPECT_NE(again[0].errorMessage->find("no such row"), std::string::npos) << *again[0].errorMessage;
    EXPECT_EQ(again[0].errorMessage->find("unavailable"), std::string::npos) << *again[0].errorMessage;
}

TEST(FeatureFetchClient, ServerStoppedMidRequestFailsPendingAndThePeerStaysFailed) {
    const auto server1 = startFeatureServer(1, makeTestFeaturePartition(1, kPartitionCount));
    auto silentServer = std::make_unique<SilentTestServer>(
        /*answerHello=*/true,
        /*partitionIndex=*/2,
        testFeatureFingerprint(makeTestFeaturePartition(2, kPartitionCount), kPartitionCount));
    FeatureFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(silentServer->port(), /*partitionIndex=*/2)}));
    CounterTotals counters(client);
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {2})});
    ASSERT_TRUE(waitUntil([&counters] { return counters.get("tcp_feature_frames_sent") >= 1; }, kCompletionTimeout));
    EXPECT_TRUE(client.takeCompletions().empty());
    silentServer.reset();
    const std::vector<FeatureFetchCompletion> pending =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(pending.size(), 1U);
    ASSERT_TRUE(pending[0].errorMessage.has_value());

    const int64_t framesBefore = counters.get("tcp_feature_frames_sent");
    const auto start = std::chrono::steady_clock::now();
    client.submit(/*token=*/2, {makeItem(kNodeType, kAllStores, {2})});
    const std::vector<FeatureFetchCompletion> failedAtOnce =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    ASSERT_EQ(failedAtOnce.size(), 1U);
    ASSERT_TRUE(failedAtOnce[0].errorMessage.has_value());
    EXPECT_LT(elapsed, std::chrono::milliseconds(1000));
    EXPECT_EQ(counters.get("tcp_feature_frames_sent"), framesBefore);
}

TEST(FeatureFetchClient, ConnectRefusedFailsTheFetch) {
    const auto server1 = startFeatureServer(1, makeTestFeaturePartition(1, kPartitionCount));
    FeatureFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(closedLocalPort(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {2})});
    const std::vector<FeatureFetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    EXPECT_NE(completions[0].errorMessage->find("partition 2"), std::string::npos);
}

TEST(FeatureFetchClient, PeerAnsweringForAnotherPartitionFailsThePeer) {
    const auto server1 = startFeatureServer(1, makeTestFeaturePartition(1, kPartitionCount));
    FeatureFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server1->port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {2})});
    const std::vector<FeatureFetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
}

TEST(FeatureFetchClient, FeatureSchemaMismatchFailsThePeer) {
    const auto server1 = startFeatureServer(1, makeTestFeaturePartition(1, kPartitionCount));
    std::vector<ServedFeatureType> otherSchema = makeTestFeaturePartition(2, kPartitionCount);
    otherSchema[kNodeType].raw->values = torch::zeros({4, 4}, torch::kFloat32); // 4 columns instead of 3
    const auto server2 = startFeatureServer(2, std::move(otherSchema));
    FeatureFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {2})});
    const std::vector<FeatureFetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    EXPECT_NE(completions[0].errorMessage->find("schema mismatch"), std::string::npos) << *completions[0].errorMessage;
}

TEST(FeatureFetchClient, ShutdownWithFetchesInFlightFailsThemOnce) {
    const auto server1 = startFeatureServer(1, makeTestFeaturePartition(1, kPartitionCount));
    SilentTestServer silentServer(
        /*answerHello=*/true,
        /*partitionIndex=*/2,
        testFeatureFingerprint(makeTestFeaturePartition(2, kPartitionCount), kPartitionCount));
    FeatureFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(silentServer.port(), /*partitionIndex=*/2)}));
    for (uint64_t token = 0; token < 5; ++token) {
        client.submit(token, {makeItem(kNodeType, kAllStores, {2})});
    }
    client.shutdown();
    const std::vector<FeatureFetchCompletion> completions = client.takeCompletions();
    ASSERT_EQ(completions.size(), 5U);
    std::set<uint64_t> tokens;
    for (const FeatureFetchCompletion& completion : completions) {
        ASSERT_TRUE(completion.errorMessage.has_value());
        EXPECT_EQ(*completion.errorMessage, "feature fetch client shut down");
        tokens.insert(completion.token);
    }
    EXPECT_EQ(tokens.size(), 5U);
    EXPECT_THROW(client.submit(/*token=*/99, {makeItem(kNodeType, kAllStores, {2})}), std::runtime_error);
    client.shutdown();
    EXPECT_TRUE(client.takeCompletions().empty());
    EXPECT_EQ(client.numPendingFetches(), 0);
}

TEST(FeatureFetchClient, ShutdownDuringAReplyFailsTheFetchOnce) {
    constexpr int64_t kRows = 16384;
    constexpr int64_t kColumns = 1024; // 4 KiB rows: a 64 MiB reply
    constexpr size_t kStallBytes = 2 * kMebibyte;
    std::vector<int64_t> ids;
    for (int64_t row = 0; row < kRows; ++row) {
        ids.push_back(2 + 3 * row);
    }
    for (int32_t iteration = 0; iteration < 20; ++iteration) {
        ScriptedFeatureTestServer server(
            /*partitionIndex=*/2, zeroRowsReply(/*rowBytes=*/kColumns * 4), kStallBytes);
        FeatureFetchClient client(makeClientConfig(
            {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(server.port(), /*partitionIndex=*/2)},
            makeSchemaOnlyBigType(3 * kRows, kColumns)));
        client.submit(/*token=*/1, {makeItem(/*featureTypeIndex=*/0, kRaw, ids)});
        // The reply is being received once a whole 1 MiB chunk of its rows has been read, and the server holds the
        // rest.
        int64_t received = 0;
        ASSERT_TRUE(waitUntil(
            [&] {
                for (const auto& [name, delta] : client.takeCounters()) {
                    if (name == "tcp_feature_bytes_received") {
                        received += delta;
                    }
                }
                return received >= static_cast<int64_t>(kMebibyte);
            },
            kCompletionTimeout));
        EXPECT_TRUE(client.takeCompletions().empty());
        client.shutdown();
        server.release();
        const std::vector<FeatureFetchCompletion> completions = client.takeCompletions();
        ASSERT_EQ(completions.size(), 1U);
        ASSERT_TRUE(completions[0].errorMessage.has_value());
        EXPECT_EQ(*completions[0].errorMessage, "feature fetch client shut down");
        EXPECT_TRUE(completions[0].rowsByItem.empty());
        EXPECT_EQ(client.numPendingFetches(), 0);
    }
}

TEST(FeatureFetchClient, DestroyingTheClientWithFetchesInFlightDoesNotCrash) {
    for (int32_t iteration = 0; iteration < 20; ++iteration) {
        DelayedFeatureTestServer delayedServer(/*partitionIndex=*/2, kPartitionCount, std::chrono::milliseconds(50));
        auto client = std::make_unique<FeatureFetchClient>(makeClientConfig(
            {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(delayedServer.port(), /*partitionIndex=*/2)}));
        client->submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {2})});
        client.reset();
    }
}

TEST(FeatureFetchClient, IdOutsideTheBookFailsOnlyThatFetch) {
    Cluster cluster;
    FeatureFetchClient client(makeClientConfig(cluster.peers()));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {1, 12})});
    client.submit(/*token=*/2, {makeItem(kNodeType, kAllStores, {-1})});
    const std::vector<FeatureFetchCompletion> failed = waitForCompletions(client, /*expectedCount=*/2);
    ASSERT_EQ(failed.size(), 2U);
    for (const FeatureFetchCompletion& completion : failed) {
        ASSERT_TRUE(completion.errorMessage.has_value());
        EXPECT_NE(completion.errorMessage->find("node/n"), std::string::npos) << *completion.errorMessage;
    }
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {1, 2, 3})};
    client.submit(/*token=*/3, items);
    const std::vector<FeatureFetchCompletion> ok = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(ok.size(), 1U);
    expectMatchesReference(ok[0], items);
}

TEST(FeatureFetchClient, DuplicateTokenAndBadInputsThrow) {
    SilentTestServer silentServer(
        /*answerHello=*/true,
        /*partitionIndex=*/2,
        testFeatureFingerprint(makeTestFeaturePartition(2, kPartitionCount), kPartitionCount));
    FeatureFetchClient client(makeClientConfig(
        {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(silentServer.port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {2})});
    EXPECT_THROW(client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {2})}), std::runtime_error);
    EXPECT_THROW(client.submit(/*token=*/2, {FeatureFetchItem{kNodeType, kAllStores, torch::tensor({1}, torch::kInt)}}),
                 std::invalid_argument);
    EXPECT_THROW(
        client.submit(/*token=*/2, {FeatureFetchItem{kNodeType, kAllStores, torch::zeros({2, 2}, torch::kLong)}}),
        std::invalid_argument);
    EXPECT_THROW(client.submit(/*token=*/2, {FeatureFetchItem{kNodeType, kAllStores, torch::Tensor()}}),
                 std::invalid_argument);
    EXPECT_THROW(client.submit(/*token=*/2, {makeItem(/*featureTypeIndex=*/9, kAllStores, {1})}),
                 std::invalid_argument);
    EXPECT_THROW(client.submit(/*token=*/2, {makeItem(/*featureTypeIndex=*/-1, kAllStores, {1})}),
                 std::invalid_argument);
    EXPECT_THROW(client.submit(/*token=*/2, {makeItem(kNodeType, /*storeMask=*/0, {1})}), std::invalid_argument);
    EXPECT_THROW(client.submit(/*token=*/2, {makeItem(kNodeType, /*storeMask=*/8, {1})}), std::invalid_argument);
    EXPECT_THROW(client.submit(/*token=*/2, {makeItem(kPackedOnlyType, kRaw, {1})}), std::invalid_argument);
    EXPECT_THROW(client.submit(/*token=*/2, {makeItem(kEdgeType, kLabels, {1})}), std::invalid_argument);
    // None of the rejected submits leaves a token reserved.
    EXPECT_EQ(client.numPendingFetches(), 1);
    client.submit(/*token=*/2, {makeItem(kNodeType, kAllStores, {0})});
    EXPECT_EQ(waitForCompletions(client, /*expectedCount=*/1).size(), 1U);
}

TEST(FeatureFetchClient, ConstructorRejectsInvalidConfigs) {
    const std::vector<PeerAddress> peers{peerAt(closedLocalPort(), /*partitionIndex=*/1),
                                         peerAt(closedLocalPort(), /*partitionIndex=*/2)};
    EXPECT_NO_THROW(FeatureFetchClient(makeClientConfig(peers)));

    FeatureFetchClientConfig unsorted = makeClientConfig(peers);
    std::swap(unsorted.featureTypes[0], unsorted.featureTypes[1]);
    EXPECT_THROW(FeatureFetchClient(std::move(unsorted)), std::invalid_argument);

    FeatureFetchClientConfig missingPeer = makeClientConfig(peers);
    missingPeer.peers.pop_back();
    EXPECT_THROW(FeatureFetchClient(std::move(missingPeer)), std::invalid_argument);

    FeatureFetchClientConfig ownPeer = makeClientConfig(peers);
    ownPeer.peers[0].partitionIndex = 0;
    EXPECT_THROW(FeatureFetchClient(std::move(ownPeer)), std::invalid_argument);

    FeatureFetchClientConfig duplicatePeer = makeClientConfig(peers);
    duplicatePeer.peers[1].partitionIndex = 1;
    EXPECT_THROW(FeatureFetchClient(std::move(duplicatePeer)), std::invalid_argument);

    for (const double timeout : {0.0, -1.0}) {
        FeatureFetchClientConfig badTimeout = makeClientConfig(peers);
        badTimeout.requestTimeoutSeconds = timeout;
        EXPECT_THROW(FeatureFetchClient(std::move(badTimeout)), std::invalid_argument);
    }
    for (const int32_t connections : {0, 9}) {
        FeatureFetchClientConfig badConnections = makeClientConfig(peers);
        badConnections.connectionsPerPeer = connections;
        EXPECT_THROW(FeatureFetchClient(std::move(badConnections)), std::invalid_argument);
    }
    FeatureFetchClientConfig noFrame = makeClientConfig(peers);
    noFrame.maxFrameBytes = 0;
    EXPECT_THROW(FeatureFetchClient(std::move(noFrame)), std::invalid_argument);
    FeatureFetchClientConfig noChunk = makeClientConfig(peers);
    noChunk.receiveChunkBytes = 0;
    EXPECT_THROW(FeatureFetchClient(std::move(noChunk)), std::invalid_argument);
    for (const int32_t partitionIndex : {-1, 3}) {
        FeatureFetchClientConfig badPartition = makeClientConfig(peers);
        badPartition.partitionIndex = partitionIndex;
        EXPECT_THROW(FeatureFetchClient(std::move(badPartition)), std::invalid_argument);
    }
    FeatureFetchClientConfig int32Labels = makeClientConfig(peers);
    int32Labels.featureTypes[kNodeType].served.nodeLabels->values =
        int32Labels.featureTypes[kNodeType].served.nodeLabels->values.to(torch::kInt32);
    EXPECT_THROW(FeatureFetchClient(std::move(int32Labels)), std::invalid_argument);
    FeatureFetchClientConfig nonContiguous = makeClientConfig(peers);
    nonContiguous.featureTypes[kNodeType].served.raw->values =
        nonContiguous.featureTypes[kNodeType].served.raw->values.transpose(0, 1);
    EXPECT_THROW(FeatureFetchClient(std::move(nonContiguous)), c10::Error);
}

TEST(FeatureFetchClient, SmallReceiveChunksGiveTheSameRows) {
    // 40-byte chunks: rows of 33 bytes arrive one at a time, rows of 4 bytes ten at a time, and so on.
    Cluster cluster;
    FeatureFetchClientConfig config = makeClientConfig(cluster.peers());
    config.receiveChunkBytes = 40;
    FeatureFetchClient client(std::move(config));
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {5, 0, 7, 2, 4, 3, 11, 1, 8}),
                                              makeItem(kPackedOnlyType, kPacked, {1, 2, 4}),
                                              makeItem(kEdgeType, kRaw, {19, 0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})};
    client.submit(/*token=*/1, items);
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectMatchesReference(completions[0], items);
    EXPECT_GT(completions[0].stats.at("feat_remote_rows"), 0.0);
}

TEST(FeatureFetchClient, SubmitGateBlocksSubmitUntilOpened) {
    Cluster cluster;
    FeatureFetchClientConfig config = makeClientConfig(cluster.peers());
    const auto gate = std::make_shared<SubmitGate>();
    config.testSubmitGate = gate;
    FeatureFetchClient client(std::move(config));
    std::thread submitter([&client] { client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {1, 2})}); });
    ASSERT_TRUE(waitUntil([&gate] { return gate->isWaiting(); }, kCompletionTimeout));
    EXPECT_TRUE(client.takeCompletions().empty());
    gate->open();
    submitter.join();
    EXPECT_EQ(waitForCompletions(client, /*expectedCount=*/1).size(), 1U);
}

namespace {

constexpr int32_t kNeighborPartitionCount = 2;

NeighborFetchClientConfig makeNeighborClientConfig(uint16_t port) {
    NeighborFetchClientConfig config;
    config.partitionIndex = 0;
    config.numPartitions = kNeighborPartitionCount;
    config.edgeDirection = "out";
    config.edgeTypes = toLocalEdgeTypes(makeTestPartition(0, kNeighborPartitionCount));
    config.partitionBookByNodeTypeIndex.push_back(makeTestBook(kNeighborPartitionCount));
    config.peers = {peerAt(port, /*partitionIndex=*/1)};
    config.withEdge = true;
    config.requestTimeoutSeconds = 30;
    config.mergeWindowMicroseconds = std::nullopt;
    return config;
}

// One neighbor fetch of "a": {1} (owned by partition 1 of 2), completed or failed within `timeout`.
bool neighborFetchSucceeds(NeighborFetchClient& client, uint64_t token, std::chrono::milliseconds timeout) {
    client.submit(token, {{/*edgeTypeIndex=*/0, idTensor({1})}}, /*requestedNeighborsPerId=*/5);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        pollfd pollDescriptor{/*fd=*/client.completionFileDescriptor(), /*events=*/POLLIN, /*revents=*/0};
        ::poll(&pollDescriptor, /*nfds=*/1, /*timeout=*/10);
        const std::vector<FetchCompletion> completions = client.takeCompletions();
        if (!completions.empty()) {
            return !completions[0].errorMessage.has_value();
        }
    }
    return false;
}

} // namespace

TEST(FeatureAndNeighborTraffic, AStalledFeatureReplyDoesNotBlockNeighborFetches) {
    constexpr int64_t kRows = 8192;
    constexpr int64_t kColumns = 1024; // 4 KiB rows: a 32 MiB reply
    constexpr size_t kStallBytes = 2 * kMebibyte;
    ScriptedFeatureTestServer featureServer(
        /*partitionIndex=*/1, zeroRowsReply(/*rowBytes=*/kColumns * 4), kStallBytes);
    NeighborFetchServerConfig serverConfig;
    serverConfig.partitionIndex = 1;
    serverConfig.numPartitions = kNeighborPartitionCount;
    serverConfig.edgeDirection = "out";
    serverConfig.edgeTypes = toServedEdgeTypes(makeTestPartition(1, kNeighborPartitionCount));
    serverConfig.bindHost = "127.0.0.1";
    serverConfig.ioThreads = 1;
    serverConfig.lookupThreads = 1;
    NeighborFetchServer neighborServer(std::move(serverConfig));

    FeatureFetchClient featureClient(makeClientConfig({peerAt(featureServer.port(), /*partitionIndex=*/1)},
                                                      makeSchemaOnlyBigType(2 * kRows, kColumns),
                                                      kNeighborPartitionCount));
    std::vector<int64_t> ids;
    for (int64_t row = 0; row < kRows; ++row) {
        ids.push_back(1 + 2 * row);
    }
    featureClient.submit(/*token=*/1, {makeItem(/*featureTypeIndex=*/0, kRaw, ids)});
    int64_t received = 0;
    ASSERT_TRUE(waitUntil(
        [&] {
            for (const auto& [name, delta] : featureClient.takeCounters()) {
                if (name == "tcp_feature_bytes_received") {
                    received += delta;
                }
            }
            return received >= static_cast<int64_t>(kMebibyte);
        },
        kCompletionTimeout));

    NeighborFetchClient neighborClient(makeNeighborClientConfig(neighborServer.port()));
    for (uint64_t token = 1; token <= 10; ++token) {
        EXPECT_TRUE(neighborFetchSucceeds(neighborClient, token, kCompletionTimeout)) << "neighbor fetch " << token;
        EXPECT_EQ(featureClient.numPendingFetches(), 1);
    }
    featureServer.release();
    const std::vector<FeatureFetchCompletion> completions =
        waitForCompletions(featureClient, /*expectedCount=*/1, std::chrono::milliseconds(30000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_FALSE(completions[0].errorMessage.has_value()) << *completions[0].errorMessage;
    ASSERT_TRUE(completions[0].rowsByItem[0].raw.has_value());
    EXPECT_EQ(completions[0].rowsByItem[0].raw->sizes(), (std::vector<int64_t>{kRows, kColumns}));
    EXPECT_EQ(completions[0].stats.at("feat_remote_rows"), static_cast<double>(kRows));
}

TEST(FeatureAndNeighborTraffic, ALargeFeatureTransferDoesNotInflateNeighborLatency) {
    constexpr int64_t kRowsPerPartition = 32768;
    constexpr int64_t kColumns = 1024; // 4 KiB rows, 128 MiB per partition
    NeighborFetchServerConfig serverConfig;
    serverConfig.partitionIndex = 1;
    serverConfig.numPartitions = kNeighborPartitionCount;
    serverConfig.edgeDirection = "out";
    serverConfig.edgeTypes = toServedEdgeTypes(makeTestPartition(1, kNeighborPartitionCount));
    serverConfig.featureTypes = makeLargeTestFeaturePartition(1, kNeighborPartitionCount, kRowsPerPartition, kColumns);
    serverConfig.bindHost = "127.0.0.1";
    serverConfig.ioThreads = 2;
    serverConfig.lookupThreads = 2;
    serverConfig.featureThreads = 2;
    NeighborFetchServer server(std::move(serverConfig));

    NeighborFetchClient neighborClient(makeNeighborClientConfig(server.port()));
    uint64_t token = 1;
    for (int32_t warmUp = 0; warmUp < 5; ++warmUp) {
        ASSERT_TRUE(neighborFetchSucceeds(neighborClient, token++, kCompletionTimeout));
    }
    std::vector<double> baselineMilliseconds;
    for (int32_t fetch = 0; fetch < 30; ++fetch) {
        const auto start = std::chrono::steady_clock::now();
        ASSERT_TRUE(neighborFetchSucceeds(neighborClient, token++, kCompletionTimeout));
        baselineMilliseconds.push_back(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    const auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    const double baselineP50 = median(baselineMilliseconds);

    FeatureFetchClient featureClient(
        makeClientConfig({peerAt(server.port(), /*partitionIndex=*/1)},
                         makeSchemaOnlyBigType(kNeighborPartitionCount * kRowsPerPartition, kColumns),
                         kNeighborPartitionCount));
    struct Timing {
        std::chrono::steady_clock::time_point start;
        std::chrono::steady_clock::time_point end;
    };
    std::vector<Timing> timings;
    std::atomic<bool> stop{false};
    std::thread neighborThread([&] {
        uint64_t neighborToken = 1000000;
        while (!stop.load()) {
            Timing timing;
            timing.start = std::chrono::steady_clock::now();
            const bool succeeded = neighborFetchSucceeds(neighborClient, neighborToken++, kCompletionTimeout);
            timing.end = std::chrono::steady_clock::now();
            if (!succeeded) {
                break;
            }
            timings.push_back(timing);
        }
    });
    const torch::Tensor allRemoteIds = torch::arange(1, kNeighborPartitionCount * kRowsPerPartition, 2, torch::kLong);
    featureClient.submit(/*token=*/1, {FeatureFetchItem{/*featureTypeIndex=*/0, kRaw, allRemoteIds}});
    const auto submitReturned = std::chrono::steady_clock::now();
    const std::vector<FeatureFetchCompletion> completions =
        waitForCompletions(featureClient, /*expectedCount=*/1, std::chrono::milliseconds(60000));
    const auto completionTaken = std::chrono::steady_clock::now();
    stop.store(true);
    neighborThread.join();

    ASSERT_EQ(completions.size(), 1U);
    ASSERT_FALSE(completions[0].errorMessage.has_value()) << *completions[0].errorMessage;
    const torch::Tensor& raw = *completions[0].rowsByItem[0].raw;
    ASSERT_EQ(raw.sizes(), (std::vector<int64_t>{kRowsPerPartition, kColumns}));
    const torch::Tensor rawView = raw.contiguous();
    const float* values = rawView.data_ptr<float>();
    for (int64_t sample = 0; sample < 16; ++sample) {
        const int64_t row = sample * (kRowsPerPartition / 16) + sample;
        const int64_t id = 1 + 2 * row;
        for (const int64_t column : {int64_t{0}, int64_t{1}, kColumns - 1}) {
            EXPECT_EQ(values[row * kColumns + column],
                      static_cast<float>(static_cast<double>(id) + 0.001 * static_cast<double>(column)))
                << "row " << row << " column " << column;
        }
    }
    std::vector<double> duringMilliseconds;
    for (const Timing& timing : timings) {
        if (timing.end > submitReturned && timing.end < completionTaken) {
            duringMilliseconds.push_back(std::chrono::duration<double, std::milli>(timing.end - timing.start).count());
        }
    }
    ASSERT_GE(duringMilliseconds.size(), 1U);
    EXPECT_LE(median(duringMilliseconds), std::max(10 * baselineP50, 50.0))
        << "baseline p50 " << baselineP50 << " ms, " << duringMilliseconds.size() << " fetches during the transfer";
}

// A forked child holds copies of the client's memory but not its IO thread: using the client there must throw, and
// destroying it must leak instead of joining a thread that does not exist.
TEST(FeatureFetchClient, ASubmitInAForkedChildThrowsAndDestroyingTheClientThereDoesNotHang) {
    auto client = std::make_unique<FeatureFetchClient>(makeClientConfig(
        {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(closedLocalPort(), /*partitionIndex=*/2)}));
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        // Leave without running gtest teardown; the alarm kills the child if the destructor hangs.
        ::alarm(20);
        try {
            client->submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {2})});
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
