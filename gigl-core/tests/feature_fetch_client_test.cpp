#include <gtest/gtest.h>

#include "networking/feature_fetch_client.h"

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
#include "networking/neighbor_fetch_client.h"
#include "networking/neighbor_fetch_server.h"
#include "networking/wire_format.h"
#include "transport_test_util.h"

using namespace gigl::networking;
using gigl::networking::test::closedLocalPort;
using gigl::networking::test::DelayedFeatureTestServer;
using gigl::networking::test::makeFeatureResponseFrame;
using gigl::networking::test::makeLargeTestFeaturePartition;
using gigl::networking::test::makeTestBook;
using gigl::networking::test::makeTestFeaturePartition;
using gigl::networking::test::makeTestPartition;
using gigl::networking::test::makeWholeTestFeatureTypes;
using gigl::networking::test::ScriptedFeatureTestServer;
using gigl::networking::test::SilentTestServer;
using gigl::networking::test::testFeatureFingerprint;
using gigl::networking::test::TestIdRange;
using gigl::networking::test::testIdRange;
using gigl::networking::test::toLocalEdgeTypes;
using gigl::networking::test::toLocalFeatureTypes;
using gigl::networking::test::toServedEdgeTypes;
using gigl::networking::test::test_feature_detail::fillRows;

namespace {

constexpr int32_t kOwnPartitionIndex = 0;
constexpr int32_t kPartitionCount = 3;
constexpr int32_t kEdgeType = 0;       // "edge/e"
constexpr int32_t kNodeType = 1;       // "node/n"
constexpr int32_t kPackedOnlyType = 2; // "node/packed_only"
constexpr FeatureStoreMask kLabels = FeatureStoreMask::NodeLabels;
constexpr FeatureStoreMask kRaw = FeatureStoreMask::Raw;
constexpr FeatureStoreMask kPacked = FeatureStoreMask::Packed;
constexpr FeatureStoreMask kAllStores = FeatureStoreMask::All;
constexpr uint64_t kMebibyte = 1ULL << 20;
const std::chrono::milliseconds kCompletionTimeout{5000};

PeerAddress peerAt(uint16_t port, int32_t partitionIndex) {
    return PeerAddress{/*host=*/"127.0.0.1", port, partitionIndex};
}

torch::Tensor idTensor(const std::vector<int64_t>& values) {
    return torch::tensor(values, torch::kLong);
}

FeatureFetchItem makeItem(int32_t featureTypeIndex, FeatureStoreMask storeMask, const std::vector<int64_t>& ids) {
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
    int32_t numPartitions = kPartitionCount,
    int64_t nodeIdCount = gigl::networking::test::kTestFeatureNodeCount) {
    FeatureFetchClientConfig config;
    config.partitionIndex = kOwnPartitionIndex;
    config.numPartitions = numPartitions;
    config.featureTypes = toLocalFeatureTypes(localTypes, numPartitions, nodeIdCount);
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
    const auto gatherStore = [&](FeatureStore featureStore) {
        const size_t slot = storeIndex(featureStore);
        const gigl::RegisteredFeatureColumns& columns = *type.stores[slot];
        torch::Tensor rows =
            torch::empty({ids.numel(), type.columns[slot]}, torch::TensorOptions().dtype(type.scalarTypes[slot]));
        gigl::gatherFeatureColumns(columns,
                                   ids.data_ptr<int64_t>(),
                                   ids.numel(),
                                   /*destinationRows=*/std::nullopt,
                                   static_cast<uint8_t*>(rows.data_ptr()),
                                   columns.rowBytes);
        return rows;
    };
    FeatureRowsOutput output;
    if (hasStore(item.storeMask, kLabels)) {
        output.nodeLabels = gatherStore(FeatureStore::NodeLabels);
    }
    if (hasStore(item.storeMask, kRaw)) {
        output.raw = gatherStore(FeatureStore::Raw);
    }
    if (hasStore(item.storeMask, kPacked)) {
        output.packed = gatherStore(FeatureStore::Packed);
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

uint64_t handshakeAckFrameBytes(int32_t partitionIndex) {
    return encodeHandshakeAck(/*requestId=*/0,
                              HandshakeAckMessage{static_cast<uint32_t>(partitionIndex), kDefaultMaxFrameBytes})
        .size();
}

// A FeatureResponse frame with exactly these entries; every row byte is `fill`.
std::vector<uint8_t> buildReply(uint64_t requestId, const std::vector<FeatureSubResponse>& entries, uint8_t fill) {
    uint64_t rowsBytes = 0;
    for (const FeatureSubResponse& entry : entries) {
        rowsBytes += entry.rowCount * entry.rowBytes;
    }
    const uint64_t frameBytes = featureResponseFrameBytes(entries.size(), rowsBytes);
    std::vector<uint8_t> frame(frameBytes, 0);
    writeFeatureResponseHead(requestId, entries, frameBytes, frame.data());
    if (fill != 0) {
        std::fill(frame.begin() + static_cast<int64_t>(featureResponseHeadBytes(entries.size())),
                  frame.begin() + static_cast<int64_t>(featureResponseHeadBytes(entries.size()) + rowsBytes),
                  fill);
    }
    return frame;
}

// What a correct server answers: one entry per sub-request, `rowBytesOf` bytes per row.
std::vector<FeatureSubResponse> honestEntries(const std::vector<FeatureSubRequest>& subRequests,
                                              const std::vector<ValidatedFeatureType>& types) {
    std::vector<FeatureSubResponse> entries;
    for (const FeatureSubRequest& subRequest : subRequests) {
        entries.push_back(FeatureSubResponse{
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
        std::vector<FeatureSubResponse> entries;
        for (const FeatureSubRequest& subRequest : subRequests) {
            entries.push_back(FeatureSubResponse{
                subRequest.subRequestId, /*status=*/0, subRequest.storeMask, subRequest.ids.size(), rowBytes});
        }
        return buildReply(header.requestId, entries, /*fill=*/0);
    };
}

// One type "node/big" with `columns` float32 columns and a single stored row, of id 0. Enough for the own partition of
// a client that asks it for no rows, and for the schema of a server it talks to.
std::vector<ServedFeatureType> makeSchemaOnlyBigType(int64_t columns) {
    ServedFeatureType type;
    type.key = "node/big";
    type.raw = FeatureStoreColumns{torch::zeros({1, columns}, torch::kFloat32), /*idOffset=*/0};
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

// The bytes a client may have read before it found a reply wrong: the HandshakeAck, the reply's header and
// sub-response table. A single row byte more means it read rows it had not validated.
uint64_t bytesBeforeAnyRow(size_t subResponseCount) {
    return handshakeAckFrameBytes(2) + kFrameHeaderBytes + 32 * subResponseCount;
}

} // namespace

TEST(FeatureFetchClient, ThreePartitionFetchMatchesTheWholeGraph) {
    Cluster cluster;
    FeatureFetchClient client(makeClientConfig(cluster.peers()));
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {9, 0, 6, 8, 5, 1, 11}),
                                              makeItem(kPackedOnlyType, kPacked, {4, 8}),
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
    // rows (3 x 33 + 3 + 4 = 106 row bytes): payloads 96 + align8(73) = 176 and 96 + align8(106) = 208.
    EXPECT_DOUBLE_EQ(stats.at("feat_reply_mb"), static_cast<double>(176 + 208) / static_cast<double>(kMebibyte));
    EXPECT_GE(stats.at("feat_wait_ms"), 0.0);
    EXPECT_GE(stats.at("feat_copy_ms"), 0.0);
    EXPECT_GE(stats.at("feat_issue_ms"), 0.0);
    EXPECT_GE(stats.at("feat_local_ms"), 0.0);
    EXPECT_EQ(client.numPendingFetches(), 0);
}

TEST(FeatureFetchClient, EveryIdIsSentToTheServerThatOwnsIt) {
    // Scripted servers record the ids they receive and answer correctly from their own partition.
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
    EXPECT_EQ(received->nodeIds[1], (std::set<int64_t>{4, 5, 6, 7}));
    EXPECT_EQ(received->nodeIds[2], (std::set<int64_t>{8, 9, 10, 11}));
    // Edges 0..6 belong to partition 0, 7..13 to partition 1 and 14..19 to partition 2.
    EXPECT_EQ(received->edgeIds[1], (std::set<int64_t>{7, 8, 9, 10, 11, 12, 13}));
    EXPECT_EQ(received->edgeIds[2], (std::set<int64_t>{14, 15, 16, 17, 18, 19}));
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
    // "node/zero": a zero-column raw store and a 2-byte packed store over the node ranges.
    const auto addZeroType = [](std::vector<ServedFeatureType> types, TestIdRange owned) {
        ServedFeatureType zero;
        zero.key = "node/zero";
        zero.raw = FeatureStoreColumns{torch::zeros({owned.end - owned.begin, 0}, torch::kFloat32), owned.begin};
        zero.packed = FeatureStoreColumns{fillRows(owned,
                                                   /*columns=*/2,
                                                   torch::kUInt8,
                                                   [](int64_t id, int64_t column) { return (5 * id + column) % 256; }),
                                          owned.begin};
        types.push_back(std::move(zero));
        return types;
    };
    const auto makeZeroPartition = [&](int32_t partitionIndex) {
        return addZeroType(makeTestFeaturePartition(partitionIndex, kPartitionCount),
                           testIdRange(/*idCount=*/12, partitionIndex, kPartitionCount));
    };
    const auto server1 = startFeatureServer(1, makeZeroPartition(1));
    const auto server2 = startFeatureServer(2, makeZeroPartition(2));
    FeatureFetchClient client(
        makeClientConfig({peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)},
                         makeZeroPartition(0)));
    const std::vector<ValidatedFeatureType> whole =
        validateFeatureTypes(addZeroType(makeWholeTestFeatureTypes(), TestIdRange{/*begin=*/0, /*end=*/12}));
    constexpr int32_t kZeroType = 3;
    const std::vector<FeatureFetchItem> items{makeItem(kZeroType, kRaw, {4, 8, 1, 5, 9}),
                                              makeItem(kZeroType, kRaw | kPacked, {11, 0, 6, 10}),
                                              makeItem(kZeroType, kPacked, {9, 2})};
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
                         makeLargeTestFeaturePartition(0, kPartitionCount, kRowsPerPartition, kColumns),
                         kPartitionCount,
                         kRowsPerPartition * kPartitionCount);
    config.maxFrameBytes = kLimit;
    FeatureFetchClient client(std::move(config));
    const std::vector<ValidatedFeatureType> whole =
        validateFeatureTypes(makeLargeTestFeaturePartition(0, 1, kRowsPerPartition * kPartitionCount, kColumns));
    std::vector<int64_t> ids;
    for (int64_t index = 0; index < 60; ++index) {
        // 20 ids of each partition, taken in turn.
        ids.push_back((index % kPartitionCount) * kRowsPerPartition + index / kPartitionCount);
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
    // 3-byte rows: the reply of 1,021 ids is small, so the request (24 + 8 x ids <= 8192) is what limits a frame.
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
    const std::vector<FeatureFetchItem> items{makeItem(kPackedOnlyType, kPacked, std::vector<int64_t>(5000, 4))};
    client.submit(/*token=*/1, items);
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectMatchesReference(completions[0], items);
    CounterTotals counters(client);
    EXPECT_EQ(counters.get("tcp_feature_frames_sent"), 5); // 1021 x 4 + 916
    EXPECT_EQ(counters.get("tcp_feature_sub_requests_sent"), 5);
    EXPECT_EQ(counters.get("tcp_feature_ids_sent"), 5000);
    EXPECT_EQ(maxRequestPayload->load(), kLimit); // 24 + 8 x 1021, the largest that fits
}

TEST(FeatureFetchClient, ARowWiderThanTheFrameLimitFailsTheFetchAndNamesTheSetting) {
    constexpr uint64_t kLimit = 512;
    const auto server1 = startFeatureServer(1, makeLargeTestFeaturePartition(1, kPartitionCount, 64, 256), kLimit);
    const auto server2 = startFeatureServer(2, makeLargeTestFeaturePartition(2, kPartitionCount, 64, 256), kLimit);
    FeatureFetchClientConfig config =
        makeClientConfig({peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)},
                         makeLargeTestFeaturePartition(0, kPartitionCount, 64, 256),
                         kPartitionCount,
                         /*nodeIdCount=*/64 * kPartitionCount);
    config.maxFrameBytes = kLimit;
    FeatureFetchClient client(std::move(config));
    client.submit(/*token=*/1, {makeItem(/*featureTypeIndex=*/0, kRaw, {64, 128, 1})});
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    // Load-bearing: it tells the operator which setting to change.
    EXPECT_NE(completions[0].errorMessage->find("GIGL_NATIVE_FETCH_MAX_FRAME_BYTES"), std::string::npos);
    CounterTotals counters(client);
    EXPECT_EQ(counters.get("tcp_feature_frames_sent"), 0);
    // A fetch of only local rows still works.
    client.submit(/*token=*/2, {makeItem(/*featureTypeIndex=*/0, kRaw, {0, 1})});
    const std::vector<FeatureFetchCompletion> local = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(local.size(), 1U);
    EXPECT_FALSE(local[0].errorMessage.has_value());
}

TEST(FeatureFetchClient, TwoConnectionsPerPeerAreBothUsed) {
    Cluster cluster;
    FeatureFetchClientConfig config = makeClientConfig(cluster.peers());
    config.connectionsPerPeer = 2;
    FeatureFetchClient client(std::move(config));
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {4, 8, 5, 9})};
    for (uint64_t token = 0; token < 4; ++token) {
        client.submit(token, items);
        const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
        ASSERT_EQ(completions.size(), 1U);
        expectMatchesReference(completions[0], items);
    }
    EXPECT_EQ(cluster.server1->takeCounters().at("open_connections"), 2);
    EXPECT_EQ(cluster.server2->takeCounters().at("open_connections"), 2);
}

// Opening two connections is not enough: the fetches must be spread over them.
TEST(FeatureFetchClient, FetchesAreSpreadOverBothConnectionsOfEachPeer) {
    DelayedFeatureTestServer server1(/*partitionIndex=*/1, kPartitionCount, std::chrono::milliseconds(0));
    DelayedFeatureTestServer server2(/*partitionIndex=*/2, kPartitionCount, std::chrono::milliseconds(0));
    FeatureFetchClientConfig config =
        makeClientConfig({peerAt(server1.port(), /*partitionIndex=*/1), peerAt(server2.port(), /*partitionIndex=*/2)});
    config.connectionsPerPeer = 2;
    FeatureFetchClient client(std::move(config));
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {4, 8, 5, 9})};
    for (uint64_t token = 0; token < 4; ++token) {
        client.submit(token, items);
        const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
        ASSERT_EQ(completions.size(), 1U);
        expectMatchesReference(completions[0], items);
    }
    EXPECT_EQ(server1.connectionsThatCarriedRequests(), 2U);
    EXPECT_EQ(server2.connectionsThatCarriedRequests(), 2U);
}

TEST(FeatureFetchClient, SilentPeerFailsTheFetchAtTheDeadline) {
    const auto server1 = startFeatureServer(1, makeTestFeaturePartition(1, kPartitionCount));
    SilentTestServer silentServer(
        /*answerHandshake=*/true,
        /*partitionIndex=*/2,
        testFeatureFingerprint(makeTestFeaturePartition(2, kPartitionCount), kPartitionCount));
    FeatureFetchClientConfig config = makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(silentServer.port(), /*partitionIndex=*/2)});
    config.requestTimeoutSeconds = 0.2;
    FeatureFetchClient client(std::move(config));
    const auto start = std::chrono::steady_clock::now();
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {4, 8})});
    const std::vector<FeatureFetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    EXPECT_GE(elapsed, std::chrono::milliseconds(150));
    EXPECT_NE(completions[0].errorMessage->find("partition 2"), std::string::npos) << *completions[0].errorMessage;
    EXPECT_NE(completions[0].errorMessage->find("node/n"), std::string::npos) << *completions[0].errorMessage;
    EXPECT_TRUE(completions[0].rowsByItem.empty());

    const std::vector<FeatureFetchItem> healthy{makeItem(kNodeType, kAllStores, {4, 5})};
    client.submit(/*token=*/2, healthy);
    const std::vector<FeatureFetchCompletion> healthyCompletions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(healthyCompletions.size(), 1U);
    expectMatchesReference(healthyCompletions[0], healthy);
}

TEST(FeatureFetchClient, LateReplyAfterTheDeadlineIsDrainedAndDropped) {
    const uint64_t replyBytes =
        makeFeatureResponseFrame(
            /*requestId=*/1,
            *typesOfPartition(2),
            {FeatureSubRequest{/*subRequestId=*/1, static_cast<uint32_t>(kNodeType), kAllStores, {8}}})
            .size();
    for (int32_t iteration = 0; iteration < 20; ++iteration) {
        DelayedFeatureTestServer delayedServer(/*partitionIndex=*/2, kPartitionCount, std::chrono::milliseconds(300));
        FeatureFetchClientConfig config = makeClientConfig(
            {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(delayedServer.port(), /*partitionIndex=*/2)});
        config.requestTimeoutSeconds = 0.1;
        FeatureFetchClient client(std::move(config));
        client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {8})});
        const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
        ASSERT_EQ(completions.size(), 1U);
        ASSERT_TRUE(completions[0].errorMessage.has_value());
        // The late reply must be read to its last byte and dropped: wait for the counter, never for a fixed time.
        CounterTotals counters(client);
        const int64_t wanted = static_cast<int64_t>(handshakeAckFrameBytes(2) + replyBytes);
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
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {8, 9})});
    const std::vector<FeatureFetchCompletion> first = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(first.size(), 1U);
    ASSERT_TRUE(first[0].errorMessage.has_value());
    server.release();
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {10, 11, 8})};
    client.submit(/*token=*/2, items);
    const std::vector<FeatureFetchCompletion> second = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(second.size(), 1U);
    expectMatchesReference(second[0], items);
    EXPECT_TRUE(client.takeCompletions().empty());
}

// Every way a reply can disagree with its request fails the peer, and a peer that fails stays failed with the same
// cause. Rows marked `writesNothing` fail before any row byte is read, so nothing is written to the output.
TEST(FeatureFetchClient, ReplyThatDoesNotMatchItsRequestFailsThePeerAndWritesNothing) {
    const FeatureFetchItem item = makeItem(kNodeType, kRaw, {8, 9, 10});
    const auto types = typesOfPartition(2);
    using Entries = std::vector<FeatureSubResponse>;
    // Edits the honest entry (3 raw rows of 12 bytes) and answers with the edited entries and rows filled with 0x5A.
    const auto withEntry = [types](std::function<void(FeatureSubResponse&)> edit) {
        return [types, edit](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
            Entries entries = honestEntries(subRequests, *types);
            edit(entries[0]);
            return buildReply(header.requestId, entries, /*fill=*/0x5A);
        };
    };
    struct BadReply {
        const char* name;
        ScriptedFeatureTestServer::Reply reply;
        bool writesNothing;
        const char* expectedCause; // "" when the text is not load-bearing
    };
    const std::vector<BadReply> badReplies{
        // The head claims 2 rows for 3 ids and 2 rows of bytes follow: the payload size already disagrees.
        {"the wrong row count", withEntry([](auto& entry) { entry.rowCount = 2; }), true, ""},
        // 3 rows of 12 bytes = 2 rows of 18 bytes: every size in the frame is consistent, only the entry disagrees.
        {"a row count and width whose product matches",
         withEntry([](auto& entry) {
             entry.rowCount = 2;
             entry.rowBytes = 18;
         }),
         true,
         ""},
        {"zero-width rows and a huge row count",
         withEntry([](auto& entry) {
             entry.rowCount = 1ULL << 60;
             entry.rowBytes = 0;
         }),
         true,
         ""},
        {"the wrong row width", withEntry([](auto& entry) { entry.rowBytes = 8; }), true, ""},
        {"an unknown sub-request id", withEntry([](auto& entry) { entry.subRequestId += 1000; }), true, ""},
        // The same row width (a raw row of 12 bytes) under the wrong mask: only the mask comparison can catch it.
        {"another store mask", withEntry([](auto& entry) { entry.storeMask = kLabels | kPacked; }), true, ""},
        // 36 row bytes are followed by 4 padding bytes; the last one is not zero.
        {"non-zero padding",
         [types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
             std::vector<uint8_t> frame = makeFeatureResponseFrame(header.requestId, *types, subRequests);
             frame.back() = 1;
             return frame;
         },
         false,
         "padding"},
        {"an unknown request id",
         [types](const FrameHeader& header, const std::vector<FeatureSubRequest>& subRequests) {
             return makeFeatureResponseFrame(header.requestId + 1, *types, subRequests);
         },
         false,
         ""},
        // A header that promises 4 GiB of payload, over the client's 2 GiB default limit.
        {"a frame over the limit",
         [](const FrameHeader& header, const std::vector<FeatureSubRequest>&) {
             std::vector<uint8_t> frame = buildReply(header.requestId, {}, /*fill=*/0);
             const uint64_t payloadBytes = 4096 * kMebibyte;
             std::memcpy(frame.data() + 24, &payloadBytes, sizeof(payloadBytes));
             return frame;
         },
         false,
         ""},
    };
    for (const BadReply& badReply : badReplies) {
        SCOPED_TRACE(badReply.name);
        // Repeated, because what is read before the failure depends on how the bytes arrive.
        for (int32_t iteration = 0; iteration < 10; ++iteration) {
            const FailedReplyResult result = runBadReplyTest(badReply.reply, item);
            EXPECT_FALSE(result.firstError.empty());
            EXPECT_NE(result.secondError.find("unavailable"), std::string::npos) << result.secondError;
            EXPECT_NE(result.secondError.find(causeOf(result.firstError)), std::string::npos) << result.secondError;
            EXPECT_NE(result.firstError.find(badReply.expectedCause), std::string::npos) << result.firstError;
            if (badReply.writesNothing) {
                EXPECT_LE(static_cast<uint64_t>(result.bytesReceived), bytesBeforeAnyRow(/*subResponseCount=*/1));
            }
        }
    }
}

TEST(FeatureFetchClient, LookupFailedErrorFailsOnlyTheFetchOfItsFrame) {
    const auto server1 = startFeatureServer(1, makeTestFeaturePartition(1, kPartitionCount));
    ScriptedFeatureTestServer failingServer(
        /*partitionIndex=*/2, [](const FrameHeader& header, const std::vector<FeatureSubRequest>&) {
            return encodeError(
                ErrorMessage{header.requestId, static_cast<uint32_t>(ErrorCode::LookupFailed), "no such row"});
        });
    FeatureFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(failingServer.port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {4, 8})});
    const std::vector<FeatureFetchCompletion> failed = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(failed.size(), 1U);
    ASSERT_TRUE(failed[0].errorMessage.has_value());
    EXPECT_NE(failed[0].errorMessage->find("no such row"), std::string::npos) << *failed[0].errorMessage;

    // The peer is not failed: a fetch of partition 1 only succeeds, and one to partition 2 reaches it again.
    const std::vector<FeatureFetchItem> healthy{makeItem(kNodeType, kAllStores, {4, 5})};
    client.submit(/*token=*/2, healthy);
    const std::vector<FeatureFetchCompletion> ok = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(ok.size(), 1U);
    expectMatchesReference(ok[0], healthy);
    client.submit(/*token=*/3, {makeItem(kNodeType, kAllStores, {8})});
    const std::vector<FeatureFetchCompletion> again = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(again.size(), 1U);
    ASSERT_TRUE(again[0].errorMessage.has_value());
    EXPECT_NE(again[0].errorMessage->find("no such row"), std::string::npos) << *again[0].errorMessage;
    EXPECT_EQ(again[0].errorMessage->find("unavailable"), std::string::npos) << *again[0].errorMessage;
}

TEST(FeatureFetchClient, FeatureSchemaMismatchFailsThePeer) {
    const auto server1 = startFeatureServer(1, makeTestFeaturePartition(1, kPartitionCount));
    std::vector<ServedFeatureType> otherSchema = makeTestFeaturePartition(2, kPartitionCount);
    otherSchema[kNodeType].raw->values = torch::zeros({4, 4}, torch::kFloat32); // 4 columns instead of 3
    const auto server2 = startFeatureServer(2, std::move(otherSchema));
    FeatureFetchClient client(makeClientConfig(
        {peerAt(server1->port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {8})});
    const std::vector<FeatureFetchCompletion> completions =
        waitForCompletions(client, /*expectedCount=*/1, std::chrono::milliseconds(2000));
    ASSERT_EQ(completions.size(), 1U);
    ASSERT_TRUE(completions[0].errorMessage.has_value());
    EXPECT_NE(completions[0].errorMessage->find("schema mismatch"), std::string::npos) << *completions[0].errorMessage;
}

TEST(FeatureFetchClient, ShutdownDuringAReplyFailsTheFetchOnce) {
    constexpr int64_t kRows = 16384;
    constexpr int64_t kColumns = 1024; // 4 KiB rows: a 64 MiB reply
    constexpr size_t kStallBytes = 2 * kMebibyte;
    std::vector<int64_t> ids;
    for (int64_t row = 0; row < kRows; ++row) {
        ids.push_back(2 * kRows + row); // owned by partition 2
    }
    for (int32_t iteration = 0; iteration < 20; ++iteration) {
        ScriptedFeatureTestServer server(
            /*partitionIndex=*/2, zeroRowsReply(/*rowBytes=*/kColumns * 4), kStallBytes);
        FeatureFetchClient client(makeClientConfig(
            {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(server.port(), /*partitionIndex=*/2)},
            makeSchemaOnlyBigType(kColumns),
            kPartitionCount,
            /*nodeIdCount=*/3 * kRows));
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

TEST(FeatureFetchClient, IdOutsideTheBookFailsOnlyThatFetch) {
    Cluster cluster;
    FeatureFetchClient client(makeClientConfig(cluster.peers()));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {4, 12})});
    client.submit(/*token=*/2, {makeItem(kNodeType, kAllStores, {-1})});
    const std::vector<FeatureFetchCompletion> failed = waitForCompletions(client, /*expectedCount=*/2);
    ASSERT_EQ(failed.size(), 2U);
    for (const FeatureFetchCompletion& completion : failed) {
        ASSERT_TRUE(completion.errorMessage.has_value());
        EXPECT_NE(completion.errorMessage->find("node/n"), std::string::npos) << *completion.errorMessage;
    }
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {4, 8, 1})};
    client.submit(/*token=*/3, items);
    const std::vector<FeatureFetchCompletion> ok = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(ok.size(), 1U);
    expectMatchesReference(ok[0], items);
}

TEST(FeatureFetchClient, DuplicateTokenAndBadInputsThrow) {
    SilentTestServer silentServer(
        /*answerHandshake=*/true,
        /*partitionIndex=*/2,
        testFeatureFingerprint(makeTestFeaturePartition(2, kPartitionCount), kPartitionCount));
    FeatureFetchClient client(makeClientConfig(
        {peerAt(closedLocalPort(), /*partitionIndex=*/1), peerAt(silentServer.port(), /*partitionIndex=*/2)}));
    client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {8})});
    EXPECT_THROW(client.submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {8})}), std::runtime_error);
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
    EXPECT_THROW(client.submit(/*token=*/2, {makeItem(kNodeType, FeatureStoreMask::None, {1})}), std::invalid_argument);
    EXPECT_THROW(client.submit(/*token=*/2, {makeItem(kNodeType, static_cast<FeatureStoreMask>(8U), {1})}),
                 std::invalid_argument);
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
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {9, 0, 6, 8, 5, 1, 11, 4, 10}),
                                              makeItem(kPackedOnlyType, kPacked, {4, 8, 5}),
                                              makeItem(kEdgeType, kRaw, {19, 0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})};
    client.submit(/*token=*/1, items);
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
    ASSERT_EQ(completions.size(), 1U);
    expectMatchesReference(completions[0], items);
    EXPECT_GT(completions[0].stats.at("feat_remote_rows"), 0.0);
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

// One neighbor fetch of "a": {6} (owned by partition 1 of 2), completed or failed within `timeout`.
bool neighborFetchSucceeds(NeighborFetchClient& client, uint64_t token, std::chrono::milliseconds timeout) {
    client.submit(token, {{/*edgeTypeIndex=*/0, idTensor({6})}}, /*requestedNeighborsPerId=*/5);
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
                                                      makeSchemaOnlyBigType(kColumns),
                                                      kNeighborPartitionCount,
                                                      /*nodeIdCount=*/2 * kRows));
    std::vector<int64_t> ids;
    for (int64_t row = 0; row < kRows; ++row) {
        ids.push_back(kRows + row); // owned by partition 1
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
            client->submit(/*token=*/1, {makeItem(kNodeType, kAllStores, {8})});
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

// ---- Framing: the client reads replies through a per-connection buffer for headers and small payloads, and rows
// straight into its bounce buffer. A relay in front of a real server shapes how the reply bytes arrive.
// ----------------

namespace {

using gigl::networking::test::ReplyShapingProxy;

constexpr size_t kHandshakeAckFrameBytes = 48;        // the first bytes of every reply stream
constexpr size_t kClientInputBufferBytes = 64 * 1024; // kInputBufferBytes in fetch_client_base.h
constexpr int64_t kBigRowsPerPartition = 1024;
constexpr int64_t kBigColumns = 64; // 256-byte float rows

// A cluster of two real servers whose partitions hold the "node/big" type; the client reaches partition 1 through a
// relay.
struct BigCluster {
    BigCluster()
        : server1(startFeatureServer(
              1, makeLargeTestFeaturePartition(1, kPartitionCount, kBigRowsPerPartition, kBigColumns))),
          server2(startFeatureServer(
              2, makeLargeTestFeaturePartition(2, kPartitionCount, kBigRowsPerPartition, kBigColumns))) {}

    FeatureFetchClientConfig config(const ReplyShapingProxy& proxy) const {
        return makeClientConfig(
            {peerAt(proxy.port(), /*partitionIndex=*/1), peerAt(server2->port(), /*partitionIndex=*/2)},
            makeLargeTestFeaturePartition(0, kPartitionCount, kBigRowsPerPartition, kBigColumns),
            kPartitionCount,
            kBigRowsPerPartition * kPartitionCount);
    }

    // `rowCount` ids owned by partition 1.
    static std::vector<FeatureFetchItem> items(int64_t rowCount) {
        std::vector<int64_t> ids;
        for (int64_t row = 0; row < rowCount; ++row) {
            ids.push_back(kBigRowsPerPartition + row);
        }
        return {makeItem(/*featureTypeIndex=*/0, kRaw, ids)};
    }

    static const std::vector<ValidatedFeatureType>& whole() {
        static const std::vector<ValidatedFeatureType> types = validateFeatureTypes(
            makeLargeTestFeaturePartition(0, 1, kBigRowsPerPartition * kPartitionCount, kBigColumns));
        return types;
    }

    std::unique_ptr<NeighborFetchServer> server1;
    std::unique_ptr<NeighborFetchServer> server2;
};

} // namespace

TEST(FeatureFetchClientFraming, ReplySplitAtEveryByteOffsetCompletesTheFetch) {
    Cluster cluster;
    const std::vector<FeatureFetchItem> items{makeItem(kNodeType, kAllStores, {4, 5, 6, 7})};
    // How many bytes the client takes from peer 1's stream, HANDSHAKE_ACK included: one unsplit run.
    int64_t streamBytes = 0;
    {
        ReplyShapingProxy proxy(cluster.server1->port(), ReplyShapingProxy::Shape{});
        FeatureFetchClient client(makeClientConfig(
            {peerAt(proxy.port(), /*partitionIndex=*/1), peerAt(cluster.server2->port(), /*partitionIndex=*/2)}));
        client.submit(/*token=*/1, items);
        ASSERT_EQ(waitForCompletions(client, /*expectedCount=*/1).size(), 1U);
        CounterTotals counters(client);
        streamBytes = counters.get("tcp_feature_bytes_received");
    }
    ASSERT_GT(streamBytes, static_cast<int64_t>(kHandshakeAckFrameBytes));
    for (size_t splitAt = 1; splitAt < static_cast<size_t>(streamBytes); ++splitAt) {
        SCOPED_TRACE(splitAt);
        ReplyShapingProxy proxy(cluster.server1->port(), ReplyShapingProxy::Shape{/*splitAtByte=*/splitAt});
        FeatureFetchClient client(makeClientConfig(
            {peerAt(proxy.port(), /*partitionIndex=*/1), peerAt(cluster.server2->port(), /*partitionIndex=*/2)}));
        client.submit(/*token=*/1, items);
        const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
        ASSERT_EQ(completions.size(), 1U);
        expectMatchesReference(completions[0], items);
    }
}

TEST(FeatureFetchClientFraming, RowsGoStraightToTheOutputWhereverTheReplyIsSplit) {
    BigCluster cluster;
    // A reply of n 256-byte rows is 96 + 256 n bytes (a 32-byte entry per sub-request, then the rows): 128 rows are
    // exactly 32 KiB of rows, the size above which a read goes straight to its destination.
    for (const int64_t rowCount : {int64_t{1}, int64_t{50}, int64_t{128}, int64_t{129}, int64_t{300}}) {
        for (const uint64_t receiveChunkBytes : {uint64_t{4096}, uint64_t{1} << 20}) {
            const size_t replyBytes = 64 + 32 + static_cast<size_t>(256 * rowCount);
            for (const size_t relativeSplit : {size_t{1},
                                               kFrameHeaderBytes - 1,
                                               kFrameHeaderBytes + 1,
                                               kFrameHeaderBytes + 32,
                                               kFrameHeaderBytes + 33,
                                               kClientInputBufferBytes - 1,
                                               kClientInputBufferBytes,
                                               kClientInputBufferBytes + 1,
                                               replyBytes - 1}) {
                if (relativeSplit >= replyBytes) {
                    continue;
                }
                SCOPED_TRACE(rowCount);
                SCOPED_TRACE(receiveChunkBytes);
                SCOPED_TRACE(relativeSplit);
                ReplyShapingProxy proxy(
                    cluster.server1->port(),
                    ReplyShapingProxy::Shape{/*splitAtByte=*/kHandshakeAckFrameBytes + relativeSplit});
                FeatureFetchClientConfig config = cluster.config(proxy);
                config.receiveChunkBytes = receiveChunkBytes;
                FeatureFetchClient client(std::move(config));
                const std::vector<FeatureFetchItem> items = BigCluster::items(rowCount);
                client.submit(/*token=*/1, items);
                const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, /*expectedCount=*/1);
                ASSERT_EQ(completions.size(), 1U);
                expectMatchesReference(completions[0], items, BigCluster::whole());
            }
        }
    }
}

TEST(FeatureFetchClientFraming, ManyRepliesInOneReadAllComplete) {
    BigCluster cluster;
    ReplyShapingProxy proxy(cluster.server1->port(),
                            ReplyShapingProxy::Shape{/*splitAtByte=*/0, /*coalesceFor=*/std::chrono::milliseconds(30)});
    FeatureFetchClient client(cluster.config(proxy));
    constexpr uint64_t kFetchCount = 200;
    const std::vector<FeatureFetchItem> items = BigCluster::items(/*rowCount=*/3);
    for (uint64_t token = 0; token < kFetchCount; ++token) {
        client.submit(token, items);
    }
    const std::vector<FeatureFetchCompletion> completions = waitForCompletions(client, kFetchCount);
    ASSERT_EQ(completions.size(), kFetchCount);
    std::set<uint64_t> tokens;
    for (const FeatureFetchCompletion& completion : completions) {
        tokens.insert(completion.token);
        expectMatchesReference(completion, items, BigCluster::whole());
    }
    EXPECT_EQ(tokens.size(), kFetchCount);
}

TEST(FeatureFetchClientFraming, ShutdownWithBytesBufferedCompletesEveryFetchExactlyOnce) {
    BigCluster cluster;
    // The relay stops after the HANDSHAKE_ACK and 100 bytes of the replies: bytes are buffered, no fetch is complete.
    ReplyShapingProxy proxy(cluster.server1->port(),
                            ReplyShapingProxy::Shape{/*splitAtByte=*/0,
                                                     /*coalesceFor=*/std::chrono::milliseconds(0),
                                                     /*stallAtByte=*/kHandshakeAckFrameBytes + 100});
    FeatureFetchClient client(cluster.config(proxy));
    constexpr uint64_t kFetchCount = 6;
    for (uint64_t token = 0; token < kFetchCount; ++token) {
        client.submit(token, BigCluster::items(/*rowCount=*/10));
    }
    int64_t received = 0;
    ASSERT_TRUE(waitUntil(
        [&] {
            for (const auto& [name, delta] : client.takeCounters()) {
                if (name == "tcp_feature_bytes_received") {
                    received += delta;
                }
            }
            return received >= static_cast<int64_t>(kHandshakeAckFrameBytes);
        },
        kCompletionTimeout));
    std::this_thread::sleep_for(std::chrono::milliseconds(100)); // the stalled bytes have reached the client
    client.shutdown();
    proxy.release();
    std::map<uint64_t, int> completionsByToken;
    for (const FeatureFetchCompletion& completion : client.takeCompletions()) {
        ++completionsByToken[completion.token];
        ASSERT_TRUE(completion.errorMessage.has_value());
        EXPECT_EQ(*completion.errorMessage, "feature fetch client shut down");
    }
    EXPECT_EQ(completionsByToken.size(), kFetchCount);
    for (const auto& [token, count] : completionsByToken) {
        EXPECT_EQ(count, 1) << token;
    }
    EXPECT_EQ(client.numPendingFetches(), 0);
}

// ---- Gathered writes: request frames queued behind a write go out together. ----------------------------------------

TEST(FeatureFetchClientGatheredWrites, ManySmallRequestsQueuedBehindWritesAreAllDeliveredIntact) {
    Cluster cluster;
    FeatureFetchClientConfig config = makeClientConfig(cluster.peers());
    config.connectionsPerPeer = 1;
    FeatureFetchClient client(std::move(config));
    constexpr uint64_t kFetchCount = 3000;
    std::map<uint64_t, std::vector<FeatureFetchItem>> itemsByToken;
    for (uint64_t token = 0; token < kFetchCount; ++token) {
        const int64_t first = static_cast<int64_t>(token % 12);
        itemsByToken[token] = {makeItem(kNodeType, kAllStores, {first, (first + 1) % 12, (first + 5) % 12})};
        client.submit(token, itemsByToken[token]);
    }
    const std::vector<FeatureFetchCompletion> completions =
        waitForCompletions(client, kFetchCount, std::chrono::seconds(30));
    ASSERT_EQ(completions.size(), kFetchCount);
    for (const FeatureFetchCompletion& completion : completions) {
        expectMatchesReference(completion, itemsByToken.at(completion.token));
    }
    CounterTotals counters(client);
    int64_t bytesReceivedByServers = 0;
    for (NeighborFetchServer* server : {cluster.server1.get(), cluster.server2.get()}) {
        bytesReceivedByServers += server->takeCounters().at("bytes_received");
    }
    EXPECT_EQ(counters.get("tcp_feature_bytes_sent"), bytesReceivedByServers);
}
