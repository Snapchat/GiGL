#include "networking/feature_fetch_client.h"

#include <unistd.h>

#include <asio.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#include "features/feature_lookup.h"
#include "networking/fetch_client_base.h"
#include "networking/transport_util.h"

namespace gigl::networking {
namespace {

constexpr double kBytesPerMebibyte = 1048576.0;
constexpr uint64_t kBytesPerId = sizeof(int64_t);

double millisecondsBetween(SteadyClock::time_point start, SteadyClock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// One item of a fetch: its outputs and what is needed to place rows into them.
struct ItemState {
    int32_t featureTypeIndex = 0;
    FeatureStoreMask storeMask = FeatureStoreMask::None;
    int64_t idCount = 0;
    int64_t wireRowBytes = 0;
    std::array<torch::Tensor, kFeatureStoreCount> outputs; // [idCount, columns] per store of the mask, by storeIndex()
    std::array<uint8_t*, kFeatureStoreCount> outputData{}; // outputs[i].data_ptr(), nullptr when absent
    std::array<int64_t, kFeatureStoreCount> rowStrideBytes{}; // outputs[i].size(1) * element_size
};

// One submit. The calling thread fills it, then hands it to the IO thread through asio::post, which orders the two
// accesses. After the hand-off only the IO thread touches the fields below the marker.
struct FetchState : FetchCore {
    std::vector<ItemState> items;
    std::vector<std::string> typeKeys; // sorted, unique; for messages
    int64_t remoteRows = 0;
    int64_t localRows = 0;
    int64_t requests = 0;
    double issueMilliseconds = 0;
    double localMilliseconds = 0;
    SteadyClock::time_point submitEnd;
    // IO thread only from here down.
    int64_t pendingFrames = 0;
    std::map<int32_t, int64_t> pendingFramesByPartition;
    double replyBytes = 0;
    double copyMilliseconds = 0;
    bool receivedRemoteBytes = false;
    SteadyClock::time_point lastRemoteByteTime;
};

// One sub-request of a frame, as the reply must answer it.
struct SubRequestRecord {
    uint64_t subRequestId = 0;
    FeatureStoreMask storeMask = FeatureStoreMask::None;
    int32_t itemIndex = 0;
    int64_t wireRowBytes = 0;
    std::vector<int64_t> positions; // output row of each id, every one in [0, items[itemIndex].idCount)
};

// One request frame. Built by the calling thread, then owned by the IO thread (the connection's table, its write queue
// and its read state share it).
struct FrameRecord {
    uint64_t requestId = 0;
    std::shared_ptr<FetchState> fetch;
    int32_t partitionIndex = 0;
    int32_t connectionIndex = 0;
    std::vector<SubRequestRecord> subRequests;
    uint64_t expectedPayloadBytes = 0; // of the reply
    int64_t idCount = 0;
    std::shared_ptr<SendBuffer> bytes;
};

// The ids of one item that one remote partition owns.
struct RemoteGroup {
    int32_t partitionIndex;
    int32_t itemIndex;
    uint32_t featureTypeIndex;
    std::vector<int64_t> ids;
    std::vector<int64_t> positions;
};

// What a connection holds beyond the base's socket and write queue: its request frames and the state of the reply
// that is being read. IO thread only.
// NOLINTBEGIN(misc-non-private-member-variables-in-classes): the constructor makes this more than a plain struct
struct ReplyReader {
    explicit ReplyReader(asio::io_context& /*context*/) {}
    std::vector<std::shared_ptr<FrameRecord>> awaitingReady;           // frames waiting for HandshakeAck
    std::unordered_map<uint64_t, std::shared_ptr<FrameRecord>> frames; // sent or queued, not yet answered
    std::vector<uint8_t> subResponseTable;
    std::array<uint8_t, 8> paddingBytes{};
    std::unique_ptr<uint8_t[]> bounce;
    uint64_t bounceCapacity = 0;
    FrameHeader responseHeader{};
    uint64_t rowsPaddingBytes = 0;             // zero bytes after the rows of the reply being read, 0 to 7
    std::shared_ptr<FrameRecord> currentFrame; // the frame whose reply is being read
    size_t entryIndex = 0;                     // the sub-response whose rows are being read
    uint64_t rowOffset = 0;                    // rows of that sub-response already read
};
// NOLINTEND(misc-non-private-member-variables-in-classes)

std::vector<ServedFeatureType> servedTypesOf(const std::vector<LocalFeatureType>& featureTypes) {
    std::vector<ServedFeatureType> served;
    served.reserve(featureTypes.size());
    for (const LocalFeatureType& featureType : featureTypes) {
        served.push_back(featureType.served);
    }
    return served;
}

// How many more ids a frame that already holds `subRequestCount` sub-requests, `idCount` ids and `rowsBytes` reply row
// bytes can take in one more sub-request of `wireRowBytes`-wide rows, so that both the request and the reply payload
// stay within maxFrameBytes. 0 when not even one fits.
uint64_t idsThatFit(
    uint64_t subRequestCount, uint64_t idCount, uint64_t rowsBytes, uint64_t wireRowBytes, uint64_t maxFrameBytes) {
    const uint64_t requestUsed = kFeatureSubRequestEntryBytes * (subRequestCount + 1) + kBytesPerId * idCount;
    if (requestUsed > maxFrameBytes) {
        return 0;
    }
    const uint64_t byRequest = (maxFrameBytes - requestUsed) / kBytesPerId;
    const uint64_t responseFixed = kFeatureSubResponseEntryBytes * (subRequestCount + 1);
    if (responseFixed > maxFrameBytes) {
        return 0;
    }
    // The aligned row bytes must fit the rest, so the rows may take the rest rounded down to a multiple of 8.
    const uint64_t rowsBudget = (maxFrameBytes - responseFixed) & ~static_cast<uint64_t>(7);
    if (rowsBytes > rowsBudget) {
        return 0;
    }
    if (wireRowBytes == 0) {
        return byRequest;
    }
    return std::min(byRequest, (rowsBudget - rowsBytes) / wireRowBytes);
}

// The type's store that a mask bit names; the mask was checked against the type, so a missing store is an internal
// error.
const gigl::RegisteredFeatureColumns& storeOf(const ValidatedFeatureType& type, FeatureStore featureStore) {
    const std::optional<gigl::RegisteredFeatureColumns>& store = type.stores[storeIndex(featureStore)];
    if (!store.has_value()) {
        std::string message = "internal error: feature type '" + type.key + "' has no store ";
        message += storeName(featureStore);
        throw std::runtime_error(message);
    }
    return *store;
}

// Checks the config and validates its feature types; the one place the types are validated.
std::vector<ValidatedFeatureType> validatedTypesOf(const FeatureFetchClientConfig& config) {
    if (config.receiveChunkBytes < 1) {
        throw std::invalid_argument("FeatureFetchClient: receiveChunkBytes must be at least 1");
    }
    return validateFeatureTypes(servedTypesOf(config.featureTypes));
}

FetchClientBaseConfig baseConfigOf(const FeatureFetchClientConfig& config,
                                   const std::vector<ValidatedFeatureType>& validatedTypes) {
    FetchClientBaseConfig base;
    base.className = "FeatureFetchClient";
    base.fetchName = "feature fetch";
    base.counterPrefix = "tcp_feature_";
    base.connectionKind = ConnectionKind::Feature;
    base.schemaFingerprint = featureSchemaFingerprint(schemasOf(validatedTypes), config.numPartitions);
    base.partitionIndex = config.partitionIndex;
    base.numPartitions = config.numPartitions;
    base.peers = config.peers;
    base.requestTimeoutSeconds = config.requestTimeoutSeconds;
    base.maxFrameBytes = config.maxFrameBytes;
    base.connectionsPerPeer = config.connectionsPerPeer;
    base.testSubmitGate = config.testSubmitGate;
    return base;
}

} // namespace

class FeatureFetchClient::Impl final : public FetchClientBase<FeatureFetchCompletion, FetchState, ReplyReader> {
public:
    // The braces make the two arguments evaluate left to right: the types are validated before the config is moved.
    explicit Impl(FeatureFetchClientConfig config) : Impl{validatedTypesOf(config), std::move(config)} {}

    ~Impl() {
        shutdownQuietly();
    }

    void submit(uint64_t token, const std::vector<FeatureFetchItem>& items) {
        requireCreatorProcess("submit");
        validateSubmitArguments(items);
        const std::shared_ptr<FetchState> fetch = beginSubmit(token);
        const auto start = SteadyClock::now();
        std::vector<std::shared_ptr<FrameRecord>> frames;
        try {
            routeGatherAndPlan(fetch, items, frames);
        } catch (const std::exception& exception) {
            publish(FeatureFetchCompletion{token,
                                           describeFailure(*fetch, /*partitions=*/{}, exception.what()),
                                           /*rowsByItem=*/{},
                                           /*stats=*/{}});
            return;
        }
        if (frames.empty()) {
            fetch->issueMilliseconds = std::max(0.0, millisecondsSince(start) - fetch->localMilliseconds);
            publish(buildCompletion(*fetch));
            return;
        }
        fetch->submitEnd = SteadyClock::now();
        fetch->issueMilliseconds =
            std::max(0.0, millisecondsBetween(start, fetch->submitEnd) - fetch->localMilliseconds);
        handOff(fetch, {[this, fetch, frames] { onSubmitted(fetch, frames); }});
    }

    std::map<std::string, int64_t> takeCounters() {
        return takeBaseCounters();
    }

private:
    Impl(std::vector<ValidatedFeatureType> validatedTypes, FeatureFetchClientConfig config)
        : FetchClientBase(baseConfigOf(config, validatedTypes)),
          _config(std::move(config)),
          _validatedTypes(std::move(validatedTypes)) {
        startIoThread(); // last: nothing after this may throw
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Caller-thread side of submit.
    // ---------------------------------------------------------------------------------------------------------------

    void validateSubmitArguments(const std::vector<FeatureFetchItem>& items) const {
        for (const FeatureFetchItem& item : items) {
            if (item.featureTypeIndex < 0 || static_cast<size_t>(item.featureTypeIndex) >= _validatedTypes.size()) {
                throw std::invalid_argument("submit: feature type index " + std::to_string(item.featureTypeIndex) +
                                            " is out of range");
            }
            if (!item.ids.defined() || item.ids.scalar_type() != torch::kLong || item.ids.dim() != 1 ||
                !item.ids.device().is_cpu()) {
                throw std::invalid_argument("submit: ids must be a 1-D int64 CPU tensor");
            }
            // Throws std::invalid_argument for an empty mask, an unknown bit or a bit whose store is absent.
            static_cast<void>(
                wireRowBytes(_validatedTypes[static_cast<size_t>(item.featureTypeIndex)], item.storeMask));
        }
    }

    // The checks that make a gatherFeatureColumns call safe, which does not check its destination: every destination
    // row is in [0, rows), the stride holds the whole store row (byteOffset 0 here, since the destination starts at the
    // store's own output), and rows * stride fits the output's bytes, with overflow-checked arithmetic.
    static void checkGatherBounds(const gigl::RegisteredFeatureColumns& columns,
                                  const ItemState& item,
                                  FeatureStore featureStore,
                                  const std::vector<int64_t>& ids,
                                  const std::vector<int64_t>& positions) {
        const int64_t stride = item.rowStrideBytes[storeIndex(featureStore)];
        if (stride < columns.rowBytes) {
            throw std::runtime_error("internal error: the output row is narrower than the store row");
        }
        int64_t totalBytes = 0;
        if (__builtin_mul_overflow(item.idCount, stride, &totalBytes) ||
            totalBytes > static_cast<int64_t>(item.outputs[storeIndex(featureStore)].nbytes())) {
            throw std::runtime_error("internal error: the output is smaller than rows x stride");
        }
        if (ids.size() != positions.size()) {
            throw std::runtime_error("internal error: ids and positions differ in length");
        }
        for (const int64_t position : positions) {
            if (position < 0 || position >= item.idCount) {
                throw std::runtime_error("internal error: an output row is out of range");
            }
        }
    }

    // Allocates the outputs of every item, routes and gathers the own partition's rows, and plans the request frames of
    // the remote groups. Throws on any failure; the caller completes the fetch with an error.
    void routeGatherAndPlan(const std::shared_ptr<FetchState>& fetchPointer,
                            const std::vector<FeatureFetchItem>& items,
                            std::vector<std::shared_ptr<FrameRecord>>& frames) {
        FetchState& fetch = *fetchPointer;
        std::set<std::string> typeKeys;
        for (const FeatureFetchItem& item : items) {
            typeKeys.insert(_validatedTypes[static_cast<size_t>(item.featureTypeIndex)].key);
        }
        fetch.typeKeys.assign(typeKeys.begin(), typeKeys.end());
        std::vector<RemoteGroup> remoteGroups;
        fetch.items.reserve(items.size());
        for (size_t itemIndex = 0; itemIndex < items.size(); ++itemIndex) {
            const FeatureFetchItem& item = items[itemIndex];
            const auto typeIndex = static_cast<size_t>(item.featureTypeIndex);
            const ValidatedFeatureType& type = _validatedTypes[typeIndex];
            const torch::Tensor contiguousIds = item.ids.contiguous();
            const int64_t idCount = contiguousIds.numel();
            ItemState state;
            state.featureTypeIndex = item.featureTypeIndex;
            state.storeMask = item.storeMask;
            state.idCount = idCount;
            state.wireRowBytes = wireRowBytes(type, item.storeMask);
            for (const FeatureStore featureStore : kFeatureStores) {
                if (!hasStore(item.storeMask, storeMaskOf(featureStore))) {
                    continue;
                }
                const size_t slot = storeIndex(featureStore);
                const gigl::RegisteredFeatureColumns& columns = storeOf(type, featureStore);
                state.outputs[slot] =
                    torch::empty({idCount, type.columns[slot]}, torch::TensorOptions().dtype(type.scalarTypes[slot]));
                state.outputData[slot] = static_cast<uint8_t*>(state.outputs[slot].data_ptr());
                state.rowStrideBytes[slot] = columns.rowBytes;
            }
            fetch.items.push_back(std::move(state));
            ItemState& itemState = fetch.items.back();

            std::vector<RoutedIds> routed;
            try {
                routed = routeByPartition(contiguousIds,
                                          _config.featureTypes[typeIndex].partitionBook,
                                          _config.partitionIndex,
                                          _config.numPartitions);
            } catch (const std::out_of_range& exception) {
                throw std::runtime_error("feature type '" + type.key + "': " + exception.what());
            }
            for (RoutedIds& group : routed) {
                const auto groupRows = static_cast<int64_t>(group.ids.size());
                if (group.partitionIndex == _config.partitionIndex) {
                    fetch.localRows += groupRows;
                    gatherLocalRows(type, group, itemState, fetch);
                } else {
                    fetch.remoteRows += groupRows;
                    ++fetch.requests;
                    remoteGroups.push_back(RemoteGroup{group.partitionIndex,
                                                       static_cast<int32_t>(itemIndex),
                                                       static_cast<uint32_t>(item.featureTypeIndex),
                                                       std::move(group.ids),
                                                       std::move(group.positions)});
                }
            }
        }
        planFrames(fetchPointer, remoteGroups, frames);
    }

    // The own partition's rows of one item, gathered straight into the item's outputs at their input positions.
    static void gatherLocalRows(const ValidatedFeatureType& type,
                                const RoutedIds& group,
                                ItemState& item,
                                FetchState& fetch) {
        const auto start = SteadyClock::now();
        for (const FeatureStore featureStore : kFeatureStores) {
            if (!hasStore(item.storeMask, storeMaskOf(featureStore))) {
                continue;
            }
            const gigl::RegisteredFeatureColumns& columns = storeOf(type, featureStore);
            checkGatherBounds(columns, item, featureStore, group.ids, group.positions);
            gigl::gatherFeatureColumns(columns,
                                       group.ids.data(),
                                       static_cast<int64_t>(group.ids.size()),
                                       group.positions.data(),
                                       item.outputData[storeIndex(featureStore)],
                                       item.rowStrideBytes[storeIndex(featureStore)]);
        }
        fetch.localMilliseconds += millisecondsSince(start);
    }

    // Splits the remote groups of each peer into request frames such that every request frame and every reply frame has
    // payloadBytes <= maxFrameBytes, and encodes them. Frame k of the fetch to a peer goes on connection
    // (token + k) % connectionsPerPeer.
    void planFrames(const std::shared_ptr<FetchState>& fetchPointer,
                    const std::vector<RemoteGroup>& remoteGroups,
                    std::vector<std::shared_ptr<FrameRecord>>& frames) {
        FetchState& fetch = *fetchPointer;
        for (int32_t partitionIndex = 0; partitionIndex < _config.numPartitions; ++partitionIndex) {
            if (partitionIndex == _config.partitionIndex) {
                continue;
            }
            int64_t frameCount = 0; // frames of this fetch planned for this peer so far
            std::vector<FeatureSubRequest> requests;
            std::vector<SubRequestRecord> records;
            uint64_t idCount = 0;
            uint64_t rowsBytes = 0;
            const auto flush = [&] {
                if (requests.empty()) {
                    return;
                }
                auto frame = std::make_shared<FrameRecord>();
                frame->requestId = _nextId.fetch_add(1);
                frame->fetch = fetchPointer;
                frame->partitionIndex = partitionIndex;
                const int64_t frameNumber = frameCount++;
                frame->connectionIndex = static_cast<int32_t>((fetch.token + static_cast<uint64_t>(frameNumber)) %
                                                              static_cast<uint64_t>(_config.connectionsPerPeer));
                frame->expectedPayloadBytes = featureResponseFrameBytes(requests.size(), rowsBytes) - kFrameHeaderBytes;
                frame->idCount = static_cast<int64_t>(idCount);
                frame->subRequests = std::move(records);
                std::vector<uint8_t> encoded = encodeFeatureRequest(frame->requestId, requests);
                if (encoded.size() - kFrameHeaderBytes > _config.maxFrameBytes) {
                    throw std::runtime_error("internal error: a request frame exceeds maxFrameBytes");
                }
                frame->bytes = std::make_shared<SendBuffer>(std::move(encoded));
                frames.push_back(std::move(frame));
                requests.clear();
                records.clear();
                idCount = 0;
                rowsBytes = 0;
            };
            for (const RemoteGroup& group : remoteGroups) {
                if (group.partitionIndex != partitionIndex) {
                    continue;
                }
                const ItemState& item = fetch.items[static_cast<size_t>(group.itemIndex)];
                const auto wireRow = static_cast<uint64_t>(item.wireRowBytes);
                const uint64_t totalIds = group.ids.size();
                uint64_t offset = 0;
                while (offset < totalIds) {
                    uint64_t take = 0;
                    if (requests.size() < kMaxFeatureSubRequestsPerFrame) {
                        take = idsThatFit(requests.size(), idCount, rowsBytes, wireRow, _config.maxFrameBytes);
                    }
                    if (take == 0) {
                        if (requests.empty()) {
                            throw std::runtime_error(
                                "a single row of " + std::to_string(item.wireRowBytes) + " bytes needs a frame of " +
                                std::to_string(kFeatureSubResponseEntryBytes + alignEight(wireRow)) +
                                " payload bytes, over maxFrameBytes " + std::to_string(_config.maxFrameBytes) +
                                "; raise GIGL_NATIVE_FETCH_MAX_FRAME_BYTES (it must be the same on every node)");
                        }
                        flush();
                        continue;
                    }
                    take = std::min(take, totalIds - offset);
                    const uint64_t subRequestId = _nextId.fetch_add(1);
                    FeatureSubRequest request{
                        subRequestId,
                        static_cast<uint32_t>(item.featureTypeIndex),
                        item.storeMask,
                        std::vector<int64_t>(group.ids.begin() + static_cast<int64_t>(offset),
                                             group.ids.begin() + static_cast<int64_t>(offset + take))};
                    SubRequestRecord record;
                    record.subRequestId = subRequestId;
                    record.storeMask = item.storeMask;
                    record.itemIndex = group.itemIndex;
                    record.wireRowBytes = item.wireRowBytes;
                    record.positions.assign(group.positions.begin() + static_cast<int64_t>(offset),
                                            group.positions.begin() + static_cast<int64_t>(offset + take));
                    requests.push_back(std::move(request));
                    records.push_back(std::move(record));
                    idCount += take;
                    rowsBytes += take * wireRow;
                    offset += take;
                }
            }
            flush();
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Completions. publish() may run on a caller thread or the IO thread.
    // ---------------------------------------------------------------------------------------------------------------

    // Moves the outputs into a successful completion. Only called once, after the last row has been placed.
    static FeatureFetchCompletion buildCompletion(FetchState& fetch) {
        FeatureFetchCompletion completion{fetch.token, /*errorMessage=*/std::nullopt, /*rowsByItem=*/{}, /*stats=*/{}};
        completion.rowsByItem.reserve(fetch.items.size());
        for (ItemState& item : fetch.items) {
            FeatureRowsOutput output;
            if (hasStore(item.storeMask, FeatureStoreMask::NodeLabels)) {
                output.nodeLabels = std::move(item.outputs[storeIndex(FeatureStore::NodeLabels)]);
            }
            if (hasStore(item.storeMask, FeatureStoreMask::Raw)) {
                output.raw = std::move(item.outputs[storeIndex(FeatureStore::Raw)]);
            }
            if (hasStore(item.storeMask, FeatureStoreMask::Packed)) {
                output.packed = std::move(item.outputs[storeIndex(FeatureStore::Packed)]);
            }
            completion.rowsByItem.push_back(std::move(output));
        }
        double waitMilliseconds = 0;
        if (fetch.receivedRemoteBytes) {
            waitMilliseconds = std::max(0.0, millisecondsBetween(fetch.submitEnd, fetch.lastRemoteByteTime));
        }
        completion.stats = {{"feat_issue_ms", fetch.issueMilliseconds},
                            {"feat_local_ms", fetch.localMilliseconds},
                            {"feat_wait_ms", waitMilliseconds},
                            {"feat_copy_ms", fetch.copyMilliseconds},
                            {"feat_remote_rows", static_cast<double>(fetch.remoteRows)},
                            {"feat_local_rows", static_cast<double>(fetch.localRows)},
                            {"feat_reply_mb", fetch.replyBytes / kBytesPerMebibyte},
                            {"feat_requests", static_cast<double>(fetch.requests)}};
        return completion;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // From here on: IO thread only.
    // ---------------------------------------------------------------------------------------------------------------

    void onSubmitted(const std::shared_ptr<FetchState>& fetch,
                     const std::vector<std::shared_ptr<FrameRecord>>& frames) {
        for (const std::shared_ptr<FrameRecord>& frame : frames) {
            const Peer& peer = peerOf(frame->partitionIndex);
            if (peer.failed) {
                failFetch(
                    fetch,
                    describeFailure(*fetch, {frame->partitionIndex}, "the peer is unavailable: " + peer.failureReason));
                return;
            }
        }
        for (const std::shared_ptr<FrameRecord>& frame : frames) {
            Connection& connection =
                *peerOf(frame->partitionIndex).connections[static_cast<size_t>(frame->connectionIndex)];
            connection.data.frames[frame->requestId] = frame;
            ++fetch->pendingFrames;
            ++fetch->pendingFramesByPartition[frame->partitionIndex];
            if (connection.state == ConnectionState::Ready) {
                sendFrame(connection, *frame);
            } else {
                connection.data.awaitingReady.push_back(frame);
                ensureConnecting(connection);
            }
        }
    }

    void sendFrame(Connection& connection, const FrameRecord& frame) {
        send(connection, frame.bytes, static_cast<int64_t>(frame.subRequests.size()), frame.idCount);
    }

    void onConnectionReady(Connection& connection) override {
        if (connection.serverMaxFrameBytes < _config.maxFrameBytes) {
            failPeer(*connection.peer,
                     "the peer's maxFrameBytes " + std::to_string(connection.serverMaxFrameBytes) +
                         " is below this client's " + std::to_string(_config.maxFrameBytes) +
                         "; GIGL_NATIVE_FETCH_MAX_FRAME_BYTES must be the same on every node");
            return;
        }
        std::vector<std::shared_ptr<FrameRecord>> awaiting;
        awaiting.swap(connection.data.awaitingReady);
        for (const std::shared_ptr<FrameRecord>& frame : awaiting) {
            if (frame->fetch->finished) {
                connection.data.frames.erase(frame->requestId); // its fetch failed while the peer connected: never sent
                continue;
            }
            sendFrame(connection, *frame);
        }
    }

    // A lookup failure answers one whole request frame and fails only its fetch.
    void onLookupFailed(Connection& connection, uint64_t requestId, std::string_view cause) override {
        const auto frameIt = connection.data.frames.find(requestId);
        if (frameIt == connection.data.frames.end()) {
            protocolError(connection, "an ERROR for request " + std::to_string(requestId) + " that is not pending");
            return;
        }
        const std::shared_ptr<FrameRecord> frame = frameIt->second;
        connection.data.frames.erase(frameIt);
        failFetch(frame->fetch, describeFailure(*frame->fetch, {frame->partitionIndex}, cause));
    }

    void onReplyHeader(Connection& connection, const FrameHeader& header) override {
        if (header.messageType != MessageType::FeatureResponse) {
            protocolError(connection,
                          "unexpected message type " + std::to_string(static_cast<unsigned>(header.messageType)));
            return;
        }
        onResponseHeader(connection, header);
    }

    // ---- Receiving a reply ----------------------------------------------------------------------------------------
    // Everything in a reply is checked against the request frame it answers before it is used: first the header's
    // request id, entry count and payload size, then the sub-response table entry by entry, and only then
    // are rows read, in whole-row chunks, through the bounce buffer. No size, loop bound or pointer comes from the
    // reply before its check.

    void onResponseHeader(Connection& connection, const FrameHeader& header) {
        const auto frameIt = connection.data.frames.find(header.requestId);
        if (frameIt == connection.data.frames.end() || connection.state != ConnectionState::Ready) {
            protocolError(connection,
                          "a reply to request " + std::to_string(header.requestId) + " that is not pending");
            return;
        }
        const std::shared_ptr<FrameRecord> frame = frameIt->second;
        if (header.payloadBytes != frame->expectedPayloadBytes) {
            protocolError(connection,
                          "the reply has " + std::to_string(header.payloadBytes) +
                              " payload bytes, the request needs " + std::to_string(frame->expectedPayloadBytes));
            return;
        }
        connection.data.currentFrame = frame;
        connection.data.responseHeader = header;
        // The payload size is the expected reply's, which holds one 32-byte entry per sub-request, so the table fits in
        // it.
        if (header.entryCount != frame->subRequests.size()) {
            protocolError(connection, "the reply answers a different number of sub-requests");
            return;
        }
        frame->fetch->replyBytes += static_cast<double>(header.payloadBytes);
        connection.data.subResponseTable.resize(kFeatureSubResponseEntryBytes * frame->subRequests.size());
        readExactly(connection,
                    connection.data.subResponseTable.data(),
                    connection.data.subResponseTable.size(),
                    [this, &connection] { onSubResponseTable(connection); });
    }

    void onSubResponseTable(Connection& connection) {
        const FrameRecord& frame = *connection.data.currentFrame;
        std::vector<FeatureSubResponse> entries;
        uint64_t rowsBytes = 0;
        const DecodeResult result = decodeFeatureSubResponseTable(connection.data.responseHeader,
                                                                  connection.data.subResponseTable.data(),
                                                                  connection.data.subResponseTable.size(),
                                                                  entries,
                                                                  rowsBytes);
        if (result.status != DecodeStatus::Ok) {
            protocolError(connection, result.errorMessage);
            return;
        }
        for (size_t index = 0; index < entries.size(); ++index) {
            const FeatureSubResponse& entry = entries[index];
            const SubRequestRecord& record = frame.subRequests[index];
            if (entry.subRequestId != record.subRequestId || entry.status != 0 || entry.storeMask != record.storeMask ||
                entry.rowCount != record.positions.size() ||
                entry.rowBytes != static_cast<uint64_t>(record.wireRowBytes)) {
                protocolError(connection,
                              "sub-response " + std::to_string(index) + " does not match its sub-request " +
                                  std::to_string(record.subRequestId));
                return;
            }
        }
        FetchState& fetch = *frame.fetch;
        if (!fetch.finished) {
            fetch.receivedRemoteBytes = true;
            fetch.lastRemoteByteTime = SteadyClock::now();
        }
        connection.data.rowsPaddingBytes =
            connection.data.responseHeader.payloadBytes - connection.data.subResponseTable.size() - rowsBytes;
        connection.data.entryIndex = 0;
        connection.data.rowOffset = 0;
        readNextRows(connection);
    }

    // Reads the next whole-row chunk of the next sub-response with rows, or the padding when all rows are in.
    void readNextRows(Connection& connection) {
        const FrameRecord& frame = *connection.data.currentFrame;
        while (connection.data.entryIndex < frame.subRequests.size()) {
            const SubRequestRecord& record = frame.subRequests[connection.data.entryIndex];
            if (record.wireRowBytes != 0 && connection.data.rowOffset < record.positions.size()) {
                break;
            }
            ++connection.data.entryIndex;
            connection.data.rowOffset = 0;
        }
        if (connection.data.entryIndex == frame.subRequests.size()) {
            readPadding(connection);
            return;
        }
        const SubRequestRecord& record = frame.subRequests[connection.data.entryIndex];
        const auto rowBytes = static_cast<uint64_t>(record.wireRowBytes);
        const uint64_t chunkRows = std::max<uint64_t>(1, _config.receiveChunkBytes / rowBytes);
        const uint64_t rows = std::min<uint64_t>(record.positions.size() - connection.data.rowOffset, chunkRows);
        ensureBounce(connection, std::max(_config.receiveChunkBytes, rowBytes));
        readExactly(connection, connection.data.bounce.get(), rows * rowBytes, [this, &connection, rows] {
            onRowsChunk(connection, rows);
        });
    }

    static void ensureBounce(Connection& connection, uint64_t capacity) {
        if (connection.data.bounceCapacity < capacity) {
            connection.data.bounce = std::make_unique<uint8_t[]>(capacity);
            connection.data.bounceCapacity = capacity;
        }
    }

    void onRowsChunk(Connection& connection, uint64_t rows) {
        const FrameRecord& frame = *connection.data.currentFrame;
        FetchState& fetch = *frame.fetch;
        if (!fetch.finished) {
            // A fetch that is already failed has its rows read and dropped; it is never written to.
            if (!copyRows(frame, rows, connection, fetch)) {
                return;
            }
            fetch.lastRemoteByteTime = SteadyClock::now();
        }
        connection.data.rowOffset += rows;
        readNextRows(connection);
    }

    // Copies `rows` rows of the bounce buffer, starting at the current row of the current sub-response, to the stores'
    // outputs at the rows' input positions. Every position was checked against the output when the frame was planned
    // (routeGatherAndPlan: positions come from routeByPartition, in [0, idCount)); it is checked again here, so that
    // no write can leave an output, and the strides were set from the stores' row widths, whose sum is the validated
    // wire row width of the reply.
    bool copyRows(const FrameRecord& frame, uint64_t rows, Connection& connection, FetchState& fetch) {
        const SubRequestRecord& record = frame.subRequests[connection.data.entryIndex];
        const ItemState& item = fetch.items[static_cast<size_t>(record.itemIndex)];
        struct Piece {
            uint8_t* output;
            uint64_t stride;
            uint64_t wireOffset;
        };
        std::array<Piece, kFeatureStoreCount> pieces{};
        size_t pieceCount = 0;
        uint64_t wireOffset = 0;
        for (const FeatureStore featureStore : kFeatureStores) {
            if (!hasStore(record.storeMask, storeMaskOf(featureStore))) {
                continue;
            }
            const size_t slot = storeIndex(featureStore);
            const auto stride = static_cast<uint64_t>(item.rowStrideBytes[slot]);
            pieces[pieceCount++] = Piece{item.outputData[slot], stride, wireOffset};
            wireOffset += stride;
        }
        if (wireOffset != static_cast<uint64_t>(record.wireRowBytes)) {
            protocolError(connection, "internal error: the stores' widths differ from the reply's row width");
            return false;
        }
        const auto idCount = static_cast<uint64_t>(item.idCount);
        const uint8_t* source = connection.data.bounce.get();
        const auto start = SteadyClock::now();
        for (uint64_t row = 0; row < rows; ++row) {
            const int64_t position = record.positions[connection.data.rowOffset + row];
            if (position < 0 || static_cast<uint64_t>(position) >= idCount) {
                protocolError(connection, "internal error: an output row is out of range");
                return false;
            }
            for (size_t pieceIndex = 0; pieceIndex < pieceCount; ++pieceIndex) {
                const Piece& piece = pieces[pieceIndex];
                std::memcpy(piece.output + static_cast<uint64_t>(position) * piece.stride,
                            source + row * wireOffset + piece.wireOffset,
                            piece.stride);
            }
        }
        fetch.copyMilliseconds += millisecondsSince(start);
        return true;
    }

    void readPadding(Connection& connection) {
        const uint64_t paddingBytes = connection.data.rowsPaddingBytes;
        if (paddingBytes == 0) {
            finishFrame(connection);
            return;
        }
        readExactly(connection, connection.data.paddingBytes.data(), paddingBytes, [this, &connection, paddingBytes] {
            for (uint64_t index = 0; index < paddingBytes; ++index) {
                if (connection.data.paddingBytes[index] != 0) {
                    protocolError(connection, "alignment padding is not zero");
                    return;
                }
            }
            finishFrame(connection);
        });
    }

    void finishFrame(Connection& connection) {
        const std::shared_ptr<FrameRecord> frame = std::move(connection.data.currentFrame);
        connection.data.currentFrame.reset();
        connection.data.frames.erase(frame->requestId);
        if (connection.data.bounceCapacity > _config.receiveChunkBytes) {
            connection.data.bounce.reset(); // a row wider than the chunk size grew it; do not keep that
            connection.data.bounceCapacity = 0;
        }
        const std::shared_ptr<FetchState>& fetch = frame->fetch;
        if (!fetch->finished) {
            const auto pendingIt = fetch->pendingFramesByPartition.find(frame->partitionIndex);
            if (pendingIt != fetch->pendingFramesByPartition.end() && --pendingIt->second == 0) {
                fetch->pendingFramesByPartition.erase(pendingIt);
            }
            if (--fetch->pendingFrames == 0) {
                completeFetch(fetch, buildCompletion(*fetch));
            }
        }
        readHeader(connection);
    }

    // ---- Failure ----------------------------------------------------------------------------------------------

    void onPeerFailed(Peer& peer, std::string_view reason) override {
        std::vector<std::shared_ptr<FetchState>> affected;
        for (const std::unique_ptr<Connection>& connection : peer.connections) {
            for (const auto& entry : connection->data.frames) {
                affected.push_back(entry.second->fetch);
            }
            connection->data.frames.clear();
            connection->data.awaitingReady.clear();
            connection->data.currentFrame.reset();
        }
        for (const std::shared_ptr<FetchState>& fetch : affected) {
            failFetch(fetch, describeFailure(*fetch, {peer.address.partitionIndex}, reason));
        }
    }

    // The output tensors are released as soon as a fetch fails: every write into them (onRowsChunk, copyRows) and
    // every read of them (finishFrame's buildCompletion) is guarded by !finished, so a late reply is drained into the
    // bounce buffer and never needs them. The fetch's frames stay in their connections' tables until their replies
    // are read and dropped.
    void onFetchFailed(FetchState& fetch) override {
        for (ItemState& item : fetch.items) {
            item.outputs = {};
            item.outputData = {};
        }
    }

    std::string describeTimeout(const FetchState& fetch, std::string_view cause) override {
        std::set<int32_t> partitions;
        for (const auto& entry : fetch.pendingFramesByPartition) {
            partitions.insert(entry.first);
        }
        return describeFailure(fetch, partitions, cause);
    }

    // "feature fetch failed: partition 2 (host:port), feature types [a, b]: <cause>"
    std::string describeFailure(const FetchState& fetch,
                                const std::set<int32_t>& partitions,
                                std::string_view cause) const {
        std::string message = "feature fetch failed: ";
        if (!partitions.empty()) {
            message += describePartitions(partitions) + ", ";
        }
        message += "feature types [";
        bool first = true;
        for (const std::string& key : fetch.typeKeys) {
            message += (first ? "" : ", ") + key;
            first = false;
        }
        message += "]: ";
        message += cause;
        return message;
    }

    // Immutable after construction.
    const FeatureFetchClientConfig _config;
    const std::vector<ValidatedFeatureType> _validatedTypes;
    std::atomic<uint64_t> _nextId{1}; // request and sub-request ids; taken by caller threads
};

FeatureFetchClient::FeatureFetchClient(FeatureFetchClientConfig config)
    : _impl(std::make_unique<Impl>(std::move(config))) {}

FeatureFetchClient::~FeatureFetchClient() {
    if (_impl == nullptr) {
        return;
    }
    if (::getpid() != _impl->creatorProcessId()) {
        // A forked child owns copies of the client's memory but not its IO thread. Joining would hang, and destroying
        // a joinable std::thread would terminate, so leak the whole object.
        static_cast<void>(_impl.release());
    }
    // In the creating process the Impl destructor shuts down and joins.
}

void FeatureFetchClient::submit(uint64_t token, const std::vector<FeatureFetchItem>& items) {
    _impl->submit(token, items);
}

int FeatureFetchClient::completionFileDescriptor() const {
    return _impl->completionFileDescriptor();
}

std::vector<FeatureFetchCompletion> FeatureFetchClient::takeCompletions() {
    return _impl->takeCompletions();
}

void FeatureFetchClient::shutdown() {
    _impl->shutdown();
}

int64_t FeatureFetchClient::numPendingFetches() const {
    return _impl->numPendingFetches();
}

std::map<std::string, int64_t> FeatureFetchClient::takeCounters() {
    return _impl->takeCounters();
}

} // namespace gigl::networking
