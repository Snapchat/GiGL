#include "sampling/transport/neighbor_fetch_client.h"

#include <algorithm>
#include <cstring>
#include <set>
#include <stdexcept>
#include <unordered_map>

#include "sampling/neighbor_lookup.h"
#include "sampling/transport/fetch_client_base.h"

namespace gigl::transport {

void SubmitGate::open() {
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _isOpen = true;
    }
    _opened.notify_all();
}

bool SubmitGate::isWaiting() const {
    const std::lock_guard<std::mutex> lock(_mutex);
    return _waiterCount > 0;
}

void SubmitGate::waitUntilOpen() {
    std::unique_lock<std::mutex> lock(_mutex);
    ++_waiterCount;
    _opened.wait(lock, [this] { return _isOpen; });
    --_waiterCount;
}

namespace {

using IdsByEdgeTypeIndex = std::vector<std::pair<int32_t, torch::Tensor>>;

constexpr double kAdaptiveWindowMicrosecondsPerFetch = 3.125;
constexpr double kAdaptiveWindowMinimumMicroseconds = 50;
constexpr double kAdaptiveWindowMaximumMicroseconds = 200;
// The wire size of a request frame is the 32-byte header, two 16-byte section entries, then a 40-byte table entry per
// sub-request and 8 bytes per id. The frame is packed against this estimate and its real size is checked after
// encoding, so the slack only has to be nonzero.
constexpr uint64_t kRequestFrameFixedBytes = kFrameHeaderBytes + 2 * kSectionEntryBytes + 64;
constexpr uint64_t kSubRequestTableEntryBytes = 40;
constexpr uint64_t kBytesPerId = sizeof(int64_t);
constexpr size_t kDiscardChunkBytes = 64 * 1024;
constexpr size_t kKeptPayloadCapacityBytes = 1 << 20;
// 2**20, the unit of the RPC path's nbr_reply_mb (base_sampler.py), so equal bytes give equal numbers on both
// transports.
constexpr double kBytesPerMegabyte = 1048576.0;

const int64_t kNonNullSentinel = 0;

// stitchRows rejects a null edgeIds pointer, and an empty vector or tensor may have a null data pointer.
const int64_t* nonNull(const int64_t* pointer) {
    return pointer != nullptr ? pointer : &kNonNullSentinel;
}

double millisecondsSince(SteadyClock::time_point start) {
    return std::chrono::duration<double, std::milli>(SteadyClock::now() - start).count();
}

// The rows one partition answers for a slice of one edge type's ids, in the order of `positions`.
// The local partial holds the tensors lookupNeighbors returned; a remote partial holds the vectors decoded from the
// reply.
struct PartialRows {
    std::vector<int64_t> positions;
    bool isLocal = false;
    torch::Tensor localCounts;
    torch::Tensor localNeighbors;
    std::optional<torch::Tensor> localEdgeIds;
    std::vector<int64_t> counts;
    std::vector<int64_t> neighbors;
    std::vector<int64_t> edgeIds;
};

PartialRowsView makeView(const PartialRows& partial, bool withEdge) {
    const auto numIds = static_cast<int64_t>(partial.positions.size());
    if (partial.isLocal) {
        const int64_t* edgeIds = nullptr;
        if (withEdge && partial.localEdgeIds.has_value()) {
            edgeIds = nonNull(partial.localEdgeIds->data_ptr<int64_t>());
        }
        return PartialRowsView{nonNull(partial.positions.data()),
                               numIds,
                               nonNull(partial.localCounts.data_ptr<int64_t>()),
                               nonNull(partial.localNeighbors.data_ptr<int64_t>()),
                               partial.localNeighbors.numel(),
                               edgeIds};
    }
    const int64_t* edgeIds = nullptr;
    if (withEdge) {
        edgeIds = nonNull(partial.edgeIds.data());
    }
    return PartialRowsView{nonNull(partial.positions.data()),
                           numIds,
                           nonNull(partial.counts.data()),
                           nonNull(partial.neighbors.data()),
                           static_cast<int64_t>(partial.neighbors.size()),
                           edgeIds};
}

struct EdgeTypeSlot {
    int32_t edgeTypeIndex;
    int64_t totalIds;
    std::vector<PartialRows> partials;
};

// One submit. The submitting thread fills it, then hands it to the IO thread, which is the only one to touch it after.
struct FetchState : FetchCore {
    int64_t requestedNeighborsPerId = 0;
    std::vector<EdgeTypeSlot> slots;
    int64_t remotePartitionCount = 0;
    double issueMilliseconds = 0;
    double localMilliseconds = 0;
    // The fields below are touched by the IO thread only.
    int64_t pendingSubRequests = 0;
    std::set<std::pair<int32_t, size_t>> pendingPartitionAndSlot;
    bool setUp = false; // onSubmitted has run; counted in _fetchesSetUp until the fetch finishes
    std::vector<std::pair<int32_t, uint64_t>> subRequestKeys; // (partition, sub-request id)
    double replyBytes = 0;
};

// The ids of one edge type that one remote partition owns.
struct RemoteGroup {
    int32_t partitionIndex;
    size_t slotIndex;
    size_t partialIndex;
    uint32_t edgeTypeId;
    std::vector<int64_t> ids;
};

struct QueuedSubRequest {
    NeighborSubRequest request;
    std::shared_ptr<FetchState> fetch;
    uint64_t submitSequence;
    SteadyClock::time_point queuedAt;
};

struct PendingSubRequest {
    std::shared_ptr<FetchState> fetch;
    size_t slotIndex;
    size_t partialIndex;
    size_t numIds;
    uint64_t frameRequestId; // 0 while the sub-request waits in the merger
};

struct FrameInFlight {
    std::vector<uint64_t> subRequestIds;
    size_t liveSubRequests;
};

// The merger and the request tables of the one connection to a peer. IO thread only.
// NOLINTBEGIN(misc-non-private-member-variables-in-classes): the constructor makes this more than a plain struct
struct Merger {
    explicit Merger(asio::io_context& context) : timer(context) {}
    asio::steady_timer timer;
    uint64_t timerGeneration = 0;
    uint64_t nextRequestId = 1;
    std::vector<QueuedSubRequest> queue;
    uint64_t queuedIdBytes = 0;
    bool flushPending = false;
    std::unordered_map<uint64_t, PendingSubRequest> pendingSubRequests;
    std::unordered_map<uint64_t, FrameInFlight> framesInFlight;
    std::vector<uint8_t> payload;
    std::vector<uint8_t> discardBuffer;
};
// NOLINTEND(misc-non-private-member-variables-in-classes)

std::vector<std::string> keysOf(const std::vector<LocalEdgeType>& edgeTypes) {
    std::vector<std::string> keys;
    keys.reserve(edgeTypes.size());
    for (const LocalEdgeType& edgeType : edgeTypes) {
        keys.push_back(edgeType.key);
    }
    return keys;
}

void validate(const NeighborFetchClientConfig& config) {
    if (config.mergeWindowMicroseconds.has_value() && *config.mergeWindowMicroseconds < 0) {
        throw std::invalid_argument("NeighborFetchClient: mergeWindowMicroseconds must not be negative");
    }
    for (size_t i = 1; i < config.edgeTypes.size(); ++i) {
        if (!(config.edgeTypes[i - 1].key < config.edgeTypes[i].key)) {
            throw std::invalid_argument("NeighborFetchClient: edge type keys must be strictly sorted and unique");
        }
    }
    for (const LocalEdgeType& edgeType : config.edgeTypes) {
        if (edgeType.sourceNodeTypeIndex < 0 ||
            static_cast<size_t>(edgeType.sourceNodeTypeIndex) >= config.partitionBookByNodeTypeIndex.size()) {
            throw std::invalid_argument("NeighborFetchClient: sourceNodeTypeIndex of edge type '" + edgeType.key +
                                        "' is out of range");
        }
    }
}

FetchClientBaseConfig baseConfigOf(const NeighborFetchClientConfig& config) {
    validate(config);
    FetchClientBaseConfig base;
    base.className = "NeighborFetchClient";
    base.fetchName = "neighbor fetch";
    base.counterPrefix = "tcp_";
    base.helloType = MessageType::Hello;
    base.schemaFingerprint = schemaFingerprint(keysOf(config.edgeTypes), config.edgeDirection, config.numPartitions);
    base.partitionIndex = config.partitionIndex;
    base.numPartitions = config.numPartitions;
    base.peers = config.peers;
    base.requestTimeoutSeconds = config.requestTimeoutSeconds;
    base.maxFrameBytes = config.maxFrameBytes;
    base.testSubmitGate = config.testSubmitGate;
    return base;
}

std::vector<gigl::RegisteredCsr> buildLocalCsrs(const std::vector<LocalEdgeType>& edgeTypes, bool withEdge) {
    std::vector<gigl::RegisteredCsr> csrs;
    csrs.reserve(edgeTypes.size());
    for (const LocalEdgeType& edgeType : edgeTypes) {
        csrs.push_back(gigl::makeRegisteredCsr(edgeType.indptr,
                                               edgeType.indices,
                                               edgeType.edgeIds,
                                               /*edgeWeights=*/std::nullopt,
                                               edgeType.compressedIdOffset,
                                               withEdge));
    }
    return csrs;
}

} // namespace

class NeighborFetchClient::Impl final : public FetchClientBase<FetchCompletion, FetchState, Merger> {
public:
    explicit Impl(NeighborFetchClientConfig config)
        : FetchClientBase(baseConfigOf(config)),
          _config(std::move(config)),
          _localCsrs(buildLocalCsrs(_config.edgeTypes, _config.withEdge)) {
        if (_config.seed.has_value()) {
            gigl::setRandomSeed(*_config.seed);
        }
        startIoThreads(); // last: nothing after this may throw
    }

    ~Impl() {
        shutdownQuietly();
    }

    void submit(uint64_t token, const IdsByEdgeTypeIndex& idsByEdgeTypeIndex, int64_t requestedNeighborsPerId) {
        requireCreatorProcess("submit");
        validateSubmitArguments(idsByEdgeTypeIndex);
        const std::shared_ptr<FetchState> fetch = beginSubmit(token);
        const auto start = SteadyClock::now();
        fetch->requestedNeighborsPerId = requestedNeighborsPerId;
        std::vector<RemoteGroup> remoteGroups;
        try {
            routeAndReadLocalRows(*fetch, idsByEdgeTypeIndex, remoteGroups);
        } catch (const std::exception& exception) {
            publish(FetchCompletion{token, std::string("neighbor fetch failed: ") + exception.what(), {}, {}});
            return;
        }
        fetch->issueMilliseconds = millisecondsSince(start);
        if (remoteGroups.empty()) {
            publish(buildCompletion(*fetch));
            return;
        }
        auto groups = std::make_shared<std::vector<RemoteGroup>>(std::move(remoteGroups));
        handOff(fetch, {[this, fetch, groups] { onSubmitted(fetch, *groups); }});
    }

    void flushNow() {
        requireCreatorProcess("flushNow");
        runOnIoThread([this] {
            for (const std::unique_ptr<Peer>& peer : peers()) {
                if (peer != nullptr) {
                    flushPeer(link(*peer));
                }
            }
        });
    }

    std::map<std::string, int64_t> takeCounters() {
        std::map<std::string, int64_t> counters = takeBaseCounters();
        counters["tcp_merge_delay_us"] = _mergeDelayMicroseconds.exchange(0);
        return counters;
    }

private:
    // ---------------------------------------------------------------------------------------------------------------
    // Caller-thread side of submit.
    // ---------------------------------------------------------------------------------------------------------------

    void validateSubmitArguments(const IdsByEdgeTypeIndex& idsByEdgeTypeIndex) const {
        std::set<int32_t> seenIndices;
        for (const auto& [edgeTypeIndex, ids] : idsByEdgeTypeIndex) {
            if (edgeTypeIndex < 0 || static_cast<size_t>(edgeTypeIndex) >= _config.edgeTypes.size()) {
                throw std::invalid_argument("submit: edge type index " + std::to_string(edgeTypeIndex) +
                                            " is out of range");
            }
            if (!seenIndices.insert(edgeTypeIndex).second) {
                throw std::invalid_argument("submit: edge type index " + std::to_string(edgeTypeIndex) +
                                            " appears twice");
            }
            if (ids.scalar_type() != torch::kLong || ids.dim() != 1 || !ids.device().is_cpu()) {
                throw std::invalid_argument("submit: ids must be a 1-D int64 CPU tensor");
            }
        }
    }

    // Groups the ids of every edge type by owner, reads the local rows, and collects the remote groups.
    void routeAndReadLocalRows(FetchState& fetch,
                               const IdsByEdgeTypeIndex& idsByEdgeTypeIndex,
                               std::vector<RemoteGroup>& remoteGroups) const {
        std::set<int32_t> remotePartitions;
        for (const auto& [edgeTypeIndex, ids] : idsByEdgeTypeIndex) {
            const LocalEdgeType& edgeType = _config.edgeTypes[static_cast<size_t>(edgeTypeIndex)];
            const PartitionBookView& book =
                _config.partitionBookByNodeTypeIndex[static_cast<size_t>(edgeType.sourceNodeTypeIndex)];
            const torch::Tensor contiguousIds = ids.contiguous();
            const int64_t idCount = contiguousIds.numel();
            std::vector<RoutedIds> routed;
            try {
                routed = routeByPartition(
                    contiguousIds.data_ptr<int64_t>(), idCount, book, _config.partitionIndex, _config.numPartitions);
            } catch (const std::out_of_range& exception) {
                throw std::runtime_error("edge type '" + edgeType.key + "': " + exception.what());
            }
            const size_t slotIndex = fetch.slots.size();
            fetch.slots.push_back(EdgeTypeSlot{edgeTypeIndex, idCount, {}});
            for (RoutedIds& group : routed) {
                PartialRows partial;
                partial.positions = std::move(group.positions);
                if (group.partitionIndex == _config.partitionIndex) {
                    readLocalRows(fetch, edgeTypeIndex, group.ids, partial);
                } else {
                    remotePartitions.insert(group.partitionIndex);
                    remoteGroups.push_back(RemoteGroup{group.partitionIndex,
                                                       slotIndex,
                                                       fetch.slots[slotIndex].partials.size(),
                                                       static_cast<uint32_t>(edgeTypeIndex),
                                                       std::move(group.ids)});
                }
                fetch.slots[slotIndex].partials.push_back(std::move(partial));
            }
        }
        fetch.remotePartitionCount = static_cast<int64_t>(remotePartitions.size());
    }

    void readLocalRows(FetchState& fetch,
                       int32_t edgeTypeIndex,
                       std::vector<int64_t>& ids,
                       PartialRows& partial) const {
        const auto start = SteadyClock::now();
        const torch::Tensor idTensor = torch::from_blob(ids.data(), {static_cast<int64_t>(ids.size())}, torch::kLong);
        const auto lookupResult = gigl::lookupNeighbors(
            _localCsrs[static_cast<size_t>(edgeTypeIndex)], idTensor, fetch.requestedNeighborsPerId);
        const torch::Tensor& neighbors = std::get<0>(lookupResult);
        const torch::Tensor& counts = std::get<1>(lookupResult);
        const std::optional<torch::Tensor>& edgeIds = std::get<2>(lookupResult);
        partial.isLocal = true;
        partial.localNeighbors = neighbors.contiguous();
        partial.localCounts = counts.contiguous();
        if (_config.withEdge) {
            if (!edgeIds.has_value()) {
                throw std::runtime_error("the local lookup returned no edge ids");
            }
            partial.localEdgeIds = edgeIds->contiguous();
        }
        fetch.localMilliseconds += millisecondsSince(start);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Completions. publish() may run on a caller thread or the IO thread.
    // ---------------------------------------------------------------------------------------------------------------

    // Stitches the finished rows into a completion. Never throws.
    FetchCompletion buildCompletion(const FetchState& fetch) const {
        FetchCompletion completion{fetch.token, std::nullopt, {}, {}};
        const auto stitchStart = SteadyClock::now();
        try {
            for (const EdgeTypeSlot& slot : fetch.slots) {
                std::vector<PartialRowsView> views;
                views.reserve(slot.partials.size());
                for (const PartialRows& partial : slot.partials) {
                    views.push_back(makeView(partial, _config.withEdge));
                }
                completion.rowsByEdgeTypeIndex.emplace_back(slot.edgeTypeIndex,
                                                            stitchRows(slot.totalIds, views, _config.withEdge));
            }
        } catch (const std::exception& exception) {
            completion.rowsByEdgeTypeIndex.clear();
            completion.errorMessage =
                std::string("neighbor fetch failed: could not assemble the rows: ") + exception.what();
            return completion;
        }
        completion.stats = {{"nbr_rounds", 1.0},
                            {"nbr_rpc_count", static_cast<double>(fetch.remotePartitionCount)},
                            {"nbr_issue_ms", fetch.issueMilliseconds},
                            {"nbr_local_ms", fetch.localMilliseconds},
                            {"nbr_stitch_ms", millisecondsSince(stitchStart)},
                            {"nbr_reply_mb", fetch.replyBytes / kBytesPerMegabyte}};
        return completion;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // From here on: IO thread only.
    // ---------------------------------------------------------------------------------------------------------------

    // The one connection to the peer.
    static Connection& link(Peer& peer) {
        return *peer.connections.front();
    }

    void onSubmitted(const std::shared_ptr<FetchState>& fetch, std::vector<RemoteGroup>& groups) {
        fetch->setUp = true;
        ++_fetchesSetUp;
        const uint64_t submitSequence = _nextSubmitSequence++;
        fetch->pendingSubRequests = static_cast<int64_t>(groups.size());
        std::set<int32_t> touchedPartitions;
        for (RemoteGroup& group : groups) {
            Peer& peer = peerOf(group.partitionIndex);
            if (peer.failed) {
                failFetchWithCause(fetch, group.partitionIndex, "the peer is unavailable: " + peer.failureReason);
                return;
            }
            Connection& connection = link(peer);
            Merger& merger = connection.data;
            const uint64_t subRequestId = _nextSubRequestId++;
            const size_t numIds = group.ids.size();
            merger.queuedIdBytes += numIds * kBytesPerId;
            merger.pendingSubRequests[subRequestId] =
                PendingSubRequest{fetch, group.slotIndex, group.partialIndex, numIds, /*frameRequestId=*/0};
            fetch->subRequestKeys.emplace_back(group.partitionIndex, subRequestId);
            fetch->pendingPartitionAndSlot.insert({group.partitionIndex, group.slotIndex});
            const bool queueWasEmpty = merger.queue.empty();
            merger.queue.push_back(QueuedSubRequest{
                NeighborSubRequest{
                    subRequestId, group.edgeTypeId, fetch->requestedNeighborsPerId, std::move(group.ids)},
                fetch,
                submitSequence,
                SteadyClock::now()});
            if (queueWasEmpty) {
                armMergeTimer(connection);
            }
            ensureConnecting(connection);
            touchedPartitions.insert(group.partitionIndex);
        }
        const bool loneFetch = !_config.mergeWindowMicroseconds.has_value() && _fetchesSetUp == 1;
        const bool noWindow = _config.mergeWindowMicroseconds == 0;
        for (const int32_t partitionIndex : touchedPartitions) {
            Connection& connection = link(peerOf(partitionIndex));
            if (loneFetch || noWindow || connection.data.queuedIdBytes >= _config.mergeFlushBytes) {
                flushPeer(connection);
            }
        }
    }

    // ---- Merging ------------------------------------------------------------------------------------------------

    void armMergeTimer(Connection& connection) {
        if (_config.mergeWindowMicroseconds == 0) {
            return; // flushed by the submit that queued it
        }
        double windowMicroseconds = 0;
        if (_config.mergeWindowMicroseconds.has_value()) {
            windowMicroseconds = static_cast<double>(*_config.mergeWindowMicroseconds);
        } else {
            windowMicroseconds = std::clamp(kAdaptiveWindowMicrosecondsPerFetch * static_cast<double>(_fetchesSetUp),
                                            kAdaptiveWindowMinimumMicroseconds,
                                            kAdaptiveWindowMaximumMicroseconds);
        }
        Merger& merger = connection.data;
        const uint64_t generation = ++merger.timerGeneration;
        merger.timer.expires_after(std::chrono::microseconds(static_cast<int64_t>(windowMicroseconds)));
        merger.timer.async_wait([this, &connection, generation](const asio::error_code& error) {
            if (error || isClosed() || connection.data.timerGeneration != generation) {
                return;
            }
            flushPeer(connection);
        });
    }

    // Sends the peer's queued sub-requests now, or as soon as the peer is connected.
    void flushPeer(Connection& connection) {
        Merger& merger = connection.data;
        if (connection.peer->failed) {
            return;
        }
        if (merger.queue.empty()) {
            merger.flushPending = false;
            return;
        }
        if (connection.state != ConnectionState::Ready) {
            merger.flushPending = true;
            ensureConnecting(connection);
            return;
        }
        merger.flushPending = false;
        ++merger.timerGeneration;
        merger.timer.cancel();
        std::vector<QueuedSubRequest> queued;
        queued.swap(merger.queue);
        merger.queuedIdBytes = 0;
        const bool separateBySubmit = _config.mergeWindowMicroseconds == 0;
        std::vector<QueuedSubRequest> group;
        uint64_t groupBytes = kRequestFrameFixedBytes;
        for (QueuedSubRequest& entry : queued) {
            if (entry.fetch->finished) {
                continue; // failed while it waited; its pending entry is already gone
            }
            const uint64_t entryBytes = kSubRequestTableEntryBytes + entry.request.ids.size() * kBytesPerId;
            const bool startsNewGroup =
                !group.empty() && (groupBytes + entryBytes > connection.serverMaxFrameBytes ||
                                   (separateBySubmit && entry.submitSequence != group.back().submitSequence));
            if (startsNewGroup) {
                sendRequestFrame(connection, group);
                group.clear();
                groupBytes = kRequestFrameFixedBytes;
            }
            groupBytes += entryBytes;
            group.push_back(std::move(entry));
        }
        if (!group.empty()) {
            sendRequestFrame(connection, group);
        }
    }

    void sendRequestFrame(Connection& connection, std::vector<QueuedSubRequest>& group) {
        Merger& merger = connection.data;
        const int32_t partitionIndex = connection.peer->address.partitionIndex;
        const uint64_t requestId = merger.nextRequestId++;
        const auto now = SteadyClock::now();
        std::vector<NeighborSubRequest> requests;
        std::vector<std::shared_ptr<FetchState>> fetches;
        int64_t idCount = 0;
        int64_t mergeDelayMicroseconds = 0;
        for (QueuedSubRequest& entry : group) {
            idCount += static_cast<int64_t>(entry.request.ids.size());
            mergeDelayMicroseconds +=
                std::chrono::duration_cast<std::chrono::microseconds>(now - entry.queuedAt).count();
            fetches.push_back(entry.fetch);
            requests.push_back(std::move(entry.request));
        }
        std::vector<uint8_t> frame = encodeNeighborRequest(requestId, _config.withEdge, requests);
        if (frame.size() > connection.serverMaxFrameBytes) {
            const std::string cause = "a request of " + std::to_string(frame.size()) +
                                      " bytes exceeds the peer's maxFrameBytes of " +
                                      std::to_string(connection.serverMaxFrameBytes) +
                                      " (GIGL_NATIVE_FETCH_MAX_FRAME_BYTES); ask for fewer ids per fetch";
            for (const std::shared_ptr<FetchState>& fetch : fetches) {
                failFetchWithCause(fetch, partitionIndex, cause);
            }
            return;
        }
        FrameInFlight inFlight{{}, 0};
        for (const NeighborSubRequest& request : requests) {
            const auto pendingIt = merger.pendingSubRequests.find(request.subRequestId);
            if (pendingIt == merger.pendingSubRequests.end()) {
                continue; // its fetch failed while the frame was being built; the reply will be dropped
            }
            pendingIt->second.frameRequestId = requestId;
            inFlight.subRequestIds.push_back(request.subRequestId);
            ++inFlight.liveSubRequests;
        }
        if (inFlight.liveSubRequests > 0) {
            merger.framesInFlight[requestId] = std::move(inFlight);
        }
        _mergeDelayMicroseconds.fetch_add(mergeDelayMicroseconds);
        send(connection,
             std::make_shared<const SendBuffer>(std::move(frame)),
             static_cast<int64_t>(requests.size()),
             idCount);
    }

    void onConnectionReady(Connection& connection) override {
        if (connection.data.flushPending) {
            flushPeer(connection);
        }
    }

    // ---- Replies ------------------------------------------------------------------------------------------------

    void onReplyHeader(Connection& connection, const FrameHeader& header) override {
        Merger& merger = connection.data;
        if (header.messageType != MessageType::NeighborResponse) {
            protocolError(connection,
                          "unexpected message type " + std::to_string(static_cast<unsigned>(header.messageType)));
            return;
        }
        if (header.payloadBytes > _config.maxFrameBytes) {
            // An oversize reply fails its own fetches and is skipped; the peer stays usable.
            const std::string cause =
                "the reply has " + std::to_string(header.payloadBytes) + " payload bytes, over maxFrameBytes " +
                std::to_string(_config.maxFrameBytes) +
                "; raise GIGL_NATIVE_FETCH_MAX_FRAME_BYTES (it must be the same on every node) or ask for fewer " +
                "neighbors per id";
            failFrame(connection, header.requestId, cause);
            discardPayload(connection, header.payloadBytes);
            return;
        }
        merger.payload.assign(header.payloadBytes, 0);
        if (header.payloadBytes == 0) {
            onNeighborResponse(connection, header);
            return;
        }
        readExactly(connection, merger.payload.data(), merger.payload.size(), [this, &connection, header] {
            onNeighborResponse(connection, header);
        });
    }

    // Reads and drops `remaining` payload bytes, then resumes reading frames.
    void discardPayload(Connection& connection, uint64_t remaining) {
        if (remaining == 0) {
            readHeader(connection);
            return;
        }
        Merger& merger = connection.data;
        merger.discardBuffer.resize(kDiscardChunkBytes);
        const auto chunk = static_cast<size_t>(std::min<uint64_t>(remaining, kDiscardChunkBytes));
        readExactly(connection, merger.discardBuffer.data(), chunk, [this, &connection, remaining, chunk] {
            discardPayload(connection, remaining - chunk);
        });
    }

    void onNeighborResponse(Connection& connection, const FrameHeader& header) {
        Merger& merger = connection.data;
        const int32_t partitionIndex = connection.peer->address.partitionIndex;
        std::vector<NeighborSubResponse> responses;
        const DecodeResult result =
            decodeNeighborResponse(header, merger.payload.data(), merger.payload.size(), responses);
        if (result.status != DecodeStatus::Ok) {
            protocolError(connection, result.errorMessage);
            return;
        }
        if (((header.flags & kFlagWithEdgeIds) != 0) != _config.withEdge) {
            protocolError(connection, "the reply disagrees with the request about edge ids");
            return;
        }
        const auto frameIt = merger.framesInFlight.find(header.requestId);
        if (frameIt != merger.framesInFlight.end()) { // else every fetch of the frame is done: a late reply is dropped
            const std::vector<uint64_t> frameSubRequestIds = frameIt->second.subRequestIds;
            for (NeighborSubResponse& response : responses) {
                const auto pendingIt = merger.pendingSubRequests.find(response.subRequestId);
                if (pendingIt == merger.pendingSubRequests.end() ||
                    pendingIt->second.frameRequestId != header.requestId) {
                    continue;
                }
                const PendingSubRequest pending = pendingIt->second;
                if (response.status != 0) {
                    failFetchWithCause(pending.fetch,
                                       partitionIndex,
                                       "the peer answered the sub-request with status " +
                                           std::to_string(response.status));
                    continue;
                }
                const bool edgeIdsDisagree = _config.withEdge && response.edgeIds.size() != response.neighbors.size();
                if (response.counts.size() != pending.numIds || edgeIdsDisagree) {
                    protocolError(connection, "the rows of a sub-response do not match its request");
                    return;
                }
                FetchState& fetch = *pending.fetch;
                fetch.replyBytes += static_cast<double>(
                    (response.counts.size() + response.neighbors.size() + response.edgeIds.size()) * kBytesPerId);
                PartialRows& partial = fetch.slots[pending.slotIndex].partials[pending.partialIndex];
                partial.counts = std::move(response.counts);
                partial.neighbors = std::move(response.neighbors);
                partial.edgeIds = std::move(response.edgeIds);
                forgetSubRequest(merger, response.subRequestId);
                fetch.pendingPartitionAndSlot.erase({partitionIndex, pending.slotIndex});
                if (--fetch.pendingSubRequests == 0) {
                    if (completeFetch(pending.fetch, buildCompletion(fetch))) {
                        --_fetchesSetUp;
                    }
                }
            }
            for (const uint64_t subRequestId : frameSubRequestIds) {
                const auto pendingIt = merger.pendingSubRequests.find(subRequestId);
                if (pendingIt != merger.pendingSubRequests.end()) {
                    const std::shared_ptr<FetchState> fetch = pendingIt->second.fetch;
                    failFetchWithCause(fetch, partitionIndex, "the reply did not contain an answer to the sub-request");
                }
            }
            merger.framesInFlight.erase(header.requestId);
        }
        if (merger.payload.capacity() > kKeptPayloadCapacityBytes) {
            std::vector<uint8_t>().swap(merger.payload);
        }
        readHeader(connection);
    }

    // ---- Failure ----------------------------------------------------------------------------------------------

    void onLookupFailed(Connection& connection, uint64_t requestId, const std::string& cause) override {
        failFrame(connection, requestId, cause);
    }

    // Fails every live fetch of one request frame.
    void failFrame(Connection& connection, uint64_t requestId, const std::string& cause) {
        Merger& merger = connection.data;
        const auto frameIt = merger.framesInFlight.find(requestId);
        if (frameIt == merger.framesInFlight.end()) {
            return;
        }
        const std::vector<uint64_t> subRequestIds = frameIt->second.subRequestIds;
        for (const uint64_t subRequestId : subRequestIds) {
            const auto pendingIt = merger.pendingSubRequests.find(subRequestId);
            if (pendingIt != merger.pendingSubRequests.end()) {
                const std::shared_ptr<FetchState> fetch = pendingIt->second.fetch;
                failFetchWithCause(fetch, connection.peer->address.partitionIndex, cause);
            }
        }
        merger.framesInFlight.erase(requestId);
    }

    void onPeerFailed(Peer& peer, const std::string& reason) override {
        Merger& merger = link(peer).data;
        ++merger.timerGeneration;
        merger.timer.cancel();
        std::vector<std::shared_ptr<FetchState>> affected;
        affected.reserve(merger.pendingSubRequests.size());
        for (const auto& entry : merger.pendingSubRequests) {
            affected.push_back(entry.second.fetch);
        }
        for (const std::shared_ptr<FetchState>& fetch : affected) {
            failFetchWithCause(fetch, peer.address.partitionIndex, reason);
        }
        merger.queue.clear();
        merger.queuedIdBytes = 0;
        merger.pendingSubRequests.clear();
        merger.framesInFlight.clear();
    }

    static void forgetSubRequest(Merger& merger, uint64_t subRequestId) {
        const auto pendingIt = merger.pendingSubRequests.find(subRequestId);
        if (pendingIt == merger.pendingSubRequests.end()) {
            return;
        }
        const uint64_t frameRequestId = pendingIt->second.frameRequestId;
        merger.pendingSubRequests.erase(pendingIt);
        if (frameRequestId == 0) {
            return;
        }
        const auto frameIt = merger.framesInFlight.find(frameRequestId);
        if (frameIt != merger.framesInFlight.end() && --frameIt->second.liveSubRequests == 0) {
            merger.framesInFlight.erase(frameIt);
        }
    }

    void onFetchFailed(FetchState& fetch) override {
        if (fetch.setUp) {
            --_fetchesSetUp;
        }
        for (const auto& [partitionIndex, subRequestId] : fetch.subRequestKeys) {
            forgetSubRequest(link(peerOf(partitionIndex)).data, subRequestId);
        }
    }

    // "neighbor fetch failed: partition 2 (host:port), edge types [a, b]: <cause>". Names the partitions the fetch
    // still waits on (or `onlyPartition`) and the edge types it asked them for.
    std::string describeFailure(const FetchState& fetch,
                                std::optional<int32_t> onlyPartition,
                                const std::string& cause) const {
        std::set<int32_t> partitions;
        std::set<std::string> keys;
        for (const auto& [partitionIndex, slotIndex] : fetch.pendingPartitionAndSlot) {
            if (onlyPartition.has_value() && partitionIndex != *onlyPartition) {
                continue;
            }
            partitions.insert(partitionIndex);
            keys.insert(_config.edgeTypes[static_cast<size_t>(fetch.slots[slotIndex].edgeTypeIndex)].key);
        }
        if (onlyPartition.has_value()) {
            partitions.insert(*onlyPartition);
        }
        if (keys.empty()) {
            for (const EdgeTypeSlot& slot : fetch.slots) {
                keys.insert(_config.edgeTypes[static_cast<size_t>(slot.edgeTypeIndex)].key);
            }
        }
        std::string message = "neighbor fetch failed: ";
        if (!partitions.empty()) {
            message += describePartitions(partitions) + ", ";
        }
        message += "edge types [";
        bool first = true;
        for (const std::string& key : keys) {
            message += (first ? "" : ", ") + key;
            first = false;
        }
        return message + "]: " + cause;
    }

    std::string describeTimeout(const FetchState& fetch, const std::string& cause) override {
        return describeFailure(fetch, std::nullopt, cause);
    }

    void failFetchWithCause(const std::shared_ptr<FetchState>& fetch,
                            std::optional<int32_t> partition,
                            const std::string& cause) {
        if (!fetch->finished) {
            failFetch(fetch, describeFailure(*fetch, partition, cause));
        }
    }

    // Immutable after construction.
    const NeighborFetchClientConfig _config;
    const std::vector<gigl::RegisteredCsr> _localCsrs;
    std::atomic<int64_t> _mergeDelayMicroseconds{0};

    // IO thread only.
    uint64_t _nextSubRequestId = 1;
    uint64_t _nextSubmitSequence = 1;
    // Fetches whose onSubmitted has run and that have not finished. The lone-fetch flush and the adaptive merge window
    // count these, not the fetches that were handed off and are still waiting for the IO thread.
    int64_t _fetchesSetUp = 0;
};

NeighborFetchClient::NeighborFetchClient(NeighborFetchClientConfig config)
    : _impl(std::make_unique<Impl>(std::move(config))) {}

NeighborFetchClient::~NeighborFetchClient() {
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

void NeighborFetchClient::submit(uint64_t token,
                                 const std::vector<std::pair<int32_t, torch::Tensor>>& idsByEdgeTypeIndex,
                                 int64_t requestedNeighborsPerId) {
    _impl->submit(token, idsByEdgeTypeIndex, requestedNeighborsPerId);
}

int NeighborFetchClient::completionFileDescriptor() const {
    return _impl->completionFileDescriptor();
}

std::vector<FetchCompletion> NeighborFetchClient::takeCompletions() {
    return _impl->takeCompletions();
}

void NeighborFetchClient::shutdown() {
    _impl->shutdown();
}

int64_t NeighborFetchClient::numPendingFetches() const {
    return _impl->numPendingFetches();
}

void NeighborFetchClient::flushNow() {
    _impl->flushNow();
}

std::map<std::string, int64_t> NeighborFetchClient::takeCounters() {
    return _impl->takeCounters();
}

} // namespace gigl::transport
