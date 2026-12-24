#include "distributed/feature_fetch_client.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "distributed/feature_messages.h"
#include "distributed/feature_request_splitter.h"
#include "distributed/fetch_tracker.h"
#include "features/feature_lookup.h"
#include "networking/transport_util.h"

namespace gigl::distributed {
namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr double kBytesPerMebibyte = 1048576.0;

double millisecondsBetween(SteadyClock::time_point start, SteadyClock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// One submit. The calling thread fills it and posts it to the IO thread, which orders the two accesses; the fields
// below the marker are then the IO thread's alone. Its coroutines and their destinations share it, so the output
// tensors live as long as anything may write to them.
struct Fetch {
    uint64_t token = 0;
    std::vector<int32_t> featureTypeIndices; // of the items, for messages
    std::vector<FeatureRowsOutput> rowsByItem;
    int64_t remoteRows = 0;
    int64_t localRows = 0;
    int64_t requests = 0;
    double issueMilliseconds = 0;
    double localMilliseconds = 0;
    SteadyClock::time_point submitEnd;
    // IO thread only from here down.
    size_t openFrames = 0;
    bool failed = false; // completed with an error; the frames still open only drop their reference
    double replyBytes = 0;
    double copyMilliseconds = 0;
    std::optional<SteadyClock::time_point> lastRowsAt; // empty with no remote frames
};

// One request frame and where its reply goes.
struct Frame {
    int32_t partitionIndex = 0;
    FeatureRequest request;
    FeatureDestination destination;
};

// The ids of one item that one other partition owns.
struct RemoteGroup {
    size_t itemIndex;
    FeatureStoreMask storeMask;
    RoutedIds routed;
};

std::optional<torch::Tensor>& outputOf(FeatureRowsOutput& rows, FeatureStore store) {
    switch (store) {
        case FeatureStore::NodeLabels:
            return rows.nodeLabels;
        case FeatureStore::Raw:
            return rows.raw;
        case FeatureStore::Packed:
            return rows.packed;
    }
    throw std::invalid_argument("not a FeatureStore");
}

// The first byte of an output that has been allocated.
uint8_t* outputData(FeatureRowsOutput& rows, FeatureStore store) {
    const std::optional<torch::Tensor>& output = outputOf(rows, store);
    if (!output) {
        throw std::logic_error("the output of a requested store was not allocated");
    }
    return static_cast<uint8_t*>(output->data_ptr());
}

std::vector<ValidatedFeatureType> validatedTypesOf(const FeatureFetchClientConfig& config) {
    if (config.receiveChunkBytes < 1) {
        throw std::invalid_argument("FeatureFetchClient: receiveChunkBytes must be at least 1");
    }
    std::vector<ServedFeatureType> served;
    served.reserve(config.featureTypes.size());
    for (const LocalFeatureType& featureType : config.featureTypes) {
        served.push_back(featureType.served);
    }
    return validateFeatureTypes(served);
}

networking::ServiceClientConfig serviceConfigOf(const FeatureFetchClientConfig& config,
                                                const std::vector<ValidatedFeatureType>& types) {
    networking::ServiceClientConfig service;
    service.name = "feature fetch";
    service.requestType = kFeatureRequestType;
    service.schemaFingerprint = featureSchemaFingerprint(schemasOf(types), config.numPartitions);
    service.partitionIndex = config.partitionIndex;
    service.numPartitions = config.numPartitions;
    service.peers = config.peers;
    service.requestTimeoutSeconds = config.requestTimeoutSeconds;
    service.maxFrameBytes = config.maxFrameBytes;
    service.connectionsPerPeer = config.connectionsPerPeer;
    return service;
}

} // namespace

class FeatureFetchClient::Impl {
public:
    explicit Impl(FeatureFetchClientConfig config)
        : _config(std::move(config)), _types(validatedTypesOf(_config)), _client(serviceConfigOf(_config, _types)) {}

    void submit(uint64_t token, const std::vector<FeatureFetchItem>& items) {
        validateItems(items);
        _tracker.open(token);
        try {
            submitOpened(token, items);
        } catch (...) {
            _tracker.cancel(token);
            throw;
        }
    }

    int completionFileDescriptor() const {
        return _tracker.completionFileDescriptor();
    }

    std::vector<FeatureFetchCompletion> takeCompletions() {
        return _tracker.takeCompletions();
    }

    void shutdown() {
        _tracker.close();
        _client.shutdown();
    }

    int64_t numPendingFetches() const {
        return _tracker.numOpen();
    }

    std::map<std::string, int64_t> takeCounters() {
        const networking::ServiceClientCounters counters = _client.takeCounters();
        return {{"tcp_feature_frames_sent", counters.framesSent},
                {"tcp_feature_sub_requests_sent", _subRequestsSent.exchange(0)},
                {"tcp_feature_ids_sent", _idsSent.exchange(0)},
                {"tcp_feature_bytes_sent", counters.bytesSent},
                {"tcp_feature_bytes_received", counters.bytesReceived}};
    }

private:
    void validateItems(const std::vector<FeatureFetchItem>& items) const {
        for (const FeatureFetchItem& item : items) {
            if (item.featureTypeIndex < 0 || static_cast<size_t>(item.featureTypeIndex) >= _types.size()) {
                throw std::invalid_argument("submit: feature type index " + std::to_string(item.featureTypeIndex) +
                                            " is out of range");
            }
            if (!item.ids.defined() || item.ids.scalar_type() != torch::kLong || item.ids.dim() != 1 ||
                !item.ids.device().is_cpu()) {
                throw std::invalid_argument("submit: ids must be a 1-D int64 CPU tensor");
            }
            // Throws std::invalid_argument for an empty mask, an unknown bit or a bit whose store is absent.
            static_cast<void>(wireRowBytes(_types[static_cast<size_t>(item.featureTypeIndex)], item.storeMask));
        }
    }

    // Everything of submit that happens while the token is open. A throw leaves nothing behind that uses the token.
    void submitOpened(uint64_t token, const std::vector<FeatureFetchItem>& items) {
        if (_config.testSubmitGate) {
            _config.testSubmitGate->waitUntilOpen();
        }
        const SteadyClock::time_point start = SteadyClock::now();
        const auto fetch = std::make_shared<Fetch>();
        fetch->token = token;
        fetch->featureTypeIndices.reserve(items.size());
        for (const FeatureFetchItem& item : items) {
            fetch->featureTypeIndices.push_back(item.featureTypeIndex);
        }
        std::vector<Frame> frames;
        std::optional<std::string> failure;
        try {
            frames = planFrames(fetch, routeAndGather(*fetch, items));
        } catch (const std::exception& error) {
            failure = describeFailure(*fetch, error.what());
        }
        if (failure) {
            _tracker.complete({token, std::move(failure), /*rowsByItem=*/{}, /*stats=*/{}});
            return;
        }
        fetch->openFrames = frames.size();
        fetch->submitEnd = SteadyClock::now();
        fetch->issueMilliseconds =
            std::max(0.0, millisecondsBetween(start, fetch->submitEnd) - fetch->localMilliseconds);
        if (frames.empty()) {
            _tracker.complete(successOf(*fetch));
            return;
        }
        // One task for all the frames, so that either every coroutine of the fetch runs or none does.
        _client.post([this, fetch, frames = std::move(frames)]() mutable {
            for (Frame& frame : frames) {
                _client.spawn(askPeer(fetch, std::move(frame)));
            }
        });
    }

    // Allocates the outputs of every item and gathers the own partition's rows into them. Returns the ids of the other
    // partitions, by partition.
    std::vector<std::vector<RemoteGroup>> routeAndGather(Fetch& fetch,
                                                         const std::vector<FeatureFetchItem>& items) const {
        std::vector<std::vector<RemoteGroup>> groupsByPartition(static_cast<size_t>(_config.numPartitions));
        fetch.rowsByItem.resize(items.size());
        for (size_t itemIndex = 0; itemIndex < items.size(); ++itemIndex) {
            const FeatureFetchItem& item = items[itemIndex];
            const auto typeIndex = static_cast<size_t>(item.featureTypeIndex);
            const ValidatedFeatureType& type = _types[typeIndex];
            const torch::Tensor ids = item.ids.contiguous();
            for (const FeatureStore store : kFeatureStores) {
                if (!hasStore(item.storeMask, storeMaskOf(store))) {
                    continue;
                }
                const size_t slot = storeIndex(store);
                outputOf(fetch.rowsByItem[itemIndex], store) = torch::empty(
                    {ids.numel(), type.columns[slot]}, torch::TensorOptions().dtype(type.scalarTypes[slot]));
            }
            std::vector<RoutedIds> routed;
            try {
                routed = routeByPartition(
                    ids, _config.featureTypes[typeIndex].partitionBook, _config.partitionIndex, _config.numPartitions);
            } catch (const std::out_of_range& error) {
                throw std::runtime_error("feature type '" + type.key + "': " + error.what());
            }
            for (RoutedIds& group : routed) {
                const auto rows = static_cast<int64_t>(group.ids.size());
                if (group.partitionIndex == _config.partitionIndex) {
                    fetch.localRows += rows;
                    gatherLocalRows(type, item.storeMask, group, fetch.rowsByItem[itemIndex], fetch);
                    continue;
                }
                fetch.remoteRows += rows;
                ++fetch.requests;
                const auto partition = static_cast<size_t>(group.partitionIndex);
                groupsByPartition[partition].push_back(RemoteGroup{itemIndex, item.storeMask, std::move(group)});
            }
        }
        return groupsByPartition;
    }

    // The own partition's rows of one item, gathered into the item's outputs at their input positions.
    static void gatherLocalRows(const ValidatedFeatureType& type,
                                FeatureStoreMask storeMask,
                                const RoutedIds& group,
                                FeatureRowsOutput& rows,
                                Fetch& fetch) {
        const SteadyClock::time_point start = SteadyClock::now();
        for (const FeatureStore store : kFeatureStores) {
            if (!hasStore(storeMask, storeMaskOf(store))) {
                continue;
            }
            const gigl::RegisteredFeatureColumns& columns = columnsOf(type, store);
            gigl::gatherFeatureColumns(columns,
                                       group.ids.data(),
                                       static_cast<int64_t>(group.ids.size()),
                                       group.positions.data(),
                                       outputData(rows, store),
                                       columns.rowBytes);
        }
        fetch.localMilliseconds += millisecondsBetween(start, SteadyClock::now());
    }

    // The request frames of the other partitions' ids, each with the places of its reply's rows.
    std::vector<Frame> planFrames(const std::shared_ptr<Fetch>& fetch,
                                  const std::vector<std::vector<RemoteGroup>>& groupsByPartition) const {
        std::vector<Frame> frames;
        for (size_t partition = 0; partition < groupsByPartition.size(); ++partition) {
            const std::vector<RemoteGroup>& groups = groupsByPartition[partition];
            std::vector<FeatureIdGroup> idGroups;
            idGroups.reserve(groups.size());
            for (const RemoteGroup& group : groups) {
                const ValidatedFeatureType& type = typeOfItem(*fetch, group.itemIndex);
                idGroups.push_back(FeatureIdGroup{group.routed.ids.size(),
                                                  static_cast<uint64_t>(wireRowBytes(type, group.storeMask))});
            }
            for (const std::vector<FeatureGroupSlice>& slices : splitFeatureRequest(idGroups, _config.maxFrameBytes)) {
                Frame frame;
                frame.partitionIndex = static_cast<int32_t>(partition);
                frame.destination.owner = fetch;
                frame.destination.chunkBytes = _config.receiveChunkBytes;
                for (const FeatureGroupSlice& slice : slices) {
                    addSubRequest(*fetch, groups[slice.groupIndex], slice, frame);
                }
                frames.push_back(std::move(frame));
            }
        }
        return frames;
    }

    void addSubRequest(Fetch& fetch, const RemoteGroup& group, const FeatureGroupSlice& slice, Frame& frame) const {
        const ValidatedFeatureType& type = typeOfItem(fetch, group.itemIndex);
        const auto begin = static_cast<std::ptrdiff_t>(slice.offset);
        const auto end = static_cast<std::ptrdiff_t>(slice.offset + slice.count);
        const std::vector<int64_t>& ids = group.routed.ids;
        const std::vector<int64_t>& positions = group.routed.positions;
        frame.request.subRequests.push_back(
            FeatureSubRequest{static_cast<uint32_t>(fetch.featureTypeIndices[group.itemIndex]),
                              group.storeMask,
                              std::vector<int64_t>(ids.begin() + begin, ids.begin() + end)});
        FeatureSubResponseDestination destination{
            group.storeMask,
            /*wireRowBytes=*/0,
            /*columns=*/{},
            std::vector<int64_t>(positions.begin() + begin, positions.begin() + end)};
        for (const FeatureStore store : kFeatureStores) {
            if (!hasStore(group.storeMask, storeMaskOf(store))) {
                continue;
            }
            const auto rowBytes = static_cast<uint64_t>(columnsOf(type, store).rowBytes);
            uint8_t* output = outputData(fetch.rowsByItem[group.itemIndex], store);
            destination.columns.push_back(
                FeatureColumnDestination{output, rowBytes, /*wireOffset=*/destination.wireRowBytes});
            destination.wireRowBytes += rowBytes;
        }
        frame.destination.subResponses.push_back(std::move(destination));
    }

    const ValidatedFeatureType& typeOfItem(const Fetch& fetch, size_t itemIndex) const {
        return _types[static_cast<size_t>(fetch.featureTypeIndices[itemIndex])];
    }

    // One frame's call, on the IO thread. The first frame that fails completes the fetch with its error; otherwise the
    // last one completes it with the rows.
    asio::awaitable<void> askPeer(std::shared_ptr<Fetch> fetch, Frame frame) {
        for (const FeatureSubRequest& subRequest : frame.request.subRequests) {
            _idsSent += static_cast<int64_t>(subRequest.ids.size());
        }
        _subRequestsSent += static_cast<int64_t>(frame.request.subRequests.size());
        std::optional<FeatureResponse> response;
        std::string failure;
        try {
            response = co_await _client.call<FeatureRequest, FeatureResponse>(
                frame.partitionIndex, std::move(frame.request), std::move(frame.destination));
        } catch (const std::exception& error) {
            failure = error.what();
        }
        if (fetch->failed) {
            co_return;
        }
        if (!response) {
            fetch->failed = true;
            _tracker.complete({fetch->token, describeFailure(*fetch, failure), /*rowsByItem=*/{}, /*stats=*/{}});
            co_return;
        }
        fetch->replyBytes += static_cast<double>(response->payloadBytes);
        fetch->copyMilliseconds += response->copyMilliseconds;
        fetch->lastRowsAt = std::max(fetch->lastRowsAt.value_or(response->lastRowsAt), response->lastRowsAt);
        if (--fetch->openFrames == 0) {
            _tracker.complete(successOf(*fetch));
        }
    }

    // Moves the outputs out: every frame of the fetch has been read.
    static FeatureFetchCompletion successOf(Fetch& fetch) {
        double waitMilliseconds = 0;
        if (fetch.lastRowsAt) {
            waitMilliseconds = std::max(0.0, millisecondsBetween(fetch.submitEnd, *fetch.lastRowsAt));
        }
        return {fetch.token,
                /*errorMessage=*/std::nullopt,
                std::move(fetch.rowsByItem),
                {{"feat_issue_ms", fetch.issueMilliseconds},
                 {"feat_local_ms", fetch.localMilliseconds},
                 {"feat_wait_ms", waitMilliseconds},
                 {"feat_copy_ms", fetch.copyMilliseconds},
                 {"feat_remote_rows", static_cast<double>(fetch.remoteRows)},
                 {"feat_local_rows", static_cast<double>(fetch.localRows)},
                 {"feat_reply_mb", fetch.replyBytes / kBytesPerMebibyte},
                 {"feat_requests", static_cast<double>(fetch.requests)}}};
    }

    // "feature fetch failed: feature types [a, b]: <cause>". The cause of a failed call starts with its partition.
    std::string describeFailure(const Fetch& fetch, std::string_view cause) const {
        std::set<std::string_view> keys;
        for (const int32_t typeIndex : fetch.featureTypeIndices) {
            keys.insert(_types[static_cast<size_t>(typeIndex)].key);
        }
        std::string message = "feature fetch failed: feature types [";
        std::string_view separator;
        for (const std::string_view key : keys) {
            message += separator;
            message += key;
            separator = ", ";
        }
        message += "]: ";
        message += cause;
        return message;
    }

    const FeatureFetchClientConfig _config;
    const std::vector<ValidatedFeatureType> _types;
    FetchTracker<FeatureFetchCompletion> _tracker{"FeatureFetchClient"};
    std::atomic<int64_t> _subRequestsSent{0};
    std::atomic<int64_t> _idsSent{0};
    // Last, so that it is destroyed first: its shutdown runs the coroutines that use the members above.
    networking::ServiceClient _client;
};

FeatureFetchClient::FeatureFetchClient(FeatureFetchClientConfig config)
    : _creatorProcessId(::getpid()), _impl(std::make_unique<Impl>(std::move(config))) {}

FeatureFetchClient::~FeatureFetchClient() {
    networking::destroyUnlessForked(_impl, _creatorProcessId);
}

void FeatureFetchClient::submit(uint64_t token, const std::vector<FeatureFetchItem>& items) {
    networking::requireCreatorProcess(_creatorProcessId, "FeatureFetchClient::submit");
    _impl->submit(token, items);
}

int FeatureFetchClient::completionFileDescriptor() const {
    return _impl->completionFileDescriptor();
}

std::vector<FeatureFetchCompletion> FeatureFetchClient::takeCompletions() {
    networking::requireCreatorProcess(_creatorProcessId, "FeatureFetchClient::takeCompletions");
    return _impl->takeCompletions();
}

void FeatureFetchClient::shutdown() {
    networking::requireCreatorProcess(_creatorProcessId, "FeatureFetchClient::shutdown");
    _impl->shutdown();
}

int64_t FeatureFetchClient::numPendingFetches() const {
    networking::requireCreatorProcess(_creatorProcessId, "FeatureFetchClient::numPendingFetches");
    return _impl->numPendingFetches();
}

std::map<std::string, int64_t> FeatureFetchClient::takeCounters() {
    networking::requireCreatorProcess(_creatorProcessId, "FeatureFetchClient::takeCounters");
    return _impl->takeCounters();
}

} // namespace gigl::distributed
