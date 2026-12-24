#include "distributed/neighbor_fetch_client.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include "distributed/fetch_tracker.h"
#include "distributed/message_types.h"
#include "distributed/neighbor_messages.h"
#include "distributed/neighbor_request_merger.h"
#include "networking/transport_util.h"
#include "sampling/neighbor_lookup.h"

namespace gigl::distributed {
namespace {

using IdsByEdgeTypeIndex = std::vector<std::pair<int32_t, torch::Tensor>>;
using SteadyClock = std::chrono::steady_clock;

// 2**20, the unit of the RPC path's nbr_reply_mb (base_sampler.py), so equal bytes give equal numbers on both
// transports.
constexpr double kBytesPerMegabyte = 1048576.0;

double millisecondsSince(SteadyClock::time_point start) {
    return std::chrono::duration<double, std::milli>(SteadyClock::now() - start).count();
}

// The rows one partition answers for one edge type, in the order of `positions`. The local partition's are the tensors
// that lookupNeighbors returned; a peer's are its sub-response.
struct PartialRows {
    std::vector<int64_t> positions;
    torch::Tensor localCounts; // defined for the local partition only
    torch::Tensor localNeighbors;
    std::optional<torch::Tensor> localEdgeIds;
    NeighborSubResponse remote;
};

PartialRowsView makeView(const PartialRows& partial, bool withEdge) {
    const auto numIds = static_cast<int64_t>(partial.positions.size());
    std::optional<const int64_t*> edgeIds;
    if (partial.localCounts.defined()) {
        if (withEdge && partial.localEdgeIds.has_value()) {
            edgeIds = partial.localEdgeIds->data_ptr<int64_t>();
        }
        return PartialRowsView{partial.positions.data(),
                               numIds,
                               partial.localCounts.data_ptr<int64_t>(),
                               partial.localNeighbors.data_ptr<int64_t>(),
                               partial.localNeighbors.numel(),
                               edgeIds};
    }
    if (withEdge) {
        edgeIds = partial.remote.edgeIds.data();
    }
    return PartialRowsView{partial.positions.data(),
                           numIds,
                           partial.remote.counts.data(),
                           partial.remote.neighbors.data(),
                           static_cast<int64_t>(partial.remote.neighbors.size()),
                           edgeIds};
}

struct EdgeTypeSlot {
    int32_t edgeTypeIndex;
    int64_t totalIds;
    std::vector<PartialRows> partials;
};

// Where the rows of one sub-request go: slots[slot].partials[partial].
struct Destination {
    size_t slot;
    size_t partial;
};

// What one fetch asks one peer: one sub-request per edge type with ids there.
struct PeerQuestion {
    int32_t partitionIndex;
    std::vector<NeighborSubRequest> subRequests;
    std::vector<Destination> destinations; // one per sub-request
};

// One submit. The submitting thread fills it and posts it; from then on only the IO thread touches it.
struct Fetch {
    uint64_t token = 0;
    std::vector<EdgeTypeSlot> slots;
    std::vector<PeerQuestion> questions;
    int64_t remotePartitionCount = 0;
    double issueMilliseconds = 0;
    double localMilliseconds = 0;
    double replyBytes = 0;
    std::vector<NeighborRequestMerger::Result> answers; // one per question
};

std::vector<std::string> keysOf(const std::vector<LocalEdgeType>& edgeTypes) {
    std::vector<std::string> keys;
    keys.reserve(edgeTypes.size());
    for (const LocalEdgeType& edgeType : edgeTypes) {
        keys.push_back(edgeType.key);
    }
    return keys;
}

NeighborFetchClientConfig validated(NeighborFetchClientConfig config) {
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
    return config;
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

networking::ServiceClientConfig serviceConfigOf(const NeighborFetchClientConfig& config) {
    networking::ServiceClientConfig service;
    service.name = "neighbor fetch";
    service.requestType = kNeighborRequestType;
    service.schemaFingerprint = schemaFingerprint(keysOf(config.edgeTypes), config.edgeDirection, config.numPartitions);
    service.partitionIndex = config.partitionIndex;
    service.numPartitions = config.numPartitions;
    service.peers = config.peers;
    service.requestTimeoutSeconds = config.requestTimeoutSeconds;
    service.maxFrameBytes = config.maxFrameBytes;
    return service;
}

NeighborRequestMergerConfig mergerConfigOf(const NeighborFetchClientConfig& config) {
    return NeighborRequestMergerConfig{config.numPartitions,
                                       config.withEdge,
                                       config.mergeWindowMicroseconds,
                                       config.mergeFlushBytes,
                                       config.maxFrameBytes};
}

} // namespace

class NeighborFetchClient::Impl {
public:
    explicit Impl(NeighborFetchClientConfig config)
        : _config(validated(std::move(config))),
          _localCsrs(buildLocalCsrs(_config.edgeTypes, _config.withEdge)),
          _tracker("NeighborFetchClient"),
          _client(serviceConfigOf(_config)),
          _merger(_client, mergerConfigOf(_config)) {
        if (_config.seed.has_value()) {
            gigl::setRandomSeed(*_config.seed);
        }
    }

    void submit(uint64_t token, const IdsByEdgeTypeIndex& idsByEdgeTypeIndex, int64_t requestedNeighborsPerId) {
        validateSubmitArguments(idsByEdgeTypeIndex);
        _tracker.open(token);
        try {
            start(token, idsByEdgeTypeIndex, requestedNeighborsPerId);
        } catch (...) {
            _tracker.cancel(token);
            throw;
        }
    }

    int completionFileDescriptor() const {
        return _tracker.completionFileDescriptor();
    }

    std::vector<FetchCompletion> takeCompletions() {
        return _tracker.takeCompletions();
    }

    void shutdown() {
        const std::lock_guard<std::mutex> lock(_shutdownMutex);
        if (_shutDown) {
            return;
        }
        _tracker.close(); // no new submits
        // Ahead of the client's own close in the IO thread's queue: from here on the merger holds no unit, so no window
        // timer keeps the IO thread running.
        _client.post([this] { _merger.close(); });
        _client.shutdown();
        _shutDown = true;
    }

    int64_t numPendingFetches() const {
        return _tracker.numOpen();
    }

    void flushNow() {
        auto done = std::make_shared<std::promise<void>>();
        try {
            _client.post([this, done] {
                _merger.flushAll();
                done->set_value();
            });
        } catch (const std::runtime_error&) {
            return; // shut down: nothing is queued
        }
        done->get_future().wait();
    }

    std::map<std::string, int64_t> takeCounters() {
        const networking::ServiceClientCounters client = _client.takeCounters();
        const NeighborRequestMergerCounters merger = _merger.takeCounters();
        return {{"tcp_frames_sent", client.framesSent},
                {"tcp_sub_requests_sent", merger.subRequestsSent},
                {"tcp_ids_sent", merger.idsSent},
                {"tcp_bytes_sent", client.bytesSent},
                {"tcp_bytes_received", client.bytesReceived},
                {"tcp_merge_delay_us", merger.mergeDelayMicroseconds}};
    }

private:
    // ---- The submitting thread ----

    void validateSubmitArguments(const IdsByEdgeTypeIndex& idsByEdgeTypeIndex) const {
        std::vector<bool> seen(_config.edgeTypes.size(), false);
        for (const auto& [edgeTypeIndex, ids] : idsByEdgeTypeIndex) {
            if (edgeTypeIndex < 0 || static_cast<size_t>(edgeTypeIndex) >= _config.edgeTypes.size()) {
                throw std::invalid_argument("submit: edge type index " + std::to_string(edgeTypeIndex) +
                                            " is out of range");
            }
            if (seen[static_cast<size_t>(edgeTypeIndex)]) {
                throw std::invalid_argument("submit: edge type index " + std::to_string(edgeTypeIndex) +
                                            " appears twice");
            }
            seen[static_cast<size_t>(edgeTypeIndex)] = true;
            if (ids.scalar_type() != torch::kLong || ids.dim() != 1 || !ids.device().is_cpu()) {
                throw std::invalid_argument("submit: ids must be a 1-D int64 CPU tensor");
            }
        }
    }

    // The fetch of an open token: reads what is local, and completes it or hands it to the IO thread.
    void start(uint64_t token, const IdsByEdgeTypeIndex& idsByEdgeTypeIndex, int64_t requestedNeighborsPerId) {
        if (_config.testSubmitGate != nullptr) {
            _config.testSubmitGate->waitUntilOpen();
        }
        const auto issueStart = SteadyClock::now();
        auto fetch = std::make_shared<Fetch>();
        fetch->token = token;
        try {
            routeAndReadLocalRows(idsByEdgeTypeIndex, requestedNeighborsPerId, *fetch);
        } catch (const std::exception& error) {
            _tracker.complete(failureOf(token, std::string("neighbor fetch failed: ") + error.what()));
            return;
        }
        fetch->issueMilliseconds = millisecondsSince(issueStart);
        if (fetch->questions.empty()) {
            _tracker.complete(buildCompletion(*fetch));
            return;
        }
        fetch->remotePartitionCount = static_cast<int64_t>(fetch->questions.size());
        _client.post([this, fetch] { askPeers(fetch); });
    }

    // Groups the ids of every edge type by owner, reads the local rows, and collects the questions for the peers.
    void routeAndReadLocalRows(const IdsByEdgeTypeIndex& idsByEdgeTypeIndex,
                               int64_t requestedNeighborsPerId,
                               Fetch& fetch) const {
        std::vector<int32_t> questionOfPartition(static_cast<size_t>(_config.numPartitions), -1);
        fetch.slots.reserve(idsByEdgeTypeIndex.size());
        for (const auto& [edgeTypeIndex, ids] : idsByEdgeTypeIndex) {
            const LocalEdgeType& edgeType = _config.edgeTypes[static_cast<size_t>(edgeTypeIndex)];
            const PartitionBookView& book =
                _config.partitionBookByNodeTypeIndex[static_cast<size_t>(edgeType.sourceNodeTypeIndex)];
            const torch::Tensor contiguousIds = ids.contiguous();
            std::vector<RoutedIds> routed;
            try {
                routed = routeByPartition(contiguousIds, book, _config.partitionIndex, _config.numPartitions);
            } catch (const std::out_of_range& error) {
                throw std::runtime_error("edge type '" + edgeType.key + "': " + error.what());
            }
            const size_t slot = fetch.slots.size();
            fetch.slots.push_back(EdgeTypeSlot{edgeTypeIndex, contiguousIds.numel(), /*partials=*/{}});
            std::vector<PartialRows>& partials = fetch.slots[slot].partials;
            partials.reserve(routed.size());
            for (RoutedIds& group : routed) {
                PartialRows& partial = partials.emplace_back();
                partial.positions = std::move(group.positions);
                if (group.partitionIndex == _config.partitionIndex) {
                    readLocalRows(edgeTypeIndex, group.ids, requestedNeighborsPerId, fetch, partial);
                    continue;
                }
                int32_t& question = questionOfPartition[static_cast<size_t>(group.partitionIndex)];
                if (question < 0) {
                    question = static_cast<int32_t>(fetch.questions.size());
                    fetch.questions.push_back(PeerQuestion{group.partitionIndex, /*subRequests=*/{}, {}});
                }
                PeerQuestion& peerQuestion = fetch.questions[static_cast<size_t>(question)];
                peerQuestion.subRequests.push_back(NeighborSubRequest{
                    static_cast<uint32_t>(edgeTypeIndex), requestedNeighborsPerId, std::move(group.ids)});
                peerQuestion.destinations.push_back(Destination{slot, partials.size() - 1});
            }
        }
    }

    // Reads the local rows of `ids` into `partial`, and adds the time it took to `fetch`.
    void readLocalRows(int32_t edgeTypeIndex,
                       std::vector<int64_t>& ids,
                       int64_t requestedNeighborsPerId,
                       Fetch& fetch,
                       PartialRows& partial) const {
        const auto readStart = SteadyClock::now();
        const torch::Tensor idTensor = torch::from_blob(ids.data(), {static_cast<int64_t>(ids.size())}, torch::kLong);
        const auto rows =
            gigl::lookupNeighbors(_localCsrs[static_cast<size_t>(edgeTypeIndex)], idTensor, requestedNeighborsPerId);
        partial.localNeighbors = std::get<0>(rows).contiguous();
        partial.localCounts = std::get<1>(rows).contiguous();
        if (_config.withEdge) {
            const std::optional<torch::Tensor>& edgeIds = std::get<2>(rows);
            if (!edgeIds.has_value()) {
                throw std::runtime_error("the local lookup returned no edge ids");
            }
            partial.localEdgeIds = edgeIds->contiguous();
        }
        fetch.localMilliseconds += millisecondsSince(readStart);
    }

    // ---- Completions: the submitting thread for a fetch with no remote ids, else the IO thread ----

    static FetchCompletion failureOf(uint64_t token, std::string message) {
        return FetchCompletion{token, std::move(message), /*rowsByEdgeTypeIndex=*/{}, /*stats=*/{}};
    }

    // Stitches the rows into a completion.
    FetchCompletion buildCompletion(const Fetch& fetch) const {
        FetchCompletion completion{fetch.token, /*errorMessage=*/std::nullopt, /*rowsByEdgeTypeIndex=*/{}, {}};
        const auto stitchStart = SteadyClock::now();
        try {
            completion.rowsByEdgeTypeIndex.reserve(fetch.slots.size());
            std::vector<PartialRowsView> views;
            for (const EdgeTypeSlot& slot : fetch.slots) {
                views.clear();
                for (const PartialRows& partial : slot.partials) {
                    views.push_back(makeView(partial, _config.withEdge));
                }
                completion.rowsByEdgeTypeIndex.emplace_back(slot.edgeTypeIndex,
                                                            stitchRows(slot.totalIds, views, _config.withEdge));
            }
        } catch (const std::exception& error) {
            return failureOf(fetch.token,
                             std::string("neighbor fetch failed: could not assemble the rows: ") + error.what());
        }
        completion.stats = {{"nbr_rounds", 1.0},
                            {"nbr_rpc_count", static_cast<double>(fetch.remotePartitionCount)},
                            {"nbr_issue_ms", fetch.issueMilliseconds},
                            {"nbr_local_ms", fetch.localMilliseconds},
                            {"nbr_stitch_ms", millisecondsSince(stitchStart)},
                            {"nbr_reply_mb", fetch.replyBytes / kBytesPerMegabyte}};
        return completion;
    }

    // ---- IO thread ----

    void askPeers(const std::shared_ptr<Fetch>& fetch) {
        _merger.fetchStarted();
        fetch->answers = std::vector<NeighborRequestMerger::Result>(fetch->questions.size());
        for (size_t index = 0; index < fetch->questions.size(); ++index) {
            PeerQuestion& question = fetch->questions[index];
            _merger.ask(question.partitionIndex, std::move(question.subRequests), fetch->answers[index]);
        }
        _client.spawn(collectAnswers(fetch));
    }

    // One coroutine per fetch, not per peer, which would cost the IO thread a coroutine for every machine of the job.
    // The answers arrive side by side whatever the order they are awaited in. It awaits every answer, also after a
    // failure, because the merger writes them into `fetch`.
    asio::awaitable<void> collectAnswers(std::shared_ptr<Fetch> fetch) {
        bool failed = false;
        for (size_t index = 0; index < fetch->questions.size(); ++index) {
            const PeerQuestion& question = fetch->questions[index];
            std::string failure;
            try {
                std::vector<NeighborSubResponse> rows = co_await fetch->answers[index].wait();
                placeRows(*fetch, question, rows);
            } catch (const std::exception& error) {
                failure = error.what();
            }
            if (!failure.empty() && !failed) {
                failed = true;
                _merger.fetchFinished();
                _tracker.complete(failureOf(fetch->token, describeFailure(*fetch, question, failure)));
            }
        }
        if (!failed) {
            _merger.fetchFinished();
            _tracker.complete(buildCompletion(*fetch));
        }
    }

    static void placeRows(Fetch& fetch, const PeerQuestion& question, std::vector<NeighborSubResponse>& rows) {
        for (size_t index = 0; index < rows.size(); ++index) {
            NeighborSubResponse& answer = rows[index];
            fetch.replyBytes += static_cast<double>(
                (answer.counts.size() + answer.neighbors.size() + answer.edgeIds.size()) * sizeof(int64_t));
            const Destination destination = question.destinations[index];
            fetch.slots[destination.slot].partials[destination.partial].remote = std::move(answer);
        }
    }

    // "neighbor fetch failed: edge types [a, b]: <cause>". The cause of a failed call starts with its partition.
    std::string describeFailure(const Fetch& fetch, const PeerQuestion& question, std::string_view cause) const {
        std::string message = "neighbor fetch failed: edge types [";
        for (size_t index = 0; index < question.destinations.size(); ++index) {
            const int32_t edgeTypeIndex = fetch.slots[question.destinations[index].slot].edgeTypeIndex;
            message += index == 0 ? "" : ", ";
            message += _config.edgeTypes[static_cast<size_t>(edgeTypeIndex)].key;
        }
        message += "]: ";
        message += cause;
        return message;
    }

    const NeighborFetchClientConfig _config;
    const std::vector<gigl::RegisteredCsr> _localCsrs;
    FetchTracker<FetchCompletion> _tracker;
    std::mutex _shutdownMutex; // serializes shutdown(); guards _shutDown
    bool _shutDown = false;
    networking::ServiceClient _client;
    NeighborRequestMerger _merger; // after _client: its timers go before the io_context they were built on
};

NeighborFetchClient::NeighborFetchClient(NeighborFetchClientConfig config)
    : _creatorProcessId(::getpid()), _impl(std::make_unique<Impl>(std::move(config))) {}

NeighborFetchClient::~NeighborFetchClient() {
    if (::getpid() == _creatorProcessId) {
        try {
            _impl->shutdown();
        } catch (const std::exception& error) {
            // Only running out of memory gets here. The IO thread may still use the members, so going on to destroy
            // them is not safe.
            std::cerr << "NeighborFetchClient: shutdown failed: " << error.what() << std::endl;
            std::abort();
        }
    }
    networking::destroyUnlessForked(_impl, _creatorProcessId);
}

void NeighborFetchClient::submit(uint64_t token,
                                 const std::vector<std::pair<int32_t, torch::Tensor>>& idsByEdgeTypeIndex,
                                 int64_t requestedNeighborsPerId) {
    networking::requireCreatorProcess(_creatorProcessId, "NeighborFetchClient::submit");
    _impl->submit(token, idsByEdgeTypeIndex, requestedNeighborsPerId);
}

int NeighborFetchClient::completionFileDescriptor() const {
    return _impl->completionFileDescriptor();
}

std::vector<FetchCompletion> NeighborFetchClient::takeCompletions() {
    networking::requireCreatorProcess(_creatorProcessId, "NeighborFetchClient::takeCompletions");
    return _impl->takeCompletions();
}

void NeighborFetchClient::shutdown() {
    networking::requireCreatorProcess(_creatorProcessId, "NeighborFetchClient::shutdown");
    _impl->shutdown();
}

int64_t NeighborFetchClient::numPendingFetches() const {
    networking::requireCreatorProcess(_creatorProcessId, "NeighborFetchClient::numPendingFetches");
    return _impl->numPendingFetches();
}

void NeighborFetchClient::flushNow() {
    networking::requireCreatorProcess(_creatorProcessId, "NeighborFetchClient::flushNow");
    _impl->flushNow();
}

std::map<std::string, int64_t> NeighborFetchClient::takeCounters() {
    networking::requireCreatorProcess(_creatorProcessId, "NeighborFetchClient::takeCounters");
    return _impl->takeCounters();
}

} // namespace gigl::distributed
