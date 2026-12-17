#include "networking/neighbor_fetch_server.h"

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <asio.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

#include "features/feature_lookup.h"
#include "networking/feature_types.h"
#include "networking/transport_util.h"
#include "networking/wire_format.h"
#include "sampling/neighbor_lookup.h"

namespace gigl::networking {
namespace {

using Strand = asio::strand<asio::io_context::executor_type>;
using Socket = asio::basic_stream_socket<asio::ip::tcp, Strand>;
using Acceptor = asio::basic_socket_acceptor<asio::ip::tcp, Strand>;

constexpr std::chrono::milliseconds kGracefulCloseWait{1500};
constexpr std::chrono::milliseconds kForcedCloseWait{1000};
constexpr std::chrono::milliseconds kAcceptRetryDelay{10};
constexpr std::chrono::seconds kAcceptErrorLogInterval{60};
// The first frame of a connection is a HELLO or FEATURE_HELLO, which is a few dozen bytes. A longer first frame is
// refused before any of it is read, so a peer that has not said hello cannot make the server allocate.
constexpr uint64_t kMaxFirstFrameBytes = 4096;
// A frame of at most this size is read into a buffer of exactly its size. A larger frame is read in pieces of this
// size and the buffer grows by one piece (zero-filled) before the piece arrives, so a prefix that announces a huge
// frame costs about one piece plus the bytes the peer has sent so far, not the announced size. While it grows, the
// vector can briefly hold up to about three times the bytes received (the old block, the new block and the copy).
constexpr uint64_t kPayloadReadChunkBytes = 1ULL << 20;
// A payload buffer larger than this is freed after its frame is handled instead of being kept for the next frame.
constexpr size_t kRetainedPayloadBytes = 1ULL << 20;
// The per-connection input buffer. Frames whose header and payload fit in it are handled in place; a larger frame has
// its payload read straight into its own buffer.
constexpr size_t kInputBufferBytes = 64ULL << 10;
// The number of values a storeMask can take: it is a set of the three store bits.
constexpr size_t kFeatureMaskCount = kFeatureStoreMaskAll + 1;
// The most bytes one step of a frame write hands to the socket.
constexpr size_t kWriteStepBytes = 1ULL << 20;

// The lookup structures of one edge type. Both CSRs reference the same tensors.
struct ServedCsr {
    gigl::RegisteredCsr withEdgeIds;
    gigl::RegisteredCsr withoutEdgeIds;
};

struct Counters {
    std::atomic<int64_t> frames{0};
    std::atomic<int64_t> subRequests{0};
    std::atomic<int64_t> ids{0};
    std::atomic<int64_t> lookupMicroseconds{0};
    std::atomic<int64_t> bytesSent{0};
    std::atomic<int64_t> bytesReceived{0};
    std::atomic<int64_t> openConnections{0};
    std::atomic<int64_t> protocolErrors{0};
    std::atomic<int64_t> acceptErrors{0};
    std::atomic<int64_t> featureFrames{0};
    std::atomic<int64_t> featureSubRequests{0};
    std::atomic<int64_t> featureRows{0};
    std::atomic<int64_t> featureGatherMicroseconds{0};
    std::atomic<int64_t> featureBytesSent{0};
    std::atomic<int64_t> featureGathersSkipped{0};
    std::atomic<int64_t> writeStallCloses{0};
    std::atomic<int64_t> requestBufferBytes{0}; // current: the capacity of every connection's request buffer
};

// A frame in a connection's write queue. A feature response holds featureBudgetBytes of the server's feature budget
// until it has been written or its connection has closed; every other frame holds 0.
struct QueuedFrame {
    std::shared_ptr<const SendBuffer> buffer;
    uint64_t featureBudgetBytes;
};

std::shared_ptr<const SendBuffer> makeSendBuffer(flatbuffers::DetachedBuffer frame) {
    return std::make_shared<const SendBuffer>(std::move(frame));
}

// A copy of a verified request frame, owned by the work that serves it after the connection's buffers have moved on.
// 8-byte aligned, as the frame's int64 vectors need.
class OwnedFrame {
public:
    OwnedFrame(const uint8_t* frame, size_t frameBytes)
        : _words(new uint64_t[(frameBytes + 7) / 8]), _bytes(frameBytes) {
        std::memcpy(_words.get(), frame, frameBytes);
    }
    [[nodiscard]] const wire::Frame& root() const {
        return *wire::GetSizePrefixedFrame(_words.get());
    }

private:
    std::unique_ptr<uint64_t[]> _words;
    size_t _bytes;
};

const int64_t kEmptyIds = 0;

// The ids of a sub-request, never null (an empty vector may be left out of the frame).
const int64_t* idsOf(const flatbuffers::Vector<int64_t>* ids) {
    return ids == nullptr || ids->size() == 0 ? &kEmptyIds : ids->data();
}

// Bounds the bytes of feature responses that exist at once across every connection: from the start of a gather until
// the response has been written or its connection has closed. Thread-safe; the mutex is held only to move counters and
// queue entries, never across a gather or a callback.
//
// A request is granted when it fits (inUse + bytes <= limit) or when nothing is in use, so a response larger than the
// whole limit still runs, alone. A request waits in FIFO order when anything is already waiting, so a large response
// is not starved by smaller ones that arrive after it. Waiting never blocks a thread: the caller gives a callback that
// the budget runs, on the thread that frees the bytes, once the request is granted.
class FeatureBudget {
public:
    struct Acquisition {
        bool grantedNow;
        uint64_t ticket; // identifies the waiting request for cancel; 0 when grantedNow
    };

    explicit FeatureBudget(uint64_t limitBytes) : _limitBytes(limitBytes) {}

    // Returns grantedNow = true when the bytes were granted at once; onGrant is then not kept or run. Otherwise
    // onGrant is queued and runs after a later release or cancel grants it.
    Acquisition acquire(uint64_t bytes, std::function<void()> onGrant) {
        const std::lock_guard<std::mutex> lock(_mutex);
        if (_waiters.empty() && canGrant(bytes)) {
            _inUseBytes += bytes;
            return {/*grantedNow=*/true, /*ticket=*/0};
        }
        const uint64_t ticket = ++_lastTicket;
        _waiters.emplace(ticket, Waiter{bytes, std::move(onGrant)});
        _waitCount.fetch_add(1);
        return {/*grantedNow=*/false, ticket};
    }

    // Returns granted bytes, then grants the waiters that now fit, in FIFO order.
    void release(uint64_t bytes) {
        std::vector<std::function<void()>> granted;
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            _inUseBytes -= bytes;
            grantWaitersLocked(granted);
        }
        runAll(granted);
    }

    // Drops every listed waiting request under one lock, then grants the waiters that fit, once.
    void cancelAll(const std::unordered_set<uint64_t>& tickets) {
        std::vector<std::function<void()>> granted;
        std::vector<std::function<void()>> dropped;
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            for (const uint64_t ticket : tickets) {
                const auto waiter = _waiters.find(ticket);
                if (waiter != _waiters.end()) {
                    dropped.push_back(std::move(waiter->second.onGrant));
                    _waiters.erase(waiter);
                }
            }
            grantWaitersLocked(granted);
        }
        dropped.clear(); // destroyed outside the lock
        runAll(granted);
    }

    [[nodiscard]] uint64_t bytesInUse() const {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _inUseBytes;
    }

    // The number of requests that had to wait since the last call.
    int64_t takeWaitCount() {
        return _waitCount.exchange(0);
    }

private:
    struct Waiter {
        uint64_t bytes;
        std::function<void()> onGrant;
    };

    [[nodiscard]] bool canGrant(uint64_t bytes) const {
        // Written so that it cannot overflow: _inUseBytes exceeds the limit only while one oversized response runs.
        return _inUseBytes == 0 || (_inUseBytes <= _limitBytes && bytes <= _limitBytes - _inUseBytes);
    }

    void grantWaitersLocked(std::vector<std::function<void()>>& granted) {
        while (!_waiters.empty()) {
            const auto first = _waiters.begin();
            if (!canGrant(first->second.bytes)) {
                return;
            }
            // push_back first: if it throws, nothing has been granted.
            granted.push_back(std::move(first->second.onGrant));
            _inUseBytes += first->second.bytes;
            _waiters.erase(first);
        }
    }

    static void runAll(std::vector<std::function<void()>>& callbacks) {
        for (std::function<void()>& callback : callbacks) {
            callback();
        }
    }

    const uint64_t _limitBytes;
    mutable std::mutex _mutex;
    uint64_t _inUseBytes = 0;            // guarded by _mutex
    uint64_t _lastTicket = 0;            // guarded by _mutex
    std::map<uint64_t, Waiter> _waiters; // guarded by _mutex; tickets rise with arrival, so begin() is the oldest
    std::atomic<int64_t> _waitCount{0};
};

class Connection;

void validateConfig(const NeighborFetchServerConfig& config) {
    if (config.numPartitions < 1 || config.partitionIndex < 0 || config.partitionIndex >= config.numPartitions) {
        throw std::invalid_argument("NeighborFetchServer: partitionIndex must be in [0, numPartitions)");
    }
    if (config.ioThreads < 1 || config.lookupThreads < 1) {
        throw std::invalid_argument("NeighborFetchServer: ioThreads and lookupThreads must be at least 1");
    }
    if (config.edgeDirection != "in" && config.edgeDirection != "out") {
        throw std::invalid_argument(R"(NeighborFetchServer: edgeDirection must be "in" or "out")");
    }
    if (config.maxFrameBytes < 1) {
        throw std::invalid_argument("NeighborFetchServer: maxFrameBytes must be at least 1");
    }
    if (!(config.writeStallTimeoutSeconds > 0)) {
        throw std::invalid_argument("NeighborFetchServer: writeStallTimeoutSeconds must be positive");
    }
    if (config.featureThreads < 1) {
        throw std::invalid_argument("NeighborFetchServer: featureThreads must be at least 1");
    }
    if (config.maxInFlightFeatureResponseBytes < 1) {
        throw std::invalid_argument("NeighborFetchServer: maxInFlightFeatureResponseBytes must be at least 1");
    }
    if (config.maxFramesInServicePerConnection < 1) {
        throw std::invalid_argument("NeighborFetchServer: maxFramesInServicePerConnection must be at least 1");
    }
    for (size_t i = 1; i < config.edgeTypes.size(); ++i) {
        if (!(config.edgeTypes[i - 1].key < config.edgeTypes[i].key)) {
            throw std::invalid_argument("NeighborFetchServer: edge type keys must be strictly sorted and unique");
        }
    }
}

std::vector<std::string> keysOf(const std::vector<ServedEdgeType>& edgeTypes) {
    std::vector<std::string> keys;
    keys.reserve(edgeTypes.size());
    for (const ServedEdgeType& edgeType : edgeTypes) {
        keys.push_back(edgeType.key);
    }
    return keys;
}

std::vector<ServedCsr> buildServedCsrs(const std::vector<ServedEdgeType>& edgeTypes) {
    std::vector<ServedCsr> served;
    served.reserve(edgeTypes.size());
    for (const ServedEdgeType& edgeType : edgeTypes) {
        served.push_back({gigl::makeRegisteredCsr(edgeType.indptr,
                                                  edgeType.indices,
                                                  edgeType.edgeIds,
                                                  /*edgeWeights=*/std::nullopt,
                                                  edgeType.compressedIdOffset,
                                                  /*withEdge=*/true),
                          gigl::makeRegisteredCsr(edgeType.indptr,
                                                  edgeType.indices,
                                                  edgeType.edgeIds,
                                                  /*edgeWeights=*/std::nullopt,
                                                  edgeType.compressedIdOffset,
                                                  /*withEdge=*/false)});
    }
    return served;
}

// Writes the tensor's values (as int64) straight from its memory into the builder.
flatbuffers::Offset<flatbuffers::Vector<int64_t>> createInt64Vector(flatbuffers::FlatBufferBuilder& builder,
                                                                    const torch::Tensor& tensor) {
    const torch::Tensor contiguous = tensor.to(torch::kInt64).contiguous();
    return builder.CreateVector(contiguous.data_ptr<int64_t>(), static_cast<size_t>(contiguous.numel()));
}

// For each feature type, the row width of every storeMask, or -1 for a mask that names a store the type lacks (and for
// mask 0). Built once so the request path never throws.
std::vector<std::array<int64_t, kFeatureMaskCount>> buildFeatureRowBytes(
    const std::vector<ValidatedFeatureType>& types) {
    std::vector<std::array<int64_t, kFeatureMaskCount>> rowBytesByType;
    rowBytesByType.reserve(types.size());
    for (const ValidatedFeatureType& type : types) {
        std::array<int64_t, kFeatureMaskCount> rowBytesByMask{};
        rowBytesByMask.fill(-1);
        for (uint32_t mask = 1; mask < kFeatureMaskCount; ++mask) {
            try {
                rowBytesByMask[mask] = wireRowBytes(type, mask);
            } catch (const std::invalid_argument&) {
                // The type lacks a store of this mask; requests for it are protocol errors.
            }
        }
        rowBytesByType.push_back(rowBytesByMask);
    }
    return rowBytesByType;
}

constexpr double kMaxWriteStallTimeoutSeconds = 1.0e9; // about 31 years; keeps the duration conversion in range

std::chrono::steady_clock::duration toStallDuration(double seconds) {
    return std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(std::min(seconds, kMaxWriteStallTimeoutSeconds)));
}

// State shared by the server and its connections. Declaration order matters: the registry and acceptor are destroyed
// before the io_context, and the lookup pool is joined by Impl::stop before any of this goes away.
struct ServerCore {
    NeighborFetchServerConfig config;
    uint64_t fingerprint = schemaFingerprint(keysOf(config.edgeTypes), config.edgeDirection, config.numPartitions);
    std::vector<ServedCsr> servedCsrs = buildServedCsrs(config.edgeTypes);
    std::vector<ValidatedFeatureType> featureTypes = validateFeatureTypes(config.featureTypes);
    std::vector<std::array<int64_t, kFeatureMaskCount>> featureRowBytes = buildFeatureRowBytes(featureTypes);
    uint64_t featureFingerprint = featureSchemaFingerprint(schemasOf(featureTypes), config.numPartitions);
    // Declared before everything that can outlive the connections' last use of it: a Connection destructor, run when
    // the io_context's last handler is destroyed, updates the counters.
    Counters counters{};
    asio::io_context ioContext{config.ioThreads};
    asio::thread_pool lookupPool{static_cast<size_t>(config.lookupThreads)};
    FeatureBudget featureBudget{config.maxInFlightFeatureResponseBytes};
    asio::thread_pool featurePool{static_cast<size_t>(config.featureThreads)};
    std::chrono::steady_clock::duration writeStallTimeout = toStallDuration(config.writeStallTimeoutSeconds);

    std::mutex connectionsMutex{};
    std::condition_variable connectionsChanged{};
    std::set<std::shared_ptr<Connection>> connections{}; // guarded by connectionsMutex
    bool stopping = false;                               // guarded by connectionsMutex

    Acceptor acceptor{asio::make_strand(ioContext)};
    asio::steady_timer acceptRetryTimer{acceptor.get_executor()};
};

// False when the server is stopping; the caller then drops the connection.
bool registerConnection(ServerCore& core, const std::shared_ptr<Connection>& connection) {
    const std::lock_guard<std::mutex> lock(core.connectionsMutex);
    if (core.stopping) {
        return false;
    }
    core.connections.insert(connection);
    core.counters.openConnections.fetch_add(1);
    return true;
}

void unregisterConnection(ServerCore& core, const std::shared_ptr<Connection>& connection) {
    {
        const std::lock_guard<std::mutex> lock(core.connectionsMutex);
        core.connections.erase(connection);
    }
    core.connectionsChanged.notify_all();
}

// What a connection's first frame made it.
enum class ConnectionKind { Unknown, Neighbor, Feature };

// One sub-request of a FEATURE_REQUEST and the size of its answer. ids points into FeatureWork::request.
struct FeatureEntry {
    uint64_t subRequestId;
    uint32_t featureTypeId;
    uint32_t storeMask;
    const int64_t* ids;
    uint64_t rowCount;
    uint64_t rowBytes;
};

// One FEATURE_REQUEST, validated and sized, on its way through the feature budget and the feature pool. The pool
// reads every field except waitingTicket; the connection's strand writes only waitingTicket, so nothing is shared.
struct FeatureWork {
    uint64_t requestId = 0;
    std::shared_ptr<const OwnedFrame> request; // owns the ids
    std::vector<FeatureEntry> entries;         // one per sub-request, in order
    uint64_t frameBytes = 0;                   // frameBytesBound of the response: its budget and its builder size
    uint64_t waitingTicket = 0;                // strand only: the budget ticket while waiting, else 0
};

// One client connection. Every member except the constructor arguments and _abandoned is touched only from the
// connection's strand (the socket's executor), so the state needs no lock. Lookup tasks run on the lookup pool and
// feature gathers on the feature pool; both hand their result back by posting to the strand.
class Connection : public std::enable_shared_from_this<Connection> {
public:
    Connection(ServerCore& core, Socket socket)
        : _core(core), _socket(std::move(socket)), _writeStallTimer(_socket.get_executor()) {
        trackPayloadCapacity();
    }

    ~Connection() {
        _core.counters.requestBufferBytes.fetch_sub(static_cast<int64_t>(_trackedPayloadCapacity));
    }

    Connection(const Connection&) = delete;
    Connection& operator=(const Connection&) = delete;

    Strand executor() {
        return _socket.get_executor();
    }

    void start() {
        asio::post(_socket.get_executor(), [self = shared_from_this()] { self->continueReading(); });
    }

    // On the strand. Queues GOODBYE behind the responses already queued, then closes once everything is written.
    void beginGoodbye() {
        if (_closing || _closed) {
            return;
        }
        _closing = true;
        _closeAfterFlush = true;
        enqueueFrame(encodeGoodbye(/*requestId=*/0));
    }

    // On the strand. Drops whatever is still queued.
    void forceClose() {
        closeNow();
    }

private:
    // Reading: bytes are read into a per-connection input buffer with one read call, and every complete frame in it is
    // handled before the next read. A frame whose header and payload fit the buffer is handled in place. A frame
    // that does not fit the buffer (header plus payload over kInputBufferBytes) gets its payload read straight into
    // _payload, after the payload bytes that were already buffered are moved there, so a large request is not copied
    // through the buffer. Frames are handled in arrival order, and between two frames the pause rules in
    // continueReading() are checked, so buffered frames never run past the per-connection limits.
    void startRead() {
        _reading = true;
        if (_inputBegin == _inputEnd) {
            _inputBegin = 0;
            _inputEnd = 0;
        } else if (_inputBegin > 0) {
            std::memmove(_inputBuffer.data(), _inputBuffer.data() + _inputBegin, _inputEnd - _inputBegin);
            _inputEnd -= _inputBegin;
            _inputBegin = 0;
        }
        _socket.async_read_some(asio::buffer(_inputBuffer.data() + _inputEnd, _inputBuffer.size() - _inputEnd),
                                [self = shared_from_this()](const asio::error_code& error, size_t bytesRead) {
                                    self->onBytesRead(error, bytesRead);
                                });
    }

    void onBytesRead(const asio::error_code& error, size_t bytesRead) {
        _reading = false;
        if (error) {
            closeNow();
            return;
        }
        _core.counters.bytesReceived.fetch_add(static_cast<int64_t>(bytesRead));
        _inputEnd += bytesRead;
        continueReading();
    }

    // Keeps the server-wide request_buffer_bytes counter equal to the capacity of every connection's request buffers
    // (the input buffer and the payload buffer of a large frame).
    void trackPayloadCapacity() {
        const size_t capacity = _payload.capacity() + _inputBuffer.capacity();
        if (capacity == _trackedPayloadCapacity) {
            return;
        }
        _core.counters.requestBufferBytes.fetch_add(static_cast<int64_t>(capacity) -
                                                    static_cast<int64_t>(_trackedPayloadCapacity));
        _trackedPayloadCapacity = capacity;
    }

    // On the strand. Handles the buffered frames one by one, then reads more unless a frame is partly buffered and
    // has a direct read in progress, or reading is paused.
    void continueReading() {
        while (!_reading && !_closing && !_closed) {
            const bool tooManyFrames = _framesInService >= _core.config.maxFramesInServicePerConnection;
            const bool tooManyQueuedBytes = _queuedResponseBytes >= _core.config.maxQueuedResponseBytesPerConnection;
            if (tooManyFrames || tooManyQueuedBytes) {
                return; // resumed from onResponseReady and onWriteDone
            }
            const size_t buffered = _inputEnd - _inputBegin;
            if (buffered < kFramePrefixBytes) {
                startRead();
                return;
            }
            // Every frame is a multiple of 8 bytes, so _inputBegin stays 8-byte aligned and frames are read in place.
            const uint64_t limit = _kind == ConnectionKind::Unknown ? kMaxFirstFrameBytes : _core.config.maxFrameBytes;
            uint64_t frameBytes = 0;
            const DecodeResult result = decodeFramePrefix(_inputBuffer.data() + _inputBegin, limit, frameBytes);
            if (result.status != DecodeStatus::Ok) {
                failFatal(ErrorCode::Protocol, result.errorMessage, /*requestId=*/0);
                return;
            }
            if (frameBytes <= buffered) {
                _frameData = _inputBuffer.data() + _inputBegin;
                _frameSize = static_cast<size_t>(frameBytes);
                _inputBegin += _frameSize;
                handleFrame();
                continue;
            }
            if (frameBytes <= _inputBuffer.size()) {
                startRead(); // the whole frame fits the buffer: wait for the rest of it
                return;
            }
            // A large frame: move its buffered bytes to _payload and read the rest straight into it.
            const uint8_t* bufferedFrame = _inputBuffer.data() + _inputBegin;
            try {
                _payload.assign(bufferedFrame, bufferedFrame + buffered);
            } catch (const std::bad_alloc&) {
                failFatal(ErrorCode::Protocol, "cannot allocate the frame", /*requestId=*/0);
                return;
            }
            _inputBegin = 0;
            _inputEnd = 0;
            _reading = true;
            readPayloadChunk(frameBytes);
            return;
        }
    }

    // Reads the next piece of a large frame: all of it when it is at most one piece, else one piece at a time, with
    // the buffer growing by the piece.
    void readPayloadChunk(uint64_t frameBytes) {
        const size_t chunkStart = _payload.size();
        const auto chunkBytes = static_cast<size_t>(std::min(frameBytes - chunkStart, kPayloadReadChunkBytes));
        try {
            _payload.resize(chunkStart + chunkBytes);
        } catch (const std::bad_alloc&) {
            _reading = false;
            failFatal(ErrorCode::Protocol, "cannot allocate the frame", /*requestId=*/0);
            return;
        }
        trackPayloadCapacity();
        asio::async_read(_socket,
                         asio::buffer(_payload.data() + chunkStart, chunkBytes),
                         [self = shared_from_this(), frameBytes](const asio::error_code& error, size_t bytesRead) {
                             self->onPayloadChunkRead(frameBytes, error, bytesRead);
                         });
    }

    void onPayloadChunkRead(uint64_t frameBytes, const asio::error_code& error, size_t bytesRead) {
        if (error) {
            _reading = false;
            closeNow();
            return;
        }
        _core.counters.bytesReceived.fetch_add(static_cast<int64_t>(bytesRead));
        if (_payload.size() < frameBytes) {
            readPayloadChunk(frameBytes);
            return;
        }
        _reading = false;
        _frameData = _payload.data(); // operator new memory: 8-byte aligned
        _frameSize = _payload.size();
        handleFrame();
        if (_payload.capacity() > kRetainedPayloadBytes) {
            std::vector<uint8_t>().swap(_payload);
            trackPayloadCapacity();
        }
        continueReading();
    }

    // On the strand. Running out of memory while decoding or expanding a request fails this connection only.
    void handleFrame() {
        if (_closing || _closed) {
            return;
        }
        std::string error;
        const wire::Frame* frame = verifyFrame(_frameData, _frameSize, error);
        if (frame == nullptr) {
            failFatal(ErrorCode::Protocol, error, /*requestId=*/0);
            return;
        }
        try {
            dispatchFrame(*frame);
        } catch (const std::bad_alloc&) {
            failFatal(ErrorCode::Protocol, "out of memory while handling the request", frame->request_id());
        }
    }

    void dispatchFrame(const wire::Frame& frame) {
        if (_kind == ConnectionKind::Unknown) {
            handleFirstFrame(frame);
            return;
        }
        switch (frame.body_type()) {
            case wire::Body::NeighborRequest:
                if (_kind != ConnectionKind::Neighbor) {
                    failFatal(ErrorCode::Protocol, "a neighbor request on a feature connection", frame.request_id());
                    return;
                }
                handleNeighborRequest(frame);
                return;
            case wire::Body::FeatureRequest:
                if (_kind != ConnectionKind::Feature) {
                    failFatal(ErrorCode::Protocol, "a feature request on a neighbor connection", frame.request_id());
                    return;
                }
                handleFeatureRequest(frame);
                return;
            case wire::Body::Goodbye:
                // The client has failed its own pending fetches. Frames still in service are discarded when their
                // lookups finish, because the connection is closed.
                closeNow();
                return;
            default:
                failFatal(ErrorCode::Protocol, "unexpected message type", frame.request_id());
                return;
        }
    }

    void handleFirstFrame(const wire::Frame& frame) {
        const bool isFeatureHello = frame.body_type() == wire::Body::FeatureHello;
        if (frame.body_type() != wire::Body::Hello && !isFeatureHello) {
            failFatal(ErrorCode::Protocol, "the first frame must be HELLO or FEATURE_HELLO", frame.request_id());
            return;
        }
        // Hello and FeatureHello have the same fields.
        HelloMessage hello{};
        if (isFeatureHello) {
            const wire::FeatureHello& body = *frame.body_as_FeatureHello();
            hello = {body.schema_fingerprint(), body.client_partition_index(), body.client_process_id()};
        } else {
            const wire::Hello& body = *frame.body_as_Hello();
            hello = {body.schema_fingerprint(), body.client_partition_index(), body.client_process_id()};
        }
        if (isFeatureHello && hello.schemaFingerprint != _core.featureFingerprint) {
            failFatal(ErrorCode::SchemaMismatch,
                      "the client's feature types or partition count differ from the server's (client partition " +
                          std::to_string(hello.clientPartitionIndex) + ", process " +
                          std::to_string(hello.clientProcessId) + ")",
                      frame.request_id());
            return;
        }
        if (!isFeatureHello && hello.schemaFingerprint != _core.fingerprint) {
            failFatal(ErrorCode::SchemaMismatch,
                      "the client's edge types, edge direction or partition count differ from the server's (client "
                      "partition " +
                          std::to_string(hello.clientPartitionIndex) + ", process " +
                          std::to_string(hello.clientProcessId) + ")",
                      frame.request_id());
            return;
        }
        _kind = isFeatureHello ? ConnectionKind::Feature : ConnectionKind::Neighbor;
        enqueueFrame(encodeHelloAck(frame.request_id(),
                                    HelloAckMessage{static_cast<uint32_t>(_core.config.partitionIndex),
                                                    std::min(_core.config.maxFrameBytes, kMaxFrameBytes)}));
    }

    void handleNeighborRequest(const wire::Frame& frame) {
        const wire::NeighborRequest& request = *frame.body_as_NeighborRequest();
        const DecodeResult result = checkNeighborRequest(request);
        if (result.status != DecodeStatus::Ok) {
            failFatal(ErrorCode::Protocol, result.errorMessage, frame.request_id());
            return;
        }
        const size_t subRequestCount = sizeOf(request.sub_requests());
        int64_t idCount = 0;
        for (size_t index = 0; index < subRequestCount; ++index) {
            const wire::NeighborSubRequest& subRequest = *request.sub_requests()->Get(index);
            if (subRequest.edge_type_id() >= _core.servedCsrs.size()) {
                failFatal(ErrorCode::Protocol, "edge type id out of range", frame.request_id());
                return;
            }
            idCount += static_cast<int64_t>(sizeOf(subRequest.ids()));
        }
        _core.counters.frames.fetch_add(1);
        _core.counters.subRequests.fetch_add(static_cast<int64_t>(subRequestCount));
        _core.counters.ids.fetch_add(idCount);
        ++_framesInService;
        // The lookup runs after this frame's bytes in the connection's buffers are reused, so it gets its own copy.
        auto owned = std::make_shared<const OwnedFrame>(_frameData, _frameSize);
        asio::post(_core.lookupPool, [self = shared_from_this(), owned] { self->serveOnLookupThread(*owned); });
    }

    // Runs on the lookup pool. A lookup failure becomes an error frame. An exception that escapes (the error frame
    // itself cannot be allocated) reaches the pool, which terminates the process.
    void serveOnLookupThread(const OwnedFrame& owned) {
        const auto start = std::chrono::steady_clock::now();
        const uint64_t requestId = owned.root().request_id();
        flatbuffers::DetachedBuffer frame;
        try {
            frame = lookupAll(owned.root());
        } catch (const std::exception& exception) {
            frame = encodeLookupError(requestId, exception.what());
        } catch (...) {
            frame = encodeLookupError(requestId, "unknown error");
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        _core.counters.lookupMicroseconds.fetch_add(
            std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
        asio::post(_socket.get_executor(), [self = shared_from_this(), frame = std::move(frame)]() mutable {
            self->onResponseReady(std::move(frame));
        });
    }

    static flatbuffers::DetachedBuffer encodeLookupError(uint64_t requestId, const std::string& message) {
        try {
            return encodeError({requestId, static_cast<uint32_t>(ErrorCode::LookupFailed), message});
        } catch (...) {
            return encodeError({requestId, static_cast<uint32_t>(ErrorCode::LookupFailed), std::string()});
        }
    }

    // Looks up every sub-request, then writes the response from the lookup tensors straight into the builder, which is
    // sized up front so it never grows.
    flatbuffers::DetachedBuffer lookupAll(const wire::Frame& frame) const {
        const wire::NeighborRequest& request = *frame.body_as_NeighborRequest();
        const bool withEdgeIds = request.with_edge_ids();
        const size_t subRequestCount = sizeOf(request.sub_requests());
        std::vector<std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>>> results;
        results.reserve(subRequestCount);
        uint64_t arrayBytes = 0;
        for (size_t index = 0; index < subRequestCount; ++index) {
            const wire::NeighborSubRequest& subRequest = *request.sub_requests()->Get(index);
            const ServedCsr& served = _core.servedCsrs[subRequest.edge_type_id()];
            if (withEdgeIds && !served.withEdgeIds.edgeIds.has_value()) {
                throw std::runtime_error("edge ids requested for an edge type served without edge ids");
            }
            const gigl::RegisteredCsr& csr = withEdgeIds ? served.withEdgeIds : served.withoutEdgeIds;
            const auto idCount = static_cast<int64_t>(sizeOf(subRequest.ids()));
            // from_blob over the frame's own bytes: the lookup only reads the ids.
            const torch::Tensor idTensor =
                idCount == 0 ?
                    torch::empty({0}, torch::kInt64) :
                    torch::from_blob(const_cast<int64_t*>(subRequest.ids()->data()), {idCount}, torch::kInt64);
            results.push_back(gigl::lookupNeighbors(csr, idTensor, subRequest.requested_neighbors_per_id()));
            const auto& lookupResult = results.back();
            if (withEdgeIds && !std::get<2>(lookupResult).has_value()) {
                throw std::runtime_error("the lookup returned no edge ids");
            }
            const auto neighborCount = static_cast<uint64_t>(std::get<0>(lookupResult).numel());
            arrayBytes +=
                (static_cast<uint64_t>(std::get<1>(lookupResult).numel()) + neighborCount * (withEdgeIds ? 2 : 1)) *
                sizeof(int64_t);
        }
        const uint64_t frameBytes = frameBytesBound(subRequestCount, arrayBytes);
        if (frameBytes > kMaxFrameBytes) {
            throw std::runtime_error("the neighbor response would have about " + std::to_string(frameBytes) +
                                     " bytes, over the format's limit of " + std::to_string(kMaxFrameBytes) +
                                     "; ask for fewer ids or neighbors per fetch");
        }
        flatbuffers::FlatBufferBuilder builder(static_cast<size_t>(frameBytes));
        std::vector<flatbuffers::Offset<wire::NeighborSubResponse>> entries;
        entries.reserve(subRequestCount);
        for (size_t index = 0; index < subRequestCount; ++index) {
            const auto& [neighbors, counts, edgeIds] = results[index];
            const auto countsOffset = createInt64Vector(builder, counts);
            const auto neighborsOffset = createInt64Vector(builder, neighbors);
            flatbuffers::Offset<flatbuffers::Vector<int64_t>> edgeIdsOffset;
            if (withEdgeIds) {
                edgeIdsOffset = createInt64Vector(builder, *edgeIds);
            }
            entries.push_back(wire::CreateNeighborSubResponse(builder,
                                                              request.sub_requests()->Get(index)->sub_request_id(),
                                                              /*status=*/0,
                                                              countsOffset,
                                                              neighborsOffset,
                                                              edgeIdsOffset));
        }
        const auto body = wire::CreateNeighborResponse(builder, withEdgeIds, builder.CreateVector(entries));
        return finishFrame(builder, frame.request_id(), wire::Body::NeighborResponse, body.Union());
    }

    // On the strand.
    void onResponseReady(flatbuffers::DetachedBuffer frame) {
        --_framesInService;
        if (_closing || _closed) {
            return;
        }
        enqueueFrame(std::move(frame));
        continueReading();
    }

    // On the strand. Validates the request and sizes its response before anything is allocated or gathered. Every
    // check that can fail on hostile input is here, so the gather can rely on the sizes.
    void handleFeatureRequest(const wire::Frame& frame) {
        const uint64_t requestId = frame.request_id();
        const DecodeResult result = checkFeatureRequest(*frame.body_as_FeatureRequest());
        if (result.status != DecodeStatus::Ok) {
            failFatal(ErrorCode::Protocol, result.errorMessage, requestId);
            return;
        }
        auto work = std::make_shared<FeatureWork>();
        work->requestId = requestId;
        // The gather runs after this frame's bytes in the connection's buffers are reused, so it gets its own copy.
        work->request = std::make_shared<const OwnedFrame>(_frameData, _frameSize);
        const wire::FeatureRequest& request = *work->request->root().body_as_FeatureRequest();
        const size_t subRequestCount = sizeOf(request.sub_requests());
        if (subRequestCount == 0) {
            failFatal(ErrorCode::Protocol, "a feature request has no sub-requests", requestId);
            return;
        }
        std::vector<uint64_t> subRequestIds;
        subRequestIds.reserve(subRequestCount);
        for (const wire::FeatureSubRequest* subRequest : *request.sub_requests()) {
            subRequestIds.push_back(subRequest->sub_request_id());
        }
        std::sort(subRequestIds.begin(), subRequestIds.end());
        if (std::adjacent_find(subRequestIds.begin(), subRequestIds.end()) != subRequestIds.end()) {
            failFatal(ErrorCode::Protocol, "a feature request repeats a sub-request id", requestId);
            return;
        }
        uint64_t rowsBytes = 0;
        int64_t rowCount = 0;
        work->entries.reserve(subRequestCount);
        for (const wire::FeatureSubRequest* subRequest : *request.sub_requests()) {
            if (subRequest->feature_type_id() >= _core.featureTypes.size()) {
                failFatal(ErrorCode::Protocol, "feature type id out of range", requestId);
                return;
            }
            // checkFeatureRequest guarantees a mask in 1..kFeatureStoreMaskAll; the table says which masks the type
            // has, with -1 for a mask that names a store the type lacks.
            const int64_t rowBytes = _core.featureRowBytes[subRequest->feature_type_id()][subRequest->store_mask()];
            if (rowBytes < 0) {
                failFatal(ErrorCode::Protocol, "a feature request names a store the type does not have", requestId);
                return;
            }
            const uint64_t subRowCount = sizeOf(subRequest->ids());
            uint64_t subRowsBytes = 0;
            if (__builtin_mul_overflow(subRowCount, static_cast<uint64_t>(rowBytes), &subRowsBytes) ||
                __builtin_add_overflow(rowsBytes, subRowsBytes, &rowsBytes)) {
                failFatal(ErrorCode::Protocol, "the feature response size overflows", requestId);
                return;
            }
            rowCount += static_cast<int64_t>(subRowCount);
            work->entries.push_back(FeatureEntry{subRequest->sub_request_id(),
                                                 subRequest->feature_type_id(),
                                                 subRequest->store_mask(),
                                                 idsOf(subRequest->ids()),
                                                 subRowCount,
                                                 static_cast<uint64_t>(rowBytes)});
        }
        work->frameBytes = frameBytesBound(work->entries.size(), rowsBytes);
        // The whole response is one FlatBuffer, so it must also fit the format's 2^31 - 8 bytes.
        if (work->frameBytes > std::min(_core.config.maxFrameBytes, kMaxFrameBytes)) {
            failFatal(ErrorCode::Protocol,
                      "the feature response would have about " + std::to_string(work->frameBytes) +
                          " bytes, over the frame limit of " +
                          std::to_string(std::min(_core.config.maxFrameBytes, kMaxFrameBytes)),
                      requestId);
            return;
        }
        _core.counters.featureFrames.fetch_add(1);
        _core.counters.featureSubRequests.fetch_add(static_cast<int64_t>(work->entries.size()));
        _core.counters.featureRows.fetch_add(rowCount);
        ++_framesInService;
        FeatureBudget::Acquisition acquisition{};
        try {
            acquisition = _core.featureBudget.acquire(
                work->frameBytes, [self = shared_from_this(), work] { self->postFeatureGather(work); });
        } catch (const std::bad_alloc&) {
            closeNow(); // cannot even queue the request
            return;
        }
        if (acquisition.grantedNow) {
            postFeatureGather(work);
            return;
        }
        work->waitingTicket = acquisition.ticket;
        _waitingTickets.insert(acquisition.ticket);
    }

    // Any thread: the budget has granted work->frameBytes, which are returned when the response is written, dropped or
    // abandoned. Never throws; if the pool cannot take the task the bytes go back and the frame is not answered.
    void postFeatureGather(const std::shared_ptr<FeatureWork>& work) noexcept {
        try {
            asio::post(_core.featurePool, [self = shared_from_this(), work] { self->gatherOnFeatureThread(work); });
        } catch (...) {
            _core.featureBudget.release(work->frameBytes);
        }
    }

    // Runs on the feature pool. Never throws: the pool would terminate the process.
    void gatherOnFeatureThread(const std::shared_ptr<FeatureWork>& work) noexcept {
        const auto start = std::chrono::steady_clock::now();
        std::shared_ptr<const SendBuffer> buffer;
        bool failed = true;
        if (_abandoned.load()) { // the connection has closed: skip the work, the strand returns the bytes
            _core.counters.featureGathersSkipped.fetch_add(1);
        } else {
            try {
                buffer = gatherFrame(*work);
                failed = false;
            } catch (const std::exception& exception) {
                buffer = makeLookupErrorBuffer(work->requestId, exception.what());
            } catch (...) {
                buffer = makeLookupErrorBuffer(work->requestId, "unknown error");
            }
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        _core.counters.featureGatherMicroseconds.fetch_add(
            std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
        try {
            asio::post(_socket.get_executor(),
                       [self = shared_from_this(), work, buffer = std::move(buffer), failed]() mutable {
                           self->onFeatureResponseReady(*work, std::move(buffer), failed);
                       });
        } catch (...) {
            _core.featureBudget.release(work->frameBytes);
        }
    }

    // Builds the whole response frame, gathering each sub-request's rows, store by store, straight from the stores into
    // the builder's uninitialized row vector.
    //
    // Why every write is in bounds: CreateUninitializedVector returns a block of exactly rowCount x rowBytes bytes
    // (overflow-checked in handleFeatureRequest). Row i of a store at byte offset o (the sum of the widths of the
    // stores before it in the mask) writes [o, o + store.rowBytes) of that row, and o + store.rowBytes <= rowBytes
    // because rowBytes is the sum of the widths of the stores in the mask. Destination rows are i itself
    // (destinationRows = nullptr), so i < rowCount. The block pointer is used before the builder is touched again,
    // and the builder is sized to frameBytesBound, so it does not grow.
    std::shared_ptr<const SendBuffer> gatherFrame(const FeatureWork& work) const {
        flatbuffers::FlatBufferBuilder builder(static_cast<size_t>(work.frameBytes));
        std::vector<flatbuffers::Offset<wire::FeatureSubResponse>> offsets;
        offsets.reserve(work.entries.size());
        for (const FeatureEntry& entry : work.entries) {
            const ValidatedFeatureType& type = _core.featureTypes[entry.featureTypeId];
            uint8_t* subRows = nullptr;
            const auto rows = builder.CreateUninitializedVector<uint8_t>(
                static_cast<size_t>(entry.rowCount * entry.rowBytes), &subRows);
            const auto rowCount = static_cast<int64_t>(entry.rowCount);
            const auto rowStride = static_cast<int64_t>(entry.rowBytes);
            int64_t storeOffsetInRow = 0;
            for (int32_t storeIndex = 0; storeIndex < kFeatureStoreCount; ++storeIndex) {
                if ((entry.storeMask & featureStoreBit(static_cast<size_t>(storeIndex))) == 0) {
                    continue;
                }
                const std::optional<gigl::RegisteredFeatureColumns>& optionalStore = type.stores[storeIndex];
                if (!optionalStore.has_value()) {
                    throw std::logic_error("a feature request names a store the type does not have");
                }
                const gigl::RegisteredFeatureColumns& store = *optionalStore;
                if (storeOffsetInRow + store.rowBytes > rowStride) {
                    throw std::logic_error("a feature store does not fit in its row");
                }
                // An id that the store's id-to-row table names but this partition does not own gets whatever row the
                // table holds (row 0 in the test fixture): a silent wrong row, not an error. Client routing must send
                // each id to its owner exactly.
                if (rowCount > 0) {
                    gigl::gatherFeatureColumns(store,
                                               entry.ids,
                                               rowCount,
                                               /*destinationRows=*/nullptr,
                                               subRows + storeOffsetInRow,
                                               rowStride);
                }
                storeOffsetInRow += store.rowBytes;
            }
            offsets.push_back(wire::CreateFeatureSubResponse(
                builder, entry.subRequestId, /*status=*/0, entry.storeMask, entry.rowCount, entry.rowBytes, rows));
        }
        const auto body = wire::CreateFeatureResponse(builder, builder.CreateVector(offsets));
        return makeSendBuffer(finishFrame(builder, work.requestId, wire::Body::FeatureResponse, body.Union()));
    }

    // Null if even the small error frame cannot be allocated; the strand then closes the connection.
    static std::shared_ptr<const SendBuffer> makeLookupErrorBuffer(uint64_t requestId, const char* message) noexcept {
        try {
            return makeSendBuffer(encodeLookupError(requestId, message));
        } catch (...) {
            return nullptr;
        }
    }

    // On the strand. The budget of a response that is queued goes back when it has been written; in every other case
    // (a failed gather, a closing connection) it goes back here.
    void onFeatureResponseReady(const FeatureWork& work, std::shared_ptr<const SendBuffer> buffer, bool failed) {
        --_framesInService;
        _waitingTickets.erase(work.waitingTicket);
        const bool open = !_closing && !_closed;
        if (!failed && open) {
            enqueueBuffer(std::move(buffer), work.frameBytes);
            continueReading();
            return;
        }
        _core.featureBudget.release(work.frameBytes);
        if (!open) {
            return;
        }
        if (buffer == nullptr) {
            closeNow(); // no memory even for an error frame
            return;
        }
        enqueueBuffer(std::move(buffer), /*featureBudgetBytes=*/0);
        continueReading();
    }

    // Writing: one async_write at a time over a queue of send buffers. The front frame and the small frames behind it
    // (up to the limits in gatheredFrameCount) are written together in one gathered write; a large frame behind the
    // front one waits for the next write.
    // The frame's bytes are moved into the send buffer, not copied.
    void enqueueFrame(flatbuffers::DetachedBuffer frame) {
        try {
            enqueueBuffer(makeSendBuffer(std::move(frame)), /*featureBudgetBytes=*/0);
        } catch (const std::bad_alloc&) {
            closeNow();
        }
    }

    void enqueueBuffer(std::shared_ptr<const SendBuffer> buffer, uint64_t featureBudgetBytes) {
        _queuedResponseBytes += static_cast<uint64_t>(buffer->size());
        _writeQueue.push_back(QueuedFrame{std::move(buffer), featureBudgetBytes});
        if (!_writing) {
            writeNext();
        }
    }

    // Writes the front frames (one gathered write). The completion condition runs before the first write and after
    // every partial write, on the strand, and records the time: that is how write progress is measured for the stall
    // deadline. Each step writes at most kWriteStepBytes.
    void writeNext() {
        _writing = true;
        _lastWriteProgress = std::chrono::steady_clock::now();
        // Only a feature connection can pin the shared budget, so only it has a write deadline.
        if (_kind == ConnectionKind::Feature && !_writeStallTimerArmed) {
            armWriteStallTimer(_core.writeStallTimeout);
        }
        const size_t count =
            gatheredFrameCount(_writeQueue, [](const QueuedFrame& queued) { return queued.buffer->size(); });
        auto buffers = std::make_shared<std::vector<std::shared_ptr<const SendBuffer>>>();
        std::vector<asio::const_buffer> sequence;
        buffers->reserve(count);
        sequence.reserve(count);
        for (size_t index = 0; index < count; ++index) {
            buffers->push_back(_writeQueue[index].buffer);
            sequence.emplace_back(buffers->back()->data(), buffers->back()->size());
        }
        asio::async_write(
            _socket,
            sequence,
            [self = shared_from_this()](const asio::error_code& error, size_t /*bytesWrittenSoFar*/) -> size_t {
                if (error) {
                    return 0;
                }
                self->_lastWriteProgress = std::chrono::steady_clock::now();
                return kWriteStepBytes;
            },
            [self = shared_from_this(), buffers](const asio::error_code& error, size_t bytesWritten) {
                self->onWriteDone(error, bytesWritten, buffers->size());
            });
    }

    // On the strand. One timer wakes at most once per stall period while a write is outstanding. At expiry the
    // connection is closed if the write has made no progress for the whole period; otherwise the timer is armed
    // again for the rest of the period since the last progress. A closed connection cancels it.
    void armWriteStallTimer(std::chrono::steady_clock::duration delay) {
        _writeStallTimerArmed = true;
        _writeStallTimer.expires_after(delay);
        _writeStallTimer.async_wait(
            [self = shared_from_this()](const asio::error_code& error) { self->onWriteStallTimer(error); });
    }

    void onWriteStallTimer(const asio::error_code& error) {
        _writeStallTimerArmed = false;
        if (error || _closed || !_writing) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        const auto deadline = _lastWriteProgress + _core.writeStallTimeout;
        if (now >= deadline) {
            _core.counters.writeStallCloses.fetch_add(1);
            closeNow(); // returns the budget of every queued feature response
            return;
        }
        armWriteStallTimer(deadline - now);
    }

    void onWriteDone(const asio::error_code& error, size_t bytesWritten, size_t frameCount) {
        _writing = false;
        if (error || _closed) {
            closeNow();
            return;
        }
        _core.counters.bytesSent.fetch_add(static_cast<int64_t>(bytesWritten));
        for (size_t index = 0; index < frameCount; ++index) {
            const QueuedFrame& written = _writeQueue.front();
            const auto frameBytes = static_cast<uint64_t>(written.buffer->size());
            _queuedResponseBytes -= frameBytes;
            if (written.featureBudgetBytes > 0) {
                _core.counters.featureBytesSent.fetch_add(static_cast<int64_t>(frameBytes));
                _core.featureBudget.release(written.featureBudgetBytes);
            }
            _writeQueue.pop_front();
        }
        if (!_writeQueue.empty()) {
            writeNext();
            return;
        }
        if (_closeAfterFlush) {
            asio::error_code ignored;
            _socket.shutdown(asio::ip::tcp::socket::shutdown_send, ignored);
            closeNow();
            return;
        }
        continueReading();
    }

    // Queues ERROR, then closes once it and everything before it is written.
    void failFatal(ErrorCode errorCode, const std::string& message, uint64_t requestId) {
        if (_closing || _closed) {
            return;
        }
        _core.counters.protocolErrors.fetch_add(1);
        _closing = true;
        _closeAfterFlush = true;
        // This also runs from the out-of-memory handler: if even the small error frame cannot be built, close the
        // connection without it instead of letting the exception reach the IO thread, which aborts the process.
        try {
            enqueueFrame(encodeError(ErrorMessage{requestId, static_cast<uint32_t>(errorCode), message}));
        } catch (const std::bad_alloc&) {
            closeNow();
        }
    }

    void closeNow() {
        if (_closed) {
            return;
        }
        _closed = true;
        _closing = true;
        _abandoned.store(true);
        _core.counters.openConnections.fetch_sub(1);
        asio::error_code ignored;
        // shutdown sends the FIN even when a forked child still holds a copy of the descriptor; close alone would not.
        _socket.shutdown(asio::ip::tcp::socket::shutdown_both, ignored);
        _socket.close(ignored);
        _writeStallTimer.cancel();
        // First take all of this connection's gathers out of the budget queue at once, so that neither this nor the
        // release below can grant one of them (it would run a gather for a closed connection). A gather being gathered
        // gives its bytes back when it reaches the strand.
        _core.featureBudget.cancelAll(_waitingTickets);
        _waitingTickets.clear();
        // Every feature response still queued gives its budget back.
        for (const QueuedFrame& queued : _writeQueue) {
            if (queued.featureBudgetBytes > 0) {
                _core.featureBudget.release(queued.featureBudgetBytes);
            }
        }
        _writeQueue.clear();
        unregisterConnection(_core, shared_from_this());
    }

    ServerCore& _core;
    Socket _socket;
    std::vector<uint8_t> _inputBuffer = std::vector<uint8_t>(kInputBufferBytes);
    size_t _inputBegin = 0; // the buffered bytes are _inputBuffer[_inputBegin, _inputEnd)
    size_t _inputEnd = 0;
    std::vector<uint8_t> _payload;       // a frame too large for the input buffer
    const uint8_t* _frameData = nullptr; // the frame being handled: in _inputBuffer or _payload
    size_t _frameSize = 0;
    asio::steady_timer _writeStallTimer;
    bool _writeStallTimerArmed = false;
    std::chrono::steady_clock::time_point _lastWriteProgress{};
    size_t _trackedPayloadCapacity = 0;
    std::deque<QueuedFrame> _writeQueue;
    uint64_t _queuedResponseBytes = 0;
    int32_t _framesInService = 0;
    std::unordered_set<uint64_t> _waitingTickets; // budget tickets of this connection's gathers that are waiting
    std::atomic<bool> _abandoned{false};          // set by the strand when the connection closes; read by pool threads
    ConnectionKind _kind = ConnectionKind::Unknown;
    bool _reading = false;
    bool _writing = false;
    bool _closing = false;
    bool _closeAfterFlush = false;
    bool _closed = false;
};

} // namespace

class NeighborFetchServer::Impl {
public:
    explicit Impl(NeighborFetchServerConfig config) : _core{prepare(std::move(config))}, _creatorProcessId(::getpid()) {
        bindAndListen();
        acceptNext();
        try {
            for (int32_t i = 0; i < _core.config.ioThreads; ++i) {
                _ioThreads.emplace_back([this] {
                    try {
                        _core.ioContext.run();
                    } catch (const std::exception& exception) {
                        std::cerr << "NeighborFetchServer: an IO thread failed: " << exception.what() << std::endl;
                        std::abort();
                    } catch (...) {
                        std::cerr << "NeighborFetchServer: an IO thread failed with an unknown exception" << std::endl;
                        std::abort();
                    }
                });
            }
        } catch (...) {
            shutDown();
            throw;
        }
    }

    ~Impl() {
        try {
            shutDown();
        } catch (...) {
            // A destructor must not throw; the threads are already joined or the process is going away.
        }
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    [[nodiscard]] uint16_t port() const {
        return _port;
    }

    [[nodiscard]] pid_t creatorProcessId() const {
        return _creatorProcessId;
    }

    void stop() {
        if (::getpid() != _creatorProcessId) {
            throw std::runtime_error("NeighborFetchServer::stop called in a process other than the creator");
        }
        shutDown();
    }

    void runOnFeaturePoolForTesting(std::function<void()> task) {
        asio::post(_core.featurePool, std::move(task));
    }

    std::map<std::string, int64_t> takeCounters() {
        Counters& counters = _core.counters;
        return {{"frames", counters.frames.exchange(0)},
                {"sub_requests", counters.subRequests.exchange(0)},
                {"ids", counters.ids.exchange(0)},
                {"lookup_us", counters.lookupMicroseconds.exchange(0)},
                {"bytes_sent", counters.bytesSent.exchange(0)},
                {"bytes_received", counters.bytesReceived.exchange(0)},
                {"open_connections", counters.openConnections.load()},
                {"protocol_errors", counters.protocolErrors.exchange(0)},
                {"accept_errors", counters.acceptErrors.exchange(0)},
                {"feature_frames", counters.featureFrames.exchange(0)},
                {"feature_sub_requests", counters.featureSubRequests.exchange(0)},
                {"feature_rows", counters.featureRows.exchange(0)},
                {"feature_gather_us", counters.featureGatherMicroseconds.exchange(0)},
                {"feature_bytes_sent", counters.featureBytesSent.exchange(0)},
                {"feature_budget_waits", _core.featureBudget.takeWaitCount()},
                {"feature_gathers_skipped", counters.featureGathersSkipped.exchange(0)},
                {"write_stall_closes", counters.writeStallCloses.exchange(0)},
                {"request_buffer_bytes", counters.requestBufferBytes.load()},
                {"feature_budget_bytes_in_use", static_cast<int64_t>(_core.featureBudget.bytesInUse())}};
    }

private:
    static NeighborFetchServerConfig prepare(NeighborFetchServerConfig config) {
        validateConfig(config);
        if (config.seed.has_value()) {
            gigl::setRandomSeed(*config.seed);
        }
        return config;
    }

    void bindAndListen() {
        try {
            const asio::ip::tcp::endpoint endpoint(asio::ip::make_address(_core.config.bindHost), _core.config.port);
            _core.acceptor.open(endpoint.protocol());
            setCloseOnExec(_core.acceptor.native_handle());
            _core.acceptor.set_option(asio::ip::tcp::acceptor::reuse_address(true));
            _core.acceptor.bind(endpoint);
            _core.acceptor.listen();
            _port = _core.acceptor.local_endpoint().port();
        } catch (const asio::system_error& error) {
            throw std::runtime_error(std::string("NeighborFetchServer: cannot listen on ") + _core.config.bindHost +
                                     ":" + std::to_string(_core.config.port) + ": " + error.what());
        }
    }

    // Runs on the acceptor's strand.
    void acceptNext() {
        _core.acceptor.async_accept(
            asio::make_strand(_core.ioContext),
            [this](const asio::error_code& error, Socket socket) { onAccept(error, std::move(socket)); });
    }

    void onAccept(const asio::error_code& error, Socket socket) {
        if (error == asio::error::operation_aborted) {
            return;
        }
        if (error) {
            // A transient failure such as running out of file descriptors: count it, say so (at most once a
            // minute), and try again shortly.
            _core.counters.acceptErrors.fetch_add(1);
            logAcceptError(error);
            _core.acceptRetryTimer.expires_after(kAcceptRetryDelay);
            _core.acceptRetryTimer.async_wait([this](const asio::error_code& timerError) {
                if (!timerError) {
                    acceptNext();
                }
            });
            return;
        }
        setCloseOnExecAndNoDelay(socket);
        const auto connection = std::make_shared<Connection>(_core, std::move(socket));
        if (registerConnection(_core, connection)) {
            connection->start();
        }
        acceptNext();
    }

    // Runs on the acceptor's strand, so the log time needs no lock.
    void logAcceptError(const asio::error_code& error) {
        const auto now = std::chrono::steady_clock::now();
        if (_hasLoggedAcceptError && now - _lastAcceptErrorLog < kAcceptErrorLogInterval) {
            return;
        }
        _hasLoggedAcceptError = true;
        _lastAcceptErrorLog = now;
        std::cerr << "NeighborFetchServer: accept failed with errno " << error.value() << " (" << error.message()
                  << "); retrying every " << kAcceptRetryDelay.count()
                  << " ms. Too many open files (EMFILE) means the process file descriptor limit is too low."
                  << std::endl;
    }

    // Idempotent. Callers other than the destructor have checked the process id.
    void shutDown() {
        const std::lock_guard<std::mutex> stopGuard(_stopMutex);
        if (_stopped) {
            return;
        }
        _stopped = true;

        std::vector<std::shared_ptr<Connection>> openConnections;
        {
            const std::lock_guard<std::mutex> lock(_core.connectionsMutex);
            _core.stopping = true;
            openConnections.assign(_core.connections.begin(), _core.connections.end());
        }
        if (!_ioThreads.empty()) {
            closeAcceptor();
            for (const std::shared_ptr<Connection>& connection : openConnections) {
                asio::post(connection->executor(), [connection] { connection->beginGoodbye(); });
            }
            if (!waitForConnectionsToClose(kGracefulCloseWait)) {
                std::vector<std::shared_ptr<Connection>> stragglers;
                {
                    const std::lock_guard<std::mutex> lock(_core.connectionsMutex);
                    stragglers.assign(_core.connections.begin(), _core.connections.end());
                }
                for (const std::shared_ptr<Connection>& connection : stragglers) {
                    asio::post(connection->executor(), [connection] { connection->forceClose(); });
                }
                waitForConnectionsToClose(kForcedCloseWait);
            }
        }
        _core.lookupPool.join();
        _core.featurePool.join();
        _core.ioContext.stop();
        for (std::thread& thread : _ioThreads) {
            thread.join();
        }
        _ioThreads.clear();
        asio::error_code ignored;
        _core.acceptor.close(ignored);
        const std::lock_guard<std::mutex> lock(_core.connectionsMutex);
        _core.connections.clear();
    }

    void closeAcceptor() {
        std::promise<void> closed;
        asio::post(_core.acceptor.get_executor(), [this, &closed] {
            asio::error_code ignored;
            _core.acceptRetryTimer.cancel();
            // On Linux this stops the listener for every holder of the descriptor, including a forked child's copy.
            ::shutdown(_core.acceptor.native_handle(), SHUT_RDWR);
            _core.acceptor.close(ignored);
            closed.set_value();
        });
        closed.get_future().wait();
    }

    bool waitForConnectionsToClose(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(_core.connectionsMutex);
        return _core.connectionsChanged.wait_for(lock, timeout, [this] { return _core.connections.empty(); });
    }

    ServerCore _core;
    std::vector<std::thread> _ioThreads;
    std::mutex _stopMutex;
    bool _stopped = false;                                     // guarded by _stopMutex
    bool _hasLoggedAcceptError = false;                        // acceptor strand only
    std::chrono::steady_clock::time_point _lastAcceptErrorLog; // acceptor strand only
    uint16_t _port = 0;
    pid_t _creatorProcessId;
};

NeighborFetchServer::NeighborFetchServer(NeighborFetchServerConfig config)
    : _impl(std::make_unique<Impl>(std::move(config))) {}

NeighborFetchServer::~NeighborFetchServer() {
    if (_impl == nullptr) {
        return;
    }
    if (::getpid() != _impl->creatorProcessId()) {
        // A forked child owns copies of the server's memory but none of its threads. Joining would hang, and
        // destroying a joinable std::thread would terminate, so leak the whole object.
        static_cast<void>(_impl.release());
    }
    // In the creating process the Impl destructor stops and joins.
}

uint16_t NeighborFetchServer::port() const {
    return _impl->port();
}

void NeighborFetchServer::stop() {
    _impl->stop();
}

void NeighborFetchServer::runOnFeaturePoolForTesting(std::function<void()> task) {
    _impl->runOnFeaturePoolForTesting(std::move(task));
}

std::map<std::string, int64_t> NeighborFetchServer::takeCounters() {
    return _impl->takeCounters();
}

} // namespace gigl::networking
