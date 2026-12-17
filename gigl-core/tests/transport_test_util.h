// FLATBUFFERS_TEST_UTIL_READY
// Helpers shared by the neighbor and feature fetch server and client tests: a blocking raw test socket, servers that
// misbehave on purpose, a small partitioned test graph and small partitioned feature stores. Header-only; include it
// from one translation unit per test binary.

#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <torch/torch.h>

#include <asio.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "networking/feature_fetch_client.h"
#include "networking/feature_types.h"
#include "networking/neighbor_fetch_client.h"
#include "networking/neighbor_fetch_server.h"
#include "networking/partition_routing.h"
#include "networking/wire_format.h"
#include "sampling/neighbor_lookup.h"

namespace gigl::networking::test {

// A frame read off a socket and verified, owning its 8-byte-aligned bytes.
struct TestFrame {
    std::shared_ptr<std::vector<uint64_t>> words;
    size_t bytes = 0;

    const uint8_t* data() const {
        return reinterpret_cast<const uint8_t*>(words->data());
    }
    const wire::Frame& root() const {
        return *wire::GetSizePrefixedFrame(data());
    }
    wire::Body type() const {
        return root().body_type();
    }
    uint64_t requestId() const {
        return root().request_id();
    }
};

// Verifies bytes [data, data+size) (copied into aligned storage); throws std::runtime_error on a bad prefix or verify
// failure.
inline TestFrame makeTestFrame(const uint8_t* data, size_t size) {
    if (size < kFramePrefixBytes) {
        throw std::runtime_error("makeTestFrame: shorter than the size prefix");
    }
    uint64_t frameBytes = 0;
    const DecodeResult prefixResult = decodeFramePrefix(data, kMaxFrameBytes, frameBytes);
    if (prefixResult.status != DecodeStatus::Ok) {
        throw std::runtime_error("makeTestFrame: bad prefix: " + prefixResult.errorMessage);
    }
    if (frameBytes != size) {
        throw std::runtime_error("makeTestFrame: the prefix says " + std::to_string(frameBytes) + " bytes, got " +
                                 std::to_string(size));
    }
    TestFrame frame;
    frame.words = std::make_shared<std::vector<uint64_t>>((size + 7) / 8);
    frame.bytes = size;
    std::memcpy(frame.words->data(), data, size);
    std::string error;
    if (verifyFrame(frame.data(), frame.bytes, error) == nullptr) {
        throw std::runtime_error("makeTestFrame: " + error);
    }
    return frame;
}

inline std::vector<uint8_t> toBytes(const flatbuffers::DetachedBuffer& buffer) {
    return std::vector<uint8_t>(buffer.data(), buffer.data() + buffer.size());
}

struct TestNeighborSubResponse {
    uint64_t subRequestId;
    uint32_t status;
    std::vector<int64_t> counts, neighbors, edgeIds;
};

struct TestFeatureSubResponse {
    uint64_t subRequestId;
    uint32_t status;
    uint32_t storeMask;
    uint64_t rowCount;
    uint64_t rowBytes;
    std::vector<uint8_t> rows;
};

inline flatbuffers::DetachedBuffer encodeTestNeighborResponse(
    uint64_t requestId, bool withEdgeIds, const std::vector<TestNeighborSubResponse>& subResponses) {
    flatbuffers::FlatBufferBuilder builder(1024);
    std::vector<flatbuffers::Offset<wire::NeighborSubResponse>> entries;
    for (const TestNeighborSubResponse& subResponse : subResponses) {
        const auto counts = builder.CreateVector(subResponse.counts.data(), subResponse.counts.size());
        const auto neighbors = builder.CreateVector(subResponse.neighbors.data(), subResponse.neighbors.size());
        flatbuffers::Offset<flatbuffers::Vector<int64_t>> edgeIds = 0;
        if (withEdgeIds && subResponse.status == 0) {
            edgeIds = builder.CreateVector(subResponse.edgeIds.data(), subResponse.edgeIds.size());
        }
        entries.push_back(wire::CreateNeighborSubResponse(
            builder, subResponse.subRequestId, subResponse.status, counts, neighbors, edgeIds));
    }
    const auto body = wire::CreateNeighborResponse(builder, withEdgeIds, builder.CreateVector(entries));
    return finishFrame(builder, requestId, wire::Body::NeighborResponse, body.Union());
}

inline flatbuffers::DetachedBuffer encodeTestFeatureResponse(uint64_t requestId,
                                                             const std::vector<TestFeatureSubResponse>& subResponses) {
    flatbuffers::FlatBufferBuilder builder(1024);
    std::vector<flatbuffers::Offset<wire::FeatureSubResponse>> entries;
    for (const TestFeatureSubResponse& subResponse : subResponses) {
        const auto rows = builder.CreateVector(subResponse.rows.data(), subResponse.rows.size());
        entries.push_back(wire::CreateFeatureSubResponse(builder,
                                                         subResponse.subRequestId,
                                                         subResponse.status,
                                                         subResponse.storeMask,
                                                         subResponse.rowCount,
                                                         subResponse.rowBytes,
                                                         rows));
    }
    const auto body = wire::CreateFeatureResponse(builder, builder.CreateVector(entries));
    return finishFrame(builder, requestId, wire::Body::FeatureResponse, body.Union());
}

inline std::vector<int64_t> toInt64s(const flatbuffers::Vector<int64_t>* vector) {
    if (vector == nullptr) {
        return {};
    }
    return std::vector<int64_t>(vector->begin(), vector->end());
}

inline std::vector<NeighborSubRequest> toNeighborSubRequests(const wire::NeighborRequest& request) {
    std::vector<NeighborSubRequest> subRequests;
    if (request.sub_requests() == nullptr) {
        return subRequests;
    }
    for (const wire::NeighborSubRequest* entry : *request.sub_requests()) {
        subRequests.push_back(NeighborSubRequest{entry->sub_request_id(),
                                                 entry->edge_type_id(),
                                                 entry->requested_neighbors_per_id(),
                                                 toInt64s(entry->ids())});
    }
    return subRequests;
}

inline std::vector<FeatureSubRequest> toFeatureSubRequests(const wire::FeatureRequest& request) {
    std::vector<FeatureSubRequest> subRequests;
    if (request.sub_requests() == nullptr) {
        return subRequests;
    }
    for (const wire::FeatureSubRequest* entry : *request.sub_requests()) {
        subRequests.push_back(FeatureSubRequest{
            entry->sub_request_id(), entry->feature_type_id(), entry->store_mask(), toInt64s(entry->ids())});
    }
    return subRequests;
}

inline std::vector<TestNeighborSubResponse> toNeighborSubResponses(const wire::NeighborResponse& response) {
    std::vector<TestNeighborSubResponse> subResponses;
    if (response.sub_responses() == nullptr) {
        return subResponses;
    }
    for (const wire::NeighborSubResponse* entry : *response.sub_responses()) {
        subResponses.push_back(TestNeighborSubResponse{entry->sub_request_id(),
                                                       entry->status(),
                                                       toInt64s(entry->counts()),
                                                       toInt64s(entry->neighbors()),
                                                       toInt64s(entry->edge_ids())});
    }
    return subResponses;
}

inline std::vector<TestFeatureSubResponse> toFeatureSubResponses(const wire::FeatureResponse& response) {
    std::vector<TestFeatureSubResponse> subResponses;
    if (response.sub_responses() == nullptr) {
        return subResponses;
    }
    for (const wire::FeatureSubResponse* entry : *response.sub_responses()) {
        std::vector<uint8_t> rows;
        if (entry->rows() != nullptr) {
            rows.assign(entry->rows()->begin(), entry->rows()->end());
        }
        subResponses.push_back(TestFeatureSubResponse{entry->sub_request_id(),
                                                      entry->status(),
                                                      entry->store_mask(),
                                                      entry->row_count(),
                                                      entry->row_bytes(),
                                                      std::move(rows)});
    }
    return subResponses;
}

// A blocking client socket. Every read has a timeout; a timeout throws, which fails the test.
class TestSocket {
public:
    // receiveBufferBytes > 0 sets SO_RCVBUF before connecting, so a test that never reads can rely on the kernel
    // holding only a few hundred KiB of what the peer writes.
    TestSocket(const std::string& host, uint16_t port, int receiveBufferBytes = 0) {
        _fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (_fd < 0) {
            throw std::runtime_error("TestSocket: socket() failed");
        }
        if (receiveBufferBytes > 0) {
            ::setsockopt(_fd, SOL_SOCKET, SO_RCVBUF, &receiveBufferBytes, sizeof(receiveBufferBytes));
        }
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(port);
        if (::inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1) {
            ::close(_fd);
            throw std::runtime_error("TestSocket: bad host " + host);
        }
        if (::connect(_fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
            const int connectError = errno;
            ::close(_fd);
            throw std::runtime_error(std::string("TestSocket: connect failed: ") + std::strerror(connectError));
        }
        const int enable = 1;
        ::setsockopt(_fd, IPPROTO_TCP, TCP_NODELAY, &enable, sizeof(enable));
    }

    ~TestSocket() {
        if (_fd >= 0) {
            ::close(_fd);
        }
    }

    TestSocket(const TestSocket&) = delete;
    TestSocket& operator=(const TestSocket&) = delete;

    void sendBytes(const std::vector<uint8_t>& bytes) {
        size_t sent = 0;
        while (sent < bytes.size()) {
            const ssize_t written = ::send(_fd, bytes.data() + sent, bytes.size() - sent, MSG_NOSIGNAL);
            if (written < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(std::string("TestSocket: send failed: ") + std::strerror(errno));
            }
            sent += static_cast<size_t>(written);
        }
    }

    // The next frame, verified; std::nullopt on EOF. Throws on a timeout or on bytes that are not a frame.
    std::optional<TestFrame> readFrame(std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        std::vector<uint8_t> prefix(kFramePrefixBytes);
        if (!readExactly(prefix.data(), prefix.size(), deadline)) {
            return std::nullopt;
        }
        uint64_t frameBytes = 0;
        const DecodeResult prefixResult = decodeFramePrefix(prefix.data(), /*maxFrameBytes=*/1ULL << 30, frameBytes);
        if (prefixResult.status != DecodeStatus::Ok) {
            throw std::runtime_error("TestSocket: the server sent a bad frame prefix: " + prefixResult.errorMessage);
        }
        std::vector<uint8_t> bytes(frameBytes);
        std::memcpy(bytes.data(), prefix.data(), prefix.size());
        if (!readExactly(bytes.data() + prefix.size(), bytes.size() - prefix.size(), deadline)) {
            return std::nullopt;
        }
        return makeTestFrame(bytes.data(), bytes.size());
    }

    // Reads between 1 and `capacity` bytes. nullopt on timeout, 0 on EOF.
    std::optional<ssize_t> readSome(uint8_t* buffer, size_t capacity, std::chrono::milliseconds timeout) {
        return receiveSome(buffer, capacity, std::chrono::steady_clock::now() + timeout);
    }

    // The bytes the kernel has received and the test has not read yet.
    int availableBytes() const {
        int available = 0;
        ::ioctl(_fd, FIONREAD, &available);
        return available;
    }

    // True when EOF arrives within the timeout. Bytes that arrive first are discarded.
    bool isClosedByPeer(std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        std::vector<uint8_t> discard(4096);
        while (true) {
            const std::optional<ssize_t> received = receiveSome(discard.data(), discard.size(), deadline);
            if (!received.has_value()) {
                return false;
            }
            if (*received == 0) {
                return true;
            }
        }
    }

private:
    // nullopt on timeout, 0 on EOF (including a connection reset), else the byte count.
    std::optional<ssize_t> receiveSome(uint8_t* buffer,
                                       size_t capacity,
                                       std::chrono::steady_clock::time_point deadline) {
        while (true) {
            const auto remaining =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
            if (remaining.count() <= 0) {
                return std::nullopt;
            }
            pollfd pollDescriptor{/*fd=*/_fd, /*events=*/POLLIN, /*revents=*/0};
            const int ready = ::poll(&pollDescriptor, 1, static_cast<int>(remaining.count()));
            if (ready < 0 && errno == EINTR) {
                continue;
            }
            if (ready == 0) {
                return std::nullopt;
            }
            const ssize_t received = ::recv(_fd, buffer, capacity, 0);
            if (received < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (errno == ECONNRESET) {
                    return 0;
                }
                throw std::runtime_error(std::string("TestSocket: recv failed: ") + std::strerror(errno));
            }
            return received;
        }
    }

    // false on EOF before byteCount bytes arrived; throws on a timeout.
    bool readExactly(uint8_t* buffer, size_t byteCount, std::chrono::steady_clock::time_point deadline) {
        size_t received = 0;
        while (received < byteCount) {
            const std::optional<ssize_t> chunk = receiveSome(buffer + received, byteCount - received, deadline);
            if (!chunk.has_value()) {
                throw std::runtime_error("TestSocket: timed out waiting for bytes");
            }
            if (*chunk == 0) {
                return false;
            }
            received += static_cast<size_t>(*chunk);
        }
        return true;
    }

    int _fd = -1;
};

struct TestCsr {
    std::string key;
    torch::Tensor indptr;
    torch::Tensor indices;
    torch::Tensor edgeIds;
    int64_t compressedIdOffset;
};

inline constexpr int64_t kTestNodeCount = 12;

// Partition p of an n-partition graph. Edge type "a": node i -> (i+1)%N, (i+3)%N, edge ids 2i and 2i+1. Edge type "b":
// node i -> (i+2)%N, edge id i. N = 12 nodes, node i owned by partition i % n, and partition p holds the rows of its
// own nodes only, indexed by global id (compressedIdOffset 0; rows of other nodes are empty). The edge id of an edge
// is its position in the global COO (sorted by source node).
inline std::vector<TestCsr> makeTestPartition(int32_t partitionIndex, int32_t numPartitions) {
    struct EdgeTypeShape {
        const char* key;
        std::vector<int64_t> offsets;
    };
    const std::vector<EdgeTypeShape> shapes{{/*key=*/"a", /*offsets=*/{1, 3}}, {/*key=*/"b", /*offsets=*/{2}}};
    std::vector<TestCsr> csrs;
    for (const EdgeTypeShape& shape : shapes) {
        const int64_t degree = static_cast<int64_t>(shape.offsets.size());
        std::vector<int64_t> indptr{0};
        std::vector<int64_t> indices;
        std::vector<int64_t> edgeIds;
        for (int64_t node = 0; node < kTestNodeCount; ++node) {
            if (node % numPartitions == partitionIndex) {
                for (int64_t position = 0; position < degree; ++position) {
                    indices.push_back((node + shape.offsets[position]) % kTestNodeCount);
                    edgeIds.push_back(node * degree + position);
                }
            }
            indptr.push_back(static_cast<int64_t>(indices.size()));
        }
        csrs.push_back(TestCsr{shape.key,
                               torch::tensor(indptr, torch::kLong),
                               torch::tensor(indices, torch::kLong),
                               torch::tensor(edgeIds, torch::kLong),
                               /*compressedIdOffset=*/0});
    }
    return csrs;
}

// The whole 12-node graph as one partition: the reference for lookupNeighbors comparisons.
inline std::vector<TestCsr> makeWholeTestGraph() {
    return makeTestPartition(/*partitionIndex=*/0, /*numPartitions=*/1);
}

inline std::vector<ServedEdgeType> toServedEdgeTypes(const std::vector<TestCsr>& csrs) {
    std::vector<ServedEdgeType> served;
    for (const TestCsr& csr : csrs) {
        served.push_back(ServedEdgeType{csr.key, csr.indptr, csr.indices, csr.edgeIds, csr.compressedIdOffset});
    }
    return served;
}

// The TestCsrs as client edge types, all routed with the book of node type `sourceNodeTypeIndex` (0 for the
// one-node-type test graph).
inline std::vector<LocalEdgeType> toLocalEdgeTypes(const std::vector<TestCsr>& csrs, int32_t sourceNodeTypeIndex = 0) {
    std::vector<LocalEdgeType> edgeTypes;
    for (const TestCsr& csr : csrs) {
        edgeTypes.push_back(
            LocalEdgeType{csr.key, csr.indptr, csr.indices, csr.edgeIds, csr.compressedIdOffset, sourceNodeTypeIndex});
    }
    return edgeTypes;
}

// The owner table of makeTestPartition: node i belongs to partition i % numPartitions.
inline PartitionBookView makeTestBook(int32_t numPartitions) {
    return PartitionBookView::fromTensor(torch::arange(kTestNodeCount, torch::kLong) % numPartitions);
}

// A port on 127.0.0.1 that was bound and then closed, so a connect is refused.
inline uint16_t closedLocalPort() {
    asio::io_context ioContext;
    asio::ip::tcp::acceptor acceptor(
        ioContext, asio::ip::tcp::endpoint(asio::ip::make_address(/*str=*/"127.0.0.1"), /*port_num=*/0));
    const uint16_t port = acceptor.local_endpoint().port();
    acceptor.close();
    return port;
}

namespace test_server_detail {

inline constexpr uint64_t kTestMaxFrameBytes = kDefaultMaxFrameBytes;

// One accepted connection of a test server. All of its handlers run on the server's single IO thread.
class TestConnection : public std::enable_shared_from_this<TestConnection> {
public:
    // Called for each frame. Returns whether to keep reading from this connection.
    using FrameHandler = std::function<bool(const std::shared_ptr<TestConnection>&, const TestFrame&)>;

    TestConnection(asio::ip::tcp::socket socket, FrameHandler handler)
        : _socket(std::move(socket)), _handler(std::move(handler)) {}

    void start() {
        readPrefix();
    }

    void send(std::vector<uint8_t> frame) {
        _writeQueue.push_back(std::make_shared<std::vector<uint8_t>>(std::move(frame)));
        if (_writeQueue.size() == 1) {
            writeNext();
        }
    }

    void send(const flatbuffers::DetachedBuffer& frame) {
        send(toBytes(frame));
    }

    void close() {
        asio::error_code ignored;
        _socket.close(ignored);
    }

    asio::any_io_executor executor() {
        return _socket.get_executor();
    }

private:
    void writeNext() {
        auto self = shared_from_this();
        asio::async_write(_socket, asio::buffer(*_writeQueue.front()), [self](asio::error_code error, size_t) {
            if (error) {
                return;
            }
            self->_writeQueue.pop_front();
            if (!self->_writeQueue.empty()) {
                self->writeNext();
            }
        });
    }

    void readPrefix() {
        auto self = shared_from_this();
        asio::async_read(_socket, asio::buffer(_prefixBytes), [self](asio::error_code error, size_t) {
            if (error) {
                return;
            }
            uint64_t frameBytes = 0;
            const DecodeResult result = decodeFramePrefix(self->_prefixBytes.data(), kTestMaxFrameBytes, frameBytes);
            if (result.status != DecodeStatus::Ok) {
                return;
            }
            self->_frame.assign(frameBytes, 0);
            std::memcpy(self->_frame.data(), self->_prefixBytes.data(), kFramePrefixBytes);
            asio::async_read(self->_socket,
                             asio::buffer(self->_frame.data() + kFramePrefixBytes, frameBytes - kFramePrefixBytes),
                             [self](asio::error_code error, size_t) {
                                 if (error) {
                                     return;
                                 }
                                 std::optional<TestFrame> frame;
                                 try {
                                     frame = makeTestFrame(self->_frame.data(), self->_frame.size());
                                 } catch (const std::runtime_error&) {
                                     return; // not a valid frame: stop reading
                                 }
                                 if (self->_handler(self, *frame)) {
                                     self->readPrefix();
                                 }
                             });
        });
    }

    asio::ip::tcp::socket _socket;
    FrameHandler _handler;
    std::array<uint8_t, kFramePrefixBytes> _prefixBytes{};
    std::vector<uint8_t> _frame;
    std::deque<std::shared_ptr<std::vector<uint8_t>>> _writeQueue;
};

// Accepts connections on 127.0.0.1 and gives each frame to `handler`, all on one IO thread of its own.
class TestFrameServer {
public:
    explicit TestFrameServer(TestConnection::FrameHandler handler)
        : _handler(std::move(handler)),
          _acceptor(_ioContext, asio::ip::tcp::endpoint(asio::ip::make_address(/*str=*/"127.0.0.1"), /*port_num=*/0)) {
        _port = _acceptor.local_endpoint().port();
        acceptNext();
        _thread = std::thread([this] { _ioContext.run(); });
    }

    ~TestFrameServer() {
        std::promise<void> closed;
        asio::post(_ioContext, [this, &closed] {
            asio::error_code ignored;
            _acceptor.close(ignored);
            for (const std::shared_ptr<TestConnection>& connection : _connections) {
                connection->close();
            }
            _connections.clear();
            closed.set_value();
        });
        closed.get_future().wait();
        _ioContext.stop();
        _thread.join();
    }

    TestFrameServer(const TestFrameServer&) = delete;
    TestFrameServer& operator=(const TestFrameServer&) = delete;

    uint16_t port() const {
        return _port;
    }

    // Runs `task` on the server's IO thread.
    void post(std::function<void()> task) {
        asio::post(_ioContext, std::move(task));
    }

private:
    void acceptNext() {
        _acceptor.async_accept([this](asio::error_code error, asio::ip::tcp::socket socket) {
            if (error) {
                return;
            }
            const auto connection = std::make_shared<TestConnection>(std::move(socket), _handler);
            _connections.push_back(connection);
            connection->start();
            acceptNext();
        });
    }

    TestConnection::FrameHandler _handler;
    asio::io_context _ioContext;
    asio::ip::tcp::acceptor _acceptor;
    uint16_t _port = 0;
    std::vector<std::shared_ptr<TestConnection>> _connections; // IO thread only
    std::thread _thread;
};

} // namespace test_server_detail

// Accepts connections and never writes a byte. Optionally answers HELLO or FEATURE_HELLO with HELLO_ACK for
// `partitionIndex` and then goes silent. `schemaFingerprint` is accepted for the caller's convenience and is not
// checked: the server always acknowledges.
class SilentTestServer {
public:
    SilentTestServer(bool answerHello, int32_t partitionIndex, uint64_t schemaFingerprint)
        : _server([answerHello, partitionIndex](const std::shared_ptr<test_server_detail::TestConnection>& connection,
                                                const TestFrame& frame) {
              if (answerHello && (frame.type() == wire::Body::Hello || frame.type() == wire::Body::FeatureHello)) {
                  connection->send(encodeHelloAck(
                      frame.requestId(),
                      HelloAckMessage{static_cast<uint32_t>(partitionIndex), test_server_detail::kTestMaxFrameBytes}));
              }
              return false; // go silent: read nothing more
          }) {}

    uint16_t port() const {
        return _server.port();
    }

private:
    test_server_detail::TestFrameServer _server;
};

// A correct server for one partition of makeTestPartition that answers HELLO at once and every NEIGHBOR_REQUEST after
// `replyDelay`, with the same contents NeighborFetchServer would send (lookupNeighbors over the partition). It uses
// its own Asio thread and no NeighborFetchServer code, so the client tests do not depend on server timing.
class DelayedTestServer {
public:
    DelayedTestServer(int32_t partitionIndex, int32_t numPartitions, std::chrono::milliseconds replyDelay)
        : _state(makeState(partitionIndex, numPartitions, replyDelay)), _server(makeHandler(_state)) {}

    uint16_t port() const {
        return _server.port();
    }

private:
    struct State {
        int32_t partitionIndex;
        std::chrono::milliseconds replyDelay;
        std::vector<RegisteredCsr> csrsWithEdgeIds;
        std::vector<RegisteredCsr> csrsWithoutEdgeIds;
    };

    static std::shared_ptr<State> makeState(int32_t partitionIndex,
                                            int32_t numPartitions,
                                            std::chrono::milliseconds replyDelay) {
        auto state = std::make_shared<State>();
        state->partitionIndex = partitionIndex;
        state->replyDelay = replyDelay;
        for (const TestCsr& csr : makeTestPartition(partitionIndex, numPartitions)) {
            for (const bool withEdge : {true, false}) {
                std::vector<RegisteredCsr>& target = withEdge ? state->csrsWithEdgeIds : state->csrsWithoutEdgeIds;
                target.push_back(makeRegisteredCsr(csr.indptr,
                                                   csr.indices,
                                                   csr.edgeIds,
                                                   /*edgeWeights=*/std::nullopt,
                                                   csr.compressedIdOffset,
                                                   withEdge));
            }
        }
        return state;
    }

    static test_server_detail::TestConnection::FrameHandler makeHandler(const std::shared_ptr<State>& state) {
        return [state](const std::shared_ptr<test_server_detail::TestConnection>& connection, const TestFrame& frame) {
            if (frame.type() == wire::Body::Hello) {
                connection->send(encodeHelloAck(frame.requestId(),
                                                HelloAckMessage{static_cast<uint32_t>(state->partitionIndex),
                                                                test_server_detail::kTestMaxFrameBytes}));
                return true;
            }
            if (frame.type() != wire::Body::NeighborRequest) {
                return false;
            }
            const auto& request = *frame.root().body_as_NeighborRequest();
            if (checkNeighborRequest(request).status != DecodeStatus::Ok) {
                return false;
            }
            const std::vector<NeighborSubRequest> subRequests = toNeighborSubRequests(request);
            const bool withEdgeIds = request.with_edge_ids();
            const std::vector<TestNeighborSubResponse> subResponses = answer(*state, withEdgeIds, subRequests);
            auto reply = std::make_shared<std::vector<uint8_t>>(
                toBytes(encodeTestNeighborResponse(frame.requestId(), withEdgeIds, subResponses)));
            auto timer = std::make_shared<asio::steady_timer>(connection->executor(), state->replyDelay);
            timer->async_wait([connection, reply, timer](asio::error_code error) {
                if (!error) {
                    connection->send(*reply);
                }
            });
            return true;
        };
    }

    static std::vector<TestNeighborSubResponse> answer(State& state,
                                                       bool withEdgeIds,
                                                       const std::vector<NeighborSubRequest>& subRequests) {
        std::vector<TestNeighborSubResponse> subResponses;
        for (const NeighborSubRequest& subRequest : subRequests) {
            const RegisteredCsr& csr = withEdgeIds ? state.csrsWithEdgeIds.at(subRequest.edgeTypeId) :
                                                     state.csrsWithoutEdgeIds.at(subRequest.edgeTypeId);
            std::vector<int64_t> ids = subRequest.ids;
            const torch::Tensor idTensor =
                torch::from_blob(ids.data(), {static_cast<int64_t>(ids.size())}, torch::kLong);
            auto [neighbors, counts, edgeIds] = lookupNeighbors(csr, idTensor, subRequest.requestedNeighborsPerId);
            TestNeighborSubResponse response{subRequest.subRequestId, /*status=*/0, {}, {}, {}};
            const torch::Tensor countsContiguous = counts.contiguous();
            const torch::Tensor neighborsContiguous = neighbors.contiguous();
            response.counts.assign(countsContiguous.data_ptr<int64_t>(),
                                   countsContiguous.data_ptr<int64_t>() + countsContiguous.numel());
            response.neighbors.assign(neighborsContiguous.data_ptr<int64_t>(),
                                      neighborsContiguous.data_ptr<int64_t>() + neighborsContiguous.numel());
            if (withEdgeIds) {
                const torch::Tensor edgeIdsContiguous = edgeIds->contiguous();
                response.edgeIds.assign(edgeIdsContiguous.data_ptr<int64_t>(),
                                        edgeIdsContiguous.data_ptr<int64_t>() + edgeIdsContiguous.numel());
            }
            subResponses.push_back(std::move(response));
        }
        return subResponses;
    }

    std::shared_ptr<State> _state;
    test_server_detail::TestFrameServer _server;
};

inline constexpr int64_t kTestFeatureNodeCount = kTestNodeCount;
inline constexpr int64_t kTestFeatureEdgeCount = 20;

namespace test_feature_detail {

// The ids of 0..idCount-1 that partition `partitionIndex` of `numPartitions` owns by modulo, ascending.
inline std::vector<int64_t> moduloOwnedIds(int64_t idCount, int32_t partitionIndex, int32_t numPartitions) {
    std::vector<int64_t> owned;
    for (int64_t id = 0; id < idCount; ++id) {
        if (id % numPartitions == partitionIndex) {
            owned.push_back(id);
        }
    }
    return owned;
}

// The id-to-row table of a modulo-owned store: owned ids map to their row, the rest to row 0.
inline torch::Tensor moduloIdToRow(int64_t idCount, int32_t partitionIndex, int32_t numPartitions) {
    std::vector<int64_t> table(static_cast<size_t>(idCount), 0);
    int64_t row = 0;
    for (const int64_t id : moduloOwnedIds(idCount, partitionIndex, numPartitions)) {
        table[static_cast<size_t>(id)] = row++;
    }
    return torch::tensor(table, torch::kLong);
}

// A [owned.size(), columns] tensor whose element (row, column) is valueOf(owned[row], column).
template<typename ValueOf>
torch::Tensor fillRows(const std::vector<int64_t>& owned, int64_t columns, torch::ScalarType dtype, ValueOf valueOf) {
    const auto rowCount = static_cast<int64_t>(owned.size());
    std::vector<double> values;
    for (const int64_t id : owned) {
        for (int64_t column = 0; column < columns; ++column) {
            values.push_back(valueOf(id, column));
        }
    }
    return torch::tensor(values, torch::kDouble).reshape({rowCount, columns}).to(dtype).contiguous();
}

} // namespace test_feature_detail

// Partition p of an n-partition feature fixture. Node ids 0..11, owned by i % n, mapped with idToRow (a 12-entry
// table; rows of unowned ids map to row 0 and are never asked for). Edge ids 0..19, owned by range: partition p owns
// [p * ceil(20 / n), ...), mapped with idOffset.
//   "edge/e":            raw float16 [owned, 2] = {e, -e}.
//   "node/n":            labels int64 [owned, 2] = {i, i + 100}; raw float32 [owned, 3] = {i + 0.5, i + 0.25, -i};
//                        packed uint8 [owned, 5] = {(7i + c) % 256}.
//   "node/packed_only":  packed uint8 [owned, 3] = {(3i + c) % 256}.
// Keys sorted: "edge/e", "node/n", "node/packed_only".
inline std::vector<ServedFeatureType> makeTestFeaturePartition(int32_t partitionIndex, int32_t numPartitions) {
    using test_feature_detail::fillRows;
    const std::vector<int64_t> ownedNodes =
        test_feature_detail::moduloOwnedIds(kTestFeatureNodeCount, partitionIndex, numPartitions);
    const torch::Tensor nodeIdToRow =
        test_feature_detail::moduloIdToRow(kTestFeatureNodeCount, partitionIndex, numPartitions);

    const int64_t edgesPerPartition = (kTestFeatureEdgeCount + numPartitions - 1) / numPartitions;
    std::vector<int64_t> ownedEdges;
    for (int64_t edge = partitionIndex * edgesPerPartition;
         edge < std::min(kTestFeatureEdgeCount, (partitionIndex + 1) * edgesPerPartition);
         ++edge) {
        ownedEdges.push_back(edge);
    }

    ServedFeatureType edgeType;
    edgeType.key = "edge/e";
    edgeType.raw = FeatureStoreColumns{fillRows(ownedEdges,
                                                /*columns=*/2,
                                                torch::kFloat16,
                                                [](int64_t id, int64_t column) { return column == 0 ? id : -id; }),
                                       std::nullopt,
                                       partitionIndex * edgesPerPartition};

    ServedFeatureType nodeType;
    nodeType.key = "node/n";
    nodeType.nodeLabels = FeatureStoreColumns{
        fillRows(
            ownedNodes, /*columns=*/2, torch::kInt64, [](int64_t id, int64_t column) { return id + 100 * column; }),
        nodeIdToRow,
        std::nullopt};
    nodeType.raw =
        FeatureStoreColumns{fillRows(ownedNodes,
                                     /*columns=*/3,
                                     torch::kFloat32,
                                     [](int64_t id, int64_t column) {
                                         const double offsets[] = {0.5, 0.25, 0.0};
                                         return column == 2 ? -static_cast<double>(id) : id + offsets[column];
                                     }),
                            nodeIdToRow,
                            std::nullopt};
    nodeType.packed = FeatureStoreColumns{fillRows(ownedNodes,
                                                   /*columns=*/5,
                                                   torch::kUInt8,
                                                   [](int64_t id, int64_t column) { return (7 * id + column) % 256; }),
                                          nodeIdToRow,
                                          std::nullopt};

    ServedFeatureType packedOnlyType;
    packedOnlyType.key = "node/packed_only";
    packedOnlyType.packed =
        FeatureStoreColumns{fillRows(ownedNodes,
                                     /*columns=*/3,
                                     torch::kUInt8,
                                     [](int64_t id, int64_t column) { return (3 * id + column) % 256; }),
                            nodeIdToRow,
                            std::nullopt};

    return {std::move(edgeType), std::move(nodeType), std::move(packedOnlyType)};
}

// The whole feature fixture as one partition: the reference for gathered rows.
inline std::vector<ServedFeatureType> makeWholeTestFeatureTypes() {
    return makeTestFeaturePartition(/*partitionIndex=*/0, /*numPartitions=*/1);
}

// One type "node/big" of rowsPerPartition x rawColumns float32 per partition, ids owned by i % n. Id i = p + n * row
// is row `row`, and its values are i + 0.001 * column.
inline std::vector<ServedFeatureType> makeLargeTestFeaturePartition(int32_t partitionIndex,
                                                                    int32_t numPartitions,
                                                                    int64_t rowsPerPartition,
                                                                    int64_t rawColumns) {
    const int64_t idCount = rowsPerPartition * numPartitions;
    std::vector<int64_t> ownedIds;
    for (int64_t row = 0; row < rowsPerPartition; ++row) {
        ownedIds.push_back(partitionIndex + numPartitions * row);
    }
    ServedFeatureType type;
    type.key = "node/big";
    type.raw = FeatureStoreColumns{test_feature_detail::fillRows(ownedIds,
                                                                 rawColumns,
                                                                 torch::kFloat32,
                                                                 [](int64_t id, int64_t column) {
                                                                     return id + 0.001 * static_cast<double>(column);
                                                                 }),
                                   test_feature_detail::moduloIdToRow(idCount, partitionIndex, numPartitions),
                                   std::nullopt};
    return {std::move(type)};
}

inline uint64_t testFeatureFingerprint(const std::vector<ServedFeatureType>& types, int32_t numPartitions) {
    return featureSchemaFingerprint(schemasOf(validateFeatureTypes(types)), numPartitions);
}

// The books of a feature fixture: node types route by i % numPartitions over arange(idToRow.size(0)); "edge/" types by
// the range bounds of makeTestFeaturePartition (kTestFeatureEdgeCount edges, ceil(count / n) per partition).
inline std::vector<LocalFeatureType> toLocalFeatureTypes(const std::vector<ServedFeatureType>& served,
                                                         int32_t numPartitions) {
    std::vector<LocalFeatureType> local;
    for (const ServedFeatureType& type : served) {
        if (type.key.rfind("edge/", 0) == 0) {
            const int64_t edgesPerPartition = (kTestFeatureEdgeCount + numPartitions - 1) / numPartitions;
            std::vector<int64_t> upperBounds;
            for (int32_t partition = 0; partition < numPartitions; ++partition) {
                upperBounds.push_back(std::min(kTestFeatureEdgeCount, (partition + 1) * edgesPerPartition));
            }
            local.push_back(LocalFeatureType{type, PartitionBookView::fromRangeBounds(std::move(upperBounds))});
            continue;
        }
        const FeatureStoreColumns& anyStore = type.nodeLabels.has_value() ? *type.nodeLabels :
                                              type.raw.has_value()        ? *type.raw :
                                                                            *type.packed;
        const int64_t idCount = anyStore.idToRow->size(0);
        local.push_back(LocalFeatureType{
            type, PartitionBookView::fromTensor(torch::arange(idCount, torch::kLong) % numPartitions)});
    }
    return local;
}

// The correct FeatureResponse frame for `subRequests` over `types`: each sub-response carries the requested stores of
// every id, in the order of the ids, gathered with the same kernel as the server (and the client's local rows).
inline std::vector<uint8_t> makeFeatureResponseFrame(uint64_t requestId,
                                                     const std::vector<ValidatedFeatureType>& types,
                                                     const std::vector<FeatureSubRequest>& subRequests) {
    std::vector<TestFeatureSubResponse> entries;
    for (const FeatureSubRequest& subRequest : subRequests) {
        const ValidatedFeatureType& type = types.at(subRequest.featureTypeId);
        const auto rowBytes = static_cast<uint64_t>(wireRowBytes(type, subRequest.storeMask));
        TestFeatureSubResponse entry{
            subRequest.subRequestId, /*status=*/0, subRequest.storeMask, subRequest.ids.size(), rowBytes, {}};
        entry.rows.assign(subRequest.ids.size() * rowBytes, 0);
        int64_t wireOffset = 0;
        for (int32_t storeIndex = 0; storeIndex < kFeatureStoreCount; ++storeIndex) {
            if ((subRequest.storeMask & featureStoreBit(static_cast<size_t>(storeIndex))) == 0) {
                continue;
            }
            const RegisteredFeatureColumns& columns = *type.stores[static_cast<size_t>(storeIndex)];
            gatherFeatureColumns(columns,
                                 subRequest.ids.data(),
                                 static_cast<int64_t>(subRequest.ids.size()),
                                 /*destinationRows=*/nullptr,
                                 entry.rows.data() + wireOffset,
                                 static_cast<int64_t>(rowBytes));
            wireOffset += columns.rowBytes;
        }
        entries.push_back(std::move(entry));
    }
    return toBytes(encodeTestFeatureResponse(requestId, entries));
}

// A correct feature server for one partition of makeTestFeaturePartition that answers FEATURE_HELLO at once and every
// FEATURE_REQUEST after `replyDelay`, with its own Asio thread and no NeighborFetchServer code.
class DelayedFeatureTestServer {
public:
    DelayedFeatureTestServer(int32_t partitionIndex, int32_t numPartitions, std::chrono::milliseconds replyDelay)
        : _types(validateFeatureTypes(makeTestFeaturePartition(partitionIndex, numPartitions))),
          _server(makeHandler(partitionIndex, replyDelay)) {}

    uint16_t port() const {
        return _server.port();
    }

    // How many different connections have carried a FEATURE_REQUEST so far.
    size_t connectionsThatCarriedRequests() const {
        const std::lock_guard<std::mutex> lock(_requestConnections->mutex);
        return _requestConnections->connections.size();
    }

private:
    struct RequestConnections {
        std::mutex mutex;
        std::set<const void*> connections;
    };

    test_server_detail::TestConnection::FrameHandler makeHandler(int32_t partitionIndex,
                                                                 std::chrono::milliseconds replyDelay) {
        const std::vector<ValidatedFeatureType>* types = &_types;
        const std::shared_ptr<RequestConnections> requestConnections = _requestConnections;
        return [partitionIndex, replyDelay, types, requestConnections](
                   const std::shared_ptr<test_server_detail::TestConnection>& connection, const TestFrame& frame) {
            if (frame.type() == wire::Body::FeatureHello) {
                connection->send(encodeHelloAck(
                    frame.requestId(),
                    HelloAckMessage{static_cast<uint32_t>(partitionIndex), test_server_detail::kTestMaxFrameBytes}));
                return true;
            }
            if (frame.type() != wire::Body::FeatureRequest) {
                return false;
            }
            {
                const std::lock_guard<std::mutex> lock(requestConnections->mutex);
                requestConnections->connections.insert(connection.get());
            }
            const auto& request = *frame.root().body_as_FeatureRequest();
            if (checkFeatureRequest(request).status != DecodeStatus::Ok) {
                return false;
            }
            const std::vector<FeatureSubRequest> subRequests = toFeatureSubRequests(request);
            auto reply = std::make_shared<std::vector<uint8_t>>(
                makeFeatureResponseFrame(frame.requestId(), *types, subRequests));
            auto timer = std::make_shared<asio::steady_timer>(connection->executor(), replyDelay);
            timer->async_wait([connection, reply, timer](asio::error_code error) {
                if (!error) {
                    connection->send(*reply);
                }
            });
            return true;
        };
    }

    std::vector<ValidatedFeatureType> _types;
    std::shared_ptr<RequestConnections> _requestConnections = std::make_shared<RequestConnections>();
    test_server_detail::TestFrameServer _server;
};

// Answers FEATURE_HELLO with HELLO_ACK(partitionIndex), then every FEATURE_REQUEST with the bytes `reply` returns. With
// stallAfterBytes set, it writes only the first stallAfterBytes bytes of the first reply and holds the rest, and every
// later reply whole, until release() is called (or the server is destroyed), so a test can freeze a reply half-sent
// without any sleep.
class ScriptedFeatureTestServer {
public:
    using Reply = std::function<std::vector<uint8_t>(uint64_t requestId, const std::vector<FeatureSubRequest>&)>;

    ScriptedFeatureTestServer(int32_t partitionIndex, Reply reply, std::optional<size_t> stallAfterBytes = std::nullopt)
        : _state(std::make_shared<State>(State{partitionIndex, std::move(reply), stallAfterBytes, {}, false})),
          _server(makeHandler(_state)) {}

    uint16_t port() const {
        return _server.port();
    }

    // Sends the held bytes. Idempotent.
    void release() {
        const std::shared_ptr<State> state = _state;
        _server.post([state] {
            state->released = true;
            for (const Held& held : state->held) {
                held.connection->send(held.bytes);
            }
            state->held.clear();
        });
    }

private:
    struct Held {
        std::shared_ptr<test_server_detail::TestConnection> connection;
        std::vector<uint8_t> bytes;
    };

    // Touched by the server's IO thread only.
    struct State {
        int32_t partitionIndex;
        Reply reply;
        std::optional<size_t> stallAfterBytes;
        std::deque<Held> held;
        bool released;
    };

    static test_server_detail::TestConnection::FrameHandler makeHandler(const std::shared_ptr<State>& state) {
        return [state](const std::shared_ptr<test_server_detail::TestConnection>& connection, const TestFrame& frame) {
            if (frame.type() == wire::Body::FeatureHello) {
                connection->send(encodeHelloAck(frame.requestId(),
                                                HelloAckMessage{static_cast<uint32_t>(state->partitionIndex),
                                                                test_server_detail::kTestMaxFrameBytes}));
                return true;
            }
            if (frame.type() != wire::Body::FeatureRequest) {
                return false;
            }
            const auto& request = *frame.root().body_as_FeatureRequest();
            if (checkFeatureRequest(request).status != DecodeStatus::Ok) {
                return false;
            }
            const std::vector<FeatureSubRequest> subRequests = toFeatureSubRequests(request);
            std::vector<uint8_t> bytes = state->reply(frame.requestId(), subRequests);
            const bool stalling = state->stallAfterBytes.has_value() && !state->released;
            if (!stalling) {
                connection->send(std::move(bytes));
            } else if (!state->held.empty()) {
                state->held.push_back(Held{connection, std::move(bytes)});
            } else {
                const size_t prefixBytes = std::min(*state->stallAfterBytes, bytes.size());
                if (prefixBytes > 0) {
                    connection->send(
                        std::vector<uint8_t>(bytes.begin(), bytes.begin() + static_cast<int64_t>(prefixBytes)));
                }
                state->held.push_back(Held{
                    connection, std::vector<uint8_t>(bytes.begin() + static_cast<int64_t>(prefixBytes), bytes.end())});
            }
            return true;
        };
    }

    std::shared_ptr<State> _state;
    test_server_detail::TestFrameServer _server;
};

// A TCP relay between a client under test and a real server. Bytes from the client reach the server at once. The
// server's bytes reach the client shaped as `Shape` says, so a test can make the client see a reply in two reads at any
// byte, many replies in one read, or a reply that stops half way. All offsets count the server's stream of one
// connection from its first byte (the HELLO_ACK).
class ReplyShapingProxy {
public:
    struct Shape {
        // > 0: the first splitAtByte bytes are written on their own, then, after a pause, the rest.
        size_t splitAtByte = 0;
        // > 0: server bytes are held for this long after the first one arrives and written together.
        std::chrono::milliseconds coalesceFor{0};
        // > 0: bytes after the first stallAtByte are held back until release().
        size_t stallAtByte = 0;
    };

    ReplyShapingProxy(uint16_t upstreamPort, Shape shape) : _upstreamPort(upstreamPort), _shape(shape) {
        _listenFd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (_listenFd < 0) {
            throw std::runtime_error("ReplyShapingProxy: socket() failed");
        }
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = 0;
        ::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
        if (::bind(_listenFd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
            ::listen(_listenFd, 16) != 0) {
            ::close(_listenFd);
            throw std::runtime_error("ReplyShapingProxy: bind or listen failed");
        }
        socklen_t length = sizeof(address);
        ::getsockname(_listenFd, reinterpret_cast<sockaddr*>(&address), &length);
        _port = ntohs(address.sin_port);
        _acceptThread = std::thread([this] { acceptLoop(); });
    }

    ~ReplyShapingProxy() {
        _stopping.store(true);
        _released.store(true);
        ::shutdown(_listenFd, SHUT_RDWR);
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            for (const int fd : _fds) {
                ::shutdown(fd, SHUT_RDWR);
            }
        }
        _acceptThread.join();
        for (std::thread& thread : _relayThreads) {
            thread.join();
        }
        for (const int fd : _fds) {
            ::close(fd);
        }
        ::close(_listenFd);
    }

    ReplyShapingProxy(const ReplyShapingProxy&) = delete;
    ReplyShapingProxy& operator=(const ReplyShapingProxy&) = delete;

    uint16_t port() const {
        return _port;
    }

    // Lets the held bytes of `stallAtByte` through.
    void release() {
        _released.store(true);
    }

private:
    void acceptLoop() {
        while (!_stopping.load()) {
            const int clientFd = ::accept4(_listenFd, nullptr, nullptr, SOCK_CLOEXEC);
            if (clientFd < 0) {
                return;
            }
            const int upstreamFd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
            sockaddr_in address{};
            address.sin_family = AF_INET;
            address.sin_port = htons(_upstreamPort);
            ::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
            const int enable = 1;
            ::setsockopt(clientFd, IPPROTO_TCP, TCP_NODELAY, &enable, sizeof(enable));
            ::setsockopt(upstreamFd, IPPROTO_TCP, TCP_NODELAY, &enable, sizeof(enable));
            if (upstreamFd < 0 ||
                ::connect(upstreamFd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
                ::close(clientFd);
                if (upstreamFd >= 0) {
                    ::close(upstreamFd);
                }
                continue;
            }
            const std::lock_guard<std::mutex> lock(_mutex);
            _fds.push_back(clientFd);
            _fds.push_back(upstreamFd);
            _relayThreads.emplace_back([this, clientFd, upstreamFd] { relay(clientFd, upstreamFd, /*shaped=*/false); });
            _relayThreads.emplace_back([this, clientFd, upstreamFd] { relay(upstreamFd, clientFd, /*shaped=*/true); });
        }
    }

    static bool sendAll(int fd, const uint8_t* bytes, size_t count) {
        size_t sent = 0;
        while (sent < count) {
            const ssize_t written = ::send(fd, bytes + sent, count - sent, MSG_NOSIGNAL);
            if (written < 0 && errno == EINTR) {
                continue;
            }
            if (written <= 0) {
                return false;
            }
            sent += static_cast<size_t>(written);
        }
        return true;
    }

    // Copies bytes from `from` to `to` until either closes.
    void relay(int from, int to, bool shaped) {
        std::vector<uint8_t> buffer(1 << 20);
        size_t streamOffset = 0;
        bool splitDone = _shape.splitAtByte == 0;
        while (!_stopping.load()) {
            ssize_t received = ::recv(from, buffer.data(), buffer.size(), 0);
            if (received <= 0) {
                break;
            }
            size_t count = static_cast<size_t>(received);
            if (shaped && _shape.coalesceFor.count() > 0) {
                const auto until = std::chrono::steady_clock::now() + _shape.coalesceFor;
                while (count < buffer.size()) {
                    const auto remaining =
                        std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now());
                    pollfd descriptor{from, POLLIN, 0};
                    if (remaining.count() <= 0 || ::poll(&descriptor, 1, static_cast<int>(remaining.count())) <= 0) {
                        break;
                    }
                    received = ::recv(from, buffer.data() + count, buffer.size() - count, 0);
                    if (received <= 0) {
                        break;
                    }
                    count += static_cast<size_t>(received);
                }
            }
            size_t position = 0;
            if (shaped && !splitDone && streamOffset < _shape.splitAtByte &&
                _shape.splitAtByte < streamOffset + count) {
                const size_t firstPart = _shape.splitAtByte - streamOffset;
                if (!sendAll(to, buffer.data(), firstPart)) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
                position = firstPart;
                splitDone = true;
            }
            if (shaped && _shape.stallAtByte > 0 && streamOffset + count > _shape.stallAtByte) {
                const size_t allowed = _shape.stallAtByte > streamOffset ? _shape.stallAtByte - streamOffset : 0;
                if (allowed > position && !sendAll(to, buffer.data() + position, allowed - position)) {
                    break;
                }
                position = std::max(position, allowed);
                while (!_released.load()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            if (!sendAll(to, buffer.data() + position, count - position)) {
                break;
            }
            streamOffset += count;
        }
        ::shutdown(to, SHUT_RDWR);
    }

    const uint16_t _upstreamPort;
    const Shape _shape;
    int _listenFd = -1;
    uint16_t _port = 0;
    std::atomic<bool> _stopping{false};
    std::atomic<bool> _released{false};
    std::mutex _mutex;
    std::vector<int> _fds;
    std::vector<std::thread> _relayThreads;
    std::thread _acceptThread;
};

} // namespace gigl::networking::test
