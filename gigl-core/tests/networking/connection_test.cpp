#include "networking/connection.h"

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "networking/async_result.h"
#include "networking/io_threads.h"
#include "networking/payload_codec.h"

namespace gigl::networking {
namespace {

using Tcp = asio::ip::tcp;
using namespace std::chrono_literals;

constexpr MessageType kTestType{kFirstServiceMessageType};
constexpr auto kDeadline = 30s;

enum class Executor : uint8_t { SingleThread, Strand };

std::vector<uint8_t> patternOf(size_t size, uint64_t seed) {
    std::vector<uint8_t> bytes(size);
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<uint8_t>((i * 131 + seed * 7 + (i >> 16)) & 0xff);
    }
    return bytes;
}

std::vector<uint8_t> frameOf(uint64_t requestId, size_t payloadBytes) {
    FrameWriter writer(kTestType, /*flags=*/0, /*entryCount=*/1, requestId, payloadBytes);
    writer.putBytes(patternOf(payloadBytes, requestId));
    return writer.release();
}

std::shared_ptr<const SendBuffer> bufferOf(uint64_t requestId, size_t payloadBytes) {
    return std::make_shared<const SendBuffer>(frameOf(requestId, payloadBytes));
}

struct Frame {
    uint64_t requestId;
    std::vector<uint8_t> payload;
};

// One connection and what it reported. It reads every frame, each payload in up to three stages.
class Endpoint : public ConnectionHandler, public std::enable_shared_from_this<Endpoint> {
public:
    void onHeader(const FrameHeader& header) override {
        asio::co_spawn(executor, readFrame(shared_from_this(), header), rethrow);
    }
    void onProtocolError(const std::string& what) override {
        connection->send(std::make_shared<const SendBuffer>(
            ErrorMessage{static_cast<uint32_t>(ErrorCode::Protocol), what}.encode(/*requestId=*/0)));
        connection->closeAfterWrites();
        record([&] { protocolErrors.push_back(what); });
    }
    void onWritten() override {}
    void onClosed(const std::string& reason) override {
        record([&] { events.push_back("closed: " + reason); });
    }

    template<typename Change>
    void record(Change change) {
        const std::lock_guard<std::mutex> lock(mutex);
        change();
        changed.notify_all();
    }

    // Waits until `condition`, which reads the fields below, holds.
    template<typename Condition>
    [[nodiscard]] bool waitFor(Condition condition) {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_for(lock, kDeadline, condition);
    }

    static void rethrow(const std::exception_ptr& failure) {
        if (failure) {
            std::rethrow_exception(failure);
        }
    }

    static asio::awaitable<void> readFrame(std::shared_ptr<Endpoint> self, FrameHeader header) {
        const std::shared_ptr<Connection> reading = self->connection;
        Frame frame{header.requestId, {}};
        const size_t size = header.payloadBytes;
        try {
            for (const size_t stage : {size / 8, size / 2, size - size / 8 - size / 2}) {
                const PayloadView view = co_await receive(reading, stage);
                frame.payload.insert(frame.payload.end(), view.begin(), view.end());
            }
        } catch (const ConnectionClosed& error) {
            self->record([&] { self->events.push_back(std::string("receive threw: ") + error.what()); });
            co_return;
        }
        reading->readHeader();
        self->record([&] { self->frames.push_back(std::move(frame)); });
    }

    // Set before the first operation and never changed: close() breaks the cycle through Connection's handler.
    std::shared_ptr<Connection> connection;
    asio::any_io_executor executor;

    std::mutex mutex;
    std::condition_variable changed;
    std::vector<Frame> frames;
    std::vector<std::string> events;
    std::vector<std::string> protocolErrors;
};

// Runs `task` on the connection's executor and waits for it.
template<typename Task>
void runOn(const Endpoint& endpoint, Task task) {
    std::promise<void> done;
    asio::post(endpoint.executor, [&] {
        task(*endpoint.connection);
        done.set_value();
    });
    done.get_future().get();
}

class ConnectionTest : public ::testing::TestWithParam<Executor> {
protected:
    void TearDown() override {
        for (const std::shared_ptr<Endpoint>& endpoint : _endpoints) {
            runOn(*endpoint, [](Connection& connection) { connection.close("end of test"); });
        }
        _ioThreads.releaseWork();
        _ioThreads.join(); // hangs if a closed connection leaves work behind
    }

    // A new executor of the kind under test.
    asio::any_io_executor newExecutor() {
        if (GetParam() == Executor::Strand) {
            return asio::make_strand(_ioThreads.context());
        }
        return _ioThreads.context().get_executor();
    }

    // A connected pair of sockets on 127.0.0.1. The first is on an executor under test, the second on `peerExecutor`.
    std::pair<Tcp::socket, Tcp::socket> socketPair(const asio::any_io_executor& peerExecutor) {
        Tcp::acceptor acceptor(_peerContext, Tcp::endpoint(asio::ip::address_v4::loopback(), 0));
        Tcp::socket ours(newExecutor());
        ours.connect(acceptor.local_endpoint());
        Tcp::socket peer(peerExecutor);
        acceptor.accept(peer);
        return {std::move(ours), std::move(peer)};
    }

    // A connected pair whose second socket is used with blocking calls.
    std::pair<Tcp::socket, Tcp::socket> socketPair() {
        return socketPair(_peerContext.get_executor());
    }

    std::shared_ptr<Endpoint> endpointOn(Tcp::socket socket, ConnectionOptions options = {}) {
        auto endpoint = std::make_shared<Endpoint>();
        endpoint->executor = socket.get_executor();
        endpoint->connection = std::make_shared<Connection>(std::move(socket), options, endpoint);
        _endpoints.push_back(endpoint);
        return endpoint;
    }

    // Adds an endpoint that is reading to _endpoints, and returns its blocking peer.
    Tcp::socket startReading(ConnectionOptions options = {}) {
        auto [ours, peer] = socketPair();
        // Small kernel buffers, so that a write blocks soon after the peer stops reading.
        ours.set_option(asio::socket_base::send_buffer_size(64 << 10));
        peer.set_option(asio::socket_base::receive_buffer_size(64 << 10));
        std::shared_ptr<Endpoint> endpoint = endpointOn(std::move(ours), options);
        runOn(*endpoint, [](Connection& connection) { connection.readHeader(); });
        return std::move(peer);
    }

    ConnectionCounters _counters; // outlives the connections
    IoThreads _ioThreads{GetParam() == Executor::Strand ? 4 : 1};
    asio::io_context _peerContext;
    std::vector<std::shared_ptr<Endpoint>> _endpoints;
};

TEST_P(ConnectionTest, FramesOfEverySizeCrossIntactInBothDirections) {
    auto [first, second] = socketPair(newExecutor());
    ConnectionOptions options;
    options.counters = &_counters;
    const std::shared_ptr<Endpoint> left = endpointOn(std::move(first), options);
    const std::shared_ptr<Endpoint> right = endpointOn(std::move(second), options);
    const std::vector<size_t> sizes{
        0, 64, (64 << 10) - kFrameHeaderBytes, 64 << 10, (64 << 10) + 8, 3 << 20, 8, 5 << 20, 512 << 10, 0};
    int64_t wireBytes = 0;
    for (const std::shared_ptr<Endpoint>& endpoint : {left, right}) {
        runOn(*endpoint, [&](Connection& connection) {
            connection.readHeader();
            for (size_t i = 0; i < sizes.size(); ++i) {
                connection.send(bufferOf(i, sizes[i]));
                wireBytes += static_cast<int64_t>(kFrameHeaderBytes + sizes[i]);
            }
        });
    }
    // Both first: one side's write queue is only known to be empty once the other side has its frames.
    for (const std::shared_ptr<Endpoint>& endpoint : {left, right}) {
        ASSERT_TRUE(endpoint->waitFor([&] { return endpoint->frames.size() == sizes.size(); }));
    }
    for (const std::shared_ptr<Endpoint>& endpoint : {left, right}) {
        for (size_t i = 0; i < sizes.size(); ++i) {
            EXPECT_EQ(endpoint->frames[i].requestId, i);
            EXPECT_TRUE(endpoint->frames[i].payload == patternOf(sizes[i], i)) << "frame " << i;
        }
        // Polled: the peer can have every byte before the handler of the last write has run.
        size_t queuedBytes = 1;
        const auto deadline = std::chrono::steady_clock::now() + kDeadline;
        while (queuedBytes != 0 && std::chrono::steady_clock::now() < deadline) {
            runOn(*endpoint, [&](Connection& connection) { queuedBytes = connection.queuedBytes(); });
        }
        EXPECT_EQ(queuedBytes, 0U);
    }
    EXPECT_EQ(_counters.bytesSent.load(), wireBytes);
    EXPECT_EQ(_counters.bytesReceived.load(), wireBytes);
}

TEST_P(ConnectionTest, ManySmallFramesInOneWriteArriveInOrder) {
    Tcp::socket peer = startReading();
    const std::shared_ptr<Endpoint> endpoint = _endpoints.back();
    constexpr uint64_t kNumFrames = 3000; // more than the input buffer holds
    std::vector<uint8_t> bytes;
    for (uint64_t i = 0; i < kNumFrames; ++i) {
        const std::vector<uint8_t> frame = frameOf(i, 8 * (i % 5));
        bytes.insert(bytes.end(), frame.begin(), frame.end());
    }
    asio::write(peer, asio::buffer(bytes));
    ASSERT_TRUE(endpoint->waitFor([&] { return endpoint->frames.size() == kNumFrames; }));
    for (uint64_t i = 0; i < kNumFrames; ++i) {
        ASSERT_EQ(endpoint->frames[i].requestId, i);
        ASSERT_TRUE(endpoint->frames[i].payload == patternOf(8 * (i % 5), i)) << "frame " << i;
    }
}

TEST_P(ConnectionTest, ABadHeaderIsReportedAndAnErrorFrameCanStillBeSent) {
    Tcp::socket peer = startReading();
    const std::shared_ptr<Endpoint> endpoint = _endpoints.back();
    asio::write(peer, asio::buffer(std::vector<uint8_t>(kFrameHeaderBytes, 0xab)));

    std::array<uint8_t, kFrameHeaderBytes> headerBytes{};
    asio::read(peer, asio::buffer(headerBytes));
    const FrameHeader header = decodeFrameHeader(headerBytes, kDefaultMaxFrameBytes);
    std::vector<uint8_t> payload(header.payloadBytes);
    asio::read(peer, asio::buffer(payload));
    ASSERT_TRUE(endpoint->waitFor([&] { return endpoint->protocolErrors.size() == 1; }));
    EXPECT_EQ(ErrorMessage::decode(header, payload).message, endpoint->protocolErrors[0]);

    asio::error_code error;
    asio::read(peer, asio::buffer(headerBytes), error);
    EXPECT_EQ(error, asio::error::eof);
}

TEST_P(ConnectionTest, CloseResumesAPendingReceiveAndCallsOnClosedOnce) {
    Tcp::socket peer = startReading();
    const std::shared_ptr<Endpoint> endpoint = _endpoints.back();
    // All but the last 8 bytes of a frame, so that a receive stays pending.
    std::vector<uint8_t> frame = frameOf(/*requestId=*/1, 1 << 20);
    asio::write(peer, asio::buffer(frame.data(), frame.size() - 8));
    std::weak_ptr<const SendBuffer> queued;
    std::weak_ptr<const SendBuffer> late;
    runOn(*endpoint, [&](Connection& connection) {
        std::shared_ptr<const SendBuffer> buffer = bufferOf(/*requestId=*/2, 8 << 20);
        queued = buffer;
        connection.send(std::move(buffer));
        connection.close("first reason");
        connection.close("second reason");
        EXPECT_EQ(connection.queuedBytes(), 0U);
        buffer = bufferOf(/*requestId=*/3, 8);
        late = buffer;
        connection.send(std::move(buffer));
        EXPECT_TRUE(late.use_count() == 0);
        connection.readHeader(); // does nothing
    });
    ASSERT_TRUE(endpoint->waitFor([&] { return endpoint->events.size() == 2; }));
    EXPECT_EQ(endpoint->events, (std::vector<std::string>{"closed: first reason", "receive threw: first reason"}));
    // The cancelled write gives up its frame once its handler has run.
    const auto deadline = std::chrono::steady_clock::now() + kDeadline;
    while (!queued.expired() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    EXPECT_TRUE(queued.expired());
}

TEST_P(ConnectionTest, APeerThatDisconnectsClosesTheConnectionBeforeTheReceiveThrows) {
    Tcp::socket peer = startReading();
    const std::shared_ptr<Endpoint> endpoint = _endpoints.back();
    const std::vector<uint8_t> frame = frameOf(/*requestId=*/1, 1 << 20);
    asio::write(peer, asio::buffer(frame.data(), frame.size() / 2));
    peer.close();
    ASSERT_TRUE(endpoint->waitFor([&] { return endpoint->events.size() == 2; }));
    EXPECT_EQ(endpoint->events[0], "closed: connection closed by the peer");
    EXPECT_EQ(endpoint->events[1], "receive threw: connection closed by the peer");
}

TEST_P(ConnectionTest, APeerThatStopsReadingIsClosedByTheStallTimer) {
    ConnectionOptions options;
    options.writeStallTimeout = 200ms;
    options.counters = &_counters;
    Tcp::socket peer = startReading(options);
    const std::shared_ptr<Endpoint> endpoint = _endpoints.back();
    std::vector<std::weak_ptr<const SendBuffer>> queued;
    runOn(*endpoint, [&](Connection& connection) {
        for (uint64_t i = 0; i < 4; ++i) {
            std::shared_ptr<const SendBuffer> buffer = bufferOf(i, 4 << 20);
            queued.emplace_back(buffer);
            connection.send(std::move(buffer));
        }
    });
    ASSERT_TRUE(endpoint->waitFor([&] { return !endpoint->events.empty(); }));
    EXPECT_EQ(_counters.writeStallCloses.load(), 1);
    const auto deadline = std::chrono::steady_clock::now() + kDeadline;
    for (const std::weak_ptr<const SendBuffer>& frame : queued) {
        while (!frame.expired() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        EXPECT_TRUE(frame.expired());
    }
}

TEST_P(ConnectionTest, ASlowPeerThatKeepsReadingIsNotClosed) {
    ConnectionOptions options;
    options.writeStallTimeout = 500ms;
    options.counters = &_counters;
    Tcp::socket peer = startReading(options);
    const std::shared_ptr<Endpoint> endpoint = _endpoints.back();
    constexpr size_t kPayloadBytes = 4 << 20;
    runOn(*endpoint, [&](Connection& connection) { connection.send(bufferOf(/*requestId=*/1, kPayloadBytes)); });
    std::vector<uint8_t> received(kFrameHeaderBytes + kPayloadBytes);
    const auto start = std::chrono::steady_clock::now();
    constexpr size_t kChunkBytes = 128 << 10;
    for (size_t offset = 0; offset < received.size(); offset += kChunkBytes) {
        std::this_thread::sleep_for(40ms); // the pace of the slow peer
        asio::read(peer, asio::buffer(received.data() + offset, std::min(kChunkBytes, received.size() - offset)));
    }
    // The whole write took far longer than the timeout.
    EXPECT_GT(std::chrono::steady_clock::now() - start, 2 * *options.writeStallTimeout);
    EXPECT_TRUE(received == frameOf(/*requestId=*/1, kPayloadBytes));
    EXPECT_EQ(_counters.writeStallCloses.load(), 0);
}

TEST_P(ConnectionTest, CloseAfterWritesDeliversEverythingQueued) {
    Tcp::socket peer = startReading();
    const std::shared_ptr<Endpoint> endpoint = _endpoints.back();
    std::vector<uint8_t> expected;
    std::weak_ptr<const SendBuffer> late;
    runOn(*endpoint, [&](Connection& connection) {
        for (uint64_t i = 0; i < 100; ++i) {
            const size_t payloadBytes = i % 2 == 0 ? 64 : 100 << 10;
            const std::vector<uint8_t> frame = frameOf(i, payloadBytes);
            expected.insert(expected.end(), frame.begin(), frame.end());
            connection.send(bufferOf(i, payloadBytes));
        }
        connection.closeAfterWrites();
        std::shared_ptr<const SendBuffer> buffer = bufferOf(/*requestId=*/100, 8);
        late = buffer;
        connection.send(std::move(buffer));
        EXPECT_EQ(late.use_count(), 0);
    });
    std::vector<uint8_t> received(expected.size());
    asio::read(peer, asio::buffer(received));
    EXPECT_TRUE(received == expected);
    asio::error_code error;
    std::array<uint8_t, 1> extra{};
    asio::read(peer, asio::buffer(extra), error);
    EXPECT_EQ(error, asio::error::eof);
    ASSERT_TRUE(endpoint->waitFor([&] { return !endpoint->events.empty(); }));
}

// Takes a header without reading the payload.
class HeaderOnly : public ConnectionHandler {
public:
    explicit HeaderOnly(std::shared_ptr<AsyncResult<uint64_t>> result) : _result(std::move(result)) {}
    void onHeader(const FrameHeader& header) override {
        _result->setValue(header.payloadBytes);
    }
    void onProtocolError(const std::string& /*what*/) override {}
    void onWritten() override {}
    void onClosed(const std::string& /*reason*/) override {}

private:
    std::shared_ptr<AsyncResult<uint64_t>> _result;
};

TEST_P(ConnectionTest, ReadingPastOrShortOfAPayloadIsALogicError) {
    auto [ours, peer] = socketPair();
    const asio::any_io_executor executor = ours.get_executor();
    auto result = std::make_shared<AsyncResult<uint64_t>>();
    auto connection =
        std::make_shared<Connection>(std::move(ours), ConnectionOptions{}, std::make_shared<HeaderOnly>(result));
    asio::write(peer, asio::buffer(frameOf(/*requestId=*/1, 16)));
    std::future<void> done = asio::co_spawn(
        executor,
        [connection, result]() -> asio::awaitable<void> {
            connection->readHeader();
            EXPECT_EQ(co_await result->wait(), 16U);
            EXPECT_THROW(connection->readHeader(), std::logic_error);
            EXPECT_THROW(connection->takeBuffered(24), std::logic_error);
            EXPECT_EQ((co_await receive(connection, 16)).size(), 16U);
            EXPECT_THROW(connection->takeBuffered(8), std::logic_error);
            connection->close("done");
        },
        asio::use_future);
    done.get();
}

INSTANTIATE_TEST_SUITE_P(Executors,
                         ConnectionTest,
                         ::testing::Values(Executor::SingleThread, Executor::Strand),
                         [](const ::testing::TestParamInfo<Executor>& info) {
                             return info.param == Executor::Strand ? "Strand" : "SingleThread";
                         });

} // namespace
} // namespace gigl::networking
