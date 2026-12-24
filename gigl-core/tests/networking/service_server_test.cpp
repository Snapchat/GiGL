#include "networking/service_server.h"

#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <asio.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "networking/payload_codec.h"
#include "networking/transport_util.h"

namespace gigl::networking {
namespace {

using namespace std::chrono_literals;
using Bytes = std::vector<uint8_t>;

constexpr MessageType kEchoRequest{kFirstServiceMessageType};
constexpr MessageType kEchoReply{kFirstServiceMessageType + 1};
constexpr MessageType kOtherRequest{kFirstServiceMessageType + 2};
constexpr uint64_t kFingerprint = 0x1234;
constexpr uint32_t kPartitionIndex = 3;
constexpr auto kDeadline = 60s;

// Polls until `condition` holds.
template<typename Condition>
[[nodiscard]] bool eventually(Condition condition) {
    const auto deadline = std::chrono::steady_clock::now() + kDeadline;
    while (!condition()) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

// Holds the builds that call pass() while it is shut, and counts them.
class Gate {
public:
    void pass() {
        std::unique_lock<std::mutex> lock(_mutex);
        ++_entered;
        _changed.wait(lock, [this] { return _open; });
    }
    void open() {
        setOpen(/*open=*/true);
    }
    void shut() {
        setOpen(/*open=*/false);
    }
    int entered() {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _entered;
    }

private:
    void setOpen(bool open) {
        const std::lock_guard<std::mutex> lock(_mutex);
        _open = open;
        _changed.notify_all();
    }

    std::mutex _mutex;
    std::condition_variable _changed;
    bool _open = false;
    int _entered = 0;
};

Bytes frameOf(MessageType type, uint64_t requestId, const Bytes& payload) {
    FrameWriter writer(type, /*flags=*/0, /*entryCount=*/0, requestId, payload.size());
    writer.putBytes(payload);
    return writer.release();
}

Bytes patternOf(size_t size) {
    Bytes bytes(size);
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<uint8_t>((i * 131 + (i >> 16)) & 0xff);
    }
    return bytes;
}

// Replies with the request's payload, after `onBuild` has had it. An empty request is invalid.
class EchoService : public Service {
public:
    EchoService(std::string name, MessageType requestType) : _name(std::move(name)), _requestType(requestType) {}

    std::string_view name() const override {
        return _name;
    }
    MessageType requestType() const override {
        return _requestType;
    }
    uint64_t schemaFingerprint() const override {
        return kFingerprint;
    }
    PreparedReply prepare(const FrameHeader& header, PayloadView payload) override {
        requireHeader(header, _requestType, /*allowedFlags=*/0, /*hasEntries=*/false, payload.size());
        if (payload.empty()) {
            throw ProtocolError("an empty request");
        }
        ++prepared;
        Bytes bytes(payload.begin(), payload.end());
        return {payload.size(), [this, requestId = header.requestId, bytes = std::move(bytes)] {
                    Bytes reply = bytes;
                    if (onBuild) {
                        onBuild(reply);
                    }
                    ++built;
                    return SendBuffer(frameOf(kEchoReply, requestId, reply));
                }};
    }
    std::map<std::string, int64_t> takeCounters() override {
        return {{_name + "_built", built.load()}};
    }

    std::function<void(Bytes&)> onBuild; // set before the first request
    std::atomic<int> prepared{0};
    std::atomic<int> built{0};

private:
    const std::string _name;
    const MessageType _requestType;
};

struct Served {
    std::unique_ptr<ServiceServer> server;
    EchoService* echo = nullptr;
    EchoService* other = nullptr;
    std::map<std::string, int64_t> totals{};

    // Adds the deltas since the last call to the totals. The gauges are replaced.
    std::map<std::string, int64_t>& counters() {
        for (const auto& [key, value] : server->takeCounters()) {
            const bool isGauge = key == "open_connections" || key.ends_with("_in_use") || key.ends_with("_built");
            totals[key] = isGauge ? value : totals[key] + value;
        }
        return totals;
    }
};

struct ServerOptions {
    int32_t threads = 4;
    std::optional<uint64_t> budgetBytes{};
    uint64_t maxFrameBytes = kDefaultMaxFrameBytes;
    std::chrono::steady_clock::duration writeStallTimeout = 60s;
    std::function<void(Bytes&)> onBuild{};
};

ServiceServerConfig testConfig(const ServerOptions& options) {
    ServiceServerConfig config;
    config.name = "TestServer";
    config.bindHost = "127.0.0.1";
    config.partitionIndex = static_cast<int32_t>(kPartitionIndex);
    config.ioThreads = 1;
    config.maxFrameBytes = options.maxFrameBytes;
    config.writeStallTimeout = options.writeStallTimeout;
    return config;
}

// A server with an "echo" service, which `options` configure, and an unbudgeted "other" one.
Served serve(ServerOptions options = {}) {
    auto echo = std::make_unique<EchoService>("echo", kEchoRequest);
    auto other = std::make_unique<EchoService>("other", kOtherRequest);
    echo->onBuild = options.onBuild;
    Served served;
    served.echo = echo.get();
    served.other = other.get();
    std::vector<HostedService> services;
    services.push_back({std::move(echo), options.threads, options.budgetBytes});
    services.push_back({std::move(other), /*threads=*/1, /*maxReplyBytesInFlight=*/std::nullopt});
    served.server = std::make_unique<ServiceServer>(testConfig(options), std::move(services));
    return served;
}

struct Frame {
    FrameHeader header;
    Bytes payload;
};

// A blocking client socket. A read or a write that takes longer than the deadline throws.
class Client {
public:
    // receiveBufferBytes > 0 sets SO_RCVBUF before connecting, so that the kernel holds little of what is not read.
    explicit Client(uint16_t port, int receiveBufferBytes = 0) {
        _socket.open(asio::ip::tcp::v4());
        const timeval timeout{std::chrono::duration_cast<std::chrono::seconds>(kDeadline).count(), 0};
        ::setsockopt(_socket.native_handle(), SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        ::setsockopt(_socket.native_handle(), SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        if (receiveBufferBytes > 0) {
            _socket.set_option(asio::socket_base::receive_buffer_size(receiveBufferBytes));
        }
        _socket.connect({asio::ip::make_address("127.0.0.1"), port});
    }

    // False if the server has closed the connection.
    bool write(const Bytes& bytes) {
        size_t written = 0;
        while (written < bytes.size()) {
            const ssize_t sent =
                ::send(_socket.native_handle(), bytes.data() + written, bytes.size() - written, MSG_NOSIGNAL);
            if (sent < 0) {
                requireClosed();
                return false;
            }
            written += static_cast<size_t>(sent);
        }
        return true;
    }

    // The next frame, or nullopt once the connection is closed.
    std::optional<Frame> read() {
        Bytes head(kFrameHeaderBytes);
        if (!readInto(head)) {
            return std::nullopt;
        }
        Frame frame{decodeFrameHeader(std::span<const uint8_t, kFrameHeaderBytes>(head.data(), kFrameHeaderBytes),
                                      kDefaultMaxFrameBytes),
                    {}};
        frame.payload.resize(frame.header.payloadBytes);
        if (!readInto(frame.payload)) {
            return std::nullopt;
        }
        return frame;
    }

    Frame expect(MessageType type) {
        std::optional<Frame> frame = read();
        if (!frame) {
            throw std::runtime_error("the connection closed");
        }
        EXPECT_EQ(frame->header.messageType, type);
        return std::move(*frame);
    }

    ErrorMessage expectError(uint64_t requestId) {
        const Frame frame = expect(MessageType::Error);
        EXPECT_EQ(frame.header.requestId, requestId);
        return ErrorMessage::decode(frame.header, frame.payload);
    }

    static Bytes handshakeFrame(MessageType requestType, uint64_t fingerprint = kFingerprint) {
        return Handshake{fingerprint, requestType, /*clientPartitionIndex=*/7, /*clientProcessId=*/4242}.encode(
            /*requestId=*/1);
    }

    HandshakeAck handshake(MessageType requestType = kEchoRequest) {
        write(handshakeFrame(requestType));
        const Frame frame = expect(MessageType::HandshakeAck);
        return HandshakeAck::decode(frame.header, frame.payload);
    }

    void send(uint64_t requestId, const Bytes& payload, MessageType type = kEchoRequest) {
        EXPECT_TRUE(write(frameOf(type, requestId, payload)));
    }

    void expectEcho(uint64_t requestId, const Bytes& payload) {
        const Frame reply = expect(kEchoReply);
        EXPECT_EQ(reply.header.requestId, requestId);
        EXPECT_TRUE(reply.payload == payload) << "a reply of " << reply.payload.size() << " bytes";
    }

    // Waits until the server has sent something, and leaves it unread.
    void awaitData() {
        uint8_t byte = 0;
        EXPECT_EQ(::recv(_socket.native_handle(), &byte, sizeof(byte), MSG_PEEK), 1);
    }

    void close() {
        _socket.close();
    }

private:
    static void requireClosed() {
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            throw std::runtime_error("the server did not answer within the deadline");
        }
    }

    bool readInto(Bytes& bytes) {
        size_t read = 0;
        while (read < bytes.size()) {
            const ssize_t got = ::recv(_socket.native_handle(), bytes.data() + read, bytes.size() - read, /*flags=*/0);
            if (got <= 0) {
                if (got < 0) {
                    requireClosed();
                }
                return false;
            }
            read += static_cast<size_t>(got);
        }
        return true;
    }

    asio::io_context _context;
    asio::ip::tcp::socket _socket{_context};
};

TEST(ServiceServerTest, EachServiceAnswersTheConnectionsThatNamedIt) {
    Served served = serve({.budgetBytes = 16ULL << 20});
    served.other->onBuild = [](Bytes& bytes) { std::reverse(bytes.begin(), bytes.end()); };
    Client echo(served.server->port());
    Client other(served.server->port());
    const HandshakeAck ack = echo.handshake();
    EXPECT_EQ(ack.serverPartitionIndex, kPartitionIndex);
    EXPECT_EQ(ack.maxFrameBytes, kDefaultMaxFrameBytes);
    other.handshake(kOtherRequest);

    uint64_t requestId = 10;
    for (const size_t size : {size_t{8}, size_t{64} << 10, size_t{5} << 20}) {
        const Bytes payload = patternOf(size);
        echo.send(++requestId, payload);
        echo.expectEcho(requestId, payload);
        other.send(++requestId, payload, kOtherRequest);
        other.expectEcho(requestId, Bytes(payload.rbegin(), payload.rend()));
    }

    EXPECT_TRUE(eventually([&] { return served.counters()["bytes_sent"] > (10 << 20); }));
    EXPECT_GT(served.totals["bytes_received"], 10 << 20);
    EXPECT_EQ(served.totals["open_connections"], 2);
    EXPECT_EQ(served.totals["echo_built"], 3);
    EXPECT_EQ(served.totals["other_built"], 3);
    EXPECT_EQ(served.totals["protocol_errors"], 0);
    EXPECT_TRUE(served.totals.contains("echo_budget_waits"));
    EXPECT_FALSE(served.totals.contains("other_budget_waits"));
}

TEST(ServiceServerTest, ABadFirstFrameIsAnsweredWithAnErrorAndAClose) {
    Served served = serve();
    const auto refused = [&](const Bytes& firstBytes, uint64_t requestId) {
        Client client(served.server->port());
        client.write(firstBytes);
        const ErrorMessage error = client.expectError(requestId);
        EXPECT_FALSE(client.read().has_value());
        return error;
    };

    EXPECT_EQ(refused(Client::handshakeFrame(MessageType{999}), 1).errorCode,
              static_cast<uint32_t>(ErrorCode::Protocol));

    const ErrorMessage mismatch = refused(Client::handshakeFrame(kEchoRequest, /*fingerprint=*/1), 1);
    EXPECT_EQ(mismatch.errorCode, static_cast<uint32_t>(ErrorCode::SchemaMismatch));
    EXPECT_NE(mismatch.message.find("client partition 7, process 4242"), std::string::npos) << mismatch.message;

    refused(frameOf(kEchoRequest, /*requestId=*/5, patternOf(8)), 5);
    refused(Goodbye::encode(/*requestId=*/6), 6);

    // Only the header: the server refuses it without waiting for the payload.
    Bytes tooLong = frameOf(MessageType::Handshake, /*requestId=*/8, Bytes(kMaxFirstFramePayloadBytes + 8));
    tooLong.resize(kFrameHeaderBytes);
    refused(tooLong, 8);

    refused(Bytes(kFrameHeaderBytes, 0xff), 0);

    EXPECT_EQ(served.counters()["protocol_errors"], 6);
    EXPECT_TRUE(eventually([&] { return served.counters()["open_connections"] == 0; }));
}

TEST(ServiceServerTest, AForbiddenFrameClosesOnlyItsConnection) {
    Served served = serve();
    Client bystander(served.server->port());
    bystander.handshake();

    const auto refused = [&](const Bytes& frame, uint64_t requestId) {
        Client client(served.server->port());
        client.handshake();
        client.write(frame);
        client.expectError(requestId);
        EXPECT_FALSE(client.read().has_value());
    };
    refused(frameOf(kOtherRequest, /*requestId=*/21, patternOf(8)), 21); // hosted, but not what the handshake named
    refused(frameOf(kEchoRequest, /*requestId=*/22, Bytes{}), 22);       // prepare() throws ProtocolError
    refused(Client::handshakeFrame(kEchoRequest), 1);

    Client leaving(served.server->port());
    leaving.handshake();
    leaving.write(Goodbye::encode(/*requestId=*/0));
    EXPECT_FALSE(leaving.read().has_value());

    bystander.send(/*requestId=*/30, patternOf(64));
    bystander.expectEcho(/*requestId=*/30, patternOf(64));
    EXPECT_EQ(served.counters()["protocol_errors"], 3);
}

TEST(ServiceServerTest, AFailedOrOversizedBuildFailsOnlyItsRequest) {
    constexpr uint64_t kMaxFrame = 1ULL << 20;
    Served served = serve({.budgetBytes = 1024, .maxFrameBytes = kMaxFrame, .onBuild = [](Bytes& bytes) {
                               if (bytes[0] == 1) {
                                   throw std::runtime_error("no such row");
                               }
                               if (bytes[0] == 2) {
                                   throw std::bad_alloc();
                               }
                               if (bytes[0] == 3) {
                                   bytes.resize(kMaxFrame + 8);
                               }
                               if (bytes[0] == 4) {
                                   bytes.resize(kMaxFrame);
                               }
                           }});
    Client client(served.server->port());
    client.handshake();
    const auto failureOf = [&](uint8_t kind) {
        client.send(kind, Bytes(8, kind));
        const ErrorMessage error = client.expectError(kind);
        EXPECT_EQ(error.errorCode, static_cast<uint32_t>(ErrorCode::LookupFailed));
        return error.message;
    };

    EXPECT_EQ(failureOf(1), "no such row");
    EXPECT_EQ(failureOf(2), std::bad_alloc().what());
    const std::string tooLarge = failureOf(3);
    for (const std::string& part :
         {std::to_string(kMaxFrame + 8), std::to_string(kMaxFrame), std::string("GIGL_NATIVE_FETCH_MAX_FRAME_BYTES")}) {
        EXPECT_NE(tooLarge.find(part), std::string::npos) << tooLarge;
    }

    client.send(/*requestId=*/4, Bytes(8, 4)); // exactly at the limit
    EXPECT_EQ(client.expect(kEchoReply).payload.size(), kMaxFrame);
    EXPECT_TRUE(eventually([&] { return served.counters()["echo_budget_bytes_in_use"] == 0; }));
    EXPECT_EQ(served.totals["protocol_errors"], 0);
}

TEST(ServiceServerTest, TheBudgetBoundsTheBuildsAndAnOversizedReplyRunsAlone) {
    Gate gate;
    std::atomic<int> building{0};
    std::atomic<int> mostBuilding{0};
    Served served = serve({.budgetBytes = 2048, .onBuild = [&](Bytes&) {
                               const int now = ++building;
                               int most = mostBuilding.load();
                               while (now > most && !mostBuilding.compare_exchange_weak(most, now)) {
                               }
                               gate.pass();
                               --building;
                           }});
    Client client(served.server->port());
    client.handshake();

    for (uint64_t requestId = 0; requestId < 6; ++requestId) {
        client.send(requestId, patternOf(1024));
    }
    EXPECT_TRUE(eventually([&] { return served.counters()["echo_budget_waits"] == 4 && gate.entered() == 2; }));
    EXPECT_EQ(served.totals["echo_budget_bytes_in_use"], 2048);
    gate.open();
    std::set<uint64_t> answered;
    for (int i = 0; i < 6; ++i) {
        answered.insert(client.expect(kEchoReply).header.requestId);
    }
    EXPECT_EQ(answered.size(), 6U);
    EXPECT_EQ(mostBuilding, 2);
    EXPECT_TRUE(eventually([&] { return served.counters()["echo_budget_bytes_in_use"] == 0; }));

    gate.shut();
    mostBuilding = 0;
    client.send(/*requestId=*/10, patternOf(8192)); // over the whole budget
    client.send(/*requestId=*/11, patternOf(8));
    EXPECT_TRUE(eventually([&] { return served.counters()["echo_budget_waits"] == 5 && gate.entered() == 7; }));
    EXPECT_EQ(served.totals["echo_budget_bytes_in_use"], 8192);
    gate.open();
    client.expectEcho(/*requestId=*/10, patternOf(8192));
    client.expectEcho(/*requestId=*/11, patternOf(8));
    EXPECT_EQ(mostBuilding, 1);
}

TEST(ServiceServerTest, AClientThatLeavesWhileItsReplyWaitsReturnsTheBudget) {
    Gate gate;
    Served served = serve({.budgetBytes = 8, .onBuild = [&](Bytes&) { gate.pass(); }});
    Client staying(served.server->port());
    staying.handshake();
    Client leaving(served.server->port());
    leaving.handshake();

    staying.send(/*requestId=*/1, patternOf(8));
    EXPECT_TRUE(eventually([&] { return gate.entered() == 1; }));
    leaving.send(/*requestId=*/2, patternOf(8));
    EXPECT_TRUE(eventually([&] { return served.counters()["echo_budget_waits"] == 1; }));
    leaving.close();
    EXPECT_TRUE(eventually([&] { return served.counters()["open_connections"] == 1; }));

    gate.open();
    staying.expectEcho(/*requestId=*/1, patternOf(8));
    staying.send(/*requestId=*/3, patternOf(8)); // needs the budget that the other request was granted
    staying.expectEcho(/*requestId=*/3, patternOf(8));
    EXPECT_EQ(served.echo->built, 2);
    EXPECT_TRUE(eventually([&] { return served.counters()["echo_budget_bytes_in_use"] == 0; }));
}

// The request's first byte asks for a reply of that many MiB.
void growToFirstByteMebibytes(Bytes& bytes) {
    bytes.resize(static_cast<size_t>(bytes[0]) << 20);
}

TEST(ServiceServerTest, APeerThatReadsNothingIsClosedAndItsBudgetServesTheNext) {
    Served served = serve({.budgetBytes = 8, .writeStallTimeout = 500ms, .onBuild = growToFirstByteMebibytes});
    Client stalled(served.server->port(), /*receiveBufferBytes=*/64 << 10);
    stalled.handshake();
    Client waiting(served.server->port());
    waiting.handshake();

    stalled.send(/*requestId=*/1, Bytes(8, 64));
    EXPECT_TRUE(eventually([&] { return served.echo->built == 1; }));
    waiting.send(/*requestId=*/2, Bytes(8, 1));
    EXPECT_EQ(waiting.expect(kEchoReply).payload.size(), 1U << 20);
    EXPECT_EQ(served.counters()["write_stall_closes"], 1);
}

TEST(ServiceServerTest, APausedConnectionIsReadAgainOnceItsFramesAreAnswered) {
    Gate gate;
    Served served = serve({.threads = 2, .onBuild = [&](Bytes&) { gate.pass(); }});
    Client client(served.server->port());
    client.handshake();
    for (uint64_t requestId = 0; requestId < 200; ++requestId) {
        client.send(requestId, patternOf(8));
    }
    EXPECT_TRUE(eventually([&] { return served.echo->prepared == kMaxFramesInService; }));
    // A round trip on another connection, through the only IO thread: the paused one has had its chance to read on.
    Client other(served.server->port());
    other.handshake(kOtherRequest);
    other.send(/*requestId=*/1, patternOf(8), kOtherRequest);
    other.expectEcho(/*requestId=*/1, patternOf(8));
    EXPECT_EQ(served.echo->prepared, kMaxFramesInService);

    gate.open();
    std::set<uint64_t> answered;
    for (int i = 0; i < 200; ++i) {
        answered.insert(client.expect(kEchoReply).header.requestId);
    }
    EXPECT_EQ(answered.size(), 200U);
}

TEST(ServiceServerTest, AClientThatSendsAllItsRequestsBeforeItReadsGetsEveryReply) {
    Served served = serve({.onBuild = growToFirstByteMebibytes});
    Client client(served.server->port());
    client.handshake();
    // 600 MiB of replies, more than the queue and the service limit hold together.
    for (uint64_t requestId = 0; requestId < 200; ++requestId) {
        client.send(requestId, Bytes(8, 3));
    }
    std::set<uint64_t> answered;
    for (int i = 0; i < 200; ++i) {
        const Frame reply = client.expect(kEchoReply);
        ASSERT_EQ(reply.payload.size(), 3U << 20);
        answered.insert(reply.header.requestId);
        if (i == 0) {
            EXPECT_LT(served.echo->prepared, 200) << "the queued bytes did not pause the reading";
        }
    }
    EXPECT_EQ(answered.size(), 200U);
}

TEST(ServiceServerTest, AConnectionPausedByItsFramesIsReadAgainWhileThePeerReadsNothing) {
    Gate gate;
    Served served = serve({.onBuild = [&](Bytes& bytes) {
        if (bytes[0] == 0) {
            gate.pass();
        }
        growToFirstByteMebibytes(bytes);
    }});
    Client client(served.server->port(), /*receiveBufferBytes=*/64 << 10);
    client.handshake();
    client.send(/*requestId=*/0, Bytes(8, 64));
    client.awaitData(); // its write stays outstanding, so no frame leaves the queue
    for (uint64_t requestId = 1; requestId < 200; ++requestId) {
        client.send(requestId, Bytes(8, 0));
    }
    EXPECT_TRUE(eventually([&] { return served.echo->prepared == kMaxFramesInService + 1; }));
    // The replies are tiny, so the queued bytes stay far below kMaxQueuedReplyBytes.
    gate.open();
    EXPECT_TRUE(eventually([&] { return served.echo->prepared == 200; }));
}

TEST(ServiceServerTest, AConnectionPausedByItsQueuedBytesIsReadAgainOnceTheyAreWritten) {
    Gate gate;
    // One thread: a build starts only after the reply of the one before it is on its way to the connection.
    Served served = serve({.threads = 1, .onBuild = [&](Bytes& bytes) {
                               if (bytes[0] == 0) {
                                   gate.pass();
                               }
                               growToFirstByteMebibytes(bytes);
                           }});
    Client client(served.server->port(), /*receiveBufferBytes=*/64 << 10);
    client.handshake();
    Client other(served.server->port());
    other.handshake(kOtherRequest);
    // A round trip through the only IO thread, so that it has handled what was posted to it before.
    const auto roundTrip = [&](uint64_t requestId) {
        other.send(requestId, patternOf(8), kOtherRequest);
        other.expectEcho(requestId, patternOf(8));
    };

    static_assert(4 * (64ULL << 20) >= kMaxQueuedReplyBytes);
    for (uint64_t requestId = 0; requestId < 4; ++requestId) {
        client.send(requestId, Bytes(8, 64));
    }
    client.send(/*requestId=*/4, Bytes(8, 0));
    EXPECT_TRUE(eventually([&] { return gate.entered() == 1; }));
    roundTrip(/*requestId=*/1);
    // The read that was pending takes one more request; after it the queued bytes pause the connection.
    client.send(/*requestId=*/5, Bytes(8, 0));
    EXPECT_TRUE(eventually([&] { return served.echo->prepared == 6; }));
    client.send(/*requestId=*/6, Bytes(8, 0));
    roundTrip(/*requestId=*/2);
    EXPECT_EQ(served.echo->prepared, 6);
    // Every build in service finishes while the queue is still full, so only the writes can resume the reading.
    gate.open();
    EXPECT_TRUE(eventually([&] { return served.echo->built == 6; }));
    roundTrip(/*requestId=*/3);

    std::set<uint64_t> answered;
    for (int i = 0; i < 7; ++i) {
        answered.insert(client.expect(kEchoReply).header.requestId);
    }
    EXPECT_EQ(answered.size(), 7U);
}

void expectGoodbyeThenClose(Client& client) {
    client.expect(MessageType::Goodbye);
    EXPECT_FALSE(client.read().has_value());
}

TEST(ServiceServerTest, StopSaysGoodbyeAndWaitsForTheRunningBuilds) {
    Gate gate;
    Served served = serve({.budgetBytes = 8, .onBuild = [&](Bytes&) { gate.pass(); }});
    Client idle(served.server->port());
    idle.handshake();
    Client busy(served.server->port());
    busy.handshake();
    for (uint64_t requestId = 0; requestId < 10; ++requestId) {
        busy.send(requestId, patternOf(8)); // one builds, nine wait for the budget
    }
    EXPECT_TRUE(eventually([&] { return served.counters()["echo_budget_waits"] == 9 && gate.entered() == 1; }));

    std::future<void> stopped = std::async(std::launch::async, [&] { served.server->stop(); });
    expectGoodbyeThenClose(idle);
    expectGoodbyeThenClose(busy);
    EXPECT_EQ(stopped.wait_for(0s), std::future_status::timeout);
    gate.open();
    ASSERT_EQ(stopped.wait_for(kDeadline), std::future_status::ready);
    EXPECT_EQ(served.echo->built, 1); // the waiting ones were skipped
    EXPECT_EQ(served.counters()["echo_budget_bytes_in_use"], 0);
    EXPECT_EQ(served.totals["open_connections"], 0);
    EXPECT_THROW(Client(served.server->port()), asio::system_error);
    served.server->stop();
}

TEST(ServiceServerTest, StopClosesAPeerThatDoesNotReadItsReplies) {
    Served served = serve({.budgetBytes = 8, .onBuild = growToFirstByteMebibytes});
    Client stalled(served.server->port(), /*receiveBufferBytes=*/64 << 10);
    stalled.handshake();
    stalled.send(/*requestId=*/1, Bytes(8, 64));
    stalled.send(/*requestId=*/2, Bytes(8, 64));
    stalled.awaitData(); // the first reply is being written, and the second waits for its budget

    const auto start = std::chrono::steady_clock::now();
    served.server->stop();
    EXPECT_GE(std::chrono::steady_clock::now() - start, kGracefulStopWait);
    EXPECT_EQ(served.counters()["echo_budget_bytes_in_use"], 0);
}

TEST(ServiceServerTest, StopMayRaceWithTrafficAndWithItself) {
    for (int round = 0; round < 5; ++round) {
        Served served = serve({.budgetBytes = 4096});
        std::vector<std::thread> clients;
        for (int i = 0; i < 4; ++i) {
            clients.emplace_back([port = served.server->port()] {
                try {
                    Client client(port);
                    // The server may stop at any point, so a Goodbye may answer the handshake too.
                    client.write(Client::handshakeFrame(kEchoRequest));
                    std::optional<Frame> frame = client.read();
                    uint64_t requestId = 0;
                    while (frame && frame->header.messageType != MessageType::Goodbye &&
                           client.write(frameOf(kEchoRequest, ++requestId, patternOf(4096)))) {
                        frame = client.read();
                    }
                } catch (const std::exception&) {
                    // The server stopped before the connection was made.
                }
            });
        }
        EXPECT_TRUE(eventually([&] { return served.echo->built >= 20 * round + 1; }));
        std::thread second([&] { served.server->stop(); });
        served.server->stop();
        second.join();
        for (std::thread& client : clients) {
            client.join();
        }
    }
}

TEST(ServiceServerTest, StopInAForkedChildReturnsAndLeavesTheParentsServerServing) {
    Served served = serve();
    Client client(served.server->port());
    client.handshake();

    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        int status = 1;
        try {
            served.server->takeCounters();
        } catch (const std::runtime_error&) {
            status = 0;
        }
        served.server->stop();
        served.server.reset();
        ::_exit(status);
    }
    int status = -1;
    EXPECT_TRUE(eventually([&] { return ::waitpid(child, &status, WNOHANG) == child; }));
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << status;

    client.send(/*requestId=*/1, patternOf(8));
    client.expectEcho(/*requestId=*/1, patternOf(8));
}

TEST(ServiceServerTest, AnAcceptFailureIsCountedAndRetried) {
    Served served = serve();
    asio::io_context context;
    asio::ip::tcp::socket socket(context, asio::ip::tcp::v4());

    // No descriptor is left for the accepted socket.
    rlimit original{};
    ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &original), 0);
    const int firstFree = ::dup(0);
    ASSERT_GE(firstFree, 0);
    ::close(firstFree);
    rlimit lowered = original;
    lowered.rlim_cur = static_cast<rlim_t>(firstFree);
    ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &lowered), 0);

    socket.connect({asio::ip::make_address("127.0.0.1"), served.server->port()});
    const bool counted = eventually([&] { return served.counters()["accept_errors"] > 1; });
    ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &original), 0);
    EXPECT_TRUE(counted);

    EXPECT_TRUE(eventually([&] { return served.counters()["open_connections"] == 1; }));
}

TEST(ServiceServerTest, TheConstructorRejectsBadConfigsAndAPortInUse) {
    const auto servicesWith = [](int32_t threads, std::optional<uint64_t> budgetBytes, MessageType secondType) {
        std::vector<HostedService> services;
        services.push_back({std::make_unique<EchoService>("echo", kEchoRequest), threads, budgetBytes});
        services.push_back(
            {std::make_unique<EchoService>("other", secondType), /*threads=*/1, /*maxReplyBytesInFlight=*/{}});
        return services;
    };
    const auto expectRejected = [&](const std::function<void(ServiceServerConfig&)>& breakConfig) {
        ServiceServerConfig config = testConfig({});
        breakConfig(config);
        EXPECT_THROW(ServiceServer(config, servicesWith(/*threads=*/1, /*budgetBytes=*/1, kOtherRequest)),
                     std::invalid_argument);
    };
    expectRejected([](ServiceServerConfig& config) { config.ioThreads = 0; });
    expectRejected([](ServiceServerConfig& config) { config.partitionIndex = -1; });
    expectRejected([](ServiceServerConfig& config) { config.maxFrameBytes = 0; });
    expectRejected([](ServiceServerConfig& config) { config.writeStallTimeout = 0s; });
    EXPECT_THROW(ServiceServer(testConfig({}), servicesWith(/*threads=*/0, /*budgetBytes=*/1, kOtherRequest)),
                 std::invalid_argument);
    EXPECT_THROW(ServiceServer(testConfig({}), servicesWith(/*threads=*/1, /*budgetBytes=*/0, kOtherRequest)),
                 std::invalid_argument);
    EXPECT_THROW(ServiceServer(testConfig({}), servicesWith(/*threads=*/1, /*budgetBytes=*/1, kEchoRequest)),
                 std::invalid_argument);

    const Served served = serve();
    ServiceServerConfig config = testConfig({});
    config.port = served.server->port();
    EXPECT_THROW(ServiceServer(config, {}), std::runtime_error);
}

} // namespace
} // namespace gigl::networking
