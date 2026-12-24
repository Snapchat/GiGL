#include "networking/service_client.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "networking/payload_codec.h"

namespace gigl::networking {
namespace {

using Tcp = asio::ip::tcp;
using namespace std::chrono_literals;

constexpr MessageType kEchoRequestType{kFirstServiceMessageType};
constexpr MessageType kEchoResponseType{kFirstServiceMessageType + 1};
constexpr uint64_t kFingerprint = 0x1234;
constexpr auto kPatience = 30s; // for anything that must happen

std::vector<uint8_t> echoFrame(MessageType type, uint64_t requestId, std::span<const int64_t> values) {
    FrameWriter writer(type, /*flags=*/0, values.size(), requestId, values.size_bytes());
    writer.putInt64s(values);
    return writer.release();
}

std::vector<int64_t> valuesOf(const FrameHeader& header, PayloadView payload) {
    PayloadReader reader(payload);
    std::vector<int64_t> values = reader.takeInt64s(header.entryCount);
    reader.requireEnd();
    return values;
}

// ---- The echo messages ------------------------------------------------------------------------------------------

struct EchoResponse {
    static EchoResponse decode(const FrameHeader& header, PayloadView payload) {
        requireHeader(header, kEchoResponseType, /*allowedFlags=*/0, /*hasEntries=*/true, payload.size());
        return {valuesOf(header, payload)};
    }

    std::vector<int64_t> values;
};

struct EchoRequest {
    static constexpr MessageType kMessageType = kEchoRequestType;

    std::vector<uint8_t> encode(uint64_t requestId) const {
        return echoFrame(kMessageType, requestId, values);
    }
    void check(const EchoResponse& response) const {
        if (response.values != values) {
            throw ProtocolError("the echo does not match its request");
        }
    }

    std::vector<int64_t> values;
};

struct RowsDestination {
    std::shared_ptr<std::vector<int64_t>> rows;  // sized to what the reply must hold
    std::shared_ptr<std::promise<void>> started; // set once the first chunk is in; may be null
};

// The echo read in stages, straight into its destination.
struct EchoRows {
    static asio::awaitable<EchoRows> read(FrameHeader header,
                                          std::shared_ptr<Connection> connection,
                                          RowsDestination destination) {
        requireHeader(header, kEchoResponseType, /*allowedFlags=*/0, /*hasEntries=*/true, header.payloadBytes);
        constexpr size_t kChunkRows = 1000;
        std::vector<int64_t>& rows = *destination.rows;
        for (size_t first = 0; first < rows.size(); first += kChunkRows) {
            const size_t count = std::min(kChunkRows, rows.size() - first);
            const PayloadView chunk = co_await receive(connection, count * sizeof(int64_t));
            std::memcpy(rows.data() + first, chunk.data(), chunk.size());
            if (first == 0 && destination.started) {
                destination.started->set_value();
            }
        }
        co_return EchoRows{rows.size()};
    }

    size_t rowCount;
};

// ---- The caller's side ------------------------------------------------------------------------------------------

using Reply = std::future<std::vector<int64_t>>;
using ReplyPromise = std::shared_ptr<std::promise<std::vector<int64_t>>>;

asio::awaitable<void> runEcho(ServiceClient* client, int32_t partition, EchoRequest request, ReplyPromise promise) {
    try {
        EchoResponse response = co_await client->call<EchoRequest, EchoResponse>(partition, std::move(request));
        promise->set_value(std::move(response.values));
    } catch (...) {
        promise->set_exception(std::current_exception());
    }
}

Reply echo(ServiceClient& client, int32_t partition, std::vector<int64_t> values) {
    auto promise = std::make_shared<std::promise<std::vector<int64_t>>>();
    Reply reply = promise->get_future();
    client.post([&client, partition, values = std::move(values), promise] {
        client.spawn(runEcho(&client, partition, EchoRequest{values}, promise));
    });
    return reply;
}

asio::awaitable<void> runStagedEcho(
    ServiceClient* client, int32_t partition, EchoRequest request, RowsDestination destination, ReplyPromise promise) {
    const std::shared_ptr<std::vector<int64_t>> rows = destination.rows;
    try {
        co_await client->call<EchoRequest, EchoRows>(partition, std::move(request), std::move(destination));
        promise->set_value(*rows);
    } catch (...) {
        promise->set_exception(std::current_exception());
    }
}

Reply stagedEcho(ServiceClient& client,
                 int32_t partition,
                 std::vector<int64_t> values,
                 std::shared_ptr<std::promise<void>> started = nullptr) {
    auto promise = std::make_shared<std::promise<std::vector<int64_t>>>();
    Reply reply = promise->get_future();
    RowsDestination destination{std::make_shared<std::vector<int64_t>>(values.size()), std::move(started)};
    client.post([&client, partition, values = std::move(values), destination, promise] {
        client.spawn(runStagedEcho(&client, partition, EchoRequest{values}, destination, promise));
    });
    return reply;
}

// The text of the PeerError that ended a call, or what else happened.
std::string errorOf(Reply& reply) {
    if (reply.wait_for(kPatience) != std::future_status::ready) {
        return "the call did not end";
    }
    try {
        reply.get();
    } catch (const PeerError& error) {
        return error.what();
    }
    return "the call succeeded";
}

std::vector<int64_t> valueOf(Reply& reply) {
    if (reply.wait_for(kPatience) != std::future_status::ready) {
        throw std::runtime_error("the call did not end");
    }
    return reply.get();
}

// ---- The scripted server ----------------------------------------------------------------------------------------

bool readableWithin(int descriptor, std::chrono::milliseconds patience) {
    pollfd entry{descriptor, POLLIN, 0};
    return ::poll(&entry, /*nfds=*/1, static_cast<int>(patience.count())) == 1;
}

struct Frame {
    FrameHeader header;
    std::vector<uint8_t> payload;
};

// The server's end of one connection, driven by the test thread.
struct ServerConnection {
    bool readInto(std::span<uint8_t> bytes) {
        size_t done = 0;
        while (done < bytes.size()) {
            if (!readableWithin(socket.native_handle(), kPatience)) {
                throw std::runtime_error("the client sent nothing");
            }
            asio::error_code error;
            done += socket.read_some(asio::buffer(bytes.data() + done, bytes.size() - done), error);
            if (error) {
                return false;
            }
        }
        return true;
    }

    // Empty once the client has closed.
    std::optional<Frame> tryRead() {
        std::array<uint8_t, kFrameHeaderBytes> bytes{};
        if (!readInto(bytes)) {
            return std::nullopt;
        }
        Frame frame{decodeFrameHeader(bytes, kDefaultMaxFrameBytes), {}};
        frame.payload.resize(frame.header.payloadBytes);
        if (!readInto(frame.payload)) {
            return std::nullopt;
        }
        return frame;
    }

    Frame read() {
        std::optional<Frame> frame = tryRead();
        if (!frame) {
            throw std::runtime_error("the client closed the connection");
        }
        return std::move(*frame);
    }

    void send(std::span<const uint8_t> bytes) {
        asio::error_code ignored; // the client may have closed
        asio::write(socket, asio::buffer(bytes.data(), bytes.size()), ignored);
    }

    void ack(int32_t partition, uint64_t maxFrameBytes = kDefaultMaxFrameBytes) {
        send(HandshakeAck{static_cast<uint32_t>(partition), maxFrameBytes}.encode(/*requestId=*/0));
    }

    void answer(const Frame& request) {
        send(echoFrame(kEchoResponseType, request.header.requestId, valuesOf(request.header, request.payload)));
    }

    void sendError(uint64_t requestId, ErrorCode code, const std::string& text) {
        send(ErrorMessage{static_cast<uint32_t>(code), text}.encode(requestId));
    }

    Tcp::socket socket;
};

class ScriptedServer {
public:
    ScriptedServer() : _acceptor(_context, Tcp::endpoint(asio::ip::address_v4::loopback(), /*port=*/0)) {}

    uint16_t port() const {
        return _acceptor.local_endpoint().port();
    }

    // A connection whose Handshake has been read and not answered.
    ServerConnection accept() {
        if (!readableWithin(_acceptor.native_handle(), kPatience)) {
            throw std::runtime_error("the client did not connect");
        }
        ServerConnection connection{_acceptor.accept()};
        const Frame frame = connection.read();
        const Handshake handshake = Handshake::decode(frame.header, frame.payload);
        EXPECT_EQ(handshake.schemaFingerprint, kFingerprint);
        EXPECT_EQ(handshake.requestType, kEchoRequestType);
        EXPECT_EQ(handshake.clientPartitionIndex, 0U);
        return connection;
    }

    ServerConnection acceptAndAck(int32_t partition) {
        ServerConnection connection = accept();
        connection.ack(partition);
        return connection;
    }

private:
    asio::io_context _context;
    Tcp::acceptor _acceptor;
};

// A client of partition 0, whose peers are the partitions 1, 2, ... at these ports.
ServiceClientConfig configFor(const std::vector<uint16_t>& ports) {
    ServiceClientConfig config;
    config.name = "neighbor fetch";
    config.requestType = kEchoRequestType;
    config.schemaFingerprint = kFingerprint;
    config.numPartitions = static_cast<int32_t>(ports.size()) + 1;
    for (size_t i = 0; i < ports.size(); ++i) {
        config.peers.push_back({"127.0.0.1", ports[i], static_cast<int32_t>(i) + 1});
    }
    config.requestTimeoutSeconds = 60;
    return config;
}

std::string label(int32_t partition, const ScriptedServer& server) {
    return "partition " + std::to_string(partition) + " (127.0.0.1:" + std::to_string(server.port()) + "): ";
}

// A call to the healthy peer 2, on a connection that the server has not seen yet.
void expectPeerTwoWorks(ServiceClient& client, ScriptedServer& server, std::optional<ServerConnection>& connection) {
    Reply reply = echo(client, /*partition=*/2, {5, 6});
    if (!connection) {
        connection.emplace(server.acceptAndAck(/*partition=*/2));
    }
    connection->answer(connection->read());
    EXPECT_EQ(valueOf(reply), (std::vector<int64_t>{5, 6}));
}

// ---- Tests ------------------------------------------------------------------------------------------------------

TEST(ServiceClientTest, CallsRotateOverTheConnectionsAndAreAnsweredInAnyOrder) {
    ScriptedServer server;
    ServiceClientConfig config = configFor({server.port()});
    config.connectionsPerPeer = 3;
    ServiceClient client(config);
    std::vector<Reply> replies;
    for (int64_t i = 0; i < 30; ++i) {
        replies.push_back(echo(client, /*partition=*/1, {i, i + 1}));
    }
    std::vector<ServerConnection> connections;
    for (int i = 0; i < 3; ++i) {
        connections.push_back(server.accept());
    }
    // Requests wait for the HandshakeAck.
    EXPECT_FALSE(readableWithin(connections[0].socket.native_handle(), 50ms));
    std::vector<std::vector<Frame>> requests(3);
    for (size_t i = 0; i < 3; ++i) {
        connections[i].ack(/*partition=*/1);
        for (int k = 0; k < 10; ++k) {
            requests[i].push_back(connections[i].read());
        }
    }
    for (size_t i = 0; i < 3; ++i) {
        for (auto request = requests[i].rbegin(); request != requests[i].rend(); ++request) {
            connections[i].answer(*request);
        }
    }
    for (int64_t i = 0; i < 30; ++i) {
        EXPECT_EQ(valueOf(replies[static_cast<size_t>(i)]), (std::vector<int64_t>{i, i + 1}));
    }
    const ServiceClientCounters counters = client.takeCounters();
    EXPECT_EQ(counters.framesSent, 30);
    EXPECT_GT(counters.bytesSent, 30 * 48);
    EXPECT_GT(counters.bytesReceived, 30 * 48);
    EXPECT_EQ(client.takeCounters().framesSent, 0);
}

TEST(ServiceClientTest, ReadsRepliesInStagesAndWholeOnOneConnection) {
    ScriptedServer server;
    ServiceClient client(configFor({server.port()}));
    std::vector<int64_t> values(300000);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<int64_t>(i) * 7;
    }
    Reply staged = stagedEcho(client, /*partition=*/1, values);
    ServerConnection connection = server.acceptAndAck(/*partition=*/1);
    connection.answer(connection.read());
    EXPECT_EQ(valueOf(staged), values);

    Reply whole = echo(client, /*partition=*/1, values);
    connection.answer(connection.read());
    EXPECT_EQ(valueOf(whole), values);

    // A reader that leaves payload behind would lose the framing, so it fails the peer.
    Reply shortRead = stagedEcho(client, /*partition=*/1, {1});
    const Frame request = connection.read();
    connection.send(echoFrame(kEchoResponseType, request.header.requestId, std::vector<int64_t>{1, 2}));
    EXPECT_EQ(errorOf(shortRead), label(1, server) + "protocol error: the reply was not read to its end");
}

struct Misbehaviour {
    std::string name;
    bool beforeAck; // done to a connection instead of acking it
    // `request` is the first one read on `connection`; it is empty before the ack.
    void (*act)(ServerConnection& connection, const Frame& request);
    std::string cause; // part of the failure text
};

void sendHeader(ServerConnection& connection, FrameHeader header) {
    std::vector<uint8_t> bytes(sizeof(header));
    std::memcpy(bytes.data(), &header, sizeof(header));
    connection.send(bytes);
}

const std::vector<Misbehaviour> kMisbehaviours{
    {"WrongMagic",
     false,
     [](ServerConnection& connection, const Frame&) { connection.send(std::vector<uint8_t>(kFrameHeaderBytes, 0)); },
     "protocol error: wrong frame magic"},
    {"OversizeFrame",
     false,
     [](ServerConnection& connection, const Frame& request) {
         FrameHeader header = request.header;
         header.payloadBytes = kDefaultMaxFrameBytes + 8;
         sendHeader(connection, header);
     },
     "exceeds the limit"},
    {"UnknownRequestId",
     false,
     [](ServerConnection& connection, const Frame&) {
         connection.send(echoFrame(kEchoResponseType, /*requestId=*/999, {}));
     },
     "for request 999, which is not pending"},
    {"UnexpectedMessageType",
     false,
     [](ServerConnection& connection, const Frame& request) {
         connection.send(echoFrame(MessageType{99}, request.header.requestId, {}));
     },
     "protocol error: expected message type 17, got 99"},
    {"ReplyThatFailsTheCheck",
     false,
     [](ServerConnection& connection, const Frame& request) {
         connection.send(echoFrame(kEchoResponseType, request.header.requestId, std::vector<int64_t>{-1}));
     },
     "protocol error: the echo does not match its request"},
    {"ErrorFrame",
     false,
     [](ServerConnection& connection, const Frame&) {
         connection.sendError(/*requestId=*/0, ErrorCode::Protocol, "bad frame");
     },
     "the peer reported protocol error: bad frame"},
    {"Goodbye",
     false,
     [](ServerConnection& connection, const Frame&) { connection.send(Goodbye::encode(/*requestId=*/0)); },
     "the peer sent GOODBYE and is shutting down"},
    {"Close",
     false,
     [](ServerConnection& connection, const Frame&) { connection.socket.close(); },
     "connection closed by the peer while awaiting a reply"},
    {"CloseInTheMiddleOfAReply",
     false,
     [](ServerConnection& connection, const Frame& request) {
         std::vector<uint8_t> frame =
             echoFrame(kEchoResponseType, request.header.requestId, std::vector<int64_t>(100000, 1));
         frame.resize(frame.size() / 2);
         connection.send(frame);
         connection.socket.close();
     },
     "connection closed by the peer while reading a reply"},
    {"RefusedHandshake",
     true,
     [](ServerConnection& connection, const Frame&) {
         connection.sendError(/*requestId=*/0, ErrorCode::SchemaMismatch, "other schema");
     },
     "the peer reported schema mismatch: other schema"},
    {"WrongPartition",
     true,
     [](ServerConnection& connection, const Frame&) { connection.ack(/*partition=*/7); },
     "the server at this address serves partition 7, not partition 1"},
    {"SmallerFrameLimit",
     true,
     [](ServerConnection& connection, const Frame&) { connection.ack(/*partition=*/1, /*maxFrameBytes=*/1024); },
     "the peer's maxFrameBytes 1024 is below this client's 2147483648; GIGL_NATIVE_FETCH_MAX_FRAME_BYTES"},
    {"CloseInTheHandshake",
     true,
     [](ServerConnection& connection, const Frame&) { connection.socket.close(); },
     "connection closed by the peer while awaiting the HandshakeAck"},
    {"LookupFailedInTheHandshake",
     true,
     [](ServerConnection& connection, const Frame&) {
         connection.sendError(/*requestId=*/1, ErrorCode::LookupFailed, "no rows");
     },
     "protocol error: a lookup failed Error before the HandshakeAck"},
};

class ServiceClientFailureTest : public ::testing::TestWithParam<Misbehaviour> {};

TEST_P(ServiceClientFailureTest, FailsEveryCallOfThePeerAndNoOther) {
    const Misbehaviour& misbehaviour = GetParam();
    ScriptedServer bad;
    ScriptedServer good;
    ServiceClientConfig config = configFor({bad.port(), good.port()});
    config.connectionsPerPeer = 2;
    ServiceClient client(config);
    std::vector<Reply> replies;
    for (int64_t i = 0; i < 4; ++i) {
        replies.push_back(echo(client, /*partition=*/1, {i}));
    }
    ServerConnection first = bad.accept();
    ServerConnection second = bad.accept();
    if (misbehaviour.beforeAck) {
        misbehaviour.act(first, Frame{});
    } else {
        first.ack(/*partition=*/1);
        second.ack(/*partition=*/1);
        const Frame request = first.read();
        first.read();
        second.read();
        second.read();
        misbehaviour.act(first, request);
    }

    const std::string error = errorOf(replies[0]);
    EXPECT_TRUE(error.starts_with(label(1, bad))) << error;
    EXPECT_NE(error.find(misbehaviour.cause), std::string::npos) << error;
    for (size_t i = 1; i < replies.size(); ++i) {
        EXPECT_EQ(errorOf(replies[i]), error);
    }
    // Both connections close, and a later call gets the first cause.
    while (second.tryRead()) {
    }
    Reply later = echo(client, /*partition=*/1, {9});
    EXPECT_EQ(errorOf(later), error);
    // Peer 2 has two connections too; this call uses one of them.
    Reply other = echo(client, /*partition=*/2, {5});
    ServerConnection healthy = good.acceptAndAck(/*partition=*/2);
    ServerConnection spare = good.acceptAndAck(/*partition=*/2);
    healthy.answer(healthy.read());
    EXPECT_EQ(valueOf(other), std::vector<int64_t>{5});
}

INSTANTIATE_TEST_SUITE_P(Misbehaviours,
                         ServiceClientFailureTest,
                         ::testing::ValuesIn(kMisbehaviours),
                         [](const ::testing::TestParamInfo<Misbehaviour>& info) { return info.param.name; });

TEST(ServiceClientTest, APeerThatNobodyListensForFails) {
    uint16_t port = 0;
    {
        const ScriptedServer closed;
        port = closed.port();
    }
    ServiceClient client(configFor({port}));
    Reply reply = echo(client, /*partition=*/1, {1});
    const std::string error = errorOf(reply);
    EXPECT_NE(error.find("): connect failed: "), std::string::npos) << error;
}

enum class SilentAt : uint8_t { Handshake, Reply, MiddleOfReply };

class ServiceClientDeadlineTest : public ::testing::TestWithParam<SilentAt> {};

TEST_P(ServiceClientDeadlineTest, APassedDeadlineFailsThePeer) {
    ScriptedServer silent;
    ScriptedServer good;
    ServiceClientConfig config = configFor({silent.port(), good.port()});
    config.requestTimeoutSeconds = 1;
    ServiceClient client(config);
    std::optional<ServerConnection> healthy;
    expectPeerTwoWorks(client, good, healthy);

    const auto start = std::chrono::steady_clock::now();
    // Small, so that it arrives well within the deadline on a loaded machine; half its reply still holds the header.
    Reply first = echo(client, /*partition=*/1, std::vector<int64_t>(64, 3));
    Reply second = echo(client, /*partition=*/1, {4});
    ServerConnection connection = silent.accept();
    std::string what = " while awaiting the HandshakeAck";
    if (GetParam() != SilentAt::Handshake) {
        connection.ack(/*partition=*/1);
        const Frame request = connection.read();
        connection.read();
        what = " while awaiting a reply";
        if (GetParam() == SilentAt::MiddleOfReply) {
            std::vector<uint8_t> frame =
                echoFrame(kEchoResponseType, request.header.requestId, valuesOf(request.header, request.payload));
            frame.resize(frame.size() / 2);
            connection.send(frame);
            what = " while reading a reply";
        }
    }
    const std::string expected = label(1, silent) + "no reply within the 1 s request timeout" + what;
    EXPECT_EQ(errorOf(first), expected);
    EXPECT_EQ(errorOf(second), expected);
    EXPECT_GE(std::chrono::steady_clock::now() - start, 1s);
    EXPECT_FALSE(connection.tryRead());
    expectPeerTwoWorks(client, good, healthy);
}

INSTANTIATE_TEST_SUITE_P(Stages,
                         ServiceClientDeadlineTest,
                         ::testing::Values(SilentAt::Handshake, SilentAt::Reply, SilentAt::MiddleOfReply));

TEST(ServiceClientTest, AFailedLookupFailsItsOwnCallOnly) {
    ScriptedServer server;
    ServiceClient client(configFor({server.port()}));
    Reply first = echo(client, /*partition=*/1, {1});
    Reply failed = echo(client, /*partition=*/1, {2});
    Reply third = echo(client, /*partition=*/1, {3});
    ServerConnection connection = server.acceptAndAck(/*partition=*/1);
    const Frame firstRequest = connection.read();
    const Frame failedRequest = connection.read();
    const Frame thirdRequest = connection.read();
    connection.sendError(failedRequest.header.requestId, ErrorCode::LookupFailed, "no such id");
    EXPECT_EQ(errorOf(failed), label(1, server) + "the peer reported lookup failed: no such id");
    connection.answer(thirdRequest);
    connection.answer(firstRequest);
    EXPECT_EQ(valueOf(first), std::vector<int64_t>{1});
    EXPECT_EQ(valueOf(third), std::vector<int64_t>{3});
}

TEST(ServiceClientTest, ARequestOverTheFrameLimitFailsItsOwnCallOnly) {
    ScriptedServer server;
    ServiceClientConfig config = configFor({server.port()});
    config.maxFrameBytes = 64;
    ServiceClient client(config);
    Reply large = echo(client, /*partition=*/1, std::vector<int64_t>(9, 0));
    EXPECT_EQ(errorOf(large),
              label(1, server) +
                  "a request frame of 72 payload bytes exceeds maxFrameBytes 64 (GIGL_NATIVE_FETCH_MAX_FRAME_BYTES); "
                  "ask for fewer ids per fetch");
    Reply small = echo(client, /*partition=*/1, {1});
    ServerConnection connection = server.acceptAndAck(/*partition=*/1);
    connection.answer(connection.read());
    EXPECT_EQ(valueOf(small), std::vector<int64_t>{1});
}

// A coroutine that outlives its first call, as a merge window does: what it asks next fails too.
asio::awaitable<void> runTwoEchoes(ServiceClient* client, ReplyPromise promise) {
    try {
        EchoRequest request{{1}};
        co_await client->call<EchoRequest, EchoResponse>(/*partitionIndex=*/1, std::move(request));
    } catch (const PeerError&) {
    }
    EchoRequest request{{2}};
    co_await runEcho(client, /*partition=*/2, std::move(request), std::move(promise));
}

TEST(ServiceClientTest, ShutdownEndsCallsInEveryState) {
    for (int repetition = 0; repetition < 100; ++repetition) {
        ScriptedServer handshaking;
        ScriptedServer ready;
        ScriptedServer untouched;
        auto client = std::make_unique<ServiceClient>(configFor({handshaking.port(), ready.port(), untouched.port()}));

        auto started = std::make_shared<std::promise<void>>();
        std::future<void> midReply = started->get_future();
        std::vector<Reply> replies;
        replies.push_back(stagedEcho(*client, /*partition=*/2, std::vector<int64_t>(5000, 1), started));
        ServerConnection connection = ready.acceptAndAck(/*partition=*/2);
        const Frame request = connection.read();
        std::vector<uint8_t> frame =
            echoFrame(kEchoResponseType, request.header.requestId, valuesOf(request.header, request.payload));
        frame.resize(frame.size() / 2);
        connection.send(frame);
        ASSERT_EQ(midReply.wait_for(kPatience), std::future_status::ready);

        replies.push_back(echo(*client, /*partition=*/2, {2})); // awaiting a reply
        connection.read();
        replies.push_back(echo(*client, /*partition=*/1, {3})); // awaiting the handshake
        ServerConnection unanswered = handshaking.accept();
        auto twoEchoes = std::make_shared<std::promise<std::vector<int64_t>>>();
        replies.push_back(twoEchoes->get_future());
        client->post([&client = *client, twoEchoes] { client.spawn(runTwoEchoes(&client, twoEchoes)); });
        replies.push_back(echo(*client, /*partition=*/3, {4})); // resolving, connecting or not started

        std::thread concurrent([&client] { client->shutdown(); });
        client->shutdown();
        for (Reply& reply : replies) {
            ASSERT_EQ(reply.wait_for(0s), std::future_status::ready);
            const std::string error = errorOf(reply);
            EXPECT_NE(error.find("): neighbor fetch client shut down"), std::string::npos) << error;
        }
        concurrent.join();

        const std::optional<Frame> goodbye = connection.tryRead();
        ASSERT_TRUE(goodbye);
        EXPECT_EQ(goodbye->header.messageType, MessageType::Goodbye);
        EXPECT_FALSE(connection.tryRead());
        try {
            client->post([] {});
            ADD_FAILURE() << "post after shutdown returned";
        } catch (const std::runtime_error& error) {
            EXPECT_STREQ(error.what(), "neighbor fetch client shut down");
        }
        client.reset();
    }
}

TEST(ServiceClientTest, AForkedChildCannotUseTheClientAndCanDestroyIt) {
    ScriptedServer server;
    auto client = std::make_unique<ServiceClient>(configFor({server.port()}));
    Reply reply = echo(*client, /*partition=*/1, {1});
    ServerConnection connection = server.acceptAndAck(/*partition=*/1);
    const Frame request = connection.read();

    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        int refused = 0;
        try {
            client->post([] {});
        } catch (const std::runtime_error&) {
            ++refused;
        }
        try {
            client->shutdown();
        } catch (const std::runtime_error&) {
            ++refused;
        }
        client.reset();
        ::_exit(refused == 2 ? 0 : 1);
    }
    int status = 0;
    const auto deadline = std::chrono::steady_clock::now() + kPatience;
    pid_t exited = 0;
    while (exited == 0 && std::chrono::steady_clock::now() < deadline) {
        exited = ::waitpid(child, &status, WNOHANG);
        std::this_thread::sleep_for(1ms);
    }
    ASSERT_EQ(exited, child) << "the child hung";
    EXPECT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
    // The child left the parent's connection alone.
    connection.answer(request);
    EXPECT_EQ(valueOf(reply), std::vector<int64_t>{1});
}

TEST(ServiceClientTest, RejectsBadConfigs) {
    const ServiceClientConfig valid = configFor({1, 2});
    const auto rejects = [&valid](void (*change)(ServiceClientConfig&)) {
        ServiceClientConfig config = valid;
        change(config);
        EXPECT_THROW(ServiceClient{config}, std::invalid_argument);
    };
    rejects([](ServiceClientConfig& config) { config.partitionIndex = 3; });
    rejects([](ServiceClientConfig& config) { config.requestTimeoutSeconds = 0; });
    rejects([](ServiceClientConfig& config) { config.maxFrameBytes = 0; });
    rejects([](ServiceClientConfig& config) { config.connectionsPerPeer = 9; });
    rejects([](ServiceClientConfig& config) { config.peers.pop_back(); });
    rejects([](ServiceClientConfig& config) { config.peers[0].partitionIndex = 0; });
    rejects([](ServiceClientConfig& config) { config.peers[0].partitionIndex = 2; });
}

} // namespace
} // namespace gigl::networking
