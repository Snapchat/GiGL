#include <gtest/gtest.h>

#include <asio.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "distributed/feature_messages.h"
#include "networking/connection.h"

namespace gigl::distributed {
namespace {

using networking::Connection;
using networking::ConnectionClosed;
using networking::decodeFrameHeader;
using networking::FrameHeader;
using networking::kDefaultMaxFrameBytes;
using networking::kFrameHeaderBytes;
using networking::PayloadView;
using networking::ProtocolError;

FrameHeader headerOf(const std::vector<uint8_t>& frame) {
    return decodeFrameHeader(std::span(frame).first<kFrameHeaderBytes>(), kDefaultMaxFrameBytes);
}

// Decodes the first `payloadBytes` payload bytes from a heap block of exactly that size, so that AddressSanitizer
// reports any read past them. A ProtocolError is a valid outcome.
void decodeOrReject(FrameHeader header, const std::vector<uint8_t>& frame, size_t payloadBytes) {
    const auto copy = std::make_unique<uint8_t[]>(payloadBytes);
    std::copy_n(frame.data() + kFrameHeaderBytes, payloadBytes, copy.get());
    try {
        static_cast<void>(FeatureRequest::decode(header, PayloadView(copy.get(), payloadBytes)));
    } catch (const ProtocolError&) {
    }
}

FeatureRequest sampleRequest() {
    constexpr int64_t kMaxInt64 = std::numeric_limits<int64_t>::max();
    return FeatureRequest{{{/*featureTypeId=*/1, FeatureStoreMask::All, {3, kMaxInt64, 0}},
                           {std::numeric_limits<uint32_t>::max(), FeatureStoreMask::Raw, {}},
                           {/*featureTypeId=*/0, FeatureStoreMask::NodeLabels | FeatureStoreMask::Packed, {-1}}}};
}

TEST(FeatureMessagesTest, RequestRoundTrips) {
    const FeatureRequest request = sampleRequest();
    const std::vector<uint8_t> frame = request.encode(/*requestId=*/4);
    EXPECT_EQ(headerOf(frame).requestId, 4U);
    const FeatureRequest decoded =
        FeatureRequest::decode(headerOf(frame), PayloadView(frame).subspan(kFrameHeaderBytes));
    ASSERT_EQ(decoded.subRequests.size(), request.subRequests.size());
    for (size_t index = 0; index < request.subRequests.size(); ++index) {
        EXPECT_EQ(decoded.subRequests[index].featureTypeId, request.subRequests[index].featureTypeId);
        EXPECT_EQ(decoded.subRequests[index].storeMask, request.subRequests[index].storeMask);
        EXPECT_EQ(decoded.subRequests[index].ids, request.subRequests[index].ids);
    }
}

TEST(FeatureMessagesTest, DamagedRequestsAreDecodedOrRejected) {
    const std::vector<uint8_t> frame = sampleRequest().encode(/*requestId=*/1);
    const size_t payloadBytes = frame.size() - kFrameHeaderBytes;
    for (size_t index = 0; index < frame.size(); ++index) {
        for (const uint8_t mask : {0x01, 0x80, 0xFF}) {
            std::vector<uint8_t> damaged = frame;
            damaged[index] ^= mask;
            FrameHeader header{};
            try {
                header = headerOf(damaged);
            } catch (const ProtocolError&) {
                continue;
            }
            decodeOrReject(header, damaged, payloadBytes);
        }
    }
    for (size_t length = 0; length < payloadBytes; ++length) {
        FrameHeader header = headerOf(frame);
        decodeOrReject(header, frame, length); // the header still announces the whole payload
        header.payloadBytes = length;
        decodeOrReject(header, frame, length);
    }
}

TEST(FeatureMessagesTest, RequestWithTooManySubRequestsIsRejected) {
    FeatureRequest request;
    request.subRequests.assign(kMaxFeatureSubRequestsPerFrame + 1, {/*featureTypeId=*/0, FeatureStoreMask::Raw, {}});
    const std::vector<uint8_t> frame = request.encode(/*requestId=*/1);
    EXPECT_THROW(FeatureRequest::decode(headerOf(frame), PayloadView(frame).subspan(kFrameHeaderBytes)), ProtocolError);
}

// The rows of the sample response. The first sub-response has two stores per row (8 and 3 bytes) and a padded block,
// the second has empty rows and the third one store.
const std::vector<FeatureSubResponse> kSubResponses = {
    {FeatureStoreMask::NodeLabels | FeatureStoreMask::Packed, /*rowCount=*/5, /*rowBytes=*/11},
    {FeatureStoreMask::Raw, /*rowCount=*/2, /*rowBytes=*/0},
    {FeatureStoreMask::Raw, /*rowCount=*/3, /*rowBytes=*/20}};
constexpr size_t kTableBytes = 3 * kFeatureSubResponseEntryBytes;

// Byte `column` of wire row `row` of sub-response `subResponse`.
uint8_t rowByte(size_t subResponse, size_t row, size_t column) {
    return static_cast<uint8_t>(subResponse * 101 + row * 23 + column + 1);
}

std::vector<uint8_t> sampleResponseFrame() {
    FeatureResponseFrame response = writeFeatureResponseHead(/*requestId=*/8, kSubResponses);
    for (size_t index = 0; index < kSubResponses.size(); ++index) {
        for (size_t row = 0; row < kSubResponses[index].rowCount; ++row) {
            for (size_t column = 0; column < kSubResponses[index].rowBytes; ++column) {
                response.rowBlocks[index][row * kSubResponses[index].rowBytes + column] = rowByte(index, row, column);
            }
        }
    }
    return {response.frame.data(), response.frame.data() + response.frame.size()};
}

// Output buffers of exactly the size of their rows, filled with 0xEE, and the destination that places into them.
struct Outputs {
    std::vector<uint8_t> labels = std::vector<uint8_t>(5 * 8, 0xEE);
    std::vector<uint8_t> packed = std::vector<uint8_t>(5 * 3, 0xEE);
    std::vector<uint8_t> raw = std::vector<uint8_t>(3 * 20, 0xEE);
};

FeatureDestination destinationOf(const std::shared_ptr<Outputs>& outputs, uint64_t chunkBytes) {
    FeatureDestination destination;
    destination.owner = outputs;
    destination.chunkBytes = chunkBytes;
    destination.subResponses = {{kSubResponses[0].storeMask,
                                 /*wireRowBytes=*/11,
                                 {{outputs->labels.data(), /*rowBytes=*/8, /*wireOffset=*/0},
                                  {outputs->packed.data(), /*rowBytes=*/3, /*wireOffset=*/8}},
                                 /*positions=*/{3, 0, 4, 2, 1}},
                                {kSubResponses[1].storeMask,
                                 /*wireRowBytes=*/0,
                                 {{/*output=*/nullptr, /*rowBytes=*/0, /*wireOffset=*/0}},
                                 /*positions=*/{1, 0}},
                                {kSubResponses[2].storeMask,
                                 /*wireRowBytes=*/20,
                                 {{outputs->raw.data(), /*rowBytes=*/20, /*wireOffset=*/0}},
                                 /*positions=*/{2, 0, 1}}};
    return destination;
}

struct Outcome {
    std::optional<FeatureResponse> response;
    std::exception_ptr failure; // of the read; empty if the header was already refused
};

class ReadHandler : public networking::ConnectionHandler {
public:
    std::function<void(const FrameHeader&)> header;

    void onHeader(const FrameHeader& frameHeader) override {
        header(frameHeader);
    }
    void onProtocolError(const std::string& /*what*/) override {
        connection.lock()->close("bad header");
    }
    void onWritten() override {}
    void onClosed(const std::string& /*reason*/) override {
        header = nullptr;
    }

    std::weak_ptr<Connection> connection;
};

// Sends `bytes` over a loopback connection, closes the sending side and reads them as one response.
Outcome readResponse(const std::vector<uint8_t>& bytes, FeatureDestination destination) {
    asio::io_context context;
    asio::ip::tcp::acceptor acceptor(context, {asio::ip::make_address("127.0.0.1"), /*port_num=*/0});
    asio::ip::tcp::socket sender(context);
    sender.connect(acceptor.local_endpoint());
    auto handler = std::make_shared<ReadHandler>();
    const auto connection = std::make_shared<Connection>(acceptor.accept(), networking::ConnectionOptions{}, handler);
    handler->connection = connection;
    asio::write(sender, asio::buffer(bytes));
    sender.shutdown(asio::ip::tcp::socket::shutdown_send);

    Outcome outcome;
    handler->header = [&](const FrameHeader& header) {
        asio::co_spawn(context,
                       FeatureResponse::read(header, connection, std::move(destination)),
                       [&](const std::exception_ptr& failure, const FeatureResponse& response) {
                           outcome.failure = failure;
                           if (!failure) {
                               outcome.response = response;
                           }
                           connection->close("done");
                       });
    };
    connection->readHeader();
    context.run_for(std::chrono::seconds(10));
    EXPECT_TRUE(context.stopped()) << "the read did not end";
    return outcome;
}

TEST(FeatureMessagesTest, ResponseHeadLaysOutPaddedRowBlocks) {
    FeatureResponseFrame response = writeFeatureResponseHead(/*requestId=*/8, kSubResponses);
    // 55 row bytes padded to 56, none, and 60 padded to 64.
    ASSERT_EQ(response.frame.size(), kFrameHeaderBytes + kTableBytes + 56 + 64);
    EXPECT_EQ(response.frame.size(), featureResponseFrameBytes(kSubResponses));
    const uint8_t* rows = response.frame.data() + kFrameHeaderBytes + kTableBytes;
    EXPECT_EQ(response.rowBlocks,
              (std::vector<uint8_t*>{
                  const_cast<uint8_t*>(rows), const_cast<uint8_t*>(rows) + 56, const_cast<uint8_t*>(rows) + 56}));
    for (const size_t paddingByte : {55, 56 + 60, 56 + 63}) {
        EXPECT_EQ(rows[paddingByte], 0);
    }

    constexpr uint64_t kHuge = std::numeric_limits<uint64_t>::max();
    for (const FeatureSubResponse& tooLarge : {FeatureSubResponse{FeatureStoreMask::Raw, kHuge / 2, /*rowBytes=*/3},
                                               FeatureSubResponse{FeatureStoreMask::Raw, /*rowCount=*/1, kHuge - 2}}) {
        EXPECT_THROW(writeFeatureResponseHead(/*requestId=*/1, std::span(&tooLarge, 1)), std::overflow_error);
    }
}

TEST(FeatureMessagesTest, ReadPlacesRowsAtTheirPositions) {
    const std::vector<uint8_t> frame = sampleResponseFrame();
    // Less than a row, two rows, and everything at once.
    for (const uint64_t chunkBytes : {1U, 25U, 1U << 20}) {
        const auto outputs = std::make_shared<Outputs>();
        const Outcome outcome = readResponse(frame, destinationOf(outputs, chunkBytes));
        ASSERT_TRUE(outcome.response.has_value()) << "chunk " << chunkBytes;
        EXPECT_EQ(outcome.response->payloadBytes, frame.size() - kFrameHeaderBytes);
        const std::vector<size_t> positions = {3, 0, 4, 2, 1};
        for (size_t row = 0; row < positions.size(); ++row) {
            for (size_t column = 0; column < 8; ++column) {
                EXPECT_EQ(outputs->labels[positions[row] * 8 + column], rowByte(0, row, column));
            }
            for (size_t column = 0; column < 3; ++column) {
                EXPECT_EQ(outputs->packed[positions[row] * 3 + column], rowByte(0, row, 8 + column));
            }
        }
        const std::vector<size_t> rawPositions = {2, 0, 1};
        for (size_t row = 0; row < rawPositions.size(); ++row) {
            for (size_t column = 0; column < 20; ++column) {
                EXPECT_EQ(outputs->raw[rawPositions[row] * 20 + column], rowByte(2, row, column));
            }
        }
    }
}

TEST(FeatureMessagesTest, ReadPlacesNothingFromAResponseThatDoesNotMatch) {
    const std::vector<uint8_t> frame = sampleResponseFrame();
    // Every byte of the last table entry: each of its fields has to match. The entries before it match.
    const size_t lastEntry = kFrameHeaderBytes + 2 * kFeatureSubResponseEntryBytes;
    for (size_t index = lastEntry; index < lastEntry + kFeatureSubResponseEntryBytes; ++index) {
        std::vector<uint8_t> damaged = frame;
        damaged[index] ^= 0x01;
        const auto outputs = std::make_shared<Outputs>();
        const Outcome outcome = readResponse(damaged, destinationOf(outputs, /*chunkBytes=*/8));
        ASSERT_TRUE(outcome.failure) << "byte " << index;
        EXPECT_THROW(std::rethrow_exception(outcome.failure), ProtocolError);
        EXPECT_EQ(outputs->labels, Outputs{}.labels);
        EXPECT_EQ(outputs->packed, Outputs{}.packed);
        EXPECT_EQ(outputs->raw, Outputs{}.raw);
    }
}

TEST(FeatureMessagesTest, ReadRejectsNonZeroPadding) {
    std::vector<uint8_t> frame = sampleResponseFrame();
    frame.back() = 1;
    const auto outputs = std::make_shared<Outputs>();
    const Outcome outcome = readResponse(frame, destinationOf(outputs, /*chunkBytes=*/8));
    ASSERT_TRUE(outcome.failure);
    EXPECT_THROW(std::rethrow_exception(outcome.failure), ProtocolError);
}

TEST(FeatureMessagesTest, DamagedResponsesAreReadOrRejected) {
    const std::vector<uint8_t> frame = sampleResponseFrame();
    const auto readOrReject = [](const std::vector<uint8_t>& bytes) {
        const Outcome outcome = readResponse(bytes, destinationOf(std::make_shared<Outputs>(), /*chunkBytes=*/16));
        if (!outcome.failure) {
            return;
        }
        try {
            std::rethrow_exception(outcome.failure);
        } catch (const ProtocolError&) {
        } catch (const ConnectionClosed&) {
        }
    };
    for (size_t index = 0; index < frame.size(); ++index) {
        std::vector<uint8_t> damaged = frame;
        damaged[index] ^= 0xFF;
        readOrReject(damaged);
    }
    for (size_t length = 0; length < frame.size(); ++length) {
        readOrReject({frame.begin(), frame.begin() + static_cast<std::ptrdiff_t>(length)});
    }
}

TEST(FeatureMessagesTest, FingerprintChangesWithEachSchemaProperty) {
    const std::vector<FeatureTypeSchema> types = {
        {"node/a",
         {/*present=*/true, /*scalarType=*/4, /*columns=*/1, /*rowBytes=*/8},
         {/*present=*/true, /*scalarType=*/6, /*columns=*/4, /*rowBytes=*/16},
         {/*present=*/false, /*scalarType=*/0, /*columns=*/0, /*rowBytes=*/0}}};
    const uint64_t fingerprint = featureSchemaFingerprint(types, /*numPartitions=*/2);
    EXPECT_EQ(fingerprint, 4160638064605084978ULL);
    EXPECT_NE(featureSchemaFingerprint(types, /*numPartitions=*/3), fingerprint);
    const std::vector<std::function<void(FeatureTypeSchema&)>> changes = {
        [](FeatureTypeSchema& type) { type.key = "node/b"; },
        [](FeatureTypeSchema& type) { type.packed.present = true; },
        [](FeatureTypeSchema& type) { type.raw.scalarType = 7; },
        [](FeatureTypeSchema& type) { type.raw.columns = 8; },
        [](FeatureTypeSchema& type) { type.raw.rowBytes = 32; },
        [](FeatureTypeSchema& type) { std::swap(type.nodeLabels, type.raw); },
    };
    for (size_t index = 0; index < changes.size(); ++index) {
        std::vector<FeatureTypeSchema> changed = types;
        changes[index](changed[0]);
        EXPECT_NE(featureSchemaFingerprint(changed, /*numPartitions=*/2), fingerprint) << "change " << index;
    }
    EXPECT_THROW(featureSchemaFingerprint({types[0], types[0]}, /*numPartitions=*/2), std::invalid_argument);
}

} // namespace
} // namespace gigl::distributed
