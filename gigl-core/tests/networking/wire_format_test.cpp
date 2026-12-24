#include "networking/wire_format.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace gigl::networking {
namespace {

constexpr uint64_t kMaxFrameBytes = 1ULL << 20;

FrameHeader headerOf(const std::vector<uint8_t>& frame) {
    return decodeFrameHeader(std::span(frame).first<kFrameHeaderBytes>(), kMaxFrameBytes);
}

// The payload as an exact-size heap copy, so that AddressSanitizer sees any read past its end.
std::vector<uint8_t> payloadOf(const std::vector<uint8_t>& frame) {
    return {frame.begin() + kFrameHeaderBytes, frame.end()};
}

template<typename Message>
Message decodeFrame(const std::vector<uint8_t>& frame) {
    return Message::decode(headerOf(frame), payloadOf(frame));
}

struct ControlFrame {
    std::string name;
    std::vector<uint8_t> frame;
    std::function<void(const std::vector<uint8_t>&)> decode;
};

std::vector<ControlFrame> controlFrames() {
    return {
        {"Handshake",
         Handshake{/*schemaFingerprint=*/1, MessageType{16}, /*clientPartitionIndex=*/2, /*clientProcessId=*/3}.encode(
             /*requestId=*/4),
         [](const auto& frame) { decodeFrame<Handshake>(frame); }},
        {"HandshakeAck",
         HandshakeAck{/*serverPartitionIndex=*/1, /*maxFrameBytes=*/2}.encode(/*requestId=*/3),
         [](const auto& frame) { decodeFrame<HandshakeAck>(frame); }},
        {"ErrorMessage",
         ErrorMessage{/*errorCode=*/3, "no such edge type"}.encode(/*requestId=*/4),
         [](const auto& frame) { decodeFrame<ErrorMessage>(frame); }},
        {"Goodbye",
         Goodbye{}.encode(/*requestId=*/1),
         [](const auto& frame) {
             requireHeader(headerOf(frame),
                           MessageType::Goodbye,
                           /*allowedFlags=*/0,
                           /*hasEntries=*/false,
                           /*payloadSize=*/0);
         }},
    };
}

// Makes the header announce the bytes that follow it, so that the message decoder, not the size check, sees them.
void matchPayloadBytes(std::vector<uint8_t>& frame) {
    const uint64_t payloadBytes = frame.size() - kFrameHeaderBytes;
    std::memcpy(frame.data() + offsetof(FrameHeader, payloadBytes), &payloadBytes, sizeof(payloadBytes));
}

TEST(WireFormatTest, ControlMessagesRoundTrip) {
    const std::vector<uint8_t> handshakeFrame =
        Handshake{/*schemaFingerprint=*/1ULL << 63, MessageType{17}, /*clientPartitionIndex=*/2, /*clientProcessId=*/3}
            .encode(/*requestId=*/4);
    EXPECT_EQ(headerOf(handshakeFrame).requestId, 4U);
    const auto handshake = decodeFrame<Handshake>(handshakeFrame);
    EXPECT_EQ(handshake.schemaFingerprint, 1ULL << 63);
    EXPECT_EQ(handshake.requestType, MessageType{17});
    EXPECT_EQ(handshake.clientPartitionIndex, 2U);
    EXPECT_EQ(handshake.clientProcessId, 3U);

    const auto ack = decodeFrame<HandshakeAck>(
        HandshakeAck{/*serverPartitionIndex=*/5, /*maxFrameBytes=*/6}.encode(/*requestId=*/0));
    EXPECT_EQ(ack.serverPartitionIndex, 5U);
    EXPECT_EQ(ack.maxFrameBytes, 6U);

    for (const std::string& text : {std::string(), std::string("12345678"), std::string("lookup\0failed", 13)}) {
        const std::vector<uint8_t> frame = ErrorMessage{/*errorCode=*/99, text}.encode(/*requestId=*/7);
        EXPECT_EQ(frame.size() % 8, 0U);
        EXPECT_EQ(headerOf(frame).requestId, 7U);
        const auto error = decodeFrame<ErrorMessage>(frame);
        EXPECT_EQ(error.errorCode, 99U);
        EXPECT_EQ(error.message, text);
    }

    const std::vector<uint8_t> goodbye = Goodbye{}.encode(/*requestId=*/8);
    EXPECT_EQ(goodbye.size(), kFrameHeaderBytes);
    requireHeader(headerOf(goodbye), MessageType::Goodbye, /*allowedFlags=*/0, /*hasEntries=*/false, /*payloadSize=*/0);
}

TEST(WireFormatTest, EachBadHeaderFieldIsRejected) {
    const std::vector<uint8_t> valid = HandshakeAck{/*serverPartitionIndex=*/1, /*maxFrameBytes=*/2}.encode(
        /*requestId=*/3);
    // Each changes one field; decodeFrameHeader or the message's decode must refuse the result.
    const std::vector<std::function<void(FrameHeader&)>> corruptions{
        [](FrameHeader& header) { header.magic ^= 1; },
        [](FrameHeader& header) { header.protocolVersion += 1; },
        [](FrameHeader& header) { header.messageType = MessageType::Error; },
        [](FrameHeader& header) { header.flags = 1; },
        [](FrameHeader& header) { header.entryCount = UINT32_MAX; },
        [](FrameHeader& header) { header.payloadBytes = kMaxFrameBytes + 8; },
        [](FrameHeader& header) { header.payloadBytes += 1; },
        [](FrameHeader& header) { header.payloadBytes += 8; },
    };
    for (size_t index = 0; index < corruptions.size(); ++index) {
        std::vector<uint8_t> frame = valid;
        FrameHeader header = headerOf(frame);
        corruptions[index](header);
        std::memcpy(frame.data(), &header, sizeof(header));
        EXPECT_THROW(decodeFrame<HandshakeAck>(frame), ProtocolError) << "corruption " << index;
    }
}

TEST(WireFormatTest, ATooLargePayloadNamesBothSizesAndTheSetting) {
    const std::vector<uint8_t> frame = HandshakeAck{/*serverPartitionIndex=*/1, /*maxFrameBytes=*/2}.encode(
        /*requestId=*/3);
    try {
        decodeFrameHeader(std::span(frame).first<kFrameHeaderBytes>(), /*maxFrameBytes=*/8);
        FAIL() << "no ProtocolError";
    } catch (const ProtocolError& error) {
        EXPECT_STREQ(error.what(),
                     "a frame of 16 payload bytes exceeds the limit of 8 (GIGL_NATIVE_FETCH_MAX_FRAME_BYTES, the same "
                     "on every node)");
    }
}

TEST(WireFormatTest, WrongLengthPayloadsAreRejected) {
    for (const ControlFrame& control : controlFrames()) {
        std::vector<uint8_t> longer = control.frame;
        longer.resize(longer.size() + 8);
        matchPayloadBytes(longer);
        EXPECT_THROW(control.decode(longer), ProtocolError) << control.name;
        if (control.frame.size() > kFrameHeaderBytes) {
            std::vector<uint8_t> shorter(control.frame.begin(), control.frame.end() - 8);
            matchPayloadBytes(shorter);
            EXPECT_THROW(control.decode(shorter), ProtocolError) << control.name;
        }
    }
}

TEST(WireFormatTest, NonZeroReservedFieldsPaddingAndBadTextLengthsAreRejected) {
    const auto withByte = [](std::vector<uint8_t> frame, size_t payloadOffset, uint8_t value) {
        frame.at(kFrameHeaderBytes + payloadOffset) = value;
        return frame;
    };
    const std::vector<uint8_t> handshake =
        Handshake{/*schemaFingerprint=*/1, MessageType{16}, /*clientPartitionIndex=*/2, /*clientProcessId=*/3}.encode(
            /*requestId=*/4);
    EXPECT_THROW(decodeFrame<Handshake>(withByte(handshake, /*payloadOffset=*/10, /*value=*/1)), ProtocolError);
    EXPECT_THROW(decodeFrame<Handshake>(withByte(handshake, /*payloadOffset=*/20, /*value=*/1)), ProtocolError);
    const std::vector<uint8_t> ack = HandshakeAck{/*serverPartitionIndex=*/1, /*maxFrameBytes=*/2}.encode(
        /*requestId=*/3);
    EXPECT_THROW(decodeFrame<HandshakeAck>(withByte(ack, /*payloadOffset=*/4, /*value=*/1)), ProtocolError);

    // An 8-byte error struct, 3 text bytes and 5 bytes of padding.
    const std::vector<uint8_t> error = ErrorMessage{/*errorCode=*/1, "abc"}.encode(/*requestId=*/2);
    EXPECT_THROW(decodeFrame<ErrorMessage>(withByte(error, /*payloadOffset=*/15, /*value=*/1)), ProtocolError);
    EXPECT_THROW(decodeFrame<ErrorMessage>(withByte(error, /*payloadOffset=*/4, /*value=*/9)), ProtocolError);
    // A text length of almost 4 GiB: refused before the text is allocated.
    EXPECT_THROW(decodeFrame<ErrorMessage>(withByte(error, /*payloadOffset=*/7, /*value=*/0xff)), ProtocolError);
}

// A decoder either accepts the bytes or throws ProtocolError; the sanitizers catch an over-read.
void expectDecodedOrRejected(const ControlFrame& control, const std::vector<uint8_t>& frame) {
    try {
        control.decode(frame);
    } catch (const ProtocolError&) {
    }
}

TEST(WireFormatTest, EveryByteFlipAndTruncationIsDecodedOrRejected) {
    for (const ControlFrame& control : controlFrames()) {
        SCOPED_TRACE(control.name);
        for (size_t index = 0; index < control.frame.size(); ++index) {
            for (const uint8_t mask : {0x01, 0x80, 0xff}) {
                std::vector<uint8_t> flipped = control.frame;
                flipped[index] ^= mask;
                expectDecodedOrRejected(control, flipped);
            }
        }
        // A frame shorter than a header is never handed to a decoder.
        for (size_t size = kFrameHeaderBytes; size < control.frame.size(); ++size) {
            std::vector<uint8_t> truncated(control.frame.begin(), control.frame.begin() + size);
            expectDecodedOrRejected(control, truncated);
            matchPayloadBytes(truncated);
            expectDecodedOrRejected(control, truncated);
        }
    }
}

} // namespace
} // namespace gigl::networking
