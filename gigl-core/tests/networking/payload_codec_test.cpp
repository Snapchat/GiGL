#include "networking/payload_codec.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "networking/send_buffer.h"

namespace gigl::networking {
namespace {

TEST(FrameWriterTest, AFrameReadsBackAndItsPaddingIsZero) {
    const std::vector<int64_t> values{-1, 2};
    const std::vector<uint8_t> tail{7, 8, 9};
    FrameWriter writer(MessageType{16}, /*flags=*/1, /*entryCount=*/2, /*requestId=*/5, /*payloadBytes=*/19);
    writer.putInt64s(values);
    writer.putBytes(tail);
    const std::vector<uint8_t> frame = writer.release();
    ASSERT_EQ(frame.size(), kFrameHeaderBytes + 24);

    const FrameHeader header = decodeFrameHeader(std::span(frame).first<kFrameHeaderBytes>(), /*maxFrameBytes=*/24);
    requireHeader(header, MessageType{16}, /*allowedFlags=*/1, /*hasEntries=*/true, /*payloadSize=*/24);
    EXPECT_EQ(header.entryCount, 2U);
    EXPECT_EQ(header.requestId, 5U);

    PayloadReader reader(PayloadView(frame).subspan(kFrameHeaderBytes));
    EXPECT_EQ(reader.takeInt64s(/*count=*/2), values);
    const uint8_t* bytes = reader.take(/*count=*/3, /*elementBytes=*/1);
    EXPECT_EQ(std::vector<uint8_t>(bytes, bytes + 3), tail);
    reader.requireEnd();
}

TEST(FrameWriterTest, WritingPastTheDeclaredPayloadThrows) {
    FrameWriter writer(MessageType{16}, /*flags=*/0, /*entryCount=*/0, /*requestId=*/0, /*payloadBytes=*/8);
    writer.put(uint64_t{1});
    EXPECT_THROW(writer.put(uint8_t{1}), std::logic_error);
}

TEST(PayloadReaderTest, AnArrayLongerThanThePayloadThrowsBeforeAnyAllocation) {
    const std::vector<uint8_t> payload(16);
    PayloadReader reader(payload);
    // Counts whose byte size is merely too large, and counts whose byte size overflows 64 bits.
    for (const uint64_t count : {uint64_t{3}, uint64_t{1} << 40, uint64_t{1} << 61, UINT64_MAX}) {
        EXPECT_THROW(reader.takeInt64s(count), ProtocolError) << count;
        EXPECT_THROW(reader.takeStructs<FrameHeader>(count), ProtocolError) << count;
    }
    EXPECT_THROW(reader.takeStruct<FrameHeader>(), ProtocolError);
    // A failed take takes nothing.
    EXPECT_EQ(reader.takeInt64s(/*count=*/2).size(), 2U);
    reader.requireEnd();
}

TEST(PayloadReaderTest, RequireEndRejectsLeftoverBytes) {
    std::vector<uint8_t> payload(16);
    PayloadReader longer(payload);
    longer.take(/*count=*/8, /*elementBytes=*/1);
    EXPECT_THROW(longer.requireEnd(), ProtocolError);

    payload.back() = 1;
    PayloadReader nonZeroPadding(payload);
    nonZeroPadding.take(/*count=*/9, /*elementBytes=*/1);
    EXPECT_THROW(nonZeroPadding.requireEnd(), ProtocolError);
}

TEST(Fnv1a64HasherTest, MatchesPublishedVectorsAndSeparatesStrings) {
    const std::vector<uint8_t> letter{'a'};
    Fnv1a64Hasher raw;
    raw.mix(letter);
    EXPECT_EQ(raw.hash(), 0xaf63dc4c8601ec8cULL);

    Fnv1a64Hasher asString;
    asString.mixString("a");
    Fnv1a64Hasher withZero;
    withZero.mix(letter);
    withZero.mixInteger<uint8_t>(/*value=*/0);
    EXPECT_EQ(asString.hash(), withZero.hash());
    EXPECT_NE(asString.hash(), raw.hash());
}

TEST(SendBufferTest, MovingKeepsTheBytesInPlaceAndEmptiesTheSource) {
    SendBuffer fromVector(std::vector<uint8_t>{1, 2, 3});
    SendBuffer block(/*size=*/4);
    for (SendBuffer* source : {&fromVector, &block}) {
        const uint8_t* data = source->data();
        const size_t size = source->size();
        const SendBuffer moved(std::move(*source));
        EXPECT_EQ(moved.data(), data);
        EXPECT_EQ(moved.size(), size);
        EXPECT_EQ(source->size(), 0U); // NOLINT(bugprone-use-after-move)
    }
}

} // namespace
} // namespace gigl::networking
