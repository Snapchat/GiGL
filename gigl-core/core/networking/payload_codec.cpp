#include "networking/payload_codec.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace gigl::networking {

FrameWriter::FrameWriter(MessageType type, uint32_t flags, size_t entryCount, uint64_t requestId, uint64_t payloadBytes)
    : _bytes(kFrameHeaderBytes + alignEight(payloadBytes)) {
    if (entryCount > UINT32_MAX) {
        throw std::invalid_argument("a frame cannot hold more than 2^32 - 1 entries");
    }
    put(FrameHeader{kFrameMagic,
                    kProtocolVersion,
                    type,
                    flags,
                    static_cast<uint32_t>(entryCount),
                    requestId,
                    alignEight(payloadBytes)});
}

void FrameWriter::putBytes(PayloadView bytes) {
    if (bytes.size() > _bytes.size() - _offset) {
        throw std::logic_error("internal error: a frame is larger than its declared payload");
    }
    std::copy(bytes.begin(), bytes.end(), _bytes.begin() + static_cast<std::ptrdiff_t>(_offset));
    _offset += bytes.size();
}

std::vector<uint8_t> FrameWriter::release() {
    _offset = 0;
    return std::exchange(_bytes, {});
}

const uint8_t* PayloadReader::take(uint64_t count, uint64_t elementBytes) {
    uint64_t byteCount = 0;
    if (!multiplyWithoutOverflow(count, elementBytes, byteCount) || byteCount > _payload.size() - _offset) {
        throw ProtocolError("an array or struct runs past the payload");
    }
    const uint8_t* start = _payload.data() + _offset;
    _offset += byteCount;
    return start;
}

void PayloadReader::requireEnd() const {
    if (_payload.size() != alignEight(_offset)) {
        throw ProtocolError("the payload is longer than its content");
    }
    const PayloadView padding = _payload.subspan(_offset);
    if (std::any_of(padding.begin(), padding.end(), [](uint8_t byte) { return byte != 0; })) {
        throw ProtocolError("the payload padding is not zero");
    }
}

} // namespace gigl::networking
