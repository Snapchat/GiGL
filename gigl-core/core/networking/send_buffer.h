#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace gigl::networking {

// The bytes of one outgoing frame, owned until the frame has been written. It holds either a frame that was encoded
// into a std::vector (taken over without a copy: moving a vector keeps its heap block) or a block that is allocated
// without being zero-filled, for a caller that writes every byte itself. A moved-from buffer is empty.
class SendBuffer {
public:
    // Takes over `frame`'s bytes.
    explicit SendBuffer(std::vector<uint8_t>&& frame) : _vector(std::move(frame)) {}

    // Allocates `size` bytes that are NOT zero-filled; the caller must write all of them before the buffer is sent.
    explicit SendBuffer(size_t size) : _block(new uint8_t[size]), _blockBytes(size) {}

    SendBuffer(SendBuffer&&) noexcept = default;
    SendBuffer& operator=(SendBuffer&&) noexcept = default;
    SendBuffer(const SendBuffer&) = delete;
    SendBuffer& operator=(const SendBuffer&) = delete;
    ~SendBuffer() = default;

    [[nodiscard]] const uint8_t* data() const {
        return _block ? _block.get() : _vector.data();
    }
    // Null for a buffer that took over a vector.
    [[nodiscard]] uint8_t* mutableData() {
        return _block.get();
    }
    [[nodiscard]] size_t size() const {
        return _block ? _blockBytes : _vector.size();
    }

private:
    std::vector<uint8_t> _vector;
    std::unique_ptr<uint8_t[]> _block;
    size_t _blockBytes = 0;
};

} // namespace gigl::networking
