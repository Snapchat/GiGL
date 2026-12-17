// Small helpers shared by the neighbor and feature fetch clients and the server: error text, a descriptor owner, and
// the socket options every transport socket gets.

#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <asio.hpp>
#include <flatbuffers/flatbuffers.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gigl::networking {

// The name of a wire error code, for messages.
std::string errorCodeName(uint32_t errorCode);

// The text of a network error, with the hints that apply to a peer that closed or reset the connection.
std::string describeNetworkError(const asio::error_code& error);

// `seconds` with three significant digits.
std::string formatSeconds(double seconds);

// Owns any file descriptor and closes it in the destructor.
class FileDescriptor {
public:
    explicit FileDescriptor(int descriptor) : _descriptor(descriptor) {}
    ~FileDescriptor() {
        if (_descriptor >= 0) {
            ::close(_descriptor);
        }
    }
    FileDescriptor(const FileDescriptor&) = delete;
    FileDescriptor& operator=(const FileDescriptor&) = delete;
    [[nodiscard]] int get() const {
        return _descriptor;
    }

private:
    int _descriptor;
};

// Frames that wait in a connection's write queue are written together, in one gathered write: the front frame, whatever
// its size, and then up to kMaxGatheredFrames - 1 more frames while those add up to at most kMaxGatheredBytes. A frame
// that does not fit that budget ends the group and is written by the next call.
inline constexpr size_t kMaxGatheredFrames = 32;
inline constexpr size_t kMaxGatheredBytes = 256ULL << 10;

// How many frames at the front of `frames` to write in the next call: the first one, then the following ones while the
// limits above hold. `frames` must not be empty. `sizeOf(frame)` is a frame's size in bytes.
template<typename Frames, typename SizeOf>
size_t gatheredFrameCount(const Frames& frames, SizeOf sizeOf) {
    size_t count = 1;
    size_t laterBytes = 0;
    while (count < frames.size() && count < kMaxGatheredFrames) {
        const size_t bytes = sizeOf(frames[count]);
        if (laterBytes + bytes > kMaxGatheredBytes) {
            break;
        }
        laterBytes += bytes;
        ++count;
    }
    return count;
}

// The bytes of one outgoing frame, owned until the frame has been written. It holds either a frame that was encoded
// into a std::vector (taken over without a copy: moving a vector keeps its heap block, so data() is the vector's own
// data pointer) or a block that is allocated without being zero-filled, for a caller that writes every byte itself.
class SendBuffer {
public:
    // Takes over `frame`'s bytes.
    explicit SendBuffer(std::vector<uint8_t>&& frame)
        : _vector(std::move(frame)), _data(_vector.data()), _size(_vector.size()) {}

    // Takes over a finished FlatBuffer frame.
    explicit SendBuffer(flatbuffers::DetachedBuffer&& frame)
        : _detached(std::move(frame)), _data(_detached.data()), _size(_detached.size()) {}

    // Allocates `size` bytes that are NOT zero-filled; the caller must write all of them before the buffer is sent.
    explicit SendBuffer(size_t size) : _block(new uint8_t[size]), _data(_block.get()), _size(size) {}

    SendBuffer(const SendBuffer&) = delete;
    SendBuffer& operator=(const SendBuffer&) = delete;

    [[nodiscard]] const uint8_t* data() const {
        return _data;
    }
    [[nodiscard]] uint8_t* mutableData() {
        return _block.get();
    }
    [[nodiscard]] size_t size() const {
        return _size;
    }

private:
    std::vector<uint8_t> _vector;
    flatbuffers::DetachedBuffer _detached;
    std::unique_ptr<uint8_t[]> _block;
    const uint8_t* _data;
    size_t _size;
};

// Sets close-on-exec on `descriptor`. A failure is ignored: the descriptor still works without it.
inline void setCloseOnExec(int descriptor) {
    const int flags = ::fcntl(descriptor, F_GETFD);
    if (flags >= 0) {
        ::fcntl(descriptor, F_SETFD, flags | FD_CLOEXEC);
    }
}

// Sets close-on-exec and TCP_NODELAY. Failures are ignored: the socket still works without them.
template<typename SocketType>
void setCloseOnExecAndNoDelay(SocketType& socket) {
    setCloseOnExec(socket.native_handle());
    asio::error_code ignored;
    socket.set_option(asio::ip::tcp::no_delay(/*v=*/true), ignored);
}

} // namespace gigl::networking
