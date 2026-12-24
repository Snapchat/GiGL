// Small helpers shared by the clients and servers of the transport: error text, a descriptor owner, the limits of a
// gathered write, the socket options every transport socket gets, and destruction that is safe after a fork.

#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <asio.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace gigl::networking {

// The name of a wire error code, for messages.
std::string errorCodeName(uint32_t errorCode);

// The text of a network error, with the hints that apply to a peer that closed or reset the connection.
std::string describeNetworkError(const asio::error_code& error);

// `seconds` as a plain number, without trailing zeros: "600", "0.25".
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

// std::runtime_error, which names `operation`, unless this process is creatorProcessId. A forked child has none of the
// object's threads, and may have inherited its mutexes locked, so call this before any lock.
void requireCreatorProcess(pid_t creatorProcessId, std::string_view operation);

// Destroys `impl`, which owns threads, unless this process is a fork of creatorProcessId. A forked child owns copies of
// the object's memory but none of its threads. Joining would hang, and destroying a joinable std::thread would
// terminate, so the child leaks the whole object.
template<typename Impl>
void destroyUnlessForked(std::unique_ptr<Impl>& impl, pid_t creatorProcessId) noexcept {
    if (::getpid() != creatorProcessId) {
        static_cast<void>(impl.release());
        return;
    }
    impl.reset();
}

} // namespace gigl::networking
