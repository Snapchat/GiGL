// One TCP connection of the native transport, used by a client and by a server: pulled reads of frame headers and
// payloads, and a write queue. Results arrive through ConnectionHandler and the callback of each read.
//
// Every method runs on the socket's executor, which must not run two handlers at once: a strand, or an io_context that
// one thread runs.

#pragma once

#include <asio.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "networking/send_buffer.h"
#include "networking/wire_format.h"

namespace gigl::networking {

// Running totals, which any number of connections may share and any thread may read.
struct ConnectionCounters {
    std::atomic<int64_t> bytesSent{0};
    std::atomic<int64_t> bytesReceived{0};
    std::atomic<int64_t> writeStallCloses{0}; // connections closed because the peer stopped reading
};

struct ConnectionOptions {
    // The payload size limit of a received frame.
    uint64_t maxFrameBytes = kDefaultMaxFrameBytes;
    // Close the connection when a write is outstanding and no byte of it was written for this long. No limit if empty.
    std::optional<std::chrono::steady_clock::duration> writeStallTimeout;
    // Null to count nothing. Otherwise it must outlive the connection.
    ConnectionCounters* counters = nullptr;
};

// The connection closed before a read completed. The text is the reason of the close.
class ConnectionClosed : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Called on the connection's executor.
class ConnectionHandler {
public:
    virtual ~ConnectionHandler() = default;
    virtual void onHeader(const FrameHeader& header) = 0;      // its payload is unread
    virtual void onProtocolError(const std::string& what) = 0; // a bad header; the connection is still open
    virtual void onWritten() = 0;                              // some queued frames have left the queue
    virtual void onClosed(const std::string& reason) = 0;      // once
};

// Held by std::shared_ptr. The connection holds its handler until it closes, so a handler may own its connection: close
// every connection to break that cycle.
class Connection : public std::enable_shared_from_this<Connection> {
public:
    Connection(asio::ip::tcp::socket socket, ConnectionOptions options, std::shared_ptr<ConnectionHandler> handler);
    Connection(const Connection&) = delete;
    Connection& operator=(const Connection&) = delete;

    // Reads the next frame header, then calls onHeader or onProtocolError, never from inside this call. Call it once
    // per frame, after the frame's whole payload has been read. Does nothing on a closed connection.
    // Throws std::logic_error if payload is unread or a read is pending.
    void readHeader();

    // The next byteCount payload bytes if all of them are already here, else nullopt and nothing is consumed. The view
    // is valid until the next read. Throws std::logic_error if the frame has fewer bytes left or a read is pending.
    std::optional<PayloadView> takeBuffered(size_t byteCount);

    // Calls `next` exactly once, never from inside this call, with a view of the next byteCount payload bytes or with
    // an error. The view is valid until the next read. When the connection closes, `next` runs after onClosed. If the
    // bytes cannot be allocated, onProtocolError runs before `next` and the connection stays open.
    // Throws std::logic_error as takeBuffered does.
    void readPayload(size_t byteCount, std::function<void(const asio::error_code&, PayloadView)> next);

    // Queues a frame. Frames are written in the order of these calls. Drops the frame if the connection is closed or
    // closing.
    void send(std::shared_ptr<const SendBuffer> frame);

    // The bytes of the frames that have not left the queue.
    [[nodiscard]] uint64_t queuedBytes() const {
        return _queuedBytes;
    }

    // Accepts no more frames, and closes once the queued ones are written.
    void closeAfterWrites();

    // Closes the socket, drops the queued frames and calls onClosed. Later calls do nothing.
    void close(std::string reason);

private:
    friend asio::awaitable<PayloadView> receive(std::shared_ptr<Connection> connection, size_t byteCount);

    static constexpr size_t kInputBufferBytes = 64ULL << 10;
    // A block for a large payload up to this size is kept for the next one.
    static constexpr size_t kRetainedBlockBytes = 1ULL << 20;
    // The most bytes one write call is asked for, so that write progress is seen at this grain.
    static constexpr size_t kWriteStepBytes = 1ULL << 20;

    [[nodiscard]] size_t buffered() const {
        return _inputEnd - _inputBegin;
    }
    void requirePayload(size_t byteCount) const;
    PayloadView consume(size_t byteCount);
    void releaseLargeBlock();
    // Reads until byteCount (at most kInputBufferBytes) bytes are buffered, then calls `next` with no error. On a
    // closed connection or a read error, closes and calls `next` with the error. `next` is never called inline.
    void fillBuffer(size_t byteCount, std::function<void(const asio::error_code&)> next);
    void readLargePayload(size_t byteCount, std::function<void(const asio::error_code&, PayloadView)> next);
    // The error that a read reports, after closing the connection if the read itself failed.
    asio::error_code finishRead(const asio::error_code& error);
    void deliverHeader();
    void writeNext();
    void armStallTimer(std::chrono::steady_clock::duration delay);

    asio::ip::tcp::socket _socket;
    const ConnectionOptions _options;
    std::shared_ptr<ConnectionHandler> _handler; // null once closed
    std::string _closeReason;

    // The bytes read and not yet consumed are _input[_inputBegin, _inputEnd).
    std::vector<uint8_t> _input = std::vector<uint8_t>(kInputBufferBytes);
    size_t _inputBegin = 0;
    size_t _inputEnd = 0;
    std::unique_ptr<uint8_t[]> _block; // a payload too large for _input
    size_t _blockBytes = 0;
    uint64_t _payloadRemaining = 0; // unread payload bytes of the current frame
    bool _reading = false;

    std::deque<std::shared_ptr<const SendBuffer>> _writeQueue;
    uint64_t _queuedBytes = 0;
    bool _writing = false;
    bool _closeAfterWrites = false;
    bool _closed = false;
    asio::steady_timer _stallTimer;
    bool _stallTimerArmed = false;
    std::chrono::steady_clock::time_point _lastWriteProgress;
};

// The coroutine form of takeBuffered and readPayload. Throws ConnectionClosed, also when the bytes cannot be allocated.
// The view points into the connection, so the caller keeps its own reference while it uses the view.
asio::awaitable<PayloadView> receive(std::shared_ptr<Connection> connection, size_t byteCount);

} // namespace gigl::networking
