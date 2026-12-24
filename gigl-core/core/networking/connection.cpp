#include "networking/connection.h"

#include <sys/socket.h>

#include <cstring>
#include <exception>
#include <new>
#include <span>
#include <utility>

#include "networking/transport_util.h"

namespace gigl::networking {

Connection::Connection(asio::ip::tcp::socket socket,
                       ConnectionOptions options,
                       std::shared_ptr<ConnectionHandler> handler)
    : _socket(std::move(socket)),
      _options(options),
      _handler(std::move(handler)),
      _stallTimer(_socket.get_executor()) {}

void Connection::readHeader() {
    if (_closed) {
        return;
    }
    if (_reading || _payloadRemaining != 0) {
        throw std::logic_error("Connection::readHeader: a read is pending or the frame has unread payload");
    }
    _reading = true;
    releaseLargeBlock();
    const auto deliver = [this](const asio::error_code& error) {
        if (!error) {
            deliverHeader();
        }
    };
    // The caller of fillBuffer's callback holds a reference to this connection.
    fillBuffer(kFrameHeaderBytes, deliver);
}

void Connection::deliverHeader() {
    _reading = false;
    const PayloadView bytes = consume(kFrameHeaderBytes);
    const std::shared_ptr<ConnectionHandler> handler = _handler;
    FrameHeader header{};
    try {
        header = decodeFrameHeader(bytes.first<kFrameHeaderBytes>(), _options.maxFrameBytes);
    } catch (const ProtocolError& error) {
        handler->onProtocolError(error.what());
        return;
    }
    _payloadRemaining = header.payloadBytes;
    handler->onHeader(header);
}

std::optional<PayloadView> Connection::takeBuffered(size_t byteCount) {
    if (_closed) {
        return std::nullopt;
    }
    requirePayload(byteCount);
    if (buffered() < byteCount) {
        return std::nullopt;
    }
    _payloadRemaining -= byteCount;
    return consume(byteCount);
}

void Connection::readPayload(size_t byteCount, std::function<void(const asio::error_code&, PayloadView)> next) {
    if (!_closed) {
        requirePayload(byteCount);
        _reading = true;
        _payloadRemaining -= byteCount;
        releaseLargeBlock();
        if (byteCount > kInputBufferBytes) {
            readLargePayload(byteCount, std::move(next));
            return;
        }
    }
    // A closed connection takes this path too: fillBuffer reports the error.
    fillBuffer(byteCount, [this, byteCount, next = std::move(next)](const asio::error_code& error) {
        _reading = false;
        next(error, error ? PayloadView{} : consume(byteCount));
    });
}

void Connection::readLargePayload(size_t byteCount, std::function<void(const asio::error_code&, PayloadView)> next) {
    if (_blockBytes < byteCount) {
        // Not zero-filled, so the memory of a payload that never arrives is not touched.
        _block.reset(new (std::nothrow) uint8_t[byteCount]);
        _blockBytes = _block ? byteCount : 0;
    }
    if (!_block) {
        asio::post(_socket.get_executor(), [self = shared_from_this(), byteCount, next = std::move(next)] {
            self->_reading = false;
            if (self->_closed) {
                next(asio::error::operation_aborted, PayloadView{});
                return;
            }
            const std::shared_ptr<ConnectionHandler> handler = self->_handler;
            handler->onProtocolError("cannot allocate a payload of " + std::to_string(byteCount) + " bytes");
            next(asio::error::no_memory, PayloadView{});
        });
        return;
    }
    const size_t fromBuffer = buffered();
    std::memcpy(_block.get(), _input.data() + _inputBegin, fromBuffer);
    _inputBegin = 0;
    _inputEnd = 0;
    asio::async_read(_socket,
                     asio::buffer(_block.get() + fromBuffer, byteCount - fromBuffer),
                     [self = shared_from_this(), byteCount, next = std::move(next)](const asio::error_code& error,
                                                                                    size_t bytesRead) {
                         if (self->_options.counters != nullptr) {
                             self->_options.counters->bytesReceived.fetch_add(static_cast<int64_t>(bytesRead));
                         }
                         self->_reading = false;
                         const asio::error_code result = self->finishRead(error);
                         next(result, result ? PayloadView{} : PayloadView{self->_block.get(), byteCount});
                     });
}

void Connection::fillBuffer(size_t byteCount, std::function<void(const asio::error_code&)> next) {
    if (_closed || buffered() >= byteCount) {
        // Posted, so that a burst of buffered frames does not starve timers and other work on the executor.
        asio::post(_socket.get_executor(),
                   [self = shared_from_this(), next = std::move(next)] { next(self->finishRead(asio::error_code{})); });
        return;
    }
    if (_inputBegin > 0) {
        std::memmove(_input.data(), _input.data() + _inputBegin, buffered());
        _inputEnd -= _inputBegin;
        _inputBegin = 0;
    }
    _socket.async_read_some(asio::buffer(_input.data() + _inputEnd, _input.size() - _inputEnd),
                            [self = shared_from_this(), byteCount, next = std::move(next)](
                                const asio::error_code& error, size_t bytesRead) mutable {
                                self->_inputEnd += bytesRead;
                                if (self->_options.counters != nullptr) {
                                    self->_options.counters->bytesReceived.fetch_add(static_cast<int64_t>(bytesRead));
                                }
                                const asio::error_code result = self->finishRead(error);
                                if (!result && self->buffered() < byteCount) {
                                    self->fillBuffer(byteCount, std::move(next));
                                    return;
                                }
                                next(result);
                            });
}

asio::error_code Connection::finishRead(const asio::error_code& error) {
    if (_closed) {
        return asio::error::operation_aborted;
    }
    if (error) {
        close(describeNetworkError(error));
    }
    return error;
}

void Connection::requirePayload(size_t byteCount) const {
    if (_reading || byteCount > _payloadRemaining) {
        throw std::logic_error("Connection: a read is pending or the frame has fewer than " +
                               std::to_string(byteCount) + " unread bytes");
    }
}

PayloadView Connection::consume(size_t byteCount) {
    const PayloadView view{_input.data() + _inputBegin, byteCount};
    _inputBegin += byteCount;
    return view;
}

void Connection::releaseLargeBlock() {
    if (_blockBytes > kRetainedBlockBytes) {
        _block.reset();
        _blockBytes = 0;
    }
}

void Connection::send(std::shared_ptr<const SendBuffer> frame) {
    if (_closed || _closeAfterWrites) {
        return;
    }
    _queuedBytes += frame->size();
    _writeQueue.push_back(std::move(frame));
    if (!_writing) {
        writeNext();
    }
}

void Connection::writeNext() {
    _writing = true;
    _lastWriteProgress = std::chrono::steady_clock::now();
    if (_options.writeStallTimeout && !_stallTimerArmed) {
        armStallTimer(*_options.writeStallTimeout);
    }
    const size_t count =
        gatheredFrameCount(_writeQueue, [](const std::shared_ptr<const SendBuffer>& frame) { return frame->size(); });
    // The write holds its own references: close() empties the queue while the write is still outstanding.
    std::vector<std::shared_ptr<const SendBuffer>> frames(_writeQueue.begin(),
                                                          _writeQueue.begin() + static_cast<std::ptrdiff_t>(count));
    std::vector<asio::const_buffer> sequence;
    sequence.reserve(count);
    for (const std::shared_ptr<const SendBuffer>& frame : frames) {
        sequence.emplace_back(frame->data(), frame->size());
    }
    asio::async_write(
        _socket,
        sequence,
        // Runs before the first write call and after each one, which is where progress shows.
        [this, written = size_t{0}](const asio::error_code& error, size_t totalWritten) mutable -> size_t {
            if (totalWritten > written) {
                written = totalWritten;
                _lastWriteProgress = std::chrono::steady_clock::now();
            }
            return error ? 0 : kWriteStepBytes;
        },
        [self = shared_from_this(), frames = std::move(frames)](const asio::error_code& error,
                                                                size_t bytesWritten) mutable {
            self->_writing = false;
            if (self->_options.counters != nullptr) {
                self->_options.counters->bytesSent.fetch_add(static_cast<int64_t>(bytesWritten));
            }
            if (self->_closed) {
                return;
            }
            if (error) {
                self->close("write failed: " + describeNetworkError(error));
                return;
            }
            for (const std::shared_ptr<const SendBuffer>& frame : frames) {
                self->_queuedBytes -= frame->size();
                self->_writeQueue.pop_front();
            }
            // Released here, so that whatever a frame owns is back before onWritten.
            frames.clear();
            if (!self->_writeQueue.empty()) {
                self->writeNext();
            }
            const std::shared_ptr<ConnectionHandler> handler = self->_handler;
            handler->onWritten();
            if (self->_closeAfterWrites && self->_writeQueue.empty()) {
                self->closeAfterWrites();
            }
        });
}

void Connection::armStallTimer(std::chrono::steady_clock::duration delay) {
    _stallTimerArmed = true;
    _stallTimer.expires_after(delay);
    _stallTimer.async_wait([self = shared_from_this()](const asio::error_code& error) {
        self->_stallTimerArmed = false;
        if (error || self->_closed || !self->_writing) {
            return;
        }
        const std::chrono::steady_clock::duration timeout = *self->_options.writeStallTimeout;
        const auto idle = std::chrono::steady_clock::now() - self->_lastWriteProgress;
        if (idle < timeout) {
            self->armStallTimer(timeout - idle);
            return;
        }
        if (self->_options.counters != nullptr) {
            self->_options.counters->writeStallCloses.fetch_add(1);
        }
        self->close("the peer read nothing for " + formatSeconds(std::chrono::duration<double>(timeout).count()) +
                    " s");
    });
}

void Connection::closeAfterWrites() {
    _closeAfterWrites = true;
    if (_writeQueue.empty()) {
        close("closed after the queued frames were written");
    }
}

void Connection::close(std::string reason) {
    if (_closed) {
        return;
    }
    // Dropping the handler may drop the last other reference to this connection.
    const std::shared_ptr<Connection> self = shared_from_this();
    _closed = true;
    _closeReason = std::move(reason);
    asio::error_code ignored;
    // shutdown() ends the connection even when a forked child holds a copy of the descriptor; close() alone would not.
    ::shutdown(_socket.native_handle(), SHUT_RDWR);
    _socket.close(ignored);
    _stallTimer.cancel();
    _writeQueue.clear();
    _queuedBytes = 0;
    const std::shared_ptr<ConnectionHandler> handler = std::move(_handler);
    handler->onClosed(_closeReason);
}

namespace {

// Not a coroutine: GCC 11 can destroy the captures of a lambda twice when the lambda is part of a co_await expression.
asio::awaitable<PayloadView> awaitRead(std::shared_ptr<Connection> connection,
                                       size_t byteCount,
                                       const std::string& closeReason) {
    return asio::async_initiate<const asio::use_awaitable_t<>&, void(std::exception_ptr, PayloadView)>(
        [connection = std::move(connection), byteCount, &closeReason](auto handler) {
            // std::function needs a copyable callable, and the handler can only be moved.
            auto shared = std::make_shared<decltype(handler)>(std::move(handler));
            connection->readPayload(byteCount, [shared, &closeReason](const asio::error_code& error, PayloadView view) {
                std::exception_ptr failure;
                if (error) {
                    const std::string& reason = closeReason.empty() ? error.message() : closeReason;
                    failure = std::make_exception_ptr(ConnectionClosed(reason));
                }
                (*shared)(failure, view);
            });
        },
        asio::use_awaitable);
}

} // namespace

asio::awaitable<PayloadView> receive(std::shared_ptr<Connection> connection, size_t byteCount) {
    if (const std::optional<PayloadView> here = connection->takeBuffered(byteCount)) {
        co_return here.value();
    }
    // This frame holds `connection`, and so the close reason, until the read has completed.
    co_return co_await awaitRead(connection, byteCount, connection->_closeReason);
}

} // namespace gigl::networking
