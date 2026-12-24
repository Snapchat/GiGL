// A value that one coroutine waits for.

#pragma once

#include <asio.hpp>

#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace gigl::networking {

// Not thread-safe: set it and wait for it on one executor that runs one handler at a time. Set it once, with a value or
// an error, and wait once. Every result that is waited for must be set, or the waiting coroutine stays forever.
template<typename T>
class AsyncResult {
public:
    AsyncResult() = default;
    AsyncResult(const AsyncResult&) = delete;
    AsyncResult& operator=(const AsyncResult&) = delete;

    void setValue(T value) {
        requireUnset();
        _value.emplace(std::move(value));
        wake();
    }

    void setError(std::exception_ptr error) {
        requireUnset();
        _error = std::move(error);
        wake();
    }

    // The value, or throws the error. The object must outlive the wait.
    asio::awaitable<T> wait() {
        if (!_value && !_error) {
            co_await suspend();
        }
        if (_error) {
            std::rethrow_exception(_error);
        }
        co_return std::move(*_value);
    }

private:
    void requireUnset() const {
        if (_value || _error) {
            throw std::logic_error("AsyncResult: set twice");
        }
    }

    // Not a coroutine: GCC 11 can destroy the captures of a lambda twice when it is part of a co_await expression.
    asio::awaitable<void> suspend() {
        return asio::async_initiate<const asio::use_awaitable_t<>&, void()>(
            [this](auto handler) {
                // std::function needs a copyable callable, and the handler can only be moved.
                auto shared = std::make_shared<decltype(handler)>(std::move(handler));
                _resume = [shared] {
                    // Posted, so that the waiter never runs inside setValue or setError.
                    asio::post(asio::get_associated_executor(*shared), [shared] { (*shared)(); });
                };
            },
            asio::use_awaitable);
    }

    void wake() {
        if (_resume) {
            std::exchange(_resume, nullptr)();
        }
    }

    std::optional<T> _value;
    std::exception_ptr _error;
    std::function<void()> _resume; // set while a coroutine waits
};

} // namespace gigl::networking
