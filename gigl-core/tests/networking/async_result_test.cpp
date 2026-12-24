#include "networking/async_result.h"

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace gigl::networking {
namespace {

// Waits for `result` and stores what it got, a value or the text of the error.
asio::awaitable<void> waitInto(std::shared_ptr<AsyncResult<std::unique_ptr<int>>> result, std::string& got) {
    try {
        got = std::to_string(*co_await result->wait());
    } catch (const std::runtime_error& error) {
        got = error.what();
    }
}

class AsyncResultTest : public ::testing::Test {
protected:
    void startWait() {
        asio::co_spawn(_context, waitInto(_result, _got), [](const std::exception_ptr& failure) {
            if (failure) {
                std::rethrow_exception(failure);
            }
        });
        _context.poll();
    }

    asio::io_context _context;
    std::shared_ptr<AsyncResult<std::unique_ptr<int>>> _result = std::make_shared<AsyncResult<std::unique_ptr<int>>>();
    std::string _got;
};

TEST_F(AsyncResultTest, AValueSetBeforeTheWaitIsReturned) {
    _result->setValue(std::make_unique<int>(1));
    startWait();
    EXPECT_EQ(_got, "1");
}

TEST_F(AsyncResultTest, AValueSetLaterResumesTheWaiterThroughTheExecutor) {
    startWait();
    EXPECT_EQ(_got, "");
    asio::post(_context, [this] {
        _result->setValue(std::make_unique<int>(2));
        EXPECT_EQ(_got, "") << "the waiter ran inside setValue";
    });
    _context.restart();
    _context.run();
    EXPECT_EQ(_got, "2");
}

TEST_F(AsyncResultTest, AnErrorIsThrownToTheWaiter) {
    startWait();
    asio::post(_context, [this] {
        _result->setError(std::make_exception_ptr(std::runtime_error("no answer")));
        EXPECT_EQ(_got, "") << "the waiter ran inside setError";
    });
    _context.restart();
    _context.run();
    EXPECT_EQ(_got, "no answer");
}

TEST_F(AsyncResultTest, ASecondSetIsALogicError) {
    _result->setValue(std::make_unique<int>(3));
    EXPECT_THROW(_result->setValue(std::make_unique<int>(4)), std::logic_error);
    EXPECT_THROW(_result->setError(std::make_exception_ptr(std::runtime_error("late"))), std::logic_error);
}

} // namespace
} // namespace gigl::networking
