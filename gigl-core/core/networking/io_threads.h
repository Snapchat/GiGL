// An io_context and the threads that run it.

#pragma once

#include <asio.hpp>

#include <cstdint>
#include <thread>
#include <vector>

namespace gigl::networking {

// An exception that escapes a handler is a bug: its text goes to stderr and the process aborts.
class IoThreads {
public:
    // Starts numThreads threads, which run until releaseWork().
    explicit IoThreads(int32_t numThreads);
    // Stops the context, which drops the work that is left, and joins the threads.
    ~IoThreads();
    IoThreads(const IoThreads&) = delete;
    IoThreads& operator=(const IoThreads&) = delete;

    asio::io_context& context() {
        return _context;
    }
    // Lets the threads return once the context has no more work.
    void releaseWork() {
        _workGuard.reset();
    }
    // Waits for the threads to return. Not to be called from one of them.
    void join();

private:
    void stopAndJoin();

    asio::io_context _context;
    asio::executor_work_guard<asio::io_context::executor_type> _workGuard;
    std::vector<std::thread> _threads;
};

} // namespace gigl::networking
