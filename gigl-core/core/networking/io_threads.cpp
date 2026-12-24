#include "networking/io_threads.h"

#include <cstdlib>
#include <exception>
#include <iostream>

namespace gigl::networking {
namespace {

void runOrAbort(asio::io_context& context) {
    try {
        context.run();
    } catch (const std::exception& error) {
        std::cerr << "gigl transport: an IO thread failed: " << error.what() << std::endl;
        std::abort();
    } catch (...) {
        std::cerr << "gigl transport: an IO thread failed with an unknown exception" << std::endl;
        std::abort();
    }
}

} // namespace

IoThreads::IoThreads(int32_t numThreads) : _context(numThreads), _workGuard(asio::make_work_guard(_context)) {
    try {
        for (int32_t i = 0; i < numThreads; ++i) {
            _threads.emplace_back([this] { runOrAbort(_context); });
        }
    } catch (...) {
        stopAndJoin();
        throw;
    }
}

IoThreads::~IoThreads() {
    stopAndJoin();
}

void IoThreads::join() {
    for (std::thread& thread : _threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
}

void IoThreads::stopAndJoin() {
    _context.stop();
    join();
}

} // namespace gigl::networking
