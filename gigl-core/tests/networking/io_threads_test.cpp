#include "networking/io_threads.h"

#include <gtest/gtest.h>

#include <stdexcept>

namespace gigl::networking {
namespace {

TEST(IoThreadsDeathTest, AnExceptionThatEscapesAHandlerStopsTheProcess) {
    GTEST_FLAG_SET(death_test_style, "threadsafe"); // the process has threads
    EXPECT_DEATH(
        {
            IoThreads threads(/*numThreads=*/1);
            asio::post(threads.context(), [] { throw std::runtime_error("a bug"); });
            threads.releaseWork();
            threads.join();
        },
        "an IO thread failed: a bug");
}

} // namespace
} // namespace gigl::networking
