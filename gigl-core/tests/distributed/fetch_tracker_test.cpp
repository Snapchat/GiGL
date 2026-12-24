#include <gtest/gtest.h>
#include <poll.h>

#include "distributed/fetch_tracker.h"

#include <cstdint>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace gigl::distributed;

namespace {

struct TestCompletion {
    uint64_t token;
    int32_t value;
};

bool isReadable(int descriptor, int timeoutMilliseconds) {
    pollfd entry{descriptor, POLLIN, /*revents=*/0};
    return ::poll(&entry, /*nfds=*/1, timeoutMilliseconds) == 1;
}

} // namespace

TEST(FetchTracker, DescriptorIsReadableExactlyWhileCompletionsWait) {
    FetchTracker<TestCompletion> tracker("TestClient");
    const int descriptor = tracker.completionFileDescriptor();
    tracker.open(/*token=*/1);
    tracker.open(/*token=*/2);
    EXPECT_EQ(tracker.numOpen(), 2);
    EXPECT_FALSE(isReadable(descriptor, /*timeoutMilliseconds=*/0));

    tracker.complete({/*token=*/2, /*value=*/20});
    tracker.complete({/*token=*/1, /*value=*/10});
    EXPECT_EQ(tracker.numOpen(), 0);
    EXPECT_TRUE(isReadable(descriptor, /*timeoutMilliseconds=*/0));

    const std::vector<TestCompletion> taken = tracker.takeCompletions();
    ASSERT_EQ(taken.size(), 2U);
    EXPECT_EQ(taken[0].token, 2U);
    EXPECT_EQ(taken[0].value, 20);
    EXPECT_EQ(taken[1].token, 1U);
    EXPECT_EQ(taken[1].value, 10);
    EXPECT_FALSE(isReadable(descriptor, /*timeoutMilliseconds=*/0));
    EXPECT_TRUE(tracker.takeCompletions().empty());
}

TEST(FetchTracker, RejectsOpenAndUnknownTokens) {
    FetchTracker<TestCompletion> tracker("TestClient");
    tracker.open(/*token=*/7);
    EXPECT_THROW(tracker.open(/*token=*/7), std::runtime_error);
    EXPECT_THROW(tracker.complete({/*token=*/8, /*value=*/0}), std::logic_error);

    tracker.complete({/*token=*/7, /*value=*/0});
    EXPECT_THROW(tracker.complete({/*token=*/7, /*value=*/0}), std::logic_error);
    // A token is reusable once it has completed or been cancelled, even before its completion is taken.
    tracker.open(/*token=*/7);
    tracker.cancel(/*token=*/7);
    EXPECT_EQ(tracker.numOpen(), 0);
    tracker.open(/*token=*/7);
    EXPECT_EQ(tracker.takeCompletions().size(), 1U);
}

TEST(FetchTracker, ClosedTrackerRefusesNewTokensAndDeliversOpenOnes) {
    FetchTracker<TestCompletion> tracker("TestClient");
    tracker.open(/*token=*/1);
    tracker.close();
    EXPECT_THROW(tracker.open(/*token=*/2), std::runtime_error);
    tracker.complete({/*token=*/1, /*value=*/10});
    EXPECT_TRUE(isReadable(tracker.completionFileDescriptor(), /*timeoutMilliseconds=*/0));
    const std::vector<TestCompletion> taken = tracker.takeCompletions();
    ASSERT_EQ(taken.size(), 1U);
    EXPECT_EQ(taken[0].token, 1U);
}

TEST(FetchTracker, ConsumerReceivesEveryTokenOfConcurrentProducersOnce) {
    constexpr uint64_t kNumProducers = 4;
    constexpr uint64_t kTokensPerProducer = 5000;
    FetchTracker<TestCompletion> tracker("TestClient");
    std::vector<std::thread> producers;
    for (uint64_t producer = 0; producer < kNumProducers; ++producer) {
        producers.emplace_back([&tracker, producer] {
            for (uint64_t index = 0; index < kTokensPerProducer; ++index) {
                const uint64_t token = producer * kTokensPerProducer + index;
                tracker.open(token);
                tracker.complete({token, /*value=*/0});
            }
        });
    }

    std::set<uint64_t> received;
    size_t receivedCount = 0;
    while (receivedCount < kNumProducers * kTokensPerProducer) {
        // A lost wake-up shows as a descriptor that never becomes readable.
        if (!isReadable(tracker.completionFileDescriptor(), /*timeoutMilliseconds=*/10000)) {
            ADD_FAILURE() << "No wake-up after " << receivedCount << " completions";
            break;
        }
        for (const TestCompletion& completion : tracker.takeCompletions()) {
            received.insert(completion.token);
            ++receivedCount;
        }
    }
    for (std::thread& producer : producers) {
        producer.join();
    }
    EXPECT_EQ(receivedCount, kNumProducers * kTokensPerProducer);
    EXPECT_EQ(received.size(), kNumProducers * kTokensPerProducer);
    EXPECT_EQ(tracker.numOpen(), 0);
    EXPECT_FALSE(isReadable(tracker.completionFileDescriptor(), /*timeoutMilliseconds=*/0));
}
