#include "networking/reply_budget.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace gigl::networking {
namespace {

TEST(ReplyBudgetTest, GrantsInArrivalOrderAndAnOversizedRequestAlone) {
    ReplyBudget budget(/*limitBytes=*/10);
    std::vector<int> granted;
    std::vector<BudgetLease> leases(4);
    const auto acquire = [&](int index, uint64_t bytes) {
        budget.acquire(bytes, [&, index](BudgetLease lease) {
            granted.push_back(index);
            leases[index] = std::move(lease);
        });
    };

    acquire(0, 6);
    acquire(1, 100); // waits for the budget to be empty
    acquire(2, 1);   // fits, but must not pass the request ahead of it
    EXPECT_EQ(granted, (std::vector<int>{0}));
    EXPECT_EQ(budget.takeWaitCount(), 2);

    leases[0] = BudgetLease{};
    EXPECT_EQ(granted, (std::vector<int>{0, 1}));
    EXPECT_EQ(budget.bytesInUse(), 100U);

    acquire(3, 2);
    BudgetLease moved = std::move(leases[1]); // moving does not give the bytes back
    EXPECT_EQ(budget.bytesInUse(), 100U);
    moved = BudgetLease{};
    EXPECT_EQ(granted, (std::vector<int>{0, 1, 2, 3}));
    EXPECT_EQ(budget.bytesInUse(), 3U);

    leases.clear();
    EXPECT_EQ(budget.bytesInUse(), 0U);
}

TEST(ReplyBudgetTest, ALeaseMayOutliveTheBudget) {
    std::optional<BudgetLease> held;
    {
        ReplyBudget budget(/*limitBytes=*/1);
        budget.acquire(/*bytes=*/1, [&](BudgetLease lease) { held = std::move(lease); });
    }
    held.reset();
}

TEST(ReplyBudgetTest, ConcurrentRequestsAreAllGrantedWithinTheLimit) {
    constexpr uint64_t kLimit = 3;
    constexpr int kThreads = 8;
    constexpr int kPerThread = 2000;
    ReplyBudget budget(kLimit);
    std::atomic<uint64_t> held{0};
    std::atomic<int> grants{0};
    std::atomic<bool> overLimit{false};

    std::vector<std::thread> threads;
    for (int thread = 0; thread < kThreads; ++thread) {
        threads.emplace_back([&] {
            for (int i = 0; i < kPerThread; ++i) {
                std::atomic<bool> done{false};
                // The lease is destroyed on return, which may grant the next waiter from inside this call.
                budget.acquire(/*bytes=*/1, [&](BudgetLease) {
                    if (held.fetch_add(1) + 1 > kLimit) {
                        overLimit = true;
                    }
                    ++grants;
                    held.fetch_sub(1);
                    done = true;
                });
                while (!done) {
                    std::this_thread::yield();
                }
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    EXPECT_EQ(grants, kThreads * kPerThread);
    EXPECT_FALSE(overLimit);
    EXPECT_EQ(budget.bytesInUse(), 0U);
}

} // namespace
} // namespace gigl::networking
