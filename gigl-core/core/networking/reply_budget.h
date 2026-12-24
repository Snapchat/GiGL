// A bound on the reply bytes that exist at once, across every connection of a server: from before a reply is built
// until it has been written or dropped.

#pragma once

#include <cstdint>
#include <functional>
#include <memory>

namespace gigl::networking {

struct ReplyBudgetState;

// Bytes granted by a ReplyBudget, which go back when the lease is destroyed. It may outlive its ReplyBudget. A lease
// that was default-constructed or moved from holds nothing.
class BudgetLease {
public:
    BudgetLease() = default;
    BudgetLease(BudgetLease&& other) noexcept = default;
    BudgetLease& operator=(BudgetLease&& other) noexcept;
    BudgetLease(const BudgetLease&) = delete;
    BudgetLease& operator=(const BudgetLease&) = delete;
    ~BudgetLease();

private:
    friend class ReplyBudget;
    friend void grantWaiters(const std::shared_ptr<ReplyBudgetState>& state);
    BudgetLease(std::shared_ptr<ReplyBudgetState> state, uint64_t bytes) : _state(std::move(state)), _bytes(bytes) {}
    void giveBack() noexcept;

    std::shared_ptr<ReplyBudgetState> _state;
    uint64_t _bytes = 0;
};

// Thread-safe. A request is granted when it fits in what is left of the limit, or when nothing is in use, so a request
// larger than the whole limit still runs, alone. Requests are granted in the order they arrive, so a large one is not
// starved by smaller ones that arrive after it. Waiting never blocks a thread.
class ReplyBudget {
public:
    explicit ReplyBudget(uint64_t limitBytes);

    // Calls onGrant once with the lease: from inside this call if the bytes are free, else on the thread that later
    // frees them. It runs under no lock. It must not throw, and should only hand the work on: a lease that it destroys
    // itself grants the next waiter from inside it.
    void acquire(uint64_t bytes, std::function<void(BudgetLease)> onGrant);

    [[nodiscard]] uint64_t bytesInUse() const;

    // The number of requests that had to wait since the last call.
    int64_t takeWaitCount();

private:
    std::shared_ptr<ReplyBudgetState> _state;
};

} // namespace gigl::networking
