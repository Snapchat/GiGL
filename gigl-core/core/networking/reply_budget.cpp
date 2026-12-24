#include "networking/reply_budget.h"

#include <deque>
#include <mutex>
#include <utility>

namespace gigl::networking {

struct ReplyBudgetState {
    struct Waiter {
        uint64_t bytes;
        std::function<void(BudgetLease)> onGrant;
    };

    const uint64_t limitBytes;
    std::mutex mutex{};
    uint64_t inUseBytes = 0;      // guarded by mutex
    int64_t waitCount = 0;        // guarded by mutex
    std::deque<Waiter> waiters{}; // guarded by mutex; the oldest is at the front
};

namespace {

// With the mutex held.
bool canGrant(const ReplyBudgetState& state, uint64_t bytes) {
    // Written so that it cannot overflow: inUseBytes exceeds the limit only while one oversized reply exists.
    return state.inUseBytes == 0 ||
           (state.inUseBytes <= state.limitBytes && bytes <= state.limitBytes - state.inUseBytes);
}

} // namespace

// Grants the waiters that fit, oldest first, one at a time so that no callback runs under the mutex.
void grantWaiters(const std::shared_ptr<ReplyBudgetState>& state) {
    while (true) {
        ReplyBudgetState::Waiter waiter{};
        {
            const std::lock_guard<std::mutex> lock(state->mutex);
            if (state->waiters.empty() || !canGrant(*state, state->waiters.front().bytes)) {
                return;
            }
            waiter = std::move(state->waiters.front());
            state->waiters.pop_front();
            state->inUseBytes += waiter.bytes;
        }
        waiter.onGrant(BudgetLease(state, waiter.bytes));
    }
}

BudgetLease& BudgetLease::operator=(BudgetLease&& other) noexcept {
    if (this != &other) {
        giveBack();
        _state = std::move(other._state);
        _bytes = other._bytes;
    }
    return *this;
}

BudgetLease::~BudgetLease() {
    giveBack();
}

void BudgetLease::giveBack() noexcept {
    const std::shared_ptr<ReplyBudgetState> state = std::move(_state);
    if (!state) {
        return;
    }
    {
        const std::lock_guard<std::mutex> lock(state->mutex);
        state->inUseBytes -= _bytes;
    }
    grantWaiters(state);
}

ReplyBudget::ReplyBudget(uint64_t limitBytes) : _state(new ReplyBudgetState{limitBytes}) {}

void ReplyBudget::acquire(uint64_t bytes, std::function<void(BudgetLease)> onGrant) {
    {
        const std::lock_guard<std::mutex> lock(_state->mutex);
        if (!_state->waiters.empty() || !canGrant(*_state, bytes)) {
            ++_state->waitCount;
        }
        _state->waiters.push_back({bytes, std::move(onGrant)});
    }
    grantWaiters(_state);
}

uint64_t ReplyBudget::bytesInUse() const {
    const std::lock_guard<std::mutex> lock(_state->mutex);
    return _state->inUseBytes;
}

int64_t ReplyBudget::takeWaitCount() {
    const std::lock_guard<std::mutex> lock(_state->mutex);
    return std::exchange(_state->waitCount, 0);
}

} // namespace gigl::networking
