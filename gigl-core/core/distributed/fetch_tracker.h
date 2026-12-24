// The open tokens of a fetch client and the queue of its finished fetches, with an eventfd that a caller can wait on.

#pragma once

#include <sys/eventfd.h>

#include <cstdint>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "networking/transport_util.h"

namespace gigl::distributed {

// A token is open from open() until complete() or cancel(), and every open token ends in exactly one of the two.
// Completion: an aggregate whose first member is `uint64_t token`.
// Every method may be called from any thread.
template<typename Completion>
class FetchTracker {
public:
    // `name` starts the error messages, e.g. "NeighborFetchClient".
    explicit FetchTracker(std::string name)
        : _name(std::move(name)), _completionDescriptor(::eventfd(/*initval=*/0, EFD_CLOEXEC | EFD_NONBLOCK)) {
        if (_completionDescriptor.get() < 0) {
            throw std::runtime_error(_name + ": eventfd failed");
        }
    }

    // std::runtime_error after close(), and for a token that is open.
    void open(uint64_t token) {
        const std::lock_guard<std::mutex> lock(_mutex);
        if (_closed) {
            throw std::runtime_error(_name + ": submit after shutdown");
        }
        if (!_openTokens.insert(token).second) {
            throw std::runtime_error("submit: token " + std::to_string(token) + " is already in flight");
        }
    }

    // Queues the completion, closes its token and signals the descriptor. std::logic_error for a token that is not
    // open.
    void complete(Completion completion) {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto found = _openTokens.find(completion.token);
        if (found == _openTokens.end()) {
            throw std::logic_error(_name + ": completion for token " + std::to_string(completion.token) +
                                   ", which is not open");
        }
        _completions.push_back(std::move(completion));
        _openTokens.erase(found);
        ::eventfd_write(_completionDescriptor.get(), /*value=*/1);
    }

    // Forgets an open token with no completion, for a submit that threw.
    void cancel(uint64_t token) {
        const std::lock_guard<std::mutex> lock(_mutex);
        _openTokens.erase(token);
    }

    // open() throws from here on. Open tokens can still complete.
    void close() {
        const std::lock_guard<std::mutex> lock(_mutex);
        _closed = true;
    }

    // Never blocks. Takes the queue and resets the descriptor under the lock of complete(), so no wake-up is lost.
    std::vector<Completion> takeCompletions() {
        std::vector<Completion> taken;
        const std::lock_guard<std::mutex> lock(_mutex);
        taken.swap(_completions);
        eventfd_t ignoredValue = 0;
        ::eventfd_read(_completionDescriptor.get(), &ignoredValue); // EAGAIN when already reset
        return taken;
    }

    // Readable exactly while completions wait to be taken.
    int completionFileDescriptor() const {
        return _completionDescriptor.get();
    }

    int64_t numOpen() const {
        const std::lock_guard<std::mutex> lock(_mutex);
        return static_cast<int64_t>(_openTokens.size());
    }

private:
    const std::string _name;
    const gigl::networking::FileDescriptor _completionDescriptor;
    mutable std::mutex _mutex; // guards everything below, and the writes and reads of the descriptor
    std::set<uint64_t> _openTokens;
    std::vector<Completion> _completions;
    bool _closed = false;
};

} // namespace gigl::distributed
