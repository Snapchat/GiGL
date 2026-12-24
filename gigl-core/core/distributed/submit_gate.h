// The test gate that holds a submit of a fetch client.

#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace gigl::distributed {

// Tests only: lets a test hold submit() inside C++ (no lock held) until another thread opens the gate. It is used to
// prove that the Python binding releases the GIL.
class SubmitGate {
public:
    // Idempotent.
    void open() {
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            _isOpen = true;
        }
        _opened.notify_all();
    }

    // True while a submit is blocked on this gate.
    bool isWaiting() const {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _waiterCount > 0;
    }

    // Called by submit. Returns at once when the gate is already open.
    void waitUntilOpen() {
        std::unique_lock<std::mutex> lock(_mutex);
        ++_waiterCount;
        _opened.wait(lock, [this] { return _isOpen; });
        --_waiterCount;
    }

private:
    mutable std::mutex _mutex;
    std::condition_variable _opened;
    bool _isOpen = false;
    int32_t _waiterCount = 0;
};

} // namespace gigl::distributed
