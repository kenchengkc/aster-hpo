#include "aster/spsc_queue.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using aster::SpscQueue;
static_assert(alignof(SpscQueue<int>) >= aster::cache_line_size);

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void wrap(std::size_t capacity) {
    SpscQueue<std::size_t> queue(capacity);
    std::size_t value = 0, depth = 0;
    for (std::size_t round = 0; round < 100; ++round) {
        for (std::size_t i = 0; i < capacity; ++i)
            check(queue.try_push(i), "unexpected full queue");
        check(!queue.try_push(capacity), "overwrote a full queue");
        for (std::size_t i = 0; i < capacity; ++i) {
            check(queue.try_pop(value, depth) && value == i, "incorrect FIFO order");
            check(depth == capacity - i, "incorrect depth");
        }
        check(!queue.try_pop(value, depth) && !depth, "unexpected item");
    }
}

struct Message {
    std::uint64_t sequence, complement;
};

void exchange(std::size_t capacity) {
    using Clock = std::chrono::steady_clock;
    SpscQueue<Message> queue(capacity);
    constexpr std::uint64_t count = 100000;
    const auto deadline = Clock::now() + std::chrono::seconds(30);
    std::atomic<bool> stop{false};
    std::thread producer([&] {
        for (std::uint64_t i = 0; i < count; ++i) {
            while (!queue.try_push({i, ~i}))
                if (stop.load(std::memory_order_relaxed)) return;
        }
    });

    std::uint64_t received = 0;
    while (received < count) {
        Message item;
        if (queue.try_pop(item)) {
            if (item.sequence != received || item.complement != ~received) break;
            ++received;
        } else if (Clock::now() >= deadline) break;
    }
    stop.store(true, std::memory_order_relaxed);
    producer.join();
    check(received == count, "threaded transfer lost or corrupted a message");
}
} // namespace

int main() {
    try {
        try {
            SpscQueue<int> invalid(0);
            throw std::runtime_error("accepted zero capacity");
        } catch (const std::invalid_argument&) {}
        for (auto capacity : {1, 3, 1024}) {
            wrap(capacity);
            exchange(capacity);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
