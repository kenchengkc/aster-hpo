#pragma once

#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace aster {

inline constexpr std::size_t cache_line_size = 128;

// One producer and one consumer. Construction allocates all the slots.
template<class T>
class SpscQueue {
    static_assert(std::atomic<std::size_t>::is_always_lock_free);
    static_assert(std::is_trivially_copyable_v<T> && std::is_nothrow_copy_assignable_v<T>);

    // Each thread writes its own cursor and refreshes its copy of the other
    // cursor only when it might be out of slots or messages.
    struct alignas(cache_line_size) Cursor {
        std::atomic<std::size_t> index{0};
        std::size_t cached_peer = 0;
    };

    std::vector<T> slots_;
    Cursor producer_, consumer_;

    std::size_t next(std::size_t i) const noexcept {
        return i + 1 == slots_.size() ? 0 : i + 1;
    }

    bool pop(T& item, std::size_t* depth) noexcept {
        const auto read = consumer_.index.load(std::memory_order_relaxed);
        auto& published = consumer_.cached_peer;
        if (depth || read == published)
            published = producer_.index.load(std::memory_order_acquire);
        if (depth)
            *depth = published >= read ? published - read : slots_.size() - read + published;
        if (read == published) return false;

        item = slots_[read];
        // The producer may reuse this slot only after the copy is complete.
        consumer_.index.store(next(read), std::memory_order_release);
        return true;
    }

public:
    explicit SpscQueue(std::size_t capacity) {
        // Leave one slot unused to distinguish empty from full at any capacity.
        if (!capacity || capacity >= slots_.max_size())
            throw std::invalid_argument("Invalid SPSC queue capacity");
        slots_.resize(capacity + 1);
    }

    bool try_push(const T& item) noexcept {
        const auto write = producer_.index.load(std::memory_order_relaxed);
        const auto after = next(write);
        if (after == producer_.cached_peer) {
            producer_.cached_peer = consumer_.index.load(std::memory_order_acquire);
            if (after == producer_.cached_peer) return false;
        }

        slots_[write] = item;
        producer_.index.store(after, std::memory_order_release);
        return true;
    }

    bool try_pop(T& item) noexcept { return pop(item, nullptr); }

    // Sample the published cursor on each call when measuring queue depth.
    bool try_pop(T& item, std::size_t& depth_before_pop) noexcept {
        return pop(item, &depth_before_pop);
    }
};

} // namespace aster
