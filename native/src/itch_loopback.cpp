#include "aster/itch_loopback.hpp"
#include "aster/multicast.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>

namespace aster::feed {
namespace {
using Clock = std::chrono::steady_clock;
constexpr auto group = "239.255.42.99";
constexpr std::size_t window = 8;

std::int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}
} // namespace

std::int64_t loopback(const std::vector<Batch>& packets,
                      const std::function<void(mold::Bytes, Clock::time_point)>& process) {
    if (packets.empty() || !process)
        throw std::invalid_argument("Expected multicast packets and a receiver callback");
    for (const auto& packet : packets)
        if (packet.due_ns < 0) throw std::invalid_argument("Negative packet arrival time");

    MulticastReceiver receiver(group, 0, "127.0.0.1");
    LoopbackSender sender(group, receiver.port());
    std::array<std::uint8_t, 65536> buffer{};
    Clock::time_point start;
    std::atomic<bool> ready{false}, started{false}, cancelled{false};
    std::atomic<std::size_t> processed{0};
    std::exception_ptr send_error;
    std::thread producer([&] {
        ready.store(true, std::memory_order_release);
        while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
        try {
            for (std::size_t i = 0; i < packets.size(); ++i) {
                const auto& packet = packets[i];
                // The benchmark limits in-flight packets to protect the local
                // receive buffer. Late sends keep their original scheduled time.
                while (i >= processed.load(std::memory_order_relaxed) + window ||
                       (packet.due_ns && elapsed(start) < packet.due_ns))
                    if (cancelled.load(std::memory_order_relaxed)) return;
                if (cancelled.load(std::memory_order_relaxed)) return;
                sender.send(packet.datagram);
            }
        } catch (...) {
            send_error = std::current_exception();
            cancelled.store(true, std::memory_order_relaxed);
        }
    });

    while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
    start = Clock::now();
    started.store(true, std::memory_order_release);
    std::int64_t duration;
    try {
        for (std::size_t i = 0; i < packets.size(); ++i) {
            if (cancelled.load(std::memory_order_relaxed)) break;
            // Allow a second beyond the expected arrival, including scheduled gaps.
            const auto due = packets[i].due_ns;
            const auto wait = due ? std::max<std::int64_t>(0, due - elapsed(start)) / 1'000'000 : 0;
            const auto timeout = std::min<std::int64_t>(wait + 1000, std::numeric_limits<int>::max());
            const auto n = receiver.receive(buffer, static_cast<int>(timeout));
            process({buffer.data(), n}, start);
            processed.store(i + 1, std::memory_order_relaxed);
        }
        duration = elapsed(start);
    } catch (...) {
        cancelled.store(true, std::memory_order_relaxed);
        producer.join();
        if (send_error) std::rethrow_exception(send_error);
        throw;
    }
    producer.join();
    if (send_error) std::rethrow_exception(send_error);
    return duration;
}

} // namespace aster::feed
