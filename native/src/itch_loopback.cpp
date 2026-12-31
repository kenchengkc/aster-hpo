#include "aster/itch_loopback.hpp"
#include "aster/multicast.hpp"

#include <algorithm>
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

LoopTiming loopback(const std::vector<Batch>& packets,
                    const std::function<void(mold::Bytes, Clock::time_point)>& process,
                    std::size_t batch_size, bool open_loop) {
    if (packets.empty() || !process)
        throw std::invalid_argument("Expected multicast packets and a receiver callback");
    for (const auto& packet : packets)
        if (packet.due_ns < 0) throw std::invalid_argument("Negative packet arrival time");

    MulticastReceiver receiver(group, 0, "127.0.0.1", batch_size);
    LoopbackSender sender(group, receiver.port());
    LoopTiming timing;
    std::atomic<bool> sent_all{false};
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
                while ((!open_loop && i >= processed.load(std::memory_order_relaxed) + window) ||
                       (packet.due_ns && elapsed(start) < packet.due_ns))
                    if (cancelled.load(std::memory_order_relaxed)) return;
                if (cancelled.load(std::memory_order_relaxed)) return;
                sender.send(packet.datagram);
            }
            timing.send_ns = elapsed(start);
            sent_all.store(true, std::memory_order_release);
        } catch (...) {
            send_error = std::current_exception();
            cancelled.store(true, std::memory_order_relaxed);
        }
    });

    while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
    start = Clock::now();
    started.store(true, std::memory_order_release);
    try {
        std::size_t received = 0;
        while (open_loop || received < packets.size()) {
            if (cancelled.load(std::memory_order_relaxed)) break;
            std::span<const MulticastReceiver::Datagram> batch;
            if (open_loop) {
                const bool draining = sent_all.load(std::memory_order_acquire);
                try {
                    batch = receiver.receive_batch(batch_size, 10);
                } catch (const ReceiveTimeout&) {
                    if (draining) break;
                    continue;
                }
            } else {
                const auto due = packets[received].due_ns;
                const auto wait = due ? std::max<std::int64_t>(0, due - elapsed(start)) / 1'000'000 : 0;
                const auto timeout = std::min<std::int64_t>(wait + 1000, std::numeric_limits<int>::max());
                batch = receiver.receive_batch(packets.size() - received, static_cast<int>(timeout));
            }
            ++timing.batches;
            for (auto packet : batch) {
                process(packet, start);
                ++received;
                if (!open_loop) processed.store(received, std::memory_order_relaxed);
            }
        }
        timing.elapsed_ns = elapsed(start);
    } catch (...) {
        cancelled.store(true, std::memory_order_relaxed);
        producer.join();
        if (send_error) std::rethrow_exception(send_error);
        throw;
    }
    producer.join();
    if (send_error) std::rethrow_exception(send_error);
    return timing;
}

} // namespace aster::feed
