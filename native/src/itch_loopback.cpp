#include "aster/itch_loopback.hpp"
#include "aster/affinity.hpp"
#include "aster/multicast.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>
#if defined(__linux__)
#include <time.h>
#endif

namespace aster::feed {
namespace {
using Clock = std::chrono::steady_clock;
constexpr auto group = "239.255.42.99";
constexpr std::size_t window = 8;

std::int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

std::uint64_t monotonic_ns() {
#if defined(__linux__)
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return ts.tv_sec * 1'000'000'000ULL + ts.tv_nsec;
#endif
    throw std::runtime_error("Scheduler timestamps require Linux CLOCK_MONOTONIC");
}
} // namespace

LoopTiming loopback(const std::vector<Batch>& packets,
                    const std::function<void(mold::Bytes, Clock::time_point)>& process,
                    std::size_t batch_size, bool open_loop, LoopOptions options) {
    if (packets.empty() || !process)
        throw std::invalid_argument("Expected multicast packets and a receiver callback");
    for (const auto& packet : packets)
        if (packet.due_ns < 0) throw std::invalid_argument("Negative packet arrival time");

    auto* profile = options.profile;
    if ((options.sender_cpu != -1 || options.receiver_cpu != -1 || profile) &&
        (options.sender_cpu < 0 || options.receiver_cpu < 0 || options.sender_cpu == options.receiver_cpu))
        throw std::invalid_argument("Select distinct sender and receiver CPUs");
    if (profile && (open_loop || batch_size != 1))
        throw std::invalid_argument("Diagnostics require one lossless datagram per read");
    MulticastReceiver receiver(group, 0, "127.0.0.1", batch_size, profile != nullptr);
    LoopbackSender sender(group, receiver.port());
    if (profile) profile->rx_delay_ns.resize(packets.size());
    LoopTiming timing;
    std::atomic<bool> sent_all{false};
    Clock::time_point start;
    std::atomic<bool> ready{false}, started{false}, cancelled{false};
    std::atomic<std::size_t> processed{0};
    std::exception_ptr send_error;
    // Start the sender before pinning the receiver. New threads inherit the caller's mask.
    std::thread producer([&] {
        try {
            ScopedAffinity pin(options.sender_cpu);
            CpuCounters counters;
            SchedulerTrace trace(256 * 1024); // Busy-spinning sender rarely switches out.
            if (profile) {
                counters.prepare();
                trace.start();
            }
            ready.store(true, std::memory_order_release);
            while (!started.load(std::memory_order_acquire)) {
                if (cancelled.load(std::memory_order_relaxed)) return;
                std::this_thread::yield();
            }
            if (profile) counters.start();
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
            if (profile) profile->sender = {counters.stop(), trace.stop(), timing.send_ns};
        } catch (...) {
            send_error = std::current_exception();
            cancelled.store(true, std::memory_order_relaxed);
            ready.store(true, std::memory_order_release);
        }
    });

    try {
        ScopedAffinity pin(options.receiver_cpu);
        CpuCounters counters;
        SchedulerTrace trace;
        if (profile) {
            counters.prepare();
            trace.start();
        }
        while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
        if (profile) counters.start();
        const auto before = profile ? monotonic_ns() : 0;
        start = Clock::now();
        if (profile) {
            // Use the exact deadline origin for perf's CLOCK_MONOTONIC records.
            profile->start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                start.time_since_epoch()).count();
            if (profile->start_ns < before || profile->start_ns > monotonic_ns())
                throw std::runtime_error("steady_clock does not match CLOCK_MONOTONIC");
        }
        started.store(true, std::memory_order_release);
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
            if (profile) profile->rx_delay_ns[received] = receiver.last_rx_delay_ns();
            ++timing.batches;
            for (auto packet : batch) {
                process(packet, start);
                ++received;
                if (!open_loop) processed.store(received, std::memory_order_relaxed);
            }
        }
        timing.elapsed_ns = elapsed(start);
        if (profile) profile->receiver = {counters.stop(), trace.stop(), timing.elapsed_ns};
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
