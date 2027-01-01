#pragma once

#include "aster/cpu_counters.hpp"
#include "aster/moldudp.hpp"
#include "aster/scheduler_trace.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <vector>

namespace aster::feed {

struct Batch {
    std::vector<std::uint8_t> datagram;
    std::int64_t due_ns = 0;
};

struct LoopTiming {
    std::int64_t elapsed_ns = 0, send_ns = 0;
    std::size_t batches = 0;
};

struct ThreadProfile {
    CpuReading cpu;
    SchedulerReading scheduler;
    std::int64_t elapsed_ns = 0;
};

struct LoopProfile {
    ThreadProfile sender, receiver;
    std::uint64_t start_ns = 0;
    std::vector<std::int64_t> rx_delay_ns, message_due_ns;
};

struct LoopOptions {
    int sender_cpu = -1, receiver_cpu = -1;
    LoopProfile* profile = nullptr;
};

// The normal replay limits the sender to eight outstanding packets. The loss
// probe sends without feedback and drains queued datagrams after the last send.
LoopTiming loopback(const std::vector<Batch>& packets,
                    const std::function<void(mold::Bytes, std::chrono::steady_clock::time_point)>& process,
                    std::size_t batch_size = 1, bool open_loop = false, LoopOptions options = {});

} // namespace aster::feed
