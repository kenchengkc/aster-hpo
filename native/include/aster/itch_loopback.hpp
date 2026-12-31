#pragma once

#include "aster/moldudp.hpp"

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

// The normal replay limits the sender to eight outstanding packets. The loss
// probe sends without feedback and drains queued datagrams after the last send.
LoopTiming loopback(const std::vector<Batch>& packets,
                    const std::function<void(mold::Bytes, std::chrono::steady_clock::time_point)>& process,
                    std::size_t batch_size = 1, bool open_loop = false);

} // namespace aster::feed
