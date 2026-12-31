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

// Benchmark only. Times dispatch through the last callback, with up to eight
// unacknowledged packets. The datagram view expires when the callback returns.
std::int64_t loopback(const std::vector<Batch>& packets,
                      const std::function<void(mold::Bytes, std::chrono::steady_clock::time_point)>& process);

} // namespace aster::feed
