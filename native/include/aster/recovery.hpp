#pragma once

#include "aster/moldudp.hpp"
#include "aster/multicast.hpp"

#include <array>
#include <functional>

namespace aster::mold {

// A separate connected socket keeps the multicast batch valid during recovery.
class Recovery : private feed::detail::UdpSocket {
public:
    Recovery(const std::string& host, std::uint16_t port, int timeout_ms);

    // Fill [sequence.expected(), first_after_gap). The caller retries the waiting packet.
    // Each callback borrows the length-prefixed frames until it returns.
    void fill(Sequence& sequence, std::uint64_t first_after_gap,
              const std::function<void(Bytes)>& apply);

    std::uint64_t requests = 0, recovered = 0, gaps = 0;
    static constexpr std::uint16_t max_gap = end_count - 1;

private:
    int timeout_ms_;
    std::array<std::uint8_t, 65536> reply_;
};

} // namespace aster::mold
