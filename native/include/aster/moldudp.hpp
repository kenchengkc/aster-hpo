#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace aster::mold {

using Bytes = std::span<const std::uint8_t>;
inline constexpr std::size_t header_size = 20;
inline constexpr std::uint16_t end_count = 0xffff;

// Both views borrow the datagram. Payloads retain the two-byte block lengths.
struct Packet {
    std::string_view session;
    std::uint64_t first;
    std::uint16_t count;
    Bytes payload;
};

Packet parse(Bytes datagram);
std::vector<std::uint8_t> encode(std::string_view session, std::uint64_t first,
                                 std::uint16_t count, Bytes payload = {});

enum class Status { data, duplicate, gap, heartbeat, end };

struct Delivery {
    Status status;
    std::uint64_t expected; // Before this packet. A gap covers [expected, first).
    std::uint64_t first;    // First sequence on the wire, including any duplicate prefix.
    std::uint16_t count;    // Only newly accepted messages.
    Bytes payload;          // Borrowed, starting at sequence expected.
};

// One sequencer per session. Without an initial sequence the first valid packet
// establishes the starting point. A gap leaves the missing sequence outstanding.
class Sequence {
    std::optional<std::uint64_t> expected_;
    std::string session_;
    bool ended_ = false;

public:
    explicit Sequence(std::optional<std::uint64_t> expected = std::nullopt,
                      std::string_view session = {});
    Delivery accept(Bytes datagram);
    std::optional<std::uint64_t> expected() const { return expected_; }
    std::string_view session() const { return session_; }
};

} // namespace aster::mold
