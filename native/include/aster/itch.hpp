#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace aster::itch {

using Bytes = std::span<const std::uint8_t>;

// Fields absent from a message default to zero. Stock borrows the input bytes.
struct Message {
    char type = 0;
    std::uint16_t locate = 0;
    std::uint64_t timestamp_ns = 0;
    std::uint64_t reference = 0;
    std::uint64_t new_reference = 0;
    std::uint64_t shares = 0;
    std::uint32_t price = 0; // Units of $0.0001.
    char side = 0;
    std::string_view stock;
    std::uint64_t match = 0;
    bool printable = false;
};

// Remove a big-endian two-byte length and its payload. Leave stream unchanged on error.
Bytes next_frame(Bytes& stream);

// Accept one ITCH 5.0 message without the transport length prefix.
Message decode(Bytes payload);

} // namespace aster::itch
