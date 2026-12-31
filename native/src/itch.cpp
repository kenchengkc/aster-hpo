#include "aster/itch.hpp"

#include <stdexcept>

namespace aster::itch {
namespace {

// Individual fields, including the six-byte timestamp, can start at any address.
template<std::size_t N>
std::uint64_t read_be(Bytes data, std::size_t offset) {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < N; ++i) value = (value << 8) | data[offset + i];
    return value;
}

std::size_t message_size(char type) {
    switch (type) {
    case 'S': case 'W': return 12;
    case 'B': case 'D': return 19;
    case 'Y': case 'N': return 20;
    case 'h': return 21;
    case 'X': return 23;
    case 'H': return 25;
    case 'L': return 26;
    case 'K': return 28;
    case 'E': return 31;
    case 'V': case 'J': case 'U': return 35;
    case 'A': case 'C': return 36;
    case 'R': return 39;
    case 'F': case 'Q': return 40;
    case 'P': return 44;
    case 'O': return 48;
    case 'I': return 50;
    default: throw std::invalid_argument("Unknown ITCH message type");
    }
}

std::string_view stock(Bytes data, std::size_t offset) {
    std::string_view name(reinterpret_cast<const char*>(data.data() + offset), 8);
    while (!name.empty() && name.back() == ' ') name.remove_suffix(1);
    if (name.empty()) throw std::invalid_argument("Empty ITCH stock symbol");
    for (char c : name)
        if (c < ' ' || c > '~') throw std::invalid_argument("Invalid ITCH stock symbol");
    return name;
}

} // namespace

Bytes next_frame(Bytes& stream) {
    if (stream.size() < 2) throw std::invalid_argument("Truncated ITCH length prefix");
    const auto size = read_be<2>(stream, 0);
    if (!size || size > stream.size() - 2)
        throw std::invalid_argument("Empty or truncated ITCH payload");
    const auto payload = stream.subspan(2, size);
    stream = stream.subspan(2 + size);
    return payload;
}

Message decode(Bytes data) {
    if (data.empty()) throw std::invalid_argument("Empty ITCH message");
    Message m;
    m.type = static_cast<char>(data[0]);
    if (data.size() != message_size(m.type))
        throw std::invalid_argument("Incorrect ITCH message length");
    m.locate = read_be<2>(data, 1);
    m.timestamp_ns = read_be<6>(data, 5);
    if (m.timestamp_ns >= 86'400'000'000'000ULL)
        throw std::invalid_argument("ITCH timestamp outside trading day");

    switch (m.type) {
    case 'R':
        m.stock = stock(data, 11);
        break;
    case 'A':
    case 'F':
    case 'P':
        m.reference = read_be<8>(data, 11);
        m.side = static_cast<char>(data[19]);
        if (m.side != 'B' && m.side != 'S') throw std::invalid_argument("Invalid ITCH order side");
        m.shares = read_be<4>(data, 20);
        m.stock = stock(data, 24);
        m.price = read_be<4>(data, 32);
        if (m.type == 'P') {
            m.match = read_be<8>(data, 36);
            m.printable = true;
        }
        break;
    case 'E':
    case 'C':
        m.reference = read_be<8>(data, 11);
        m.shares = read_be<4>(data, 19);
        m.match = read_be<8>(data, 23);
        m.printable = true;
        if (m.type == 'C') {
            if (data[31] != 'Y' && data[31] != 'N')
                throw std::invalid_argument("Invalid ITCH printable flag");
            m.printable = data[31] == 'Y';
            m.price = read_be<4>(data, 32);
        }
        break;
    case 'D':
    case 'X':
        m.reference = read_be<8>(data, 11);
        if (m.type == 'X') m.shares = read_be<4>(data, 19);
        break;
    case 'U':
        m.reference = read_be<8>(data, 11);
        m.new_reference = read_be<8>(data, 19);
        m.shares = read_be<4>(data, 27);
        m.price = read_be<4>(data, 31);
        break;
    case 'Q':
        m.shares = read_be<8>(data, 11);
        m.stock = stock(data, 19);
        m.price = read_be<4>(data, 27);
        m.match = read_be<8>(data, 31);
        m.printable = true;
        break;
    case 'B':
        m.match = read_be<8>(data, 11);
        break;
    }
    return m;
}

} // namespace aster::itch
