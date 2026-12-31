#include "aster/moldudp.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace aster::mold {
namespace {
constexpr std::size_t session_size = 10;

std::uint16_t read16(Bytes bytes) {
    return static_cast<std::uint16_t>((bytes[0] << 8) | bytes[1]);
}

Bytes skip(Bytes bytes, std::uint16_t blocks) {
    for (std::uint16_t i = 0; i < blocks; ++i) {
        if (bytes.size() < 2) throw std::invalid_argument("Missing MoldUDP64 block length");
        // MoldUDP64 allows a zero-byte message. The application validates its contents.
        const std::size_t size = 2 + read16(bytes);
        if (size > bytes.size()) throw std::invalid_argument("Truncated MoldUDP64 block");
        bytes = bytes.subspan(size);
    }
    return bytes;
}

void validate(std::uint64_t first, std::uint16_t count, Bytes payload) {
    if (count == end_count) count = 0;
    if (first > std::numeric_limits<std::uint64_t>::max() - count)
        throw std::invalid_argument("MoldUDP64 sequence overflow");
    if (!skip(payload, count).empty())
        throw std::invalid_argument("Unexpected bytes after MoldUDP64 blocks");
}

void check_session(std::string_view session) {
    if (session.size() != session_size)
        throw std::invalid_argument("MoldUDP64 session must have ten bytes");
}
} // namespace

Packet parse(Bytes datagram) {
    if (datagram.size() < header_size) throw std::invalid_argument("Truncated MoldUDP64 header");
    const std::string_view session(reinterpret_cast<const char*>(datagram.data()), session_size);
    std::uint64_t first = 0;
    for (auto b : datagram.subspan(session_size, 8)) first = (first << 8) | b;
    const auto count = read16(datagram.subspan(18));
    const auto payload = datagram.subspan(header_size);
    validate(first, count, payload);
    return {session, first, count, payload};
}

std::vector<std::uint8_t> encode(std::string_view session, std::uint64_t first,
                                 std::uint16_t count, Bytes payload) {
    check_session(session);
    validate(first, count, payload);
    std::vector<std::uint8_t> bytes(header_size + payload.size());
    std::copy(session.begin(), session.end(), bytes.begin());
    for (int i = 0; i < 8; ++i) bytes[17 - i] = static_cast<std::uint8_t>(first >> (8 * i));
    bytes[18] = static_cast<std::uint8_t>(count >> 8);
    bytes[19] = static_cast<std::uint8_t>(count);
    std::copy(payload.begin(), payload.end(), bytes.begin() + header_size);
    return bytes;
}

Sequence::Sequence(std::optional<std::uint64_t> expected, std::string_view session)
    : expected_(expected), session_(session) {
    if (!session.empty()) check_session(session);
}

Delivery Sequence::accept(Bytes datagram) {
    const auto packet = parse(datagram);
    if (session_.empty()) session_ = packet.session;
    if (session_ != packet.session) throw std::invalid_argument("MoldUDP64 session changed");

    const auto next = expected_.value_or(packet.first);
    if (packet.first > next) return {Status::gap, next, packet.first, 0, {}};
    if (packet.count == 0 || packet.count == end_count) {
        if (packet.first < next) return {Status::duplicate, next, packet.first, 0, {}};
        expected_ = next;
        if (packet.count == end_count) ended_ = true;
        return {ended_ ? Status::end : Status::heartbeat, next, packet.first, 0, {}};
    }

    const auto past = packet.first + packet.count;
    if (past <= next) return {Status::duplicate, next, packet.first, 0, {}};
    if (ended_) throw std::invalid_argument("MoldUDP64 data after end of session");
    const auto overlap = static_cast<std::uint16_t>(next - packet.first);
    const auto payload = skip(packet.payload, overlap);
    expected_ = past;
    return {Status::data, next, packet.first, static_cast<std::uint16_t>(past - next), payload};
}

} // namespace aster::mold
