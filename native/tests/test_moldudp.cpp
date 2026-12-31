#include "aster/moldudp.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace aster::mold;
constexpr std::string_view session = "SAMPLE    ";
constexpr std::uint8_t one[]{0, 1, 'a'};
constexpr std::uint8_t two[]{0, 1, 'a', 0, 2, 'b', 'c'};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void reject(auto operation) {
    try {
        operation();
        throw std::runtime_error("Invalid MoldUDP64 packet was accepted");
    } catch (const std::invalid_argument&) {}
}

void framing() {
    // Explicit wire bytes exercise both byte order and unaligned input.
    constexpr std::uint64_t first = 0x8102030405060708ULL;
    const std::uint8_t bytes[]{0, 'S','A','M','P','L','E',' ',' ',' ',' ',
                               129,2,3,4,5,6,7,8, 0,2, 0,1,'a', 0,2,'b','c'};
    const auto wire = Bytes(bytes).subspan(1);
    const auto packet = parse(wire);
    check(packet.session == session && packet.first == first && packet.count == 2,
          "Bad header decoding");
    check(packet.payload.data() == wire.data() + header_size &&
          std::ranges::equal(packet.payload, two), "Bad payload view");
    check(std::ranges::equal(encode(session, first, 2, two), wire), "Bad encoding");

    Sequence seq;
    for (std::size_t n = 0; n < wire.size(); ++n)
        reject([&] { seq.accept(wire.first(n)); });
    check(!seq.expected() && seq.session().empty(), "Partial datagram changed state");

    auto extra = encode(session, first, 2, two);
    extra.push_back(0);
    reject([&] { seq.accept(extra); });
    extra[18] = 1;
    reject([&] { seq.accept(extra); });
    reject([&] { encode(session, first, 0, one); });
    reject([&] { encode(session, first, end_count, one); });
    reject([&] { encode("short", first, 1, one); });
    reject([&] { Sequence invalid(first, "too long for session"); });

    auto data = encode(session, first, 2, two);
    const auto delivered = seq.accept(data);
    check(delivered.status == Status::data && delivered.expected == first &&
          delivered.count == 2 && seq.expected() == first + 2, "Mid-session start");
    data[0] = 'X';
    check(seq.session() == session, "Session borrowed from reused input");
    reject([&] { seq.accept(data); });
    check(seq.expected() == first + 2, "Changed session advanced position");
}

void sequencing() {
    Sequence seq(40, session);
    auto missing = seq.accept(encode(session, 44, 2, two));
    check(missing.status == Status::gap && missing.expected == 40 && missing.first == 44 &&
          !missing.count && missing.payload.empty() && seq.expected() == 40,
          "Gap lost its recovery point");
    check(seq.accept(encode(session, 40, 2, two)).count == 2, "Recovery packet");
    auto duplicate = seq.accept(encode(session, 40, 2, two));
    check(duplicate.status == Status::duplicate && !duplicate.count &&
          duplicate.payload.empty() && seq.expected() == 42, "Duplicate replayed");
    const auto data = encode(session, 41, 2, two);
    const auto overlap = seq.accept(data);
    check(overlap.status == Status::data && overlap.expected == 42 && overlap.first == 41 &&
          overlap.count == 1 && std::ranges::equal(overlap.payload, Bytes(two).subspan(3)) &&
          seq.expected() == 43, "Incorrect overlap suffix");

    auto malformed = data;
    malformed.pop_back();
    reject([&] { seq.accept(malformed); });
    check(seq.expected() == 43, "Malformed duplicate changed position");
    check(seq.accept(encode(session, 43, 0)).status == Status::heartbeat, "Heartbeat");
    check(seq.accept(encode(session, 42, end_count)).status == Status::duplicate, "Stale end");
    for (auto count : {std::uint16_t{0}, end_count})
        check(seq.accept(encode(session, 44, count)).status == Status::gap &&
              seq.expected() == 43, "Missing tail went undetected");
    const std::uint8_t empty[]{0, 0};
    check(seq.accept(encode(session, 43, 1, empty)).count == 1, "Empty message");
    for (int i = 0; i < 2; ++i)
        check(seq.accept(encode(session, 44, end_count)).status == Status::end,
              "Missing or repeated end marker");
    reject([&] { seq.accept(encode(session, 44, 1, one)); });
    check(seq.expected() == 44, "End advanced position");
}

void limits() {
    constexpr auto last = std::numeric_limits<std::uint64_t>::max();
    // Both the block lengths and message count can exceed one byte.
    std::vector<std::uint8_t> blocks(2 * 256 + 257);
    blocks[0] = 1;
    blocks[1] = 1;
    auto data = encode(session, 0, 256, blocks);
    check(data[18] == 1 && data[19] == 0 && parse(data).count == 256, "16-bit lengths");
    Sequence seq;
    check(seq.accept(encode(session, last - 1, 0)).status == Status::heartbeat &&
          seq.expected() == last - 1, "Initial heartbeat");
    auto packet = encode(session, last - 1, 1, one);
    packet[17] = 255;
    reject([&] { seq.accept(packet); });
    reject([&] { encode(session, last - 1, 2, two); });
    seq.accept(encode(session, last - 1, 1, one));
    check(seq.expected() == last && seq.accept(encode(session, last, end_count)).status == Status::end,
          "Counter wrapped");
}
} // namespace

int main() {
    try {
        framing();
        sequencing();
        limits();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
