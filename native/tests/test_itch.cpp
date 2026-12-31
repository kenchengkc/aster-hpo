#include "aster/itch.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using namespace aster::itch;

void check(bool condition, const char* error) {
    if (!condition) throw std::runtime_error(error);
}

void reject(auto operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Accepted malformed ITCH data");
}

void framing() {
    // Start one byte into the array to exercise unaligned payloads.
    const std::uint8_t tape[] = {
        0xff, 0, 36, 'A', 0x12, 0x34, 1, 2, 3, 4, 5, 6, 7, 8,
        0xfe, 0, 0, 0, 0, 0, 0, 1, 'S', 0, 0, 1, 0, 'A', 'B', ' ', ' ', ' ', ' ', ' ', ' ',
        0x12, 0x34, 0x56, 0x78,
        0, 19, 'D', 0x12, 0x34, 0, 0, 3, 4, 5, 6, 7, 9, 0xfe, 0, 0, 0, 0, 0, 0, 1,
    };
    auto stream = Bytes(tape).subspan(1);
    const auto a = decode(next_frame(stream));
    check(a.type == 'A' && a.locate == 0x1234 && a.timestamp_ns == 0x030405060708ULL,
          "Common header offsets");
    check(a.reference == 0xfe00000000000001ULL && a.side == 'S' && a.shares == 256 &&
          a.stock == "AB" && a.price == 0x12345678 && !a.printable, "Add order");
    const auto d = decode(next_frame(stream));
    check(d.type == 'D' && d.reference == a.reference && !d.shares && stream.empty(), "Delete");

    for (std::size_t n = 0; n < 38; ++n) {
        auto prefix = Bytes(tape).subspan(1, n);
        reject([&] { next_frame(prefix); });
        check(prefix.size() == n && prefix.data() == tape + 1, "Failed frame advanced input");
    }
    const std::uint8_t zero[] = {0, 0};
    Bytes empty(zero);
    reject([&] { next_frame(empty); });
}

void messages() {
    std::array<std::uint8_t, 51> row{};
    auto parse = [&](char type, std::size_t size) {
        row[0] = type;
        reject([&] { decode(Bytes(row).first(size - 1)); });
        reject([&] { decode(Bytes(row).first(size + 1)); });
        return decode(Bytes(row).first(size));
    };
    for (auto [type, size] : {std::pair{'S', 12}, {'H', 25}, {'Y', 20}, {'L', 26},
                             {'V', 35}, {'W', 12}, {'K', 28}, {'J', 35}, {'h', 21},
                             {'I', 50}, {'N', 20}, {'O', 48}})
        check(parse(type, size).type == type, "Control header");

    row[18] = 1;
    row[22] = 2;
    row[30] = 3;
    const auto x = parse('X', 23);
    check(x.reference == 1 && x.shares == 2, "Cancel");
    const auto e = parse('E', 31);
    check(e.reference == 1 && e.shares == 2 && e.match == 3 && e.printable, "Execution");
    row[31] = 'N';
    row[35] = 4;
    const auto c = parse('C', 36);
    check(c.reference == 1 && c.shares == 2 && c.match == 3 && c.price == 4 && !c.printable,
          "Priced execution");
    row[31] = 'Y';
    check(parse('C', 36).printable, "Printable execution");
    row[31] = 'Z';
    reject([&] { decode(Bytes(row).first(36)); });
    check(parse('B', 19).match == 1, "Broken trade");

    row.fill(0);
    row[18] = 1;
    row[26] = 2;
    row[30] = 3;
    row[34] = 4;
    const auto u = parse('U', 35);
    check(u.reference == 1 && u.new_reference == 2 && u.shares == 3 && u.price == 4, "Replace");

    row.fill(0);
    row[19] = 'B';
    row[23] = 7;
    std::fill_n(row.begin() + 24, 8, 'A');
    row[35] = 8;
    row[43] = 9;
    const auto p = parse('P', 44);
    check(!p.reference && p.stock == "AAAAAAAA" && p.shares == 7 && p.price == 8 &&
          p.match == 9 && p.printable, "Non-cross trade");
    row[18] = 1;
    check(parse('F', 40).reference == 1, "Attributed add");
    row[19] = 'X';
    reject([&] { decode(Bytes(row).first(40)); });
    row[19] = 'S';
    row[26] = 0;
    reject([&] { decode(Bytes(row).first(40)); });

    row.fill(0);
    row[14] = 1;
    std::fill_n(row.begin() + 19, 8, 'Q');
    row[30] = 4;
    row[38] = 5;
    const auto q = parse('Q', 40);
    check(q.shares == 0x100000000ULL && q.stock == "QQQQQQQQ" && q.price == 4 &&
          q.match == 5 && q.printable, "Cross trade shares truncated");
    std::fill_n(row.begin() + 11, 8, 'R');
    check(parse('R', 39).stock == "RRRRRRRR", "Stock directory");
    std::fill_n(row.begin() + 11, 8, ' ');
    reject([&] { decode(Bytes(row).first(39)); });
    row[0] = '?';
    reject([&] { decode(Bytes(row).first(12)); });
    row[0] = 'S';
    row[5] = 0xff;
    reject([&] { decode(Bytes(row).first(12)); });
    reject([&] { decode({}); });
}
} // namespace

int main() {
    try {
        framing();
        messages();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
