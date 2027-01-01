#include "aster/market_feed.hpp"
#include "aster/moldudp.hpp"
#include "aster/multicast.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>
#include <system_error>

namespace {
using namespace aster;
using Buffer = std::vector<std::uint8_t>;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// All quantities and IDs in this fixture fit in the final byte of their fields.
Buffer history() {
    Buffer data;
    std::uint8_t timestamp = 0;
    const auto append = [&](char type, std::uint8_t size) {
        data.insert(data.end(), {0, size});
        data.resize(data.size() + size);
        auto row = std::span(data).last(size);
        row[0] = type;
        row[2] = 7;
        row[10] = ++timestamp;
        return row;
    };
    constexpr std::string_view ticker = "ABC     ";
    auto row = append('R', 39);
    std::copy(ticker.begin(), ticker.end(), row.begin() + 11);
    const auto order = [&](char type, std::uint8_t id, char side,
                           std::uint8_t shares, std::uint8_t price) {
        auto entry = append(type, type == 'F' ? 40 : type == 'P' ? 44 : 36);
        entry[18] = id;
        entry[19] = side;
        entry[23] = shares;
        std::copy(ticker.begin(), ticker.end(), entry.begin() + 24);
        entry[35] = price;
    };
    order('A', 1, 'B', 7, 100);
    order('F', 2, 'B', 4, 100);
    order('A', 3, 'S', 9, 104);
    row = append('E', 31);
    row[18] = 1;
    row[22] = 2;
    row[30] = 1;
    row = append('C', 36);
    row[18] = 3;
    row[22] = 4;
    row[30] = 2;
    row[31] = 'Y';
    row[35] = 103; // The remaining shares stay on the offer at 104.
    row = append('X', 23);
    row[18] = 1;
    row[22] = 1;
    const auto prefix = feed::replay_history(data).symbols.at("ABC");
    check(prefix.orders == 3 && prefix.bid_shares == 8 && prefix.ask_shares == 5,
          "Incorrect aggregate volume after partial fills and cancellation");
    row = append('U', 35);
    row[18] = 2;
    row[26] = 4;
    row[30] = 6;
    row[34] = 102;
    append('D', 19)[18] = 1;
    order('P', 5, 'B', 8, 104); // A hidden trade report leaves displayed orders alone.
    data.back() = 3;
    return data;
}

void verify(const feed::MarketResult& result) {
    check(result.messages == 10 && result.types['A'] == 2 && result.types['P'] == 1,
          "Incorrect message totals");
    const auto& stock = result.symbols.at("ABC");
    check(result.symbols.size() == 1 && stock.locate == 7 && stock.orders == 2,
          "Incorrect reconstructed book");
    check(stock.bid == 102 && stock.ask == 104 && stock.bid_shares == 6 && stock.ask_shares == 5,
          "Incorrect displayed liquidity");
    check(stock.executions == 2 && stock.executed_shares == 6, "Incorrect execution totals");
    const std::vector<std::int64_t> quotes{4, 100, 104, 5, 100, 104, 6, 100, 104,
                                           7, 100, 104, 8, 102, 104, 9, 102, 104};
    check(stock.quotes == quotes && stock.policy && stock.policy->events == 6 &&
          stock.policy->trades == 2 && stock.policy->accounting.pnl == -2,
          "Incorrect quote replay");
}

void invalid_packet_settings(const Buffer& tape) {
    const auto reject = [&](std::size_t count, std::int64_t wait, bool multicast = true,
                            std::uint32_t speed = 1, std::size_t drop = 0,
                            const feed::RecoveryServer& recovery = std::nullopt,
                            bool adaptive = false) {
        try {
            feed::measure_itch(tape, 8, speed, multicast, false, 1, drop, recovery, count, wait,
                               adaptive);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("Accepted invalid packet settings");
    };
    reject(0, 0);
    reject(33, 0);
    reject(2, -1);
    reject(2, 1'000'001);
    reject(2, 0, false);
    reject(2, 1, true, 0);
    reject(2, 1, true, 1, 2);
    reject(2, 1, true, 1, 0, std::pair{"127.0.0.1", 1234});
    reject(1, 5, true, 1, 0, std::nullopt, true);
    reject(2, 0, true, 1, 0, std::nullopt, true);
    reject(2, 5, true, 0, 0, std::nullopt, true);
}

#if defined(__linux__) || defined(__APPLE__)
constexpr auto group = "239.255.42.97";
constexpr auto local = "127.0.0.1";
constexpr auto session = "TESTITCH01";

feed::Received subscribe(const Buffer& first, const Buffer& end = {}) {
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + seconds(3);
    while (steady_clock::now() < deadline) {
        const auto port = feed::MulticastReceiver(group, 0, local).port();
        feed::LoopbackSender sender(group, port);
        auto listener = std::async(std::launch::async, [=, &end] {
            return feed::receive_itch(group, port, local, session, end.empty() ? 2 : 32, 1000);
        });
        // There is no subscription handshake. Repeat sequence 1 until the listener joins.
        while (steady_clock::now() < deadline) {
            sender.send(first);
            if (!end.empty()) sender.send(end);
            if (listener.wait_for(milliseconds(1)) == std::future_status::ready) break;
        }
        try {
            return listener.get();
        } catch (const std::runtime_error& error) {
            // Joining between the data packet and its end marker is a startup race.
            if (end.empty() || std::string_view(error.what()) !=
                "MoldUDP64 sequence gap: expected 1, received 11") throw;
        }
    }
    throw std::runtime_error("Could not establish multicast subscription");
}

void subscription(const Buffer& tape) {
    const auto heartbeat = subscribe(mold::encode(session, 1, 0));
    check(heartbeat.packets == 2 && !heartbeat.ended && heartbeat.next_sequence == 1 &&
          !heartbeat.result.messages, "Heartbeat advanced the session");
    const auto data = mold::encode(session, 1, 10, tape);
    const auto duplicate = subscribe(data);
    check(duplicate.packets == 2 && !duplicate.ended && duplicate.next_sequence == 11,
          "Duplicate packet advanced sequence");
    verify(duplicate.result);
    const auto complete = subscribe(data, mold::encode(session, 11, mold::end_count));
    check(complete.packets == 2 && complete.ended && complete.next_sequence == 11,
          "End marker did not stop the subscription");
    verify(complete.result);
    try {
        subscribe(mold::encode(session, 3, 10, tape));
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()) == "MoldUDP64 sequence gap: expected 1, received 3")
            return;
        throw;
    }
    throw std::runtime_error("Missing sequence gap");
}

void packet_timing(const Buffer& tape) {
    const auto check_plan = [&](std::uint32_t speed, std::size_t count, std::int64_t wait,
                                std::size_t packets, std::int64_t maximum, std::int64_t total,
                                bool adaptive = false) {
        const auto run = feed::measure_itch(tape, 4, speed, true, true, 1, 0, std::nullopt,
                                            count, wait, adaptive);
        verify(run.result);
        check(run.initial_messages == 3 && run.timed_messages == 7 && run.latency_ns.size() == 7,
              "Packetization changed the measured message window");
        check(run.packets == packets && run.batches == packets && run.max_hold_ns == maximum &&
              run.total_hold_ns == total, "Incorrect packet schedule");
    };
    check_plan(1, 1, 0, 7, 0, 0);
    // Counts of three release at 2 and 5 ns. The last frame waits for its timer at 16 ns.
    check_plan(1, 3, 10, 3, 10, 16);
    // Frames due exactly on the 2 ns deadline belong to the pending packet.
    check_plan(1, 8, 2, 3, 2, 8);
    // The scaled arrivals are 0, 0, 1, 1, 2, 2, 3 ns. A zero timer groups only ties.
    check_plan(2, 8, 0, 4, 0, 0);
    check_plan(2, 8, 1, 2, 1, 4);
    // The warm-up messages cannot trigger a batch. Send 0 alone, then [1,2,3] and [4,5,6].
    check_plan(1, 3, 10, 3, 2, 6, true);
    // The first 0 leaves immediately even with a tie. Then [0,1,1] and [2,2,3].
    check_plan(2, 8, 1, 3, 1, 3, true);

    // A 1500-byte IPv4 datagram fits 27 length-prefixed 50-byte imbalance messages.
    Buffer large(32 * 52);
    for (std::size_t i = 0; i < 32; ++i) {
        large[i * 52 + 1] = 50;
        large[i * 52 + 2] = 'I';
        large[i * 52 + 12] = static_cast<std::uint8_t>(i);
    }
    const auto run = feed::measure_itch(large, 0, 1, true, false, 1, 0, std::nullopt, 32, 1'000'000);
    // Frame 28 forces release of the first 27 at 27 ns. The last five wait for their timer.
    check(run.packets == 2 && run.timed_messages == 32 && run.latency_ns.size() == 32 &&
          run.max_hold_ns == 1'000'000 && run.total_hold_ns == 378 + 5'000'000 - 10,
          "Incorrect release at the UDP payload limit");
    for (std::int64_t i = 0; i < 32; ++i) {
        const auto release = i < 27 ? 27 : 1'000'027;
        check(run.latency_ns[i] + i >= release, "Message completed before scheduled release");
    }
    const auto adaptive = feed::measure_itch(large, 0, 1, true, false, 1, 0, std::nullopt,
                                             32, 1'000'000, true);
    // The first frame leaves alone, then 27 fit before the last four start a new timer.
    check(adaptive.packets == 3 && adaptive.total_hold_ns == 378 + 4'000'000 - 6,
          "Adaptive packets exceeded the UDP payload limit");

    constexpr std::array<std::uint8_t, 8> arrivals{0, 20, 24, 26, 34, 34, 42, 50};
    large.resize(arrivals.size() * 52);
    for (std::size_t i = 0; i < arrivals.size(); ++i) large[i * 52 + 12] = arrivals[i];
    // At 2x only [12,13] and the second 17 wait, for 2+1 and 2 ns respectively.
    const auto bursts = feed::measure_itch(large, 0, 2, true, false, 1, 0, std::nullopt,
                                           8, 2, true);
    check(bursts.packets == 7 && bursts.max_hold_ns == 2 && bursts.total_hold_ns == 5,
          "Adaptive batching failed to reset after a quiet gap");
}
#endif
} // namespace

int main() {
    try {
        const auto tape = history();
        verify(feed::replay_history(tape));
        invalid_packet_settings(tape);
        const auto timed = feed::measure_itch(tape, 8, 1, false, true);
        check(timed.initial_messages == 7 && timed.timed_messages == 3 && timed.first_ns == 8 &&
              timed.last_ns == 10 && timed.latency_ns.size() == 3, "Incorrect replay boundary");
        verify(timed.result);
#if defined(__linux__) || defined(__APPLE__)
        subscription(tape);
        verify(feed::measure_itch(tape, 8, 1, true, true).result);
        packet_timing(tape);
#else
        return 77;
#endif
    } catch (const std::system_error& error) {
        std::cerr << error.what() << '\n';
#if defined(__linux__) || defined(__APPLE__)
        const int code = error.code().value();
        if (code == EACCES || code == EPERM || code == ENODEV || code == ENETUNREACH ||
            code == ENETDOWN || code == EAFNOSUPPORT)
            return 77;
#endif
        return 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
