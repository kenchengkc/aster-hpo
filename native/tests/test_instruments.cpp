#include "aster/affinity.hpp"
#include "aster/instruments.hpp"

#include <iostream>
#include <stdexcept>

namespace {
using namespace aster;
using enum Action;
using enum Side;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Instruments 0 and 4 share a worker with four lanes. Lane 3 stays empty.
// All books may independently use order ID 1, even at the same timestamp.
const std::vector<InstrumentEvent> tape{
    {0, {0, limit, 1, buy, 99, 5}},
    {1, {0, limit, 1, buy, 99, 2}},
    {2, {0, limit, 1, sell, 111, 3}},
    {4, {0, limit, 1, buy, 99, 2}},
    {0, {0, limit, 2, sell, 101, 2}},
    {4, {0, limit, 2, sell, 101, 3}},
    {0, {0, limit, 3, sell, 101, 4}},
    {1, {0, market, 2, sell, 0, 5}},
    {0, {0, market, 4, buy, 0, 3}},
    {4, {1, modify, 1, none, 101, 1}},
    {0, {1, modify, 1, none, 97, 5}},
    {0, {1, limit, 2, buy, 97, 1}},
    {0, {1, cancel, 1, none, 0, 0}},
};

void compare(const InstrumentRun& run, const InstrumentRun& control, bool capture) {
    check(run.instruments.size() == control.instruments.size(), "lost instrument");
    for (std::size_t i = 0; i < run.instruments.size(); ++i) {
        const auto& a = run.instruments[i];
        const auto& b = control.instruments[i];
        check(a.events == b.events && a.fill_count == b.fill_count, "event or fill count");
        const OrderTrace empty;
        const auto& trace = capture ? b.trace : empty;
        check(a.trace.quotes == trace.quotes && a.trace.fills == trace.fills &&
              a.trace.unfilled == trace.unfilled, "execution trace");
        check(a.resting.size() == b.resting.size(), "resting order count");
        for (std::size_t j = 0; j < a.resting.size(); ++j) {
            const auto& x = a.resting[j];
            const auto& y = b.resting[j];
            check(x.id == y.id && x.side == y.side && x.price_ticks == y.price_ticks &&
                  x.quantity == y.quantity, "resting order priority or size");
        }
        check(a.policy.has_value() == b.policy.has_value(), "missing or unexpected policy");
        if (a.policy) {
            const auto& x = *a.policy;
            const auto& y = *b.policy;
            check(x.events == y.events && x.trades == y.trades &&
                  x.accounting.pnl == y.accounting.pnl && x.accounting.costs == y.accounting.costs &&
                  x.accounting.turnover == y.accounting.turnover, "policy totals");
        }
    }
}

void compare_schedules() {
    InstrumentConfig config{};
    config.instruments = 5;
    config.queue_capacity = 1;
    const auto control = replay_instruments(tape, config);
    const auto& books = control.instruments;
    check(books[0].trace.fills == std::vector<std::int64_t>{3, 2, 4, 101, 2, 3, 3, 4, 101, 1},
          "timestamp ties or instrument-local event indices");
    check(books[0].policy && books[0].policy->trades == 2, "expected sale and close");
    check(books[1].trace.unfilled == std::vector<std::int64_t>{1, 2, 3}, "market remainder");
    check(!books[2].policy && books[3].events == 0, "one-sided or unused instrument");

    config.initial = 4;
    config.prices = PriceIndex::dense;
    config.book = {3, PriceRange{97, 111}};
    for (auto workers : {0, 1, 2, 4}) {
        config.workers = workers;
        config.capture = true;
        config.rate = 0;
        const auto fast = replay_instruments(tape, config);
        compare(fast, control, true);
        check(fast.latency_ns.empty(), "unexpected samples in unpaced run");

        config.capture = false;
        config.rate = 100000;
        config.burst = 3;
        const auto paced = replay_instruments(tape, config);
        compare(paced, control, false);
        check(paced.latency_ns.size() == tape.size() - config.initial, "incorrect sample count");
        std::vector<std::int64_t> previous(config.instruments);
        for (std::size_t i = 0; i < paced.latency_ns.size(); ++i) {
            auto& last = previous[tape[config.initial + i].instrument];
            const auto completion = static_cast<std::int64_t>(i / 3) * 30000 + paced.latency_ns[i];
            check(paced.latency_ns[i] >= 0 && completion >= last && completion <= paced.elapsed_ns,
                  "invalid scheduled latency or sample order");
            last = completion;
        }
    }
}

void reject(std::span<const InstrumentEvent> input, const InstrumentConfig& config) {
    try {
        replay_instruments(input, config);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid input rejection");
}

void validate_and_cancel() {
    InstrumentConfig c{};
    c.instruments = 4;
    reject(tape, c); // The tape also uses instrument 4.
    c.instruments = 5;
    c.workers = 6;
    reject(tape, c);
    c.workers = 1;
    c.queue_capacity = 0;
    reject(tape, c);
    c.queue_capacity = 1;
    c.initial = tape.size();
    reject(tape, c);
    c.initial = 0;
    c.burst = 0;
    reject(tape, c);
    c.burst = 1;
    c.cpus = {0, 0};
    reject(tape, c);
    c.cpus = {0};
    reject(tape, c);

    // Worker 0 rejects an unknown ID. Its full queue must not strand the
    // dispatcher, and worker 1 cannot wait forever for its final message.
    std::vector<InstrumentEvent> bad(4096, tape[0]);
    bad.front() = {0, {0, cancel, 1, none, 0, 0}};
    bad.back() = tape[1];
    c.cpus.clear();
    c.workers = 2;
    reject(bad, c);

    const auto allowed = allowed_cpus();
    if (allowed.size() >= 2) {
        c.workers = 0;
        const auto control = replay_instruments(tape, c);
        c.workers = 1;
        c.cpus = {allowed.front(), allowed.back()};
        compare(replay_instruments(tape, c), control, true);
        check(allowed_cpus() == allowed, "dispatcher affinity leaked after replay");
        reject(bad, c);
        check(allowed_cpus() == allowed, "dispatcher affinity leaked after worker error");
    }
}
} // namespace

int main() {
    try {
        compare_schedules();
        validate_and_cancel();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
