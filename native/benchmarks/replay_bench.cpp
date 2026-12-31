// Latency starts at scheduled arrival, even when the producer falls behind.
#include "aster/replay.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Samples = std::vector<std::int64_t>;
using Quotes = std::vector<aster::Quote>;

struct Settings {
    std::uint32_t events = 100000;
    std::uint32_t rate = 1000000;
    std::uint32_t burst = 32;
    std::uint32_t capacity = 1024;
    std::uint32_t seed = 17;
    fs::path output;
};

Settings parse(int argc, char** argv) {
    Settings s;
    bool burst_supplied = false;
    for (int i = 1; i < argc; ++i) {
        const std::string flag(argv[i]);
        if (flag == "--help") {
            std::cout << "replay_bench [--events N] [--rate EVENTS_PER_SECOND] [--burst N] "
                         "[--capacity N] [--seed N] [--output NEW_DIRECTORY]\n";
            std::exit(0);
        }
        if (++i == argc) throw std::invalid_argument("missing value for " + flag);
        const std::string value(argv[i]);
        if (flag == "--output") {
            if (value.empty()) throw std::invalid_argument("empty output path");
            s.output = value;
            continue;
        }
        std::uint32_t n;
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, n);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::invalid_argument("expected unsigned integer for " + flag);
        if (flag == "--events") s.events = n;
        else if (flag == "--rate") s.rate = n;
        else if (flag == "--burst") {
            burst_supplied = true;
            s.burst = n;
        } else if (flag == "--capacity") s.capacity = n;
        else if (flag == "--seed") s.seed = n;
        else throw std::invalid_argument("unknown argument " + flag);
    }
    if (s.events < 2 || s.events > 10000000) throw std::invalid_argument("events outside 2..10000000");
    if (!burst_supplied) s.burst = std::min(s.burst, s.events);
    if (s.burst < 2 || s.burst > s.events) throw std::invalid_argument("burst outside 2..events");
    if (!s.rate || s.rate > 1000000000) throw std::invalid_argument("rate outside 1..1000000000");
    if (!s.capacity || s.capacity > 10000000)
        throw std::invalid_argument("capacity outside 1..10000000");
    if (!s.output.empty() && !fs::create_directories(s.output))
        throw std::runtime_error("output directory already exists");
    return s;
}

Quotes generate(const Settings& s, std::uint32_t group) {
    std::mt19937 engine(s.seed);
    Quotes quotes(s.events);
    std::int64_t mid = 10000;
    for (std::int64_t i = 0; i < s.events; ++i) {
        mid = std::max<std::int64_t>(10, mid + static_cast<int>(engine() % 7) - 3);
        const auto due = (i / group * group) * 1000000000LL / s.rate;
        quotes[i] = {due, mid - 1, mid + 1};
    }
    return quotes;
}

std::int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

struct Trial {
    explicit Trial(std::size_t count) : latency(count) {}

    void deliver(std::size_t index, const aster::Quote& quote) {
        replay.on_quote(quote);
        latency[index] = elapsed(start) - quote.timestamp_ns;
    }

    Clock::time_point start;
    aster::Replay replay;
    Samples latency;
    std::size_t max_depth = 0;
    std::size_t blocked = 0;
};

void run_inline(const Quotes& quotes, Trial& trial) {
    trial.start = Clock::now();
    for (std::size_t i = 0; i < quotes.size(); ++i) {
        while (elapsed(trial.start) < quotes[i].timestamp_ns) {}
        trial.deliver(i, quotes[i]);
    }
}

void run_queued(const Quotes& quotes, Trial& trial, std::size_t capacity) {
    std::vector<aster::Quote> ring(capacity);
    alignas(128) std::atomic<std::size_t> published{0};
    alignas(128) std::atomic<std::size_t> consumed{0};
    std::atomic<bool> cancelled{false};
    std::thread producer([&] {
        std::size_t blocked = 0;
        trial.start = Clock::now();
        for (std::size_t i = 0; i < quotes.size(); ++i) {
            while (elapsed(trial.start) < quotes[i].timestamp_ns)
                if (cancelled.load(std::memory_order_relaxed)) return;
            if (i - consumed.load(std::memory_order_acquire) == capacity) {
                ++blocked;
                while (i - consumed.load(std::memory_order_acquire) == capacity)
                    if (cancelled.load(std::memory_order_relaxed)) return;
            }
            ring[i % capacity] = quotes[i];
            // Publish the complete quote, and the clock origin on the first iteration.
            published.store(i + 1, std::memory_order_release);
        }
        trial.blocked = blocked;
    });
    try {
        for (std::size_t i = 0; i < quotes.size(); ++i) {
            std::size_t count;
            do {
                count = published.load(std::memory_order_acquire);
            } while (count == i);
            trial.max_depth = std::max(trial.max_depth, count - i);
            const auto quote = ring[i % capacity];
            // Only return the slot to the producer after copying all its fields.
            consumed.store(i + 1, std::memory_order_release);
            trial.deliver(i, quote);
        }
    } catch (...) {
        cancelled.store(true, std::memory_order_relaxed);
        producer.join();
        throw;
    }
    producer.join();
    if (trial.blocked) trial.max_depth = capacity;
}

void quantiles(std::ostream& out, Samples& values) {
    std::sort(values.begin(), values.end());
    const auto q = [&](double fraction) {
        const double index = fraction * (values.size() - 1);
        const auto lo = static_cast<std::size_t>(index);
        const auto hi = std::min(lo + 1, values.size() - 1);
        return values[lo] + (values[hi] - values[lo]) * (index - lo);
    };
    out << R"({"p50":)" << q(0.5) << R"(,"p95":)" << q(0.95) << R"(,"p99":)" << q(0.99)
        << R"(,"p99.9":)" << q(0.999) << '}';
}

void measure(std::ostream& out, const Settings& s, const Quotes& quotes,
             const aster::ReplayResult& control, const std::string& schedule, bool queued) {
    Trial trial(quotes.size());
    if (queued) run_queued(quotes, trial, s.capacity);
    else run_inline(quotes, trial);

    const auto result = trial.replay.finish();
    const auto& a = result.accounting;
    const auto& b = control.accounting;
    if (result.events != quotes.size() || result.trades != control.trades ||
        a.pnl != b.pnl || a.costs != b.costs || a.turnover != b.turnover)
        throw std::runtime_error("timed replay differs from untimed replay");
    const auto elapsed_ns = quotes.back().timestamp_ns + trial.latency.back();
    if (*std::min_element(trial.latency.begin(), trial.latency.end()) < 0)
        throw std::runtime_error("invalid timing sample");

    const std::string mode = queued ? "spsc" : "inline";
    if (!s.output.empty()) {
        std::ofstream csv;
        csv.exceptions(std::ios::failbit | std::ios::badbit);
        csv.open(s.output / (schedule + "-" + mode + ".csv"));
        csv << "scheduled_ns,latency_ns\n";
        for (std::size_t i = 0; i < quotes.size(); ++i)
            csv << quotes[i].timestamp_ns << ',' << trial.latency[i] << '\n';
        csv.close();
    }
    out << R"({"schedule":)" << std::quoted(schedule) << R"(,"mode":)" << std::quoted(mode)
        << R"(,"max_observed_queue_depth":)" << trial.max_depth << R"(,"blocked_events":)" << trial.blocked
        << R"(,"elapsed_ns":)" << elapsed_ns << R"(,"events_per_second":)";
    if (elapsed_ns == 0) out << "null";
    else out << s.events * 1e9 / elapsed_ns;
    out << R"(,"result":{"events":)" << result.events << R"(,"trades":)" << result.trades
        << R"(,"pnl":)" << a.pnl << R"(,"costs":)" << a.costs << R"(,"turnover":)" << a.turnover
        << R"(},"latency_ns":)";
    quantiles(out, trial.latency);
    out << '}';
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto s = parse(argc, argv);
        Samples clock_samples(4096);
        for (auto& sample : clock_samples) sample = elapsed(Clock::now());

        std::ostringstream out;
        out << std::setprecision(17) << R"({"schema_version":1,"settings":{"events":)" << s.events
            << R"(,"rate":)" << s.rate << R"(,"burst":)" << s.burst << R"(,"capacity":)" << s.capacity
            << R"(,"seed":)" << s.seed << R"(},"compiler":)" << std::quoted(__VERSION__)
#ifdef ASTER_BUILD_TYPE
            << R"(,"build_type":)" << std::quoted(ASTER_BUILD_TYPE)
#endif
#ifdef ASTER_BUILD_FLAGS
            << R"(,"build_flags":)" << std::quoted(ASTER_BUILD_FLAGS)
#endif
            << R"(,"quantile_method":"linear interpolation at (n-1)*q","timer_overhead_ns":)";
        quantiles(out, clock_samples);
        out << R"(,"cases":[)";
        for (const auto group : {1U, s.burst}) {
            const auto quotes = generate(s, group);
            aster::Replay reference;
            for (const auto& quote : quotes) reference.on_quote(quote);
            const auto control = reference.finish();
            for (const bool queued : {false, true}) {
                if (queued || group != 1) out << ',';
                measure(out, s, quotes, control, group == 1 ? "steady" : "burst", queued);
            }
        }
        out << "]}\n";
        if (!s.output.empty()) {
            std::ofstream file;
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file.open(s.output / "report.json");
            file << out.str();
            file.close();
        }
        std::cout << out.str();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "replay_bench: " << e.what() << '\n';
        return 1;
    }
}
