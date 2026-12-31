#include "aster/instruments.hpp"
#include "aster/affinity.hpp"
#include "aster/spsc_queue.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <stdexcept>
#include <thread>

namespace aster {

void OrderTrace::record(std::int64_t index, const OrderEvent& event, const Execution& result) {
    for (const auto& f : result.fills)
        fills.insert(fills.end(), {index, f.maker_id, f.taker_id, f.price_ticks, f.quantity});
    if (result.unfilled_market_quantity)
        unfilled.insert(unfilled.end(), {index, event.id, result.unfilled_market_quantity});
    if (const auto& q = result.quote)
        quotes.insert(quotes.end(), {q->timestamp_ns, q->bid_ticks, q->ask_ticks});
}

namespace {
using Clock = std::chrono::steady_clock;
using Tape = std::span<const InstrumentEvent>;

std::int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

struct alignas(cache_line_size) Instrument {
    std::unique_ptr<OrderBook> book;
    Replay replay;
    bool has_quote = false;
    InstrumentResult result;

    void apply(const OrderEvent& event, bool capture) {
        const auto execution = book->on_event(event);
        if (execution.quote) {
            replay.on_quote(*execution.quote);
            has_quote = true;
        }
        if (capture) result.trace.record(result.events, event, execution);
        ++result.events;
        result.fill_count += execution.fills.size();
    }
};

struct alignas(cache_line_size) Lane {
    SpscQueue<std::size_t> queue;
    const std::size_t count;
    std::vector<std::int64_t> samples;
    std::int64_t duration = 0;
    std::exception_ptr error;

    Lane(std::size_t capacity, std::size_t events, bool paced)
        : queue(capacity), count(events) {
        if (paced) samples.resize(count);
    }
};

void validate(Tape tape, const InstrumentConfig& c) {
    if (!c.instruments || c.instruments > tape.size() || c.initial >= tape.size())
        throw std::invalid_argument("Invalid instrument count or empty replay");
    if (c.workers > c.instruments || !c.queue_capacity)
        throw std::invalid_argument("Invalid worker count or queue capacity");
    if (!c.burst || c.rate > 1'000'000'000 ||
        (c.rate && tape.size() - c.initial > 9'000'000'000ULL))
        throw std::invalid_argument("Invalid arrival schedule");
    if (!c.cpus.empty()) {
        if (c.cpus.size() != c.workers + 1)
            throw std::invalid_argument("Specify one CPU for the dispatcher and each worker");
        auto sorted = c.cpus;
        std::sort(sorted.begin(), sorted.end());
        if (sorted.front() < 0 || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            throw std::invalid_argument("CPU IDs must be nonnegative and distinct");
    }
    for (const auto& event : tape)
        if (event.instrument >= c.instruments)
            throw std::invalid_argument("Instrument index outside configured range");
}

class Session {
    Tape tape_;
    const InstrumentConfig& config_;
    std::vector<Instrument> books_;
    std::vector<std::int64_t> due_;
    Clock::time_point start_;
    std::atomic<bool> cancelled_{false};
    std::atomic<bool> started_{false};
    std::atomic<std::size_t> ready_{0};

    int cpu(std::size_t i) const { return config_.cpus.empty() ? -1 : config_.cpus[i]; }

    void apply(const InstrumentEvent& event) {
        books_[event.instrument].apply(event.order, config_.capture);
    }

    void consume(Lane& lane, std::size_t id) {
        try {
            ScopedAffinity pin(cpu(id + 1));
            ready_.fetch_add(1, std::memory_order_release);
            while (!started_.load(std::memory_order_acquire)) {
                if (cancelled_.load(std::memory_order_relaxed)) return;
                std::this_thread::yield();
            }
            for (std::size_t j = 0; j < lane.count; ++j) {
                std::size_t index;
                while (!lane.queue.try_pop(index))
                    if (cancelled_.load(std::memory_order_relaxed)) return;
                apply(tape_[index]);
                if (!due_.empty()) lane.samples[j] = elapsed(start_) - due_[index];
            }
            if (lane.count) lane.duration = elapsed(start_);
        } catch (...) {
            lane.error = std::current_exception();
            cancelled_.store(true, std::memory_order_relaxed);
        }
    }

    void dispatch(const std::vector<std::unique_ptr<Lane>>& lanes, InstrumentRun& run) {
        // Pin only after spawning. Linux children inherit the caller's current CPU mask.
        ScopedAffinity pin(cpu(0));
        while (ready_.load(std::memory_order_acquire) != lanes.size()) {
            if (cancelled_.load(std::memory_order_relaxed)) return;
            std::this_thread::yield();
        }
        start_ = Clock::now();
        started_.store(true, std::memory_order_release);
        for (std::size_t i = 0; i < tape_.size(); ++i) {
            if (cancelled_.load(std::memory_order_relaxed)) return;
            if (!due_.empty())
                while (elapsed(start_) < due_[i])
                    if (cancelled_.load(std::memory_order_relaxed)) return;
            auto& queue = lanes[tape_[i].instrument % lanes.size()]->queue;
            if (!queue.try_push(i)) {
                ++run.blocked_events;
                while (!queue.try_push(i))
                    if (cancelled_.load(std::memory_order_relaxed)) return;
            }
        }
    }

    void queued(InstrumentRun& run) {
        // Counts make completion independent of queue capacity and sentinel messages.
        std::vector<std::size_t> counts(config_.workers);
        for (const auto& event : tape_) ++counts[event.instrument % counts.size()];
        std::vector<std::unique_ptr<Lane>> lanes;
        for (const auto n : counts) {
            const auto capacity = std::min(config_.queue_capacity, std::max<std::size_t>(1, n));
            lanes.push_back(std::make_unique<Lane>(capacity, n, !due_.empty()));
        }
        std::vector<std::thread> threads;
        threads.reserve(lanes.size());
        try {
            for (std::size_t i = 0; i < lanes.size(); ++i)
                threads.emplace_back([&, i] { consume(*lanes[i], i); });
            dispatch(lanes, run);
        } catch (...) {
            cancelled_.store(true, std::memory_order_relaxed);
            for (auto& thread : threads) thread.join();
            throw;
        }
        for (auto& thread : threads) thread.join();
        for (const auto& lane : lanes) {
            if (lane->error) std::rethrow_exception(lane->error);
            run.elapsed_ns = std::max(run.elapsed_ns, lane->duration);
        }
        if (due_.empty()) return;
        // Workers write private buffers to avoid sharing cache lines between samples.
        std::fill(counts.begin(), counts.end(), 0);
        for (std::size_t i = 0; i < tape_.size(); ++i) {
            const auto worker = tape_[i].instrument % counts.size();
            run.latency_ns[i] = lanes[worker]->samples[counts[worker]++];
        }
    }

    void inline_loop(InstrumentRun& run) {
        ScopedAffinity pin(cpu(0));
        start_ = Clock::now();
        if (due_.empty()) {
            for (const auto& event : tape_) apply(event);
        } else {
            for (std::size_t i = 0; i < tape_.size(); ++i) {
                while (elapsed(start_) < due_[i]) {}
                apply(tape_[i]);
                run.latency_ns[i] = elapsed(start_) - due_[i];
            }
        }
        run.elapsed_ns = elapsed(start_);
    }

public:
    Session(Tape tape, const InstrumentConfig& c)
        : tape_(tape.subspan(c.initial)), config_(c), books_(c.instruments) {
        for (auto& state : books_) state.book = make_order_book(c.prices, c.layout, c.book);
        for (const auto& event : tape.first(c.initial)) apply(event);
        if (c.rate) {
            due_.resize(tape_.size());
            for (std::size_t i = 0; i < tape_.size(); ++i)
                due_[i] = (i / c.burst * c.burst) * 1'000'000'000ULL / c.rate;
        }
    }

    InstrumentRun run() {
        InstrumentRun result;
        result.latency_ns.resize(due_.size());
        if (config_.workers) queued(result);
        else inline_loop(result);
        result.instruments.reserve(books_.size());
        for (auto& state : books_) {
            if (state.has_quote) state.result.policy = state.replay.finish();
            state.result.resting = state.book->resting();
            result.instruments.push_back(std::move(state.result));
        }
        return result;
    }
};
} // namespace

InstrumentRun replay_instruments(Tape tape, const InstrumentConfig& config) {
    validate(tape, config);
    return Session(tape, config).run();
}

} // namespace aster
