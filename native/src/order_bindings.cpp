#include "aster/affinity.hpp"
#include "aster/cpu_counters.hpp"
#include "aster/instruments.hpp"
#include "aster/order_book.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>
#include <chrono>
#include <stdexcept>
#include <string_view>

namespace nb = nanobind;
namespace {
using namespace aster;
using Events = nb::ndarray<nb::numpy, const std::int64_t, nb::shape<-1, 6>,
                           nb::c_contig, nb::device::cpu>;
using MultiEvents = nb::ndarray<nb::numpy, const std::int64_t, nb::shape<-1, 7>,
                                nb::c_contig, nb::device::cpu>;
using Buffer = std::vector<std::int64_t>;
using Bounds = std::optional<std::pair<std::int64_t, std::int64_t>>;
using Clock = std::chrono::steady_clock;

void validate(const auto& tape) {
    if (!tape.shape(0) || reinterpret_cast<std::uintptr_t>(tape.data()) % alignof(std::int64_t))
        throw std::invalid_argument("Expected a nonempty aligned order tape");
}

PriceIndex price_index(std::string_view prices) {
    if (prices == "tree") return PriceIndex::tree;
    if (prices == "flat") return PriceIndex::flat;
    if (prices == "dense") return PriceIndex::dense;
    throw std::invalid_argument("price_index must be tree, flat or dense");
}

OrderLayout order_layout(std::string_view layout) {
    if (layout == "aos") return OrderLayout::aos;
    if (layout == "soa") return OrderLayout::soa;
    throw std::invalid_argument("order_layout must be aos or soa");
}

BookOptions book_options(std::size_t capacity, Bounds bounds) {
    BookOptions options;
    options.pool_capacity = capacity;
    if (bounds) options.price_range = PriceRange{bounds->first, bounds->second};
    return options;
}

OrderEvent event_at(const std::int64_t* row) {
    return {row[0], static_cast<Action>(row[1]), row[2], static_cast<Side>(row[3]), row[4], row[5]};
}

nb::ndarray<nb::numpy, std::int64_t> array(Buffer&& values, std::size_t columns) {
    auto buffer = std::make_unique<Buffer>(std::move(values));
    if (buffer->empty()) buffer->reserve(1);
    nb::capsule owner(buffer.get(), [](void* p) noexcept { delete static_cast<Buffer*>(p); });
    auto* storage = buffer.release();
    return {storage->data(), {storage->size() / columns, columns}, owner};
}

nb::dict output(OrderTrace&& trace, const std::vector<RestingOrder>& orders, bool capture) {
    Buffer resting;
    resting.reserve(orders.size() * 4);
    for (const auto& order : orders)
        resting.insert(resting.end(), {order.id, static_cast<std::int64_t>(order.side),
                                       order.price_ticks, order.quantity});
    nb::dict result;
    result["resting"] = array(std::move(resting), 4);
    if (capture) {
        result["fills"] = array(std::move(trace.fills), 5);
        result["quotes"] = array(std::move(trace.quotes), 3);
        result["unfilled"] = array(std::move(trace.unfilled), 3);
    }
    return result;
}

nb::dict replay_orders(Events tape, std::string_view prices, std::string_view layout,
                       std::size_t capacity, Bounds bounds) {
    validate(tape);
    OrderTrace trace;
    std::vector<RestingOrder> resting;
    const auto n = tape.shape(0);
    const auto* data = tape.data();
    {
        nb::gil_scoped_release release;
        auto book = make_order_book(price_index(prices), order_layout(layout),
                                    book_options(capacity, bounds));
        for (std::size_t i = 0; i < n; ++i) {
            const auto event = event_at(data + 6 * i);
            trace.record(i, event, book->on_event(event));
        }
        resting = book->resting();
    }
    return output(std::move(trace), resting, true);
}

nb::dict multi(MultiEvents tape, std::size_t instruments, std::size_t workers,
               std::size_t queue_capacity, std::vector<int> cpus, std::string_view prices,
               std::string_view layout, std::size_t capacity, Bounds bounds,
               std::size_t initial, std::uint32_t rate, std::uint32_t burst, bool capture) {
    validate(tape);
    InstrumentConfig config{instruments, workers, queue_capacity, std::move(cpus),
                            price_index(prices), order_layout(layout), book_options(capacity, bounds),
                            capture, initial, rate, burst};
    InstrumentRun run;
    const auto* row = tape.data();
    const auto n = tape.shape(0);
    {
        nb::gil_scoped_release release;
        std::vector<InstrumentEvent> input;
        input.reserve(n);
        for (std::size_t i = 0; i < n; ++i, row += 7)
            input.push_back({static_cast<std::size_t>(row[0]), event_at(row + 1)});
        run = replay_instruments(input, config);
    }
    nb::list results;
    for (auto& instrument : run.instruments) {
        auto out = output(std::move(instrument.trace), instrument.resting, capture);
        out["events"] = instrument.events;
        out["fill_count"] = instrument.fill_count;
        if (const auto& p = instrument.policy) {
            nb::dict policy;
            policy["events"] = p->events;
            policy["trades"] = p->trades;
            policy["pnl"] = p->accounting.pnl;
            policy["costs"] = p->accounting.costs;
            policy["turnover"] = p->accounting.turnover;
            out["policy"] = policy;
        } else {
            out["policy"] = nb::none();
        }
        results.append(out);
    }
    nb::dict result;
    result["instruments"] = results;
    result["elapsed_ns"] = run.elapsed_ns;
    result["blocked_events"] = run.blocked_events;
    result["latency_ns"] = array(std::move(run.latency_ns), 1);
    return result;
}

std::int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

// Throughput and individual service times use separate passes over the same tape.
nb::dict measure(Events tape, std::string_view prices, std::string_view layout,
                 std::size_t initial, bool sample, std::size_t capacity, Bounds bounds) {
    const auto n = tape.shape(0);
    validate(tape);
    if (initial >= n) throw std::invalid_argument("No events after initialization");
    const auto* data = tape.data();
    Buffer latency(sample ? n - initial : 0);
    Replay replay;
    std::size_t fills = 0;
    std::int64_t setup, duration;
    CpuReading reading;
    {
        nb::gil_scoped_release release;
        const auto setup_start = Clock::now();
        auto book = make_order_book(price_index(prices), order_layout(layout),
                                    book_options(capacity, bounds));
        const auto apply = [&](std::size_t i) {
            const auto result = book->on_event(event_at(data + 6 * i));
            fills += result.fills.size();
            if (result.quote) replay.on_quote(*result.quote);
        };
        for (std::size_t i = 0; i < initial; ++i) apply(i);
        setup = elapsed(setup_start);
        CpuCounters counters;
        if (!sample) counters.start();
        const auto start = Clock::now();
        if (sample) {
            for (std::size_t i = initial; i < n; ++i) {
                const auto before = Clock::now();
                apply(i);
                latency[i - initial] = elapsed(before);
            }
        } else {
            for (std::size_t i = initial; i < n; ++i) apply(i);
        }
        duration = elapsed(start);
        if (!sample) reading = counters.stop();
    }
    const auto policy = replay.finish();
    nb::dict result;
    if (!sample) {
        nb::dict cpu;
        cpu["source"] = reading.source;
        cpu["status"] = reading.status;
        cpu["cycles"] = reading.cycles;
        cpu["instructions"] = reading.instructions;
        cpu["cache_misses"] = reading.cache_misses;
        cpu["branch_misses"] = reading.branch_misses;
        result["cpu"] = cpu;
    }
    result["setup_ns"] = setup;
    result["elapsed_ns"] = duration;
    result["latency_ns"] = array(std::move(latency), 1);
    result["fills"] = fills;
    result["quotes"] = policy.events;
    result["trades"] = policy.trades;
    result["pnl"] = policy.accounting.pnl;
    result["turnover"] = policy.accounting.turnover;
    return result;
}
} // namespace

void bind_order_book(nb::module_& module) {
    module.def("allowed_cpus", &aster::allowed_cpus);
    module.def("_replay_instruments", &multi, nb::arg("events").noconvert(), nb::kw_only(),
               nb::arg("instruments"), nb::arg("workers"), nb::arg("queue_capacity"),
               nb::arg("cpus"), nb::arg("price_index"), nb::arg("order_layout"),
               nb::arg("pool_capacity"), nb::arg("price_range").none(),
               nb::arg("initial") = 0, nb::arg("rate") = 0, nb::arg("burst") = 1,
               nb::arg("capture") = true);
    module.def("_replay_orders", &replay_orders, nb::arg("events").noconvert(),
               nb::arg("price_index"), nb::arg("order_layout"),
               nb::arg("pool_capacity") = 0, nb::arg("price_range") = nb::none());
    module.def("_measure_orders", &measure, nb::arg("events").noconvert(), nb::arg("price_index"),
               nb::arg("order_layout"), nb::arg("initial"), nb::arg("sample"),
               nb::arg("pool_capacity") = 0, nb::arg("price_range") = nb::none());
}
