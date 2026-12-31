#include "aster/cpu_counters.hpp"
#include "aster/order_book.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string_view.h>
#include <chrono>
#include <stdexcept>
#include <string_view>

namespace nb = nanobind;
namespace {
using namespace aster;
using Events = nb::ndarray<nb::numpy, const std::int64_t, nb::shape<-1, 6>,
                           nb::c_contig, nb::device::cpu>;
using Buffer = std::vector<std::int64_t>;
using Bounds = std::optional<std::pair<std::int64_t, std::int64_t>>;
using Clock = std::chrono::steady_clock;

std::unique_ptr<OrderBook> create(const Events& tape, std::string_view prices, std::string_view layout,
                                  std::size_t capacity, Bounds bounds) {
    if (!tape.shape(0) || reinterpret_cast<std::uintptr_t>(tape.data()) % alignof(std::int64_t))
        throw std::invalid_argument("Expected a nonempty aligned order tape");
    PriceIndex index;
    if (prices == "tree") index = PriceIndex::tree;
    else if (prices == "flat") index = PriceIndex::flat;
    else if (prices == "dense") index = PriceIndex::dense;
    else throw std::invalid_argument("price_index must be tree, flat or dense");
    OrderLayout orders;
    if (layout == "aos") orders = OrderLayout::aos;
    else if (layout == "soa") orders = OrderLayout::soa;
    else throw std::invalid_argument("order_layout must be aos or soa");
    BookOptions options;
    options.pool_capacity = capacity;
    if (bounds) options.price_range = PriceRange{bounds->first, bounds->second};
    return make_order_book(index, orders, options);
}

OrderEvent event_at(const std::int64_t* data, std::size_t i) {
    const auto* row = data + 6 * i;
    return {row[0], static_cast<Action>(row[1]), row[2], static_cast<Side>(row[3]), row[4], row[5]};
}

nb::ndarray<nb::numpy, std::int64_t> array(Buffer&& values, std::size_t columns) {
    auto buffer = std::make_unique<Buffer>(std::move(values));
    if (buffer->empty()) buffer->reserve(1);
    nb::capsule owner(buffer.get(), [](void* p) noexcept { delete static_cast<Buffer*>(p); });
    auto* storage = buffer.release();
    return {storage->data(), {storage->size() / columns, columns}, owner};
}

nb::dict replay_orders(Events tape, std::string_view prices, std::string_view layout,
                       std::size_t capacity, Bounds bounds) {
    Buffer fills, resting, quotes, unfilled;
    const auto n = tape.shape(0);
    const auto* data = tape.data();
    {
        nb::gil_scoped_release release;
        auto book = create(tape, prices, layout, capacity, bounds);
        for (std::size_t i = 0; i < n; ++i) {
            const auto event = event_at(data, i);
            const auto result = book->on_event(event);
            const auto index = static_cast<std::int64_t>(i);
            for (const auto& f : result.fills)
                fills.insert(fills.end(), {index, f.maker_id, f.taker_id, f.price_ticks, f.quantity});
            if (result.unfilled_market_quantity)
                unfilled.insert(unfilled.end(), {index, event.id, result.unfilled_market_quantity});
            if (const auto& q = result.quote)
                quotes.insert(quotes.end(), {q->timestamp_ns, q->bid_ticks, q->ask_ticks});
        }
        for (const auto& order : book->resting())
            resting.insert(resting.end(), {order.id, static_cast<std::int64_t>(order.side),
                                           order.price_ticks, order.quantity});
    }
    nb::dict result;
    result["fills"] = array(std::move(fills), 5);
    result["resting"] = array(std::move(resting), 4);
    result["quotes"] = array(std::move(quotes), 3);
    result["unfilled"] = array(std::move(unfilled), 3);
    return result;
}

std::int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

// Throughput and individual service times use separate passes over the same tape.
nb::dict measure(Events tape, std::string_view prices, std::string_view layout,
                 std::size_t initial, bool sample, std::size_t capacity, Bounds bounds) {
    const auto n = tape.shape(0);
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
        auto book = create(tape, prices, layout, capacity, bounds);
        const auto apply = [&](std::size_t i) {
            const auto result = book->on_event(event_at(data, i));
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
    module.def("_replay_orders", &replay_orders, nb::arg("events").noconvert(),
               nb::arg("price_index"), nb::arg("order_layout"),
               nb::arg("pool_capacity") = 0, nb::arg("price_range") = nb::none());
    module.def("_measure_orders", &measure, nb::arg("events").noconvert(), nb::arg("price_index"),
               nb::arg("order_layout"), nb::arg("initial"), nb::arg("sample"),
               nb::arg("pool_capacity") = 0, nb::arg("price_range") = nb::none());
}
