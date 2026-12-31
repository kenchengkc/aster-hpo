#pragma once

#include "aster/order_book.hpp"

namespace aster {

struct InstrumentEvent {
    std::size_t instrument;
    OrderEvent order;
};

struct InstrumentConfig {
    std::size_t instruments = 0;
    std::size_t workers = 0; // Inline when zero, otherwise one dispatcher plus workers.
    std::size_t queue_capacity = 1024;
    std::vector<int> cpus; // Optional dispatcher CPU followed by one CPU per worker.
    PriceIndex prices = PriceIndex::tree;
    OrderLayout layout = OrderLayout::aos;
    BookOptions book;
    bool capture = true;
    std::size_t initial = 0; // Prefix applied before starting the measurement.
    std::uint32_t rate = 0; // Zero runs unpaced without per-event clock reads.
    std::uint32_t burst = 1;
};

// Row-major buffers in the replay_orders format. Event indices are instrument-local.
struct OrderTrace {
    std::vector<std::int64_t> fills, unfilled, quotes;
    void record(std::int64_t index, const OrderEvent& event, const Execution& result);
};

struct InstrumentResult {
    std::size_t events = 0;
    std::size_t fill_count = 0;
    std::optional<ReplayResult> policy;
    std::vector<RestingOrder> resting;
    OrderTrace trace;
};

struct InstrumentRun {
    std::vector<InstrumentResult> instruments;
    std::vector<std::int64_t> latency_ns; // In input order, excluding the prefix.
    std::int64_t elapsed_ns = 0;
    std::size_t blocked_events = 0;
};

InstrumentRun replay_instruments(std::span<const InstrumentEvent> tape,
                                 const InstrumentConfig& config);

} // namespace aster
