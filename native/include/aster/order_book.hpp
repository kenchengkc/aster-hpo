#pragma once

#include "aster/replay.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace aster {

enum class Action : std::int64_t { limit = 1, market = 2, cancel = 3, modify = 4 };
enum class Side : std::int64_t { sell = -1, none = 0, buy = 1 };
enum class PriceIndex { tree, flat, dense };
enum class OrderLayout { aos, soa };

struct PriceRange {
    std::int64_t low, high;
};

struct BookOptions {
    // Zero grows dynamically. A positive limit counts simultaneous resting orders.
    std::size_t pool_capacity = 0;
    std::optional<PriceRange> price_range; // Required only for a dense ladder.
};

struct OrderEvent {
    std::int64_t timestamp_ns;
    Action action;
    std::int64_t id;
    Side side;
    std::int64_t price_ticks;
    std::int64_t quantity;
};

struct Fill {
    std::int64_t maker_id, taker_id, price_ticks, quantity;
};

struct Execution {
    // Borrowed until the next event. Copy any fills the caller wants to keep.
    std::span<const Fill> fills;
    std::int64_t unfilled_market_quantity;
    std::optional<Quote> quote;
};

struct RestingOrder {
    std::int64_t id;
    Side side;
    std::int64_t price_ticks, quantity;
};

// One instrument, one writer. A timestamp tie is resolved by call order.
class OrderBook {
public:
    virtual ~OrderBook() = default;
    virtual Execution on_event(const OrderEvent& event) = 0;
    // Bids then asks, best price first, oldest order first at a price.
    virtual std::vector<RestingOrder> resting() const = 0;
};

std::unique_ptr<OrderBook> make_order_book(PriceIndex prices = PriceIndex::tree,
                                          OrderLayout orders = OrderLayout::aos,
                                          BookOptions options = {});

} // namespace aster
