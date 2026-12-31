#include "aster/order_book.hpp"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace aster {
namespace {
using Tick = std::int64_t;
using Slot = std::size_t;
constexpr Slot none = static_cast<Slot>(-1);
constexpr Tick max_price = 1'000'000'000'000;

struct Level {
    Slot first = none, last = none;
};

// Both indices store the best price last. Use negative keys for asks.
using Tree = std::map<Tick, Level>;

class Flat {
    std::vector<std::pair<Tick, Level>> levels_;

    auto locate(Tick key) {
        return std::lower_bound(levels_.begin(), levels_.end(), key,
                                [](const auto& level, Tick price) { return level.first < price; });
    }

public:
    bool empty() const { return levels_.empty(); }
    auto rbegin() const { return levels_.rbegin(); }
    auto rend() const { return levels_.rend(); }

    Level& operator[](Tick key) {
        auto it = locate(key);
        if (it == levels_.end() || it->first != key)
            it = levels_.emplace(it, key, Level{});
        return it->second;
    }
    void erase(Tick key) { levels_.erase(locate(key)); }
};

// Links and the ID index store slot numbers, so growing a vector never moves a link.
struct Order {
    std::int64_t id;
    Tick key;
    std::int64_t quantity;
    Slot prev, next;
};

struct Rows {
    std::vector<Order> rows;
    Slot grow() {
        rows.emplace_back();
        return rows.size() - 1;
    }
    Order get(Slot i) const { return rows[i]; }
    void set(Slot i, Order value) { rows[i] = value; }
    Slot& prev(Slot i) { return rows[i].prev; }
    Slot& next(Slot i) { return rows[i].next; }
    std::int64_t& quantity(Slot i) { return rows[i].quantity; }
};

struct Columns {
    std::vector<std::int64_t> ids, keys, quantities;
    std::vector<Slot> previous, following;
    Slot grow() {
        ids.emplace_back();
        keys.emplace_back();
        quantities.emplace_back();
        previous.emplace_back();
        following.emplace_back();
        return ids.size() - 1;
    }
    Order get(Slot i) const { return {ids[i], keys[i], quantities[i], previous[i], following[i]}; }
    void set(Slot i, Order value) {
        ids[i] = value.id;
        keys[i] = value.key;
        quantities[i] = value.quantity;
        previous[i] = value.prev;
        following[i] = value.next;
    }
    Slot& prev(Slot i) { return previous[i]; }
    Slot& next(Slot i) { return following[i]; }
    std::int64_t& quantity(Slot i) { return quantities[i]; }
};

template<class Prices, class Orders>
class Book final : public OrderBook {
    Prices bids_, asks_;
    Orders orders_;
    std::unordered_map<std::int64_t, Slot> live_;
    Slot free_ = none;
    std::vector<Fill> fills_;
    std::int64_t last_time_ = 0;

    Prices& side(Tick key) { return key > 0 ? bids_ : asks_; }

    void enqueue(std::int64_t id, Tick key, std::int64_t quantity) {
        auto& level = side(key)[key];
        Slot slot = free_;
        if (slot == none) slot = orders_.grow();
        else free_ = orders_.next(slot);
        orders_.set(slot, {id, key, quantity, level.last, none});
        if (level.last == none) level.first = slot;
        else orders_.next(level.last) = slot;
        level.last = slot;
        live_.emplace(id, slot);
    }

    void remove(Slot slot, Order order) {
        auto& prices = side(order.key);
        auto& level = prices[order.key];
        if (order.prev == none) level.first = order.next;
        else orders_.next(order.prev) = order.next;
        if (order.next == none) level.last = order.prev;
        else orders_.prev(order.next) = order.prev;
        if (level.first == none) prices.erase(order.key);
        live_.erase(order.id);
        orders_.next(slot) = free_;
        free_ = slot;
    }

    std::int64_t match(const OrderEvent& event, Side direction) {
        const auto sign = static_cast<Tick>(direction);
        auto& opposite = side(-sign);
        auto remaining = event.quantity;
        while (remaining && !opposite.empty()) {
            const auto best = opposite.rbegin();
            const Tick price = std::abs(best->first);
            if (event.price_ticks && sign * (price - event.price_ticks) > 0) break;
            const Slot slot = best->second.first;
            const Order maker = orders_.get(slot);
            const auto filled = std::min(remaining, maker.quantity);
            fills_.push_back({maker.id, event.id, price, filled});
            remaining -= filled;
            if (filled == maker.quantity) remove(slot, maker);
            else orders_.quantity(slot) -= filled;
        }
        if (event.action == Action::market) return remaining;
        if (remaining) enqueue(event.id, sign * event.price_ticks, remaining);
        return 0;
    }

public:
    Execution on_event(const OrderEvent& event) override {
        if (event.timestamp_ns < last_time_)
            throw std::invalid_argument("Timestamps must be nonnegative and nondecreasing");
        if (event.id <= 0) throw std::invalid_argument("Order ID must be positive");
        const auto found = live_.find(event.id);
        const bool valid_price = event.price_ticks > 0 && event.price_ticks <= max_price;
        fills_.clear();
        std::int64_t expired = 0;
        switch (event.action) {
        case Action::limit:
        case Action::market:
            if (found != live_.end()) throw std::invalid_argument("Duplicate live order ID");
            if ((event.side != Side::buy && event.side != Side::sell) || event.quantity <= 0)
                throw std::invalid_argument("Invalid side or quantity");
            if (event.action == Action::limit ? !valid_price : event.price_ticks != 0)
                throw std::invalid_argument("Invalid order price");
            expired = match(event, event.side);
            break;
        case Action::cancel:
        case Action::modify: {
            if (found == live_.end()) throw std::invalid_argument("Unknown order ID");
            if (event.side != Side::none) throw std::invalid_argument("Expected zero side");
            const Slot slot = found->second;
            const auto order = orders_.get(slot);
            if (event.action == Action::cancel) {
                if (event.price_ticks || event.quantity)
                    throw std::invalid_argument("Cancellation needs zero price and quantity");
                remove(slot, order);
            } else {
                if (!valid_price || event.quantity <= 0)
                    throw std::invalid_argument("Invalid replacement price or quantity");
                if (event.price_ticks == std::abs(order.key) && event.quantity <= order.quantity) {
                    orders_.quantity(slot) = event.quantity;
                } else {
                    remove(slot, order);
                    match(event, order.key > 0 ? Side::buy : Side::sell);
                }
            }
            break;
        }
        default:
            throw std::invalid_argument("Unknown order action");
        }
        last_time_ = event.timestamp_ns;
        std::optional<Quote> quote;
        if (!bids_.empty() && !asks_.empty())
            quote = Quote{last_time_, bids_.rbegin()->first, -asks_.rbegin()->first};
        return {fills_, expired, quote};
    }

    std::vector<RestingOrder> resting() const override {
        std::vector<RestingOrder> result;
        result.reserve(live_.size());
        for (const auto* prices : {&bids_, &asks_}) {
            for (auto it = prices->rbegin(); it != prices->rend(); ++it) {
                Slot slot = it->second.first;
                while (slot != none) {
                    const auto order = orders_.get(slot);
                    const auto direction = order.key > 0 ? Side::buy : Side::sell;
                    result.push_back({order.id, direction, std::abs(order.key), order.quantity});
                    slot = order.next;
                }
            }
        }
        return result;
    }
};

template<class Prices>
std::unique_ptr<OrderBook> with_layout(OrderLayout layout) {
    switch (layout) {
    case OrderLayout::aos: return std::make_unique<Book<Prices, Rows>>();
    case OrderLayout::soa: return std::make_unique<Book<Prices, Columns>>();
    }
    throw std::invalid_argument("Unknown order layout");
}
} // namespace

std::unique_ptr<OrderBook> make_order_book(PriceIndex prices, OrderLayout orders) {
    switch (prices) {
    case PriceIndex::tree: return with_layout<Tree>(orders);
    case PriceIndex::flat: return with_layout<Flat>(orders);
    }
    throw std::invalid_argument("Unknown price index");
}

} // namespace aster
