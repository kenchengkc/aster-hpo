#include "aster/order_book.hpp"

#include <algorithm>
#include <bit>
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

// A node handle keeps its allocation when extracted. Prebuild nodes with
// the same allocator as the destination, then recycle them on each erase.
template<class Map>
class NodePool {
    std::vector<typename Map::node_type> spare_;

public:
    explicit NodePool(Slot capacity) {
        if (!capacity) return;
        spare_.reserve(capacity);
        Map scratch;
        for (Slot i = 0; i < capacity; ++i)
            spare_.push_back(scratch.extract(scratch.try_emplace(0).first));
    }

    auto insert(Map& map, typename Map::const_iterator hint, Tick key,
                typename Map::mapped_type value) {
        if (!spare_.capacity()) return map.emplace_hint(hint, key, value);
        auto node = std::move(spare_.back());
        spare_.pop_back();
        node.key() = key;
        node.mapped() = value;
        return map.insert(hint, std::move(node));
    }

    void erase(Map& map, Tick key) {
        if (spare_.capacity()) spare_.push_back(map.extract(key));
        else map.erase(key);
    }
};

// All indices put the best price last by using negative keys for asks.
class Tree {
    std::map<Tick, Level> levels_;
    NodePool<decltype(levels_)> nodes_;

public:
    Tree(BookOptions options, Side) : nodes_(options.pool_capacity) {}
    bool empty() const { return levels_.empty(); }
    const auto& best() const { return *levels_.rbegin(); }

    Level& operator[](Tick key) {
        auto it = levels_.lower_bound(key);
        if (it == levels_.end() || it->first != key)
            it = nodes_.insert(levels_, it, key, {});
        return it->second;
    }
    void erase(Tick key) { nodes_.erase(levels_, key); }

    void visit(auto visit_queue) const {
        for (auto it = levels_.rbegin(); it != levels_.rend(); ++it) visit_queue(it->second.first);
    }
};

class Flat {
    std::vector<std::pair<Tick, Level>> levels_;

    auto locate(Tick key) {
        return std::lower_bound(levels_.begin(), levels_.end(), key,
                                [](const auto& level, Tick price) { return level.first < price; });
    }

public:
    Flat(BookOptions options, Side) { levels_.reserve(options.pool_capacity); }
    bool empty() const { return levels_.empty(); }
    const auto& best() const { return levels_.back(); }

    void visit(auto visit_queue) const {
        for (auto it = levels_.rbegin(); it != levels_.rend(); ++it) visit_queue(it->second.first);
    }

    Level& operator[](Tick key) {
        auto it = locate(key);
        if (it == levels_.end() || it->first != key)
            it = levels_.emplace(it, key, Level{});
        return it->second;
    }
    void erase(Tick key) { levels_.erase(locate(key)); }
};

class Dense {
    Tick origin_;
    std::vector<Level> levels_;
    std::vector<std::uint64_t> occupied_;
    Slot best_ = none;

    // Skip whole words when the last order at the current best price leaves.
    Slot previous(Slot word) const {
        for (;;) {
            if (const auto mask = occupied_[word])
                return 64 * word + std::bit_width(mask) - 1;
            if (!word) return none;
            --word;
        }
    }

public:
    Dense(BookOptions options, Side side)
        : origin_(side == Side::buy ? options.price_range->low : -options.price_range->high),
          levels_(options.price_range->high - options.price_range->low + 1),
          occupied_((levels_.size() + 63) / 64) {}

    bool empty() const { return best_ == none; }
    std::pair<Tick, const Level&> best() const {
        return {origin_ + static_cast<Tick>(best_), levels_[best_]};
    }

    Level& operator[](Tick key) {
        const Slot i = key - origin_;
        if (levels_[i].first == none) {
            occupied_[i / 64] |= std::uint64_t{1} << (i % 64);
            if (empty() || i > best_) best_ = i;
        }
        return levels_[i];
    }

    void erase(Tick key) {
        const Slot i = key - origin_;
        occupied_[i / 64] &= ~(std::uint64_t{1} << (i % 64));
        if (best_ == i) best_ = previous(i / 64);
    }

    void visit(auto visit_queue) const {
        if (empty()) return;
        for (Slot word = best_ / 64 + 1; word > 0; --word) {
            auto mask = occupied_[word - 1];
            while (mask) {
                const auto bit = std::bit_width(mask) - 1;
                visit_queue(levels_[(word - 1) * 64 + bit].first);
                mask ^= std::uint64_t{1} << bit;
            }
        }
    }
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
    explicit Rows(Slot capacity) { rows.reserve(capacity); }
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
    explicit Columns(Slot capacity) {
        ids.reserve(capacity);
        keys.reserve(capacity);
        quantities.reserve(capacity);
        previous.reserve(capacity);
        following.reserve(capacity);
    }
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
    const Slot capacity_;
    const PriceRange range_;
    Prices bids_, asks_;
    Orders orders_;
    std::unordered_map<std::int64_t, Slot> live_;
    NodePool<decltype(live_)> ids_;
    Slot free_ = none;
    std::vector<Fill> fills_;
    std::int64_t last_time_ = 0;

    Prices& side(Tick key) { return key > 0 ? bids_ : asks_; }

    void enqueue(std::int64_t id, Tick key, std::int64_t quantity) {
        // A residual after a trade has already freed at least one slot.
        // At capacity only a non-crossing limit can fail, before any mutation.
        if (capacity_ && live_.size() == capacity_)
            throw std::invalid_argument("Order pool capacity exceeded");
        auto& level = side(key)[key];
        Slot slot = free_;
        if (slot == none) slot = orders_.grow();
        else free_ = orders_.next(slot);
        orders_.set(slot, {id, key, quantity, level.last, none});
        if (level.last == none) level.first = slot;
        else orders_.next(level.last) = slot;
        level.last = slot;
        ids_.insert(live_, live_.end(), id, slot);
    }

    void remove(Slot slot, Order order) {
        auto& prices = side(order.key);
        auto& level = prices[order.key];
        if (order.prev == none) level.first = order.next;
        else orders_.next(order.prev) = order.next;
        if (order.next == none) level.last = order.prev;
        else orders_.prev(order.next) = order.prev;
        if (level.first == none) prices.erase(order.key);
        ids_.erase(live_, order.id);
        orders_.next(slot) = free_;
        free_ = slot;
    }

    std::int64_t match(const OrderEvent& event, Side direction) {
        const auto sign = static_cast<Tick>(direction);
        auto& opposite = side(-sign);
        auto remaining = event.quantity;
        while (remaining && !opposite.empty()) {
            const auto& best = opposite.best();
            const Tick price = std::abs(best.first);
            if (event.price_ticks && sign * (price - event.price_ticks) > 0) break;
            const Slot slot = best.second.first;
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
    explicit Book(BookOptions options)
        : capacity_(options.pool_capacity),
          range_(options.price_range.value_or(PriceRange{1, max_price})),
          bids_(options, Side::buy), asks_(options, Side::sell), orders_(capacity_), ids_(capacity_) {
        if (capacity_) {
            live_.reserve(capacity_);
            fills_.reserve(capacity_);
        }
    }

    Execution on_event(const OrderEvent& event) override {
        if (event.timestamp_ns < last_time_)
            throw std::invalid_argument("Timestamps must be nonnegative and nondecreasing");
        if (event.id <= 0) throw std::invalid_argument("Order ID must be positive");
        const auto found = live_.find(event.id);
        const bool valid_price =
            event.price_ticks >= range_.low && event.price_ticks <= range_.high;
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
            quote = Quote{last_time_, bids_.best().first, -asks_.best().first};
        return {fills_, expired, quote};
    }

    std::vector<RestingOrder> resting() const override {
        std::vector<RestingOrder> result;
        result.reserve(live_.size());
        for (const auto* prices : {&bids_, &asks_}) {
            prices->visit([&](Slot slot) {
                while (slot != none) {
                    const auto order = orders_.get(slot);
                    const auto direction = order.key > 0 ? Side::buy : Side::sell;
                    result.push_back({order.id, direction, std::abs(order.key), order.quantity});
                    slot = order.next;
                }
            });
        }
        return result;
    }
};

template<class Prices>
std::unique_ptr<OrderBook> with_layout(OrderLayout layout, BookOptions options) {
    switch (layout) {
    case OrderLayout::aos: return std::make_unique<Book<Prices, Rows>>(options);
    case OrderLayout::soa: return std::make_unique<Book<Prices, Columns>>(options);
    }
    throw std::invalid_argument("Unknown order layout");
}
} // namespace

std::unique_ptr<OrderBook> make_order_book(PriceIndex prices, OrderLayout orders,
                                          BookOptions options) {
    constexpr Slot max_capacity = 1 << 20;
    if (options.pool_capacity > max_capacity)
        throw std::invalid_argument("Order pool capacity exceeds 1048576");
    if ((prices == PriceIndex::dense) != options.price_range.has_value())
        throw std::invalid_argument("price_range is required for dense and invalid otherwise");
    if (options.price_range) {
        const auto [low, high] = *options.price_range;
        if (low < 1 || high > max_price || low > high || high - low >= static_cast<Tick>(max_capacity))
            throw std::invalid_argument("Invalid price range or more than 1048576 ticks");
    }
    switch (prices) {
    case PriceIndex::tree: return with_layout<Tree>(orders, options);
    case PriceIndex::flat: return with_layout<Flat>(orders, options);
    case PriceIndex::dense: return with_layout<Dense>(orders, options);
    }
    throw std::invalid_argument("Unknown price index");
}

} // namespace aster
