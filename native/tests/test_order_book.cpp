#include "aster/order_book.hpp"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>

namespace {
std::atomic<std::size_t> allocations{0};
}

// The book's standard containers use the replaceable scalar allocator.
void* operator new(std::size_t bytes) {
    if (void* p = std::malloc(bytes ? bytes : 1)) {
        allocations.fetch_add(1, std::memory_order_relaxed);
        return p;
    }
    throw std::bad_alloc{};
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {
using namespace aster;
using enum Action;
using enum Side;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void exercise(PriceIndex prices, OrderLayout layout, BookOptions options) {
    auto book = make_order_book(prices, layout, options);
    auto submit = [&](OrderEvent event) { return book->on_event(event); };
    submit({0, limit, 1, sell, 102, 10});
    submit({0, limit, 2, sell, 101, 4});
    submit({0, limit, 3, sell, 101, 3});
    submit({0, limit, 4, buy, 99, 7});

    // Rejected messages must not advance the book clock or change queue priority.
    auto reject = [&](OrderEvent event) {
        try {
            submit(event);
            throw std::runtime_error("accepted malformed event");
        } catch (const std::invalid_argument&) {}
    };
    reject({1, modify, 2, none, 100, 0});
    reject({1, cancel, 3, none, 101, 0});
    reject({1, limit, 1, buy, 101, 12});
    reject({1, modify, 20, none, 104, 2});
    if (options.pool_capacity) reject({1, limit, 5, buy, 100, 1});
    if (options.price_range) reject({1, modify, 2, none, 105, 4});

    auto execution = submit({0, modify, 4, none, 101, 6});
    check(execution.fills.size() == 2 && execution.fills[0].maker_id == 2 &&
          execution.fills[0].quantity == 4 && execution.fills[1].maker_id == 3 &&
          execution.fills[1].quantity == 2, "price-time priority");
    check(!execution.quote, "one-sided book has no quote");
    execution = submit({1, limit, 2, buy, 101, 5});
    check(execution.fills.size() == 1 && execution.fills[0].quantity == 1 &&
          execution.quote && execution.quote->bid_ticks == 101 && execution.quote->ask_ticks == 102,
          "partially executed limit did not rest");
    execution = submit({2, market, 5, sell, 0, 7});
    check(execution.unfilled_market_quantity == 3, "market remainder must expire");
    const auto resting = book->resting();
    check(resting.size() == 1 && resting[0].id == 1 && resting[0].quantity == 10,
          "incorrect final book");
}

void check_allocations(PriceIndex prices, OrderLayout layout, BookOptions options) {
    auto book = make_order_book(prices, layout, options);
    // Count only successful matching operations, excluding construction and snapshots.
    const auto before = allocations.load();
    for (int round = 0; round < 8; ++round) {
        for (int id = 1; id <= 4; ++id)
            book->on_event({round, limit, id, sell, 100 + id, 1});
        book->on_event({round, modify, 4, none, 100, 1});
        book->on_event({round, cancel, 1, none, 0, 0});
        book->on_event({round, limit, 1, sell, 104, 1});

        // The incoming order sweeps a full book, then rests in a freed slot.
        auto result = book->on_event({round, limit, 5, buy, 104, 5});
        check(result.fills.size() == 4 && result.fills.front().maker_id == 4 &&
              result.fills.back().maker_id == 1, "sweep at capacity");
        result = book->on_event({round, market, 6, sell, 0, 2});
        check(result.fills.size() == 1 && result.fills.front().maker_id == 5 &&
              result.unfilled_market_quantity == 1, "crossing remainder did not rest");
    }
    const auto count = allocations.load() - before;
    if (options.pool_capacity) check(count == 0, "pooled matching allocated");
    else check(count > 0, "dynamic control did not detect allocations");
}
} // namespace

int main() {
    try {
        for (auto prices : {PriceIndex::tree, PriceIndex::flat, PriceIndex::dense}) {
            BookOptions options;
            if (prices == PriceIndex::dense) options.price_range = PriceRange{99, 104};
            for (auto layout : {OrderLayout::aos, OrderLayout::soa}) {
                for (auto capacity : {0, 4}) {
                    options.pool_capacity = capacity;
                    exercise(prices, layout, options);
                    check_allocations(prices, layout, options);
                }
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
