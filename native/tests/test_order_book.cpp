#include "aster/order_book.hpp"

#include <iostream>
#include <stdexcept>

namespace {
using namespace aster;
using enum Action;
using enum Side;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void exercise(PriceIndex prices, OrderLayout layout) {
    auto book = make_order_book(prices, layout);
    auto submit = [&](OrderEvent event) { return book->on_event(event); };
    submit({0, limit, 1, sell, 102, 10});
    submit({0, limit, 2, sell, 101, 4});
    submit({0, limit, 3, sell, 101, 3});
    submit({0, limit, 4, buy, 99, 7});

    // Rejected messages must not advance the book clock or change queue priority.
    for (auto event : {OrderEvent{1, modify, 2, none, 100, 0},
                       OrderEvent{1, cancel, 3, none, 101, 0},
                       OrderEvent{1, limit, 1, buy, 101, 12},
                       OrderEvent{1, modify, 20, none, 104, 2}}) {
        try {
            submit(event);
            throw std::runtime_error("accepted malformed event");
        } catch (const std::invalid_argument&) {}
    }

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
} // namespace

int main() {
    try {
        for (auto prices : {aster::PriceIndex::tree, aster::PriceIndex::flat})
            for (auto layout : {aster::OrderLayout::aos, aster::OrderLayout::soa})
                exercise(prices, layout);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
