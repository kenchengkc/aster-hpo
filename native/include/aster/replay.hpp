#pragma once

#include "aster/accounting.hpp"
#include <cstdint>

namespace aster {

struct Quote {
    std::int64_t timestamp_ns;
    std::int64_t bid_ticks;
    std::int64_t ask_ticks;
};

struct ReplayConfig {
    std::int64_t threshold_ticks = 1;
    std::int64_t delay_ns = 0;
    std::int64_t slippage_ticks = 0;
    double cost_rate = 0;
};

struct ReplayResult {
    Accounting accounting;
    std::uint64_t events;
    std::uint64_t trades;
};

// Single instrument. The caller supplies quotes in timestamp order, including ties.
class Replay {
public:
    explicit Replay(ReplayConfig config = {});
    void on_quote(const Quote& quote);
    ReplayResult finish();

private:
    void fill(const Quote& quote, int target);

    ReplayConfig config_;
    Ledger ledger_;
    Quote previous_{};
    std::uint64_t events_ = 0;
    std::uint64_t trades_ = 0;
    int position_ = 0;
    int pending_ = 0;
    std::int64_t submitted_ns_ = 0;
    bool closed_ = false;
};

} // namespace aster
