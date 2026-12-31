#include "aster/replay.hpp"

#include <cstdlib>
#include <stdexcept>

namespace aster {
namespace {
constexpr std::int64_t max_ticks = 1'000'000'000'000;
}

Replay::Replay(ReplayConfig config) : config_(config), ledger_(0.0, config.cost_rate) {
    if (config.threshold_ticks < 1 || config.threshold_ticks > max_ticks)
        throw std::invalid_argument("threshold_ticks must be between 1 and 10^12");
    if (config.delay_ns < 0)
        throw std::invalid_argument("delay_ns must be nonnegative");
    if (config.slippage_ticks < 0 || config.slippage_ticks > max_ticks)
        throw std::invalid_argument("slippage_ticks must be between 0 and 10^12");
}

void Replay::fill(const Quote& quote, int target) {
    const auto price = target > position_ ? quote.ask_ticks + config_.slippage_ticks
                                          : quote.bid_ticks - config_.slippage_ticks;
    const auto quantity = target - position_;
    // Beyond 2^53 the float64 ledger can no longer distinguish consecutive ticks.
    if (ledger_.result().turnover > (1LL << 53) - std::abs(quantity) * price)
        throw std::overflow_error("Replay turnover exceeds the exact tick range");
    ledger_.update(static_cast<double>(price), target);
    position_ = target;
    ++trades_;
}

void Replay::on_quote(const Quote& quote) {
    if (closed_) throw std::logic_error("Replay already finished");
    if (quote.timestamp_ns < previous_.timestamp_ns)
        throw std::invalid_argument("Timestamps must be nonnegative and nondecreasing");
    if (quote.bid_ticks <= config_.slippage_ticks || quote.ask_ticks < quote.bid_ticks ||
        quote.ask_ticks > max_ticks)
        throw std::invalid_argument("Expected slippage < bid <= ask <= 10^12");

    if (pending_ && quote.timestamp_ns - submitted_ns_ >= config_.delay_ns) {
        fill(quote, pending_);
        pending_ = 0;
    }
    if (events_ && !pending_) {
        // Compare doubled midpoints so a half-tick never gets rounded up.
        const auto change = quote.bid_ticks + quote.ask_ticks -
                            (previous_.bid_ticks + previous_.ask_ticks);
        if (std::abs(change) >= 2 * config_.threshold_ticks) {
            const int target = change > 0 ? 1 : -1;
            if (target != position_) {
                if (config_.delay_ns == 0) {
                    fill(quote, target);
                } else {
                    pending_ = target;
                    submitted_ns_ = quote.timestamp_ns;
                }
            }
        }
    }
    previous_ = quote;
    ++events_;
}

ReplayResult Replay::finish() {
    if (!events_) throw std::invalid_argument("Replay requires at least one quote");
    if (closed_) throw std::logic_error("Replay already finished");
    if (position_) fill(previous_, 0);
    closed_ = true;
    return {ledger_.result(), events_, trades_};
}

} // namespace aster
