#include "aster/training.hpp"
#include "aster/accounting.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifdef ASTER_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace aster {
namespace {

std::size_t elements(std::size_t a, std::size_t b) {
    if (!a || !b) throw std::invalid_argument("Training dimensions must be positive");
    if (b > std::vector<double>().max_size() / a)
        throw std::length_error("Training dimensions exceed the buffer size limit");
    return a * b;
}

enum class Function { logarithm, tangent, exponential };

template <Function function>
void transform(double* data, std::size_t n) {
#ifdef ASTER_USE_ACCELERATE
    // vForce accepts a signed 32-bit count and supports in-place evaluation.
    while (n) {
        int count = static_cast<int>(std::min<std::size_t>(n, std::numeric_limits<int>::max()));
        if constexpr (function == Function::logarithm) vvlog(data, data, &count);
        if constexpr (function == Function::tangent) vvtanh(data, data, &count);
        if constexpr (function == Function::exponential) vvexp(data, data, &count);
        data += count;
        n -= count;
    }
#else
    for (std::size_t i = 0; i < n; ++i) {
        if constexpr (function == Function::logarithm) data[i] = std::log(data[i]);
        if constexpr (function == Function::tangent) data[i] = std::tanh(data[i]);
        if constexpr (function == Function::exponential) data[i] = std::exp(data[i]);
    }
#endif
}

double sign(double value) { return (value > 0) - (value < 0); }

} // namespace

TrainingWorkspace::TrainingWorkspace(std::size_t paths, std::size_t steps, std::size_t width)
    : paths_(paths), steps_(steps), width_(width), tile_(std::min<std::size_t>(paths, 32)) {
    // Validate each product before allocating even the first buffer.
    if (steps == std::numeric_limits<std::size_t>::max())
        throw std::length_error("Training step count overflows");
    elements(paths, steps + 1);
    const auto cells = elements(tile_, steps);
    const auto activations = elements(cells, width);
    elements(4, width);
    remaining_.resize(steps);
    for (std::size_t t = 0; t < steps; ++t)
        remaining_[t] = static_cast<double>(steps - t) / static_cast<double>(steps);
    moneyness_.resize(cells);
    hidden_.resize(activations);
    holdings_.resize(cells);
    exponentials_.resize(cells);
    pnl_.resize(tile_);
    costs_.resize(tile_);
    turnover_.resize(tile_);
}

double TrainingWorkspace::loss_and_gradient(std::span<const double> prices, HedgeWeights w,
                                            LossSettings s, std::span<double> gradient) {
    if (prices.size() != paths_ * (steps_ + 1) || w.w1.size() != 2 * width_ ||
        w.b1.size() != width_ || w.w2.size() != width_ || w.b2.size() != 1 ||
        gradient.size() != gradient_size())
        throw std::invalid_argument("Training array sizes do not match the workspace");
    if (!std::isfinite(s.strike) || s.strike <= 0 || !std::isfinite(s.normalization) ||
        s.normalization <= 0 || !std::isfinite(s.capital) || !std::isfinite(s.cost_rate) ||
        s.cost_rate < 0 || !std::isfinite(s.regularization) || s.regularization < 0)
        throw std::invalid_argument("Invalid training market or regularization");
    for (const auto weights : {w.w1, w.b1, w.w2, w.b2})
        for (double value : weights)
            if (!std::isfinite(value)) throw std::invalid_argument("Weights must be finite");

    // Calls can arrive on multiple Python threads after releasing the GIL.
    std::lock_guard lock(mutex_);
    std::fill(gradient.begin(), gradient.end(), 0.0);
    auto gw1 = gradient.first(2 * width_);
    auto gb1 = gradient.subspan(2 * width_, width_);
    auto gw2 = gradient.subspan(3 * width_, width_);
    double& gb2 = gradient.back();
    double squared_errors = 0;

    for (std::size_t start = 0; start < paths_; start += tile_) {
        const auto rows = std::min(tile_, paths_ - start);
        const auto cells = rows * steps_;
        const auto tile_prices = prices.subspan(start * (steps_ + 1), rows * (steps_ + 1));
        for (std::size_t p = 0; p < rows; ++p) {
            const auto row = tile_prices.subspan(p * (steps_ + 1), steps_ + 1);
            if (!std::isfinite(row.back())) throw std::invalid_argument("Prices must be finite");
            for (std::size_t t = 0; t < steps_; ++t) {
                if (!std::isfinite(row[t]) || row[t] <= 0)
                    throw std::invalid_argument("Prices used in log moneyness must be finite and positive");
                moneyness_[p * steps_ + t] = row[t] / s.strike;
            }
        }
        transform<Function::logarithm>(moneyness_.data(), cells);
        for (std::size_t i = 0; i < cells; ++i) {
            const double x = moneyness_[i] /= s.normalization;
            const double tau = remaining_[i % steps_];
            for (std::size_t j = 0; j < width_; ++j)
                hidden_[i * width_ + j] = (x * w.w1[j] + tau * w.w1[width_ + j]) + w.b1[j];
        }
        transform<Function::tangent>(hidden_.data(), cells * width_);
        for (std::size_t i = 0; i < cells; ++i) {
            double dot = 0;
            for (std::size_t j = 0; j < width_; ++j) dot += hidden_[i * width_ + j] * w.w2[j];
            const double z = dot + w.b2[0];
            holdings_[i] = z;
            exponentials_[i] = -std::abs(z);
        }
        transform<Function::exponential>(exponentials_.data(), cells);
        for (std::size_t i = 0; i < cells; ++i) {
            const double e = exponentials_[i];
            holdings_[i] = (holdings_[i] >= 0 ? 1.0 : e) / (1.0 + e);
        }

        hedge_pnl_unchecked(tile_prices, {holdings_.data(), cells}, rows, steps_,
                            s.cost_rate, pnl_, costs_, turnover_);
        for (std::size_t p = 0; p < rows; ++p) {
            const auto row = tile_prices.subspan(p * (steps_ + 1), steps_ + 1);
            const double error = s.capital + pnl_[p] - std::max(row.back() - s.strike, 0.0);
            squared_errors += error * error;
            double previous = 0;
            for (std::size_t t = 0; t < steps_; ++t) {
                const auto i = p * steps_ + t;
                const double h = holdings_[i];
                const double next = t + 1 == steps_ ? 0.0 : holdings_[i + 1];
                const double cost_derivative = s.cost_rate *
                    (row[t] * sign(h - previous) - row[t + 1] * sign(next - h));
                const double dh = 2 * error * ((row[t + 1] - row[t]) - cost_derivative) / paths_;
                const double dz = dh * h * (1 - h);
                gb2 += dz;
                for (std::size_t j = 0; j < width_; ++j) {
                    const double a = hidden_[i * width_ + j];
                    const double da = dz * w.w2[j] * (1 - a * a);
                    gw2[j] += a * dz;
                    gb1[j] += da;
                    gw1[j] += moneyness_[i] * da;
                    gw1[width_ + j] += remaining_[t] * da;
                }
                previous = h;
            }
        }
    }
    double loss = squared_errors / paths_;
    auto penalize = [&](std::span<const double> weights, std::span<double> gradients) {
        double squares = 0;
        for (std::size_t j = 0; j < weights.size(); ++j) {
            squares += weights[j] * weights[j];
            gradients[j] += 2 * s.regularization * weights[j];
        }
        loss += s.regularization * squares;
    };
    penalize(w.w1, gw1);
    penalize(w.w2, gw2);
    if (!std::isfinite(loss) || !std::all_of(gradient.begin(), gradient.end(),
                                             [](double x) { return std::isfinite(x); }))
        throw std::overflow_error("Training produced a nonfinite loss or gradient");
    return loss;
}

} // namespace aster
