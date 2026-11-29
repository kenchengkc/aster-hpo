#pragma once

#include <cstddef>
#include <mutex>
#include <span>
#include <vector>

namespace aster {

struct HedgeWeights {
    std::span<const double> w1, b1, w2, b2;
};

struct LossSettings {
    double strike, normalization, capital, cost_rate, regularization;
};

// Float64 loss and backpropagation for the two-feature hedge policy. Scratch is
// bounded to a tile of paths and is reused across all batches of this shape.
class TrainingWorkspace {
public:
    TrainingWorkspace(std::size_t paths, std::size_t steps, std::size_t width);
    std::size_t paths() const { return paths_; }
    std::size_t steps() const { return steps_; }
    std::size_t width() const { return width_; }
    std::size_t gradient_size() const { return 4 * width_ + 1; }

    // Gradients are packed as w1 (two rows), b1, w2, b2. The caller owns the
    // output and must keep it separate from all inputs.
    double loss_and_gradient(std::span<const double> prices, HedgeWeights weights,
                             LossSettings settings, std::span<double> gradient);

private:
    std::size_t paths_, steps_, width_, tile_;
    std::vector<double> remaining_, moneyness_, hidden_, holdings_, exponentials_;
    std::vector<double> pnl_, costs_, turnover_;
    std::mutex mutex_;
};

} // namespace aster
