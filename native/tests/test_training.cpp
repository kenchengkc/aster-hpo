#include "aster/training.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void close(double actual, double expected) {
    if (std::abs(actual - expected) > 1e-12 || !std::isfinite(actual))
        throw std::runtime_error("Unexpected training value");
}
}

int main() {
    try {
        // Constant holdings of 0.5. The two identical positions have zero
        // transaction-cost subgradient between them; the last trade liquidates.
        aster::TrainingWorkspace workspace(1, 2, 1);
        std::array<double, 3> prices{1.0, 1.1, 1.2};
        std::array<double, 2> w1{0, 0};
        std::array<double, 1> zero{0};
        aster::HedgeWeights weights{w1, zero, zero, zero};
        std::array<double, 5> grad{};
        const aster::LossSettings s{1, 0.2, 0.1, 0.01, 0};
        const double loss = workspace.loss_and_gradient(prices, weights, s, grad);
        // Net trading gain 0.1 - 0.011. Cash plus gain, less payoff 0.2.
        close(loss, 0.011 * 0.011);
        for (std::size_t i = 0; i < 4; ++i) close(grad[i], 0);
        close(grad.back(), 2 * (-0.011) * (0.2 - 0.022) * 0.25);

        // An invalid batch must not poison the scratch buffers for a later call.
        prices[0] = 0;
        bool invalid = false;
        try { workspace.loss_and_gradient(prices, weights, s, grad); }
        catch (const std::invalid_argument&) { invalid = true; }
        if (!invalid) throw std::runtime_error("Accepted invalid training price");
        prices[0] = 1;
        close(workspace.loss_and_gradient(prices, weights, s, grad), loss);

        // Last partial tile, reusing the same workspace for all 257 rows.
        aster::TrainingWorkspace many(257, 2, 1);
        std::vector<double> batch;
        for (int i = 0; i < 257; ++i) batch.insert(batch.end(), prices.begin(), prices.end());
        std::array<double, 5> batch_grad{};
        close(many.loss_and_gradient(batch, weights, s, batch_grad), loss);
        for (std::size_t i = 0; i < grad.size(); ++i) close(batch_grad[i], grad[i]);

        bool overflow = false;
        try { aster::TrainingWorkspace enormous(8, std::numeric_limits<std::size_t>::max(), 1); }
        catch (const std::length_error&) { overflow = true; }
        if (!overflow) throw std::runtime_error("Accepted overflowing dimensions");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
