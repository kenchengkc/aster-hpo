"""NumPy hedging loss and gradient with reusable training arrays."""

import numpy as np


class TrainingWorkspace:
    """Scratch space for one training run. Each call overwrites the returned gradients."""

    def __init__(self, batch_paths, steps, width):
        if any(type(n) is not int or n < 1 for n in (batch_paths, steps, width)):
            raise ValueError("batch_paths, steps and width must be positive integers")
        self.features = np.empty((batch_paths, steps, 2))
        self.features[:, :, 1] = (steps - np.arange(steps)) / steps
        self.hidden = np.empty((batch_paths, steps, width))
        self.gradient_hidden = np.empty_like(self.hidden)
        self.holdings = np.empty((batch_paths, steps))
        self.nonnegative = np.empty_like(self.holdings, dtype=bool)
        self.price_changes = np.empty_like(self.holdings)
        self.interval_work = np.empty_like(self.holdings)
        self.trades = np.empty((batch_paths, steps + 1))
        self.trade_work = np.empty_like(self.trades)
        self.error = np.empty(batch_paths)
        self.path_work = np.empty(batch_paths)
        self.gradients = {
            "w2": np.empty(width),
            "b2": np.empty(1),
            "w1": np.empty((2, width)),
            "b1": np.empty(width),
        }

    def _forward(self, parameters, paths, strike, normalization):
        moneyness = self.features[:, :, 0]
        np.divide(paths[:, :-1], strike, out=moneyness)
        np.log(moneyness, out=moneyness)
        moneyness /= normalization
        np.matmul(self.features, parameters["w1"], out=self.hidden)
        self.hidden += parameters["b1"]
        np.tanh(self.hidden, out=self.hidden)
        np.matmul(self.hidden, parameters["w2"], out=self.holdings)
        self.holdings += parameters["b2"]

        # The sigmoid numerator is exp(z) for z < 0 and one for z >= 0.
        # Both branches use the denominator 1 + exp(-abs(z)).
        exponent = self.interval_work
        np.greater_equal(self.holdings, 0, out=self.nonnegative)
        np.abs(self.holdings, out=exponent)
        np.negative(exponent, out=exponent)
        np.exp(exponent, out=exponent)
        np.add(1, exponent, out=self.holdings)
        np.copyto(exponent, 1, where=self.nonnegative)
        np.divide(exponent, self.holdings, out=self.holdings)

    def _accounting(self, paths, strike, capital, cost_rate):
        self.trades[:, 0] = self.holdings[:, 0]
        np.subtract(self.holdings[:, 1:], self.holdings[:, :-1], out=self.trades[:, 1:-1])
        np.negative(self.holdings[:, -1], out=self.trades[:, -1])
        np.abs(self.trades, out=self.trade_work)
        self.trade_work *= paths
        np.sum(self.trade_work, axis=1, out=self.path_work)
        self.path_work *= cost_rate

        np.subtract(paths[:, 1:], paths[:, :-1], out=self.price_changes)
        np.multiply(self.holdings, self.price_changes, out=self.interval_work)
        np.sum(self.interval_work, axis=1, out=self.error)
        self.error -= self.path_work
        self.error += capital
        np.subtract(paths[:, -1], strike, out=self.path_work)
        np.maximum(self.path_work, 0, out=self.path_work)
        self.error -= self.path_work

    def loss_and_gradient(
        self, parameters, paths, *, strike, normalization, capital, cost_rate, regularization
    ):
        if paths.shape != self.trades.shape or paths.dtype != np.float64:
            raise ValueError("Expected float64 paths matching the workspace dimensions")
        for name, grad in self.gradients.items():
            if parameters[name].shape != grad.shape or parameters[name].dtype != np.float64:
                raise ValueError(f"Expected float64 {name} matching the workspace dimensions")
        self._forward(parameters, paths, strike, normalization)
        self._accounting(paths, strike, capital, cost_rate)
        np.square(self.error, out=self.path_work)
        loss = float(np.mean(self.path_work))

        # Each holding affects the trades on both sides of its interval.
        gradient_z = self.interval_work
        np.sign(self.trades, out=self.trade_work)
        self.trade_work *= paths
        np.subtract(self.trade_work[:, :-1], self.trade_work[:, 1:], out=gradient_z)
        gradient_z *= cost_rate
        np.subtract(self.price_changes, gradient_z, out=gradient_z)
        np.multiply(2, self.error, out=self.path_work)
        gradient_z *= self.path_work[:, None]
        gradient_z /= len(paths)
        gradient_z *= self.holdings
        np.subtract(1, self.holdings, out=self.price_changes)
        gradient_z *= self.price_changes

        gradients = self.gradients
        np.multiply(self.hidden, gradient_z[:, :, None], out=self.gradient_hidden)
        np.sum(self.gradient_hidden, axis=(0, 1), out=gradients["w2"])
        gradients["b2"][0] = np.sum(gradient_z)
        np.square(self.hidden, out=self.hidden)
        np.subtract(1, self.hidden, out=self.hidden)
        np.multiply(gradient_z[:, :, None], parameters["w2"], out=self.gradient_hidden)
        self.gradient_hidden *= self.hidden
        width = self.hidden.shape[-1]
        np.matmul(
            self.features.reshape(-1, 2).T,
            self.gradient_hidden.reshape(-1, width),
            out=gradients["w1"],
        )
        np.sum(self.gradient_hidden, axis=(0, 1), out=gradients["b1"])
        for name in ("w1", "w2"):
            loss += regularization * float(np.sum(parameters[name] ** 2))
            gradients[name] += 2 * regularization * parameters[name]
        return loss, gradients
