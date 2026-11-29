"""NumPy interfaces to the optional C++ accounting and training library."""

import math
from numbers import Real

import numpy as np

from . import _core
from ._core import Accounting, Ledger, build_info

__version__ = _core.__version__
__all__ = ["Accounting", "Ledger", "TrainingWorkspace", "build_info", "hedge_pnl", "hedge_pnl_into"]


def _array(value, dimensions, name, *, writable=False):
    if not isinstance(value, np.ndarray) or value.dtype != np.float64:
        raise TypeError(f"{name} must be a NumPy float64 array")
    if value.ndim != dimensions or not value.flags.c_contiguous or not value.flags.aligned:
        raise ValueError(f"{name} must be aligned, C-contiguous, and {dimensions}-dimensional")
    if writable and not value.flags.writeable:
        raise ValueError(f"{name} must be writable")
    return value


def _inputs(prices, holdings, cost_rate):
    prices = _array(prices, 2, "prices")
    holdings = _array(holdings, 2, "holdings")
    if holdings.shape[1] < 1 or prices.shape != (holdings.shape[0], holdings.shape[1] + 1):
        raise ValueError(
            "prices must have shape (paths, intervals + 1), holdings (paths, intervals)"
        )
    if isinstance(cost_rate, (bool, np.bool_)) or not isinstance(cost_rate, Real):
        raise TypeError("cost_rate must be a real number")
    cost_rate = float(cost_rate)
    if not math.isfinite(cost_rate) or cost_rate < 0:
        raise ValueError("cost_rate must be finite and nonnegative")
    return prices, holdings, cost_rate


class TrainingWorkspace:
    """Reuse float64 scratch space across batches of a fixed shape."""

    def __init__(self, batch_paths, steps, width):
        if any(type(n) is not int or n < 1 for n in (batch_paths, steps, width)):
            raise ValueError("batch_paths, steps, and width must be positive integers")
        self._core = _core._TrainingWorkspace(batch_paths, steps, width)
        self._width = width

    def loss_and_gradient(
        self, parameters, paths, *, strike, normalization, capital, cost_rate, regularization
    ):
        """Return the regularized loss and fresh gradients for w1, b1, w2 and b2.

        Inputs must remain stable during the call. Later calls on the same workspace
        may reuse the scratch space without changing previously returned gradients.
        """
        width = self._width
        loss, packed = self._core.evaluate(
            _array(paths, 2, "paths"),
            _array(parameters["w1"], 2, "w1"),
            _array(parameters["b1"], 1, "b1"),
            _array(parameters["w2"], 1, "w2"),
            _array(parameters["b2"], 1, "b2"),
            strike,
            normalization,
            capital,
            cost_rate,
            regularization,
        )
        return loss, {
            "w2": packed[3 * width : 4 * width],
            "b2": packed[4 * width :],
            "w1": packed[: 2 * width].reshape(2, width),
            "b1": packed[2 * width : 3 * width],
        }


def hedge_pnl(prices, holdings, *, cost_rate):
    """Return NumPy-owned (pnl, costs, turnover) arrays for finite float64 inputs."""
    prices, holdings, cost_rate = _inputs(prices, holdings, cost_rate)
    outputs = tuple(np.empty(prices.shape[0], dtype=np.float64) for _ in range(3))
    _core._hedge_pnl_into(prices, holdings, *outputs, cost_rate)
    return outputs


def hedge_pnl_into(prices, holdings, pnl, costs, turnover, *, cost_rate):
    """Write preallocated outputs. All outputs must be disjoint from other buffers.

    Inputs remain unchanged. Do not mutate any buffer concurrently with this call.
    Discard outputs after an arithmetic error: earlier rows may have been written.
    """
    prices, holdings, cost_rate = _inputs(prices, holdings, cost_rate)
    outputs = tuple(
        _array(value, 1, name, writable=True)
        for value, name in zip((pnl, costs, turnover), ("pnl", "costs", "turnover"), strict=True)
    )
    if any(value.shape != (prices.shape[0],) for value in outputs):
        raise ValueError("Each output must have one element per path")
    _core._hedge_pnl_into(prices, holdings, *outputs, cost_rate)
