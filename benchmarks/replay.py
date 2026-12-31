"""Scalar reference for replaying one instrument in timestamp and input order."""

import math
from numbers import Integral, Real

import numpy as np


def _integer(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if not low <= int(value) <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return int(value)


def reference_replay(quotes, *, threshold_ticks=1, delay_ns=0, slippage_ticks=0, cost_rate=0.0):
    """Cross the spread on midpoint changes and settle the final position in ticks.

    Each row contains timestamp in nanoseconds, bid ticks, and ask ticks. A pending
    order blocks new signals until its fill. Integer cash flows provide a check on
    the native ledger's mark-to-market calculation.
    """
    if not isinstance(quotes, np.ndarray) or quotes.dtype != np.int64:
        raise TypeError("quotes must be a NumPy int64 array")
    if quotes.ndim != 2 or quotes.shape[1] != 3 or len(quotes) == 0:
        raise ValueError("quotes must have shape (n, 3) with at least one row")
    if not quotes.flags.aligned or not quotes.flags.c_contiguous:
        raise ValueError("quotes must be aligned and C-contiguous")
    threshold = _integer(threshold_ticks, "threshold_ticks", 1, 10**12)
    delay = _integer(delay_ns, "delay_ns", 0, 2**63 - 1)
    slip = _integer(slippage_ticks, "slippage_ticks", 0, 10**12)
    if isinstance(cost_rate, bool) or not isinstance(cost_rate, Real):
        raise TypeError("cost_rate must be a real number")
    rate = float(cost_rate)
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("cost_rate must be finite and nonnegative")

    position = cash = turnover = trades = 0

    def fill(target, bid, ask):
        nonlocal position, cash, turnover, trades
        quantity = target - position
        price = ask + slip if quantity > 0 else bid - slip
        cash -= quantity * price
        turnover += abs(quantity) * price
        if turnover > 2**53:
            raise OverflowError("Replay turnover exceeds the exact tick range")
        trades += 1
        position = target

    pending = None
    last_time = 0
    last_mid = None
    for quote in quotes:
        timestamp, bid, ask = map(int, quote)
        if timestamp < last_time:
            raise ValueError("timestamps must be nonnegative and nondecreasing")
        if not slip < bid <= ask <= 10**12:
            raise ValueError("expected slippage < bid <= ask <= 10**12")
        if pending is not None and timestamp >= pending[0]:
            fill(pending[1], bid, ask)
            pending = None

        mid = bid + ask  # Doubled midpoint keeps half ticks exact.
        if pending is None and last_mid is not None and abs(mid - last_mid) >= 2 * threshold:
            target = 1 if mid > last_mid else -1
            if target != position:
                if delay:
                    pending = (timestamp + delay, target)
                else:
                    fill(target, bid, ask)
        last_time, last_mid = timestamp, mid

    if position:
        fill(0, bid, ask)
    costs = rate * turnover
    pnl = cash - costs
    if not math.isfinite(pnl):
        raise OverflowError("nonfinite replay result")
    return dict(events=len(quotes), trades=trades, pnl=pnl, costs=costs, turnover=turnover)
