"""NumPy interfaces to the C++ market replay, accounting and training library."""

import math
from numbers import Integral, Real

import numpy as np

from . import _core
from ._core import Accounting, Ledger, allowed_cpus, build_info

__version__ = _core.__version__
__all__ = [
    "Accounting",
    "Ledger",
    "TrainingWorkspace",
    "allowed_cpus",
    "build_info",
    "hedge_pnl",
    "hedge_pnl_into",
    "replay",
    "replay_orders",
    "replay_instruments",
    "replay_itch",
    "receive_itch",
]


def replay_itch(path):
    """Map an uncompressed, length-prefixed Nasdaq ITCH 5.0 file read-only.

    Include the stock directory and complete order history. Keep the file
    unchanged until the call returns. Quotes use ns since midnight and price
    units of $0.0001. Returned arrays own storage independent of the mapping.
    """
    return _core._replay_itch(np.memmap(path, dtype=np.uint8, mode="r"))


def receive_itch(
    group, port, interface, *, session, packet_limit, timeout_ms=3000, batch_size=1, recovery=None
):
    """Join IPv4 multicast for one MoldUDP64 session starting at sequence 1.

    Supply a ten-character ASCII session (str or bytes) and numeric IPv4 addresses.
    Stop at packet_limit or end of session. On Linux, batch_size can reach 64.
    Set recovery to a unicast (IPv4 address, port) pair to request missing
    messages. Unresolved gaps and timeouts raise. Only multicast packets count
    against packet_limit, including duplicates and control packets.
    """
    if isinstance(session, bytes):
        session = session.decode("ascii")
    if not isinstance(session, str) or not session.isascii():
        raise ValueError("Expected an ASCII session ID")
    return _core._receive_itch(
        group, port, interface, session, packet_limit, timeout_ms, batch_size, recovery
    )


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


def replay(quotes, *, threshold_ticks=1, delay_ns=0, slippage_ticks=0, cost_rate=0.0):
    """Replay (time_ns, bid_ticks, ask_ticks) rows. Keep the tape stable until return."""
    if not isinstance(quotes, np.ndarray) or quotes.dtype != np.int64:
        raise TypeError("quotes must be a NumPy int64 array")
    if quotes.ndim != 2 or quotes.shape[1] != 3 or not len(quotes):
        raise ValueError("quotes must have shape (n, 3) with at least one row")
    if not quotes.flags.aligned or not quotes.flags.c_contiguous:
        raise ValueError("quotes must be aligned and C-contiguous")
    settings = threshold_ticks, delay_ns, slippage_ticks
    if any(isinstance(n, bool) or not isinstance(n, Integral) for n in settings):
        raise TypeError("threshold_ticks, delay_ns and slippage_ticks must be integers")
    if isinstance(cost_rate, bool) or not isinstance(cost_rate, Real):
        raise TypeError("cost_rate must be a real number")
    return _core._replay(
        quotes, int(threshold_ticks), int(delay_ns), int(slippage_ticks), float(cost_rate)
    )


def _order_input(events, columns, pool_capacity, price_range):
    if not isinstance(events, np.ndarray) or events.dtype != np.int64:
        raise TypeError("events must be a NumPy int64 array")
    if events.ndim != 2 or events.shape[1] != columns or not len(events):
        raise ValueError(f"events must have shape (n, {columns}) with at least one row")
    if not events.flags.aligned or not events.flags.c_contiguous:
        raise ValueError("events must be aligned and C-contiguous")
    if isinstance(pool_capacity, bool) or not isinstance(pool_capacity, Integral):
        raise TypeError("pool_capacity must be an integer")
    if pool_capacity < 0:
        raise ValueError("pool_capacity must be nonnegative")
    if price_range is not None:
        if not isinstance(price_range, tuple) or len(price_range) != 2:
            raise TypeError("price_range must be a (low, high) tuple")
        if any(isinstance(p, bool) or not isinstance(p, Integral) for p in price_range):
            raise TypeError("price_range must contain integer ticks")
        price_range = tuple(map(int, price_range))
    return int(pool_capacity), price_range


def replay_orders(
    events, *, price_index="tree", order_layout="aos", pool_capacity=0, price_range=None
):
    """Match int64 (time_ns, action, id, side, price_ticks, quantity) rows in order.

    Actions 1, 2, 3 and 4 submit a limit, submit a market order, cancel and modify.
    A positive pool_capacity caps the number of simultaneous resting orders.
    The dense price index requires an inclusive price_range=(low, high) in ticks.
    The input may be memory-mapped. Keep it stable until the call returns.
    """
    capacity, bounds = _order_input(events, 6, pool_capacity, price_range)
    return _core._replay_orders(events, price_index, order_layout, capacity, bounds)


def replay_instruments(
    events,
    *,
    instruments,
    workers=0,
    queue_capacity=1024,
    cpus=(),
    price_index="tree",
    order_layout="aos",
    pool_capacity=0,
    price_range=None,
):
    """Replay rows with an instrument ID followed by the six replay_orders fields.

    Return one result per instrument, in ID order. Indices in fills and unfilled
    refer to the instrument's own rows. Set workers=0 to run inline. On Linux,
    cpus can specify the dispatcher CPU followed by one distinct CPU per worker.
    Keep the input unchanged during the call.
    """
    capacity, bounds = _order_input(events, 7, pool_capacity, price_range)
    cpus = tuple(cpus)
    values = (instruments, workers, queue_capacity, *cpus)
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
        raise TypeError(
            "Instrument count, worker count, queue capacity and CPU IDs must be integers"
        )
    if instruments < 1 or workers < 0 or queue_capacity < 1:
        raise ValueError("Expected positive instrument and queue sizes and nonnegative workers")
    run = _core._replay_instruments(
        events,
        instruments=int(instruments),
        workers=int(workers),
        queue_capacity=int(queue_capacity),
        cpus=list(map(int, cpus)),
        price_index=price_index,
        order_layout=order_layout,
        pool_capacity=capacity,
        price_range=bounds,
    )
    return run["instruments"]
