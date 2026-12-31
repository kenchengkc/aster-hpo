"""Single-instrument price-time reference for checking native order replays."""

from dataclasses import dataclass

import numpy as np

LIMIT, MARKET, CANCEL, MODIFY = 1, 2, 3, 4


@dataclass
class _Order:
    side: int
    price: int
    remaining: int


def reference_book(events):
    """Replay (time_ns, action, id, side, price_ticks, quantity) rows in input order.

    A single dictionary preserves arrival order. Sorting the opposite side for
    each incoming order avoids the native engine's price levels and FIFO links.
    """
    if not isinstance(events, np.ndarray) or events.dtype != np.int64:
        raise TypeError("events must be a NumPy int64 array")
    if events.ndim != 2 or events.shape[1] != 6 or not len(events):
        raise ValueError("events must have shape (n, 6) with at least one row")
    if not events.flags.c_contiguous or not events.flags.aligned:
        raise ValueError("events must be aligned and C-contiguous")

    live = {}
    fills, quotes, unfilled = [], [], []

    def match(index, taker, side, price, quantity):
        opposite = [(i, order) for i, order in live.items() if order.side != side]
        for maker, order in sorted(opposite, key=lambda item: side * item[1].price):
            if price and side * (order.price - price) > 0:
                break
            size = min(quantity, order.remaining)
            fills.append((index, maker, taker, order.price, size))
            quantity -= size
            order.remaining -= size
            if not order.remaining:
                del live[maker]
            if not quantity:
                return
        if price:
            live[taker] = _Order(side, price, quantity)
        else:
            unfilled.append((index, taker, quantity))

    last_time = 0
    for index, row in enumerate(events):
        time, action, order_id, side, price, quantity = map(int, row)
        if time < last_time:
            raise ValueError("timestamps must be nonnegative and nondecreasing")
        last_time = time
        if order_id <= 0:
            raise ValueError("order ID must be positive")
        if action in (LIMIT, MARKET):
            if order_id in live or side not in (1, -1) or quantity <= 0:
                raise ValueError("invalid new order")
            if action == LIMIT and not 0 < price <= 10**12:
                raise ValueError("invalid limit price")
            if action == MARKET and price:
                raise ValueError("market orders must have a zero price")
            match(index, order_id, side, price, quantity)
        elif action == CANCEL:
            if order_id not in live or side or price or quantity:
                raise ValueError("invalid cancellation")
            del live[order_id]
        elif action == MODIFY:
            if order_id not in live or side or not 0 < price <= 10**12 or quantity <= 0:
                raise ValueError("invalid amendment")
            order = live[order_id]
            if order.price == price and quantity <= order.remaining:
                order.remaining = quantity
            else:
                del live[order_id]
                match(index, order_id, order.side, price, quantity)
        else:
            raise ValueError("unknown action")

        bid = max((o.price for o in live.values() if o.side == 1), default=None)
        ask = min((o.price for o in live.values() if o.side == -1), default=None)
        if bid is not None and ask is not None:
            quotes.append((time, bid, ask))

    resting = [(i, o.side, o.price, o.remaining) for i, o in live.items()]
    resting.sort(key=lambda row: (-row[1], -row[1] * row[2]))
    return {
        "fills": np.asarray(fills, dtype=np.int64).reshape(-1, 5),
        "resting": np.asarray(resting, dtype=np.int64).reshape(-1, 4),
        "quotes": np.asarray(quotes, dtype=np.int64).reshape(-1, 3),
        "unfilled": np.asarray(unfilled, dtype=np.int64).reshape(-1, 3),
    }
