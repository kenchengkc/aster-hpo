"""Seeded, bounded order flow for the price-time replay benchmarks."""

from collections import OrderedDict
from itertools import islice
from random import Random

import numpy as np

from .order_book import CANCEL, LIMIT, MARKET, MODIFY


def order_flow(*, levels: int, depth: int, events: int, seed: int) -> tuple[np.ndarray, int]:
    """Return an int64 tape and the number of initial resting orders.

    Each side starts with `depth` orders of 100 units at each of `levels` prices.
    Edit cycles restore this shape. Only the last cycle may be truncated.
    """
    for name, value in (("levels", levels), ("depth", depth), ("events", events), ("seed", seed)):
        if type(value) is not int or value < (0 if name == "seed" else 1):
            raise ValueError(f"invalid {name}")

    per_side = levels * depth
    initial = 2 * per_side
    total = initial + events
    mid = max(100_000, 4 * levels + 1)
    if mid + 4 * levels > 10**12 or (total - 1) * 1000 > 2**63 - 1:
        raise ValueError("order flow exceeds the price or timestamp range")

    # A two-tick reprice can move the midpoint a full tick without merging levels.
    tape = np.empty((total, 6), dtype=np.int64)
    tape[:, 0] = np.arange(total, dtype=np.int64) * 1000
    active = list(range(1, initial + 1))
    prices = []
    best = {}
    for side, start in ((1, 0), (-1, per_side)):
        best[side] = OrderedDict.fromkeys(range(start, start + depth))
        for offset in range(per_side):
            price = mid - side * (2 + 4 * (offset // depth))
            prices.append(price)
            tape[start + offset, 1:] = LIMIT, active[start + offset], side, price, 100

    rng = Random(seed)
    row = initial
    while row < total:
        side = rng.choice((1, -1))
        start = 0 if side == 1 else per_side
        slot = start + rng.randrange(per_side)
        order_id, price = active[slot], prices[slot]
        action = rng.choice(("replace", "resize", "reprice", "trade"))
        touched = [slot]
        if action == "replace":
            batch = [(CANCEL, order_id, 0, 0, 0)]
        elif action == "resize":
            batch = [(MODIFY, order_id, 0, price, rng.randrange(1, 100))]
        elif action == "reprice":
            batch = [(MODIFY, order_id, 0, price + 2 * side, 100)]
        else:
            # Only the front level needs FIFO bookkeeping. With depth one,
            # the second fill trades through to the sole order one level away.
            touched = list(islice(best[side], 2))
            if depth == 1 and levels > 1:
                touched.append(start + 1)
            partial = rng.randrange(1, 100)
            batch = [
                (MARKET, row + 1, -side, 0, partial),
                (LIMIT, row + 2, -side, prices[touched[-1]], 100 * len(touched) - partial),
            ]

        for index in touched:
            if action in ("replace", "trade"):
                active[index] = row + len(batch) + 1
                batch.append((LIMIT, active[index], side, prices[index], 100))
            else:
                batch.append((MODIFY, active[index], 0, prices[index], 100))
            if index in best[side]:
                best[side].move_to_end(index)

        count = min(len(batch), total - row)
        tape[row : row + count, 1:] = batch[:count]
        row += count
    return tape, initial
