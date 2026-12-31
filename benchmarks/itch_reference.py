"""Independent scalar reconstruction of displayed Nasdaq TotalView-ITCH 5.0 orders."""

import mmap
import struct
from collections import Counter

import numpy as np

from .replay import reference_replay


class _Book:
    def __init__(self, symbol):
        self.symbol = symbol
        self.orders = {}
        self.bids = {}
        self.asks = {}
        self.quotes = []
        self.executions = 0
        self.executed_shares = 0

    def add(self, ref, levels, price, shares):
        if ref in self.orders:
            raise ValueError(f"Duplicate live order {ref}")
        self.orders[ref] = levels, price, shares
        levels[price] = levels.get(price, 0) + shares

    def update(self, kind, frame, timestamp):
        if kind in "AF":
            ref, side, shares, _, price = struct.unpack_from(">QcI8sI", frame, 11)
            self.add(ref, self.bids if side == b"B" else self.asks, price, shares)
        else:
            (ref,) = struct.unpack_from(">Q", frame, 11)
            levels, price, remaining = self.orders[ref]
            if kind in "ECX":
                # C carries a trade price, but the shares leave their displayed level.
                (removed,) = struct.unpack_from(">I", frame, 19)
                if removed > remaining:
                    raise ValueError(f"Too many shares removed from order {ref}")
                if kind in "EC":
                    self.executions += 1
                    self.executed_shares += removed
            else:
                removed = remaining
            if remaining == removed:
                del self.orders[ref]
            else:
                self.orders[ref] = levels, price, remaining - removed
            levels[price] -= removed
            if not levels[price]:
                del levels[price]
            if kind == "U":
                new_ref, shares, price = struct.unpack_from(">QII", frame, 19)
                self.add(new_ref, levels, price, shares)

        if self.bids and self.asks:
            bid, ask = max(self.bids), min(self.asks)
            if bid <= ask:
                self.quotes.append((timestamp, bid, ask))

    def result(self, locate):
        quotes = np.asarray(self.quotes, dtype=np.int64).reshape(-1, 3)
        bid = max(self.bids, default=0)
        ask = min(self.asks, default=0)
        return {
            "locate": locate,
            "orders": len(self.orders),
            "bid": bid,
            "ask": ask,
            "bid_shares": self.bids.get(bid, 0),
            "ask_shares": self.asks.get(ask, 0),
            "executions": self.executions,
            "executed_shares": self.executed_shares,
            "quotes": quotes,
            "policy": reference_replay(quotes) if len(quotes) else None,
        }


def reference_itch(path):
    """Check a native-validated, length-prefixed ITCH file against Python dictionaries."""
    books = {}
    types = Counter()
    with open(path, "rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        offset = 0
        while offset < len(data):
            size = int.from_bytes(data[offset : offset + 2], "big")
            offset += 2
            if size < 11 or offset + size > len(data):
                raise ValueError(f"Invalid ITCH frame at byte {offset - 2}")
            frame = data[offset : offset + size]
            offset += size
            kind = chr(frame[0])
            types[kind] += 1
            locate = int.from_bytes(frame[1:3], "big")
            if kind == "R":
                symbol = frame[11:19].rstrip(b" ").decode("ascii")
                books[locate] = _Book(symbol)
            elif kind in "AFECXDU":
                books[locate].update(kind, frame, int.from_bytes(frame[5:11], "big"))
    return {
        "messages": types.total(),
        "types": dict(types),
        "symbols": {book.symbol: book.result(locate) for locate, book in books.items()},
    }
