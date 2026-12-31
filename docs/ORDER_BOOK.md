# Simulating order execution

The C++20 order book matches orders for one instrument. At each price, the
oldest order trades first. Each fill records the price of the order already
waiting in the book. Prices and quantities use integers.

To replay orders for several instruments, add an instrument ID to each row.
The [multi-instrument guide](INSTRUMENTS.md) covers order routing, CPU
placement and latency under load.

## Try a partial fill

Run these commands from the repository root with Python 3.11 or newer and a
C++20 compiler.

```bash
python -m pip install -e '.[benchmark]'
python -m pip install ./native
```

Two sellers offer three and four units at 101 ticks. A buyer sends a market
order for five units. The first seller sells all three, the second sells two
and keeps two on offer.

```python
import numpy as np
from aster_hpo_native import replay_orders, replay
from benchmarks.order_book import LIMIT, MARKET

events = np.array(
    [
        # time, action, id, side, price, size
        [0, LIMIT, 1, 1, 99, 10],
        [0, LIMIT, 2, -1, 101, 3],
        [0, LIMIT, 3, -1, 101, 4],
        [1, MARKET, 4, 1, 0, 5],
    ],
    dtype=np.int64,
)

book = replay_orders(events, price_index="tree", order_layout="aos")
assert book["fills"].tolist() == [[3, 2, 4, 101, 3], [3, 3, 4, 101, 2]]
assert book["resting"].tolist() == [[1, 1, 99, 10], [3, -1, 101, 2]]
policy = replay(book["quotes"])
assert policy["events"] == 3 and policy["trades"] == 0
```

The [quote replay strategy](REPLAY.md) observes the best bid and ask. Its
hypothetical trades have separate accounting and never consume book liquidity.
In this example two fills occur while the best prices stay constant, so the
strategy makes no trades.

## Order messages

Pass a nonempty, aligned, C-contiguous NumPy `int64` array with six columns.
A read-only memory map works. Keep the input unchanged until the call returns.

Each row contains a timestamp in nanoseconds, action, order ID, side, price
in ticks and quantity. Timestamps start at zero or later and may tie. Input
order breaks ties. IDs must be positive and unique among active orders.
Limit prices range from 1 to 10¹² ticks.

| Action | Code | Side | Price | Quantity |
| --- | ---: | --- | --- | --- |
| Limit | 1 | 1 buy, −1 sell | Limit price | Positive |
| Market | 2 | 1 buy, −1 sell | 0 | Positive |
| Cancel | 3 | 0 | 0 | 0 |
| Modify | 4 | 0 | New limit price | New positive remaining size |

A market order walks through prices until it fills or exhausts the other
side. Any remainder expires. A limit order stops at its price constraint
and queues any remainder. Cancel and modify require an active ID. Decreasing
the remaining size at the same price preserves priority. Increasing it or
changing price resubmits the order on its original side and can trigger fills.

`replay_orders` returns four arrays. Event indices start at zero.

| Array | Columns, in order |
| --- | --- |
| `fills` | Event index, resting order ID, incoming order ID, price, quantity |
| `unfilled` | Event index, market order ID, expired quantity |
| `resting` | ID, side, price, remaining quantity (bids first, then asks, each in price and arrival order) |
| `quotes` | Timestamp, best bid, best ask after each event that leaves both sides populated |

A one-sided book can produce an empty quote array. Check its length before
calling `replay`, which needs at least one quote.

C++ callers can submit events directly with
[`make_order_book`](../native/include/aster/order_book.hpp). Use one writer
per book. Copy the fills from `on_event` before the next call if you need
them later. The Python output arrays own their storage.

## Set a price range and an order limit

If you know the range of valid ticks, a dense ladder lets the matcher find
a price by its position in an array. This example replays the same orders
as above with space for three resting orders and three possible prices.

```python
ladder = replay_orders(events, price_index="dense", price_range=(99, 101), pool_capacity=3)
for name, values in book.items():
    np.testing.assert_array_equal(ladder[name], values)
```

The bounds include both endpoints and apply to limit orders and price
changes. A limit outside the range raises an error even if it could trade
immediately. Use `price_range` only with `"dense"`. The ladder keeps a queue
for every tick on each side, including empty prices. A bitmap marks occupied
prices so that removing the best price can skip groups of 64 empty ticks.
Wide gaps still cost memory and can take longer to scan. The maximum width
is 1,048,576 ticks.

`pool_capacity` works with every price index. The default of zero lets storage
grow. A positive value reserves space for that many simultaneous resting
orders, up to 1,048,576. The book reserves the order slots, fill buffer and
ID table when it starts. It reuses the ID table's nodes and, for the tree,
price nodes on each side. The sorted vector reserves space on both sides.

A full pool can accept a market order or a limit that trades immediately.
If the limit has a remainder, at least one matched order has freed a slot.
A new limit that needs another slot fails before changing the book. The
[C++ allocation test](../native/tests/test_order_book.cpp) counts allocations
during successful calls to `on_event`. Building the book, reporting errors,
taking a snapshot and collecting NumPy output can still allocate memory.

## Compare the implementations

```bash
python -m benchmarks.order_book_bench --output results/order-book
```

The [Apple M5 results](evidence/order-book-pools-2026-12-31/README.md) compare
all 12 configurations. The [earlier study](evidence/order-book-2026-12-31/README.md)
covers the original tree and vector implementations.

Use a new output directory for each run. For a quick check, add
`--events 512 --repeats 2`. The defaults are 100,000 timed events per pass,
12 repeats and seed 17.

The [matcher](../native/src/order_book.cpp) keeps a queue at each price.
All configurations map active IDs to reusable order slots. Queue
links use slot numbers so they survive array growth.

| Setting | Storage | Tradeoff |
| --- | --- | --- |
| `price_index="tree"` (default) | Ordered map | Logarithmic updates with a node per price |
| `price_index="flat"` | Sorted vector | Binary search over adjacent entries. Adding or removing a price can shift many entries. |
| `price_index="dense"` | Array indexed by tick | Direct price lookup. Memory grows with the price range. |
| `order_layout="aos"` (default) | Array of structures | Each record keeps an order's ID, price key, size and queue links together. |
| `order_layout="soa"` | Structure of arrays | Each field has a separate array. Updating one field can touch less data, while reading an entire order needs several arrays. |

The benchmark tests each index and layout with dynamic storage and with a
pool of 2,048 orders. It loads 1,024 orders per side at 16, 128 or 1,024
prices. The lowest opening bid and highest opening ask set the ladder bounds.
The generator keeps all price changes inside this range.

The driver checks every fill, expired quantity, quote and final queue against an
[independent Python book](../benchmarks/order_book.py) before timing a
workload. Each timed pass also checks fill counts and strategy totals against
the Python results. Each configuration runs once at each position over 12 repeats.

One pass times the C++ loop as a whole. A separate pass records the service
time of each event on a fresh book. Both include order matching and the
default quote strategy on the same thread. Both exclude the initial orders,
final position close, Python calls and saving results. Events run as quickly
as possible. To measure waiting under scheduled arrivals, use the
[quote latency benchmark](REPLAY.md) instead.

## Read the CPU counters

The [counter code](../native/src/cpu_counters.cpp) reads hardware counters
around the throughput loop. The counts include two clock reads. Setup time
covers construction and the initial orders and appears separately as
`setup_ns`. The per-event latency pass runs without counters.

- On macOS, `proc_pid_rusage` gives cycles and retired instructions for
  the whole process. Avoid running other work in the benchmark process.
- On Linux, `perf_event_open` requests user-mode cycles, retired instructions,
  cache misses and branch misses for the calling thread. Hardware and access
  permissions determine which events are available. A group that ran for
  only part of the measurement is marked `multiplexed` and discarded.

Each run records the source, status and raw counts under `cpu`. Missing
values appear as `null`. The report gives a median per event only when
every repeat supplied that counter.

`manifest.json` records settings, build and environment. `report.json`
contains the input hashes, action counts in code order, reference totals
including initialization, individual passes and medians. The `runs/`
directory contains one NumPy array of nanosecond timings per sampled pass.
