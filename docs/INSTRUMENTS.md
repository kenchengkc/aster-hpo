# Replaying orders across instruments

Use `replay_instruments` when one event stream contains orders for several
instruments. Each instrument has its own order book, order IDs, execution
history and quote strategy. Orders for different instruments never match.

## Try two books

From the repository root, install the native package with Python 3.11 or newer
and a C++20 compiler.

```bash
python -m pip install -e '.[benchmark]'
python -m pip install ./native
```

Each row starts with an instrument number followed by the six
[order fields](ORDER_BOOK.md#order-messages). Here two instruments use the
same resting order ID. The market orders buy from different sellers.

```python
import numpy as np
from aster_hpo_native import replay_instruments
from benchmarks.order_book import LIMIT, MARKET

events = np.array(
    [
        # instrument, time, action, ID, side, ticks, quantity
        [0, 0, LIMIT, 1, -1, 101, 3],
        [1, 0, LIMIT, 1, -1, 203, 4],
        [1, 1, MARKET, 2, 1, 0, 2],
        [0, 1, MARKET, 2, 1, 0, 5],
    ],
    dtype=np.int64,
)
books = replay_instruments(events, instruments=2, workers=2)
assert books[0]["fills"].tolist() == [[1, 1, 2, 101, 3]]
assert books[0]["unfilled"].tolist() == [[1, 2, 2]]
assert books[1]["fills"].tolist() == [[1, 1, 2, 203, 2]]
assert books[1]["resting"].tolist() == [[1, -1, 203, 2]]
```

Use an aligned, contiguous NumPy `int64` array with seven columns. The input
may be a read-only memory map. Keep it unchanged during the call. Instrument
IDs run from zero through `instruments - 1`. The instrument count must be
positive and at most the number of rows. Timestamps must be nondecreasing
within an instrument. Ties retain input order.

The result is a list indexed by instrument. Each entry contains the same
arrays as [`replay_orders`](ORDER_BOOK.md#order-messages), plus the event
count, fill count and quote strategy results in `events`, `fill_count` and
`policy`. Fill and expiry indices count rows **within the instrument**.
Both market orders in this example have local index 1. Neither book has
a simultaneous bid and ask, so both policies are `None`.

## Choose how to run the replay

- `workers=0` runs the books on the calling thread in input order. This
  is the default and avoids the cost of passing orders between threads.
- `workers=1` adds a dispatcher-to-worker handoff. Use it to measure how
  much a queue costs before comparing several workers.
- `workers=2` or more assigns each instrument to `instrument_id % workers`.
  The calling thread dispatches messages. Each worker owns its books for
  the entire timed replay. The worker count cannot exceed the instrument count.

The [Python binding](../native/src/order_bindings.cpp) copies input rows into
native event storage before the [dispatcher](../native/src/instruments.cpp) starts. Each worker has a bounded
[single-producer, single-consumer queue](../native/include/aster/spsc_queue.hpp)
that stores indices into this immutable stream. The producer publishes a slot
with a release store. The consumer uses an acquire load before reading the
slot and releases it after copying the index. The two cursors, worker state
and instrument state use 128-byte alignment to keep neighboring writers
off the same cache line.

`queue_capacity` defaults to 1,024 entries per worker. The queue operations
are lock-free. If a queue fills, the dispatcher waits for space, which can
delay other instruments. Workers spin while waiting for work. A worker
error cancels the replay, joins the threads and raises an exception. One
busy instrument can limit scaling because its messages stay on one worker.

The [price index, layout, pool capacity and price range](ORDER_BOOK.md#set-a-price-range-and-an-order-limit)
apply to each book. Size the pool for one instrument. Each dense ladder
allocates its own copy of the specified price range.

## Pin threads on Linux

The default leaves placement to the operating system. On Linux,
`allowed_cpus()` returns the CPU IDs available to the calling thread.
For two workers, supply three distinct IDs in dispatcher, worker 0 and
worker 1 order.

```python
from aster_hpo_native import allowed_cpus

cpus = allowed_cpus()
if len(cpus) >= 3:
    pinned = replay_instruments(events, instruments=2, workers=2, cpus=cpus[:3])
    assert allowed_cpus() == cpus
```

The [affinity helper](../native/src/affinity.cpp) verifies each requested
CPU and restores the caller's original mask when replay exits. An unsupported
platform returns an empty CPU list and rejects explicit pinning. Distinct
logical CPUs can share a physical core.

## Measure throughput and tail latency

```bash
python -m benchmarks.instrument_bench --output results/instruments
```

The [benchmark results](evidence/instruments-2026-12-31/README.md) compare
the same inputs on macOS and a Linux virtual machine.

Use a new output directory for each run. For a quick check add
`--events 256 --repeats 1`. To measure affinity on Linux, rerun with
`--pin` and a different output directory. The full comparison needs five
allowed CPUs to pin a dispatcher and four workers. Use `--capacity` to
change the number of queue slots.

The [driver](../benchmarks/instrument_bench.py) interleaves eight independent
synthetic streams in round-robin order. Each instrument starts with 1,024
orders on each side. The benchmark loads the opening books before timing.
The default adds 32,768 events per instrument, or 262,144 events per pass.
Each of the eight combinations of book and worker count takes every run
position once across eight repeats.

Before timing, each configuration must match separate single-book runs
on every fill, quote, expired market quantity, final queue and policy result.
Timed passes skip event history output and check counts, final queues and
policy totals. The default strategy observes quotes without sending orders
back to the book.

- The unpaced pass measures throughput without reading the clock on
  every event. Elapsed time runs from release of the workers through
  completion of the last event. It includes queue waits and draining.
- The paced passes measure time from scheduled arrival through matching
  and quote processing. Late dispatch and backlog count towards latency.
  Arrival times use the offered rate and burst size, independently of
  exchange timestamps. In a burst, all 32 orders share a scheduled arrival.

Validation, input conversion, initial orders, thread creation, affinity
setup, final position close, snapshots and output files are outside the
timers. These are in-memory replay measurements. A short Python call can
spend much of its time in the excluded work.

`manifest.json` includes the input hash, build, queue size and CPU list.
`report.json` records the reference totals, passes and medians. A blocked
event counts once when the first attempt to enqueue it fails. The
`runs/` directory holds each paced pass's latency samples in input order.
