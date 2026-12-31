# Replaying quotes in C++ and Python

The C++ engine processes one instrument in timestamp order. You can tune a
threshold with Aster, check the trades against a Python calculation, or measure
how long quotes wait when they arrive in bursts. The example uses synthetic
prices and a simple execution model.

If your input contains individual orders, use the
[limit order book](ORDER_BOOK.md) to compute fills and generate quotes.
The strategy below reads those quotes without placing orders in the book.

## Run a search

From the repository root with Python 3.11 or newer and a C++20 compiler, run

```bash
python -m pip install -e '.[benchmark]'
python -m pip install ./native
python -m examples.replay --workers 2 --output results/replay
```

Aster splits 80,000 quotes into eight consecutive blocks. It compares thresholds
of 1, 2, 3 and 4 ticks on the first six blocks, minimizing negative net profit.
It saves the winner before checking it on the last two blocks. Each block starts
flat and ends with liquidation. The output includes the tape, search, winner,
audit and summary. The example can lose money even with the best threshold.

Use `--tape my-quotes.npy` to supply one instrument with at least 16 ordered
quotes. The file holds a C-contiguous, native-endian NumPy int64 array with
one row per quote. The columns are timestamp in nanoseconds, bid in ticks and
ask in ticks. Workers map this file read-only and take views of their assigned
blocks. Leave the file and any input array unchanged while a replay is running.

## Check a trade by hand

```python
import numpy as np
from aster_hpo_native import replay
from benchmarks.replay import reference_replay

quotes = np.array([[0, 99, 101], [0, 101, 103], [0, 98, 100], [1, 97, 99]], dtype=np.int64)
settings = dict(threshold_ticks=1, delay_ns=0, slippage_ticks=1, cost_rate=0.01)
result = replay(quotes, **settings)
assert result == reference_replay(quotes, **settings)
print(result)
```

The first quote establishes the midpoint. At the second quote the midpoint rises
two ticks, so the strategy buys one unit at 104. It reverses by selling two at
97 and closes by buying one at 100. That gives 398 ticks of turnover, a loss
of 10 ticks before fees and a net loss of 13.98 ticks. The reversal counts as
one trade. The Python reference adds integer cash flows. C++ uses the existing
[Ledger](../native/include/aster/accounting.hpp) to track the position between
execution prices.

- Timestamps start at zero or later. Quotes with equal timestamps keep input
  order. A backward timestamp fails the replay.
- A change in midpoint of at least the threshold targets one unit long on a
  rise or one short on a fall. Smaller changes leave the position alone.
  Doubled midpoints preserve half ticks.
- A delayed order fills on the first quote at or after its due time. While it
  waits, new signals are ignored. The fill happens before checking the next
  signal on that quote. A zero delay executes immediately.
- Buys pay the ask plus slippage. Sells receive the bid minus slippage. At
  the end, the engine cancels any pending order and closes an open position
  at the last quote. Fees equal the cost rate times executed turnover.
- Prices must satisfy `0 <= slippage_ticks < bid <= ask <= 10^12`. The
  engine rejects turnover above 2^53 ticks to keep integer values exact in
  the double-precision ledger.

All orders fill in full at the modeled price. The engine has no order book,
queue priority, partial fills or market impact. Simulated order delay uses
quote timestamps and is independent of the computer's replay speed.

## Measure latency under load

```bash
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel
ctest --test-dir build/native --output-on-failure
build/native/replay_bench --events 100000 --rate 1000000 --burst 32 \
  --capacity 1024 --seed 17 --output results/latency
```

The benchmark generates a seeded random walk before starting the clock. In
steady mode quotes arrive at equal intervals. In burst mode groups of 32 share
an arrival time at the same average rate. Both schedules compare a single
inline loop against two threads communicating through a fixed-size ring buffer.
One thread writes quotes and the other processes them. When the queue fills,
the producer waits. The original arrival schedule stays fixed, so delays
accumulate and the benchmark keeps every quote.

Latency starts at the scheduled arrival and ends after the engine processes
the quote. It includes late delivery, queueing, and processing. Throughput
uses elapsed time through the final quote. Input generation, thread creation,
final liquidation and file writes are outside this interval. The code checks
trade counts, turnover, fees and net profit against an untimed run.

The command prints JSON and writes `report.json` plus one chronological CSV
per case to a new output directory. It reports the 50th, 95th, 99th and 99.9th
percentiles in nanoseconds. `blocked_events` counts quotes whose producer
observed a full queue. `max_observed_queue_depth` samples occupancy at dequeue
and when the producer encounters a full queue. It can miss short peaks.

[Apple M5 measurements and run settings](evidence/replay-2026-12-31/README.md)
