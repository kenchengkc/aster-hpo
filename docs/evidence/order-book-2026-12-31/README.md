# Order matching and quote replay on an Apple M5

With 16 prices on each side of the book, a sorted vector processed
21.84 million events per second. The tree processed 20.09 million.
With 1,024 prices per side, the tree processed 8.08 million events per
second and the vector processed 4.41 million. Both comparisons kept
each order's fields together.

The result held in all eight repeats with either memory layout. The vector
was faster at 16 and 128 prices per side. The tree was faster at 1,024.
Switching between one record per order and separate arrays for each field
changed median throughput by less than 2.5% at any fixed price count and
index. Neither memory layout won consistently.

## Measurements

Rates are millions of events per second on one thread. The p99 columns give
the 99th percentile of service time in nanoseconds. Each cell is the median
of eight passes. Each pass starts with 1,024 resting orders on each side.

| Prices per side | Orders per price | Order storage | Tree rate | Vector rate | Tree p99 (ns) | Vector p99 (ns) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 16 | 64 | One record per order | 20.09 | 21.84 | 125 | 125 |
| 16 | 64 | One array per field | 19.86 | 21.31 | 125 | 104.5 |
| 128 | 8 | One record per order | 15.77 | 17.11 | 167 | 166 |
| 128 | 8 | One array per field | 15.82 | 17.30 | 167 | 125 |
| 1,024 | 1 | One record per order | 8.08 | 4.41 | 292 | 812.5 |
| 1,024 | 1 | One array per field | 8.05 | 4.41 | 292 | 792 |

With one order at each price, cancelling an order removes an entire price
level. Erasing a level in the middle of a sorted vector shifts the following
entries. The tree can remove a level without moving its neighbors. That
difference could explain the change in ranking. We did not measure the cost
of shifts separately.

Compare the implementations **within each row**. The number of prices and
queue length change together across workloads. They also affect how often
the best prices move. The quote strategy made 891, 126 and 15,068 trades
at 16, 128 and 1,024 prices per side respectively. Those trades never enter
the matching engine.

## What each pass measures

The [generator](../../../benchmarks/order_flow.py) uses seed 17 and
synthetic orders. After loading 2,048 orders, the benchmark replays
40,014 limits, 10,059 market orders, 9,837 cancellations and 40,090
changes. Every implementation produces 30,177 fills per workload. The
[Python reference](../../../benchmarks/order_book.py) checks the price,
quantity, order IDs and event index of every fill, plus all two-sided
quotes, expired quantities and final queues before timing begins.

The C++ loop matches each event and passes the resulting bid and ask to
the quote strategy. Throughput uses a single timer around the loop.
A separate pass measures service time per event. The timer advanced in
roughly 42 ns steps and some readings were zero. No timer overhead was
subtracted. Half nanoseconds in the table come from averaging the two
middle percentiles across eight passes. Small differences in p99 are
hard to resolve on this clock.

The input is already in memory. No network, scheduled arrivals or time
waiting in a queue enter these results. The [quote latency study](../replay-2026-12-31/README.md)
starts its timer at scheduled arrival and answers a different question.

## Reproduce

Follow the [installation instructions](../../ORDER_BOOK.md#try-a-partial-fill)
at commit `f3e505e`, then run from the repository root with a new output path.

```bash
python -m benchmarks.order_book_bench --output results/order-book --events 100000 --repeats 8 --seed 17
```

The [manifest](manifest.json) records the source revision, compiler flags,
hardware and software versions. The [report](report.json) contains the three
input hashes, reference totals, all 96 pairs of passes and the medians.
The command also saves per-event samples locally under `runs/`.
