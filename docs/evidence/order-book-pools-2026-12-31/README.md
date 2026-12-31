# Order book storage and CPU counters on an Apple M5

At 1,024 prices per side, the tree handled 8.83 million events per second.
A dense ladder handled 25.26 million. Reserving space for 2,048 orders
raised the ladder's rate to 37.37 million. The three runs used the same
orders and kept each order's fields together.

The ladder needs a known price range. It stores a queue for every possible
tick on both sides, even when most prices have no orders. The tree remains
the default for streams without a fixed range.

## Throughput

Values are median millions of events per second across 12 passes per
configuration. Each pass starts with 1,024 orders on each side. At 16,
128 and 1,024 prices per side, that gives 64, 8 and 1 orders per price
respectively. Compare storage choices within a column.

| Index | Order fields | Storage | 16 prices | 128 prices | 1,024 prices |
| --- | --- | --- | ---: | ---: | ---: |
| Tree | Together | Dynamic | 19.20 | 14.28 | 8.83 |
| Tree | Together | Pooled | 28.41 | 19.29 | 11.54 |
| Tree | Separate | Dynamic | 19.26 | 13.97 | 8.75 |
| Tree | Separate | Pooled | 27.42 | 18.73 | 11.24 |
| Sorted vector | Together | Dynamic | 21.39 | 16.16 | 4.59 |
| Sorted vector | Together | Pooled | 28.37 | 20.53 | 4.83 |
| Sorted vector | Separate | Dynamic | 20.61 | 15.93 | 4.56 |
| Sorted vector | Separate | Pooled | 26.48 | 19.91 | 4.78 |
| Dense ladder | Together | Dynamic | 26.15 | 24.64 | 25.26 |
| Dense ladder | Together | Pooled | **38.40** | **35.85** | **37.37** |
| Dense ladder | Separate | Dynamic | 26.29 | 24.24 | 24.77 |
| Dense ladder | Separate | Pooled | 36.92 | 34.38 | 34.16 |

The pooled ladder with one record per order led in 34 of 36 rounds.
Its median rate was 1.80×, 2.22× and 4.23× the fastest original configuration
at the three price counts. For each comparison, the baseline is the highest
median among the four dynamic tree and vector configurations rerun here.

Pooling had the smallest effect on the sorted vector at 1,024 prices.
With one record per order, it increased throughput by 5.4%. Removing a
price still shifts later entries. The ladder looks up each queue by tick
and tracks occupied prices with a bitmap.

## What changed at 1,024 prices per side

These rows keep each order's fields together. Setup includes building the
book and loading the first 2,048 orders. The last column gives the median
of setup plus the time for the next 100,000 events, excluding teardown.

| Index | Storage | Setup (µs) | Cycles/event | Instructions/event | p99 (ns) | Setup + replay (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tree | Dynamic | 183.1 | 462.2 | 1,512.6 | 250 | 11.496 |
| Tree | Pooled | 226.6 | 353.6 | 801.5 | 208 | 8.895 |
| Sorted vector | Dynamic | 526.1 | 883.2 | 4,187.0 | 812.5 | 22.387 |
| Sorted vector | Pooled | 463.8 | 840.4 | 3,916.1 | 792 | 21.153 |
| Dense ladder | Dynamic | 86.1 | 162.0 | 720.4 | 84 | 4.037 |
| Dense ladder | Pooled | 68.6 | 112.6 | 462.1 | 42 | 2.752 |

The pooled tree took longer to initialize at all three price counts. It
allocates price nodes for both sides before loading any orders. At 1,024
prices that cost an extra 43.5 µs, while the combined time for setup and
replay fell by 2.6 ms.

The pooled ladder used 75.6% fewer cycles and 69.5% fewer retired instructions
per event than the dynamic tree. macOS provided process-wide counts through
`proc_pid_rusage`. The readings include the two clock calls around the loop.
Cache and branch misses were unavailable on this machine. The Linux
[collector](../../../native/src/cpu_counters.cpp) requests both where permitted.

The p99 column reports the median 99th percentile from a separate pass that
times every event. The clock advanced in roughly 42 ns steps and sometimes
returned identical timestamps. A p99 of 42 ns is at the clock's resolution.
Use the whole-loop throughput measurement to compare fast configurations.

## Scope and reproduction

The [benchmark](../../../benchmarks/order_book_bench.py) processes synthetic
orders and the default quote strategy on one thread. All three input hashes
and reference totals match the [earlier study](../order-book-2026-12-31/README.md).
Each configuration produced 30,177 fills per workload. Before timing, the
driver checked each fill, quote, expired quantity and final queue against the
independent Python reference. The strategy observes quotes without placing
orders in the book.

The opening orders set the inclusive ladder width to 125, 1,021 or 8,189
ticks. The synthetic price changes stay inside that range. Wider or sparser
prices can make the ladder more expensive. A full pool rejects any order
that needs an extra resting slot. The timings exclude Python output arrays,
network delays and arrival queues.

Use the [installation steps](../../ORDER_BOOK.md#try-a-partial-fill) at
commit `2b77df0`, then run from the repository root.

```bash
python -m benchmarks.order_book_bench --output results/order-book-pools --events 100000 --repeats 12 --seed 17
```

The [manifest](manifest.json) records the compiler flags, source revision
and environment. The [report](report.json) includes 432 throughput and
latency pass pairs. Each configuration occupied every position once per
workload. The command saves individual latency samples locally in `runs/`.
