# Replaying eight instruments on an Apple M5

Two workers increased tree throughput from 6.18 to 8.92 million orders and
order updates per second. They beat inline replay in all eight rounds. The
pooled ladder reached 30.60 million events per second with four workers,
but that configuration beat inline replay in only five rounds.

At two million steady arrivals per second, inline replay had the lowest
99th-percentile latency for both books. When the tree fell behind at
15 million arrivals per second, two workers cut its 99th percentile from
27.20 ms to 10.86 ms. The pooled ladder kept up with that rate inline.

## Throughput on macOS

The table gives median millions of events per second when the input is
available immediately. Each worker configuration also uses one dispatcher.
The inline loop runs on one thread without a queue.

| Book | Inline | 1 worker | 2 workers | 4 workers |
| --- | ---: | ---: | ---: | ---: |
| Dynamic tree | 6.18 | 5.33 | **8.92** | 8.15 |
| Pooled ladder | 25.82 | 17.05 | 26.34 | **30.60** |

One worker processes all the same orders as the inline loop and pays for
the queue handoff. Throughput fell 13.7% for the tree and 34.0% for the
ladder. Two workers improved tree throughput by 44.3% over the inline loop.
Four workers improved median ladder throughput by 18.5%, with individual
passes ranging from 18.95 to 35.17 million events per second. The inline
ladder ranged from 24.62 to 26.89 million.

## Tail latency on macOS

The clock starts at **scheduled arrival** and ends after matching and
processing the resulting quote. It includes late dispatch, queue waits
and backlog. Each cell is the median of eight per-pass percentiles.
The M5 clock advanced in roughly 42 ns steps.

| Book | Workers | Steady p99 (µs) | Steady p99.9 (µs) | Bursts of 32 p99 (µs) | Bursts of 32 p99.9 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tree | Inline | 0.625 | 88.039 | 7.771 | 42.857 |
| Tree | 1 | 186.542 | 244.977 | 36.146 | 74.848 |
| Tree | 2 | 72.057 | 385.577 | 18.053 | 107.426 |
| Tree | 4 | 503.098 | 2,368.420 | 844.137 | 1,669.420 |
| Ladder | Inline | 0.250 | 4.393 | 2.354 | 10.062 |
| Ladder | 1 | 0.584 | 12.935 | 3.699 | 18.601 |
| Ladder | 2 | 2.313 | 26.762 | 7.229 | 33.027 |
| Ladder | 4 | 748.512 | 1,574.917 | 105.033 | 452.208 |

Both schedules above offer two million events per second. A burst makes
32 events due at once every 16 µs. With four ladder workers the steady p99
varied from 94 µs to 8.52 ms. A delayed worker can fill its queue and hold
up the dispatcher, even when other workers are idle. These runs measure
the resulting delays without isolating their causes.

### Higher arrival rate

At 15 million steady arrivals per second the tree accumulated a backlog
in every mode. The table uses milliseconds and includes the time spent
waiting for earlier orders.

| Book | Workers | Processed (million/s) | p99 (ms) | p99.9 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Tree | Inline | 5.83 | 27.199 | 27.481 |
| Tree | 1 | 5.31 | 31.566 | 31.862 |
| Tree | 2 | 9.22 | 10.857 | 11.001 |
| Tree | 4 | 7.46 | 17.559 | 17.740 |
| Ladder | Inline | 15.00 | 0.000421 | 0.012111 |
| Ladder | 1 | 15.00 | 0.007890 | 0.011987 |
| Ladder | 2 | 15.00 | 0.059626 | 0.077097 |
| Ladder | 4 | 13.01 | 2.976 | 3.019 |

The unpaced throughput pass does not read the clock on every event.
The paced pass does, and it includes waiting until each event is due.

## CPU affinity in a Linux virtual machine

Linux ran in a temporary six-vCPU Ubuntu 24.04 guest on the same M5.
The first run let Linux schedule threads. The second pinned the dispatcher
to virtual CPU 0 and each worker to a different virtual CPU starting at 1.
The host still scheduled those virtual CPUs. macOS results above were
collected after shutting down the guest.

| Book | Workers | Unpinned (million/s) | Pinned (million/s) | Unpinned p99 (ms) | Pinned p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tree | Inline | 4.64 | 5.31 | 1.782 | 1.411 |
| Tree | 1 | 3.26 | 4.23 | 3.078 | 2.289 |
| Tree | 2 | 6.41 | 7.20 | 1.002 | 3.519 |
| Tree | 4 | 6.96 | 8.26 | 5.331 | 7.785 |
| Ladder | Inline | 13.02 | 14.60 | 0.636 | 0.249 |
| Ladder | 1 | 8.49 | 10.78 | 0.987 | 2.933 |
| Ladder | 2 | 14.94 | 14.92 | 2.337 | 4.338 |
| Ladder | 4 | 8.81 | 20.14 | 6.970 | 20.267 |

Rates are unpaced. The p99 columns use two million steady arrivals per
second. Pinning had mixed results. Four ladder workers ranged from 5.15 to
25.01 million events per second without pinning and 1.86 to 24.92 million
with pinning. The runs were sequential, and host scheduling was uncontrolled.
These measurements cannot establish a benefit on dedicated physical cores.

## Method and records

The [benchmark](../../../benchmarks/instrument_bench.py) interleaves eight
independent synthetic order streams in round-robin order. Each starts with
1,024 bids and 1,024 asks at distinct prices. The timed portion contains
262,144 events, split evenly among instruments. All configurations use the
same input and keep each order's fields together. The ladder reserves
2,048 orders per instrument and covers ticks 95,906 through 104,094.
Each worker queue holds 1,024 event indices.

All configurations matched the eight independent single-book replays,
including 78,114 fills. Each timed pass checked event counts, fill counts,
final book contents and quote strategy results. Timings exclude setup,
input conversion, thread creation, book initialization, position close and
output collection. The input is already in memory. A feed dominated by one
instrument may scale differently.

The reports contain all 256 passes per environment. The Linux build used
a Git archive of `f4073cf`, so its manifests have no checkout metadata.
The native source hash, input hash and reference totals match across all
three studies.

| Environment | Build and settings | All runs and medians |
| --- | --- | --- |
| macOS, default placement | [Manifest](macos/manifest.json) | [Report](macos/report.json) |
| Linux VM, default placement | [Manifest](linux/manifest.json) | [Report](linux/report.json) |
| Linux VM, pinned | [Manifest](pinned/manifest.json) | [Report](pinned/report.json) |

Follow the [installation and replay instructions](../../INSTRUMENTS.md)
at commit `f4073cf`. Run the first command on each system and the second
on Linux with at least five available CPUs. Use fresh output directories.

```bash
python -m benchmarks.instrument_bench --output results/instruments
python -m benchmarks.instrument_bench --pin --output results/instruments-pinned
```
