# Aster

Aster is a Python library for hyperparameter search when the same settings can
score differently on every run. It compares candidates on shared random
scenarios, stops the clear losers early and scores the winner on fresh ones.

[Website](https://aster-hpo.vercel.app/) · [How racing works](DESIGN.md) · [Studies](https://aster-hpo.vercel.app/studies/) · [Reproduce the results](docs/BENCHMARKING.md)

## Try it

You need Python 3.11 or newer. The core has no runtime dependencies. Aster is
not on PyPI, so install it from a clone.

```bash
git clone https://github.com/kenchengkc/aster-hpo
cd aster-hpo
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/noisy_quadratic.py
```

The last command searches 16 candidates twice on a cheap synthetic loss and
finishes in about a second.

| Search | Runs | Stopped early | Winner |
| --- | ---: | ---: | --- |
| Full, 27 runs per candidate | 432 | 0 | `x = 0.088` |
| Racing, checks after 3 and 9 runs | 72 | 15 | `x = 0.088` |

Both searches find the best candidate in the pool. This is one easy example
with one seed. The [studies](#what-the-studies-found) measure harder cases,
including some where racing drops the best candidate.

## Use your own simulation

Return a finite loss for each run. Use `replication.scenario_seed` for the
randomness every candidate should share. Save this as a Python file so the
worker processes can import the function.

```python
import random

from aster_hpo import Float, ReplicationRace, Study, audit, sample_configs


def loss(config, replication):
    target = random.Random(replication.scenario_seed).gauss(0.25, 0.1)
    return (config["x"] - target) ** 2


if __name__ == "__main__":
    configs = sample_configs({"x": Float(-2, 2)}, count=16, seed=17)
    race = ReplicationRace(checkpoints=(3, 9, 27))
    study = Study(configs, scheduler=race, workers=2, seed=17)
    result = study.optimize(loss)
    winner = result.best_trial.config
    checked = audit(loss, winner, replications=100, seed=17)
    print(winner, checked.mean, checked.standard_error)
```

After 3 and 9 runs, racing compares each candidate with the best other one on
matching runs. It drops the candidate if its average loss is worse by more than
twice the standard error of the difference. Only candidates that finish all 27
runs can win. The rule is a [heuristic](DESIGN.md#how-the-scheduler-decides)
with no guarantee.

- [Full budget and ASHA](docs/BASELINES.md) are the fixed and rank-based alternatives.
- [Paired selection](docs/MATCHED.md#use-the-selector) spends an exact number of runs.
- The [runtime](docs/RUNTIME.md) can resume from SQLite, cancel a search and limit
  time per run. [Worker pools](docs/WORKER_POOLS.md) reuse processes across searches.

## What the studies found

All of these use simulated data.

- **Racing saved work on one hedging workload.** It used [52.3% fewer training
  runs](docs/RESULTS.md) than a fixed budget and picked the same settings on all
  20 seeds. In a [near-tie test](docs/RESULTS.md#diagnostics-where-pruning-can-lose),
  it dropped a true best candidate in 11 of 20 searches.
- **Fresh runs for three finalists helped in near ties.** At 96 runs per search,
  [mean regret fell 25.2%](docs/MATCHED.md) across 1,000 synthetic searches. Regret
  is the winner's expected loss above the best in the pool. Moving the best
  candidate toward noisier settings erased the gain, and 384 neural hedge
  searches showed no clear improvement.
- **The GPU paid off only on the larger workload.** Times below are medians over
  three seeds for one full search and audit on a host with an NVIDIA A100 PCIe 40 GB.

| Paths per training batch / evaluation | NumPy, 1 worker | NumPy, 4 workers | Original CUDA | Optimized CUDA |
| --- | ---: | ---: | ---: | ---: |
| 128 / 2,048 | 1.032 s | 0.742 s | 4.625 s | 0.923 s |
| 4,096 / 32,768 | 16.720 s | 8.865 s | 5.264 s | 3.604 s |

On the larger workload, optimized CUDA was **2.57× faster** than four CPU
workers. That is the median of the per-seed ratios, so it differs from the
ratio of the medians. Rebuild the comparison from the
[saved records](docs/evidence/cuda-launch-2026-11-04/README.md) with
`python -m benchmarks.workflow_report`. It needs no GPU or extra packages.

On a different machine, an [Apple M5](docs/evidence/cpu-training-2026-11-28/README.md),
one worker took 8.913 s on the larger workload with NumPy, 5.791 s with reused
arrays and 2.873 s with C++.

In a [separate A100 study](docs/evidence/persistent-2026-12-31/README.md),
we kept workers running across three searches and their audits. Four C++
workers finished the small workload 1.69× faster than one CUDA worker.
CUDA finished the larger workload 2.19× faster. Both picked the same settings
in all 18 matched cases.

In a [20-search follow-up](docs/evidence/a100-followup-2026-12-31/README.md),
the shared CUDA worker finished the small workload in 5.895 s and four C++
workers took 6.599 s. The same study measured eight batch sizes on the A100.

## Replay market quotes

The [C++20 replay engine](docs/REPLAY.md) reads timestamped bid and ask
prices. It models execution delay, slippage and fees. The example compares
four trading thresholds on six consecutive blocks of synthetic quotes and
checks the winner on the last two. You can also supply a memory-mapped file.

```bash
python -m pip install -e '.[benchmark]'
python -m pip install ./native
python -m examples.replay --workers 2 --output results/replay
```

At one million steady quotes per second on an Apple M5, the median
99th-percentile latency was 125 ns in one loop and 333 ns with a separate
producer thread. [Benchmark setup, bursts and overload results](docs/evidence/replay-2026-12-31/README.md)

## Simulate order execution

The [C++ limit order book](docs/ORDER_BOOK.md) matches orders by price and
arrival time. It handles partial fills, cancellations and order changes.
The replay engine reads the best bid and ask after each event that leaves
orders on both sides.

The benchmark compares a tree, a sorted vector and a dense price ladder
on the same synthetic orders. Each runs with two memory layouts, with and
without a preallocated pool. Install the native package as shown above.

```bash
python -m benchmarks.order_book_bench --output results/order-book-pools
```

At 1,024 prices per side on an Apple M5, the tree processed 8.83 million
events per second. A dense ladder reached 25.26 million, or 37.37 million
with a pool of 2,048 orders. All three stored each order in one record.
The ladder needs a known price range and uses memory for every tick in it.
[Setup time, CPU counters and all 12 configurations](docs/evidence/order-book-pools-2026-12-31/README.md)

## Replay multiple instruments

The [multi-instrument engine](docs/INSTRUMENTS.md) keeps each instrument on
one worker and gives each worker a lock-free queue. It can also run all
books on the calling thread. Linux users can pin each thread to a CPU.

```bash
python -m benchmarks.instrument_bench --output results/instruments
```

Across eight synthetic instruments on an Apple M5, two workers raised tree
throughput from 6.18 to 8.92 million events per second. The single-threaded
loop had lower 99th-percentile latency at two million arrivals per second.
[Throughput, tail latency and CPU pinning](docs/evidence/instruments-2026-12-31/README.md)

## Replay Nasdaq market data

The [ITCH reader](docs/ITCH.md) rebuilds displayed orders from a memory-mapped
file or a UDP multicast feed. It skips duplicates and can request missing
messages from a retransmission server. Without a server, it stops at the
first gap.

The benchmark timed 226,180 messages for eight symbols in the first minute
of trading on January 30, 2020. Across that minute and the earlier data used
to build the opening books, both paths matched all 953,380 quotes from the
Python reference.

| Apple M5 | Messages/s at full speed | p99 at recorded speed | p99 at 60× |
| --- | ---: | ---: | ---: |
| Memory-mapped file | 10,277,250 | 24.2 µs | 64.1 µs |
| UDP multicast on loopback | 455,927 | 307.5 µs | 135.1 ms |

Latency starts when a message was due and includes time waiting behind
earlier messages. The multicast test sent one historical message per
local packet. [Opening burst, timings and replay commands](docs/evidence/itch-2026-12-31/README.md)

On Linux, reading up to eight UDP packets at once cut successful receive
calls by 31% but reduced throughput by 1.8% in 12 paired runs. The receiver
keeps single-packet reads as the default. In a separate test, it recovered
all 2,712 messages deliberately withheld across 12 passes.
[Linux packet loss, latency and recovery](docs/evidence/itch-udp-2026-12-31/README.md)

The [packet grouping study](docs/evidence/itch-packing-2027-01-01/README.md)
selected a limit of 24 messages per packet with a 5 µs deadline.
An [adaptive sender](docs/evidence/itch-adaptive-2027-01-01/README.md)
sends the first message after a longer gap immediately. At recorded
speed, it lowered median latency against fixed batches in six of six
comparisons. Fixed batches processed more messages per second in 11
of 12 unpaced comparisons. Aster sends one message per packet by default.

The [Linux replay benchmark](docs/ITCH.md#trace-linux-udp-replay) can
isolate the sender and receiver on separate cores. A diagnostic pass
records kernel receive delays, CPU counters and scheduler events.
[Linux VM validation](docs/evidence/itch-linux-2027-01-01/README.md)
covers packet timing and scheduling. Dedicated hardware results are pending.

## Train a neural hedge

This compares fixed and racing budgets on four small networks that hedge a
simulated option with trading costs. Use a new output directory each time.

```bash
python -m pip install -e '.[benchmark]'
python -m examples.hedging --workers 2 --configs 4 --output results/hedging-pilot
```

Compare `replications`, `search_wall_seconds` and `audit_mean` (mean squared
hedging error) in `results/hedging-pilot/summary.json`. Add `--backend native`
after [installing the C++20 package](native/README.md), or see the
[CUDA setup](docs/CUDA_WORKFLOW.md#install-and-run).

A neural hedge is not automatically better. In `python -m examples.hedging_controls`,
Black–Scholes delta hedging has lower error (0.000385) than a fixed neural
hedge (0.000528). Not hedging gives 0.014849.

[Contributing and tests](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [MIT License](LICENSE)
