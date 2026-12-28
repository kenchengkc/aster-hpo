# Aster

Aster runs parallel hyperparameter searches for noisy simulations. Its racing
scheduler compares candidates on shared scenarios, drops weak candidates, and checks
the winner on a fresh sample. The Python 3.11+ core has no runtime dependencies.

In a simulated options market, racing used **52.3% fewer evaluations** than a
fixed budget and selected the same hedge settings across 20 matched seeds.
With four workers on an Apple M5, the median search speedup was **1.43×**
before the final audit.
Close losses can still lead to early elimination of the best candidate.
[CPU study and limitations](docs/RESULTS.md) · [Reproduce the study](docs/BENCHMARKING.md) · [Project website](https://aster-hpo.vercel.app/)

## Run a search

From the repository root, train and evaluate four neural hedges on a CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[benchmark]'
python -m examples.hedging --workers 2 --configs 4 --output results/hedging-pilot
```

The fixed budget gives each hedge nine runs. Racing can stop a hedge after
three. Both searches audit their winners on eight fresh runs. Compare
`replications`, `search_wall_seconds`, and `audit_mean` (mean squared hedging
error) in `results/hedging-pilot/summary.json`. Use a new output directory each time.

## Compare hedging strategies

Run `python -m examples.hedging_controls` to compare a fixed neural hedge with
Black–Scholes delta hedging and an unhedged position. All start with the call
premium and pay 0.10% on each trade, including liquidation.

With seed 42 on 2,048 held-out paths, the **delta hedge** had the lowest mean
squared error (0.000385), ahead of the neural hedge (0.000528) and the
unhedged position (0.014849). Change `--seed` to test another sample.
[Control implementation](examples/hedging_controls.py)

## Use your own simulation

Return a finite loss for each configuration and replication. Here all candidates
see the same random target at a given replication index.

```python
import random

from aster_hpo import Float, ReplicationRace, Study, audit, sample_configs


def loss(config, replication):
    target = random.Random(replication.scenario_seed).gauss(0.25, 0.1)
    return (config["x"] - target) ** 2


if __name__ == "__main__":
    configs = sample_configs({"x": Float(-2, 2)}, count=16, seed=17)
    study = Study(
        configs,
        scheduler=ReplicationRace(checkpoints=(3, 9, 27)),
        workers=2,
        seed=17,
    )
    result = study.optimize(loss)
    if result.best_trial is not None:
        winner = result.best_trial.config
        checked = audit(loss, winner, replications=100, seed=17)
        print(winner, checked.mean, checked.standard_error)
```

`ReplicationRace` compares paired losses at checkpoints. `FullBudget` evaluates
every candidate equally. `ASHA` ranks candidates by loss at each checkpoint.
Aster selects the lowest mean loss among candidates that reach the last
checkpoint. The audit uses independent seeds.
[Schedulers](docs/BASELINES.md) · [Implementation](src/aster_hpo/schedulers.py)

Set `storage` and `objective_id` to resume a study from SQLite. You can cap
attempts, limit elapsed time, time out individual runs, or cancel the search.
[Recovery and budgets](docs/RUNTIME.md) · [Stop and resume example](examples/budgeted_search.py)

## Benchmark results

Rebuild the CPU and GPU table from saved timings with the Python standard library.
The command checks the recorded jobs and timing data before computing medians.

```bash
python -m benchmarks.workflow_report
```

Each timed search evaluated four configurations four times each and audited
the winner three times. The table shows median seconds across three matched
seeds on one host with an NVIDIA A100 PCIe 40 GB.

| Simulated paths per training batch / evaluation | NumPy, 1 worker | NumPy, 4 workers | Original CUDA | Optimized CUDA |
| --- | ---: | ---: | ---: | ---: |
| 128 / 2,048 | 1.032 s | 0.742 s | 4.625 s | 0.923 s |
| 4,096 / 32,768 | 16.720 s | 8.865 s | 5.264 s | 3.604 s |

Four CPU workers won the smaller workload. On the larger one, optimized CUDA
was **2.57× faster** than four CPU workers and **4.64× faster** than one.
Speedups use the median of the paired ratios. The seven financial measures
agreed within the study tolerances.

Times include setup, transfers, training, scheduling, writes, and audit.
Including interpreter startup and exit changes the small CUDA time to
1.165 s versus 1.124 s for one CPU worker.
[Timings, profiles, and reproduction](docs/evidence/cuda-launch-2026-11-04/README.md)

On a separate Apple M5, a single worker took 8.913 s with NumPy, 5.791 s
with reused NumPy arrays, and 2.873 s with C++ for the larger search and audit
(medians over three seeds). Each selected the same settings for each seed.
[CPU training study](docs/evidence/cpu-training-2026-11-28/README.md)

## C++ and CUDA support

- **CPU** — Use `--backend numpy_reuse` to reuse buffers. For native loss and
  gradients, install with `python -m pip install ./native` (C++20, CMake 3.20+)
  and use `--backend native`. The [C++ accounting library](native/README.md)
  also computes profit and loss, costs, and turnover on batches or a single ledger.
- **GPU** — CUDA keeps prices, positions, gradients, and updates on the device.
  The optimized small-batch path combines training operations into four kernel
  launches per step. [CUDA setup](docs/CUDA_WORKFLOW.md) · [GPU accounting study](docs/evidence/cuda-resident-2026-11-04/README.md)

```bash
python -m pip install -e '.[benchmark,cuda13]'
python -m examples.hedging --backend cuda --workers 1 --configs 4 --output results/hedging-cuda
```

## Persistent workers

[`WorkerPool`](docs/WORKER_POOLS.md) reuses processes and CUDA contexts across
searches and audits. Each evaluation starts with fresh weights and paths.
[Repeated-run timings](docs/PERSISTENT_BENCHMARK.md) are pending.

## Development

```bash
python -m pip install -e '.[dev,benchmark]'
python -m pytest -q
ruff check .
ruff format --check .
python -m build
```

[Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Design and research references](DESIGN.md)

Maintained by Ken Cheng. [MIT License](LICENSE)
