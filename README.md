# Aster

Aster runs parallel hyperparameter searches for noisy simulations. It compares
candidates on shared scenarios, stops weaker candidates early, and audits the
winner on fresh samples. The Python 3.11+ core has no runtime dependencies.

**Which model would you choose after 96 training runs?** In 1,000
[synthetic searches with near ties](docs/MATCHED.md), comparing three
finalists on fresh runs cut mean regret by **25.2%** versus splitting the
budget evenly. Regret is the expected loss above the best candidate in
the pool. Moving the optimum toward noisier candidates erased the gain.
Across [384 neural hedge searches](docs/MATCHED.md#neural-hedges) there
was no clear improvement in test error. The selector is opt-in.

When the goal is to save work, [racing](docs/RESULTS.md) used **52.3% fewer
training runs** in a simulated options market. Racing and a fixed budget
picked the same settings on all 20 seeds. In a [near-tie test](docs/RESULTS.md#diagnostics-where-pruning-can-lose),
racing discarded a true optimum in 11 of 20 runs.

[How racing works](DESIGN.md) · [Reproduce the studies](docs/BENCHMARKING.md) · [Project website](https://aster-hpo.vercel.app/)

## Run a search

From the repository root, compare fixed and adaptive budgets on four neural
hedges. Each training run uses new weights and simulated price paths.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[benchmark]'
python -m examples.hedging --workers 2 --configs 4 --output results/hedging-pilot
```

The fixed budget trains each hedge nine times. Racing can stop after three.
Both methods audit their winners on eight fresh runs. Compare `replications`,
`search_wall_seconds`, and `audit_mean` (mean squared hedging error) in
`results/hedging-pilot/summary.json`. Use a new output directory for each run.

For a [strategy comparison](examples/hedging_controls.py), run
`python -m examples.hedging_controls`. With seed 42 and 2,048 held-out paths,
Black–Scholes delta hedging had lower error (0.000385) than a fixed neural
hedge (0.000528) or no hedge (0.014849), including transaction costs.

## Use your own simulation

Return a finite loss per replication. This example shares a random target
across candidates at each replication index. Save it as a Python file so
the worker processes can import the objective.

```python
import random

from aster_hpo import Float, ReplicationRace, Study, audit, sample_configs


def loss(config, replication):
    target = random.Random(replication.scenario_seed).gauss(0.25, 0.1)
    return (config["x"] - target) ** 2


if __name__ == "__main__":
    configs = sample_configs({"x": Float(-2, 2)}, count=16, seed=17)
    study = Study(configs, scheduler=ReplicationRace((3, 9, 27)), workers=2, seed=17)
    result = study.optimize(loss)
    if result.best_trial is not None:
        winner = result.best_trial.config
        checked = audit(loss, winner, replications=100, seed=17)
        print(winner, checked.mean, checked.standard_error)
```

Only candidates that reach the final checkpoint can win. The
[scheduler](src/aster_hpo/schedulers.py) compares paired losses at each
earlier checkpoint. [Full budget and ASHA](docs/BASELINES.md) provide
fixed and rank-based alternatives.

To spend exactly 96 calls, replace the study above with this example
inside the same main block. The first round costs 36 calls. Three finalists
receive 20 new runs each. The audit has its own budget.

```python
from aster_hpo.selection import paired_search

pool = configs[:6]
result = paired_search(loss, pool, budget=96, pilot=6, finalists=3, seed=17)
winner = pool[result.winner]
print(winner, audit(loss, winner, replications=100, seed=17).mean)
```

The [runtime](docs/RUNTIME.md) supports SQLite recovery, cancellation and
per-run timeouts. See the [stop and resume example](examples/budgeted_search.py)
or [reuse worker processes](docs/WORKER_POOLS.md) across studies.

## Benchmark results

Rebuild this table from [saved A100 results](docs/evidence/cuda-launch-2026-11-04/README.md)
with the standard library. No GPU or package installation is needed.

```bash
python -m benchmarks.workflow_report
```

Each search used four configurations, four training runs per configuration
and three independent audits of the winner. Times are medians over three
seeds on one host with an NVIDIA A100 PCIe 40 GB. They include setup,
transfers, search, writes and audit, excluding interpreter startup and exit.

| Paths per training batch / evaluation | NumPy, 1 worker | NumPy, 4 workers | Original CUDA | Optimized CUDA |
| --- | ---: | ---: | ---: | ---: |
| 128 / 2,048 | 1.032 s | 0.742 s | 4.625 s | 0.923 s |
| 4,096 / 32,768 | 16.720 s | 8.865 s | 5.264 s | 3.604 s |

Four CPU workers won the smaller workload. On the larger one, optimized
CUDA was **2.57× faster** than four workers by median paired ratio.
All seven financial metrics agreed within the study tolerances.

On an [Apple M5](docs/evidence/cpu-training-2026-11-28/README.md), the larger
workload took one worker 8.913 s with NumPy, 5.791 s with reused arrays
and 2.873 s with C++ (three-seed medians). Use `--backend numpy_reuse` or
[install the C++20 extension](native/README.md) for `--backend native`.

[CUDA setup](docs/CUDA_WORKFLOW.md#install-and-run) · [Contributing and tests](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [MIT License](LICENSE)
