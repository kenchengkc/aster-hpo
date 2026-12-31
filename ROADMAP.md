# Roadmap

The [changelog](CHANGELOG.md) tracks implemented features. These open
questions guide future experiments and runtime work.

## Scheduling and inference

- Compare racing, ASHA and full budgets at equal wall time and equal compute.
  Compare with [fixed-budget selection](docs/MATCHED.md), especially when
  the best candidate has higher variance. Measure time to a prespecified target.
- Test sensitivity to completion order, runtime correlated with loss, larger
  candidate pools, and stochastic volatility. Start with the
  [near-tie failures](docs/RESULTS.md#diagnostics-where-pruning-can-lose).
- Identify assumptions that support sequential stopping guarantees.
- Compare with Ray Tune and Optuna TPE while separating proposer, scheduler,
  and executor effects. The [current Ray test](docs/BASELINES.md) covers only
  single-bracket stopping decisions.

## Runtime and hardware

- Use the [A100 batch measurements](docs/evidence/a100-followup-2026-12-31/README.md)
  to estimate CPU and CUDA costs. Test backend selection on new seeds and
  batch sizes, including the change in CUDA execution above 512 paths.
- Profile larger batches before extending [CUDA fusion](docs/CUDA_WORKFLOW.md).
  Check numerical agreement and total search and audit time on more hardware.
- Account for CPU time outside the objective and for interrupted attempts
  before enforcing compute budgets.
- Define decision ordering for concurrent replications of the same candidate.
  Explore journal migrations, event replay and multi-machine coordination.

Publish the protocol, raw records and limitations with each result. See the
[reproduction guide](docs/BENCHMARKING.md) for the existing comparisons.
