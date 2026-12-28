# How Aster allocates simulation runs

A simulation can rank two configurations differently on different random
samples. Aster spends more runs on close calls and stops candidates whose
losses look consistently worse. Each run keeps the same training budget and
simulation resolution. The scheduler changes how often a candidate runs.

## What counts as a replication?

In the [hedging example](benchmarks/hedging.py), a replication trains a fresh
network and measures mean squared terminal hedging error on new price paths.
A thousand paths evaluated with the same network still count as **one**
training replication. The loss includes the cost of opening, rebalancing,
and closing the hedge. [Market and training assumptions](docs/RESULTS.md#workload-and-controls) · [Deep Hedging](https://arxiv.org/abs/1802.03042)

By default, candidates share a scenario seed for each replication index.
A market shock that hurts both candidates can then cancel out of the loss
difference. The benefit depends on how the losses move together.
Training seeds depend on the configuration, and audit seeds use a separate
phase. See [Replication.create](src/aster_hpo/core.py) and the research on
[common random numbers](https://arxiv.org/abs/1910.09259).

## How the scheduler decides

The [coordinator](src/aster_hpo/runtime.py) accepts results as workers
finish. At most one replication per candidate runs at a time. When new
results arrive, the [racing policy](src/aster_hpo/schedulers.py) revisits
earlier candidates too. A slower peer can change which candidate looks best.

1. Find the largest nonterminal checkpoint that the candidate and at least
   one eligible peer have reached. For a checkpoint of size `n`, use the
   first `n` losses of each trial.
2. Choose the peer with the lowest mean loss at that checkpoint. Break ties
   by trial ID. Exclude failed and pruned peers.
3. Subtract the peer's loss from the candidate's loss at each matched index.
   Stop the candidate if the mean difference minus `z` times its standard
   error exceeds the tolerance. Defaults are `z = 2` and zero tolerance.

For example, paired differences of 1, 2, and 3 have mean 2 and standard
error about 0.58. The lower estimate is about 0.85, so the default rule
stops that candidate. Aster records the peer, indices, estimates, and
decision. It compares each candidate, peer, and checkpoint combination once.
[Scheduler tests](tests/test_schedulers.py)

The rule is a heuristic. Repeated checks and adaptive peer selection prevent
a nominal confidence interpretation. In the [near-tie diagnostic](docs/RESULTS.md#diagnostics-where-pruning-can-lose)
with shared scenarios and forward candidate order, racing pruned a true
optimum in **11 of 20** runs. [Full budget and ASHA](docs/BASELINES.md)
provide comparison policies on the same candidate pool.

## What survives a crash?

With storage enabled, one coordinator owns the [SQLite journal](src/aster_hpo/storage.py).
It records an attempt before dispatch and commits the accepted observation,
trial state, queue, and pruning decisions together. An interrupted attempt can
run again with the same seeds. The coordinator rejects duplicate and stale
results, so each observation counts once. Objectives must tolerate retries.
[Recovery tests](tests/test_recovery.py) · [Timeouts and cancellation](docs/RUNTIME.md)

## How to interpret a result

Only trials that reached the replication cap can win. The [audit](src/aster_hpo/core.py)
checks the selected configuration on fresh replications. Report its cost
separately from search time.

In the [CPU study](docs/RESULTS.md), all four policies picked the same
configuration within each of 20 seeds. That made every paired audit
difference zero. The corrected analysis marks the comparison as
`degenerate` because those differences provide no estimate of variability
for the planned t bound.

The [CPU training](docs/evidence/cpu-training-2026-11-28/README.md) and
[CUDA](docs/evidence/cuda-launch-2026-11-04/README.md) studies ask a different
question. They hold the workload fixed to measure how quickly each backend
can run it. Their timing ratios do not measure the benefit of pruning.
