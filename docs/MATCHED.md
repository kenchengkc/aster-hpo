# Selection at fixed work

**At 96 evaluations per search, paired selection reduced mean regret
by 25.2% on shared near ties.** Regret measures how much worse the
chosen candidate is than the best in the same pool, using their true
expected losses. The gain vanished when we moved the optimum. Keep
the selector opt-in.

## Use the selector

This spends exactly 96 runs on six candidates: 36 in the first round, then
20 fresh runs for each of three finalists. The audit has its own budget.
Replace the study in the [README example](../README.md#use-your-own-simulation)
with these lines, inside the same main block.

```python
from aster_hpo.selection import paired_search

pool = configs[:6]
result = paired_search(loss, pool, budget=96, pilot=6, finalists=3, seed=17)
winner = pool[result.winner]
print(winner, audit(loss, winner, replications=100, seed=17).mean)
```

## Synthetic results

These five methods used the same 1,000 pools and shared scenarios.
The [original plan](https://github.com/kenchengkc/aster-hpo/blob/e262be48b7c8ded9b8ef09c3be70dd4313aeb51e/docs/MATCHED.md)
specified paired versus uniform on near ties as the primary comparison.

| Method | Mean regret | Regret > 0.005 | Optimum discarded in pilot |
| --- | ---: | ---: | ---: |
| Uniform | 0.01982 | 628 | 0 |
| Race | 0.01986 | 627 | 109 |
| Mean | 0.01642 | 566 | 422 |
| Paired | 0.01483 | 530 | 391 |
| Pooled | 0.01628 | 570 | 391 |

Paired beat uniform on 339 seeds, tied on 442 and lost on 219.
The mean difference was −0.00499 with a paired 95% interval of
[−0.00636, −0.00361]. Against mean-only screening the difference was
−0.00159 [−0.00241, −0.00076]. Against reusing pilot data to choose
the winner it was −0.00144 [−0.00216, −0.00073]. These comparisons
share seeds and do not add up to a decomposition of the total gain.

**Where it fails.** Moving the optimum from 0 to 1.4 changed the difference
versus uniform to −0.00051 [−0.00301, 0.00200]. Paired missed the target
480 times against 446 for uniform. With independent scenarios at the
shifted optimum it raised mean regret by 0.00784 [0.00431, 0.01136].
Racing also beat paired under shared heavy-tailed noise. See
[all ten cases](evidence/matched/synthetic/summary.json).

The [near-tie model](../benchmarks/synthetic.py) multiplies a common
shock by `1 + 0.2x` and adds independent noise of standard deviation 0.2.
When scenarios are shared, the variance of a loss difference is
`0.04(xᵢ − xⱼ)² + 0.08`. This penalizes candidates far from their peers.
With independent shocks the variance becomes
`(1 + 0.2xᵢ)² + (1 + 0.2xⱼ)² + 0.08`, which favors quieter candidates.
The independent cases test sensitivity to losing the common shock.

## Neural hedges

Paired selection showed **no clear gain** on the simulated market.
Each search trained six candidate hedges. Each winner then went through
24 fresh training and evaluation runs. Both rows report mean squared
hedging error multiplied by one million. Lower is better.

| Search range | Uniform | Paired | Paired minus uniform, 95% interval | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| [Broad](evidence/matched/hedging) | 430.503 | 430.500 | −0.003 [−0.043, 0.037] | 5 / 185 / 2 |
| [Narrow](evidence/matched/hedging_local) | 537.256 | 537.162 | −0.093 [−0.381, 0.195] | 20 / 156 / 16 |

In 183 of 192 broad searches, all five methods chose the same hedge.
Compared with mean-only screening, the paired score changed the finalist
set in just 3 broad searches and 27 narrow searches. It changed the winner
in zero and three searches, respectively. Each range covers a different
pool distribution. Compare methods within each row.

The two runs used 64,869 distinct fits after caching shared work.
Each method still spent 96 search calls per seed and 24 for its audit.
All candidates used independent initialization and training paths.
Candidates shared the evaluation paths within a replication.

## Design

Each method spends 96 evaluations. All six candidates share a six-run pilot.
The remaining 60 calls divide evenly among any two through six survivors.
At least two advance so those calls can affect the choice.

| Method | Who advances | Who wins |
| --- | --- | --- |
| Uniform | All six | Lowest mean across both rounds |
| Race | Pilot race survivors and at least the two lowest means | Lowest mean across both rounds |
| Mean | Three lowest pilot means | Lowest fresh mean |
| Paired | Three lowest paired scores | Lowest fresh mean |
| Pooled | Same as paired | Lowest mean across both rounds |

Race applies Aster’s two-standard-error rule at one synchronized checkpoint.
The floor of two and redistribution adapt the existing asynchronous scheduler
to a fixed budget. Mean isolates the role of the score. Pooled isolates the
effect of reusing pilot observations for the final decision.

For each candidate, take its difference in loss against a peer on each
shared scenario. Add one standard error to the mean difference. The worst
such value across peers, including self, is the score. Lower is better.
An additive shock shared equally by both candidates cancels. The penalty
can favor a quieter candidate over a better one. It has no confidence
guarantee.

The three-place shortlist, penalty and fresh comparison were chosen after
exploratory simulations comparing two and three finalists. The following
runs use new seeds. The public [selector](../src/aster_hpo/selection.py)
shares scenario seeds. Objectives must use them to generate comparable
inputs. Failed trials stop the search. The two rounds do not retry.

[Kim and Nelson](https://users.iems.northwestern.edu/~nelsonb/Publications/KimNelsonKN.pdf)
study sequential selection with common random numbers.
[Saad, Blanchard and Verzelen](https://proceedings.neurips.cc/paper_files/paper/2023/file/e82ef7865f29b40640f486bbbe7959a7-Paper-Conference.pdf)
study covariance-aware selection at fixed confidence. Aster fixes the
number of calls and measures the resulting errors empirically.

## Measurements

- **Synthetic.** Use 1,000 optimizer seeds, 30000–30999, on each of the four
  existing noise models and a shifted variant of near ties with mean
  `0.02 × (x − 1.4)²`. Run shared and independent scenarios. Compare the
  winner’s expected loss to the best true mean in the same pool. Also count
  regret above 0.005 and loss of all optima during screening. The tolerance
  equals the increase from x = 0 to x = 0.5 on the original near ties.
- **Neural hedges.** Use width eight, 256 training steps, 256 paths per step
  and 2,048 evaluation paths in the existing simulated market. Run the
  log-uniform learning rates (0.003–0.1) and regularization (10⁻⁶–10⁻³)
  on seeds 40000–40191.
  Separately, sample each on a log scale within a factor of 1.25 of the
  control values 0.03 and 0.0001 on seeds 41000–41191. Lock all winners
  before measuring mean squared error on 24 new training runs each.

Methods share identical draws for the same candidate, seed, phase and index.
Each method pays for its own calls. Caching avoids duplicate training.
Compare paired differences at the optimizer-seed level. Report descriptive
95% t intervals only when observed differences vary. Secondary comparisons
are exploratory. There is no equal-wall-time or trading-performance claim.

## Reproduce

Install `python -m pip install -e '.[benchmark]'` from this checkout.
The report checks the archive digest and reconstructs the decisions.
It regenerates synthetic losses from seeds. For neural hedges it reads
the saved per-run losses, so replay requires no training. Use
`--baseline mean` or `--baseline pooled` to change the comparison.

```sh
for suite in synthetic hedging hedging_local; do
  python -m benchmarks.matched report --output "docs/evidence/matched/$suite"
done
python scripts/render_selection.py
```

To collect new results, use empty directories. Add `--resume` to
continue an interrupted run with the same code and settings.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.matched synthetic --output results/synthetic --seeds 1000 --workers 2
python -m benchmarks.matched hedging --output results/hedging --seeds 192 --workers 6
python -m benchmarks.matched hedging_local --output results/hedging_local --seeds 192 --workers 6
```

The manifests record local revision `04539fe`. Its Git tree
`a4d195706252add13f632ed1345039d49294b9f4` matches the
[public benchmark commit](https://github.com/kenchengkc/aster-hpo/commit/e262be48b7c8ded9b8ef09c3be70dd4313aeb51e).
The report later gained stricter replay checks and a selectable baseline.
Runs used an Intel Xeon Platinum 8573C under Linux x86-64, CPython
3.12.16, NumPy 2.3.5 and SciPy 1.17.0.
