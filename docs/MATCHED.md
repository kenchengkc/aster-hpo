# Selection at fixed work

Does a fresh comparison of finalists reduce the loss from picking a bad
configuration? The primary comparison is paired selection versus uniform
on shared near ties. The primary measure is mean pool regret. Report every
noise model, including ones where the procedure loses.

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
A common shock cancels before measuring uncertainty. The penalty can also
favor a quieter candidate over a better one. It has no confidence guarantee.

The three-place shortlist, penalty and fresh comparison were chosen after
exploratory simulations comparing two and three finalists. The following
runs use new seeds. Keep the existing defaults.

## Measurements

- **Synthetic.** Use 1,000 optimizer seeds, 30000–30999, on each of the four
  existing noise models and a shifted variant of near ties with mean
  `0.02 × (x − 1.4)²`. Run shared and independent scenarios. Compare the
  winner’s expected loss to the best true mean in the same pool. Also count
  regret above 0.005 and loss of all optima during screening. The tolerance
  equals the increase from x = 0 to x = 0.5 on the original near ties.
- **Neural hedges.** Use width eight, 256 training steps, 256 paths per step
  and 2,048 evaluation paths in the existing simulated market. Run the
  original learning-rate and regularization ranges on seeds 40000–40191.
  Separately, sample each on a log scale within a factor of 1.25 of the
  control values 0.03 and 0.0001 on seeds 41000–41191. Lock all winners
  before measuring mean squared error on 24 new training runs each.

Methods share identical draws for the same candidate, seed, phase and index.
Each method pays for its own calls. Caching avoids duplicate training.
Compare paired differences at the optimizer-seed level. Report descriptive
95% t intervals only when observed differences vary. Secondary comparisons
are exploratory. There is no equal-wall-time or trading-performance claim.
