"""Tune a midpoint threshold on six consecutive quote blocks and audit on the last two."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from aster_hpo_native import replay

from aster_hpo import FullBudget, Study, audit
from benchmarks.common import write_json

SEARCH_BLOCKS = 6
AUDIT_BLOCKS = 2
BLOCKS = SEARCH_BLOCKS + AUDIT_BLOCKS


@dataclass(frozen=True)
class ReplayLoss:
    tape: Path
    delay_ns: int
    cost_rate: float
    slippage_ticks: int

    def __call__(self, config, replication):
        quotes = np.load(self.tape, mmap_mode="r", allow_pickle=False)
        index = replication.index + (SEARCH_BLOCKS if replication.phase == "audit" else 0)
        start = index * len(quotes) // BLOCKS
        stop = (index + 1) * len(quotes) // BLOCKS
        result = replay(
            quotes[start:stop],
            threshold_ticks=config["threshold_ticks"],
            delay_ns=self.delay_ns,
            cost_rate=self.cost_rate,
            slippage_ticks=self.slippage_ticks,
        )
        return -result["pnl"]


def synthetic_quotes():
    rng = np.random.default_rng(17)
    timestamps = rng.integers(0, 2001, size=80_000).cumsum()
    bids = 100_000 + rng.integers(-4, 5, size=len(timestamps)).cumsum()
    return np.column_stack((timestamps, bids, bids + 2)).astype(np.int64, copy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--tape", type=Path, help="int64 .npy quotes, defaults to synthetic quotes")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--delay-ns", type=int, default=1000)
    parser.add_argument("--cost-rate", type=float, default=1e-6)
    parser.add_argument("--slippage-ticks", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    tape = args.tape or output / "quotes.npy"
    if args.tape is None:
        np.save(tape, synthetic_quotes())
    quotes = np.load(tape, mmap_mode="r", allow_pickle=False)
    if quotes.ndim != 2 or quotes.shape[1] != 3 or len(quotes) < 2 * BLOCKS:
        parser.error(f"expected at least {2 * BLOCKS} rows of timestamp, bid and ask")
    if np.any(quotes[1:, 0] < quotes[:-1, 0]):
        parser.error("timestamps must be nondecreasing across blocks")

    objective = ReplayLoss(tape.resolve(), args.delay_ns, args.cost_rate, args.slippage_ticks)
    configs = [{"threshold_ticks": x} for x in (1, 2, 3, 4)]
    study = Study(configs, scheduler=FullBudget(SEARCH_BLOCKS), workers=args.workers, seed=17)
    result = study.optimize(objective)
    result.save(output / "search.json")
    for trial in result.trials:
        for observation in trial.observations:
            if observation.error:
                raise RuntimeError(observation.error)
    winner = result.best_trial.config
    write_json(output / "winner.json", winner)
    checked = audit(objective, winner, replications=AUDIT_BLOCKS, seed=17)
    write_json(output / "audit.json", asdict(checked))
    summary = {
        "tape": str(tape),
        "synthetic": args.tape is None,
        "events": len(quotes),
        "delay_ns": args.delay_ns,
        "cost_rate": args.cost_rate,
        "slippage_ticks": args.slippage_ticks,
        "winner": winner,
        "audit_pnl_ticks_per_block": -checked.mean,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
