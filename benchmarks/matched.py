"""Compare selectors at fixed work. Each process owns an entire optimizer seed."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import multiprocessing
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from aster_hpo import Float, Replication, ReplicationRace, sample_configs
from aster_hpo.core import Observation, Trial
from aster_hpo.runtime import thread_limits
from aster_hpo.schedulers import RacePolicy
from aster_hpo.selection import _shortlist

from .common import create_experiment, environment, read_json, write_json
from .hedging import HedgingObjective, Market, hedging_pool
from .protocol import source_fingerprint
from .selection_analysis import summarize
from .synthetic import CASES, SyntheticObjective, expected_loss, pool

COUNT, PILOT, FINALISTS = 6, 6, 3
BUDGET, AUDITS = 96, 24
EPSILON = 0.005
MARKET = Market(epochs=256, batch_paths=256, evaluation_paths=2048)
METHODS = ("uniform", "race", "mean", "paired", "pooled")
SYNTHETIC = [case + suffix for case in (*CASES, "shifted") for suffix in ("", "_independent")]


HEDGING = ("hedging", "hedging_local")
START = {"synthetic": 30000, "hedging": 40000, "hedging_local": 41000}


def _configs(case, seed):
    if case == "hedging":
        pool_ = hedging_pool(seed, COUNT)
    else:
        # A factor of 1.25 either side of examples.hedging_controls.NEURAL_CONFIG.
        space = {
            key: Float(value / 1.25, value * 1.25, log=True)
            for key, value in (("learning_rate", 0.03), ("regularization", 0.0001))
        }
        pool_ = sample_configs(space, count=COUNT, seed=seed)
    return [{**c, "width": 8} for c in pool_]


def _race(configs, observations):
    """One synchronized race checkpoint. Retain at least two for a real comparison."""
    trials = [
        Trial(i, c, observations=row)
        for i, (c, row) in enumerate(zip(configs, observations, strict=True))
    ]
    policy = RacePolicy(ReplicationRace((PILOT, BUDGET)))
    dropped = {d["trial_id"] for d in policy.decisions(trials) if d["action"] == "prune"}
    order = sorted(range(COUNT), key=lambda i: (trials[i].mean, i))
    return [i for i in order if i not in dropped or i in order[:2]]


def _synthetic(case):
    # Stress the assumption that quieter candidates tend to be better.
    if case == "shifted":

        def truth(config):
            return 0.02 * (config["x"] - 1.4) ** 2

        noisy = SyntheticObjective("near_ties")

        def objective(config, replication):
            return noisy(config, replication) - expected_loss("near_ties", config) + truth(config)

        return objective, truth
    return SyntheticObjective(case), lambda config: expected_loss(case, config)


def campaign(case, seed, *, objective=None, saved=None):
    """Cache duplicate draws across methods, charging each its full logical work."""
    if case in HEDGING:
        configs = _configs(case, seed)
        default = HedgingObjective(MARKET)
    else:
        configs = pool(seed, COUNT)
        default, truth = _synthetic(case.removesuffix("_independent"))
    if any(c in configs[:i] for i, c in enumerate(configs)):
        raise ValueError("Duplicate candidate")
    draws = {phase: [[] for _ in configs] for phase in ("search", "finalist", "audit")}
    shared = not case.endswith("_independent")

    def take(phase, i, count):
        values = draws[phase][i]
        while len(values) < count:
            index = len(values)
            if saved is None:
                rep = Replication.create(seed, configs[i], index, phase, shared)
                value = float((objective or default)(configs[i], rep))
            else:
                try:
                    value = saved[phase][i][index]
                except (KeyError, IndexError, TypeError) as exc:
                    raise ValueError("Missing replication") from exc
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError("Expected finite loss")
            if case in HEDGING and value < 0:
                raise ValueError("MSE cannot be negative")
            values.append(value)
        return values[:count]

    pilot = [take("search", i, PILOT) for i in range(COUNT)]
    observations = [
        [
            Observation(Replication.create(seed, configs[i], j, "search", shared), x, 0, 0)
            for j, x in enumerate(row)
        ]
        for i, row in enumerate(pilot)
    ]
    paired = list(_shortlist(pilot, FINALISTS, 1.0)[0])
    screens = {
        "uniform": list(range(COUNT)),
        "race": _race(configs, observations),
        "mean": list(_shortlist(pilot, FINALISTS, 0.0)[0]),
        "paired": paired,
        "pooled": paired,
    }
    methods = {}
    for method, retained in screens.items():
        size, remainder = divmod(BUDGET - COUNT * PILOT, len(retained))
        if remainder:
            raise ValueError("Uneven finalist budget")
        fresh = {i: take("finalist", i, size) for i in retained}
        pooled = method in {"uniform", "race", "pooled"}
        winner = min(
            retained, key=lambda i: statistics.mean((pilot[i] if pooled else []) + fresh[i])
        )
        methods[method] = {
            "winner": winner,
            "retained": retained,
            "calls": sum(map(len, pilot)) + sum(map(len, fresh.values())),
        }
    # Nothing below can change the allocations or winners.
    record = {"seed": seed, "case": case, "methods": methods, "draws": draws}
    if case in HEDGING:
        for row in methods.values():
            row["loss"] = statistics.mean(take("audit", row["winner"], AUDITS))
    else:
        means = [truth(c) for c in configs]
        optimum = min(means)
        record["optimum"] = [i for i, x in enumerate(means) if x == optimum]
        for row in methods.values():
            row["loss"] = means[row["winner"]] - optimum
    return record


def replay(record):
    """Recompute synthetic outcomes from the seed, and hedges from their loss panel."""
    case, seed = record["case"], record["seed"]
    if case in HEDGING:
        if not isinstance(record.get("draws"), dict):
            raise ValueError("Missing audit panel")
        actual = campaign(case, seed, saved=record["draws"])
    else:
        actual = campaign(case, seed)
        if "draws" not in record:
            del actual["draws"]
    if record != actual:
        raise ValueError("Record differs from replay")


def _job(spec):
    path, case, seed = spec
    record = campaign(case, seed)
    if case not in HEDGING:
        # Synthetic draws regenerate exactly from the seed and source.
        del record["draws"]
    write_json(path, record)


def _summary(manifest, records, baseline="uniform"):
    return summarize(
        records,
        cases=manifest["cases"],
        seeds=manifest["seeds"],
        methods=METHODS,
        budget=BUDGET,
        epsilon=EPSILON,
        baseline=baseline,
    )


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_archive(output, *, baseline="uniform"):
    output = Path(output)
    manifest = read_json(output / "manifest.json")
    expected = _design(manifest["suite"], len(manifest["seeds"]))
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("Archive design differs from benchmark")
    path = output / "records.jsonl.gz"
    if _sha(path) != manifest["records_sha256"]:
        raise ValueError("Record digest mismatch")
    with gzip.open(path, "rt") as handle:
        records = [json.loads(line) for line in handle]
    for row in records:
        replay(row)
    return _summary(manifest, records, baseline)


def _design(suite, seeds):
    if suite not in START or type(seeds) is not int or seeds < 1:
        raise ValueError("Expected suite and positive seed count")
    start = START[suite]
    return {
        "suite": suite,
        "kind": "matched-v1",
        "cases": [suite] if suite in HEDGING else SYNTHETIC,
        "seeds": list(range(start, start + seeds)),
        "methods": list(METHODS),
        "pool": COUNT,
        "pilot": PILOT,
        "finalists": FINALISTS,
        "budget": BUDGET,
        "epsilon": EPSILON,
        "market": asdict(MARKET),
        "width": 8,
        "audits": AUDITS,
    }


def run(output, *, suite, seeds, workers, resume=False):
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive worker count")
    manifest = {**_design(suite, seeds), "source": source_fingerprint(), "workers": workers}
    output = Path(output)
    if resume:
        old = read_json(output / "manifest.json")
        current = environment()
        if any(old.get(k) != v for k, v in manifest.items()) or any(
            old["environment"].get(k) != current[k]
            for k in ("python", "platform", "dependencies", "thread_environment")
        ):
            raise ValueError("Run settings changed")
    else:
        create_experiment(output, manifest)
    specs = [
        (output / "runs" / f"{case}-{seed}.json", case, seed)
        for case, seed in itertools.product(manifest["cases"], manifest["seeds"])
    ]
    pending = [s for s in specs if not s[0].exists()]
    with thread_limits(1):
        if workers == 1:
            for spec in pending:
                _job(spec)
        else:
            with ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("spawn")
            ) as ex:
                for done, _ in enumerate(ex.map(_job, pending), 1):
                    if done % 16 == 0 or done == len(pending):
                        print(f"{done}/{len(pending)} seeds complete", flush=True)
    records = []
    for path, case, seed in specs:
        row = read_json(path)
        if (case, seed) != (row["case"], row["seed"]):
            raise ValueError("Mismatched run identity")
        if resume or case in HEDGING:
            replay(row)
        records.append(row)
    summary = _summary(manifest, records)
    data = output / "records.jsonl.gz"
    with gzip.GzipFile(filename=str(data), mode="wb", mtime=0) as handle:
        for row in records:
            handle.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
    metadata = read_json(output / "manifest.json")
    write_json(output / "manifest.json", {**metadata, "records_sha256": _sha(data)})
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=[*START, "report"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--baseline", choices=METHODS, help="Reference for paired differences (report only)"
    )
    args = parser.parse_args()
    if args.suite == "report":
        print(
            json.dumps(
                summarize_archive(args.output, baseline=args.baseline or "uniform"), indent=2
            )
        )
    else:
        if args.baseline:
            parser.error("--baseline applies only to report")
        run(
            args.output,
            suite=args.suite,
            seeds=args.seeds,
            workers=args.workers,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
