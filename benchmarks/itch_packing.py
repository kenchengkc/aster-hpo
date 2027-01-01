"""Tune simulated MoldUDP64 packet grouping on one minute and audit on the next."""

import argparse
import hashlib
import math
import statistics
import time
from pathlib import Path

import aster_hpo_native as native
import numpy as np

from aster_hpo import FullBudget, RunBudget, Study, __version__, audit

from .common import digest, environment, read_json, write_json
from .itch_bench import OPEN_NS, describe, summarize_measurement, verify
from .itch_reference import reference_itch

MINUTE = 60_000_000_000
CONTROL = {"max_messages": 1, "max_wait_ns": 0}
CONFIGS = [
    {"max_messages": count, "max_wait_ns": wait}
    for count in (2, 8, 24)
    for wait in (0, 1_000, 5_000)
]
SEARCH_REPEATS = 6
AUDIT_BLOCKS = 4
AUDIT_SPEEDS = (60, 1)


def _describe(data, start):
    info = describe(data, start)
    if info["last_ns"] >= start + MINUTE:
        raise ValueError("Input extends past the end of its minute")
    return dict(info, start_ns=start)


def _contract(opening, extended):
    if len(extended) <= len(opening) or not np.array_equal(extended[: len(opening)], opening):
        raise ValueError("Holdout file must extend the exact opening tape")
    search = _describe(opening, OPEN_NS)
    holdout = _describe(extended, OPEN_NS + MINUTE)
    if holdout["initial_messages"] != search["initial_messages"] + search["timed_messages"]:
        raise ValueError("Holdout prefix contains additional search messages")
    return {
        "search": search,
        "holdout": holdout,
        "configs": CONFIGS,
        "repeats": SEARCH_REPEATS,
        "audit_blocks": AUDIT_BLOCKS,
        "audit_speeds": list(AUDIT_SPEEDS),
        "native": native.build_info(),
        "aster_version": __version__,
        "numpy_version": np.__version__,
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in (
                "itch_packing.py",
                "itch_bench.py",
                "itch_reference.py",
                "itch_sample.py",
                "replay.py",
            )
        },
    }


def _ratio(row):
    return row["candidate"]["p99_ns"] / row["control"]["p99_ns"]


def _summary(rows):
    ratios = [_ratio(r) for r in rows]
    return {
        "pairs": len(rows),
        "wins": sum(ratio < 1 for ratio in ratios),
        "p99_geometric_ratio": math.exp(statistics.mean(math.log(r) for r in ratios)),
        **{
            side: {
                field: statistics.median(r[side][field] for r in rows)
                for field in ("packets", "p50_ns", "p99_ns", "p99_9_ns", "max_hold_ns")
            }
            for side in ("candidate", "control")
        },
    }


def measure_policy(data, info, reference, speed, config, *, trace_path=None):
    if trace_path is not None:
        config = {**config, "diagnose": True}
    run = native._core._measure_itch(
        data,
        start_ns=info["start_ns"],
        speed=speed,
        multicast=True,
        capture=True,
        **config,
    )
    pace = 0 if config.get("drain") else speed
    result, metrics, _ = summarize_measurement(run, info, "multicast", pace)
    verify(result, reference, capture=True)
    n = info["timed_messages"]
    if not run["packets"] <= n <= run["packets"] * config["max_messages"]:
        raise ValueError("Inconsistent datagram count")
    if not 0 <= run["max_hold_ns"] <= config["max_wait_ns"]:
        raise ValueError("Packet exceeded its planned deadline")
    if pace and metrics["p99_ns"] <= 0:
        raise ValueError("A positive p99 is required for the paired ratio")
    if trace_path is not None:
        from .itch_trace import trace_summary

        metrics["trace"] = trace_summary(run, trace_path, metrics["p99_ns"])
    return {
        **metrics,
        "packets": run["packets"],
        "max_hold_ns": run["max_hold_ns"],
        "mean_hold_ns": run["total_hold_ns"] / n,
    }


class PairedReplay:
    def __init__(self, data, info, reference, speed, folder):
        self.data = data
        self.info = info
        self.reference = reference
        self.speed = speed
        self.folder = folder

    def path(self, config, index):
        return self.folder / f"{config['max_messages']}-{config['max_wait_ns']}-{index}.json"

    def __call__(self, config, replication):
        order = ("control", "candidate") if replication.index % 2 == 0 else ("candidate", "control")
        row = {"index": replication.index, "first": order[0], "started_at": time.time()}
        for side in order:
            policy = CONTROL if side == "control" else config
            row[side] = measure_policy(self.data, self.info, self.reference, self.speed, policy)
        # Publish both timings before Aster commits the numeric loss. A retry
        # replaces an orphaned pair, never an already accepted observation.
        write_json(self.path(config, replication.index), row)
        return math.log(_ratio(row))

    def accepted(self, config, observations):
        rows = []
        for observation in observations:
            if observation.error:
                raise RuntimeError(observation.error)
            row = read_json(self.path(config, observation.replication.index))
            if row["index"] != observation.replication.index or not math.isclose(
                math.log(_ratio(row)), observation.loss, abs_tol=1e-12
            ):
                raise ValueError("Paired timings disagree with the study journal")
            rows.append(row)
        return rows


def _search(data, info, reference, output, identity, max_pairs):
    objective = PairedReplay(data, info, reference, 60, output / "pairs")
    study = Study(
        CONFIGS,
        scheduler=FullBudget(SEARCH_REPEATS),
        workers=1,
        seed=17,
        storage=output / "search.sqlite",
        objective_id=identity,
    )
    result = study.optimize(objective, budget=RunBudget(max_attempts=max_pairs))
    trials = []
    for trial in result.trials:
        rows = objective.accepted(trial.config, trial.observations)
        trials.append(
            {"config": trial.config, "runs": rows, "summary": _summary(rows) if rows else None}
        )
    report = {"study": identity, "trials": trials, "pairs": sum(len(t["runs"]) for t in trials)}
    if all(t.status == "complete" for t in result.trials):
        report["selected"] = result.best_trial.config
    write_json(output / "search.json", report)
    return report


def run(input_path, holdout, output, *, block=0, max_pairs=None):
    if not 0 <= block <= AUDIT_BLOCKS or (block and max_pairs is not None):
        raise ValueError(
            "Choose search (0) or an audit block (1 to 4). Only search supports max_pairs"
        )
    opening = np.memmap(input_path, mode="r", dtype=np.uint8)
    extended = np.memmap(holdout, mode="r", dtype=np.uint8)
    contract = _contract(opening, extended)
    identity = digest(contract)
    output = Path(output)
    manifest = output / "manifest.json"
    if manifest.exists():
        if read_json(manifest)["contract"] != contract:
            raise ValueError("Input, program or build changed. Use a new output directory")
    elif block:
        raise ValueError("Complete the search before an audit")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(manifest, {"contract": contract, "environment": environment()})

    search_path = output / "search.json"
    if search_path.exists() and not (output / "search.sqlite").is_file():
        raise ValueError(
            "Missing search journal. Restore the study directory or start in a new one"
        )
    if not block:
        return _search(
            opening, contract["search"], reference_itch(input_path), output, identity, max_pairs
        )

    search = read_json(search_path)
    if search.get("study") != identity or "selected" not in search:
        raise ValueError("Complete the search before an audit")
    selected = search["selected"]
    winner = min(
        search["trials"], key=lambda t: statistics.mean(math.log(_ratio(r)) for r in t["runs"])
    )
    if selected != winner["config"]:
        raise ValueError("Selected policy disagrees with the completed search")
    search_id = digest(search)
    path = output / f"audit-{block}.json"
    if path.exists():
        cached = read_json(path)
        if (
            cached.get("search") != search_id
            or cached.get("block") != block
            or cached.get("selected") != selected
        ):
            raise ValueError("Cached audit belongs to a different search or block")
        return cached
    reference = reference_itch(holdout)
    report = {"block": block, "search": search_id, "selected": selected, "speeds": {}}
    for speed in AUDIT_SPEEDS:
        folder = output / f"audit-{block}-{speed}"
        objective = PairedReplay(extended, contract["holdout"], reference, speed, folder)
        result = audit(
            objective,
            selected,
            replications=2,
            workers=1,
            seed=block,
            storage=folder / "audit.sqlite",
            objective_id=f"{search_id}-{speed}",
        )
        rows = objective.accepted(selected, result.observations)
        report["speeds"][str(speed)] = {"runs": rows, "summary": _summary(rows)}
    write_json(path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="input_path", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--block", type=int, default=0, help="0 searches, 1 through 4 audit the winner"
    )
    parser.add_argument("--max-pairs", type=int, help="limit new search pairs for this invocation")
    try:
        report = run(**vars(parser.parse_args()))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Packet study failed: {error}\n")
    if "trials" in report:
        print(f"{report['pairs']} search pairs saved")
    if "selected" in report:
        print("Selected", report["selected"])
    for speed, group in report.get("speeds", {}).items():
        print(f"{speed}x", group["summary"])


if __name__ == "__main__":
    main()
