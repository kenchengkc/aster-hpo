"""Evidence shared by CPU, CUDA and persistent-worker hedging benchmarks.

Keep numerical imports inside validation functions so cold runs include backend
startup and the archived timing report can run with the standard library.
"""

import hashlib
import importlib.metadata
import json
import math
import os
import sqlite3
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

from .common import digest, environment, read_json

ROOT = Path(__file__).resolve().parents[1]
RTOL = 1e-6
ATOL = 1e-8
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
METRICS = {
    "mse",
    "bias",
    "error_q05",
    "error_q50",
    "error_q95",
    "mean_transaction_cost",
    "mean_turnover",
}


def source_identity():
    """Fingerprint Python and native sources, including the shared CUDA header."""
    paths = set(ROOT.glob("src/aster_hpo/*.py")) | set(ROOT.glob("benchmarks/*.py"))
    paths.add(ROOT / "pyproject.toml")
    paths.add(ROOT / "native/pyproject.toml")
    paths.update(ROOT.glob("native/python/**/*.py"))
    for directory in (ROOT / "cuda", ROOT / "native"):
        paths.update(
            path
            for path in directory.rglob("*")
            if (
                path.suffix in {".cu", ".cuh", ".cpp", ".hpp", ".h", ".in"}
                or path.name == "CMakeLists.txt"
            )
            and not any(part in {"build", ".venv"} for part in path.relative_to(ROOT).parts)
        )
    files = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }
    return {"sha256": digest(files), "files": files}


def backend_environment():
    result = environment()
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name", "")
        if name.lower().startswith(("cupy", "nvidia-")):
            result["dependencies"][name] = distribution.version
    result["backend_environment"] = {
        key: os.environ.get(key)
        for key in (
            *THREAD_VARIABLES,
            "CUDA_VISIBLE_DEVICES",
            "CUDA_DEVICE_ORDER",
            "CUDA_HOME",
            "CUDA_PATH",
            "CUPY_CACHE_DIR",
            "CUPY_ACCELERATORS",
            "CUPY_CUDA_COMPILE_WITH_DEBUG",
            "CUPY_CACHE_IN_MEMORY",
            "CUDA_CACHE_PATH",
            "CUDA_CACHE_DISABLE",
        )
    }
    cache = Path(os.environ.get("CUPY_CACHE_DIR", Path.home() / ".cupy/kernel_cache"))
    result["cupy_disk_cache"] = {
        "path": str(cache),
        "exists": cache.is_dir(),
        "files_at_snapshot": sum(path.is_file() for path in cache.rglob("*"))
        if cache.is_dir()
        else 0,
        "scope": "Inherited shared disk cache, possibly populated by correctness validation",
    }
    result["executable"] = sys.executable
    return result


def validate_duration(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Nonfinite or invalid {label}")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"Invalid {label}")


def _validate_observations(observations, config, seed, phase):
    from aster_hpo import Replication

    for index, observation in enumerate(observations):
        if observation["error"] is not None or observation["loss"] is None:
            raise ValueError(f"Failed {phase} observation at index {index}")
        if not math.isfinite(observation["loss"]):
            raise ValueError(f"Nonfinite {phase} loss")
        expected = asdict(Replication.create(seed, config, index, phase, True))
        if observation["replication"] != expected:
            raise ValueError(f"Mismatched {phase} observation identity")
        validate_duration(observation["wall_seconds"], f"{phase} observation wall time")
        validate_duration(observation["cpu_seconds"], f"{phase} observation host CPU time")


def _validate_attempts(metadata, expected):
    if metadata["termination_reason"] != "completed":
        raise ValueError("Incomplete campaign termination")
    attempts = metadata["attempts"]
    if len(attempts) != len(expected) or any(a["status"] != "accepted" for a in attempts):
        raise ValueError("Missing or unsuccessful campaign attempt")
    identities = set()
    for attempt in attempts:
        key = attempt["trial_id"], attempt["replication_index"]
        if (
            key in identities
            or key not in expected
            or attempt["replication"] != expected[key]
            or attempt["error"] is not None
        ):
            raise ValueError("Accepted attempt identity differs from observation")
        identities.add(key)
    if metadata.get("unmeasured_attempts", 0):
        raise ValueError("Unmeasured campaign attempts")


def validate_search(search, job, protocol):
    from .hedging import hedging_pool

    trials = search["trials"]
    configs = hedging_pool(job.get("pool_seed", job["seed"]), protocol["count"])
    if len(trials) != len(configs):
        raise ValueError("Missing search trial")
    total = 0
    maximum = protocol["checkpoints"][-1]
    for index, (trial, config) in enumerate(zip(trials, configs, strict=True)):
        if trial["id"] != index or trial["config"] != config:
            raise ValueError("Mismatched search configuration identity")
        status = trial["status"]
        observations = trial["observations"]
        n = len(observations)
        if status == "complete":
            if n != maximum:
                raise ValueError("Incomplete full-budget trial observation count")
        elif job["scheduler"] == "race" and status == "pruned":
            if not protocol["checkpoints"][0] <= n <= maximum:
                raise ValueError("Invalid pruned trial observation count")
        else:
            raise ValueError(f"Failed or incomplete search trial: {status}")
        _validate_observations(observations, config, job["seed"], "search")
        total += n
    _validate_attempts(
        search["metadata"],
        {
            (trial["id"], o["replication"]["index"]): o["replication"]
            for trial in trials
            for o in trial["observations"]
        },
    )
    complete = [t for t in trials if t["status"] == "complete"]
    if not complete:
        raise ValueError("No completed search candidate")
    return min(
        complete, key=lambda t: (statistics.mean(o["loss"] for o in t["observations"]), t["id"])
    ), total


def lock_winner(folder, job, protocol):
    """Write the selected configuration exactly once, before the first audit run."""
    search = read_json(folder / "search.json")
    winner, count = validate_search(search, job, protocol)
    with (folder / "winner.json").open("x") as handle:
        json.dump(winner["config"], handle, indent=2, allow_nan=False)
        handle.write("\n")
    return search, winner, count


def _observations(record):
    for trial in record["search"]["trials"]:
        for observation in trial["observations"]:
            yield trial["config"], observation
    for observation in record["audit"]["observations"]:
        yield record["winner"], observation


def _metric_name(replication):
    return (
        f"{replication['phase']}-{replication['training_seed']:016x}-"
        f"{replication['scenario_seed']:016x}-{replication['index']}.json"
    )


def collect_metrics(folder, record):
    rows = []
    for config, observation in _observations(record):
        filename = "metrics/" + _metric_name(observation["replication"])
        path = folder / filename
        if not path.is_file():
            raise ValueError(f"Missing metric file: {filename}")
        payload = read_json(path)
        if payload["config"] != config or payload["replication"] != observation["replication"]:
            raise ValueError(f"Mismatched metric identity: {filename}")
        rows.append(
            {
                "file": filename,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                **payload,
            }
        )
    return rows


def validate_record(record, protocol, *, folder=None):
    """Reject incomplete work, failed replications and corrupt/missing metric evidence."""
    try:
        job = record["job"]
        if record["protocol_sha256"] != digest(protocol):
            raise ValueError("Campaign protocol identity differs")
        if record["backend"]["name"] != job["backend"]:
            raise ValueError("Campaign backend identity differs")
        if job["backend"] in ("cuda", "cuda_eager"):
            implementation = "eager" if job["backend"] == "cuda_eager" else "optimized"
            if record["backend"].get("implementation") != implementation:
                raise ValueError("Campaign CUDA implementation identity differs")
        winner, count = validate_search(record["search"], job, protocol)
        if record["winner"] != winner["config"] or record["winner_trial_id"] != winner["id"]:
            raise ValueError("Locked winner differs from completed search")
        observations = record["audit"]["observations"]
        if len(observations) != protocol["audit_replications"]:
            raise ValueError("Incomplete independent audit observation count")
        _validate_observations(observations, record["winner"], job["seed"], "audit")
        _validate_attempts(
            record["audit"]["metadata"],
            {(0, o["replication"]["index"]): o["replication"] for o in observations},
        )
        expected_counts = {
            "search_observations": count,
            "audit_observations": len(observations),
            "objective_failures": 0,
            "unsuccessful_attempts": 0,
        }
        if (
            any(type(value) is not int for value in record["counts"].values())
            or record["counts"] != expected_counts
        ):
            raise ValueError("Campaign observation/failure counts differ")
        metric_rows = record["metrics"]
        if len(metric_rows) != count + len(observations):
            raise ValueError("Missing metric records")
        for row, (config, observation) in zip(metric_rows, _observations(record), strict=True):
            if row["config"] != config or row["replication"] != observation["replication"]:
                raise ValueError("Metric observation identity differs")
            if row["backend"] != job["backend"]:
                raise ValueError("Metric backend differs")
            if row["market"] != protocol["markets"][job["workload"]]:
                raise ValueError("Metric market differs")
            if not METRICS.issubset(row["metrics"]):
                raise ValueError("Missing financial metric")
            if not all(math.isfinite(value) for value in row["metrics"].values()):
                raise ValueError("Nonfinite financial metric")
            if row["metrics"]["mse"] != observation["loss"]:
                raise ValueError("Metric loss differs from accepted observation")
        if len({row["file"] for row in metric_rows}) != len(metric_rows):
            raise ValueError("Duplicate metric identity")
        if folder is not None:
            actual = collect_metrics(Path(folder), record)
            if actual != metric_rows:
                raise ValueError("Metric files differ from saved records")
            if len(list((Path(folder) / "metrics").glob("*.json"))) != len(actual):
                raise ValueError("Unexpected metric files")
        if "timings" in record:
            times = record["timings"]
            parts = (
                "backend_setup_seconds",
                "search_seconds",
                "audit_seconds",
                "result_write_seconds",
            )
            for name in (*parts, "workflow_seconds"):
                validate_duration(times[name], name, positive=True)
            validate_duration(times["host_cpu_seconds"], "host CPU seconds")
            if times["workflow_seconds"] < sum(times[name] for name in parts):
                raise ValueError("Workflow timing omits measured stages")
        if "process_seconds" in record:
            validate_duration(record["process_seconds"], "whole process seconds", positive=True)
            if record["process_seconds"] < record["timings"]["workflow_seconds"]:
                raise ValueError("Whole process time is shorter than workflow")
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError(f"Incomplete or invalid campaign record: {error}") from error
    return record


def partial_journal(path):
    if not path.is_file():
        return {"attempts": [], "observations": []}
    with sqlite3.connect(path) as database:
        database.row_factory = sqlite3.Row
        return {
            "attempts": [dict(row) for row in database.execute("SELECT * FROM attempts")],
            "observations": [
                json.loads(row[0]) for row in database.execute("SELECT payload FROM observations")
            ],
        }


def _identity(config, replication):
    return (
        digest(config),
        *(replication[key] for key in ("index", "scenario_seed", "training_seed", "phase")),
    )


def _losses(record):
    return {
        _identity(trial["config"], observation["replication"]): observation["loss"]
        for trial in record["search"]["trials"]
        for observation in trial["observations"]
    }


def value_range(values):
    return {"median": statistics.median(values), "minimum": min(values), "maximum": max(values)}


def is_close(a, b, protocol):
    return (
        math.isfinite(a)
        and math.isfinite(b)
        and abs(a - b) <= protocol["closeness"]["atol"] + protocol["closeness"]["rtol"] * abs(a)
    )


def metric_index(record, *, require_complete=True):
    """Match metrics within each run. Different winners can have different audit seeds."""
    metrics = {
        _identity(row["config"], row["replication"]): row["metrics"] for row in record["metrics"]
    }
    if len(metrics) != len(record["metrics"]):
        raise ValueError("Found duplicate financial metric identity")
    if require_complete:
        expected = {_identity(config, obs["replication"]) for config, obs in _observations(record)}
        if metrics.keys() != expected:
            raise ValueError("Full-budget financial metric observation identities differ")
    return metrics


def compare_pairs(
    pairs, protocol, *, adaptive, reference_label="numpy", candidate_label="cuda", metrics=False
):
    rows, mismatches, matched = [], [], 0
    metric_mismatches, metric_count, metric_observations = [], 0, 0
    for reference, candidate in pairs:
        a, b = _losses(reference), _losses(candidate)
        keys = a.keys() & b.keys()
        if not adaptive and a.keys() != b.keys():
            raise ValueError("Full-budget matched observation identities differ")
        failures = [
            {
                "identity": list(key),
                f"{reference_label}_loss": a[key],
                f"{candidate_label}_loss": b[key],
                "absolute_difference": abs(a[key] - b[key]),
            }
            for key in sorted(keys)
            if not is_close(a[key], b[key], protocol)
        ]
        mismatches.extend({"seed": reference["job"]["seed"], **failure} for failure in failures)
        matched += len(keys)
        audit_a = reference["audit"]["observations"]
        audit_b = candidate["audit"]["observations"]
        if [(o["replication"]["index"], o["replication"]["scenario_seed"]) for o in audit_a] != [
            (o["replication"]["index"], o["replication"]["scenario_seed"]) for o in audit_b
        ]:
            raise ValueError("Paired audit scenario identities differ")
        audit_mean_a = statistics.mean(o["loss"] for o in audit_a)
        audit_mean_b = statistics.mean(o["loss"] for o in audit_b)
        row = {
            "seed": reference["job"]["seed"],
            f"{reference_label}_job": reference["job"]["id"],
            f"{candidate_label}_job": candidate["job"]["id"],
            "workflow_speedup": (
                reference["timings"]["workflow_seconds"] / candidate["timings"]["workflow_seconds"]
            ),
            "process_speedup": reference["process_seconds"] / candidate["process_seconds"]
            if "process_seconds" in reference and "process_seconds" in candidate
            else None,
            "search_speedup": reference["timings"]["search_seconds"]
            / candidate["timings"]["search_seconds"],
            "audit_speedup": reference["timings"]["audit_seconds"]
            / candidate["timings"]["audit_seconds"],
            f"{reference_label}_observations": len(a),
            f"{candidate_label}_observations": len(b),
            "matched_observations": len(keys),
            f"{reference_label}_unmatched_observations": len(a.keys() - b.keys()),
            f"{candidate_label}_unmatched_observations": len(b.keys() - a.keys()),
            "winner_agreement": reference["winner"] == candidate["winner"],
            f"{reference_label}_winner": reference["winner"],
            f"{candidate_label}_winner": candidate["winner"],
            f"{reference_label}_audit_mean": audit_mean_a,
            f"{candidate_label}_audit_mean": audit_mean_b,
            "audit_mean_difference": audit_mean_b - audit_mean_a,
            "audit_loss_differences": [
                b["loss"] - a["loss"] for a, b in zip(audit_a, audit_b, strict=True)
            ],
            "maximum_matched_loss_absolute_difference": max(
                (abs(a[key] - b[key]) for key in keys), default=None
            ),
        }
        if metrics:
            metric_a = metric_index(reference, require_complete=not adaptive)
            metric_b = metric_index(candidate, require_complete=not adaptive)
            metric_keys = metric_a.keys() & metric_b.keys()
            metric_mismatches.extend(
                {
                    "seed": reference["job"]["seed"],
                    "identity": list(key),
                    "metric": metric,
                    f"{reference_label}_value": metric_a[key][metric],
                    f"{candidate_label}_value": metric_b[key][metric],
                    "absolute_difference": abs(metric_a[key][metric] - metric_b[key][metric]),
                }
                for key in sorted(metric_keys)
                for metric in sorted(METRICS)
                if not is_close(metric_a[key][metric], metric_b[key][metric], protocol)
            )
            metric_observations += len(metric_keys)
            metric_count += len(metric_keys) * len(METRICS)
            row.update(
                allocation_agreement=a.keys() == b.keys(),
                matched_metric_observations=len(metric_keys),
                **{
                    f"{reference_label}_audit_observations": len(audit_a),
                    f"{candidate_label}_audit_observations": len(audit_b),
                    f"{reference_label}_unmatched_metric_observations": len(
                        metric_a.keys() - metric_b.keys()
                    ),
                    f"{candidate_label}_unmatched_metric_observations": len(
                        metric_b.keys() - metric_a.keys()
                    ),
                },
            )
        rows.append(row)
    result = {
        "workload": pairs[0][0]["job"]["workload"],
        "scheduler": pairs[0][0]["job"]["scheduler"],
        f"{reference_label}_workers": pairs[0][0]["job"]["workers"],
        f"{candidate_label}_workers": pairs[0][1]["job"]["workers"],
        "pairs": rows,
        "paired_seeds": [row["seed"] for row in rows],
        "workflow_speedup": value_range([row["workflow_speedup"] for row in rows]),
        "search_speedup": value_range([row["search_speedup"] for row in rows]),
        "audit_speedup": value_range([row["audit_speedup"] for row in rows]),
        "winner_agreement_count": sum(row["winner_agreement"] for row in rows),
        "audit_mean_difference": value_range([row["audit_mean_difference"] for row in rows]),
        "matched_losses": {
            "count": matched,
            "mismatches": len(mismatches),
            "all_close": not mismatches,
            "details": mismatches,
            **protocol["closeness"],
        },
    }
    process = [row["process_speedup"] for row in rows if row["process_speedup"] is not None]
    result["process_speedup"] = value_range(process) if process else None
    if metrics:
        result["matched_metrics"] = {
            "count": metric_count,
            "observations": metric_observations,
            "metrics": sorted(METRICS),
            "mismatches": len(metric_mismatches),
            "all_close": not metric_mismatches,
            "details": metric_mismatches,
            **protocol["closeness"],
        }
        result["allocation_agreement_count"] = sum(row["allocation_agreement"] for row in rows)
        result["speedup_definition"] = f"{reference_label}_seconds / {candidate_label}_seconds"
        for position, label in enumerate((reference_label, candidate_label)):
            result[f"{label}_backend"] = pairs[0][position]["job"]["backend"]
            for timing in pairs[0][position]["timings"]:
                result[f"{label}_{timing}"] = value_range(
                    [pair[position]["timings"][timing] for pair in pairs]
                )
            durations = [
                pair[position]["process_seconds"]
                for pair in pairs
                if "process_seconds" in pair[position]
            ]
            result[f"{label}_process_seconds"] = value_range(durations) if durations else None
    return result
