"""Compare three CPU trainers on the same hedging searches and independent winner audits."""

import argparse
import random
import statistics
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

from .common import digest, environment, validate_seeds, write_json
from .cuda_workflow import run_campaigns
from .workflow_records import (
    ATOL,
    RTOL,
    THREAD_VARIABLES,
    compare_pairs,
    source_identity,
    validate_duration,
    validate_record,
)

BACKENDS = ("numpy", "numpy_reuse", "native")


def protocol_for(market):
    return {
        "kind": "CPU training comparison",
        "schema_version": 1,
        "markets": {"cpu": asdict(market)},
        "backends": list(BACKENDS),
        "seeds": [31000, 31001, 31002],
        "count": 4,
        "checkpoints": [4],
        "audit_replications": 3,
        "threads_per_worker": 1,
        "closeness": {"rtol": RTOL, "atol": ATOL},
    }


def build_jobs(protocol):
    # Rotate the starting order so every backend runs first, second and third.
    seeds = validate_seeds(protocol["seeds"])
    backends = list(BACKENDS)
    random.Random(seeds[0]).shuffle(backends)
    jobs = []
    for seed in seeds:
        for backend in backends:
            jobs.append(
                {
                    "id": f"cpu-{seed}-{backend}",
                    "workload": "cpu",
                    "seed": seed,
                    "backend": backend,
                    "scheduler": "full",
                    "workers": 1,
                }
            )
        backends = backends[1:] + backends[:1]
    return jobs


def summarize(records, manifest):
    protocol = manifest["protocol"]
    if manifest["protocol_sha256"] != digest(protocol):
        raise ValueError("CPU protocol differs from its saved fingerprint")
    runs = []
    by_seed_backend = {}
    if len(records) != len(manifest["jobs"]) or manifest["jobs"] != build_jobs(protocol):
        raise ValueError("Expected one CPU campaign per seed and backend")
    for record, job in zip(records, manifest["jobs"], strict=True):
        if record["job"] != job or record["source_sha256"] != manifest["source"]["sha256"]:
            raise ValueError("CPU campaign does not match its manifest")
        validate_duration(record.get("process_seconds"), "process_seconds", positive=True)
        if not record.get("timings"):
            raise ValueError("Missing CPU campaign timings")
        validate_record(record, protocol)
        backend = job["backend"]
        if backend == "native" and any(
            record["backend"].get(key) != value for key, value in manifest["native"].items()
        ):
            raise ValueError("Native build changed after the manifest was written")
        runs.append(
            {
                "seed": job["seed"],
                "backend": backend,
                "winner_trial_id": record["winner_trial_id"],
                "audit_mean": statistics.mean(o["loss"] for o in record["audit"]["observations"]),
                **record["counts"],
                **record["timings"],
                "process_seconds": record["process_seconds"],
            }
        )
        by_seed_backend[job["seed"], backend] = record

    comparisons = []
    for reference, candidate in combinations(BACKENDS, 2):
        pairs = [
            (by_seed_backend[seed, reference], by_seed_backend[seed, candidate])
            for seed in protocol["seeds"]
        ]
        compared = compare_pairs(
            pairs,
            protocol,
            adaptive=False,
            metrics=True,
            reference_label=reference,
            candidate_label=candidate,
        )
        comparisons.append(
            {
                "reference": reference,
                "candidate": candidate,
                "winner_agreement_count": compared["winner_agreement_count"],
                "matched_metrics": compared["matched_metrics"],
                "matched_losses": compared["matched_losses"],
                **{
                    f"{clock}_speedup": compared[f"{clock}_speedup"]
                    for clock in ("workflow", "search", "audit", "process")
                },
            }
        )
    return {"runs": runs, "comparisons": comparisons}


def run(output, market):
    from .hedging import native_training_identity

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    protocol = protocol_for(market)
    native = native_training_identity()
    source = source_identity()
    manifest = {
        "frozen_at": datetime.now(UTC).isoformat(),
        "protocol": protocol,
        "protocol_sha256": digest(protocol),
        "environment": environment(),
        "source": source,
        "native": native,
        "jobs": build_jobs(protocol),
        "child_thread_environment": dict.fromkeys(THREAD_VARIABLES, "1"),
        "timing": (
            "One fresh process per search and its audit, with no objective warmup. Workflow time "
            "starts after reading the request and checking source hashes. It includes numerical "
            "imports, backend setup, training, evaluation, SQLite and result writes, and record "
            "verification. The parent process clock also covers the request read, initial source "
            "check, interpreter startup and exit, and final timing-file write. "
            "Speedups divide reference time by candidate time per seed before taking the median."
        ),
    }
    write_json(output / "manifest.json", manifest)
    records = run_campaigns(output, protocol, manifest["source"], manifest["jobs"], progress=True)
    summary = summarize(records, manifest)
    write_json(output / "summary.json", summary)
    for pair in summary["comparisons"]:
        if (
            pair["winner_agreement_count"] != len(protocol["seeds"])
            or not pair["matched_losses"]["all_close"]
            or not pair["matched_metrics"]["all_close"]
        ):
            raise ValueError(f"Training results differ. Inspect {output / 'summary.json'}")
    return summary


def main():
    from .hedging import Market

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new results directory")
    parser.add_argument("--batch-paths", type=int, default=Market().batch_paths)
    parser.add_argument("--evaluation-paths", type=int, default=Market().evaluation_paths)
    args = parser.parse_args()
    market = Market(batch_paths=args.batch_paths, evaluation_paths=args.evaluation_paths)
    summary = run(args.output, market)
    for pair in summary["comparisons"]:
        print(
            f"{pair['reference']} / {pair['candidate']} median workflow time ratio "
            f"{pair['workflow_speedup']['median']:.3f}"
        )


if __name__ == "__main__":
    main()
