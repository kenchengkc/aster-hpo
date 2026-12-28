"""Cold, fresh-process hedging search and independent-audit development comparison.

Run ``python -m benchmarks.cuda_workflow run --output NEW_DIRECTORY`` from the
source checkout. Add ``--include-eager`` to compare the preserved CUDA trainer.
No objective warmup is performed. The 30 campaigns (42 with eager) use the real
Study runtime and retain their SQLite journals, locked winner, and every metric.
CUDA is optional until an explicitly selected CUDA campaign initializes it.
"""

import argparse
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .common import digest, environment, read_json, write_json
from .workflow_records import (
    ATOL,
    ROOT,
    RTOL,
    THREAD_VARIABLES,
    backend_environment,
    collect_metrics,
    compare_pairs,
    lock_winner,
    partial_journal,
    source_identity,
    validate_record,
)


def default_protocol(*, include_eager=False):
    # The numerical module is imported only when freezing or inside the timed child.
    from .hedging import Market

    tiny = asdict(Market())
    protocol = {
        "schema_version": 1,
        "kind": "CUDA whole-workflow development comparison",
        "markets": {
            "tiny": tiny,
            "scaled": {**tiny, "batch_paths": 4096, "evaluation_paths": 32768},
        },
        "seeds": [31000, 31001, 31002],
        "count": 4,
        "checkpoints": [2, 4],
        "audit_replications": 3,
        "threads_per_worker": 1,
        "closeness": {"rtol": RTOL, "atol": ATOL},
        "warmup_objective_calls": 0,
        "cache_scope": (
            "Fresh interpreter and CUDA context per campaign; ordinary shared disk/compiler "
            "caches are retained, including kernels populated by prior correctness validation. "
            "Fresh process does not mean empty JIT cache. No explicit warmup or cache purge."
        ),
        "interpretation": "Descriptive paired development comparison; no p99 or quality guarantee",
    }
    if include_eager:
        protocol["include_eager"] = True
    return protocol


def build_jobs(protocol):
    """Deterministically interleave workload and backend within each optimizer seed."""
    variants = [
        ("numpy", "full", 1),
        ("cuda", "full", 1),
        ("numpy", "race", 1),
        ("cuda", "race", 1),
        ("numpy", "full", 4),
    ]
    if protocol.get("include_eager", False):
        variants.extend([("cuda_eager", "full", 1), ("cuda_eager", "race", 1)])
    jobs = []
    for seed in protocol["seeds"]:
        order = list(variants)
        random.Random(seed).shuffle(order)
        workloads = list(protocol["markets"])
        if seed % 2:
            workloads.reverse()
        for backend, scheduler, workers in order:
            for workload in workloads:
                jobs.append(
                    {
                        "id": f"{workload}-{seed}-{backend}-{scheduler}-w{workers}",
                        "workload": workload,
                        "seed": seed,
                        "backend": backend,
                        "scheduler": scheduler,
                        "workers": workers,
                    }
                )
    return jobs


def campaign(request):
    """Internal child entry point: the clock starts before numerical/backend imports."""
    job, protocol = request["job"], request["protocol"]
    if source_identity() != request["source"]:
        raise ValueError("Frozen source identity differs before campaign")
    folder = Path(request["folder"])
    folder.mkdir(parents=True, exist_ok=False)
    timings = {}
    preloaded = [
        name for name in ("numpy", "cupy", "benchmarks.hedging_cuda") if name in sys.modules
    ]
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    try:
        # Import and CUDA context creation are inside the cold workflow boundary.
        from aster_hpo import FullBudget, ReplicationRace, Study, audit

        from .hedging import HedgingObjective, Market, hedging_pool

        def synchronize():
            pass

        backend = {"name": job["backend"]}
        if job["backend"] in ("cuda", "cuda_eager"):
            from . import hedging_cuda

            backend["device"] = hedging_cuda.device_info()
            backend["implementation"] = "eager" if job["backend"] == "cuda_eager" else "optimized"
            synchronize = hedging_cuda.synchronize
        elif job["backend"] == "native":
            from .hedging import native_training_identity

            backend.update(native_training_identity())
        elif job["backend"] not in ("numpy", "numpy_reuse"):
            raise ValueError(f"Unknown backend: {job['backend']}")
        market = Market(**protocol["markets"][job["workload"]])
        objective = HedgingObjective(market, folder / "metrics", backend=job["backend"])
        if protocol.get("backends") and not any(b.startswith("cuda") for b in protocol["backends"]):
            backend["environment"] = environment()
        else:
            backend["environment"] = backend_environment()
        synchronize()
        timings["backend_setup_seconds"] = time.perf_counter() - wall_start
        settings = {
            "seed": job["seed"],
            "threads_per_worker": protocol["threads_per_worker"],
            "objective_id": f"hedging-cuda-workflow:{job['backend']}:" + digest(protocol),
            "max_retries": 0,
        }
        start = time.perf_counter()
        scheduler = (
            FullBudget(protocol["checkpoints"][-1])
            if job["scheduler"] == "full"
            else ReplicationRace(tuple(protocol["checkpoints"]))
        )
        result = Study(
            hedging_pool(job["seed"], protocol["count"]),
            scheduler=scheduler,
            workers=job["workers"],
            storage=folder / "search.sqlite",
            **settings,
        ).optimize(objective)
        synchronize()
        timings["search_seconds"] = time.perf_counter() - start
        result.save(folder / "search.json")
        search, winner, count = lock_winner(folder, job, protocol)
        start = time.perf_counter()
        checked = audit(
            objective,
            winner["config"],
            replications=protocol["audit_replications"],
            workers=1,
            storage=folder / "audit.sqlite",
            **settings,
        )
        synchronize()
        timings["audit_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        audited = asdict(checked)
        write_json(folder / "audit.json", audited)
        record = {
            "schema_version": 1,
            "job": job,
            "protocol_sha256": digest(protocol),
            "campaign_pid": os.getpid(),
            "preloaded_numerical_modules": preloaded,
            "source_sha256": request["source"]["sha256"],
            "backend": backend,
            "winner": winner["config"],
            "winner_trial_id": winner["id"],
            "search": search,
            "audit": audited,
            "host_objective_cpu_seconds": {
                "search": result.cpu_seconds,
                "audit": sum(o.cpu_seconds for o in checked.observations),
            },
            "counts": {
                "search_observations": count,
                "audit_observations": len(checked.observations),
                "objective_failures": 0,
                "unsuccessful_attempts": 0,
            },
            "timing_scope": {
                "workflow": (
                    "Before backend imports/setup through search, winner lock, independent "
                    "audit, device completion and result writes; timing trailer excluded"
                ),
                "process": "Parent clock: interpreter startup, imports, workflow, trailer and exit",
                "cpu": (
                    "host process CPU seconds; excludes child-worker CPU; not GPU compute cost"
                ),
                "objective_cpu": (
                    "Sum of observation host process CPU seconds; excludes worker startup"
                ),
                "warmup_objective_calls": 0,
            },
        }
        record["metrics"] = collect_metrics(folder, record)
        validate_record(record, protocol, folder=folder)
        synchronize()
        if source_identity() != request["source"]:
            raise ValueError("Frozen source changed during campaign")
        write_json(folder / "record.json", record)
        timings["result_write_seconds"] = time.perf_counter() - start
        timings["workflow_seconds"] = time.perf_counter() - wall_start
        timings["host_cpu_seconds"] = time.process_time() - cpu_start
        write_json(folder / "timing.json", timings)
        return record
    except BaseException as error:
        partial = {
            phase: partial_journal(folder / f"{phase}.sqlite") for phase in ("search", "audit")
        }
        counts = {
            "search_observations": len(partial["search"]["observations"]),
            "audit_observations": len(partial["audit"]["observations"]),
            "objective_failures": sum(
                o["error"] is not None for phase in partial.values() for o in phase["observations"]
            ),
            "unsuccessful_attempts": sum(
                a["status"] != "accepted" for phase in partial.values() for a in phase["attempts"]
            ),
        }
        write_json(
            folder / "failure.json",
            {
                "error": f"{type(error).__name__}: {error}",
                "job": job,
                "elapsed_workflow_seconds": time.perf_counter() - wall_start,
                "host_cpu_seconds": time.process_time() - cpu_start,
                **partial,
                "counts": counts,
            },
        )
        raise


def summarize(records, protocol):
    """Summarize validated campaigns by optimizer seed; adaptive work stays separate."""
    index = {}
    for record in records:
        job = record["job"]
        key = (job["workload"], job["scheduler"], job["workers"], job["backend"], job["seed"])
        if key in index:
            raise ValueError("duplicate campaign identity")
        index[key] = record
    result = {
        "full_budget": [],
        "adaptive": [],
        "cpu_four_worker_control": [],
        "cuda_optimization": [],
    }
    groups = sorted({(key[0], key[1], key[2]) for key in index if key[3] == "numpy"})
    used = set()
    for workload, scheduler, workers in groups:
        seeds = sorted(
            key[4] for key in index if key[:4] == (workload, scheduler, workers, "numpy")
        )
        pairs = []
        for seed in seeds:
            cpu_key = workload, scheduler, workers, "numpy", seed
            gpu_key = workload, scheduler, 1, "cuda", seed
            if gpu_key not in index:
                raise ValueError(f"Missing paired CUDA campaign: {gpu_key}")
            pairs.append((index[cpu_key], index[gpu_key]))
            used.update((cpu_key, gpu_key))
        category = (
            "adaptive"
            if scheduler == "race"
            else "cpu_four_worker_control"
            if workers == 4
            else "full_budget"
        )
        result[category].append(
            compare_pairs(
                pairs,
                protocol,
                adaptive=scheduler == "race",
                metrics=protocol.get("include_eager", False),
            )
        )
    if protocol.get("include_eager", False) or any(key[3] == "cuda_eager" for key in index):
        groups = sorted({key[:3] for key in index if key[3] in ("cuda", "cuda_eager")})
        for workload, scheduler, workers in groups:
            if workers != 1:
                raise ValueError("CUDA optimization comparison requires one worker")
            seeds = sorted(
                {
                    key[4]
                    for key in index
                    if key[:3] == (workload, scheduler, workers)
                    and key[3] in ("cuda", "cuda_eager")
                }
            )
            pairs = []
            for seed in seeds:
                eager_key = workload, scheduler, workers, "cuda_eager", seed
                optimized_key = workload, scheduler, workers, "cuda", seed
                if eager_key not in index or optimized_key not in index:
                    raise ValueError(f"Missing paired eager/optimized CUDA campaign: {eager_key}")
                pairs.append((index[eager_key], index[optimized_key]))
                used.update((eager_key, optimized_key))
            result["cuda_optimization"].append(
                compare_pairs(
                    pairs,
                    protocol,
                    adaptive=scheduler == "race",
                    reference_label="eager",
                    candidate_label="optimized",
                    metrics=True,
                )
            )
    if used != index.keys():
        raise ValueError("Unpaired campaign records")
    result["interpretation"] = (
        "Ratios are computed within optimizer seed, then summarized by median and range. "
        "Adaptive counts may differ; full-budget matched losses are the equal-work check. "
        "Audit differences are CUDA minus NumPy for CPU controls, and optimized minus eager "
        "for CUDA optimization, using independently evaluated locked winners. "
        "Eager-enabled comparisons also check all seven financial metrics on matched identities."
    )
    return result


def validate_summary(summary):
    """Require fixed-budget CPU and all matched CUDA-implementation numerical agreement."""
    failed = [
        group
        for category in ("full_budget", "cpu_four_worker_control")
        for group in summary[category]
        if not group["matched_losses"]["all_close"]
        or ("matched_metrics" in group and not group["matched_metrics"]["all_close"])
    ]
    failed.extend(
        group
        for group in summary.get("cuda_optimization", [])
        if not group["matched_losses"]["all_close"] or not group["matched_metrics"]["all_close"]
    )
    if failed:
        raise ValueError("Matched numerics failed the frozen development closeness check")
    return summary


def run(output, *, progress=False, include_eager=False):
    output = Path(output).resolve()
    # Preserve even an empty existing destination before imports or any subprocess.
    output.mkdir(parents=True, exist_ok=False)
    protocol = default_protocol(include_eager=include_eager)
    source = source_identity()
    jobs = build_jobs(protocol)
    manifest = {
        "schema_version": 1,
        "frozen_at": datetime.now(UTC).isoformat(),
        "protocol": protocol,
        "protocol_sha256": digest(protocol),
        "source": source,
        "environment": backend_environment(),
        "jobs": jobs,
        "timing": (
            "Manifest, protocol, source hashes, environment and order frozen before campaigns"
        ),
        "child_thread_environment": {name: "1" for name in THREAD_VARIABLES},
    }
    write_json(output / "manifest.json", manifest)
    records = run_campaigns(output, protocol, source, jobs, progress=progress)
    summary = summarize(records, protocol)
    write_json(output / "summary.json", summary)
    validate_summary(summary)
    return summary


def run_campaigns(output, protocol, source, jobs, *, progress=False):
    """Run each campaign in a fresh interpreter and verify its records before continuing."""
    for job in jobs:
        folder = output / "campaigns" / job["id"]
        write_json(
            output / "jobs" / f"{job['id']}.json",
            {"job": job, "protocol": protocol, "source": source, "folder": str(folder)},
        )
    child_env = {**os.environ, **{name: "1" for name in THREAD_VARIABLES}}
    child_env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "src"), child_env.get("PYTHONPATH")])
    )
    records = []
    for index, job in enumerate(jobs, 1):
        folder = output / "campaigns" / job["id"]
        request_path = output / "jobs" / f"{job['id']}.json"
        command = [
            sys.executable,
            "-m",
            "benchmarks.cuda_workflow",
            "campaign",
            "--job",
            str(request_path),
        ]
        start = time.perf_counter()
        completed = subprocess.run(command, cwd=ROOT, env=child_env, text=True, capture_output=True)
        process_seconds = time.perf_counter() - start
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "stdout.txt").write_text(completed.stdout)
        (folder / "stderr.txt").write_text(completed.stderr)
        write_json(
            folder / "process.json",
            {
                "seconds": process_seconds,
                "returncode": completed.returncode,
                "command": command,
            },
        )
        if completed.returncode:
            write_json(
                output / "failure.json",
                {
                    "job": job,
                    "returncode": completed.returncode,
                    "process_seconds": process_seconds,
                },
            )
            raise RuntimeError(f"Campaign {job['id']} failed; inspect {folder / 'failure.json'}")
        record = read_json(folder / "record.json")
        record["timings"] = read_json(folder / "timing.json")
        record["process_seconds"] = process_seconds
        if record["job"] != job or record["source_sha256"] != source["sha256"]:
            raise ValueError("Campaign job or source identity differs from frozen manifest")
        validate_record(record, protocol, folder=folder)
        records.append(record)
        if progress:
            print(f"Campaign {index}/{len(jobs)}: {job['id']}", flush=True)
    write_json(output / "records.json", records)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument(
        "--include-eager", action="store_true", help="Compare preserved CUDA trainer"
    )
    child = commands.add_parser("campaign", help=argparse.SUPPRESS)
    child.add_argument("--job", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "campaign":
            campaign(read_json(args.job))
        else:
            run(args.output, progress=True, include_eager=args.include_eager)
            print(f"Saved workflow comparison: {args.output.resolve()}")
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"Workflow comparison failed: {error}\n")


if __name__ == "__main__":
    main()
