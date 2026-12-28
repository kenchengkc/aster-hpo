"""Time the CPU hedging loss and gradients on fixed, already-generated prices."""

import argparse
import json
import random
import statistics
import time
from itertools import permutations
from pathlib import Path

from aster_hpo.runtime import thread_limits

from .common import environment
from .cpu_training import BACKENDS
from .workflow_records import source_identity

RTOL, ATOL = 1e-10, 1e-12


def measure(batch_paths, calls, seed):
    import numpy as np

    from .hedging import Market, _training_step, initialize, simulate_paths

    width, regularization = 8, 0.0001
    market = Market(batch_paths=batch_paths, steps=12)
    rng = np.random.default_rng(np.random.SeedSequence([seed, batch_paths]))
    parameters = initialize(width, rng)
    paths = simulate_paths(market, batch_paths, rng)
    for array in (*parameters.values(), paths):
        array.flags.writeable = False
    steps = {name: _training_step(name, market, width, regularization) for name in BACKENDS}

    loss, gradients = steps["numpy"](parameters, paths)
    reference = {"loss": loss, **gradients}
    errors = {}
    for name, step in steps.items():
        loss, gradients = step(parameters, paths)
        values = {"loss": loss, **gradients}
        if values.keys() != reference.keys():
            raise ValueError(f"{name} returned different gradient names")
        errors[name] = {}
        for key, expected in reference.items():
            value = values[key]
            if np.shape(value) != np.shape(expected) or not np.isfinite(value).all():
                raise ValueError(f"{name} returned invalid {key}")
            np.testing.assert_allclose(
                value, expected, rtol=RTOL, atol=ATOL, err_msg=f"{name} {key}"
            )
            errors[name][key] = float(np.max(np.abs(value - expected)))

    # Warm every implementation before the first timed batch. The six orders
    # give each backend the same number of turns in each position.
    for step in steps.values():
        for _ in range(3):
            step(parameters, paths)
    orders = list(permutations(BACKENDS))
    random.Random(seed + batch_paths).shuffle(orders)
    samples = []
    for order in orders:
        per_call = {}
        for name in order:
            step = steps[name]
            start = time.perf_counter_ns()
            for _ in range(calls):
                step(parameters, paths)
            per_call[name] = (time.perf_counter_ns() - start) / calls
        samples.append({"order": order, "ns_per_call": per_call})
    return {
        "batch_paths": batch_paths,
        "steps": market.steps,
        "width": width,
        "regularization": regularization,
        "calls_per_timed_batch": calls,
        "reference_loss": reference["loss"],
        "max_absolute_error": errors,
        "samples": samples,
        "median_ns_per_call": {
            name: statistics.median(s["ns_per_call"][name] for s in samples) for name in BACKENDS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if args.output.exists() or args.seed < 0:
        parser.error("use a new output path and a nonnegative seed")

    # Set thread limits before importing NumPy (including Apple's Accelerate).
    with thread_limits(1):
        from .hedging import native_training_identity

        report = {
            "scope": "Warmed loss and gradients. Excludes setup, path generation and Adam.",
            "seed": args.seed,
            "warmup_calls_per_backend": 3,
            "numerical_threads": 1,
            "rtol": RTOL,
            "atol": ATOL,
            "source_sha256": source_identity()["sha256"],
            "environment": environment(),
            "native": native_training_identity(),
            "workloads": [measure(128, 40, args.seed), measure(4096, 5, args.seed)],
        }
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(output)
    for row in report["workloads"]:
        print(f"{row['batch_paths']:,} paths, median microseconds per call")
        for name, elapsed in row["median_ns_per_call"].items():
            print(f"  {name:<12} {elapsed / 1000:.2f}")


if __name__ == "__main__":
    main()
