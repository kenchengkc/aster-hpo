"""Compare inline and queued order replay across eight independent instruments."""

import argparse
import hashlib
import statistics
from itertools import product
from pathlib import Path

import aster_hpo_native as native
import numpy as np

from .common import create_experiment, write_json
from .order_flow import order_flow

INSTRUMENTS = 8
LEVELS = 1024
WORKERS = (0, 1, 2, 4)
# The unpaced pass measures throughput without a clock read for every event.
SCHEDULES = ((0, 1), (2_000_000, 1), (2_000_000, 32), (15_000_000, 1))


def prepare(events, seed):
    """Interleave independent streams in round-robin order, keeping local IDs."""
    tape = np.empty((2 * LEVELS + events, INSTRUMENTS, 7), dtype=np.int64)
    expected = []
    for instrument in range(INSTRUMENTS):
        stream, initial = order_flow(levels=LEVELS, depth=1, events=events, seed=seed + instrument)
        tape[:, instrument, 0] = instrument
        tape[:, instrument, 1:] = stream
        book = native.replay_orders(stream)
        expected.append(
            {
                **book,
                "events": len(stream),
                "fill_count": len(book["fills"]),
                "policy": native.replay(book["quotes"]),
            }
        )
    tape = tape.reshape(-1, 7)
    tape.flags.writeable = False
    return tape, initial * INSTRUMENTS, expected


def verify(result, expected, *, capture):
    if len(result["instruments"]) != len(expected):
        raise ValueError("Unexpected instrument count")
    arrays = ("resting", "fills", "quotes", "unfilled") if capture else ("resting",)
    for i, (actual, reference) in enumerate(zip(result["instruments"], expected, strict=True)):
        for key in ("events", "fill_count", "policy"):
            if actual[key] != reference[key]:
                raise ValueError(f"Instrument {i} disagrees with single-book replay on {key}")
        for key in arrays:
            if not np.array_equal(actual[key], reference[key]):
                raise ValueError(f"Instrument {i} disagrees with single-book replay on {key}")


def measure(tape, expected, options, rate, burst):
    result = native._core._replay_instruments(
        tape, rate=rate, burst=burst, capture=False, **options
    )
    verify(result, expected, capture=False)
    count = len(tape) - options["initial"]
    elapsed = result["elapsed_ns"]
    blocked = result["blocked_events"]
    latency = result["latency_ns"].ravel()
    if elapsed <= 0 or len(latency) != (count if rate else 0):
        raise ValueError("Invalid replay timing")
    if not 0 <= blocked <= count or (not options["workers"] and blocked):
        raise ValueError("Invalid number of blocked events")
    metrics = {
        "elapsed_ns": elapsed,
        "events_per_second": count * 1e9 / elapsed,
        "blocked_events": blocked,
    }
    if rate:
        if latency.min() < 0 or latency.max() > elapsed:
            raise ValueError("Invalid scheduled latency")
        p50, p95, p99, p999 = np.percentile(latency, [50, 95, 99, 99.9])
        metrics.update(p50_ns=p50, p95_ns=p95, p99_ns=p99, p99_9_ns=p999, max_ns=int(latency.max()))
    return metrics, latency


def run(output, *, events=32768, repeats=8, seed=17, capacity=1024, pin=False):
    if not 256 <= events <= 1_000_000 or not 1 <= repeats <= 100 or seed < 0 or capacity < 1:
        raise ValueError("Use 256..1000000 events, 1..100 repeats, seed >= 0 and capacity >= 1")
    cpus = list(native.allowed_cpus())[: max(WORKERS) + 1] if pin else []
    if pin and len(cpus) < max(WORKERS) + 1:
        raise ValueError("--pin requires Linux with at least five allowed CPUs")
    tape, initial, expected = prepare(events, seed)
    opening = tape[:initial, 5]
    profiles = {
        "tree": {"pool_capacity": 0, "price_range": None},
        "dense": {
            "pool_capacity": initial // INSTRUMENTS,
            "price_range": (int(opening.min()), int(opening.max())),
        },
    }
    manifest = {
        "schema_version": 1,
        "instruments": INSTRUMENTS,
        "levels_per_side": LEVELS,
        "events_per_instrument": events,
        "events_per_pass": events * INSTRUMENTS,
        "initial_orders": initial,
        "tape_sha256": hashlib.sha256(tape).hexdigest(),
        "seed": seed,
        "repeats": repeats,
        "profiles": profiles,
        "order_layout": "aos",
        "workers": WORKERS,
        "queue_capacity": capacity,
        "cpus": cpus,
        "schedules": [{"rate": rate, "burst": burst} for rate, burst in SCHEDULES],
        "native": native.build_info(),
    }
    output = create_experiment(output, manifest)
    variants = list(product(profiles, WORKERS))
    settings = {}
    for profile, workers in variants:
        options = {
            "instruments": INSTRUMENTS,
            "initial": initial,
            "price_index": profile,
            "order_layout": "aos",
            "workers": workers,
            "queue_capacity": capacity,
            "cpus": cpus[: workers + 1],
            **profiles[profile],
        }
        verify(
            native._core._replay_instruments(tape, rate=0, burst=1, capture=True, **options),
            expected,
            capture=True,
        )
        settings[profile, workers] = options

    rows, medians = [], []
    for rate, burst in SCHEDULES:
        passes = {variant: [] for variant in variants}
        for repeat in range(repeats):
            for position in range(len(variants)):
                variant = variants[(repeat + position) % len(variants)]
                profile, workers = variant
                metrics, latency = measure(tape, expected, settings[variant], rate, burst)
                passes[variant].append(metrics)
                rows.append(
                    {
                        "profile": profile,
                        "workers": workers,
                        "rate": rate,
                        "burst": burst,
                        "repeat": repeat,
                        "position": position,
                        **metrics,
                    }
                )
                if rate:
                    name = f"{profile}-{workers}-{rate}-{burst}-{repeat}.npy"
                    np.save(output / "runs" / name, latency, allow_pickle=False)

        print(f"Rate {rate or 'unpaced'}, burst {burst}")
        for (profile, workers), samples in passes.items():
            summary = {key: statistics.median(s[key] for s in samples) for key in samples[0]}
            medians.append(
                {"profile": profile, "workers": workers, "rate": rate, "burst": burst, **summary}
            )
            mode = {0: "inline", 1: "1 worker"}.get(workers, f"{workers} workers")
            tail = f"  p99 {summary['p99_ns']:.1f} ns" if rate else ""
            print(
                f"  {profile:5} {mode:9} {summary['events_per_second'] / 1e6:6.2f} M events/s{tail}"
            )

    reference = [
        {
            "instrument": i,
            "events": book["events"],
            "fill_count": book["fill_count"],
            "resting_orders": len(book["resting"]),
            "expired_markets": len(book["unfilled"]),
            "policy": book["policy"],
        }
        for i, book in enumerate(expected)
    ]
    report = {"reference": reference, "runs": rows, "medians": medians}
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--events", type=int, default=32768, help="timed events per instrument")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--capacity", type=int, default=1024, help="slots per worker queue")
    parser.add_argument(
        "--pin", action="store_true", help="pin each thread to a distinct Linux CPU"
    )
    args = parser.parse_args()
    try:
        run(**vars(args))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Instrument benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
