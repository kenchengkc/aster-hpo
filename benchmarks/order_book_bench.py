"""Compare price indices, order layouts and memory pools on identical order streams."""

import argparse
import hashlib
import statistics
from itertools import product
from pathlib import Path

import numpy as np
from aster_hpo_native import _core, build_info, replay_orders

from .common import create_experiment, write_json
from .order_book import reference_book
from .order_flow import order_flow
from .replay import reference_replay

VARIANTS = list(product(("tree", "flat", "dense"), ("aos", "soa"), ("dynamic", "pooled")))
COUNTERS = ("cycles", "instructions", "cache_misses", "branch_misses")
SHAPES = [(16, 64), (128, 8), (1024, 1)]


def settings(variant, initial, bounds):
    prices, layout, storage = variant
    return {
        "price_index": prices,
        "order_layout": layout,
        "pool_capacity": initial if storage == "pooled" else 0,
        "price_range": bounds if prices == "dense" else None,
    }


def check_tape(events, initial, bounds):
    """Compare every fill, resting order, two-sided quote and expired market remainder."""
    expected = reference_book(events)
    for variant in VARIANTS:
        actual = replay_orders(events, **settings(variant, initial, bounds))
        for key, rows in expected.items():
            if not np.array_equal(actual[key], rows):
                raise ValueError(f"{variant} disagrees with the reference on {key}")
    policy = reference_replay(expected["quotes"])
    return {
        "fills": len(expected["fills"]),
        "quotes": policy["events"],
        "trades": policy["trades"],
        "pnl": policy["pnl"],
        "turnover": policy["turnover"],
    }


def measure(events, initial, bounds, variant, expected):
    """Record throughput with one timer, then time each event on a fresh book."""
    options = settings(variant, initial, bounds)
    run = _core._measure_orders(events, initial=initial, sample=False, **options)
    sampled = _core._measure_orders(events, initial=initial, sample=True, **options)
    for result in (run, sampled):
        if any(result[key] != value for key, value in expected.items()):
            raise ValueError(f"Timed replay disagrees with the reference for {variant}")
    elapsed = run["elapsed_ns"]
    samples = sampled["latency_ns"].ravel()
    if elapsed <= 0 or len(samples) != len(events) - initial or np.min(samples) < 0:
        raise ValueError("Invalid replay timing")
    p50, p95, p99, p999 = np.percentile(samples, [50, 95, 99, 99.9])
    return {
        "price_index": variant[0],
        "order_layout": variant[1],
        "storage": variant[2],
        "cpu": run["cpu"],
        "setup_ns": run["setup_ns"],
        "elapsed_ns": elapsed,
        "events_per_second": len(samples) * 1e9 / elapsed,
        "p50_ns": p50,
        "p95_ns": p95,
        "p99_ns": p99,
        "p99_9_ns": p999,
    }, samples


def summarize(rows, events):
    """Omit a counter median if even one pass lacks a reading."""
    summary = []
    for prices, layout, storage in VARIANTS:
        times = [
            r
            for r in rows
            if (r["price_index"], r["order_layout"], r["storage"]) == (prices, layout, storage)
        ]
        medians = {"price_index": prices, "order_layout": layout, "storage": storage}
        for key in ("setup_ns", "events_per_second", "p50_ns", "p95_ns", "p99_ns", "p99_9_ns"):
            medians[key] = statistics.median(r[key] for r in times)
        for key in COUNTERS:
            counts = [r["cpu"][key] for r in times]
            medians[f"{key}_per_event"] = (
                None if None in counts else statistics.median(counts) / events
            )
        summary.append(medians)
    return summary


def run(output, *, events=100_000, repeats=12, seed=17):
    if not 256 <= events <= 1_000_000 or not 1 <= repeats <= 100 or seed < 0:
        raise ValueError("Use 256..1000000 events, 1..100 repeats and a nonnegative seed")
    manifest = {
        "schema_version": 2,
        "events_per_pass": events,
        "repeats": repeats,
        "seed": seed,
        "shapes": SHAPES,
        "variants": VARIANTS,
        "native": build_info(),
        "scope": "Order matching and quote replay after loading both sides of the book",
    }
    output = create_experiment(output, manifest)
    reports = []
    for levels, depth in SHAPES:
        tape, initial = order_flow(levels=levels, depth=depth, events=events, seed=seed)
        tape.flags.writeable = False
        # The generator only reprices inward. Use the opening book to size the ladder.
        prices = tape[:initial, 4]
        bounds = (int(prices.min()), int(prices.max()))
        expected = check_tape(tape, initial, bounds)
        rows = []
        for repeat in range(repeats):
            # Rotate the first variant to balance its position over a complete rotation.
            for position in range(len(VARIANTS)):
                variant = VARIANTS[(repeat + position) % len(VARIANTS)]
                row, samples = measure(tape, initial, bounds, variant, expected)
                name = f"{levels}-{repeat}-{'-'.join(variant)}.npy"
                np.save(output / "runs" / name, samples, allow_pickle=False)
                rows.append({"repeat": repeat, "position": position, **row})
        report = {
            "levels_per_side": levels,
            "orders_per_level": depth,
            "initial_orders": initial,
            "pooled_capacity": initial,
            "dense_price_range": bounds,
            "tape_sha256": hashlib.sha256(tape).hexdigest(),
            "actions": np.bincount(tape[initial:, 1], minlength=5)[1:].tolist(),
            "reference": expected,
            "runs": rows,
            "medians": summarize(rows, events),
        }
        reports.append(report)
        print(f"{levels} levels per side, {depth} orders per level, {expected['fills']} fills")
        for row in report["medians"]:
            cycles = row["cycles_per_event"]
            cpu = f"{cycles:.1f} cycles/event" if cycles is not None else "cycles unavailable"
            print(
                f"  {row['price_index']:5} {row['order_layout']} {row['storage']:7}  "
                f"{row['events_per_second'] / 1e6:6.2f} M events/s  p99 {row['p99_ns']:.1f} ns  "
                f"{cpu}"
            )
    write_json(output / "report.json", reports)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--events", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    try:
        run(args.output, events=args.events, repeats=args.repeats, seed=args.seed)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Order benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
