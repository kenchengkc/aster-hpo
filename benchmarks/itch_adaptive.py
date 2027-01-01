"""Compare three MoldUDP64 publishers on the same scaled message arrivals."""

import argparse
import statistics
from pathlib import Path

import aster_hpo_native as native
import numpy as np

from .common import create_experiment, write_json
from .itch_bench import OPEN_NS, describe
from .itch_packing import AUDIT_SPEEDS, CONTROL, measure_policy
from .itch_reference import reference_itch

# Keep the Phase 7 winner fixed across both speeds and both minutes.
FIXED = {"max_messages": 24, "max_wait_ns": 5_000}
POLICIES = {"single": CONTROL, "fixed": FIXED, "adaptive": {**FIXED, "adaptive": True}}


def _compare(rows):
    medians = {}
    for name in POLICIES:
        runs = [row[name] for row in rows]
        medians[name] = {key: statistics.median(r[key] for r in runs) for key in runs[0]}

    comparisons = {}
    for baseline in ("single", "fixed"):
        comparisons[baseline] = {}
        for metric in ("p50_ns", "p99_ns", "p99_9_ns", "drain_events_per_second"):
            ratios = [r["adaptive"][metric] / r[baseline][metric] for r in rows]
            higher = metric == "drain_events_per_second"
            comparisons[baseline][metric] = {
                "geometric_ratio": statistics.geometric_mean(ratios),
                "wins": sum(1 for x in ratios if (x > 1 if higher else x < 1)),
            }
    return {"medians": medians, "adaptive_vs": comparisons, "runs": rows}


def run(input_path, output, *, start_ns=OPEN_NS):
    if not 0 <= start_ns < 86_400_000_000_000:
        raise ValueError("Expected a start time in nanoseconds since midnight")
    data = np.memmap(input_path, mode="r", dtype=np.uint8)
    info = dict(describe(data, start_ns), start_ns=start_ns)
    names = list(POLICIES)
    orders = [names[i:] + names[:i] for i in range(len(names))]
    manifest = {
        "input": info,
        "native": native.build_info(),
        "policies": POLICIES,
        "speeds": list(AUDIT_SPEEDS),
        "orders": orders,
    }
    output = create_experiment(output, manifest)
    reference = reference_itch(input_path)
    report = {}
    for speed in AUDIT_SPEEDS:
        rows = []
        for index, order in enumerate(orders):
            row = {"order": order}
            for name in order:
                row[name] = measure_policy(data, info, reference, speed, POLICIES[name])
            # Remove sender pacing only after planning exactly the same datagrams.
            for name in order:
                config = {**POLICIES[name], "drain": True}
                drain = measure_policy(data, info, reference, speed, config)
                for key in ("packets", "max_hold_ns", "mean_hold_ns"):
                    if row[name][key] != drain[key]:
                        raise ValueError("Unpaced run disagrees with the packet schedule")
                row[name]["drain_events_per_second"] = drain["events_per_second"]
                row[name]["drain_elapsed_ns"] = drain["elapsed_ns"]
            rows.append(row)
            write_json(output / "runs" / f"{speed}x-{index}.json", row)
            print(f"{speed}x round {index + 1} verified", flush=True)
        report[str(speed)] = _compare(rows)
        for name, m in report[str(speed)]["medians"].items():
            print(
                f"{speed}x {name:8} {m['events_per_second']:,.1f} msg/s, "
                f"p99 {m['p99_ns'] / 1000:,.2f} µs, p99.9 {m['p99_9_ns'] / 1000:,.2f} µs, "
                f"unpaced {m['drain_events_per_second']:,.0f} msg/s",
                flush=True,
            )
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-ns", type=int, default=OPEN_NS)
    args = parser.parse_args()
    run(args.input, args.output, start_ns=args.start_ns)


if __name__ == "__main__":
    main()
