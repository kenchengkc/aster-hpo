"""Compare three MoldUDP64 publishers on the same scaled message arrivals."""

import argparse
import statistics
from contextlib import nullcontext
from pathlib import Path

import aster_hpo_native as native
import numpy as np

from .common import create_experiment, write_json
from .itch_bench import OPEN_NS, describe
from .itch_packing import AUDIT_SPEEDS, CONTROL, measure_policy
from .itch_reference import reference_itch
from .linux_isolation import isolate_cpus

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


def run(input_path, output, *, start_ns=OPEN_NS, cpus=None, isolation=None, rounds=3):
    if not 0 <= start_ns < 86_400_000_000_000:
        raise ValueError("Expected a start time in nanoseconds since midnight")
    if isolation is not None and cpus is None:
        raise ValueError("CPU isolation requires --cpus SENDER RECEIVER")
    if rounds not in (1, 3):
        raise ValueError("Use three rounds for comparisons or one for validation")
    data = np.memmap(input_path, mode="r", dtype=np.uint8)
    info = dict(describe(data, start_ns), start_ns=start_ns)
    names = list(POLICIES)
    orders = [names[i:] + names[:i] for i in range(rounds)]
    manifest = {
        "input": info,
        "native": native.build_info(),
        "policies": POLICIES,
        "speeds": list(AUDIT_SPEEDS),
        "orders": orders,
    }
    scope = nullcontext() if cpus is None else isolate_cpus(*cpus, mode=isolation or "isolated")
    with scope as placement:
        if placement is not None:
            manifest["placement"] = placement
        output = create_experiment(output, manifest)
        report = _replay(data, info, reference_itch(input_path), output, orders, placement)
    # A completed report also requires successful isolation checks and cleanup.
    write_json(output / "report.json", report)
    return report


def _replay(data, info, reference, output, orders, placement):
    cpus = {} if placement is None else {k: placement[k] for k in ("sender_cpu", "receiver_cpu")}
    policies = {k: {**config, **cpus} for k, config in POLICIES.items()}
    report = {}
    for speed in AUDIT_SPEEDS:
        rows = []
        for index, order in enumerate(orders):
            row = {"order": order}
            for name in order:
                row[name] = measure_policy(data, info, reference, speed, policies[name])
            # Remove sender pacing only after planning exactly the same datagrams.
            for name in order:
                config = {**policies[name], "drain": True}
                drain = measure_policy(data, info, reference, speed, config)
                for key in ("packets", "max_hold_ns", "mean_hold_ns"):
                    if row[name][key] != drain[key]:
                        raise ValueError("Unpaced run disagrees with the packet schedule")
                row[name]["drain_events_per_second"] = drain["events_per_second"]
                row[name]["drain_elapsed_ns"] = drain["elapsed_ns"]
            if placement is not None:
                row["diagnostics"] = {}
                for name in order:
                    path = output / "runs" / f"{speed}x-{index}-{name}.npz"
                    sample = measure_policy(
                        data, info, reference, speed, policies[name], trace_path=path
                    )
                    if sample["packets"] != row[name]["packets"]:
                        raise ValueError("Traced run changed the packet count")
                    row["diagnostics"][name] = sample
                    trace = sample["trace"]
                    print(
                        f"{speed}x {name} kernel RX p99 {trace['rx_p99_ns'] / 1000:.2f} µs", end=""
                    )
                    for role in ("sender", "receiver"):
                        t = trace[role]
                        print(
                            f" {role} counters={t['cpu']['status']} trace={t['trace_status']}",
                            end="",
                        )
                    print(flush=True)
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
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-ns", type=int, default=OPEN_NS)
    parser.add_argument(
        "--cpus",
        nargs=2,
        type=int,
        metavar=("SENDER", "RECEIVER"),
        help="Pin both Linux threads and collect a separate diagnostic pass",
    )
    parser.add_argument(
        "--isolation",
        choices=("isolated", "partition", "pinned"),
        help="Verify existing isolation (default), create a partition, or only pin",
    )
    parser.add_argument("--rounds", type=int, choices=(1, 3), default=3)
    args = parser.parse_args()
    run(
        args.input,
        args.output,
        start_ns=args.start_ns,
        cpus=args.cpus,
        isolation=args.isolation,
        rounds=args.rounds,
    )


if __name__ == "__main__":
    main()
