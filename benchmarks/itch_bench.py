"""Benchmark Nasdaq ITCH replay from a read-only mapping and multicast loopback."""

import argparse
import hashlib
import statistics
from collections import Counter
from pathlib import Path

import aster_hpo_native as native
import numpy as np

from .common import create_experiment, write_json
from .itch_reference import reference_itch
from .itch_sample import HEADER

OPEN_NS = 34_200_000_000_000
TRANSPORTS = ("mmap", "multicast")


def describe(data, start_ns):
    """Count complete frames before and after the requested split, independently of C++."""
    initial, timed = Counter(), Counter()
    pos = timed_start = 0
    first = None
    last = 0
    while pos < len(data):
        if len(data) - pos < HEADER.size:
            raise ValueError("Truncated ITCH header")
        size, kind, _, high, low = HEADER.unpack_from(data, pos)
        end = pos + 2 + size
        if size < HEADER.size - 2 or end > len(data):
            raise ValueError("Invalid ITCH frame length")
        stamp = (high << 32) | low
        if stamp < last:
            raise ValueError("ITCH timestamps must be nondecreasing")
        last = stamp
        if stamp < start_ns:
            initial[chr(kind)] += 1
        else:
            if first is None:
                first = stamp
                timed_start = pos
            timed[chr(kind)] += 1
        pos = end
    if first is None:
        raise ValueError("No messages at or after start_ns")
    return {
        "initial_messages": initial.total(),
        "timed_messages": timed.total(),
        "initial_types": dict(sorted(initial.items())),
        "timed_types": dict(sorted(timed.items())),
        "first_ns": first,
        "last_ns": last,
        "input_bytes": len(data),
        "timed_bytes": len(data) - timed_start,
        "tape_sha256": hashlib.sha256(data).hexdigest(),
    }


def summarize_reference(result):
    return {
        **result,
        "symbols": {
            name: {key: value for key, value in row.items() if key != "quotes"}
            for name, row in result["symbols"].items()
        },
    }


def verify(actual, expected, *, capture):
    if capture:
        if summarize_reference(actual) != summarize_reference(expected):
            raise ValueError("Replay summary disagrees with Python")
        for stock, reference in expected["symbols"].items():
            quotes = actual["symbols"][stock].get("quotes")
            if not np.array_equal(quotes, reference["quotes"]):
                raise ValueError(f"{stock} quotes disagree with Python")
    elif actual != expected:
        raise ValueError("Replay summary disagrees with Python")


def measure(data, manifest, transport, speed, *, capture):
    run = native._core._measure_itch(
        data,
        start_ns=manifest["start_ns"],
        speed=speed,
        multicast=transport == "multicast",
        capture=capture,
    )
    return summarize_measurement(run, manifest, transport, speed)


def summarize_measurement(run, manifest, transport, speed):
    for key in ("initial_messages", "timed_messages", "first_ns", "last_ns"):
        if run[key] != manifest[key]:
            raise ValueError(f"{transport} disagrees with the input on {key}")
    elapsed = run["elapsed_ns"]
    count = run["timed_messages"]
    latency = run["latency_ns"].ravel()
    if elapsed <= 0 or len(latency) != (count if speed else 0):
        raise ValueError("Invalid ITCH replay timing")
    metrics = {"elapsed_ns": elapsed, "events_per_second": count * 1e9 / elapsed}
    if speed:
        if latency.min() < 0 or latency.max() > elapsed:
            raise ValueError("Invalid ITCH latency sample")
        p50, p95, p99, p999 = np.percentile(latency, [50, 95, 99, 99.9])
        metrics.update(p50_ns=p50, p95_ns=p95, p99_ns=p99, p99_9_ns=p999, max_ns=int(latency.max()))
    return run["result"], metrics, latency


def run(input_path, output, *, start_ns=OPEN_NS, speed=60, repeats=6):
    if not 0 <= start_ns < 86_400_000_000_000 or not 1 <= speed < 2**32 or not 1 <= repeats <= 100:
        raise ValueError(
            "Use a valid time since midnight, positive uint32 speed and 1..100 repeats"
        )
    data = np.memmap(input_path, mode="r", dtype=np.uint8)
    manifest = {
        "schema_version": 1,
        "start_ns": start_ns,
        "repeats": repeats,
        "speeds": [0, speed],
        "transports": TRANSPORTS,
        "mold_header_bytes": 20,
        "messages_per_packet": 1,
        "native": native.build_info(),
        **describe(data, start_ns),
    }
    output = create_experiment(output, manifest)
    expected = None
    for transport in TRANSPORTS:
        captured, _, _ = measure(data, manifest, transport, 0, capture=True)
        if expected is None:
            # The reference assumes the decoder has validated frame sizes and order IDs.
            expected = reference_itch(input_path)
        verify(captured, expected, capture=True)
    reference = summarize_reference(expected)
    del expected, captured

    rows, medians = [], []
    for pace in manifest["speeds"]:
        passes = {name: [] for name in TRANSPORTS}
        for repeat in range(repeats):
            for position in range(len(TRANSPORTS)):
                transport = TRANSPORTS[(repeat + position) % len(TRANSPORTS)]
                actual, metrics, samples = measure(data, manifest, transport, pace, capture=False)
                verify(actual, reference, capture=False)
                passes[transport].append(metrics)
                rows.append(
                    {
                        "transport": transport,
                        "speed": pace,
                        "repeat": repeat,
                        "position": position,
                        **metrics,
                    }
                )
                if pace:
                    name = f"{transport}-{pace}-{repeat}.npy"
                    np.save(output / "runs" / name, samples, allow_pickle=False)
        for transport, runs in passes.items():
            med = {key: statistics.median(row[key] for row in runs) for key in runs[0]}
            medians.append({"transport": transport, "speed": pace, **med})
            label = f"{pace}x" if pace else "unpaced"
            tail = f"  p99 {med['p99_ns']:.1f} ns" if pace else ""
            print(f"{transport:9} {label:7}  {med['events_per_second']:,.0f} events/s{tail}")

    report = {"reference": reference, "runs": rows, "medians": medians}
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="input_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-ns", type=int, default=OPEN_NS, help="start in ns since midnight")
    parser.add_argument("--speed", type=int, default=60, help="1 for original exchange timing")
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    try:
        run(**vars(args))
    except (ValueError, OSError, RuntimeError, OverflowError) as error:
        parser.exit(1, f"ITCH benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
