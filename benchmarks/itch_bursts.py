"""Plot local multicast throughput and delays by second of recorded ITCH time."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from .itch_sample import HEADER


def arrivals(tape, manifest):
    data = np.memmap(tape, mode="r", dtype=np.uint8)
    if hashlib.sha256(data).hexdigest() != manifest["tape_sha256"]:
        raise ValueError("The tape differs from the benchmark input")
    pos, times = 0, []
    while pos < len(data):
        size, _, _, high, low = HEADER.unpack_from(data, pos)
        offset = ((high << 32) | low) - manifest["start_ns"]
        if offset >= 0:
            times.append(offset)
        pos += size + 2
    if len(times) != manifest["timed_messages"] or pos != len(data):
        raise ValueError("Unexpected message count or length")
    return np.asarray(times, dtype=np.int64)


def plot(tape, study, output):
    manifest = json.loads((study / "manifest.json").read_text())
    runs = json.loads((study / "report.json").read_text())["runs"]
    times = arrivals(tape, manifest)
    speed = manifest["speeds"][1]
    seconds = times // 1_000_000_000
    bins, start, counts = np.unique(seconds, return_index=True, return_counts=True)
    rates, delays = [], []
    for run in runs:
        if run["transport"] != "multicast":
            continue
        if not run["speed"]:
            rates.append(run["events_per_second"])
            continue
        path = study / "runs" / f"multicast-{speed}-{run['repeat']}.npy"
        samples = np.load(path, allow_pickle=False)
        if samples.shape != times.shape or samples.max() != run["max_ns"]:
            raise ValueError(f"Unexpected samples in {path}")
        delays.append(
            [
                np.percentile(samples[i : i + n], 99) / 1e6
                for i, n in zip(start, counts, strict=True)
            ]
        )

    fig, (traffic, latency) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, layout="constrained")
    fig.suptitle(f"Local multicast at {speed}× recorded speed", fontsize=15, weight="bold")
    for ax in (traffic, latency):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", color="#dde3e9")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.set_xlim(0, bins[-1] + 1)
    traffic.bar(bins + 0.5, counts * speed, color="#206883", width=0.85)
    traffic.axhline(
        statistics.median(rates), color="#a13d12", linestyle="--", label="Median unpaced throughput"
    )
    traffic.set_ylabel("Scheduled messages/s")
    traffic.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M"))
    traffic.legend(loc="upper left", frameon=False)
    # Keep each bucket one second wide even when the feed has a quiet interval.
    latency.bar(bins + 0.5, np.median(delays, axis=0), width=0.85, color="#a13d12", label="Median")
    latency.vlines(
        bins + 0.5, np.min(delays, axis=0), np.max(delays, axis=0), color="#162c41", label="Range"
    )
    latency.set_ylabel("p99 delay (ms)")
    latency.set_xlabel("Seconds of exchange time since the start of the benchmark window")
    latency.legend(loc="upper left", frameon=False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plot(args.input, args.study, args.output)
