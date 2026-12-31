"""Exercise the standalone replay benchmark without timing thresholds."""

import csv
import json
import os
import subprocess

import pytest


@pytest.fixture(scope="module")
def executable():
    if path := os.environ.get("ASTER_REPLAY_BENCH"):
        return path
    pytest.skip("set ASTER_REPLAY_BENCH to a built replay_bench executable")


def run(executable, *args):
    return subprocess.run([executable, *args], text=True, capture_output=True, timeout=20)


def test_scheduled_latency_and_ring_wraparound(executable, tmp_path):
    import numpy as np

    from benchmarks.replay import reference_replay

    output = tmp_path / "replay"
    args = [
        "--output",
        str(output),
        "--events",
        "257",
        "--rate",
        "3000000",
        "--burst",
        "64",
        "--capacity",
        "1",
        "--seed",
        "42",
    ]
    result = run(executable, *args)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report == json.loads((output / "report.json").read_text())
    assert report["settings"]["seed"] == 42
    assert report["timer_overhead_ns"]["p50"] >= 0
    cases = {(row["schedule"], row["mode"]): row for row in report["cases"]}
    # Match the C++ generator's raw MT19937 draws before applying the walk.
    draws = np.random.RandomState(42).randint(0, 2**32, size=257, dtype=np.uint32)
    mid = 10000 + np.cumsum((draws % 7).astype(np.int64) - 3)
    expected_result = reference_replay(np.column_stack((np.arange(257), mid - 1, mid + 1)))
    for schedule in ("steady", "burst"):
        assert cases[schedule, "inline"]["result"] == cases[schedule, "spsc"]["result"]
        for mode in ("inline", "spsc"):
            row = cases[schedule, mode]
            assert row["result"] == expected_result
            assert row["max_observed_queue_depth"] == (1 if mode == "spsc" else 0)
            assert 0 <= row["blocked_events"] <= 257
            with (output / f"{schedule}-{mode}.csv").open() as handle:
                samples = list(csv.DictReader(handle))
            assert len(samples) == 257
            group = 1 if schedule == "steady" else 64
            assert [int(s["scheduled_ns"]) for s in samples] == [
                i // group * group * 10**9 // 3_000_000 for i in range(257)
            ]
            completion = [int(s["scheduled_ns"]) + int(s["latency_ns"]) for s in samples]
            assert completion == sorted(completion)
            assert row["elapsed_ns"] == completion[-1]
            assert row["events_per_second"] == pytest.approx(257e9 / completion[-1])
            values = sorted(int(s["latency_ns"]) for s in samples)
            assert values[0] >= 0
            for key, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("p99.9", 0.999)):
                x = q * (len(values) - 1)
                lo = int(x)
                expected = values[lo] + (x - lo) * (values[lo + 1] - values[lo])
                assert row["latency_ns"][key] == pytest.approx(expected)

    assert run(executable, *args).returncode != 0
    assert json.loads((output / "report.json").read_text()) == report


def test_overload_preserves_quotes_across_different_queue_sizes(executable):
    args = ["--events", "8192", "--rate", "1000000000", "--burst", "101"]
    first = json.loads(run(executable, *args, "--capacity", "7").stdout)
    second = json.loads(run(executable, *args, "--capacity", "64").stdout)
    control = first["cases"][0]["result"]
    for report in (first, second):
        for row in report["cases"]:
            assert row["result"] == control
            assert row["max_observed_queue_depth"] <= report["settings"]["capacity"]
            if row["blocked_events"]:
                assert row["max_observed_queue_depth"] == report["settings"]["capacity"]


@pytest.mark.parametrize(
    "args",
    [
        ["--events", "0"],
        ["--rate", "1000000001"],
        ["--capacity", "-1"],
        ["--seed", "12ns"],
        ["--burst", "1"],
        ["--rate"],
        ["--unknown", "4"],
    ],
)
def test_invalid_arguments(executable, args):
    result = run(executable, *args)
    assert result.returncode != 0
    assert result.stderr and not result.stdout
