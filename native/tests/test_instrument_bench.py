"""Verify multi-instrument replay inputs, execution checks and stored timings."""

import hashlib
import json
from itertools import product

import numpy as np
import pytest

from benchmarks import instrument_bench as bench
from benchmarks.order_flow import order_flow


def test_round_robin_and_reference_checks():
    tape, initial, expected = bench.prepare(256, 17)
    assert tape.shape == (initial + 8 * 256, 7)
    assert tape.flags.c_contiguous and not tape.flags.writeable
    for i in range(8):
        stream, count = order_flow(levels=1024, depth=1, events=256, seed=17 + i)
        assert initial == 8 * count
        np.testing.assert_array_equal(tape[i::8, 0], i)
        np.testing.assert_array_equal(tape[i::8, 1:], stream)
    actual = [dict(book) for book in expected]
    actual[1]["fills"] = actual[1]["fills"][1:]
    with pytest.raises(ValueError, match="Instrument 1.*fills"):
        bench.verify({"instruments": actual}, expected, capture=True)
    actual[3]["resting"] = actual[3]["resting"][1:]
    with pytest.raises(ValueError, match="Instrument 3.*resting"):
        bench.verify({"instruments": actual}, expected, capture=False)


def test_benchmark_profiles_and_latency(tmp_path):
    output = tmp_path / "study"
    bench.run(output, events=256, repeats=1)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["tape_sha256"] == hashlib.sha256(bench.prepare(256, 17)[0]).hexdigest()
    assert manifest["cpus"] == []
    assert manifest["profiles"]["dense"]["pool_capacity"] == 2048
    assert manifest["initial_orders"] == 8 * 2048
    report = json.loads((output / "report.json").read_text())
    assert [row["events"] for row in report["reference"]] == [2048 + 256] * 8
    variants = list(product(("tree", "dense"), (0, 1, 2, 4)))
    assert len(report["runs"]) == len(report["medians"]) == 32
    assert len(list((output / "runs").glob("*.npy"))) == 24
    for row, median in zip(report["runs"], report["medians"], strict=True):
        profile, workers = variants[row["position"]]
        assert row["profile"] == profile and row["workers"] == workers
        rate, burst = row["rate"], row["burst"]
        assert row["events_per_second"] == 2048e9 / row["elapsed_ns"]
        assert median.items() <= row.items()
        if rate:
            samples = np.load(output / "runs" / f"{profile}-{workers}-{rate}-{burst}-0.npy")
            assert samples.shape == (2048,)
            assert row["p99_ns"] == np.percentile(samples, 99)
            assert row["p99_9_ns"] == np.percentile(samples, 99.9)
        else:
            assert "p99_ns" not in row
    with pytest.raises(FileExistsError):
        bench.run(output, events=256, repeats=1)


def test_pinning_requires_distinct_allowed_cpus(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.native, "allowed_cpus", lambda: [1, 3])
    with pytest.raises(ValueError, match="five allowed CPUs"):
        bench.run(tmp_path / "study", events=256, repeats=1, pin=True)
