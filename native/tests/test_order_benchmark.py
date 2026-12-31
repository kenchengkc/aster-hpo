"""Check the replay benchmark's saved timings and correctness gate."""

import json

import numpy as np
import pytest

from benchmarks.order_book_bench import SHAPES, VARIANTS, check_tape, measure, run, summarize
from benchmarks.order_flow import order_flow


def test_replay_timing_and_rotation(tmp_path):
    output = tmp_path / "study"
    run(output, events=512, repeats=2)
    reports = json.loads((output / "report.json").read_text())
    assert len(reports) == len(SHAPES)
    for report, (levels, depth) in zip(reports, SHAPES, strict=True):
        assert report["initial_orders"] == 2 * levels * depth
        assert sum(report["actions"]) == 512
        assert len(report["runs"]) == 2 * len(VARIANTS)
        for row in report["runs"]:
            prices, layout, storage = VARIANTS[(row["repeat"] + row["position"]) % len(VARIANTS)]
            assert (row["price_index"], row["order_layout"]) == (prices, layout)
            assert row["storage"] == storage
            assert row["setup_ns"] > 0
            cpu = row["cpu"]
            assert cpu["source"] in {"proc_pid_rusage", "perf_event_open", "unsupported"}
            if cpu["status"] == "ok":
                assert cpu["cycles"] > 0 and cpu["instructions"] > 0
            if cpu["source"] == "proc_pid_rusage":
                assert cpu["cache_misses"] is cpu["branch_misses"] is None
            path = output / "runs" / f"{levels}-{row['repeat']}-{prices}-{layout}-{storage}.npy"
            samples = np.load(path)
            assert samples.shape == (512,)
            assert row["p99_ns"] == np.percentile(samples, 99)
            assert row["events_per_second"] == 512e9 / row["elapsed_ns"]
        first = report["runs"][0]
        other = next(
            r for r in report["runs"] if r["repeat"] == 1 and r["position"] == len(VARIANTS) - 1
        )
        first["cpu"].update(cycles=512, cache_misses=0, branch_misses=0)
        other["cpu"].update(cycles=1536, cache_misses=0, branch_misses=None)
        median = summarize(report["runs"], 512)[0]
        assert median["cycles_per_event"] == 2
        assert median["cache_misses_per_event"] == 0
        assert median["branch_misses_per_event"] is None
    with pytest.raises(FileExistsError):
        run(output, events=512, repeats=2)


def test_measure_rejects_different_executions():
    tape, initial = order_flow(levels=4, depth=2, events=256, seed=17)
    bounds = (99_986, 100_014)
    expected = check_tape(tape, initial, bounds)
    expected["fills"] += 1
    with pytest.raises(ValueError, match="disagrees"):
        measure(tape, initial, bounds, VARIANTS[0], expected)
