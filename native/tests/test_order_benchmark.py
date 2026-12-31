"""Check the replay benchmark's saved timings and correctness gate."""

import json

import numpy as np
import pytest

from benchmarks.order_book_bench import SHAPES, VARIANTS, check_tape, measure, run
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
            prices, layout = VARIANTS[(row["repeat"] + row["position"]) % len(VARIANTS)]
            assert (row["price_index"], row["order_layout"]) == (prices, layout)
            path = output / "runs" / f"{levels}-{row['repeat']}-{prices}-{layout}.npy"
            samples = np.load(path)
            assert samples.shape == (512,)
            assert row["p99_ns"] == np.percentile(samples, 99)
            assert row["events_per_second"] == 512e9 / row["elapsed_ns"]
    with pytest.raises(FileExistsError):
        run(output, events=512, repeats=2)


def test_measure_rejects_different_executions():
    tape, initial = order_flow(levels=4, depth=2, events=256, seed=17)
    expected = check_tape(tape)
    expected["fills"] += 1
    with pytest.raises(ValueError, match="disagrees"):
        measure(tape, initial, VARIANTS[0], expected)
