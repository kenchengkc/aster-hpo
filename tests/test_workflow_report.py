"""Regressions for offline reporting of the archived A100 campaign timings."""

import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.common import read_json
from benchmarks.workflow_report import EVIDENCE, render_report


@pytest.fixture(scope="module")
def evidence():
    return read_json(EVIDENCE / "manifest.json"), read_json(EVIDENCE / "records.json")


def test_archived_medians_and_paired_speedups_without_site_packages():
    run = subprocess.run(
        [sys.executable, "-S", "-m", "benchmarks.workflow_report"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [" ".join(line.split()) for line in run.stdout.splitlines()]
    # The small eager workflow's ratio of medians would be 5.01, not 4.955.
    assert "128 / 2,048 Eager CUDA 4.625 4.955× 4.929 4.182×" in lines
    assert "128 / 2,048 Optimized CUDA 0.923 1.000× 1.165 1.000×" in lines
    assert "4,096 / 32,768 NumPy (1 worker) 16.720 4.639× 16.809 4.339×" in lines
    assert "4,096 / 32,768 NumPy (4 workers) 8.865 2.565× 8.970 2.414×" in lines


def test_entire_missing_seed_and_duplicate_campaign_rejected(evidence):
    manifest, records = evidence
    with pytest.raises(ValueError, match=r"Missing full-budget campaigns.*31000"):
        render_report(manifest, [r for r in records if r["job"]["seed"] != 31000])
    with pytest.raises(ValueError, match=r"[Dd]uplicate.*tiny-31000-numpy-full-w1"):
        render_report(manifest, [*records, records[0]])


@pytest.mark.parametrize("duration", [float("inf"), 0, True])
def test_invalid_duration_names_campaign_and_clock(evidence, duration):
    manifest, records = evidence
    bad = {**records[0], "process_seconds": duration}
    with pytest.raises(ValueError, match="tiny-31000-numpy-full-w1.*process_seconds"):
        render_report(manifest, [bad, *records[1:]])


def test_duplicate_metric_cannot_overwrite_an_observation(evidence):
    manifest, records = evidence
    first = records[0]
    bad = {**first, "metrics": [*first["metrics"], first["metrics"][0]]}
    with pytest.raises(ValueError, match="duplicate.*metric"):
        render_report(manifest, [bad, *records[1:]])


def test_twenty_search_archive(tmp_path, capsys):
    import gzip

    from benchmarks.persistent_workflow import report

    folder = EVIDENCE.parent / "a100-followup-2026-12-31" / "series"
    for name in ("manifest.json", "summary.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    (tmp_path / "records.json").write_bytes(
        gzip.decompress((folder / "records.json.gz").read_bytes())
    )
    report(tmp_path)
    rendered = capsys.readouterr().out
    assert "15 sequences, 300 workflows, 5700 evaluations" in rendered
    assert "runs 2 through 20" in rendered
    assert "reused_pool-native-w4 / reused_pool-cuda-w1" in rendered
    assert "winners 60/60" in rendered
