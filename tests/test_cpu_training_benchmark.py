"""CPU benchmark protocol and paired quality checks."""

import gzip
import json

import pytest

pytest.importorskip("numpy")


def test_cpu_searches_rotate_backend_order():
    from benchmarks.cpu_training import BACKENDS, build_jobs, protocol_for
    from benchmarks.hedging import Market

    jobs = build_jobs(protocol_for(Market()))
    orders = [[job["backend"] for job in jobs[i : i + 3]] for i in range(0, len(jobs), 3)]
    assert len(jobs) == 9
    assert all(set(order) == set(BACKENDS) for order in orders)
    assert all(set(position) == set(BACKENDS) for position in zip(*orders, strict=True))


@pytest.mark.parametrize("size", ["small", "large"])
def test_archived_cpu_summary_matches_all_three_backends(size):
    from benchmarks.common import read_json
    from benchmarks.cpu_training import summarize
    from benchmarks.workflow_records import ROOT

    folder = ROOT / "docs/evidence/cpu-training-2026-11-28" / size
    with gzip.open(folder / "records.json.gz", "rt") as handle:
        records = json.load(handle)
    summary = summarize(records, read_json(folder / "manifest.json"))
    assert summary == read_json(folder / "summary.json")


def test_tiny_three_backend_search_and_audit(tmp_path, monkeypatch):
    from benchmarks import cpu_training
    from benchmarks.hedging import Market

    native = pytest.importorskip("aster_hpo_native")
    if not hasattr(native, "TrainingWorkspace"):
        pytest.skip("current native training extension required")
    market = Market(epochs=1, steps=2, batch_paths=3, evaluation_paths=8)
    protocol = cpu_training.protocol_for(market)
    protocol.update(seeds=[31000], count=2, checkpoints=[1], audit_replications=2)
    monkeypatch.setattr(cpu_training, "protocol_for", lambda market: protocol)
    output = tmp_path / "comparison"
    summary = cpu_training.run(output, market)
    assert len(summary["runs"]) == len(summary["comparisons"]) == 3
    for comparison in summary["comparisons"]:
        assert comparison["winner_agreement_count"] == 1
        assert comparison["matched_metrics"]["count"] == 4 * 7
        assert comparison["matched_metrics"]["all_close"]
    manifest = json.loads((output / "manifest.json").read_text())
    records = json.loads((output / "records.json").read_text())
    assert len({r["campaign_pid"] for r in records}) == 3
    with pytest.raises(ValueError, match="per seed and backend"):
        cpu_training.summarize(records[:-1], manifest)
    for invalid in (float("inf"), 0, None):
        bad = {**records[0], "process_seconds": invalid}
        with pytest.raises(ValueError, match="process_seconds"):
            cpu_training.summarize([bad, *records[1:]], manifest)
    record = next(r for r in records if r["backend"]["name"] == "native")
    record["metrics"][0]["metrics"]["bias"] += 1.0
    assert any(
        not c["matched_metrics"]["all_close"]
        for c in cpu_training.summarize(records, manifest)["comparisons"]
    )
