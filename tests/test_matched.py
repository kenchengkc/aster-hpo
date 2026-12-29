import copy
import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from benchmarks.matched import BUDGET, METHODS, campaign, replay, run, summarize_archive  # noqa: E402


def test_stages_are_exact_and_replay_rejects_extra_or_missing_draws():
    case = campaign("near_ties", 713)
    assert set(case["methods"]) == set(METHODS)
    for row in case["methods"].values():
        assert row["calls"] == BUDGET
        assert row["winner"] in row["retained"]
        assert len(row["retained"]) >= 2
    assert case["methods"]["paired"]["retained"] == case["methods"]["pooled"]["retained"]
    assert case["draws"]["audit"] == [[] for _ in range(6)]
    replay(case)
    for action in ("extra", "missing", "nan", "winner"):
        bad = copy.deepcopy(case)
        draws = bad["draws"]["search"][0]
        if action == "extra":
            draws.append(3)
        elif action == "missing":
            draws.pop()
        elif action == "nan":
            draws[0] = math.nan
        else:
            bad["methods"]["paired"]["winner"] = 10
        with pytest.raises(ValueError):
            replay(bad)


def test_only_locked_winners_receive_shared_audits():
    from benchmarks.matched import AUDITS

    calls = []

    def objective(config, replication):
        calls.append((config, replication))
        return config["learning_rate"] + replication.index / 100

    row = campaign("hedging", 716, objective=objective)
    locked = {r["winner"] for r in row["methods"].values()}
    assert {i for i, a in enumerate(row["draws"]["audit"]) if a} == locked
    assert sum(r.phase == "audit" for _, r in calls) == len(locked) * AUDITS
    assert all(c["width"] == 8 for c, _ in calls)
    assert len({(r.training_seed, r.phase) for _, r in calls}) == len(calls)
    assert all(r.phase == "audit" for _, r in calls[-len(locked) * AUDITS :])
    replay(row)


def test_archive_recomputes_paired_summary_and_refuses_incomplete_data(tmp_path):
    destination = tmp_path / "results"
    report = run(destination, suite="synthetic", seeds=2, workers=1)
    assert summarize_archive(destination) == report
    with pytest.raises(FileExistsError):
        run(destination, suite="synthetic", seeds=2, workers=1)
    (destination / "records.jsonl.gz").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest"):
        summarize_archive(destination)


def test_public_search_matches_paired_campaign_on_the_same_draws():
    from aster_hpo.selection import paired_search
    from benchmarks.synthetic import SyntheticObjective, pool

    for seed in range(10):
        result = paired_search(
            SyntheticObjective("near_ties"),
            pool(seed, 6),
            budget=BUDGET,
            pilot=6,
            finalists=3,
            seed=seed,
        )
        row = campaign("near_ties", seed)
        assert result.winner == row["methods"]["paired"]["winner"]
        assert list(result.finalists) == row["methods"]["paired"]["retained"]
        assert [t.losses for t in result.screen.trials] == row["draws"]["search"]
        for index, trial in zip(result.finalists, result.final.trials, strict=True):
            assert trial.losses == row["draws"]["finalist"][index][:20]


def test_resume_rejects_protocol_changes_and_audits_old_results(tmp_path):
    output = tmp_path / "run"
    first = run(output, suite="synthetic", seeds=1, workers=1)
    with pytest.raises(ValueError, match="settings"):
        run(output, suite="synthetic", seeds=3, workers=1, resume=True)
    target = next((output / "runs").glob("*.json"))
    target.unlink()
    assert first == run(output, suite="synthetic", seeds=1, workers=1, resume=True)


def test_fine_tuning_keeps_width_and_audits_in_a_separate_phase():
    widths, rates = set(), set()

    def objective(config, replication):
        widths.add(config["width"])
        rates.add(config["learning_rate"])
        return config["regularization"]

    row = campaign("hedging_local", 105, objective=objective)
    assert widths == {8} and 0.024 <= min(rates) < max(rates) <= 0.0375
    assert sum(map(len, row["draws"]["audit"])) >= 24
    replay(row)


def test_archive_refuses_unreported_design_change(tmp_path):
    import json

    output = tmp_path / "suite"
    run(output, suite="synthetic", seeds=1, workers=1)
    path = output / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["budget"] = BUDGET + 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="design"):
        summarize_archive(output)


def test_resume_checks_synthetic_outcomes_even_when_valid_shapes_match(tmp_path):
    from benchmarks.common import read_json, write_json

    output = tmp_path / "continued"
    run(output, suite="synthetic", seeds=1, workers=1)
    path = next((output / "runs").glob("near_ties-*.json"))
    row = read_json(path)
    for entry in row["methods"].values():
        entry["retained"] = list(reversed(entry["retained"]))
    write_json(path, row)
    with pytest.raises(ValueError, match="replay"):
        run(output, suite="synthetic", seeds=1, workers=1, resume=True)


def test_replay_detects_invented_synthetic_regret():
    row = campaign("near_ties", 955)
    del row["draws"]
    replay(row)
    row["methods"]["race"]["loss"] += 0.01
    with pytest.raises(ValueError, match="replay"):
        replay(row)


def test_comparison_uses_paired_seeds_and_the_selected_reference(tmp_path):
    output = tmp_path / "contrast"
    run(output, suite="synthetic", seeds=3, workers=1)
    compared = summarize_archive(output, baseline="mean")
    case = compared["near_ties"]
    delta = case["paired"]["vs_mean"]["mean_difference"]
    assert delta == pytest.approx(case["paired"]["mean_loss"] - case["mean"]["mean_loss"])
    assert case["mean"]["vs_mean"]["ties"] == 3
    with pytest.raises(ValueError):
        summarize_archive(output, baseline="missing")


def test_negative_observed_hedge_mse_is_invalid_even_for_losers():
    with pytest.raises(ValueError, match="MSE"):
        campaign("hedging", 22, objective=lambda config, replication: -0.01)


@pytest.mark.parametrize("suite", ["hedging", "hedging_local"])
def test_saved_hedges_reproduce_every_decision_and_report(suite):
    import json
    from pathlib import Path

    archive = Path(__file__).resolve().parents[1] / "docs/evidence/matched" / suite
    expected = json.loads((archive / "summary.json").read_text())[suite]
    replayed = summarize_archive(archive)[suite]
    assert set(replayed) == set(expected) == set(METHODS)
    for method, actual in replayed.items():
        reference = expected[method]
        assert actual["n"] == reference["n"] == 192
        assert actual["mean_loss"] == reference["mean_loss"]
        # SciPy versions can differ in the last digits of Student's t quantiles.
        delta, saved = actual["vs_uniform"], reference["vs_uniform"]
        for key in ("mean_difference", "wins", "ties", "losses"):
            assert delta[key] == saved[key]
        if saved["interval95"] is None:
            assert delta["interval95"] is None
        else:
            assert delta["interval95"] == pytest.approx(saved["interval95"], rel=1e-8, abs=1e-16)
