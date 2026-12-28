import pytest

from benchmarks.selection_analysis import summarize

pytest.importorskip("scipy")


def _row(seed, baseline=1, loss=1, case="near_ties"):
    row = {
        "case": case,
        "seed": seed,
        "methods": {
            "uniform": {"winner": 0, "loss": baseline, "retained": [0, 1, 2, 3], "calls": 24},
            "paired": {"winner": 1, "loss": loss, "retained": [1, 2], "calls": 24},
        },
    }
    if case != "hedging":
        row["optimum"] = [2, 3]
    return row


def _report(records, seeds=(0,), cases=("near_ties",)):
    return summarize(
        records, cases=cases, seeds=seeds, methods=("uniform", "paired"), budget=24, epsilon=1
    )


def test_pair_by_optimizer_seed_and_count_only_loss_of_every_optimum():
    rows = [_row(2, 2, 2), _row(1, 3, 1), _row(0, 1, 3)]
    rows[1]["methods"]["paired"]["retained"] = [1]
    group = _report(rows, seeds=range(3))["near_ties"]
    result = group["paired"]
    assert result["n"] == 3 and result["mean_loss"] == 2
    assert result["above_epsilon"] == 2 and result["all_optima_lost"] == 1
    delta = result["vs_uniform"]
    assert delta["mean_difference"] == 0
    assert delta["wins"] == delta["ties"] == delta["losses"] == 1
    # Differences -2, 0, 2 give a t half-width of t(.975, 2) * 2 / sqrt(3).
    assert delta["interval95"] == pytest.approx([-4.9682754, 4.9682754])
    assert group["uniform"]["vs_uniform"]["interval95"] is None


@pytest.mark.parametrize("seeds", [(0,), (0, 1)])
def test_audit_losses_do_not_imply_regret_or_precision_for_constant_differences(seeds):
    rows = [_row(s, 0.5, 0.75, "hedging") for s in seeds]
    report = _report(rows, seeds, ("hedging",))["hedging"]["paired"]
    assert report["above_epsilon"] is report["all_optima_lost"] is None
    assert report["vs_uniform"]["mean_difference"] == 0.25
    assert report["vs_uniform"]["interval95"] is None


def test_incomplete_duplicate_and_unplanned_records_fail_closed():
    for rows in [[], [_row(0), _row(0)], [_row(1)], [_row(False)], [_row(0, case="other")]]:
        with pytest.raises(ValueError):
            _report(rows)
    row = _row(0)
    del row["methods"]["paired"]
    with pytest.raises(ValueError):
        _report([row])


@pytest.mark.parametrize(
    "bad",
    [
        {"calls": 23},
        {"loss": float("inf")},
        {"loss": float("nan")},
        {"loss": -1},
        {"loss": 0},
        {"winner": 2},
        {"winner": 3},
        {"retained": [1, 1]},
        {"winner": 0, "retained": [0], "loss": 4},
    ],
)
def test_invalid_method_outcomes_are_not_averaged(bad):
    row = _row(0)
    row["methods"]["paired"].update(bad)
    with pytest.raises(ValueError):
        _report([row])


def test_candidate_ids_must_be_in_the_uniform_pool():
    row = _row(0)
    row["optimum"] = [2, 9]
    with pytest.raises(ValueError):
        _report([row])
    row = _row(0)
    row["methods"]["paired"]["retained"].append(9)
    with pytest.raises(ValueError):
        _report([row])
