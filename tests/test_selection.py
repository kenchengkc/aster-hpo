import math

import pytest

from aster_hpo import Replication, WorkerPool
from aster_hpo.selection import paired_scores, paired_search

CONFIGS = [{"i": i} for i in range(4)]
PILOT = ((7, -3), (-5, 5), (1.5, 1.5), (1, 1))


def loss(config, replication):
    i = config["i"]
    if replication.phase == "search":
        return PILOT[i][replication.index]
    return (9, 8, 0, 0.1)[i]


def test_scores_use_all_paired_differences_including_self():
    # Candidate 1 has the lowest mean, but its largest paired disadvantage
    # is against candidate 0 (mean gap -2 and standard error 10).
    assert paired_scores(PILOT) == pytest.approx((12, 8, 6.5, 6))
    shifted = [(a + 1000, b - 250) for a, b in PILOT]
    assert paired_scores(shifted) == pytest.approx(paired_scores(PILOT))
    assert paired_scores(((0, 0), (2, 2))) == (0, 2)
    assert paired_scores(PILOT, penalty=0) == (2, 0, 1.5, 1)


def test_exact_cost_and_fresh_finalists_choose_by_final_mean_only():
    result = paired_search(loss, CONFIGS, budget=14, pilot=2, finalists=2, seed=42)
    assert result.scores == pytest.approx((12, 8, 6.5, 6))
    assert result.finalists == (3, 2)
    # Pooling pilot losses with fresh samples would select candidate 3.
    assert result.winner == 2
    for stage, phase, indices, count in (
        (result.screen, "search", range(4), 2),
        (result.final, "finalist", result.finalists, 3),
    ):
        assert [t.config for t in stage.trials] == [CONFIGS[i] for i in indices]
        for trial in stage.trials:
            assert [o.replication for o in trial.observations] == [
                Replication.create(42, trial.config, n, phase, True) for n in range(count)
            ]
    assert (
        result.screen.metadata["session_attempts"] + result.final.metadata["session_attempts"] == 14
    )
    assert paired_search(loss, CONFIGS, budget=14, pilot=2, finalists=2, penalty=0).finalists == (
        1,
        3,
    )


def test_ties_resolve_by_pilot_mean_then_original_index():
    rows = ((1, 1), (1, -1), (-4, 8), (1, -1))

    def tied(config, rep):
        return rows[config["i"]][rep.index] if rep.phase == "search" else 0

    result = paired_search(tied, CONFIGS, budget=11, pilot=2, finalists=3)
    assert result.scores == pytest.approx((5, 5, 9, 5))
    assert result.finalists == (1, 3, 0)
    assert result.winner == 1


def test_pool_runs_both_stages_with_identical_selection():
    with WorkerPool(2) as pool:
        result = paired_search(
            loss, CONFIGS, budget=14, pilot=2, finalists=2, workers=2, worker_pool=pool
        )
    assert result.finalists == (3, 2)
    assert result.winner == 2
    assert result.screen.metadata["execution_backend"] == "persistent_processes"
    assert result.final.metadata["execution_backend"] == "persistent_processes"


@pytest.mark.parametrize(
    "changes",
    [
        {"pilot": 1},
        {"pilot": 2.0},
        {"finalists": True},
        {"finalists": 1},
        {"finalists": 5},
        {"budget": 8},
        {"budget": 11},
        {"budget": 12.0},
        {"penalty": -1},
        {"penalty": math.nan},
        {"penalty": math.inf},
        {"penalty": True},
        {"seed": False},
        {"workers": 0},
        {"configs": []},
        {"configs": [{"x": 1, "y": 2}, {"y": 2, "x": 1}]},
    ],
)
def test_validate_before_spending(changes):
    calls = []
    kwargs = dict(configs=CONFIGS, budget=12, pilot=2, finalists=2)
    with pytest.raises(ValueError):
        paired_search(lambda *args: calls.append(args) or 0, **{**kwargs, **changes})
    assert calls == []


@pytest.mark.parametrize(
    "rows",
    [
        (),
        ((), ()),
        ((1,), (1,)),
        ((1, 2), (3, 4, 5)),
        ((1, 2), (3, math.inf)),
        ((math.nan, 1), (2, 3)),
        ((1e308, 0), (-1e308, 0)),
    ],
)
def test_paired_scores_require_finite_matched_replicates(rows):
    with pytest.raises(ValueError):
        paired_scores(rows)


@pytest.mark.parametrize("phase", ["search", "finalist"])
def test_no_winner_after_a_failed_trial(phase):
    def broken(config, replication):
        if replication.phase == phase and config["i"] == 0:
            return math.nan
        return 0

    with pytest.raises(RuntimeError, match="non-finite"):
        paired_search(broken, CONFIGS, budget=12, pilot=2, finalists=2)


def test_pair_before_averaging_to_keep_small_gaps_on_large_common_losses():
    rows = ((1e16, 1e16 + 2), (1e16, 1e16))
    assert paired_scores(rows, penalty=0) == (1, 0)
    assert paired_scores(rows) == pytest.approx((2, 0))


def test_finite_standard_error_despite_overflowing_sample_deviation():
    scores = paired_scores(((1.7e308, -1.7e308), (0.0, 0.0)))
    assert scores == pytest.approx((1.7e308, 1.7e308))
