"""The replay engine and the integer cash-flow reference share the same quote tapes."""

import json
import subprocess
import sys

import numpy as np
import pytest

from benchmarks.replay import reference_replay


@pytest.fixture(params=["reference", "native"])
def replay(request):
    if request.param == "reference":
        return reference_replay
    from aster_hpo_native import replay

    return replay


def test_single_quote_cannot_open_a_position(replay):
    quotes = np.array([[0, 1, 10**12]], dtype=np.int64)
    assert replay(quotes) == dict(events=1, trades=0, pnl=0, costs=0, turnover=0)


def test_tied_quotes_cross_the_spread_and_pay_fees(replay):
    quotes = np.array([[0, 99, 101], [0, 101, 103], [0, 98, 100], [1, 97, 99]], dtype=np.int64)
    # Buy at 104, sell two at 97 in one reversal, cover at 100.
    assert replay(quotes, slippage_ticks=1, cost_rate=0.01) == pytest.approx(
        dict(events=4, trades=3, pnl=-13.98, costs=3.98, turnover=398)
    )


def test_delayed_fill_can_trigger_a_new_signal_at_the_same_quote(replay):
    timestamps = [0, 1, 2, 4, 5, 7, 9]
    prices = [100, 102, 98, 96, 110, 112, 109]
    quotes = np.column_stack((timestamps, prices, prices)).astype(np.int64)
    # Buy at t=4, reverse at t=7, cancel the order due at t=10 and cover at t=9.
    assert replay(quotes, delay_ns=3) == dict(events=7, trades=3, pnl=19, costs=0, turnover=429)


def test_half_tick_change_is_below_threshold(replay):
    quotes = np.array([[0, 100, 101], [1, 101, 101], [2, 101, 103]], dtype=np.int64)
    assert replay(quotes) == dict(events=3, trades=2, pnl=-2, costs=0, turnover=204)


def test_delay_cannot_wrap_past_last_timestamp(replay):
    end = np.iinfo(np.int64).max
    quotes = np.array([[end - 2, 1, 1], [end - 1, 2, 2], [end, 3, 3]], dtype=np.int64)
    assert replay(quotes, delay_ns=2) == dict(events=3, trades=0, pnl=0, costs=0, turnover=0)


@pytest.mark.parametrize("delay", [0, 1, 9])
def test_memory_mapped_quotes_match_cash_flows_and_repeat(tmp_path, delay):
    from aster_hpo_native import replay

    rng = np.random.default_rng(47)
    times = rng.integers(0, 5, size=4096).cumsum()
    bids = 10_000 + rng.integers(-4, 5, size=len(times)).cumsum()
    quotes = np.column_stack((times, bids, bids + rng.integers(0, 4, size=len(times))))
    np.save(tmp_path / "quotes.npy", quotes)
    tape = np.load(tmp_path / "quotes.npy", mmap_mode="r")
    options = dict(threshold_ticks=2, delay_ns=delay, slippage_ticks=1, cost_rate=0.0001)
    expected = reference_replay(quotes, **options)
    actual = replay(tape, **options)
    assert actual == pytest.approx(expected, abs=1e-10, rel=1e-12)
    assert replay(tape, **options) == actual


@pytest.mark.parametrize(
    "quotes",
    [
        np.empty((0, 3), dtype=np.int64),
        np.ones((3, 2), dtype=np.int64),
        np.ones((1, 3), dtype=np.float64),
        np.ones((2, 3), dtype=np.int64)[:, ::-1],
        np.frombuffer(
            b"x" + np.ones(3, dtype=np.int64).tobytes(), dtype=np.int64, offset=1
        ).reshape(1, 3),
        np.array([[-1, 1, 1]], dtype=np.int64),
        np.array([[1, 1, 1], [0, 1, 1]], dtype=np.int64),
        np.array([[0, 0, 1]], dtype=np.int64),
        np.array([[0, 2, 1]], dtype=np.int64),
        np.array([[0, 1, 10**12 + 1]], dtype=np.int64),
    ],
)
def test_invalid_tapes(replay, quotes):
    with pytest.raises((ValueError, TypeError)):
        replay(quotes)


@pytest.mark.parametrize(
    "options",
    [
        {"threshold_ticks": 0},
        {"threshold_ticks": 10**12 + 1},
        {"threshold_ticks": 1.5},
        {"delay_ns": -1},
        {"delay_ns": True},
        {"slippage_ticks": -1},
        {"slippage_ticks": 2},
        {"cost_rate": float("nan")},
        {"cost_rate": -0.1},
        {"cost_rate": True},
    ],
)
def test_invalid_settings(replay, options):
    with pytest.raises((ValueError, TypeError)):
        replay(np.array([[0, 3, 3], [1, 2, 2]], dtype=np.int64), **options)


def test_turnover_must_fit_exact_float64_ticks(replay):
    rows = np.empty((5000, 3), dtype=np.int64)
    rows[:, 0] = np.arange(len(rows))
    rows[:, 1:] = 10**12
    rows[::2, 1:] -= 1
    with pytest.raises(OverflowError):
        replay(rows)


def test_search_and_winner_audit_use_separate_quote_blocks(tmp_path):
    timestamps = np.arange(83, dtype=np.int64) * 1000
    bids = 1000 + np.random.default_rng(11).integers(-5, 6, len(timestamps)).cumsum()
    quotes = np.column_stack((timestamps, bids, bids + 1))
    tape = tmp_path / "tape.npy"
    np.save(tape, quotes)
    output = tmp_path / "result"
    subprocess.run(
        [sys.executable, "-m", "examples.replay", "--tape", str(tape), "--output", str(output)],
        check=True,
        timeout=30,
    )

    def losses(config, blocks):
        return [
            -reference_replay(
                quotes[i * len(quotes) // 8 : (i + 1) * len(quotes) // 8],
                **config,
                delay_ns=1000,
                cost_rate=1e-6,
            )["pnl"]
            for i in blocks
        ]

    search = json.loads((output / "search.json").read_text())
    for trial in search["trials"]:
        observed = [o["loss"] for o in trial["observations"]]
        assert observed == pytest.approx(losses(trial["config"], range(6)))
    winner = json.loads((output / "winner.json").read_text())
    assert winner == search["trials"][search["best_trial_id"]]["config"]
    audit = json.loads((output / "audit.json").read_text())
    assert [o["loss"] for o in audit["observations"]] == pytest.approx(losses(winner, range(6, 8)))
