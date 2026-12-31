"""Reproduce and validate synthetic matching workloads using the scalar book."""

import pytest

np = pytest.importorskip("numpy")


def test_seeded_flow_keeps_action_mix_when_shape_changes():
    from benchmarks.order_flow import order_flow

    options = dict(levels=16, depth=1, events=1001, seed=17)
    tape, initial = order_flow(**options)
    assert initial == 32 and tape.shape == (1033, 6)
    assert tape.dtype == np.int64 and tape.flags.c_contiguous
    assert np.all(np.diff(tape[:, 0]) == 1000)
    assert np.array_equal(order_flow(**options)[0], tape)
    assert not np.array_equal(order_flow(**(options | {"seed": 18}))[0], tape)
    deeper, count = order_flow(levels=2, depth=8, events=1001, seed=17)
    assert count == initial
    assert np.array_equal(tape[:, 1], deeper[:, 1])
    assert set(tape[initial:, 1]) == {1, 2, 3, 4}


@pytest.mark.parametrize("levels, depth", [(1, 1), (1, 8), (32, 1), (8, 4), (2, 32)])
def test_seeded_flow_replenishes_after_partial_fills(levels, depth):
    from benchmarks.order_book import LIMIT, MARKET, reference_book
    from benchmarks.order_flow import order_flow

    tape, initial = order_flow(levels=levels, depth=depth, events=1001, seed=47)
    warm = reference_book(tape[:initial])
    assert not len(warm["fills"])
    for side in [1, -1]:
        prices = tape[:initial][tape[:initial, 3] == side, 4]
        _, counts = np.unique(prices, return_counts=True)
        assert counts.tolist() == [depth] * levels

    replayed = reference_book(tape)
    assert not len(replayed["unfilled"])
    assert initial - 2 <= len(replayed["resting"]) <= initial
    fills = replayed["fills"]
    markets = fills[tape[fills[:, 0], 1] == MARKET]
    assert len(markets) == np.count_nonzero(tape[:, 1] == MARKET) > 0
    assert np.all((markets[:, 4] > 0) & (markets[:, 4] < 100))
    # Each crossing limit consumes the partially filled order and, if available, the next.
    limits = fills[tape[fills[:, 0], 1] == LIMIT]
    first = limits[:: min(2, levels * depth)]
    assert np.array_equal(first[:, 1], markets[: len(first), 1])
    assert np.all(first[:, 4] + markets[: len(first), 4] == 100)
    if levels * depth > 1:
        assert np.all(limits[1::2, 4] == 100)
        assert np.all((first[:, 3] == limits[1::2, 3]) == (depth > 1))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"events": 0},
        {"depth": 0},
        {"levels": -1},
        {"seed": -1},
        {"seed": True},
        {"levels": 1.5},
        {"levels": 10**12},
        {"events": 2**63},
    ],
)
def test_invalid_flow_settings(kwargs):
    from benchmarks.order_flow import order_flow

    with pytest.raises(ValueError):
        order_flow(**(dict(levels=1, depth=1, events=2, seed=0) | kwargs))
