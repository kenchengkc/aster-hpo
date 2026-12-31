"""Hand-checked executions and differential tests for every native book layout."""

from itertools import product

import numpy as np
import pytest

from benchmarks.order_book import CANCEL, LIMIT, MARKET, MODIFY, reference_book
from benchmarks.replay import reference_replay


@pytest.fixture(params=["reference", "native"])
def book(request):
    if request.param == "reference":
        return reference_book
    from aster_hpo_native import replay_orders

    return replay_orders


def test_best_price_then_arrival_order_and_market_remainder(book):
    events = np.array(
        [
            [0, LIMIT, 7, 1, 98, 4],
            [0, LIMIT, 11, -1, 102, 5],
            [0, LIMIT, 8, -1, 101, 2],
            [0, LIMIT, 5, -1, 101, 5],
            [0, LIMIT, 4, 1, 101, 4],
            [1, MARKET, 2, 1, 0, 10],
            [2, LIMIT, 8, 1, 95, 8],
        ],
        dtype=np.int64,
    )
    result = book(events)
    assert result["fills"].tolist() == [
        [4, 8, 4, 101, 2],
        [4, 5, 4, 101, 2],
        [5, 5, 2, 101, 3],
        [5, 11, 2, 102, 5],
    ]
    assert result["quotes"].tolist() == [[0, 98, 102]] + [[0, 98, 101]] * 3
    assert result["resting"].tolist() == [[7, 1, 98, 4], [8, 1, 95, 8]]
    assert result["unfilled"].tolist() == [[5, 2, 2]]


def test_quantity_increase_loses_priority_reduction_and_noop_keep_it(book):
    events = np.array(
        [
            [0, LIMIT, 3, 1, 100, 10],
            [0, LIMIT, 8, 1, 100, 5],
            [0, LIMIT, 7, 1, 100, 4],
            [0, MODIFY, 3, 0, 100, 6],
            [0, MODIFY, 8, 0, 100, 8],
            [0, MODIFY, 7, 0, 100, 4],
            [0, MARKET, 6, -1, 0, 12],
        ],
        dtype=np.int64,
    )
    result = book(events)
    assert result["fills"].tolist() == [[6, 3, 6, 100, 6], [6, 7, 6, 100, 4], [6, 8, 6, 100, 2]]
    assert result["resting"].tolist() == [[8, 1, 100, 6]]
    assert result["unfilled"].shape == (0, 3)
    assert result["quotes"].shape == (0, 3)


def test_repricing_crosses_at_maker_price_and_only_residual_rests(book):
    events = np.array(
        [
            [1, LIMIT, 1, -1, 105, 3],
            [2, LIMIT, 2, -1, 104, 5],
            [3, LIMIT, 3, 1, 102, 1],
            [4, MODIFY, 3, 0, 104, 6],
            [5, CANCEL, 3, 0, 0, 0],
            [6, LIMIT, 3, -1, 105, 4],
        ],
        dtype=np.int64,
    )
    result = book(events)
    assert result["fills"].tolist() == [[3, 2, 3, 104, 5]]
    assert result["quotes"].tolist() == [[3, 102, 104], [4, 104, 105]]
    assert result["resting"].tolist() == [[1, -1, 105, 3], [3, -1, 105, 4]]


def test_full_int64_sizes_and_empty_book(book):
    top = np.iinfo(np.int64).max
    events = np.array(
        [
            [top, LIMIT, top, 1, 10**12, top],
            [top, LIMIT, 1, 1, 10**12, top],
            [top, MARKET, 2, -1, 0, top],
            [top, CANCEL, 1, 0, 0, 0],
            [top, MARKET, 2, -1, 0, top],
        ],
        dtype=np.int64,
    )
    result = book(events)
    assert result["fills"].tolist() == [[2, top, 2, 10**12, top]]
    assert result["unfilled"].tolist() == [[4, 2, top]]
    assert result["resting"].shape == (0, 4)


def random_tape():
    rng = np.random.default_rng(73)
    rows = []

    def add(action, order_id, side=0, price=0, quantity=0):
        rows.append((len(rows) // 3, action, order_id, side, price, quantity))

    for batch in range(32):
        # Keep the sides apart during amendments so live IDs are known without
        # consulting either matcher. Each sweep empties the book for ID reuse.
        sides = rng.choice([-1, 1], size=64)
        for i, side in enumerate(sides, 1):
            add(LIMIT, i, side, 100 - side * rng.integers(1, 6), rng.integers(1, 20))
        for i in rng.permutation(64)[:40]:
            if rng.random() < 0.4:
                add(CANCEL, i + 1)
            else:
                add(MODIFY, i + 1, 0, 100 - sides[i] * rng.integers(1, 6), rng.integers(1, 20))
        if batch == 31:
            break  # Keep the last book intact to check price and FIFO ordering.
        for i in range(65, 90):
            add(LIMIT, i, rng.choice([-1, 1]), rng.integers(94, 107), rng.integers(1, 50))
        for side in (1, -1):
            add(MARKET, 90, side, 0, 10_000)
    return np.asarray(rows, dtype=np.int64)


def test_mapped_tape_all_layouts_and_quote_replay(tmp_path):
    from aster_hpo_native import replay, replay_orders

    events = random_tape()
    np.save(tmp_path / "orders.npy", events)
    tape = np.load(tmp_path / "orders.npy", mmap_mode="r")
    expected = reference_book(events)
    assert len(expected["fills"]) > 500 and len(expected["resting"]) > 10
    policy = reference_replay(expected["quotes"], delay_ns=2)
    for index, layout, capacity in product(("tree", "flat", "dense"), ("aos", "soa"), (0, 89)):
        actual = replay_orders(
            tape,
            price_index=index,
            order_layout=layout,
            pool_capacity=capacity,
            price_range=(94, 106) if index == "dense" else None,
        )
        assert actual.keys() == expected.keys()
        for name, array in actual.items():
            np.testing.assert_array_equal(array, expected[name], strict=True)
        assert replay(actual["quotes"], delay_ns=2) == policy
    np.testing.assert_array_equal(tape, events)


def test_dense_ladder_sparse_prices_and_boundary_ticks():
    from aster_hpo_native import replay_orders

    high = 10**12
    low = high - 1024
    events = np.array(
        [
            [0, LIMIT, 1, 1, low, 2],
            [0, LIMIT, 2, 1, low + 63, 2],
            [0, LIMIT, 3, 1, low + 64, 2],
            [0, LIMIT, 4, -1, high, 2],
            [0, LIMIT, 5, -1, high - 63, 2],
            [0, LIMIT, 6, -1, high - 64, 2],
            [1, CANCEL, 2, 0, 0, 0],
            [2, MODIFY, 6, 0, high - 512, 2],
            [3, MARKET, 7, -1, 0, 2],
            [4, MARKET, 8, 1, 0, 4],
            [5, LIMIT, 9, 1, low + 64, 1],
        ],
        dtype=np.int64,
    )
    actual = replay_orders(events, price_index="dense", price_range=(low, high), pool_capacity=6)
    for key, expected in reference_book(events).items():
        np.testing.assert_array_equal(actual[key], expected, strict=True)


@pytest.mark.parametrize("index", ["tree", "flat", "dense"])
def test_pool_limits_resting_orders_only(index):
    from aster_hpo_native import replay_orders

    options = dict(
        price_index=index, pool_capacity=1, price_range=(7, 7) if index == "dense" else None
    )
    events = np.array(
        [
            [0, LIMIT, 1, -1, 7, 3],
            [1, MARKET, 2, 1, 0, 1],
            [2, LIMIT, 3, 1, 7, 4],  # Remainder reuses the maker's slot.
            [3, MODIFY, 3, 0, 7, 5],
            [4, CANCEL, 3, 0, 0, 0],
            [5, LIMIT, 1, 1, 7, 1],
            [6, LIMIT, 2, 1, 7, 1],  # Needs a second slot at the same price.
        ],
        dtype=np.int64,
    )
    actual = replay_orders(events[:-1], **options)
    for key, expected in reference_book(events[:-1]).items():
        np.testing.assert_array_equal(actual[key], expected, strict=True)
    with pytest.raises(ValueError):
        replay_orders(events, **options)


@pytest.mark.parametrize("action,side,price", [(LIMIT, 1, 9), (MODIFY, 0, 21)])
def test_dense_rejects_out_of_range_prices(action, side, price):
    from aster_hpo_native import replay_orders

    events = np.array(
        [[0, LIMIT, 1, 1, 10, 1], [1, action, 1 if action == MODIFY else 2, side, price, 1]],
        dtype=np.int64,
    )
    with pytest.raises(ValueError):
        replay_orders(events, price_index="dense", price_range=(10, 20))


@pytest.mark.parametrize(
    "row",
    [
        [0, LIMIT, 2, 1, 100, 1],
        [1, 5, 2, 1, 100, 1],
        [1, LIMIT, 1, -1, 100, 1],
        [1, LIMIT, 2, 0, 100, 1],
        [1, LIMIT, 0, 1, 100, 1],
        [1, LIMIT, 2, 1, 10**12 + 1, 1],
        [1, LIMIT, 2, 1, 0, 1],
        [1, LIMIT, 2, 1, 100, -1],
        [1, MARKET, 1, -1, 0, 1],
        [1, MARKET, 2, 1, 100, 1],
        [1, MARKET, 2, -1, 0, 0],
        [1, CANCEL, 2, 0, 0, 0],
        [1, CANCEL, 1, 0, 0, 1],
        [1, MODIFY, 1, -1, 100, 1],
        [1, MODIFY, 1, 0, 100, 0],
        [1, MODIFY, 2, 0, 100, 2],
    ],
)
def test_invalid_event_after_valid_prefix(book, row):
    events = np.array([[1, LIMIT, 1, 1, 100, 3], row], dtype=np.int64)
    original = events.copy()
    with pytest.raises(ValueError):
        book(events)
    np.testing.assert_array_equal(events, original)


@pytest.mark.parametrize(
    "events",
    [
        np.empty((0, 6), dtype=np.int64),
        np.ones((1, 5), dtype=np.int64),
        np.ones((1, 6), dtype=float),
        np.ones((2, 6), dtype=np.int64)[:, ::-1],
        np.ndarray((1, 6), dtype=np.int64, buffer=bytearray(49), offset=1),
        np.array([[-1, LIMIT, 1, 1, 10, 1]], dtype=np.int64),
    ],
)
def test_invalid_tape(book, events):
    with pytest.raises((TypeError, ValueError)):
        book(events)


@pytest.mark.parametrize(
    "options",
    [
        {"price_index": "bad"},
        {"order_layout": "bad"},
        {"price_index": "tree\x00bad"},
        {"order_layout": "aos\x00bad"},
    ],
)
def test_invalid_layout(options):
    from aster_hpo_native import replay_orders

    with pytest.raises(ValueError):
        replay_orders(np.array([[0, LIMIT, 1, 1, 10, 1]], dtype=np.int64), **options)


@pytest.mark.parametrize(
    "options",
    [
        {"price_index": "dense"},
        {"price_index": "dense", "price_range": (0, 10)},
        {"price_index": "dense", "price_range": (11, 10)},
        {"price_index": "dense", "price_range": (1, 2**20 + 1)},
        {"price_index": "dense", "price_range": (10**12, 10**12 + 1)},
        {"price_index": "dense", "price_range": (1, 10.0)},
        {"price_range": (1, 10)},
        {"pool_capacity": -1},
        {"pool_capacity": True},
        {"pool_capacity": 2.0},
    ],
)
def test_invalid_pool_or_price_range(options):
    from aster_hpo_native import replay_orders

    price = max(10, options.get("price_range", (1, 10))[0])
    with pytest.raises((TypeError, ValueError)):
        replay_orders(np.array([[0, LIMIT, 1, 1, price, 1]], dtype=np.int64), **options)
