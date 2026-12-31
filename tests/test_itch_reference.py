"""Hand-calculated ITCH 5.0 displayed liquidity, executions and quote policy."""

import struct

import pytest

np = pytest.importorskip("numpy")

BASE = 34_200_000_000_000
SYMBOL = b"TEST    "


def frame(kind, step, fields, locate=350):
    header = struct.pack(">cHH", kind, locate, 7) + (BASE + step).to_bytes(6, "big")
    return struct.pack(">H", len(header) + len(fields)) + header + fields


def test_displayed_shares_and_replacement(tmp_path):
    from benchmarks.itch_reference import reference_itch
    from benchmarks.replay import reference_replay

    ref = 2**63 + 9
    path = tmp_path / "orders.itch"
    path.write_bytes(
        frame(b"R", 0, SYMBOL + bytes(20))
        + frame(b"A", 1, struct.pack(">QcI8sI", ref, b"B", 10, SYMBOL, 99))
        + frame(b"F", 2, struct.pack(">QcI8sI4s", 2, b"S", 8, SYMBOL, 105, b"ABCD"))
        + frame(b"A", 3, struct.pack(">QcI8sI", 3, b"B", 7, SYMBOL, 99))
        + frame(b"C", 4, struct.pack(">QIQcI", ref, 3, 80, b"N", 101))
        + frame(b"U", 5, struct.pack(">QQII", 2, 4, 15, 103))
        + frame(b"E", 6, struct.pack(">QIQ", 4, 2, 81))
        + frame(b"X", 7, struct.pack(">QI", 3, 1))
        + frame(b"P", 8, struct.pack(">QcI8sIQ", 0, b"B", 20, SYMBOL, 103, 82))
        + frame(b"Q", 9, struct.pack(">Q8sIQc", 100, SYMBOL, 102, 83, b"O"))
        + frame(b"B", 10, struct.pack(">Q", 82))
    )
    replay = reference_itch(path)
    assert replay["messages"] == 11
    assert replay["types"] == dict(R=1, A=2, F=1, C=1, U=1, E=1, X=1, P=1, Q=1, B=1)
    book = replay["symbols"]["TEST"]
    assert book["locate"] == 350 and book["orders"] == 3
    assert (book["bid"], book["bid_shares"]) == (99, 13)
    assert (book["ask"], book["ask_shares"]) == (103, 13)
    assert (book["executions"], book["executed_shares"]) == (2, 5)
    quotes = np.array([[BASE + t, 99, 105 if t < 5 else 103] for t in range(2, 8)], dtype=np.int64)
    np.testing.assert_array_equal(book["quotes"], quotes, strict=True)
    assert book["policy"] == reference_replay(quotes)


def test_crossed_book_keeps_orders_but_only_emits_valid_quotes(tmp_path):
    from benchmarks.itch_reference import reference_itch

    path = tmp_path / "cross.itch"
    path.write_bytes(
        frame(b"R", 0, SYMBOL + bytes(20))
        + frame(b"R", 0, b"OTHER   " + bytes(20), locate=351)
        + frame(b"A", 1, struct.pack(">QcI8sI", 1, b"B", 8, SYMBOL, 99))
        + frame(b"A", 2, struct.pack(">QcI8sI", 2, b"S", 5, SYMBOL, 99))
        + frame(b"A", 3, struct.pack(">QcI8sI", 3, b"B", 7, SYMBOL, 101))
        + frame(b"D", 4, struct.pack(">Q", 3))
        + frame(b"E", 5, struct.pack(">QIQ", 2, 5, 81))
    )
    books = reference_itch(path)["symbols"]
    book = books["TEST"]
    assert book["quotes"].tolist() == [[BASE + 2, 99, 99], [BASE + 4, 99, 99]]
    assert book["orders"] == 1 and book["bid_shares"] == 8
    assert book["ask"] == book["ask_shares"] == 0
    assert books["OTHER"]["quotes"].shape == (0, 3)
    assert books["OTHER"]["policy"] is None
