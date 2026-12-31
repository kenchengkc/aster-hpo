"""Check ITCH benchmark parity, warm-up boundaries and saved latency samples."""

import hashlib
import json
import struct
import sys

import numpy as np
import pytest

from benchmarks import itch_bench as bench


def frame(kind, stamp, body):
    payload = struct.pack(">cHH", kind, 13, 0) + stamp.to_bytes(6, "big") + body
    return len(payload).to_bytes(2, "big") + payload


@pytest.fixture
def tape(tmp_path):
    stock = b"AAPL    "
    data = frame(b"R", 5, stock + bytes(20))
    data += frame(b"A", 10, struct.pack(">QcI8sI", 1, b"B", 100, stock, 99))
    data += frame(b"A", 11, struct.pack(">QcI8sI", 2, b"S", 10, stock, 102))
    for i in range(1, 65):
        data += frame(b"X", i * 1000, struct.pack(">QI", 1, 1))
    data += frame(b"E", 65000, struct.pack(">QIQ", 2, 3, 77))
    data += frame(b"D", 66000, struct.pack(">Q", 1))
    path = tmp_path / "feed.itch"
    path.write_bytes(data)
    return path


def test_cli_runs_and_checks_both_transports(monkeypatch, tape, tmp_path):
    # Keep this test independent of local multicast permissions.
    replay = bench.native._core._measure_itch
    calls = []

    def local(data, *, start_ns, speed, multicast, capture):
        assert isinstance(data, np.memmap) and not data.flags.writeable
        assert data.dtype == np.uint8 and start_ns == 1000
        calls.append((multicast, speed, capture))
        return replay(data, start_ns=start_ns, speed=speed, multicast=False, capture=capture)

    monkeypatch.setattr(bench.native._core, "_measure_itch", local)
    output = tmp_path / "study"
    args = ["itch_bench", "--input", str(tape), "--output", str(output)]
    monkeypatch.setattr(
        sys, "argv", args + ["--start-ns", "1000", "--speed", "1", "--repeats", "2"]
    )
    bench.main()
    assert calls[:2] == [(False, 0, True), (True, 0, True)]
    assert calls[2:] == [
        (udp, speed, False) for speed in (0, 1) for udp in (False, True, True, False)
    ]

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["tape_sha256"] == hashlib.sha256(tape.read_bytes()).hexdigest()
    assert manifest["initial_types"] == {"R": 1, "A": 2}
    assert manifest["timed_types"] == {"D": 1, "E": 1, "X": 64}
    assert manifest["timed_bytes"] == manifest["input_bytes"] - (41 + 2 * 38)
    assert (manifest["first_ns"], manifest["last_ns"]) == (1000, 66000)

    report = json.loads((output / "report.json").read_text())
    stock = report["reference"]["symbols"]["AAPL"]
    assert "quotes" not in stock
    assert (stock["executed_shares"], stock["bid"], stock["ask_shares"]) == (3, 0, 7)
    assert len(report["runs"]) == 8 and len(report["medians"]) == 4
    assert len(list((output / "runs").glob("*.npy"))) == 4
    for row in report["runs"]:
        assert row["events_per_second"] == 66e9 / row["elapsed_ns"]
        if not row["speed"]:
            assert "p99_ns" not in row
            continue
        samples = np.load(output / "runs" / f"{row['transport']}-1-{row['repeat']}.npy")
        assert samples.shape == (66,) and samples.dtype == np.int64
        assert row["p99_9_ns"] == np.percentile(samples, 99.9)
        assert row["max_ns"] == samples.max()

    with pytest.raises(FileExistsError):
        bench.run(tape, output, start_ns=1000)


def test_detects_incorrect_quotes_and_incorrect_final_state(tape):
    actual, expected = bench.reference_itch(tape), bench.reference_itch(tape)
    actual["symbols"]["AAPL"]["quotes"][0, 1] += 1
    with pytest.raises(ValueError, match="AAPL quotes"):
        bench.verify(actual, expected, capture=True)
    summary = bench.summarize_reference(actual)
    summary["symbols"]["AAPL"]["executions"] += 1
    with pytest.raises(ValueError, match="summary"):
        bench.verify(summary, bench.summarize_reference(expected), capture=False)


def test_rejects_malformed_or_empty_timing_window(tape):
    data = tape.read_bytes()
    with pytest.raises(ValueError, match="length"):
        bench.describe(data[:-1], 0)
    with pytest.raises(ValueError, match="nondecreasing"):
        bench.describe(data + data, 0)
    with pytest.raises(ValueError, match="No messages"):
        bench.describe(data, 66001)


@pytest.mark.parametrize("speed", [0, -1, 2**32])
def test_invalid_speed(tape, tmp_path, speed):
    with pytest.raises(ValueError, match="speed"):
        bench.run(tape, tmp_path / "study", start_ns=0, speed=speed)


def test_public_replay_keeps_quotes_after_unmapping(tape):
    reference = bench.reference_itch(tape)
    result = bench.native.replay_itch(tape)
    tape.unlink()
    bench.verify(result, reference, capture=True)
    quotes = result["symbols"]["AAPL"]["quotes"]
    assert quotes.shape == (66, 3) and quotes.dtype == np.int64


def test_rejects_incomplete_or_inconsistent_feed(tape):
    frames = tape.read_bytes()
    directory, first = frames[:41], frames[41:79]
    cases = [
        (frames[:-1], "truncated"),
        (first, "directory"),
        (directory + first + first, "duplicate"),
        (directory + first + frame(b"D", 12, struct.pack(">Q", 42)), "Unknown live"),
        (directory + first + frame(b"X", 12, struct.pack(">QI", 1, 101)), "reduction"),
        (directory + first.replace(b"AAPL", b"MSFT"), "symbol"),
    ]
    for data, message in cases:
        tape.write_bytes(data)
        with pytest.raises(ValueError, match=message):
            bench.native.replay_itch(tape)
    with pytest.raises(TypeError):
        bench.native._core._replay_itch(np.zeros(4, dtype=np.uint16))


def test_rejects_invalid_subscription_before_join():
    with pytest.raises(ValueError, match="session"):
        bench.native.receive_itch("239.255.42.99", 5000, "127.0.0.1", session="abc", packet_limit=2)


def test_subscription_allows_heartbeat_jitter_and_shorter_explicit_timeout(monkeypatch):
    monkeypatch.setattr(bench.native._core, "_receive_itch", lambda *args: args)
    args = ("239.255.42.99", 5000, "127.0.0.1")
    receive = bench.native.receive_itch
    assert receive(*args, session=b"ABCDEF1234", packet_limit=5) == (
        *args,
        "ABCDEF1234",
        5,
        3000,
        1,
        None,
    )
    assert receive(*args, session="ABCDEF1234", packet_limit=5, timeout_ms=125)[5] == 125
    with pytest.raises(ValueError, match="ASCII"):
        receive(*args, session="éBCDE1234", packet_limit=5)
