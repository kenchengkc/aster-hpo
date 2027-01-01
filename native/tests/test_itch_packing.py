"""Check publisher deadlines against per-message latency on multicast loopback."""

import os
import struct
import sys

import aster_hpo_native as native
import numpy as np
import pytest

from benchmarks.itch_bench import verify
from benchmarks.itch_reference import reference_itch

pytestmark = pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="IPv4 multicast")
DUE_NS = [0, 0, 250_000, 1_000_001, 1_500_001]


@pytest.fixture
def tape(tmp_path):
    def frame(kind, stamp, body):
        payload = struct.pack(">cHH", kind, 42, 0) + stamp.to_bytes(6, "big") + body
        return len(payload).to_bytes(2, "big") + payload

    symbol = b"TEST    "
    data = frame(b"R", 1, symbol + bytes(20))
    data += frame(b"A", 2, struct.pack(">QcI8sI", 1, b"S", 10, symbol, 110))
    for ref, due in enumerate(DUE_NS, start=2):
        data += frame(b"A", 100 + due, struct.pack(">QcI8sI", ref, b"B", 10, symbol, 96 + 2 * ref))
    path = tmp_path / "feed.itch"
    path.write_bytes(data)
    return path


@pytest.mark.parametrize(
    ("options", "packets", "holds"),
    [
        ({}, 5, [0] * 5),
        ({"max_messages": 8, "max_wait_ns": 0}, 4, [0] * 5),
        # First arrival leaves alone. A tie starts a batch and the long gap resets it.
        (
            {"max_messages": 8, "max_wait_ns": 250_000, "adaptive": True},
            4,
            [0, 250_000, 0, 0, 0],
        ),
        # Both partial packets wait for the timer, including the final one at EOF.
        (
            {"max_messages": 8, "max_wait_ns": 1_000_000},
            2,
            [1_000_000, 1_000_000, 750_000, 1_000_000, 500_000],
        ),
    ],
)
def test_packet_deadlines_preserve_message_latency_and_quotes(tape, options, packets, holds):
    run = native._core._measure_itch(
        np.memmap(tape, mode="r", dtype=np.uint8),
        start_ns=100,
        speed=1,
        multicast=True,
        capture=True,
        **options,
    )
    verify(run["result"], reference_itch(tape), capture=True)
    assert run["packets"] == packets
    assert run["max_hold_ns"] == max(holds)
    assert run["total_hold_ns"] == sum(holds)
    samples = run["latency_ns"].ravel()
    assert samples.size == run["timed_messages"] == len(DUE_NS)
    assert np.all(samples >= holds)
    assert np.all(np.diff(samples + DUE_NS) >= 0)


def test_adaptive_comparison_replays_each_packet_plan_without_pacing(tape, tmp_path):
    from benchmarks.itch_adaptive import run

    output = tmp_path / "comparison"
    report = run(tape, output, start_ns=100)
    assert set(report) == {"1", "60"}
    for speed, result in report.items():
        rows = result["runs"]
        assert len(rows) == 3
        for position in range(3):
            assert {r["order"][position] for r in rows} == {"single", "fixed", "adaptive"}
        for row in rows:
            assert row["single"]["packets"] == 5
            assert row["fixed"]["packets"] == (4 if speed == "1" else 3)
            assert row["adaptive"]["packets"] == (5 if speed == "1" else 4)
            for name in row["order"]:
                m = row[name]
                assert m["p99_9_ns"] >= m["p99_ns"] > 0
                assert m["events_per_second"] == 5e9 / m["elapsed_ns"]
                assert m["drain_events_per_second"] == 5e9 / m["drain_elapsed_ns"]
        for other in ("fixed", "single"):
            assert result["adaptive_vs"][other]["p99_ns"]["wins"] == sum(
                r["adaptive"]["p99_ns"] < r[other]["p99_ns"] for r in rows
            )
    with pytest.raises(FileExistsError):
        run(tape, output, start_ns=100)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux socket timestamps and affinity")
def test_linux_diagnostic_pass_is_separate_and_restores_affinity(tape, tmp_path):
    from benchmarks.itch_adaptive import run

    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 2:
        pytest.skip("Need two allowed CPUs")
    output = tmp_path / "pinned"
    report = run(tape, output, start_ns=100, cpus=allowed[:2], isolation="pinned", rounds=1)
    assert sorted(os.sched_getaffinity(0)) == allowed
    for speed, group in report.items():
        (row,) = group["runs"]
        for name, sample in row["diagnostics"].items():
            assert "trace" not in row[name]
            trace = sample["trace"]
            assert trace["rx_packets"] == row[name]["packets"]
            assert trace["rx_p99_ns"] >= trace["rx_p50_ns"] >= 0
            with np.load(output / "runs" / f"{speed}x-0-{name}.npz") as raw:
                np.testing.assert_array_equal(raw["message_due_ns"], np.array(DUE_NS) // int(speed))
                for role in ("sender", "receiver"):
                    assert trace[role]["cpu"]["source"] == "perf_event_open"
                    if trace[role]["trace_status"] == "ok":
                        assert trace[role]["switches"] == len(raw[role])
                    else:
                        assert "switches" not in trace[role]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux affinity")
@pytest.mark.parametrize("bad_sender", [False, True])
def test_pin_failure_releases_other_thread(tape, bad_sender):
    allowed = os.sched_getaffinity(0)
    cpus = [min(allowed), 1_000_000]
    if bad_sender:
        cpus.reverse()
    with pytest.raises(ValueError, match="allowed set"):
        native._core._measure_itch(
            np.memmap(tape, mode="r", dtype=np.uint8),
            start_ns=100,
            speed=1,
            multicast=True,
            capture=True,
            sender_cpu=cpus[0],
            receiver_cpu=cpus[1],
        )
    assert os.sched_getaffinity(0) == allowed


@pytest.mark.parametrize(("multicast", "drop_every"), [(False, 0), (True, 2)])
def test_packing_requires_multicast_without_omissions(tape, multicast, drop_every):
    with pytest.raises(ValueError):
        native._core._measure_itch(
            np.memmap(tape, mode="r", dtype=np.uint8),
            start_ns=100,
            speed=1,
            multicast=multicast,
            capture=True,
            max_messages=8,
            drop_every=drop_every,
        )


def test_study_resumes_pairs_and_locks_audit_to_the_second_minute(tape, tmp_path, monkeypatch):
    from benchmarks import itch_packing as study

    frames = bytearray(tape.read_bytes())
    pos = 41 + 38
    for due in DUE_NS:
        frames[pos + 7 : pos + 13] = (study.OPEN_NS + due).to_bytes(6, "big")
        pos += 38
    tape.write_bytes(frames)
    future = tmp_path / "extended.itch"
    for i in range(3):
        stamp = study.OPEN_NS + study.MINUTE + i * 100_000
        body = (
            struct.pack(">cHH", b"X", 42, 0) + stamp.to_bytes(6, "big") + struct.pack(">QI", 1, 1)
        )
        frames.extend(len(body).to_bytes(2, "big") + body)
    future.write_bytes(frames)
    out = tmp_path / "study"
    monkeypatch.setattr(study, "CONFIGS", study.CONFIGS[:2])
    monkeypatch.setattr(study, "SEARCH_REPEATS", 2)
    args = tape, future, out
    first = study.run(*args, max_pairs=1)
    assert first["pairs"] == 1 and "selected" not in first
    with pytest.raises(ValueError, match="Complete the search"):
        study.run(*args, block=1)

    finished = study.run(*args)
    assert finished["pairs"] == 4
    assert finished["trials"][0]["runs"][0] == first["trials"][0]["runs"][0]
    assert study.run(*args) == finished
    audit = study.run(*args, block=1)
    assert audit["selected"] == finished["selected"]
    assert study.run(*args, block=1) == audit
    for speed in ("1", "60"):
        pairs = audit["speeds"][speed]["runs"]
        assert [r["first"] for r in pairs] == ["control", "candidate"]
        assert all(r["control"]["packets"] == 3 for r in pairs)
    study.write_json(out / "audit-2.json", audit)
    with pytest.raises(ValueError, match="different search or block"):
        study.run(*args, block=2)
    study.write_json(out / "search.json", {**finished, "selected": study.CONTROL})
    with pytest.raises(ValueError, match="disagrees"):
        study.run(*args, block=1)
    study.write_json(out / "search.json", finished)
    (out / "search.sqlite").unlink()
    with pytest.raises(ValueError, match="journal"):
        study.run(*args)
    frames[-1] = 2
    future.write_bytes(frames)
    with pytest.raises(ValueError, match="changed"):
        study.run(*args, block=2)
    with pytest.raises(ValueError, match="extend"):
        study.run(tape, tape, out)
