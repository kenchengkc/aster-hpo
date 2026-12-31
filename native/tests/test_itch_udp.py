"""Verify multicast replay, loss accounting and retransmission against original frames."""

import json
import socket
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from benchmarks import itch_udp as udp


@pytest.fixture
def tape(tmp_path):
    def frame(kind, stamp, body):
        payload = struct.pack(">cHH", kind, 42, 0) + stamp.to_bytes(6, "big") + body
        return len(payload).to_bytes(2, "big") + payload

    symbol = b"TEST    "
    frames = [
        frame(b"R", 1, symbol + bytes(20)),
        frame(b"A", 2, struct.pack(">QcI8sI", 1, b"B", 100, symbol, 99)),
        frame(b"A", 3, struct.pack(">QcI8sI", 2, b"S", 10, symbol, 101)),
    ]
    frames.extend(frame(b"X", 100 * i, struct.pack(">QI", 1, i)) for i in range(1, 13))
    tape = tmp_path / "open.itch"
    tape.write_bytes(b"".join(frames))
    return tape


def test_requests_select_absolute_sequences_and_keep_last(tape):
    data = np.memmap(tape, mode="r", dtype=np.uint8)
    replies = udp._replies(data, dict(udp.describe(data, 100), drop_every=4))
    requests = [struct.pack(">10sQH", b"ASTERTEST1", seq, 1) for seq in (7, 11)]
    assert list(replies) == requests
    with udp._responder(replies) as endpoint, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.settimeout(1)
        for request, index in zip(requests, [4, 8], strict=True):
            s.sendto(request, endpoint)
            response, peer = s.recvfrom(100)
            assert peer == endpoint
            assert response[:20] == request
            assert response[20:] == tape.read_bytes()[117 + 25 * (index - 1) : 117 + 25 * index]


def test_loss_counts_unique_messages_and_all_datagrams(monkeypatch):
    row = dict(sent=12, received=9, duplicates=1, missing=3, send_ns=1000, batches=4)
    monkeypatch.setattr(udp.native._core, "_probe_itch_loss", lambda *_a, **_kw: row, raising=False)
    manifest = {"start_ns": 100, "timed_messages": 12, "loss_speed": 0}
    measured = udp._probe(None, manifest, 4)
    assert measured["loss_fraction"] == 0.25
    assert measured["packets_per_batch"] == 2.5
    assert measured["sent_per_second"] == 12e6
    with pytest.raises(ValueError, match="batch counts"):
        udp._probe(None, manifest, 1)
    row["missing"] = 2
    with pytest.raises(ValueError, match="loss counts"):
        udp._probe(None, manifest, 4)


@pytest.mark.parametrize(
    "options", [{"batch_size": 1}, {"drop_every": 1}, {"drop_every": 12}, {"loss_speed": -1}]
)
def test_rejects_unpaired_or_gap_free_configuration(tape, tmp_path, options):
    with pytest.raises(ValueError, match="batch_size|drop_every|loss_speed"):
        udp.run(tape, tmp_path / "out", start_ns=100, **options)
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="recvmmsg requires Linux")
def test_compares_receivers_and_recovers_over_udp(tape, tmp_path):
    output = tmp_path / "study"
    report = udp.run(tape, output, start_ns=100, speed=1, repeats=2, drop_every=4, batch_size=4)
    assert report == json.loads((output / "report.json").read_text())
    assert report["reference"] == {"messages": 15, "quotes": 13}
    assert report["scalar_gap"] == {"expected": 7, "received": 8}
    assert len(report["medians"]) == 7
    for scenario in ("throughput", "latency", "loss", "recovery"):
        rows = [r for r in report["runs"] if r["scenario"] == scenario]
        sizes = [r["batch_size"] for r in rows]
        assert sizes == ([4, 4] if scenario == "recovery" else [1, 4, 4, 1])
        for row in rows:
            if scenario == "loss":
                assert row["sent"] == row["received"] + row["missing"] == 12
                continue
            drops = 2 if scenario == "recovery" else 0
            assert row["injected"] == row["gaps"] == row["recovered"] == drops
            assert row["packets"] == 12 - drops
            if row["speed"]:
                path = output / "runs" / f"{scenario}-{row['batch_size']}-{row['repeat']}.npy"
                samples = np.load(path, allow_pickle=False)
                assert samples.shape == (12,)
                assert np.percentile(samples, 99.9) == row["p99_9_ns"]
                if drops:
                    assert np.percentile(samples[[3, 7]], 99) == row["recovered_p99_ns"]


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="requires IPv4 multicast")
def test_public_subscription_recovers_a_gap_at_end_of_session(tape):
    host, group, session = "127.0.0.1", "239.255.42.94", b"TESTFEED01"
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind((host, 0))
        port = probe.getsockname()[1]
    request = udp.MOLD.pack(session, 1, 15)
    end = udp.MOLD.pack(session, 16, 65535)
    stop = Event()

    def publish():
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            sender.bind((host, 0))
            sender.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(host))
            sender.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 0)
            deadline = time.monotonic() + 3
            while not stop.wait(0.005) and time.monotonic() < deadline:
                sender.sendto(end, (group, port))

    # The multicast limit is one. The separate recovery socket supplies all 15 frames.
    with (
        udp._responder({request: request + tape.read_bytes()}) as server,
        ThreadPoolExecutor(1) as pool,
    ):
        sender = pool.submit(publish)
        try:
            run = udp.native.receive_itch(
                group,
                port,
                host,
                session=session,
                packet_limit=1,
                recovery=server,
                batch_size=8 if sys.platform == "linux" else 1,
            )
        finally:
            stop.set()
            sender.result()
    assert run["packets"] == run["batches"] == run["gaps"] == run["requests"] == 1
    assert run["ended"] and run["next_sequence"] == 16 and run["recovered"] == 15
    udp.verify(run["result"], udp.reference_itch(tape), capture=True)


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="requires IPv4 multicast")
def test_loss_probe_keeps_original_arrival_deadlines(tape):
    frames = bytearray(tape.read_bytes())
    # The final X is due 40 ms after the first X. At 2x, sending must take at least 20 ms.
    frames[-18:-12] = (40_000_000 + 100).to_bytes(6, "big")
    run = udp.native._core._probe_itch_loss(
        np.frombuffer(frames, dtype=np.uint8), start_ns=100, batch_size=1, speed=2
    )
    assert run["send_ns"] >= 20_000_000 and run["sent"] == 12
    assert run["received"] + run["missing"] == run["sent"]
