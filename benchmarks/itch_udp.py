"""Compare recvmsg and recvmmsg on identical ITCH data over Linux multicast loopback."""

import argparse
import socket
import statistics
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Event

import aster_hpo_native as native
import numpy as np

from .common import create_experiment, write_json
from .itch_bench import OPEN_NS, describe, summarize_measurement, summarize_reference, verify
from .itch_reference import reference_itch

MOLD = struct.Struct("!10sQH")


def _replies(data, manifest):
    """Index only the isolated omissions. The sender always sends the last message."""
    replies = {}
    frames = memoryview(data)
    offset = len(data) - manifest["timed_bytes"]
    for index in range(1, manifest["timed_messages"]):
        end = offset + 2 + struct.unpack_from("!H", frames, offset)[0]
        if index % manifest["drop_every"] == 0:
            header = MOLD.pack(b"ASTERTEST1", manifest["initial_messages"] + index, 1)
            replies[header] = header + frames[offset:end]
        offset = end
    return replies


@contextmanager
def _responder(replies):
    """Serve known single-message requests on a private loopback socket."""
    stop = Event()

    def serve(sock):
        while not stop.is_set():
            try:
                request, peer = sock.recvfrom(MOLD.size + 1)
            except TimeoutError:
                continue
            if peer[0] == "127.0.0.1" and request in replies:
                sock.sendto(replies[request], peer)

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, ThreadPoolExecutor(1) as pool:
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(0.05)
        server = pool.submit(serve, sock)
        try:
            yield sock.getsockname()
        finally:
            stop.set()
            server.result()


def _packets_per_batch(packets, batches, size):
    if not 0 <= batches <= packets <= batches * size:
        raise ValueError("Inconsistent UDP batch counts")
    return packets / batches if batches else 0.0


def _probe(data, manifest, size):
    # This pass has no sender window and does not update the book after loss.
    row = native._core._probe_itch_loss(
        data, start_ns=manifest["start_ns"], batch_size=size, speed=manifest["loss_speed"]
    )
    sent = row["sent"]
    if (
        sent != manifest["timed_messages"]
        or row["received"] + row["missing"] != sent
        or min(row["received"], row["missing"], row["duplicates"]) < 0
        or row["send_ns"] <= 0
    ):
        raise ValueError("Inconsistent UDP loss counts")
    return {
        **row,
        "packets_per_batch": _packets_per_batch(
            row["received"] + row["duplicates"], row["batches"], size
        ),
        "loss_fraction": row["missing"] / sent,
        "sent_per_second": sent * 1e9 / row["send_ns"],
    }


def _replay(data, manifest, size, speed, *, capture, replies=None):
    interval = manifest["drop_every"] if replies else 0
    with _responder(replies) if replies else nullcontext() as endpoint:
        run = native._core._measure_itch(
            data,
            start_ns=manifest["start_ns"],
            speed=speed,
            multicast=True,
            capture=capture,
            batch_size=size,
            drop_every=interval,
            recovery=endpoint,
        )
    result, metrics, samples = summarize_measurement(run, manifest, "multicast", speed)
    injected = len(replies) if replies else 0
    if (
        run["packets"] + injected != manifest["timed_messages"]
        or run["gaps"] != injected
        or run["recovered"] != injected
        or run["requests"] < injected
        or (not injected and run["requests"])
    ):
        raise ValueError("UDP delivery disagrees with injected gaps")
    metrics.update({k: run[k] for k in ("packets", "batches", "gaps", "requests", "recovered")})
    metrics["packets_per_batch"] = _packets_per_batch(run["packets"], run["batches"], size)
    metrics["injected"] = injected
    if speed and injected:
        metrics["recovered_p99_ns"] = np.percentile(samples[interval - 1 : -1 : interval], 99)
    return result, metrics, samples


def _check_gap(data, manifest):
    first = manifest["initial_messages"] + manifest["drop_every"]
    try:
        native._core._measure_itch(
            data,
            start_ns=manifest["start_ns"],
            speed=0,
            multicast=True,
            capture=False,
            batch_size=1,
            drop_every=manifest["drop_every"],
        )
    except RuntimeError as error:
        if str(error) != f"MoldUDP64 sequence gap: expected {first}, received {first + 1}":
            raise
        return {"expected": first, "received": first + 1}
    raise ValueError("The scalar receiver did not stop at the first omitted message")


def run(
    input_path,
    output,
    *,
    start_ns=OPEN_NS,
    speed=60,
    repeats=6,
    batch_size=8,
    drop_every=1000,
    loss_speed=0,
):
    if not 0 <= start_ns < 86_400_000_000_000 or not 1 <= speed < 2**32 or not 1 <= repeats <= 100:
        raise ValueError(
            "Use a valid time since midnight, positive uint32 speed and 1..100 repeats"
        )
    if not 0 <= loss_speed < 2**32:
        raise ValueError("loss_speed must be zero or a positive uint32")
    if not 2 <= batch_size <= 64:
        raise ValueError("batch_size must be in 2..64")
    data = np.memmap(input_path, mode="r", dtype=np.uint8)
    manifest = {
        "schema_version": 1,
        "start_ns": start_ns,
        "speed": speed,
        "loss_speed": loss_speed,
        "repeats": repeats,
        "batch_size": batch_size,
        "drop_every": drop_every,
        "messages_per_packet": 1,
        "native": native.build_info(),
        **describe(data, start_ns),
    }
    if not 2 <= drop_every < manifest["timed_messages"]:
        raise ValueError("drop_every must be at least 2 and smaller than the timed message count")
    output = create_experiment(output, manifest)
    captured, _, _ = _replay(data, manifest, 1, 0, capture=True)
    expected = reference_itch(input_path)
    verify(captured, expected, capture=True)
    first_gap = _check_gap(data, manifest)
    replies = _replies(data, manifest)
    for omissions in (None, replies):
        captured, _, _ = _replay(data, manifest, batch_size, 0, capture=True, replies=omissions)
        verify(captured, expected, capture=True)
    reference = summarize_reference(expected)
    quote_count = sum(len(s["quotes"]) for s in expected["symbols"].values())
    del captured, expected

    rows, medians = [], []
    for scenario, pace in (
        ("throughput", 0),
        ("latency", speed),
        ("loss", loss_speed),
        ("recovery", speed),
    ):
        recovering = scenario == "recovery"
        sizes = (batch_size,) if recovering else (1, batch_size)
        passes = {size: [] for size in sizes}
        for repeat in range(repeats):
            for position, size in enumerate(sizes[::-1] if repeat % 2 else sizes):
                if scenario == "loss":
                    metrics = _probe(data, manifest, size)
                else:
                    result, metrics, samples = _replay(
                        data,
                        manifest,
                        size,
                        pace,
                        capture=False,
                        replies=replies if recovering else None,
                    )
                    verify(result, reference, capture=False)
                    if pace:
                        path = output / "runs" / f"{scenario}-{size}-{repeat}.npy"
                        np.save(path, samples, allow_pickle=False)
                passes[size].append(metrics)
                rows.append(
                    dict(
                        scenario=scenario,
                        speed=pace,
                        batch_size=size,
                        repeat=repeat,
                        position=position,
                        **metrics,
                    )
                )
        for size, runs in passes.items():
            med = {k: statistics.median(row[k] for row in runs) for k in runs[0]}
            medians.append(dict(scenario=scenario, speed=pace, batch_size=size, **med))
            if scenario == "loss":
                label = f"{med['loss_fraction']:.4%} missing"
            elif pace:
                label = f"p99 {med['p99_ns']:,.0f} ns  p99.9 {med['p99_9_ns']:,.0f} ns"
            else:
                label = f"{med['events_per_second']:,.0f} messages/s"
            print(f"{scenario:10} batch={size:2}  {label}")

    report = {
        "reference": {"messages": reference["messages"], "quotes": quote_count},
        "scalar_gap": first_gap,
        "runs": rows,
        "medians": medians,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="input_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-ns", type=int, default=OPEN_NS)
    parser.add_argument("--speed", type=int, default=60)
    parser.add_argument(
        "--loss-speed",
        type=int,
        default=0,
        help="Scale recorded arrival times for the loss probe. Zero sends as fast as possible.",
    )
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--drop-every", type=int, default=1000)
    try:
        run(**vars(parser.parse_args()))
    except (ValueError, OSError, RuntimeError, OverflowError) as error:
        parser.exit(1, f"ITCH UDP benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
