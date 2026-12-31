"""Streaming ITCH extraction keeps complete length-prefixed frames byte for byte."""

import gzip
import hashlib
import json
import struct
import sys

import pytest

from benchmarks.itch_sample import SYMBOLS, UNTIL_NS, extract, main


def frame(kind, locate, timestamp, body):
    header = struct.pack(">cHH", kind, locate, 3) + timestamp.to_bytes(6, "big")
    return struct.pack(">H", len(header) + len(body)) + header + body


def directory(symbol, locate, timestamp):
    return frame(b"R", locate, timestamp, symbol.encode().ljust(8) + bytes(20))


def test_prefix_split_across_reads_and_exclusive_cutoff(tmp_path, monkeypatch):
    source, output = tmp_path / "itch.gz", tmp_path / "out" / "replay.bin"
    start = 2**40
    one = directory("XYZ", 513, start)
    two = frame(b"D", 513, start + 1, bytes(8))
    other = directory("QQQ", 514, start)
    stop = frame(b"S", 0, start + 2, b"C")
    data = one + other + frame(b"D", 514, start, bytes(8)) + two + stop + two
    # No trailer. The complete cutoff record is available in this prefix.
    source.write_bytes(gzip.compress(data)[:-8])
    read1 = gzip.GzipFile.read1
    monkeypatch.setattr(gzip.GzipFile, "read1", lambda self, size: read1(self, 7))
    result = extract(source, output, until_ns=start + 2, symbols=["XYZ"])
    assert output.read_bytes() == one + two
    assert result == {
        "frames_examined": 5,
        "messages": 2,
        "symbols": {"XYZ": 513},
        "first_ns": start,
        "last_ns": start + 1,
        "until_ns": start + 2,
        "sha256": hashlib.sha256(one + two).hexdigest(),
    }
    with pytest.raises(FileExistsError):
        extract(source, output)
    assert output.read_bytes() == one + two


@pytest.mark.parametrize(
    "suffix",
    [
        b"",
        b"\0",
        b"\0\0",
        frame(b"S", 0, 20, b"C")[:-1],
        frame(b"R", 9, 15, b"bad"),
        frame(b"S", 0, 86_400_000_000_000, b"C"),
        directory("QQQ", 1, 16),
        directory("XYZ", 7, 16),
    ],
)
def test_failure_leaves_no_partial_output(tmp_path, suffix):
    source = tmp_path / "source.gz"
    source.write_bytes(gzip.compress(directory("XYZ", 1, 10) + suffix))
    with pytest.raises(ValueError):
        extract(source, tmp_path / "output", until_ns=20, symbols=["XYZ"])
    assert list(tmp_path.iterdir()) == [source]


def test_missing_stock_or_truncated_gzip(tmp_path):
    source, output = tmp_path / "source.gz", tmp_path / "output"
    data = directory("XYZ", 1, 10) + frame(b"S", 0, 20, b"C")
    source.write_bytes(gzip.compress(data))
    with pytest.raises(ValueError, match="Missing stock directories: MSFT"):
        extract(source, output, until_ns=20, symbols=["XYZ", "MSFT"])
    source.write_bytes(gzip.compress(data)[:-8])
    with pytest.raises(EOFError):
        extract(source, output, until_ns=30, symbols=["XYZ"])
    assert list(tmp_path.iterdir()) == [source]


def test_cli_stock_set_and_default_time(tmp_path, monkeypatch, capsys):
    source, output = tmp_path / "source.gz", tmp_path / "output"
    data = b"".join(directory(symbol, i, 10) for i, symbol in enumerate(SYMBOLS, 1))
    source.write_bytes(gzip.compress(data + frame(b"S", 0, UNTIL_NS, b"C")))
    monkeypatch.setattr(
        sys, "argv", ["itch_sample", "--input", str(source), "--output", str(output)]
    )
    main()
    assert output.read_bytes() == data
    assert json.loads(capsys.readouterr().out)["messages"] == 8
