"""Extract eight stocks from a local Nasdaq TotalView-ITCH 5.0 gzip archive.

A prefix of the gzip file is sufficient if it contains the first complete message
at or beyond the cutoff. Reading stops there, so the gzip trailer and its CRC are
not verified. Compare the extracted SHA-256 with the published benchmark input.
"""

import argparse
import gzip
import hashlib
import json
import os
import struct
import tempfile
import zlib
from pathlib import Path

SYMBOLS = ("AAPL", "MSFT", "QQQ", "SPY", "AMD", "TSLA", "AMZN", "NVDA")
UNTIL_NS = 34_260_000_000_000  # 09:31:00 New York time
# Length, type, stock locate, tracking number (skipped), 48-bit timestamp.
HEADER = struct.Struct(">HBH2xHI")


def _copy(source, target, until_ns, symbols):
    directory = {}
    selected = {}
    digest = hashlib.sha256()
    examined = written = 0
    first = last = None
    tail = b""
    while chunk := source.read1(1 << 20):
        data = tail + chunk
        pos = 0
        while pos + HEADER.size <= len(data):
            length, kind, locate, high, low = HEADER.unpack_from(data, pos)
            if not 11 <= length <= 50:
                raise ValueError(f"Invalid ITCH length at frame {examined + 1}")
            end = pos + 2 + length
            if end > len(data):
                break
            examined += 1
            timestamp = (high << 32) | low
            if timestamp >= 86_400_000_000_000:
                raise ValueError(f"Invalid timestamp at frame {examined}")
            if timestamp >= until_ns:
                missing = symbols - selected.keys()
                if missing:
                    raise ValueError(f"Missing stock directories: {', '.join(sorted(missing))}")
                return {
                    "frames_examined": examined,
                    "messages": written,
                    "symbols": selected,
                    "first_ns": first,
                    "last_ns": last,
                    "until_ns": until_ns,
                    "sha256": digest.hexdigest(),
                }
            if kind == ord("R"):
                if length != 39 or not locate:
                    raise ValueError(f"Invalid stock directory at frame {examined}")
                symbol = data[pos + 13 : pos + 21].rstrip(b" ").decode("ascii")
                if directory.setdefault(locate, symbol) != symbol:
                    raise ValueError(f"Conflicting directory for locate {locate}")
                if symbol in symbols and selected.setdefault(symbol, locate) != locate:
                    raise ValueError(f"Conflicting locate for {symbol}")
            if directory.get(locate) in symbols:
                frame = data[pos:end]
                target.write(frame)
                digest.update(frame)
                written += 1
                if first is None:
                    first = timestamp
                last = timestamp
            pos = end
        tail = data[pos:]
    raise ValueError("Input ended before a complete message reached the cutoff")


def extract(input_path, output_path, *, until_ns=UNTIL_NS, symbols=SYMBOLS):
    """Keep original frames, including directory records, up to the exclusive cutoff."""
    if type(until_ns) is not int or not 0 < until_ns < 86_400_000_000_000:
        raise ValueError("Expected a cutoff in nanoseconds within the trading day")
    symbols = set(symbols)
    if not symbols:
        raise ValueError("Select at least one stock")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    with gzip.open(input_path, "rb") as source:
        temporary = tempfile.NamedTemporaryFile(dir=output_path.parent, delete=False)
        try:
            with temporary:
                summary = _copy(source, temporary, until_ns, symbols)
            # Publishing by hard link also rejects a destination created during extraction.
            os.link(temporary.name, output_path)
        finally:
            os.unlink(temporary.name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, dest="input_path")
    parser.add_argument("--output", type=Path, required=True, dest="output_path")
    parser.add_argument(
        "--until-ns", type=int, default=UNTIL_NS, help="exclusive cutoff since midnight"
    )
    try:
        result = extract(**vars(parser.parse_args()))
    except (OSError, EOFError, ValueError, zlib.error) as error:
        parser.exit(1, f"ITCH extraction failed: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
