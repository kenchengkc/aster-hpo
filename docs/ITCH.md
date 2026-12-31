# Nasdaq ITCH replay

Aster can reconstruct displayed orders from a historical Nasdaq TotalView-ITCH
5.0 file or a UDP multicast group. Both paths use the [same C++ decoder](../native/src/itch.cpp)
and [book updates](../native/src/market_feed.cpp). See the
[opening-minute measurements](evidence/itch-2026-12-31/README.md) for throughput
and the time each message spent waiting and being processed.

## Prepare the opening minute

Use Python 3.11 or later and a C++20 compiler. From the repository root,
download the first 256 MiB of the January 30, 2020 file from
[Nasdaq's historical archive](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/).
The extractor stops after reading the first complete message at or past
09:31:00 New York time. You can also supply the full gzip file.

```bash
python -m pip install -e '.[benchmark]'
python -m pip install ./native
mkdir -p results
curl -fsSL --range 0-268435455 --max-filesize 268435456 \
  'https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/01302020.NASDAQ_ITCH50.gz' \
  -o results/01302020-prefix.gz
shasum -a 256 results/01302020-prefix.gz
python -m benchmarks.itch_sample --input results/01302020-prefix.gz \
  --output results/open.itch
```

Compare the hashes before using a partial download. The extractor stops
before the gzip trailer, so it cannot check the archive's checksum.

| File | SHA-256 |
| --- | --- |
| Compressed prefix | `b094ae72321e22b3f37f51eef32e2934a58a78e21c69701fe6d4382ea761b946` |
| Extracted file | `366d07f3a43e2b1066a92e62da2f9aa42855d747d5234cc6d62866ba6fd84d10` |

The extractor reads stock directory messages to find the day's numeric
identifiers for AAPL, AMD, AMZN, MSFT, NVDA, QQQ, SPY and TSLA. It copies
their original two-byte lengths and payloads in file order, starting with
each directory entry. Starting at 09:30 would discard resting orders that
the exchange updates or executes after the opening bell.

## Read the file

```python
from aster_hpo_native import replay_itch

history = replay_itch("results/open.itch")
print(history["messages"], history["types"])
stock = history["symbols"]["AAPL"]
print(stock["orders"], stock["executions"], stock["executed_shares"])
print(stock["quotes"].shape)
```

`replay_itch` opens a read-only NumPy memory map and passes the bytes to C++
without copying the input. Leave the file unchanged during replay. The
result holds the quotes in separate memory. Large files need space for
the active orders and 24 bytes per saved quote, plus container overhead.

Each stock has a live order count, final bid and ask, displayed shares at
those prices and totals for reported executions of displayed orders. A
missing side has price and quantity zero. Each row of `quotes` contains
the timestamp in nanoseconds since midnight in New York, the best bid
and the best ask, all as signed 64-bit integers. One price unit is $0.0001.

### How orders change

The [ITCH 5.0 specification](https://www.nasdaqtrader.com/content/technicalSupport/specifications/dataproducts/NQTVITCHspecification.pdf)
defines the fields. The decoder checks the message type and exact length,
reads big-endian integers and keeps the full 64-bit order references.

| Messages | Effect on displayed orders |
| --- | --- |
| R | Create the stock's book and bind its numeric identifier to its symbol. |
| A, F | Add the order at its stated price. |
| E, C | Remove executed shares from the resting order. A C message can report a different trade price. |
| X, D | Reduce shares or delete the order. |
| U | Replace the old reference, size and price while keeping the side. |
| P, Q, B and administrative messages | Count the messages without changing displayed volume. |

An incoming bid can temporarily exceed the best ask. The historical book
waits for the exchange's execution reports. Running those orders through
the [matching simulator](ORDER_BOOK.md) could execute the same shares twice.
Every order update that leaves both sides present and the bid at or below
the ask produces a quote, even if the best prices stay the same. Aster
skips the quote when a side is missing or the bid exceeds the ask.

`policy` gives the [quote replay](REPLAY.md) result for each stock, or
`None` if it never produced a quote. Its trades are simulated with the
default one-unit threshold, zero delay, slippage and fees. The separate
`executions` counter counts E and C messages.

## Receive UDP multicast

Linux and macOS support IPv4 multicast. Supply the group, port, local
interface address and ten-character ASCII session ID of a publisher you
can receive. This example expects a local publisher on the loopback interface.

```python
from aster_hpo_native import receive_itch

run = receive_itch(
    "239.255.42.99",
    5000,
    "127.0.0.1",
    session="ASTERTEST1",
    packet_limit=10000,
    timeout_ms=3000,
)
print(run["packets"], run["next_sequence"], run["ended"])
print(run["result"]["messages"])
```

Each call starts at message 1 with empty books. Start the listener before
the session begins and include the directories. The call releases the Python
interpreter lock and returns on the packet limit or an end marker. The
limit counts all received datagrams, including heartbeats and duplicates.
The timeout applies to each receive. A timeout or gap raises `RuntimeError`.
A different session or malformed packet raises `ValueError`.

The [MoldUDP64 sequencer](../native/src/moldudp.cpp) advances by message
count, as specified in [Nasdaq's packet format](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/moldudp64.pdf).
If the next expected message is 105 and a packet contains 103 through 107,
only 105 through 107 reach the book. A packet starting at 108 instead would
report a gap from 105 through 107. Heartbeats and end markers also expose
missing messages. The receiver stops at the first gap. It has no automatic
retransmission or mid-session snapshot support.

## Measure throughput and latency

Run the benchmark with local IPv4 multicast enabled. Use new output
directories for each run.

```bash
python -m benchmarks.itch_bench --input results/open.itch \
  --output results/itch-original --speed 1 --repeats 3
python -m benchmarks.itch_bench --input results/open.itch \
  --output results/itch-compressed --speed 60 --repeats 6
python -m benchmarks.itch_bursts --input results/open.itch \
  --study results/itch-compressed --output results/bursts.png
```

The benchmark checks every quote and each stock's summary against the
[independent Python book](../benchmarks/itch_reference.py) on both paths.
It applies messages before `--start-ns` (default 09:30:00) to initialize
the books and policy. Each measured pass checks its final summary with
quote storage turned off. The file must have nondecreasing timestamps.

- **Throughput** runs as fast as possible without per-message timing.
  The clock covers decoding, book updates and quote processing. For UDP it
  also includes local sending, receiving and sequence checks.
- **Latency** starts at each message's scheduled arrival and ends after
  processing. The schedule uses elapsed exchange time since the first
  timed message divided by the speed. Late sends, queueing and backlog
  stay in the measurement. At 60× the minute takes about one second.
- **Multicast** uses one original message per new MoldUDP64 datagram.
  The sender uses the loopback interface and TTL zero. It keeps at most
  eight datagrams outstanding. The archive has no original packet boundaries.
  These figures measure local delivery with that limit.

Input scanning, earlier messages, packet construction, socket and thread
setup, final policy liquidation and Python output conversion are outside
the timers. The file is already cached. Each output directory contains
`manifest.json`, `report.json` with per-pass results and medians, and
`runs/*.npy` with one latency in nanoseconds per timed message.
