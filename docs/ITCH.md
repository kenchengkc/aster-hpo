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

On Linux and macOS, start the listener before the publisher starts its
MoldUDP64 session. Each call begins at sequence 1 with empty books and
needs the stock directories. Use numeric IPv4 addresses and the publisher's
ten-character ASCII session ID.

This Linux example uses a local publisher and a separate server that can
resend missing messages. Substitute your own endpoints. Leave out
`recovery` if there is no retransmission server. On macOS, use
`batch_size=1`.

```python
from aster_hpo_native import receive_itch

run = receive_itch(
    "239.255.42.99",
    5000,
    "127.0.0.1",
    session="ASTERTEST1",
    packet_limit=10000,
    timeout_ms=3000,
    batch_size=8,
    recovery=("127.0.0.1", 5001),
)
print(run["packets"], run["batches"], run["next_sequence"], run["ended"])
print(run["gaps"], run["requests"], run["recovered"])
print(run["result"]["messages"])
```

The call releases the Python interpreter lock. It returns on the packet
limit or an end marker. The limit counts multicast datagrams, including
heartbeats and duplicates. A retransmission can supply many messages
without using another slot in that limit. The `batches` counter counts
successful multicast reads.

### When to batch

The default of one datagram per read uses `recvmsg`. Linux also accepts
batch sizes from 2 to 64. The [receiver](../native/src/multicast.cpp)
uses [`recvmmsg`](https://man7.org/linux/man-pages/man2/recvmmsg.2.html)
to take the datagrams already queued in the socket. If one packet is
ready, it returns that packet immediately. If none are ready, `poll`
waits for input against a deadline. This avoids waiting for a full batch
on a quiet feed.

Before joining the group, the receiver allocates one 64 KiB slot per
datagram and prepares the operating system's buffer descriptors. Eight
slots use 512 KiB for payloads. The kernel copies each datagram into a
slot. The MoldUDP64 and ITCH parsers read views of those bytes directly,
without another payload copy. The views expire on the next batch read.
The book and returned quote arrays own the data they retain.

### How recovery works

The [sequencer](../native/src/moldudp.cpp) tracks message numbers across
packets. If message 105 is next and a packet contains 103 through 107,
only 105 through 107 reach the book. If a packet starts at 108, messages
105 through 107 are missing. A heartbeat or end marker can also reveal
a gap.

Without a recovery address, the receiver raises `RuntimeError` on the
first gap. With one, the [recovery client](../native/src/recovery.cpp)
sends a [MoldUDP64 request](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/moldudp64.pdf)
for the missing range over a separate unicast socket. It applies the
returned prefix, requests any remaining messages and then resumes at 108.
The waiting packet stays in its multicast slot. The receiver skips
duplicates and rejects invalid sessions and replies outside the requested
range.

One gap can span up to 65,534 messages. The client allows two timeout
retries and shares one `timeout_ms` deadline across the gap. Each ordinary
multicast read has its own timeout. A timeout or unresolved gap aborts the
call. No partial book is returned. Recovery pauses multicast processing,
so a slow reply can cause further loss if the socket buffer fills.
Mid-session snapshots are unsupported.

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

## Compare Linux UDP receivers

Run on Linux with loopback multicast enabled. The benchmark starts its
own local publisher and retransmission server. Use the same extracted
file as above and a new output directory per invocation.

```bash
python -m benchmarks.itch_udp --input results/open.itch \
  --output results/udp-stress --speed 60 --loss-speed 60 --repeats 12
python -m benchmarks.itch_udp --input results/open.itch \
  --output results/udp-original --speed 1 --repeats 2 --batch-size 8 --drop-every 1000
```

[The comparison](../benchmarks/itch_udp.py) alternates which receiver runs
first. It checks every quote from both receivers and a recovered replay
against Python before timing. It checks the final summaries on every
timed book replay. Each pass uses the same warm-up and one message per
multicast packet.

| Pass | What it measures |
| --- | --- |
| Throughput | Unpaced replay with up to eight outstanding multicast packets. |
| Latency | Scheduled arrival to completed book and quote processing, including backlog. |
| Loss | The sender follows the same arrival schedule for both receivers with `--loss-speed 60`. By default it sends as fast as it can. It never waits for receiver feedback. The receiver decodes each packet, counts unique sequence numbers and drains the queue until 10 ms of silence after sending. It skips book updates and recovery so a gap cannot halt the count. |
| Recovery | The sender withholds every thousandth timed message except the last. A loopback server returns the original frames on request. Latency includes the wait for the next packet to expose the gap. |

The report separates missing packets in the loss test from intentional
omissions in the recovery test. Check `sent_per_second` alongside the loss
fraction because the two send rates can differ. `packets_per_batch` is the
number of datagrams divided by successful reads. It excludes empty calls.
The `runs` directory contains raw latency samples in message order.

[Linux throughput, loss and latency results](evidence/itch-udp-2026-12-31/README.md)

## Tune the number of messages per packet

The [Linux study](evidence/itch-udp-2026-12-31/README.md) measured how many
datagrams the receiver reads per call. Here the receiver reads one datagram
at a time. Aster varies how many messages the **publisher** puts in each
datagram and how long it waits before sending.

[Nasdaq's MoldUDP64 specification](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/moldudp64.pdf)
allows multiple consecutive messages in a packet. The
[historical file format](https://www.nasdaqtrader.com/content/technicalSupport/specifications/dataproducts/binaryfile.pdf)
preserves message lengths and contents. We construct new packet boundaries
on the eight-symbol extract. The experiment measures a simulated publisher
and local receiver. It cannot tell us how Nasdaq grouped the original feed.

### Run a persistent study

Start with the [first minute](#prepare-the-opening-minute) and the same
compressed prefix. Keep the entire earlier history in both files to
reconstruct the opening books. The longer file ends just before 09:32.

```bash
python -m benchmarks.itch_sample --input results/01302020-prefix.gz \
  --until-ns 34320000000000 --output results/next.itch
python -m benchmarks.itch_packing --input results/open.itch \
  --holdout results/next.itch --output results/packing
python -m benchmarks.itch_packing --input results/open.itch \
  --holdout results/next.itch --output results/packing --block 1
```

The second file has SHA-256
`88cb1b1216f704eda3b5fe29494f509178740397fd1b446636a1ba2b844e60ff`.
The runner checks that the first file is its exact prefix. Use
`--max-pairs 1` for a short search run. Repeat the same search command
without the limit to continue from SQLite. Keep the full output directory,
including the pair records. Use a new directory after changing the inputs,
benchmark code or native build.

Aster selects the settings on 09:30–09:31 New York time at 60× speed.
Each candidate runs six times, each time next to a fresh one-message
control. The order alternates between pairs. A single worker keeps
competing replays off the socket. The search minimizes the mean log of
the candidate's p99 divided by its paired control's p99. A geometric
mean ratio of 0.8 means a 20% reduction across pairs.

After selection, run blocks 1 through 4 in separate sessions. Each
block checks the same fixed policy twice at 60× and twice at recorded
speed on 09:31–09:32. A completed block returns its saved result.
A partial block resumes from its journals. Repeating a block number
does not add evidence.

### Timing and limits

Each packet holds up to 2, 8 or 24 messages and waits up to 0, 1 or 5 µs
of replay time. At zero wait, only messages due at the same time can
share a packet. A full packet leaves when its last message is due.
A partial packet waits until its deadline, even at the end of the file.
The sender caps the UDP payload at 1,472 bytes, including the MoldUDP64
header. That fits a 1,500-byte IPv4 packet with standard headers.
[UDP packet size guidance](https://www.rfc-editor.org/rfc/rfc8085.html#section-3.2)

Suppose three messages are due at 0, 1 and 20 µs. With an eight-message
limit and a 5 µs timer, the first packet leaves at 5 µs. The first two
messages have already waited 5 and 4 µs. Both delays count. The third
message starts its own timer.

The [native replay](../native/src/market_feed.cpp) times every message
from its scheduled arrival through its own book update and quote capture.
This keeps late sends and queueing in the results, following the timing
principle described by [wrk2](https://github.com/giltene/wrk2).
After each pass, Python checks every quote and final stock summary.
Packet construction happens before timing. The sender still limits the
number of outstanding datagrams to eight, so packing can increase the
number of messages in flight. This study does not measure network loss or
recovery under grouping.

[Search results](evidence/itch-packing-2027-01-01/README.md#selection-on-the-opening-minute) · [All 16 validation pairs](evidence/itch-packing-2027-01-01/README.md#validation-on-the-next-minute)

## Compare adaptive and fixed packet grouping

The adaptive sender uses the gap between the two most recent message
arrivals. It sends the first timed message immediately. When starting a
new packet, it also sends immediately if the preceding gap exceeded
5 µs. Otherwise it uses the [fixed policy](#tune-the-number-of-messages-per-packet)
selected on the opening minute, with up to 24 messages and a 5 µs
deadline. The limit applies to scaled replay time at both speeds.

For example, messages arrive at 0, 1, 3 and 20 µs. The sender releases
the first at 0. The 1 µs gap starts a batch that includes the third
message. It leaves at 6 µs. After the 17 µs gap the sender releases
the fourth message immediately. A burst of only two messages can still
leave the second waiting for the entire deadline.

Use the [two extracts](#run-a-persistent-study) and install the current
native package. Run the commands separately on an idle machine. Each
command needs a new output directory and takes at least nine minutes
on a full minute of data.

```bash
python -m pip install ./native
python -m benchmarks.itch_adaptive --input results/next.itch \
  --start-ns 34260000000000 --output results/adaptive/next
python -m benchmarks.itch_adaptive --input results/open.itch \
  --output results/adaptive/open
```

Each command runs three rounds at 60× and three at recorded speed.
The single-message, fixed and adaptive publishers each run first,
second and third once per speed. The receiver reads one datagram at a
time. Every pass checks the book, quotes and policy results against
Python.

- **Paced replay** measures completed messages per second and the
  delay from each message's original scaled arrival through its book
  update and quote capture. Late sends and time waiting to form a
  packet count toward latency.
- **Unpaced replay** sends the same sequence of datagrams as fast as
  the eight-packet window permits. It skips the per-message latency
  clock. This measures how fast the local pipeline can process those
  packets when it does not wait for scheduled arrivals.

Both passes prepare the datagrams before timing. The unpaced run keeps
the packet boundaries that the original 1× or 60× schedule produced.
Increasing the number of messages per packet also increases how many
messages can be in flight.

Each directory contains `manifest.json`, records for every round in
`runs/` and a final `report.json`. The report gives medians, paired
ratios and the number of rounds in which adaptive batching improved
on each baseline.

[Throughput and latency results](evidence/itch-adaptive-2027-01-01/README.md)

## Trace Linux UDP replay

The Linux benchmark pins the sender and receiver to separate CPUs. It
runs the same paced and unpaced passes as the [three-policy comparison](#compare-adaptive-and-fixed-packet-grouping),
then repeats the paced run with hardware counters, packet timestamps
and scheduler tracing enabled. Only the first two passes contribute to
the latency and throughput comparison.

Use a dedicated Linux host with at least two cores for replay and one
for the rest of the system. Prepare the [same two extracts](#run-a-persistent-study)
and install the current native package. Check the CPU topology and the
process's allowed CPUs before choosing IDs.

```bash
lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE
grep Cpus_allowed_list /proc/self/status
cat /sys/devices/system/cpu/isolated
cat /proc/sys/kernel/perf_event_paranoid
```

### Choose how to isolate the CPUs

- `--isolation isolated` is the default with `--cpus`. It checks for
  boot-isolated CPUs or an existing isolated cgroup v2 partition. Both
  CPUs must be on separate cores with no other online hardware threads.
- `--isolation partition` temporarily reserves the two selected cores
  and all their online hardware threads in an [isolated cgroup v2 partition](https://docs.kernel.org/admin-guide/cgroup-v2.html#cpuset).
  This takes CPUs away from other workloads. Use it only on a machine
  you administer and can reserve for this experiment. It needs write
  access to the root cgroup and the original process group, with the
  cpuset controller already enabled. The program checks the partition
  before and after replay, moves back, removes the temporary group and
  restores the original CPU mask. A forced kill can leave an empty
  `aster-replay-<pid>` partition. Have the administrator verify the
  process has exited and the group is empty before removing it.
- `--isolation pinned` sets thread affinity only. It records
  `isolated: false` in the manifest. Other workloads can use both CPUs.

The commands below assume CPUs 2 and 3 are already isolated. Choose IDs
from your host. Add `--isolation partition` for temporary isolation on a
dedicated machine with the permissions above. Set numerical libraries
to one thread before starting Python.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.itch_adaptive --cpus 2 3 --input results/next.itch \
  --start-ns 34260000000000 --output results/linux/next
python -m benchmarks.itch_adaptive --cpus 2 3 --input results/open.itch \
  --output results/linux/open
```

Allow about 40 minutes for both commands after setup. The default three
rounds rotate the policies through each position. Use `--rounds 1` in a
separate directory to check a host in one pass through the policies.
This shorter run always uses single, fixed, then adaptive.

### Read the diagnostic pass

In `report.json`, each speed contains `runs`. Each run has a
`diagnostics` entry for each policy. Check the status of each data
source before comparing measurements.

- `rx_p99_ns` measures the 99th percentile of packet delay from the
  [Linux software receive timestamp](https://docs.kernel.org/networking/timestamping.html)
  to the return from `recvmsg`. Both timestamps use `CLOCK_REALTIME`.
  There is one sample per datagram. Wall-clock adjustments can affect
  this interval. The benchmark rejects negative values.
- Each thread's `cpu` record contains user-mode cycles, instructions,
  cache misses and branch misses from [perf_event_open](https://man7.org/linux/man-pages/man2/perf_event_open.2.html).
  The counts include user-space polling. Missing counters are null.
  A multiplexed group is discarded. Check for `status: ok` on **both**
  threads before interpreting a complete set of hardware counters.
- `trace_status` describes per-thread scheduler switch records. An
  incomplete trace omits the totals. `off_cpu_ns` includes waits for
  packets. `preempted_ns` counts only involuntary switches. The
  `tail_overlapping_preemption` count includes each message at or above
  the traced run's p99 once per thread if its delay overlaps a preemption.
  Overlap alone cannot identify the cause of a slow update.

Each `runs/<speed>x-<round>-<policy>.npz` stores the packet delays,
message due times and latencies, plus `sender` and `receiver` switch
arrays. Each row gives the switch-out and switch-in times in nanoseconds
relative to replay start and a preemption flag. Replay and scheduler
events use the monotonic clock. The realtime packet timestamps stay
separate.

[Linux VM validation and hardware status](evidence/itch-linux-2027-01-01/README.md)
