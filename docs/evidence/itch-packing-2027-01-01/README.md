# Grouping ITCH messages before sending

The [receiver experiment](../itch-udp-2026-12-31/README.md) kept one
message per datagram and varied how many datagrams each read returned.
This experiment holds the receiver at one datagram per read. Aster
changes the simulated publisher's packet size and deadline.

## Selection on the opening minute

On an Apple M5, the search selected **up to 24 messages with a 5 µs
deadline**. The publisher sent all 226,180 messages in 37,196 packets.
The median p99 delay fell from 168.89 ms to 72.79 µs across those
six pairs at 60× speed.

This comparison is sensitive to backlog. At 60× the entire recorded
minute takes one second. A single packet per message left the receiver
processing earlier arrivals during the busiest part of the opening.
Reducing the packet count changes the queue behind each message. These
measurements do not imply an equivalent improvement in parsing time.

| Message limit | Wait limit | Datagrams | Control p99 | Grouped p99 | Grouped p99.9 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0 µs | 161,229 | 166.00 ms | 49.49 ms | 50.41 ms |
| 2 | 1 µs | 130,506 | 166.93 ms | 45.36 ms | 46.27 ms |
| 2 | 5 µs | 121,604 | 168.59 ms | 45.14 ms | 45.76 ms |
| 8 | 0 µs | 113,650 | 167.95 ms | 1.90 ms | 2.69 ms |
| 8 | 1 µs | 68,642 | 168.09 ms | 387.16 µs | 779.60 µs |
| 8 | 5 µs | 50,221 | 167.03 ms | 172.54 µs | 272.21 µs |
| 24 | 0 µs | 102,961 | 167.28 ms | 1.81 ms | 2.57 ms |
| 24 | 1 µs | 57,566 | 167.40 ms | 315.69 µs | 552.85 µs |
| 24 | 5 µs | 37,196 | 168.89 ms | 72.79 µs | 222.86 µs |

Each run has a fresh one-message control. The table shows the median
of each metric across six pairs. Aster ranked candidates by the geometric mean of
the six paired p99 ratios. A zero wait groups only messages due at the
same time. That alone reduced the number of packets by more than half
with the 24-message limit.

## Validation on the next minute

**One of four blocks is complete.** The selected settings stayed fixed
for all 96,176 messages from 09:31 to 09:32 New York time. Each row
shows the median of two runs from the [first block](audit-1.json).
Delays are in microseconds.

| Speed | Messages per packet | Packets | p50 (µs) | p99 (µs) | p99.9 (µs) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1× | 1 | 96,176 | 13.14 | 39.55 | 79.26 |
| 1× | Up to 24 | 81,342 | 17.71 | 38.87 | 58.24 |
| 60× | 1 | 96,176 | 25.65 | 580.70 | 949.65 |
| 60× | Up to 24 | 31,468 | 16.45 | 41.92 | 65.50 |

At 60×, grouping reduced p99 in both pairs. At recorded speed, it
lowered p99 by less than 1 µs in each pair but raised median latency
by about 35%. The default remains one message per packet.

The remaining three blocks will replay the same minute at hourly
intervals. They test how much the timings vary on this machine.
The study covers one market open on one trading day.

## Method and records

The [runner](../../../benchmarks/itch_packing.py) uses a single worker
and alternates which side of each pair runs first. It verifies every
quote, final book summary and trading policy result against the Python
reference. Quote capture is on in both timed passes. Each message keeps
its own arrival time, so the timer includes any wait to form a packet.

The inputs cover eight symbols from [Nasdaq's January 30, 2020 archive](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/).
The original UDP packet boundaries are unknown. Each run uses a local
multicast sender with up to eight datagrams outstanding. A larger packet
also permits more messages in flight. Packet construction happens before
the timer starts. Neither network loss nor recovery is part of this test.

- [Input hashes, settings and native build](manifest.json)
- [All 54 search pairs](search.json)
- [Reproduction and timing rules](../../ITCH.md#tune-the-number-of-messages-per-packet)
- [Code at the measured revision](https://github.com/kenchengkc/aster-hpo/commit/989b29dfa388a2c7bbfab24c08fcd6d18605a8c9)
