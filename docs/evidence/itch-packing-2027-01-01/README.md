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

**At 60× speed, grouping lowered p99 in all eight pairs.** At recorded
speed, it raised median latency in every pair. The default remains
one message per packet.

We kept the 24-message limit and 5 µs deadline fixed for all 96,176
messages from 09:31 to 09:32 New York time. The table shows the median
of eight run-level measurements for each setting. Each run at the same
speed and setting sent the same number of packets.

| Speed | Messages per packet | Packets | p50 (µs) | p99 (µs) | p99.9 (µs) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1× | 1 | 96,176 | 18.75 | 84.00 | 11,750.25 |
| 1× | Up to 24 | 81,342 | 22.64 | 98.27 | 8,167.08 |
| 60× | 1 | 96,176 | 28.27 | 906.21 | 1,578.10 |
| 60× | Up to 24 | 31,468 | 16.66 | 89.75 | 209.41 |

### How often did grouping help?

For each pair, we divided grouped latency by the one-message control.
A ratio below 1 means grouping was faster. The geometric mean gives
each pair equal weight on a log scale, as in the search. Computing it
from the eight ratios preserves the pairing between runs.

| Speed | Latency | Pairs with lower latency | Geometric mean ratio | Median ratio | Range of ratios |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1× | p50 | 0/8 | 1.255 | 1.238 | 1.096–1.428 |
| 1× | p99 | 5/8 | 1.211 | 0.983 | 0.662–3.719 |
| 1× | p99.9 | 6/8 | 0.706 | 0.684 | 0.0057–71.151 |
| 60× | p50 | 8/8 | 0.496 | 0.586 | 0.292–0.745 |
| 60× | p99 | 8/8 | 0.062 | 0.091 | 0.0010–0.406 |
| 60× | p99.9 | 8/8 | 0.091 | 0.118 | 0.0024–0.690 |

At recorded speed, the publisher scheduled an average wait of 4.66 µs
per message. The median increase in p50 across pairs was 4.56 µs. The five
p99 improvements were too small to offset the other three regressions
on the search metric. In the worst pair, p99 rose from 308 µs to 1,144 µs.

At 60× speed, grouping cut the packet count by 67%. The size of the
latency improvement varied widely. In one pair the control reached a
p99 of 92.65 ms while the grouped run measured 91.42 µs. Even the
slowest grouped p99 of 1.67 ms beat its paired control of 19.22 ms.

We repeated the calculation four times, leaving out one block each time.
The geometric mean p99 ratio stayed between 0.043 and 0.110 at 60×
and between 1.110 and 1.341 at recorded speed.

The four blocks replayed the same minute on the same Mac over about
nine hours. Start times varied because the last two blocks ran later
than scheduled. At recorded speed in block 2, p99.9 exceeded 30 ms
once with grouping and once without it. These runs show how much
timings vary on one machine. They cannot establish a latency bound
or predict results on another trading day.

[Block 1](audit-1.json) · [Block 2](audit-2.json) · [Block 3](audit-3.json) · [Block 4](audit-4.json)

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
