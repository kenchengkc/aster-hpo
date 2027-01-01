# Adaptive batching on the Nasdaq replay

At recorded speed, the adaptive publisher lowered median latency against
fixed batches in **all six rounds**. Fixed batches processed more messages
per second in **11 of 12 unpaced comparisons** across the two minutes and
two speeds. No single policy consistently minimized p99 latency.

The [Phase 7 study](../itch-packing-2027-01-01/README.md) selected up to
24 messages per packet and a 5 µs deadline. The new sender keeps those
limits but sends the first message after a gap longer than 5 µs immediately.
This can split the first message of a burst from the rest of the batch. Single-message packets remain the default.

![Three rounds per publisher showing p99 latency and unpaced message throughput at the open and one minute later.](comparison.png)

## Throughput and latency

Each row shows the median of three passes per metric. Times in the first
column are New York time. Wait is the average scheduled delay per message
before packet release. The percentiles include that wait, sender backlog,
multicast delivery, the book update and quote capture.

**Paced** rates measure completed messages per second while following the
recorded or compressed schedule. All three senders finished at similar
rates. A sender can fall behind during a burst and catch up later in the
minute. **Unpaced** rates come from separate passes with the same packet
boundaries, no scheduled waits and no latency sampling.

| Minute | Speed | Policy | Packets | Wait (µs) | Paced msg/s | Unpaced msg/s | p50 (µs) | p99 (µs) | p99.9 (µs) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 09:30 | 1× | Single | 226,180 | 0.00 | 3,769.8 | 407,873 | 41.70 | 363.84 | 4,596.67 |
| 09:30 | 1× | Fixed | 88,967 | 2.98 | 3,769.8 | 859,244 | 31.59 | 997.71 | 22,407.79 |
| 09:30 | 1× | Adaptive | 103,178 | 1.28 | 3,769.8 | 596,053 | 28.58 | 178.96 | 4,329.55 |
| 09:30 | 60× | Single | 226,180 | 0.00 | 226,165.6 | 454,584 | 33,974.43 | 211,970.08 | 215,449.79 |
| 09:30 | 60× | Fixed | 37,196 | 2.47 | 226,181.9 | 1,918,461 | 17.74 | 137.18 | 393.31 |
| 09:30 | 60× | Adaptive | 51,336 | 2.04 | 226,182.2 | 1,159,385 | 18.88 | 266.65 | 565.72 |
| 09:31 | 1× | Single | 96,176 | 0.00 | 1,603.0 | 428,433 | 20.26 | 594.36 | 18,115.47 |
| 09:31 | 1× | Fixed | 81,342 | 4.66 | 1,603.0 | 512,105 | 26.14 | 1,495.65 | 14,994.75 |
| 09:31 | 1× | Adaptive | 91,087 | 0.75 | 1,603.0 | 364,168 | 19.18 | 1,650.66 | 11,248.85 |
| 09:31 | 60× | Single | 96,176 | 0.00 | 96,179.2 | 257,623 | 57.62 | 7,961.94 | 12,004.18 |
| 09:31 | 60× | Fixed | 31,468 | 3.67 | 96,177.9 | 523,803 | 30.59 | 21,232.40 | 25,898.63 |
| 09:31 | 60× | Adaptive | 43,603 | 2.59 | 96,175.8 | 564,451 | 34.43 | 2,262.19 | 6,246.70 |

## What changed between minutes

At 09:30 and 60×, the fixed sender packed 226,180 messages into 37,196
datagrams. Sending the first arrival after each quiet gap immediately
raised the count to 51,336. Fixed batches had the highest unpaced
throughput in all three rounds and lower p99 than adaptive in two.

At 09:31 and recorded speed, adaptive batching cut the planned wait from
4.66 to 0.75 µs per message. The median p50 fell from 26.14 to 19.18 µs.
The p99 results were mixed. Adaptive beat fixed in two rounds, but its
third p99 was 1,825 µs against 690 µs for fixed. At 60× the fixed sender's
p99 ranged from 483 µs to 211 ms. With only three rounds, the faster
policy depends on which run you compare.

## Comparisons within each round

Each cell counts the rounds in which adaptive batching beat that baseline.
Lower latency and higher unpaced throughput count as improvements. The
JSON reports include each run and the geometric mean of the three ratios
of adaptive to baseline for each metric.

| Minute | Speed | Baseline | Lower p50 | Lower p99 | Lower p99.9 | Higher unpaced rate |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 09:30 | 1× | Single | 3/3 | 2/3 | 1/3 | 2/3 |
| 09:30 | 1× | Fixed | 3/3 | 2/3 | 3/3 | 0/3 |
| 09:30 | 60× | Single | 3/3 | 3/3 | 3/3 | 3/3 |
| 09:30 | 60× | Fixed | 1/3 | 1/3 | 1/3 | 0/3 |
| 09:31 | 1× | Single | 2/3 | 2/3 | 2/3 | 1/3 |
| 09:31 | 1× | Fixed | 3/3 | 2/3 | 2/3 | 0/3 |
| 09:31 | 60× | Single | 2/3 | 2/3 | 2/3 | 3/3 |
| 09:31 | 60× | Fixed | 1/3 | 2/3 | 2/3 | 1/3 |

## Reproduction and limits

We reran all three policies in [one native build](https://github.com/kenchengkc/aster-hpo/commit/ea43f1e190e04e67fc3d529d8b7a87a91f928444)
on an Apple M5 running macOS. The two input hashes match the
[Phase 7 extracts](../itch-packing-2027-01-01/manifest.json) from
January 30, 2020. The opening minute was used to select the fixed policy.
The next minute had already been examined in Phase 7. These are repeat
measurements on the same eight symbols and trading day.

The [benchmark](../../../benchmarks/itch_adaptive.py) rotated each publisher
through all three run positions. All 36 paced and 36 unpaced passes matched
the Python reference for quotes, book state and trading policy results.
A separate calculation from the message timestamps confirmed every packet
count, mean wait and maximum wait.

The [C++ sender](../../../native/src/market_feed.cpp) builds packets before
timing. The rates exclude the CPU cost of choosing and encoding the batches.
The packet boundaries are simulated. Loopback permits eight outstanding
datagrams, so larger batches can carry more messages in flight. The receiver
reads one datagram at a time.

| Minute | Timed messages | Files |
| --- | ---: | --- |
| 09:30 | 226,180 | [Inputs and build](open/manifest.json) · [Rounds and results](open/report.json) |
| 09:31 | 96,176 | [Inputs and build](next/manifest.json) · [Rounds and results](next/report.json) |

[Replay commands](../../ITCH.md#compare-adaptive-and-fixed-packet-grouping) · [Chart source](plot.py)
