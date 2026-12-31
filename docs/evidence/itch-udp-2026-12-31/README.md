# Linux UDP reception at the Nasdaq open

Reading up to eight packets at a time cut successful receive calls by
**31.2%**. Single-packet reads still processed more messages in all 12
paired throughput runs. The receiver keeps `recvmsg` as the default.
Linux callers can select `recvmmsg` with `batch_size=8`.

The [benchmark](../../../benchmarks/itch_udp.py) replayed the same
[January 30, 2020 Nasdaq extract](../itch-2026-12-31/sample.json) as
Phase 5. It applied 738,260 messages before 09:30 New York time and
timed the next 226,180 across eight symbols. Each multicast datagram
carried one original ITCH message in a new MoldUDP64 envelope.

## Throughput and tail latency

Each row reports medians across 12 passes. Throughput runs processed
messages as fast as possible. Latency runs compressed the recorded
minute into one second. The clock starts when each message is due and
ends after decoding, the book update and any resulting quote processing.
It includes sender delay and time spent waiting behind earlier messages.

| Linux receiver | Messages/s | Successful reads per throughput run | p50 at 60× | p99 at 60× | p99.9 at 60× |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Phase 5 build | 983,305 | 226,180 | 58.8 µs | 24.34 ms | 24.60 ms |
| Phase 6, one packet | 990,730 | 226,180 | 62.3 µs | 25.00 ms | 25.30 ms |
| Phase 6, up to eight | 973,153 | 155,517 | 62.8 µs | 25.15 ms | 25.39 ms |

Only the two Phase 6 rows ran in alternating order within each pair.
The single-packet setting uses the same receive system call as Phase 5.
We ran the unchanged Phase 5 checkout separately in the same Linux VM
to check the comparison. The [earlier macOS results](../itch-2026-12-31/README.md)
used a different operating system.

The sender allowed eight outstanding datagrams. The batched receiver
averaged just 1.45 packets per successful read in the median throughput
pass. It returned whatever was queued instead of waiting for eight.
Throughput fell 1.8% against the single-packet control. The p99 range
was 23.31–26.71 ms for single reads and 23.89–118.28 ms for batches.

![Twelve paired runs showing throughput, 99th-percentile delay and missing packets. Single reads finish more messages per second in every pair.](comparison.png)

Each line connects two runs with the same input. The panels come from
separate passes. A high loss rate in one row does not identify the cause
of a delay in another panel.

## Packet loss without sender feedback

For this test both publishers used the same 60× arrival schedule and
continued sending even when the receiver fell behind. Median send rates
rounded to 226,185 packets/s for both. The receiver checked the packet
header and decoded each ITCH message. It tracked unique sequences through
the last send and drained the socket until it was quiet for 10 ms.
Recovery and book updates were off so that one missing message could
not invalidate the rest of the count.

| Receiver | Median missing per run | Missing across 12 runs | Overall loss |
| --- | ---: | ---: | ---: |
| Single read | 326 (0.144%) | 34,056 / 2,714,160 | 1.255% |
| Up to eight | 55 (0.024%) | 18,898 / 2,714,160 | 0.696% |

Batching lost fewer packets in six pairs, more in three, and the same
number in three. A few large bursts account for much of the difference.
The original Phase 5 program stopped on a gap, so the loss comparison
uses the two receivers in the new test harness.

## Sequence recovery

A separate run withheld every thousandth message, leaving 226 isolated
gaps per pass. With recovery off the receiver stopped at the first gap,
expecting 739,260 and receiving 739,261. With recovery on, the client
requested the missing frames from a local unicast server and applied
them before the waiting packet.

The 12 scheduled recovery passes restored **2,712 of 2,712 messages**
with 2,712 requests. The median p99 delay was 39.11 ms for the whole
stream and 39.01 ms for the omitted messages alone. These delays include
the wait for the next packet to expose each gap. The receiver blocks
during each repair. A slower server could let more packets accumulate.

Before timing, single reads, batches and recovery each matched all
953,380 quotes from the independent Python book. Timed passes checked
the final per-symbol summaries and policy results. Controlled omissions
measure repair of known gaps. The loss experiment above measured delivery
without repair.

## Variation between runs

Two passes at the original exchange timing gave these p99 values.
The spread is too wide to infer a consistent latency benefit.

| Recorded timing | Pass 1 | Pass 2 |
| --- | ---: | ---: |
| Single read | 20.483 ms | 0.145 ms |
| Up to eight | 17.738 ms | 7.588 ms |

In the first six accelerated passes, p99 was 224.93 ms for single
reads and 160.31 ms for batches. The separate Phase 5 run measured
358.30 ms. These results varied substantially between sessions.
The initial loss test also sent as fast as possible, yielding different
loads. Single reads missed 2.02% at a median 947,027 packets/s and
batches missed 4.60% at 748,132 packets/s, using median loss per run.
That prompted the matched arrival schedule used in the 12-run comparison.

## Reproduction and records

The host was an Apple M5 running a six-vCPU Ubuntu 24.04 ARM64 VM with
5 GiB RAM, Linux 6.8, GCC 13.3, Python 3.12.3 and NumPy 2.4.1.
The default socket receive buffer was 212,992 bytes. The operating
system scheduled both threads without CPU pinning. All traffic stayed
on loopback. No live exchange traffic or physical network card was involved.

Follow the [input and benchmark instructions](../../ITCH.md). The table
lists runs in execution order. For the old checkout use
`python -m benchmarks.itch_bench`. For the newer checkouts use
`python -m benchmarks.itch_udp` with the default batch size of eight
and drop interval of 1,000. Supply the same `--input` and a new
`--output` directory each time.

| Code | Additional options | Environment | All passes |
| --- | --- | --- | --- |
| [Phase 6](https://github.com/kenchengkc/aster-hpo/commit/7b10e1599afeff23ebe553db2031d2f5ea0054b2) | `--speed 60 --repeats 6` | [Manifest](stress/manifest.json) | [Report](stress/report.json) |
| [Phase 5](https://github.com/kenchengkc/aster-hpo/commit/91687a808beb7e4913cf672e42155575ee678894) | `--speed 60 --repeats 6` | [Manifest](baseline/manifest.json) | [Report](baseline/report.json) |
| Phase 6 | `--speed 1 --repeats 2` | [Manifest](recorded/manifest.json) | [Report](recorded/report.json) |
| [Matched schedule](https://github.com/kenchengkc/aster-hpo/commit/0e6d8508bb9dfcaa71573937136483f6c371b2ce) | `--speed 60 --loss-speed 60 --repeats 12` | [Manifest](scheduled/manifest.json) | [Report](scheduled/report.json) |
| Phase 5 | `--speed 60 --repeats 12` | [Manifest](baseline12/manifest.json) | [Report](baseline12/report.json) |

Run `python docs/evidence/itch-udp-2026-12-31/plot.py` to rebuild the
chart from the archived measurements. The original feed and individual
latency arrays stay local. Phase 5 reports omit the final bid, ask and
size fields.
