# Replaying the Nasdaq open on an Apple M5

The memory-mapped file sustained **10.28 million messages per second**.
Sending the same messages through local UDP multicast sustained **456,000
messages per second**. With the original time between messages, 99% finished
within 24.2 µs for the file and 307.5 µs for multicast.

We used [Nasdaq's January 30, 2020 ITCH archive](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/).
The [sample summary](sample.json) covers AAPL, AMD, AMZN, MSFT, NVDA, QQQ, SPY
and TSLA. Replay applied 738,260 messages before the opening bell and timed
226,180 messages from 09:30:00 up to 09:31:00 New York time.

## Why the multicast delay grew

At 60× speed, the average load was about 226,000 messages per second.
That average hid a burst. The second starting at 09:30:38 contained 28,718
messages, all due in 16.7 ms of replay time. That works out to **1.72 million
messages per second**, nearly four times the measured multicast throughput.
By 09:30:40 the arrival rate had dropped to 102,180 per second, but the
receiver was still catching up. In all six accelerated multicast runs, the longest delay
occurred on the message due at 09:30:40.016738325.

![Scheduled message rate and local multicast delay during the first trading minute. Delay peaks after the traffic burst and declines as the receiver catches up.](bursts.png)

Each bar covers one second of exchange time. The dashed line is median
unpaced throughput in the six accelerated trials. The lower panel shows
the 99th percentile within each second, with the median and range across
those trials. The table below uses the whole minute for each percentile.

## Throughput and latency

Each throughput pass processed all available messages without waiting
between them. The file ranged from 9.15 to 12.04 million messages per
second. Multicast ranged from 434,014 to 477,479. The headline rates
are medians of nine passes per path.

Latency runs preserved the recorded spacing or divided it by 60. The
timer starts when each message is due and ends after decoding, updating
the book and processing any resulting quote. Late dispatch and accumulated
work count toward latency. Each cell is the median of the per-run values.

| Input | Speed | Runs | p50 | p95 | p99 | p99.9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mapped file | 1× | 3 | 1.89 µs | 17.93 µs | 24.17 µs | 129.92 µs |
| Local multicast | 1× | 3 | 34.15 µs | 262.85 µs | 307.48 µs | 383.50 µs |
| Mapped file | 60× | 6 | 1.12 µs | 11.03 µs | 64.07 µs | 262.14 µs |
| Local multicast | 60× | 6 | 10.80 ms | 124.05 ms | 135.12 ms | 137.55 ms |

At recorded speed, p99 ranged from 22.75 to 26.29 µs for the file and
291.58 to 308.69 µs for multicast. At 60×, the ranges widened to
18.33–259.79 µs and 122.37–211.02 ms respectively. These observations
cover one minute on one machine. The operating system scheduled the
threads without CPU pinning.

## What the test covers

- Both paths matched the [Python reference](../../../benchmarks/itch_reference.py)
  on all 953,380 quotes across the full extract. The final books contained
  131,442 orders. The feed reported 21,803 executions of displayed orders,
  totaling 2,283,427 shares. The timed passes checked per-symbol summaries
  and policy results with quote storage disabled.
- The file was cached. The socket test used a sender thread and a receiver
  on the same Mac. The sender placed each original ITCH message in a new
  MoldUDP64 datagram, numbered the filtered stream and allowed eight
  outstanding packets. Both paths used the same C++ book and quote policy.
- The local socket timings include sender pacing, operating system work
  and sequence checks. The archive carries no exchange packet boundaries.
  The test cannot estimate delivery time over a live exchange connection.
  Separate [sequence tests](../../../native/tests/test_moldudp.cpp) and
  [socket tests](../../../native/tests/test_market_feed.cpp) exercise gaps,
  overlapping messages, duplicates and end markers.

## Reproduce the study

Follow the [download and build instructions](../../ITCH.md) with native
version 0.7.0. The benchmark ran from a clean checkout of
[`8e98f75`](https://github.com/kenchengkc/aster-hpo/commit/8e98f750901cb6f7ebe13400659192ffbb6254d9)
on macOS 26.4 with Apple Clang 15.0. The chart command in the guide reads
the six accelerated passes. Each benchmark invocation also runs one
unpaced pass per path per repeat.

| Command options in run order | Input and build | Per-pass measurements |
| --- | --- | --- |
| `--speed 60 --repeats 6` | [Manifest](study/manifest.json) | [Report](study/report.json) |
| `--speed 1 --repeats 1` | [Manifest](original/manifest.json) | [Report](original/report.json) |
| `--speed 1 --repeats 2` | [Manifest](repeat/manifest.json) | [Report](repeat/report.json) |

Use the individual `runs` entries across reports to compute medians.
The archived summaries omit per-symbol price and size fields. The
[benchmark](../../../benchmarks/itch_bench.py) saves the complete summaries
and raw latency arrays locally. The original feed stays outside the repository.
