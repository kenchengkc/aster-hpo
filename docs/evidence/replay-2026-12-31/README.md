# Quote replay latency on an Apple M5

A single loop had lower 99th-percentile latency than a producer thread feeding
a consumer thread at every tested rate. At one million quotes per second,
grouping 32 quotes at each arrival raised the inline 99th percentile from
125 ns to 1,042 ns.

| Offered quotes/s | Arrival pattern | Inline p99 | Two threads p99 |
| ---: | --- | ---: | ---: |
| 1 million | Steady | 125 ns | 333 ns |
| 1 million | Bursts of 32 | 1,042 ns | 3,625 ns |
| 5 million | Steady | 75 ns | 284 ns |
| 5 million | Bursts of 32 | 942 ns | 3,542 ns |
| 50 million | Steady | 0.827 ms | 8.463 ms |
| 50 million | Bursts of 32 | 0.834 ms | 8.848 ms |

Each cell is the median of five separate p99 measurements. Latency starts at
scheduled arrival. At 50 million steady quotes per second, both approaches
fell behind. The inline loop processed 35.3 million quotes per second and
the queue handled 9.6 million, including the time to drain the backlog.
Each case processed all 100,000 quotes and recorded 42,542 trades.

The timer advanced in roughly 42 ns steps, and some readings were zero.
No timer overhead was subtracted. Scheduling noise affected the tails. For
example, the two-thread steady p99 at 5 million quotes per second ranged from
200 ns to 15,150 ns. These short local runs cover a synthetic stream in memory
without network or exchange latency.

## Reproduce

Build the [standalone benchmark](../../REPLAY.md#measure-latency-under-load)
in Release mode. The [15 run reports](runs.json) include compiler flags, timer
samples summarized as percentiles, observed queue depths and the financial
results. They appear in the same order as this loop.

```bash
for repeat in 1 2 3 4 5; do
  for rate in 1000000 5000000 50000000; do
    build/native/replay_bench --events 100000 --rate "$rate" --burst 32 \
      --capacity 1024 --seed 17 --output "results/replay-loads/$rate-$repeat"
  done
done
```
