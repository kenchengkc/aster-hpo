# Linux CPU isolation and packet timing

**Dedicated Linux results are pending.** This validation used a four-vCPU
Ubuntu 24.04 ARM guest on an Apple M5. The guest exposed scheduler events
and kernel packet timestamps. It exposed no hardware performance monitor.
Cycles, instructions, cache misses and branch misses are null in all 24
thread records.

We used the [two Phase 8 extracts](../itch-adaptive-2027-01-01/README.md)
from January 30, 2020. The file hashes, message counts and policies
matched. Every pass reproduced the Python reference's quotes, order
book and trading policy results.

## Replay without tracing

Each row comes from one paced and one unpaced pass. Each minute and
speed ran in the same order, single messages first, fixed second and
adaptive third. Use these figures to check that the benchmark works.
A single run in a guest cannot establish a policy ranking on a physical
machine.

| New York | Speed | Policy | Paced msg/s | Unpaced msg/s | p99 (µs) | p99.9 (µs) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 09:30 | 1× | Single | 3,769.8 | 997,274 | 703.11 | 4,986.30 |
| 09:30 | 1× | Fixed | 3,769.8 | 2,274,255 | 573.86 | 62,545.26 |
| 09:30 | 1× | Adaptive | 3,769.8 | 2,022,768 | 874.58 | 3,688.63 |
| 09:30 | 60× | Single | 226,184.8 | 927,118 | 30,355.14 | 30,736.90 |
| 09:30 | 60× | Fixed | 226,182.7 | 5,000,574 | 210.03 | 483.61 |
| 09:30 | 60× | Adaptive | 226,182.6 | 3,645,149 | 364.40 | 969.09 |
| 09:31 | 1× | Single | 1,603.0 | 974,256 | 667.65 | 44,204.04 |
| 09:31 | 1× | Fixed | 1,603.0 | 1,133,790 | 118.72 | 1,479.18 |
| 09:31 | 1× | Adaptive | 1,603.0 | 1,017,986 | 251.45 | 25,426.51 |
| 09:31 | 60× | Single | 96,179.0 | 783,824 | 199.04 | 706.26 |
| 09:31 | 60× | Fixed | 96,178.5 | 2,956,638 | 77.48 | 193.65 |
| 09:31 | 60× | Adaptive | 96,178.8 | 1,707,380 | 53.81 | 152.00 |

## Separate diagnostic passes

The traced replay measures per-message latency from scheduled arrival
to book update and quote capture. RX delay measures **per-packet** time
from the kernel's software receive timestamp to the return from
`recvmsg`. The two percentiles describe different populations.

The last two columns count messages at or above the traced p99 whose
latency window overlapped at least one involuntary switch on the named
thread. A message can count in both columns. Ordinary waits for the next
packet do not count as preemptions.

| New York | Speed | Policy | Message p99 (µs) | RX p99 (µs) | Tail messages | Sender overlap | Receiver overlap |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 09:30 | 1× | Single | 544.40 | 237.42 | 2,262 | 86 | 0 |
| 09:30 | 1× | Fixed | 1,388.90 | 650.91 | 2,262 | 88 | 86 |
| 09:30 | 1× | Adaptive | 70,370.62 | 2,301.32 | 2,262 | 976 | 0 |
| 09:30 | 60× | Single | 27,696.44 | 24.77 | 2,262 | 0 | 0 |
| 09:30 | 60× | Fixed | 201.28 | 74.58 | 2,262 | 947 | 0 |
| 09:30 | 60× | Adaptive | 233.15 | 76.32 | 2,262 | 382 | 0 |
| 09:31 | 1× | Single | 318.81 | 168.17 | 962 | 3 | 0 |
| 09:31 | 1× | Fixed | 209.61 | 147.58 | 962 | 0 | 0 |
| 09:31 | 1× | Adaptive | 358.27 | 215.67 | 962 | 0 | 0 |
| 09:31 | 60× | Single | 911.42 | 116.44 | 962 | 203 | 0 |
| 09:31 | 60× | Fixed | 426.37 | 174.59 | 962 | 14 | 0 |
| 09:31 | 60× | Adaptive | 802.96 | 195.53 | 962 | 4 | 0 |

At 09:30 and 60×, 947 of 2,262 slow messages overlapped a sender
preemption with fixed packets. Zero overlapped one with single-message
packets, even though their p99 was much higher. Queueing and pauses
outside the guest can also affect latency.

At recorded speed in the opening minute, adaptive p99 was 0.875 ms
in the plain run and 70.37 ms in the diagnostic run. These were
separate passes. The difference includes any changes in host load
between them. It cannot be attributed to the instrumentation alone.

## Validation conditions

- The benchmark created an isolated cgroup v2 partition for guest CPUs
  2 and 3 and pinned one replay thread to each. Host CPU placement was
  outside the guest's control. The guest returned to CPUs 0–3 after
  each command.
- We discarded an earlier attempt after the guest's wall clock moved
  backward during a read. For this run, we paused guest clock
  synchronization and restored it afterward. Scheduler events and
  replay deadlines shared a monotonic time origin.
- All 12 diagnostic passes had one kernel timestamp per packet and
  complete traces for both threads. We checked percentiles, overlap
  counts and switch durations against the local arrays. Only aggregate
  results are published.

## Repeat the study

The [Linux instructions](../../ITCH.md#trace-linux-udp-replay) describe
the three-round comparison on dedicated hardware. This validation used
`--cpus 2 3 --isolation partition --rounds 1` at
[the measured revision](https://github.com/kenchengkc/aster-hpo/commit/e7985b23f0f73a3f72e5b0836d6d6705ccf8e0b6).

| Minute | Messages | Records |
| --- | ---: | --- |
| 09:30 | 226,180 | [Build and input](open/manifest.json) · [Replay and diagnostics](open/report.json) |
| 09:31 | 96,176 | [Build and input](next/manifest.json) · [Replay and diagnostics](next/report.json) |
