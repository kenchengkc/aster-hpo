# C++ and CUDA across three consecutive hedging searches

Four C++ workers finished the small workload **1.69× faster** than one CUDA
worker when both pools stayed open across searches. On the larger workload
**CUDA was 2.19× faster**. All 13 ways of running the search picked the same
settings in each of the 18 matched cases.

## Total time for three searches and their audits

Each row gives the median elapsed time across three starting seeds. It includes
startup, training, evaluation, SQLite writes, three winner audits and final pool
shutdown. The two columns used 2,048 and 32,768 evaluation paths respectively.

| Trainer and execution mode | 128 paths per training batch | 4,096 paths per training batch |
| --- | ---: | ---: |
| NumPy, 4 shared workers | 1.509 s | 24.764 s |
| C++, 4 new workers per search | 1.472 s | 16.877 s |
| C++, 4 shared workers | **1.159 s** | 16.005 s |
| CUDA, 1 new worker per search | 4.136 s | 9.650 s |
| CUDA, 1 shared worker | 1.904 s | 7.302 s |
| CUDA, direct calls in one Python process | 1.473 s | **6.655 s** |

A new pool serves one search and its audit. A shared pool serves all three
pairs. Each audit uses one worker. Direct CUDA already keeps the GPU context
between calls and had the lowest median GPU time at both sizes. A separate GPU
worker lets the caller isolate CUDA and manage its lifetime through
[WorkerPool](../../WORKER_POOLS.md).

## How much time did reuse save?

For each seed we divided the new pool time by the shared pool time. The table
shows the median of those ratios and the range across seeds. Dividing the
median times above gives slightly different numbers.

| Worker pool | 128 paths | 4,096 paths |
| --- | ---: | ---: |
| CUDA, 1 worker | 2.20× (1.65–3.73×) | 1.33× (1.21–1.38×) |
| C++, 4 workers | 1.29× (1.25–1.30×) | 1.05× (1.02–1.06×) |

The first small search and audit took 1.197 s with a shared CUDA worker.
Subsequent runs took 0.246 s. Four shared C++ workers took 0.501 s and
0.307 s respectively. CUDA had lower latency after startup, but the savings
over the next two searches did not cover the initial cost. The timing of
longer series remains an open question.

## What ran

The [benchmark](../../PERSISTENT_BENCHMARK.md) ran at
[7a7fbf0](https://github.com/kenchengkc/aster-hpo/commit/7a7fbf098712ea1c1549b8d3fc2a3dc0cb979298)
on one NVIDIA A100 PCIe 40 GB and an AMD EPYC 7343. The Linux container could
see 64 logical CPUs and had a CPU quota of 7.68 cores. Each numerical worker
used one thread. The C++ trainer used GCC 13.3 and the standard math library.
The source archive had no Git metadata. Its file hashes matched the checkout.

The host passed 132 tests and skipped two checks for missing optional
dependencies. A separate one-epoch trial exercised all 13 variants at both
sizes before timing. Compiled kernels could remain in the disk cache.

The timed run completed 78 sequences, 234 searches, 234 audits and 4,446
evaluations. Worker identities confirmed reuse across all three searches in
each shared pool. All seven metrics agreed on matched evaluations within
relative tolerance `1e-6` and absolute tolerance `1e-8`. These results cover
three starting seeds on one host and simulated market data.

## Rebuild the report without a GPU

From the repository root, install the benchmark dependencies and check the
[manifest](manifest.json), [compressed records](records.json.gz) and
[summary](summary.json) against their [checksums](SHA256SUMS).

```bash
python -m pip install -e '.[benchmark]'
study=docs/evidence/persistent-2026-12-31
(cd "$study" && shasum -a 256 -c SHA256SUMS)
out=$(mktemp -d)
cp "$study/manifest.json" "$study/summary.json" "$out/"
gzip -dc "$study/records.json.gz" > "$out/records.json"
python -m benchmarks.persistent_workflow report "$out"
```

The command checks the records, recalculates the summary and prints timings
for all 13 variants, including interpreter startup and exit in the process
column.
