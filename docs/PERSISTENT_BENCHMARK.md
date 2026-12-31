# A100 benchmark for repeated hedging searches

The [December 2026 results](evidence/persistent-2026-12-31/README.md) compare
NumPy, C++ and CUDA on one A100 host. The saved records let you check every
timing and winner locally without renting a GPU.

The [follow-up measurements](evidence/a100-followup-2026-12-31/README.md)
extend the small workload to 20 searches and test eight training batch sizes.
The fastest backend changed between 512 and 513 training paths.

## Run the A100 study

Use one full NVIDIA A100 with at least four available CPU cores. Eight or more
vCPUs leave room for the coordinator and operating system. Choose a CUDA 13
development image with a C++20 compiler, Python 3.11 or 3.12, matching Python
development headers, and venv support.
The timed study took 20 minutes on the December host. Allow extra time for
installation, tests and downloading the records. If you transfer a source
archive, include `docs/evidence/cpu-training-2026-11-28/`. Two validation
tests read the archived CPU results.

From the repository root or extracted source bundle, run these commands on the
GPU host. The launcher writes into a new directory and keeps partial results if a
step fails. Pick a different name for a new attempt.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,benchmark,cuda13]'
python -m pip install ./native
mkdir -p results
nohup bash scripts/run_a100_study.sh results/a100-01 > results/a100-01.log 2>&1 &
```

The launcher checks the installed C++ extension against the source, verifies
the A100 and CUDA runtime, and runs the CPU and GPU tests. A short trial then
exercises both batch sizes and every worker mode with one training epoch. It
writes to `smoke/`. The timed study starts in `study/` after that trial passes.
Closing SSH leaves the launcher running. Follow progress with
`tail -f results/a100-01.log`.

The launcher checks the study summary against the raw records and prints the
comparison in `report.log`. Download both `results/a100-01.tar.gz` and
`results/a100-01.tar.gz.sha256` before releasing the machine. In the download
directory on macOS, verify and extract the archive. From a checkout with the
benchmark dependencies installed, the report command needs the path to the
extracted study.

```bash
shasum -a 256 -c a100-01.tar.gz.sha256
tar -xzf a100-01.tar.gz
python -m benchmarks.persistent_workflow report a100-01/study
```

## What runs on the same host

The launcher uses `python -m benchmarks.persistent_workflow run --include-native`
with a fresh `--output` directory. The full comparison starts 78 independent
coordinator processes. Each performs three searches with separate winner audits.
That gives **234 searches, 234 winner audits, and 4,446 evaluations**. Each search tests
four configurations four times each, then checks the winner on three fresh runs.
Training uses 64 epochs and 12 trading intervals.

| Workload | Training paths | Evaluation paths |
| --- | ---: | ---: |
| Original | 128 | 2,048 |
| Larger | 4,096 | 32,768 |

| Trainer | Direct call | New pool per search and audit pair | Pool shared across three searches and audits |
| --- | ---: | ---: | ---: |
| NumPy | 1 | 1 or 4 | 1 or 4 |
| C++ | 1 | 1 or 4 | 1 or 4 |
| CUDA | 1 | 1 | 1 |

The table shows worker counts. Audits always use one worker. The C++ trainer
computes the loss and gradients in native code and shares the NumPy simulator,
optimizer, and final evaluation. CUDA keeps training and evaluation on the GPU.
The original command without `--include-native` still runs the 48 NumPy and CUDA
sequences (144 searches and audits).

For each workload the study uses three starting seeds (41000, 42000, 43000).
Each seed fixes a candidate pool. The three searches use that seed and the next
two integers to draw new training and evaluation paths. Each one has a separate
SQLite journal. The C++ and CUDA comparisons match the workload, seed, and
worker lifetime. Direct CUDA calls can reuse a GPU context in the same process,
so they provide a separate baseline for the managed workers.

## How to read the results

Every run includes the search, journal writes, winner selection, audit, and
result files. The first run also includes library imports and worker startup.
A new pool closes within each run. A shared pool closes after the third run,
so its shutdown counts toward the sequence total and the average time per run.
The process time also includes interpreter startup and exit.

Each sequence starts without a warmup. Earlier tests can leave compiled kernels
in the disk cache. The report compares runs at the same position with the same
starting seed. For later runs it takes the median of runs two and three within
each sequence, then reports the median across the three independent sequences.

The collector checks all seven financial metrics on matched evaluations with
`rtol=1e-6` and `atol=1e-8`. It checks worker identities, native build hashes,
the CUDA device and library versions, thread limits, fresh journals, and worker
shutdown. Each search keeps its own audit if the winners differ. Missing search
results or mismatched metrics fail the comparison.

The report lists median seconds and the median of the paired timing ratios. For
example, `reused_pool-native-w4 / reused_pool-cuda-w1` above 1 means that CUDA
finished faster than four C++ workers. `fresh_pool-cuda-w1 / reused_pool-cuda-w1`
above 1 means that sharing the GPU worker saved time over creating a new worker
for each search and audit. Use the sequence column to include final shutdown.

Source archives omit Git metadata. Each manifest records per-file hashes so a
downloaded run can be matched to its checkout. [Worker pool guide](WORKER_POOLS.md)
· [Design](superpowers/specs/2026-11-04-persistent-workers-design.md)
