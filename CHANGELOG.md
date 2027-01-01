# Changelog

## Unreleased

- [Trace Linux UDP replay](docs/ITCH.md#trace-linux-udp-replay) on isolated
  CPUs. A separate pass records kernel receive timestamps, scheduler
  switches and hardware counters for the sender and receiver.

- Add [adaptive packet grouping](docs/ITCH.md#compare-adaptive-and-fixed-packet-grouping)
  to the C++ replay benchmark. Compare throughput and latency against
  fixed batches and single-message packets at recorded speed and 60×.

- Tune [MoldUDP64 packet size and delay](docs/ITCH.md#tune-the-number-of-messages-per-packet)
  with a persistent Aster study. Each message keeps its original deadline.
  The selected policy runs on a separate minute of Nasdaq data.

- Add [batched UDP reception](docs/ITCH.md#when-to-batch) on Linux and
  optional MoldUDP64 gap recovery on Linux and macOS. The benchmark
  compares single and batched reads on the same Nasdaq messages and
  measures packet loss separately from recovery.

- Read [Nasdaq ITCH 5.0](docs/ITCH.md) from memory-mapped files or UDP
  multicast. The receiver detects sequence gaps and skips duplicate messages.
  The benchmark checks displayed orders and quotes against a Python reference
  and measures throughput and tail latency on a historical opening minute.

- Replay [several instruments](docs/INSTRUMENTS.md) inline or with a
  lock-free queue per worker. Linux callers can pin each thread to a CPU.
  The benchmark measures throughput and latency from scheduled arrival.

- Add a [C++ limit order book](docs/ORDER_BOOK.md) with partial fills,
  cancellations and order changes. The replay benchmark compares a tree,
  sorted vector and dense price ladder with two order layouts and optional
  preallocated pools. It records setup time, throughput, latency and CPU
  counters where available.

- Add [C++ quote replay](docs/REPLAY.md) to the optional native package,
  with a Python reference, an Aster search example and latency measurements
  for steady traffic and bursts.

- Add `aster_hpo.selection.paired_search` for a fixed number of simulation
  calls. It scores paired pilot losses and compares finalists on new runs.
  The [five-method study](docs/MATCHED.md) includes cases where it loses.

- Add dependency-free `WorkerPool` reuse across `Study.optimize` and `audit`, with
  unique run tokens, fresh callable binding, fixed thread limits, bounded cleanup,
  and the existing timeout/cancellation/retry behavior. CPU and GPU objectives use
  the same owned spawn processes.
- Measure [repeated searches](docs/PERSISTENT_BENCHMARK.md) with C++, CUDA
  and NumPy on one A100 host, including worker startup and shutdown.

- Fuse CUDA finite checks, norm/clipping and Adam into one launch per epoch. Small
  training shapes use four kernels for forward, accounting/error, gradients/loss,
  and optimizer; larger shapes retain CuPy gradients. Preserve `cuda_eager` as the
  original reference and add opt-in contemporaneous 42-campaign comparisons.
- Profile 96.7% fewer kernel executions in the small objective. Complete small
  search-plus-audit workflows improve 4.96× over previous CUDA; larger workflows
  improve 1.46×. Four-worker CPU remains faster on the small workload. All paired
  financial checks pass. [Launch and workflow evidence](docs/evidence/cuda-launch-2026-11-04/README.md).
- Integrate optional resident CUDA simulation, explicit neural-hedging gradients,
  Adam, and evaluation with the regular HPO objective; share the existing accounting
  kernel across NVCC and CuPy. Add explicit backend selection and CUDA-aware resume
  identity while keeping NumPy as the default and the core dependency-free.
- Record 30 fresh search-plus-audit campaigns on the A100. The larger full-budget
  workflow runs 3.38× faster than one NumPy worker and 1.58× faster than four;
  the original small workload remains faster on CPU. All paired winners agree and
  matched losses pass the fixed numerical check. [Workflow evidence](docs/evidence/cuda-workflow-2026-11-04/README.md).
- Add resident CUDA accounting sessions with K retained outputs, reload/lifecycle
  checks, requested-copy counters, and bulk all-output readback.
- Benchmark equal-work GPU paths across 36 fresh processes. The 65,536-path/K32
  setting records a 5.97× median paired session speedup, including initial upload
  and all output downloads with reusable capacity. [Results and scope](docs/evidence/cuda-resident-2026-11-04/README.md).
- Extend correctness to 117 cases and verify resident execution with Compute
  Sanitizer, preserving original modes and historical evidence.

- Add optional C++20 batch hedge accounting and a streaming ledger, with finite-input,
  overflow, overlap, and closed-state checks and opening/liquidation transaction costs.
- Add an independently installable NumPy companion with strict array validation,
  caller-owned output buffers, and native build metadata.
- Add separate prepared/checked native, Python API, and complete-objective measurement
  tools, preserving timer-resolution zeros and unavailable derived rates.
- Prepare an A100 CUDA correctness/benchmark runner with reusable buffers, CPU-reference
  comparisons, completed device/host timings, and explicit Compute Sanitizer status.
  An A100 run passed 98 correctness cases and Compute Sanitizer memcheck; raw
  [validation and timing records](docs/evidence/a100-2026-11-04/README.md) are archived.
  Native Linux ASan/UBSan and 35 Linux companion API tests also passed.
- Configure native Release and Linux sanitizer CI; keep the core dependency-free.

## 0.3.0 — Resource budgets and cancellation

- Add `RunBudget` and thread-safe `CancellationToken` controls on `Study.optimize`.
- Enforce per-invocation attempt admission caps, wall deadlines, and per-dispatch
  evaluation timeouts; retain incomplete trials for resume after deliberate stopping.
- Replace process-pool execution with owned spawn workers, isolated communication
  channels, parent I/O threads, and bounded termination/kill cleanup.
- Retry only the affected worker's unfinished replication after worker death.
- Record session limits, backend, outcome, and attempts. Cancelled work remains in
  cost records but does not consume infrastructure retries. Timeouts fail a trial
  without fabricating an observation or loss.
- Preserve late results from pruned work after the final surviving trial completes.
- Keep unlimited one-worker local callables supported; timed/cancellable calls use
  a managed process and require a picklable objective.
- Add a budget/resume demonstration and fault tests for worker cleanup and recovery.
  The archived v0.2 performance study is unchanged and does not benchmark this executor.

## 0.2.0 — Recoverable runtime and reproducible research

- Reconsider eligible matched-prefix comparisons when late peers arrive; retain costs
  of already dispatched work after pruning.
- Add SQLite journals, compatible resume, bounded worker-pool retries, native thread
  controls, and worker/attempt telemetry.
- Make locked-winner audits resumable in a disjoint seed namespace.
- Add stopping-ASHA with a pinned Ray decision-compatibility test.
- Add noisy diagnostic suites and a NumPy neural-hedging workload with transaction costs.
- Add frozen protocols, repeated-seed paired analysis, independent audits, fixed-workload
  scaling, and figures regenerated from raw artifacts.
- Protect interruption cleanup from speculative coordinator state and preserve exhausted
  trials in the recovery queue. Record the thread-control dependency for resume checks.
- Qualify zero-variance paired comparisons as degenerate, without an inferential bound.
  This correction was applied after the archived study; its original analysis is retained.
- Include repository evidence for 52.3% fewer replications and a 1.43× median paired
  search speedup on one four-worker synthetic-market study, with observed winner agreement
  in 20/20 runs. See [scope and limitations](docs/RESULTS.md).

## 0.1.0 — Initial research prototype

- Added frozen random configuration pools and deterministic replication seeds.
- Added local process parallelism, full-budget search, and heuristic paired pruning.
- Added isolated audit evaluation and atomic JSON result export.
- Added a synthetic example, tests, CI, and contributor documentation.
