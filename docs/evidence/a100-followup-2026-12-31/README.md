# When to use C++ or CUDA for a hedging search

The fastest backend changed with the number of searches and the training
batch size. This follow-up used the same A100 PCIe 40 GB and AMD EPYC 7343
host as the [three-search study](../persistent-2026-12-31/README.md).
The workload uses simulated prices and 64 training epochs. These measurements
cover one machine and three starting seeds per experiment.

## Twenty small searches

Each sequence used 128 training paths per batch and 2,048 evaluation paths.
Every search included an independent audit. Times are medians in seconds
across three seeds. Later runs use the median of runs 2 through 20 within
each sequence. Totals include startup and shutdown.

| Execution | First search | Later search | All 20 |
| --- | ---: | ---: | ---: |
| NumPy, direct | 0.980 | 0.878 | 17.832 |
| NumPy, 4 shared workers | 0.630 | 0.420 | 8.650 |
| C++, 4 shared workers | 0.509 | 0.313 | 6.599 |
| CUDA, 1 shared worker | 1.153 | 0.232 | 5.895 |
| CUDA, direct | 1.046 | 0.204 | 4.998 |

Four shared C++ workers finished the earlier three-search sequence faster
than one shared CUDA worker. Over 20 searches the CUDA worker finished first
on all three seeds. The median of the three C++ to CUDA time ratios was
1.12×, with a range of 1.02× to 1.14×. Direct CUDA calls kept the context
in the caller and had the lowest median total. This comparison leaves the
exact break-even sequence length open.

The five execution modes agreed on all 60 winners. The 300 searches and
audits completed 5,700 evaluations. This series used the same starting seeds
as the earlier study, so the first three searches repeat those inputs.

## Training batch sizes

Here each sequence ran three searches and audits, with 8,192 evaluation paths
throughout. The table shows median total seconds. This experiment used new
starting seeds 51000, 52000 and 53000. It is separate from the 20-search
experiment.

| Training paths | C++, 4 shared workers | CUDA, direct | CUDA, 1 shared worker |
| ---: | ---: | ---: | ---: |
| 128 | 1.895 | 1.482 | 1.924 |
| 256 | 2.454 | 1.500 | 2.036 |
| 512 | 3.336 | 1.652 | 2.235 |
| 513 | 3.448 | 5.227 | 5.816 |
| 768 | 4.394 | 5.328 | 5.850 |
| 1,024 | 5.476 | 5.395 | 6.128 |
| 2,048 | 9.014 | 5.821 | 6.347 |
| 4,096 | 16.487 | 6.523 | 6.722 |

At 512 paths the [CUDA trainer](../../../benchmarks/hedging_cuda.py) can
combine several operations into a single GPU kernel. At 513 it switches to
a different implementation. Direct CUDA time rose from 1.652 s to 5.227 s.
This boundary matters for a scheduler that estimates cost from batch size.
A single rule that always picks CUDA above some threshold would miss the
change. A future scheduler should also account for worker lifetime and
should be tested on new inputs.

The three modes agreed on all 72 winners. The 216 searches and audits
completed 4,104 evaluations. In both experiments, all seven financial metrics
agreed on matched evaluations within relative tolerance `1e-6` and absolute
tolerance `1e-8`.

## Verify or rerun

The [series manifest](series/manifest.json) and [batch sweep manifest](sweep/manifest.json)
include file hashes, GPU identity and the native build. Both experiments used
the same native trainer as the original study. To check the compressed records
and regenerate the reports without a GPU, run the following from the repository
root.

```bash
python -m pip install -e '.[benchmark]'
archive=docs/evidence/a100-followup-2026-12-31
(cd "$archive" && shasum -a 256 -c SHA256SUMS)
for experiment in series sweep; do
  out=$(mktemp -d)
  cp "$archive/$experiment/manifest.json" "$archive/$experiment/summary.json" "$out/"
  gzip -dc "$archive/$experiment/records.json.gz" > "$out/records.json"
  python -m benchmarks.persistent_workflow report "$out"
done
```

For new measurements, use the [A100 setup](../../PERSISTENT_BENCHMARK.md#run-the-a100-study)
and run each command with a new destination. Add `--smoke` for a one-epoch
validation before the timed run.

```bash
python -m benchmarks.persistent_workflow run --long-series --output results/series
python -m benchmarks.persistent_workflow run --batch-sweep --output results/sweep
```
