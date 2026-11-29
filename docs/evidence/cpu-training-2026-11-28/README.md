# CPU training for the hedging search

On an Apple M5, moving the hedging loss and gradient calculation into C++ sped up the complete search and audit by **1.98×** with 128 training paths per batch and **3.06×** with 4,096. Against NumPy with reusable working arrays, the speedups were **1.49×** and **1.93×**. The three trainers picked the same settings for each workload and seed.

## Search and audit

| Paths per training batch / evaluation | Original NumPy | NumPy with reused arrays | C++ | C++ speedup over original NumPy (range across seeds) |
| --- | ---: | ---: | ---: | ---: |
| 128 / 2,048 | 0.455 s | 0.379 s | 0.236 s | 1.98× (1.93–2.49×) |
| 4,096 / 32,768 | 8.913 s | 5.791 s | 2.873 s | 3.06× (2.60–3.10×) |

Times are medians across three seeds. To calculate speedup, divide the two times for each seed, then take the median of those three ratios. Timing started before numerical imports and included setup, training, scheduling, SQLite writes, winner selection, the audit, and saving and checking results. With Python startup and exit included, the median C++ speedups over original NumPy were 1.81× and 3.02×.

Each search ran in a fresh process with one worker and one numerical thread. Four candidates received four training runs each. The winner received three independent audit runs. Each training run used 64 epochs and 12 trading intervals. The backend order rotated across seeds, giving each trainer one turn in each position. The 18 searches and audits completed all 342 evaluations. The trainers used matching paths, starting weights, and audit seeds. They called the same Adam optimizer and evaluation code.

All seven financial metrics agreed on matched evaluations at relative tolerance `1e-6` and absolute tolerance `1e-8`. The largest absolute difference between C++ and original NumPy was `8.88e-16` in mean turnover. For mean squared hedging error it was `4.34e-19`. These checks cover numerical agreement in this synthetic market.

## Where the time went

A fresh profile of the original NumPy code at `5acf04f` measured 92.7 ms for one warmed evaluation at width 8, 256 training paths, and 256 epochs. Loss and gradient calculation took 75.6 ms of that time. The forward pass and hedge accounting accounted for 35.6 ms and 5.6 ms of cumulative time across the objective. These calls overlap. [Profile measurements](baseline-profile.json) · [Profile setup](../native-probe-2026-11-04/README.md)

The NumPy comparison preallocates the large arrays and combines some array operations. The C++ version processes up to 32 paths at a time and reuses its working memory throughout training. On this Mac, it calls Apple Accelerate for logarithms, exponentials, and hyperbolic tangents. Linux builds use the C++ standard library, so Linux timings need a separate measurement.

| Paths per batch | Original NumPy | NumPy with reused arrays | C++ |
| ---: | ---: | ---: | ---: |
| 128 | 159.19 µs | 129.23 µs | 44.62 µs |
| 4,096 | 6,380.97 µs | 3,902.15 µs | 1,523.68 µs |

This second table times a single **warmed loss and gradient calculation** at width 8 on fixed prices and weights. It excludes workspace setup, path generation, Adam updates, and scheduling. Each backend ran in all six possible orders across six timed batches. Each entry is the median of the six per-call averages. [Raw samples and gradient checks](steps.json)

## Reproduce the measurements

The timed checkout was clean at commit `c1fca97`. It used Python 3.11.5, NumPy 2.4.1, and a release build of the native package (0.2.0) with Apple Clang 15. The manifests record the machine, build flags, source hashes, installed binary hash, and run order. Use a new output path for each command.

```bash
python -m pip install -e '.[benchmark]'
python -m pip install ./native
python -m benchmarks.cpu_training --output results/cpu-small
python -m benchmarks.cpu_training --batch-paths 4096 --evaluation-paths 32768 --output results/cpu-large
python -m benchmarks.cpu_training_step --output results/cpu-steps.json
```

| Workload | Run settings | Per-seed timings and comparisons | Full records |
| --- | --- | --- | --- |
| Small | [Manifest](small/manifest.json) | [Summary](small/summary.json) | [Compressed JSON](small/records.json.gz) |
| Larger | [Manifest](large/manifest.json) | [Summary](large/summary.json) | [Compressed JSON](large/records.json.gz) |

The timings cover three seeds on one CPU host. The earlier A100 study ran on another machine. A CPU/GPU crossover for this trainer would require running both on the same host. The persistent-worker timing study is pending. [A100 study](../cuda-launch-2026-11-04/README.md) · [Persistent-worker protocol](../../PERSISTENT_BENCHMARK.md)
