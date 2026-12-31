# C++ market replay and hedging

This C++20 library calculates profit and loss, trading costs, and turnover in
64-bit floating point. Use `hedge_pnl` for a batch of price paths or `Ledger`
for one trade at a time. `TrainingWorkspace` computes the training loss and
gradients for the neural hedge. The core Python library runs without a compiler.

```bash
python -m pip install ./native
python -m pytest native/tests/test_python.py -q
```

```python
import numpy as np
from aster_hpo_native import Ledger, hedge_pnl

prices = np.array([[1.0, 1.1, 1.2]])
holdings = np.array([[0.5, 0.5]])
pnl, costs, turnover = hedge_pnl(prices, holdings, cost_rate=0.01)
# P&L 0.089; costs 0.011; turnover 1.1, including opening and liquidation.

ledger = Ledger(initial_price=1.0, cost_rate=0.01)
ledger.update(1.0, 0.5)
ledger.update(1.1, 0.5)
result = ledger.finish(1.2)
```

Inputs must be aligned, C-contiguous NumPy float64 arrays with finite values. Prices
have shape `(paths, intervals + 1)` and holdings `(paths, intervals)`, with at least
one interval. You can pass empty batches and read-only inputs. The library
rejects arrays with the wrong data type or memory layout. Cost rates must be
finite and nonnegative. Holdings can be long or short.

`hedge_pnl` allocates three NumPy-owned output arrays. `hedge_pnl_into` accepts
preallocated writable arrays. Each output needs its own storage, separate from
the inputs and other outputs. Both functions leave the inputs unchanged and
release the Python interpreter lock during the calculation. Wait for the call to
finish before changing any array it uses. If arithmetic overflows, discard the
outputs because the function may have written some rows.

Successful C++ ledger updates allocate no heap memory. Calling the ledger from
Python adds interpreter overhead and creates Python objects for return values. An invalid event
leaves the ledger unchanged. `finish` closes the position and charges the final
trading cost once. Call `reset(initial_price, cost_rate)` before reusing the ledger.

## Limit order book

`replay_orders(events, price_index="tree", order_layout="aos")` matches
limit and market orders in price and arrival order. It returns fills,
expired market quantities, remaining orders and best bid and ask quotes.
C++ callers can use [`OrderBook::on_event`](include/aster/order_book.hpp)
for individual messages.

Set `pool_capacity` to reserve space for a fixed number of resting orders.
For a known range of ticks, use `price_index="dense"` and pass an inclusive
`price_range=(low, high)`. The [order book guide](../docs/ORDER_BOOK.md)
covers partial fills, storage limits and CPU counters.

## Multiple instruments

`replay_instruments(events, instruments=8, workers=4)` reads an instrument ID
followed by the six order fields. Each worker processes its instruments in
input order. The default of zero workers keeps execution on the caller's
thread. See the [replay guide](../docs/INSTRUMENTS.md) for Linux CPU
affinity and the throughput and tail latency benchmark.

## Nasdaq ITCH

`replay_itch(path)` reads a memory-mapped ITCH 5.0 file. On Linux and
macOS, `receive_itch` accepts a MoldUDP64 multicast feed. Supply
`recovery=(host, port)` to request missing messages. Without a server,
the receiver stops at the first gap. Linux callers can set `batch_size=8`
to read up to eight datagrams at once. The default is one.

Both paths return displayed order counts, executions, best prices, quote
arrays and policy results for each symbol. The [ITCH guide](../docs/ITCH.md)
covers sample extraction, multicast setup and the UDP benchmark.

## Quote replay

`replay(quotes, threshold_ticks=1, delay_ns=0, slippage_ticks=0, cost_rate=0.0)`
accepts an aligned, C-contiguous NumPy int64 array. Each row holds a timestamp
in nanoseconds, a bid and an ask in integer ticks. The call accepts read-only
memory maps, releases the interpreter lock and returns event and trade counts,
net profit, costs and turnover. Keep the input unchanged during replay.

The [replay guide](../docs/REPLAY.md) covers the fill rules, an independent
Python reference and the standalone `replay_bench` latency test.

## CPU training

From the repository root, install the benchmark dependencies and the native
package, then run the hedging example with `--backend native`.

```bash
python -m pip install -e '.[benchmark]'
python -m pip install ./native
python -m examples.hedging --backend native --workers 1 --configs 4 --output results/native-hedging
```

The C++ code computes the regularized loss and its derivatives in 64-bit
floating point. The training loop still uses NumPy to generate price paths,
update weights with Adam, and evaluate the trained model.

`TrainingWorkspace(batch_paths, steps, width)` allocates scratch buffers once
and processes up to 32 paths at a time. Its `loss_and_gradient` method takes
the parameter dictionary, the price array, and five keyword arguments. Pass
`strike`, `normalization` for log moneyness, `capital` for the initial hedge,
`cost_rate`, and `regularization`. The returned gradients belong to that call
and remain valid when the workspace processes another batch. The input arrays
must be aligned, C-contiguous float64 and remain stable during the call.

On macOS, the kernel uses Apple's Accelerate library for logarithms, hyperbolic
tangents, and exponentials. Other platforms use the C++ standard library.
`build_info()["training_math"]` reports which implementation was compiled.

## Standalone build

Requires a C++20 compiler and CMake 3.20+. Python is optional.

```bash
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native -j
ctest --test-dir build/native --output-on-failure
```

Add `-DASTER_ENABLE_SANITIZERS=ON` in a separate build to check for memory
errors and undefined behavior. Use a release build for timings and run the
profiler and sanitizers separately. The builds disable fast-math and floating-point
contraction. In Python, `build_info()` reports the compiler, build type, and flags.

The benchmark times the accounting calculation in isolation. The guides describe
what the CPU and GPU timers include. [Native design](../docs/superpowers/specs/2026-11-04-native-performance-design.md) · [CUDA test package](../cuda/README.md)
