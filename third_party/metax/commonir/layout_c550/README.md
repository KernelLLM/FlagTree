# Static TTGIR layout cost for MetaX C550

This research prototype estimates kernel time in microseconds from one layout-annotated TTGIR module. A caller can compare legal layouts for the **same task and launch**. The scorer runs on the host and does not compile or time candidates. It does not change compiler passes.

## Quick start

Use Python 3.10+ from the directory containing `layout_c550`. Scoring, replay and tests use the standard library.

```sh
python -B -m layout_c550.v2 layout_c550/bench/data/COLSUM.ttgir --explain
python -B -m layout_c550.bench
python -B -m unittest discover -s layout_c550/tests -t . -v
```

```python
from pathlib import Path
from layout_c550.v2 import score, explain
from layout_c550.bench import diagnose

ir = Path("layout_c550/bench/data/COLSUM.ttgir").read_text(encoding="utf-8")
print(score(ir))                         # 7608.788258956404 us
print(explain(ir)["features"])           # five inputs plus graph diagnostics
print(diagnose(ir)["windows64"][0])      # two writers covering 32 bytes each
```

Check for `None` before comparing estimates. Unsupported inputs should go through the caller's normal fallback. A tie means the model cannot distinguish the candidates.

## Scope

The caller supplies legal TTGIR and guarantees the device, launch and buffer conditions. The [text parser](v2/parser.py) checks the supported printed forms, SSA expressions, layout and address pattern. It is a subset recognizer, not an MLIR verifier. Runtime pointer values and the grid are unavailable from the text alone.

- MetaX C550, grid 32,768, one 64 × 64 FP32 tile per CTA, four 64-lane warps, one CTA per cluster. Input and output are disjoint, 128-byte aligned, row-major buffers of 512 MiB **each**.
- One load and one store. Copy and add-one have an explicit barrier following the load. Sum with broadcast, stable Softmax and unweighted RMSNorm each have row and column variants. See [the eight inputs](bench/data).
- One blocked encoding with `order=[1,0]`. No masked tails, arbitrary strides, layout conversions, MMA or dynamic shapes. The printed target attribute is preserved from the input fixtures. It cannot identify the physical GPU.

| Layouts | sizePerThread | threadsPerWarp | warpsPerCTA in order |
|---|---|---|---|
| A B C | [1,2] | [16,4] | [4,1], [2,2], [1,4] |
| D E F | [1,2] | [8,8] | [4,1], [2,2], [1,4] |
| G H I | [1,4] | [16,4] | [4,1], [2,2], [1,4] |

## How a graph produces a price

1. [Build a value DAG](v2/graph.py) for one representative CTA. Deduplicate repeated SSA predecessors. Keep barrier ordering separate from value edges. Attach window and partial-reduction maps to operation IDs. Each map groups identical sets of contributing warps and byte counts.
2. [Extract five inputs](v2/model.py). Let `tc` be the column lane count, `v` the contiguous elements per thread. For a 64-byte output window, let `p_w` be warp `w`'s fraction of its bytes. Average `1 − Σ p_w²` across windows to get `D64`. The 64-byte unit is an empirical analysis choice. It does not identify a hardware cache line.
3. Set `e` if any value arithmetic has no reduction ancestor, `u` if a reduction needs only one warp per result, and `z` if such a reduction dominates the store on all value paths. For each reduction, weight its node by `log2(warps per result)` and all other nodes by zero. Sum the longest path weights of the explicit barrier stages and divide by four to obtain `Q`.
4. Apply one formula to the whole kernel using [the frozen profile](v2/profile.json).

```text
m1 = log2(8/tc)             m2 = log2(16/(tc*v))
W  = 2*D64*max(e,z)         U  = 2*D64*u
M  = exp(b1*m1 + b2*m2)     A  = exp(c1*W + c2*U)
T  = T0 * (M*(1+A)/2 + j*Q)
```

The five weights correspond to `lane_gap`, `span_gap`, `shared_work`, `shared_private` and `tree`. `T0` is the measured copy reference under the fixed launch. Each buffer accounts for half the logical traffic. The three reported components are fitted contributions. They do not measure separate hardware intervals. For `COLSUM_C` they are 597.03 + 7011.76 + 0.00 µs. The reference, weights and graph features suffice for inference.

## Reproduce the evaluation

```sh
python -B -m layout_c550.bench --out replay
python -B -m layout_c550.bench --ir layout_c550/bench/data/COLSUM.ttgir --out case_C
python -B -m layout_c550.bench.calibrate
```

Use a fresh output directory for each export. The first command writes a summary, per-case predictions, local reduction diagnostics and window maps. The second exports the operations and byte intervals of one input. Local chain counts and the uncalibrated instruction fields in [the diagnostic profile](bench/profile.json) do not enter the formula. The optional third command needs NumPy and checks the full fit and eight training folds in memory.

[Replay](bench/cases.py) reconstructs 72 inputs from eight TTGIR bodies and [nine layout headers](bench/data/layouts.json). Fixtures use layout C by default. Source locations have been stripped. [Timing rows](bench/data/timings.csv) give two C550 batch medians and expected predictions for regression testing. The measured target is their mean. Only tests read the expected values to check predictions. Scoring never reads this table.

Each [held-out profile](bench/data/folds.json) excludes all nine layouts of one task. The fit minimizes squared log-time error with nonnegative coefficients and a 0.01 squared-weight penalty. COPY_D sets the scale except when Copy is held out, when ADD1_D sets it.

| Evaluation | Cases | MAPE | MAE (µs) | RMSE (µs) | Worst absolute percentage error |
|---|---:|---:|---:|---:|---:|
| Eight task holdouts | 72 | 4.084% | 94.39 | 303.27 | 22.63% |
| Full-fit development replay | 72 | 3.322% | 66.31 | 189.01 | 14.32% |

These samples informed feature design. **No independent blind set was used.** The 4.084% result concerns held-out parameters. The default `score` uses the full fit.

For each task, regret is the fastest measured time retained divided by the best time among all nine layouts, minus one. Ties at the cutoff use the worst possible retention for evaluation. Held-out single-choice regret averaged 3.71% and peaked at 15.72%. The top four contained a fastest candidate in all eight tasks. This is a set metric. Choosing that candidate still requires a tie-breaker or measurements.

Two limitations are reproducible. The full fit gives the same 7608.79 µs for column sum C and column RMSNorm C, whose measurements are 8880.47 and 6792.94 µs. For column sum, the held-out model prefers F over E, while E is faster by 119.32 µs. Neither the microsecond accuracy nor the selection results establish generality beyond this fixture set.
