# BSND attention with a persistent Cube and TLE Vector

This Ascend 910C forward example adapts the FP32 Cube and the TLE attention
implementation from [FlagGems-vllm PR #2077](https://github.com/flagos-ai/FlagGems-vllm/pull/2077).
The Cube processes one 128-row query block per call. It keeps Q in L0A and
overlaps QK, PV and writeback. Each Vector subcore handles 64 rows, prefetches
two 16-row score blocks on the unmasked path and uses VCGMAX and VCGADD for
512-column reductions. Online softmax state and PV accumulation use FP32.

The cores share three GM slots. For slot i the Cube signals scores on i,
the Vector signals probabilities on 3+i and the Cube signals PV on 6+i.
The Vector releases the whole query block on flag 9 before slot numbering
restarts. The masked path handles partial blocks and bottom-right causal
alignment. This configuration targets 24 Cube cores and 48 Vector cores.

## Running the example

Use an Ascend-enabled FlagTree install, PyTorch with torch_npu and the
CANN 9.2.1 compiler environment. Run from this directory. The build looks for
Utils.h in the AscendNPU-IR checkout under third_party/ascend. For a separate
checkout set TLE_CANN_TEMPLATE_INCLUDE to its bishengir/lib/Template/include
directory. Rebuild both bitcode files after source changes and use a fresh
Triton cache when changing bitcode.

```bash
export FLAGTREE_BACKEND=ascend
export TRITON_CACHE_DIR="$(mktemp -d)"
bash build.sh
python3 check.py
python3 benchmark.py
python3 run_inline.py check
python3 run_inline.py benchmark
```

The optional launcher runs a CANN 9.2.1 experiment with an isolated JIT cache.
It temporarily wraps the Ascend lowering function in that process to mark
only the two M1 Vector reductions for inlining. This depends on the compiler's
internal HIVM syntax. Importing attention.py does not install a compiler hook.
The kernel uses a runtime-guarded dot so the adapter classifies the kernel
as mixed Cube/Vector even though the real matrix products live in C++.

## Local results

Ascend 910C, CANN 9.2.1, BF16 Q/K/V and sink, B=1, Hq=Hkv=3, D=128,
Sq=Skv, seed 42. The benchmark follows PR #2077 and reports the median
NPU event time in milliseconds over 30 calls after 10 warmups.
The timed operation includes packing. FIA uses npu_fused_infer_attention_score_v2.
The three FlagGems-vllm columns are separate runs of the PR implementations
on the same device. The tutorial has no FlagGems-vllm runtime dependency.

| Causal | Length | FIA | pure_tle | cann_fp32 | cann_fp16_bm256 | M1 | M1 inline | FIA / inline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No | 16384 | 2.470 | 3.337 | 2.706 | 2.067 | 2.741 | 2.750 | 0.899× |
| No | 32768 | 9.516 | 11.894 | 9.410 | 6.777 | 9.269 | 9.256 | 1.028× |
| No | 57619 | 29.559 | 36.558 | 29.469 | 22.848 | 27.723 | 27.889 | 1.060× |
| Yes | 32768 | 5.033 | 6.675 | 5.856 | 5.328 | 5.226 | 5.249 | 0.959× |
| Yes | 57619 | 15.079 | 19.241 | 16.436 | 13.690 | 14.875 | 14.834 | 1.017× |

FIA and the ratio use the inline run. Both M1 runs had cosine similarity
above 0.99999 and maximum absolute output error at most 0.0078125 against
FIA. The four smaller cases in check.py compare the complete output and
log-sum-exp against a PyTorch FP32 reference, including GQA, non-contiguous
inputs, uneven lengths and optional sinks. The limits are cosine above
0.9999, output absolute error at most 0.015 and LSE error at most 0.005.
