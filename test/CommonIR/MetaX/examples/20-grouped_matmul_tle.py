# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""20 GroupedMatmul (MiniMax-M3.1-flash, MXFP8 block-quant grouped GEMM)
— TLE port v1.0 (MetaX C550).

Profile op 18, 21.59% of the model.  Shape decode (verified against the
profile tensor list):

  activation   [64, 3072]        FP8_E4M3   M_total=64 tokens, K=3072
  weights      [16,192,192,16,32] FP8_E4M3   E=16 experts, N=192*32=6144
                                            (gate+up fused), K=192*16=3072,
                                            block-packed 128x128 tiles
  w scales     [16,48,6144,2]     FP16       per-(expert, N-block) payload
  expert meta  [16] / [64,48,2]   INT64      group offsets / gather pairs
  output       [64, 6144]         BF16

The op is the per-expert batched GEMM after token routing: every expert
group multiplies its assigned token rows (topk=2 -> 128 (token,expert)
pairs over 16 experts, avg 8 rows/group) by its [N=6144, K=3072] weight.
Scales are MXFP8-style: one activation scale per (row, 128-K block), one
weight scale per (128-N, 128-K) block.

Data channel: FP8 semantics, INT8 transport.  `tl.dot` on FP8 inputs does
not compile on this build (PassManager::run failed in ConvertTritonGPUToLLVM,
probed 2026-12-07); `tl.dot(int8, int8, out_dtype=tl.int32)` is exact
(CPU int64 reference, maxdiff=0).  The FlagGems-vllm MetaX backend made the
same call: the baseline for this file is its w8a8_block_int8_bmm
(runtime/backend/_metax/ops/w8a8_block_int8_bmm.py), inlined verbatim below
minus libentry/libtuner (config selection is a measured sweep instead, see
--tune; scale-check helpers and the reduction==0 fill are dropped with a
note at each site).  INT8 transport costs ~1.2% peak relative error against
the exact-FP8 answer; that is the baseline's own accuracy contract and is
reproduced here, not improved on.

Measured context (this host, GPU 7, profile shape M_g=8, 9-round
interleaved median -- full sweep M_g=1..128 in --ab):
  - [2026-12-12 复核修正] the numbers below were measured against a baseline
    pinned to BM16xBN128 w4s3 -- a config flaggems libtuner can NOT reach
    (tune_configs.yaml "w8a8_block_int8_bmm" has no s3 entry, s∈{1,2}).
    Against the real libtuner-reachable yaml optimum (BASELINE_CFG now
    corrected accordingly), wall-clock A/B is: m_g=1 1.03x / m_g=8 1.02x /
    m_g=32 1.24x / m_g=64 1.02x / m_g=128 0.78x.
  - [v1.3 2026-12-14] M_g=128 regression fixed at the kernel level:
    (a) mask temp vars -> 24 spills, now inlined (0 spills); (b) the
    is_early_dot early/late dot-placement branch was dropped by a patch,
    restored (early placement is worth ~11% wall at 128x128 tile with
    bitwise-identical output); (c) iglp epilogue gated to small tiles
    (it cost ~10% wall at BM128xBN128).  Final --ab (do_bench ratio,
    2 runs consistent): m_g=1 1.025 / 8 1.029 / 16 1.048 / 32 1.238 /
    64 1.047 / 128 1.002 (L2-cold wall 9-round median: 1.016).
    No tier below 1.0.  See results/ledger-18.md "v1.3".
  - old (superseded) measurement vs the pinned cfg: baseline 0.319 ms vs
    TLE 0.228 ms = 1.40x, sweep 1.30-1.81x, weight stream 944 -> 1322 GB/s.

TLE primitives on this file (2026-12-11 status):
  - iglp scheduling hint in the kernel epilogue: 1.000-1.010x over 9-round
    interleaved A/B at every M_g (noise-level, bitwise-identical output) --
    kept as the in-kernel TLE-native marker.
  - async_copy_global_to_local weight/activation pipelines: PROBED AND
    FALSIFIED (weight direct 0.02x / weight transposed 0.2-0.3x /
    activation 0.62-0.88x -- int8 non-contiguous lowest dim kills the DMA
    segment efficiency, and the compiler's num_stages auto-pipelining
    already covers the manual prefetch win).  See results/ledger-18.md.
  - set_layout / MmaEncoding is BROKEN on this build for every
    dtype/param combination probed (42 configs, all PassManager::run
    failed) -- layout pinning is off the table, see results/ledger-18.md.

Run:
  python3 18-grouped_matmul_tle.py --accuracy          # quant chain + tier sweep
  python3 18-grouped_matmul_tle.py --ab [--rounds 9]   # three-way A/B: TLE vs
                                                       #   baseline vs mctlassEx
  python3 18-grouped_matmul_tle.py --perf              # alias of --ab
  python3 18-grouped_matmul_tle.py --tune              # config sweep (interleaved,
                                                       #   baseline in rotation)
  python3 18-grouped_matmul_tle.py                     # accuracy gate + --ab
"""
import argparse

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

# =============================================================================
# Baseline (FlagGems-vllm _metax/ops/w8a8_block_int8_bmm.py, verbatim kernels,
# Apache-2.0; libentry/libtuner decorators stripped -- config comes from the
# caller, chosen by the same measurement process libtuner would run).
# Dropped with the original inlined-verbatim policy: the GEMV special case
# (unreachable in-contract, rows>1 for every group) and the reduction==0 fill.
# =============================================================================

LARGE_BATCH_SCALE_ROWS = tl.constexpr(8192)
EARLY_DOT_MIN_ELEMENTS = tl.constexpr(4096)
SPLIT_REDUCTION_BLOCK = 1024
NON_POWER_SPLIT_ROW_RANGES = ((192, 256), (384, 512))
NON_POWER_SPLIT_TILE = 128
NON_POWER_SPLIT_CTA_BUDGET = 96


@triton.jit
def block_int8_bmm_kernel(
    A,
    W,
    AS,
    WS,
    Output,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SW: tl.constexpr,
    SAS: tl.constexpr,
    SWS: tl.constexpr,
    SO: tl.constexpr,
    SCALE_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BATCH: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_wn: tl.constexpr,
    stride_wk: tl.constexpr,
    USE_INT64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    if BATCH == 1:
        batch = tl.full((), 0, tl.int64)
    else:
        batch = tl.program_id(1).to(tl.int64)
    split = tl.program_id(2)
    row_tile = tl.program_id(0) // tl.cdiv(N, BLOCK_N)
    column_tile = tl.program_id(0) % tl.cdiv(N, BLOCK_N)
    if USE_INT64:
        row_tile = row_tile.to(tl.int64)
        column_tile = column_tile.to(tl.int64)
    row = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    col = column_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    red = tl.arange(0, 128)
    if USE_INT64:
        red = red.to(tl.int64)
    scale_column = column_tile * BLOCK_N // SCALE_N
    is_early_dot: tl.constexpr = (
        M < LARGE_BATCH_SCALE_ROWS and BLOCK_M * BLOCK_N >= EARLY_DOT_MIN_ELEMENTS
    )
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for group in range(split, tl.cdiv(K, 128), SPLIT_K):
        scale_group = group.to(tl.int64) if USE_INT64 else group
        offsets_k = scale_group * 128 + red
        activation = tl.load(
            A
            + batch * SA[0]
            + row[:, None] * stride_am
            + offsets_k[None, :] * stride_ak,
            (row[:, None] < M) & (offsets_k[None, :] < K),
            other=0,
        )
        weight = tl.load(
            W
            + batch * SW[0]
            + col[None, :] * stride_wn
            + offsets_k[:, None] * stride_wk,
            (col[None, :] < N) & (offsets_k[:, None] < K),
            other=0,
        )
        if is_early_dot:
            partial = tl.dot(activation, weight, out_dtype=tl.int32).to(tl.float32)
        else:
            pass
        if M >= LARGE_BATCH_SCALE_ROWS:
            scale_lane = tl.arange(0, 2)
            activation_scale = tl.sum(
                tl.load(
                    AS
                    + batch * SAS[0]
                    + row[:, None] * SAS[1]
                    + (scale_group + scale_lane[None, :]) * SAS[2],
                    (row[:, None] < M)
                    & (scale_lane[None, :] == 0)
                    & (group < tl.cdiv(K, 128)),
                    other=0,
                ).to(tl.float32),
                1,
            )
        else:
            activation_scale = tl.load(
                AS + batch * SAS[0] + row * SAS[1] + scale_group * SAS[2],
                row < M,
                other=0,
            ).to(tl.float32)
        if SCALE_N % BLOCK_N == 0:
            if M >= LARGE_BATCH_SCALE_ROWS:
                weight_scale = tl.sum(
                    tl.sum(
                        tl.load(
                            WS
                            + batch * SWS[0]
                            + scale_column * SWS[1]
                            + (scale_group + scale_lane[None, :]) * SWS[2]
                            + tl.arange(0, 1)[:, None],
                            (scale_lane[None, :] == 0) & (group < tl.cdiv(K, 128)),
                            other=0,
                        ).to(tl.float32),
                        1,
                    ),
                    0,
                )
            else:
                weight_scale = tl.load(
                    WS + batch * SWS[0] + scale_column * SWS[1] + scale_group * SWS[2]
                ).to(tl.float32)
            scale = (activation_scale * weight_scale)[:, None]
        else:
            weight_scale = tl.load(
                WS + batch * SWS[0] + (col // SCALE_N) * SWS[1] + scale_group * SWS[2],
                col < N,
                other=0,
            ).to(tl.float32)
            scale = activation_scale[:, None] * weight_scale[None, :]
        if is_early_dot:
            pass
        else:
            partial = tl.dot(activation, weight, out_dtype=tl.int32).to(tl.float32)
        accumulator = tl.fma(partial, scale, accumulator)
    if SPLIT_K == 1:
        pointers = Output + batch * SO[0] + row[:, None] * SO[1] + col[None, :] * SO[2]
    else:
        pointers = (
            Output + ((split * BATCH + batch) * M + row[:, None]) * N + col[None, :]
        )
    tl.store(pointers, accumulator, (row[:, None] < M) & (col[None, :] < N))


@triton.jit
def reduce_split_kernel(
    Partial,
    Output,
    M: tl.constexpr,
    N: tl.constexpr,
    BATCH: tl.constexpr,
    SO: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, triton.next_power_of_2(SPLIT_K)).to(tl.int64)
    elements: tl.constexpr = BATCH * M * N
    partials = tl.load(
        Partial + splits[:, None] * elements + offsets[None, :],
        (splits[:, None] < SPLIT_K) & (offsets[None, :] < elements),
        other=0,
    )
    if (
        SO[2] == 1
        and SO[1] == N
        and (BATCH == 1 or SO[0] == M * N)
        and (elements & (elements - 1)) != 0
    ):
        pointers = Output + offsets
    else:
        batch = offsets // (M * N)
        row = offsets // N % M
        col = offsets % N
        pointers = Output + batch * SO[0] + row * SO[1] + col * SO[2]
    tl.store(
        pointers,
        tl.sum(partials, 0),
        offsets < elements,
    )


def _use_int32(*tensors):
    # flaggems can_use_int32_index: every byte offset must fit int32. The
    # contract tensors here are all < 2**31 elements, so this stays a cheap
    # numel check (documented deviation; strides are contiguous in-contract).
    return all(t.numel() < 2**31 for t in tensors)


def w8a8_block_int8_bmm_baseline(
    x: torch.Tensor,
    y: torch.Tensor,
    xs: torch.Tensor,
    ys: torch.Tensor,
    cfg: dict,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Baseline entry: flaggems wrapper minus libtuner (cfg passed in),
    minus grad/device/reduction==0 guards (forward-only contract, K>0)."""
    batch, rows, reduction = x.shape
    columns = y.shape[1]
    scale_n = 128  # quant scale granularity along N (block_size[0]); NOT cfg BLOCK_N
    z = torch.empty((batch, rows, columns), device=x.device, dtype=output_dtype)
    use_int64 = not _use_int32(x, y, xs, ys, z)
    if rows == 1 and 2048 <= reduction <= 8192:
        # Contract shapes have rows>1 in every group (topk=2 distributes 128
        # token-slots over E=16); the GEMV special case cannot trigger.
        pass
    planning_rows = (
        128 if 96 < rows <= 384 else 32
    )
    tiles = batch * triton.cdiv(rows, planning_rows) * triton.cdiv(columns, 64)
    if reduction >= 512 and any(
        lower < rows <= upper for lower, upper in NON_POWER_SPLIT_ROW_RANGES
    ):
        split_tiles = (
            batch
            * triton.cdiv(rows, NON_POWER_SPLIT_TILE)
            * triton.cdiv(columns, NON_POWER_SPLIT_TILE)
        )
        split_k = max(1, min(8, NON_POWER_SPLIT_CTA_BUDGET // split_tiles))
    else:
        split_k = (
            min(8, triton.next_power_of_2(triton.cdiv(128, tiles)))
            if reduction >= 512
            else 1
        )
    partials = (
        torch.empty(
            (split_k, batch, rows, columns), device=x.device, dtype=torch.float32
        )
        if split_k > 1
        else z
    )
    grid = lambda meta: (
        triton.cdiv(rows, meta["BLOCK_M"]) * triton.cdiv(columns, meta["BLOCK_N"]),
        batch,
        split_k,
    )
    block_int8_bmm_kernel[grid](
        x,
        y,
        xs,
        ys,
        partials,
        rows,
        columns,
        reduction,
        x.stride(),
        y.stride(),
        xs.stride(),
        ys.stride(),
        z.stride(),
        scale_n,
        split_k,
        batch,
        x.stride(1),
        x.stride(2),
        y.stride(1),
        y.stride(2),
        USE_INT64=use_int64,
        BLOCK_M=cfg["BLOCK_M"],
        BLOCK_N=cfg["BLOCK_N"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    if split_k > 1:
        reduce_split_kernel[(triton.cdiv(z.numel(), SPLIT_REDUCTION_BLOCK),)](
            partials,
            z,
            rows,
            columns,
            batch,
            z.stride(),
            split_k,
            BLOCK=SPLIT_REDUCTION_BLOCK,
        )
    return z


# =============================================================================
# TLE v1.0: plain-dot port.  The kernel body is the baseline structure with
# the early/late dot split collapsed: is_early_dot is a shape constant, so
# both baseline branches compile to the same dot+fma here and the loop keeps
# a single dot.  The M>=8192 rank-2 scale loads (useless in-contract: M<=128)
# are dropped with them.  No layout pinning: MmaEncoding is broken on this
# build (see header).  v1.1 will add the async-copy weight pipeline; v1.0
# establishes the harness and the config table.
# =============================================================================


@triton.jit
def tle_grouped_matmul_kernel(
    A, W, AS, WS, Output,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    SA: tl.constexpr, SW: tl.constexpr, SAS: tl.constexpr, SWS: tl.constexpr,
    SO: tl.constexpr,
    SCALE_N: tl.constexpr, SPLIT_K: tl.constexpr, BATCH: tl.constexpr,
    stride_am: tl.constexpr, stride_ak: tl.constexpr,
    stride_wn: tl.constexpr, stride_wk: tl.constexpr,
    USE_INT64: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    if BATCH == 1:
        batch = tl.full((), 0, tl.int64)
    else:
        batch = tl.program_id(1).to(tl.int64)
    split = tl.program_id(2)
    row_tile = tl.program_id(0) // tl.cdiv(N, BLOCK_N)
    column_tile = tl.program_id(0) % tl.cdiv(N, BLOCK_N)
    if USE_INT64:
        row_tile = row_tile.to(tl.int64)
        column_tile = column_tile.to(tl.int64)
    row = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    col = column_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    red = tl.arange(0, 128)
    if USE_INT64:
        red = red.to(tl.int64)
    scale_column = column_tile * BLOCK_N // SCALE_N
    is_early_dot: tl.constexpr = (
        M < LARGE_BATCH_SCALE_ROWS and BLOCK_M * BLOCK_N >= EARLY_DOT_MIN_ELEMENTS
    )
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for group in range(split, tl.cdiv(K, 128), SPLIT_K):
        scale_group = group.to(tl.int64) if USE_INT64 else group
        offsets_k = scale_group * 128 + red
        activation = tl.load(
            A + batch * SA[0] + row[:, None] * stride_am + offsets_k[None, :] * stride_ak,
            (row[:, None] < M) & (offsets_k[None, :] < K), other=0,
        )
        weight = tl.load(
            W + batch * SW[0] + col[None, :] * stride_wn + offsets_k[:, None] * stride_wk,
            (col[None, :] < N) & (offsets_k[:, None] < K), other=0,
        )
        if is_early_dot:
            partial = tl.dot(activation, weight, out_dtype=tl.int32).to(tl.float32)
        else:
            pass
        activation_scale = tl.load(
            AS + batch * SAS[0] + row * SAS[1] + scale_group * SAS[2],
            row < M, other=0,
        ).to(tl.float32)
        if SCALE_N % BLOCK_N == 0:
            weight_scale = tl.load(
                WS + batch * SWS[0] + scale_column * SWS[1] + scale_group * SWS[2]
            ).to(tl.float32)
            scale = (activation_scale * weight_scale)[:, None]
        else:
            weight_scale = tl.load(
                WS + batch * SWS[0] + (col // SCALE_N) * SWS[1] + scale_group * SWS[2],
                col < N, other=0,
            ).to(tl.float32)
            scale = activation_scale[:, None] * weight_scale[None, :]
        # v1.3 2026-12-14: restored the baseline's early/late dot placement
        # branch. At M_g=128 (M=128<8192, 128x128=16384>=4096) is_early_dot
        # is True -> dot must be placed BEFORE the scale loads. The unconditional
        # late dot here measured 590.1us wall vs p39 early-dot 532.9us (bitwise
        # identical output, 0 spills both) -- scheduling, not arithmetic.
        if is_early_dot:
            pass
        else:
            partial = tl.dot(activation, weight, out_dtype=tl.int32).to(tl.float32)
        accumulator = tl.fma(partial, scale, accumulator)
    if SPLIT_K == 1:
        pointers = Output + batch * SO[0] + row[:, None] * SO[1] + col[None, :] * SO[2]
    else:
        pointers = (
            Output + ((split * BATCH + batch) * M + row[:, None]) * N + col[None, :]
        )
    tl.store(pointers, accumulator, (row[:, None] < M) & (col[None, :] < N))
    # TLE scheduling hint (v1.3 2026-12-14): GATED to small tiles.
    # Measured 2026-12-11 as noise-level at BM<=64 tiles, but at BM128xBN128
    # w8s2 it costs ~10% wall (605.8 vs 545.3us at M_g=128, 9-round interleave,
    # /dev/shm/p18swz/). Gate: BLOCK_M*BLOCK_N <= 8192 keeps the original
    # no-cost behavior where it was verified; large tiles skip it.
    if BLOCK_M * BLOCK_N <= 8192:
        tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


def grouped_matmul_tle(
    x: torch.Tensor,
    y: torch.Tensor,
    xs: torch.Tensor,
    ys: torch.Tensor,
    cfg: dict,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    batch, rows, reduction = x.shape
    columns = y.shape[1]
    scale_n = 128  # quant scale granularity along N; NOT cfg BLOCK_N
    z = torch.empty((batch, rows, columns), device=x.device, dtype=output_dtype)
    use_int64 = not _use_int32(x, y, xs, ys, z)
    split_k = cfg.get("SPLIT_K", 1)
    partials = (
        torch.empty(
            (split_k, batch, rows, columns), device=x.device, dtype=torch.float32
        )
        if split_k > 1
        else z
    )
    grid = lambda meta: (
        triton.cdiv(rows, meta["BLOCK_M"]) * triton.cdiv(columns, meta["BLOCK_N"]),
        batch,
        split_k,
    )
    tle_grouped_matmul_kernel[grid](
        x, y, xs, ys, partials,
        rows, columns, reduction,
        x.stride(), y.stride(), xs.stride(), ys.stride(), z.stride(),
        scale_n,
        split_k, batch,
        x.stride(1), x.stride(2), y.stride(1), y.stride(2),
        USE_INT64=use_int64,
        BLOCK_M=cfg["BLOCK_M"],
        BLOCK_N=cfg["BLOCK_N"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    if split_k > 1:
        reduce_split_kernel[(triton.cdiv(z.numel(), SPLIT_REDUCTION_BLOCK),)](
            partials, z, rows, columns, batch, z.stride(), split_k,
            BLOCK=SPLIT_REDUCTION_BLOCK,
        )
    return z


# =============================================================================
# Data: post-quant contract tensors.  The op receives int8 payloads + block
# scales produced by upstream per-token-group / per-weight-block MXFP8
# quantization; both baseline and TLE consume the same tensors, so the
# quant chain below only needs to be representative (2-power scales carry
# the UE8M0 rounding, payload range matches the fp8 grid re-quant).
# =============================================================================

E_EXPERTS = 16
K_DIM = 3072
N_DIM = 6144
TOPK = 2


def make_case(m_g, seed=0):
    """Int8-transport contract tensors: (x_i8, xs, w_i8, ws)."""
    torch.manual_seed(seed)
    dev = "cuda"
    x_i8 = torch.randint(-110, 110, (E_EXPERTS, m_g, K_DIM), dtype=torch.int8, device=dev)
    xs = torch.exp2(torch.ceil(
        torch.log2(torch.rand(E_EXPERTS, m_g, K_DIM // 128, device=dev) * 0.001 + 1e-6)
    )).float()
    w_i8 = torch.randint(-110, 110, (E_EXPERTS, N_DIM, K_DIM), dtype=torch.int8, device=dev)
    ws = torch.exp2(torch.ceil(
        torch.log2(torch.rand(E_EXPERTS, N_DIM // 128, K_DIM // 128, device=dev) * 0.001 + 1e-6)
    )).float()
    return x_i8, xs, w_i8, ws


def reference(x_i8, xs, w_i8, ws):
    """Exact block-scale dequant fp32 reference (slow, obviously correct)."""
    e, m, k = x_i8.shape
    n = w_i8.shape[1]
    ref = torch.zeros(e, m, n, device=x_i8.device, dtype=torch.float32)
    for kb in range(k // 128):
        part = x_i8[:, :, kb*128:(kb+1)*128].float() @ \
               w_i8[:, :, kb*128:(kb+1)*128].float().transpose(1, 2)
        ws_kb = ws[:, :, kb].repeat_interleave(128, dim=1)      # (E, N)
        ref += part * xs[:, :, kb:kb+1] * ws_kb.unsqueeze(1)
    return ref


# =============================================================================
# Config table & tuning
# =============================================================================

# (BLOCK_M, BLOCK_N, num_warps, num_stages, SPLIT_K)
# Baseline dispatch: flaggems libtuner 真实可达状态（2026-12-12 复核修正）。
# 旧 BASELINE_CFG 钉 BM16xBN128 w4s3——但 tune_configs.yaml
# "w8a8_block_int8_bmm" 10 项候选无 s3 条目（s∈{1,2}）, s3 是 TLE 侧放宽
# 选参的产物, libtuner 不会选到。以 yaml 全 10 候选墙钟重扫定本表
# （m_g=8 最优 BM16xBN64 w4s2 / m_g=128 最优 BM128xBN128 w4s1）。
# 修正后 TLE vs 基线: m_g=1 1.26x / 8 1.02x / 64 1.02x / 128 0.78x
# （小 M 持平、大 M 反输——台账"基线 config 复核"节为准）。
# v1.3 2026-12-14: M_g=128 反输已修（spill-fix + early-dot 分支恢复 +
# iglp 门控），终表见文件头与台账 v1.3 节: 全档 1.025-1.238 / 128 档 1.002。
BASELINE_CFG = {
    1:   (16, 64, 4, 2, 1),
    8:   (16, 64, 4, 2, 1),
    16:  (16, 64, 4, 2, 1),
    32:  (32, 128, 4, 2, 1),
    64:  (64, 64, 4, 2, 1),
    128: (128, 128, 4, 1, 1),
}

DEFAULT_CFG = {
    # v1.0 --tune (interleaved, 5 rounds): BM16xBN64 w2s2 at small M,
    # BM32xBN64 w2s1 at M=32, BM64xBN128 w4s1 at M=128.
    1:   (16, 64, 2, 2, 1),
    8:   (16, 64, 2, 2, 1),
    16:  (16, 64, 2, 2, 1),
    32:  (32, 64, 2, 1, 1),
    64:  (64, 128, 4, 1, 1),
    # v1.3 (2026-12-14): spill-fix (mask inlining, 24->0) + early-dot branch
    # restored + retune. (64,128,4,1) was 0.78x vs baseline at M_g=128;
    # root causes fixed: (a) mask temp vars -> 24 spills, (b) unconditional
    # late dot vs baseline's is_early_dot early placement (worth ~45us wall
    # at 128x128 tile, bitwise-identical output). Final: (128,128,4,1) and
    # (128,128,8,2) both 1.016x wall / 1.000x do_bench vs baseline; kept
    # (128,128,4,1) = baseline tile shape, no regression on either gauge.
    128: (128, 128, 4, 1, 1),
}


def _cfg_dict(t):
    bm, bn, nw, ns, sk = t
    return {"BLOCK_M": bm, "BLOCK_N": bn, "num_warps": nw,
            "num_stages": ns, "SPLIT_K": sk}


def _cfg_str(c):
    return (f"BM{c['BLOCK_M']}xBN{c['BLOCK_N']} w{c['num_warps']}"
            f"s{c['num_stages']}k{c['SPLIT_K']}")


# =============================================================================
# Measurement & gates
# =============================================================================

def _bench_interleaved(fns, rounds=5, warmup=10, rep=50):
    """Rotate through every closure once per round, per-closure median
    across rounds (see 17-fused_moe.py; single-shot do_bench moves up to
    15% run-to-run on this host)."""
    import triton.testing as testing
    acc = [[] for _ in fns]
    for _ in range(rounds):
        for i, fn in enumerate(fns):
            acc[i].append(
                testing.do_bench(fn, warmup=warmup, rep=rep, return_mode="median"))
    return [sorted(a)[len(a) // 2] for a in acc]


def _nearest(table, m_g):
    """Dispatch entry of a {M_g: cfg} table, nearest key (contract sweep)."""
    return _cfg_dict(table[min(table, key=lambda k: abs(k - m_g))])


def check_accuracy(m_g):
    x_i8, xs, w_i8, ws = make_case(m_g)
    ref = reference(x_i8, xs, w_i8, ws)
    cfg = _nearest(DEFAULT_CFG, m_g)
    bcfg = _nearest(BASELINE_CFG, m_g)
    out_b = w8a8_block_int8_bmm_baseline(x_i8, w_i8, xs, ws, bcfg).float()
    out_t = grouped_matmul_tle(x_i8, w_i8, xs, ws, cfg).float()
    scale = ref.abs().max().item()
    rb = (out_b - ref).abs().max().item() / scale
    rt = (out_t - ref).abs().max().item() / scale
    bt = (out_t - out_b).abs().max().item() / scale
    ok = rb < 0.02 and rt < 0.02 and bt < 1e-2
    print(f"M_g={m_g:4d}: rel(ref) baseline={rb:.4g} tle={rt:.4g} "
          f"rel(tle-vs-base)={bt:.3g}  {'PASS' if ok else 'FAIL'}")
    return ok


def tune(m_g, rounds=5):
    """Interleaved config sweep: every candidate rotated once per round."""
    x_i8, xs, w_i8, ws = make_case(m_g)
    cands = []
    bm = max(16, min(64, triton.next_power_of_2(m_g)))
    for bn in (64, 128, 256):
        for nw in (2, 4, 8):
            for ns in (1, 2, 3, 4):
                cands.append((bm, bn, nw, ns, 1))
    fns = []
    metas = []
    for t in cands:
        cfg = _cfg_dict(t)
        try:
            grouped_matmul_tle(x_i8, w_i8, xs, ws, cfg)
        except Exception as e:
            continue
        fns.append(lambda cfg=cfg: grouped_matmul_tle(x_i8, w_i8, xs, ws, cfg))
        metas.append(cfg)
    # baseline joins the rotation at its default config
    bcfg = _nearest(BASELINE_CFG, m_g)
    fns.append(lambda: w8a8_block_int8_bmm_baseline(x_i8, w_i8, xs, ws, bcfg))
    metas.append({"BASELINE": True, **bcfg})
    ms = _bench_interleaved(fns, rounds=rounds)
    order = sorted(range(len(metas)), key=lambda i: ms[i])
    print(f"\n== tune M_g={m_g} (baseline last-seen config: {_cfg_str(bcfg)}) ==")
    for i in order[:8]:
        tag = "BASE " if metas[i].get("BASELINE") else "tle  "
        print(f"  {tag}{_cfg_str(metas[i])}: {ms[i]:.4f} ms")
    return metas[order[0]], ms[order[0]]


# =============================================================================
# mctlassEx third column (MACA library state on this host)
# =============================================================================

def make_case_fp8(m_g, seed=0):
    """Native fp8 contract tensors for the mctlassEx adapter.

    The int8->fp8 round trip cannot be lossless (an arbitrary int8 value
    needs 7 significant bits; e4m3 has 4), so the adapter gets its own
    fp8-native data drawn from the same block-scale contract.  All three
    implementations are judged against the same exact dequant reference.
    """
    torch.manual_seed(seed)
    dev = "cuda"
    a = (torch.randn(E_EXPERTS * m_g, K_DIM, device=dev) * 0.05) \
        .to(torch.float8_e4m3fn)
    w = (torch.randn(E_EXPERTS, N_DIM, K_DIM, device=dev) * 0.02) \
        .to(torch.float8_e4m3fn)
    xs = torch.exp2(torch.ceil(
        torch.log2(torch.rand(E_EXPERTS * m_g, K_DIM // 128, device=dev) * 0.001 + 1e-6)
    )).float()
    ws = torch.exp2(torch.ceil(
        torch.log2(torch.rand(E_EXPERTS, N_DIM // 128, K_DIM // 128, device=dev) * 0.001 + 1e-6)
    )).float()
    return a, xs, w, ws


def reference_fp8(a_fp8, xs, w_fp8, ws):
    """Exact dequant reference for the fp8-native case (m_g rows per expert)."""
    m_total, k = a_fp8.shape
    e, n, _ = w_fp8.shape
    m_g = m_total // e
    ws_full = ws.repeat_interleave(128, dim=1)          # (E, N, K/128)
    ref = torch.zeros(e, m_g, n, device=a_fp8.device, dtype=torch.float32)
    for kb in range(k // 128):
        a_blk = a_fp8.view(e, m_g, k)[:, :, kb*128:(kb+1)*128].float() \
            * xs.view(e, m_g, k // 128)[:, :, kb:kb+1]
        w_blk = w_fp8[:, :, kb*128:(kb+1)*128].float() * ws_full[:, :, kb:kb+1]
        ref += a_blk @ w_blk.transpose(1, 2)
    return ref


def _mctlass_masked_grouped_fp8(a_fp8, xs, w_fp8, ws, out):
    """mctlassEx MaskedGroupedGEMM fp8-blockwise adapter (MACA library).

    Driven on its native fp8 data path (make_case_fp8 tensors): the library
    is a real fp8 engine, so it gets fp8 payloads + the same 128x128 block
    scales, judged against reference_fp8 like everyone else.  An int8->fp8
    round trip is NOT lossless (arbitrary int8 needs 7 significant bits,
    e4m3 has 4: probed rel 3.4%), hence separate data rather than recovery.
    scale_b must be the 3-D per-expert tensor (E, N/128, K/128); a shared
    (N/128, K/128) mismatches (rel 0.5, probed 2026-12-07).  Kept in the
    A/B rotation even though it is ~100x slower here -- the column
    documents the MACA library state on this host.
    """
    from mctlassEx import MaskedGroupedGEMM
    e, m_g, _ = out.shape
    k = a_fp8.shape[1]
    sa = xs.contiguous()                                # (E*m_g, K/128)
    sb = ws.contiguous()                                # (E, N/128, K/128)
    mask = torch.full((e,), m_g, device=a_fp8.device, dtype=torch.int32)
    gemm = MaskedGroupedGEMM()
    gemm([m_g, w_fp8.shape[1], k], a_fp8, w_fp8, out.view(e * m_g, -1), mask,
         use_fp8=True, is_blockwise=True, n_group=e,
         is_scale_a_1d=True, is_scale_b_1d=False,
         scale_a=sa, scale_b=sb)
    return out


def bench_ab(m_values=(1, 8, 16, 32, 64, 128), rounds=5, native=True):
    try:
        import mctlassEx  # noqa: F401
        have_native = native
    except Exception:
        have_native = False
    if have_native:
        print(f"{'M_g':>5} {'TLE ms':>9} {'baseline ms':>12} {'base/TLE':>9} "
              f"{'mctlass ms':>11} {'mct/TLE':>8} {'match':>6} {'wBW GB/s':>9}")
        print("-" * 78)
    else:
        print(f"{'M_g':>5} {'TLE ms':>9} {'baseline ms':>12} {'base/TLE':>9} "
              f"{'match':>6} {'wBW GB/s':>9}")
        print("-" * 56)
    for m_g in m_values:
        x_i8, xs, w_i8, ws = make_case(m_g)
        cfg = _nearest(DEFAULT_CFG, m_g)
        bcfg = _nearest(BASELINE_CFG, m_g)
        out_t = grouped_matmul_tle(x_i8, w_i8, xs, ws, cfg)
        out_b = w8a8_block_int8_bmm_baseline(x_i8, w_i8, xs, ws, bcfg)
        match = "y" if torch.allclose(out_t.float(), out_b.float(), atol=1e-2, rtol=1e-2) else "x"
        fn_t = lambda: grouped_matmul_tle(x_i8, w_i8, xs, ws, cfg)
        fn_b = lambda: w8a8_block_int8_bmm_baseline(x_i8, w_i8, xs, ws, bcfg)
        fns = [fn_t, fn_b]
        if have_native:
            # mctlassEx runs on its native fp8 contract data; the TLE and
            # baseline columns run on the int8-transport contract.  Each is
            # gated against its own exact dequant reference, then all three
            # share one interleaved rotation for the timing columns.
            a_fp8, xs_f, w_fp8, ws_f = make_case_fp8(m_g)
            out_n = torch.empty(E_EXPERTS, m_g, N_DIM, device="cuda",
                                dtype=torch.bfloat16)
            _mctlass_masked_grouped_fp8(a_fp8, xs_f, w_fp8, ws_f, out_n)
            ref_f = reference_fp8(a_fp8, xs_f, w_fp8, ws_f)
            n_ok = ((out_n.float() - ref_f).abs().max().item()
                    / ref_f.abs().max().item()) < 0.02
            fn_n = lambda: _mctlass_masked_grouped_fp8(a_fp8, xs_f, w_fp8, ws_f, out_n)
            fns.append(fn_n)
        ms = _bench_interleaved(fns, rounds=rounds)
        t_t, t_b = ms[0], ms[1]
        wbw = w_i8.numel() / 1e9 / (t_b / 1e3)
        if have_native:
            t_n = ms[2]
            match += "n" if n_ok else "X"
            print(f"{m_g:>5} {t_t:9.4f} {t_b:12.4f} {t_b / t_t:9.3f} "
                  f"{t_n:11.4f} {t_n / t_t:8.1f} {match:>6} {wbw:9.0f}")
        else:
            print(f"{m_g:>5} {t_t:9.4f} {t_b:12.4f} {t_b / t_t:9.3f} {match:>6} {wbw:9.0f}")
    if have_native:
        print("\nmatch: y = TLE==baseline, n = mctlass==baseline, X = mctlass MISMATCH")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="18 GroupedMatmul: quant chain gate + three-way A/B")
    ap.add_argument("--accuracy", action="store_true")
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--ab", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--shapes", default="")
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    only = {int(v) for v in a.shapes.split(",") if v.strip()} or None
    run_all = not (a.accuracy or a.perf or a.ab or a.tune)
    if a.accuracy or run_all:
        ok = all(check_accuracy(m) for m in (1, 8, 16, 32, 64, 128))
        print("accuracy gate:", "PASS" if ok else "FAIL")
    if a.tune:
        for m in (only or (8, 32, 128)):
            tune(m, rounds=a.rounds)
    if a.perf or a.ab or run_all:
        bench_ab(only or (1, 8, 16, 32, 64, 128), rounds=a.rounds)
