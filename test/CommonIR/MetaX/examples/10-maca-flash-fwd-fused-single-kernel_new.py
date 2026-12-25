"""Standalone TLE/CommonIR FlashAttention forward for the MetaX CommonIR branch.

All kernels, dispatch, correctness checks and performance tests are in this file.
No runtime imports from flash-attn_2 or other experiment files.

Optimized FP16 equal-length suite:
  B1/H32; D64/D128; causal/dense; S64..32768 powers of two.
  D64 S>=1024: M128/N128, four warps.
  Other suite cases: N64, M64/M128 selected by shape, four warps.
  Output rescaling uses O_PAIR and ordinary multiplication (no inline asm).
  Generic k2 fallback retains BF16, unequal lengths, tails and custom launch options.

Performance (40 cases, native BHSD input):
  FLAGTREE_COMMON_IR=1 MACA_VISIBLE_DEVICES=7 TRITON_DISABLE_BSM_OFFSET_0=1 \
  TRITON_COMMONIR_AUTOLAYOUT_COMPILE_WORKERS=8 python3 <this_file> \
      --benchmark --all-shapes --layout native --output results/native.csv

Use --layout bshd for shared BSHD input storage, --seq-len 4096 for four cases,
or omit --benchmark to check correctness only. --reference torch enables a
chunked FP32 reference without depending on flash-attn for correctness-only runs.
GPU graph timing excludes compilation/layout tuning/input conversion; no L2 flush.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import traceback

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._common_ir import ENABLED

VERSION = "v60-o-pair"
DEFAULT_LENGTHS = (64,128,256,512,1024,2048,4096,8192,16384,32768)

# General k2 fallback; preserved from the validated workspace copy.
BM64 = 64
BM128 = 128
BN = 64
SUPPORTED_HEAD_DIMS = (64, 128)
NUM_WARPS = 4
LOG2E = 1.4426950408889634


def _qo_shared_layout():
    """Gluon kernel6 Q/O storage: SwizzledSharedLayout(8, 1, 8, [1, 0])."""
    return tle.gpu.swizzled_shared_layout(8, 1, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0])


@triton.jit
def _flash_fwd_tile(
    n_block,
    k_register,
    acc_o,
    m_i,
    l_i,
    q_for_score,
    q_m,
    k_head,
    v_head,
    k_stride_n,
    k_stride_d,
    v_stride_n,
    v_stride_d,
    SQ,
    SK,
    scale_log2,
    first_d,
    k_fragments,
    v_fragments,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MASKED: tl.constexpr,
    CAUSAL: tl.constexpr,
    EVEN_MN: tl.constexpr,
):
    current_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    n0 = n_block * BLOCK_N + tl.arange(0, 32)
    n1 = n_block * BLOCK_N + 32 + tl.arange(0, 32)

    k0_smem = k_fragments.slot(0)
    k1_smem = k_fragments.slot(1)
    # Keep N32 fragments explicit; the new MetaX path has no tensor-tile lowering.
    k0, k1 = tl.split(k_register.reshape((2, 32, BLOCK_D)).permute(1, 2, 0))
    k0_smem.store(k0.permute(1, 0))
    k1_smem.store(k1.permute(1, 0))
    current_v_ptrs = (v_head + current_n[:, None] * v_stride_n + first_d[None, :] * v_stride_d)
    if MASKED:
        v_register = tl.load(
            current_v_ptrs,
            mask=current_n[:, None] < SK,
            other=0.0,
        )
    else:
        v_register = tl.load(current_v_ptrs)

    tle.gpu.metax.barrier_shared()
    kt0_for_score = k0_smem.load()
    score0 = tl.dot(
        q_for_score,
        kt0_for_score,
        tl.zeros((BLOCK_M, 32), tl.float32),
        input_precision="tf32",
    )
    kt1_for_score = k1_smem.load()
    score1 = tl.dot(
        q_for_score,
        kt1_for_score,
        tl.zeros((BLOCK_M, 32), tl.float32),
        input_precision="tf32",
    )

    if MASKED:
        if CAUSAL:
            causal_limit = q_m[:, None] + SK - SQ
            if EVEN_MN:
                point_mask0 = n0[None, :] <= causal_limit
                point_mask1 = n1[None, :] <= causal_limit
            else:
                point_mask0 = (q_m[:, None] < SQ) & (n0[None, :] < SK) & (n0[None, :] <= causal_limit)
                point_mask1 = (q_m[:, None] < SQ) & (n1[None, :] < SK) & (n1[None, :] <= causal_limit)
        else:
            point_mask0 = (q_m[:, None] < SQ) & (n0[None, :] < SK)
            point_mask1 = (q_m[:, None] < SQ) & (n1[None, :] < SK)
        score0 = tl.where(point_mask0, score0 * scale_log2, -float("inf"))
        score1 = tl.where(point_mask1, score1 * scale_log2, -float("inf"))
    else:
        score0 = score0 * scale_log2
        score1 = score1 * scale_log2

    # Match copy_reg_to_share_V before the next-K prefetch.  Keep each N32
    # fragment in the ordinary Dot-B shared contract consumed below.
    v0, v1 = tl.split(v_register.reshape((2, 32, BLOCK_D)).permute(1, 2, 0))
    v_fragments.slot(0).store(v0)
    v_fragments.slot(1).store(v1)

    dense_fp16_m128: tl.constexpr = (
        EVEN_MN and not CAUSAL and BLOCK_M == 128 and BLOCK_D == 128
        and v_head.dtype.element_ty == tl.float16
    )
    if dense_fp16_m128:
        next_n_block = n_block - 1
    else:
        next_n_block = max(n_block - 1, 0)
    next_n = next_n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    next_k_ptrs = (k_head + next_n[:, None] * k_stride_n + first_d[None, :] * k_stride_d)
    if dense_fp16_m128:
        # Full tiles need only a scalar predicate. The last iteration has no
        # successor, so skip the load instead of prefetching block zero again.
        next_k_register = tl.load(next_k_ptrs, mask=n_block > 0, other=0.0)
    elif EVEN_MN:
        # Every key tile is in range and the prefetch always sits on a whole
        # tile, so the 64x128 predicate build and predicated load can go.
        next_k_register = tl.load(next_k_ptrs)
    else:
        has_next = n_block > 0
        next_valid = has_next & (next_n[:, None] < SK)
        next_k_register = tl.load(next_k_ptrs, mask=next_valid, other=0.0)

    tile_max = tl.max(tl.maximum(score0, score1), axis=1)
    tle.gpu.metax.barrier_shared()
    m_ij = tl.maximum(m_i, tile_max)
    if MASKED:
        # score already holds -inf outside the tile, so exp2 drops those
        # elements without a second mask.  stable_m=0 keeps a fully masked
        # row at -inf - 0 instead of the NaN of -inf - (-inf).
        row_has_key = m_ij != -float("inf")
        stable_m = tl.where(row_has_key, m_ij, 0.0)
        p0_qk = tl.exp2(score0 - stable_m[:, None])
        p1_qk = tl.exp2(score1 - stable_m[:, None])
        alpha = tl.exp2(m_i - stable_m)
    else:
        stable_m = m_ij
        p0_qk = tl.exp2(score0 - stable_m[:, None])
        p1_qk = tl.exp2(score1 - stable_m[:, None])
        alpha = tl.exp2(m_i - stable_m)

    l_i = l_i * alpha + tl.sum(p0_qk + p1_qk, axis=1)
    acc_o = acc_o * alpha[:, None]
    m_i = m_ij

    p0 = p0_qk.to(v_head.dtype.element_ty)
    p1 = p1_qk.to(v_head.dtype.element_ty)
    v00 = v_fragments.slot(0).load()
    acc_o = tl.dot(p0, v00, acc_o, input_precision="tf32")

    v10 = v_fragments.slot(1).load()
    acc_o = tl.dot(p1, v10, acc_o, input_precision="tf32")

    # Scheduling hints
    # config_3/4 retain compiler defaults for shared stores / other instructions.
    # Gluon kernel_6 uses one MMA between shared-load groups for dense FP16.
    mma_between_loads: tl.constexpr = 1 if dense_fp16_m128 else 4
    tle.gpu.metax.iglp(config_0=2,  # mxcc instruction-group scheduling mode (0 selects automatically).
                       config_1=16,  # Prefetched shared-load instructions.
                       config_2=mma_between_loads,  # MMA instructions between shared-load groups.
                       config_5=1,  # Shared-load instructions per group.
                       config_6=1,  # MMA instructions between global loads.
                       config_7=8,  # MMA instructions between the last shared load and ARRIVE.
                       )
    return next_k_register, acc_o, m_i, l_i


@triton.layout_tune()
@triton.jit
def _flash_fwd_generic_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    lse_ptr,
    SQ,
    SK,
    H: tl.constexpr,
    q_stride_b,
    q_stride_h,
    q_stride_m,
    q_stride_d,
    k_stride_b,
    k_stride_h,
    k_stride_n,
    k_stride_d,
    v_stride_b,
    v_stride_h,
    v_stride_n,
    v_stride_d,
    o_stride_b,
    o_stride_h,
    o_stride_m,
    o_stride_d,
    lse_stride_b,
    lse_stride_h,
    lse_stride_m,
    scale_log2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
    EVEN_MN: tl.constexpr,
    O_SHARED: tl.constexpr,
):
    if CAUSAL:
        # Causal CTAs run between 1 and num_n_blocks key tiles.  In the native
        # (m, head) launch order each head's longest CTA sits at the end of its
        # block, so the grid drains with a tail of full-length CTAs: measured
        # 38% (M128, S=4096) and 73% (M64, S=1024) over an equal-work grid.
        # Walk the launch order head-fastest and diagonal-first instead, so the
        # heavy CTAs start in the first wave.  This is a permutation of the
        # block index only; both index arithmetic is exact, and every CTA still
        # owns the same (m, head) tile, so the outputs are unchanged.
        grid_m = tl.num_programs(0)
        grid_bh = tl.num_programs(1)
        linear = tl.program_id(0) + grid_m * tl.program_id(1)
        m_rank = linear // grid_bh
        pid_m = grid_m - 1 - m_rank
        pid_bh = linear - m_rank * grid_bh
    else:
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    q_head = q_ptr + pid_b * q_stride_b + pid_h * q_stride_h
    k_head = k_ptr + pid_b * k_stride_b + pid_h * k_stride_h
    v_head = v_ptr + pid_b * v_stride_b + pid_h * v_stride_h
    o_head = o_ptr + pid_b * o_stride_b + pid_h * o_stride_h
    lse_head = lse_ptr + pid_b * lse_stride_b + pid_h * lse_stride_h

    # CommonIR selects every shared layout from its consumers. Separate
    # buffers replace Gluon's explicit lifetime-disjoint arena aliases.
    q_smem = tle.gpu.alloc((BLOCK_M, BLOCK_D), q_ptr.dtype.element_ty)

    q_load_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    q_load_d = tl.arange(0, BLOCK_D)
    q_ptrs = (q_head + q_load_m[:, None] * q_stride_m + q_load_d[None, :] * q_stride_d)
    if EVEN_MN:
        q_register = tl.load(q_ptrs)
    else:
        q_register = tl.load(q_ptrs, mask=q_load_m[:, None] < SQ, other=0.0)

    q_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    num_n_blocks = tl.cdiv(SK, BLOCK_N)
    if CAUSAL:
        causal_hi = (pid_m + 1) * BLOCK_M + SK - SQ
        active_n_blocks = min(num_n_blocks, max(0, tl.cdiv(causal_hi, BLOCK_N)))
    else:
        active_n_blocks = num_n_blocks
    first_n_block = active_n_blocks - 1

    first_n = first_n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    first_d = tl.arange(0, BLOCK_D)
    first_k_ptrs = (k_head + first_n[:, None] * k_stride_n + first_d[None, :] * k_stride_d)
    if EVEN_MN and not CAUSAL:
        k_register = tl.load(first_k_ptrs)
    else:
        first_valid = (first_n_block >= 0) & (first_n[:, None] < SK)
        k_register = tl.load(first_k_ptrs, mask=first_valid, other=0.0)

    # C prologue: gQ -> rQ -> sQ, then publish and retain the MMA Q fragment.
    q_smem.store(q_register)
    tle.gpu.metax.barrier_shared()
    q_for_score = q_smem.load()

    # Finish the Q shared-memory reads before the main loop.
    tle.gpu.metax.barrier_shared()

    # Start K/V buffer lifetimes after Q shared-memory reads have finished.
    k_fragments = tle.gpu.alloc((2, BLOCK_D, 32), k_ptr.dtype.element_ty)
    v_fragments = tle.gpu.alloc((2, 32, BLOCK_D), v_ptr.dtype.element_ty)

    acc_o = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    m_i = tl.full((BLOCK_M, ), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M, ), tl.float32)

    if CAUSAL:
        if EVEN_MN:
            masking_steps: tl.constexpr = tl.cdiv(BLOCK_M, BLOCK_N)
        else:
            masking_steps: tl.constexpr = tl.cdiv(BLOCK_M, BLOCK_N) + 1
    elif EVEN_MN:
        masking_steps: tl.constexpr = 0
    else:
        masking_steps: tl.constexpr = 1

    # Stays dynamic: the CommonIR pass infers the tile buffers' descriptor
    # types from the call sites, and a constexpr zero here removes the masked
    # call site and the inference fails.
    masked_blocks = min(active_n_blocks, masking_steps)
    # The even causal M64 specialization executes C's first masked tile as a
    # straight-line stage. Clamp the block only for active=0 CTAs; its causal
    # point mask is then all false. Uneven M64 retains a dynamic guard, while
    # M128 keeps its original range(0, masked_blocks) structure below.
    if BLOCK_M == 64 and CAUSAL and EVEN_MN:
        n_block = max(first_n_block, 0)
        k_register, acc_o, m_i, l_i = _flash_fwd_tile(
            n_block,
            k_register,
            acc_o,
            m_i,
            l_i,
            q_for_score,
            q_m,
            k_head,
            v_head,
            k_stride_n,
            k_stride_d,
            v_stride_n,
            v_stride_d,
            SQ,
            SK,
            scale_log2,
            first_d,
            k_fragments,
            v_fragments,
            BLOCK_M,
            BLOCK_N,
            BLOCK_D,
            True,
            CAUSAL,
            EVEN_MN,
        )
    elif BLOCK_M == 64 and masked_blocks > 0:
        n_block = first_n_block
        k_register, acc_o, m_i, l_i = _flash_fwd_tile(
            n_block,
            k_register,
            acc_o,
            m_i,
            l_i,
            q_for_score,
            q_m,
            k_head,
            v_head,
            k_stride_n,
            k_stride_d,
            v_stride_n,
            v_stride_d,
            SQ,
            SK,
            scale_log2,
            first_d,
            k_fragments,
            v_fragments,
            BLOCK_M,
            BLOCK_N,
            BLOCK_D,
            True,
            CAUSAL,
            EVEN_MN,
        )

    if BLOCK_M == 64:
        masked_loop_begin: tl.constexpr = 1
    else:
        masked_loop_begin: tl.constexpr = 0
    for n_iteration in range(masked_loop_begin, masked_blocks):
        n_block = first_n_block - n_iteration
        k_register, acc_o, m_i, l_i = _flash_fwd_tile(
            n_block,
            k_register,
            acc_o,
            m_i,
            l_i,
            q_for_score,
            q_m,
            k_head,
            v_head,
            k_stride_n,
            k_stride_d,
            v_stride_n,
            v_stride_d,
            SQ,
            SK,
            scale_log2,
            first_d,
            k_fragments,
            v_fragments,
            BLOCK_M,
            BLOCK_N,
            BLOCK_D,
            True,
            CAUSAL,
            EVEN_MN,
        )

    for n_iteration in range(masked_blocks, active_n_blocks):
        n_block = first_n_block - n_iteration
        k_register, acc_o, m_i, l_i = _flash_fwd_tile(
            n_block,
            k_register,
            acc_o,
            m_i,
            l_i,
            q_for_score,
            q_m,
            k_head,
            v_head,
            k_stride_n,
            k_stride_d,
            v_stride_n,
            v_stride_d,
            SQ,
            SK,
            scale_log2,
            first_d,
            k_fragments,
            v_fragments,
            BLOCK_M,
            BLOCK_N,
            BLOCK_D,
            False,
            CAUSAL,
            EVEN_MN,
        )

    row_has_key = (q_m < SQ) & (l_i > 0.0)
    safe_l = tl.where(row_has_key, l_i, 1.0)
    # One divide per row plus a [BM, D] multiply, instead of a [BM, D] fp32
    # divide and a [BM, D] select: safe_l is exactly 1.0 on the rows that are
    # masked out, so the zero-fill moves into the [BM] vector.  Round 17.
    inv_l = tl.where(row_has_key, 1.0 / safe_l, 0.0)
    out = acc_o * inv_l[:, None]
    lse = tl.where(
        row_has_key,
        (m_i + tl.log2(safe_l)) * 0.6931471805599453,
        float("inf"),
    )

    # Retain the source's shared-memory output staging; infer its layout.
    o_smem = tle.gpu.alloc((BLOCK_M, BLOCK_D), o_ptr.dtype.element_ty, layout=O_SHARED)
    tle.gpu.metax.barrier_shared()
    o_smem.store(out.to(o_ptr.dtype.element_ty))
    tle.gpu.metax.barrier_shared()
    # Leave the register owner open.  Candidate construction must satisfy both
    # the shared-memory reader map and the D-contiguous global store; this
    # is the complete physical boundary that the user previously had to encode
    # as a hand-written BlockedLayout.
    out_coalesced = o_smem.load()

    # The shared round-trip changes ownership from the PV accumulator to a
    # D-contiguous global writer.  Rebuild offsets and mask in that ownership
    # domain instead of propagating the QK row layout into the final store.
    o_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    o_d = tl.arange(0, BLOCK_D)
    o_ptrs = (o_head + o_m[:, None] * o_stride_m + o_d[None, :] * o_stride_d)
    tl.store(o_ptrs, out_coalesced, mask=o_m[:, None] < SQ)
    tl.store(
        lse_head + q_m * lse_stride_m,
        lse,
        mask=q_m < SQ,
    )


def _validate_inputs(q, k, v):
    if not ENABLED:
        raise RuntimeError("Requires a MetaX FLAGTREE_COMMON_IR build")
    if not q.is_cuda:
        raise ValueError("Q, K, and V must be GPU tensors")
    if q.ndim != 4:
        raise ValueError("Q must be a BHSD tensor")
    batch, heads, seqlen_q, head_dim = q.shape
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head dimension must be in {SUPPORTED_HEAD_DIMS}, got {head_dim}")
    if k.ndim != 4 or k.shape[:2] != (batch, heads) or k.shape[3] != head_dim:
        raise ValueError(f"invalid K shape {tuple(k.shape)}")
    if v.shape != k.shape:
        raise ValueError("V must have the same shape as K")
    if batch <= 0 or heads <= 0 or seqlen_q <= 0 or k.shape[2] <= 0:
        raise ValueError("query and key sequence lengths must be positive")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"unsupported dtype {q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("Q, K, and V must have the same dtype")
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError("Q, K, and V must be contiguous in the head dimension")
    if any(t.device != q.device for t in (k, v)):
        raise ValueError("Q, K, and V must be on the same device")
    return batch, heads, seqlen_q, k.shape[2]


def _launch_generic(q, k, v, out=None, lse=None, scale=None, causal=False, block_m=None, num_stages=2,
                     pipeline="cpasync", num_warps=NUM_WARPS):
    batch, heads, seqlen_q, seqlen_k = _validate_inputs(q, k, v)
    head_dim = q.shape[-1]
    if out is None:
        out = torch.empty_like(q)
    if lse is None:
        lse = torch.empty(
            (batch, heads, seqlen_q),
            device=q.device,
            dtype=torch.float32,
        )
    if out.shape != q.shape or out.dtype != q.dtype or out.stride(-1) != 1:
        raise ValueError("output must match Q and be contiguous in head dimension")
    if lse.shape != (batch, heads, seqlen_q) or lse.dtype != torch.float32:
        raise ValueError("LSE must be fp32 [B,H,SQ]")
    if out.device != q.device or lse.device != q.device:
        raise ValueError("output and LSE must be on the input device")
    if not lse.is_contiguous():
        raise ValueError("LSE must be contiguous")
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    if block_m is None:
        # The measured C550 M128 layout avoids the M64 variant's round trip
        # through shared memory for P. Favor it for full D128 dense tiles when
        # there are enough query tiles across the batch and heads.
        short_dense_m128 = (
            head_dim == 128
            and not causal
            and num_warps == NUM_WARPS
            and num_stages == 2
            and pipeline == "cpasync"
            and 256 <= seqlen_q <= 512
            and seqlen_k >= seqlen_q
            and seqlen_q % BM128 == 0
            and seqlen_k % BN == 0
            and batch * heads >= 16
        )
        m64_limit = 1024 if head_dim == 64 else 512
        block_m = BM64 if seqlen_q <= m64_limit and not short_dense_m128 else BM128
    if block_m not in (BM64, BM128):
        raise ValueError("block_m must be 64 or 128")
    grid = (triton.cdiv(seqlen_q, block_m), batch * heads)
    _flash_fwd_generic_kernel[grid](
        q,
        k,
        v,
        out,
        lse,
        seqlen_q,
        seqlen_k,
        heads,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        float(scale * LOG2E),
        BLOCK_M=block_m,
        BLOCK_N=BN,
        BLOCK_D=head_dim,
        CAUSAL=causal,
        # Mirrors C's Is_even_MN specialization.  Only proven full tiles can
        # select the dense noncausal load/score path without point masks.
        EVEN_MN=(seqlen_q % block_m == 0 and seqlen_k % BN == 0),
        O_SHARED=_qo_shared_layout(),
        num_warps=num_warps,
        num_stages=num_stages,
        num_ctas=1,
        pipeline=pipeline,
    )
    return out, lse



# The new branch's basic/stages=2 "mla" preset selects the same LLVM flags
# as the old removed "commonir-fa-fwd" preset. No compiler patch is needed.
# Output rescaling layout, shared by the explicit N64 and N128 paths.
def _o_pair_layout(bm, d):
    # Match the default PV MMA (four warps, elementsMNK=(1,4,4)).
    # Preserve lane/warp ownership; reorder thread-local register bits so
    # (0,4), (8,12), ... pair naturally for packed FP32 rescaling.
    # Other PV encodings require their own layout/performance validation.
    return tle.gpu.distributed_linear_layout(
        reg_bases=[[0,4],[0,8],[0,1],[0,2]] + ([[0,64]] if d==128 else []) + ([[64,0]] if bm==128 else []),
        lane_bases=[[1,0],[2,0],[4,0],[8,0],[0,16],[0,32]],
        warp_bases=[[16,0],[32,0]], block_bases=[], shape=[bm,d])


# Explicit N64 path: K32 QK/PV fragments and shape-specific prefetch scheduling.
def _layouts_n64(bm=128, d=128, pv_n=4):
    qk = tle.gpu.metax.MmaEncoding((2, 0), (4, 1), (1, 1, 8), col_major=True)
    pv = tle.gpu.metax.MmaEncoding((2, 0), (4, 1), (1, pv_n, 4), col_major=True)
    copy = tle.gpu.BlockEncoding((1, 8), (8, 8), (4, 1), (1, 0))
    vcopy = tle.gpu.distributed_linear_layout(
        reg_bases=([[0,1],[0,2],[0,4]] if d==128 else [[0,1],[0,2]])+[[1,0],[2,0]],
        lane_bases=[[0,d//16],[0,d//8],[0,d//4],[0,d//2],[4,0],[32,0]],
        warp_bases=[[8, 0], [16, 0]], block_bases=[], shape=[64, d])
    k_shared = tle.gpu.shared_linear_layout(offset_bases=[
        [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0],
        [8, 1], [16, 2], [32, 4], [0, 8], [0, 16], [0, 32]] + ([[64,0]] if d==128 else []), alignment=16)
    v_shared = tle.gpu.shared_linear_layout(offset_bases=[
        [1, 0], [2, 0], [0, 4], [0, 8], [0, 16], [0, 32],
        [0, 1], [0, 2], [4, 0], [8, 0], [16, 0], [32, 0]] + ([[0,64]] if d==128 else []), alignment=16)
    # Flatten k6's [M, D/64, 64] SwizzledSharedLayout(8,1,8,[2,0,1]).
    qo_shared = tle.gpu.shared_linear_layout(offset_bases=[
        [0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32],
        [1, 8], [2, 16], [4, 32], [8, 0], [16, 0], [32, 0]] + ([[64,0]] if bm==128 else []) + ([[0,64]] if d==128 else []), alignment=16)
    psum = tle.gpu.distributed_linear_layout(
        reg_bases=[[64,0,0]] if bm==128 else [],
        lane_bases=[[1,0,0],[2,0,0],[4,0,0],[8,0,0],[0,0,1],[0,0,2]],
        warp_bases=[[16,0,0],[32,0,0]], block_bases=[], shape=[bm,1,4])
    psum_row = tle.gpu.SlicedEncoding(1, tle.gpu.SlicedEncoding(2, psum))
    pair = tle.gpu.distributed_linear_layout(
        reg_bases=[[0,0,0,1]]+([[64,0,0,0]] if bm==128 else []),
        lane_bases=[[1,0,0,0],[2,0,0,0],[4,0,0,0],[8,0,0,0],[0,0,1,0],[0,0,2,0]],
        warp_bases=[[16,0,0,0],[32,0,0,0]], block_bases=[], shape=[bm,1,4,2])
    splits=[]
    for n in (4,8,16):
        registers=[[0,0,0,1 << j,0] for j in range((n//2).bit_length()-1)]
        registers += [[0,0,0,0,1]]+([[64,0,0,0,0]] if bm==128 else [])
        splits.append(tle.gpu.distributed_linear_layout(
            reg_bases=registers,
            lane_bases=[[1,0,0,0,0],[2,0,0,0,0],[4,0,0,0,0],[8,0,0,0,0],[0,0,1,0,0],[0,0,2,0,0]],
            warp_bases=[[16,0,0,0,0],[32,0,0,0,0]], block_bases=[], shape=[bm,1,4,n//2,2]))
    return dict(O_PAIR=_o_pair_layout(bm, d), SPLITS=tuple(splits), PAIR=pair, PSUM=psum, PSUM_ROW=psum_row, COPY=copy, VCOPY=vcopy, K_SHARED=k_shared, V_SHARED=v_shared,
                QO_SHARED=qo_shared, QK_A=tle.gpu.metax.DotOperandEncoding(0, qk),
                QK_B=tle.gpu.metax.DotOperandEncoding(1, qk), PV_MMA=pv,
                PV_A=tle.gpu.metax.DotOperandEncoding(0, pv),
                PV_B=tle.gpu.metax.DotOperandEncoding(1, pv))


@triton.jit
def _split_k32_n64(x):
    BM: tl.constexpr = x.shape[0]
    if x.shape[1] == 128:
        lo, hi = tl.split(x.reshape((BM,2,64)).permute(0,2,1))
        a,b = _split_k32_n64(lo)
        c,d = _split_k32_n64(hi)
        return a,b,c,d
    else:
        lo,hi=tl.split(x.reshape((BM,2,32)).permute(0,2,1))
        return lo,hi


@triton.jit
def _reg_halves_n64(x, SPLITS: tl.constexpr):
    n: tl.constexpr = x.shape[3]
    if n == 16:
        idx: tl.constexpr = 2
    elif n == 8:
        idx: tl.constexpr = 1
    else:
        idx: tl.constexpr = 0
    carrier = x.reshape((x.shape[0],1,4,2,n//2)).permute(0,1,2,4,3)
    carrier = tle.gpu.set_layout(carrier,SPLITS[idx])
    return tl.split(carrier)


@triton.layout_tune()
@triton.jit
def _flash_fwd_n64_kernel(
    Q, K, V, O, LSE, H: tl.constexpr,
    S: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, CAUSAL: tl.constexpr, UNROLL: tl.constexpr, HEADS: tl.constexpr,
    QB: tl.constexpr, QH: tl.constexpr, QS: tl.constexpr,
    KB: tl.constexpr, KH: tl.constexpr, KS: tl.constexpr,
    VB: tl.constexpr, VH: tl.constexpr, VS: tl.constexpr,
    OB: tl.constexpr, OH: tl.constexpr, OS: tl.constexpr,
    MMA_GROUP: tl.constexpr,
    SCALE: tl.constexpr, RAW: tl.constexpr, PARTIAL: tl.constexpr,
    PSUM: tl.constexpr, PSUM_ROW: tl.constexpr, PAIR: tl.constexpr, SPLITS: tl.constexpr,
    COPY: tl.constexpr, VCOPY: tl.constexpr,
    K_SHARED: tl.constexpr, V_SHARED: tl.constexpr, QO_SHARED: tl.constexpr,
    QK_A: tl.constexpr, QK_B: tl.constexpr,
    O_PAIR: tl.constexpr, PV_MMA: tl.constexpr, PV_A: tl.constexpr, PV_B: tl.constexpr,
):
    # These full, noncausal shapes benefit from shorter shared-operand lifetimes.
    JUST_IN_TIME_K: tl.constexpr = D == 128 and not CAUSAL and (S == 2048 or S == 16384)
    EARLY_K_PREFETCH: tl.constexpr = BM == 64 or (D == 128 and not CAUSAL and S == 16384)
    m_block = tl.program_id(0)
    bh = tl.program_id(1)
    if CAUSAL:
        linear = m_block + triton.cdiv(S,BM)*bh
        bh = linear % HEADS
        m_block = triton.cdiv(S,BM)-1-linear//HEADS
    b, h = bh // H, bh % H
    rows = m_block * BM + tl.arange(0, BM)
    dims = tl.arange(0, D)
    qptr = Q + b * QB + h * QH + rows[:, None] * QS + dims[None, :]
    qptr = tle.gpu.set_layout(qptr, COPY)
    qreg = tl.load(qptr, rows[:,None] < S, other=0.)
    qsm = tle.gpu.alloc((BM, D), Q.dtype.element_ty, layout=QO_SHARED)
    qsm.store(qreg)
    tle.gpu.metax.barrier_shared()
    q = tle.gpu.set_layout(qsm.load(), QK_A)
    qparts = _split_k32_n64(q)
    tle.gpu.metax.barrier_shared()

    ksm = tle.gpu.alloc((D, 64), K.dtype.element_ty, layout=K_SHARED)
    vsm = tle.gpu.alloc((64, D), V.dtype.element_ty, layout=V_SHARED)
    blocks = S // 64
    if CAUSAL:
        blocks = tl.minimum(blocks, (m_block+1)*BM//64)
    first = 0 if CAUSAL else blocks-1
    n = first * 64 + tl.arange(0, 64)
    kp = K + b * KB + h * KH + n[:, None] * KS + dims[None, :]
    kreg = tl.load(tle.gpu.set_layout(kp, COPY))
    acc = tle.gpu.set_layout(tl.zeros((BM, D), tl.float32), PV_MMA)
    m = tl.full((BM,), -float('inf'), tl.float32)
    if PARTIAL:
        l = tle.gpu.set_layout(tl.zeros((BM,1,4),tl.float32), PSUM)
    else:
        l = tl.zeros((BM,), tl.float32)
    for iteration in tl.range(0,blocks,loop_unroll_factor=UNROLL):
        block = iteration if CAUSAL else blocks-1-iteration
        n = block * 64 + tl.arange(0, 64)
        ksm.store(kreg.permute(1, 0))
        vp = V + b * VB + h * VH + n[:, None] * VS + dims[None, :]
        vreg = tl.load(tle.gpu.set_layout(vp, VCOPY))
        tle.gpu.metax.barrier_shared()
        score = tl.zeros((BM, 64), tl.float32)
        if JUST_IN_TIME_K:
            for ki in tl.static_range(D//32):
                kfragment = tle.gpu.set_layout(ksm.subslice(ki * 32, 32, dim=0).load(), QK_B)
                qfragment = tle.gpu.set_layout(qparts[ki], QK_A)
                score = tl.dot(qfragment, kfragment, score, input_precision='tf32')
        else:
            current_k = tle.gpu.set_layout(ksm.subslice(0, 32, dim=0).load(), QK_B)
            for ki in tl.static_range(D//32):
                if ki + 1 < D//32:
                    next_k = tle.gpu.set_layout(ksm.subslice((ki + 1) * 32, 32, dim=0).load(), QK_B)
                qfragment = tle.gpu.set_layout(qparts[ki], QK_A)
                score = tl.dot(qfragment, current_k, score, input_precision='tf32')
                if ki + 1 < D//32:
                    current_k = next_k
        vsm.store(vreg)
        next_block = block+1 if CAUSAL else block-1
        next_n = next_block * 64 + tl.arange(0, 64)
        kp = K + b * KB + h * KH + next_n[:, None] * KS + dims[None, :]
        # Publish V and finish current K reads before the next K prefetch.
        tle.gpu.metax.barrier_shared()
        if EARLY_K_PREFETCH:
            kreg = tl.load(tle.gpu.set_layout(kp, COPY), mask=(next_block < blocks) if CAUSAL else (block > 0), other=0.)
        if not RAW:
            score = score * SCALE
        if CAUSAL:
            if block >= m_block*BM//64:
                score = tl.where(rows[:,None] >= n[None,:], score, -float('inf'))
        new_m = tl.maximum(m, tl.max(score, axis=1))
        stable_m = new_m
        if not EARLY_K_PREFETCH:
            kreg = tl.load(tle.gpu.set_layout(kp, COPY), mask=(next_block < blocks) if CAUSAL else (block > 0), other=0.)
        if BM == 128:
            if RAW:
                alpha = tl.exp2((m - stable_m) * SCALE)
            else:
                alpha = tl.exp2(m - stable_m)
            weights = tle.gpu.set_layout(tl.broadcast_to(alpha[:, None], BM, D), O_PAIR)
            scaled_acc = tle.gpu.set_layout(weights * acc, O_PAIR)
            acc = tle.gpu.set_layout(scaled_acc, PV_MMA)
            tle.gpu.metax.sched_bound()
            if RAW:
                prob = tl.exp2(tl.fma(score, SCALE, -new_m[:, None] * SCALE))
            else:
                prob = tl.exp2(score - stable_m[:, None])
        else:
            if RAW:
                prob = tl.exp2(tl.fma(score, SCALE, -new_m[:, None] * SCALE))
                alpha = tl.exp2((m - stable_m) * SCALE)
            else:
                prob = tl.exp2(score - stable_m[:, None])
                alpha = tl.exp2(m - stable_m)
        if PARTIAL:
            values = prob.reshape((BM,4,4,4)).permute(0,2,1,3).reshape((BM,1,4,16))
            a_partial = tle.gpu.set_layout(alpha,PSUM_ROW)
            previous = l * a_partial[:,None,None]
            lo8, hi8 = _reg_halves_n64(values,SPLITS)
            a4,b4 = _reg_halves_n64(lo8,SPLITS)
            c4,d4 = _reg_halves_n64(hi8,SPLITS)
            a2,b2 = _reg_halves_n64(a4,SPLITS)
            c2,d2 = _reg_halves_n64(b4,SPLITS)
            e2,f2 = _reg_halves_n64(c4,SPLITS)
            g2,h2 = _reg_halves_n64(d4,SPLITS)
            pairs = (a2,b2,c2,d2,e2,f2,g2,h2)
            s0 = tle.gpu.set_layout(pairs[0],PAIR) + tle.gpu.set_layout(pairs[1],PAIR)
            s1 = tle.gpu.set_layout(pairs[2],PAIR) + tle.gpu.set_layout(pairs[3],PAIR)
            s2 = tle.gpu.set_layout(pairs[4],PAIR) + tle.gpu.set_layout(pairs[5],PAIR)
            s3 = tle.gpu.set_layout(pairs[6],PAIR) + tle.gpu.set_layout(pairs[7],PAIR)
            pair_sum = (s0+s1)+(s2+s3)
            xsum,ysum = tl.split(pair_sum)
            l = previous + tle.gpu.set_layout(xsum+ysum,PSUM)
        else:
            l = l * alpha + tl.sum(prob, axis=1)
        if BM == 64:
            weights = tle.gpu.set_layout(tl.broadcast_to(alpha[:, None], BM, D), O_PAIR)
            scaled_acc = tle.gpu.set_layout(weights * acc, O_PAIR)
            acc = tle.gpu.set_layout(scaled_acc, PV_MMA)
        m = new_m
        # P must keep its producing lanes; verify this conversion in generated IR.
        p = tle.gpu.set_layout(prob.to(V.dtype.element_ty), PV_A)
        pparts = _split_k32_n64(p)
        for pi in tl.static_range(2):
            vl = tle.gpu.set_layout(vsm.subslice((pi * 32, 0), (32, 64)).load(), PV_B)
            if D == 128:
                vh = tle.gpu.set_layout(vsm.subslice((pi * 32, 64), (32, 64)).load(), PV_B)
                vf = tl.join(vl, vh).permute(0, 2, 1).reshape((32, 128))
            else:
                vf = vl
            vf = tle.gpu.set_layout(vf, PV_B)
            pf = tle.gpu.set_layout(pparts[pi], PV_A)
            acc = tl.dot(pf, vf, acc, input_precision='tf32')
        tle.gpu.metax.iglp(config_0=2, config_1=16, config_2=MMA_GROUP,
                           config_5=1, config_6=1, config_7=8)
    if PARTIAL:
        l = tl.sum(l.reshape((BM,4)),1)
    inv_l = 1.0 / l
    result = acc * inv_l[:, None]
    osm = tle.gpu.alloc((BM, D), O.dtype.element_ty, layout=QO_SHARED)
    osm.store(result.to(O.dtype.element_ty))
    tle.gpu.metax.barrier_shared()
    out = tle.gpu.set_layout(osm.load(), COPY)
    op = O + b * OB + h * OH + rows[:, None] * OS + dims[None, :]
    tl.store(tle.gpu.set_layout(op, COPY), out, rows[:,None] < S)
    if RAW:
        logsum = (m * SCALE + tl.log2(l)) * 0.6931471805599453
    else:
        logsum = (m + tl.log2(l)) * 0.6931471805599453
    tl.store(LSE + bh * S + rows, logsum, rows < S)


def _launch_n64(q,k,v,out=None,lse=None,scale=None,causal=False,block_m=None,unroll=None,pv_n=4):
    if q.ndim!=4 or q.shape!=k.shape or q.shape!=v.shape:
        raise ValueError('Matching BHSD inputs required')
    b,h,s,d=q.shape
    if s%64 or d not in (64,128) or any(x.dtype!=torch.float16 or x.stride(-1)!=1 or x.device!=q.device for x in (q,k,v)):
        raise ValueError('Requires FP16 D64/D128 and lengths divisible by 64')
    if not q.is_cuda or s <= 0 or b <= 0 or h <= 0:
        raise ValueError('Requires nonempty GPU inputs')
    bm=block_m or (64 if s<=256 or (s==512 and (causal or d==64)) else 128)
    if unroll is None: unroll=1 if causal else 2
    if bm not in (64,128):
        raise ValueError('BM must be 64 or 128')
    if unroll not in (1,2,4) or pv_n not in (1,2,4):
        raise ValueError('Unsupported loop unroll or PV MMA shape')
    if out is None: out=torch.empty_like(q)
    if lse is None: lse=torch.empty((b,h,s),device=q.device,dtype=torch.float32)
    if out.shape!=q.shape or out.dtype!=q.dtype or out.stride(-1)!=1 or out.device!=q.device:
        raise ValueError('Invalid output')
    if lse.shape!=(b,h,s) or lse.dtype!=torch.float32 or not lse.is_contiguous() or lse.device!=q.device:
        raise ValueError('Invalid LSE')
    scale=d**-0.5 if scale is None else scale
    _flash_fwd_n64_kernel[(triton.cdiv(s,bm),b*h)](
        q,k,v,out,lse,h,s,d,bm,bool(causal),unroll,b*h,
        *q.stride()[:3],*k.stride()[:3],*v.stride()[:3],*out.stride()[:3],
        MMA_GROUP=1,SCALE=float(scale*math.log2(math.e)),RAW=(d==64 and causal and s>=1024 and scale>0),PARTIAL=True,
        **_layouts_n64(bm,d,pv_n),num_warps=4,num_stages=2,pipeline='basic',scenario='mla')
    return out,lse

# Explicit D64/N128 path: K32 fragments and early output rescaling.
def _layouts_n128(bm=128, d=128, pv_n=4, bn=128):
    qk = tle.gpu.metax.MmaEncoding((2, 0), (4, 1), (1, 1, 8), col_major=True)
    pv = tle.gpu.metax.MmaEncoding((2, 0), (4, 1), (1, pv_n, 4), col_major=True)
    copy = tle.gpu.BlockEncoding((1, 8), (8, 8), (4, 1), (1, 0))
    vcopy = tle.gpu.distributed_linear_layout(
        reg_bases=([[0,1],[0,2],[0,4]] if d==128 else [[0,1],[0,2]])+[[1,0],[2,0]]+([[64,0]] if bn==128 else []),
        lane_bases=[[0,d//16],[0,d//8],[0,d//4],[0,d//2],[4,0],[32,0]],
        warp_bases=[[8, 0], [16, 0]], block_bases=[], shape=[bn, d])
    k_shared = tle.gpu.shared_linear_layout(offset_bases=[
        [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0],
        [8, 1], [16, 2], [32, 4], [0, 8], [0, 16], [0, 32]] + ([[64,0]] if d==128 else [])+([[0,64]] if bn==128 else []), alignment=16)
    v_shared = tle.gpu.shared_linear_layout(offset_bases=[
        [1, 0], [2, 0], [0, 4], [0, 8], [0, 16], [0, 32],
        [0, 1], [0, 2], [4, 0], [8, 0], [16, 0], [32, 0]] + ([[0,64]] if d==128 else [])+([[64,0]] if bn==128 else []), alignment=16)
    # Flatten k6's [M, D/64, 64] SwizzledSharedLayout(8,1,8,[2,0,1]).
    qo_shared = tle.gpu.shared_linear_layout(offset_bases=[
        [0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32],
        [1, 8], [2, 16], [4, 32], [8, 0], [16, 0], [32, 0]] + ([[64,0]] if bm==128 else []) + ([[0,64]] if d==128 else []), alignment=16)
    psum = tle.gpu.distributed_linear_layout(
        reg_bases=[[64,0,0]] if bm==128 else [],
        lane_bases=[[1,0,0],[2,0,0],[4,0,0],[8,0,0],[0,0,1],[0,0,2]],
        warp_bases=[[16,0,0],[32,0,0]], block_bases=[], shape=[bm,1,4])
    psum_row = tle.gpu.SlicedEncoding(1, tle.gpu.SlicedEncoding(2, psum))
    pair = tle.gpu.distributed_linear_layout(
        reg_bases=[[0,0,0,1]]+([[64,0,0,0]] if bm==128 else []),
        lane_bases=[[1,0,0,0],[2,0,0,0],[4,0,0,0],[8,0,0,0],[0,0,1,0],[0,0,2,0]],
        warp_bases=[[16,0,0,0],[32,0,0,0]], block_bases=[], shape=[bm,1,4,2])
    splits=[]
    for n in (4,8,16,32):
        registers=[[0,0,0,1 << j,0] for j in range((n//2).bit_length()-1)]
        registers += [[0,0,0,0,1]]+([[64,0,0,0,0]] if bm==128 else [])
        splits.append(tle.gpu.distributed_linear_layout(
            reg_bases=registers,
            lane_bases=[[1,0,0,0,0],[2,0,0,0,0],[4,0,0,0,0],[8,0,0,0,0],[0,0,1,0,0],[0,0,2,0,0]],
            warp_bases=[[16,0,0,0,0],[32,0,0,0,0]], block_bases=[], shape=[bm,1,4,n//2,2]))
    return dict(O_PAIR=_o_pair_layout(bm, d), SPLITS=tuple(splits), PAIR=pair, PSUM=psum, PSUM_ROW=psum_row, COPY=copy, VCOPY=vcopy, K_SHARED=k_shared, V_SHARED=v_shared,
                QO_SHARED=qo_shared, QK_A=tle.gpu.metax.DotOperandEncoding(0, qk),
                QK_B=tle.gpu.metax.DotOperandEncoding(1, qk), PV_MMA=pv,
                PV_A=tle.gpu.metax.DotOperandEncoding(0, pv),
                PV_B=tle.gpu.metax.DotOperandEncoding(1, pv))


@triton.jit
def _split_k32_n128(x):
    BM: tl.constexpr = x.shape[0]
    if x.shape[1] == 128:
        lo, hi = tl.split(x.reshape((BM,2,64)).permute(0,2,1))
        a,b = _split_k32_n128(lo)
        c,d = _split_k32_n128(hi)
        return a,b,c,d
    else:
        lo,hi=tl.split(x.reshape((BM,2,32)).permute(0,2,1))
        return lo,hi


@triton.jit
def _reg_halves_n128(x, SPLITS: tl.constexpr):
    n: tl.constexpr = x.shape[3]
    if n == 32:
        idx: tl.constexpr = 3
    elif n == 16:
        idx: tl.constexpr = 2
    elif n == 8:
        idx: tl.constexpr = 1
    else:
        idx: tl.constexpr = 0
    carrier = x.reshape((x.shape[0],1,4,2,n//2)).permute(0,1,2,4,3)
    carrier = tle.gpu.set_layout(carrier,SPLITS[idx])
    return tl.split(carrier)


@triton.layout_tune()
@triton.jit
def _flash_fwd_n128_kernel(
    Q, K, V, O, LSE, H: tl.constexpr,
    S: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, CAUSAL: tl.constexpr, UNROLL: tl.constexpr, HEADS: tl.constexpr,
    QB: tl.constexpr, QH: tl.constexpr, QS: tl.constexpr,
    KB: tl.constexpr, KH: tl.constexpr, KS: tl.constexpr,
    VB: tl.constexpr, VH: tl.constexpr, VS: tl.constexpr,
    OB: tl.constexpr, OH: tl.constexpr, OS: tl.constexpr,
    MMA_GROUP: tl.constexpr,
    SCALE: tl.constexpr, RAW: tl.constexpr, PARTIAL: tl.constexpr,
    PSUM: tl.constexpr, PSUM_ROW: tl.constexpr, PAIR: tl.constexpr, SPLITS: tl.constexpr,
    COPY: tl.constexpr, VCOPY: tl.constexpr,
    K_SHARED: tl.constexpr, V_SHARED: tl.constexpr, QO_SHARED: tl.constexpr,
    QK_A: tl.constexpr, QK_B: tl.constexpr,
    O_PAIR: tl.constexpr, PV_MMA: tl.constexpr, PV_A: tl.constexpr, PV_B: tl.constexpr,
):
    m_block = tl.program_id(0)
    bh = tl.program_id(1)
    if CAUSAL:
        linear = m_block + triton.cdiv(S,BM)*bh
        bh = linear % HEADS
        m_block = triton.cdiv(S,BM)-1-linear//HEADS
    b, h = bh // H, bh % H
    rows = m_block * BM + tl.arange(0, BM)
    dims = tl.arange(0, D)
    qptr = Q + b * QB + h * QH + rows[:, None] * QS + dims[None, :]
    qptr = tle.gpu.set_layout(qptr, COPY)
    qreg = tl.load(qptr, rows[:,None] < S, other=0.)
    qsm = tle.gpu.alloc((BM, D), Q.dtype.element_ty, layout=QO_SHARED)
    qsm.store(qreg)
    tle.gpu.metax.barrier_shared()
    q = tle.gpu.set_layout(qsm.load(), QK_A)
    qparts = _split_k32_n128(q)
    tle.gpu.metax.barrier_shared()

    ksm = tle.gpu.alloc((D, BN), K.dtype.element_ty, layout=K_SHARED)
    vsm = tle.gpu.alloc((BN, D), V.dtype.element_ty, layout=V_SHARED)
    blocks = S // BN
    if CAUSAL:
        if BM >= BN:
            blocks = tl.minimum(blocks, (m_block+1)*(BM//BN))
        else:
            blocks = tl.minimum(blocks, ((m_block+1)*BM+BN-1)//BN)
    first = 0 if CAUSAL else blocks-1
    n = first * BN + tl.arange(0, BN)
    kp = K + b * KB + h * KH + n[:, None] * KS + dims[None, :]
    kreg = tl.load(tle.gpu.set_layout(kp, COPY))
    acc = tle.gpu.set_layout(tl.zeros((BM, D), tl.float32), PV_MMA)
    m = tl.full((BM,), -float('inf'), tl.float32)
    if PARTIAL:
        l = tle.gpu.set_layout(tl.zeros((BM,1,4),tl.float32), PSUM)
    else:
        l = tl.zeros((BM,), tl.float32)
    for iteration in tl.range(0,blocks,loop_unroll_factor=UNROLL):
        block = iteration if CAUSAL else blocks-1-iteration
        n = block * BN + tl.arange(0, BN)
        ksm.store(kreg.permute(1, 0))
        vp = V + b * VB + h * VH + n[:, None] * VS + dims[None, :]
        vreg = tl.load(tle.gpu.set_layout(vp, VCOPY))
        tle.gpu.metax.barrier_shared()
        score = tl.zeros((BM, BN), tl.float32)
        current_k = tle.gpu.set_layout(ksm.subslice(0, 32, dim=0).load(), QK_B)
        for ki in tl.static_range(D//32):
            if ki + 1 < D//32:
                next_k = tle.gpu.set_layout(ksm.subslice((ki + 1) * 32, 32, dim=0).load(), QK_B)
            qfragment = tle.gpu.set_layout(qparts[ki], QK_A)
            score = tl.dot(qfragment, current_k, score, input_precision='tf32')
            if ki + 1 < D//32:
                current_k = next_k
        vsm.store(vreg)
        next_block = block+1 if CAUSAL else block-1
        next_n = next_block * BN + tl.arange(0, BN)
        kp = K + b * KB + h * KH + next_n[:, None] * KS + dims[None, :]
        # Publish V and finish current K reads before the next K prefetch.
        tle.gpu.metax.barrier_shared()
        if BM == 64:
            kreg = tl.load(tle.gpu.set_layout(kp, COPY), mask=(next_block < blocks) if CAUSAL else (block > 0), other=0.)
        if not RAW:
            score = score * SCALE
        if CAUSAL:
            if block >= m_block*BM//BN:
                score = tl.where(rows[:,None] >= n[None,:], score, -float('inf'))
        new_m = tl.maximum(m, tl.max(score, axis=1))
        stable_m = new_m
        if BM == 128:
            kreg = tl.load(tle.gpu.set_layout(kp, COPY), mask=(next_block < blocks) if CAUSAL else (block > 0), other=0.)
        if RAW:
            alpha = tl.exp2((m - stable_m) * SCALE)
        else:
            alpha = tl.exp2(m - stable_m)
        weights = tle.gpu.set_layout(tl.broadcast_to(alpha[:, None], BM, D), O_PAIR)
        scaled_acc = tle.gpu.set_layout(weights * acc, O_PAIR)
        acc = tle.gpu.set_layout(scaled_acc, PV_MMA)
        tle.gpu.metax.sched_bound()
        if RAW:
            prob = tl.exp2(tl.fma(score, SCALE, -new_m[:, None] * SCALE))
        else:
            prob = tl.exp2(score - stable_m[:, None])
        if PARTIAL:
            values = prob.reshape((BM,BN//16,4,4)).permute(0,2,1,3).reshape((BM,1,4,BN//4))
            a_partial = tle.gpu.set_layout(alpha,PSUM_ROW)
            previous = l * a_partial[:,None,None]
            if BN == 128:
                lo16,hi16=_reg_halves_n128(values,SPLITS)
                values=lo16+hi16
            lo8, hi8 = _reg_halves_n128(values,SPLITS)
            a4,b4 = _reg_halves_n128(lo8,SPLITS)
            c4,d4 = _reg_halves_n128(hi8,SPLITS)
            a2,b2 = _reg_halves_n128(a4,SPLITS)
            c2,d2 = _reg_halves_n128(b4,SPLITS)
            e2,f2 = _reg_halves_n128(c4,SPLITS)
            g2,h2 = _reg_halves_n128(d4,SPLITS)
            pairs = (a2,b2,c2,d2,e2,f2,g2,h2)
            s0 = tle.gpu.set_layout(pairs[0],PAIR) + tle.gpu.set_layout(pairs[1],PAIR)
            s1 = tle.gpu.set_layout(pairs[2],PAIR) + tle.gpu.set_layout(pairs[3],PAIR)
            s2 = tle.gpu.set_layout(pairs[4],PAIR) + tle.gpu.set_layout(pairs[5],PAIR)
            s3 = tle.gpu.set_layout(pairs[6],PAIR) + tle.gpu.set_layout(pairs[7],PAIR)
            pair_sum = (s0+s1)+(s2+s3)
            xsum,ysum = tl.split(pair_sum)
            l = previous + tle.gpu.set_layout(xsum+ysum,PSUM)
        else:
            l = l * alpha + tl.sum(prob, axis=1)
        m = new_m
        # P must keep its producing lanes; verify this conversion in generated IR.
        p = tle.gpu.set_layout(prob.to(V.dtype.element_ty), PV_A)
        pparts = _split_k32_n128(p)
        for pi in tl.static_range(BN//32):
            vl = tle.gpu.set_layout(vsm.subslice((pi * 32, 0), (32, 64)).load(), PV_B)
            if D == 128:
                vh = tle.gpu.set_layout(vsm.subslice((pi * 32, 64), (32, 64)).load(), PV_B)
                vf = tl.join(vl, vh).permute(0, 2, 1).reshape((32, 128))
            else:
                vf = vl
            vf = tle.gpu.set_layout(vf, PV_B)
            pf = tle.gpu.set_layout(pparts[pi], PV_A)
            acc = tl.dot(pf, vf, acc, input_precision='tf32')
        tle.gpu.metax.iglp(config_0=2, config_1=16, config_2=MMA_GROUP,
                           config_5=1, config_6=1, config_7=8)
    if PARTIAL:
        l = tl.sum(l.reshape((BM,4)),1)
    inv_l = 1.0 / l
    result = acc * inv_l[:, None]
    osm = tle.gpu.alloc((BM, D), O.dtype.element_ty, layout=QO_SHARED)
    osm.store(result.to(O.dtype.element_ty))
    tle.gpu.metax.barrier_shared()
    out = tle.gpu.set_layout(osm.load(), COPY)
    op = O + b * OB + h * OH + rows[:, None] * OS + dims[None, :]
    tl.store(tle.gpu.set_layout(op, COPY), out, rows[:,None] < S)
    if RAW:
        logsum = (m * SCALE + tl.log2(l)) * 0.6931471805599453
    else:
        logsum = (m + tl.log2(l)) * 0.6931471805599453
    tl.store(LSE + bh * S + rows, logsum, rows < S)


def _launch_n128(q,k,v,out=None,lse=None,scale=None,causal=False,block_m=None,unroll=None,pv_n=4,bn=128):
    if q.ndim!=4 or q.shape!=k.shape or q.shape!=v.shape:
        raise ValueError('Matching BHSD inputs required')
    b,h,s,d=q.shape
    if s%64 or d not in (64,128) or any(x.dtype!=torch.float16 or x.stride(-1)!=1 or x.device!=q.device for x in (q,k,v)):
        raise ValueError('Requires FP16 D64/D128 and lengths divisible by 64')
    if not q.is_cuda or s <= 0 or b <= 0 or h <= 0:
        raise ValueError('Requires nonempty GPU inputs')
    if d!=64 or bn!=128 or s<1024 or s%bn: raise ValueError('N128 path requires D64 and S>=1024 divisible by 128')
    bm=block_m or (64 if s<=256 or (s==512 and (causal or d==64)) else 128)
    if unroll is None: unroll=1 if causal else 2
    if bm not in (64,128):
        raise ValueError('BM must be 64 or 128')
    if unroll not in (1,2,4) or pv_n not in (1,2,4):
        raise ValueError('Unsupported loop unroll or PV MMA shape')
    if out is None: out=torch.empty_like(q)
    if lse is None: lse=torch.empty((b,h,s),device=q.device,dtype=torch.float32)
    if out.shape!=q.shape or out.dtype!=q.dtype or out.stride(-1)!=1 or out.device!=q.device:
        raise ValueError('Invalid output')
    if lse.shape!=(b,h,s) or lse.dtype!=torch.float32 or not lse.is_contiguous() or lse.device!=q.device:
        raise ValueError('Invalid LSE')
    scale=d**-0.5 if scale is None else scale
    _flash_fwd_n128_kernel[(triton.cdiv(s,bm),b*h)](
        q,k,v,out,lse,h,s,d,bm,bn,bool(causal),unroll,b*h,
        *q.stride()[:3],*k.stride()[:3],*v.stride()[:3],*out.stride()[:3],
        MMA_GROUP=1,SCALE=float(scale*math.log2(math.e)),RAW=(d==64 and causal and s>=1024 and scale>0),PARTIAL=True,
        **_layouts_n128(bm,d,pv_n,bn),num_warps=4,num_stages=2,pipeline='basic',scenario='mla')
    return out,lse

# Public entry: keep the validated N64/N128 shape dispatch.
def implementation_for(q,k,v,causal=False,block_m=None,num_stages=2,pipeline='cpasync',num_warps=4):
    specialized=(
        q.ndim==4 and q.shape[2] in (64,128,256,512,1024,2048,4096,8192,16384,32768)
        and q.shape[3] in (64,128)
        and k.shape==q.shape and v.shape==q.shape
        and q.dtype==torch.float16 and k.dtype==q.dtype and v.dtype==q.dtype
        and block_m is None and num_stages==2
        and pipeline=='cpasync' and num_warps==4
        and all(x.stride(-1)==1 and x.device==q.device for x in (q,k,v))
    )
    if specialized:
        return 'v60_explicit_n128' if q.shape[3]==64 and q.shape[2]>=1024 else 'v60_explicit_n64'
    return 'generic_k2'

def launch_flash_fwd(q,k,v,out=None,lse=None,scale=None,causal=False,block_m=None,
                     num_stages=2,pipeline='cpasync',num_warps=4):
    name=implementation_for(q,k,v,causal,block_m,num_stages,pipeline,num_warps)
    if name=='v60_explicit_n128':
        return _launch_n128(q,k,v,out=out,lse=lse,scale=scale,causal=causal)
    if name=='v60_explicit_n64':
        return _launch_n64(q,k,v,out=out,lse=lse,scale=scale,causal=causal)
    return _launch_generic(q,k,v,out=out,lse=lse,scale=scale,causal=causal,
                                   block_m=block_m,num_stages=num_stages,
                                   pipeline=pipeline,num_warps=num_warps)

# FP32 correctness reference; bounded score storage and bottom-right causal mask.
def reference_attention(q, k, v, scale=None, causal=False):
    """FP32 reference with bounded score storage and bottom-right causal masking."""
    scale = q.shape[-1]**-0.5 if scale is None else scale
    seq_q, seq_k = q.shape[-2], k.shape[-2]
    outputs, log_sums = [], []
    k_float = k.float().transpose(-1, -2)
    v_float = v.float()
    columns = torch.arange(seq_k, device=q.device)
    for start in range(0, seq_q, 128):
        stop = min(start + 128, seq_q)
        scores = torch.matmul(q[:, :, start:stop].float(), k_float) * scale
        if causal:
            rows = torch.arange(start, stop, device=q.device)
            mask = columns[None, :] <= rows[:, None] + seq_k - seq_q
            scores.masked_fill_(~mask, -float("inf"))
        lse = torch.logsumexp(scores, dim=-1)
        valid = torch.isfinite(lse)
        probabilities = torch.exp(scores - torch.where(valid, lse, 0.0)[..., None])
        outputs.append(torch.matmul(probabilities, v_float).to(q.dtype))
        log_sums.append(torch.where(valid, lse, float("inf")))
    return torch.cat(outputs, dim=-2), torch.cat(log_sums, dim=-1)



# Provenance of the original v54 bundle; current source_sha256 is computed at runtime.
V54_SOURCE_SHA256 = {'10-maca-flash-fwd-fused-single-kernel_2.py': '7ebf8686c42d6f3c7ec58ec6a2626d2772148b8a754a5d1fb573298bbbf74643', 'flash_fwd_k2_explicit.py': '98ee75739e9da1dfe2e4f9eafa1c6c0bedee43cb9986ee45cf2709fa5e79e482', 'flash_fwd_k2_explicit_n128.py': 'ec2958511f6efb6c650af6064c74f91be1e5d959fbe200ff8cb0c50f22236f36', 'flash_fwd_k2.py': '4ace9b7eb836d52d8cac086953ef7de8334e6f5fd027f17c86be988f95a71eb9'}


def _make_case_inputs(batch, heads, seq_q, seq_k, dimension, dtype, layout, seed):
    """Input conversion is completed before correctness checks and timing."""
    rng = torch.Generator(device="cuda").manual_seed(seed)
    if layout == "native":
        q, k, v = (
            torch.randn((batch, heads, length, dimension), device="cuda", dtype=dtype, generator=rng)
            for length in (seq_q, seq_k, seq_k)
        )
        qf, kf, vf = (tensor.transpose(1, 2).contiguous() for tensor in (q, k, v))
    else:
        qf, kf, vf = (
            torch.randn((batch, length, heads, dimension), device="cuda", dtype=dtype, generator=rng)
            for length in (seq_q, seq_k, seq_k)
        )
        q, k, v = (tensor.transpose(1, 2) for tensor in (qf, kf, vf))
    return q, k, v, qf, kf, vf


def _assert_outputs(out, lse, expected_out, expected_lse):
    atol, rtol = (2e-3, 1e-2) if out.dtype == torch.float16 else (3e-2, 3e-2)
    errors = []
    for actual, expected in ((out, expected_out), (lse, expected_lse)):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        finite = torch.isfinite(actual) & torch.isfinite(expected)
        delta = (actual.float()[finite] - expected.float()[finite]).abs()
        errors.append(delta.max().item() if delta.numel() else 0.0)
    return errors


def _graph_time_ms(graph, repetitions):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / repetitions


def _percentile(values, fraction):
    return sorted(values)[int((len(values) - 1) * fraction)]


def _run_case(args, dimension, causal, sequence, flash_forward):
    seq_k = sequence if args.kv_len is None else args.kv_len
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    q, k, v, qf, kf, vf = _make_case_inputs(
        args.batch, args.heads, sequence, seq_k, dimension, dtype, args.layout, args.seed)
    out = torch.empty_like(q)
    lse = torch.empty((args.batch, args.heads, sequence), device=q.device, dtype=torch.float32)
    scale = dimension ** -0.5

    def candidate():
        return launch_flash_fwd(q, k, v, out=out, lse=lse, scale=scale, causal=causal)

    def official():
        return flash_forward(qf, kf, vf, 0.0, scale, causal, (-1, -1))

    candidate()  # Compile and select layouts outside the timed region.
    if args.reference == "torch":
        expected_out, expected_lse = reference_attention(q, k, v, scale=scale, causal=causal)
    else:
        reference = official()
        expected_out, expected_lse = reference[0].transpose(1, 2), reference[5]
    errors = _assert_outputs(out, lse, expected_out, expected_lse)
    row = dict(d=dimension, causal=causal, sequence_length=sequence, sequence_length_k=seq_k,
               batch=args.batch, heads=args.heads, dtype=args.dtype, layout=args.layout,
               implementation=implementation_for(q, k, v, causal), accuracy_ok=True,
               max_output_error=errors[0], max_lse_error=errors[1])
    raw = dict(d=dimension, causal=causal, sequence_length=sequence, sequence_length_k=seq_k,
               q_strides=list(q.stride()), k_strides=list(k.stride()), v_strides=list(v.stride()))
    if not args.benchmark:
        return row, raw

    for _ in range(args.warmup):
        candidate()
        official()
    pilots = []
    for launch in (candidate, official):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(4):
            launch()
        stop.record()
        stop.synchronize()
        pilots.append(start.elapsed_time(stop) / 4)
    repetitions = max(1, min(512, int(args.target_ms / max(pilots))))
    graphs = []
    for name, launch in (("k2", candidate), ("flash", official)):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repetitions):
                launch()
        graph.replay()
        graphs.append((name, graph))
    torch.cuda.synchronize()
    samples = {"k2": [], "flash": []}
    for round_no in range(args.rounds):
        for name, graph in (graphs if round_no % 2 == 0 else reversed(graphs)):
            samples[name].append(_graph_time_ms(graph, repetitions))
    row.update(k2_ms=statistics.median(samples["k2"]),
               flash_attn_ms=statistics.median(samples["flash"]), graph_repetitions=repetitions,
               k2_p10_ms=_percentile(samples["k2"], .1), k2_p90_ms=_percentile(samples["k2"], .9),
               flash_p10_ms=_percentile(samples["flash"], .1), flash_p90_ms=_percentile(samples["flash"], .9))
    row["speedup_flash_over_k2"] = row["flash_attn_ms"] / row["k2_ms"]
    # Check the graph-replayed result, not just the first ordinary launch.
    errors = _assert_outputs(out, lse, expected_out, expected_lse)
    row.update(max_output_error=errors[0], max_lse_error=errors[1])
    raw.update(samples_ms=samples, pilot_ms=pilots, repetitions=repetitions)
    return row, raw


def _write_markdown(path, rows, args):
    lines = [f"# {VERSION}: {args.layout}", "",
             f"B={args.batch}, H={args.heads}, {args.dtype}; correctness reference={args.reference}.", ""]
    if args.benchmark:
        lines += [f"{args.rounds} alternating GPU graph rounds, target {args.target_ms:g} ms; no L2 flush.",
                  "Ratio = official ms / k2 ms; greater than 1 means k2 is faster.", "",
                  "| D | causal | Sq | Sk | k2 ms | Official ms | Ratio | Max O error | Max LSE error | Accuracy | Path |",
                  "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|"]
        for row in rows:
            numeric = [f"{row[key]:.6f}" if key in row else "-" for key in
                       ("k2_ms", "flash_attn_ms", "speedup_flash_over_k2", "max_output_error", "max_lse_error")]
            lines.append(f"| {row['d']} | {row['causal']} | {row['sequence_length']} | {row['sequence_length_k']} | "
                         + " | ".join(numeric) + f" | {row['accuracy_ok']} | {row.get('implementation', '-')} |")
    else:
        lines += ["| D | causal | Sq | Sk | Accuracy | Max O error | Max LSE error |",
                  "|---:|:---:|---:|---:|:---:|---:|---:|"]
        for row in rows:
            lines.append(f"| {row['d']} | {row['causal']} | {row['sequence_length']} | {row['sequence_length_k']} | "
                         f"{row['accuracy_ok']} | {row.get('max_output_error', '-')} | {row.get('max_lse_error', '-')} |")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", action="store_true", help="check correctness and benchmark against official flash-attn")
    parser.add_argument("--all-shapes", action="store_true", help="D64/D128 x dense/causal x 10 lengths (40 cases)")
    parser.add_argument("--seq-len", "--lengths", nargs="+", type=int, help="default: 4096, or 64..32768 with --all-shapes")
    parser.add_argument("--kv-len", type=int, help="default: same as Q; unequal lengths use generic k2")
    parser.add_argument("--head-dim", type=int, choices=(64, 128), default=128)
    parser.add_argument("--causal", action="store_true", help="causal for a selected case; --all-shapes tests both modes")
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--layout", choices=("native", "bshd"), default="native", help="native: contiguous BHSD; bshd: BHSD transpose views")
    parser.add_argument("--reference", choices=("flash", "torch"), default="flash", help="correctness reference; benchmark always times official flash-attn")
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--target-ms", "--rep-ms", "--rep", dest="target_ms", type=float, default=40.)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("fa_fwd_benchmark.csv"))
    args = parser.parse_args()
    if args.seq_len is None:
        args.seq_len = list(DEFAULT_LENGTHS) if args.all_shapes else [4096]
    if min(args.batch, args.heads, args.rounds, args.target_ms, *args.seq_len) <= 0 or args.warmup < 0:
        parser.error("shapes, rounds and target-ms must be positive; warmup must be nonnegative")
    if args.kv_len is not None and args.kv_len <= 0:
        parser.error("kv-len must be positive")
    if not ENABLED:
        parser.error("Set FLAGTREE_COMMON_IR=1 before starting Python")
    if not torch.cuda.is_available():
        parser.error("A MetaX GPU is required")
    if triton.runtime.driver.active.get_current_target().backend != "maca":
        parser.error("This kernel requires the MACA backend")
    torch.set_num_threads(1)
    flash_forward = None
    flash_version = None
    if args.benchmark or args.reference == "flash":
        import flash_attn
        from flash_attn.flash_attn_interface import _flash_attn_forward
        flash_forward = _flash_attn_forward
        flash_version = flash_attn.__version__
    dimensions = (64, 128) if args.all_shapes else (args.head_dim,)
    modes = (False, True) if args.all_shapes else (args.causal,)
    columns = ["d", "causal", "sequence_length", "sequence_length_k", "batch", "heads", "dtype", "layout",
               "k2_ms", "flash_attn_ms", "speedup_flash_over_k2", "max_output_error", "max_lse_error", "accuracy_ok",
               "implementation", "graph_repetitions", "k2_p10_ms", "k2_p90_ms", "flash_p10_ms", "flash_p90_ms", "error"]
    rows, raw = [], []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"{VERSION}; GPU={torch.cuda.get_device_name()}; layout={args.layout}; benchmark={args.benchmark}", flush=True)
    if args.benchmark:
        print("Ratio = official ms / k2 ms; >1 means k2 is faster", flush=True)
    with args.output.open("w", newline="") as handle, torch.inference_mode():
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for sequence in args.seq_len:
            for dimension in dimensions:
                for causal in modes:
                    print(f"CASE D={dimension} causal={causal} Sq={sequence}", flush=True)
                    try:
                        row, record = _run_case(args, dimension, causal, sequence, flash_forward)
                    except Exception:
                        row = dict(d=dimension, causal=causal, sequence_length=sequence,
                                   sequence_length_k=args.kv_len or sequence, accuracy_ok=False, error=traceback.format_exc())
                        record = dict(error=row["error"])
                        print(row["error"], flush=True)
                    writer.writerow(row)
                    handle.flush()
                    rows.append(row)
                    raw.append(record)
                    args.output.with_suffix(".samples.json").write_text(json.dumps(raw, indent=2) + "\n")
                    if row["accuracy_ok"]:
                        timing = (f"k2={row['k2_ms']:.6f} ms official={row['flash_attn_ms']:.6f} ms "
                                  f"ratio={row['speedup_flash_over_k2']:.4f}; ") if args.benchmark else ""
                        print(f"PASS {timing}O_error={row['max_output_error']:.6g} LSE_error={row['max_lse_error']:.6g} "
                              f"path={row['implementation']}", flush=True)
                    torch.cuda.empty_cache()
    passed = sum(row["accuracy_ok"] for row in rows)
    metadata = dict(version=VERSION, source=str(Path(__file__).resolve()),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    v54_source_sha256=V54_SOURCE_SHA256, args=vars(args),
                    visible_devices=os.environ.get("MACA_VISIBLE_DEVICES"),
                    device=torch.cuda.get_device_name(), torch_version=torch.__version__, triton_version=triton.__version__,
                    flash_attn_version=flash_version, total_cases=len(rows), passed=passed,
                    method="alternating fixed GPU graphs; compilation, layout selection and input conversion excluded; no L2 flush")
    args.output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    _write_markdown(args.output.with_suffix(".md"), rows, args)
    print(f"DONE {passed}/{len(rows)} passed; CSV={args.output}; table={args.output.with_suffix('.md')}", flush=True)
    if passed != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()


