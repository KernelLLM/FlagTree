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

"""BF16 BSND attention on Ascend 910C with a persistent Cube and TLE Vector stages."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Union

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
import triton.language.extra.cann.extension as al

from triton.experimental.tle.language.dsa.ascend import (
    PIPE,
    sub_vec_id,
    sync_block_set,
    sync_block_wait,
)


class _Row:
    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD
    bitcode = str(Path(__file__).with_name('reduce.bc').resolve())

    def __init__(self, src, out=None):
        assert src.dtype == tl.float32 and src.numel.value == 8192
        assert len(out) == 3
        for x, n in zip(out, (1024, 128, 16)):
            assert x.dtype == tl.float32 and x.numel.value == n


@al.register_custom_op
class _bsnd_rowmax(_Row):
    symbol = "custom_bsnd_rowmax_f32"


@triton.jit
def bsnd_rowmax(x):
    tl.static_assert(x.shape[0] == 16 and x.shape[1] == 512)
    a = tl.zeros((1024,), tl.float32)
    b = tl.zeros((128,), tl.float32)
    y = tl.zeros((16,), tl.float32)
    _, _, result = al.custom("_bsnd_rowmax", tl.reshape(x, (8192,)), out=[a, b, y])
    return result


@al.register_custom_op
class _bsnd_rowsum(_Row):
    symbol = "custom_bsnd_rowsum_f32"


@triton.jit
def bsnd_rowsum(x):
    tl.static_assert(x.shape[0] == 16 and x.shape[1] == 512)
    a = tl.zeros((1024,), tl.float32)
    b = tl.zeros((128,), tl.float32)
    y = tl.zeros((16,), tl.float32)
    _, _, result = al.custom("_bsnd_rowsum", tl.reshape(x, (8192,)), out=[a, b, y])
    return result


@triton.jit
def _max_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _pack_bsnd_to_bnsd_kernel(
    SRC,
    DST,
    SCALE,
    B,
    H: tl.constexpr,
    S,
    S_PAD,
    D: tl.constexpr,
    sSb,
    sSs,
    sSh,
    APPLY_SCALE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    n_sb = tl.cdiv(S_PAD, BLOCK_S)
    total_tasks = B * H * n_sb
    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, D)

    for task in range(pid, total_tasks, NUM_CORES):
        sb = task % n_sb
        bh = task // n_sb
        h = bh % H
        b = bh // H

        s_idx = sb * BLOCK_S + offs_s
        mask = s_idx[:, None] < S
        src_ptrs = (
            SRC
            + b.to(tl.int64) * sSb
            + h.to(tl.int64) * sSh
            + s_idx[:, None].to(tl.int64) * sSs
            + offs_d[None, :]
        )
        x = tl.load(src_ptrs, mask=mask, other=0.0)
        if APPLY_SCALE:
            x = (x.to(tl.float32) * SCALE).to(DST.dtype.element_ty)

        dst_base = DST + (bh.to(tl.int64) * S_PAD + sb * BLOCK_S) * D
        dst_ptrs = dst_base + offs_s[:, None].to(tl.int64) * D + offs_d[None, :]
        tl.store(dst_ptrs, x, mask=s_idx[:, None] < S_PAD)


@al.register_custom_op
class _bsnd_cube:
    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_FIX
    mode = al.MODE.SIMD
    bitcode = str(Path(__file__).with_name("bsnd_cube.bc").resolve())
    symbol = "bsnd_cube"

    def __init__(self, q, k, v, sc, p, pv, n, out=None):
        assert len(out) == 1 and n.dtype == tl.int32

@triton.jit
def _vec_softmax_stage(
    scratch,
    prob,
    state_buf,
    valid_cols,
    begin,
    q_base_sub,
    diag_shift,
    slot,
    vf,
    BM: tl.constexpr,
    BS: tl.constexpr,
    VM: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    sync_block_wait("cube", "vector", slot, PIPE.PIPE_FIX, PIPE.PIPE_S)
    cols = tl.arange(0, BS)[None, :]
    if IS_CAUSAL:
        all_valid = (valid_cols == BS) & (begin + BS <= q_base_sub + diag_shift + 1)
    else:
        all_valid = valid_cols == BS

    if all_valid:
        # Each Vector core owns 64 rows. Issue two independent score loads
        # before doing the row reductions. Keep the masked tail single-buffered.
        tl.static_assert(BM % (4 * VM) == 0)
        for base in tle.dsa.pipeline(0, BM // 2, 2 * VM, num_stages=2):
            rows = vf + base + tl.arange(0, VM)
            first = rows[:, None] * BS + cols
            score0 = tl.load(scratch + first, volatile=True)
            score1 = tl.load(scratch + first + VM * BS, volatile=True)
            for part in tl.static_range(2):
                vs = base + part * VM
                offs = first + part * VM * BS
                score = score0 if part == 0 else score1

                mv = tle.dsa.subview(state_buf, [0, vs], [1, VM], [1, 1])
                lv = tle.dsa.subview(state_buf, [1, vs], [1, VM], [1, 1])
                av = tle.dsa.subview(state_buf, [2 + slot, vs], [1, VM], [1, 1])
                old_m = tl.reshape(tle.dsa.to_tensor(mv, writable=False), (VM,))
                old_l = tl.reshape(tle.dsa.to_tensor(lv, writable=False), (VM,))

                row_m = bsnd_rowmax(score)
                new_m = _max_nan(old_m, row_m)
                if HAS_SINK:
                    safe_m = new_m
                else:
                    safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
                p = tl.exp(score - safe_m[:, None])
                alpha = tl.exp(old_m - safe_m)
                p_cast = p.to(prob.dtype.element_ty)
                local_sum = bsnd_rowsum(p)
                tl.store(prob + offs, p_cast)
                new_l = old_l * alpha + local_sum

                tle.dsa.to_buffer(new_m[None, :], bind_buffer=mv)
                tle.dsa.to_buffer(new_l[None, :], bind_buffer=lv)
                tle.dsa.to_buffer(alpha[None, :], bind_buffer=av)
    else:
        col_mask = cols < valid_cols
        for vs in range(0, BM // 2, VM):
            offs = (vf + vs + tl.arange(0, VM))[:, None] * BS + cols
            score = tl.load(scratch + offs, volatile=True)

            if IS_CAUSAL:
                q_rows = q_base_sub + vs + tl.arange(0, VM)
                row_mask = col_mask & ((begin + cols) <= (q_rows[:, None] + diag_shift))
                score = tl.where(row_mask, score, -float("inf"))
            else:
                score = tl.where(col_mask, score, -float("inf"))
            mv = tle.dsa.subview(state_buf, [0, vs], [1, VM], [1, 1])
            lv = tle.dsa.subview(state_buf, [1, vs], [1, VM], [1, 1])
            av = tle.dsa.subview(state_buf, [2 + slot, vs], [1, VM], [1, 1])
            old_m = tl.reshape(tle.dsa.to_tensor(mv, writable=False), (VM,))
            old_l = tl.reshape(tle.dsa.to_tensor(lv, writable=False), (VM,))

            row_m = bsnd_rowmax(score)
            new_m = _max_nan(old_m, row_m)
            if HAS_SINK:
                safe_m = new_m
            else:
                safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = tl.exp(score - safe_m[:, None])
            alpha = tl.exp(old_m - safe_m)
            p_cast = p.to(prob.dtype.element_ty)
            local_sum = bsnd_rowsum(p)
            tl.store(prob + offs, p_cast)
            new_l = old_l * alpha + local_sum

            tle.dsa.to_buffer(new_m[None, :], bind_buffer=mv)
            tle.dsa.to_buffer(new_l[None, :], bind_buffer=lv)
            tle.dsa.to_buffer(alpha[None, :], bind_buffer=av)

    sync_block_set("vector", "cube", 3 + slot, PIPE.PIPE_MTE3, PIPE.PIPE_S)


@triton.jit
def _vec_o_update_stage(
    pvwork,
    state_buf,
    acc_buf,
    prevslot,
    vf,
    BM: tl.constexpr,
    D: tl.constexpr,
    O_VM: tl.constexpr,
):
    sync_block_wait("cube", "vector", 6 + prevslot, PIPE.PIPE_FIX, PIPE.PIPE_S)
    offs_d = tl.arange(0, D)[None, :]
    # Load PV before accessing the UB accumulator and unroll its two slices.
    for vs in tl.static_range(0, BM // 2, O_VM):
        pv = tl.load(
            pvwork + (vf + vs + tl.arange(0, O_VM))[:, None] * D + offs_d,
            volatile=True,
        )
        av = tle.dsa.subview(state_buf, [2 + prevslot, vs], [1, O_VM], [1, 1])
        acc_sv = tle.dsa.subview(acc_buf, [vs, 0], [O_VM, D], [1, 1])
        alpha = tl.reshape(tle.dsa.to_tensor(av, writable=False), (O_VM,))
        old_acc = tle.dsa.to_tensor(acc_sv, writable=False)
        tle.dsa.to_buffer(old_acc * alpha[:, None] + pv, bind_buffer=acc_sv)


@triton.jit
def _vec_finish_bsnd(
    OUT,
    LSE,
    state_buf,
    acc_buf,
    b,
    h,
    qt,
    vf,
    Sq,
    sOb,
    sOs,
    sOh,
    Hq: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    O_VM: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    offs_d = tl.arange(0, D)[None, :]
    out_bh = OUT + b.to(tl.int64) * sOb + h.to(tl.int64) * sOh
    for vs in range(0, BM // 2, O_VM):
        lv = tle.dsa.subview(state_buf, [1, vs], [1, O_VM], [1, 1])
        acc_sv = tle.dsa.subview(acc_buf, [vs, 0], [O_VM, D], [1, 1])
        l_vec = tl.reshape(tle.dsa.to_tensor(lv, writable=False), (O_VM,))
        acc = tle.dsa.to_tensor(acc_sv, writable=False)
        inv_l = tl.where(l_vec > 0.0, 1.0 / l_vec, 0.0)
        out_tile = (acc * inv_l[:, None]).to(OUT.dtype.element_ty)
        rows = qt * BM + vf + vs + tl.arange(0, O_VM)
        ptrs = out_bh + rows[:, None].to(tl.int64) * sOs + offs_d
        tl.store(ptrs, out_tile, mask=rows[:, None] < Sq)
        if WRITE_LSE:
            mv = tle.dsa.subview(state_buf, [0, vs], [1, O_VM], [1, 1])
            m_vec = tl.reshape(tle.dsa.to_tensor(mv, writable=False), (O_VM,))
            safe_l = tl.where(l_vec > 0.0, l_vec, 1.0)
            lse_vec = tl.where(l_vec > 0.0, m_vec + tl.log(safe_l), -float("inf"))
            lse_ptrs = (
                LSE + (b.to(tl.int64) * Hq + h.to(tl.int64)) * Sq + rows.to(tl.int64)
            )
            tl.store(lse_ptrs, lse_vec, mask=rows < Sq)


@triton.jit
def _fa_bsnd_m1_kernel(
    QA, KA, VA, SA, PA, PVA, Q_PACK,
    SINK,
    OUT,
    LSE,
    SCORES,
    PROBS,
    PVWORK,
    B,
    Sq,
    Skv,
    SQ_PAD,
    SKV_PAD,
    sOb,
    sOs,
    sOh,
    Hq: tl.constexpr,
    Hkv: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BS: tl.constexpr,
    VM: tl.constexpr,
    O_VM: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    GQA: tl.constexpr = Hq // Hkv
    diag_shift = Skv - Sq

    dummy = tle.dsa.alloc([16], tl.bfloat16, tle.dsa.ascend.L1)
    state_buf = tle.dsa.alloc([5, BM // 2], tl.float32, tle.dsa.ascend.UB)
    acc_buf = tle.dsa.alloc([BM // 2, D], tl.float32, tle.dsa.ascend.UB)

    with tle.scope(core_mode="cube"):
        worker = tl.program_id(0)
        workers = tl.num_programs(0)
        n_qtiles = tl.cdiv(Sq, BM)
        total_tasks = B * Hq * n_qtiles
        full_stacks = tl.cdiv(Skv, BS)
        token = tle.dsa.to_tensor(dummy, writable=True)
        # The adapter looks for a dot to classify a mixed Cube/Vector kernel.
        # All real matrix multiplies are in the Cube custom op.
        if worker < 0:
            a = tl.load(tl.make_block_ptr(Q_PACK, (16, 16), (16, 1), (0, 0), (16, 16), (1, 0)))
            tl.store(tl.make_block_ptr(PVWORK, (16, 16), (16, 1), (0, 0), (16, 16), (1, 0)), tl.dot(a, a))

        for task in range(worker, total_tasks, workers):
            if IS_CAUSAL:
                wave = task // workers
                lane = task % workers
                k_fold = (wave // 2) * workers + lane
                t_map = tl.where((wave & 1) == 0, k_fold, total_tasks - 1 - k_fold)
                bh = t_map % (B * Hq)
                qt = t_map // (B * Hq)
            else:
                qt = task % n_qtiles
                bh = task // n_qtiles
            h = bh % Hq
            b = bh // Hq
            bh_kv = b * Hkv + (h // GQA)

            if IS_CAUSAL:
                q_max = tl.minimum((qt + 1) * BM - 1, Sq - 1)
                k_limit = tl.minimum(Skv, q_max + diag_shift + 1)
                stacks = tl.cdiv(tl.maximum(k_limit, 0), BS)
            else:
                stacks = full_stacks

            if stacks > 0:
                qa = QA + (bh.to(tl.int64) * SQ_PAD + qt * BM) * D * 2
                kv = bh_kv.to(tl.int64) * SKV_PAD * D * 2
                w = worker.to(tl.int64) * 3 * BM
                token = al.custom(
                    "_bsnd_cube", qa, KA + kv, VA + kv, SA + w * BS * 4,
                    PA + w * BS * 2, PVA + w * D * 4, stacks.to(tl.int32), out=[token]
                )
            # Flag 9 protects all three slots across consecutive query tiles.
            sync_block_wait("vector", "cube", 9, PIPE.PIPE_MTE3, PIPE.PIPE_S)
        tle.dsa.to_buffer(token, bind_buffer=dummy)

    with tle.scope(core_mode="vector"):
        worker = tl.program_id(0)
        workers = tl.num_programs(0)
        vf = sub_vec_id().to(tl.int32) * (BM // 2)
        n_qtiles = tl.cdiv(Sq, BM)
        total_tasks = B * Hq * n_qtiles
        full_stacks = tl.cdiv(Skv, BS)


        for task in range(worker, total_tasks, workers):
            if IS_CAUSAL:
                wave = task // workers
                lane = task % workers
                k_fold = (wave // 2) * workers + lane
                t_map = tl.where((wave & 1) == 0, k_fold, total_tasks - 1 - k_fold)
                bh = t_map % (B * Hq)
                qt = t_map // (B * Hq)
            else:
                qt = task % n_qtiles
                bh = task // n_qtiles
            h = bh % Hq
            b = bh // Hq

            if IS_CAUSAL:
                q_max = tl.minimum((qt + 1) * BM - 1, Sq - 1)
                k_limit = tl.minimum(Skv, q_max + diag_shift + 1)
                stacks = tl.cdiv(tl.maximum(k_limit, 0), BS)
            else:
                stacks = full_stacks

            for vs in range(0, BM // 2, O_VM):
                acc_sv = tle.dsa.subview(acc_buf, [vs, 0], [O_VM, D], [1, 1])
                tle.dsa.to_buffer(tl.zeros((O_VM, D), tl.float32), bind_buffer=acc_sv)

            mv_all = tle.dsa.subview(state_buf, [0, 0], [1, BM // 2], [1, 1])
            lv_all = tle.dsa.subview(state_buf, [1, 0], [1, BM // 2], [1, 1])
            if HAS_SINK:
                s_val = tl.load(SINK + h).to(tl.float32)
                tle.dsa.to_buffer(
                    tl.full((1, BM // 2), s_val, tl.float32), bind_buffer=mv_all
                )
                tle.dsa.to_buffer(
                    tl.full((1, BM // 2), 1.0, tl.float32), bind_buffer=lv_all
                )
            else:
                tle.dsa.to_buffer(
                    tl.full((1, BM // 2), -float("inf"), tl.float32),
                    bind_buffer=mv_all,
                )
                tle.dsa.to_buffer(
                    tl.full((1, BM // 2), 0.0, tl.float32), bind_buffer=lv_all
                )

            if stacks > 0:
                q_base_sub = qt * BM + vf
                for step in range(0, stacks + 2):
                    if step < stacks:
                        slot = step % 3
                        begin = step * BS
                        valid_cols = tl.minimum(BS, Skv - begin)
                        scratch = SCORES + (worker.to(tl.int64) * 3 + slot) * BM * BS
                        prob = PROBS + (worker.to(tl.int64) * 3 + slot) * BM * BS
                        _vec_softmax_stage(
                            scratch,
                            prob,
                            state_buf,
                            valid_cols,
                            begin,
                            q_base_sub,
                            diag_shift,
                            slot,
                            vf,
                            BM,
                            BS,
                            VM,
                            HAS_SINK,
                            IS_CAUSAL,
                        )
                    if step >= 2:
                        previous = step - 2
                        prevslot = previous % 3
                        pvwork = PVWORK + (worker.to(tl.int64) * 3 + prevslot) * BM * D
                        _vec_o_update_stage(
                            pvwork, state_buf, acc_buf, prevslot, vf, BM, D, O_VM
                        )


            _vec_finish_bsnd(
                OUT,
                LSE,
                state_buf,
                acc_buf,
                b,
                h,
                qt,
                vf,
                Sq,
                sOb,
                sOs,
                sOh,
                Hq,
                BM,
                D,
                O_VM,
                WRITE_LSE,
            )

            sync_block_set("vector", "cube", 9, PIPE.PIPE_MTE3, PIPE.PIPE_S)

def flash_attention_bsnd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    learnable_sink: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    causal: bool = False,
    return_lse: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Compute BF16 BSND attention with an optional sink and FP32 log-sum-exp.

    K and V share a head count dividing the query head count. The causal
    diagonal is aligned to the bottom right when the lengths differ.
    """
    if any(x.ndim != 4 or x.shape[-1] != 128 or x.stride(-1) != 1 for x in (q, k, v)):
        raise ValueError("Expected BSND tensors with a contiguous last dimension of 128")
    if q.device.type != "npu" or any(x.device != q.device or x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise ValueError("Q, K and V must be BF16 tensors on the same NPU")
    b, sq, hq, d = q.shape
    bk, skv, hkv, _ = k.shape
    if k.shape != v.shape or b != bk or min(b, sq, skv, hq, hkv) <= 0 or hq % hkv:
        raise ValueError("Incompatible batch, sequence or head dimensions")
    if learnable_sink is not None and (learnable_sink.shape != (hq,) or learnable_sink.device != q.device
                                       or learnable_sink.dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError("Expected a BF16 or FP32 sink per query head on the same device")
    if scale is None:
        scale = 1.0 / math.sqrt(d)

    bm, bs = 128, 512
    num_cube, num_vec = 24, 48
    sq_pad = triton.cdiv(sq, bm) * bm
    skv_pad = triton.cdiv(skv, bs) * bs

    # Keep scratch private to this launch, including on concurrent streams.
    scores = q.new_empty((num_cube, 3, bm, bs), dtype=torch.float32)
    probs = q.new_empty((num_cube, 3, bm, bs))
    pvwork = q.new_empty((num_cube, 3, bm, d), dtype=torch.float32)
    q_pack = q.new_empty((b, hq, sq_pad, d))
    k_pack = k.new_empty((b, hkv, skv_pad, d))
    v_pack = v.new_empty(k_pack.shape)
    _pack_bsnd_to_bnsd_kernel[(num_vec,)](
        q,
        q_pack,
        float(scale),
        b,
        hq,
        sq,
        sq_pad,
        d,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        APPLY_SCALE=True,
        BLOCK_S=64,
        NUM_CORES=num_vec,
    )
    _pack_bsnd_to_bnsd_kernel[(num_vec,)](
        k,
        k_pack,
        1.0,
        b,
        hkv,
        skv,
        skv_pad,
        d,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        APPLY_SCALE=False,
        BLOCK_S=64,
        NUM_CORES=num_vec,
    )
    _pack_bsnd_to_bnsd_kernel[(num_vec,)](
        v,
        v_pack,
        1.0,
        b,
        hkv,
        skv,
        skv_pad,
        d,
        v.stride(0),
        v.stride(1),
        v.stride(2),
        APPLY_SCALE=False,
        BLOCK_S=64,
        NUM_CORES=num_vec,
    )

    out = torch.empty((b, sq, hq, d), device=q.device, dtype=q.dtype)
    lse = (
        torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)
        if return_lse
        else scores
    )
    has_sink = learnable_sink is not None
    sink_ptr = (
        learnable_sink.contiguous()
        if (has_sink and learnable_sink.stride(0) != 1)
        else (learnable_sink if has_sink else q)
    )

    _fa_bsnd_m1_kernel[(num_cube,)](
        q_pack.data_ptr(), k_pack.data_ptr(), v_pack.data_ptr(),
        scores.data_ptr(), probs.data_ptr(), pvwork.data_ptr(), q_pack,
        sink_ptr,
        out,
        lse,
        scores,
        probs,
        pvwork,
        b,
        sq,
        skv,
        sq_pad,
        skv_pad,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        Hq=hq,
        Hkv=hkv,
        D=d,
        BM=bm,
        BS=bs,
        VM=16,
        O_VM=32,
        HAS_SINK=has_sink,
        IS_CAUSAL=causal,
        WRITE_LSE=return_lse,
        disable_auto_inject_block_sync=True,
        enable_fp_fusion=False,
        multibuffer=True,
        enable_ubuf_saving=False,
        enable_reduce_sum_strength=True,
    )
    return (out, lse) if return_lse else out
