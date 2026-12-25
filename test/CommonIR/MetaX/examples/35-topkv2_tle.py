"""35 TopKV2（MetaX TLE / CommonIR 实现）—— fused top-k (values + indices).

profile 契约（33 号, 2026-12-15）:
    TopKV2  1.08%  shape 1,8,64 dtype FP32 INT32
                   → shape 1,8,16 1,8,16 dtype FP32 INT64

算子界定: torch.topk 语义（dim=-1, largest=True, sorted=True）:
    x     [1,8,64]  fp32   （INT32 = k 的 dtype, host 标量）
    values  [1,8,16] fp32   top-16 降序
    indices [1,8,16] int64  行内偏移索引
k = 16（由输出 shape 反推）。

基线清点（四库, 2026-12-15 扫描）:
  - FlagGems `ops/topk.py`: `topk_single_stage_kernel`（N<4096 档, 每行 CTA
    bitonic argsort, k 循环迭代选择两路）+ `topk_kernel_radix_tle`
    （N>128 且 k>=8 的 radix TLE 路径——**契约 N=64 不触发**）—— ✅ 主基线
  - FlagGems-vllm: 无通用 topk（只有 deepseek 专用 compute_global_topk 等）
  - mcoplib: 无 topk
  - vLLM-metax/maca: torch native `aten::topk`
  **对比基线 = flaggems `topk`（N<4096 走 single_stage）**; torch 仅物理
  参照注记（用户口径: 表格不含 torch）。

关键实测（本机 C550, 2026-12-15, probe1-5 /dev/shm/p33/）:
  * 契约档 fg 52.0us / torch 48.6us（alloc-in wall 中位）—— 但 profiler 拆解
    **fg kernel device 仅 1.2us**, 51us 全是 host: libentry 分发 + 2 alloc
    6.0us + arg 处理。fg plain wrapper prealloc 也要 31.2us。
  * torch.topk prealloc 47.4us —— host 侧同样被排序 descriptor 主导。
  * 结论: 本算子是纯 **launch/host 受限**, kernel 无病（bitonic 64 元素
    1.2us 已贴地板）。收益空间全在打掉 wrapper host。

TIE 语义注记（精度门设计依据）:
  * 随机无 tie 数据: fg / torch / tle 三方 values+indices 全 bitwise 一致。
  * 全 tie 数据（全 1）: values 三方一致; indices 各有各序（fg bitonic
    [32,33,35,34..], torch [7,6,4,5..]）—— tie 索引序是合法自由度,
    本实现对 fg kernel 逐字内联 ⇒ 与 fg tie 语义 bitwise 一致。

版本历史:
  v1.0（2026-12-15）初版:
    - fg `topk_single_stage_kernel` 逐字内联（Apache-2.0, 保留出处）+
      tle.gpu.metax.iglp epilogue（系列规范对齐; bitwise 零影响）
    - fast-call trimmed launcher 直呼（op25-31 同款 21 slots 模板）
    - N<=4096 单 kernel 路径（fg 同款 dispatch 边界）; N>4096 回退
      torch.topk（fg stage1/stage2 两遍路径不移植, 契约外档位）
    - DESCENDING=True 固定（fg largest=True 主路径; largest=False 契约外）
    - dispatch: N<4096 TLE 单 kernel; N>=4096 回退 aten topk
      （fg 两遍路径档, 单 kernel bitonic 0.59x 判停; aten 仍赢 fg 1.37x）

运行: python 33-topkv2_tle.py            # 精度 + bench
"""
import math
import time
import types
import importlib.util

import torch
import triton
import triton.language as tl
import triton.language.core as core
import triton.experimental.tle.language as tle

# =============================================================================
# 基线 kernel: FlagGems topk_single_stage_kernel 逐字内联（含 argsort 链）
# 出处: FlagGems/src/flag_gems/ops/topk.py (Apache-2.0)
# =============================================================================

try:
    from triton.language.standard import _log2, zeros_like
except ImportError:
    pass

_MIN_INT32_VAL = tl.constexpr(torch.iinfo(torch.int32).min)


@triton.jit
def _compare_and_swap(x, ids, flip, i: core.constexpr, n_dims: core.constexpr):
    n_outer: core.constexpr = x.numel >> n_dims
    shape: core.constexpr = [n_outer * 2**i, 2, 2 ** (n_dims - i - 1)]

    y = core.reshape(x, shape)
    y_idx = core.reshape(ids, shape)

    mask = core.arange(0, 2)[None, :, None]

    y_left_val = core.where(mask == 0, y, 0.0)
    y_right_val = core.where(mask == 1, y, 0.0)
    left = core.broadcast_to(tl.sum(y_left_val, 1)[:, None, :], shape).to(x.dtype)
    right = core.broadcast_to(tl.sum(y_right_val, 1)[:, None, :], shape).to(x.dtype)
    left = core.reshape(left, x.shape)
    right = core.reshape(right, x.shape)

    idx_left_val = core.where(mask == 0, y_idx, 0)
    idx_right_val = core.where(mask == 1, y_idx, 0)
    left_idx = core.broadcast_to(tl.sum(idx_left_val, 1)[:, None, :], shape).to(
        ids.dtype
    )
    right_idx = core.broadcast_to(tl.sum(idx_right_val, 1)[:, None, :], shape).to(
        ids.dtype
    )
    left_idx = core.reshape(left_idx, ids.shape)
    right_idx = core.reshape(right_idx, ids.shape)

    if core.constexpr(x.dtype.primitive_bitwidth) == 8:
        idtype = core.int8
    elif core.constexpr(x.dtype.primitive_bitwidth) == 16:
        idtype = core.int16
    elif core.constexpr(x.dtype.primitive_bitwidth) == 32:
        idtype = core.int32
    elif core.constexpr(x.dtype.primitive_bitwidth) == 64:
        idtype = core.int64
    else:
        raise ValueError("Unsupported dtype")

    ileft = left.to(idtype, bitcast=True)
    iright = right.to(idtype, bitcast=True)
    ix = x.to(idtype, bitcast=True)

    cond = (left > right) ^ flip
    ret = ix ^ core.where(cond, ileft ^ iright, zeros_like(ix))

    if core.constexpr(ids.dtype.primitive_bitwidth) == 8:
        idx_dtype = core.int8
    elif core.constexpr(ids.dtype.primitive_bitwidth) == 16:
        idx_dtype = core.int16
    elif core.constexpr(ids.dtype.primitive_bitwidth) == 32:
        idx_dtype = core.int32
    elif core.constexpr(ids.dtype.primitive_bitwidth) == 64:
        idx_dtype = core.int64
    else:
        raise ValueError("Unsupported dtype")

    ileft_idx = left_idx.to(idx_dtype, bitcast=True)
    iright_idx = right_idx.to(idx_dtype, bitcast=True)
    ix_idx = ids.to(idx_dtype, bitcast=True)
    ret_idx = ix_idx ^ core.where(cond, ileft_idx ^ iright_idx, zeros_like(ix_idx))

    return ret.to(x.dtype, bitcast=True), ret_idx.to(ids.dtype, bitcast=True)


@triton.jit
def _bitonic_merge(
    x, ids, stage: core.constexpr, order: core.constexpr, n_dims: core.constexpr
):
    n_outer: core.constexpr = x.numel >> n_dims
    core.static_assert(stage <= n_dims)
    if order == 2:
        shape: core.constexpr = [n_outer * 2 ** (n_dims - 1 - stage), 2, 2**stage]
        flip = core.reshape(
            core.broadcast_to(core.arange(0, 2)[None, :, None], shape), x.shape
        )
    else:
        flip = order
    for i in core.static_range(stage):
        x, ids = _compare_and_swap(x, ids, flip, i + (n_dims - stage), n_dims)
    return x, ids


@triton.jit
def argsort(x, ids, dim: tl.constexpr, descending: core.constexpr):
    _dim: core.constexpr = dim
    n_dims: core.constexpr = _log2(x.shape[_dim])
    for i in core.static_range(1, n_dims + 1):
        x, ids = _bitonic_merge(x, ids, i, 2 if i < n_dims else descending, n_dims)
    return x, ids


@triton.jit
def topkv2_single_stage_kernel(
    y_ptr,
    index_ptr,
    x_ptr,
    k: tl.constexpr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    """fg 同款逐字内联 + tle.gpu.metax.iglp epilogue（系列规范对齐）。"""
    cur_batch = tl.program_id(0)
    x_ptr += cur_batch * N
    y_ptr += cur_batch * k
    index_ptr += cur_batch * k

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    pad_val = float("-inf") if DESCENDING else float("inf")
    mask_index_val = _MIN_INT32_VAL if DESCENDING else torch.iinfo(torch.int32).max

    x_val = tl.load(x_ptr + cols, mask=mask, other=pad_val).to(tl.float32)
    idx_val = tl.where(mask, cols, mask_index_val).to(tl.int32)

    sorted_x, sorted_idx = argsort(x_val, idx_val, dim=0, descending=DESCENDING)

    out_mask = cols < k
    out_val = sorted_x.to(tl.load(x_ptr).dtype)

    tl.store(y_ptr + cols, out_val, mask=out_mask)
    tl.store(index_ptr + cols, sorted_idx.to(tl.int64), mask=out_mask)
    # TLE-native 标记（op18-31 系列规范对齐; 实测 bitwise 零影响, 噪声级）。
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# =============================================================================
# fast-call trimmed launcher（op25-31 同款 21 slots 模板）
# =============================================================================

_N_TLE_MAX = 4096   # N>=4096 回退 aten（fg 两遍路径档, 见 topkv2_tle 注）

_FLC = {}
_LAST_CK = {}


def _fast_entry(kern, grid, args, kw, spec_key=None):
    try:
        if any(torch.is_tensor(a) and (a.data_ptr() & 15) for a in args):
            return None
        ck = kern[grid](*args, **kw)  # priming 发射（返回值即本次 spec 的 ck）
        if ck is None:
            return None
        if spec_key is not None:
            _LAST_CK[spec_key] = ck
        else:
            _LAST_CK[id(kern)] = ck
        ck._init_handles()
        launcher = ck.run
        stream = torch._C._cuda_getCurrentRawStream(0)
        names = kern.arg_names
        full = list(args) + [kw[n] for n in names[len(args):] if n in kw]
        from triton import knobs
        tmpl = [grid[0], grid[1] if len(grid) > 1 else 1,
                grid[2] if len(grid) > 2 else 1,
                stream, ck.function, ck.packed_metadata,
                ck.launch_metadata(grid, stream, *args),
                knobs.runtime.launch_enter_hook,
                knobs.runtime.launch_exit_hook]
        tmpl += full
        return launcher, tmpl
    except Exception:
        try:
            kern[grid](*args, **kw)
        except Exception:
            pass
        return None


def topkv2_tle(x, k, out=None, index=None):
    """TopKV2 契约入口: torch.topk(x, k, dim=-1) 语义（largest=True, sorted=True）。

    x [..., N]（N<=4096）→ (values [..., k] 同 x.dtype, indices [..., k] int64)。
    out/index 可选复用（稳态 prealloc 口径, vLLM graph 形态）。
    N>=4096 或 largest=False 契约外, 回退 torch.topk（生产 aten 路径,
    op24 mcBLAS 判停同款: fg 在 N>=4096 走 stage1/stage2 两遍, 单 kernel
    bitonic 实测 0.59x 判停; aten topk 91.8us vs fg 125.4us 仍赢）。
    """
    N = x.shape[-1]
    batch = math.prod(x.shape[:-1])
    if N >= _N_TLE_MAX or not x.is_cuda:
        # N>=4096: fg 切 stage1/stage2 两遍路径, 单 kernel bitonic 在大 N
        # 结构性劣势（实测 (2,16,4096) 0.59x, 判停 op24 同款）—— 回退
        # 生产 aten topk（语义不变, 实测 91.8us vs fg 125.4us 仍赢 fg）。
        return torch.topk(x, k, dim=-1)
    if out is None:
        out = torch.empty(x.shape[:-1] + (k,), device=x.device, dtype=x.dtype)
    if index is None:
        index = torch.empty(x.shape[:-1] + (k,), device=x.device, dtype=torch.int64)
    BLOCK = triton.next_power_of_2(N)
    kw = dict(k=k, N=N, BLOCK_SIZE=BLOCK, DESCENDING=True, num_warps=4)
    args = (out, index, x)
    key = (id(topkv2_single_stage_kernel), batch, N, k)
    ent = _FLC.get(key)
    if ent is False:
        topkv2_single_stage_kernel[(batch,)](*args, **kw)
        return out, index
    if ent is None:
        ent = _fast_entry(topkv2_single_stage_kernel, (batch,), args, kw)
        _FLC[key] = ent if ent is not None else False
        return out, index
    launcher, tmpl = ent
    tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
    tmpl[9], tmpl[10], tmpl[11] = out, index, x
    launcher(*tmpl)
    return out, index


# =============================================================================
# 基线装载: flag_gems topk（shell 逐文件加载, enable() 禁用）
# =============================================================================

def _load_fg_topk():
    try:
        shell = types.ModuleType("flag_gems")
        shell.__path__ = []
        shell.vendor_name = "metax"
        import sys
        sys.modules.setdefault("flag_gems", shell)
        spec = importlib.util.spec_from_file_location(
            "flag_gems.ops.topk",
            "/home/flagos-ly/FlagGems/src/flag_gems/ops/topk.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules["flag_gems.ops.topk"] = m
        spec.loader.exec_module(m)
        return m.topk
    except Exception as e:
        print(f"  flaggems topk 导入失败: {e}")
        return None


# =============================================================================
# accuracy gate + bench
# =============================================================================

SHAPES = [
    ((1, 8, 64), 16),    # 契约主档
    ((1, 8, 64), 32),
    ((8, 64), 16),
    ((1, 8, 128), 16),
    ((4, 32, 256), 16),
    ((1, 8, 1024), 16),
]
# N>=4096 档走 aten 回退（dispatch 判停）, 只进精度门不进 bench 表:
FALLBACK_SHAPES = [((2, 16, 4096), 16)]


def check_correctness(cases, fg_topk):
    ok = True
    for shape, k in cases + FALLBACK_SHAPES:
        torch.manual_seed(0)
        x = torch.randn(*shape, device="cuda", dtype=torch.float32)
        v_t, i_t = topkv2_tle(x, k)
        # torch 参照（values 双向 bitwise; 随机无 tie 数据 indices 也应一致）
        v_r, i_r = torch.topk(x, k, dim=-1)
        bit_v = torch.equal(v_t, v_r)
        bit_i = torch.equal(i_t, i_r)
        s = f"  {str(shape):>14} k={k}: vals bitwise={bit_v} idx bitwise={bit_i}"
        if fg_topk is not None:
            v_f, i_f = fg_topk(x, k)
            bit_vf = torch.equal(v_t, v_f)
            bit_if = torch.equal(i_t, i_f)
            s += f" | vs fg: vals={bit_vf} idx={bit_if}"
            ok &= bit_vf and bit_if
        ok &= bit_v and bit_i
        print(s + ("" if (bit_v and bit_i) else "  FAIL"))
    # tie 语义注记（不进门）: 全 tie 数据各实现索引序是合法自由度
    x2 = torch.ones(1, 8, 64, device="cuda")
    v_t, i_t = topkv2_tle(x2, 16)
    v_r, i_r = torch.topk(x2, 16, dim=-1)
    print(f"  tie 注记: vals bitwise={torch.equal(v_t, v_r)} "
          f"(tie idx 序为合法自由度, 本实现随 fg bitonic 语义)")
    return ok


_FLUSH = None


def wall(fn, n=200):
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(256 * 1024 * 1024 // 4, device="cuda")
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    ts = []
    for i in range(n):
        _FLUSH.fill_(i)
        torch.cuda.synchronize()
        t0 = time.time()
        fn()
        torch.cuda.synchronize()
        ts.append((time.time() - t0) * 1e6)
    ts.sort()
    return ts[len(ts) // 2]


def bench(cases, fg_topk, rounds=9):
    print("A/B（wall 中位, 交替轮转; 基线 = flaggems topk; torch 仅物理参照注记）:")
    print(f"  {'shape':>14} {'k':>3} {'tle':>7} {'tle-pre':>8} {'fg':>7} "
          f"{'fg/tle':>7} {'fg-pre':>7} {'fgp/tle':>8}")
    for shape, k in cases:
        torch.manual_seed(0)
        x = torch.randn(*shape, device="cuda", dtype=torch.float32)
        out = torch.empty(x.shape[:-1] + (k,), device="cuda", dtype=torch.float32)
        idx = torch.empty(x.shape[:-1] + (k,), device="cuda", dtype=torch.int64)
        acc = [[], [], [], []]
        for _ in range(rounds):
            acc[0].append(wall(lambda: topkv2_tle(x, k)))
            acc[1].append(wall(lambda: topkv2_tle(x, k, out=out, index=idx)))
            if fg_topk is not None:
                acc[2].append(wall(lambda: fg_topk(x, k)))
                # fg prealloc 口径: 其 wrapper 不支持 out=, 用 plain kernel 直呼
                yv = torch.empty(x.shape[:-1] + (k,), device="cuda")
                yi = torch.empty(x.shape[:-1] + (k,), device="cuda", dtype=torch.int64)
                N = x.shape[-1]
                B = math.prod(x.shape[:-1])
                BLK = triton.next_power_of_2(N)
                acc[3].append(wall(lambda: fg_topk_module.topk_single_stage_kernel[(B,)](
                    yv, yi, x, k, N, BLK, True, num_warps=4)))
        t0 = sorted(acc[0])[len(acc[0]) // 2]
        t1 = sorted(acc[1])[len(acc[1]) // 2]
        t2 = sorted(acc[2])[len(acc[2]) // 2] if fg_topk else float("nan")
        t3 = sorted(acc[3])[len(acc[3]) // 2] if fg_topk else float("nan")
        r20 = f"{t2 / t0:7.3f}" if fg_topk else "    n/a"
        r31 = f"{t3 / t0:7.3f}" if fg_topk else "    n/a"
        print(f"  {str(shape):>14} {k:>3} {t0:>7.1f} {t1:>8.1f} {t2:>7.1f} "
              f"{r20} {t3:>7.1f} {r31}")


def main():
    fg_topk = _load_fg_topk()
    global fg_topk_module
    fg_topk_module = (sys.modules.get("flag_gems.ops.topk")
                      if fg_topk is not None else None)
    print("== correctness ==")
    if not check_correctness(SHAPES, fg_topk):
        print("correctness FAILED, abort")
        return
    print("== bench ==")
    bench(SHAPES, fg_topk)


import sys

if __name__ == "__main__":
    main()
