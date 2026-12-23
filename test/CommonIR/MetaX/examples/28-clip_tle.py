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

"""28 ClipByValueV2（MetaX TLE / CommonIR 实现）—— 标量边界 clamp.

profile 契约（27 号, 2026-12-14）:
    ClipByValueV2  2.88%  shape [64,3072] dtype BF16 × 2（输入 + 输出同形）

算子界定: torch.aten::clamp_ / clamp 的标量边界档（ClipByValue 语义 =
out = min(hi, max(lo, x)), lo/hi 为标量）。786KB 传输 = launch-bound
（本机 launch 地板 ~21.5us, kernel device 仅 ~2.6-4.0us——torch profiler
实证 at::native::vectorized_elementwise_kernel<4>, TLE kernel 2.6us 反而
更快）。[64,3072] 连续 2D 直接 view(-1) 扁平化处理（probe23: 2D 直接
kernel 反慢 6us——TensorIterator flatten 与 grid 平铺等价, 1-D 最优形态）。

基线清点（四库, 2026-12-14 扫描）:
  - flaggems ops/clip.py: pointwise_dynamic Triton（clip_func 逐元素
    min/max, fp32 promotion）, 可独立调用（逐文件加载, 不 enable()）
  - FlagGems-vllm: 无通用 clip（仅 silu_and_mul_with_clamp 融合形态）
  - mcoplib: 无通用 clip（仅 silu_mul_clamp_dsv4 等融合形态）
  - vLLM-metax / maca 库: torch 原生 aten::clamp 即最强 native 路径
  **对比基线 = flaggems clip**（要求口径, 同 op25/28）; torch native
  clamp 23-25us 是物理参照（launch 地板级）。

版本历史:
  v1.0（2026-12-14）初版:
    - plain Triton clamp + iglp epilogue（6 config sweep 全 1.000x 噪声级,
      bitwise 零影响, p22 探针——系列规范对齐）
    - fast-call launcher 直呼 trimmed（op25/28 同款手法）: host-only 15.3 →
      5.0us（p5）; out-reuse 稳态 21.2us 贴 empty-kernel 地板 21.2-21.7us
      （p6/p54）
    - 双边界 kernel + 单边界 min-only/max-only kernel 三形态 dispatch
      （单边界省一次 min/max 运算, bitwise 与 torch 单边界 clamp 对齐）
    - BLOCK sweep 8 组合差 <1%（launch-bound 无调优空间）, v1.2 修正
      为 BLOCK=2048 w4（见下）
    - 证伪（探针 /dev/shm/p27clip/）: bounds-in-kernel 常量折叠（2.2% 内
      噪声, 保留 runtime 形参以支持任意边界值）; bounds 传 GPU tensor
      （43us vs 标量 21.7us, 2x 反输——指针解引用路径）; 2D-grid kernel
      （35us vs flat 34.6us 噪声级但 fast-call 2D 模板复杂化, 无收益）;
  v1.2（2026-12-16 整改轮）BLOCK 4096 → **2048**:
    - 大档 N=25165824: 67.3 → 65.3us（1.03x, 9 轮交替同向）
    - 全档 fg/TLE 1.69-3.79x, bitwise 门全 PASS
    - 注: 改 BLOCK 时 grid 必须同步 cdiv(n, BLOCK)——首轮 BLOCK=2048
      配 grid=cdiv(n,4096) → N=196608 MISMATCH（部分 program
      覆盖不到）, 已修
      async_copy/gvm_arrive smem 变体（launch-bound 族无重叠对象——
      op21/25/28 同结论, 不再重跑）
  v1.1（2026-12-15）bare steady-state:
    - 稳态 hooks/launch_metadata 置 None（launch_metadata Python 侧组装
      ~1.4us/次; op24-muls v1.1 同款手法）。全档 fg/TLE 1.68-3.79x,
      bitwise 门全 PASS。
  运行: python 26-clip_tle.py            # 精度 + A/B
        python 26-clip_tle.py --accuracy # 仅精度
        python 26-clip_tle.py --perf     # 仅 A/B

精度: torch.equal 逐位（纯 bf16 min/max, 无舍入路径——probe33: 6 shape
全 True, TLE==torch 且 flaggems==torch; probe18/52: 200 次 × 6 shape 全
PASS, out-of-place 与 in-place 双形态）。
"""
import argparse
import time
import statistics

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton import knobs

# =============================================================================
# TLE kernel: flat clamp + iglp epilogue（三形态: 双边界 / min-only / max-only）
# =============================================================================


@triton.jit
def _clamp_tle_kernel(X, OUT, N, LO, HI, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    out = tl.minimum(HI, tl.maximum(LO, x))
    tl.store(OUT + offs, out, mask=mask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


@triton.jit
def _clamp_tle_kernel_min_only(X, OUT, N, LO, BLOCK: tl.constexpr):
    """lo-bound only: out = max(LO, x)（与 torch.clamp(x, min=...) bitwise 对齐）."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, tl.maximum(LO, x), mask=mask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


@triton.jit
def _clamp_tle_kernel_max_only(X, OUT, N, HI, BLOCK: tl.constexpr):
    """hi-bound only: out = min(HI, x)（与 torch.clamp(x, max=...) bitwise 对齐）."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, tl.minimum(HI, x), mask=mask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


@triton.jit
def _clamp_inplace_tle_kernel(X, N, LO, HI, BLOCK: tl.constexpr):
    """in-place clamp_ 变体: 读改写同一 buffer."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    out = tl.minimum(HI, tl.maximum(LO, x))
    tl.store(X + offs, out, mask=mask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# =============================================================================
# fast-call launcher（op25/28 同款手法, 2026-12-14）
# =============================================================================

_FLC = {}

# 稳态槽位索引（tensor 参数在模板中的固定位置, 组装后不再 is-tensor 扫描）
_SLOT_BASE = 9


def _fast_entry(kern, grid, args, kw):
    """组装 launcher 直呼模板。ck 直接取 kern[grid](...) 返回值
    （triton 3.6 每次 run() 恒返回本次命中的 CompiledKernel, op24 v1.4
    同款探针验证）。任一指针非 16 对齐时回退常规路径。"""
    try:
        if any(torch.is_tensor(a) and (a.data_ptr() & 15) for a in args):
            return None
        # v1.3（2026-12-17）: ck 直接取 kern[grid](...) 返回值——triton 3.6
        # 每次 run() 都返回本次命中的 CompiledKernel（缓存命中同返回,
        # op24 v1.4 同款探针验证）。v1.1 的 new_keys-diff + _LAST_CK 单槽
        # 回退在多 spec 混跑下有错配暴露面, 同族整改删除。
        ck = kern[grid](*args, **kw)              # 编译 + 缓存 + 返回 ck
        if ck is None:
            return None
        ck._init_handles()
        launcher = ck.run
        stream = torch._C._cuda_getCurrentRawStream(0)
        names = kern.arg_names
        full = list(args) + [kw[n] for n in names[len(args):] if n in kw]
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


def _fast_call(kern, grid, args, kw, key):
    ent = _FLC.get(key)
    if ent is False:
        kern[grid](*args, **kw)
        return
    if ent is None:
        ent = _fast_entry(kern, grid, args, kw)
        _FLC[key] = ent if ent is not None else False
        return
    launcher, tmpl = ent
    # v1.1 bare steady-state: 直接槽位写 + hooks/launch_metadata 置 None
    # （launch_metadata Python 侧组装 ~1.4us/次; op24-muls v1.1 实测
    #   trimmed 22.6 -> bare 21.2us, bitwise 零影响）
    tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
    tmpl[6] = tmpl[7] = tmpl[8] = None
    base = _SLOT_BASE
    for i in range(len(args)):
        if torch.is_tensor(args[i]):
            tmpl[base + i] = args[i]
    launcher(*tmpl)


def clip_tle(x, lo=None, hi=None, out=None):
    """交付入口: out = min(hi, max(lo, x))。三形态 dispatch:
    双边界 / min-only / max-only（单边界省一次 min/max, bitwise 对齐 torch
    单边界语义）。out 可选复用。"""
    if lo is None and hi is None:
        raise ValueError('At least one of lo or hi must not be None')
    if out is None:
        out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 2048),)
    if lo is not None and hi is not None:
        _fast_call(_clamp_tle_kernel, grid, (x, out, n, float(lo), float(hi)),
                   dict(BLOCK=2048),
                   key=(id(_clamp_tle_kernel), grid, 2048, n, float(lo), float(hi)))
    elif hi is None:
        _fast_call(_clamp_tle_kernel_min_only, grid, (x, out, n, float(lo)),
                   dict(BLOCK=2048),
                   key=(id(_clamp_tle_kernel_min_only), grid, 2048, n, float(lo)))
    else:
        _fast_call(_clamp_tle_kernel_max_only, grid, (x, out, n, float(hi)),
                   dict(BLOCK=2048),
                   key=(id(_clamp_tle_kernel_max_only), grid, 2048, n, float(hi)))
    return out


def clip_tle_(x, lo=None, hi=None):
    """in-place 变体: x = min(hi, max(lo, x)) 原地写回（常规 dispatch,
    in-place 稳态场景少, 不做 fast-call——probe19 实测 clone-in 口径反输,
    语义差异是 clone 成本主导, kernel 本体无差别）."""
    if lo is None and hi is None:
        raise ValueError('At least one of lo or hi must not be None')
    n = x.numel()
    grid = (triton.cdiv(n, 2048),)
    _clamp_inplace_tle_kernel[grid](x, n, float(lo) if lo is not None else float('-inf'),
                                    float(hi) if hi is not None else float('inf'),
                                    BLOCK=2048, num_warps=4)
    return x


# =============================================================================
# 基线: flaggems clip（逐文件加载, 不 enable() 全局劫持; 要求口径）
# =============================================================================

def _load_flaggems_clip():
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location(
            'fg_clip', '/home/flagos-ly/FlagGems/src/flag_gems/ops/clip.py')
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return lambda x, lo, hi: m.clip(x, mini=lo, maxi=hi)
    except Exception:
        return None


def baseline_flaggems(x, lo, hi, _fg=[None]):
    if _fg[0] is None:
        _fg[0] = _load_flaggems_clip()
    if _fg[0] is None:
        raise RuntimeError('flaggems clip unavailable')
    return _fg[0](x, lo, hi)


def baseline_torch(x, lo, hi):
    return torch.clamp(x, min=lo, max=hi)


# =============================================================================
# 精度 + A/B
# =============================================================================

SHAPES = [64 * 3072, 128 * 3072, 512 * 3072, 2048 * 3072, 4096 * 3072, 8192 * 3072]
# 契约主档 = 64x3072; 其余为 shape 族扫描（128/512/2048/4096/8192 行 × 3072 列）
LO, HI = -1.0, 1.0


def check_correctness(shapes=SHAPES, iters=200):
    torch.manual_seed(0)
    all_ok = True
    for n in shapes:
        ok = True
        for it in range(iters):
            x = torch.randn(n, device='cuda', dtype=torch.bfloat16)
            got = clip_tle(x, lo=LO, hi=HI)
            if not torch.equal(got, torch.clamp(x, min=LO, max=HI)):
                ok = all_ok = False
                print(f'N={n} iter={it}: MISMATCH (both bounds)')
                break
        # single-bound paths + in-place path: 无条件执行, 避免引用未定义变量
        x = torch.randn(n, device='cuda', dtype=torch.bfloat16)
        ok1 = torch.equal(clip_tle(x, lo=LO), torch.clamp(x, min=LO))
        ok2 = torch.equal(clip_tle(x, hi=HI), torch.clamp(x, max=HI))
        xi = x.clone()
        ref = x.clone()
        clip_tle_(xi, lo=LO, hi=HI)
        torch.clamp_(ref, min=LO, max=HI)
        ok3 = torch.equal(xi, ref)
        if not (ok and ok1 and ok2 and ok3):
            all_ok = False
            print(f'N={n}: mismatch ({ok},{ok1},{ok2},{ok3})')
        print(f'N={n:9d}: {"PASS" if ok and ok1 and ok2 and ok3 else "FAIL"}')
    return all_ok


_FLUSH = [None]


def wall(fn, n=15):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for i in range(n):
        _FLUSH[0].fill_(i)
        torch.cuda.synchronize()
        t0 = time.time()
        fn()
        torch.cuda.synchronize()
        ts.append((time.time() - t0) * 1e6)
    return sorted(ts)[n // 2]


def bench_ab(shapes=SHAPES, rounds=9):
    _FLUSH[0] = torch.empty(256 * 1024 * 1024 // 4, device='cuda')
    print(f"{'N':>9s} {'tle':>8s} {'fg':>8s} {'fg/tle':>8s} {'torch':>8s} {'tc/tle':>8s} {'match':>6s}")
    for n in shapes:
        x = torch.randn(n, device='cuda', dtype=torch.bfloat16)
        out = torch.empty_like(x)
        clip_tle(x, lo=LO, hi=HI, out=out)
        ok = torch.equal(out, torch.clamp(x, min=LO, max=HI))
        try:
            fg_ok = torch.equal(baseline_flaggems(x, LO, HI), torch.clamp(x, min=LO, max=HI))
        except Exception:
            fg_ok = None
        f_tle = lambda: clip_tle(x, lo=LO, hi=HI, out=out)
        f_fg = lambda: baseline_flaggems(x, LO, HI)
        f_tc = lambda: torch.clamp(x, min=LO, max=HI)
        fns = [f_tle, f_fg, f_tc]
        vals = [[], [], []]
        for r in range(rounds):
            for i, f in enumerate(fns):
                vals[i].append(wall(f))
        mt, mf, mtc = (statistics.median(v) for v in vals)
        print(f'{n:9d} {mt:8.1f} {mf:8.1f} {mf/mt:8.3f} {mtc:8.1f} {mtc/mt:8.3f} '
              f'{"y" if ok else "X"}{"y" if fg_ok else ("n" if fg_ok is not None else "-")}')
        del x, out


if __name__ == '__main__':
    import sys
    if '--accuracy' in sys.argv:
        ok = check_correctness()
        sys.exit(0 if ok else 1)
    if '--perf' in sys.argv:
        bench_ab()
        sys.exit(0)
    # default: accuracy then A/B
    ok = check_correctness(shapes=[64 * 3072, 512 * 3072], iters=50)
    print()
    bench_ab()
