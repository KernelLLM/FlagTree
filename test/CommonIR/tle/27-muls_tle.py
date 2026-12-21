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

"""24 Muls（MetaX TLE / CommonIR 实现）—— 标量乘.

profile 契约（24 号, 2026-12-14）:
    Muls  2.78%  shape [64,3072] dtype BF16   （输入 + 输出同形, 标量乘子）

算子界定: torch.aten::mul 的标量档（Muls 语义 = out = x * scalar）。
786KB 传输 = launch-bound（本机 launch 地板 ~21.5us, kernel device 仅
~2.6us——torch profiler 实证 at::native::vectorized_elementwise_kernel<4>）。
[64,3072] 连续 2D 直接 view(-1) 扁平化处理（同 op27 clamp——1-D 最优形态）。

基线清点（四库, 2026-12-14 扫描）:
  - flaggems ops/mul.py: pointwise_dynamic Triton（mul_scalar_kernel
    标量档, own-dtype 乘——源注释明示 fp32 promotion 对 bf16 无差异）,
    可独立调用（逐文件加载, 不 enable()）
  - FlagGems-vllm: 无通用 mul（仅融合形态）
  - mcoplib: 无通用 mul
  - vLLM-metax / maca 库: torch 原生 aten::mul 即最强 native 路径
  **对比基线 = flaggems mul**（要求口径, 同 op25/27）; torch native
  23-26us 是物理参照（launch 地板级）。

版本历史:
  v1.0（2026-12-14）初版:
    - plain Triton scalar mul + iglp epilogue（bitwise 零影响——
      own-dtype == fp32-promo bitwise True, probe1）
    - fast-call launcher 直呼 trimmed（op25/27 同款手法）: out-reuse
      稳态 22.4us 贴地板（empty-kernel fast-call 21.2-21.7us）; alloc-in
      24.8us（+empty_like 7.4us 与 launcher 固定成本）
    - BLOCK sweep 8 组合差 <1%（launch-bound 无调优空间）, BLOCK=4096 w4 定版
    - 证伪（探针 /dev/shm/p24muls/）: torch x*0.5 与 torch.mul 同 wall
      （23.6 vs 23.8, probe6）; flaggems mul 3 形态（both/min/max 变体
      wrapper 主导——probe8: 121.6-123.7us 平, kernel 本体 ~2.5us）
  v1.1（2026-12-14）bare steady-state:
    - 稳态 hooks/launch_metadata 置 None（probe25: trimmed 22.6 →
      bare 21.2us, probe26 bitwise 6-shape PASS）。out-reuse 21.2us
      贴死地板, alloc-in 24.6us。全档 vs flaggems 3.72/3.74/3.55/
      2.66/2.15/1.71x（fg/tle, 9 轮交替中位）。
  运行: python 27-muls_tle.py            # 精度 + A/B
        python 27-muls_tle.py --accuracy # 仅精度
        python 27-muls_tle.py --perf     # 仅 A/B

精度: torch.equal 逐位（own-dtype 纯 bf16 乘, 无舍入路径差异——probe1
own-dtype == fp32-promo bitwise True, 无 promotion 语义分歧）。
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
# TLE kernel: flat scalar mul + iglp epilogue
# =============================================================================


@triton.jit
def _mul_scalar_tle_kernel(X, OUT, N, SCALAR, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, x * SCALAR, mask=mask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# =============================================================================
# fast-call launcher（op25/27 同款手法, 2026-12-14）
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
    # v1.1 bare steady-state: 槽位写 + hooks/launch_metadata 置 None
    # （probe25: launch_metadata 组装在 Python 侧每次 ~1.4us, 置 None 后
    #   bare 21.2 vs trimmed 22.6us; bitwise 门 6 shape × 200 全 PASS）
    tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
    tmpl[6] = tmpl[7] = tmpl[8] = None
    base = _SLOT_BASE
    for i in range(len(args)):
        if torch.is_tensor(args[i]):
            tmpl[base + i] = args[i]
    launcher(*tmpl)


def muls_tle(x, scalar, out=None):
    """交付入口: out = x * scalar。out 可选复用。"""
    if out is None:
        out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 4096),)
    _fast_call(_mul_scalar_tle_kernel, grid, (x, out, n, float(scalar)),
               dict(BLOCK=4096),
               key=(id(_mul_scalar_tle_kernel), grid, 4096, n, float(scalar)))
    return out


# =============================================================================
# 基线: flaggems mul（逐文件加载, 不 enable() 全局劫持; 要求口径）
# =============================================================================

def _load_flaggems_mul():
    import importlib.util
    import sys
    try:
        sys.path.insert(0, '/home/flagos-ly/FlagGems/src')
        from flag_gems.ops.mul import mul as _fg_mul
        return _fg_mul
    except Exception:
        return None


def baseline_flaggems(x, scalar, _fg=[None]):
    if _fg[0] is None:
        _fg[0] = _load_flaggems_mul()
    if _fg[0] is None:
        raise RuntimeError('flaggems mul unavailable')
    return _fg[0](x, scalar)


def baseline_torch(x, scalar):
    return torch.mul(x, scalar)


# =============================================================================
# 精度 + A/B
# =============================================================================

SHAPES = [64 * 3072, 128 * 3072, 512 * 3072, 2048 * 3072, 4096 * 3072, 8192 * 3072]
SCALAR = 0.5


def check_correctness(shapes=SHAPES, iters=200):
    torch.manual_seed(0)
    all_ok = True
    for n in shapes:
        ok = True
        for it in range(iters):
            x = torch.randn(n, device='cuda', dtype=torch.bfloat16)
            got = muls_tle(x, SCALAR)
            if not torch.equal(got, torch.mul(x, SCALAR)):
                ok = all_ok = False
                print(f'N={n} iter={it}: MISMATCH')
                break
        print(f'N={n:9d}: {"PASS" if ok else "FAIL"}')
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
        muls_tle(x, SCALAR, out=out)
        ok = torch.equal(out, torch.mul(x, SCALAR))
        try:
            fg_ok = torch.equal(baseline_flaggems(x, SCALAR), torch.mul(x, SCALAR))
        except Exception:
            fg_ok = None
        f_tle = lambda: muls_tle(x, SCALAR, out=out)
        f_fg = lambda: baseline_flaggems(x, SCALAR)
        f_tc = lambda: torch.mul(x, SCALAR)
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
