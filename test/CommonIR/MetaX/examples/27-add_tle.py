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

"""27 Add（MetaX TLE / CommonIR 实现）—— elementwise add.

profile 契约（28 号, 2026-12-14）:
    Add  2.88%  shape [6144] dtype BF16   （两输入同形, x + y; alpha 语义保留）

算子界定: torch.aten::add 的 [6144] BF16 档 —— 逐元素加, 输出同形。
    out[i] = x[i] + y[i] * alpha（alpha=1 即纯加; 保留 flaggems add 的 alpha 形参）
37KB 传输 = 纯 launch-bound（本机 launch 地板 ~21.5us, kernel device 仅 ~2.4us,
torch profiler 实证 at::native::vectorized_elementwise_kernel<4>）。

基线清点（四库, 2026-12-14 扫描）:
  - flaggems ops/add.py: pointwise_dynamic Triton, 可独立调用（逐文件加载）
  - FlagGems-vllm: 无普通 add（仅 add_rms_norm 融合形态）
  - mcoplib: 无 elementwise add（仅 fused_add_*rmsnorm 融合形态）
  - vLLM-metax / maca 库: torch 原生 aten::add 即最强 native 路径
  **对比基线 = flaggems add**（要求口径, 同 op25）; torch native 21.5-23us
  是物理参照（launch 地板）。

版本历史:
  v1.0（2026-12-14）初版:
    - plain Triton add + iglp epilogue（bitwise 零影响, 噪声级 1.000x, p9 探针）
    - fast-call launcher 直呼（op23/24/25/19 同款手法）: 稳态 21-23us 与
      torch native 持平, 打掉 flaggems 的 pointwise_dynamic wrapper 开销
      （wall 口径 flaggems 102us vs 交付 22us = 4.6x; do_bench 口径 1.00x 平）
    - BLOCK=4096 w4 单档（BLOCK sweep 20 组合差 <3%, launch-bound 无调优空间）
    - 证伪（探针 /dev/shm/p27add/）: mcMemcpy2DAsync 三段 copy+add（46us vs
      单 kernel 34us, 反输）; cache_modifier/eviction_policy（大 N 噪声级）;
      BLOCK/warps 大范围 sweep（launch-bound 无差异）
  v1.1（2026-12-14）稳态 dispatch 收紧:
    - fast-call 稳态路径去掉 per-call 的 is-tensor 循环与 dict 查找:
      模板组装时固定 tensor 槽位索引（X=9/Y=10/OUT=11）, 稳态只做
      stream 刷新 + 3 个槽位写 + launcher 直呼
    - wall 口径: out-reuse 稳态 25.0 → 22.4us（与 torch native 21.5-23.4
      地板对齐）; alloc-in 口径 28.1 → 24.8us（剩 2.5us 是 torch.empty_like
      7.4us 与 launcher 的固定成本, 不可再省——p41 CPU 微剖析: dispatch
      机器共 0.5us, 其余是 launcher 本体）
    - async_copy/gvm_arrive/barrier smem 变体探针（p44）: 37.4us 平, 证伪
      （bandwidth-fill 族, smem 往返无重叠对象——op21/25 同结论）
    - set_layout BlockEncoding 钉 1-D add（p45）: ConvertTritonToTritonGPU
      编译断（PassManager::run failed）, 本 build 对 1-D elementwise 钉
      布局不可用——与 op18 MmaEncoding 证伪同族
  v1.2（2026-12-15）bare steady-state:
    - 稳态 hooks/launch_metadata 置 None（launch_metadata Python 侧组装
      ~1.4us/次; op24-muls v1.1 同款手法）。全档 fg/TLE 3.92-4.13x,
      alloc-in 24.6-25.7us, bitwise 门全 PASS。
  运行: python 25-add_tle.py            # 精度 + A/B

精度: torch.equal 逐位（纯 bf16 加, 无舍入路径差异——双方都是
load bf16 -> add -> store bf16, 无中间 promotion 差异可容）。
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
# TLE kernel: flat elementwise add + iglp epilogue
# =============================================================================


@triton.jit
def _add_tle_kernel(X, Y, OUT, N, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0).to(tl.float32)
    out = x + (y * alpha).to(x.dtype)
    tl.store(OUT + offs, out, mask=mask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


@triton.jit
def _add_tle_kernel_alpha1(X, Y, OUT, N, BLOCK: tl.constexpr):
    """alpha=1 fast path: 纯 bf16 加, 无 promotion（与 torch native bitwise 对齐）."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, x + y, mask=mask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# =============================================================================
# fast-call launcher（op23/24/25/19 同款手法, 2026-12-14）
# =============================================================================

_FLC = {}

# v1.1: 稳态槽位索引（tensor 参数在模板中的固定位置, 组装后不再 is-tensor 扫描）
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
    # v1.2 bare steady-state: 直接槽位写 + hooks/launch_metadata 置 None
    # （launch_metadata Python 侧组装 ~1.4us/次; op24-muls v1.1 实测
    #   trimmed 22.6 -> bare 21.2us, bitwise 零影响）
    tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
    tmpl[6] = tmpl[7] = tmpl[8] = None
    base = _SLOT_BASE
    for i in range(len(args)):
        if torch.is_tensor(args[i]):
            tmpl[base + i] = args[i]
    launcher(*tmpl)


def add_tle(x, y, alpha=1.0, out=None):
    """交付入口: out = x + y*alpha。alpha=1 走纯 bf16 快路径（与 torch native
    bitwise 对齐）; 其余走 promotion 路径。out 可选复用。"""
    if out is None:
        out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 4096),)
    if alpha == 1.0:
        _fast_call(_add_tle_kernel_alpha1, grid, (x, y, out, n),
                   dict(BLOCK=4096),
                   key=(id(_add_tle_kernel_alpha1), grid, 4096, n))
    else:
        _fast_call(_add_tle_kernel, grid, (x, y, out, n, float(alpha)),
                   dict(BLOCK=4096),
                   key=(id(_add_tle_kernel), grid, 4096, n, float(alpha)))
    return out


# =============================================================================
# 基线: flaggems add（逐文件加载, 不 enable() 全局劫持; 要求口径）
# =============================================================================

def _load_flaggems_add():
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location(
            'fg_add', '/home/flagos-ly/FlagGems/src/flag_gems/ops/add.py')
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return lambda x, y: m.add(x, y, alpha=1)
    except Exception:
        return None


def baseline_flaggems(x, y, _fg=[None]):
    if _fg[0] is None:
        _fg[0] = _load_flaggems_add()
    if _fg[0] is None:
        raise RuntimeError('flaggems add unavailable')
    return _fg[0](x, y)


def baseline_torch(x, y):
    return x + y


# =============================================================================
# 精度 + A/B
# =============================================================================

SHAPES = [6144, 8192, 49152, 393216, 786432, 12582912]


def check_correctness(shapes=SHAPES, iters=200):
    torch.manual_seed(0)
    all_ok = True
    for n in shapes:
        for it in range(iters):
            x = torch.randn(n, device='cuda', dtype=torch.bfloat16)
            y = torch.randn(n, device='cuda', dtype=torch.bfloat16)
            got = add_tle(x, y)
            ok = torch.equal(got, x + y)
            if not ok:
                all_ok = False
                print(f'N={n} iter={it}: MISMATCH')
                break
        # alpha path
        x = torch.randn(n, device='cuda', dtype=torch.bfloat16)
        y = torch.randn(n, device='cuda', dtype=torch.bfloat16)
        got = add_tle(x, y, alpha=2.0)
        ok = torch.allclose(got.float(), (x + y * 2.0).float(), rtol=1e-2, atol=1e-2)
        if not ok:
            all_ok = False
            print(f'N={n} alpha=2: MISMATCH')
        print(f'N={n:9d}: {"PASS" if ok else "FAIL"}')
    return all_ok


def wall(fn, n=30):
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


_FLUSH = [None]


def bench_ab(shapes=SHAPES, rounds=9):
    _FLUSH[0] = torch.empty(256 * 1024 * 1024 // 4, device='cuda')
    print(f"{'N':>9s} {'tle':>8s} {'fg':>8s} {'fg/tle':>8s} {'torch':>8s} {'tc/tle':>8s} {'match':>6s}")
    for n in shapes:
        x = torch.randn(n, device='cuda', dtype=torch.bfloat16)
        y = torch.randn(n, device='cuda', dtype=torch.bfloat16)
        out = torch.empty_like(x)
        add_tle(x, y, out=out)
        ok = torch.equal(out, x + y)
        try:
            fg_ok = torch.equal(baseline_flaggems(x, y), x + y)
        except Exception:
            fg_ok = None
        f_tle = lambda: add_tle(x, y, out=out)
        f_fg = lambda: baseline_flaggems(x, y)
        f_tc = lambda: x + y
        fns = [f_tle, f_fg, f_tc]
        ms = []
        for r in range(rounds):
            for f in fns:
                ms.append((f, wall(f, n=15)))
        # collect medians per fn across rounds
        vals = [[], [], []]
        for r in range(rounds):
            for i, f in enumerate(fns):
                vals[i].append(wall(f, n=15))
        mt, mf, mtc = (statistics.median(v) for v in vals)
        print(f'{n:9d} {mt:8.1f} {mf:8.1f} {mf/mt:8.3f} {mtc:8.1f} {mtc/mt:8.3f} '
              f'{"y" if ok else "X"}{"y" if fg_ok else ("n" if fg_ok is not None else "-")}')
        del x, y, out


if __name__ == '__main__':
    import sys
    if '--accuracy' in sys.argv:
        ok = check_correctness()
        sys.exit(0 if ok else 1)
    if '--perf' in sys.argv:
        bench_ab()
        sys.exit(0)
    # default: accuracy then A/B
    ok = check_correctness(shapes=[6144, 49152], iters=50)
    print()
    bench_ab()
