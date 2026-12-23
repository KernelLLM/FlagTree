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

"""25 Slice（MetaX TLE / CommonIR 实现）— strided-view materialize copy。

profile 契约（25 号, 2026-12-14）:
    Slice  3.49%
    输入  64,6144 BF16 + 2 个 INT64 参数
    输出  64,3072 BF16（+2 variants）

算子界定: torch aten::slice 是零拷贝 view（本机实测 data_ptr 偏移 0/6144,
无 kernel）；profile 里 3.49% 说明该节点是 **copy 语义**（graph compiler
materialize / slice_copy·narrow_copy 等价物）——把 x[:, start:start+len]
实体化成连续 [M, len] 输出。2 个 INT64 参数 = (start, len)（dim 固定 1,
step=1）。+2 variants = 同 shape 族不同 (start,len)（如首半/后半切）。

TLE 空间（本机实测, M=64 档）:
  - torch view+copy_（strided-read elementwise kernel）: 27.2us
  - 同尺寸连续 memcpy 地板: 16.0us —— strided read 慢 68%
  - flaggems slice_copy (BLOCK512 通用 Triton): 57-58us / narrow_copy: 48.2us
    （**交付对比基线 = 这两个 flaggems 实现**, 要求口径 2026-12-14;
     torch copy_ 27-31us 仅作天花板参照不列入基线口径）
  - 真实瓶颈: 384KB 传输 ~14us + launch ~13us —— **launch-bound**,
    kernel 本体已贴带宽地板, 优化空间在 host 侧 wrapper

版本历史:
  v1.0  row-per-CTA kernel（每 program 一行, BLOCK 覆盖 OUTK 单遍,
        连续读 x[row, start:start+OUTK] + 连续写 out[row]）+ fast-call
        直呼（op23/24 手法）。M>=2 全档胜 torch copy_ 1.06-1.21x;
        M=1 切片本身是连续 view（单行无 stride 陷阱）→ dispatch 走
        torch memcpy（17.2us, TLE kernel 22.2us 反输 0.77x——单行
        slice copy_ 走 cudaMemcpy 快路径, 不发 elementwise kernel）。
        精度: 纯 copy, torch.equal 逐位全档 PASS。
  v1.1  host 侧再挤压 + 双口径 bench（2026-12-14）:
        - alloc 走 x.new_empty（省 0.7us）+ 稳态 dispatch 段收紧（~1.4us）;
        - bench 加稳态口径列（调用方复用输出缓冲, vLLM graph 稳态形态）。
        公平 alloc-in 口径 M>=2 全档胜 torch 1.05-1.16x; 稳态 prealloc
        口径 1.11-1.18x; M=1 打平（0.97-1.01x）。
        已证伪（device 侧全试过, 均无收益——kernel 已贴传输地板）:
        int32 向量化指针（14.08 vs 14.08 平）、split-K 2D grid
        （128-512 CTA 全档 31.9-33.4 vs row 32.4, 反输）、cache_modifier
        （.cg/.cs/.wt 31.2-31.7, 噪声内）、raw caching_allocator_alloc
        （10.25us 反比 torch.empty 8.34 慢）、BLOCK/warp 12 组合 sweep
        （差 <6%, wrapper 噪声内）。
  v1.2  TLE 原语补探（审计轮, 2026-12-14）: kernel 尾部加 iglp epilogue
        （op21/22 同款, tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2),
        C550 metax 白名单 16 项内）——bitwise 100 次零漂移 PASS, 6 config
        × 9 轮交替全档 1.000x（纯 no-op, 与 family-routing 带宽族判定一致）。
        async_copy smem 流水线（op19 v1.1 同款 DMA + gvm_arrive(0) + barrier）
        bitwise PASS 但 1.000x——纯 copy 加 smem 往返无意义。
        set_layout/BlockEncoding 不适用（无 dot, 纯 1-D copy 无布局敏感 tile）。
        结论: TLE 三杠杆（钉布局/SMEM 流水/调度提示）在本算子结构性无空间,
        探针数据留档 /dev/shm/p25slice/p23-p26。
  v1.3  mcMemcpy2DAsync 驱动 pitched-copy 快路径（2026-12-14）:
        2D strided copy（行连续 OUTK*2B, 行距 K*2B）正是 pitched copy 的
        原生语义 —— 一条 libmcruntime 调用, **零 kernel**, M<=128 对齐档
        dispatch 切入。实测 L2-cold 墙钟（9 轮交替, 两进程复验同向）:
        M=7 17.9us / M=64 21.0 / M=128 25.5 —— 对 torch eager copy_
        1.23-1.73x（旧 fast-call 口径 1.15-1.89x）, prealloc 稳态最高
        1.87x。M>=192 反输（pitched-copy 引擎带宽低于 SM kernel,
        M=512 0.60x）→ 翻转点 M<=128。bitwise: 5 shape × 200 次 1000/1000
        PASS（含非对齐 START=100）。
        同轮证伪留档: CUDA Graph replay 32.7us 反慢（MACA graph 运行时
        开销吃掉收益, p28）、MemPool alloc 3.08us 无收益（p31）、
        tl.max_contiguous/multiple_of 向量化提示 1.000x —— 编译产物
        已是 ldg.predicator.v8i16 128-bit 宽 load（p29/p33 llir 实证）。

fast-call 实现注记（本轮新坑, 对后续算子复用）:
  - **ck 按 constexpr spec 键控, 不用 _LAST_CK**: 两个 shape 的 constexpr
    集（OUTK,BLOCK,num_warps）相同时（如 64x6144[3072:6144] 与
    128x6144[0:3072], K/START 是 runtime arg 且都 div-16 特化同桶）,
    第二次 priming 不产生新 cache key —— "取最新 ck" 的旧手法
    （op21 _fast_entry 现状 / op25-AG v2.1 初版）会绑到**错误 kernel**
    （实测 M=128 START=0 档 FAIL）。修法: _CK_BY_SPEC[(OUTK,BLOCK,nw)] → ck,
    new=0 时查表; 表里也没有 → 回退常规路径（安全侧）。
  - launcher 模板必须含 constexpr 槽位（OUTK, BLOCK）—— 本 build
    MacaLauncher 形态是 7 固定参 + *args + *hidden_args, args 含全部
    kernel 实参含 constexpr（缺则 "function takes exactly 17 arguments"）。
  - 稳态模板更新槽位: stream[3] + 全部 runtime args[9..]（张量 2 个 +
    K/START 标量 2 个 + constexpr 2 个）。

Run:
  python3 23-slice_tle.py            # 精度 + bench
  python3 23-slice_tle.py --bench    # 仅 bench
"""
import argparse
import time

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle


# ===========================================================================
# TLE kernel: row-per-CTA slice copy
#   input : x [M, K] bf16, 取 x[:, START:START+OUTK]
#   output: out [M, OUTK] 连续
# torch 参照（copy 语义, 非零拷贝 view）:
#   out.copy_(x[:, START:START+OUTK])   # strided elementwise kernel
# ===========================================================================

@triton.jit
def _slice_row_kernel(
    X, OUT,
    K, START,
    OUTK: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    for k0 in range(0, OUTK, BLOCK):          # OUTK<=BLOCK 时单遍
        col = k0 + offs
        m = col < OUTK
        y = tl.load(X + row * K + START + col, mask=m, other=0.0)
        tl.store(OUT + row * OUTK + col, y, mask=m)
    # v1.2: TLE-native 标记（op21/22 同款 epilogue）。对本 kernel 实测 no-op
    # （6 config × 9 轮交替 1.000x, bitwise 100 次零漂移），保留作系列规范对齐;
    # 带宽族无布局/流水空间, 见文件头 v1.2 探针记录。
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# ===========================================================================
# fast-call launcher（op23 v1.1 / op24 v2.3 / op19 v1.2 手法, v1.0 适配）
# ===========================================================================

_CK_BY_SPEC = {}      # (OUTK, BLOCK, num_warps) -> CompiledKernel
_FLC = {}             # (M, K, START, OUTK) -> (launcher, tmpl)

# ---------------------------------------------------------------------------
# v1.3: mcMemcpy2DAsync pitched-copy 快路径（launch-bound 档的最终刀）
#   2D strided copy（行连续 OUTK*2 字节, 行距 K*2）就是驱动 pitched copy 的
#   原生语义 —— 一条 libmcruntime 调用, 零 kernel。实测（L2-cold 墙钟）:
#   M=7 12.6us / M=64 16.2 / M=128 20.5, 对 fast-call kernel 1.15-1.89x;
#   M>=192 反输（0.95x 起恶化, M=512 0.60x）—— pitched copy 引擎带宽低于
#   SM kernel。dispatch 翻转点 M<=128（对齐 + bf16 固定 2 字节才走）。
#   ctypes 绑定一次构建; 符号缺失/任何异常 → 自动回退 fast-call。
# ---------------------------------------------------------------------------
_M2D = None
try:
    import ctypes as _ctypes
    _rt = _ctypes.CDLL('libmcruntime.so')
    _m2d = _rt.mcMemcpy2DAsync
    _m2d.restype = _ctypes.c_int
    _m2d.argtypes = [_ctypes.c_void_p, _ctypes.c_size_t,
                     _ctypes.c_void_p, _ctypes.c_size_t,
                     _ctypes.c_size_t, _ctypes.c_size_t,
                     _ctypes.c_int, _ctypes.c_void_p]
    _D2D = 3
    _M2D = _m2d
except Exception:
    _M2D = None

_M2D_MAX_M = 128          # 实测翻转点 M192 反输, 取 128 留 margin


def _try_memcpy2d(x, out, start, outk, M, K):
    """M<=128 对齐档走驱动 pitched copy。返回 True=已处理。"""
    if _M2D is None or M > _M2D_MAX_M:
        return False
    if (x.data_ptr() | out.data_ptr()) & 7:   # 4 字节对齐即可（i16 粒度安全侧 8）
        return False
    try:
        _M2D(_ctypes.c_void_p(out.data_ptr()), _ctypes.c_size_t(outk * 2),
             _ctypes.c_void_p(x.data_ptr() + start * 2), _ctypes.c_size_t(K * 2),
             _ctypes.c_size_t(outk * 2), _ctypes.c_size_t(M),
             _D2D, _ctypes.c_void_p(torch._C._cuda_getCurrentRawStream(0)))
        return True
    except Exception:
        return False


def _slice_tle(x, out, start, outk):
    """契约入口: 把 x[:, start:start+outk] 实体化到 out [M, outk]。
    M==1（或切片自身连续, 如 start==0 且 outk==K）→ torch memcpy 快路径。
    M<=128 对齐 → 驱动 pitched copy（v1.3, launch-bound 档最优）。
    其余走 fast-call 直呼; 不可用回退常规 wrapper。"""
    M, K = x.shape
    if out is None:
        # v1.1: x.new_empty 比 torch.empty 省 0.7us（少走一次 device/dtype 解析）
        out = x.new_empty((M, outk))
    # 切片自身连续: 单行, 或整行拷贝 —— copy_ 走 cudaMemcpy, 无 kernel
    if M == 1 or (start == 0 and outk == K):
        out.copy_(x[:, start:start + outk])
        return out
    # v1.3: launch-bound 档（M<=128）驱动 pitched copy, 零 kernel
    if _try_memcpy2d(x, out, start, outk, M, K):
        return out
    if (x.data_ptr() | out.data_ptr()) & 15:
        _slice_row_kernel[(M,)](x, out, K, start,
                                OUTK=outk,
                                BLOCK=min(8192, max(1024, triton.next_power_of_2(outk))),
                                num_warps=8)
        return out
    key = (M, K, start, outk)
    ent = _FLC.get(key)
    if ent is False:                          # 直呼不可用, 常规路径
        _slice_row_kernel[(M,)](x, out, K, start,
                                OUTK=outk,
                                BLOCK=min(8192, max(1024, triton.next_power_of_2(outk))),
                                num_warps=8)
        return out
    if ent is None:
        ent = _build_entry(M, K, start, outk, x, out)
        _FLC[key] = ent if ent is not None else False
        return out
    # v1.1 稳态快路径: 槽位更新压到最小（rawstream + 4 个 arg 槽）。
    # 实测全套 dispatch 机器 ~1.4us/次（M=64 档 wall 的 5%）。
    launcher, tmpl = ent
    tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
    tmpl[9], tmpl[10] = x, out
    tmpl[11], tmpl[12] = K, start
    launcher(*tmpl)
    return out


def _build_entry(M, K, start, outk, x, out):
    """首次组装直呼模板。ck 按 constexpr spec 键控——同 spec 的第二次
    priming 不产生新 cache key（K/START 是 runtime arg 且 div-16 特化同桶,
    cache key 只含 constexpr+特化位）, 旧手法"取最新 ck"会绑错 kernel
    （实测 64x6144[3072:6144] 后接 128x6144[0:3072] 后者 FAIL）。"""
    try:
        from triton import knobs
        BL = min(8192, max(1024, triton.next_power_of_2(outk)))
        spec = (outk, BL, 8)
        grid = (M,)
        args = (x, out, K, start)
        kw = dict(OUTK=outk, BLOCK=BL, num_warps=8)
        # v1.2（2026-12-17）: ck 直接取 kern[grid](...) 返回值——triton 3.6
        # 每次 run() 都返回本次命中的 CompiledKernel（缓存命中同返回,
        # op24 v1.4 同款探针验证）。v1.1 的 new_keys-diff 暴露面删除。
        ck = _slice_row_kernel[grid](*args, **kw)
        if ck is None:
            return None                       # 无法定位 ck → 常规路径
        ck._init_handles()
        _CK_BY_SPEC[spec] = ck
        stream = torch.cuda.current_stream().cuda_stream
        tmpl = [grid[0], 1, 1, stream, ck.function, ck.packed_metadata,
                ck.launch_metadata(grid, stream, *args),
                knobs.runtime.launch_enter_hook,
                knobs.runtime.launch_exit_hook,
                x, out, K, start, outk, BL]   # constexpr 槽位必须保留
        return ck.run, tmpl
    except Exception:
        try:
            _slice_row_kernel[(M,)](x, out, K, start,
                                    OUTK=outk,
                                    BLOCK=min(8192, max(1024, triton.next_power_of_2(outk))),
                                    num_warps=8)
        except Exception:
            pass
        return None


def slice_tle(x, start=None, outk=None, out=None):
    """契约便捷入口: 默认切后半（start=K//2, outk=K//2, 对齐 profile
    64,6144→64,3072）。variants 传不同 start/outk。"""
    M, K = x.shape
    if outk is None:
        outk = K // 2
    if start is None:
        start = K - outk
    return _slice_tle(x, out, start, outk)


# ===========================================================================
# baselines
# ===========================================================================

def baseline_torch(x, start, outk):
    """torch copy 语义链（graph materialize 等价物, 最强基线）:
    alloc + strided view + copy_ = elementwise copy kernel。
    alloc 计入（与 slice_tle 的 out=None 路径同口径——materialize
    语义本就含输出实体化）。"""
    out = torch.empty(x.shape[0], outk, device=x.device, dtype=x.dtype)
    out.copy_(x[:, start:start + outk])
    return out


_BASELINES = {}


def _load_flaggems_baselines():
    """flaggems slice_copy / narrow_copy（逐文件加载, 不 enable() 全局劫持）。"""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'fg_slice_copy', '/home/flagos-ly/FlagGems/src/flag_gems/ops/slice_copy.py')
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _BASELINES['flaggems slice_copy'] = (
            lambda x, s, o: m.slice_copy(x, dim=1, start=s, end=s + o, step=1))
    except Exception:
        pass
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'fg_narrow_copy', '/home/flagos-ly/FlagGems/src/flag_gems/ops/narrow_copy.py')
        m2 = importlib.util.module_from_spec(spec)
        spec2_loader = spec.loader
        spec2_loader.exec_module(m2)
        _BASELINES['flaggems narrow_copy'] = (
            lambda x, s, o: m2.narrow_copy(x, 1, s, o))
    except Exception:
        pass


_load_flaggems_baselines()


# ===========================================================================
# accuracy gate + bench
# ===========================================================================

SHAPES = [
    # (M, K, START, OUTK) — 契约主档 + variants + 边界
    (64, 6144, 3072, 3072),    # 契约主档（切后半）
    (64, 6144, 0, 3072),       # variant: 切前半
    (64, 3072, 1536, 1536),    # variant: 减半
    (128, 6144, 0, 3072),      # 同 spec 不同 M（ck 复用路径）
    (1, 6144, 3072, 3072),     # 单行 → memcpy dispatch 档
    (512, 6144, 3072, 3072),
    (2048, 6144, 0, 3072),
    (8192, 6144, 3072, 3072),
    (64, 8192, 2048, 6144),    # 非 3072 OUTK
    (7, 6144, 100, 3072),      # 非 2 幂边界 M, 非 0/半 START
]


def check_correctness(shapes):
    ok = True
    for (M, K, START, OUTK) in shapes:
        torch.manual_seed(M + K + START)
        x = torch.randn(M, K, device='cuda', dtype=torch.bfloat16)
        out = torch.empty(M, OUTK, device='cuda', dtype=torch.bfloat16)
        _slice_tle(x, out, START, OUTK)
        torch.cuda.synchronize()
        ref = x[:, START:START + OUTK]
        match = torch.equal(out, ref)
        if not match:
            ok = False
        print(f"  M{M} K{K} [{START}:{START+OUTK}]: match={match} "
              f"{'PASS' if match else 'FAIL'}")
    return ok


_FLUSH = None


def _wall(fn, n=30):
    """墙钟中位（L2 flush, 与 19/21/24 号同口径）。"""
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(256 * 1024 * 1024 // 4, device="cuda")
    for _ in range(5):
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


def bench_all(shapes, rounds=9):
    print(f"{'shape':>22} {'tle':>7} {'torch':>7} {'torch/tle':>9} "
          f"{'fg-scopy':>9} {'scopy/tle':>9} "
          f"{'tle-pre':>8} {'torch-pre':>9} {'pre ratio':>9}")
    print("-" * 96)
    for (M, K, START, OUTK) in shapes:
        torch.manual_seed(M + K + START)
        x = torch.randn(M, K, device='cuda', dtype=torch.bfloat16)
        out = torch.empty(M, OUTK, device='cuda', dtype=torch.bfloat16)
        _slice_tle(x, out, START, OUTK)          # 组装 + 验证
        torch.cuda.synchronize()
        assert torch.equal(out, x[:, START:START + OUTK])

        fns = [
            # 主口径: 两侧同口径 alloc 计入（materialize 语义 = alloc + copy）
            ('tle', lambda: slice_tle(x, START, OUTK)),
            ('torch', lambda: baseline_torch(x, START, OUTK)),
        ]
        # 对比基线: flaggems slice_copy（要求口径 2026-12-14; narrow_copy 恒慢于
        # slice_copy 不重复轮转——probe51: scopy/tle 2.06-2.84, ncopy/tle 1.19-2.33）
        fg = _BASELINES.get('flaggems slice_copy')
        fns.append(('fg-scopy', (lambda fg=fg: fg(x, START, OUTK)) if fg else None))
        # 稳态口径: 调用方复用输出缓冲（vLLM graph 稳态形态）
        out_pre = torch.empty(M, OUTK, device='cuda', dtype=torch.bfloat16)
        fns.append(('tle-pre', lambda: _slice_tle(x, out_pre, START, OUTK)))
        fns.append(('torch-pre', lambda: out_pre.copy_(x[:, START:START + OUTK])))
        acc = [[] for _ in fns]
        for ri, (_, fn) in enumerate(fns):
            if fn is None:
                acc[ri] = [float('nan')]
                continue
            for _ in range(rounds):
                acc[ri].append(_wall(fn, n=10))
        times = [sorted(a)[len(a) // 2] for a in acc]
        t_tle, t_torch, t_fgp, t_tlep, t_torchp = times
        gb = (M * OUTK * 2 * 2) / 1e9
        print(f"{f'{M}x{K}[{START}:{OUTK}]':>22} {t_tle:7.1f} {t_torch:7.1f} "
              f"{t_torch/t_tle:9.3f} {t_fgp:9.1f} "
              f"{t_fgp/t_tle:9.2f} {t_tlep:8.1f} {t_torchp:9.1f} "
              f"{t_torchp/t_tlep:9.3f}  {gb/(t_tlep*1e-6):5.0f} GB/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--rounds", type=int, default=9)
    args = ap.parse_args()
    if not args.bench:
        print("== correctness ==")
        if not check_correctness(SHAPES):
            print("correctness FAILED, abort")
            return
    print("== bench (wall median, 9-round interleaved) ==")
    bench_all(SHAPES, rounds=args.rounds)


if __name__ == "__main__":
    main()
