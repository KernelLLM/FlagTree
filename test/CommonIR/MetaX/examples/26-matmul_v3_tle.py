"""26 TLE (MetaX) MatMulV3 — FP32 router GEMM（MiniMax-M3 MoE gate）, v1.4。

契约（profile）:
    MatMulV3  3.40%  shape [8,6144] x [128,6144] dtype FP32  → out [8,128] FP32

语义: 路由器 GEMM。x [M,6144] fp32 × W.T [6144,128] fp32 → logits [M,128] fp32。
vLLM 生产路径（vllm_metax/models/deepseek_v4/metax/gate_linear.py）:
    M<=32 且 (H,E) 支持时走专用 fp32 router kernel; 否则 mcBLAS sgemm（torch.mm）。
本契约 shape (6144,128) 在支持白名单内, M=8 即 profile 档。
数学语义 = 全 fp32 FMA（mcBLAS sgemm kernel 实测 vs fp64 oracle: median rel
2.9e-7 / p99 1.2e-5 = fp32 累加量级）。
TLE kernel 用 fp32 FMA 逐元素乘加 + deferred sum, 同语义。
⚠️ allow_tf32 默认 True 且**必须显式关掉**: 本 build tf32 路径 torch.mm 换
kernel（M>=2: wall 87us / dev 66us, 数值 rel 3.1e-2）——又慢又不达标。
本文件 bench 与精度门均显式 allow_tf32=False（生产 vLLM gate_linear 走
fp32_router_gemm 不经此路径; 对比基线统一取 fp32 sgemm 快档 37us, 对
TLE 更严）。

基线（本轮全量清点, 2026-12-14）:

| 库 | 入口 | 状态 |
|---|---|---|
| FlagGems | aten.mm → _metax/ops/mm.py libtuner Triton mm | ✅ 134.5us（fp32 慢档, 调参空间全扫过） |
| FlagGems-vllm | ops/fp32_router_gemm.py（(6144,128) 白名单, tl.fma） | ✅ 83.9-86.5us — 最强同构基线 |
| mcoplib | op/vllm/fp32_router_gemm.cu 源码在（(6144,128) 白名单同款）, torch_bindings 注册在, **但本机 torch2.8 overlay 的 _C.abi3.so 未编入该 kernel**; 含它的 overlay 全是 torch2.10/maca3.8 ABI 不匹配 → 不可运行（同 ledger-24 mcoplib 判定法） | ✗ |
| vLLM-metax | csrc/libtorch_stable/fp32_router_gemm.cu（同源 CUDA kernel） | 代码级参考（vllm 包未装不可运行, 同 ledger-24） |
| maca (mcBLAS) | torch.mm fp32 → mcblas__Mck_sgemm_full_2m2n2k_xt_256TN32x64_AtomicAdd（9.2us device）+ CalcBeta（3.5us）双 kernel | ✅ 37-39us wall — 生产实际路径, 最强基线 |
| muca | 全机无此包（/opt/conda、/opt/maca、pip 全查无）; maca-tile 装了但 _cext C 扩展缺 ArraySpecialization import 崩 → 不可用 | ✗ |

主基线 = **mcBLAS sgemm（torch.mm fp32, 37-39us）**（生产真实路径 + 最快）;
次基线 = FlagGems-vllm fp32_router_gemm（83.9us, 同构 Triton）。

关键实测（本机 C550, 2026-12-14）:

  * mcBLAS sgemm fp32（allow_tf32=False）wall 37-39us = dev 12.1us（mcBLAS 双 kernel
    9.2+3.5）+ ~25us host。allow_tf32=True（torch 默认!）反而换慢 kernel:
    wall 87us / dev 66us, rel 3.1e-2 不达标 → 全程显式 False（见上方 ⚠️）。
    M=1: mm wall 30.3 / dev 8.5（host 地板 ~22us）。
  * FlagGems fp32 router: tl.fma 逐 K 块即时 sum（accumulator [BM,BK] 后 axis=1 归约
    在每 step 做）, 83.9us。FlagGems 通用 mm: 134.5us（fp32 在 libtuner 表内是慢档）。
  * TLE v1.1: deferred-sum（acc [BM,BK] 整 K 循环累加, 最后一次 axis=1 归约）+
    2-expert/CTA（省一半 a 的 L2 重读）+ fast-call 直呼（op23 v1.1 手法）+
    M<=4 专用 1-expert BM1 核（probe41/44: M1-M4 下 2e/BM8 的掩码行纯浪费,
    1e/BM1 全员有效 → wall 22-24 vs mm 30-37）。
  * 即时 sum 每轮 axis=1 归约（fg-vllm 式）47us — deferred 省的是每轮的 2048-lane
    归约树; 1-expert deferred 35.5us — 2-expert 省的是 a 重读; 4-expert 48.6us —
    寄存器压力翻转。tl.dot ieee 174-458us 证伪（fp32 MMA 慢路径, ledger-18/20 同结论）。
  * split-K atomic（KS=2..16）48-55us — 证伪（atomic + zero_ 开销 > 收益）。
  * M=12: 1e BM4 BK1024 nrb3 32.2us（probe51）= 1.16x；M=16: 2e BM8 BK1024
    nrb2 36.5us 与 mm 36.5 打平（0.99-1.02x 噪声带内）。
    M=32: 最好 48.6us vs mcBLAS 39.3 = 0.81x — **证伪判停**（fma 逐 expert
    模式每 expert 重读 x, 大 M 时 x 重读流量放大; mcBLAS 的 tile 化 sgemm 在
    大 M 有结构优势）。dispatch: M<=16 TLE, M>16 mcBLAS（生产语义不变）。
  * M=1-4: 1e BM1 grid (E, M) fast-call — 23.8 vs mm 29.8 = 1.25x（M1）,
    23.6 vs 37.0 = 1.57x（M2）, 24.1 vs 37.2 = 1.54x（M4）。
  * M12/M16 dev 12.8→19us: nrb=2 → grid (64,2)=128 CTAs > 104 SM = 第二波尾巴
    （BM8 定档下无解; BM16/BM32 单块变体 22-41us 全劣, probe32）。wall 仍
    1.00-1.01x 持平。

dispatch 定档:
    M <=  4 → _k_1e（BM1 BK1024 w4, grid (E, M)）, fast-call 直呼
    M == 12 → _k_1e（BM4 BK1024 w4, grid (E, 3)）, fast-call 直呼
    M 5..16 → _k_2e（BM8 BK1024 w4 s1, grid (E//2, cdiv(M,8))）, fast-call 直呼
    M  > 16 → mcBLAS sgemm（生产路径, 语义/性能均最优）

精度门: M∈{1,7,8,16} × (6144,128) 契约 shape, mcBLAS fp64 对照
（max rel vs fp64 与 mcBLAS 自身同水位; maxdiff vs mcBLAS < 2e-4）。

运行: python 24-matmul_v3_tle.py            # 精度 + bench
      python 24-matmul_v3_tle.py --rounds 9
"""

import argparse
import os
import time

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle


# ===========================================================================
# TLE kernel: 2-expert deferred-sum FP32 router GEMM
# ===========================================================================

@triton.jit
def _router_gemm_2e_kernel(a_ptr, b_ptr, c_ptr, M, stride_xm, stride_wm,
                           E: tl.constexpr, K: tl.constexpr,
                           BM: tl.constexpr, BK: tl.constexpr):
    """每 CTA 处理 2 个 expert 列 × BM 行块。acc [BM, BK] 整 K 循环延迟归约。

    deferred-sum: 每轮 acc += x * w（[BM,BK] 对位 FMA, 无归约）, K 循环结束
    一次性 tl.sum(axis=1)。即时归约版（每轮 sum）47us, 本结构 25.6us device。
    2-expert: x tile 每轮载入一次供两个 expert 用, a 的 L2 重读减半
    （1-expert 35.5us → 2-expert 25.6us; 4-expert 寄存器压力翻转 48.6us）。

    v1.2 stride 参数化（2026-12-16 详检轮整改）: 旧版硬编码 rows*K,
    非连续 x（切片视角 stride≠K）读错行; x stride 改运行时形参
    stride_xm。"""
    e0 = tl.program_id(0) * 2
    rb = tl.program_id(1)
    rows = rb * BM + tl.arange(0, BM)
    rmask = rows < M
    acc0 = tl.zeros((BM, BK), tl.float32)
    acc1 = tl.zeros((BM, BK), tl.float32)
    for k0 in range(0, K, BK):
        cols = k0 + tl.arange(0, BK)
        x = tl.load(a_ptr + rows[:, None] * stride_xm + cols[None, :],
                    mask=rmask[:, None], other=0.0)
        w0 = tl.load(b_ptr + e0 * stride_wm + cols)
        w1 = tl.load(b_ptr + (e0 + 1) * stride_wm + cols)
        acc0 += x * w0[None, :]
        acc1 += x * w1[None, :]
    tl.store(c_ptr + rows * E + e0, tl.sum(acc0, axis=1), mask=rmask)
    tl.store(c_ptr + rows * E + e0 + 1, tl.sum(acc1, axis=1), mask=rmask)
    # TLE-native 标记（op18-31 系列规范对齐; p24iglp 实测 bitwise 零影响,
    # 0.998-1.003x 噪声级）。
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# dispatch 定档（--tune 谱系 /dev/shm/p26t/probe2-27.py, 2026-12-14）:
#   BK 精扫 {256,512,1024,2048} × w{1,2,4,8} × s{1..4}: BK1024 w4 s1 全档最优
#   （BK2048 差 <2%; BK512 档 1-expert 快但 2-expert 慢; s>=2 无增益）
# TLE 专用语法实测（probe58-65, 2026-12-14, 本 build triton 3.6.0+metax）:
#   tle.range(unroll/reorder) → TLEUnsupportedPrimitiveError（metax 后端不支持
#   'range' 原语; flaggems_vllm 同款调度在本 build 编译失败）
#   tle.gpu.metax.async_copy_global_to_local + gpu.alloc smem 双缓冲 → 可编译、
#   数值对，但 M8 44.6 vs plain 43.4 无增益（w 流量已被 L2 覆盖）
#   tle.gpu.metax.iglp(0..3) → 噪声级（±0.5us）; sched_bound(0,2) 签名不符编译错
#   → 本算子最优实现 stays plain tl.load 循环 + fast-call（TLE 原语无增益）
_CFG_BM = 8
_CFG_BK = 1024
_CFG_W = 4
_CFG_S = 1

_E = 128          # 契约 experts
_K = 6144         # 契约 hidden
_M_TLE_MAX = 16   # M>16 反输 mcBLAS（M32 最好 0.81x, 判停）


@triton.jit
def _router_gemm_1e_kernel(a_ptr, b_ptr, c_ptr, M, stride_xm, stride_wm,
                           E: tl.constexpr, K: tl.constexpr,
                           BM: tl.constexpr, BK: tl.constexpr):
    """M=1 专用: 1-expert/CTA, BM1（probe41: M1 下 2-expert/BM8 的 7 行掩码纯浪费,
    BM1 全员有效 → dev 16us → wall 22.2 vs mm 30.3 = 1.36x）。

    v1.2 stride 参数化（同 2e kernel, 2026-12-16 详检轮整改）。"""
    e = tl.program_id(0)
    rb = tl.program_id(1)
    rows = rb * BM + tl.arange(0, BM)
    rmask = rows < M
    acc = tl.zeros((BM, BK), tl.float32)
    for k0 in range(0, K, BK):
        cols = k0 + tl.arange(0, BK)
        x = tl.load(a_ptr + rows[:, None] * stride_xm + cols[None, :],
                    mask=rmask[:, None], other=0.0)
        w = tl.load(b_ptr + e * stride_wm + cols)
        acc += x * w[None, :]
    tl.store(c_ptr + rows * E + e, tl.sum(acc, axis=1), mask=rmask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# ===========================================================================



def _fast_entry(args, kw, grid, kern=None):
    if kern is None:
        kern = _router_gemm_2e_kernel
    # v1.4（2026-12-17）: ck 直接取 kern[grid](...) 的返回值——triton 3.6
    # 每次 run() 都返回本次命中的 CompiledKernel（缓存命中同返回）,
    # 无需 pre/new_keys diff。v1.3 的 new_keys-diff 在多 spec 混跑下
    # new_keys 为空 → 返 None → dispatch 层未池化 → 每次调用重 prime
    # + mm 双发射（M4/M8 档 62us, profiler 实锤 1e kernel + mcBLAS
    # 各 10 发/10 调）。
    ck = kern[grid](*args, **kw)
    if ck is None:
        return None
    ck._init_handles()
    launcher = ck.run
    names = kern.arg_names
    full = list(args) + [kw[n] for n in names[len(args):] if n in kw]
    tmpl = [grid[0], grid[1] if len(grid) > 1 else 1, grid[2] if len(grid) > 2 else 1,
            0, ck.function, ck.packed_metadata,
            ck.launch_metadata(grid, 0, *args),
            None, None] + full

    def fast_call(*new_args):
        # v1.3（2026-12-16 详检轮整改）: 闭包加 tensor 槽位刷新——旧形态
        # 组装后 launcher(*tmpl) 永远写组装时的 out1, 第二次调用的新
        # out2 是 stale empty → rel=nan/2（it=1 起 100% 复现）。op28/30
        # _fast_call 形态有槽位刷新, op24 闭包形态漏了。
        for i, a in enumerate(new_args):
            if torch.is_tensor(a):
                tmpl[9 + i] = a
        tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
        launcher(*tmpl)
    return fast_call


# M 档 fast-call 池: key = (M, stride_xm, stride_wm, device)（BM/BK 定档恒定,
# 只有 M 与行块数变; stride 进 key = 详检轮整改）
_FC_POOL = {}
_M1_POOL = {}


def _fast_entry_1e(args, kw, grid):
    """M1 专用 fast-call（1-expert kernel: 6 args + 4 constexpr）。

    arg_names: a_ptr,b_ptr,c_ptr,M,stride_xm,stride_wm,E,K,BM,BK —
    前6为 positional, 后4为 constexpr。full = positional + constexpr 全 10 项。

    v1.4（同 _fast_entry）: ck 直接取 kern[grid](...) 返回值。"""
    kern = _router_gemm_1e_kernel
    ck = kern[grid](*args, **kw)
    if ck is None:
        return None
    ck._init_handles()
    launcher = ck.run
    names = kern.arg_names
    full = list(args) + [kw[n] for n in names[len(args):] if n in kw]
    tmpl = [grid[0], grid[1] if len(grid) > 1 else 1, grid[2] if len(grid) > 2 else 1,
            0, ck.function, ck.packed_metadata,
            ck.launch_metadata(grid, 0, *args),
            None, None] + full

    def fast_call(*new_args):
        # v1.3（同 _fast_entry, 2026-12-16 详检轮整改）: 闭包加 tensor
        # 槽位刷新——同款 out1/out2 stale bug。
        for i, a in enumerate(new_args):
            if torch.is_tensor(a):
                tmpl[9 + i] = a
        tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
        launcher(*tmpl)
    return fast_call


def matmul_v3_tle(x, w, out=None):
    """FP32 router GEMM: x [M, 6144] fp32 × w [128, 6144] fp32.T → [M, 128] fp32。

    M<=16 走 TLE kernel（fast-call 直呼）; M>16 回 mcBLAS sgemm（torch.mm, 生产路径）。
    """
    M, K = x.shape
    E = w.shape[0]
    assert K == w.shape[1], "K mismatch"
    if out is None:
        out = torch.empty(M, E, device=x.device, dtype=torch.float32)
    if M > _M_TLE_MAX or not x.is_cuda:
        torch.mm(x, w.t(), out=out)
        return out
    if M <= 4:
        # M1-M4: 1-expert BM1 grid (E, M)（probe41/44/45: M1 22.2, M2 23.8 —
        # 均优于 2e BM8 的 30.5us）
        # key 补 stride_xm: 非连续 x（切片视角 stride≠K）若复用连续模板 =
        # 读错行（隔离复现 rel 1.286, 2026-12-16 详检轮实锤）。
        key = (M, x.stride(0), w.stride(0), x.device.index)
        fc = _M1_POOL.get(key)
        if fc is None:
            fc = _fast_entry_1e(
                (x, w, out, M, x.stride(0), w.stride(0)),
                dict(E=E, K=K, BM=1, BK=1024, num_warps=4, num_stages=1),
                (E, M))
            if fc is None:
                torch.mm(x, w.t(), out=out)
                return out
            _M1_POOL[key] = fc
            return out
        fc(x, w, out, M, x.stride(0), w.stride(0))
        return out
    if M == 12:
        # M12: 1-expert BM4 BK1024 nrb3（probe51: 32.2 vs 2e 36.5 vs mm 37.2）
        key = (M, x.stride(0), w.stride(0), x.device.index)
        fc = _FC_POOL.get(key)
        if fc is None:
            fc = _fast_entry(
                (x, w, out, M, x.stride(0), w.stride(0)),
                dict(E=E, K=K, BM=4, BK=1024, num_warps=4, num_stages=1),
                (E, 3), kern=_router_gemm_1e_kernel)
            if fc is None:
                torch.mm(x, w.t(), out=out)
                return out
            _FC_POOL[key] = fc
            return out
        fc(x, w, out, M, x.stride(0), w.stride(0))
        return out
    # M>=3: 2-expert deferred-sum 主线
    key = (M, x.stride(0), w.stride(0), x.device.index)
    fc = _FC_POOL.get(key)
    if fc is None:
        nrb = (M + _CFG_BM - 1) // _CFG_BM
        fc = _fast_entry(
            (x, w, out, M, x.stride(0), w.stride(0)),
            dict(E=E, K=K, BM=_CFG_BM, BK=_CFG_BK,
                 num_warps=_CFG_W, num_stages=_CFG_S),
            (E // 2, nrb))
        if fc is None:
            torch.mm(x, w.t(), out=out)
            return out
        _FC_POOL[key] = fc
        return out
    fc(x, w, out, M, x.stride(0), w.stride(0))
    return out


# ===========================================================================
# reference chain + accuracy gate
# ===========================================================================

def reference_chain(x, w):
    """torch.mm fp32（生产语义 mcBLAS sgemm 同款）。"""
    return torch.mm(x, w.t())


def check_correctness():
    ok = True
    torch.backends.cuda.matmul.allow_tf32 = False
    for M in (1, 7, 8, 16):
        torch.manual_seed(M * 13 + 7)
        x = torch.randn(M, _K, device="cuda", dtype=torch.float32)
        w = torch.randn(_E, _K, device="cuda", dtype=torch.float32)
        out = matmul_v3_tle(x, w)
        ref = reference_chain(x, w)
        # fp64 oracle 对照（双方应同水位）
        ref64 = torch.mm(x.double(), w.t().double())
        rel_tle = ((out.double() - ref64).abs() / ref64.abs().clamp_min(1e-6)).max().item()
        rel_mm = ((ref.double() - ref64).abs() / ref64.abs().clamp_min(1e-6)).max().item()
        maxdiff = (out - ref).abs().max().item()
        # 门: 相对差 vs mcBLAS < 2e-4（fp32 累加顺序差量级; M7 实测 1.1e-4,
        # 发生在 |ref|~141 处, 绝对差 4.7e-4 — 绝对门会误判, 同 ledger-22 门哲学）
        rel_mm_out = ((out - ref).abs() / ref.abs().clamp_min(1.0)).max().item()
        passed = rel_mm_out < 2e-4 and rel_tle <= max(rel_mm * 10, 1e-3)
        if not passed:
            ok = False
        print(f"  M{M}: rel-vs-mm {rel_mm_out:.3e}  rel-vs-fp64 TLE {rel_tle:.3e} "
              f"/ mm {rel_mm:.3e}  {'PASS' if passed else 'FAIL'}")
    return ok


# ===========================================================================
# bench（墙钟中位, 9 轮交替, L2 flush — op24 harness 同款）
# ===========================================================================

def _wall(fn, flusher, n=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for i in range(n):
        flusher.fill_(i)
        torch.cuda.synchronize()
        t0 = time.time()
        fn()
        torch.cuda.synchronize()
        ts.append((time.time() - t0) * 1e6)
    ts.sort()
    return ts[len(ts) // 2]


def bench(rounds=9):
    torch.backends.cuda.matmul.allow_tf32 = False
    flusher = torch.empty(256 * 1024 * 1024 // 4, device="cuda")

    # FlagGems-vllm fp32_router_gemm 基线（软依赖: 缺源码树只打印 n/a）
    fgv_fn = None
    try:
        import sys
        sys.path.insert(0, "/home/flagos-ly/FlagGems-vllm/src")
        import importlib
        m = importlib.import_module("flaggems_vllm.ops.fp32_router_gemm")
        fgv_fn = m.fp32_router_gemm
    except Exception:
        pass

    print("A/B（墙钟中位, 9 轮交替, L2 flush; 基线 = mcBLAS sgemm 生产路径"
          " + FlagGems-vllm fp32_router_gemm）:")
    print(f"  {'M':>4} {'TLE us':>9} {'基线us':>8} {'基线/TLE':>8} "
          f"{'fgv us':>9} {'fgv/TLE':>8}")
    for M in (1, 2, 4, 8, 12, 16, 32):
        torch.manual_seed(M)
        x = torch.randn(M, _K, device="cuda", dtype=torch.float32)
        w = torch.randn(_E, _K, device="cuda", dtype=torch.float32)
        out = torch.empty(M, _E, device="cuda", dtype=torch.float32)

        def tle_fn():
            matmul_v3_tle(x, w, out)

        def mm_fn():
            torch.mm(x, w.t(), out=out)

        acc = [[], [], []]
        for _ in range(rounds):
            acc[0].append(_wall(tle_fn, flusher))
            acc[1].append(_wall(mm_fn, flusher))
            if fgv_fn is not None:
                acc[2].append(_wall(lambda: fgv_fn(x, w), flusher))
        t0 = sorted(acc[0])[len(acc[0]) // 2]
        t1 = sorted(acc[1])[len(acc[1]) // 2]
        t2 = sorted(acc[2])[len(acc[2]) // 2] if fgv_fn is not None else float("nan")
        fgv_s = f"{t2 / t0:7.3f}x" if fgv_fn is not None else "     n/a"
        print(f"  {M:>4} {t0:>9.1f} {t1:>8.1f} {t1 / t0:>7.3f}x {t2:>9.1f} {fgv_s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=9)
    args = ap.parse_args()
    print("== correctness ==")
    if not check_correctness():
        print("correctness FAILED, abort")
        return
    print("== bench ==")
    bench(rounds=args.rounds)


if __name__ == "__main__":
    main()
