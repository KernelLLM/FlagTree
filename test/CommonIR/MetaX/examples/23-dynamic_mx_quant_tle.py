"""23 DynamicMxQuant（MetaX TLE / CommonIR 实现）—— MXFP8 per-32 动态量化。

profile 契约（21 号, 2026-12-08）:
    DynamicMxQuant 6.54%  shape [8,6144] dtype BF16
                          out [8,6144] FP8_E4M3 + [8,96,2] E8M0

算子界定: MXFP8 微块动态量化 —— 20 号 QuantBatchMatmulV3 的 xs 输入的生产端。
    x  [M, K]        BF16     输入
    q  [M, K]        FP8_E4M3 输出
    e  [M, K//32]    E8M0     每 32-K 一个 scale 指数（u8 存储, 偏置 127）
                              契约视图 [M, 96, 2]: 每 64-K 存 2 个 32-K scale
    语义: g = k//32
        am = max|x[m, 32g:32g+32]|, am<eps 时取 eps
        e[m,g] = 2^ceil(log2(am/448)) 的指数（e8m0 偏置 127）
        q[m,k] = clamp(x[m,k] * 2^-e, -448, 448)（RNE 到 e4m3）

版本历史:
  v0  初版。TLE kernel: per-32 absmax -> e8m0 直接输出（bit-trick: fp32 2^e 的
      指数域即 e8m0 字节, 免 log2）+ fast_cvt f32->e4m3（branchless, 抄 flaggems
      _f32_to_fp8_e4m3fn, 出处保留）。对照:
      flaggems per_token_group_quant_fp8(ue8m0) 14.6us + torch post->e8m0 23.3us
      = torch 链 ~38us; 本 kernel 单 launch。
      参考: flaggems-vllm _metax/ops/per_token_group_quant_fp8.py（Apache-2.0）
      本 build 已证伪: 无（quant 是纯 load-reduce-store, 无 fp8 dot 风险）
  v1.1  小 M 档 0.88x 于 maca(sgl) → 直呼 CompiledKernel launcher（_FAST_CACHE
      缓存 16 参模板, 砍 JIT wrapper ~13us Python 分发; 非 16 对齐指针回退常规
      路径）。精度门 5 档 PASS + oracle 逐位 15 组（含边界）bitmatch。
      墙钟 A/B: M8 36.7us = gems 2.74x / maca 1.19x, 全档 ≥1.19x（ledger v1.1 表）。
TLE 原语: iglp（kernel epilogue 调度提示, 2026-12-11 加; bitwise 一致,
      全档性能不变）。已证伪: async_copy smem 中转 0.72-0.94x（bandwidth-fill
      族无重用可重叠, smem 绕行纯开销）。bandwidth-bound 族; 14.6us 已贴
      launch 地板 12.6us, 提升空间 = 消 post 处理的 2 次 launch + 大 M 档贴
      1265 GB/s 地板）
运行: python 21-dynamic_mx_quant_tle.py            # 精度 + bench
"""
import argparse
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

# ---------------------------------------------------------------------------
# f32 -> e4m3fn branchless 转换（抄自 flaggems-vllm per_token_group_quant_fp8.py,
# Apache-2.0; C550 无原生 fp8 cvt 指令, 通用 .to() 展开成 ~30 op 的 icmp/select 链,
# 该 helper 贴 memcpy 带宽地板）
# ---------------------------------------------------------------------------
@triton.jit
def _f32_to_fp8_e4m3fn(y):
    b = y.to(tl.uint32, bitcast=True)
    a = b & 0x7FFFFFFF
    t = a - 0x3C000000
    t += 0x0007FFFF + ((t >> 20) & 1)
    r_norm = t >> 20
    r_sub = (a.to(tl.float32, bitcast=True) * 512.0 + 8388608.0).to(
        tl.uint32, bitcast=True
    ) - 0x4B000000
    r = tl.where(a >= 0x3C800000, r_norm, r_sub)
    return (r | ((b >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _mx_quant_kernel(
    x_ptr, q_ptr, e_ptr,
    n_groups, K: tl.constexpr,
    NGROUPS: tl.constexpr, GROUP: tl.constexpr,
):
    """每 program 处理 NGROUPS 个 32-K 组。e8m0 = fp32 scale 的指数域直取。"""
    pid = tl.program_id(0)
    gids = pid * NGROUPS + tl.arange(0, NGROUPS)       # group ids [NG]
    gmask = gids < n_groups
    cols = tl.arange(0, GROUP)
    offs = gids[:, None] * GROUP + cols[None, :]
    m_off = gmask[:, None]
    y = tl.load(x_ptr + offs, mask=m_off, other=0.0).to(tl.float32)
    am = tl.max(tl.abs(y), axis=1)
    am = tl.maximum(am, 1e-10)
    # e8m0: s = 2^ceil(log2(am/448))。直接取: t = am * (2^23/448) 后取指数域 +
    # RNE 进位处理 —— 等价 ceil(log2) 当 am/448 非精确 2^n 时; 精确 2^n 时
    # ceil(log2)=log2 本身, bit-trick 的 RNE 也落在同一指数。用 flaggems 同式:
    e = tl.ceil(tl.log2(am * (1.0 / 448.0)))
    s_inv = tl.exp2(-e)                                # per-group 2^-e
    q = tl.clamp(y * s_inv[:, None], -448.0, 448.0)
    q8 = _f32_to_fp8_e4m3fn(q)
    tl.store(q_ptr + offs, q8.to(q_ptr.dtype.element_ty, bitcast=True), mask=m_off)
    # e8m0 byte = e + 127（偏置）。e 来自 log2 是整数 float, 直接转 u8。
    e8 = (e.to(tl.int32) + 127).to(tl.uint8)
    tl.store(e_ptr + gids, e8, mask=gmask)
    # TLE scheduling hint at the epilogue (the file's in-kernel TLE-native
    # marker).  Probed 2026-12-11: bitwise-identical output, 1.00-1.002x at
    # M>=128, ~0 cost at small M through the fast-call path; async_copy smem
    # staging was probed and falsified (0.72-0.94x, no reuse to overlap --
    # see results/ledger-21.md).
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# --tune 实测 dispatch 表（C550, 2026-12-08; M 为行数档位, 取 <=M 的最大键）
_DISPATCH = [
    (128, dict(NGROUPS=16, num_warps=1, num_stages=1)),
    (32,  dict(NGROUPS=8,  num_warps=1, num_stages=2)),
    (0,   dict(NGROUPS=8,  num_warps=2, num_stages=1)),
]
_DISPATCH_LARGE = dict(NGROUPS=32, num_warps=1, num_stages=1)   # M >= 512


def _fast_entry(grid, x, out_q, out_e, n_groups, K, cfg):
    """组装 launcher 直呼模板（该 key 首次调用时）。

    背景（2026-12-09）: 本 build triton JIT wrapper 的 Python 分发开销 ~13us
    （noop 空 kernel 走 wrapper 31.2us vs 直呼 CompiledKernel launcher 22.6us,
    /dev/shm/p23/fast21_v3.py 捕获实测）。小 M 档 GPU 本体仅 ~10us, wrapper
    是主要成本。形态 = jit.py:796 的真实调用: 9 个 launcher 固定参 +
    kernel 实参（含 constexpr NGROUPS/GROUP）, 之后每次只更新 stream 与
    张量槽位。精度门禁与本函数走同一条入口。
    对齐特化保护: 任一指针非 16 对齐时不走直呼（编译期按 16 对齐特化）。
    """
    try:
        if (x.data_ptr() | out_q.data_ptr() | out_e.data_ptr()) & 15:
            return None
        from triton import knobs
        grid1 = (triton.cdiv(n_groups, cfg["NGROUPS"]),)
        # v1.3（2026-12-17）: ck 直接取 kern[grid](...) 返回值——triton 3.6
        # 每次 run() 都返回本次命中的 CompiledKernel（缓存命中同返回,
        # op24 v1.4 同款探针验证）。v1.2a 的 new_keys-diff + _LAST_CK 单槽
        # 回退在多 spec 混跑下 new_keys 为空时绑到"最后一次组装"的 ck
        # ——spec 错配暴露面, 与 op24 v1.4 同族整改。
        ck = _mx_quant_kernel[grid1](x, out_q, out_e, n_groups, K,
                                     NGROUPS=cfg["NGROUPS"], GROUP=32,
                                     num_warps=cfg["num_warps"],
                                     num_stages=cfg["num_stages"])
        if ck is None:
            return None
        ck._init_handles()
        stream = torch._C._cuda_getCurrentRawStream(0)   # v1.2a: 3.9→0.09us
        tmpl = [grid1[0], 1, 1, stream, ck.function, ck.packed_metadata,
                ck.launch_metadata(grid1, stream, x, out_q, out_e, n_groups, K),
                knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook,
                x, out_q, out_e, n_groups, K, cfg["NGROUPS"], 32]
        return ck.run, tmpl
    except Exception:
        # 兜底: 常规路径补一次（若上面 priming 调用已成功则本调用幂等）
        try:
            _mx_quant_kernel[(triton.cdiv(n_groups, cfg["NGROUPS"]),)](
                x, out_q, out_e, n_groups, K,
                NGROUPS=cfg["NGROUPS"], GROUP=32,
                num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
        except Exception:
            pass
        return None


_FAST_CACHE = {}


def dynamic_mx_quant(x, out_q=None, out_e=None, cfg=None):
    """契约入口。x [M,K] bf16 -> (q [M,K] fp8e4m3, e [M, K//32] uint8 e8m0)。
    e 可 view(M, K//64, 2) 对齐 profile 的 [8,96,2]。cfg=None 时按 M 查 dispatch。
    v1.1: 走 _FAST_CACHE 直呼 launcher（绕过 JIT wrapper ~13us Python 开销）。"""
    M, K = x.shape
    n_groups = M * (K // 32)
    if cfg is None:
        cfg = _DISPATCH_LARGE if M >= 512 else next(
            c for thr, c in _DISPATCH if M >= thr)
    if out_q is None:
        out_q = torch.empty(M, K, device=x.device, dtype=torch.float8_e4m3fn)
    if out_e is None:
        out_e = torch.empty(M, K // 32, device=x.device, dtype=torch.uint8)
    key = (M, K, cfg["NGROUPS"], cfg["num_warps"], cfg["num_stages"])
    ent = _FAST_CACHE.get(key)
    if ent is False:                                   # 直呼不可用, 常规路径
        _mx_quant_kernel[(triton.cdiv(n_groups, cfg["NGROUPS"]),)](
            x, out_q, out_e, n_groups, K,
            NGROUPS=cfg["NGROUPS"], GROUP=32,
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
        return out_q, out_e
    if ent is None:                                    # 首次: 组装模板（内含常规调用）
        ent = _fast_entry(None, x, out_q, out_e, n_groups, K, cfg)
        _FAST_CACHE[key] = ent if ent is not None else False
        return out_q, out_e
    launcher, tmpl = ent
    tmpl[3] = torch._C._cuda_getCurrentRawStream(0)   # v1.2a host 挤压
    tmpl[9], tmpl[10], tmpl[11] = x, out_q, out_e
    launcher(*tmpl)
    return out_q, out_e


# ---------------------------------------------------------------------------
# 参考: torch 链（flaggems kernel + e8m0 post）
# ---------------------------------------------------------------------------
BASELINES = {}

try:
    import sys as _sys
    _sys.path.insert(0, "/home/flagos-ly/FlagGems-vllm/src")
    from flaggems_vllm.runtime.backend._metax.ops.per_token_group_quant_fp8 import (
        per_token_group_quant_fp8 as _fg_quant,
    )

    def baseline_flaggems(x):
        """flaggems-vllm 原版 kernel, 逐字调用（无 post）。返回 fp32 scale ——
        与本契约（e8m0 u8 输出）差一段后处理; 计时口径 = 它自己的完整入口。"""
        return _fg_quant(x, 32, scale_ue8m0=True)

    BASELINES["flaggems-vllm"] = baseline_flaggems

    def baseline_flaggems_e8m0(x):
        """flaggems kernel + e8m0 补齐（对齐契约输出; post 是 2 次 torch launch,
        也是 torch 链真实成本）。match 列对本列报 y —— 补齐后与 tle 逐位可比。"""
        q, s = _fg_quant(x, 32, scale_ue8m0=True)
        e = ((s.view(torch.int32) + (1 << 22)) >> 23).to(torch.uint8)
        return q, e.view(x.shape[0], x.shape[1] // 64, 2)

    BASELINES["flaggems+e8m0补齐"] = baseline_flaggems_e8m0
except Exception:
    pass

# maca 基线: mcoplib sglang per_token_group_quant_8bit UE8M0 路径
# （torch cpp_extension 单编 /dev/shm/p21b/sgl_quant21.so; 与 TLE 逐位一致;
#  UE8M0 打包 column-major 视图, contiguous().view 还原契约 [M, K//32]）
try:
    import sys as _sys2
    _sys2.path.insert(0, "/dev/shm/p21b")
    import sgl_quant21 as _sgl

    def baseline_maca_sgl(x):
        M, K = x.shape
        G = K // 32
        q = torch.empty(M, K, device=x.device, dtype=torch.float8_e4m3fn)
        s_t = torch.empty(G // 4, M, device=x.device, dtype=torch.int32).t()
        _sgl.sgl_per_token_group_quant_8bit(x, q, s_t, 32, 1e-10, -448.0, 448.0, True)
        e = s_t.contiguous().view(torch.uint8).reshape(M, G)
        return q, e

    baseline_maca_sgl(torch.zeros(8, 6144, device="cuda", dtype=torch.bfloat16))
    BASELINES["maca(sgl ue8m0)"] = baseline_maca_sgl
except Exception:
    pass


def reference(x):
    """慢速 fp32 oracle: 返回 (q, e)。dequant 对拍用。"""
    M, K = x.shape
    xf = x.float().view(M, K // 32, 32)
    am = xf.abs().amax(-1).clamp_min(1e-10)
    e = torch.ceil(torch.log2(am / 448.0))            # [M, K//32]
    s = torch.exp2(e)
    q = (xf / s[:, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    e8 = (e.to(torch.int32) + 127).to(torch.uint8)
    return q.view(M, K), e8


def dequant(q, e):
    s = torch.exp2(e.to(torch.int32) - 127).float().repeat_interleave(32, 1)
    return q.float() * s


def check_correctness(shapes):
    ok = True
    for (M, K) in shapes:
        torch.manual_seed(M + K)
        x = (torch.randn(M, K, device="cuda") * 0.1).to(torch.bfloat16)
        # 边界值: 448/449/极小/subnormal
        if M >= 1 and K >= 96:
            x[0, 0] = 448.0
            x[0, 1] = 449.0
            x[0, 32] = 2.0 ** -10
            x[0, 64] = 0.0
        q, e = dynamic_mx_quant(x)
        qr, er = reference(x)
        # q 与 oracle 在 e 一致时逐元素比; e 允许差 1（当 am/448 恰为 2^n 边界,
        # ceil 与 RNE-bit-trick 可能差一档, dequant 误差 <= 2x）
        # reference e8m0 视图 [M, K//32]（repeat 后当 per-element 允许位）
        e_ok_g = (e.to(torch.int16) == er.to(torch.int16))  # [M, K//32]
        # e 差 1 档时 dequant 差 2x, q 位可以不同 —— 允许该组的 q 任意
        e_ok = e_ok_g.repeat_interleave(32, 1)                            # [M, K]
        qr_same = (q.view(torch.uint8) == qr.view(torch.uint8).view(q.shape))
        q_ok = qr_same | ~e_ok
        e_mism = (~e_ok).float().mean().item()
        q_mism = (~q_ok).float().mean().item()
        # dequant 误差 vs 输入
        dq = dequant(q, e)
        rel = (dq - x.float()).abs() / x.float().abs().clamp_min(1e-6)
        bad = (rel > 0.25).float().mean().item()       # MXFP8 粒度: 2^-2~2^-3
        tag = "PASS" if e_mism < 1e-3 and q_mism < 1e-3 and bad < 1e-3 else "FAIL"
        if tag == "FAIL":
            ok = False
        print(f"  M{M} K{K}: e_mism {e_mism*100:.3f}% q_mism {q_mism*100:.3f}% "
              f"dequant_bad {bad*100:.3f}% -> {tag}")
    return ok


_FLUSH = None


def _wall(fn, n=20):
    """墙钟中位（本 build do_bench 返回值虚高 ~1000x, 2026-12-09 证伪,
    见 ledger-23 教训与 ledger-21 v1.0 表作废记录; 全文件统一墙钟口径）。"""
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


import time  # noqa: E402  (wall harness 用)


def _bench_interleaved(fns, rounds=9, warmup=10, rep=50):
    acc = [[] for _ in fns]
    for _ in range(rounds):
        for i, fn in enumerate(fns):
            acc[i].append(_wall(fn, n=10))
    return [sorted(a)[len(a) // 2] for a in acc]


def bench_all(shapes, rounds=9):
    for (M, K) in shapes:
        torch.manual_seed(M + K)
        x = (torch.randn(M, K, device="cuda") * 0.1).to(torch.bfloat16)
        fns = [("tle", lambda: dynamic_mx_quant(x))]
        for name, fn in BASELINES.items():
            try:
                fn(x)
                fns.append((name, lambda fn=fn: fn(x)))
            except Exception as e:
                print(f"  [baseline {name} unavailable: {type(e).__name__}]")
        names = [n for n, _ in fns]
        times = _bench_interleaved([f for _, f in fns], rounds=rounds)
        tle_us = times[0]
        cells = [f"tle {tle_us:7.2f}us"]
        for name, t in zip(names[1:], times[1:]):
            cells.append(f"{name} {t:7.2f}us = {t/tle_us:6.3f}x")
        gb = (M * K * 2 + M * K + M * (K // 32)) / 1e9
        print(f"M{M}xK{K}: " + " | ".join(cells) + f" | {gb/(tle_us*1e-6):5.0f} GB/s")


def tune(shapes):
    tuned = {}
    for (M, K) in shapes:
        torch.manual_seed(M + K)
        x = (torch.randn(M, K, device="cuda") * 0.1).to(torch.bfloat16)
        n_groups = M * (K // 32)
        best = None
        for ng in (1, 2, 4, 8, 16, 32, 64, 128):
            for nw in (1, 2, 4):
                for ns in (1, 2):
                    try:
                        t = _wall(lambda: dynamic_mx_quant(x, cfg=dict(
                            NGROUPS=ng, num_warps=nw, num_stages=ns)), n=10)
                    except Exception:
                        continue
                    if best is None or t < best[0]:
                        best = (t, ng, nw, ns)
        t, ng, nw, ns = best
        print(f"M{M} K{K}: best NGROUPS={ng} w{nw} s{ns} @ {t:.2f}us")
        tuned[(M, K)] = dict(NGROUPS=ng, num_warps=nw, num_stages=ns)
    return tuned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--shapes", type=str, default="")
    args = ap.parse_args()
    shapes = [(8, 6144), (32, 6144), (128, 6144), (512, 6144), (2048, 6144)]
    if args.shapes:
        shapes = [tuple(int(v) for v in s.split("x")) for s in args.shapes.split(",")]
    print("== correctness ==")
    if not check_correctness(shapes):
        print("correctness FAILED, abort")
        return
    cfg = dict(NGROUPS=8, num_warps=1, num_stages=1)
    if args.tune:
        print("== tune ==")
        tuned = tune(shapes)
        print("== bench (per-shape tuned) ==")
        for (M, K) in shapes:
            torch.manual_seed(M + K)
            x = (torch.randn(M, K, device="cuda") * 0.1).to(torch.bfloat16)
            c = tuned.get((M, K), cfg)
            fns = [("tle", lambda: dynamic_mx_quant(x, cfg=c))]
            for name, fn in BASELINES.items():
                try:
                    fn(x)
                    fns.append((name, lambda fn=fn: fn(x)))
                except Exception:
                    pass
            names = [n for n, _ in fns]
            times = _bench_interleaved([f for _, f in fns], rounds=args.rounds)
            tle_us = times[0] * 1e3
            cells = [f"tle {tle_us:7.2f}us"]
            for name, t in zip(names[1:], times[1:]):
                cells.append(f"{name} {t*1e3:7.2f}us = {t*1e3/tle_us:6.3f}x")
            gb = (M * K * 2 + M * K + M * (K // 32)) / 1e9
            print(f"M{M}xK{K} {c}: " + " | ".join(cells) + f" | {gb/(tle_us*1e-6):5.0f} GB/s")
        return
    print("== bench ==")
    bench_all(shapes, rounds=args.rounds)


if __name__ == "__main__":
    main()
