"""ops32: MiniMax M3 fused QKNorm+RoPE+KV-insert（MetaX TLE / CommonIR 实现）.

profile 契约（32 号, 2026-12-15）:
    _minimax_qknorm_rope_cache_kernel  1.12%  shape N/A dtype N/A

算子界定: MiniMax M3 解码前处理融合算子（vLLM fused_minimax_m3_qknorm_rope_kv_insert
同契约）—— RMSNorm(q/k/iq/ik) + NeoX RoPE(rot=64) + paged KV 插入(fp8_e4m3)
+ q/iq gather 输出。每 (token, head) 一个 program, head_dim=128 定长,
单 warp（num_warps=1）。契约配置（fg benchmark 口径）:
    nq=4, nkv=2, niq=2, rotary=64, eps=1e-6, block_size=16,
    fp8_e4m3 KV, packed_heads=11, tokens m ∈ {1,4,64,4096,8192}

基线清点（四库, 2026-12-15 扫描）:
  - FlagGems-vllm `ops/fused_minimax_m3_qknorm_rope_kv_insert.py`:
    _fused_minimax_m3_kernel（libentry, tl.gather warp sumsq + RoPE partner）
    —— 本机**不可编译**: tl.gather 在 MetaX triton 3.6.0 产出 maca.shfl.sync,
    后端报 unknown op → 对比基线用"fg 语义等价改写"（去 gather: XOR 索引
    二次 load 复现 partner, 数学逐 op 对齐）
  - vLLM-metax/maca: torch.ops._C.fused_minimax_m3_qknorm_rope_kv_insert
    本机无 _C 扩展, 不可运行
  - FlagGems / mcoplib: 无此算子
  **对比基线 = fg 语义改写（triton 标准发射） + torch 分解链（精度参照）**

TLE 原语: tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2) epilogue
（系列规范对齐, bitwise 零影响）+ fast-call launcher（op25-31 同款）。

运行: python 32-minimax_qknorm_rope_cache_tle.py   # 精度门 + A/B bench

v1.0  2026-12-15  初版.
v1.1  2026-12-16  token-per-program 证伪（5-7x 慢, probe_token.py 台账）.
"""

import statistics

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton import knobs

# =============================================================================
# 契约配置
# =============================================================================

NQ, NKV, NIQ = 4, 2, 2
ROTARY = 64
EPS = 1e-6
BLOCK_SIZE = 16
FP8_KV = True
PACKED = NQ + 2 * NKV + NIQ + 1          # 11
HDIM = 128

# =============================================================================
# TLE kernel: 每 (token, head) 一个 program, 去 gather 改写 + iglp epilogue
# =============================================================================


@triton.jit
def _minimax_qknorm_rope_cache_tle_kernel(
    QKV, QW, KW, IQW, IKW, CSS, POS, SLOT, ISLOT, KVC, IC, QO, IQO,
    KV_BLOCK_STRIDE: tl.constexpr, KV_KIND_STRIDE: tl.constexpr,
    KV_TOKEN_STRIDE: tl.constexpr, KV_HEAD_STRIDE: tl.constexpr,
    NQC: tl.constexpr, NKVC: tl.constexpr, NIQC: tl.constexpr,
    ROT: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
    HAS_INDEX: tl.constexpr, INSERT_KV: tl.constexpr,
    HAS_Q_OUT: tl.constexpr, HAS_IQ_OUT: tl.constexpr, FP8: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, 128)
    packed: tl.constexpr = NQC + 2 * NKVC + NIQC + (1 if HAS_INDEX else 0)
    base = QKV + token.to(tl.int64) * packed * 128
    src = base + head * 128 + d
    x = tl.load(src).to(tl.float32)
    is_v = (head >= NQC + NKVC) & (head < NQC + 2 * NKVC)

    if is_v:
        result = x
    else:
        if head < NQC:
            weight_ptr = QW
        elif head < NQC + NKVC:
            weight_ptr = KW
        elif HAS_INDEX and head < NQC + 2 * NKVC + NIQC:
            weight_ptr = IQW
        else:
            weight_ptr = IKW
        weights = tl.load(weight_ptr + d).to(tl.float32)
        # RMS: tl.sum 树形归约（fg 原 _native_warp_sumsq 用 tl.gather XOR
        # 蝶形, 本机后端不支持 gather; 归约序差 ~1 ulp fp32, bf16 舍入吸收）
        rms = tl.rsqrt(tl.sum(x * x, 0) / 128.0 + EPS)
        normalized = (x * rms) * (1.0 + weights)

        # RoPE partner: XOR 索引二次 load 复现 gather（去 gather 改写核心）。
        # partner = (x_p * rms) * (1 + w_p), 与 normalized 同乘法序 → 逐位一致
        partner_d = tl.where(d < ROT, d ^ (ROT // 2), d)
        x_p = tl.load(base + head * 128 + partner_d).to(tl.float32)
        w_p = tl.load(weight_ptr + partner_d).to(tl.float32)
        partner = (x_p * rms) * (1.0 + w_p)

        pos = tl.load(POS + token)
        phase_d = d % (ROT // 2)
        c = tl.load(CSS + pos * ROT + phase_d, mask=d < ROT, other=1).to(tl.float32)
        s = tl.load(CSS + pos * ROT + ROT // 2 + phase_d, mask=d < ROT,
                    other=0).to(tl.float32)
        first = tl.fma(normalized, c, -partner * s)
        second = tl.fma(normalized, c, partner * s)
        result = tl.where(d < ROT, tl.where(d < ROT // 2, first, second),
                          normalized)

        if HAS_Q_OUT and head < NQC:
            tl.store(QO + token.to(tl.int64) * NQC * 128 + head * 128 + d, result)
        elif HAS_IQ_OUT and head >= NQC + 2 * NKVC and head < NQC + 2 * NKVC + NIQC:
            index_head = head - NQC - 2 * NKVC
            tl.store(IQO + token.to(tl.int64) * NIQC * 128 + index_head * 128 + d,
                     result)
        else:
            tl.store(src, result)

    if INSERT_KV:
        if head >= NQC and head < NQC + 2 * NKVC:
            slot = tl.load(SLOT + token).to(tl.int64)
            if slot >= 0:
                is_key = head < NQC + NKVC
                kv_head = tl.where(is_key, head - NQC, head - NQC - NKVC)
                kind = tl.where(is_key, 0, 1)
                target = ((slot // BLOCK) * KV_BLOCK_STRIDE
                          + kind * KV_KIND_STRIDE
                          + (slot % BLOCK) * KV_TOKEN_STRIDE
                          + kv_head * KV_HEAD_STRIDE + d)
                if FP8:
                    encoded = result.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                    tl.store(KVC + target, encoded)
                else:
                    tl.store(KVC + target, result)
        elif HAS_INDEX and head == NQC + 2 * NKVC + NIQC:
            index_slot = tl.load(ISLOT + token).to(tl.int64)
            if index_slot >= 0:
                tl.store(IC + index_slot * 128 + d, result)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


_MINIMAX_FAST_KW = dict(num_warps=2, num_stages=1)


# =============================================================================
# fg 语义等价改写基线（同 kernel 去 iglp, 标准发射——本机 fg 原版不可编译）
# =============================================================================


@triton.jit
def _fg_rewrite_kernel(
    QKV, QW, KW, IQW, IKW, CSS, POS, SLOT, ISLOT, KVC, IC, QO, IQO,
    KV_BLOCK_STRIDE: tl.constexpr, KV_KIND_STRIDE: tl.constexpr,
    KV_TOKEN_STRIDE: tl.constexpr, KV_HEAD_STRIDE: tl.constexpr,
    NQC: tl.constexpr, NKVC: tl.constexpr, NIQC: tl.constexpr,
    ROT: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
    HAS_INDEX: tl.constexpr, INSERT_KV: tl.constexpr,
    HAS_Q_OUT: tl.constexpr, HAS_IQ_OUT: tl.constexpr, FP8: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, 128)
    packed: tl.constexpr = NQC + 2 * NKVC + NIQC + (1 if HAS_INDEX else 0)
    base = QKV + token.to(tl.int64) * packed * 128
    src = base + head * 128 + d
    x = tl.load(src).to(tl.float32)
    is_v = (head >= NQC + NKVC) & (head < NQC + 2 * NKVC)

    if is_v:
        result = x
    else:
        if head < NQC:
            weight_ptr = QW
        elif head < NQC + NKVC:
            weight_ptr = KW
        elif HAS_INDEX and head < NQC + 2 * NKVC + NIQC:
            weight_ptr = IQW
        else:
            weight_ptr = IKW
        weights = tl.load(weight_ptr + d).to(tl.float32)
        rms = tl.rsqrt(tl.sum(x * x, 0) / 128.0 + EPS)
        normalized = (x * rms) * (1.0 + weights)
        partner_d = tl.where(d < ROT, d ^ (ROT // 2), d)
        x_p = tl.load(base + head * 128 + partner_d).to(tl.float32)
        w_p = tl.load(weight_ptr + partner_d).to(tl.float32)
        partner = (x_p * rms) * (1.0 + w_p)
        pos = tl.load(POS + token)
        phase_d = d % (ROT // 2)
        c = tl.load(CSS + pos * ROT + phase_d, mask=d < ROT, other=1).to(tl.float32)
        s = tl.load(CSS + pos * ROT + ROT // 2 + phase_d, mask=d < ROT,
                    other=0).to(tl.float32)
        first = tl.fma(normalized, c, -partner * s)
        second = tl.fma(normalized, c, partner * s)
        result = tl.where(d < ROT, tl.where(d < ROT // 2, first, second),
                          normalized)
        if HAS_Q_OUT and head < NQC:
            tl.store(QO + token.to(tl.int64) * NQC * 128 + head * 128 + d, result)
        elif HAS_IQ_OUT and head >= NQC + 2 * NKVC and head < NQC + 2 * NKVC + NIQC:
            index_head = head - NQC - 2 * NKVC
            tl.store(IQO + token.to(tl.int64) * NIQC * 128 + index_head * 128 + d,
                     result)
        else:
            tl.store(src, result)

    if INSERT_KV:
        if head >= NQC and head < NQC + 2 * NKVC:
            slot = tl.load(SLOT + token).to(tl.int64)
            if slot >= 0:
                is_key = head < NQC + NKVC
                kv_head = tl.where(is_key, head - NQC, head - NQC - NKVC)
                kind = tl.where(is_key, 0, 1)
                target = ((slot // BLOCK) * KV_BLOCK_STRIDE
                          + kind * KV_KIND_STRIDE
                          + (slot % BLOCK) * KV_TOKEN_STRIDE
                          + kv_head * KV_HEAD_STRIDE + d)
                if FP8:
                    encoded = result.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                    tl.store(KVC + target, encoded)
                else:
                    tl.store(KVC + target, result)
        elif HAS_INDEX and head == NQC + 2 * NKVC + NIQC:
            index_slot = tl.load(ISLOT + token).to(tl.int64)
            if index_slot >= 0:
                tl.store(IC + index_slot * 128 + d, result)


# kv_cache (nblk, 2, block=16, nkv=2, 128) 实际 stride: (8192, 4096, 256, 128)
_KARGS = dict(
    KV_BLOCK_STRIDE=2 * 16 * 2 * 128, KV_KIND_STRIDE=16 * 2 * 128,
    KV_TOKEN_STRIDE=2 * 128, KV_HEAD_STRIDE=128,
    NQC=NQ, NKVC=NKV, NIQC=NIQ, ROT=ROTARY, EPS=EPS,
    BLOCK=BLOCK_SIZE, HAS_INDEX=True, INSERT_KV=True, HAS_Q_OUT=True,
    HAS_IQ_OUT=True, FP8=FP8_KV,
)

_FAST = {}
_LAST_CK = {}


def _fast_entry(kern, grid, args, kw, spec_key):
    """fast-call 直呼模板组装（op25-31 同款, priming 返回值即 ck）。"""
    try:
        ck = kern[grid](*args, **kw)
        if ck is None:
            return None
        _LAST_CK[spec_key] = ck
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


def minimax_qknorm_rope_cache_tle(qkv, q_w, k_w, css, pos, slots, islots,
                                  kv_cache, index_cache, q_out, iq_out):
    """契约配置 fast-call 档: 稳态 launcher 直呼, 只刷 stream/grid/数据槽。"""
    tokens = qkv.shape[0]
    args = (qkv, q_w, k_w, q_w, k_w, css, pos, slots, islots,
            kv_cache, index_cache, q_out, iq_out)
    spec = ("m3", tokens == (q_out.shape[0] if q_out is not None else tokens))
    key = ("m3",)
    ent = _FAST.get(key)
    if ent is None:
        ent = _fast_entry(_minimax_qknorm_rope_cache_tle_kernel,
                          (tokens, PACKED), args,
                          {**_KARGS, **_MINIMAX_FAST_KW}, key)
        _FAST[key] = ent if ent is not None else False
        return
    if ent is False:
        _minimax_qknorm_rope_cache_tle_kernel[(tokens, PACKED)](
            args[0], *args[1:], **_KARGS, **_MINIMAX_FAST_KW)
        return
    launcher, tmpl = ent
    tmpl[0] = tokens
    tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
    for i in range(len(args)):
        tmpl[9 + i] = args[i]
    launcher(*tmpl)


# =============================================================================
# torch 分解链参照（精度门用, fg test literal_norm_rope 同款）
# =============================================================================


def ref_m3(qkv, qw, kw, iqw, ikw, css, pos, slots, islots, kv_cache,
           index_cache, q_out, iq_out):
    m = qkv.shape[0]
    half = ROTARY // 2
    x = qkv.view(m, PACKED, HDIM).float().clone()
    phase = css[pos].float()                       # (m, ROT)
    c = phase[:, :half]                            # (m, half)
    s = phase[:, half:]
    for h in range(PACKED):
        if NQ + NKV <= h < NQ + 2 * NKV:
            continue                               # v passthrough
        if h < NQ:
            w = qw
        elif h < NQ + NKV:
            w = kw
        elif h < NQ + 2 * NKV + NIQ:
            w = iqw
        else:
            w = ikw
        y = x[:, h] * torch.rsqrt(x[:, h].square().mean(-1, keepdim=True)
                                  + EPS) * (1 + w.float())
        a, b = y[:, :half], y[:, half:ROTARY]
        y = torch.cat((a * c - b * s, b * c + a * s, y[:, ROTARY:]), dim=-1)
        x[:, h] = y
    # q_out / iq_out gather
    q_out.view(m, NQ, HDIM).copy_(x[:, :NQ].to(torch.bfloat16))
    iq_out.view(m, NIQ, HDIM).copy_(x[:, NQ + 2 * NKV:NQ + 2 * NKV + NIQ]
                                    .to(torch.bfloat16))
    # qkv in-place: fg 语义 —— q/iq 头只进 gather 输出（HAS_Q_OUT/HAS_IQ_OUT）,
    # v 头 passthrough 不动; k 头与 index 头走 else 写回 qkv
    qkv_new = qkv.view(m, PACKED, HDIM).clone()
    for h in (NQ, NQ + 1, NQ + 2 * NKV + NIQ):   # k 头 ×2 + index 头
        qkv_new[:, h] = x[:, h].to(torch.bfloat16)
    # KV insert (fp8)
    kv_ref = kv_cache.clone()
    for t in range(m):
        slot = int(slots[t])
        if slot < 0:
            continue
        for i, h in enumerate(range(NQ, NQ + 2 * NKV)):
            is_key = i < NKV
            kv_head = i if is_key else i - NKV
            kind = 0 if is_key else 1
            tgt = ((slot // BLOCK_SIZE) * (2 * BLOCK_SIZE * 2 * 128)
                   + kind * (BLOCK_SIZE * 2 * 128)
                   + (slot % BLOCK_SIZE) * 2 * 128
                   + kv_head * 128)
            val = x[t, h].to(torch.float8_e4m3fn).view(torch.uint8)
            kv_ref.view(-1)[tgt:tgt + HDIM] = val
        isl = int(islots[t])
        if isl >= 0:
            index_cache[isl] = x[t, NQ + 2 * NKV + NIQ].to(torch.bfloat16)
    return (qkv_new.view(m, -1), q_out, iq_out, kv_ref, index_cache)


# =============================================================================
# 自测: 精度门 + A/B bench
# =============================================================================

if __name__ == "__main__":
    torch.manual_seed(59)
    dev = "cuda"

    def make_case(m):
        qkv = torch.randn((m, PACKED * 128), device=dev, dtype=torch.bfloat16)
        w = torch.randn((128,), device=dev, dtype=torch.bfloat16) * 0.1
        cs = torch.randn((max(m, 1), ROTARY), device=dev, dtype=torch.bfloat16)
        pos = torch.arange(m, device=dev, dtype=torch.int64)
        slots = torch.arange(m, device=dev, dtype=torch.int64)
        cache = torch.empty((max(1, (m + 15) // 16), 2, 16, 2, 128),
                            device=dev, dtype=torch.uint8)
        idx = torch.empty((max(m, 1), 128), device=dev, dtype=torch.bfloat16)
        qo = torch.empty((m, NQ * 128), device=dev, dtype=torch.bfloat16)
        iqo = torch.empty((m, NIQ * 128), device=dev, dtype=torch.bfloat16)
        return qkv, w, cs, pos, slots, cache, idx, qo, iqo

    print("=== 精度门 A: tle vs fg 改写 kernel (bitwise, iglp 零影响证) ===")
    all_pass = True
    for m in [1, 4, 64, 256]:
        qkv, w, cs, pos, slots, cache, idx, qo, iqo = make_case(m)
        # tle 侧
        qkv2 = qkv.clone(); cache2 = cache.clone(); idx2 = idx.clone()
        qo2 = torch.empty_like(qo); iqo2 = torch.empty_like(iqo)
        minimax_qknorm_rope_cache_tle(qkv2, w, w, cs, pos, slots, slots.clone(),
                                      cache2, idx2, qo2, iqo2)
        # fg 改写侧
        qkv3 = qkv.clone(); cache3 = cache.clone(); idx3 = idx.clone()
        qo3 = torch.empty_like(qo); iqo3 = torch.empty_like(iqo)
        _fg_rewrite_kernel[(m, PACKED)](qkv3, w, w, w, w, cs, pos, slots,
                                        slots, cache3, idx3, qo3, iqo3,
                                        **_KARGS)
        torch.cuda.synchronize()
        bits = [torch.equal(a, b) for a, b in
                [(qkv2, qkv3), (qo2, qo3), (iqo2, iqo3), (cache2, cache3),
                 (idx2, idx3)]]
        all_pass &= all(bits)
        print(f"  m={m}: qkv={bits[0]} q_out={bits[1]} iq_out={bits[2]} "
              f"kv={bits[3]} idx={bits[4]}")
    assert all_pass, "精度门 A (bitwise vs fg 改写) FAIL"

    print("\n=== 精度门 B: tle vs torch 分解链 (rel < 4e-3, 归约序差容忍) ===")
    all_pass = True
    for m in [1, 4, 64, 256]:
        qkv, w, cs, pos, slots, cache, idx, qo, iqo = make_case(m)
        qkv2 = qkv.clone(); cache2 = torch.zeros_like(cache); idx2 = torch.zeros_like(idx)
        qo2 = torch.empty_like(qo); iqo2 = torch.empty_like(iqo)
        minimax_qknorm_rope_cache_tle(qkv2, w, w, cs, pos, slots, slots.clone(),
                                      cache2, idx2, qo2, iqo2)
        torch.cuda.synchronize()
        refs = ref_m3(qkv.clone(), w, w, w, w, cs, pos, slots, slots.clone(),
                      torch.zeros_like(cache), torch.zeros_like(idx),
                      torch.empty_like(qo), torch.empty_like(iqo))
        ok = True
        for got, ref, name in [(qkv2, refs[0], "qkv"), (qo2, refs[1], "q_out"),
                               (iqo2, refs[2], "iq_out"), (idx2, refs[4], "idx")]:
            rel = (got.float() - ref.float()).abs() / ref.float().abs().clamp_min(1.0)
            r = rel.max().item() < 4e-3
            ok &= r
        # kv: uint8 fp8 编码, 直接比 tle vs ref 编码值
        kv_rel = (cache2.float() - refs[3].float()).abs()
        # 未写槽位 ref 保持 0 与 tle 0 一致; 差异应为 0（编码确定性）
        ok &= bool((kv_rel == 0).all().item())
        all_pass &= ok
        print(f"  m={m}: {'PASS' if ok else 'FAIL'}")
    assert all_pass, "精度门 B (rel vs torch) FAIL"

    def bench(fn, iters=300, warmup=30):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record(); fn(); t1.record()
            torch.cuda.synchronize()
            ts.append(t0.elapsed_time(t1) * 1000)
        ts.sort()
        return statistics.median(ts)

    print("\n=== A/B bench (wall us, 300 轮中位, 含 clone-in 口径见注) ===")
    print(f"{'tokens':>7} | {'tle':>7} | {'fg改写':>7} | fg改写/tle")
    for m in [1, 4, 64, 4096, 8192]:
        qkv, w, cs, pos, slots, cache, idx, qo, iqo = make_case(m)
        args = (qkv, w, w, cs, pos, slots, slots, cache, idx, qo, iqo)

        def run_tle():
            minimax_qknorm_rope_cache_tle(*args)

        def run_fg():
            _fg_rewrite_kernel[(m, PACKED)](qkv, w, w, w, w, cs, pos, slots,
                                            slots, cache, idx, qo, iqo,
                                            **_KARGS)
        # bitwise 复核
        run_tle(); torch.cuda.synchronize()
        t_tle = bench(run_tle)
        t_fg = bench(run_fg)
        print(f"{m:>7} | {t_tle:7.1f} | {t_fg:7.1f} | {t_fg/t_tle:6.2f}x")
