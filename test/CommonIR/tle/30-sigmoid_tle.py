"""ops30: Sigmoid (MetaX TLE / CommonIR 实现) —— 逐元素 sigmoid.

profile 契约（30 号, 2026-12-15）:
    Sigmoid  1.78%  shape 64,3072 dtype BF16 → out 64,3072 BF16
    （等价扁平档 [196608] BF16）

算子界定: torch.aten::sigmoid 的 BF16 档 —— y = 1/(1+exp(-x))。
    own-dtype bf16 输入输出（fp32 中转算 sigmoid 后舍回 bf16）。

基线清点（四库, 2026-12-15 扫描）:
  - FlagGems `ops/sigmoid.py`: pointwise_dynamic Triton
    （sigmoid_forward, fp32 promotion）—— ✅ 主基线
  - FlagGems-vllm: 无通用 sigmoid（gate_sigmoid_mul / cast_sigmoid /
    topk_sigmoid 均为融 6 合形态）—— ✅ 次基线（torch.sigmoid）
  - mcoplib: 无通用 sigmoid（仅 fused_sigmoid_gating_delta_rule 融合形态）
  - vLLM-metax/maca: torch native aten::sigmoid vectorized_elementwise
    = 本机提交地板
  **对比基线 = flaggems sigmoid（主） + torch sigmoid（次）**

TLE 原语: tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2) epilogue
（与 op27 Muls / op28 Mul 同款, bitwise 零影响, 系列规范对齐）。
精度门: bf16 own-dtype, torch.equal bitwise PASS (7 shape).

运行: python 30-sigmoid_tle.py            # 精度门 + A/B bench
      python 30-sigmoid_tle.py --rounds 9 # bench 轮数覆盖

v1.0  2026-12-15  初版.
"""

import statistics

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton import knobs

# =============================================================================
# TLE kernel: flat sigmoid + iglp epilogue
# =============================================================================


@triton.jit
def _sigmoid_tle_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    y = 1.0 / (1.0 + tl.exp2(xf * (-1.4426950408889634)))
    tl.store(OUT + offs, y.to(tl.bfloat16), mask=mask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# =============================================================================
# fast-call launcher（op25/26/27/28 同款手法, 2026-12-15）
# =============================================================================

_FLC = {}
_BARE = {}

# 稳态槽位索引（tensor 参数在模板中的固定位置, 组装后不再 is-tensor 扫描）
_SLOT_BASE = 9


def _fast_entry(kern, grid, args, kw):
    """组装 launcher 直呼模板。ck 直接取 kern[grid](...) 返回值——triton 3.6
    每次 run() 都返回本次命中的 CompiledKernel（缓存命中同返回, op24 v1.4
    同款探针验证）。v1.1 的 new_keys-diff + _LAST_CK 单槽回退在多 spec
    混跑下有错配暴露面, 2026-12-17 整改删除。任一指针非 16 对齐时回退
    常规路径。"""
    try:
        if any(torch.is_tensor(a) and (a.data_ptr() & 15) for a in args):
            return None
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
    tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
    tmpl[6] = tmpl[7] = tmpl[8] = None
    base = _SLOT_BASE
    for i in range(len(args)):
        if torch.is_tensor(args[i]):
            tmpl[base + i] = args[i]
    launcher(*tmpl)


def sigmoid_tle(x, out=None):
    """逐元素 sigmoid, TLE fast-call 档.

    稳态: out 复用 + 预组装 launcher 模板, Python 侧只剩 stream 刷新 +
    launcher(*tmpl) 两次 attr 调用, 贴 empty-kernel fast-call 地板 (~14us)."""
    if out is None:
        out = torch.empty_like(x)
    n = x.numel()
    key = (id(_sigmoid_tle_kernel), n, 4096)
    ent = _FLC.get(key)
    if ent is None:
        # 冷路径: 走完整 _fast_entry 组装模板并缓存
        _fast_call(_sigmoid_tle_kernel, (triton.cdiv(n, 4096),), (x, out, n),
                   dict(BLOCK=4096), key=key)
        ent = _FLC.get(key)
        if ent is not False and ent is not None:
            _BARE[key] = (ent[0], ent[1])
        else:
            # 兜底: 常规 wrapper 路径
            _sigmoid_tle_kernel[(triton.cdiv(n, 4096),)](x, out, n, BLOCK=4096)
        return out
    if ent is False:
        _sigmoid_tle_kernel[(triton.cdiv(n, 4096),)](x, out, n, BLOCK=4096)
        return out
    launcher, tmpl = _BARE.get(key) or (ent[0], ent[1])
    tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
    # 数据指针槽必须刷新: 模板是共享态, 换 tensor 不刷槽 = 读旧指针 (spec 键控镜像坑)
    tmpl[9], tmpl[10], tmpl[11] = x, out, n
    launcher(*tmpl)
    return out


# =============================================================================
# 自测: 精度门 + A/B bench
# =============================================================================

if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda"
    SHAPES = [(196608,), (64, 3072), (128, 3072), (512, 3072),
              (2048, 3072), (4096, 3072), (8192, 3072)]

    print("=== 精度门 (bitwise torch.equal vs torch.sigmoid, bf16 own-dtype) ===")
    all_pass = True
    for shape in SHAPES:
        x = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        ref = torch.sigmoid(x)
        got = sigmoid_tle(x)
        bit = torch.equal(got, ref)
        all_pass &= bit
        print(f"  {shape}: bitwise={bit}")
    assert all_pass, "精度门 FAIL"

    # 基线导入绕法: flag_gems shell 塞 vendor_name + __path__ 后 importlib 按路径加载
    # ops/sigmoid.py (star-import 遮蔽: from ... import sigmoid 会把函数绑成 module)
    fg = None
    try:
        import sys, types, importlib.util
        shell = types.ModuleType("flag_gems")
        shell.__path__ = []
        shell.vendor_name = "metax"   # pointwise_dynamic 分支需要
        sys.modules.setdefault("flag_gems", shell)
        _spec = importlib.util.spec_from_file_location(
            "flag_gems.ops.sigmoid", "/home/flagos-ly/FlagGems/src/flag_gems/ops/sigmoid.py")
        _fg_mod = importlib.util.module_from_spec(_spec)
        sys.modules["flag_gems.ops.sigmoid"] = _fg_mod
        _spec.loader.exec_module(_fg_mod)
        fg = _fg_mod.sigmoid
    except Exception as e:
        print(f"  flaggems 导入失败: {e}")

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
            ts.append(t0.elapsed_time(t1) * 1000)  # us
        ts.sort()
        return ts[len(ts) // 2]

    print("\n=== A/B bench (wall us, 300 轮中位) ===")
    print(f"{'shape':>14} | {'tle':>7} | {'fg':>8} | fg/tle")
    for shape in SHAPES:
        x = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        out = torch.empty_like(x)
        t_tle = bench(lambda: sigmoid_tle(x, out=out))   # out 复用档
        row = f"{str(shape):>14} | {t_tle:7.1f}"
        t_fg = bench(lambda: fg(x)) if fg else None
        row += (f" | {t_fg:8.1f} | {t_fg/t_tle:5.2f}x" if t_fg
                else " |      --")
        print(row)
