"""ops28: Mul (tensor-tensor) TLE 优化, 参考 27-muls_tle.py (Muls 标量档).

契约: Mul 2.36%, shape 196608 x 196608 BF16 (逐元素), [64,3072] (+1 variants) BF16.
基线: flaggems / flaggems-vllm mul (pointwise_dynamic wrapper), torch native aten::mul.
手法: 1-D flat 双输入 kernel + tle.gpu.metax.iglp epilogue + fast-call launcher
      (op25/26/27 同款, 打掉 pointwise wrapper ~70-80us Python 分发).
精度门: bf16 own-dtype, torch.equal bitwise (fp32 中转乘后舍入与 torch 一致).

v1.0  2026-12-15  初版.
"""

import statistics

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton import knobs

# =============================================================================
# TLE kernel: flat tensor-tensor mul + iglp epilogue
# =============================================================================


@triton.jit
def _mul_tle_kernel(X, Y, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, x * y, mask=mask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# =============================================================================
# fast-call launcher（op25/26/27 同款手法, 2026-12-15）
# =============================================================================

_FLC = {}
_BARE = {}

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
    tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
    tmpl[6] = tmpl[7] = tmpl[8] = None
    base = _SLOT_BASE
    for i in range(len(args)):
        if torch.is_tensor(args[i]):
            tmpl[base + i] = args[i]
    launcher(*tmpl)


def mul_tle(x, y, out=None):
    """tensor-tensor 逐元素乘, TLE fast-call 档.

    稳态: out 复用 + 预组装 launcher 模板, Python 侧只剩 stream 刷新 +
    launcher(*tmpl) 两次 attr 调用, 贴 empty-kernel fast-call 地板 (~14us)."""
    if out is None:
        out = torch.empty_like(x)
    n = x.numel()
    key = (id(_mul_tle_kernel), n, 4096)
    ent = _FLC.get(key)
    if ent is None:
        # 冷路径: 走完整 _fast_entry 组装模板并缓存
        _fast_call(_mul_tle_kernel, (triton.cdiv(n, 4096),), (x, y, out, n),
                   dict(BLOCK=4096), key=key)
        ent = _FLC.get(key)
        if ent is not False and ent is not None:
            _BARE[key] = (ent[0], ent[1])
        else:
            # 兜底: 常规 wrapper 路径
            _mul_tle_kernel[(triton.cdiv(n, 4096),)](x, y, out, n, BLOCK=4096)
        return out
    if ent is False:
        _mul_tle_kernel[(triton.cdiv(n, 4096),)](x, y, out, n, BLOCK=4096)
        return out
    launcher, tmpl = _BARE.get(key) or (ent[0], ent[1])
    tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
    # 数据指针槽必须刷新: 模板是共享态, 换 tensor 不刷槽 = 读旧指针 (spec 键控镜像坑)
    tmpl[9], tmpl[10], tmpl[11], tmpl[12] = x, y, out, n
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

    print("=== 精度门 (bitwise torch.equal vs torch.mul, bf16 own-dtype) ===")
    all_pass = True
    for shape in SHAPES:
        x = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        y = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        ref = torch.mul(x, y)
        got = mul_tle(x, y)
        bit = torch.equal(got, ref)
        all_pass &= bit
        print(f"  {shape}: bitwise={bit}")
    assert all_pass, "精度门 FAIL"

    # 基线导入绕法: flag_gems shell 塞 __path__ 后 importlib 按路径加载
    # ops/mul.py (star-import 遮蔽: from ... import mul 会把函数绑成 module)
    fg = fgv = None
    try:
        import sys, types, importlib.util
        shell = types.ModuleType("flag_gems")
        shell.__path__ = []
        sys.modules.setdefault("flag_gems", shell)
        _spec = importlib.util.spec_from_file_location(
            "flag_gems.ops.mul", "/home/flagos-ly/FlagGems/src/flag_gems/ops/mul.py")
        _fg_mod = importlib.util.module_from_spec(_spec)
        sys.modules["flag_gems.ops.mul"] = _fg_mod
        _spec.loader.exec_module(_fg_mod)
        fg = _fg_mod.mul
    except Exception as e:
        print(f"  flaggems 导入失败: {e}")
    try:
        import importlib.util
        _spec2 = importlib.util.spec_from_file_location(
            "fgv_mul", "/home/flagos-ly/FlagGems-vllm/src/flaggems_vllm/ops/mul.py")
        _fgv_mod = importlib.util.module_from_spec(_spec2)
        _spec2.loader.exec_module(_fgv_mod)
        fgv = _fgv_mod.mul
    except Exception as e:
        print(f"  flaggems_vllm 导入失败: {e}")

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
    print(f"{'shape':>14} | {'tle':>7} | {'fg':>8} | {'fgv':>8} | fg/tle fgv/tle")
    for shape in SHAPES:
        x = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        y = torch.randn_like(x)
        out = torch.empty_like(x)
        t_tle = bench(lambda: mul_tle(x, y, out=out))   # out 复用档
        row = f"{str(shape):>14} | {t_tle:7.1f}"
        t_fg = bench(lambda: fg(x, y)) if fg else None
        row += (f" | {t_fg:8.1f} | {t_fg/t_tle:5.2f}x" if t_fg
                else " |      -- |    --")
        t_fgv = bench(lambda: fgv(x, y)) if fgv else None
        row += (f" | {t_fgv:8.1f} | {t_fgv/t_tle:5.2f}x" if t_fgv
                else " |      --")
        print(row)
