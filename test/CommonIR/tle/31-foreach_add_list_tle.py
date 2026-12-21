"""ops31: ForeachAddList（MetaX TLE / CommonIR 实现）—— foreach add, mixed dtype.

profile 契约（31 号, 2026-12-15）:
    ForeachAddList  1.41%  shape 8,6144 8,6144 dtype BF16 FP32
                           → out shape 8,6144 dtype BF16

算子界定: foreach add（List 形态）的 mixed-dtype 档:
    x  [8,6144]  BF16   第一个 list（self）
    y  [8,6144]  FP32   第二个 list（other）
    out [8,6144] BF16   输出 dtype 跟第一个输入（昇腾 ForeachAddList 语义）
数学: out = (x.float() + y).to(bf16), 单 tensor 2D 档与 8 组 [6144] foreach
档数学等价（连续内存下扁平化处理）。

基线清点（四库, 2026-12-15 扫描）:
  - FlagGems `ops/_foreach_binary.py`: `_foreach_add_List`（foreach_binary_kernel
    meta_ptr 表形态, 单 launch NT tensors）—— ✅ 主基线
    注: fg 混 dtype 输出 fp32（ATen promote 语义）, 与契约 bf16 输出语义差一档;
    同 dtype 档（bf16+bf16→bf16）fg bitwise == torch
  - FlagGems-vllm: 无 foreach add
  - mcoplib: 无 foreach add
  - vLLM-metax/maca: torch native `aten::_foreach_add.List`（混 dtype 同出 fp32）
  **对比基线 = flaggems _foreach_add_List（主） + torch add 链（物理参照）**

TLE 原语: tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2) epilogue
（与 op27/28/30 同款, bitwise 零影响, 系列规范对齐）。
精度门: torch.equal bitwise vs (x.float()+y).to(bf16) 全档 PASS.

运行: python 31-foreach_add_list_tle.py   # 精度门 + A/B bench

v1.0  2026-12-15  初版.
"""

import statistics

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton import knobs

# =============================================================================
# TLE kernel: foreach add (mixed dtype: bf16 + fp32 → bf16) + iglp epilogue
# =============================================================================


@triton.jit
def _foreach_add_list_tle_kernel(X, Y, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)   # bf16
    y = tl.load(Y + offs, mask=mask, other=0.0)   # fp32
    s = x.to(tl.float32) + y                       # fp32 加
    tl.store(OUT + offs, s.to(tl.bfloat16), mask=mask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# =============================================================================
# multi-tensor 单 launch kernel（fg foreach_binary_kernel meta_ptr 表同构,
# 真实 foreach 形态: N 组 tensor 一次 launch）
# =============================================================================


@triton.jit
def _foreach_multi_tle_kernel(META, NT: tl.constexpr, BLOCK: tl.constexpr):
    """META int64 表: [0,NT) a 指针 | [NT,2NT) b 指针 | [2NT,3NT) out 指针 |
    [3NT,4NT) 元素数。每 program 处理一组 (a,b,out)。"""
    t = tl.program_id(0)
    a_ptr = tl.load(META + t).to(tl.pointer_type(tl.bfloat16))
    b_ptr = tl.load(META + NT + t).to(tl.pointer_type(tl.bfloat16))
    o_ptr = tl.load(META + 2 * NT + t).to(tl.pointer_type(tl.bfloat16))
    n = tl.load(META + 3 * NT + t)
    offs = tl.arange(0, BLOCK)
    for i in range(0, n, BLOCK):
        mask = i + offs < n
        x = tl.load(a_ptr + i + offs, mask=mask, other=0.0)
        y = tl.load(b_ptr + i + offs, mask=mask, other=0.0)
        tl.store(o_ptr + i + offs, x + y, mask=mask)
    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


_META_CACHE = {}


def _build_meta(a_list, b_list, out_list):
    NT = len(a_list)
    return torch.cat([
        torch.tensor([t.data_ptr() for t in a_list], device=a_list[0].device,
                     dtype=torch.int64),
        torch.tensor([t.data_ptr() for t in b_list], device=a_list[0].device,
                     dtype=torch.int64),
        torch.tensor([t.data_ptr() for t in out_list], device=a_list[0].device,
                     dtype=torch.int64),
        torch.full((NT,), a_list[0].numel(), device=a_list[0].device,
                   dtype=torch.int64)])


def foreach_multi_tle(a_list, b_list, out_list=None, block=2048):
    """N 组 tensor 单 launch: meta 表按指针元组缓存, 指针不变场景
    （权重/out 复用, 真实推理稳态）零重建; 指针变化时重建
    （~85us host 开销, torch.cat + data_ptr 收集）。返回 out 列表。"""
    NT = len(a_list)
    if out_list is None:
        out_list = [torch.empty_like(t) for t in a_list]
    key = (tuple(t.data_ptr() for t in a_list),
           tuple(t.data_ptr() for t in b_list),
           tuple(t.data_ptr() for t in out_list), block)
    meta = _META_CACHE.get(key)
    if meta is None:
        meta = _build_meta(a_list, b_list, out_list)
        _META_CACHE[key] = meta
    _foreach_multi_tle_kernel[(NT,)](meta, NT=NT, BLOCK=block)
    return out_list


# fast-call trimmed multi-tensor 档（v1.2 → v1.3 id 键控证伪 → handle 档）
_META_FAST = {}


class _MultiFastHandle:
    """稳态直呼 handle: 冷路径组装一次, 稳态 h.run() 只剩 stream 刷新 +
    launcher(*tmpl)。handle 持 a/b/out list 引用保活（指针不悬垂）。"""

    __slots__ = ("launcher", "tmpl", "_keepalive")

    def __init__(self, launcher, tmpl, keepalive):
        self.launcher = launcher
        self.tmpl = tmpl
        self._keepalive = keepalive   # (a_list, b_list, out_list)

    def run(self):
        self.tmpl[3] = torch._C._cuda_getCurrentRawStream(0)
        self.launcher(*self.tmpl)


def foreach_multi_tle_fast_handle(a_list, b_list, out_list, block=2048):
    """冷路径: 建 meta + priming + 缓存 handle。调用方持 handle,
    稳态每轮 h.run()。换列表须重建 handle。"""
    NT = len(a_list)
    meta = _build_meta(a_list, b_list, out_list)
    ent = _fast_entry(_foreach_multi_tle_kernel, (NT,),
                     (meta, NT, block), {},
                     spec_key=(NT, block))
    if ent is None:
        return None
    launcher, tmpl = ent
    h = _MultiFastHandle(launcher, tmpl, (a_list, b_list, out_list))
    return h


# =============================================================================
# fast-call launcher（op25/26/27/28/30 同款手法, 2026-12-15）
# =============================================================================

_FLC = {}
_BARE = {}
_LAST_CK = {}

# 稳态槽位索引（tensor 参数在模板中的固定位置, 组装后不再 is-tensor 扫描）
_SLOT_BASE = 9


def _fast_entry(kern, grid, args, kw, spec_key=None):
    """组装 launcher 直呼模板。ck 取"本次 priming 新编译项"; 无新 key 复用
    _LAST_CK[spec_key]。spec_key = constexpr 签名（op25 spec 键控同款）:
    同 kern 不同 constexpr 是不同二进制, id(kern) 键控会跨 spec 撞车
    （op31 实测: NT=16 spec 的 ck 配 NT=8 launch → program 8-15 读 meta
    表 out 槽当 b 指针 → Memory Violation 0x4）。"""
    try:
        if any(torch.is_tensor(a) and (a.data_ptr() & 15) for a in args):
            return None
        ck = kern[grid](*args, **kw)              # priming 发射, 返回值即本次 spec 的 ck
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


def foreach_add_list_tle(x, y, out=None):
    """foreach add（List 形态）mixed-dtype 档, TLE fast-call.

    x bf16, y fp32 → out bf16（输出 dtype 跟第一个输入, 昇腾语义）。
    连续输入扁平化处理（单 tensor 2D 档与 N 组 foreach 档数学等价）。"""
    if out is None:
        out = torch.empty_like(x)
    n = x.numel()
    # key 必须含输入 dtype: 同 N 不同 dtype 是不同编译 spec
    # （实测撞车: bf16+fp32 与 bf16+bf16 同 N=49152, 复用 launcher 后
    #   bf16 档读到 fp32 spec 的 kernel, 输出乱码 49076/49152 elems）
    key = (id(_foreach_add_list_tle_kernel), n, 4096,
           x.dtype, y.dtype, out.dtype)
    ent = _FLC.get(key)
    if ent is None:
        # 冷路径: 走完整 _fast_entry 组装模板并缓存
        _fast_call(_foreach_add_list_tle_kernel, (triton.cdiv(n, 4096),),
                   (x, y, out, n), dict(BLOCK=4096), key=key)
        ent = _FLC.get(key)
        if ent is not False and ent is not None:
            _BARE[key] = (ent[0], ent[1])
        else:
            # 兜底: 常规 wrapper 路径
            _foreach_add_list_tle_kernel[(triton.cdiv(n, 4096),)](
                x, y, out, n, BLOCK=4096)
        return out
    if ent is False:
        _foreach_add_list_tle_kernel[(triton.cdiv(n, 4096),)](
            x, y, out, n, BLOCK=4096)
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
    # 契约档: x bf16 + y fp32 → out bf16; 追加扁平/大档
    CASES = [((8, 6144), torch.bfloat16, torch.float32),
             (196608, torch.bfloat16, torch.float32),
             ((64, 3072), torch.bfloat16, torch.float32),
             ((8192, 3072), torch.bfloat16, torch.float32),
             # 同 dtype 档（bf16+bf16→bf16, 与 fg/torch 可直接 bitwise 对比）
             ((8, 6144), torch.bfloat16, torch.bfloat16)]

    print("=== 精度门 (bitwise vs (x.float()+y).to(bf16)) ===")
    all_pass = True
    for shape, dx, dy in CASES:
        x = torch.randn(shape, device=dev, dtype=dx)
        y = torch.randn(shape, device=dev, dtype=dy)
        out = torch.empty(shape, device=dev, dtype=torch.bfloat16)
        got = foreach_add_list_tle(x, y, out=out)
        ref = (x.float() + y).to(torch.bfloat16)
        bit = torch.equal(got, ref)
        all_pass &= bit
        print(f"  {shape} {str(dx)[6:]}+{str(dy)[6:]}: bitwise={bit}")
    assert all_pass, "精度门 FAIL"

    # 同 dtype 档: 与 torch._foreach_add.List bitwise 对比（fg 同语义档）
    print("\n=== 同 dtype 档 bitwise 对比 (vs torch._foreach_add.List) ===")
    a = [torch.randn(6144, device=dev, dtype=torch.bfloat16) for _ in range(8)]
    b = [torch.randn(6144, device=dev, dtype=torch.bfloat16) for _ in range(8)]
    got_list = [foreach_add_list_tle(x, y) for x, y in zip(a, b)]
    ref_list = torch._foreach_add(a, b)
    bit_list = all(torch.equal(g, r) for g, r in zip(got_list, ref_list))
    print(f"  8 组 [6144] bf16+bf16: bitwise={bit_list}")

    # 基线导入: flag_gems shell + vendor_name + importlib 路径加载
    fg_foreach_add = None
    try:
        import sys, types, importlib.util
        shell = types.ModuleType("flag_gems")
        shell.__path__ = []
        shell.vendor_name = "metax"
        sys.modules.setdefault("flag_gems", shell)
        _spec = importlib.util.spec_from_file_location(
            "flag_gems.ops._foreach_binary",
            "/home/flagos-ly/FlagGems/src/flag_gems/ops/_foreach_binary.py")
        _fg_mod = importlib.util.module_from_spec(_spec)
        sys.modules["flag_gems.ops._foreach_binary"] = _fg_mod
        _spec.loader.exec_module(_fg_mod)
        fg_foreach_add = _fg_mod._foreach_add_List
    except Exception as e:
        print(f"  flaggems foreach 导入失败: {e}")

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
    print(f"{'shape':>14} | {'dle':>4} | {'tle':>7} | {'fg':>8} | {'fg_list':>8} | fg/tle")
    for shape, dx, dy in CASES:
        x = torch.randn(shape, device=dev, dtype=dx)
        y = torch.randn(shape, device=dev, dtype=dy)
        out = torch.empty(shape, device=dev, dtype=torch.bfloat16)
        t_tle = bench(lambda: foreach_add_list_tle(x, y, out=out))
        row = f"{str(shape):>14} | {str(dx)[6]}/{str(dy)[6]} | {t_tle:7.1f}"
        # fg 主基线: 同 dtype 档直接跑; 混 dtype 档 fg 出 fp32 语义差一档, 注记
        if dx == dy and fg_foreach_add is not None:
            t_fg = bench(lambda: fg_foreach_add([x], [y]))
            row += f" | {t_fg:8.1f} |      -- | {t_fg/t_tle:5.2f}x"
        elif fg_foreach_add is not None:
            row += " |      -- |      -- |     --"
        else:
            row += " |      -- |      -- |     --"
        print(row)

    # 8 组 foreach 档: fg 原生形态（单 launch meta_ptr 表）vs tle 两种档
    if fg_foreach_add is not None:
        a = [torch.randn(6144, device=dev, dtype=torch.bfloat16) for _ in range(8)]
        b = [torch.randn(6144, device=dev, dtype=torch.bfloat16) for _ in range(8)]
        outs = [torch.empty(6144, device=dev, dtype=torch.bfloat16) for _ in range(8)]
        t_tle8 = bench(lambda: [foreach_add_list_tle(x, y, out=o)
                                for x, y, o in zip(a, b, outs)])
        t_tle_multi = bench(lambda: foreach_multi_tle(a, b, outs))
        t_fg = bench(lambda: fg_foreach_add(a, b))
        # bitwise
        outs_chk = foreach_multi_tle(a, b, outs)
        bit_multi = all(torch.equal(o, x + y) for o, x, y in zip(outs_chk, a, b))
        print(f"\n  8 组 [6144] foreach 档 (bitwise multi={bit_multi}):")
        print(f"    tle 8-call : {t_tle8:.1f}us")
        print(f"    tle 1-launch: {t_tle_multi:.1f}us")
        print(f"    fg meta_ptr : {t_fg:.1f}us  (fg/tle_multi={t_fg/t_tle_multi:.2f}x)")
