# 海光 HCU 整算子 Layout 调优

在启动 Python 前配置进程。开关默认关闭。当前支持 gfx936、Wave64、单 CTA，调优需要实际关闭 CommonIR。

```bash
export FLAGTREE_COMMON_IR=0
export TRITON_HCU_ENABLE_LAYOUT_TUNING=1
```

用 `@triton.layout_tune_op()` 标记一个完整算子。对其中实际发射的每个 Triton kernel，将 `@triton.layout_tune()` 直接放在 `@triton.jit` 上面。内联的设备辅助函数无需标记。

```python
import torch
import triton
import triton.language as tl


@triton.layout_tune()
@triton.jit
def add_one(x, tmp, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, mask=i < n, other=0.0)
    tl.store(tmp + i, v + 1.0, mask=i < n)


@triton.layout_tune()
@triton.jit
def double(tmp, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(tmp + i, mask=i < n, other=0.0)
    tl.store(y + i, v * 2.0, mask=i < n)


@triton.layout_tune_op()
def my_operator(x):
    tmp = torch.empty_like(x)
    y = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 256),)
    add_one[grid](x, tmp, n, BLOCK=256)
    double[grid](tmp, y, n, BLOCK=256)
    return y


x = torch.arange(257, device="cuda", dtype=torch.float32)
torch.testing.assert_close(my_operator(x), (x + 1) * 2)
```

将示例存为 Python 文件执行。输入为非空、连续的一维张量。首次调用同步调优，后续同规格调用自动复用决定。算子在本次真实参数上执行一次。首次调优时保留充足的显存和缓存空间用于私有输入、工作区、编译和验数。

## 支持范围与报错

- 使用可读取源码的 Python 函数、直接 JIT 启动和单设备单流。支持普通 strided 张量及其别名、标量、元组、列表和字符串键字典。算子可用 `torch.empty`、`torch.empty_like` 等分配中间量，返回嵌套张量或原地写入输入。
- 漏标、单独启动已标记 kernel、空边界、嵌套边界和 CommonIR 生效会报 `triton.LayoutTuneError`。修改环境变量后重启 Python。旧开关 `TRITON_HCU_LAYOUT_SEARCH` 可作兼容别名，新开关优先。
- 随机生成、外部可变状态、跨流工作及无法隔离的主机调用会在试验阶段报错。依赖张量值的路径经私有检查后走官方调用。WASP、WDRA、线程内转置和分布式 lite 等配置沿用后端限制。
- 官方基线无法评分时，只比较官方 Wave 配置。模型推荐的版本需要通过隔离验数，且整算子设备耗时中位数严格小于官方版的 98%。搜索不完整、验数或测速失败时保留官方版。真实执行出错时直接传播错误。
- 关闭 `TRITON_HCU_ENABLE_LAYOUT_TUNING` 即使用普通 JIT。普通未标记算子可与调优算子共存。
