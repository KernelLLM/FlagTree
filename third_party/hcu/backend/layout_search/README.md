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

## 候选编译和选择

- 只有捕获的早期 TTIR 候选会使用启动信息。相同特化的多次调用取共同的网格大小和整数参数，保留原 ABI。由设备计算的前缀值不参与特化。编译时证明地址范围后才会缩窄索引，重新执行时检查启动参数。
- 对独立的矩阵输出，编译器可以沿原大小为 1 的网格轴再划分工作。需要证明各块的有效写地址不相交、读取不依赖输出，并在启动前检查实际存储范围。原调用仍使用逻辑网格。模型、最终 TTGIR 和执行器共享同一份物理网格映射。
- 矩阵循环可调浅缓冲深度，或在两侧沿 K 连续、步幅与片宽相同、掩码沿 K 不变且没有尾段时合并相邻两段。这类候选由官方流水线完整调度一次。最终检查沿寄存器重排追踪矩阵结果，拒绝可能让部分线程执行 MMAC 的写回。
- 先匹配跨阶段重复读，再展开剩余的小型只读循环。相邻两段对同一 CTA 私有条带写后再读时，可以用 SSA 值转发。启动前按实际指针和存储容量检查所有写区间的边界和重叠。
- 模型接收已经物化和验证的完整 TTGIR 方案。只有串行调用全部可比、逐段价格可加且还有预算时，才尝试用各调用的低成本布局补一个完整方案。补充方案和原候选一起重新比较。已有价格的复用要求输入、编译配置、模型和文件摘要一致。只有最终选中方案需要继续生成机器码。
- 在搜索报告中，`candidate_pool.serial_composition` 记录补充方案来自哪些候选，`model_selection` 记录模型选择，`scored_ttgir_sha256` 可核对续编输入。实机对比及部署决定另行记录。模型分数不代表微秒数。
- 动态循环按同一计算单位比较。按持续迭代服务量计价时，保留原网格和矩阵块尺寸。按固定项和重复项计价时，分别比较整图固定开销和各循环的单位开销。两种模型结果均须通过整算子验数和计时。

## 框架中的单次 JIT 调用

vLLM 等框架可以通过 `TRITON_HCU_LAYOUT_LAUNCHES` 指定 JSON 文件。键为可导入的完整 kernel 名，值为参数或张量维度的筛选条件，例如 `{"kernels.matmul": {"K": [128], "A.shape.0": [1024]}}`。所有条件都要匹配。各阶段使用同一份源码、编译选项和私有 `TRITON_CACHE_DIR`，样本文件包含真实输入及其底层存储。

1. 在上述调优开关下设置 `TRITON_HCU_LAYOUT_MODE=capture`，按常规方式启动框架。设备 0 在图捕获外保存样本，并执行普通 JIT。
2. 在同环境的独立进程中取消设置 `TRITON_HCU_LAYOUT_LAUNCHES`，运行 `python third_party/hcu/tools/vllm/tune.py`。工具逐个隔离调优并在 `hcu-launches/logs` 下写日志和退出码。可用 `--active filters.json` 输出实际部署了候选的筛选规则。
3. 重启框架，设置 `TRITON_HCU_LAYOUT_MODE=replay`，把 `TRITON_HCU_LAYOUT_LAUNCHES` 指向筛选文件。在图捕获前预热。加载时校验构建、调用参数、别名和产物，未命中的调用走普通 JIT。

## 支持范围与报错

- 使用可读取源码的 Python 函数、直接 JIT 启动和单设备单流。支持普通 strided 张量及其别名、标量、元组、列表和字符串键字典。算子可用 `torch.empty`、`torch.empty_like` 等分配中间量，返回嵌套张量或原地写入输入。
- 漏标、单独启动已标记 kernel、空边界、嵌套边界和 CommonIR 生效会报 `triton.LayoutTuneError`。修改环境变量后重启 Python。旧开关 `TRITON_HCU_LAYOUT_SEARCH` 可作兼容别名，新开关优先。
- 随机生成、外部可变状态、跨流工作及无法隔离的主机调用会在试验阶段报错。依赖张量值的路径经私有检查后走官方调用。WASP、WDRA、线程内转置和分布式 lite 等配置沿用后端限制。
- 官方基线无法评分时，只比较官方 Wave 配置。模型推荐的版本需要通过隔离验数，且整算子设备耗时中位数严格小于官方版的 98%。搜索不完整、验数或测速失败时保留官方版。真实执行出错时直接传播错误。
- 关闭 `TRITON_HCU_ENABLE_LAYOUT_TUNING` 即使用普通 JIT。普通未标记算子可与调优算子共存。
