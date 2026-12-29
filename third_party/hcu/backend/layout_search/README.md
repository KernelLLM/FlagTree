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

- 自动调优从进程的 CPU 亲和性和容器带宽配额估算可用核数。常驻编译进程使用其中一半，至少 1 个、最多 8 个。模型评分最多使用 16 个进程。两组服务在同一次搜索中分阶段工作。自动搜索摘要的 `worker_limits` 可用于核对并发上限。多进程训练时请为每个调优进程分配合适的 CPU 和内存。
- 建立新缓存目录时，可在计算编译器指纹和捕获官方 JIT 的同时预热 CPU 服务。已有部署仍按完整指纹和每个缓存键的锁读取。先从原始波数获取拓扑约束，再并行推导独立拓扑。原生验证每个请求最多包含四份完整方案，协调进程按原提案顺序读取结果。依赖共享内存验证结论的提案保留先后关系。矩阵局部试验在物理成本相同时按端口分配决定代表，产物和验证记录仍绑定完整编译身份。
- 搜索从捕获的 TTIR 开始，官方基线保留原始启动配置。相同特化的多次调用取共同的网格大小和整数参数，保留原 ABI。由设备计算的前缀值不参与特化。编译时证明地址范围后才会缩窄索引，重新执行时检查启动参数。
- 调用方始终传入逻辑网格。对于不同输出行、矩阵块或互不覆盖的循环迭代，编译器可以在空闲的网格轴上拆分工作。需要证明写入区域互不相交、读取不依赖拆分后的输出，并在启动前检查存储范围。同一输出中的多个字段还要逐对检查行内偏移。
- 对大量小程序，编译器可以把几个相邻的程序放进一个 CTA，顺序执行或把独立程序映射成张量的行。每行保留自己的归约。对于有掩码的网格，只有证明整个后缀没有可见写入或其他副作用，才能裁掉这段后缀。最终 TTGIR、模型和执行器共同核对物理网格。遍历顺序变换只重排坐标，不改变网格大小。
- 每次划分工作后，按新张量的形状和对齐约束重建访存和归约锚点。保留原始编译路线以及不同访存、并行度、转换和寄存器目标的代表。搜索报告中的 `operator_source_policy_omissions` 记录候选未入选的原因。相同的资源估计不能证明代码等价。
- 矩阵循环可调浅缓冲深度，或在两侧沿 K 连续、步幅与片宽相同、掩码沿 K 不变且没有尾段时合并相邻两段。这些变换和分组读取都在 TTIR 上完成，随后统一进入 Layout 规划、物化和调度。官方矩阵乘 Pass 确定指令和初始布局，候选生成器从该布局推导 Warp 划分。调度才会产生的共享内存和矩阵供数接口，复用同一拓扑、选项和启动事实下的自然调度结果。最终检查沿寄存器重排追踪矩阵结果，拒绝可能让部分线程执行 MMAC 的写回。
- 先匹配跨阶段重复读，再展开剩余的小型只读循环。还可对整除的固定长度循环成组调度相邻读取，保留原有累加顺序。非单位步长的掩码简化使用循环实际可达的最后一个起点。相邻两段对同一 CTA 私有条带写后再读时，可以用 SSA 值转发。启动前按实际指针和存储容量检查所有写区间的边界和重叠。
- 模型接收已经物化和验证的完整 TTGIR 方案。只有串行调用全部可比、逐段价格可加且还有预算时，才尝试用各调用的低成本布局补一个完整方案。补充方案和原候选一起重新比较。已有价格的复用要求输入、编译配置、模型和文件摘要一致。只有最终选中方案需要继续生成机器码。
- 在搜索报告中，`candidate_pool.serial_composition` 记录补充方案来自哪些候选，`model_selection` 记录模型选择，`scored_ttgir_sha256` 可核对续编输入。实机对比及部署决定另行记录。模型分数不代表微秒数。
- 动态循环按同一计算单位比较。按持续迭代服务量计价时，保留原网格和矩阵块尺寸。按固定项和重复项计价时，分别比较整图固定开销和各循环的单位开销。两种模型结果均须通过整算子验数和计时。

## 框架中的单次 JIT 调用

vLLM 等框架可以通过 `TRITON_HCU_LAYOUT_LAUNCHES` 指定 JSON 文件。键为可导入的完整 kernel 名，值为参数或张量维度的筛选条件，例如 `{"kernels.matmul": {"K": [128], "A.shape.0": [1024]}}`。所有条件都要匹配。各阶段使用同一份源码、编译选项和私有 `TRITON_CACHE_DIR`，样本文件包含真实输入及其底层存储。

1. 在上述调优开关下设置 `TRITON_HCU_LAYOUT_MODE=capture`，按常规方式启动框架。设备 0 在图捕获外保存样本，并执行普通 JIT。
2. 在同环境的独立进程中取消设置 `TRITON_HCU_LAYOUT_LAUNCHES`，运行 `python third_party/hcu/tools/vllm/tune.py`。工具逐个隔离调优并在 `hcu-launches/logs` 下写日志和退出码。可用 `--active filters.json` 输出实际部署了候选的筛选规则。
3. 重启框架，设置 `TRITON_HCU_LAYOUT_MODE=replay`，把 `TRITON_HCU_LAYOUT_LAUNCHES` 指向筛选文件。在图捕获前预热。加载时校验构建、调用参数、别名和产物，未命中的调用走普通 JIT。

### 可选的预绑定回放

在第 2 步调优完成后，可以在同一离线环境导出索引。工具只收录经过隔离重载的单次 JIT 替换，包括 Layout 和 Wave。导出依赖原样本、可导入的 JIT 和已发布的部署目录。只在受信任的私有目录中使用这些文件。

```bash
python third_party/hcu/tools/vllm/tune.py --index "$TRITON_CACHE_DIR/replay.json"
export TRITON_HCU_LAYOUT_MODE=replay
export TRITON_HCU_LAYOUT_LAUNCHES=/path/to/filters.json
export TRITON_HCU_LAYOUT_REPLAY_INDEX="$TRITON_CACHE_DIR/replay.json"
```

第 3 步保留上述变量。各工作进程选好设备后，可在图捕获前用真实参数预热，首次匹配规则的启动会自动加载。也可先执行 `from triton.backends.hcu.layout_search import replay` 和 `replay.preload()` 提前加载索引。仅使用 `warmup=True` 会跳过发射，仍需在图捕获前用真实入口绑定。原生匹配器按当前 PyTorch ABI 和 C++17 编译并缓存，安装包需包含 PyTorch 头文件。

普通 JIT 和缓存的 `kernel[grid](*args)` 共用检查。只接受完整的平坦位置参数、普通张量和当前设备的当前流。遇到过期索引、缺失依赖、不支持的调用、匹配冲突或图捕获时尚未绑定，自动走普通启动。发射后的错误直接传播。更改构建、部署或规则后重新生成索引并重启进程。取消设置 `TRITON_HCU_LAYOUT_REPLAY_INDEX` 可恢复原有按需加载模式。

## 支持范围与报错

- 使用可读取源码的 Python 函数、直接 JIT 启动和单设备单流。支持普通 strided 张量及其别名、标量、元组、列表和字符串键字典。算子可用 `torch.empty`、`torch.empty_like` 等分配中间量，返回嵌套张量或原地写入输入。
- 漏标、单独启动已标记 kernel、空边界、嵌套边界和 CommonIR 生效会报 `triton.LayoutTuneError`。修改环境变量后重启 Python。
- 随机生成、外部可变状态、跨流工作及无法隔离的主机调用会在试验阶段报错。依赖张量值的路径经私有检查后走官方调用。WASP、WDRA、线程内转置和分布式 lite 等配置沿用后端限制。
- 官方基线无法评分时，只比较官方 Wave 配置。模型推荐的版本需要通过隔离验数，且整算子设备耗时中位数严格小于官方版的 98%。搜索不完整、验数或测速失败时保留官方版。真实执行出错时直接传播错误。
- 关闭 `TRITON_HCU_ENABLE_LAYOUT_TUNING` 即使用普通 JIT。普通未标记算子可与调优算子共存。
