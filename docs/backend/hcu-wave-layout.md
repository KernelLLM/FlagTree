# HCU 统一布局优化 · 逐文件索引

[架构、启用和对照](../../third_party/hcu/LayoutOpt.md) · 基于上游 `abdc57c65` 的变更范围。每个文件只计一次。文件名链接到同一版本的源码。

共 **710** 个文件，新增 **673** 个，修改 **37** 个。包括 `layout_opt/` 的 231 个文件、193 个 Python 运行时测试文件和两份说明。

推荐先读 [compiler_hcu.py](../../third_party/hcu/backend/compiler_hcu.py) → [pipeline.py](../../third_party/hcu/backend/layout_opt/pipeline.py) → [evaluator.py](../../third_party/hcu/backend/layout_opt/scheduling/evaluator.py) → [decision.py](../../third_party/hcu/backend/layout_opt/policy/decision.py) → [commit.py](../../third_party/hcu/backend/layout_opt/backend/commit.py)。

| 模块 | 文件数 | 主要责任 |
| --- | ---: | --- |
| [01 启动与构建](#01-启动与构建) | 13 | 打包、JIT、调优计时、编译入口和 HIP 驱动 |
| [02 编译编排](#02-编译编排) | 25 | 从配置绑定到冻结候选、验证和结果提交 |
| [03 候选生成](#03-候选生成) | 25 | 布局、宽度、变体及端口合法性 |
| [04 分析与变换](#04-分析与变换) | 14 | 提取结构事实，在候选副本上执行局部改写 |
| [05 公共契约](#05-公共契约) | 19 | 记录身份、成本、服务域、回执和比较方向 |
| [06 计价模型](#06-计价模型) | 81 | 计算与控制流、矩阵、访存、布局交换 |
| [07 价格与校准](#07-价格与校准) | 24 | 设备价表、合法性核验、运行域和组合价格 |
| [08 完成时间调度](#08-完成时间调度) | 18 | 估算发射、供给、流水、等待和重叠 |
| [09 统一决策](#09-统一决策) | 30 | 界定证据权限，核查覆盖，决定候选尝试顺序 |
| [10 诊断与工具](#10-诊断与工具) | 12 | 汇总计价与部署信息，检查输入，验证启用路径 |
| [11 原生探针和绑定](#11-原生探针和绑定) | 11 | 命令行入口、端口重写和 Python 扩展 |
| [12 原生分析和变换](#12-原生分析和变换) | 132 | HCU pass、工作量和计价实现、后端降级与上游适配 |
| [13 兼容入口](#13-兼容入口) | 108 | 保留旧模块名，转发到规范实现 |
| [14 测试](#14-测试) | 196 | Python 运行时测试和 HCU 原生单测及其构建 |
| [15 文档](#15-文档) | 2 | 使用说明与逐文件导航 |

## 01 启动与构建

### `./`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`CMakeLists.txt`](../../CMakeLists.txt) | 修改 | 在构建 Python 扩展时把 HCU 端口探测程序列为依赖，保证只构建扩展时也能得到搜索工具。 |
| [`setup.py`](../../setup.py) | 修改 | 配置 Python 构建、后端发现、扩展安装与工具包链接。本次统一跳过工具目录下的普通文件和 __pycache__。 |

### `python/setup_tools/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`setup_helper.py`](../../python/setup_tools/setup_helper.py) | 修改 | 汇总后端打包数据，把 HCU 内置布局价格 JSON 加入 wheel，保留原后端钩子返回的数据。 |

### `python/triton/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`testing.py`](../../python/triton/testing.py) | 修改 | 提供通用性能测试、结果统计和断言工具。do_bench 支持把设备事件交给后端定界，供单核测量使用。 |

### `python/triton/compiler/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`compiler.py`](../../python/triton/compiler/compiler.py) | 修改 | 接入运行时布局校验。限制缺少 AST 参数的上下文，已编译内核换用新启动参数时重新校验并按需绑定。 |

### `python/triton/experimental/gluon/language/amd/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`_layouts.py`](../../python/triton/experimental/gluon/language/amd/_layouts.py) | 修改 | 将 HCU 的 MFMA 和 WMMA 编码别名映射到 Gluon 现有 AMD 布局类，保持布局推断往返一致。 |

### `python/triton/runtime/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`_layout_context.py`](../../python/triton/runtime/_layout_context.py) | 新增 | 支持早期工作负载上下文的构造和启动保护，检查实参是否仍符合已有编译假设。 |
| [`_layout_model_context.py`](../../python/triton/runtime/_layout_model_context.py) | 新增 | 从启动参数、grid、张量描述符、存储与重解释视图构建通用布局上下文，给编译和缓存共享。 |
| [`autotuner.py`](../../python/triton/runtime/autotuner.py) | 修改 | 管理自动调优配置、预热、测量和缓存。仅对满足条件的单核直接 JIT 调用使用后端专用计时，保留用户钩子与自定义计时。 |
| [`jit.py`](../../python/triton/runtime/jit.py) | 修改 | Triton JIT 入口。绑定实际参数、设备及布局上下文，处理特化、缓存查询、编译和内核启动。 |

### `third_party/hcu/backend/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`compiler.py`](../../third_party/hcu/backend/compiler.py) | 修改 | 提供 HCU 后端基础编译实现，覆盖选项、TTIR、TTGIR、LLVM 和 HSACO 各阶段。统一搜索的接入点另见 compiler_hcu.py。 |
| [`compiler_hcu.py`](../../third_party/hcu/backend/compiler_hcu.py) | 修改 | 统一布局优化的编译入口。绑定 HIP 选项与上下文，拆分布局插槽前后 pass，在 make_ttgir 调用 compile_wave 并接收已验证阶段。 |
| [`driver.py`](../../third_party/hcu/backend/driver.py) | 修改 | 生成 HCU 启动器并管理 HIP 运行时、参数、scratch 与设备计时。为单核调优提供紧贴目标 launch 的 benchmarker。 |


## 02 编译编排

### `third_party/hcu/backend/layout_opt/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/__init__.py) | 新增 | 声明 HCU 布局优化包。包初始化不拉起编译器，公开编译入口保留在 compiler_hcu.py。 |
| [`__main__.py`](../../third_party/hcu/backend/layout_opt/__main__.py) | 新增 | 提供 python -m 的离线入口，读取归档的 JSON 或压缩回执，输出本次布局选择摘要。 |
| [`context.py`](../../third_party/hcu/backend/layout_opt/context.py) | 新增 | 定义一次搜索使用的 SearchContext，集中传递编译输入、已校验读取器和本次调用的上下文。 |
| [`deployment.py`](../../third_party/hcu/backend/layout_opt/deployment.py) | 新增 | 把冻结候选的排序结果交给编译后端，执行资源与风险复核、候选尝试以及失败后的默认回退。 |
| [`evaluation.py`](../../third_party/hcu/backend/layout_opt/evaluation.py) | 新增 | 在后端尝试前对冻结候选池统一求值，协调初始分数、附加分析、延迟调度和候选排序所需的输入。 |
| [`live_widths.py`](../../third_party/hcu/backend/layout_opt/live_widths.py) | 新增 | 作为独立脚本启动 generator/live_widths.py 的宽度搜索，兼容包内调用与直接按路径运行。 |
| [`pipeline.py`](../../third_party/hcu/backend/layout_opt/pipeline.py) | 新增 | 编译器的布局主流程。生成并冻结候选池，组织普通 TTGIR 求值，再串接决策、后端验证与结果发布。 |
| [`providers.py`](../../third_party/hcu/backend/layout_opt/providers.py) | 新增 | 根据注册项延迟加载具体提供者，并生成策略身份，避免无关模型的导入与初始化。 |
| [`registry.py`](../../third_party/hcu/backend/layout_opt/registry.py) | 新增 | 声明价格模型与专项提供者的有序注册信息，包括名称、开关、预设及实现地址。 |
| [`report.py`](../../third_party/hcu/backend/layout_opt/report.py) | 新增 | 在搜索的私有 IR 仍可访问时整理并发布编译回执，绑定诊断和最终结果。 |

### `third_party/hcu/backend/layout_opt/backend/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/backend/__init__.py) | 新增 | 声明普通 HCU 后端适配包，将候选验证、搜索和最终提交与模型实现分开。 |
| [`addressing.py`](../../third_party/hcu/backend/layout_opt/backend/addressing.py) | 新增 | 组合普通 TTGIR 和临时访存投影所需的地址转换 pass，判定张量读取能否映射为 Buffer。 |
| [`attempt.py`](../../third_party/hcu/backend/layout_opt/backend/attempt.py) | 新增 | 在私有副本上物化一个拟采用的布局，尝试完整后端编译并收集成功或失败的证据。 |
| [`commit.py`](../../third_party/hcu/backend/layout_opt/backend/commit.py) | 新增 | 将通过完整验证的结果写回编译元数据，无法部署时恢复默认结果。 |
| [`probe.py`](../../third_party/hcu/backend/layout_opt/backend/probe.py) | 新增 | 定位随安装包提供的外部探测程序，计算可执行文件身份，供缓存失效判断使用。 |
| [`search.py`](../../third_party/hcu/backend/layout_opt/backend/search.py) | 新增 | 在固定 TTIR 下组织不同布局和 warp 数的分析搜索，处理候选可用性、后端验证顺序及已验证阶段的移交。 |
| [`validation.py`](../../third_party/hcu/backend/layout_opt/backend/validation.py) | 新增 | 交付前检查 TTGIR、描述符 ABI 和后续编译阶段，防止不兼容的候选进入发布结果。 |

### `third_party/hcu/backend/layout_opt/config/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/config/__init__.py) | 新增 | 声明配置包，组织启动选项、参数合法性和缓存身份的绑定逻辑。 |
| [`analytic.py`](../../third_party/hcu/backend/layout_opt/config/analytic.py) | 新增 | 校验分析配置、价格清单和组合文件，解析旧版与统一评分选项中的读取窗口、资源和定价参数。 |
| [`cache.py`](../../third_party/hcu/backend/layout_opt/config/cache.py) | 新增 | 生成编译选项摘要、后端键和独立 pass 缓存键，保持历史字段顺序和策略身份可追溯。 |
| [`experiment.py`](../../third_party/hcu/backend/layout_opt/config/experiment.py) | 新增 | 装配 gfx936 的命名校准实验，核验设备指令域、档案摘要和服务组合，在缓存查找前绑定有效配置。 |
| [`presets.py`](../../third_party/hcu/backend/layout_opt/config/presets.py) | 新增 | 将公开 pass 名映射到 TTGIR 搜索预设与命名校准实验，拒绝不兼容的显式实验组合。 |
| [`runtime.py`](../../third_party/hcu/backend/layout_opt/config/runtime.py) | 新增 | 在 JIT 缓存查找前决定 pass 类型、默认编译路径和上下文默认值，绑定最终布局选项。 |
| [`validation.py`](../../third_party/hcu/backend/layout_opt/config/validation.py) | 新增 | 独立校验 HIP 后端公开的布局参数，避免在参数检查阶段加载编译器或执行模型。 |
| [`width_domain.py`](../../third_party/hcu/backend/layout_opt/config/width_domain.py) | 新增 | 规范化每 CTA 的 warp 数候选，分配各宽度预算并汇总各搜索分支的可比较结果。 |


## 03 候选生成

### `third_party/hcu/backend/layout_opt/generator/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/generator/__init__.py) | 新增 | 定义独立候选生成包，使搜索工具可以在未启动完整编译器时加载。 |
| [`budgeted_search.py`](../../third_party/hcu/backend/layout_opt/generator/budgeted_search.py) | 新增 | 解析原生端口图，传播结构需求，按宽度分解和求解布局域，冻结每档的静态排名候选。 |
| [`component_rank_search.py`](../../third_party/hcu/backend/layout_opt/generator/component_rank_search.py) | 新增 | 组合独立目标分量的精确物理排名，去除因分量组合造成的重复方案。 |
| [`folded_search.py`](../../third_party/hcu/backend/layout_opt/generator/folded_search.py) | 新增 | 在正式排名前精确消去仅涉及小布局域的叶结点，记录如何把结果还原到原图。 |
| [`live_widths.py`](../../third_party/hcu/backend/layout_opt/generator/live_widths.py) | 新增 | 在隔离进程读取当前编译 IR，生成指定宽度的候选，管理时间范围与访次证明。 |
| [`local_rank_search.py`](../../third_party/hcu/backend/layout_opt/generator/local_rank_search.py) | 新增 | 对消元表规模可控的图执行局部精确排名，从表项追溯不同的物理布局。 |
| [`local_reduction.py`](../../third_party/hcu/backend/layout_opt/generator/local_reduction.py) | 新增 | 在保持 lane 内布局与向量宽度的条件下，构造把跨 wave 归约收进单个 wave 的候选。 |
| [`matrix_operand_pool.py`](../../third_party/hcu/backend/layout_opt/generator/matrix_operand_pool.py) | 新增 | 从已验证的早期普通 TTGIR 生成矩阵操作数布局端点，供后续完整编译验证。 |
| [`memo_search.py`](../../third_party/hcu/backend/layout_opt/generator/memo_search.py) | 新增 | 实现固定宽度离散搜索，利用因子表、共享转换成本、记忆化和局部下界剪枝。 |
| [`mixed_layout.py`](../../third_party/hcu/backend/layout_opt/generator/mixed_layout.py) | 新增 | 在相同宽度下合并一维价格和二维端口域，构造局部计算、访存与布局转换的联合搜索问题。 |
| [`persistent_port_probe.py`](../../third_party/hcu/backend/layout_opt/generator/persistent_port_probe.py) | 新增 | 保留原生端口探测会话，在收缩候选域时复用同一个已核验的种子与报价。 |
| [`price_diversity.py`](../../third_party/hcu/backend/layout_opt/generator/price_diversity.py) | 新增 | 从价格排名中挑选物理变化不同的布局，补充邻近顺序和一致重分块方案，扩大候选覆盖。 |
| [`pricing_completion.py`](../../third_party/hcu/backend/layout_opt/generator/pricing_completion.py) | 新增 | 利用冻结 IR 和原生探测结果补齐固定宽度的一元价格，处理新可编辑端口与物理等价访存。 |
| [`prior.py`](../../third_party/hcu/backend/layout_opt/generator/prior.py) | 新增 | 按寄存器内、wave 内 shuffle 或 LDS 路由估计布局转换的搜索先验，供生成阶段比较。 |
| [`priority_domains.py`](../../third_party/hcu/backend/layout_opt/generator/priority_domains.py) | 新增 | 从已有价格的工作项出发，沿生产者和使用者端口传播兼容布局，确定优先搜索的域。 |
| [`producer_coherent.py`](../../third_party/hcu/backend/layout_opt/generator/producer_coherent.py) | 新增 | 沿规范化的数据依赖图联动修改生产者和消费者布局。P2.10C 复用未受修改影响的计价项，变动项重新计算。 |
| [`propagate_ports.py`](../../third_party/hcu/backend/layout_opt/generator/propagate_ports.py) | 新增 | 从原生定义与使用端口生成各变量的固定宽度布局域，建立搜索实例并序列化可审查的解。 |
| [`ranked_conversion_bounds.py`](../../third_party/hcu/backend/layout_opt/generator/ranked_conversion_bounds.py) | 新增 | 当共享转换的目标种类较少时，计算更紧的精确联合转换下界，减少无效排名分支。 |
| [`ranked_conversion_factorization.py`](../../third_party/hcu/backend/layout_opt/generator/ranked_conversion_factorization.py) | 新增 | 把涉及多个端口的共享转换费用分解成目标是否被启用的因子，避免同一转换被多次收费。 |
| [`ranked_frontier_cache.py`](../../third_party/hcu/backend/layout_opt/generator/ranked_frontier_cache.py) | 新增 | 缓存已经完成的搜索前沿排名，让具有相同剩余问题的分支直接复用已有结果。 |
| [`region_lower_bound.py`](../../third_party/hcu/backend/layout_opt/generator/region_lower_bound.py) | 新增 | 反向聚合有限大小的区域因子，计算更强的剩余成本下界，用于深度优先排名剪枝。 |
| [`register_reduction.py`](../../third_party/hcu/backend/layout_opt/generator/register_reduction.py) | 新增 | 识别能够全部落在寄存器内的归约轴，为原先需要 lane 通信的归约生成本地化候选。 |
| [`registered.py`](../../third_party/hcu/backend/layout_opt/generator/registered.py) | 新增 | 检查已登记的程序与启动参数，解析 ELF 并计算用于执行体去重的规范化身份。 |
| [`settings.py`](../../third_party/hcu/backend/layout_opt/generator/settings.py) | 新增 | 定义搜索预设、在线 pass 名、宽度预算和生成参数，按选定模式启用寄存器归约候选。 |
| [`verify_port_writeback.py`](../../third_party/hcu/backend/layout_opt/generator/verify_port_writeback.py) | 新增 | 重新读取物化后的原生端口，逐项检查计划写入的布局与实际定义、使用关系是否一致。 |


## 04 分析与变换

### `third_party/hcu/backend/layout_opt/analysis/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/analysis/__init__.py) | 新增 | 定义分析包的边界，集中存放从已验证 IR 提取控制流、访次和地址几何的工具。 |
| [`active_path.py`](../../third_party/hcu/backend/layout_opt/analysis/active_path.py) | 新增 | 回放受限的标量控制前缀，按位宽解释整数运算与条件，推导当前输入可走的路径和可采样位置。 |
| [`control_pairing.py`](../../third_party/hcu/backend/layout_opt/analysis/control_pairing.py) | 新增 | 对齐两个 Normal TTGIR 的结构、操作来源和副作用，识别公共访问及各自独有的区域，供局部差分使用。 |
| [`dynamic_work.py`](../../third_party/hcu/backend/layout_opt/analysis/dynamic_work.py) | 新增 | 在冻结候选池上投影动态循环和掩码工作量，分析访次变化会不会改变候选比较。 |
| [`guard_bounds.py`](../../third_party/hcu/backend/layout_opt/analysis/guard_bounds.py) | 新增 | 根据固定启动参数推导标量条件的取值范围，判断分支可达性与循环可能的迭代区间。 |
| [`heavy_load_order.py`](../../third_party/hcu/backend/layout_opt/analysis/heavy_load_order.py) | 新增 | 将重访工作量写成随共同访次变化的仿射成本，求端点比值与可能的排名交叉点。 |
| [`rotating_feed.py`](../../third_party/hcu/backend/layout_opt/analysis/rotating_feed.py) | 新增 | 检查轮换 LDS 队列在启动、稳态供给和排空阶段是否满足供给条件。 |
| [`sector_geometry.py`](../../third_party/hcu/backend/layout_opt/analysis/sector_geometry.py) | 新增 | 对 Wave64 的线程地址和未知指针相位枚举分段请求，按批次和访问权重汇总。 |
| [`segment_bounds.py`](../../third_party/hcu/backend/layout_opt/analysis/segment_bounds.py) | 新增 | 利用全活跃且地址几何已知的访存收紧请求分段上界，对未能绑定的部分保留原界。 |
| [`source_visits.py`](../../third_party/hcu/backend/layout_opt/analysis/source_visits.py) | 新增 | 把已计价区域、数据搬运与源程序访次对应起来，区分两边共同的工作和仅出现在一侧的路径。 |
| [`wave_visits.py`](../../third_party/hcu/backend/layout_opt/analysis/wave_visits.py) | 新增 | 在同一 grid 下对齐两个布局的条件分支分布，计算可能的访次组合和配对成本。 |

### `third_party/hcu/backend/layout_opt/transforms/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/transforms/__init__.py) | 新增 | 组织经过条件检查的布局相关改写与广播证据，和搜索、选型逻辑分开维护。 |
| [`cast_placement.py`](../../third_party/hcu/backend/layout_opt/transforms/cast_placement.py) | 新增 | 在选型之后检查精确扩宽转换能否移动到唯一生产者，准备并执行符合要求的 lowering。 |
| [`prebroadcast.py`](../../third_party/hcu/backend/layout_opt/transforms/prebroadcast.py) | 新增 | 对固定单 wave 广播布局的不同放置方案计算访次与服务差异，同时报告缺少的交换价格。 |


## 05 公共契约

### `third_party/hcu/backend/layout_opt/core/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/core/__init__.py) | 新增 | 声明不依赖编译器、原生扩展或具体模型的基础接口包。 |
| [`budget.py`](../../third_party/hcu/backend/layout_opt/core/budget.py) | 新增 | 给静态事件模拟设定独立任务预算，判断是否超限，避免和布局候选搜索预算混淆。 |
| [`contributions.py`](../../third_party/hcu/backend/layout_opt/core/contributions.py) | 新增 | 定义模型贡献记录并检查工作分区，确保一个局部服务有明确的覆盖范围和来源。 |
| [`cost.py`](../../third_party/hcu/backend/layout_opt/core/cost.py) | 新增 | 定义候选成本、成本比较和准入结果，识别缺价、容量损失、资源约束及可继续比较的工作。 |
| [`decision_evidence.py`](../../third_party/hcu/backend/layout_opt/core/decision_evidence.py) | 新增 | 将候选与参考、程序身份和场景界限绑定为配对证据，核验单位、覆盖和收益方向。 |
| [`dominance.py`](../../third_party/hcu/backend/layout_opt/core/dominance.py) | 新增 | 对参考减候选的收益区间做占优分类，辨别严格占优、弱占优及不能确定的比较，并检查唯一赢家。 |
| [`evidence.py`](../../third_party/hcu/backend/layout_opt/core/evidence.py) | 新增 | 根据候选已有评分和预算构造比较证据与资源证据，交给后续策略统一处理。 |
| [`failures.py`](../../third_party/hcu/backend/layout_opt/core/failures.py) | 新增 | 将原生接口失败、价格缺口和决策失败映射成稳定的分类及原因，供回退和诊断使用。 |
| [`identity.py`](../../third_party/hcu/backend/layout_opt/core/identity.py) | 新增 | 生成固定程序、候选、评分投影和物理输入的身份，验证读回的 IR 是否对应实际评分布局。 |
| [`local_pricing.py`](../../third_party/hcu/backend/layout_opt/core/local_pricing.py) | 新增 | 将已查询的价格按 CTA 模板和具体执行实例绑定，检查局部区域的定价范围。 |
| [`observations.py`](../../third_party/hcu/backend/layout_opt/core/observations.py) | 新增 | 读取候选级观察记录，按身份做索引与一致性核对，供在线风险审查和离线分析共用。 |
| [`path_comparison.py`](../../third_party/hcu/backend/layout_opt/core/path_comparison.py) | 新增 | 为两个布局共享的互斥控制路径计算可实现的区间组合，减少把互斥分支同时计入的误差。 |
| [`physical.py`](../../third_party/hcu/backend/layout_opt/core/physical.py) | 新增 | 保存单次搜索的物理分析视图，复用已验证的 Normal TTGIR，提取资源、共享内存分配和容量依据。 |
| [`pricing.py`](../../third_party/hcu/backend/layout_opt/core/pricing.py) | 新增 | 定义服务价格、资源需求和只读目录，保留原生查询的单位及适用范围，供调度器消费。 |
| [`profiles.py`](../../third_party/hcu/backend/layout_opt/core/profiles.py) | 新增 | 组织评分配置与版本，校验事件模型输入、候选可用性和返回值，复用相同定价预设。 |
| [`receipts.py`](../../third_party/hcu/backend/layout_opt/core/receipts.py) | 新增 | 从已有原生遍历结果生成紧凑的服务回执，记录计价预算与缺口，避免再次评分。 |
| [`resources.py`](../../third_party/hcu/backend/layout_opt/core/resources.py) | 新增 | 统一定位随 HCU 后端安装的版本化价格文件，供多个计价器共享。 |
| [`schedule_reuse.py`](../../third_party/hcu/backend/layout_opt/core/schedule_reuse.py) | 新增 | 验证两次完整调度或已耗尽的搜索是否等价，满足条件时复用结果并记录依据。 |
| [`service_domains.py`](../../third_party/hcu/backend/layout_opt/core/service_domains.py) | 新增 | 检查 Buffer 几何和启动信息的适用范围，区分可观察的访存事实与有依据的服务价格。 |


## 06 计价模型

### `third_party/hcu/backend/layout_opt/models/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/models/__init__.py) | 新增 | 组织按需加载的专项计价实现，与统一证据收集和终裁层分离。 |
| [`atomic_exchange.py`](../../third_party/hcu/backend/layout_opt/models/atomic_exchange.py) | 新增 | 识别循环内反复出现的跨 wave 原子掩码交换，核对操作数归属与可比较工作量，提出布局建议。 |
| [`calibrated.py`](../../third_party/hcu/backend/layout_opt/models/calibrated.py) | 新增 | 将独立校准的分阶段报价绑定到具体普通布局身份，转换成决策前可合并的成本贡献。 |
| [`control_visit_pairs.py`](../../third_party/hcu/backend/layout_opt/models/control_visit_pairs.py) | 新增 | 汇总共享控制访次和资源差分，将未配对控制、未知区域及剩余取值范围交给统一策略。 |
| [`dual_paged_price.py`](../../third_party/hcu/backend/layout_opt/models/dual_paged_price.py) | 新增 | 核对双路分页访问的启动范围和区域身份，匹配独立校准价格并为候选提供报价。 |
| [`dual_recurrence_price.py`](../../third_party/hcu/backend/layout_opt/models/dual_recurrence_price.py) | 新增 | 把双递推区域映射到已测物理端点，规范化单元素存储，另行估算校准范围外的剩余工作。 |
| [`execution_facts.py`](../../third_party/hcu/backend/layout_opt/models/execution_facts.py) | 新增 | 把已经核实的普通布局身份、动态激活和投影成员整理成可供多个模型共用的执行事实。 |
| [`execution_sources.py`](../../third_party/hcu/backend/layout_opt/models/execution_sources.py) | 新增 | 在已验证的 Normal 候选池上一次性收集专项执行依据，保留无法判定的原因，供统一终裁使用。 |
| [`grid_predicate_direction.py`](../../third_party/hcu/backend/layout_opt/models/grid_predicate_direction.py) | 新增 | 将原始 TTGIR 评分与按 grid 可证明谓词特化后的评分对照，检查两个版本是否支持同一方向。 |
| [`grouped_read_price.py`](../../third_party/hcu/backend/layout_opt/models/grouped_read_price.py) | 新增 | 识别满足校准条件的 BF16 分组短读区域，按独立测量给区域报价并建立可比较顺序。 |
| [`keyed_workload.py`](../../third_party/hcu/backend/layout_opt/models/keyed_workload.py) | 新增 | 分析运行时键控制的填充 tile 流，推导有效工作量和依赖关系，按服务配置估算执行成本。 |
| [`linked_matrix_price.py`](../../third_party/hcu/backend/layout_opt/models/linked_matrix_price.py) | 新增 | 为结构和绑定条件均匹配的单深度分页 BF16 矩阵乘查询阶段价，检查图签名和输入参数。 |
| [`loop_operand_span.py`](../../third_party/hcu/backend/layout_opt/models/loop_operand_span.py) | 新增 | 跟踪循环携带的矩阵操作数及其读取跨度，比较不同布局对下一轮供给的影响。 |
| [`masked_mean.py`](../../third_party/hcu/backend/layout_opt/models/masked_mean.py) | 新增 | 根据对齐 tile、掩码与普通读取几何估算平均服务量，提供单 wave 布局同价时的比较信号。 |
| [`matrix_pressure.py`](../../third_party/hcu/backend/layout_opt/models/matrix_pressure.py) | 新增 | 在矩阵形态和执行身份匹配后，比较活跃寄存器需求超过容量的风险，作为条件性依据。 |
| [`memory_obligations.py`](../../third_party/hcu/backend/layout_opt/models/memory_obligations.py) | 新增 | 核对规则地址相位、分组谓词、存储归属与访问字节的静态约束，按需输出范围证明。 |
| [`paired_requests.py`](../../third_party/hcu/backend/layout_opt/models/paired_requests.py) | 新增 | 在逻辑访问不变的前提下联立两边活跃量、请求数和就绪工作，比较非矩阵访存的配对界限。 |
| [`partition_placement.py`](../../third_party/hcu/backend/layout_opt/models/partition_placement.py) | 新增 | 为 gfx936 每 CU 的 VALU 调度限定可行的发射分区放置，分析均衡与串行化条件下的差别。 |
| [`pointwise_completion.py`](../../third_party/hcu/backend/layout_opt/models/pointwise_completion.py) | 新增 | 为直线执行的 Wave64 Buffer 流估算设备完成时间，并对照参考布局输出时间差。 |
| [`r17_mechanisms.py`](../../third_party/hcu/backend/layout_opt/models/r17_mechanisms.py) | 新增 | 汇集历史 R17 机制的适用条件与读取窗口比较，支持冻结候选池中的既有保护逻辑。 |
| [`scalar_pressure.py`](../../third_party/hcu/backend/layout_opt/models/scalar_pressure.py) | 新增 | 从 Normal SSA 中分离可标量化的字，分析供给与寄存器压力，另提供后端寄存器用量核查。 |
| [`spill_cost.py`](../../third_party/hcu/backend/layout_opt/models/spill_cost.py) | 新增 | 建立寄存器压力引起的 scratch 读写场景，结合下一次使用位置、包大小和执行频率比较溢出风险。 |

### `third_party/hcu/backend/layout_opt/models/control/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/models/control/__init__.py) | 新增 | 定义控制流差分模型包，保存不完整控制信息下仍可比较的执行和资源事实。 |
| [`active_groups.py`](../../third_party/hcu/backend/layout_opt/models/control/active_groups.py) | 新增 | 将同一个动态掩码投影到两边的向量包组，分别对前缀、后缀和稀疏激活计算活跃组数及差值。 |
| [`active_path_cost.py`](../../third_party/hcu/backend/layout_opt/models/control/active_path_cost.py) | 新增 | 把已经证明可达的源路径和每次访问的有符号服务价差绑定，生成并复核路径收益证明。 |
| [`addressing.py`](../../third_party/hcu/backend/layout_opt/models/control/addressing.py) | 新增 | 按 SSA 操作数、程序结构和常量配对逻辑访存，保留实际分包与地址计算的物理差别。 |
| [`block_liveness.py`](../../third_party/hcu/backend/layout_opt/models/control/block_liveness.py) | 新增 | 核验前向 TTGIR 基本块边界的活跃值和原生压力区间，供跨块资源分析使用。 |
| [`cfg_resource_cost.py`](../../third_party/hcu/backend/layout_opt/models/control/cfg_resource_cost.py) | 新增 | 对照同源控制流的末端分支，在未知 CTA 分支比例时分别约束各条路径的资源供给。 |
| [`collective_difference.py`](../../third_party/hcu/backend/layout_opt/models/control/collective_difference.py) | 新增 | 对齐条件执行的归约和逐元素运算，计算每侧真实资源用量及其差分。 |
| [`conversion_difference.py`](../../third_party/hcu/backend/layout_opt/models/control/conversion_difference.py) | 新增 | 在共同访次上配对实际保留的 Layout 交换，按转换路由和区域给出价差，单独保留分配不确定性。 |
| [`default_source_cost.py`](../../third_party/hcu/backend/layout_opt/models/control/default_source_cost.py) | 新增 | 依据冻结的源程序访次约束，独立估算普通 TTGIR 各区域的服务量，处理矩阵控制、访存和驻留限制。 |
| [`grid_completion.py`](../../third_party/hcu/backend/layout_opt/models/control/grid_completion.py) | 新增 | 将区域工作扩展到整个 grid，把每 CU 驻留、完整批、尾批及共享访存需求换算为配对完成时间场景。 |
| [`lane_windows.py`](../../third_party/hcu/backend/layout_opt/models/control/lane_windows.py) | 新增 | 从连续地址、步长与有效 lane 窗口推出局部请求界，利用前缀和行边界收紧分段差异。 |
| [`launch_distribution.py`](../../third_party/hcu/backend/layout_opt/models/control/launch_distribution.py) | 新增 | 结合启动参数推导两个布局共同的分支分布，对可同时活跃的 CTA 数和分区负载求界。 |
| [`local_difference.py`](../../third_party/hcu/backend/layout_opt/models/control/local_difference.py) | 新增 | 先按源控制结构对齐局部区域，在整核价格缺失时继续比较已覆盖的访存、向量和控制差分。 |
| [`matrix_supply.py`](../../third_party/hcu/backend/layout_opt/models/control/matrix_supply.py) | 新增 | 对齐矩阵区域，核算 MMAC 发射轮数、寄存器限制与标量供给，检查候选是否改变矩阵瓶颈。 |
| [`memory_bounds.py`](../../third_party/hcu/backend/layout_opt/models/control/memory_bounds.py) | 新增 | 在掩码或地址未知时为单次访问建立逻辑工作量、请求包组和分段数上下界，同时保留配对约束。 |
| [`packet_partition.py`](../../third_party/hcu/backend/layout_opt/models/control/packet_partition.py) | 新增 | 为匹配的 Wave64 Buffer 操作构造逻辑包单元，判断两个物理分包方案之间是否存在覆盖关系。 |
| [`paired_margin.py`](../../third_party/hcu/backend/layout_opt/models/control/paired_margin.py) | 新增 | 对可能无上界的共享访次求保守服务余量，检查是否能在整个可达区间判定收益方向。 |
| [`reduction_service.py`](../../third_party/hcu/backend/layout_opt/models/control/reduction_service.py) | 新增 | 从普通 TTGIR 的物理工作记录提取 CTA 内归约、共享内存和同步成本，配对比较对应区域。 |
| [`scoped_estimate.py`](../../third_party/hcu/backend/layout_opt/models/control/scoped_estimate.py) | 新增 | 在已核验的逻辑控制树上，按每次访问的指令数、包组与 LDS 工作量计价并组合局部范围。 |
| [`segment_geometry.py`](../../third_party/hcu/backend/layout_opt/models/control/segment_geometry.py) | 新增 | 根据 blocked 编码、地址余数和分组方式推导单 CTA 的包分区，收紧分段数量及其差值。 |
| [`shared_loop_cost.py`](../../third_party/hcu/backend/layout_opt/models/control/shared_loop_cost.py) | 新增 | 在共同结构化循环树上递推有符号服务价差，传播访次窗口并判断未改动区域能否抵消。 |
| [`width_service.py`](../../third_party/hcu/backend/layout_opt/models/control/width_service.py) | 新增 | 比较逻辑工作一致的较窄布局，覆盖分包、关键路径、计算暴露和容量变化对服务时间的影响。 |
| [`width_slots.py`](../../third_party/hcu/backend/layout_opt/models/control/width_slots.py) | 新增 | 去掉布局表示后按 SSA 表达式匹配逻辑位置，识别物理路径复制、模运算及归约对应关系。 |

### `third_party/hcu/backend/layout_opt/models/exchange/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/models/exchange/__init__.py) | 新增 | 声明布局交换模型包，处理寄存器、LDS、同步与集体操作带来的服务成本。 |
| [`exchange_cost.py`](../../third_party/hcu/backend/layout_opt/models/exchange/exchange_cost.py) | 新增 | 统一比较相同宽度下不同编码的交换成本，核对访问条件、存储归属、分配与路径证据。 |
| [`gather_difference.py`](../../third_party/hcu/backend/layout_opt/models/exchange/gather_difference.py) | 新增 | 对闭合的 wave 内固定 gather 提取坐标和 lane 关系，比较新旧路径的搬运和访问差异。 |
| [`lds_versions.py`](../../third_party/hcu/backend/layout_opt/models/exchange/lds_versions.py) | 新增 | 建立显式 LDS 版本图，分辨物理地址与写后读依赖，试算不同局部共享内存版本的代价。 |
| [`local_reduction.py`](../../third_party/hcu/backend/layout_opt/models/exchange/local_reduction.py) | 新增 | 核验已选宽度下是否真正消除了跨 wave 归约，再比较剩余归约和交换服务。 |
| [`loop_exchange.py`](../../third_party/hcu/backend/layout_opt/models/exchange/loop_exchange.py) | 新增 | 比较循环中重复的跨 wave 交换与 wave 内归约，纳入执行频率、同步单价和驻留条件。 |
| [`register_reduction.py`](../../third_party/hcu/backend/layout_opt/models/exchange/register_reduction.py) | 新增 | 为完全寄存器内的归约计算附加收益，限定可采用的范围，并在后端再次核对。 |
| [`scan_cost.py`](../../third_party/hcu/backend/layout_opt/models/exchange/scan_cost.py) | 新增 | 根据原生识别到的 FP32 blocked scan 实现统计操作数并查询对应扫描价格。 |
| [`scan_difference.py`](../../third_party/hcu/backend/layout_opt/models/exchange/scan_difference.py) | 新增 | 在单个集体操作块中对齐逻辑顺序、搬运和合并操作，给出扫描或归约的有符号工作量差。 |
| [`scan_order.py`](../../third_party/hcu/backend/layout_opt/models/exchange/scan_order.py) | 新增 | 为同宽度且已获准入的布局提取普通 TTGIR 的扫描开销，供同类方案再比较。 |
| [`shared_operand.py`](../../third_party/hcu/backend/layout_opt/models/exchange/shared_operand.py) | 新增 | 固定总 warp 数，枚举某个矩阵操作数的共享内存 swizzle，验证来源后按价格缩小候选范围。 |
| [`sync.py`](../../third_party/hcu/backend/layout_opt/models/exchange/sync.py) | 新增 | 从归约语义、入口条件和同步位置提取物理价格场景的关联证据，让配对两边共享适用条件。 |
| [`transport_difference.py`](../../third_party/hcu/backend/layout_opt/models/exchange/transport_difference.py) | 新增 | 对冻结的 Normal 布局按每次调用和搬运类型比较工作量差异，保留各类型独立计数。 |
| [`transport_estimate.py`](../../third_party/hcu/backend/layout_opt/models/exchange/transport_estimate.py) | 新增 | 根据候选中实际保留的布局转换，分别估算 LDS 阶段、wave shuffle 和局部传输的场景代价。 |

### `third_party/hcu/backend/layout_opt/models/matrix/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/models/matrix/__init__.py) | 新增 | 定义矩阵计价包，组织矩阵工作几何、转换、压力与发射供给的比较逻辑。 |
| [`axis_cost.py`](../../third_party/hcu/backend/layout_opt/models/matrix/axis_cost.py) | 新增 | 计算单个 dot 沿不同轴划分后增加或减少的 LDS 服务，核对首先活跃的访次和附带逐元素工作。 |
| [`conversion.py`](../../third_party/hcu/backend/layout_opt/models/matrix/conversion.py) | 新增 | 为软件实现的 FP8 类型转换计价，核对逻辑访问、操作数路径、同步边界及与矩阵供给的关系。 |
| [`cost.py`](../../third_party/hcu/backend/layout_opt/models/matrix/cost.py) | 新增 | 在矩阵程序缺少整核报价时，固定参考布局，配对控制结构与 dot 模板，按区域工作界限保守比较。 |
| [`mmac_fallback.py`](../../third_party/hcu/backend/layout_opt/models/matrix/mmac_fallback.py) | 新增 | 从只读投影中识别可以减少的 MMAC 副本，检查向量工作和供给路径后提出回退方案。 |
| [`mmac_issue_supply.py`](../../third_party/hcu/backend/layout_opt/models/matrix/mmac_issue_supply.py) | 新增 | 复核 MMAC 配对两边是否满足共同的发射能力假设，防止只用指令数判断矩阵收益。 |
| [`mmac_ranking.py`](../../third_party/hcu/backend/layout_opt/models/matrix/mmac_ranking.py) | 新增 | 对冻结候选池使用同一套已测 MMAC 服务窗口重新排名，按物理身份对应比较结果。 |

### `third_party/hcu/backend/layout_opt/models/memory/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/models/memory/__init__.py) | 新增 | 定义访存模型包，组织逻辑访问、物理分包、返回、分段和区域计价。 |
| [`batch_return.py`](../../third_party/hcu/backend/layout_opt/models/memory/batch_return.py) | 新增 | 将一整批 wave 请求的返回类别与原生价格清单对应，检查是否有缺失或错误覆盖。 |
| [`dual_paged_geometry.py`](../../third_party/hcu/backend/layout_opt/models/memory/dual_paged_geometry.py) | 新增 | 提取双路分页搬运区域的 SSA 来源与物理几何签名，判断能否匹配同一校准点。 |
| [`dual_recurrence_geometry.py`](../../third_party/hcu/backend/layout_opt/models/memory/dual_recurrence_geometry.py) | 新增 | 为双递推访问建立物理端点，匹配仿射访存和 SSA 关系，分离已覆盖区域与剩余索引读取。 |
| [`full_packet_resources.py`](../../third_party/hcu/backend/layout_opt/models/memory/full_packet_resources.py) | 新增 | 从已证明全活跃的 Buffer 包中恢复相对地址、偏移及各相位的分段工作量，供资源比较使用。 |
| [`gather_cost.py`](../../third_party/hcu/backend/layout_opt/models/memory/gather_cost.py) | 新增 | 在三种折叠假设下给 wave 内 gather 估价，保留同一份真实物理操作清单。 |
| [`grouped_read_geometry.py`](../../third_party/hcu/backend/layout_opt/models/memory/grouped_read_geometry.py) | 新增 | 识别分组短读和两次交换的布局关系，依据线性地址与数据归属生成校准查询键。 |
| [`operand_cost.py`](../../third_party/hcu/backend/layout_opt/models/memory/operand_cost.py) | 新增 | 估算无法被其他工作隐藏的 LDS 操作数读取时间，同时检查地址运算和 VALU 重叠。 |
| [`paired_service.py`](../../third_party/hcu/backend/layout_opt/models/memory/paired_service.py) | 新增 | 将改变的服务工作与已核对的调度轨迹绑定，在同一 Normal 布局对上推导局部暴露时间界限。 |
| [`region_memory.py`](../../third_party/hcu/backend/layout_opt/models/memory/region_memory.py) | 新增 | 按区域的一次调用汇总普通 TTGIR 访存量，保留 grid 和循环放大之前的基础工作清单。 |
| [`replicated_reads.py`](../../third_party/hcu/backend/layout_opt/models/memory/replicated_reads.py) | 新增 | 分支频率未知时，分别计算有条件的重复读取布局的工作量范围，比较是否仍有保证收益。 |
| [`resident_bounds.py`](../../third_party/hcu/backend/layout_opt/models/memory/resident_bounds.py) | 新增 | 在固定 grid 和已核对轨迹上检查 CTA 归属、驻留、LDS 分配、尾批与交换依赖。 |
| [`row_cost.py`](../../third_party/hcu/backend/layout_opt/models/memory/row_cost.py) | 新增 | 根据确定的循环访次，为局部行交换和重复读写查询费率并比较累计工作量。 |
| [`visit_service.py`](../../third_party/hcu/backend/layout_opt/models/memory/visit_service.py) | 新增 | 将每次 CTA 区域访问的活跃包组、分段请求和字节工作换算成全局访存服务时间及区间。 |
| [`workload_bounds.py`](../../third_party/hcu/backend/layout_opt/models/memory/workload_bounds.py) | 新增 | 在已有插值样本支持的范围内，给整批访存工作建立条件上下界，越界时保留缺口。 |


## 07 价格与校准

### `third_party/hcu/backend/layout_opt/calibration/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/calibration/__init__.py) | 新增 | 声明独立校准数据与价格查询包，划分各类价格适用的工作范围。 |
| [`dual_paged_price_data.py`](../../third_party/hcu/backend/layout_opt/calibration/dual_paged_price_data.py) | 新增 | 保存分页双路搬运的独立设备校准端点，为对应几何模型提供测量依据。 |
| [`dual_recurrence_price_data.py`](../../third_party/hcu/backend/layout_opt/calibration/dual_recurrence_price_data.py) | 新增 | 保存双递推区域与标量地址计算的服务时间样本，供递推差分查询。 |
| [`grouped_read_price_data.py`](../../third_party/hcu/backend/layout_opt/calibration/grouped_read_price_data.py) | 新增 | 保存分组 BF16 读取的独立微基准中位数，按已覆盖的访问形态提供价格。 |
| [`linked_matrix_price_data.py`](../../third_party/hcu/backend/layout_opt/calibration/linked_matrix_price_data.py) | 新增 | 保存彼此依赖的矩阵阶段在普通 TTGIR 下的独立实测服务价格。 |
| [`nominal_scan.py`](../../third_party/hcu/backend/layout_opt/calibration/nominal_scan.py) | 新增 | 将独立测得的扫描服务时间与剩余资源需求合成，修正原先无法展开的扫描部分。 |
| [`paired_operand_service.py`](../../third_party/hcu/backend/layout_opt/calibration/paired_operand_service.py) | 新增 | 校验成对矩阵操作数的几何、深度和依赖签名，在匹配的校准端点间建立可比较的价格。 |
| [`physical_tariffs.py`](../../third_party/hcu/backend/layout_opt/calibration/physical_tariffs.py) | 新增 | 为已验证的普通 TTGIR 查询矩阵和 LDS 单价，检查地址基准、突发访问范围和价表缓存身份。 |
| [`sector_services.py`](../../third_party/hcu/backend/layout_opt/calibration/sector_services.py) | 新增 | 以同一组 Buffer 服务样本评价固定分块的访存投影，检查覆盖范围后再比较分条布局。 |

### `third_party/hcu/backend/layout_prices/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`PRICE.json`](../../third_party/hcu/backend/layout_prices/PRICE.json) | 新增 | 保存 gfx936 满 wave Buffer 读取的独立发射间隔，单位为纳秒，同时记录源数据摘要。 |
| [`PROFILE.json`](../../third_party/hcu/backend/layout_prices/PROFILE.json) | 新增 | 基础服务配置，描述设备资源、Buffer 并发、全局请求队列、布局交换与 CTA 周转限制等共同参数。 |
| [`accepted-matrix-lds.json`](../../third_party/hcu/backend/layout_prices/accepted-matrix-lds.json) | 新增 | 记录获准使用的矩阵 LDS 单价、名义与保守取值、逐键来源及所绑定配置的身份。 |
| [`gfx936_joint_calibration_v1.json`](../../third_party/hcu/backend/layout_prices/gfx936_joint_calibration_v1.json) | 新增 | 第一版联合校准目录，绑定指令语义价格、单位、适用域和编译器环境，作为后续组合的基准。 |
| [`gfx936_joint_calibration_v2.json`](../../third_party/hcu/backend/layout_prices/gfx936_joint_calibration_v2.json) | 新增 | 第二版联合校准组合，引用第一版目录和独立补充档案，记录适用设备与摘要校验条件。 |
| [`gfx936_lds8_bursts.json`](../../third_party/hcu/backend/layout_prices/gfx936_lds8_bursts.json) | 新增 | 保存 Wave64 在 LDS 8 字节访问下的分批排空费率，以及校准时的 grid 与驻留条件。 |
| [`gfx936_oob_exact_calibration_v1.json`](../../third_party/hcu/backend/layout_prices/gfx936_oob_exact_calibration_v1.json) | 新增 | 收录全部 lane 越界读取时独立测得的精确价格，限定可用的启动、相位和宽度条件。 |
| [`gfx936_paired_operand_service.json`](../../third_party/hcu/backend/layout_prices/gfx936_paired_operand_service.json) | 新增 | 保存成对矩阵操作数的独立区域测量、有效行数和访次对，按每个 grid 迭代的增量纳秒计价。 |
| [`median-batch-drain.json`](../../third_party/hcu/backend/layout_prices/median-batch-drain.json) | 新增 | 用中位费率与分批排空假设描述资源服务，供检查不同布局在同步退场条件下的完成时间。 |
| [`median-uniform-progress.json`](../../third_party/hcu/backend/layout_prices/median-uniform-progress.json) | 新增 | 用中位费率与均匀推进假设组织服务配置，与同档分批排空结果构成对照。 |
| [`nominal-scan-prices.json`](../../third_party/hcu/backend/layout_prices/nominal-scan-prices.json) | 新增 | 提供正向 i32 加法扫描的独立服务价格，并记录来源及设备回执摘要。 |
| [`nominal.json`](../../third_party/hcu/backend/layout_prices/nominal.json) | 新增 | 名义服务配置。集中绑定计算、访存、交换、扫描、并发与调度参数，用作统一定价基准之一。 |
| [`p90-batch-drain.json`](../../third_party/hcu/backend/layout_prices/p90-batch-drain.json) | 新增 | 用第 90 百分位费率与分批排空假设描述服务，检查较慢服务场景下的布局表现。 |
| [`p90-uniform-progress.json`](../../third_party/hcu/backend/layout_prices/p90-uniform-progress.json) | 新增 | 用第 90 百分位费率与均匀推进假设描述服务，和其他费率及推进模式交叉核对。 |
| [`scoped-issue.json`](../../third_party/hcu/backend/layout_prices/scoped-issue.json) | 新增 | 保存局部比较用的 MMAC、屏障、shuffle、全局请求包及 LDS 服务单价和配置摘要。 |


## 08 完成时间调度

### `third_party/hcu/backend/layout_opt/scheduling/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/scheduling/__init__.py) | 新增 | 声明服务调度包，承载 wave 工作、等待、资源供给和重叠模型。 |
| [`calendar_trace.py`](../../third_party/hcu/backend/layout_opt/scheduling/calendar_trace.py) | 新增 | 将展开的事件日历与冻结的标量计价回执逐项对账，检查交换模板和事件来源。 |
| [`capacity_reuse.py`](../../third_party/hcu/backend/layout_opt/scheduling/capacity_reuse.py) | 新增 | 识别只在未使用的 LDS 价格上有差异的配置，为等价场景复用完整调度和相应的统计记录。 |
| [`consumer_wait.py`](../../third_party/hcu/backend/layout_opt/scheduling/consumer_wait.py) | 新增 | 定位已报价操作的首次消费者，检查就绪窗口、区域等待和未闭合的依赖，构造等待敏感性端点。 |
| [`evaluator.py`](../../third_party/hcu/backend/layout_opt/scheduling/evaluator.py) | 新增 | 实现在线求值与冻结池回放共用的事件调度目标，组织定价、原生评分、资源回退和对照复核。 |
| [`exposed_wait.py`](../../third_party/hcu/backend/layout_opt/scheduling/exposed_wait.py) | 新增 | 沿依赖链计算发射分区上无法隐藏的等待，估算不同布局损失的重叠时间。 |
| [`issue_envelope.py`](../../third_party/hcu/backend/layout_opt/scheduling/issue_envelope.py) | 新增 | 用共同的 VMEM 发射间隔和访存流量构造敏感性曲线，求整个可用区间内的最小加速比。 |
| [`issue_supply.py`](../../third_party/hcu/backend/layout_opt/scheduling/issue_supply.py) | 新增 | 把独立校准的发射能力与驻留场景用于早期布局比较，并为普通布局整理可核验的资源供给。 |
| [`matrix_pipeline.py`](../../third_party/hcu/backend/layout_opt/scheduling/matrix_pipeline.py) | 新增 | 跟踪矩阵操作数从读取到 dot 消费的路径，比较供给、矩阵发射、请求以及可重叠部分。 |
| [`ordinary_reference.py`](../../third_party/hcu/backend/layout_opt/scheduling/ordinary_reference.py) | 新增 | 当编译器默认后缀发生变化时，用当前验证过的普通候选重新定价默认参考并检查绑定关系。 |
| [`ordinary_service.py`](../../third_party/hcu/backend/layout_opt/scheduling/ordinary_service.py) | 新增 | 从调度轨迹恢复区域与访次的价格归属，验证哪些串行公共部分可以在两侧精确抵消。 |
| [`phase_basis.py`](../../third_party/hcu/backend/layout_opt/scheduling/phase_basis.py) | 新增 | 对校验过的配置做规范化，识别仅相位假设不同、其余价格和查询域相同的场景。 |
| [`request_queue.py`](../../third_party/hcu/backend/layout_opt/scheduling/request_queue.py) | 新增 | 从原生图中提取已经计价的全局访存请求，封存并配对返回队列信息，供完成时间差检查。 |
| [`rotating_service.py`](../../third_party/hcu/backend/layout_opt/scheduling/rotating_service.py) | 新增 | 在有独立就绪 wave 的条件下估算轮转供给服务，生成和复核布局对的报价。 |
| [`row_overlap.py`](../../third_party/hcu/backend/layout_opt/scheduling/row_overlap.py) | 新增 | 为新增的行级 LDS 访问建立 CTA 内重叠阶段，把阶段间发射限制补入比较。 |
| [`service_coverage.py`](../../third_party/hcu/backend/layout_opt/scheduling/service_coverage.py) | 新增 | 在已对账的原生轨迹上标记可确认的静态包与服务覆盖，避免把部分覆盖外推到整个区域。 |
| [`shared_windows.py`](../../third_party/hcu/backend/layout_opt/scheduling/shared_windows.py) | 新增 | 提供 gfx936 单个 Wave64 的同步 LDS 读写窗口费率，用于共享布局方案的时间比较。 |
| [`wave_dependency.py`](../../third_party/hcu/backend/layout_opt/scheduling/wave_dependency.py) | 新增 | 从早期 TTGIR 抽取 wave 指令与依赖，在给定顺序和资源条件下模拟发射，比较依赖及集体操作归属。 |


## 09 统一决策

### `third_party/hcu/backend/layout_opt/policy/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/policy/__init__.py) | 新增 | 声明策略包，组织固定参考比较、证据准入、候选排序和有序回退。 |
| [`admission.py`](../../third_party/hcu/backend/layout_opt/policy/admission.py) | 新增 | 定义候选本地的成本与部署顺序，检查哪些资源约束允许继续做矩阵、共享交换或循环细化。 |
| [`authority.py`](../../third_party/hcu/backend/layout_opt/policy/authority.py) | 新增 | 规定每类证据能证明的范围，检查何时必须补齐服务比较，以及何时物理限制不能被条件估计解除。 |
| [`calibrations.py`](../../third_party/hcu/backend/layout_opt/policy/calibrations.py) | 新增 | 以固定参考为基准，校验独立测量的阶段价和递推条件，将报价转成相对比较结果。 |
| [`collection.py`](../../third_party/hcu/backend/layout_opt/policy/collection.py) | 新增 | 在同一冻结池上收集已登记的模型输出、控制访次和配对报价，避免不同入口反复提取。 |
| [`collective_fallback.py`](../../third_party/hcu/backend/layout_opt/policy/collective_fallback.py) | 新增 | 在集体操作或 LDS 价格不完整时检查回退条件，考虑寄存器驻留、共享访问和估算访次。 |
| [`completion_delta.py`](../../third_party/hcu/backend/layout_opt/policy/completion_delta.py) | 新增 | 将已调度的参考与候选换算为完成时间差，分别核对事件日历和资源供给端点，形成可审查结论。 |
| [`completion_review.py`](../../third_party/hcu/backend/layout_opt/policy/completion_review.py) | 新增 | 检查已声称的收益是否覆盖实际改动的工作，识别资源反向变化、成本交换和漏掉的端点。 |
| [`coupled_width.py`](../../third_party/hcu/backend/layout_opt/policy/coupled_width.py) | 新增 | 在同一普通程序上联立两种宽度的服务证据，生成并复核依赖共同向量约束的条件报价。 |
| [`decision.py`](../../third_party/hcu/backend/layout_opt/policy/decision.py) | 新增 | 统一终裁入口。绑定同一参考和候选，审查日历、区域差分、相对证据和反证，形成可部署队列并核验许可。 |
| [`dispatch.py`](../../third_party/hcu/backend/layout_opt/policy/dispatch.py) | 新增 | 将已获准方案转换成部署尝试，调度二次比较和有序回退，限制专项补价进入的条件。 |
| [`eligibility.py`](../../third_party/hcu/backend/layout_opt/policy/eligibility.py) | 新增 | 判断当前策略下事件价格和布局配对是否适用，审计哪些宽度可参与比较和裁剪。 |
| [`guards.py`](../../third_party/hcu/backend/layout_opt/policy/guards.py) | 新增 | 把历史 R17 的分段请求、集体操作和 MMAC 等保护逻辑转换成相对固定参考的条件证据。 |
| [`integration.py`](../../third_party/hcu/backend/layout_opt/policy/integration.py) | 新增 | 在进入风险审查和后端尝试前，合并已绑定的局部服务、启动约束和保护条件。 |
| [`joint_evidence.py`](../../third_party/hcu/backend/layout_opt/policy/joint_evidence.py) | 新增 | 综合配对方向、服务覆盖与敏感性，核对驻留、包组暴露、发射轮次及存储端点。 |
| [`lane_locality.py`](../../third_party/hcu/backend/layout_opt/policy/lane_locality.py) | 新增 | 在固定宽度下比较归约涉及的 lane 距离和 shuffle 步数，用于同价或缺价的局部归约方案。 |
| [`nonmatrix_width.py`](../../third_party/hcu/backend/layout_opt/policy/nonmatrix_width.py) | 新增 | 对非矩阵普通布局逐项复核宽度变化，检查写回、集体操作、转换、分配及服务差分。 |
| [`paired_service.py`](../../third_party/hcu/backend/layout_opt/policy/paired_service.py) | 新增 | 比对两侧事件日历与资源适用范围，记录局部服务方向和获准之后仍需核查的条件。 |
| [`portfolio.py`](../../third_party/hcu/backend/layout_opt/policy/portfolio.py) | 新增 | 确定冻结池内哪些候选仍存在缺口，只向可补充的部分分发额外估算任务。 |
| [`qualification.py`](../../third_party/hcu/backend/layout_opt/policy/qualification.py) | 新增 | 给证据分类并核对服务责任范围，检查改变的访存、交换与工作量是否有对应的时间依据。 |
| [`resident_wave_pair.py`](../../third_party/hcu/backend/layout_opt/policy/resident_wave_pair.py) | 新增 | 只读比较每个发射分区驻留一个或两个 wave 的早期布局，核查共同几何和未改动的服务。 |
| [`resource_review.py`](../../third_party/hcu/backend/layout_opt/policy/resource_review.py) | 新增 | 把条件性资源风险绑定回发出该风险的 Normal 布局对，集中复核矩阵供给和搬运覆盖。 |
| [`risk.py`](../../third_party/hcu/backend/layout_opt/policy/risk.py) | 新增 | 对已排名的候选队列执行反转、服务覆盖及重叠冲突检查，筛除无法承受已知风险的方案。 |
| [`sector_search.py`](../../third_party/hcu/backend/layout_opt/policy/sector_search.py) | 新增 | 针对 Wave64 跨步读取生成分段探测，核对普通读取的 Buffer 映射与地址几何后排序。 |
| [`specialists.py`](../../third_party/hcu/backend/layout_opt/policy/specialists.py) | 新增 | 将仅适用于未覆盖部分的专项模型包装成冻结候选提案，交由上层决定是否执行。 |
| [`supplement.py`](../../third_party/hcu/backend/layout_opt/policy/supplement.py) | 新增 | 在常规证据不足时尝试补充分区、集体操作、传输和较窄布局的条件性比较，同时核查反向日历。 |
| [`width.py`](../../third_party/hcu/backend/layout_opt/policy/width.py) | 新增 | 组织跨宽度回退次序，再对同宽度内满足条件的方案做细化，输出后端尝试队列。 |
| [`width_cost.py`](../../third_party/hcu/backend/layout_opt/policy/width_cost.py) | 新增 | 比较各宽度的 T0 普通布局，核算独立服务、矩阵收益、发射变化和放宽宽度的成本。 |
| [`width_preselection.py`](../../third_party/hcu/backend/layout_opt/policy/width_preselection.py) | 新增 | 根据普通布局的名义时间检查是否存在清晰的跨宽度赢家，据此决定能否预先收窄搜索范围。 |
| [`window_evidence.py`](../../third_party/hcu/backend/layout_opt/policy/window_evidence.py) | 新增 | 从 v2 事件日历中恢复驻留窗口的共同工作，比较布局对各自的窗口服务优势。 |


## 10 诊断与工具

### `third_party/hcu/backend/layout_opt/diagnostics/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/layout_opt/diagnostics/__init__.py) | 新增 | 组织选型完成后的分析器和离线回执读取器，隔离诊断对编译路径的影响。 |
| [`decision_trace.py`](../../third_party/hcu/backend/layout_opt/diagnostics/decision_trace.py) | 新增 | 直接从已经生成的证据还原终裁过程，展示各候选的通过、拒绝、落选与部署结果。 |
| [`evidence.py`](../../third_party/hcu/backend/layout_opt/diagnostics/evidence.py) | 新增 | 从已结束的搜索中按候选读取证据，找出不同信号之间的分歧，支持离线命令行检查。 |
| [`late_matrix.py`](../../third_party/hcu/backend/layout_opt/diagnostics/late_matrix.py) | 新增 | 从晚阶段搬运分析副本中提取矩阵工作清单，标出 dot 操作和未能确定的项目。 |
| [`late_service.py`](../../third_party/hcu/backend/layout_opt/diagnostics/late_service.py) | 新增 | 按需生成晚阶段 TTGIR 向量服务明细，把诊断结果写至独立文件，避免改变正式编译元数据。 |
| [`path_cost_breakdown.py`](../../third_party/hcu/backend/layout_opt/diagnostics/path_cost_breakdown.py) | 新增 | 将已计价的配对访次按区域和阶段拆开，供检查哪条控制路径贡献了时间差。 |
| [`pricing.py`](../../third_party/hcu/backend/layout_opt/diagnostics/pricing.py) | 新增 | 枚举已验证投影上的服务查询和命中类型，将价格覆盖记录附到诊断输出。 |
| [`semantic_probes.py`](../../third_party/hcu/backend/layout_opt/diagnostics/semantic_probes.py) | 新增 | 试算局部语义工作量的代理价，便于判断哪些缺口值得补价。结果仅作观察。 |
| [`shadow.py`](../../third_party/hcu/backend/layout_opt/diagnostics/shadow.py) | 新增 | 在选型结束后执行可选的旁路分析，保留正式选择用于对照。 |
| [`summary.py`](../../third_party/hcu/backend/layout_opt/diagnostics/summary.py) | 新增 | 将归档候选、程序身份和最终决策记录整理成可读的摘要，供命令行入口调用。 |

### `third_party/hcu/tools/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`layout_opt_input_audit.py`](../../third_party/hcu/tools/layout_opt_input_audit.py) | 新增 | 离线核验已冻结的启动参数与输入约束，检查上层传入的上下文是否满足布局分析要求。 |
| [`layout_opt_smoke.py`](../../third_party/hcu/tools/layout_opt_smoke.py) | 新增 | 通过公开 Triton JIT 入口执行小型带尾块的 HCU 样例，检查结果、缓存、元数据以及探测程序缺失时的回退。 |


## 11 原生探针和绑定

### `third_party/hcu/bin/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`CMakeLists.txt`](../../third_party/hcu/bin/CMakeLists.txt) | 修改 | 定义独立布局分析器、服务调度器和端口探测工具的编译与链接，把探测程序随 Python 扩展一起安装。 |
| [`triton-layout-analytic.cpp`](../../third_party/hcu/bin/triton-layout-analytic.cpp) | 新增 | 提供原生布局分析命令行，读取 TTGIR，检查访存、执行展开、矩阵几何、资源及服务评分。 |
| [`triton-layout-schedule.cpp`](../../third_party/hcu/bin/triton-layout-schedule.cpp) | 新增 | 独立读取 JSON 服务图，运行资源调度，输出逐任务预留或摘要，适合脱离编译器核对调度。 |

### `third_party/hcu/bin/wave_probe/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`matrix_operand_candidates.h`](../../third_party/hcu/bin/wave_probe/matrix_operand_candidates.h) | 新增 | 为矩阵输入与结果写回枚举布局替代方案，同步改写相连 SSA 分量并核验可行性。 |
| [`mixed_rank2_layouts.h`](../../third_party/hcu/bin/wave_probe/mixed_rank2_layouts.h) | 新增 | 为二维混合端口构造并排序候选编码，约束分布和访问形态。 |
| [`port_probe.cpp`](../../third_party/hcu/bin/wave_probe/port_probe.cpp) | 新增 | 端口探测程序主入口，读取 TTGIR，枚举可调整端口及其代价，并执行选定布局的写回与复查。 |
| [`port_probe.h`](../../third_party/hcu/bin/wave_probe/port_probe.h) | 新增 | 定义原生端口清单、生产者与使用者之间的转换关系和探测输出，供 Python 生成器使用。 |
| [`rank2_layouts.h`](../../third_party/hcu/bin/wave_probe/rank2_layouts.h) | 新增 | 枚举满足条件的二维布局选项，并判断操作能否使用二维候选。 |
| [`rank_two_order.h`](../../third_party/hcu/bin/wave_probe/rank_two_order.h) | 新增 | 枚举二维张量可行的轴顺序，核查访问包映射和布局顺序的兼容性。 |
| [`unary_facts.h`](../../third_party/hcu/bin/wave_probe/unary_facts.h) | 新增 | 计算候选结点的独立工作量事实，供一元价格项和候选传播使用。 |

### `third_party/hcu/python/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`triton_hcu.cc`](../../third_party/hcu/python/triton_hcu.cc) | 修改 | Python 与原生 HCU 的绑定层。注册 pass 和分析函数，向布局搜索提供 TTGIR 事实提取、评分和资源检查。 |


## 12 原生分析和变换

### `third_party/hcu/include/Analysis/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`MatrixLayout.h`](../../third_party/hcu/include/Analysis/MatrixLayout.h) | 新增 | 声明连续矩阵乘识别、warp 轴划分、K 宽度及同步缓冲级数，让评分和矩阵 lowering 使用同一规则。 |
| [`MemoryAccess.h`](../../third_party/hcu/include/Analysis/MemoryAccess.h) | 新增 | 声明普通指针和 Buffer 访存的统一视图、地址匹配、连续度和向量宽度接口。 |

### `third_party/hcu/include/Dialect/TritonHCUGPU/IR/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`BufferLoadRegisterAlias.h`](../../third_party/hcu/include/Dialect/TritonHCUGPU/IR/BufferLoadRegisterAlias.h) | 新增 | 从线性布局和 Buffer 偏移判断寄存器槽是否引用同一份加载结果，为去重提供条件。 |

### `third_party/hcu/include/TritonHCUGPUTransforms/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`LayoutDPBridge.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutDPBridge.h) | 新增 | 声明 MLIR 编码属性与动态规划标签之间的双向转换。 |
| [`LayoutDPCore.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutDPCore.h) | 新增 | 定义布局图、单元、因子、价格表和求解器等原生动态规划数据结构。 |
| [`LayoutDPGraph.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutDPGraph.h) | 新增 | 声明从 MLIR 图生成布局决策图的入口及构图结果。 |
| [`LayoutDPJson.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutDPJson.h) | 新增 | 定义标签表、价格表和布局图的 JSON 读写与字段匹配接口。 |
| [`LayoutExecutionContext.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutExecutionContext.h) | 新增 | 定义程序启动时的标量绑定、执行权重和访次查询，区分未知、不可达和已知次数。 |
| [`LayoutTuning.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuning.h) | 新增 | 声明原生布局调优选项与模块级 tuneLayouts 调用入口。 |
| [`LayoutTuningAnalytic.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningAnalytic.h) | 新增 | 声明早期布局分析、访存观察、矩阵计划、操作数放置与执行汇总等原生接口。 |
| [`LayoutTuningAnalyticExecution.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.h) | 新增 | 定义执行实例和携带控制信息的展开入口，将一份操作模板与实际执行范围关联。 |
| [`LayoutTuningAnalyticProfile.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningAnalyticProfile.h) | 新增 | 声明硬件价格配置的严格读取和资源容量估算，校验字段、来源与计量单位。 |
| [`LayoutTuningAnalyticScore.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningAnalyticScore.h) | 新增 | 定义原生评分器、矩阵选项与服务需求接口，向上层返回评分和可选轨迹。 |
| [`LayoutTuningAnalyticTiming.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.h) | 新增 | 定义服务请求、任务、依赖图及调度接口，支持共享和重复 grid 的资源预留与需求证据。 |
| [`LayoutTuningBeforeBroadcast.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningBeforeBroadcast.h) | 新增 | 声明广播前重分布与软件类型转换组识别接口，减少广播后的重复计算。 |
| [`LayoutTuningCandidate.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningCandidate.h) | 新增 | 声明候选模型的读取、支持范围核验及预测接口，保留既有模型路径。 |
| [`LayoutTuningCastPlacement.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningCastPlacement.h) | 新增 | 声明将类型转换移到复制前的私有模块改写，返回变换前后的每线程转换计数。 |
| [`LayoutTuningCollective.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningCollective.h) | 新增 | 声明对集体操作共享内存执行计划的分析入口。 |
| [`LayoutTuningCollectiveSupply.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningCollectiveSupply.h) | 新增 | 识别集体操作轴、消费方和转换路由，提取核验归约供给所需的局部信息。 |
| [`LayoutTuningContext.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningContext.h) | 新增 | 定义候选工作负载、上下文特征及实验评分结构，保留缺失字段的未知状态。 |
| [`LayoutTuningCost.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningCost.h) | 新增 | 声明轴级成本、程序收费项、记忆化结果与访存模式、事务工作量查询接口。 |
| [`LayoutTuningDP.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningDP.h) | 新增 | 定义布局因子问题、候选和求解结果，以及可拆分的搜索窗口与调度接口。 |
| [`LayoutTuningDomain.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningDomain.h) | 新增 | 定义 blocked 布局候选域、提案特征和枚举条件。 |
| [`LayoutTuningFacts.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningFacts.h) | 新增 | 声明抽取当前布局的 gather、转换、归约和程序工作量等原生事实的接口。 |
| [`LayoutTuningIndex.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningIndex.h) | 新增 | 声明索引分析入口，用于提取地址表达式及其计算与映射开销。 |
| [`LayoutTuningJoint.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningJoint.h) | 新增 | 定义既有联合模型的数据、上下文适用性检查和预测接口。 |
| [`LayoutTuningLearned.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningLearned.h) | 新增 | 声明阶段绑定的旧学习评分器、线性参数及树修正结构，和当前统一服务定价分开。 |
| [`LayoutTuningMmacReplicaFacts.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningMmacReplicaFacts.h) | 新增 | 追溯 MMAC 操作数来源与消费者路径，枚举 wave 槽及广播副本，提取副本是否可省的证据。 |
| [`LayoutTuningMmacWindow.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningMmacWindow.h) | 新增 | 解析独立 MMAC 窗口价格并匹配可适用的矩阵执行范围。 |
| [`LayoutTuningNormalSync.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningNormalSync.h) | 新增 | 标记普通 TTGIR 中的同步位置，读回观察结果并收集和同步有关的整数条件。 |
| [`LayoutTuningOrdinal.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningOrdinal.h) | 新增 | 定义访存顺序特征、序数评分和部署数据，支持旧排序接口。 |
| [`LayoutTuningProjection.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningProjection.h) | 新增 | 定义布局评分投影与地址选项，声明在副本上添加地址处理和评分 pass 的入口。 |
| [`LayoutTuningReadyWindow.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningReadyWindow.h) | 新增 | 声明估算依赖链就绪窗口的分析入口。 |
| [`LayoutTuningReplicatedReads.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningReplicatedReads.h) | 新增 | 声明对重复读取的局部化重写，供投影或候选验证调用。 |
| [`LayoutTuningResources.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningResources.h) | 新增 | 声明资源分析和资源约束提取，覆盖活跃值、共享内存等。 |
| [`LayoutTuningSSA.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningSSA.h) | 新增 | 组织 SSA、资源、集体操作和传输闭包的观察接口，区分当前模块与额外投影。 |
| [`LayoutTuningServiceDemand.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningServiceDemand.h) | 新增 | 声明结构化矩阵窗口、提前返回路径和整张图的资源服务需求评分。 |
| [`LayoutTuningTransport.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningTransport.h) | 新增 | 定义布局转换搬运的频率、已证明的统一访次和按类型统计的 dot 访问清单接口。 |
| [`LayoutTuningTyped.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningTyped.h) | 新增 | 定义按数据类型、操作轴和语义分类的既有布局评分接口。 |
| [`LayoutTuningUnified.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningUnified.h) | 新增 | 声明统一特征名称、特征扩充和投影接口，供原生程序事实分析使用。 |
| [`LayoutTuningWaveExposure.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/LayoutTuningWaveExposure.h) | 新增 | 声明 wave 级暴露服务的数据和计算入口，用来估算无法被其他工作隐藏的部分。 |
| [`MfmaGroup.h`](../../third_party/hcu/include/TritonHCUGPUTransforms/MfmaGroup.h) | 修改 | 定义在目标不具备所需原生 FP8 能力时，OCP FP8 操作数何时借用 FP16 MFMA。 |
| [`Passes.td`](../../third_party/hcu/include/TritonHCUGPUTransforms/Passes.td) | 修改 | 注册 HCU 布局选择、分析、调度相关的 MLIR pass 及其命令行选项。 |

### `third_party/hcu/lib/Analysis/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`CMakeLists.txt`](../../third_party/hcu/lib/Analysis/CMakeLists.txt) | 修改 | 将 MatrixLayout 和 MemoryAccess 实现加入 HCU 分析库，声明相关 MLIR、HCU 和 TLE 依赖。 |
| [`MatrixLayout.cpp`](../../third_party/hcu/lib/Analysis/MatrixLayout.cpp) | 新增 | 实现链式 dot 识别、矩阵 warp 划分和操作数 K 宽度选择，为分析和矩阵转换提供一致结果。 |
| [`MemoryAccess.cpp`](../../third_party/hcu/lib/Analysis/MemoryAccess.cpp) | 新增 | 提取读写的根指针、偏移、掩码与载荷，计算连续度和可用的内存向量宽度。 |

### `third_party/hcu/lib/Dialect/TritonHCUGPU/IR/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`Dialect.cpp`](../../third_party/hcu/lib/Dialect/TritonHCUGPU/IR/Dialect.cpp) | 修改 | 调整 HCU 方言的规范化逻辑，让只读分析器能使用主机端索引运算，减少对 LLVM lowering 的依赖。 |

### `third_party/hcu/lib/TritonHCUGPUToLLVM/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`CMakeLists.txt`](../../third_party/hcu/lib/TritonHCUGPUToLLVM/CMakeLists.txt) | 修改 | 为 HCU 到 LLVM 的转换库链接共用分析模块，使 lowering 与计价共享分析依据。 |
| [`LoadStoreOpToLLVM.cpp`](../../third_party/hcu/lib/TritonHCUGPUToLLVM/LoadStoreOpToLLVM.cpp) | 修改 | 在原子读改写 lowering 中复用规范寄存器的返回值，避免重复副作用并补齐输出槽。 |
| [`Utility.cpp`](../../third_party/hcu/lib/TritonHCUGPUToLLVM/Utility.cpp) | 修改 | 将 Buffer 连续度以及普通和 Buffer 访存向量宽度的计算转交共用访存分析接口。 |
| [`Utility.h`](../../third_party/hcu/lib/TritonHCUGPUToLLVM/Utility.h) | 修改 | 将矩阵布局声明引入 lowering 工具头文件，供不同转换路径调用。 |

### `third_party/hcu/lib/TritonHCUGPUTransforms/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`AccelerateHCUMatmul.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/AccelerateHCUMatmul.cpp) | 修改 | 使用共享矩阵分析选择每个 tile 的 warp 划分和操作数 K 宽度，使矩阵变换与静态预测对应。 |
| [`CMakeLists.txt`](../../third_party/hcu/lib/TritonHCUGPUTransforms/CMakeLists.txt) | 修改 | 将布局分析、计价、调度与原生转换编入 HCU pass 库，并给投影代码声明生成头文件的构建顺序。 |
| [`CanonicalizePointers.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/CanonicalizePointers.cpp) | 修改 | 适配已带描述符基址的 Buffer 操作，物化标量根指针并保留逐 lane 偏移和掩码。 |
| [`ConvertToBufferOps.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/ConvertToBufferOps.cpp) | 修改 | 使用共用地址匹配与范围检查，将满足条件的指针访问转换为 Buffer 形式。 |
| [`LayoutDPBridge.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutDPBridge.cpp) | 新增 | 在动态规划标签、字段和 MLIR 编码属性之间进行转换，保留 CTA 布局。 |
| [`LayoutDPCore.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutDPCore.cpp) | 新增 | 执行原生布局图动态规划，计算状态、转移和转换费用，并恢复可行的布局分配。 |
| [`LayoutDPGraph.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutDPGraph.cpp) | 新增 | 将 IR 操作分类并合并为布局决定单元，建立生产者、消费者和共享转换之间的图关系。 |
| [`LayoutDPJson.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutDPJson.cpp) | 新增 | 实现价格表、布局标签、变量和动态规划图的 JSON 解析和序列化。 |
| [`LayoutExecutionContext.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutExecutionContext.cpp) | 新增 | 把启动参数绑定到标量表达式，校验重解释视图的存储和 ABI，计算可证明的循环访次与执行权重。 |
| [`LayoutTuning.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuning.cpp) | 新增 | 实现原生受限布局搜索，包括编码替换、候选检查、模型评分及选定布局的变换。 |
| [`LayoutTuningAnalytic.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningAnalytic.cpp) | 新增 | 协调早期 TTGIR 结构分析，提取分布、矩阵和执行特征，提供可选分析参数。 |
| [`LayoutTuningAnalyticAccess.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningAnalyticAccess.cpp) | 新增 | 推导 lane 地址、描述符范围、仿射偏移、掩码及循环访问场景，为访存分包与控制流判断提供事实。 |
| [`LayoutTuningAnalyticExecution.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.cpp) | 新增 | 按范围和控制条件展开执行实例，跟踪依赖、内存副作用和各场景的任务顺序。 |
| [`LayoutTuningAnalyticMmac.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningAnalyticMmac.cpp) | 新增 | 提取 MMAC 指令几何、分块、操作数布局、供给和寄存器压力，并评估不同矩阵放置方式。 |
| [`LayoutTuningAnalyticProfile.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningAnalyticProfile.cpp) | 新增 | 实现硬件配置读取、重复键检查、字段校验和每 CU 静态容量估算。 |
| [`LayoutTuningAnalyticResources.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningAnalyticResources.cpp) | 新增 | 提取循环基址、资源工作、活跃值及区域成本信息，为原生分析和回退提供资源依据。 |
| [`LayoutTuningAnalyticScore.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningAnalyticScore.cpp) | 新增 | 将价格配置与执行实例结合，汇集计算、访存、交换等服务并构造评分结果，衔接原生调度器。 |
| [`LayoutTuningAnalyticTiming.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.cpp) | 新增 | 实现服务事件日历，按前驱完成和资源可用时间寻找预留窗口，计算发射、占用、完成及重复批次需求。 |
| [`LayoutTuningBeforeBroadcast.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningBeforeBroadcast.cpp) | 新增 | 在可安全复制的情况下将计算移至广播前，识别广播引入的重复软件转换。 |
| [`LayoutTuningBufferLinear.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningBufferLinear.h) | 新增 | 在可用物理样本之间构建 Buffer 分段线性报价，校验波批、访问方向与工作量的适用范围。 |
| [`LayoutTuningBufferRowCalibration.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningBufferRowCalibration.h) | 新增 | 按行距、地址相位和 lane 排列查询独立校验过的行访问曲线，返回候选报价与校验信息。 |
| [`LayoutTuningBufferServiceDomain.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningBufferServiceDomain.h) | 新增 | 识别地址仿射复用、跨批读取与已付费批次的适用域，给实际计价提供边界。 |
| [`LayoutTuningCandidate.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningCandidate.cpp) | 新增 | 加载并校验既有候选预测模型，计算预测值并检查当前输入是否在支持范围内。 |
| [`LayoutTuningCastPlacement.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningCastPlacement.cpp) | 新增 | 在私有普通布局上将允许的类型转换移至复制前，统计变换影响并保留失败回退条件。 |
| [`LayoutTuningCollective.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningCollective.cpp) | 新增 | 分析归约等集体操作需要的 wave、阶段、线程和共享内存计划。 |
| [`LayoutTuningControlFlow.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningControlFlow.h) | 新增 | 使用原生整数分析推导分支可达性、循环访次范围及受控工作，保留无法确定的路径。 |
| [`LayoutTuningControlFlowAPI.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningControlFlowAPI.h) | 新增 | 为其他编译单元公开循环控制诊断接口，避免重复包含完整分析实现。 |
| [`LayoutTuningCost.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningCost.cpp) | 新增 | 汇总程序和轴级收费，计算访存事务及模式差异，支持既有成本接口。 |
| [`LayoutTuningDP.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningDP.cpp) | 新增 | 求解原生布局因子图，按依赖切分和安排有限大小的求解窗口。 |
| [`LayoutTuningDomain.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningDomain.cpp) | 新增 | 枚举合法的 blocked 布局，计算与参考方案的距离并筛除支配关系明确的提案。 |
| [`LayoutTuningFacts.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningFacts.cpp) | 新增 | 组合执行权重、访问几何、扫描、转换及归约事实，生成可核查的当前布局工作量记录。 |
| [`LayoutTuningIndex.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningIndex.cpp) | 新增 | 分析索引表达式、地址映射、共享内存 swizzle 与临时地址，记录索引类别和使用频率。 |
| [`LayoutTuningInstructionPricing.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningInstructionPricing.h) | 新增 | 识别具体类型指令的寄存器工作，按操作数、位宽、lane 来源和掩码确定服务量。 |
| [`LayoutTuningJoint.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningJoint.cpp) | 新增 | 实现既有联合模型的读取与适用性检查，核对上下文及输入特征后才计算预测值。 |
| [`LayoutTuningLaunchArgument.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningLaunchArgument.h) | 新增 | 判断隐式启动参数能否复用一次已知的标量等待，限制增量校准的可用范围。 |
| [`LayoutTuningLdsPhaseGeometry.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningLdsPhaseGeometry.h) | 新增 | 统计 LDS 相位中的相对地址、不同字和 bank 访问几何，保留重复 lane 请求与不同字计数的区别。 |
| [`LayoutTuningLearned.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningLearned.cpp) | 新增 | 读取历史学习模型并用给定布局事实计算分数，保留与统一分析模型分开的调用接口。 |
| [`LayoutTuningMmacDependency.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningMmacDependency.cpp) | 新增 | 沿操作数定义链和循环来源追踪 MMAC 依赖，分析加载、矩阵执行与下一轮操作的先后关系。 |
| [`LayoutTuningPass.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningPass.cpp) | 新增 | 注册并执行布局调优 pass，将 MLIR 参数转为调优配置，分发原生布局、程序成本或模型调优路径。 |
| [`LayoutTuningProjection.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningProjection.cpp) | 新增 | 在分析副本上执行必要的地址与布局转换，收集普通模块的 SSA、集体操作、资源和搬运证据。 |
| [`LayoutTuningReadyWindow.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningReadyWindow.cpp) | 新增 | 通过依赖表达式的组合、替换与重复展开推导就绪窗口及循环对等待的影响。 |
| [`LayoutTuningReductionLocal.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningReductionLocal.h) | 新增 | 验证本地归约的合并语义、XOR lane 分布和 shuffle 步骤，形成可用于局部报价的执行计划。 |
| [`LayoutTuningRegionPricing.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningRegionPricing.h) | 新增 | 为已识别的区域建立服务边界，识别寄存器拼接拆分、外部调用、除法特例及 dot 操作数区域。 |
| [`LayoutTuningReplicatedReads.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningReplicatedReads.cpp) | 新增 | 在满足生产者与编码条件时局部化重复读取，减少不同 lane 或 wave 的重复工作。 |
| [`LayoutTuningResources.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningResources.cpp) | 新增 | 分析值的活跃集合、峰值寄存器需求、转换临时空间和共享内存情形，输出资源约束。 |
| [`LayoutTuningSemanticLocalPricing.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningSemanticLocalPricing.h) | 新增 | 按操作、输入和输出的具体语义选择区域服务规则，限制复合操作和立即数特例复用普通价格。 |
| [`LayoutTuningServiceDemand.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningServiceDemand.cpp) | 新增 | 计算服务需求与资源路径成本，处理提前退出、矩阵阶段、访存分包及受约束的控制分支。 |
| [`LayoutTuningServiceEvidence.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningServiceEvidence.h) | 新增 | 为暂时无法定价的服务生成受限证据，标注访问、场景与上下文缺口，避免用零成本填充。 |
| [`LayoutTuningTransport.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningTransport.cpp) | 新增 | 提取访问频率、带类型的 dot 访次和保留的布局转换路径，按控制区域整理实际搬运量。 |
| [`LayoutTuningUnified.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningUnified.cpp) | 新增 | 将不同来源的操作、通信和路径信息整理为统一布局特征，供原生投影与旧评分路径读取。 |
| [`LayoutTuningWaveExposure.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningWaveExposure.cpp) | 新增 | 结合已证明的访次和寄存器分组推导 wave 的暴露工作量，反映可隐藏与不可隐藏的服务。 |
| [`LowerLoops.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/LowerLoops.cpp) | 修改 | 让链式 dot 的同步加载复用统一缓冲区数定义，区分异步拷贝。 |
| [`MlsStreamPipeline.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/MlsStreamPipeline.cpp) | 修改 | 在 MLS 流水线中通过共用函数给 Buffer 或其他操作加上循环执行谓词。 |
| [`MmacGroup.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/MmacGroup.cpp) | 修改 | 在 MMAC 指令分组时复用 OCP FP8 是否走 FP16 MFMA 的硬件判定。 |
| [`NiceTreeLayoutDP.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/NiceTreeLayoutDP.cpp) | 新增 | 实现基于树分解的布局动态规划 pass，构造状态并把求得的编码作用到模块。 |
| [`Pipeline.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/Pipeline.cpp) | 修改 | 按 Buffer 偏移张量的形状和编码构造谓词，对其余操作用通用掩码包装。 |
| [`PipelineUtility.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/PipelineUtility.h) | 修改 | 声明共用的谓词处理函数，并以链式 dot 的统一流水级数确定调度阶段。 |
| [`ScheduleLoops.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/ScheduleLoops.cpp) | 修改 | 在循环调度中核验链式 dot 的配置级数与共用模型一致。 |
| [`StreamPipeline.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/StreamPipeline.cpp) | 修改 | 在流式流水线中复用 Buffer 谓词与通用掩码包装，保持与 MLS 路径一致。 |

### `third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`BufferAddressing.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/BufferAddressing.h) | 新增 | 从地址基向量和规范写入者计算独立物理地址数量，减少对重复寄存器地址的重复统计。 |
| [`BufferGeometry.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/BufferGeometry.h) | 新增 | 推导 Buffer 工作的物理几何、地址相位、跨 CTA 平移和私有重访范围，形成价格查询条件。 |
| [`BufferPricing.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/BufferPricing.h) | 新增 | 组织 Buffer 精确价、行曲线与线性报价之间的选择，保存匹配结果和可用性。 |
| [`BufferServiceReport.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/BufferServiceReport.h) | 新增 | 输出 Buffer 地址及服务适用范围的诊断记录，便于解释价格命中或缺失。 |
| [`ExchangePlans.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/ExchangePlans.h) | 新增 | 将布局交换拆成读写、共享内存和寄存器阶段，计算优化传输路径与 LDS 几何。 |
| [`InstructionFacts.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/InstructionFacts.h) | 新增 | 识别指令实际 lowering、标量与向量寄存器类别和除数类型，限定精确价、范围价与指令族价的复用。 |
| [`MatrixPricing.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/MatrixPricing.cpp) | 新增 | 展开矩阵操作数准备、LDS 交换、读取和 MMAC 消费者依赖，计算各阶段服务与可重叠窗口。 |
| [`MatrixPricing.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/MatrixPricing.h) | 新增 | 声明矩阵暂存阶段、读取场景及 MMAC 消费者调度接口。 |
| [`MemoryPackets.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/MemoryPackets.h) | 新增 | 按 wave 和寄存器步骤组织内存访问包，验证生产者、输入寄存器和就绪条件。 |
| [`PriceInventory.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/PriceInventory.h) | 新增 | 收集本次评分使用的价格键、实例归属和命中信息，保留服务覆盖与缺价清单。 |
| [`ReductionPlans.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/ReductionPlans.h) | 新增 | 根据寄存器、lane 和 LDS 映射确认归约的实际实现路径，生成行归约工作包及换行计划。 |
| [`RegisterChain.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/RegisterChain.h) | 新增 | 将串行寄存器操作整理成依赖链，供服务图表达不能并行隐藏的工作。 |
| [`ScheduleReport.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/ScheduleReport.h) | 新增 | 把已调度任务和资源预留情况整理为报告，供 Python 恢复完成时间及对账。 |
| [`ScoreRecords.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/ScoreRecords.h) | 新增 | 规范化评分记录、服务键、类型字段和身份摘要，便于跨模块对应同一执行实例。 |
| [`ServiceGraphBuilder.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/ServiceGraphBuilder.h) | 新增 | 构造 CTA 任务模板和服务图，保留依赖、发射先后、资源通道与占用时长，识别可复用结构。 |
| [`ServiceProfile.cpp`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/ServiceProfile.cpp) | 新增 | 加载并严格检查硬件服务配置，解析 Buffer 重访、共享批次、交换及指令价格。 |
| [`ServiceProfile.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/ServiceProfile.h) | 新增 | 声明服务配置的数据结构、内存与交换价格类型以及 Buffer 插值和掩码匹配规则。 |
| [`ServiceSchedule.h`](../../third_party/hcu/lib/TritonHCUGPUTransforms/layout_opt/ServiceSchedule.h) | 新增 | 按服务图和已绑定的 grid 映射选择适用的调度入口，将任务交给原生资源日历。 |

### `third_party/hcu/triton/Conversion/TritonGPUToLLVM/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`Utility.cpp`](../../third_party/hcu/triton/Conversion/TritonGPUToLLVM/Utility.cpp) | 修改 | 统一标量与张量自由变量掩码中的 register 键，使副作用操作能过滤重复寄存器。 |

### `third_party/hcu/triton/Dialect/TritonGPU/IR/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`CMakeLists.txt`](../../third_party/hcu/triton/Dialect/TritonGPU/IR/CMakeLists.txt) | 修改 | 为 TritonGPU IR 构建补齐生成头文件的依赖，避免干净并行构建缺少方言定义。 |

### `third_party/hcu/triton/Dialect/TritonGPU/Transforms/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`RemoveLayoutConversions.cpp`](../../third_party/hcu/triton/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp) | 修改 | 在消除布局转换时处理固定布局与传播优先级，优先保护 TLE 显式约束，再处理候选固定编码和其他启发式。 |

### `third_party/hcu/triton/Tools/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`GenericSwizzling.cpp`](../../third_party/hcu/triton/Tools/GenericSwizzling.cpp) | 修改 | 对小共享内存描述符限制按向量计数的 bank 范围，避免标量数量与向量数混用。 |


## 13 兼容入口

### `third_party/hcu/backend/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`layout_analytic.py`](../../third_party/hcu/backend/layout_analytic.py) | 新增 | 兼容旧导入，转交给 [`backend/search.py`](../../third_party/hcu/backend/layout_opt/backend/search.py)。在固定 TTIR 下组织不同布局和 warp 数的分析搜索，处理候选可用性、后端验证顺序及已验证阶段的移交。 |
| [`layout_atomic_exchange.py`](../../third_party/hcu/backend/layout_atomic_exchange.py) | 新增 | 兼容旧导入，转交给 [`models/atomic_exchange.py`](../../third_party/hcu/backend/layout_opt/models/atomic_exchange.py)。识别循环内反复出现的跨 wave 原子掩码交换，核对操作数归属与可比较工作量，提出布局建议。 |
| [`layout_cast_placement.py`](../../third_party/hcu/backend/layout_cast_placement.py) | 新增 | 兼容旧导入，转交给 [`transforms/cast_placement.py`](../../third_party/hcu/backend/layout_opt/transforms/cast_placement.py)。在选型之后检查精确扩宽转换能否移动到唯一生产者，准备并执行符合要求的 lowering。 |
| [`layout_cfg_resource_cost.py`](../../third_party/hcu/backend/layout_cfg_resource_cost.py) | 新增 | 兼容旧导入，转交给 [`models/control/cfg_resource_cost.py`](../../third_party/hcu/backend/layout_opt/models/control/cfg_resource_cost.py)。对照同源控制流的末端分支，在未知 CTA 分支比例时分别约束各条路径的资源供给。 |
| [`layout_collective_fallback.py`](../../third_party/hcu/backend/layout_collective_fallback.py) | 新增 | 兼容旧导入，转交给 [`policy/collective_fallback.py`](../../third_party/hcu/backend/layout_opt/policy/collective_fallback.py)。在集体操作或 LDS 价格不完整时检查回退条件，考虑寄存器驻留、共享访问和估算访次。 |
| [`layout_control_pairing.py`](../../third_party/hcu/backend/layout_control_pairing.py) | 新增 | 兼容旧导入，转交给 [`analysis/control_pairing.py`](../../third_party/hcu/backend/layout_opt/analysis/control_pairing.py)。对齐两个 Normal TTGIR 的结构、操作来源和副作用，识别公共访问及各自独有的区域，供局部差分使用。 |
| [`layout_default_source_cost.py`](../../third_party/hcu/backend/layout_default_source_cost.py) | 新增 | 兼容旧导入，转交给 [`models/control/default_source_cost.py`](../../third_party/hcu/backend/layout_opt/models/control/default_source_cost.py)。依据冻结的源程序访次约束，独立估算普通 TTGIR 各区域的服务量，处理矩阵控制、访存和驻留限制。 |
| [`layout_dual_paged_geometry.py`](../../third_party/hcu/backend/layout_dual_paged_geometry.py) | 新增 | 兼容旧导入，转交给 [`models/memory/dual_paged_geometry.py`](../../third_party/hcu/backend/layout_opt/models/memory/dual_paged_geometry.py)。提取双路分页搬运区域的 SSA 来源与物理几何签名，判断能否匹配同一校准点。 |
| [`layout_dual_paged_price.py`](../../third_party/hcu/backend/layout_dual_paged_price.py) | 新增 | 兼容旧导入，转交给 [`models/dual_paged_price.py`](../../third_party/hcu/backend/layout_opt/models/dual_paged_price.py)。核对双路分页访问的启动范围和区域身份，匹配独立校准价格并为候选提供报价。 |
| [`layout_dual_paged_price_data.py`](../../third_party/hcu/backend/layout_dual_paged_price_data.py) | 新增 | 兼容旧导入，转交给 [`calibration/dual_paged_price_data.py`](../../third_party/hcu/backend/layout_opt/calibration/dual_paged_price_data.py)。保存分页双路搬运的独立设备校准端点，为对应几何模型提供测量依据。 |
| [`layout_dual_recurrence_geometry.py`](../../third_party/hcu/backend/layout_dual_recurrence_geometry.py) | 新增 | 兼容旧导入，转交给 [`models/memory/dual_recurrence_geometry.py`](../../third_party/hcu/backend/layout_opt/models/memory/dual_recurrence_geometry.py)。为双递推访问建立物理端点，匹配仿射访存和 SSA 关系，分离已覆盖区域与剩余索引读取。 |
| [`layout_dual_recurrence_price.py`](../../third_party/hcu/backend/layout_dual_recurrence_price.py) | 新增 | 兼容旧导入，转交给 [`models/dual_recurrence_price.py`](../../third_party/hcu/backend/layout_opt/models/dual_recurrence_price.py)。把双递推区域映射到已测物理端点，规范化单元素存储，另行估算校准范围外的剩余工作。 |
| [`layout_dual_recurrence_price_data.py`](../../third_party/hcu/backend/layout_dual_recurrence_price_data.py) | 新增 | 兼容旧导入，转交给 [`calibration/dual_recurrence_price_data.py`](../../third_party/hcu/backend/layout_opt/calibration/dual_recurrence_price_data.py)。保存双递推区域与标量地址计算的服务时间样本，供递推差分查询。 |
| [`layout_dynamic_work.py`](../../third_party/hcu/backend/layout_dynamic_work.py) | 新增 | 兼容旧导入，转交给 [`analysis/dynamic_work.py`](../../third_party/hcu/backend/layout_opt/analysis/dynamic_work.py)。在冻结候选池上投影动态循环和掩码工作量，分析访次变化会不会改变候选比较。 |
| [`layout_exchange_cost.py`](../../third_party/hcu/backend/layout_exchange_cost.py) | 新增 | 兼容旧导入，转交给 [`models/exchange/exchange_cost.py`](../../third_party/hcu/backend/layout_opt/models/exchange/exchange_cost.py)。统一比较相同宽度下不同编码的交换成本，核对访问条件、存储归属、分配与路径证据。 |
| [`layout_gather_cost.py`](../../third_party/hcu/backend/layout_gather_cost.py) | 新增 | 兼容旧导入，转交给 [`models/memory/gather_cost.py`](../../third_party/hcu/backend/layout_opt/models/memory/gather_cost.py)。在三种折叠假设下给 wave 内 gather 估价，保留同一份真实物理操作清单。 |
| [`layout_grid_predicate.py`](../../third_party/hcu/backend/layout_grid_predicate.py) | 新增 | 兼容旧导入，转交给 [`models/grid_predicate_direction.py`](../../third_party/hcu/backend/layout_opt/models/grid_predicate_direction.py)。将原始 TTGIR 评分与按 grid 可证明谓词特化后的评分对照，检查两个版本是否支持同一方向。 |
| [`layout_grouped_read_geometry.py`](../../third_party/hcu/backend/layout_grouped_read_geometry.py) | 新增 | 兼容旧导入，转交给 [`models/memory/grouped_read_geometry.py`](../../third_party/hcu/backend/layout_opt/models/memory/grouped_read_geometry.py)。识别分组短读和两次交换的布局关系，依据线性地址与数据归属生成校准查询键。 |
| [`layout_grouped_read_price.py`](../../third_party/hcu/backend/layout_grouped_read_price.py) | 新增 | 兼容旧导入，转交给 [`models/grouped_read_price.py`](../../third_party/hcu/backend/layout_opt/models/grouped_read_price.py)。识别满足校准条件的 BF16 分组短读区域，按独立测量给区域报价并建立可比较顺序。 |
| [`layout_grouped_read_price_data.py`](../../third_party/hcu/backend/layout_grouped_read_price_data.py) | 新增 | 兼容旧导入，转交给 [`calibration/grouped_read_price_data.py`](../../third_party/hcu/backend/layout_opt/calibration/grouped_read_price_data.py)。保存分组 BF16 读取的独立微基准中位数，按已覆盖的访问形态提供价格。 |
| [`layout_heavy_load_order.py`](../../third_party/hcu/backend/layout_heavy_load_order.py) | 新增 | 兼容旧导入，转交给 [`analysis/heavy_load_order.py`](../../third_party/hcu/backend/layout_opt/analysis/heavy_load_order.py)。将重访工作量写成随共同访次变化的仿射成本，求端点比值与可能的排名交叉点。 |
| [`layout_issue_envelope.py`](../../third_party/hcu/backend/layout_issue_envelope.py) | 新增 | 兼容旧导入，转交给 [`scheduling/issue_envelope.py`](../../third_party/hcu/backend/layout_opt/scheduling/issue_envelope.py)。用共同的 VMEM 发射间隔和访存流量构造敏感性曲线，求整个可用区间内的最小加速比。 |
| [`layout_keyed_workload.py`](../../third_party/hcu/backend/layout_keyed_workload.py) | 新增 | 兼容旧导入，转交给 [`models/keyed_workload.py`](../../third_party/hcu/backend/layout_opt/models/keyed_workload.py)。分析运行时键控制的填充 tile 流，推导有效工作量和依赖关系，按服务配置估算执行成本。 |
| [`layout_late_matrix.py`](../../third_party/hcu/backend/layout_late_matrix.py) | 新增 | 兼容旧导入，转交给 [`diagnostics/late_matrix.py`](../../third_party/hcu/backend/layout_opt/diagnostics/late_matrix.py)。从晚阶段搬运分析副本中提取矩阵工作清单，标出 dot 操作和未能确定的项目。 |
| [`layout_late_service.py`](../../third_party/hcu/backend/layout_late_service.py) | 新增 | 兼容旧导入，转交给 [`diagnostics/late_service.py`](../../third_party/hcu/backend/layout_opt/diagnostics/late_service.py)。按需生成晚阶段 TTGIR 向量服务明细，把诊断结果写至独立文件，避免改变正式编译元数据。 |
| [`layout_lds_versions.py`](../../third_party/hcu/backend/layout_lds_versions.py) | 新增 | 兼容旧导入，转交给 [`models/exchange/lds_versions.py`](../../third_party/hcu/backend/layout_opt/models/exchange/lds_versions.py)。建立显式 LDS 版本图，分辨物理地址与写后读依赖，试算不同局部共享内存版本的代价。 |
| [`layout_linked_matrix_price.py`](../../third_party/hcu/backend/layout_linked_matrix_price.py) | 新增 | 兼容旧导入，转交给 [`models/linked_matrix_price.py`](../../third_party/hcu/backend/layout_opt/models/linked_matrix_price.py)。为结构和绑定条件均匹配的单深度分页 BF16 矩阵乘查询阶段价，检查图签名和输入参数。 |
| [`layout_linked_matrix_price_data.py`](../../third_party/hcu/backend/layout_linked_matrix_price_data.py) | 新增 | 兼容旧导入，转交给 [`calibration/linked_matrix_price_data.py`](../../third_party/hcu/backend/layout_opt/calibration/linked_matrix_price_data.py)。保存彼此依赖的矩阵阶段在普通 TTGIR 下的独立实测服务价格。 |
| [`layout_local_reduction.py`](../../third_party/hcu/backend/layout_local_reduction.py) | 新增 | 兼容旧导入，转交给 [`models/exchange/local_reduction.py`](../../third_party/hcu/backend/layout_opt/models/exchange/local_reduction.py)。核验已选宽度下是否真正消除了跨 wave 归约，再比较剩余归约和交换服务。 |
| [`layout_loop_exchange.py`](../../third_party/hcu/backend/layout_loop_exchange.py) | 新增 | 兼容旧导入，转交给 [`models/exchange/loop_exchange.py`](../../third_party/hcu/backend/layout_opt/models/exchange/loop_exchange.py)。比较循环中重复的跨 wave 交换与 wave 内归约，纳入执行频率、同步单价和驻留条件。 |
| [`layout_loop_operand_span.py`](../../third_party/hcu/backend/layout_loop_operand_span.py) | 新增 | 兼容旧导入，转交给 [`models/loop_operand_span.py`](../../third_party/hcu/backend/layout_opt/models/loop_operand_span.py)。跟踪循环携带的矩阵操作数及其读取跨度，比较不同布局对下一轮供给的影响。 |
| [`layout_masked_mean.py`](../../third_party/hcu/backend/layout_masked_mean.py) | 新增 | 兼容旧导入，转交给 [`models/masked_mean.py`](../../third_party/hcu/backend/layout_opt/models/masked_mean.py)。根据对齐 tile、掩码与普通读取几何估算平均服务量，提供单 wave 布局同价时的比较信号。 |
| [`layout_matrix_axis_cost.py`](../../third_party/hcu/backend/layout_matrix_axis_cost.py) | 新增 | 兼容旧导入，转交给 [`models/matrix/axis_cost.py`](../../third_party/hcu/backend/layout_opt/models/matrix/axis_cost.py)。计算单个 dot 沿不同轴划分后增加或减少的 LDS 服务，核对首先活跃的访次和附带逐元素工作。 |
| [`layout_matrix_conversion.py`](../../third_party/hcu/backend/layout_matrix_conversion.py) | 新增 | 兼容旧导入，转交给 [`models/matrix/conversion.py`](../../third_party/hcu/backend/layout_opt/models/matrix/conversion.py)。为软件实现的 FP8 类型转换计价，核对逻辑访问、操作数路径、同步边界及与矩阵供给的关系。 |
| [`layout_matrix_cost.py`](../../third_party/hcu/backend/layout_matrix_cost.py) | 新增 | 兼容旧导入，转交给 [`models/matrix/cost.py`](../../third_party/hcu/backend/layout_opt/models/matrix/cost.py)。在矩阵程序缺少整核报价时，固定参考布局，配对控制结构与 dot 模板，按区域工作界限保守比较。 |
| [`layout_matrix_pressure.py`](../../third_party/hcu/backend/layout_matrix_pressure.py) | 新增 | 兼容旧导入，转交给 [`models/matrix_pressure.py`](../../third_party/hcu/backend/layout_opt/models/matrix_pressure.py)。在矩阵形态和执行身份匹配后，比较活跃寄存器需求超过容量的风险，作为条件性依据。 |
| [`layout_mmac_fallback.py`](../../third_party/hcu/backend/layout_mmac_fallback.py) | 新增 | 兼容旧导入，转交给 [`models/matrix/mmac_fallback.py`](../../third_party/hcu/backend/layout_opt/models/matrix/mmac_fallback.py)。从只读投影中识别可以减少的 MMAC 副本，检查向量工作和供给路径后提出回退方案。 |
| [`layout_mmac_issue_supply.py`](../../third_party/hcu/backend/layout_mmac_issue_supply.py) | 新增 | 兼容旧导入，转交给 [`models/matrix/mmac_issue_supply.py`](../../third_party/hcu/backend/layout_opt/models/matrix/mmac_issue_supply.py)。复核 MMAC 配对两边是否满足共同的发射能力假设，防止只用指令数判断矩阵收益。 |
| [`layout_mmac_ranking.py`](../../third_party/hcu/backend/layout_mmac_ranking.py) | 新增 | 兼容旧导入，转交给 [`models/matrix/mmac_ranking.py`](../../third_party/hcu/backend/layout_opt/models/matrix/mmac_ranking.py)。对冻结候选池使用同一套已测 MMAC 服务窗口重新排名，按物理身份对应比较结果。 |
| [`layout_nominal_scan.py`](../../third_party/hcu/backend/layout_nominal_scan.py) | 新增 | 兼容旧导入，转交给 [`calibration/nominal_scan.py`](../../third_party/hcu/backend/layout_opt/calibration/nominal_scan.py)。将独立测得的扫描服务时间与剩余资源需求合成，修正原先无法展开的扫描部分。 |
| [`layout_nonmatrix_width.py`](../../third_party/hcu/backend/layout_nonmatrix_width.py) | 新增 | 兼容旧导入，转交给 [`policy/nonmatrix_width.py`](../../third_party/hcu/backend/layout_opt/policy/nonmatrix_width.py)。对非矩阵普通布局逐项复核宽度变化，检查写回、集体操作、转换、分配及服务差分。 |
| [`layout_normal_physical_tariffs.py`](../../third_party/hcu/backend/layout_normal_physical_tariffs.py) | 新增 | 兼容旧导入，转交给 [`calibration/physical_tariffs.py`](../../third_party/hcu/backend/layout_opt/calibration/physical_tariffs.py)。为已验证的普通 TTGIR 查询矩阵和 LDS 单价，检查地址基准、突发访问范围和价表缓存身份。 |
| [`layout_normal_scan_cost.py`](../../third_party/hcu/backend/layout_normal_scan_cost.py) | 新增 | 兼容旧导入，转交给 [`models/exchange/scan_cost.py`](../../third_party/hcu/backend/layout_opt/models/exchange/scan_cost.py)。根据原生识别到的 FP32 blocked scan 实现统计操作数并查询对应扫描价格。 |
| [`layout_normal_scan_order.py`](../../third_party/hcu/backend/layout_normal_scan_order.py) | 新增 | 兼容旧导入，转交给 [`models/exchange/scan_order.py`](../../third_party/hcu/backend/layout_opt/models/exchange/scan_order.py)。为同宽度且已获准入的布局提取普通 TTGIR 的扫描开销，供同类方案再比较。 |
| [`layout_normal_segment_bounds.py`](../../third_party/hcu/backend/layout_normal_segment_bounds.py) | 新增 | 兼容旧导入，转交给 [`analysis/segment_bounds.py`](../../third_party/hcu/backend/layout_opt/analysis/segment_bounds.py)。利用全活跃且地址几何已知的访存收紧请求分段上界，对未能绑定的部分保留原界。 |
| [`layout_normal_spill_cost.py`](../../third_party/hcu/backend/layout_normal_spill_cost.py) | 新增 | 兼容旧导入，转交给 [`models/spill_cost.py`](../../third_party/hcu/backend/layout_opt/models/spill_cost.py)。建立寄存器压力引起的 scratch 读写场景，结合下一次使用位置、包大小和执行频率比较溢出风险。 |
| [`layout_normal_sync.py`](../../third_party/hcu/backend/layout_normal_sync.py) | 新增 | 兼容旧导入，转交给 [`models/exchange/sync.py`](../../third_party/hcu/backend/layout_opt/models/exchange/sync.py)。从归约语义、入口条件和同步位置提取物理价格场景的关联证据，让配对两边共享适用条件。 |
| [`layout_num_warps.py`](../../third_party/hcu/backend/layout_num_warps.py) | 新增 | 兼容旧导入，转交给 [`config/width_domain.py`](../../third_party/hcu/backend/layout_opt/config/width_domain.py)。规范化每 CTA 的 warp 数候选，分配各宽度预算并汇总各搜索分支的可比较结果。 |
| [`layout_operand_cost.py`](../../third_party/hcu/backend/layout_operand_cost.py) | 新增 | 兼容旧导入，转交给 [`models/memory/operand_cost.py`](../../third_party/hcu/backend/layout_opt/models/memory/operand_cost.py)。估算无法被其他工作隐藏的 LDS 操作数读取时间，同时检查地址运算和 VALU 重叠。 |
| [`layout_paired_operand_service.py`](../../third_party/hcu/backend/layout_paired_operand_service.py) | 新增 | 兼容旧导入，转交给 [`calibration/paired_operand_service.py`](../../third_party/hcu/backend/layout_opt/calibration/paired_operand_service.py)。校验成对矩阵操作数的几何、深度和依赖签名，在匹配的校准端点间建立可比较的价格。 |
| [`layout_path_cost_breakdown.py`](../../third_party/hcu/backend/layout_path_cost_breakdown.py) | 新增 | 兼容旧导入，转交给 [`diagnostics/path_cost_breakdown.py`](../../third_party/hcu/backend/layout_opt/diagnostics/path_cost_breakdown.py)。将已计价的配对访次按区域和阶段拆开，供检查哪条控制路径贡献了时间差。 |
| [`layout_prebroadcast.py`](../../third_party/hcu/backend/layout_prebroadcast.py) | 新增 | 兼容旧导入，转交给 [`transforms/prebroadcast.py`](../../third_party/hcu/backend/layout_opt/transforms/prebroadcast.py)。对固定单 wave 广播布局的不同放置方案计算访次与服务差异，同时报告缺少的交换价格。 |
| [`layout_r17_mechanisms.py`](../../third_party/hcu/backend/layout_r17_mechanisms.py) | 新增 | 兼容旧导入，转交给 [`models/r17_mechanisms.py`](../../third_party/hcu/backend/layout_opt/models/r17_mechanisms.py)。汇集历史 R17 机制的适用条件与读取窗口比较，支持冻结候选池中的既有保护逻辑。 |
| [`layout_register_reduction.py`](../../third_party/hcu/backend/layout_register_reduction.py) | 新增 | 兼容旧导入，转交给 [`models/exchange/register_reduction.py`](../../third_party/hcu/backend/layout_opt/models/exchange/register_reduction.py)。为完全寄存器内的归约计算附加收益，限定可采用的范围，并在后端再次核对。 |
| [`layout_replicated_reads.py`](../../third_party/hcu/backend/layout_replicated_reads.py) | 新增 | 兼容旧导入，转交给 [`models/memory/replicated_reads.py`](../../third_party/hcu/backend/layout_opt/models/memory/replicated_reads.py)。分支频率未知时，分别计算有条件的重复读取布局的工作量范围，比较是否仍有保证收益。 |
| [`layout_row_cost.py`](../../third_party/hcu/backend/layout_row_cost.py) | 新增 | 兼容旧导入，转交给 [`models/memory/row_cost.py`](../../third_party/hcu/backend/layout_opt/models/memory/row_cost.py)。根据确定的循环访次，为局部行交换和重复读写查询费率并比较累计工作量。 |
| [`layout_row_overlap.py`](../../third_party/hcu/backend/layout_row_overlap.py) | 新增 | 兼容旧导入，转交给 [`scheduling/row_overlap.py`](../../third_party/hcu/backend/layout_opt/scheduling/row_overlap.py)。为新增的行级 LDS 访问建立 CTA 内重叠阶段，把阶段间发射限制补入比较。 |
| [`layout_scoped_estimate.py`](../../third_party/hcu/backend/layout_scoped_estimate.py) | 新增 | 兼容旧导入，转交给 [`models/control/scoped_estimate.py`](../../third_party/hcu/backend/layout_opt/models/control/scoped_estimate.py)。在已核验的逻辑控制树上，按每次访问的指令数、包组与 LDS 工作量计价并组合局部范围。 |
| [`layout_sector_geometry.py`](../../third_party/hcu/backend/layout_sector_geometry.py) | 新增 | 兼容旧导入，转交给 [`analysis/sector_geometry.py`](../../third_party/hcu/backend/layout_opt/analysis/sector_geometry.py)。对 Wave64 的线程地址和未知指针相位枚举分段请求，按批次和访问权重汇总。 |
| [`layout_sector_search.py`](../../third_party/hcu/backend/layout_sector_search.py) | 新增 | 兼容旧导入，转交给 [`policy/sector_search.py`](../../third_party/hcu/backend/layout_opt/policy/sector_search.py)。针对 Wave64 跨步读取生成分段探测，核对普通读取的 Buffer 映射与地址几何后排序。 |
| [`layout_sector_services.py`](../../third_party/hcu/backend/layout_sector_services.py) | 新增 | 兼容旧导入，转交给 [`calibration/sector_services.py`](../../third_party/hcu/backend/layout_opt/calibration/sector_services.py)。以同一组 Buffer 服务样本评价固定分块的访存投影，检查覆盖范围后再比较分条布局。 |
| [`layout_shared_loop_cost.py`](../../third_party/hcu/backend/layout_shared_loop_cost.py) | 新增 | 兼容旧导入，转交给 [`models/control/shared_loop_cost.py`](../../third_party/hcu/backend/layout_opt/models/control/shared_loop_cost.py)。在共同结构化循环树上递推有符号服务价差，传播访次窗口并判断未改动区域能否抵消。 |
| [`layout_shared_operand.py`](../../third_party/hcu/backend/layout_shared_operand.py) | 新增 | 兼容旧导入，转交给 [`models/exchange/shared_operand.py`](../../third_party/hcu/backend/layout_opt/models/exchange/shared_operand.py)。固定总 warp 数，枚举某个矩阵操作数的共享内存 swizzle，验证来源后按价格缩小候选范围。 |
| [`layout_shared_windows.py`](../../third_party/hcu/backend/layout_shared_windows.py) | 新增 | 兼容旧导入，转交给 [`scheduling/shared_windows.py`](../../third_party/hcu/backend/layout_opt/scheduling/shared_windows.py)。提供 gfx936 单个 Wave64 的同步 LDS 读写窗口费率，用于共享布局方案的时间比较。 |
| [`layout_source_visits.py`](../../third_party/hcu/backend/layout_source_visits.py) | 新增 | 兼容旧导入，转交给 [`analysis/source_visits.py`](../../third_party/hcu/backend/layout_opt/analysis/source_visits.py)。把已计价区域、数据搬运与源程序访次对应起来，区分两边共同的工作和仅出现在一侧的路径。 |
| [`layout_transport_estimate.py`](../../third_party/hcu/backend/layout_transport_estimate.py) | 新增 | 兼容旧导入，转交给 [`models/exchange/transport_estimate.py`](../../third_party/hcu/backend/layout_opt/models/exchange/transport_estimate.py)。根据候选中实际保留的布局转换，分别估算 LDS 阶段、wave shuffle 和局部传输的场景代价。 |
| [`layout_unified_scoring.py`](../../third_party/hcu/backend/layout_unified_scoring.py) | 新增 | 兼容旧导入，转交给 [`scheduling/evaluator.py`](../../third_party/hcu/backend/layout_opt/scheduling/evaluator.py)。实现在线求值与冻结池回放共用的事件调度目标，组织定价、原生评分、资源回退和对照复核。 |
| [`layout_wave_cost.py`](../../third_party/hcu/backend/layout_wave_cost.py) | 新增 | 保留旧成本接口，重新导出 core.cost 的价格、准入和资源判断，供历史调用方导入。 |
| [`layout_wave_decision.py`](../../third_party/hcu/backend/layout_wave_decision.py) | 新增 | 兼容旧决策入口，将身份、验证、部署与专项提案分别转给 core.identity、backend.validation、policy.dispatch 及 policy.specialists。 |
| [`layout_wave_dependency.py`](../../third_party/hcu/backend/layout_wave_dependency.py) | 新增 | 兼容旧导入，转交给 [`scheduling/wave_dependency.py`](../../third_party/hcu/backend/layout_opt/scheduling/wave_dependency.py)。从早期 TTGIR 抽取 wave 指令与依赖，在给定顺序和资源条件下模拟发射，比较依赖及集体操作归属。 |
| [`layout_wave_evidence.py`](../../third_party/hcu/backend/layout_wave_evidence.py) | 新增 | 兼容旧导入，转交给 [`diagnostics/evidence.py`](../../third_party/hcu/backend/layout_opt/diagnostics/evidence.py)。从已结束的搜索中按候选读取证据，找出不同信号之间的分歧，支持离线命令行检查。 |
| [`layout_wave_locality.py`](../../third_party/hcu/backend/layout_wave_locality.py) | 新增 | 兼容旧导入，转交给 [`policy/lane_locality.py`](../../third_party/hcu/backend/layout_opt/policy/lane_locality.py)。在固定宽度下比较归约涉及的 lane 距离和 shuffle 步数，用于同价或缺价的局部归约方案。 |
| [`layout_wave_pair.py`](../../third_party/hcu/backend/layout_wave_pair.py) | 新增 | 兼容旧导入，转交给 [`policy/resident_wave_pair.py`](../../third_party/hcu/backend/layout_opt/policy/resident_wave_pair.py)。只读比较每个发射分区驻留一个或两个 wave 的早期布局，核查共同几何和未改动的服务。 |
| [`layout_wave_pipeline.py`](../../third_party/hcu/backend/layout_wave_pipeline.py) | 新增 | 保留旧编译入口和历史回放路径，转发 compile_wave、候选冻结与 TTGIR 成员处理到 layout_opt/pipeline.py。 |
| [`layout_wave_policy.py`](../../third_party/hcu/backend/layout_wave_policy.py) | 新增 | 兼容旧导入，转交给 [`config/presets.py`](../../third_party/hcu/backend/layout_opt/config/presets.py)。将公开 pass 名映射到 TTGIR 搜索预设与命名校准实验，拒绝不兼容的显式实验组合。 |
| [`layout_wave_probe.py`](../../third_party/hcu/backend/layout_wave_probe.py) | 新增 | 兼容旧导入，转交给 [`backend/probe.py`](../../third_party/hcu/backend/layout_opt/backend/probe.py)。定位随安装包提供的外部探测程序，计算可执行文件身份，供缓存失效判断使用。 |
| [`layout_wave_risk.py`](../../third_party/hcu/backend/layout_wave_risk.py) | 新增 | 兼容旧导入，转交给 [`policy/risk.py`](../../third_party/hcu/backend/layout_opt/policy/risk.py)。对已排名的候选队列执行反转、服务覆盖及重叠冲突检查，筛除无法承受已知风险的方案。 |
| [`layout_wave_shadow.py`](../../third_party/hcu/backend/layout_wave_shadow.py) | 新增 | 兼容旧导入，转交给 [`diagnostics/shadow.py`](../../third_party/hcu/backend/layout_opt/diagnostics/shadow.py)。在选型结束后执行可选的旁路分析，保留正式选择用于对照。 |
| [`layout_wave_supply.py`](../../third_party/hcu/backend/layout_wave_supply.py) | 新增 | 兼容旧导入，转交给 [`scheduling/issue_supply.py`](../../third_party/hcu/backend/layout_opt/scheduling/issue_supply.py)。把独立校准的发射能力与驻留场景用于早期布局比较，并为普通布局整理可核验的资源供给。 |
| [`layout_wave_visits.py`](../../third_party/hcu/backend/layout_wave_visits.py) | 新增 | 兼容旧导入，转交给 [`analysis/wave_visits.py`](../../third_party/hcu/backend/layout_opt/analysis/wave_visits.py)。在同一 grid 下对齐两个布局的条件分支分布，计算可能的访次组合和配对成本。 |
| [`layout_wave_width_preselection.py`](../../third_party/hcu/backend/layout_wave_width_preselection.py) | 新增 | 兼容旧导入，转交给 [`policy/width_preselection.py`](../../third_party/hcu/backend/layout_opt/policy/width_preselection.py)。根据普通布局的名义时间检查是否存在清晰的跨宽度赢家，据此决定能否预先收窄搜索范围。 |
| [`layout_width_cost.py`](../../third_party/hcu/backend/layout_width_cost.py) | 新增 | 兼容旧导入，转交给 [`policy/width_cost.py`](../../third_party/hcu/backend/layout_opt/policy/width_cost.py)。比较各宽度的 T0 普通布局，核算独立服务、矩阵收益、发射变化和放宽宽度的成本。 |

### `third_party/hcu/backend/wave_generator/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`__init__.py`](../../third_party/hcu/backend/wave_generator/__init__.py) | 新增 | 保留 wave_generator 的旧包路径，让历史脚本可以继续导入新的生成器实现。 |
| [`_layout_generator_compat.py`](../../third_party/hcu/backend/wave_generator/_layout_generator_compat.py) | 新增 | 适配按文件名直接导入的独立基准脚本，将其解析到规范生成器模块，限制临时搜索路径的影响。 |
| [`budgeted_search.py`](../../third_party/hcu/backend/wave_generator/budgeted_search.py) | 新增 | 兼容旧导入，转交给 [`generator/budgeted_search.py`](../../third_party/hcu/backend/layout_opt/generator/budgeted_search.py)。解析原生端口图，传播结构需求，按宽度分解和求解布局域，冻结每档的静态排名候选。 |
| [`component_rank_search.py`](../../third_party/hcu/backend/wave_generator/component_rank_search.py) | 新增 | 兼容旧导入，转交给 [`generator/component_rank_search.py`](../../third_party/hcu/backend/layout_opt/generator/component_rank_search.py)。组合独立目标分量的精确物理排名，去除因分量组合造成的重复方案。 |
| [`folded_search.py`](../../third_party/hcu/backend/wave_generator/folded_search.py) | 新增 | 兼容旧导入，转交给 [`generator/folded_search.py`](../../third_party/hcu/backend/layout_opt/generator/folded_search.py)。在正式排名前精确消去仅涉及小布局域的叶结点，记录如何把结果还原到原图。 |
| [`live_widths.py`](../../third_party/hcu/backend/wave_generator/live_widths.py) | 新增 | 兼容旧导入，转交给 [`generator/live_widths.py`](../../third_party/hcu/backend/layout_opt/generator/live_widths.py)。在隔离进程读取当前编译 IR，生成指定宽度的候选，管理时间范围与访次证明。 |
| [`local_rank_search.py`](../../third_party/hcu/backend/wave_generator/local_rank_search.py) | 新增 | 兼容旧导入，转交给 [`generator/local_rank_search.py`](../../third_party/hcu/backend/layout_opt/generator/local_rank_search.py)。对消元表规模可控的图执行局部精确排名，从表项追溯不同的物理布局。 |
| [`matrix_operand_pool.py`](../../third_party/hcu/backend/wave_generator/matrix_operand_pool.py) | 新增 | 兼容旧导入，转交给 [`generator/matrix_operand_pool.py`](../../third_party/hcu/backend/layout_opt/generator/matrix_operand_pool.py)。从已验证的早期普通 TTGIR 生成矩阵操作数布局端点，供后续完整编译验证。 |
| [`memo_search.py`](../../third_party/hcu/backend/wave_generator/memo_search.py) | 新增 | 兼容旧导入，转交给 [`generator/memo_search.py`](../../third_party/hcu/backend/layout_opt/generator/memo_search.py)。实现固定宽度离散搜索，利用因子表、共享转换成本、记忆化和局部下界剪枝。 |
| [`mixed_layout.py`](../../third_party/hcu/backend/wave_generator/mixed_layout.py) | 新增 | 兼容旧导入，转交给 [`generator/mixed_layout.py`](../../third_party/hcu/backend/layout_opt/generator/mixed_layout.py)。在相同宽度下合并一维价格和二维端口域，构造局部计算、访存与布局转换的联合搜索问题。 |
| [`persistent_port_probe.py`](../../third_party/hcu/backend/wave_generator/persistent_port_probe.py) | 新增 | 兼容旧导入，转交给 [`generator/persistent_port_probe.py`](../../third_party/hcu/backend/layout_opt/generator/persistent_port_probe.py)。保留原生端口探测会话，在收缩候选域时复用同一个已核验的种子与报价。 |
| [`price_diversity.py`](../../third_party/hcu/backend/wave_generator/price_diversity.py) | 新增 | 兼容旧导入，转交给 [`generator/price_diversity.py`](../../third_party/hcu/backend/layout_opt/generator/price_diversity.py)。从价格排名中挑选物理变化不同的布局，补充邻近顺序和一致重分块方案，扩大候选覆盖。 |
| [`pricing_completion.py`](../../third_party/hcu/backend/wave_generator/pricing_completion.py) | 新增 | 兼容旧导入，转交给 [`generator/pricing_completion.py`](../../third_party/hcu/backend/layout_opt/generator/pricing_completion.py)。利用冻结 IR 和原生探测结果补齐固定宽度的一元价格，处理新可编辑端口与物理等价访存。 |
| [`prior.py`](../../third_party/hcu/backend/wave_generator/prior.py) | 新增 | 兼容旧导入，转交给 [`generator/prior.py`](../../third_party/hcu/backend/layout_opt/generator/prior.py)。按寄存器内、wave 内 shuffle 或 LDS 路由估计布局转换的搜索先验，供生成阶段比较。 |
| [`priority_domains.py`](../../third_party/hcu/backend/wave_generator/priority_domains.py) | 新增 | 兼容旧导入，转交给 [`generator/priority_domains.py`](../../third_party/hcu/backend/layout_opt/generator/priority_domains.py)。从已有价格的工作项出发，沿生产者和使用者端口传播兼容布局，确定优先搜索的域。 |
| [`producer_coherent.py`](../../third_party/hcu/backend/wave_generator/producer_coherent.py) | 新增 | 兼容旧导入，转交给 [`generator/producer_coherent.py`](../../third_party/hcu/backend/layout_opt/generator/producer_coherent.py)。沿规范化的数据依赖图联动修改生产者和消费者布局。P2.10C 复用未受修改影响的计价项，变动项重新计算。 |
| [`propagate_ports.py`](../../third_party/hcu/backend/wave_generator/propagate_ports.py) | 新增 | 兼容旧导入，转交给 [`generator/propagate_ports.py`](../../third_party/hcu/backend/layout_opt/generator/propagate_ports.py)。从原生定义与使用端口生成各变量的固定宽度布局域，建立搜索实例并序列化可审查的解。 |
| [`ranked_conversion_bounds.py`](../../third_party/hcu/backend/wave_generator/ranked_conversion_bounds.py) | 新增 | 兼容旧导入，转交给 [`generator/ranked_conversion_bounds.py`](../../third_party/hcu/backend/layout_opt/generator/ranked_conversion_bounds.py)。当共享转换的目标种类较少时，计算更紧的精确联合转换下界，减少无效排名分支。 |
| [`ranked_conversion_factorization.py`](../../third_party/hcu/backend/wave_generator/ranked_conversion_factorization.py) | 新增 | 兼容旧导入，转交给 [`generator/ranked_conversion_factorization.py`](../../third_party/hcu/backend/layout_opt/generator/ranked_conversion_factorization.py)。把涉及多个端口的共享转换费用分解成目标是否被启用的因子，避免同一转换被多次收费。 |
| [`ranked_frontier_cache.py`](../../third_party/hcu/backend/wave_generator/ranked_frontier_cache.py) | 新增 | 兼容旧导入，转交给 [`generator/ranked_frontier_cache.py`](../../third_party/hcu/backend/layout_opt/generator/ranked_frontier_cache.py)。缓存已经完成的搜索前沿排名，让具有相同剩余问题的分支直接复用已有结果。 |
| [`region_lower_bound.py`](../../third_party/hcu/backend/wave_generator/region_lower_bound.py) | 新增 | 兼容旧导入，转交给 [`generator/region_lower_bound.py`](../../third_party/hcu/backend/layout_opt/generator/region_lower_bound.py)。反向聚合有限大小的区域因子，计算更强的剩余成本下界，用于深度优先排名剪枝。 |
| [`register_reduction.py`](../../third_party/hcu/backend/wave_generator/register_reduction.py) | 新增 | 兼容旧导入，转交给 [`generator/register_reduction.py`](../../third_party/hcu/backend/layout_opt/generator/register_reduction.py)。识别能够全部落在寄存器内的归约轴，为原先需要 lane 通信的归约生成本地化候选。 |
| [`registered.py`](../../third_party/hcu/backend/wave_generator/registered.py) | 新增 | 兼容旧导入，转交给 [`generator/registered.py`](../../third_party/hcu/backend/layout_opt/generator/registered.py)。检查已登记的程序与启动参数，解析 ELF 并计算用于执行体去重的规范化身份。 |
| [`verify_port_writeback.py`](../../third_party/hcu/backend/wave_generator/verify_port_writeback.py) | 新增 | 兼容旧导入，转交给 [`generator/verify_port_writeback.py`](../../third_party/hcu/backend/layout_opt/generator/verify_port_writeback.py)。重新读取物化后的原生端口，逐项检查计划写入的布局与实际定义、使用关系是否一致。 |
| [`wave_local.py`](../../third_party/hcu/backend/wave_generator/wave_local.py) | 新增 | 兼容旧导入，转交给 [`generator/local_reduction.py`](../../third_party/hcu/backend/layout_opt/generator/local_reduction.py)。在保持 lane 内布局与向量宽度的条件下，构造把跨 wave 归约收进单个 wave 的候选。 |
| [`wave_policy.py`](../../third_party/hcu/backend/wave_generator/wave_policy.py) | 新增 | 兼容旧导入，转交给 [`generator/settings.py`](../../third_party/hcu/backend/layout_opt/generator/settings.py)。定义搜索预设、在线 pass 名、宽度预算和生成参数，按选定模式启用寄存器归约候选。 |


## 14 测试

### `python/test/unit/runtime/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`test_hcu_active_path_witness.py`](../../python/test/unit/runtime/test_hcu_active_path_witness.py) | 新增 | 检查同一输入如何同时约束提前退出和循环条件，验证原生控制流回放。 |
| [`test_hcu_axis_broadcast.py`](../../python/test/unit/runtime/test_hcu_axis_broadcast.py) | 新增 | 核对轴广播的标量保护条件、取值裁剪和双方压力证据。 |
| [`test_hcu_bound_mem_service.py`](../../python/test/unit/runtime/test_hcu_bound_mem_service.py) | 新增 | 验证完整返回批次的串行关系，防止补充报价掩盖新增访存。 |
| [`test_hcu_buffer_phase_supplement.py`](../../python/test/unit/runtime/test_hcu_buffer_phase_supplement.py) | 新增 | 对照精确地址相位补价、旧别名价格和统一服务回执。 |
| [`test_hcu_buffer_phase_w16_grid.py`](../../python/test/unit/runtime/test_hcu_buffer_phase_w16_grid.py) | 新增 | 验证 W16 专属 grid 价格的选取及错误宽度、未测配置的拒绝。 |
| [`test_hcu_buffer_private_revisit_isolation.py`](../../python/test/unit/runtime/test_hcu_buffer_private_revisit_isolation.py) | 新增 | 检验两阶段私有重复读取依赖的存储隔离条件。 |
| [`test_hcu_buffer_row_calibration.py`](../../python/test/unit/runtime/test_hcu_buffer_row_calibration.py) | 新增 | 检查新行距的原生曲线插值、查询清单和无效校准输入。 |
| [`test_hcu_buffer_service_domain.py`](../../python/test/unit/runtime/test_hcu_buffer_service_domain.py) | 新增 | 验证读地址复用和多包等待的适用范围，排除缺少存储证明的场景。 |
| [`test_hcu_buffer_service_periodic.py`](../../python/test/unit/runtime/test_hcu_buffer_service_periodic.py) | 新增 | 检查周期地址模型对重复读、仿射平移与负偏移的处理。 |
| [`test_hcu_buffer_workload_sensitivity.py`](../../python/test/unit/runtime/test_hcu_buffer_workload_sensitivity.py) | 新增 | 检查共享工作量敏感性系数、时间截断与配置合法性。 |
| [`test_hcu_calendar_trace_p126.py`](../../python/test/unit/runtime/test_hcu_calendar_trace_p126.py) | 新增 | 从 CTA 模板复原实际交换日历，并拒绝不完整的调度轨迹。 |
| [`test_hcu_canonical_store_completion.py`](../../python/test/unit/runtime/test_hcu_canonical_store_completion.py) | 新增 | 验证唯一写入者条件下的存储完成价格和参考几何匹配。 |
| [`test_hcu_cast_placement.py`](../../python/test/unit/runtime/test_hcu_cast_placement.py) | 新增 | 检查扩宽转换的放置条件及在私有 IR 上的类型安全改写。 |
| [`test_hcu_cfg_resource_cost.py`](../../python/test/unit/runtime/test_hcu_cfg_resource_cost.py) | 新增 | 验证不同分支共用同一混合比例，防止仅按总量相同抵消路径差异。 |
| [`test_hcu_cfg_resource_paths_native.py`](../../python/test/unit/runtime/test_hcu_cfg_resource_paths_native.py) | 新增 | 检验原生提前退出分支的资源端点，以及无法证明控制流时的回退。 |
| [`test_hcu_consumer_wait.py`](../../python/test/unit/runtime/test_hcu_consumer_wait.py) | 新增 | 覆盖首次消费等待、共同截止时间和不重叠依赖链，检查压力证据权限。 |
| [`test_hcu_default_source_cost.py`](../../python/test/unit/runtime/test_hcu_default_source_cost.py) | 新增 | 检查参考价中的独立寄存器与 wave 限制，以及 scratch 缺价的影响。 |
| [`test_hcu_deployment_coverage.py`](../../python/test/unit/runtime/test_hcu_deployment_coverage.py) | 新增 | 检查局部静态价格是否绑定实际部署方案的两端。 |
| [`test_hcu_direction.py`](../../python/test/unit/runtime/test_hcu_direction.py) | 新增 | 验证无固定最低百分比的严格收益和可传递的服务差分证明。 |
| [`test_hcu_dual_recurrence_singleton_store.py`](../../python/test/unit/runtime/test_hcu_dual_recurrence_singleton_store.py) | 新增 | 检查双递推中的单元素 store 只在允许的局部区域规范化。 |
| [`test_hcu_dynamic_reachability.py`](../../python/test/unit/runtime/test_hcu_dynamic_reachability.py) | 新增 | 验证加载值缺界时的动态路径可达性与改善 CTA 数量重算。 |
| [`test_hcu_encoding_cost.py`](../../python/test/unit/runtime/test_hcu_encoding_cost.py) | 新增 | 检查编码差分的输入配对和操作数地址开销，防止漏算附带工作。 |
| [`test_hcu_exchange_repricing.py`](../../python/test/unit/runtime/test_hcu_exchange_repricing.py) | 新增 | 检查变宽后何时可发起交换重计价，拒绝缺失和重复的成员记录。 |
| [`test_hcu_explicit_lds_intervals.py`](../../python/test/unit/runtime/test_hcu_explicit_lds_intervals.py) | 新增 | 覆盖显式 LDS 区间、不同调用之间的隔离及未定价的跨 wave 归约。 |
| [`test_hcu_frozen_retry.py`](../../python/test/unit/runtime/test_hcu_frozen_retry.py) | 新增 | 验证重试使用冻结成员和预算，拒绝与清单不一致的输入。 |
| [`test_hcu_full_packet_resource_facts.py`](../../python/test/unit/runtime/test_hcu_full_packet_resource_facts.py) | 新增 | 检查全包几何、共同地址相位和两侧已存在的资源事实能否复用。 |
| [`test_hcu_generator_proven_visits.py`](../../python/test/unit/runtime/test_hcu_generator_proven_visits.py) | 新增 | 检查嵌套循环访次、已知零访次以及稀疏价格下的候选顺序。 |
| [`test_hcu_global_buffer_linear_pricing.py`](../../python/test/unit/runtime/test_hcu_global_buffer_linear_pricing.py) | 新增 | 验证全局 Buffer 线性报价、物理端点和动态掩码所需证明。 |
| [`test_hcu_global_rmw_allocation.py`](../../python/test/unit/runtime/test_hcu_global_rmw_allocation.py) | 新增 | 检查未使用返回值的全局原子读改写和无关 LDS 分配的区分。 |
| [`test_hcu_heavy_load_order.py`](../../python/test/unit/runtime/test_hcu_heavy_load_order.py) | 新增 | 覆盖重载循环的稀疏访次边界和不同证据不能任意改排的条件。 |
| [`test_hcu_instruction_pricing.py`](../../python/test/unit/runtime/test_hcu_instruction_pricing.py) | 新增 | 验证寄存器工作按字计费、指令族价格继承和防重复收费。 |
| [`test_hcu_joint_calendar.py`](../../python/test/unit/runtime/test_hcu_joint_calendar.py) | 新增 | 检查联合日历各分量的上下界、缺少价格锚点以及驻留预检。 |
| [`test_hcu_joint_control.py`](../../python/test/unit/runtime/test_hcu_joint_control.py) | 新增 | 检查共同分支选择只抵消兼容路径，零访次不给额外收益。 |
| [`test_hcu_joint_evidence.py`](../../python/test/unit/runtime/test_hcu_joint_evidence.py) | 新增 | 检查多候选的联合证据如何合并，区分副本发射和占用率影响。 |
| [`test_hcu_launch_timing.py`](../../python/test/unit/runtime/test_hcu_launch_timing.py) | 新增 | 核对单核调优事件的记录边界、调用次数和保留普通计时的条件。 |
| [`test_hcu_layout_atomic_exchange.py`](../../python/test/unit/runtime/test_hcu_layout_atomic_exchange.py) | 新增 | 验证原子返回值与重复 store 的对应关系及不同开关下的缓存隔离。 |
| [`test_hcu_layout_compact_store_recovery.py`](../../python/test/unit/runtime/test_hcu_layout_compact_store_recovery.py) | 新增 | 检查紧凑存储的精确价格键恢复，排除对齐未知或映射冲突。 |
| [`test_hcu_layout_control_flow_reduction.py`](../../python/test/unit/runtime/test_hcu_layout_control_flow_reduction.py) | 新增 | 验证控制流内元组归约、物理字宽和跨 wave 归约的服务分解。 |
| [`test_hcu_layout_control_flow_scenarios.py`](../../python/test/unit/runtime/test_hcu_layout_control_flow_scenarios.py) | 新增 | 检查不同 CTA 控制流类别的事件展开及原有统一路径评分的一致性。 |
| [`test_hcu_layout_control_flow_semantic_anchors.py`](../../python/test/unit/runtime/test_hcu_layout_control_flow_semantic_anchors.py) | 新增 | 核对标量地址运算等控制流工作能否使用类型匹配的实测锚点。 |
| [`test_hcu_layout_control_pairing.py`](../../python/test/unit/runtime/test_hcu_layout_control_pairing.py) | 新增 | 检查控制配对只忽略物理布局字段，并验证存储初始化前提。 |
| [`test_hcu_layout_control_visit_binding.py`](../../python/test/unit/runtime/test_hcu_layout_control_visit_binding.py) | 新增 | 检查控制访次与实际评分 IR 的来源绑定，拒绝过期的派生关系。 |
| [`test_hcu_layout_control_visit_pairs.py`](../../python/test/unit/runtime/test_hcu_layout_control_visit_pairs.py) | 新增 | 覆盖浮点条件、PID 地址转换和共同未知访次的差分抵消。 |
| [`test_hcu_layout_decision_trace.py`](../../python/test/unit/runtime/test_hcu_layout_decision_trace.py) | 新增 | 检查终裁记录能否保留早期证据、访存几何缺口及最终原因。 |
| [`test_hcu_layout_dynamic_work.py`](../../python/test/unit/runtime/test_hcu_layout_dynamic_work.py) | 新增 | 验证动态工作量改善不能掩盖资源供给损失。 |
| [`test_hcu_layout_event_deferral.py`](../../python/test/unit/runtime/test_hcu_layout_event_deferral.py) | 新增 | 检查事件求值优先核验默认参考，并对不完整事件执行局部回退。 |
| [`test_hcu_layout_evidence_policy.py`](../../python/test/unit/runtime/test_hcu_layout_evidence_policy.py) | 新增 | 检查显式场景绑定和派生吞吐量之间的可比条件。 |
| [`test_hcu_layout_exchange_phase_geometry.py`](../../python/test/unit/runtime/test_hcu_layout_exchange_phase_geometry.py) | 新增 | 验证 LDS 相位几何、重复地址及独立 CTA 字访问的计数关系。 |
| [`test_hcu_layout_execution_facts.py`](../../python/test/unit/runtime/test_hcu_layout_execution_facts.py) | 新增 | 验证执行事实的模式开关和按键工作量路径下的候选保留。 |
| [`test_hcu_layout_execution_sources.py`](../../python/test/unit/runtime/test_hcu_layout_execution_sources.py) | 新增 | 检查关闭旧式选举后仍能收集执行证据，并拒绝错误的评分身份。 |
| [`test_hcu_layout_experiment.py`](../../python/test/unit/runtime/test_hcu_layout_experiment.py) | 新增 | 校验命名实验的冻结价表、组合关系和被跳过的校准范围。 |
| [`test_hcu_layout_gap_evidence.py`](../../python/test/unit/runtime/test_hcu_layout_gap_evidence.py) | 新增 | 检查控制流与旧版失败原因的统一分类，防止将预算缺口当作价格。 |
| [`test_hcu_layout_gather_difference.py`](../../python/test/unit/runtime/test_hcu_layout_gather_difference.py) | 新增 | 验证 wave 内 gather 的复制消除、工作差和资源保护。 |
| [`test_hcu_layout_grid_predicate.py`](../../python/test/unit/runtime/test_hcu_layout_grid_predicate.py) | 新增 | 检查 grid 谓词仅特化可证明的一致值，未绑定上下文时跳过。 |
| [`test_hcu_layout_halfword_pricing.py`](../../python/test/unit/runtime/test_hcu_layout_halfword_pricing.py) | 新增 | 对照半字数据的打包和未打包服务量，验证精确价格的优先级。 |
| [`test_hcu_layout_late_matrix.py`](../../python/test/unit/runtime/test_hcu_layout_late_matrix.py) | 新增 | 检查晚阶段矩阵台账中的 dot 和操作数模板，防止向量路径误记矩阵工作。 |
| [`test_hcu_layout_late_ordinary_store.py`](../../python/test/unit/runtime/test_hcu_layout_late_ordinary_store.py) | 新增 | 检查普通 store 在晚阶段的地址重建，以及静态 wave 报价缺失时的处理。 |
| [`test_hcu_layout_late_service.py`](../../python/test/unit/runtime/test_hcu_layout_late_service.py) | 新增 | 检查晚阶段诊断的费率边界、ABI 身份和并发文件输出。 |
| [`test_hcu_layout_launch_argument.py`](../../python/test/unit/runtime/test_hcu_layout_launch_argument.py) | 新增 | 检查启动参数按共享 SSA 和轴复用，防止重复计价。 |
| [`test_hcu_layout_lds_versions.py`](../../python/test/unit/runtime/test_hcu_layout_lds_versions.py) | 新增 | 检验 LDS 版本的本地与跨 wave 依赖、编译期匹配条件。 |
| [`test_hcu_layout_local_catalog.py`](../../python/test/unit/runtime/test_hcu_layout_local_catalog.py) | 新增 | 检查语义价格的局部绑定以及独立寄存器字的发射费用。 |
| [`test_hcu_layout_loop_exchange.py`](../../python/test/unit/runtime/test_hcu_layout_loop_exchange.py) | 新增 | 检查循环内反复同步能否被替代，并保留不受影响的独立工作。 |
| [`test_hcu_layout_loop_operand_span.py`](../../python/test/unit/runtime/test_hcu_layout_loop_operand_span.py) | 新增 | 验证循环中矩阵操作数的读取跨度、尾部 dot 顺序及启用条件。 |
| [`test_hcu_layout_masked_mean.py`](../../python/test/unit/runtime/test_hcu_layout_masked_mean.py) | 新增 | 检查掩码均值模型的平均服务、发射下限和配置隔离。 |
| [`test_hcu_layout_matrix_cost.py`](../../python/test/unit/runtime/test_hcu_layout_matrix_cost.py) | 新增 | 验证等量矩阵工作在相同场景下比较为持平，缺证时保留参考。 |
| [`test_hcu_layout_matrix_pressure.py`](../../python/test/unit/runtime/test_hcu_layout_matrix_pressure.py) | 新增 | 检查矩阵寄存器溢出量按 CTA 计量，以及跨越分配边界的判断。 |
| [`test_hcu_layout_memory_geometry_recovery.py`](../../python/test/unit/runtime/test_hcu_layout_memory_geometry_recovery.py) | 新增 | 检查非零地址相位能否精确恢复，并拒绝无法证明的对齐和几何条件。 |
| [`test_hcu_layout_memory_obligations.py`](../../python/test/unit/runtime/test_hcu_layout_memory_obligations.py) | 新增 | 验证稠密访问、非零相位、存储归属和运行时 Buffer 约束。 |
| [`test_hcu_layout_oob_vnext.py`](../../python/test/unit/runtime/test_hcu_layout_oob_vnext.py) | 新增 | 对照第二版越界补价前后的原生价格，检查补充数据不覆盖既有精确值。 |
| [`test_hcu_layout_opt_core.py`](../../python/test/unit/runtime/test_hcu_layout_opt_core.py) | 新增 | 验证旧导入与核心接口身份一致，保证基础契约不依赖编译器启动。 |
| [`test_hcu_layout_opt_integer_prices.py`](../../python/test/unit/runtime/test_hcu_layout_opt_integer_prices.py) | 新增 | 核验 Wave64 标量服务单位及带符号整数常量除法、余数等价格。 |
| [`test_hcu_layout_opt_package.py`](../../python/test/unit/runtime/test_hcu_layout_opt_package.py) | 新增 | 检查生成器的包内依赖与独立工作进程的启动路径。 |
| [`test_hcu_layout_opt_policy.py`](../../python/test/unit/runtime/test_hcu_layout_opt_policy.py) | 新增 | 验证模型注册约定、策略分派及选回默认时的阶段复用。 |
| [`test_hcu_layout_opt_pricing.py`](../../python/test/unit/runtime/test_hcu_layout_opt_pricing.py) | 新增 | 检查聚合速率、分区间隔与服务价格记录的量纲。 |
| [`test_hcu_layout_opt_release.py`](../../python/test/unit/runtime/test_hcu_layout_opt_release.py) | 新增 | 验证 V1 预设的物理模型绑定、缓存身份和诊断写入异常处理。 |
| [`test_hcu_layout_opt_summary.py`](../../python/test/unit/runtime/test_hcu_layout_opt_summary.py) | 新增 | 检验归档摘要使用实际部署结果，以及命令行读取失败的提示。 |
| [`test_hcu_layout_package_aliases.py`](../../python/test/unit/runtime/test_hcu_layout_package_aliases.py) | 新增 | 验证历史模块别名与正式实现共享身份，避免引入额外依赖。 |
| [`test_hcu_layout_pin_precedence.py`](../../python/test/unit/runtime/test_hcu_layout_pin_precedence.py) | 新增 | 验证 TLE 指定布局、Wave 固定布局和普通启发式之间的优先关系，以及发生冲突时的处理。 |
| [`test_hcu_layout_placement.py`](../../python/test/unit/runtime/test_hcu_layout_placement.py) | 新增 | 检查发射分区放置范围和宽度预选时保留的约束。 |
| [`test_hcu_layout_pressure_scope.py`](../../python/test/unit/runtime/test_hcu_layout_pressure_scope.py) | 新增 | 限定寄存器压力比较的适用宽度，检查同价与无法判定时的默认选择。 |
| [`test_hcu_layout_r17_guard_evidence.py`](../../python/test/unit/runtime/test_hcu_layout_r17_guard_evidence.py) | 新增 | 验证 R17 保护机制关闭和开启时的证据收集及原生投影来源。 |
| [`test_hcu_layout_ranked_memo_search.py`](../../python/test/unit/runtime/test_hcu_layout_ranked_memo_search.py) | 新增 | 检查带排名的记忆化搜索能否保留不同物理方案并正确处理搜索边界。 |
| [`test_hcu_layout_regions.py`](../../python/test/unit/runtime/test_hcu_layout_regions.py) | 新增 | 核对局部区域内的寄存器合并、拆分、容量及除法特殊形式。 |
| [`test_hcu_layout_register_chain.py`](../../python/test/unit/runtime/test_hcu_layout_register_chain.py) | 新增 | 检查寄存器依赖链中对齐、比较和缺少服务分量时的计价边界。 |
| [`test_hcu_layout_register_views.py`](../../python/test/unit/runtime/test_hcu_layout_register_views.py) | 新增 | 验证寄存器视图中的谓词继承与字节索引使用的物理字数。 |
| [`test_hcu_layout_registered_pricing.py`](../../python/test/unit/runtime/test_hcu_layout_registered_pricing.py) | 新增 | 检查注册的分组读取等价格提供者能否调用真实几何分析和资源复核。 |
| [`test_hcu_layout_reinterpret_context.py`](../../python/test/unit/runtime/test_hcu_layout_reinterpret_context.py) | 新增 | 验证重解释视图、底层字节缓存与原生 ABI 对参数类型的约束。 |
| [`test_hcu_layout_scalar_literal_true_mask.py`](../../python/test/unit/runtime/test_hcu_layout_scalar_literal_true_mask.py) | 新增 | 检查恒真标量掩码能否安全复用无掩码价格，保留原标量价表行为。 |
| [`test_hcu_layout_schedule_reuse.py`](../../python/test/unit/runtime/test_hcu_layout_schedule_reuse.py) | 新增 | 验证非相位服务和输入等价时才能共享调度，隔离不同价格域。 |
| [`test_hcu_layout_semantic_services.py`](../../python/test/unit/runtime/test_hcu_layout_semantic_services.py) | 新增 | 核验语义补价默认开关、精确价格优先级及谓词证据不足时的回退。 |
| [`test_hcu_layout_service_domains.py`](../../python/test/unit/runtime/test_hcu_layout_service_domains.py) | 新增 | 检查别名转发和参考结果复用对应的服务范围。 |
| [`test_hcu_layout_slice_warp_local.py`](../../python/test/unit/runtime/test_hcu_layout_slice_warp_local.py) | 新增 | 验证 slice 编码下的 wave 内寄存器归约，排除跨 wave 情况。 |
| [`test_hcu_layout_source_visits.py`](../../python/test/unit/runtime/test_hcu_layout_source_visits.py) | 新增 | 检查共同动态循环的访次计价，确保未能抵消的独有工作仍被保留。 |
| [`test_hcu_layout_special_execution_facts.py`](../../python/test/unit/runtime/test_hcu_layout_special_execution_facts.py) | 新增 | 核对动态掩码、矩阵资源等专项事实从原生位置到候选的映射。 |
| [`test_hcu_layout_tie_order.py`](../../python/test/unit/runtime/test_hcu_layout_tie_order.py) | 新增 | 检查跨度等价时默认布局的稳定顺序及谓词证据何时可以打破平局。 |
| [`test_hcu_layout_transport_estimate.py`](../../python/test/unit/runtime/test_hcu_layout_transport_estimate.py) | 新增 | 验证 LDS 重复搬运按实际次数计费，并与保留的布局转换对应。 |
| [`test_hcu_layout_wave_preset.py`](../../python/test/unit/runtime/test_hcu_layout_wave_preset.py) | 新增 | 检查统一 TTGIR 预设绑定的策略组合及独立分析模式的隔离。 |
| [`test_hcu_layout_wave_supply.py`](../../python/test/unit/runtime/test_hcu_layout_wave_supply.py) | 新增 | 验证保留驻留 wave 时同时满足 CTA 和分区供给条件。 |
| [`test_hcu_layout_width_gates.py`](../../python/test/unit/runtime/test_hcu_layout_width_gates.py) | 新增 | 检查宽度评估依赖的物理证据，防止名义代理成本过早关闭有效比较。 |
| [`test_hcu_linear_row_reduction.py`](../../python/test/unit/runtime/test_hcu_linear_row_reduction.py) | 新增 | 对照线性编码和 blocked 编码的行归约几何，并核查不合法的混合编码。 |
| [`test_hcu_local_direction.py`](../../python/test/unit/runtime/test_hcu_local_direction.py) | 新增 | 验证局部改善必须对齐工作量和日历，放置未知时维持条件限制。 |
| [`test_hcu_local_pricing.py`](../../python/test/unit/runtime/test_hcu_local_pricing.py) | 新增 | 检查局部补价不会破坏原生计价清单，轨迹受限时保留完整计数。 |
| [`test_hcu_local_reduction.py`](../../python/test/unit/runtime/test_hcu_local_reduction.py) | 新增 | 覆盖单 wave 局部归约提案、条件检查和缓存开关。 |
| [`test_hcu_local_weak.py`](../../python/test/unit/runtime/test_hcu_local_weak.py) | 新增 | 验证局部弱占优仍需可保证的正收益，反向工作不能忽略。 |
| [`test_hcu_localized_ties.py`](../../python/test/unit/runtime/test_hcu_localized_ties.py) | 新增 | 检查局部化后确实减少物理工作才可调整同价排序。 |
| [`test_hcu_matrix_conversion.py`](../../python/test/unit/runtime/test_hcu_matrix_conversion.py) | 新增 | 核验展开矩阵乘时不变转换的共享费用和独立配置。 |
| [`test_hcu_matrix_physical_scenarios.py`](../../python/test/unit/runtime/test_hcu_matrix_physical_scenarios.py) | 新增 | 检查高冲突 LDS 写对读取就绪的影响及矩阵操作数排空条件。 |
| [`test_hcu_matrix_service_p19.py`](../../python/test/unit/runtime/test_hcu_matrix_service_p19.py) | 新增 | 覆盖矩阵驻留、尾批、VMEM 增长以及整型指令适用边界。 |
| [`test_hcu_matrix_transport_consensus.py`](../../python/test/unit/runtime/test_hcu_matrix_transport_consensus.py) | 新增 | 检查矩阵与搬运证据是否一致，防止一个有利信号掩盖其他压力。 |
| [`test_hcu_memory_service_p18.py`](../../python/test/unit/runtime/test_hcu_memory_service_p18.py) | 新增 | 验证访存包组和任务增加时的服务范围以及准入阶段如何复用证据。 |
| [`test_hcu_native_proven_visits.py`](../../python/test/unit/runtime/test_hcu_native_proven_visits.py) | 新增 | 对照原生控制流展开的访次证明与单元素掩码工作。 |
| [`test_hcu_nonmatrix_width.py`](../../python/test/unit/runtime/test_hcu_nonmatrix_width.py) | 新增 | 测试非矩阵宽度筛查及活跃工作量导致的压力上限。 |
| [`test_hcu_normal_capacity.py`](../../python/test/unit/runtime/test_hcu_normal_capacity.py) | 新增 | 验证真实共享内存分配器给出的容量和风险复核对冻结结果的复用。 |
| [`test_hcu_normal_local.py`](../../python/test/unit/runtime/test_hcu_normal_local.py) | 新增 | 核对局部传输、矩阵和仅有请求计数时的 Normal 输入边界。 |
| [`test_hcu_normal_matrix_supply.py`](../../python/test/unit/runtime/test_hcu_normal_matrix_supply.py) | 新增 | 区分矩阵模板工作与真实供给证明，检查 Normal 容量依据优先级。 |
| [`test_hcu_normal_physical_cost.py`](../../python/test/unit/runtime/test_hcu_normal_physical_cost.py) | 新增 | 验证溢出费用按所属区域计入，缺少跨 wave 扫描价格时保持未知。 |
| [`test_hcu_normal_pool.py`](../../python/test/unit/runtime/test_hcu_normal_pool.py) | 新增 | 检查冻结池绑定已优化的 Normal 输入，并维持旧版本隔离。 |
| [`test_hcu_normal_resource.py`](../../python/test/unit/runtime/test_hcu_normal_resource.py) | 新增 | 验证原生资源价格与对应 Normal 物理布局身份绑定。 |
| [`test_hcu_normal_scan_order.py`](../../python/test/unit/runtime/test_hcu_normal_scan_order.py) | 新增 | 覆盖扫描排序所需的完整报价，以及修正写回字节数后的结果。 |
| [`test_hcu_normalized_layout_projection.py`](../../python/test/unit/runtime/test_hcu_normalized_layout_projection.py) | 新增 | 检查统一投影如何折叠指针表达式并保留可评分布局。 |
| [`test_hcu_normalized_profile_reuse.py`](../../python/test/unit/runtime/test_hcu_normalized_profile_reuse.py) | 新增 | 检查已规范化价格配置的复用键包含所有必要字段，拒绝无效配置。 |
| [`test_hcu_operand_coverage.py`](../../python/test/unit/runtime/test_hcu_operand_coverage.py) | 新增 | 检验直接读取、独占分阶段加载和整源符号分析的操作数覆盖。 |
| [`test_hcu_ordinary_reference.py`](../../python/test/unit/runtime/test_hcu_ordinary_reference.py) | 新增 | 验证两侧普通布局与参考后缀的重新定价，拒绝未核实的参考方案。 |
| [`test_hcu_ordinary_service_p127.py`](../../python/test/unit/runtime/test_hcu_ordinary_service_p127.py) | 新增 | 检查局部服务区间与公共串行工作相消，缺价时绝对时间保持未知。 |
| [`test_hcu_p1_authority.py`](../../python/test/unit/runtime/test_hcu_p1_authority.py) | 新增 | 验证条件性变宽和均衡比较的证据权限。 |
| [`test_hcu_p210_boundaries.py`](../../python/test/unit/runtime/test_hcu_p210_boundaries.py) | 新增 | 检查 P2.10 紧凑回执与物理包单元坐标的输入边界。 |
| [`test_hcu_p210_decision.py`](../../python/test/unit/runtime/test_hcu_p210_decision.py) | 新增 | 检查 P2.10 终裁的收益方向、同域比较及弱占优准入条件。 |
| [`test_hcu_p210_request_queue.py`](../../python/test/unit/runtime/test_hcu_p210_request_queue.py) | 新增 | 验证返回队列证据不完整时不能当成完整报价，并检查双端点比较。 |
| [`test_hcu_p210_reuse.py`](../../python/test/unit/runtime/test_hcu_p210_reuse.py) | 新增 | 检查相同调度的复用条件及轨迹不匹配时的拒绝。 |
| [`test_hcu_p210_term_reuse.py`](../../python/test/unit/runtime/test_hcu_p210_term_reuse.py) | 新增 | 核验 P2.10C 的加权计价项复用和原顺序重算一致，拒绝跨状态混用。 |
| [`test_hcu_p21_authority.py`](../../python/test/unit/runtime/test_hcu_p21_authority.py) | 新增 | 检查已计价与缺价服务的分流和布局变动后证据的作用范围。 |
| [`test_hcu_p22_paired_exchange.py`](../../python/test/unit/runtime/test_hcu_p22_paired_exchange.py) | 新增 | 核对布局交换的两侧覆盖，未计价包不能自动获得收益。 |
| [`test_hcu_p23_placement.py`](../../python/test/unit/runtime/test_hcu_p23_placement.py) | 新增 | 检查分区上下界守恒，不允许缺失工作被算成零。 |
| [`test_hcu_p24_risk.py`](../../python/test/unit/runtime/test_hcu_p24_risk.py) | 新增 | 复核相反方向的资源权衡、独立风险证据以及稳定排序。 |
| [`test_hcu_p29_completion_delta.py`](../../python/test/unit/runtime/test_hcu_p29_completion_delta.py) | 新增 | 验证更短的调度也可能暴露更长的发射或供给时间，覆盖完成时间差的最终判定。 |
| [`test_hcu_p31_paired_requests.py`](../../python/test/unit/runtime/test_hcu_p31_paired_requests.py) | 新增 | 核对两侧请求的逻辑清单，确保只消除允许的向量表示差异。 |
| [`test_hcu_p32_scalar_pressure.py`](../../python/test/unit/runtime/test_hcu_p32_scalar_pressure.py) | 新增 | 检查指针别名、标量寄存器压力拆分和 lane 计价所需条件。 |
| [`test_hcu_p33_placement.py`](../../python/test/unit/runtime/test_hcu_p33_placement.py) | 新增 | 检查串行化发射分区时保留跨 CU 的独立性，以及可采信的日历来源。 |
| [`test_hcu_p34_paired.py`](../../python/test/unit/runtime/test_hcu_p34_paired.py) | 新增 | 验证只有方向证据时不能推断精确收益幅度。 |
| [`test_hcu_p4_decision.py`](../../python/test/unit/runtime/test_hcu_p4_decision.py) | 新增 | 检查同域候选排序、上限和输入场景不一致时的终裁行为。 |
| [`test_hcu_p4_evidence.py`](../../python/test/unit/runtime/test_hcu_p4_evidence.py) | 新增 | 核对全部场景对收益上下界的限制，检查证据记录与输入序列隔离。 |
| [`test_hcu_p5_paired_paths.py`](../../python/test/unit/runtime/test_hcu_p5_paired_paths.py) | 新增 | 检查共同路径配对排除互斥场景引起的虚假收益或损失。 |
| [`test_hcu_p5_qualification.py`](../../python/test/unit/runtime/test_hcu_p5_qualification.py) | 新增 | 验证统一服务准入与反向审查不依赖试次白名单。 |
| [`test_hcu_path_cost_breakdown.py`](../../python/test/unit/runtime/test_hcu_path_cost_breakdown.py) | 新增 | 验证活跃路径、尾部工作和缺价部分在成本明细中完整分区。 |
| [`test_hcu_pointwise_completion.py`](../../python/test/unit/runtime/test_hcu_pointwise_completion.py) | 新增 | 检查逐元素流的服务和完成时间关系及可比价格条件。 |
| [`test_hcu_prebroadcast.py`](../../python/test/unit/runtime/test_hcu_prebroadcast.py) | 新增 | 覆盖广播前布局的原生识别及证据缺失时的回退。 |
| [`test_hcu_preset_roundtrip.py`](../../python/test/unit/runtime/test_hcu_preset_roundtrip.py) | 新增 | 验证预设在编译与读回间的一致性，并检查并发切换的隔离。 |
| [`test_hcu_queue_direction.py`](../../python/test/unit/runtime/test_hcu_queue_direction.py) | 新增 | 检查请求队列容量与压力端点对收益方向的约束。 |
| [`test_hcu_region_memory.py`](../../python/test/unit/runtime/test_hcu_region_memory.py) | 新增 | 验证区域访存清单分别统计发射、有效载荷与分段请求。 |
| [`test_hcu_register_reduction.py`](../../python/test/unit/runtime/test_hcu_register_reduction.py) | 新增 | 检查纯寄存器归约的额外收益如何受最弱端点和后端证明约束。 |
| [`test_hcu_replicated_reads.py`](../../python/test/unit/runtime/test_hcu_replicated_reads.py) | 新增 | 核验重复读取遇到未知循环时不猜访次，并检查原生局部化变换。 |
| [`test_hcu_resident_bounds_p130.py`](../../python/test/unit/runtime/test_hcu_resident_bounds_p130.py) | 新增 | 验证驻留槽、CTA 周转时间与布局交换阶段的容量界限。 |
| [`test_hcu_rotating_service.py`](../../python/test/unit/runtime/test_hcu_rotating_service.py) | 新增 | 检查轮换供给与等待不能重复计时，并验证每个访次的计量单位。 |
| [`test_hcu_row_lds_capacity_accounting.py`](../../python/test/unit/runtime/test_hcu_row_lds_capacity_accounting.py) | 新增 | 核对共享容量场景保留行 LDS 的发射需求。 |
| [`test_hcu_row_overlap.py`](../../python/test/unit/runtime/test_hcu_row_overlap.py) | 新增 | 检查 CTA 公共预留和每 wave 预留的关系，避免引入无依据的重叠。 |
| [`test_hcu_scalar_store_geometry.py`](../../python/test/unit/runtime/test_hcu_scalar_store_geometry.py) | 新增 | 检查标量存储地址几何，以及不同写回方式之间的工作量权衡。 |
| [`test_hcu_scan_difference.py`](../../python/test/unit/runtime/test_hcu_scan_difference.py) | 新增 | 验证共同扫描抵消与新增搬运计价，识别无法覆盖的工作增长。 |
| [`test_hcu_search_exhaustion_reuse.py`](../../python/test/unit/runtime/test_hcu_search_exhaustion_reuse.py) | 新增 | 核验相同搜索耗尽结果的复用，确保复用后仍报告缺口。 |
| [`test_hcu_secondary_admission.py`](../../python/test/unit/runtime/test_hcu_secondary_admission.py) | 新增 | 验证二次准入的边界条件、显式开关和缓存身份。 |
| [`test_hcu_secondary_overlap.py`](../../python/test/unit/runtime/test_hcu_secondary_overlap.py) | 新增 | 检查二次重叠审查对初次决策与服务范围的影响。 |
| [`test_hcu_service_authority.py`](../../python/test/unit/runtime/test_hcu_service_authority.py) | 新增 | 检查联合比较覆盖全部服务位置，保留局部证据的适用边界。 |
| [`test_hcu_service_binding.py`](../../python/test/unit/runtime/test_hcu_service_binding.py) | 新增 | 检验服务记录缺少实体绑定或轨迹被截断时的拒绝行为。 |
| [`test_hcu_service_precision.py`](../../python/test/unit/runtime/test_hcu_service_precision.py) | 新增 | 验证浮点舍入处理不改变服务区间，并保留资源与计数约束。 |
| [`test_hcu_shared_enumeration.py`](../../python/test/unit/runtime/test_hcu_shared_enumeration.py) | 新增 | 检查共享布局枚举一次只改目标编码，并由最差窗口约束选择。 |
| [`test_hcu_shared_loop_cost.py`](../../python/test/unit/runtime/test_hcu_shared_loop_cost.py) | 新增 | 检查未知循环访次如何作用于所有有符号差值，保护完整计价结论。 |
| [`test_hcu_shared_visit_margin.py`](../../python/test/unit/runtime/test_hcu_shared_visit_margin.py) | 新增 | 检查零访次可持平而活跃时有收益的情况，以及访次与搬运价格绑定。 |
| [`test_hcu_singleton_integer_graph.py`](../../python/test/unit/runtime/test_hcu_singleton_integer_graph.py) | 新增 | 验证原生整数图仅输出满足单例条件的可用表达式。 |
| [`test_hcu_typed_dot_visits.py`](../../python/test/unit/runtime/test_hcu_typed_dot_visits.py) | 新增 | 对照循环和展开形式的矩阵访问次数，检查有符号归纳变量溢出。 |
| [`test_hcu_unified_layout_scoring.py`](../../python/test/unit/runtime/test_hcu_unified_layout_scoring.py) | 新增 | 验证统一布局评分的准入、多个场景的分歧以及保留默认行为。 |
| [`test_hcu_unresolved_supply.py`](../../python/test/unit/runtime/test_hcu_unresolved_supply.py) | 新增 | 检验分区数不变时隐藏的供给损失及实际分区减少的处理。 |
| [`test_hcu_wave_candidate_prefix.py`](../../python/test/unit/runtime/test_hcu_wave_candidate_prefix.py) | 新增 | 检查每档宽度候选前缀预算和旧生成器入口行为。 |
| [`test_hcu_wave_cost.py`](../../python/test/unit/runtime/test_hcu_wave_cost.py) | 新增 | 验证最差已计价场景、未绑定区间和成本比较规则。 |
| [`test_hcu_wave_decision.py`](../../python/test/unit/runtime/test_hcu_wave_decision.py) | 新增 | 检查失败时沿冻结顺序重试，以及专项模型可以提出建议的范围。 |
| [`test_hcu_wave_evidence.py`](../../python/test/unit/runtime/test_hcu_wave_evidence.py) | 新增 | 核对局部证据和动态工作回执的作用范围与诊断输出。 |
| [`test_hcu_wave_issue_rounds.py`](../../python/test/unit/runtime/test_hcu_wave_issue_rounds.py) | 新增 | 检查发射轮次作为局部反证时的限制及依赖敏感性。 |
| [`test_hcu_wave_locality.py`](../../python/test/unit/runtime/test_hcu_wave_locality.py) | 新增 | 覆盖 lane 局部性对精确和有界未知分支的处理以及缓存隔离。 |
| [`test_hcu_wave_matrix_operand_pool.py`](../../python/test/unit/runtime/test_hcu_wave_matrix_operand_pool.py) | 新增 | 检查矩阵操作数候选在受限前缀中的保留与触发条件。 |
| [`test_hcu_wave_memory_layouts.py`](../../python/test/unit/runtime/test_hcu_wave_memory_layouts.py) | 新增 | 验证访存布局域枚举、端口写回和结构需求传播。 |
| [`test_hcu_wave_portfolio.py`](../../python/test/unit/runtime/test_hcu_wave_portfolio.py) | 新增 | 检查紧候选预算下仍能保留不同线程分布的代表布局。 |
| [`test_hcu_wave_register_reduction.py`](../../python/test/unit/runtime/test_hcu_wave_register_reduction.py) | 新增 | 检查寄存器归约轴选择、块参数排除和协调候选生成。 |
| [`test_hcu_wave_risk.py`](../../python/test/unit/runtime/test_hcu_wave_risk.py) | 新增 | 验证独立风险策略、稳定顺序和依赖上下文的保护条件。 |
| [`test_hcu_wave_unified_cost_integration.py`](../../python/test/unit/runtime/test_hcu_wave_unified_cost_integration.py) | 新增 | 检查扩大候选池对已有评分的影响及不同绑定默认的隔离。 |
| [`test_hcu_wave_width_deadline.py`](../../python/test/unit/runtime/test_hcu_wave_width_deadline.py) | 新增 | 验证生成时间边界下已经物化的候选仍可返回。 |
| [`test_hcu_wave_width_preselection.py`](../../python/test/unit/runtime/test_hcu_wave_width_preselection.py) | 新增 | 检查宽度预选的分差、种子证据复用和无明显赢家时的行为。 |
| [`test_hcu_weak_authority.py`](../../python/test/unit/runtime/test_hcu_weak_authority.py) | 新增 | 检查严格占优、弱占优、平局和负收益之间的关系及权限。 |
| [`test_hcu_whole_batch_return.py`](../../python/test/unit/runtime/test_hcu_whole_batch_return.py) | 新增 | 核验整批异构返回与价格清单对账，避免用 SSA 消费者替代实际返回条件。 |
| [`test_hcu_width_cost.py`](../../python/test/unit/runtime/test_hcu_width_cost.py) | 新增 | 验证重复读取、宽度基线和安全前缀对宽度成本比较的影响。 |
| [`test_hcu_width_coupling.py`](../../python/test/unit/runtime/test_hcu_width_coupling.py) | 新增 | 检查共同访次和驻留约束下的宽度比较，覆盖混合批次。 |
| [`test_hcu_width_issue_only.py`](../../python/test/unit/runtime/test_hcu_width_issue_only.py) | 新增 | 检验有效载荷相同时发射压力改善的充分条件及原始报价保护。 |
| [`test_hcu_width_offer.py`](../../python/test/unit/runtime/test_hcu_width_offer.py) | 新增 | 区分全程持平和部分场景有收益的提案，检查弱占优绑定关系。 |
| [`test_hcu_width_secondary.py`](../../python/test/unit/runtime/test_hcu_width_secondary.py) | 新增 | 核对宽度二次比较的重试范围、默认回退与缓存键。 |
| [`test_hcu_width_service_p17.py`](../../python/test/unit/runtime/test_hcu_width_service_p17.py) | 新增 | 验证模运算归约、窄宽度服务及真实比较入口的约束传递。 |
| [`test_hcu_workload_guards.py`](../../python/test/unit/runtime/test_hcu_workload_guards.py) | 新增 | 检查工作量摘要相同但物理服务不同的情况和工作量模型适用前提。 |

### `third_party/hcu/unittest/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`CMakeLists.txt`](../../third_party/hcu/unittest/CMakeLists.txt) | 修改 | 将 Buffer 线性报价和受预算限制的资源需求两组原生单元测试接到 HCU 测试构建。 |
| [`LayoutTuningBudgetDemandTest.cpp`](../../third_party/hcu/unittest/LayoutTuningBudgetDemandTest.cpp) | 新增 | 用重复 grid 任务和资源预留图检查调度预算耗尽后的需求证据，并覆盖非法依赖或时间输入。 |
| [`LayoutTuningBufferLinearTest.cpp`](../../third_party/hcu/unittest/LayoutTuningBufferLinearTest.cpp) | 新增 | 用完整、前缀、分包、稀疏和相位变化的访存样本验证 Buffer 线性报价边界与回退。 |


## 15 文档

### `docs/backend/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`hcu-wave-layout.md`](hcu-wave-layout.md) | 新增 | 按模块列出本次变更的全部文件，标注新增或修改，提供职责说明及源码链接。 |

### `third_party/hcu/`

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| [`LayoutOpt.md`](../../third_party/hcu/LayoutOpt.md) | 新增 | 介绍启用和对照方式，沿编译流程解释各类工作量、证据方向、统一终裁及后端验证。 |
