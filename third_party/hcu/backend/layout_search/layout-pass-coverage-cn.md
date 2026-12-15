# HCU 候选构建与官方布局优化的覆盖边界

2026-12-15 · `layout-static.v7` · `hcu-single-region.v5` · gfx936 / Wave64

## 原则

候选图先决定读写、计算、循环字段和显式供数约束。后缀继续执行调度、流水和必要的合法化，不能用另一套启发式直接替换这些决定。下面区分已有选择、保留的优化，以及尚未证明的覆盖。路径相对 `third_party/hcu`。

| 官方逻辑 | 候选侧已具备 | 当前后缀行为 | 覆盖边界 |
|---|---|---|---|
| `OptimizeEpilogue` | `backend/layout_search/heuristics.py` 的 matrix-store 系列，`matrix_frontiers.py` 沿 SSA 投影到 store，`LayoutPlanning.cpp` 的位宽感知转换。可以保留 Blocked 写回、MFMA 直接写回和部分 Linear 写回 | TTIR 候选在第一次 MMA 和规范化后、RLC② 与 Epilogue 前建池。`OptimizeEpilogue.cpp` 只注册 `BypassEpilogueSMEM`，改写逐元素链、指针、mask 与写回编码，未找到可独立保留的非布局子模式。候选后缀跳过它，普通 JIT 沿用原有开关 | 尚未证明覆盖 `chooseMfmaLikeStoreLayout` 的所有 Linear 宽写、单用链组合及其上游供数关系。不能由存在相同编码类型推断全图等价 |
| `AccelerateMatmul` | `matrix` 从官方划分出发，按有效覆盖、每个 wave 工作块的长宽比、M 方向优先的顺序补充均衡划分，与相邻划分去重 | F32DotTC 后直接进入 RLC①，首次 MMA 使用官方参数，随后规范化再建池 | 均衡规则只调整二维 MFMA 已有 wave 总数在 M、N 两轴的分配 |
| `ScheduleLoops::bypassLDS` | `LDSBypass.h` 从 dot 沿 reshape、transpose 反推，跳过转换。候选把全局读取与整条视图链一起写入，指针、掩码、填充值和结果使用同一编码 | 冻结读取只在编码匹配时标记旁路。普通调度可重写读取。新划分检查原布局和目标布局的线程及 wave 连续度，排除跨 wave 广播 | 只为同一循环块中可证明的普通全局读生成独立方案。实际调度仍依赖流水线条件，最终 LDS 访问还受 RDD 等影响 |
| `HoistLayoutConversions`、`ReorderInstructions` | handoff 决定所有权边界 | 两个 Pass 均复用官方实现。循环不变量可上提，单用、跨循环的 DotOperand 转换可再次下沉到使用者前 | 多用和同层使用不触发这条下沉规则 |
| 流水供数及 `ReduceDataDuplication` | `dot_supply.py` 提供不提前物化、按单边、按同一 dot 的双边、按全部已证明边投影；可独立调整私有分配描述符 | `LowerLoops.cpp` 标记新建的中间局部读。`Pipeline.cpp` 展开后仅对单用二维 Blocked→MFMA DotOperand→dot、同块且使用受支持共享编码的链折叠，保留读的位置、memdesc 视图、token 及消费端类型。RDD 继续处理其余必须跨共享内存的转换 | 不枚举跨多个独立 dot 的任意幂集。没有放开多用户、间接供数、专用 MLS 和循环缓冲区的无证明 padding 或 shear |
| Buffer 原子替换与 CSE | 原子语义、类型、物理归属及来源由审计核对 | 为 `hcug.buffer_atomic_rmw` 导出与普通原子一致的逻辑角色，另记录基址和偏移。原子操作种类、语义、scope 和地址空间必须保留。候选末端仍调用 MLIR `createCSEPass()`，用临时 SSA 使用者跟踪实际合并结果，合并来源后移除临时操作 | 不据形状猜测来源，不允许跨写入合并，不扩大可自由修改的原子集合。其余 Pass 删除或拆分角色仍需独立等价证明 |

## 供数选择与回放

`supplyN` 是同一快照与完整赋值下第 N 条符合资格的供数边，N 从 0 开始。枚举时对全部合格边编号，未选中的边也占原编号。只选择第二条时仍叫 `supply1`。这个编号不跨图绑定逻辑 A/B，具体操作数应以 `opIdx` 为准。

`dot_supply.descriptors` 中的 `supplyN` 键集合指定提前投影哪些边，`opN` 表示既有分配。模式名只指定如何调整描述符。例如 `shared-no-phase@supply0` 可作用于仅提前投影第一条的计划，也可作用于双边投影计划。必须同时核对模式和完整描述符集合。`KernelPlan.view_choices`、稀疏 delta、回放和审计均保留这些字段。原生验证会检查指定分配是否存在、来源是否保留、共享编码是否符合承诺。单边证明缺失或来源冲突不会排除其余已证明边。

评分前检查最终 TTGIR 中受约束的分配。续编时自动采集并核对 LLVM 下降中的受约束分配。候选在 LLVM 翻译前照常消解符合条件的类型桥接。

## 单调用候选准入

v7 在原生验证和等价归并完成后，对规范化为单处改动的算子映射执行[静态准入](README.md#admission-of-single-call-edits)。
供数变体从底层别名还原输入配方。完整模式、分配标识和编码共同区分供数路线，跨拓扑 LDS 联合项只与同一快照下的普通赋值配对。
封存清单记录下降前的完整私有域，实际发布规模见 `operator_admission.eligible`。

## v6 下降验证与解释

- 同步循环矩阵乘，W4、3 stages、七规则，完整建池通过 2545 个私有计划和官方基线。326 个等价项归并后有 2220 个算子映射。未提前投影 160，仅第一条 604，仅第二条 480，双边 976。这个样例第一条对应 A，第二条对应 B。
- 另取同一循环的一个 matrix-field 赋值，普通路线和 16 个供数变体全部通过原生验证。加上官方和规划基线，19 项直接模型评分都进入排名。仅 A 的 factory 与其中一个 rotating 方案并列最佳。该对照没有为完整 2220 个映射全部评分。
- 本例未提前物化的 matrix-field 路线从静态 8 个 `local_alloc`、12 个 `local_load` 变为 2 个和 6 个，显式转换仍为 1。编译元数据 LDS 从 10240 B 降为 8192 B，汇编静态 `ds_read` / `ds_write` 合计从 70 降为 42。6 个同步方案在智源设备用两组输入做精确验数和输出保护区检查，全部通过。未作性能结论。
- 异步模型缺项仅做诊断。评分后的 `OptimizeLDSUsage` 和候选提前去重维持原行为。
