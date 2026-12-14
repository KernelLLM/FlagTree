# HCU 候选构建与官方布局优化的覆盖边界

2026-12-15 · `layout-static.v5` · `hcu-single-region.v3` · gfx936 / Wave64

## 原则

候选图先决定读写、计算、循环字段和显式供数约束。后缀继续执行调度、流水和必要的合法化，不能用另一套启发式直接替换这些决定。下面区分已有选择、保留的优化，以及尚未证明的覆盖。路径相对 `third_party/hcu`。

| 官方逻辑 | 候选侧已具备 | 当前后缀行为 | 覆盖边界 |
|---|---|---|---|
| `OptimizeEpilogue` | `backend/layout_search/heuristics.py` 的 matrix-store 系列，`matrix_frontiers.py` 沿 SSA 投影到 store，`LayoutPlanning.cpp` 的位宽感知转换。可以保留 Blocked 写回、MFMA 直接写回和部分 Linear 写回 | 生产 `mma` 切点早于 RLC② 与 Epilogue。`OptimizeEpilogue.cpp` 只注册 `BypassEpilogueSMEM`，改写逐元素链、指针、mask 与写回编码，未找到可独立保留的非布局子模式。继续跳过它。普通 JIT 及显式晚切点诊断沿用原有开关 | 尚未证明覆盖 `chooseMfmaLikeStoreLayout` 的所有 Linear 宽写、单用链组合及其上游供数关系。不能由存在相同编码类型推断全图等价 |
| `ScheduleLoops::bypassLDS` | 矩阵 fragment、低 K 位、联合读者、线性分布以及传播器的视图推导，可产生直接供数选择 | `ScheduleLoops.cpp` 将反推独立为 `inferBypassEncoding`。冻结的单用读取只在视图链单用、反推的分布编码与既定编码严格相同的情况下使用绕过标记。不会重新生成 load，其他布局继续原调度。普通路径仍检查合并访存并可改写布局 | `_matrix_suppliers` 不任意穿越 reshape / transpose，原生传播也需合法关系。没有证明每种可逆视图链的官方旁路编码都能到达。物理等价而名义编码不同的情况保持保守。未提前物化不保证绕过 LDS |
| `HoistLayoutConversions`、`ReorderInstructions` | handoff 能决定所有权边界，候选包含端口转换关系 | 保留两个调度 Pass。只对 Hoist 实际提到循环外的冻结 DotOperand 转换记录临时标记，`sinkDotConversion` 消费标记并跳过反向下沉。其余指令重排、序言读、转置搬移继续执行 | 当前没有独立枚举转换的每种循环深度和活跃期。两种布局相同也可能有不同寄存器压力 |
| 流水供数及 `ReduceDataDuplication` | `dot_supply.py` 提供不提前物化、按单边、按同一 dot 的双边、按全部已证明边投影；可独立调整私有分配描述符 | `LowerLoops.cpp` 标记新建的中间局部读。`Pipeline.cpp` 展开后仅对单用二维 Blocked→MFMA DotOperand→dot、同块且使用受支持共享编码的链折叠，保留读的位置、memdesc 视图、token 及消费端类型。RDD 继续处理其余必须跨共享内存的转换 | 不枚举跨多个独立 dot 的任意幂集。没有放开多用户、间接供数、专用 MLS 和循环缓冲区的无证明 padding 或 shear |
| Buffer 原子替换与 CSE | 原子语义、类型、物理归属及来源由审计核对 | 为 `hcug.buffer_atomic_rmw` 导出与普通原子一致的逻辑角色，另记录基址和偏移。原子操作种类、语义、scope 和地址空间必须保留。候选末端仍调用 MLIR `createCSEPass()`，用临时 SSA 使用者跟踪实际合并结果，合并来源后移除临时操作 | 不据形状猜测来源，不允许跨写入合并，不扩大可自由修改的原子集合。其余 Pass 删除或拆分角色仍需独立等价证明 |

## 供数选择与回放

`supplyN` 是同一快照与完整赋值下第 N 条符合资格的供数边，N 从 0 开始。枚举时对全部合格边编号，未选中的边也占原编号。只选择第二条时仍叫 `supply1`。这个编号不跨图绑定逻辑 A/B，具体操作数应以 `opIdx` 为准。

`dot_supply.descriptors` 中的 `supplyN` 键集合指定提前投影哪些边，`opN` 表示既有分配。模式名只指定如何调整描述符。例如 `shared-no-phase@supply0` 可作用于仅提前投影第一条的计划，也可作用于双边投影计划。必须同时核对模式和完整描述符集合。`KernelPlan.view_choices`、稀疏 delta、回放和审计均保留这些字段。原生验证会检查指定分配是否存在、来源是否保留、共享编码是否符合承诺。单边证明缺失或来源冲突不会排除其余已证明边。

## 验证与解释

- 同步循环矩阵乘，W4、3 stages、七规则，完整建池通过 2545 个私有计划和官方基线。326 个等价项归并后有 2220 个算子映射。未提前投影 160，仅第一条 604，仅第二条 480，双边 976。这个样例第一条对应 A，第二条对应 B。
- 另取同一循环的一个 matrix-field 赋值，普通路线和 16 个供数变体全部通过原生验证。加上官方和规划基线，19 项直接模型评分都进入排名。仅 A 的 factory 与其中一个 rotating 方案并列最佳。该对照没有为完整 2220 个映射全部评分。
- 本例未提前物化的 matrix-field 路线从静态 8 个 `local_alloc`、12 个 `local_load` 变为 2 个和 6 个，显式转换仍为 1。编译元数据 LDS 从 10240 B 降为 8192 B，汇编静态 `ds_read` / `ds_write` 合计从 70 降为 42。6 个同步方案在智源设备用两组输入做精确验数和输出保护区检查，全部通过。未作性能结论。
- 先前的窄化写回诊断中，开启 Epilogue、限制 W4、关闭 shared 后，早切点和晚切点有 119、65 个入排方案，仅 21 份去调试位置的终态 IR 相同。晚侧独有 44 份说明覆盖不能按布局名称判断。该数字来自 v4 对照，未作为 v5 回归通过数。
- 异步模型缺项仅做诊断。评分后的 `OptimizeLDSUsage` 和候选提前去重维持原行为。
