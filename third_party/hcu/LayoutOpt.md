# HCU 统一布局优化

本说明对应 gfx936 的 `layout-opt-v1` 入口。[逐文件索引](../../docs/backend/hcu-wave-layout.md)覆盖本次提交的构建、运行时、原生实现、模型、价表、工具和测试。先看 [编译入口](backend/compiler_hcu.py)、[搜索流程](backend/layout_opt/pipeline.py)、[终裁](backend/layout_opt/policy/decision.py) 和 [写回](backend/layout_opt/backend/commit.py)，即可追踪一次布局选择。

## 1. 如何启用和对照

使用带 HCU 后端的 FlagTree 安装包。确认包内有 `triton/_C/triton-layout-wave-probe`、`triton/backends/hcu/layout_opt` 和 `triton/backends/hcu/layout_prices`。以下命令在仓库根目录运行，需要恰好一张可见的 gfx936 设备和可用的 PyTorch 环境。

```bash
FLAGTREE_LAYOUT_TUNING_PASS=off python third_party/hcu/tools/layout_opt_smoke.py
FLAGTREE_LAYOUT_TUNING=1 FLAGTREE_LAYOUT_TUNING_PASS=layout-opt-v1 python third_party/hcu/tools/layout_opt_smoke.py
```

同样的环境变量可用于已有的 Triton JIT 程序。显式设置 `off` 才能稳定取得关闭此路径的对照。两个变量均未设置时，满足 [上下文条件](backend/layout_opt/config/runtime.py) 的 gfx936 启动也可能进入 Wave 路径。显式 `layout-opt-v1` 由 [presets.py](backend/layout_opt/config/presets.py) 绑定 TTGIR 预设和 `gfx936-joint-v2`，与冲突的显式实验配置不能混用。配置、目标架构、CTA 数目和已有 pass 会影响路径选择。检查编译返回的元数据以确认实际路径。

## 2. 一次编译经过哪些模块

```text
JIT 参数与缓存身份 ──→ HCU 编译器的 TTGIR 插槽
                             │
           Early TTGIR · 生成候选、收集结构事实
                             │
            固定参考与候选 · 物化、验证、缓存
                             │
                Normal TTGIR · 配对取证
                             │
       ┌──────────┬──────────┴──────────┬──────────┐
     计算指令    访存请求            布局交换    资源供给
       └──────────┴──────────┬──────────┴──────────┘
                             │
             服务时间与依赖调度、局部差分
                             │
               配对证据核验与统一终裁
                             │
               后端试编译、ABI 与资源复核
                             │
               写回通过的布局或保留默认
```

| 阶段 | 主要输入、输出与责任 |
| --- | --- |
| 绑定 | [jit.py](../../python/triton/runtime/jit.py) 和 [config](backend/layout_opt/config/runtime.py) 在缓存查找前绑定启动上下文和有效选项。[compiler_hcu.py](backend/compiler_hcu.py) 管理插槽前后的 pass。 |
| 生成 | [backend/search.py](backend/layout_opt/backend/search.py) 和 [generator](backend/layout_opt/generator/settings.py) 从同一编译输入组织布局、warp 数与合法变体。原生探针处理端口、候选和物化。生成分数用于搜索。 |
| 取证 | [pipeline.py](backend/layout_opt/pipeline.py) 保留参考身份，复用候选经过普通优化后的 Normal TTGIR。[evaluation.py](backend/layout_opt/evaluation.py) 协调计价。早期结构信息和临时地址投影保留各自的来源与适用范围。比较时核对双方的实际 IR 身份。 |
| 计价 | [registry.py](backend/layout_opt/registry.py) 声明提供者，[providers.py](backend/layout_opt/providers.py) 按需加载。[原生分析](lib/TritonHCUGPUTransforms/LayoutTuningAnalytic.cpp) 与 [Python 价格接口](backend/layout_opt/core/pricing.py) 提供工作量、单位、适用域和缺价信息。 |
| 调度 | [scheduling/evaluator.py](backend/layout_opt/scheduling/evaluator.py) 汇总事件的就绪条件、资源供给和队列等待，比较完成时间。整核时间未知时，仅在公共工作和跨区影响均有依据的范围内比较局部差值。 |
| 终裁 | [qualification.py](backend/layout_opt/policy/qualification.py) 检查变动的工作有无时间依据。[decision.py](backend/layout_opt/policy/decision.py) 在统一策略激活时复核同一参考下的提案，生成有序尝试队列并核验许可。 |
| 部署 | [deployment.py](backend/layout_opt/deployment.py) 组织尝试，[validation.py](backend/layout_opt/backend/validation.py) 核验后续编译与 ABI。[commit.py](backend/layout_opt/backend/commit.py) 发布已验证结果，失败时保留回退路径。[report.py](backend/layout_opt/report.py) 记录过程。 |

## 3. 怎样读计价和决策

- **计算与矩阵**。按执行访次估算实际发射工作。矩阵分块、依赖和并行度会改变可同时服务的工作量。依据校准域选择吞吐或延迟依据。
- **访存与交换**。活跃包、分段请求、字节、向量分组描述不同维度。按适用价格估计相应服务，核对同一工作是否已被完整服务价格覆盖。交换还要核对跨 lane、跨 wave 和 LDS 路径。缺价不填零。
- **资源与调度**。驻留、发射容量、带宽和依赖限制各事件能在何时推进。事件可以重叠。等待时间只在暴露于完成路径时影响结果。价格目录见 [layout_prices](backend/layout_prices)，校准绑定见 [experiment.py](backend/layout_opt/config/experiment.py)。
- **配对**。在同一场景、单位和覆盖范围内定义节省量 `D = 参考耗时 − 候选耗时`。例如公共工作完全一致且不会改变跨区域调度时，可直接比较剩余工作。未知访次、地址分布或资源供给会改变差值时需保留相应边界。

[dominance.py](backend/layout_opt/core/dominance.py) 对每个已绑定场景的节省区间取下界 `L_s`。下表说明方向判断。只有证据覆盖完整、候选身份匹配且进入相应准入路径后，结论才可用于终裁。

| 条件 | 解释 |
| --- | --- |
| `min(L_s) > 0` | 所有建模场景都能证明严格节省。 |
| `min(L_s) = 0` 且 `max(L_s) > 0` | 有场景能证明节省，其余场景可证明不退化。弱占优路径还要核对候选间是否存在唯一可选者。 |
| 场景下界包含负值、范围缺失或仅上界为正 | 现有证据无法证明全场景不退化。完整区间全为零时仅能说明持平。 |

例如两个场景节省下界为 `[0, 3]` 周期时满足弱占优。若为 `[-1, 5]`，即使均值为正也有场景可能退化。各专项模型按自身适用域提出证据。原始分数跨域不可直接排序，最终还要经过 [证据检查](backend/layout_opt/core/decision_evidence.py)、[职责检查](backend/layout_opt/policy/authority.py) 和部署验证。调优器的设备计时与静态选型分开记录。

## 4. 如何定位问题

| 现象 | 起点 |
| --- | --- |
| 没进入统一路径 | [runtime.py](backend/layout_opt/config/runtime.py)、[presets.py](backend/layout_opt/config/presets.py)、[cache.py](backend/layout_opt/config/cache.py) |
| 缺少某一宽度或布局 | [width_domain.py](backend/layout_opt/config/width_domain.py)、[generator](backend/layout_opt/generator)、[backend/probe.py](backend/layout_opt/backend/probe.py) |
| 存在候选却缺价 | [diagnostics/pricing.py](backend/layout_opt/diagnostics/pricing.py)、[service_coverage.py](backend/layout_opt/scheduling/service_coverage.py)、[模型索引](../../docs/backend/hcu-wave-layout.md) |
| 专项有收益，最终未采用 | [qualification.py](backend/layout_opt/policy/qualification.py)、[decision.py](backend/layout_opt/policy/decision.py) 中的 `begin`、`resolve`、`seal` 和 `require_permit`，再检查后端验证记录 |
| 需要区分编译、自动调优和执行时间 | [autotuner.py](../../python/triton/runtime/autotuner.py)、[driver.py](backend/driver.py)、[testing.py](../../python/triton/testing.py) |

新增模型优先放入 `layout_opt/models/` 下对应子包，通过注册表和提供者暴露证据。旧的 `layout_*.py` 与 `wave_generator/` 大多用于兼容导入，具体映射见逐文件索引。原生事实提取和合法性检查位于 `include/`、`lib/` 和 `bin/`。单元测试可从 [P2.10 方向核验](../../python/test/unit/runtime/test_hcu_p210_decision.py) 与 [计价项复用](../../python/test/unit/runtime/test_hcu_p210_term_reuse.py) 开始。
