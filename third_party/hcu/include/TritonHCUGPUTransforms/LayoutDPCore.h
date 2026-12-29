//===- LayoutDPCore.h - 论文 §3.2.1 的 layout 选择 DP（无 MLIR 依赖） ------===//
//
// 这一层是**纯逻辑**：决策图 + 价表 + 两个求解器。它不 include 任何 MLIR / Triton 头，
// 所以既能被 pass 调用，也能被 `op_microbench/dpcore/main.cpp` 用一份离线 JSON 直接跑
// 起来对拍 —— 离线那一侧有两个独立实现（`selection/dp.py` 前沿表 /
// `selection/dp_paper.py` nice 树四转移），这里必须和它们**逐条同价**，否则"接进编译器
// 之后数变了"会分不清是图建错了还是 DP 写错了。
//
// 输入有两个 JSON（见 `op_microbench/selection/export_prices.py`：
// `export_graph.py`）：
//
//   price   价表：anchors（1-D 实测）+ cells（2-D 精确格子）+ convert（联合实测格）
//   graph   决策图：单元 / 槽位 / 成员项 / 边 / owner
//
// 判优规则（和离线一字不差）：
//   * `unitCost`  = Σ 成员价；任一成员踩洞 → 整个单元不可行（论文的 `C = ∞`，**不回落**成 0）
//   * `convert`   = 联合实测格；查不到 → 洞；负值按 `negativeFloor` 截断
//   * 价 > 洞：`cells` 优先，其次"锚点 + Σ(单轴差值)"，两条轴以上同时动 = `recon-2d`
//
//===--------------------------------------------------------------------===//
#ifndef TRITONHCUGPU_LAYOUTDPCORE_H
#define TRITONHCUGPU_LAYOUTDPCORE_H

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace layoutdp {

//: 价签 / 槽位名 / 单元 key 都是字符串（SSA 名字与价签在离线侧就是字符串）。
using Label = std::string;

//: 价表里一条单轴的"值"：数据落在哪条轴（family）、求解器选的那个价签、锚点用的 seed。
struct AxisVal {
  std::string axis;                  // 价轴 = layout 族（blocked / amd_mfma / …）
  std::string label;                 // 求解器选的价签
  std::string seed;                  // 该轴上的锚点（加性重构的零点）
  std::vector<int64_t> shape;        // 空 = 不限（用 meta.shape 钉的那块）
  //: `tt.dot` 的 `amd_mfma` 项：这个 dot 的 **K**（建图处从操作数形状里挖出来贴的）。
  //: 0 = 不是这条轴 / 挖不到。**不做成 shape 的第三维**：rank-3 的 bmm 累加器本身就是
  //: `(B,M,N)`，用维度数去判断会把它误当成 `(M,N,K)`。
  int64_t dotK = 0;
};

//: 单元的成员 op 的一个自变量项（`instance.Term` 的 C++ 版）。
struct Term {
  std::string axis;
  std::string seed;
  std::vector<int64_t> shape;
  bool isKw = false;                 // `dot_op` 的操作数：kW 由 state 定、parent 由 mma 槽位定
  int slot = -1;                     // `Unit::slots` 的下标；-1 = 这一项没有槽位
  //: `dot_op` 的 `opIdx`（0 = A 是 (M,K)、1 = B 是 (K,N)）；别的族 -1。
  //: 建 `tt.dot` 的成员时用它把 **K** 从操作数的形状里挖出来贴到 `amd_mfma` 项上。
  int dotOpIdx = -1;
  //: 见 `AxisVal::dotK`。
  int64_t dotK = 0;
};

//: 一个成员 op 的定价方式。
struct Member {
  enum Kind {
    Priced,   //: 走价表
    Zero,     //: 论文口径的"对所有 layout 常数"（arith/math/透传），恒 0
    Hole,     //: 对齐失败 / 因子没匹配上 → 整个单元不可行
  };
  std::string op;
  Kind kind = Priced;
  bool inLoop = false;
  bool hasReg = false;
  std::string reg;                   // smem 轴的"另一侧"（"" = 无）
  std::vector<Term> terms;
};

//: 一个槽位 = 一个布局变量（视图/跨 encoding 合并后的代表元）。
struct Slot {
  std::string value;
  std::string seed;                  // 编译器自己选的那个价签
  std::vector<Label> cands;          // 域（已裁；空 = 这个槽位不可动）
};

//: 一个决策单元。
struct Unit {
  std::string key;
  std::string op;
  std::vector<std::string> ins;
  std::vector<std::string> outs;
  std::vector<Slot> slots;
  int mmaSlot = -1;                  // `#mma` 那一格在 `slots` 里的下标（`dot_op` 的 parent）
  std::vector<Member> members;
};

struct Graph {
  std::vector<Unit> units;
  //: u -> 消费者集合（`dp.Graph.edges`；不含反向，`width()` 自己对称化）
  std::map<std::string, std::vector<std::string>> edges;
  //: tensor -> **唯一**产出单元 key（`dp.Graph.owner_of`；同一布局变量只结一次账）
  std::map<std::string, std::string> ownerOf;
};

//: 摊平后的价表。
struct PriceTable {
  double negativeFloor = 0.0;
  std::vector<int64_t> shape;
  double loopWeight = 1.0;
  //: `(op, 族, 寄存器侧, 价签) -> ns`（寄存器侧 "" = None）
  std::map<std::array<std::string, 4>, double> anchors;
  //: `价签 -> 单波覆盖元素数`（sizePerThread×threadsPerWarp×warpsPerCTA）。
  //: 配 `anchorRefElems` 把锚点价按波数缩放（见 `axisValueOf`）。
  std::map<Label, int64_t> anchorCoverage;
  //: `价签 -> 参考元素数`（锚点价在这个 tile 元素数上测的：1-D=256、2-D=64×64）。
  std::map<Label, int64_t> anchorRefElems;
  //: ---- `blocked` 的**每线程元素数**罚项（见 `axisValueOf` / `widthFactor`） ----
  //:
  //: `anchorCoverage` 把 `sizePerThread × threadsPerWarp × warpsPerCTA` **连乘成一个
  //: 标量**，于是 `spt=8,wp=1` 和 `spt=1,wp=8` 同 coverage、在波数折算里完全等价 ——
  //: 而两者的每线程访存宽度差 8 倍。实测每减半宽度慢 4%~14%
  //: （`skip_layer_norm` 8→4 = 1.081x、`add_rms_norm` 8→4 = 1.042x、
  //: `silu_and_mul_with_clamp` 8→4 = 1.053x、`reshape_and_cache_flash` 2→1 = 1.137x）。
  //:
  //: 这一项**只**作用于锚点那条路（`anchors` × 波数折算），**不**作用于 `cells`
  //: 快路径 —— 后者是联合实测值，宽度效应已经量在里面了。也**不**作用于
  //: `mma`/`dot_op`/`shared`：它们没有 `size_per_thread` 这个字段。
  //:
  //: `价签 -> blocked 四维投影`（`spt / threads_per_warp / warps_per_cta / order`）。
  //: 单独拎 `spt` 出来是因为它才是每线程宽度；`tw/wp` 已经在 coverage 里了，
  //: `order` 导出来是留给下一步的 coalescing 项（这一版不用它）。
  std::map<Label, std::map<std::string, std::vector<int64_t>>> anchorFields;
  //: 罚项参考点：一条 128-bit 访存装得下几个元素（8 = 128bit/16bit）。价签不带 dtype，
  //: 取 16-bit 那档当参考 —— 对 fp32 kernel 是**偏保守**方向（少罚一点），不会因为猜错
  //: dtype 把本来合理的候选误杀。`alpha` = "宽度每减半罚多少"：平均每减半 ≈ 1.07 →
  //: `log2(1.07) ≈ 0.098`，取 0.10。**两个常数都在 JSON 里**（`width_ref`），调它们
  //: 不用重编；这两行的默认值只是"表里没写"时的兜底，与 `prices.WIDTH_*` 同值。
  int64_t widthRefElems = 8;
  double widthAlpha = 0.10;
  //: ---- 2-D `blocked` 的**每条访存指令价**（rung）+ 每维波数（见 `axisValueOf`） ----
  //:
  //: 为什么需要：`anchorCoverage` 是 `spt·tpw·wpc` 的**标量积**，于是"怎么拆"被抹平 ——
  //: `tpw=[1,64]`（一行 64 条车道连续）与 `tpw=[32,2]`（一行 2 条车道、盖 32 行）在折算里
  //: 完全等价，而实测**同 shape、同字节数**下两者的整块 store 时间差 **14.5x**
  //: （13.4 ns vs 170.8 ns 每条指令）。价签查表能区分它们，但**只有量过的价签**才有值；
  //: `LayoutDPGraph.cpp` 的裁剪会把拿不到价的候选直接丢掉 → **候选域 = 价表覆盖**，
  //: 这就是"不泛化"的直接机制。这张表把"每条指令的价"写成**地址模式的函数**，
  //: 于是在价表覆盖之外的 `blocked` 价签也能出价。
  //:
  //: 键由 `spt/tpw/wpc/order` 算出（不需要额外信息、与编译器 seed 无关）：
  //:   contigBytes = `spt[1] · elemBytes`       内存最内维（dim1）上每车道的连续字节
  //:   adjLanes    = `order[0]==1 ? tpw[1] : 1`  同一行里地址连续的车道数
  //:   rows        = `tpw[0]·spt[0]`            一条指令覆盖的行数（`order[0]==0` 取负）
  //: 实测（`results/cost_model/rung_table_2d_store.json`，70 个 blocked exact_cover 布局）：
  //: 34 个键 → **6 个档位**（13.5 / 21.6 / 42.9 / 85.6 / 171.0 / 196.9 ns）；留一法预测
  //: 整块 store 时间的**中位误差 0.2%**，把 `order` 那一维去掉最大误差立刻 13x。
  struct RungTable {
    //: `[[contigBytes, adjLanes, rows(带符号), ns], ...]`
    std::vector<std::array<double, 4>> entries;
    //: 找不到键时的兜底价（<= 0 = **不兜底**，仍回退到标量波数口径）
    double fallbackNs = 0.0;
    bool empty() const { return entries.empty(); }
  };
  //: `"op|族" -> 分档表`
  std::map<std::string, RungTable> rungs;
  //: `"op|族" -> 校正比`：分档表是在 store 微内核上量的"每条指令"价，锚点价是"整段循环"
  //: 价 —— 两者同量纲（都是时间）但差一个常数。导出侧按同族里**有锚点**的价签取
  //: `锚点 / (参考波数 × rung)` 的中位比值。缺键 = 1.0。
  std::map<std::string, double> rungCalib;
  //: 分档表的元素字节宽（表在哪个 dtype 上量的）；缺键 = 2（f16）。
  int64_t rungElemBytes = 2;
  //: `价签 -> 参考波数`：锚点价那块 tile 上**每线程要发几条指令**
  //: （= `∏_d ⌈refextent_d/cover_d⌉ × spt[0]·⌈spt[1]/vecElems⌉`）。
  //: 配 `anchorCoverage` 用：有它就按"每维波数 × 每波指令数"折算，没有就退回老标量口径。
  //: 为什么不能自己从 `anchorRefElems` 反算：那只是**元素数**，除不尽时每维怎么取整看不出来。
  std::map<Label, int64_t> anchorRefWaves;
  //: `(phase, 排序去重后的 "族:价签" 串) -> ns`；键用 `cellKey()` 拼
  std::map<std::string, double> cells;
  //: `(src族, src价签, dst族, dst价签) -> ns`
  std::map<std::array<std::string, 4>, double> convert;
  std::map<Label, std::string> labelFamily;
  //: `族 -> [价签]`：槽位的候选集合（已减正确性门）。pass 侧按 encoding 定族之后取它。
  std::map<std::string, std::vector<std::string>> domains;
  std::map<std::string, std::set<std::string>> axisSource;     // op -> 族集合
  std::map<std::string, std::string> primaryAxis;
  std::map<std::string, std::string> phaseOf;
  std::set<std::pair<std::string, std::string>> regAxes;
  //: ---- `tt.dot`/`amd_mfma` 的**白算倍率**（见 `axisValueOf` / `mmaWasteFactor`） ----
  //:
  //: 老口径卖的锚点价是"一个 64×64×64 的 tt.dot 的整段斜率"，它随形状/`warpsPerCTA`
  //: 一变就不成立（微内核那块 64×64 上四种 `warpsPerCTA` 都整除，**"白算"那一格在价表
  //: 里从来没出现过**）。求解器用的是**比值**：
  //:
  //:     T = 锚点 × (num_warps · ⌈⌈M/wM⌉/iM⌉ · ⌈⌈N/wN⌉/iN⌉) / (⌈M/iM⌉ · ⌈N/iN⌉)
  //:
  //: 可行（整除）时倍率 ≡ 1，等价于老口径；只在 warp 区域比一条指令还窄时 > 1。
  //: `mmaLayout` 给每条款 mma 价签的 `[wM, wN, iM, iN]`（运行时用不了 `label_fields`：
  //: `axisValueOf` 手里没有 `LabelTable`）。K 由建图处贴在 `Term::dotK`/`AxisVal::dotK`
  //: 上（它进分母/分子的 `⌈K/iK⌉` 那部分会约掉，留着是为了确认"这条项是 dot 的累加器"）。
  //:
  //: `mmaUnitNs`（≈0.086 ns / 16×16×16 等效单位）**只作标定记录**：求解器不用这个绝对
  //: 值（那会和"整段循环价"的锚点混量纲），它只用来核对"时间 ∝ mma 工作量"这条前提。
  std::optional<double> mmaUnitNs;
  std::map<Label, std::vector<int64_t>> mmaLayout;
  //: 报告用：这个 op 的哪条轴是 T5 / P5B（不参与判优）
  std::map<std::string, std::map<std::string, std::string>> axisKind;
};

//: `PriceTable::cells` 的键：`phase` + 排序去重后的 `(族, 价签)` 对。
std::string cellKey(const std::string &phase,
                    const std::vector<std::pair<std::string, std::string>> &pairs);

//: 单条项对齐的价（`Solver::axisValue` 的自由函数版）。**建图时给候选打分也要用它**：
//: "这一版启发式 DP"按 `(本单元成员 op, 轴, 候选价签)` 查锚点，只留 top-k。
std::optional<double> axisValueOf(const PriceTable &price, const std::string &op,
                                  const std::string &family, const Label &label,
                                  const std::vector<int64_t> &shape,
                                  const std::string &reg,
                                  int64_t dotK = 0);

//: `{单元 key: {槽位: 价签}}`（解 / 参考解都用它）。
using Assignment = std::map<std::string, std::map<std::string, std::string>>;

//: 前沿表 DP（= `dp.py` 的等价形式）。`assign` 是 `{单元 key: {槽位: 价签}}`。
struct SolveResult {
  double cost = 0.0;                 // `inf` = 不可行
  std::map<std::string, std::map<std::string, std::string>> assign;
  size_t transitions = 0;            //: 枚举过的 (状态 × 单元状态) 对数，报告复杂度用
  size_t holes = 0;                  //: 因为踩洞被丢掉的状态数
};

class Solver {
public:
  Solver(const Graph &graph, const PriceTable &price)
      : graph(graph), price(price) {}

  //: 单元价：Σ 成员价；任一成员是洞 → `nullopt`。
  std::optional<double>
  unitCost(const Unit &unit,
           const std::map<std::string, std::string> &state) const;

  //: `ttg.convert_layout` 的价：由 DP 发现"产出 ≠ 请求"时现算。
  std::optional<double> convert(const Label &src, const Label &dst) const;

  //: 单条项对齐的价（`axisValue`）：拿不到 = 洞。
  std::optional<double> axisValue(const std::string &op, const std::string &family,
                                  const Label &label,
                                  const std::vector<int64_t> &shape,
                                  const std::string &reg,
                                  int64_t dotK = 0) const;

  //: `price_terms` 的等价实现：cells 优先 → 锚点 + Σ(单轴差值) → 负值截断。
  std::optional<double>
  priceTerms(const std::string &op, const std::vector<AxisVal> &terms,
             const std::string &reg) const;

  //: 前沿表 DP（带回溯）。`dp.DP.solve()` 的等价实现。
  SolveResult solve() const;

  //: 论文口径的 nice 树四转移（`dp_paper.DPPaper.solve()`）：只算最优价，用于对拍。
  double solveNiceTree() const;

  //: ---- 论文 §4.1 的两个基线（和 DP 共用同一套价与记账） --------------------
  //: `Local`：每个算子**独立**取算子价最小，**完全忽略 transpose（convert）成本**
  //:   （论文原话："ignoring transpose costs entirely"）。
  SolveResult solveLocal() const;
  //: `Greedy`：① 按**拓扑序**依次定，每步最小化"算子价 + 到**已定前驱**的 convert"；
  //:   ② 再做迭代改进 —— 逐个槽位对**总目标**做最优响应，直到单点改动不再下降
  //:   （论文原话："refined iteratively ... until no single-operator change yields an
  //:   improvement"，模仿 XLA）。
  SolveResult solveGreedy(unsigned maxRounds = 8) const;
  //: 一个**完整 assignment** 的目标值：Σ 单元价 + 在 owner 处结账的 convert。
  //: 记账和 `solve()` 逐字相同，所以"回代成本 == DP 报的成本"这条闸门对基线也成立。
  double costOf(const Assignment &assign) const;
  //: 代价拆成两笔：**算子价**（Σ `unitCost`）与 **convert**（在 owner 处结账）。
  //: 为什么要拆：论文的 Local **故意不看** convert，于是它很容易落进"没测过的搬运格子"，
  //: 整条 assignment 的目标值就是 `∞`（实测 mm/bmm/addmm 三个都是）。有了拆分才能说清
  //: "它的算子价是 X，代价全在 transpose 上（而且那一格没测过）"。
  struct CostBreakdown {
    double opCost = 0.0;        //: Σ 单元价（`inf` = 有洞）
    double convertCost = 0.0;   //: Σ convert（`inf` = 有未测过的搬运）
    double total() const { return opCost + convertCost; }
  };
  CostBreakdown breakdown(const Assignment &assign) const;
  //: `assign` 每个单元都在、且每个成员都能定价（没有洞）→ 可行。
  bool feasible(const Assignment &assign) const;

  //: min-fill 消元序（`dp.Graph.width()`）：`width()` = 最大前沿。
  std::pair<std::vector<std::string>, size_t> eliminationOrder() const;

  mutable size_t opCalls = 0;        //: 报告用：真的调了多少次单元价

private:
  //: 单元 -> 槽位 -> 候选（笛卡尔积）；行按 `slots` 下标对齐。
  static std::vector<std::vector<std::string>> statesOf(const Unit &unit);
  //: `state` -> 按 `slots` 下标对齐的取值向量（空串 = 没选）。
  static std::vector<std::string>
  slotLabels(const Unit &unit,
             const std::map<std::string, std::string> &state);
  //: 求解器真正会拿去查表的 `dot_op` 价签（kW 取 state、parent 取单元的 mma 槽位）。
  static std::string dotOpLabel(const Unit &unit,
                                const std::vector<std::string> &state,
                                const std::string &label);
  //: 跨槽约束：同一个单元两个操作数的 kWidth 必须相等，否则整单元不可行。
  static bool kwMismatch(const Unit &unit, const std::vector<std::string> &state);
  const Unit *unitByName(const std::string &key) const;
  //: convert 的**两跳代理**（见 `.cpp` 里那段"三级查找"的说明）：一端是 `dot_op` /
  //: `swizzled_shared` 时，那条搬运在最终管线里由 smem 往返实现，价 = 两跳实测锚点之和。
  std::optional<double> convertViaSmem(const std::string &srcFam, const Label &src,
                                       const std::string &dstFam,
                                       const Label &dst) const;

  const Graph &graph;
  const PriceTable &price;
};

//: `assign` 的一行 -> "槽位=价签" 的可读串（dump / 日志用）。
std::string formatAssign(
    const std::map<std::string, std::map<std::string, std::string>> &assign);

} // namespace layoutdp

#endif // TRITONHCUGPU_LAYOUTDPCORE_H
