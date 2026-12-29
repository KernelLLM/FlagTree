//===- LayoutDPCore.cpp - layout 选择 DP（无 MLIR 依赖） -----------------===//
//
// 逐条对齐的四个离线参照物：
//   `selection/prices.py::PriceTable.price_terms`  -> `Solver::priceTerms`
//   `selection/dp_price.py::PriceAdapter`          -> `Solver::unitCost` / `convert`
//   `selection/dp.py::DP.solve`                    -> `Solver::solve`（前沿表，带回溯）
//   `selection/dp_paper.py::DPPaper.solve`         -> `Solver::solveNiceTree`（论文四转移）
//
// `op_microbench/dpcore/main.cpp` 会在 mm/bmm/addmm 上把这两条路和 Python 的最优价
// 逐条对数；任何一处口径走偏都会在那里露出来。
//
//===--------------------------------------------------------------------===//

#include "TritonHCUGPUTransforms/LayoutDPCore.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace layoutdp {

namespace {

constexpr char kUnitSep = '\x1f';   // 状态里各 tensor 之间
constexpr char kItemSep = '\x1e';   // 一个集合里的各元素之间
constexpr char kPairSep = '\x1d';   // 一个 tensor 的字段之间
constexpr char kNoneByte = '\x1c';  // "没有值"的占位（价签里不可能出现这些控制符）

//: `DPCORE_DEBUG=1` 时把"为什么这条状态不可行"打到 stderr —— 图上口径走偏时，
//: 没有这个就只能看见一个 `INF`。默认关（热路径上每次多一次 `getenv` 是浪费）。
bool debugEnabled() {
  static const bool on = std::getenv("DPCORE_DEBUG") != nullptr;
  return on;
}

std::string join(const std::vector<std::string> &parts, char sep) {
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i)
      out.push_back(sep);
    out += parts[i];
  }
  return out;
}

//: 按 `sep` 切分（`""` -> 空 vector）。
std::vector<std::string> split(const std::string &text, char sep) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : text) {
    if (c == sep) {
      out.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  out.push_back(cur);
  return out;
}

//: `dop_op_<opIdx>_k_w<kWidth>@<parent>` 的解析（和 `dp_price._DOT_OP_RE` 同一条）。
struct DotOpLabel {
  bool ok = false;
  std::string opIdx;
  std::string kW;
  std::string parent;
};

DotOpLabel parseDotOp(const std::string &label) {
  DotOpLabel out;
  const std::string pre = "dop_op_";
  if (label.compare(0, pre.size(), pre) != 0)
    return out;
  size_t from = pre.size();
  size_t mid = label.find("_k_w", from);
  if (mid == std::string::npos)
    return out;
  size_t k0 = mid + 4;
  size_t at = label.find('@', k0);
  if (at == std::string::npos)
    return out;
  out.opIdx = label.substr(from, mid - from);
  out.kW = label.substr(k0, at - k0);
  out.parent = label.substr(at + 1);
  out.ok = !out.opIdx.empty() && !out.kW.empty();
  return out;
}

} // namespace

std::string cellKey(const std::string &phase,
                    const std::vector<std::pair<std::string, std::string>> &pairs) {
  std::vector<std::string> items;
  items.reserve(pairs.size());
  for (const auto &p : pairs)
    items.push_back(p.first + ":" + p.second);
  std::sort(items.begin(), items.end());
  items.erase(std::unique(items.begin(), items.end()), items.end());
  return phase + kUnitSep + join(items, kItemSep);
}

std::optional<double>
Solver::axisValue(const std::string &op, const std::string &family,
                  const Label &label, const std::vector<int64_t> &shape,
                  const std::string &reg, int64_t dotK) const {
  return axisValueOf(price, op, family, label, shape, reg, dotK);
}

namespace {

//: `tt.dot` 的 `amd_mfma` 项：**白算倍率**，只在"warp 区域不是指令块整数倍"时 > 1。
//:
//:     factor = num_warps · ⌈⌈M/wM⌉/iM⌉ · ⌈⌈N/wN⌉/iN⌉  ÷  ⌈M/iM⌉ · ⌈N/iN⌉
//:
//: 分子是**每个 warp 实际要发的整指令块数 × warp 数**（warp 区域比一条指令窄时，
//: 那条指令仍要发满，多出来的是白算），分母是"理想工作量"（每 warp 恰好铺满时两者相等，
//: factor ≡ 1）。
//:
//: 为什么需要：老口径卖的锚点价是"一个 64×64×64 的 tt.dot 的整段斜率"，而微内核那块
//: 64×64 上四种 `warpsPerCTA` **都整除** —— "白算"这一格从来没进过价表。换个形状就漏
//: （实测 vLLM MoE：`[1,4]/[2,2]/[4,1]` 在 16×64 上要发 1×/2×/4× 的 mmac，时间
//: +0%/+18.7%/+33.7%，而锚点价把它们判成一样）。
//:
//: 为什么是**乘锚点**而不是换成 `单价 × 工作量`：锚点是"整段循环"（含 GM 载入 + smem
//: 往返 + dot）的价，而单价是纯 mma 的价 —— 两者**不同量纲**，直接取 max 会把整段里
//: 非 mma 的那部分丢掉。乘比值则保持同一量纲，且可行时恒等（不碰老口径的相对排序：
//: 实测 w8 的 mm 靠 `[2,4] → [4,2]` 那点差挑出 −4.9%，那两条的 `factor` 都是 1，
//: 排序原样保留）。单价 `mmaUnitNs`（≈0.086 ns/单位）是这条比值的实测依据：
//: 88 行里"时间 ÷ 工作量"的离散只有 ±4%，所以"时间 ∝ 工作量"成立。
//:
//: `dotK > 0` 才说明这一项是 `tt.dot` 的累加器项 **且** K 挖到了（建图处贴的）。
//: 不能拿"shape 是 3 维"当判据：rank-3 的 bmm 累加器本身就是 `(B,M,N)`。
std::optional<double> mmaWasteFactor(const PriceTable &price, const Label &label,
                                     const std::vector<int64_t> &shape, int64_t dotK) {
  if (dotK <= 0 || shape.size() < 2)
    return std::nullopt;
  auto ml = price.mmaLayout.find(label);
  if (ml == price.mmaLayout.end() || ml->second.size() < 4)
    return std::nullopt;
  auto ceilDiv = [](int64_t a, int64_t b) { return b > 0 ? (a + b - 1) / b : a; };
  const int64_t wM = ml->second[0], wN = ml->second[1];
  const int64_t iM = ml->second[2], iN = ml->second[3];
  if (wM <= 0 || wN <= 0 || iM <= 0 || iN <= 0)
    return std::nullopt;
  //: M/N 取**最后两维**：rank-2 是 `(M,N)`、rank-3（bmm）是 `(B,M,N)`。
  const int64_t M = shape[shape.size() - 2], N = shape[shape.size() - 1];
  //: 整除判据和编译器自己的 assert 同一条：`M % (wM·iM) == 0 && N % (wN·iN) == 0`
  //: （`AccelerateHCUMatmul.cpp::chooseMfmaInstruction`）。seed 必然满足 → 倍率 1 →
  //: 这条修正**永远不会**盖到 seed 上，只在候选"白算"时把它按倍数抬高。
  if (M % (wM * iM) == 0 && N % (wN * iN) == 0)
    return 1.0;
  const int64_t tiles = ceilDiv(ceilDiv(M, wM), iM) * ceilDiv(ceilDiv(N, wN), iN);
  const int64_t ideal = ceilDiv(M, iM) * ceilDiv(N, iN);
  if (ideal <= 0)
    return std::nullopt;
  return static_cast<double>(wM * wN) * static_cast<double>(tiles) /
         static_cast<double>(ideal);
}

//: `blocked` 的**每线程元素数**罚项（见 `PriceTable::anchorFields` / `widthRefElems`）。
//:
//: 为什么需要：锚点价是在"整块 tile"上量的，而 `axisValueOf` 下面又把它按
//: `ceil(N/coverage)` 的**波数**折算 —— 分子分母里的 coverage 对消，价对
//: `sizePerThread` 于是几乎不敏感（`anchorCoverage` 把 `spt×tw×wp` 连乘成一个标量，
//: `spt=8,wp=1` 与 `spt=1,wp=8` 在折算里完全等价，而两者每线程访存宽度差 8 倍）。
//: 结果是 DP 会把 `spt=8` 换成 `spt=4`（实测 `skip_layer_norm` 慢 8.1%、
//: `silu_and_mul_with_clamp` 慢 5.3%、`add_rms_norm` 慢 4.2%、
//: `reshape_and_cache_flash` 2→1 慢 12~14%）。
//:
//: 形式：`max(1, ref / spt)^alpha`，`ref = 128bit/16bit = 8`、`alpha = 0.10`
//: （平均每减半宽度 ≈ 1.07 → `log2(1.07) ≈ 0.098`）。**只查得到 `spt` 字段的
//: `blocked` 价签**才可能 ≠ 1：`mma`/`dot_op`/`shared` 没有这个字段，`spt ≥ ref`
//: 的也返回 1.0（128-bit 之后实测走平，不该再奖励）。
//:
//: **不**作用于 `cells` 那条快路径（联合实测值里宽度效应已经量进去了）—— 和
//: `prices.PriceTable.width_factor` 的分工一字不差。
double widthFactor(const PriceTable &price, const Label &label) {
  auto it = price.anchorFields.find(label);
  if (it == price.anchorFields.end())
    return 1.0;
  auto spt = it->second.find("size_per_thread");
  if (spt == it->second.end() || spt->second.empty())
    return 1.0;
  int64_t width = 1;
  for (int64_t v : spt->second)
    width *= v;
  if (width <= 0 || width >= price.widthRefElems || price.widthRefElems <= 0)
    return 1.0;
  return std::pow(static_cast<double>(price.widthRefElems) /
                      static_cast<double>(width),
                  price.widthAlpha);
}

//: `blocked` 价签的**每维一波覆盖**（`spt[d]·tpw[d]·wpc[d]`）。非 `blocked`、或字段
//: 一维对不上（rank 不一致）时返回 `nullopt`，调用方回退到老标量口径。
//:
//: 为什么必须按维拆开：`anchorCoverage` 是这三个数组的**连乘**，`tpw=[1,64]`（一行 64
//: 条车道连续）与 `tpw=[32,2]`（一行 2 条车道、每次指令盖 32 行）连乘结果相同，而实测
//: 同 shape 同字节数下两者的整块 store 时间差 **14.5x**（13.4 ns vs 170.8 ns/指令）。
std::optional<std::vector<int64_t>>
coverDimsOf(const PriceTable &price, const Label &label, size_t rank) {
  auto it = price.anchorFields.find(label);
  if (it == price.anchorFields.end())
    return std::nullopt;
  auto get = [&](const char *k) -> const std::vector<int64_t> * {
    auto f = it->second.find(k);
    return f == it->second.end() ? nullptr : &f->second;
  };
  const auto *spt = get("size_per_thread");
  const auto *tpw = get("threads_per_warp");
  const auto *wpc = get("warps_per_cta");
  if (!spt || !tpw || !wpc || rank == 0 || spt->size() != rank ||
      tpw->size() != rank || wpc->size() != rank)
    return std::nullopt;
  std::vector<int64_t> cover(rank, 1);
  for (size_t d = 0; d < rank; ++d)
    cover[d] = (*spt)[d] * (*tpw)[d] * (*wpc)[d];
  return cover;
}

//: 一条 128-bit 访存装得下几个元素（f16 → 8、f32 → 4）。价签不带 dtype，按分档表
//: 自己量在哪个 dtype 上（`rung_elem_bytes`）推，与 `widthRefElems` 同一套口径。
int64_t vecElemsOf(const PriceTable &price) {
  const int64_t e = price.rungElemBytes > 0 ? price.rungElemBytes : 2;
  return std::max<int64_t>(1, 16 / e);
}

//: 一次 CTA 迭代里每个线程要发几条指令：`spt[0]·⌈spt[1]/vecElems⌉`。
//: 寄存器块是 `spt[0]×spt[1]`，而内存最内维恒为 dim1（行主序），所以向量是按 dim1 的
//: 连续段切的 —— 与 `order` 无关（`order` 只改**车道→地址**的映射，不改每线程的寄存器块）。
//: 实测锚定：70 个 blocked exact_cover 价签上
//: `∏_d⌈extent_d/cover_d⌉ × spt[0]·⌈spt[1]/8⌉` 与实测 `isa_per_op` **70/70 相符**。
std::optional<int64_t> instrPerWaveOf(const PriceTable &price, const Label &label) {
  auto it = price.anchorFields.find(label);
  if (it == price.anchorFields.end())
    return std::nullopt;
  auto f = it->second.find("size_per_thread");
  if (f == it->second.end() || f->second.size() < 2)
    return std::nullopt;
  const int64_t s0 = f->second[0];
  const int64_t s1 = f->second[1];
  const int64_t vec = vecElemsOf(price);
  return s0 * ((s1 + vec - 1) / vec);
}

//: 波数（每线程要发几轮）。**每维取整**：`∏_d ⌈extent_d/cover_d⌉`；`cover` 空时退回
//: **扁平**的 `⌈∏extent/coverFlat⌉`。
//:
//: 两者在所有"每维整除"的场景下**恒等**：我们量过的 230 个价签全是这种，64×64 → 128×128
//: 两档 160 个标签的实测指令数比**恰好都是 4.00**，两种口径给出同一个 4.00。只有**除不尽**
//: 时才分开 —— 扁平式假设多出来的那截还能和别的维拼起来，而
//: `BlockedEncodingAttr::toLinearLayout` 是**每维**各自 `identity1D` 扩到 extent 的，
//: 除不尽时那一维得开满一整块 → 每维式才是编译器真实的迭代数，方向是**抬价**。
//: 真实算子的 N（11008 这类）恰恰除不尽，所以这条对 DP 是"别把除不尽当便宜"。
//: 注意：目前还没有非整除 shape 的实测能标定它的**幅度**，只有语义依据。
int64_t wavesOf(const std::vector<int64_t> &shape, const std::vector<int64_t> &cover,
                int64_t coverFlat) {
  //: **闸门**：只要有一维 `cover_d > extent_d`，这块就比张量还宽，多余的容量会**绕到
  //: 别的维**上去（`toLinearLayout` 把块按扁平索引铺），每维式会把"绕出去"的那部分
  //: 当成还要再开 64 波 —— 实测反例：`spt=[1,16],tpw=[1,64],wpc=[1,4]`（cover_d=[1,4096]）
  //: 在 64×64 上每维式给 64 波、扁平式给 1 波，而实测就是 1 波（2 条指令 = 1 波 × ipw2）。
  //: 于是：**每维都装得下**才用每维式（那是 `BlockedEncodingAttr::toLinearLayout` 按维
  //: `identity1D` 扩到 extent 的语义），否则退回扁平式。
  if (!cover.empty() && cover.size() == shape.size()) {
    bool fits = true;
    for (size_t d = 0; d < cover.size(); ++d)
      if (cover[d] <= 0 || shape[d] <= 0)
        return 0;
      else if (cover[d] > shape[d])
        fits = false;
    if (fits) {
      int64_t w = 1;
      for (size_t d = 0; d < cover.size(); ++d)
        w *= (shape[d] + cover[d] - 1) / cover[d];
      return w;
    }
  }
  if (coverFlat <= 0)
    return 0;
  int64_t n = 1;
  for (int64_t d : shape)
    n *= d;
  return n > 0 ? (n + coverFlat - 1) / coverFlat : 0;
}

//: 2-D `blocked` 的**地址模式键**：`(每车道连续字节, 同行相邻车道数, 带符号行数)`。
//: 行数为负表示 `order[0]==0`：地址集合一样，只是"车道→地址"被转置（相邻车道跨行），
//: 实测这一翻转单独就能差 4x。
std::optional<std::array<double, 3>> rungKeyOf(const PriceTable &price,
                                                const Label &label) {
  auto it = price.anchorFields.find(label);
  if (it == price.anchorFields.end())
    return std::nullopt;
  auto get = [&](const char *k) -> const std::vector<int64_t> * {
    auto f = it->second.find(k);
    return f == it->second.end() ? nullptr : &f->second;
  };
  const auto *spt = get("size_per_thread");
  const auto *tpw = get("threads_per_warp");
  const auto *ord = get("order");
  if (!spt || !tpw || !ord || spt->size() < 2 || tpw->size() < 2 ||
      ord->size() < 2)
    return std::nullopt;
  const double elemBytes =
      price.rungElemBytes > 0 ? static_cast<double>(price.rungElemBytes) : 2.0;
  const bool laneMajor = (*ord)[0] == 1;
  const double contig = static_cast<double>((*spt)[1]) * elemBytes;
  const double adj = laneMajor ? static_cast<double>((*tpw)[1]) : 1.0;
  double rows = static_cast<double>((*tpw)[0]) * static_cast<double>((*spt)[0]);
  if (!laneMajor)
    rows = -rows;
  return std::array<double, 3>{contig, adj, rows};
}

//: 查"每条访存指令价"分档表。先找**键完全相同**的条目；找不到就在**同一
//: `(连续字节, 车道方向)`**里取"行数 + 相邻车道"最近的一档（实测档位是分段常数，
//: `adj` 从 16 降到 8 才换档，所以"最近"够用）。都没有则用表的兜底价。
std::optional<double> rungOf(const PriceTable &price, const std::string &op,
                             const std::string &family, const Label &label) {
  auto rt = price.rungs.find(op + "|" + family);
  if (rt == price.rungs.end() || rt->second.empty())
    return std::nullopt;
  const double fallback = rt->second.fallbackNs;
  auto key = rungKeyOf(price, label);
  if (!key)
    return fallback > 0 ? std::optional<double>(fallback) : std::nullopt;
  const auto &es = rt->second.entries;
  for (const auto &e : es)
    if (e[0] == (*key)[0] && e[1] == (*key)[1] && e[2] == (*key)[2])
      return e[3];
  double best = std::numeric_limits<double>::max();
  double val = -1.0;
  for (const auto &e : es) {
    if (e[0] != (*key)[0])
      continue;
    if ((e[2] < 0.0) != ((*key)[2] < 0.0))
      continue;
    const double d = std::abs(e[1] - (*key)[1]) + std::abs(e[2] - (*key)[2]) * 1e-3;
    if (d < best) {
      best = d;
      val = e[3];
    }
  }
  if (val > 0)
    return val;
  return fallback > 0 ? std::optional<double>(fallback) : std::nullopt;
}

}  // namespace

std::optional<double> axisValueOf(const PriceTable &price, const std::string &op,
                                  const std::string &family, const Label &label,
                                  const std::vector<int64_t> &shape,
                                  const std::string &reg, int64_t dotK) {
  auto src = price.axisSource.find(op);
  if (src == price.axisSource.end() || !src->second.count(family))
    return std::nullopt;
  if (label.empty())
    return std::nullopt;
  //: ---- rank 门：一份布局写不进另一个秩的张量 ------------------------------------
  //:
  //: 1-D `blocked` 价签（int32 索引/地址张量那类，在 N=256 上量的）被问到 2-D 张量上时，
  //: 老口径会拿它的标量 coverage 去和 2-D 的 extent 折算、**照样出一个数**；而离线
  //: `PriceTable._single` 是按 `(…, shape)` 精确查的，那种格子它给的是**洞**。两份实现
  //: 在这种叫法上必须同一条判据 —— `dpcore --probe` 就是专门逐条问价来抓这个的
  //: （实测：`blk_siz128_thr64_war4_ord0` 在 64×64 上 C++ 出 1427.2 ns、离线出洞）。
  if (!shape.empty()) {
    auto af = price.anchorFields.find(label);
    if (af != price.anchorFields.end()) {
      auto spt = af->second.find("size_per_thread");
      if (spt != af->second.end() && !spt->second.empty() &&
          spt->second.size() != shape.size())
        return std::nullopt;
    }
  }
  //: ---- 波数折算：`锚点价 × isa(shape) / isa(参考 tile)` ----------------------------
  //:
  //: `isa` = "这个价签在这个 shape 上、每线程要发几条指令"
  //: = `∏_d⌈extent_d/cover_d⌉ × spt[0]·⌈spt[1]/vecElems⌉`（见 `wavesOf` / `instrPerWaveOf`）。
  //: 参考波数由导出侧算好写在 `anchor_ref_waves` 里（= 锚点那块 tile 上的 isa），
  //: 于是 `shape == 参考 tile` 时 `scale ≡ 1`、**锚点价逐条不变**（保序）。
  //:
  //: 老口径是 `⌈∏extent/coverage⌉ / ⌈ref/coverage⌉`（coverage = `spt·tpw·wpc` 的标量积）。
  //: 两者在所有"每维整除"的实测点上恒等（230 个价签逐条对齐、64×64→128×128 的指令数比
  //: 160/160 都是 4.00），只在除不尽时分开；`anchor_ref_waves` 缺键时**一字不改地**走老路。
  double scale = 1.0;
  if (!shape.empty() && shape != price.shape) {
    auto cov = coverDimsOf(price, label, shape.size());
    auto ipw = instrPerWaveOf(price, label);
    auto rw = price.anchorRefWaves.find(label);
    auto flat = price.anchorCoverage.find(label);
    const int64_t covFlat =
        flat == price.anchorCoverage.end() ? 0 : flat->second;
    if (cov && ipw && rw != price.anchorRefWaves.end() && rw->second > 0) {
      const int64_t w = wavesOf(shape, *cov, covFlat);
      if (w <= 0)
        return std::nullopt;
      scale = static_cast<double>(w * *ipw) / static_cast<double>(rw->second);
    } else {
      //: ---- 老口径兜底（1-D 表、非 `blocked` 族、表里没给参考波数）----
      auto ac = price.anchorCoverage.find(label);
      auto re = price.anchorRefElems.find(label);
      if (ac == price.anchorCoverage.end() || ac->second <= 0 ||
          re == price.anchorRefElems.end() || re->second <= 0)
        return std::nullopt;
      int64_t n = 1;
      for (int64_t d : shape)
        n *= d;
      if (n <= 0)
        return std::nullopt;
      int64_t waves = (n + ac->second - 1) / ac->second;
      int64_t wavesRef = (re->second + ac->second - 1) / ac->second;
      scale = static_cast<double>(waves) / static_cast<double>(wavesRef);
    }
  }
  std::string r = price.regAxes.count({op, family}) ? reg : std::string();
  if (r == "blocked")
    r.clear();
  auto it = price.anchors.find({op, family, r, label});
  std::optional<double> out;
  if (it != price.anchors.end())
    out = it->second * scale;
  //: ---- 表里没有这个价签的锚点、但分档表认得它的**地址模式** → 结构性出价 ----
  //:
  //:     price = isa(shape) · rung(地址模式) · calib(族)
  //:
  //: 老口径这里直接 `nullopt`，而建图裁剪（`LayoutDPGraph.cpp` 的 topk）会把拿不到价的
  //: 候选**丢掉** → **候选域 = 价表覆盖**，这正是"DP 不泛化"的直接机制。有了这一支，
  //: 价表没量过的 `blocked` 价签也能进候选。`calib` 是同族里**有锚点**的价签
  //: `锚点 / isa(参考)` 与 `rung` 的中位比值（导出侧算），把"每条指令价"的量纲对到锚点那一族。
  if (!out && dotK <= 0 && !price.rungs.empty()) {
    if (auto rung = rungOf(price, op, family, label)) {
      const std::vector<int64_t> &shp = shape.empty() ? price.shape : shape;
      auto cov = coverDimsOf(price, label, shp.size());
      auto ipw = instrPerWaveOf(price, label);
      auto flat = price.anchorCoverage.find(label);
      const int64_t covFlat =
          flat == price.anchorCoverage.end() ? 0 : flat->second;
      if (cov && ipw && !shp.empty()) {
        const int64_t w = wavesOf(shp, *cov, covFlat);
        if (w > 0) {
          auto ci = price.rungCalib.find(op + "|" + family);
          const double calib = ci == price.rungCalib.end() ? 1.0 : ci->second;
          out = static_cast<double>(w * *ipw) * *rung * calib;
        }
      }
    }
  }
  if (!out && dotK <= 0)
    return std::nullopt;
  //: 再乘"白算倍率"（见 `mmaWasteFactor`）：可行时倍率 1、等价于老口径；warp 区域比
  //: 一条指令还窄时按倍数把这条轴抬高。**是乘不是取 max** —— 两者同量纲（都是"整段
  //: 循环价"），取 max 会和 `单价×纯 mma 工作量` 那种不同量纲的数混在一起。
  if (out)
    if (auto f = mmaWasteFactor(price, label, shape, dotK))
      out = *out * *f;
  //: ---- "每线程元素数"罚项（`widthFactor`）：**默认关** ----------------------------
  //:
  //: 它当初是为"老波数口径把 `spt` 约掉"打的补丁（`coverage` 是标量积，`spt` 翻倍 →
  //: 波数减半 → 价的 `spt` 依赖被抹平），形式是 `(widthRef/∏spt)^alpha` 的幂律。
  //: 实测（`results/cost_model/COST_MODEL_2D.md`）它站不住：
  //:   · 和分档表的 `contigBytes`（每车道连续字节）是**同一个物理量**的劣化版本 ——
  //:     同时留着就是重复计一次；
  //:   · 在这 70 个布局上只有 3 个取值（1.072 / 1.148 / 1.231，相差 15%），而真值跨 29x；
  //:   · 方向也不单调：实测 8B/lane（`dwordx2`）是最差的一档之一（43.2 ns/指令 vs
  //:     `dword` 的 13.6），而它是"越宽越好"。
  //: 保留开关只为了 A/B：`FLAGTREE_NICETREE_DP_WIDTHFACTOR=1` 恢复老口径。
  //: 注意：删它之前得先让分档表那条路顶上，并用当初被它救过的算子
  //: （`skip_layer_norm` / `add_rms_norm` / `silu_and_mul_with_clamp` /
  //: `reshape_and_cache_flash`）跑一遍 A/B，确认 +4%~+14% 没回来。
  static const bool useWidthFactor = [] {
    const char *e = std::getenv("FLAGTREE_NICETREE_DP_WIDTHFACTOR");
    return e != nullptr && *e != '\0' && std::string(e) != "0";
  }();
  if (out && useWidthFactor)
    out = *out * widthFactor(price, label);
  //: ---- 1-D 的"块比张量还宽"罚项 ------------------------------------------------
  //:
  //: 1-D `blocked` 的 `cover = spt·tpw·wpc` 是**整块 CTA tile**。tile 比张量还长时，
  //: 多出来的车道全被 mask 掉，但每条指令的发射代价照付。价表里 1-D 锚点是在固定的
  //: 参考长度上量的，而**老标量波数口径 `coverage` 是 `spt·tpw·wpc` 的标量积**，
  //: `spt` 在 `ceil(N/cover)` 里被约掉 → `spt=128` 和 `spt=1` 同价。
  //:
  //: 实测（kernel-only，`fp32_router_gemm` 的 4 元素 index store）：DP 会给它挑
  //: `blk_siz128_thr64_war4_ord0`（cover=32768，是张量的 8192 倍），整核
  //: **62 us → 451 us**。这条规则按"浪费倍数" `ceil(cover/extent)` 抬价，只作用于
  //: rank-1（2-D 的 over-cover 会绕到别的维，由 `wavesOf` 的每维式处理）。
  //: `FLAGTREE_NICETREE_DP_ONECOVER=0` 可关掉做 A/B。
  static const bool useOneCover = [] {
    const char *e = std::getenv("FLAGTREE_NICETREE_DP_ONECOVER");
    return e == nullptr || std::string(e) != "0";
  }();
  if (out && useOneCover && shape.size() == 1 && shape[0] > 0) {
    if (auto cov = coverDimsOf(price, label, 1))
      if (!cov->empty() && (*cov)[0] > shape[0])
        *out *= static_cast<double>((*cov)[0] + shape[0] - 1) /
                static_cast<double>(shape[0]);
  }
  return out;
}

std::optional<double>
Solver::priceTerms(const std::string &op, const std::vector<AxisVal> &terms,
                   const std::string &reg) const {
  auto prim = price.primaryAxis.find(op);
  auto ph = price.phaseOf.find(op);
  if (prim == price.primaryAxis.end() || ph == price.phaseOf.end())
    return std::nullopt;
  //: `tt.dot` 的白算倍率（见 `mmaWasteFactor`）。**cells 那条快路径也要乘**：那 24 格
  //: `dot` 的精确格子是在 64×64×64 上量的（那时各 `warpsPerCTA` 都不白算），命中它就
  //: 绕过了这条修正。别的 op 拿不到（轴不是 amd_mfma / 没有 dotK）。
  double mmaFactor = 1.0;
  for (const auto &t : terms)
    if (t.axis == "amd_mfma")
      if (auto f = mmaWasteFactor(price, t.label, t.shape, t.dotK)) {
        mmaFactor = *f;
        break;
      }
  //: 1) 先查精确格子（补测铺出来的笛卡尔积）。命中就是实测值，不走锚点。
  if (!terms.empty()) {
    std::vector<std::pair<std::string, std::string>> pairs;
    pairs.reserve(terms.size());
    for (const auto &t : terms)
      pairs.emplace_back(t.axis, t.label);
    auto it = price.cells.find(cellKey(ph->second, pairs));
    if (it != price.cells.end())
      return it->second * mmaFactor;
  }
  //: 2) 锚点：先主轴、后其它轴（同一条轴上按原顺序 —— `tt.dot` 的两个操作数要分得开）。
  std::optional<double> anchor;
  size_t anchorIdx = terms.size();
  auto tryAnchor = [&](size_t i) {
    if (anchor)
      return;
    const auto &t = terms[i];
    if (auto v = axisValue(op, t.axis, t.seed, t.shape, reg, t.dotK)) {
      anchor = v;
      anchorIdx = i;
    }
  };
  for (size_t i = 0; i < terms.size(); ++i)
    if (terms[i].axis == prim->second)
      tryAnchor(i);
  for (size_t i = 0; i < terms.size(); ++i)
    if (terms[i].axis != prim->second)
      tryAnchor(i);
  //: 价表里没有 seed 的锚点（真实算子很常见：seed 是编译器选的
  //: `blk_siz14_thr164_war14_ord10` 这类没补测的档）。这时不能直接 INF ——
  //: 用**当前 state 的 label** 做锚：`ns = v(label) + Σ_其它(v(label)-v(seed))`。
  //: 对单轴单元这等价于直接给候选报价；对多轴单元，没价的固定项按常数跳过，
  //: 至少让 solver 能在**已测候选**里选，而不是整张图回退到 compiler。
  bool anchorFromLabel = false;
  if (!anchor) {
    for (size_t i = 0; i < terms.size(); ++i) {
      const auto &t = terms[i];
      if (t.label.empty())
        continue;
      if (auto v = axisValue(op, t.axis, t.label, t.shape, reg, t.dotK)) {
        anchor = v;
        anchorIdx = i;
        anchorFromLabel = true;
        break;
      }
    }
  }
  if (!anchor)
    return std::nullopt;
  //: 3) 加性重构：`anchor + Σ(v(label) - v(seed))`。
  double ns = *anchor;
  size_t moved = 0;
  for (size_t i = 0; i < terms.size(); ++i) {
    //: **只有**「锚点来自 label 兜底」那一项要跳过：它的 `v(seed)` 不存在，
    //: 加 `v(label)-v(seed)` 会把这一项的价丢掉。锚点来自 `v(seed)` 时**必须**
    //: 照常加差值 —— 否则 `anchor` 里还留着 seed 的价，单轴单元就变成
    //: "所有候选同价"（实测 `fp32_router_gemm` 因此挑到 `spt=128`，62us → 451us）。
    if (anchorFromLabel && i == anchorIdx)
      continue;
    const auto &t = terms[i];
    auto v = axisValue(op, t.axis, t.label, t.shape, reg, t.dotK);
    auto s = axisValue(op, t.axis, t.seed, t.shape, reg, t.dotK);
    //: 固定项的 seed 没价时，它对所有 state 都是同一个常数，跳过不影响 argmin。
    if (!v || !s)
      continue;
    ns += *v - *s;
    if (t.label != t.seed)
      ++moved;
  }
  //: 唯一一处非物理产物是负值；`measured-1d`（只动一条轴）本身不会为负，真为负说明价表
  //: 有问题，那就不截断 —— 宁可让调用方看见一个不可能的负数。
  if (ns < price.negativeFloor && moved > 1)
    ns = price.negativeFloor;
  ns *= mmaFactor;
  return ns;
}

namespace {

//: 一条搬运的"寄存器侧类别"。**只有这三档**：价表里 smem 轴的价只按
//: `value_lay ∈ {blocked, dot_op, dot_op1}` 分开测（`prices.REG_OF_VALUE_LAY`）。
//: 认不出（例如 mma 那侧）就返回 `""`，让查价失败 —— **失败是要的**：宁可当洞，
//: 也不要拿另一档的表去顶（那正是 `prices.py` 里"用错寄存器侧会把 #shared 轴从
//: 92.7% 打成 62.8%"那个 bug）。
std::string regKindOf(const std::string &family, const Label &label) {
  if (family != "dot_op")
    return family == "blocked" ? "blocked" : "blocked";
  size_t from = std::string("dop_op_").size();
  if (label.compare(0, from, "dop_op_") != 0)
    return "";
  size_t end = label.find("_k_w", from);
  if (end == std::string::npos)
    return "";
  return label.substr(from, end - from) == "1" ? "dot_op1" : "dot_op";
}

} // namespace

//: ---- convert 的价：三级查找 -------------------------------------------------
//:
//: 1. `src == dst` → 0。
//: 2. **直接格**：`(族,价签)×(族,价签)` 的联合实测（`P5c_matrix.csv`：blocked↔blocked
//:    42949 格、mfma↔blocked 1136、mfma↔mfma 132 —— 寄存器侧的搬运已经全域覆盖）。
//:    只有**寄存器侧**的搬运才有一行 `ttg.convert_layout`：实测 12 份入库 dump 里
//:    `convert_layout` 的目的端只有 `#blocked`/`#mma`，`-> dot_op` 一条都没有。
//: 3. **两跳代理**：一端是**前沿族**（`dot_op` / `swizzled_shared`）时，那条搬运在最终
//:    管线里**不是** `convert_layout`，而是 **smem 往返**（`local_store` + `local_load`；
//:    shared→shared 还要再开一块 buffer）。所以它的价 = 那两跳的实测价之和，取"中间那块
//:    smem 布局"的最小值：
//:
//:        寄存器(k1) → 寄存器(k2) :  min_S [ W(S,k1) + R(S,k2) ]
//:        寄存器(k)  → smem(B)     :  W(B,k)            （一跳）
//:        smem(A)    → 寄存器(k)   :  R(A,k)            （一跳）
//:        smem(A)    → smem(B)     :  R(A,blocked) + W(B,blocked)
//:
//:    其中 `W(S,k) = axisValue("ttg.local_store","swizzled_shared",S,reg=k)`，
//:    `R(S,k)` 在 `k=dot_op` 时走 `priceTerms("ttg.local_load", [(smem,S),(dot_op,k)])`
//:    —— **都是实测锚点**，不需要新测。唯一的**模型假设**是"这条搬运由一次 smem 往返
//:    实现、不多不少"；`dot_op` 必须用精确 label，因为 kW 是这一跳的自变量；
//:    `HANDOFF §2.5` 记的"加性重构在 local_load 上不成立（±38 ns 量级）"就是它的精度上限。
//: 4. 都不是 → **洞（∞）**，论文口径，不回落成 0。
std::optional<double> Solver::convert(const Label &src, const Label &dst) const {
  if (src == dst)
    return 0.0;
  auto fs = price.labelFamily.find(src);
  auto fd = price.labelFamily.find(dst);
  if (fs == price.labelFamily.end() || fd == price.labelFamily.end())
    return std::nullopt;
  //: 2) 直接格
  auto it = price.convert.find({fs->second, src, fd->second, dst});
  if (it != price.convert.end()) {
    //: `amd_mfma -> amd_mfma` 里有一批 **0 ns 的重排**（同 warpsPerCTA、只差
    //: instrShape 的 K 维）：累加器的寄存器映射确实一样，所以对**单个累加器值**它是
    //: 0 价；但 DP 拿它把**同一个 mma 值**在两个消费单元里拆成两条 mma（dot 累加器 vs
    //: epilogue 的 mulf 输入），回写端只能跳过那个硬约束块，留下编码不一致的 IR。
    //: 这类"同一 value 两个 mma"必须判洞（∞），逼 DP 给同一个值同一个 mma。
    if (fs->second == "amd_mfma" && fd->second == "amd_mfma" && src != dst &&
        it->second <= price.negativeFloor)
      return std::nullopt;
    return std::max(it->second, price.negativeFloor);
  }
  //: 3) 两跳代理（只在有一端是前沿族时才有意义）
  return convertViaSmem(fs->second, src, fd->second, dst);
}

std::optional<double> Solver::convertViaSmem(const std::string &srcFam,
                                            const Label &src,
                                            const std::string &dstFam,
                                            const Label &dst) const {
  const bool srcFront = srcFam == "dot_op" || srcFam == "swizzled_shared";
  const bool dstFront = dstFam == "dot_op" || dstFam == "swizzled_shared";
  if (!srcFront && !dstFront)
    return std::nullopt;                      // 寄存器侧之间没有 smem 可走
  auto shm = price.domains.find("swizzled_shared");
  if (shm == price.domains.end() || shm->second.empty())
    return std::nullopt;
  const std::vector<int64_t> noShape{};
  auto W = [&](const Label &S, const std::string &kind) {   // 写进 smem
    return kind.empty() ? std::optional<double>()
                        : axisValue("ttg.local_store", "swizzled_shared", S, noShape, kind);
  };
  //: 从 smem 读出。寄存器侧是 `dot_op` 时，kW/parent 是**自变量**：`regKindOf` 那三档
  //: （blocked/dot_op/dot_op1）会把 kWidth 钉死在 value 表的 seed 上，于是 `kW=1` 和
  //: `kW=8` 读出同一个价 —— 这正是 `mls` 那一格上 DP 在 kW 轴上挑噪声的根因。
  //: 精确 label 必须走**两轴** `priceTerms`（命中 `FILL_local_load_*` 的实测格）。
  auto R = [&](const Label &S, const std::string &fam, const Label &lab) {
    if (fam == "dot_op") {
      std::vector<AxisVal> terms = {
          {"swizzled_shared", S, S, {}},
          {"dot_op", lab, lab, {}},
      };
      return priceTerms("ttg.local_load", terms, regKindOf("dot_op", lab));
    }
    return fam == "blocked"
               ? axisValue("ttg.local_load", "swizzled_shared", S, noShape, "blocked")
               : std::optional<double>();
  };
  std::optional<double> best;
  auto keep = [&](double v) {
    if (!best || v < *best)
      best = v;
  };
  if (srcFam == "swizzled_shared" && dstFam == "swizzled_shared") {
    //: 读出 A、写进 B（中间那块 buffer 就是 B 自己）
    auto a = R(src, "blocked", src);
    auto b = W(dst, "blocked");
    if (a && b)
      keep(*a + *b);
    return best;
  }
  if (srcFam == "swizzled_shared") {          // smem(A) → 寄存器(k)：一跳
    if (auto r = R(src, dstFam, dst))
      keep(*r);
    return best;
  }
  if (dstFam == "swizzled_shared") {          // 寄存器(k) → smem(B)：一跳
    if (auto w = W(dst, regKindOf(srcFam, src)))
      keep(*w);
    return best;
  }
  //: 两端都是寄存器侧、且有一端是 `dot_op` → 必须过一次 smem
  const std::string k1 = regKindOf(srcFam, src);
  for (const Label &S : shm->second) {
    auto w = W(S, k1);
    auto r = R(S, dstFam, dst);
    if (w && r)
      keep(*w + *r);
  }
  return best;
}

std::vector<std::string> Solver::slotLabels(const Unit &unit,
                                            const std::map<std::string, std::string> &state) {
  std::vector<std::string> out(unit.slots.size());
  for (size_t i = 0; i < unit.slots.size(); ++i) {
    auto it = state.find(unit.slots[i].value);
    out[i] = (it == state.end()) ? std::string() : it->second;
  }
  return out;
}

std::string Solver::dotOpLabel(const Unit &unit, const std::vector<std::string> &state,
                               const std::string &label) {
  DotOpLabel d = parseDotOp(label);
  if (!d.ok || unit.mmaSlot < 0 ||
      static_cast<size_t>(unit.mmaSlot) >= unit.slots.size())
    return label;
  const std::string &plab = state[unit.mmaSlot];
  if (plab.empty() || plab == d.parent)
    return label;
  return "dop_op_" + d.opIdx + "_k_w" + d.kW + "@" + plab;
}

bool Solver::kwMismatch(const Unit &unit,
                        const std::vector<std::string> &state) {
  std::set<std::string> kws;
  for (size_t i = 0; i < unit.slots.size(); ++i) {
    std::string lab = state[i].empty() ? unit.slots[i].seed : state[i];
    if (lab.empty())
      continue;
    DotOpLabel d = parseDotOp(dotOpLabel(unit, state, lab));
    if (d.ok)
      kws.insert(d.kW);
  }
  return kws.size() > 1;
}

std::optional<double>
Solver::unitCost(const Unit &unit,
                 const std::map<std::string, std::string> &state) const {
  ++opCalls;
  auto slots = slotLabels(unit, state);
  //: verifier 的跨槽约束：两个操作数的 kWidth 必须相等。域是逐槽独立的、表达不了它，
  //: 所以在这里判非法（`C = ∞`）—— 不判的话求解器会选出编不过的方案，而且那些状态
  //: 物理上量不到，只能靠加性外推。
  if (kwMismatch(unit, slots)) {
    if (debugEnabled()) {
      fprintf(stderr, "[dpcore] %s: kWidth 跨槽不一致 state:", unit.key.c_str());
      for (size_t si = 0; si < unit.slots.size(); ++si)
        fprintf(stderr, " [%zu]%s=%s", si, unit.slots[si].value.c_str(),
                slots[si].c_str());
      fprintf(stderr, "\n");
    }
    return std::nullopt;
  }
  double total = 0.0;
  for (const Member &m : unit.members) {
    if (m.kind == Member::Zero)     // 论文口径：layout 无关的 elementwise = 常数 0
      continue;
    if (m.kind == Member::Hole) {   // 对齐失败 / 因子没匹配上：整单元不可行
      if (debugEnabled())
        fprintf(stderr, "[dpcore] %s: 成员 %s 是洞\n", unit.key.c_str(),
                m.op.c_str());
      return std::nullopt;
    }
    std::vector<AxisVal> terms;
    terms.reserve(m.terms.size());
    for (const Term &t : m.terms) {
      AxisVal av;
      av.axis = t.axis;
      av.seed = t.seed;
      av.shape = t.shape;
      av.dotK = t.dotK;          // `tt.dot` 的结构性 mma 价要用（见 `mmaWorkPrice`）
      if (t.slot >= 0 && static_cast<size_t>(t.slot) < unit.slots.size()) {
        const std::string &v = slots[t.slot];
        //: 槽位不在 state 里就退回 seed（`dp_price._seed_of`）；`dot_op` 的 kW 取 state、
        //: parent 取单元的 mma 槽位（和 `instance.Term.label()` 同一条规则）。
        av.label = v.empty() ? t.seed : v;
        if (t.isKw)
          av.label = dotOpLabel(unit, slots, av.label);
      } else {
        av.label = t.seed;
      }
      terms.push_back(std::move(av));
    }
    auto ns = priceTerms(m.op, terms, m.hasReg ? m.reg : std::string());
    if (!ns) {
      //: 这个 member 的所有槽位都固定（没有候选）→ 它是一条与 layout 无关的
      //: 常数项；价表没覆盖它时按 0 跳过，不要让一个固定的 index/offset load
      //: 把整张图判成 INF（cross_entropy 的 `tt.load#22` 就是这种）。
      bool hasDecision = false;
      for (const auto &t : m.terms)
        if (t.slot >= 0 && static_cast<size_t>(t.slot) < unit.slots.size() &&
            !unit.slots[t.slot].cands.empty()) {
          hasDecision = true;
          break;
        }
      if (!hasDecision) {
        if (debugEnabled())
          fprintf(stderr, "[dpcore] %s: 成员 %s 无价但槽位全固定，按常数 0 跳过\n",
                  unit.key.c_str(), m.op.c_str());
        continue;
      }
      if (debugEnabled()) {
        fprintf(stderr, "[dpcore] %s: 成员 %s 没价（", unit.key.c_str(), m.op.c_str());
        for (const auto &t : terms)
          fprintf(stderr, "%s=%s/%s ", t.axis.c_str(), t.label.c_str(),
                  t.seed.c_str());
        fprintf(stderr, "） state:");
        for (size_t si = 0; si < unit.slots.size(); ++si)
          fprintf(stderr, " [%zu]%s=%s", si, unit.slots[si].value.c_str(),
                  slots[si].c_str());
        fprintf(stderr, "\n");
      }
      return std::nullopt;
    }
    total += *ns * (m.inLoop ? price.loopWeight : 1.0);
  }
  return total;
}

const Unit *Solver::unitByName(const std::string &key) const {
  for (const Unit &u : graph.units)
    if (u.key == key)
      return &u;
  return nullptr;
}

std::vector<std::vector<std::string>> Solver::statesOf(const Unit &unit) {
  std::vector<std::vector<std::string>> out(1);
  for (size_t i = 0; i < unit.slots.size(); ++i) {
    const auto &cands = unit.slots[i].cands;
    if (cands.empty())
      continue;
    std::vector<std::vector<std::string>> nxt;
    nxt.reserve(out.size() * cands.size());
    for (const auto &prev : out)
      for (const auto &lab : cands) {
        auto row = prev;
        if (row.size() <= i)
          row.resize(i + 1);
        row[i] = lab;
        nxt.push_back(std::move(row));
      }
    out = std::move(nxt);
  }
  for (auto &row : out) {
    if (row.size() < unit.slots.size())
      row.resize(unit.slots.size());
    for (size_t i = 0; i < row.size(); ++i)
      if (row[i].empty())
        row[i] = unit.slots[i].seed;     // 没有候选的槽位钉在 seed
  }
  return out;
}

// -- 前沿表 DP（`dp.DP.solve`） -----------------------------------------------

namespace {

//: 前沿 = `{tensor -> 排序后的请求 layout 集合}`（key 摊成一条串）。
std::string frontKey(const std::map<std::string, std::set<std::string>> &want) {
  std::vector<std::string> items;
  items.reserve(want.size());
  for (const auto &kv : want) {
    std::vector<std::string> labs(kv.second.begin(), kv.second.end());
    items.push_back(kv.first + kPairSep + join(labs, kItemSep));
  }
  return join(items, kUnitSep);
}

std::map<std::string, std::set<std::string>> parseFront(const std::string &s) {
  std::map<std::string, std::set<std::string>> out;
  if (s.empty())
    return out;
  for (const auto &item : split(s, kUnitSep)) {
    size_t sep = item.find(kPairSep);
    if (sep == std::string::npos)
      continue;
    std::string tensor = item.substr(0, sep);
    std::string labs = item.substr(sep + 1);
    if (labs.empty())
      continue;
    for (const auto &p : split(labs, kItemSep))
      out[tensor].insert(p);
  }
  return out;
}

} // namespace

namespace {

//: 槽位没有候选 = DP 在它上面**没有自由度**（元素级 `arith`/`math`、固定偏移的
//: index load、只被 verifier 绑定到别的 value 的指针……）。这种槽位**不能向生产者
//: 提搬运要求**：IR 里它和生产者是同一个 SSA value，只有一份 encoding，回写也只写
//: 生产者那个单元的价签。
//:
//: 旧口径把它钉在 seed 上、并当成 `want` 收搬运费。于是每个候选都要付一条
//: `convert(候选 → seed)`；而 seed 恰恰常是价表没测过的档
//: （`blk_siz14_thr164_war14_ord10`），convert 也就没价 → **整张图 INF**
//: （`fp32_router_gemm`：20 个候选 × 9 个 store 状态全是这一条洞）。
bool slotIsPinned(const Unit &u, const std::string &name) {
  for (const Slot &s : u.slots)
    if (s.value == name)
      return s.cands.empty();
  return false;
}

}  // namespace

SolveResult Solver::solve() const {
  SolveResult res;
  res.cost = std::numeric_limits<double>::infinity();

  //: 逆拓扑序：消费者先于生产者。这样处理一个产出单元时，它的请求集合已经完备。
  std::map<std::string, std::set<std::string>> deps;
  for (const Unit &u : graph.units)
    deps.emplace(u.key, std::set<std::string>());
  for (const auto &kv : graph.edges) {
    auto it = deps.find(kv.first);
    if (it != deps.end())
      for (const auto &v : kv.second)
        it->second.insert(v);
  }
  std::vector<const Unit *> order;
  std::set<std::string> done;
  while (done.size() < graph.units.size()) {
    std::vector<const Unit *> ready;
    for (const Unit &u : graph.units) {
      if (done.count(u.key))
        continue;
      bool ok = true;
      for (const auto &d : deps[u.key])
        if (!done.count(d))
          ok = false;
      if (ok)
        ready.push_back(&u);
    }
    if (ready.empty()) {   // 有环：按名字断掉（和 dp.py 一样，只影响顺序不影响最优性）
      for (const Unit &u : graph.units)
        if (!done.count(u.key)) {
          ready.push_back(&u);
          break;
        }
    }
    std::sort(ready.begin(), ready.end(),
              [](const Unit *a, const Unit *b) { return a->key < b->key; });
    for (const Unit *u : ready) {
      order.push_back(u);
      done.insert(u->key);
    }
  }

  struct Entry {
    double cost;
    std::string parent;
    std::string unit;
    std::map<std::string, std::string> state;
  };
  std::map<std::string, Entry> table;
  table.emplace("", Entry{0.0, "", "", {}});
  std::vector<std::map<std::string, Entry>> layers;
  layers.push_back(table);

  std::unordered_map<std::string, std::vector<std::vector<std::string>>> stateCache;
  for (const Unit *unit : order) {
    auto sit = stateCache.find(unit->key);
    if (sit == stateCache.end())
      sit = stateCache.emplace(unit->key, statesOf(*unit)).first;
    const auto &unitStates = sit->second;
    std::map<std::string, Entry> nxt;
    size_t nFeasible = 0, nDeadConvert = 0;
    for (const auto &kv : table) {
      auto front = parseFront(kv.first);
      for (const auto &row : unitStates) {
        std::map<std::string, std::string> state;
        for (size_t i = 0; i < unit->slots.size() && i < row.size(); ++i)
          state[unit->slots[i].value] = row[i];
        auto ns = unitCost(*unit, state);
        ++res.transitions;
        if (!ns) {
          ++res.holes;
          continue;
        }
        ++nFeasible;
        double total = kv.second.cost + *ns;
        auto live = front;
        bool dead = false;
        for (const auto &t : unit->ins) {
          auto sit2 = state.find(t);
          if (sit2 == state.end() || sit2->second.empty())
            continue;                       // 请求集合非空才留（见下面的过滤）
          //: 无决策槽（`cands` 空）跟着生产者走：同一个 value 只有一份 encoding，
          //: 这里若按 seed 收搬运费，等于给"价表没测过的 seed"开一条不存在的 convert。
          if (slotIsPinned(*unit, t))
            continue;
          live[t].insert(sit2->second);
        }
        for (const auto &t : unit->outs) {
          auto owner = graph.ownerOf.find(t);
          //: 同一个布局变量可能挂在几个单元的 `outs` 上（累加器链）：只让离消费者最近的
          //: 那个结账，否则同一笔 convert 会被收两次。
          if (owner != graph.ownerOf.end() && owner->second != unit->key)
            continue;
          auto lit = live.find(t);
          std::set<std::string> requests;
          if (lit != live.end()) {
            requests = lit->second;
            live.erase(lit);
          }
          auto sit2 = state.find(t);
          const std::string prod =
              (sit2 == state.end()) ? std::string() : sit2->second;
          for (const auto &w : requests) {
            if (w == prod)
              continue;
            auto cnv = prod.empty() ? std::nullopt : convert(prod, w);
            if (!cnv) {
              if (debugEnabled())
                fprintf(stderr,
                        "[dpcore] %s: convert 洞 prod=%s want=%s（tensor %s）\n",
                        unit->key.c_str(), prod.c_str(), w.c_str(), t.c_str());
              dead = true;
              break;
            }
            total += *cnv;
          }
          if (dead)
            break;
        }
        if (dead) {
          ++nDeadConvert;
          continue;
        }
        std::map<std::string, std::set<std::string>> keep;
        for (const auto &e : live)
          if (!e.second.empty())
            keep[e.first] = e.second;
        std::string nkey = frontKey(keep);
        auto it = nxt.find(nkey);
        if (it == nxt.end() || total < it->second.cost)
          nxt[nkey] = Entry{total, kv.first, unit->key, state};
      }
    }
    table = std::move(nxt);
    if (debugEnabled())
      fprintf(stderr,
              "[dpcore] 层 %s: 前沿入=%zu 单元状态=%zu 单元价过=%zu convert 洞=%zu out=%zu\n",
              unit->key.c_str(), layers.back().size(), unitStates.size(),
              nFeasible, nDeadConvert, table.size());
    layers.push_back(table);
  }

  if (table.empty())
    return res;
  auto best = std::min_element(
      table.begin(), table.end(),
      [](const auto &a, const auto &b) { return a.second.cost < b.second.cost; });
  res.cost = best->second.cost;
  //: 回溯：每一层记的是"这一层的 key 从上一层的哪个 key + 哪个单元状态来"。
  std::string cursor = best->first;
  for (size_t i = layers.size() - 1; i > 0; --i) {
    auto it = layers[i].find(cursor);
    if (it == layers[i].end())
      return res;
    const Entry &e = it->second;
    if (!e.unit.empty())
      res.assign[e.unit] = e.state;
    cursor = e.parent;
  }
  return res;
}

// -- 论文口径：nice 树四转移（`dp_paper.DPPaper`） ----------------------------

std::pair<std::vector<std::string>, size_t> Solver::eliminationOrder() const {
  std::map<std::string, std::set<std::string>> adj;
  for (const Unit &u : graph.units)
    adj.emplace(u.key, std::set<std::string>());
  for (const auto &kv : graph.edges)
    for (const auto &v : kv.second) {
      adj[kv.first].insert(v);
      adj[v].insert(kv.first);
    }
  auto work = adj;
  std::vector<std::string> order;
  size_t width = 0;
  while (!work.empty()) {
    std::string best;
    std::pair<long, long> bestKey{0, 0};
    bool first = true;
    for (const auto &kv : work) {
      std::set<std::string> nb = kv.second;
      nb.erase(kv.first);
      long fill = 0;
      for (const auto &a : nb)
        for (const auto &b : nb)
          if (a < b && !work[a].count(b))
            ++fill;
      std::pair<long, long> key{fill, static_cast<long>(nb.size())};
      if (first || key < bestKey) {
        first = false;
        best = kv.first;
        bestKey = key;
      }
    }
    std::set<std::string> nb = work[best];
    nb.erase(best);
    width = std::max(width, nb.size());
    for (const auto &a : nb) {
      for (const auto &b : nb)
        if (a != b)
          work[a].insert(b);
      work[a].erase(best);
    }
    order.push_back(best);
    work.erase(best);
  }
  return {order, width};
}

namespace {

//: nice 树节点（和 `dp_paper.nice_tree` 的节点一一对应）。
struct NiceNode {
  enum Kind { Leaf, Introduce, Forget, Join } kind = Leaf;
  std::string vertex;
  std::vector<int> children;
};

//: nice 树的状态：`{tensor -> (产出单元, 请求 layout 集合)}`。
struct Live {
  std::map<std::string, std::string> prod;
  std::map<std::string, std::set<std::string>> reqs;

  std::string key() const {
    std::vector<std::string> items;
    items.reserve(reqs.size());
    for (const auto &kv : reqs) {
      std::vector<std::string> labs(kv.second.begin(), kv.second.end());
      auto p = prod.find(kv.first);
      items.push_back(kv.first + kPairSep +
                      (p == prod.end() || p->second.empty() ? std::string(1, kNoneByte)
                                                            : p->second) +
                      kPairSep + join(labs, kItemSep));
    }
    return join(items, kUnitSep);
  }
};

Live parseLive(const std::string &s) {
  Live out;
  if (s.empty())
    return out;
  for (const auto &item : split(s, kUnitSep)) {
    size_t s1 = item.find(kPairSep);
    if (s1 == std::string::npos)
      continue;
    size_t s2 = item.find(kPairSep, s1 + 1);
    if (s2 == std::string::npos)
      continue;
    std::string tensor = item.substr(0, s1);
    std::string prod = item.substr(s1 + 1, s2 - s1 - 1);
    std::string labs = item.substr(s2 + 1);
    out.prod[tensor] = (prod == std::string(1, kNoneByte)) ? std::string() : prod;
    if (!labs.empty())
      for (const auto &p : split(labs, kItemSep))
        out.reqs[tensor].insert(p);
  }
  return out;
}

} // namespace

double Solver::solveNiceTree() const {
  const auto order = eliminationOrder().first;
  std::map<std::string, size_t> rank;
  for (size_t i = 0; i < order.size(); ++i)
    rank[order[i]] = i;

  std::map<std::string, std::set<std::string>> adj;
  for (const Unit &u : graph.units)
    adj.emplace(u.key, std::set<std::string>());
  for (const auto &kv : graph.edges)
    for (const auto &v : kv.second) {
      adj[kv.first].insert(v);
      adj[v].insert(kv.first);
    }
  auto work = adj;
  std::map<std::string, std::set<std::string>> bags;
  std::map<std::string, std::string> parent;
  std::set<std::string> rooted;
  for (const auto &name : order) {
    std::set<std::string> bag = work[name];
    bag.insert(name);
    bags[name] = bag;
    std::string best;
    for (const auto &n : work[name]) {
      auto r = rank.find(n);
      if (r == rank.end() || r->second <= rank[name])
        continue;
      if (best.empty() || r->second < rank[best])
        best = n;
    }
    if (!best.empty()) {
      parent[name] = best;
      rooted.insert(name);
    }
    work[name].clear();
    for (auto &kv : work) {
      if (kv.first == name)
        continue;
      if (kv.second.count(name)) {
        kv.second.erase(name);
        for (const auto &b : bag)
          if (b != name && work.count(b))
            kv.second.insert(b);
      }
    }
  }
  std::map<std::string, std::vector<std::string>> kids;
  for (const auto &name : rooted)
    kids[parent[name]].push_back(name);

  std::vector<NiceNode> nodes;
  std::function<int(const std::string &)> emit = [&](const std::string &name) -> int {
    auto ks = kids[name];
    std::sort(ks.begin(), ks.end(), [&](const std::string &a, const std::string &b) {
      return rank[a] < rank[b];
    });
    std::vector<int> chains;
    for (const auto &k : ks)
      chains.push_back(emit(k));
    int chain;
    if (chains.empty()) {
      nodes.push_back(NiceNode{NiceNode::Leaf, "", {}});
      chain = static_cast<int>(nodes.size()) - 1;
    } else if (chains.size() == 1) {
      chain = chains[0];
    } else {
      nodes.push_back(NiceNode{NiceNode::Join, "", chains});
      chain = static_cast<int>(nodes.size()) - 1;
    }
    nodes.push_back(NiceNode{NiceNode::Introduce, name, {chain}});
    chain = static_cast<int>(nodes.size()) - 1;
    nodes.push_back(NiceNode{NiceNode::Forget, name, {chain}});
    return static_cast<int>(nodes.size()) - 1;
  };
  std::vector<std::string> roots;
  for (const Unit &u : graph.units)
    if (!rooted.count(u.key))
      roots.push_back(u.key);
  if (roots.empty()) {
    nodes.push_back(NiceNode{NiceNode::Leaf, "", {}});
    return 0.0;
  }
  std::sort(roots.begin(), roots.end(),
            [&](const std::string &a, const std::string &b) { return rank[a] < rank[b]; });
  std::vector<int> rootChains;
  for (const auto &r : roots)
    rootChains.push_back(emit(r));
  int root;
  if (rootChains.size() == 1) {
    root = rootChains[0];
  } else {
    nodes.push_back(NiceNode{NiceNode::Join, "", rootChains});
    root = static_cast<int>(nodes.size()) - 1;
  }

  //: `refs(tensor)` = 引用它的单元集合（`ins ∪ outs`）。
  std::map<std::string, std::set<std::string>> refs;
  for (const Unit &u : graph.units) {
    for (const auto &t : u.ins)
      refs[t].insert(u.key);
    for (const auto &t : u.outs)
      refs[t].insert(u.key);
  }
  //: 每个节点子树的单元集合（"这个 tensor 结清了没有"要靠它）。
  std::vector<std::set<std::string>> subtree(nodes.size());
  std::vector<int> post;
  {
    std::vector<char> seen(nodes.size(), 0);
    std::function<void(int)> walk = [&](int i) {
      if (seen[i])
        return;
      seen[i] = 1;
      for (int c : nodes[i].children)
        walk(c);
      post.push_back(i);
    };
    walk(root);
  }
  for (int i : post) {
    auto &got = subtree[i];
    for (int c : nodes[i].children)
      got.insert(subtree[c].begin(), subtree[c].end());
    if (nodes[i].kind == NiceNode::Introduce)
      got.insert(nodes[i].vertex);
  }

  //: join：同一个 tensor 的 prod 必须一致（都非空时），请求集合求并。
  auto merge = [&](const Live &a, const Live &b) -> std::optional<Live> {
    Live got = a;
    for (const auto &kv : b.reqs) {
      auto bp = b.prod.find(kv.first);
      std::string bprod = (bp == b.prod.end()) ? std::string() : bp->second;
      auto ap = got.prod.find(kv.first);
      std::string aprod = (ap == got.prod.end()) ? std::string() : ap->second;
      if (!aprod.empty() && !bprod.empty() && aprod != bprod)
        return std::nullopt;
      got.prod[kv.first] = aprod.empty() ? bprod : aprod;
      got.reqs[kv.first].insert(kv.second.begin(), kv.second.end());
    }
    return got;
  };
  //: forget 处结账：引用它的单元都处理完了 → 收 convert 并从状态里删掉。
  auto settle = [&](const Live &in, const std::set<std::string> &units)
      -> std::pair<std::optional<Live>, double> {
    Live rest;
    double total = 0.0;
    for (const auto &kv : in.reqs) {
      auto rit = refs.find(kv.first);
      bool allDone = true;
      if (rit != refs.end())
        for (const auto &u : rit->second)
          if (!units.count(u)) {
            allDone = false;
            break;
          }
      if (!allDone) {
        rest.reqs[kv.first] = kv.second;
        auto pit = in.prod.find(kv.first);
        if (pit != in.prod.end())
          rest.prod[kv.first] = pit->second;
        continue;
      }
      auto pit = in.prod.find(kv.first);
      std::string prod = (pit == in.prod.end()) ? std::string() : pit->second;
      if (prod.empty())
        continue;                     // 前沿量：没有产出单元，不收
      for (const auto &want : kv.second) {
        if (want == prod)
          continue;
        auto ns = convert(prod, want);
        if (!ns)
          return {std::nullopt, 0.0};  // 洞：整条状态不可行
        total += *ns;
      }
    }
    return {std::optional<Live>(std::move(rest)), total};
  };

  const double kInf = std::numeric_limits<double>::infinity();
  std::vector<std::map<std::string, double>> tables(nodes.size());
  std::unordered_map<std::string, std::vector<std::vector<std::string>>> stateCache;
  for (int i : post) {
    const NiceNode &node = nodes[i];
    if (node.kind == NiceNode::Leaf) {
      tables[i][""] = 0.0;
      continue;
    }
    if (node.kind == NiceNode::Introduce || node.kind == NiceNode::Forget) {
      const auto &base = tables[node.children[0]];
      std::map<std::string, double> table;
      if (node.kind == NiceNode::Forget) {
        for (const auto &kv : base) {
          auto settled = settle(parseLive(kv.first), subtree[i]);
          if (!settled.first)
            continue;
          double tot = kv.second + settled.second;
          std::string key = settled.first->key();
          auto it = table.find(key);
          if (it == table.end() || tot < it->second)
            table[key] = tot;
        }
      } else {
        const Unit *unit = unitByName(node.vertex);
        if (!unit) {
          tables[i] = base;
          continue;
        }
        auto sit = stateCache.find(unit->key);
        if (sit == stateCache.end())
          sit = stateCache.emplace(unit->key, statesOf(*unit)).first;
        for (const auto &kv : base) {
          Live got = parseLive(kv.first);
          for (const auto &row : sit->second) {
            std::map<std::string, std::string> state;
            for (size_t k = 0; k < unit->slots.size() && k < row.size(); ++k)
              state[unit->slots[k].value] = row[k];
            auto ns = unitCost(*unit, state);
            if (!ns)
              continue;
            Live live = got;
            for (const auto &t : unit->ins) {          // 我请求什么
              auto st = state.find(t);
              if (st != state.end() && !st->second.empty() &&
                  !slotIsPinned(*unit, t))             // 无决策槽：跟着生产者走，不提搬运
                live.reqs[t].insert(st->second);
            }
            for (const auto &t : unit->outs) {         // 我产出什么 → prod(t)
              auto st = state.find(t);
              std::string prev = live.prod.count(t) ? live.prod[t] : std::string();
              live.prod[t] =
                  (st != state.end() && !st->second.empty()) ? st->second : prev;
            }
            std::string key = live.key();
            double tot = kv.second + *ns;
            auto it = table.find(key);
            if (it == table.end() || tot < it->second)
              table[key] = tot;
          }
        }
      }
      tables[i] = std::move(table);
      continue;
    }
    //: join：孩子袋子相同 → 求并 + 代价相加；再把"这一层能结清"的 tensor 结算掉。
    std::map<std::string, double> table;
    bool firstChild = true;
    for (int c : node.children) {
      if (firstChild) {
        table = tables[c];
        firstChild = false;
        continue;
      }
      std::map<std::string, double> merged;
      for (const auto &a : table)
        for (const auto &b : tables[c]) {
          auto m = merge(parseLive(a.first), parseLive(b.first));
          if (!m)
            continue;
          double tot = a.second + b.second;
          std::string key = m->key();
          auto it = merged.find(key);
          if (it == merged.end() || tot < it->second)
            merged[key] = tot;
        }
      table = std::move(merged);
    }
    std::map<std::string, double> got;
    for (const auto &kv : table) {
      auto settled = settle(parseLive(kv.first), subtree[i]);
      if (!settled.first)
        continue;
      //: 结算会把几个状态收敛到同一个 key，这里必须取最小 —— 直接赋值等于让字典序
      //: 决定答案（菱形自测里 30 ns 的解曾被 100 ns 的覆盖掉）。
      double tot = kv.second + settled.second;
      std::string key = settled.first->key();
      auto it = got.find(key);
      if (it == got.end() || tot < it->second)
        got[key] = tot;
    }
    tables[i] = std::move(got);
  }
  const auto &rootTable = tables[root];
  if (rootTable.empty())
    return kInf;
  double best = kInf;
  for (const auto &kv : rootTable)
    best = std::min(best, kv.second);
  return best;
}

std::string formatAssign(
    const std::map<std::string, std::map<std::string, std::string>> &assign) {
  std::ostringstream os;
  for (const auto &kv : assign) {
    os << kv.first << ":";
    for (const auto &s : kv.second)
      os << " " << s.first << "=" << s.second;
    os << "\n";
  }
  return os.str();
}


} // namespace layoutdp

namespace layoutdp {


//===- 论文 §4.1 的两个基线：Local / Greedy ----------------------------------===//
//
// 和 DP 共用同一套价（`unitCost` / `convert`）与**同一套记账**（convert 在 owner 处结账），
// 所以三者的代价可以直接比；差别只在"怎么选"：
//
//   Local   **每个单元**独立取"自己算子价最小"的那组 layout，convert 完全不参与选择
//           （论文 §4.1："ignoring transpose costs entirely"）。
//   Greedy  拓扑序构造（算子价 + 到已定前驱的 convert）+ 迭代单点改进到不下降。
//
// ⚠️ **按单元，不是按槽位**。两者的区别不是精度，是**可达性**：`tt.dot` 的两个操作数
// kWidth 必须相等（verifier），`unitCost` 把"不等"判成洞；逐槽位搜索每次只动一个槽位、
// 其余冻在 seed，于是在 kW 这一轴上**一阶邻域里根本没有可行点** —— 实测（`DPCORE_DEBUG=1`）
// 只有 6 条"kWidth 跨槽不一致"，正好是 3+3（两个操作数各 3 个非法候选），local/greedy
// 因此一步都走不动，整条对 `tt.dot` 报 `INF`（并类之前）或永远停在 seed（并类之后）。
// 论文说的"每个算子独立选"本来就是**算子**粒度，所以这里是按单元枚举它自己的槽位笛卡尔积。
//
// 复杂度：没有任何 tree decomposition / 状态表 / join —— 每个单元枚举一次自己的状态空间，
// 和 DP 的 `statesOf` 同一份（单元内笛卡尔积），只是不做单元之间的联合搜索。

namespace {

//: 从种子（ir 里编译器选的那组）出发的初始 assignment。
Assignment seedAssignment(const Graph &graph) {
  Assignment out;
  for (const Unit &u : graph.units)
    for (const Slot &s : u.slots)
      out[u.key][s.value] = s.seed;
  return out;
}

} // namespace

bool Solver::feasible(const Assignment &assign) const {
  return costOf(assign) < std::numeric_limits<double>::infinity();
}

double Solver::costOf(const Assignment &assign) const {
  return breakdown(assign).total();
}

Solver::CostBreakdown Solver::breakdown(const Assignment &assign) const {
  const double kInf = std::numeric_limits<double>::infinity();
  CostBreakdown bd;
  //: 1) Σ 单元价（和 `solve()` 一样：任一成员踩洞 → 整条不可行）。
  double total = 0.0;
  for (const Unit &u : graph.units) {
    auto it = assign.find(u.key);
    if (it == assign.end()) {
      CostBreakdown bad;
      bad.opCost = kInf;
      return bad;
    }
    auto c = unitCost(u, it->second);
    if (!c) {
      bd.opCost = kInf;
      bd.convertCost = 0.0;
      return bd;
    }
    total += *c;
  }
  bd.opCost = total;
  //: 2) convert：**和 `solve()` 逐字同一条记账** —— 逆拓扑序收集请求，产出方（owner）
  //: 处按 `Σ_{r ∈ requests \ {prod}} C_tr(prod → r)` 结清。
  std::map<std::string, std::set<std::string>> deps;
  for (const Unit &u : graph.units)
    deps.emplace(u.key, std::set<std::string>());
  for (const auto &kv : graph.edges) {
    auto it = deps.find(kv.first);
    if (it != deps.end())
      for (const auto &v : kv.second)
        it->second.insert(v);
  }
  std::vector<const Unit *> order;
  std::set<std::string> done;
  while (done.size() < graph.units.size()) {
    std::vector<const Unit *> ready;
    for (const Unit &u : graph.units) {
      if (done.count(u.key))
        continue;
      bool ok = true;
      for (const auto &d : deps[u.key])
        if (!done.count(d))
          ok = false;
      if (ok)
        ready.push_back(&u);
    }
    if (ready.empty())
      for (const Unit &u : graph.units)
        if (!done.count(u.key)) {
          ready.push_back(&u);
          break;
        }
    std::sort(ready.begin(), ready.end(),
              [](const Unit *a, const Unit *b) { return a->key < b->key; });
    for (const Unit *u : ready) {
      order.push_back(u);
      done.insert(u->key);
    }
  }
  std::map<std::string, std::set<std::string>> want;
  for (const Unit *u : order) {
    const auto &state = assign.at(u->key);
    for (const auto &t : u->ins) {
      auto s = state.find(t);
      if (s != state.end() && !s->second.empty() && !slotIsPinned(*u, t))
        want[t].insert(s->second);
    }
    for (const auto &t : u->outs) {
      auto owner = graph.ownerOf.find(t);
      if (owner != graph.ownerOf.end() && owner->second != u->key)
        continue;
      auto wit = want.find(t);
      if (wit == want.end())
        continue;
      auto s = state.find(t);
      std::string prod = (s == state.end()) ? std::string() : s->second;
      for (const auto &w : wit->second) {
        if (w == prod)
          continue;
        auto cnv = prod.empty() ? std::nullopt : convert(prod, w);
        if (!cnv) {
          bd.convertCost = kInf;
          return bd;
        }
        total += *cnv;
      }
      want.erase(wit);
    }
  }
  bd.convertCost = total - bd.opCost;
  return bd;
}

SolveResult Solver::solveLocal() const {
  SolveResult res;
  Assignment cur = seedAssignment(graph);
  //: 程序序 = IR 里单元出现顺序（和离线 `program_order()` 同义）。
  //: **按单元**枚举该单元槽位的笛卡尔积，取算子价最小的那一组；convert 一个字都不看。
  for (const Unit &u : graph.units) {
    std::map<std::string, std::string> bestState = cur[u.key];
    //: 先算 **seed 那一组**：只有**严格更便宜**才换。平手不动 —— 免得在测量噪声上乱跳
    //: （kW 轴的全距只有 0.65 ns，见 HANDOFF §3.11）；seed 本身是洞时任何可行组都能顶上。
    double best = std::numeric_limits<double>::infinity();
    if (auto c0 = unitCost(u, bestState))
      best = *c0;
    for (const auto &row : statesOf(u)) {
      std::map<std::string, std::string> st;
      for (size_t i = 0; i < u.slots.size() && i < row.size(); ++i)
        st[u.slots[i].value] = row[i];
      auto c = unitCost(u, st);
      if (c && *c < best) {
        best = *c;
        bestState = std::move(st);
      }
    }
    cur[u.key] = std::move(bestState);
  }
  res.assign = std::move(cur);
  res.cost = costOf(res.assign);
  return res;
}

SolveResult Solver::solveGreedy(unsigned maxRounds) const {
  SolveResult res;
  Assignment cur = seedAssignment(graph);
  //: ① 拓扑序构造：生产者先定，每步最小化"算子价 + 到**已定前驱**的 convert"。
  //:    （前驱 = 该单元输入 tensor 的 owner；还没定的前驱就按种子算，算不到就不计。）
  std::map<std::string, std::set<std::string>> deps;      // 单元 -> 消费者
  for (const Unit &u : graph.units)
    deps.emplace(u.key, std::set<std::string>());
  for (const auto &kv : graph.edges) {
    auto it = deps.find(kv.first);
    if (it != deps.end())
      for (const auto &v : kv.second)
        it->second.insert(v);
  }
  std::vector<const Unit *> fwd;
  std::set<std::string> placed;
  while (placed.size() < graph.units.size()) {
    std::vector<const Unit *> ready;
    for (const Unit &u : graph.units) {
      if (placed.count(u.key))
        continue;
      //: 前驱先定 = 所有"指向我的边"的源都已定。
      bool ok = true;
      for (const auto &kv : graph.edges)
        if (std::find(kv.second.begin(), kv.second.end(), u.key) != kv.second.end() &&
            !placed.count(kv.first))
          ok = false;
      if (ok)
        ready.push_back(&u);
    }
    if (ready.empty())
      for (const Unit &u : graph.units)
        if (!placed.count(u.key)) {
          ready.push_back(&u);
          break;
        }
    std::sort(ready.begin(), ready.end(),
              [](const Unit *a, const Unit *b) { return a->key < b->key; });
    for (const Unit *u : ready) {
      fwd.push_back(u);
      placed.insert(u->key);
    }
  }
  auto partial = [&](const Unit &u) {
    double c = 0.0;
    auto ns = unitCost(u, cur[u.key]);
    if (!ns)
      return std::numeric_limits<double>::infinity();
    c += *ns;
    for (const auto &t : u.ins) {
      //: 无决策槽不向生产者提要求（同一个 SSA value 只有一份 encoding）。
      if (slotIsPinned(u, t))
        continue;
      auto owner = graph.ownerOf.find(t);
      if (owner == graph.ownerOf.end() || !placed.count(owner->second))
        continue;                                  // 前驱还没定 → 这笔先不计
      auto p = cur.find(owner->second);
      auto s = cur[u.key].find(t);
      if (p == cur.end() || s == cur[u.key].end())
        continue;
      auto pit = p->second.find(t);
      if (pit == p->second.end() || s->second == pit->second)
        continue;
      auto cnv = convert(pit->second, s->second);
      if (!cnv)
        return std::numeric_limits<double>::infinity();
      c += *cnv;
    }
    return c;
  };
  for (const Unit *u : fwd) {
    //: ① 的"每步最小化"也**按单元**做（枚举该单元的笛卡尔积），理由同 `solveLocal`：
    //: 逐槽位在"需要跨槽协调"的轴（`tt.dot` 的 kWidth）上一阶邻域里没有可行点。
    //: 同样"平手不动"——先拿 seed 那一组当基线，只有严格更低才换。
    std::map<std::string, std::string> bestState = cur[u->key];
    double best = partial(*u);
    for (const auto &row : statesOf(*u)) {
      std::map<std::string, std::string> st;
      for (size_t i = 0; i < u->slots.size() && i < row.size(); ++i)
        st[u->slots[i].value] = row[i];
      cur[u->key] = st;
      double c = partial(*u);
      if (c < best) {
        best = c;
        bestState = std::move(st);
      }
    }
    cur[u->key] = std::move(bestState);
  }
  //: ② 迭代改进：逐个槽位对**总目标**做最优响应，直到单点改动不再下降。
  double bestCost = costOf(cur);
  for (unsigned round = 0; round < maxRounds; ++round) {
    bool improved = false;
    for (const Unit &u : graph.units) {
      for (const Slot &s : u.slots) {
        if (s.cands.empty())
          continue;
        const std::string here = cur[u.key][s.value];
        double localBest = bestCost;
        std::string localLab = here;
        for (const auto &lab : s.cands) {
          if (lab == here)
            continue;
          cur[u.key][s.value] = lab;
          double c = costOf(cur);
          if (c < localBest) {
            localBest = c;
            localLab = lab;
          }
        }
        cur[u.key][s.value] = localLab;
        if (localLab != here) {
          bestCost = localBest;
          improved = true;
        }
      }
    }
    if (!improved)
      break;
  }
  res.assign = std::move(cur);
  res.cost = costOf(res.assign);
  return res;
}

} // namespace layoutdp
