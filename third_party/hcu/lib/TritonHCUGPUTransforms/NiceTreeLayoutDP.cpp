//===- NiceTreeLayoutDP.cpp - 论文 §3.2.1 的 nice 树 DP（实验开关） ---------===//
//
// 这个 pass 是"离线 DP 落到编译器里"的第一步，**默认不接进管线**：只有显式打开
// （`FLAGTREE_NICETREE_DP=1`，见 third_party/hcu/backend/compiler.py）时才插到
// TTGIR 入口，用来和现管线（accelerate-matmul + remove-layout-conversions）A/B。
//
// 分工（和离线那一坨的关系）：
//   * `op_microbench/selection/dp.py`        前沿表 DP（等价形式，离线权威）
//   * `op_microbench/selection/dp_paper.py`  nice 树四转移（论文口径，离线对拍）
//   * 本 pass                                同一套决策图的**在线**版本
//
// 本 increment 做的是**决策侧**的前半段：
//   1. 把 TTGIR 折成决策图：单元（决策 op）/ 透传 / 删除 / smem 归并 —— 分类表和
//      `dp.py` 的 DECIDE/TRANSPARENT/DELETE/SMEM 一一对应，改一处要改两处；
//   2. 按 `--dump-json` 把图（单元、槽位、每单元的 encoding 别名）写出来，
//      离线侧用同一份 dump 跑 `dp.py` / `dp_paper.py`，**逐单元逐槽位对账**；
//   3. `--price-table` 给了价表就进 DP（nice 树四转移的 C++ 移植）。
//
// **已经接好的部分**（`layoutdp::Solver`，在 `LayoutDPCore.{h,cpp}` 里，本身不含 MLIR）：
//   * 价表 JSON 的装载 + `price_terms` 的等价实现（2-D 精确格子 → 锚点 + 单轴差值 →
//     负值按 NEGATIVE_FLOOR 截断），逐条对齐 `prices.PriceTable.price_terms`；
//   * 前沿表 DP（带回溯，出 assignment）与论文口径的 nice 树四转移（消元树 →
//     introduce/forget/join），两份在 mm/bmm/addmm 上都和 `dp.py` / `dp_paper.py`
//     的最优价**逐位一致**（见 `op_microbench/dpcore/check_dpcore.sh`）。
//
// 还没做（按顺序）：
//   * **TTGIR -> 决策图**：把下面的分类统计升级成 `dp.py::Graph._build` 的那套
//     （单元 / 成员 / 视图等价类 / ins-outs / owner / dot 的累加器合并）。产出的 JSON
//     要和 `selection/export_graph.py` **逐键一致**（`--dump-graph` 就是给这条对账用的）；
//   * 布局回写：把解出来的 layout 落回 op 的结果类型，`ttg.convert_layout` 由
//     remove-layout-conversions 按"相邻两端 layout 不同"自动插 —— **pass 自己不许
//     读已有的 convert**（那正是我们要重排的东西）。
//
//===--------------------------------------------------------------------===//

#include "TritonHCUGPUTransforms/Passes.h"
#include "TritonHCUGPUTransforms/LayoutDPCore.h"
#include "TritonHCUGPUTransforms/LayoutDPGraph.h"
#include "TritonHCUGPUTransforms/LayoutDPJson.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#undef DEBUG_TYPE
#define DEBUG_TYPE "tritonhcugpu-nice-tree-layout-dp"

using namespace mlir;

namespace {

//: 自带 layout 自由度、价表里有价的 op（= `dp.py` 的 `DECIDE`）。
//: 改这里要同时改 `op_microbench/selection/dp.py`。
bool isDecideOp(StringRef op) {
  return op == "tt.dot" || op == "tt.load" || op == "tt.store" ||
         op == "hcug.buffer_load" || op == "hcug.buffer_store";
}

//: smem 流水线：并进下游 `tt.dot` 单元（= `dp.py` 的 `SMEM`）。
bool isSmemOp(StringRef op) {
  return op == "ttg.local_alloc" || op == "ttg.local_load" ||
         op == "ttg.local_store" || op == "ttg.local_dealloc";
}

//: 透传/视图：收缩进相邻单元（= `dp.py` 的 `TRANSPARENT`）。
bool isTransparentOp(StringRef op) {
  return op == "tt.splat" || op == "tt.broadcast" || op == "tt.expand_dims" ||
         op == "ttg.slice" || op == "ttg.memdesc_index" || op == "tt.make_range" ||
         op == "ttg.convert_layout";
}

//: 没有 tensor 语义：从图里删掉（= `dp.py` 的 `DELETE`；`ttg.convert_layout`
//: 虽然在 TRANSPARENT 里，但它的**两个端点要并成同一个布局变量**，见 `dp.py`
//: `_view_classes()` 的说明 —— 这一版先只做分类统计，等价类留给下一步）。
bool isDeleteOp(StringRef op) {
  static const llvm::StringSet<> del = {
      "arith.constant", "arith.addi",  "arith.muli",   "arith.subi",
      "arith.cmpi",     "arith.divsi", "arith.remsi",  "arith.minsi",
      "arith.andi",     "arith.extsi", "arith.trunci", "arith.truncf",
      "tt.get_program_id", "scf.yield"};
  return del.contains(op);
}

//: 决策图的一行：单元（决策 op 或 smem）及其在 IR 里的位置。
struct UnitRow {
  std::string op;
  unsigned index;          //: 在本次遍历里的序号（和 dump 里的 `#n` 对应）
  unsigned numOperands;
  unsigned numResults;
};

//: 环境变量读取（空/未设都返回 `fallback`）。
inline std::string envOr(const char *name, const char *fallback) {
  const char *v = std::getenv(name);
  return (v == nullptr) ? std::string(fallback) : std::string(v);
}

} // namespace

namespace mlir {

#define GEN_PASS_DEF_TRITONHCUGPUNICETREELAYOUTDP
#include "TritonHCUGPUTransforms/Passes.h.inc"

namespace {

struct TritonHCUGPUNiceTreeLayoutDPPass
    : impl::TritonHCUGPUNiceTreeLayoutDPBase<
          TritonHCUGPUNiceTreeLayoutDPPass> {
  using Base::Base;

  //: 把 `enc` 换到 `t` 上（张量与 memdesc 两路；别的类型原样返回）。
  static Type withEncoding(Type t, Attribute enc) {
    if (!enc)
      return t;
    if (auto r = dyn_cast<RankedTensorType>(t))
      return RankedTensorType::get(r.getShape(), r.getElementType(), enc);
    if (auto m = dyn_cast<mlir::triton::gpu::MemDescType>(t))
      return mlir::triton::gpu::MemDescType::get(m.getShape(), m.getElementType(),
                                                 enc, m.getMemorySpace(),
                                                 m.getMutableMemory());
    return t;
  }

  //: 一个 value 的 encoding（张量 / memdesc 都取得到）。`LayoutDPGraph.cpp` 里那份
  //: `encOf` 是文件内的（不在头里），回写这边要单独有一份 —— 两处语义必须一致。
  static Attribute encOf(Value v) {
    Type t = v.getType();
    if (auto r = dyn_cast<RankedTensorType>(t))
      return r.getEncoding();
    if (auto m = dyn_cast<mlir::triton::gpu::MemDescType>(t))
      return m.getEncoding();
    return {};
  }

  //: 给一个 value 换类型，**顺手维护它的"随类型走"的属性**。
  //: 现在只有一条：`arith.constant dense<…> : tensor<…, enc>` 的 `value` 属性类型必须
  //: 等于结果类型 —— 只改结果不改属性，实测报
  //: `'arith.constant' op failed to verify that all of {value, result} have same type`。
  //: （FlagGems 的 mm 用 `tl.zeros` 初始化累加器 → 循环的 init 就是一个 `arith.constant`，
  //: 控制流边界同步改到它时就会踩这条。）
  static void retype(Value v, Type nt) {
    if (!v || nt == v.getType())
      return;
    if (Operation *d = v.getDefiningOp()) {
      if (auto cst = dyn_cast<arith::ConstantOp>(d)) {
        if (auto da = dyn_cast<DenseElementsAttr>(cst.getValue())) {
          if (auto newTy = dyn_cast<ShapedType>(nt)) {
            if (da.isSplat())
              cst->setAttr("value",
                           DenseElementsAttr::get(newTy, da.getSplatValue<Attribute>()));
            else
              cst->setAttr("value", da.reshape(newTy));
          }
        }
      }
    }
    v.setType(nt);
  }

  //: `v` 的 encoding 族（认不出返回 ""）。
  static std::string familyOf(Value v) {
    std::string fam;
    layoutdp::Fields f;
    if (!layoutdp::fieldsOfEncoding(encOf(v), fam, f))
      return "";
    return fam;
  }

  //: ---- 布局回写 ---------------------------------------------------------------
  //:
  //: 两条规则，都是"不做就写出 verifier 不认的 IR"逼出来的：
  //:
  //: 1. **按 value 自己那一侧的族写，而且只写"产出它的那个单元"给的价签。**
  //:    DP 的解是**按单元**给的：并类之后同一个布局变量在 load 那侧是 `blocked`、
  //:    在 dot 那侧是 `dot_op`，中间那条 `ttg.convert_layout` 就是这次搬运。消费者
  //:    那一侧的要求**不写进 IR** —— 它正是收尾 `remove-layout-conversions` 要插
  //:    `ttg.convert_layout` 的地方（pass 自己一条都不插）。
  //:
  //: 2. **同型约束必须整块一起改。** `tt.load/tt.store` 的 verifier 要求
  //:    结果/存储值的类型 == 指针的 pointee 类型（含 encoding）；`scf.for` 要求
  //:    `iter_args` / block arg / `scf.yield` / 循环结果四者类型一致；`tt.addptr`
  //:    要求结果 == 指针。只改一端就会挂（实测报的是
  //:    `'tt.store' op failed to verify that value type matches ptr type`）。
  //:    所以先把这些"必须同型"的 value 并成连通块（并查集），逐块统一写；块内出现
  //:    **两个不同**的价签就整块不动（宁可不动，也不写出坏 IR）。
  static size_t applyAssign(ModuleOp mod, const layoutdp::GraphBuildResult &built,
                            const layoutdp::Assignment &assign,
                            const layoutdp::LabelTable &labels,
                            std::vector<std::string> &warnings) {
    const bool dbg = std::getenv("FLAGTREE_NICETREE_DP_DEBUG") != nullptr;
    if (dbg)
      llvm::errs() << "[nice-tree-dp]   回写: 进入（单元 " << built.graph.units.size()
                   << "，类 " << built.classValues.size() << "）\n";
    //: **视图算子保护**（"把这些槽位钉死"）：`tt.expand_dims` / `tt.broadcast` /
    //: `tt.trans` / `tt.reshape` / `tt.split` / `tt.join` / `tt.cat` 是 rank/layout-only
    //: 的算子，它们的结果类型是**从操作数推导**的。回写若只改一边，verifier 就报
    //: `inferred type(s) ... are incompatible with return type(s)`（实测 vLLM MoE 的
    //: `a_base = a_ptr + (offs_token[:, None] // top_k * stride_am)` 那条 `tt.expand_dims`）。
    //: 这里把这些算子的**操作数和结果**都标成"受保护"，任何类只要含一个受保护的成员，
    //: 整块不写 —— DP 少动一点偏移量/索引链的自由度，换来回写后的 IR 一定自洽。
    llvm::DenseSet<Value> viewProtected;
    mod.walk([&](Operation *op) {
      StringRef n = op->getName().getStringRef();
      if (!(n == "tt.expand_dims" || n == "tt.broadcast" || n == "tt.trans" ||
            n == "tt.reshape" || n == "tt.split" || n == "tt.join" || n == "tt.cat"))
        return;
      for (Value o : op->getOperands())
        viewProtected.insert(o);
      for (Value r : op->getResults())
        viewProtected.insert(r);
    });
    //: ---- 0) 诊断：`tt.dot` 共用累加器/操作数时 parent 会不会打架 --------------
    //: 一个 value 可能**同时**是某个 dot 的结果、又是另一个 dot 的累加器（FlagGems 的 mm
    //: 是 split-K：`dot1` 的 partial 接着喂 `dot2`）。verifier 要求
    //: `D == C == A 的 dot_op parent`，两个 dot 的 parent 不同时，"同一个 SSA 值要两种
    //: 布局"看上去矛盾 —— 但它在 IR 上**是实现得了的**：拿一条 `ttg.convert_layout`
    //: 把第二个消费者要的那一份物化出来就行（见下面 `tt.dot` 收尾那一段）。
    //: 这里只**记账 + 打警告**（让人知道这次回写会插搬运），不再"整块不写"。
    {
      std::vector<std::pair<Attribute, std::vector<Value>>> dotAcc;
      for (const auto &u : built.graph.units) {
        if (u.op != "tt.dot" || u.mmaSlot < 0 ||
            static_cast<size_t>(u.mmaSlot) >= u.slots.size())
          continue;
        auto uit = assign.find(u.key);
        const std::string &accSlot = u.slots[u.mmaSlot].value;
        auto lit = built.classLike.find(accSlot);
        if (uit == assign.end() || lit == built.classLike.end())
          continue;
        auto sit = uit->second.find(accSlot);
        if (sit == uit->second.end())
          continue;
        Attribute par = layoutdp::encodingOfLabel(lit->second, sit->second, labels);
        if (!par)
          continue;
        auto vit = built.classValues.find(accSlot);
        dotAcc.push_back({par, vit == built.classValues.end() ? std::vector<Value>()
                                                             : vit->second});
      }
      for (size_t i = 0; i < dotAcc.size(); ++i)
        for (size_t j = i + 1; j < dotAcc.size(); ++j) {
          if (dotAcc[i].first == dotAcc[j].first)
            continue;
          bool share = false;
          for (Value a : dotAcc[i].second) {
            for (Value b : dotAcc[j].second)
              if (a == b) {
                share = true;
                break;
              }
            if (share)
              break;
          }
          if (!share)
            continue;
          //: 不是"整块不写"了 —— 下面 `tt.dot` 收尾会在这条边上**插一条 convert**
          //: （拿一个要求布局的新值喂第二个 dot）。DP 给这条边**已经计过 convert 的价**
          //: （这次 convert 1750.5 ns，占大头），P5c 里 `mfma↔mfma` 那 144 条实测格
          //: 就是给它的 —— 模型算了这笔钱，回写就该把这条搬运**物化**出来。
          warnings.push_back("两个 `tt.dot` 共用同一个累加器值、要了不同的 mma parent"
                             "（split-K）→ 在那条边上插 convert（DP 已计过这笔价）");
        }
    }
    // ---- 1) 同型连通块（并查集） -------------------------------------------
    DenseMap<Value, Value> uf;
    std::function<Value(Value)> find = [&](Value v) -> Value {
      auto it = uf.find(v);
      if (it == uf.end()) {
        uf[v] = v;
        return v;
      }
      if (it->second == v)
        return v;
      Value r = find(it->second);
      it->second = r;
      return r;
    };
    auto sameType = [&](Value a, Value b) {
      if (!a || !b || !encOf(a) || !encOf(b))
        return;
      Value ra = find(a), rb = find(b);
      if (ra != rb)
        uf[rb] = ra;
    };
    mod.walk([&](Operation *op) {
      StringRef n = op->getName().getStringRef();
      auto t = [&](unsigned i) -> Value {
        return i < op->getNumResults() ? op->getResult(i) : Value();
      };
      auto o = [&](unsigned i) -> Value {
        return i < op->getNumOperands() ? op->getOperand(i) : Value();
      };
      if (n == "tt.load" || n == "hcug.buffer_load") {
        sameType(o(0), t(0));                       // 结果 == 指针的 pointee
        //: masked load 的 `other`（默认值）也要和结果同型 —— 回写改了结果的 layout 后，
        //: `other` 的 `tt.splat` 还留在旧 layout，verifier 报
        //: `'tt.load' op failed to verify that other matches ptr type`。
        unsigned otherIdx = (n == "tt.load") ? 2u : 3u;
        if (op->getNumOperands() > otherIdx)
          sameType(o(otherIdx), t(0));
      }
      else if (n == "tt.store" || n == "hcug.buffer_store") {
        sameType(o(n == "tt.store" ? 1u : 0u),      // 存储值（buffer_store 的 value 在 0）
                 o(n == "tt.store" ? 0u : 1u));     // 指针
        if (op->getNumOperands() >= 3)              // mask 也要跟指针同型
          sameType(o(0), o(2));
        if (n == "hcug.buffer_store" && op->getNumOperands() >= 3)
          sameType(o(1), o(2));
      } else if (n == "tt.addptr") {
        //: `tt.addptr` 的 verifier 是 **"所有操作数 encoding 相同"**（不是只有 ptr↔结果）——
        //: 实测报的是 `'tt.addptr' op requires the same encoding for all operands`。
        //: 所以偏移量也得一起改（偏移量在本内核里是 `tt.splat` 的结果，改它没有副作用）。
        sameType(o(0), t(0));
        sameType(o(0), o(1));
      }
      else if (n == "arith.truncf" || n == "arith.extf" || n == "arith.truncf" ||
               n == "tt.fp_to_fp")
        sameType(o(0), t(0));
      else if (n.starts_with("arith.") || n.starts_with("math.")) {
        //: `arith`/`math` 的逐元素张量算子是 `SameOperandsAndResultType` —— **含 encoding**。
        //: 实测报的是 `'arith.addi' op requires the same encoding for all operands and results`
        //: （指针偏移量的链：`%off = arith.addi %a, %b`）。所以整条链一起改。
        for (unsigned i = 0; i < op->getNumOperands(); ++i)
          sameType(o(i), t(0));
      } else if (n == "tt.broadcast") {
        //: `tt.broadcast` 只改形状、encoding 不变（verifier 同 `SameOperandsAndResultType`
        //: 含 encoding；conv2d 实测报 `'tt.broadcast' op requires the same encoding for
        //: all operands and results`）。它和 `tt.splat`/`tt.expand_dims` 不一样：后两者
        //: 的源是 scalar / `slice`，结果才是派生编码，广播的源已经是张量。
        sameType(o(0), t(0));
      }
      //: ⚠️ **`tt.splat` / `tt.expand_dims` 故意不并进来**：它们的结果是**派生**编码
      //: （`expand_dims` 的结果由 `slice` 源推出来），不是同一份存储。并进来的话，下面
      //: "整块写同一个 encoding"会把一个 `slice{...}` 源强行写成 `#blocked`（或者反过来），
      //: 比不写更糟。
      //: `slice` 那一侧的换算是**逐 value** 做的（见下面 `SliceEncodingAttr` 那一段）。
      else if (n == "tt.dot")
        sameType(o(2), t(0));                       // 累加器 == 结果
      else if (n == "scf.for") {
        auto loop = cast<scf::ForOp>(op);
        auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
        for (unsigned i = 0; i < loop.getNumResults(); ++i) {
          Value init = loop.getInitArgs()[i];
          Value arg = loop.getRegionIterArgs()[i];
          Value y = i < yield.getNumOperands() ? yield.getOperand(i) : Value();
          Value res = loop.getResult(i);
          sameType(init, arg);
          sameType(arg, y);
          sameType(y, res);
        }
      } else if (n == "scf.if") {
        //: `scf.if` 的每个分支 `scf.yield` 的操作数类型必须等于 `scf.if` 的结果类型。
        //: 真实内核里有它（FlagGems addmm），实测报
        //: `'scf.if' op along control flow edge from Region #0 to parent results: source
        //: type #0 … should match input type #0 …` —— 和 `scf.for` 是同一类"控制流边界"。
        for (unsigned r = 0; r < op->getNumRegions(); ++r) {
          Region &reg = op->getRegion(r);
          auto y = dyn_cast<scf::YieldOp>(reg.front().getTerminator());
          if (!y)
            continue;
          for (unsigned i = 0; i < y.getNumOperands() && i < op->getNumResults(); ++i)
            sameType(y.getOperand(i), op->getResult(i));
        }
      }
    });
    if (dbg)
      llvm::errs() << "[nice-tree-dp]   回写: 同型并查集 " << uf.size()
                   << " 个 value\n";

    // ---- 2) 每个 value "该拿哪个价签" --------------------------------------
    //: 只认"产出它的单元"那一侧；产出者是 `ttg.convert_layout`（没有单元）的 value
    //: 取**消费它的单元**那一侧（那正是这条 convert 要去搬到的目标）。
    //: `mlir::Value`/`mlir::Attribute` 都没有 `operator<` —— 这两张表都用 DenseMap，
    //: "有没有冲突"用小 vector 手查（一块里最多几个价签，不值得上 set）。
    //: **生产者优先**：一个槽位在"产出它的单元"那一侧给的价签是**决定**（要落到 IR 上）；
    //: 在"消费它的单元"那一侧给的（值是 `ttg.convert_layout`/视图的结果，没有产出单元）
    //: 只是**请求** —— 兑现不了就交给收尾 pass 插 convert。两块要求打架时决定赢
    //: （否则 `tt.store` 那侧的请求会把 load 的决定整块顶掉，实测就是"改了 0 个"）。
    DenseMap<Value, Attribute> desiredProd, desiredFree;
    size_t nOffer = 0;
    auto offer = [&](Value v, Attribute enc, const std::string &why, bool producer) {
      if (!enc || !encOf(v))
        return;
      std::string vFam = familyOf(v);
      std::string fam;
      layoutdp::Fields f;
      if (!layoutdp::fieldsOfEncoding(enc, fam, f) || fam != vFam)
        return;                                     // 族不同 -> 这一侧不归它管
      ++nOffer;
      auto &tbl = producer ? desiredProd : desiredFree;
      if (tbl.count(v))
        return;
      tbl[v] = enc;
      if (dbg)
        llvm::errs() << "[nice-tree-dp]     提名 " << why << " 族=" << fam
                     << (producer ? "（产出侧）" : "（消费侧）") << "\n";
    };
    for (const auto &u : built.graph.units) {
      auto uit = assign.find(u.key);
      if (uit == assign.end())
        continue;
      //: `dot_op` 的 parent 要拿**本单元 mma 槽位**的最终选择现拼。
      Attribute mmaAttr;
      if (u.mmaSlot >= 0 && static_cast<size_t>(u.mmaSlot) < u.slots.size()) {
        const std::string &mmaSlot = u.slots[u.mmaSlot].value;
        auto sit = uit->second.find(mmaSlot);
        auto lit = built.classLike.find(mmaSlot);
        if (sit != uit->second.end() && lit != built.classLike.end())
          mmaAttr = layoutdp::encodingOfLabel(lit->second, sit->second, labels);
      }
      for (const auto &s : u.slots) {
        auto sit = uit->second.find(s.value);
        if (sit == uit->second.end())
          continue;
        auto fit = labels.byLabel.find(sit->second);
        if (fit == labels.byLabel.end())
          continue;
        auto vit = built.classValues.find(s.value);
        if (vit == built.classValues.end())
          continue;
        if (dbg)
          llvm::errs() << "[nice-tree-dp]   回写: 单元 " << u.key << " 槽 "
                       << s.value << " -> 价签 " << sit->second << "（类 "
                       << vit->second.size() << " 个 value）\n";
        for (Value v : vit->second) {
          if (!v || !encOf(v))
            continue;
          //: 归属：产出它的单元 != 本单元 -> 不归本单元管。
          auto wit = built.valueUnit.find(v);
          bool producedHere = (wit != built.valueUnit.end() && wit->second == u.key);
          bool freeValue = (wit == built.valueUnit.end());   // convert/view 的结果
          if (!producedHere && !freeValue)
            continue;
          Attribute enc;
          if (fit->second.family == "dot_op") {
            if (!mmaAttr && !producedHere)
              continue;
            Attribute parent = mmaAttr;
            if (!parent) {
              auto pit = built.classLike.find(s.value);
              if (pit != built.classLike.end())
                parent = pit->second;
            }
            if (!parent)
              continue;
            auto ctx = parent.getContext();
            enc = mlir::triton::gpu::DotOperandEncodingAttr::get(
                ctx,
                static_cast<unsigned>(fit->second.fields.count("op_idx")
                                          ? fit->second.fields.at("op_idx")[0] : 0),
                parent,
                static_cast<unsigned>(fit->second.fields.count("k_width")
                                          ? fit->second.fields.at("k_width")[0] : 0));
          } else {
            Attribute like = encOf(v);
            std::string lFam;
            layoutdp::Fields lf;
            //: 族不一致就**别造属性** —— 用 dot_op 的 CTALayout 去建一个 blocked 属性会
            //: 得到一个 `CTAEncodingAttr` 为空的坏属性；而且语义上这条 assignment 本来
            //: 就不该写这一侧（那一侧的搬运归收尾 pass）。
            if (!like || !layoutdp::fieldsOfEncoding(like, lFam, lf) ||
                lFam != fit->second.family)
              continue;
            //: **rank 门**：价签的 rank（`blocked` 看 `size_per_thread`、`amd_mfma` 看
            //: `warps_per_cta`）必须和这个 value 的**张量 rank** 一致。`fieldsOfEncoding`
            //: 会递归到 slice 的 parent，所以一个「2-D blocked 派生的 1-D slice」在它那里
            //: 也是 rank-2 的字段 —— 但值本身是 1-D，把 rank-2 的价签写上去会造出
            //: rank 不匹配的 `BlockedEncodingAttr`（实测 verifier 直接 assert：
            //: `BlockedEncodingAttr and CTALayout's fields must have the same rank`）。
            //: 这类槽位（vLLM MoE 的偏移量/索引链）保持原样，不动。
            {
              unsigned vRank = 0;
              if (auto rt = dyn_cast<RankedTensorType>(v.getType()))
                vRank = static_cast<unsigned>(rt.getShape().size());
              unsigned lRank = 0;
              const char *rankField = fit->second.family == "blocked"
                                          ? "size_per_thread"
                                      : fit->second.family == "amd_mfma"
                                          ? "warps_per_cta"
                                          : nullptr;
              if (rankField) {
                auto rit = fit->second.fields.find(rankField);
                if (rit != fit->second.fields.end())
                  lRank = static_cast<unsigned>(rit->second.size());
              }
              if (vRank && lRank && vRank != lRank) {
                if (dbg)
                  llvm::errs() << "[nice-tree-dp]   回写: 跳过 rank 不符的槽位 "
                               << u.key << "/" << s.value << "（值 rank " << vRank
                               << " vs 价签 rank " << lRank << "）\n";
                continue;
              }
            }
            enc = layoutdp::encodingOfLabel(like, sit->second, labels);
          }
          offer(v, enc, u.key + "/" + s.value, producedHere);
        }
      }
    }
    if (dbg)
      llvm::errs() << "[nice-tree-dp]   回写: 提名完成（产出侧 "
                   << desiredProd.size() << " 个 / 消费侧 " << desiredFree.size()
                   << " 个）\n";

    // ---- 3) 逐块统一写 ------------------------------------------------------
    //: 块 -> 这一块里被"点过名"的价签。**产出侧**优先；>1 个不同的就整块不动。
    auto addUnique = [](SmallVector<Attribute, 2> &ws, Attribute a) {
      for (Attribute x : ws)
        if (x == a)
          return;
      ws.push_back(a);
    };
    DenseMap<Value, SmallVector<Attribute, 2>> compProd, compFree;
    for (const auto &kv : desiredProd)
      addUnique(compProd[find(kv.first)], kv.second);
    for (const auto &kv : desiredFree)
      addUnique(compFree[find(kv.first)], kv.second);
    DenseMap<Value, SmallVector<Attribute, 2>> compWant;
    for (const auto &kv : compProd) {
      compWant[kv.first] = kv.second;
    }
    for (const auto &kv : compFree) {
      if (compWant.count(kv.first))
        continue;                     // 有产出侧决定 -> 消费侧的请求让位
      compWant[kv.first] = kv.second;
    }
    DenseMap<Value, SmallVector<Value, 8>> compMembers;
    for (const auto &kv : uf)
      compMembers[find(kv.first)].push_back(kv.first);
    if (dbg)
      llvm::errs() << "[nice-tree-dp]   回写: 点名（产出侧 " << desiredProd.size()
                   << " / 消费侧 " << desiredFree.size() << "），落在 "
                   << compWant.size() << " 块\n";
    size_t changed = 0, skipped = 0, nConflict = 0, nBlocked = 0;
    for (const auto &kv : compWant) {
      if (kv.second.size() != 1) {
        ++skipped;
        if (++nConflict <= 8)
          warnings.push_back("回写跳过一块（**硬约束块**里有 " +
                             std::to_string(kv.second.size()) + " 个不同价签）");
        continue;
      }
      Attribute enc = kv.second.front();
      std::string fam;
      layoutdp::Fields f;
      if (!layoutdp::fieldsOfEncoding(enc, fam, f))
        continue;
      auto mit = compMembers.find(kv.first);
      if (mit == compMembers.end())
        continue;
      //: **先探一遍**：这一块里只要有一个成员"搬不过去"（族不同、又不是能换算的
      //: `slice`），就整块都不写。硬约束要求它们**同型**（`scf.for` 的
      //: init/iter_arg/yield/result、`tt.store` 的 ptr↔value、`arith` 的
      //: `SameOperandsAndResultType` …），写一半就是实测报的
      //: `'scf.for' 0-th init 与 0-th region iter_arg 类型不同` /
      //: `'scf.if' … should match input type`。
      bool materializable = true;
      for (Value v : mit->second) {
        Attribute cur = encOf(v);
        if (!cur)
          continue;
        //: 视图算子的端点：整块不写（见上面 `viewProtected` 的说明）。
        if (viewProtected.contains(v)) {
          materializable = false;
          break;
        }
        if (familyOf(v) == fam)
          continue;
        if (auto se = dyn_cast<mlir::triton::gpu::SliceEncodingAttr>(cur)) {
          std::string pFam;
          layoutdp::Fields pf;
          if (layoutdp::fieldsOfEncoding(se.getParent(), pFam, pf) && pFam == fam &&
              dyn_cast<mlir::triton::gpu::DistributedEncodingTrait>(enc))
            continue;
        }
        materializable = false;
        break;
      }
      if (!materializable) {
        ++skipped;
        ++nBlocked;
        continue;
      }
      for (Value v : mit->second) {
        Attribute cur = encOf(v);
        if (!cur)
          continue;
        Attribute target;
        if (familyOf(v) == fam) {
          target = enc;
        } else if (auto se = dyn_cast<mlir::triton::gpu::SliceEncodingAttr>(cur)) {
          //: `slice{axis,parent}`（`tt.make_range`/`tt.splat`/`tt.expand_dims` 那侧）：
          //: 一族跟着 **parent** 走，新编码就是"新 parent 的切片"。少了这一条，
          //: `arith.addi` 那类 `SameOperandsAndResultType` 就会两端 encoding 不同
          //: （实测：`%13 = arith.addi(%12, %10)` 的结果被改了、两个操作数没改）。
          std::string pFam;
          layoutdp::Fields pf;
          if (!layoutdp::fieldsOfEncoding(se.getParent(), pFam, pf) || pFam != fam)
            continue;
          auto par = dyn_cast<mlir::triton::gpu::DistributedEncodingTrait>(enc);
          if (!par)
            continue;
          target = mlir::triton::gpu::SliceEncodingAttr::get(v.getContext(),
                                                             se.getDim(), par);
        } else {
          continue;                       // 别的族/别的编码: 不动它
        }
        Type nt = withEncoding(v.getType(), target);
        if (nt != v.getType()) {
          if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG")) {
            Operation *d = v.getDefiningOp();
            llvm::errs() << "[nice-tree-dp]         回写 " << fam << " -> "
                         << (d ? d->getName().getStringRef() : StringRef("<blockarg>"));
            if (d)
              llvm::errs() << "#" << cast<OpResult>(v).getResultNumber();
            llvm::errs() << "\n";
          }
          retype(v, nt);                    // 常量属性一起维护（见 `retype` 的说明）
          ++changed;
        }
      }
    }
    if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
      llvm::errs() << "[nice-tree-dp]   回写: 提名 " << (desiredProd.size() +
                                                        desiredFree.size())
                   << " 个 value · 同型块 " << compWant.size() << "（跳过 "
                   << skipped << " 块：价签冲突 " << nConflict << "，搬不过去 "
                   << nBlocked << "）\n";
    return changed;
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    //: `FLAGTREE_NICETREE_DP_NOOP=1` 时立刻返回 —— 用来分清"是我们的代码挂了"还是
    //: "换了管线这一步（拿掉 accelerate-matmul / mls-encoding-insertion）本来就编不过"。
    if (const char *noop = std::getenv("FLAGTREE_NICETREE_DP_NOOP"))
      if (std::string(noop) != "0" && std::string(noop) != "false" &&
          std::string(noop) != "")
        return;
    //: 三个参数走环境变量（pybind 只绑无参构造，见 triton_hcu.cc 的说明）；
    //: pass 选项仍然保留，MLIR 侧（`--tritonhcugpu-nice-tree-layout-dp`）可直接传。
    std::string pricePath = priceTablePath.empty()
                                ? envOr("FLAGTREE_NICETREE_DP_PRICE", "")
                                : priceTablePath;
    //: 决策图 JSON：**离线基准**（`selection/export_graph.py` 建的同一张图）。
    //: 给了它就用它（用来对账"IR 建的图 vs 离线建的图"）；**不给就从 IR 现建**
    //: （`layoutdp::buildGraphFromIR`）——那才是这条路的正常形态。
    std::string graphPath = graphJsonPath.empty()
                                ? envOr("FLAGTREE_NICETREE_DP_GRAPH", "")
                                : graphJsonPath;
    std::string dumpPath = dumpJsonPath.empty()
                               ? envOr("FLAGTREE_NICETREE_DP_DUMP", "")
                               : dumpJsonPath;
    int k = topK;
    if (const char *env = std::getenv("FLAGTREE_NICETREE_DP_TOPK"))
      k = std::atoi(env);
    if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
      llvm::errs() << "[nice-tree-dp] run: price='" << pricePath << "' graph='"
                   << graphPath << "' dump='" << dumpPath << "' topk=" << k << "\n";
    //: 把"进这个 pass 时的 IR"整段打出来。位置一换（早段 vs `mls-encoding-insertion`
    //: 那一格），IR 里的 op / 族完全是两回事 —— 这是判断"价表口径对不上对不对"的
    //: 唯一硬证据，比读管线名字可靠。
    if (const char *p = std::getenv("FLAGTREE_NICETREE_DP_DUMP_TTGIR")) {
      if (*p) {
        std::error_code ec2;
        llvm::raw_fd_ostream os(p, ec2, llvm::sys::fs::OF_Text);
        if (ec2)
          llvm::errs() << "[nice-tree-dp] 写不了 TTGIR " << p << ": " << ec2.message() << "\n";
        else
          mod.print(os);
      }
    }
    unsigned idx = 0, nDecide = 0, nSmem = 0, nTransparent = 0, nDelete = 0,
             nOther = 0;
    std::vector<UnitRow> units;
    mod.walk([&](Operation *op) {
      if (op->getNumRegions() > 0 && !isa<scf::ForOp>(op))
        return;                       // 只看叶子 op + scf.for（和 dp.py 同粒度）
      StringRef name = op->getName().getStringRef();
      unsigned i = idx++;
      if (isDecideOp(name)) {
        units.push_back({name.str(), i, op->getNumOperands(),
                         op->getNumResults()});
        ++nDecide;
      } else if (isSmemOp(name)) {
        units.push_back({name.str(), i, op->getNumOperands(),
                         op->getNumResults()});
        ++nSmem;
      } else if (isTransparentOp(name)) {
        ++nTransparent;
      } else if (isDeleteOp(name)) {
        ++nDelete;
      } else {
        ++nOther;
      }
    });

    LLVM_DEBUG(llvm::dbgs() << "[nice-tree-dp] op 行 " << idx << " -> 单元 "
                            << units.size() << "（决策 " << nDecide << " smem "
                            << nSmem << "，透传 " << nTransparent << "，删除 "
                            << nDelete << "，其它 " << nOther << "）\n");

    //: ---- 价表 + DP ----------------------------------------------------------
    //: 价表和决策图都是 JSON（`op_microbench/selection/export_prices.py` /
    //: `export_graph.py` 产出），装载代码与离线对拍工具**同一份**
    //: （`layoutdp::priceTableFromJson` / `graphFromJson`），所以这里出的数就是
    //: `op_microbench/dpcore/check_dpcore.sh` 验过的那个数。
    std::optional<layoutdp::SolveResult> solved;
    layoutdp::Solver::CostBreakdown dpBreakdown;
    std::string dpSolverName = "dp";
    std::optional<layoutdp::GraphBuildResult> built;
    std::optional<layoutdp::Graph> fromJson;
    if (!pricePath.empty()) {
      auto pdoc = layoutdp::parseJsonFile(pricePath);
      layoutdp::PriceTable price;
      layoutdp::LabelTable labels;
      if (pdoc) {
        price = layoutdp::priceTableFromJson(*pdoc);
        labels = layoutdp::labelTableFromJson(*pdoc);
      }
      if (pdoc && !graphPath.empty()) {
        auto gdoc = layoutdp::parseJsonFile(graphPath);
        if (gdoc)
          fromJson = layoutdp::graphFromJson(*gdoc);
      } else if (pdoc) {
        //: 正常形态：**从 IR 现建图**。
        built = layoutdp::buildGraphFromIR(mod, price, labels, k);
      }
      const layoutdp::Graph *graph = nullptr;
      std::string src;
      if (built) {
        graph = &built->graph;
        src = "IR";
      } else if (fromJson) {
        graph = &*fromJson;
        src = graphPath;
      }
      if (graph && !graph->units.empty()) {
        layoutdp::Solver solver(*graph, price);
        if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
          for (const auto &u : graph->units)
            for (const auto &s : u.slots)
              llvm::errs() << "[nice-tree-dp]   槽 " << u.key << "/" << s.value
                           << " seed=" << s.seed << " 域=" << s.cands.size() << "\n";
        //: 选哪个求解器：`dp`（默认，论文 §3.2.1）/ `local` / `greedy`（论文 §4.1 的两个
        //: 基线）。三者共用同一套价与记账，只有"怎么选"不同。
        std::string which = "dp";
        if (const char *e = std::getenv("FLAGTREE_NICETREE_DP_SOLVER"))
          which = e;
        //: 枚举用：`FLAGTREE_NICETREE_DP_FORCE=<json>`，格式和 dump 的 `dp_assign`
        //: 相同（`{unit_key: {slot: 价签}}`）。给了它就**跳过求解器**，直接把这组
        //: assignment 当解来回写 —— 于是"把一个组合强制落到 IR 上"复用了 DP 自己那套
        //: 回写（含 convert 插入、控制流边界同步），不用在 Python 里重写一遍。
        std::optional<layoutdp::Assignment> forced;
        if (const char *fp = std::getenv("FLAGTREE_NICETREE_DP_FORCE")) {
          if (*fp) {
            if (auto fdoc = layoutdp::parseJsonFile(fp)) {
              if (auto *fobj = fdoc->getAsObject()) {
                layoutdp::Assignment a;
                for (const auto &kv : *fobj)
                  if (auto *per = kv.second.getAsObject())
                    for (const auto &s : *per)
                      if (auto lab = s.second.getAsString())
                        a[kv.first.str()][s.first.str()] = lab->str();
                if (!a.empty())
                  forced = std::move(a);
              }
            }
          }
        }
        layoutdp::SolveResult res;
        if (forced) {
          res.assign = *forced;
          res.cost = solver.breakdown(res.assign).total();
          which = "force";
        } else if (which == "local") {
          res = solver.solveLocal();
        } else if (which == "greedy") {
          res = solver.solveGreedy();
        } else {
          res = solver.solve();
        }
        auto bd = solver.breakdown(res.assign);
        dpBreakdown = bd;
        dpSolverName = which;
        //: nice 树那份实现（论文 §3.2.1 的对照解）**只用来打"一致/不一致"这一行日志**，
        //: 产生的 assignment 一个字都不进 IR。关掉它不影响任何回写结果。
        //:
        //: 代价上它是**第二遍同量级的枚举**：本机在 mm/bmm/addmm 上量过，
        //: 这三张图小（mm 前沿表 1.06e6 次枚举，总 4.0s），`--no-both` 与默认差不出显著
        //: （4.036s vs 4.018s）；但真实内核上前沿表本身就能到 3.5e7 次枚举
        //: （`add_rms_norm`，2400s 上限都跑不完），那是同一套枚举再跑一遍。
        //: `FLAGTREE_NICETREE_DP_CHECK=0` 可以关掉它。
        const char *checkEnv = std::getenv("FLAGTREE_NICETREE_DP_CHECK");
        const bool checkPaper = !(checkEnv && (std::string(checkEnv) == "0"));
        double paper = (which == "dp" && checkPaper) ? solver.solveNiceTree() : res.cost;
        double tol = 1e-9 * std::max(1.0, std::abs(res.cost));
        llvm::errs() << "[nice-tree-dp] 价表 " << pricePath << "（锚点 "
                     << price.anchors.size() << " · 格子 " << price.cells.size()
                     << " · convert " << price.convert.size() << " · 域 "
                     << price.domains.size() << " 族 · label_fields "
                     << labels.byLabel.size() << " 条）\n";
        if (built)
          llvm::errs() << "[nice-tree-dp] 决策图（IR）: op 行 " << built->nOps
                       << " -> 单元 " << graph->units.size() << "（决策 "
                       << built->nDecide << "，smem " << built->nSmem
                       << "，透传 " << built->nTransparent << "，删除 "
                       << built->nDelete << "，其它 " << built->nOther << "）"
                       << " 边 " << graph->edges.size() << "\n";
        else
          llvm::errs() << "[nice-tree-dp] 决策图（JSON " << src << "）: 单元 "
                       << graph->units.size() << "\n";
        for (const auto &w : built ? built->warnings : std::vector<std::string>())
          llvm::errs() << "[nice-tree-dp]   warn: " << w << "\n";
        //: **参考解闸门**（离线那份 `dp_price.domains()` 早就有的那条）：编译器自己那组
        //: 价签（每个槽位的 seed）必须是**可行**的。这条不查的话，seed 取错族会表现成
        //: "Local/Greedy 报 INF" —— 看着像基线方法不行，其实是建图口径错了
        //: （本轮就是这么发现 `%n45#0` 在 dot 那边拿到了 load 的 `#blocked` seed）。
        {
          layoutdp::Assignment seedAsg;
          for (const auto &u : graph->units)
            for (const auto &s : u.slots)
              seedAsg[u.key][s.value] = s.seed;
          auto sb = solver.breakdown(seedAsg);
          double sc = sb.total();
          llvm::errs() << "[nice-tree-dp] 参考解（编译器自己的价签）: 算子价 " << sb.opCost
                       << " ns + convert " << sb.convertCost << " ns = " << sc << " ns"
                       << (std::isfinite(sc) ? "" :
                           "   **不可行：某个单元的 seed 族和它要的价轴对不上（建图口径）**")
                       << "\n";
        }
        llvm::errs() << "[nice-tree-dp] solver=" << which << "（算子价 " << bd.opCost
                     << " ns + convert " << bd.convertCost << " ns）\n"
                     << "[nice-tree-dp] 前沿表 DP = " << res.cost << " ns（枚举 "
                     << res.transitions << " 次，踩洞 " << res.holes << " 次）\n";
        if (checkPaper)
          llvm::errs() << "[nice-tree-dp] nice 树四转移 = " << paper << " ns "
                       << (std::abs(paper - res.cost) <= tol ? "(一致)" : "(**不一致**)")
                       << "\n";
        else
          llvm::errs() << "[nice-tree-dp] nice 树四转移 = 未跑"
                          "（FLAGTREE_NICETREE_DP_CHECK=0）\n";
        //: 每个槽位"种子 vs 求解器选的" —— 判断 DP 到底改了多少、改在哪，全靠这张表。
        if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG")) {
          std::map<std::string, std::map<std::string, std::string>> seeds;
          for (const auto &u : graph->units)
            for (const auto &s : u.slots)
              seeds[u.key][s.value] = s.seed;
          for (const auto &kv : res.assign) {
            llvm::errs() << "[nice-tree-dp]   解 " << kv.first << "\n";
            for (const auto &s : kv.second) {
              auto sit = seeds.find(kv.first);
              std::string seed = "-";
              if (sit != seeds.end()) {
                auto s2 = sit->second.find(s.first);
                if (s2 != sit->second.end())
                  seed = s2->second;
              }
              llvm::errs() << "[nice-tree-dp]       槽 " << s.first << " seed=" << seed
                           << " -> " << s.second
                           << (seed == s.second ? "  (同种子)" : "  (**不同**)") << "\n";
            }
          }
        }
        solved = std::move(res);
        //: ---- 布局回写（可选）------------------------------------------------
        //: 只在 **IR 建图** 这条路上做（用离线的 JSON 图回写没意义：那图的槽位名对不上
        //: 任何 IR value）。`FLAGTREE_NICETREE_DP_WRITEBACK=0` 可以关掉做 A/B。
        const char *wb = std::getenv("FLAGTREE_NICETREE_DP_WRITEBACK");
        bool doWriteback = built && (wb == nullptr || (std::string(wb) != "0" &&
                                                       std::string(wb) != "false"));
        //: **不可行的解不回写**：`local`（以及任何踩到没测过的搬运格子的解）会给出
        //: "算子价可行 + convert 不可行"的 assignment —— 那是**带着不可行的账**挑出来的
        //: 一组 layout，写进 IR 只会更差。实测 FlagGems mm 上 `local` 就是这种：它把这
        //: 组写进去之后 **+18%**；而它自己的总价是 `INF`（本来说明了"这条路没测过"）。
        //: 所以这里直接不动 IR，并在日志里说明。
        if (doWriteback && !std::isfinite(solved->cost)) {
          llvm::errs() << "[nice-tree-dp] **总价不可行（" << solved->cost
                       << " ns）→ 不回写，保持 IR 原样**（这一格上没有可行解，"
                          "别拿一组没测过的布局去改 IR）\n";
          doWriteback = false;
        }
        if (doWriteback) {
          std::vector<std::string> wbWarn;
          size_t n = applyAssign(mod, *built, solved->assign, labels, wbWarn);
          for (const auto &w : wbWarn)
            llvm::errs() << "[nice-tree-dp]   warn: " << w << "\n";
          //: **`tt.dot` 的不变式收尾**：verifier 要求"结果的 encoding == 两个操作数
          //: `dot_op` 的 parent"。DP 把累加器那一格当独立变量选（选了 `mma`），但
          //: `tt.dot` 的结果类型可能还停在 IR 里原来那个（实测是 `#blocked5`）——
          //: 于是 verifier 报 `Incompatible parent encoding` / `'tt.dot' op failed to
          //: infer returned types`。这里按"操作数 dot_op 的 parent"把结果与累加器操作数
          //: 的 encoding 统一过去（等价于 `dp.py::_view_classes` 里 `tt.dot` 那个 union
          //: 所保证的一致性，只是那一步在**建图**时做、这里在**回写**时做）。
          //: **三条约束会落在同一批 value 上，必须交替收敛**：
          //:   * `tt.dot`  ：D == C == A 的 dot_op parent；
          //:   * `scf.for` ：init == region iter_arg == scf.yield == 循环结果；
          //:   * `scf.if`  ：各分支 scf.yield == 结果。
          //: FlagGems 的 mm 就是这三条在同一个累加器上交汇（split-K 的 `scf.if` 两条
          //: 通路各有一个 dot，累加器同时是循环携带量）——先做谁、后做谁都会把对方
          //: 推翻，实测依次报过：
          //:   `'scf.for' 0-th init 与 iter_arg 类型不同`、
          //:   `'arith.constant' value 与结果类型不一致`、
          //:   `'tt.dot' result's type matches accumulator's type`。
          //: 锚点选"最内层、最硬"的那一侧：dot 收尾改 D/C；for 以 region iter_arg 为准；
          //: if 以**分支 yield** 为准（结果跟着它走，不是反过来 —— 否则 dot 刚改完的
          //: 分支 yield 会被结果顶回去，来回震荡）。
          size_t fixed = 0, nSync = 0;
          //: （一）**先把控制流边界拉平**。锚点选"最内层"那一侧：
          //: `scf.for` 以 `region iter_arg` 为准；`scf.if` 以**分支 yield** 为准
          //: （结果跟着 yield 走，不是反过来）。
          {
            mod.walk([&](Operation *op) {
              StringRef n = op->getName().getStringRef();
              if (n == "scf.for") {
                auto loop = cast<scf::ForOp>(op);
                auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
                if (!yield)
                  return;
                for (unsigned i = 0; i < loop.getNumResults(); ++i) {
                  Type want = loop.getRegionIterArgs()[i].getType();   // 锚点：循环体内那份
                  if (loop.getInitArgs()[i].getType() != want) {
                    retype(loop.getInitArgs()[i], want);
                    ++nSync;
                  }
                  if (i < yield.getNumOperands() && yield.getOperand(i).getType() != want) {
                    retype(yield.getOperand(i), want);
                    ++nSync;
                  }
                  if (loop.getResult(i).getType() != want) {
                    retype(loop.getResult(i), want);
                    ++nSync;
                  }
                }
              } else if (n == "scf.if") {
                //: **跨分支统一**：先按 region #0 的 yield 把其它分支拉平，再让结果跟着它。
                //: （只写"结果"是不够的：另一个分支的 yield 会和结果对不上。）
                for (unsigned i = 0; i < op->getNumResults(); ++i) {
                  Type want;
                  for (unsigned r = 0; r < op->getNumRegions() && !want; ++r) {
                    auto y = dyn_cast<scf::YieldOp>(
                        op->getRegion(r).front().getTerminator());
                    if (y && i < y.getNumOperands())
                      want = y.getOperand(i).getType();              // 锚点：分支 yield
                  }
                  if (!want)
                    continue;
                  for (unsigned r = 0; r < op->getNumRegions(); ++r) {
                    auto y = dyn_cast<scf::YieldOp>(
                        op->getRegion(r).front().getTerminator());
                    if (y && i < y.getNumOperands() && y.getOperand(i).getType() != want) {
                      retype(y.getOperand(i), want);
                      ++nSync;
                    }
                  }
                  if (op->getResult(i).getType() != want) {
                    retype(op->getResult(i), want);
                    ++nSync;
                  }
                }
              }
            });
          }
          //: （二）**`tt.dot` 的一致性收尾放在最后**：D == C == A 的 `dot_op` parent。
          //: 它改的常常就是循环携带量（dot 的 C）或分支的 yield（dot 的结果），所以
          //: **每改一件就把所在的控制流边界一起推平** —— 否则"先收尾、后被边界同步
          //: 拆开"会来回震荡（实测就是这样报的 `'tt.dot' result's type matches
          //: accumulator's type`，即使收尾做了 6 处）。
          //: 这一轮被改过 encoding 的 value（（三）的第 (b) 步靠它认"谁乱了我"）；
          //: 控制流边界推平改到的 value 也要记进去。
          llvm::DenseSet<Value> justChanged;
          auto pushBoundary = [&](Value changed, Type want) {
            mod.walk([&](Operation *b) {
              StringRef bn = b->getName().getStringRef();
              if (bn == "scf.for") {
                auto loop = cast<scf::ForOp>(b);
                auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
                if (!yield)
                  return;
                for (unsigned i = 0; i < loop.getNumResults(); ++i) {
                  bool hit = loop.getInitArgs()[i] == changed ||
                             loop.getRegionIterArgs()[i] == changed ||
                             loop.getResult(i) == changed ||
                             (i < yield.getNumOperands() && yield.getOperand(i) == changed);
                  if (!hit)
                    continue;
                  Value four[4] = {loop.getInitArgs()[i], loop.getRegionIterArgs()[i],
                                   i < yield.getNumOperands() ? yield.getOperand(i) : Value(),
                                   loop.getResult(i)};
                  for (Value w : four)
                    if (w && w.getType() != want) {
                      retype(w, want);
                      justChanged.insert(w);
                      ++nSync;
                    }
                }
              } else if (bn == "scf.if") {
                for (unsigned i = 0; i < b->getNumResults(); ++i) {
                  bool hit = b->getResult(i) == changed;
                  for (unsigned r = 0; r < b->getNumRegions() && !hit; ++r) {
                    auto y = dyn_cast<scf::YieldOp>(
                        b->getRegion(r).front().getTerminator());
                    if (y && i < y.getNumOperands() && y.getOperand(i) == changed)
                      hit = true;
                  }
                  if (!hit)
                    continue;
                  for (unsigned r = 0; r < b->getNumRegions(); ++r) {
                    auto y = dyn_cast<scf::YieldOp>(
                        b->getRegion(r).front().getTerminator());
                    if (y && i < y.getNumOperands() && y.getOperand(i).getType() != want) {
                      retype(y.getOperand(i), want);
                      justChanged.insert(y.getOperand(i));
                      ++nSync;
                    }
                  }
                  if (b->getResult(i).getType() != want) {
                    retype(b->getResult(i), want);
                    justChanged.insert(b->getResult(i));
                    ++nSync;
                  }
                }
              }
            });
          };
          //: ---- （三）**`tt.dot` 一致性收尾：布局不同就插 `convert`** --------------
          //:
          //: verifier 的硬约束（`TypesMatchWith<"result's type matches accumulator's
          //: type">` 加上 `DotOp::verify` 的 parent 检查）：
          //:     D.type == C.type，且 A/B 的 `dot_op` 的 parent == D.type 的 encoding。
          //:
          //: 为什么这**不是**"这组解在 IR 上不可实现"：DP 的图里 `dot_op` 的 parent
          //: **不进价签**（`LayoutDPCore` 里 parent 由单元的 mma 槽位现拼），而**一个
          //: 布局变量可以同时喂给两个 dot**（并类之后）——两个 dot 各自选了自己的 mma，
          //: 于是"同一个 SSA 值要两种 parent"。物理上没有矛盾，只是需要用一条
          //: `ttg.convert_layout` 把第二个消费者要的那一份**物化**出来：
          //:     `%shared -> dot_op{parent = 本 dot 的 mma}` 喂第二个 dot。
          //: DP 已经为这条边界计过价（`convert` 项里 `mfma↔mfma` 那 144 条实测格就是
          //: 给它准备的）。所以回写规则是 —— **A/B/C 任一侧要的布局和它现有的不同，
          //: 就插一条 `convert`**；跳过、或者"整块不写"都不是这一格该有的行为。
          //:
          //: 锚点：优先取 **DP 给本单元 mma 槽位选的那个价签**（那才是"这次求解想要
          //: 的结果布局"）；DP 没给（或造不出属性）再退回 IR 里 A/B 的 `dot_op`
          //: parent，最后退回结果自己的 encoding。
          //:
          //: 改 D（本 dot 新产出的值）会连带影响两类邻居，都得跟上：
          //:   * **控制流边界**（`scf.for` 四件套 / `scf.if` 的分支 yield + 结果）
          //:     —— `pushBoundary()`；
          //:   * **同 encoding 的单结果算子**（`arith.truncf/extf`、`tt.fp_to_fp`）
          //:     —— 实测 FlagGems mm 就是 `%100 = tt.dot` → `%101 = arith.truncf`：
          //:     那条 truncf 的结果是"删除"类（没进逐块写），回写后一个 `#mma1`
          //:     一个 `#mma2`。第 (b) 步把结果拉回操作数那一侧。
          //: 两类邻居又会引出新的不一致，所以**反复跑到不动点**（最多 4 轮）。
          size_t nConv = 0, nDotA = 0, nDotB = 0, nDotC = 0, nRecouple = 0;
          const layoutdp::Assignment &assign = solved->assign;
          //: `(单元, value) -> 那个 value 在本单元里的槽位名`（要 kWidth 时用）。
          auto unitSlotOf = [&](const layoutdp::Unit &u, Value v) -> const std::string * {
            for (const layoutdp::Slot &s : u.slots) {
              auto vit = built->classValues.find(s.value);
              if (vit == built->classValues.end())
                continue;
              for (Value w : vit->second)
                if (w == v)
                  return &s.value;
            }
            return nullptr;
          };
          //: 按"本单元某个槽位的价签"造 encoding（`dot_op` 的 parent 现拼，别的不带）。
          auto encOfSlot = [&](const layoutdp::Unit &u, const std::string &slotVal,
                               Attribute parent) -> Attribute {
            auto uit = assign.find(u.key);
            auto lit = built->classLike.find(slotVal);
            if (uit == assign.end() || lit == built->classLike.end())
              return {};
            auto sit = uit->second.find(slotVal);
            if (sit == uit->second.end())
              return {};
            auto fit = labels.byLabel.find(sit->second);
            if (fit == labels.byLabel.end())
              return {};
            if (fit->second.family == "dot_op") {
              if (!parent)
                return {};
              auto num = [&](const char *k) -> unsigned {
                auto i = fit->second.fields.find(k);
                return (i == fit->second.fields.end() || i->second.empty())
                           ? 0u
                           : static_cast<unsigned>(i->second.front());
              };
              return mlir::triton::gpu::DotOperandEncodingAttr::get(
                  parent.getContext(), num("op_idx"), parent, num("k_width"));
            }
            return layoutdp::encodingOfLabel(lit->second, sit->second, labels);
          };
          for (unsigned round = 0; round < 4; ++round) {
            size_t changedRound = 0;
            justChanged.clear();
            //: (a) `tt.dot`：A/B/C 要不到就插 convert，D 直接写 + 推平控制流边界。
            mod.walk([&](Operation *op) {
              if (op->getName().getStringRef() != "tt.dot" || op->getNumOperands() < 3 ||
                  op->getNumResults() != 1)
                return;
              //: 按名字 walk，不用 op 类名 —— 这个文件里没有 `tt` 命名空间别名，
              //: 写 `tt::DotOp` 会解析失败。
              auto dTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
              if (!dTy)
                return;
              //: 本单元 = 产出这个结果的单元（就是这条 dot 自己）。
              const layoutdp::Unit *u = nullptr;
              if (auto it = built->valueUnit.find(op->getResult(0));
                  it != built->valueUnit.end())
                for (const layoutdp::Unit &uu : built->graph.units)
                  if (uu.key == it->second) {
                    u = &uu;
                    break;
                  }
              //: 锚点：DP 给本单元 mma 槽位选的那个；再退回 A/B 的 dot_op parent；
              //: 最后退回结果自己的 encoding。
              Attribute P;
              if (u && u->mmaSlot >= 0 &&
                  static_cast<size_t>(u->mmaSlot) < u->slots.size())
                P = encOfSlot(*u, u->slots[u->mmaSlot].value, Attribute());
              if (!P)
                for (unsigned i = 0; i < 2 && !P; ++i)
                  if (auto r = dyn_cast<RankedTensorType>(op->getOperand(i).getType()))
                    if (auto d = dyn_cast<mlir::triton::gpu::DotOperandEncodingAttr>(
                            r.getEncoding()))
                      P = d.getParent();
              if (!P)
                P = dTy.getEncoding();
              if (!P)
                return;
              //: **D 先写**（本 dot 新产出的值，直接改类型 + 推平所在控制流边界）。
              //: 顺序很要紧：D 常常就是循环携带量（`iter_arg`/`yield`/循环结果），
              //: 先推平边界就**可能顺带把 C 也改成 P**；反过来先插 C 的 convert，
              //: 等边界一推平，那条 convert 就成了一条 `#mma -> #mma` 的空搬运
              //: （实测第一版就是这样：loop 里多出一条同型 convert 活到了最终 TTGIR）。
              Type wantD = withEncoding(dTy, P);
              if (op->getResult(0).getType() != wantD) {
                retype(op->getResult(0), wantD);
                ++fixed;
                ++changedRound;
                justChanged.insert(op->getResult(0));
                pushBoundary(op->getResult(0), wantD);
              }
              //: A/B：必须是 `dot_op{opIdx = i, parent = P}`，不然插一条 convert。
              for (unsigned i = 0; i < 2; ++i) {
                Value v = op->getOperand(i);
                auto rTy = dyn_cast<RankedTensorType>(v.getType());
                if (!rTy)
                  continue;
                auto cur = dyn_cast<mlir::triton::gpu::DotOperandEncodingAttr>(
                    rTy.getEncoding());
                unsigned kw = cur ? cur.getKWidth() : 0;
                if (!kw) {
                  //: 不是 `dot_op`：先从兄弟操作数借 kWidth，再从 DP 给这个操作数
                  //: 槽位选的价签里取，最后才用缺省值。
                  auto r2 = dyn_cast<RankedTensorType>(op->getOperand(1 - i).getType());
                  if (r2)
                    if (auto d2 = dyn_cast<mlir::triton::gpu::DotOperandEncodingAttr>(
                            r2.getEncoding()))
                      kw = d2.getKWidth();
                  if (!kw && u)
                    if (const std::string *slot = unitSlotOf(*u, v)) {
                      auto a = encOfSlot(*u, *slot, P);
                      if (auto d3 =
                              dyn_cast_or_null<mlir::triton::gpu::DotOperandEncodingAttr>(a))
                        kw = d3.getKWidth();
                    }
                  if (!kw) {
                    kw = 4;
                    llvm::errs() << "[nice-tree-dp]         warn: `tt.dot` 操作数 " << i
                                 << " 既不是 dot_op、价签里也没有 kWidth → 缺省 4\n";
                  }
                }
                auto want = mlir::triton::gpu::DotOperandEncodingAttr::get(
                    op->getContext(), i, P, kw);
                Type wantTy = withEncoding(rTy, want);
                if (v.getType() == wantTy)
                  continue;
                OpBuilder b(op);
                auto conv =
                    b.create<mlir::triton::gpu::ConvertLayoutOp>(op->getLoc(), wantTy, v);
                op->setOperand(i, conv.getResult());
                ++nConv;
                (i == 0 ? nDotA : nDotB)++;
                ++changedRound;
              }
              //: C（累加器）：**不直接改它的类型** —— 它常常还是别的 dot 的结果 /
              //: 循环携带量，改它会连带打破那一边；插一条 convert 拿一个"本 dot 要的
              //: 布局"的新值喂进来，两边就都满足了（这笔搬运 DP 已计过价）。
              Value c = op->getOperand(2);
              if (auto cTy = dyn_cast<RankedTensorType>(c.getType())) {
                Type wantC = withEncoding(cTy, P);
                if (c.getType() != wantC) {
                  OpBuilder b(op);
                  auto conv = b.create<mlir::triton::gpu::ConvertLayoutOp>(
                      op->getLoc(), wantC, c);
                  op->setOperand(2, conv.getResult());
                  ++nConv;
                  ++nDotC;
                  ++changedRound;
                }
              }
            });
            //: (b) 同 encoding 的单结果算子：结果跟着**该轮被改过的那个操作数**。
            mod.walk([&](Operation *op) {
              StringRef n = op->getName().getStringRef();
              bool castOp = (n == "arith.truncf" || n == "arith.extf" ||
                             n == "tt.fp_to_fp");
              bool elementwise = n.starts_with("arith.") || n.starts_with("math.");
              if ((!castOp && !elementwise) || op->getNumOperands() < 1 ||
                  op->getNumResults() < 1)
                return;
              //: 只在"操作数确实被这一轮改过"时才动 —— 否则会把本来一致的链拆散。
              Value anchor;
              for (Value o : op->getOperands())
                if (justChanged.count(o) && dyn_cast<RankedTensorType>(o.getType())) {
                  anchor = o;
                  break;
                }
              //: 一个操作数都**没被这一轮改过**：下面这套"随动"本来不会被触发，但如果
              //: 两侧的 encoding **已经不一致**（各自由各自的单元直接写出来的），
              //: verifier 照样会报 `are cast incompatible` / `requires the same
              //: encoding for all operands and results`——实测 `addmm`/`local`：
              //: `%28 = tt.load(...)`（被 load 那个单元写成 `#mma`）→
              //: `%29 = arith.extf`（结果被写成 `tt.dot` 的累加器 `#mma1`），
              //: 两个都是"直接写"，哪一轮都没人 `justChanged`，于是漏掉、pass 挂。
              //: 补一条：没有 anchor 时以**结果侧**为准（它多半被下游钉住——`tt.dot`
              //: 的累加器/C），把不一致推给消费者，而消费者那边（(a) 步）本来就会
              //: 插 `convert`。这条只在两侧 encoding 真不一致时才动，所以不会把
              //: 本来一致的链拆散。
              if (!anchor && op->getNumResults() >= 1)
                if (auto r0 = dyn_cast<RankedTensorType>(op->getResult(0).getType()))
                  if (r0.getEncoding())
                    for (Value o : op->getOperands())
                      if (auto ot = dyn_cast<RankedTensorType>(o.getType()))
                        if (ot.getEncoding() && ot.getEncoding() != r0.getEncoding()) {
                          anchor = op->getResult(0);
                          break;
                        }
              if (!anchor || !encOf(anchor))
                return;
              auto wantTy = [&](Type t) -> Type {
                auto r = dyn_cast<RankedTensorType>(t);
                if (!r || !r.getEncoding())
                  return t;
                return withEncoding(t, encOf(anchor));
              };
              //: 逐元素算子是 `SameOperandsAndResult(Type|Encoding)`；`truncf/extf`
              //: 元素类型不同，但 encoding 必须一致。
              for (unsigned i = 0; i < op->getNumOperands(); ++i) {
                if (castOp && i != 0)
                  continue;
                Value o = op->getOperand(i);
                Type nt = wantTy(o.getType());
                if (nt != o.getType()) {
                  //: 操作数本身不能随便改（它可能是刚插的 convert 的源）；只在
                  //: **它自己也被这一轮改过**时才跟着 anchor 走。
                  if (justChanged.count(o)) {
                    retype(o, nt);
                    justChanged.insert(o);
                    ++changedRound;
                  } else {
                    //: 没被改过的操作数：**插一条 convert** 拿一个 anchor 布局的新值
                    //: 喂进来。不插的话"结果被改了、这个操作数没改"，
                    //: `arith.mulf` 之类的 `SameOperandsAndResultEncoding` 会直接报
                    //: `requires the same encoding for all operands and results`
                    //: （实测 vLLM MoE epilogue 的那条 mulf）。
                    OpBuilder b(op);
                    auto conv = b.create<mlir::triton::gpu::ConvertLayoutOp>(
                        op->getLoc(), nt, o);
                    op->setOperand(i, conv.getResult());
                    ++changedRound;
                  }
                }
              }
              for (unsigned i = 0; i < op->getNumResults(); ++i) {
                Value r = op->getResult(i);
                Type nt = wantTy(r.getType());
                if (nt != r.getType()) {
                  retype(r, nt);
                  justChanged.insert(r);
                  ++changedRound;
                  ++nRecouple;
                }
              }
            });
            if (changedRound == 0)
              break;
          }
          if (nSync && std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
            llvm::errs() << "[nice-tree-dp]         控制流边界同步 " << nSync << " 处\n";
          if (nConv)
            llvm::errs() << "[nice-tree-dp]         `tt.dot` 操作数布局不一致 → 插 "
                         << nConv << " 条 `ttg.convert_layout`（A " << nDotA << " · B "
                         << nDotB << " · C " << nDotC
                         << "；DP 已为这条边界计过价）\n";
          if (nRecouple)
            llvm::errs() << "[nice-tree-dp]         同 encoding 算子随动 " << nRecouple
                         << " 个结果（`arith.truncf/extf` 那类）\n";
          llvm::errs() << "[nice-tree-dp] 布局回写：改了 " << n
                       << " 个 value 的 encoding（`tt.dot` 一致性收尾 " << fixed << " 个）\n";
          //: 回写**之后**的 IR（用来对比"回写到底动了什么"，以及 verifier 为什么不认）。
          if (const char *p = std::getenv("FLAGTREE_NICETREE_DP_DUMP_TTGIR_AFTER")) {
            if (*p) {
              std::error_code ec3;
              llvm::raw_fd_ostream os(p, ec3, llvm::sys::fs::OF_Text);
              if (ec3)
                llvm::errs() << "[nice-tree-dp] 写不了回写后 TTGIR " << p << ": "
                             << ec3.message() << "\n";
              else
                mod.print(os);
            }
          }
        }
      }
    }

    if (dumpPath.empty())
      return;
    llvm::json::Object root;
    root["pass"] = "tritonhcugpu-nice-tree-layout-dp";
    root["top_k"] = k;
    if (built) {
      llvm::json::Object meta;
      meta["source"] = "ir";
      meta["ops"] = int64_t(built->nOps);
      meta["decide"] = int64_t(built->nDecide);
      meta["smem"] = int64_t(built->nSmem);
      meta["transparent"] = int64_t(built->nTransparent);
      meta["delete"] = int64_t(built->nDelete);
      meta["other"] = int64_t(built->nOther);
      root["graph"] = layoutdp::graphToJson(built->graph, &meta);
      llvm::json::Array warnings;
      for (const auto &w : built->warnings)
        warnings.push_back(w);
      root["graph_warnings"] = std::move(warnings);
    }
    if (solved) {
      //: `llvm::json` 把无穷写成 `inf`/`-inf`/`nan` —— **不是合法 JSON**，
      //: 读回来会 `json.decoder.JSONDecodeError`（Python 只认 `Infinity`/`NaN`）。
      //: 不可行（`local` 常见）就写 `null`，读的那侧当 "n/a"。
      auto jnum = [](double x) -> llvm::json::Value {
        if (!std::isfinite(x))
          return llvm::json::Value(nullptr);
        return llvm::json::Value(x);
      };
      root["dp_cost"] = jnum(solved->cost);
      root["dp_op_cost"] = jnum(dpBreakdown.opCost);
      root["dp_convert_cost"] = jnum(dpBreakdown.convertCost);
      root["dp_solver"] = dpSolverName;
      llvm::json::Object assign;
      for (const auto &kv : solved->assign) {
        llvm::json::Object perUnit;
        for (const auto &s : kv.second)
          perUnit[s.first] = s.second;
        assign[kv.first] = std::move(perUnit);
      }
      root["dp_assign"] = std::move(assign);
    }
    root["counts"] = llvm::json::Object{
        {"ops", int64_t(idx)},
        {"units", int64_t(units.size())},
        {"decide", int64_t(nDecide)},
        {"smem", int64_t(nSmem)},
        {"transparent", int64_t(nTransparent)},
        {"delete", int64_t(nDelete)},
        {"other", int64_t(nOther)},
    };
    llvm::json::Array unitArr;
    for (const UnitRow &u : units) {
      unitArr.push_back(llvm::json::Object{{"op", u.op},
                                           {"index", int64_t(u.index)},
                                           {"num_operands", int64_t(u.numOperands)},
                                           {"num_results", int64_t(u.numResults)}});
    }
    root["units"] = std::move(unitArr);
    std::error_code ec;
    llvm::raw_fd_ostream os(dumpPath, ec, llvm::sys::fs::OF_Text);
    if (ec) {
      llvm::errs() << "[nice-tree-dp] 写不了 " << dumpPath << ": "
                   << ec.message() << "\n";
      return signalPassFailure();
    }
    os << llvm::json::Value(std::move(root)) << "\n";
  }
};

} // namespace
} // namespace mlir
