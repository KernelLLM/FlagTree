//===- LayoutDPGraph.cpp - TTGIR -> 决策图 -------------------------------===//
#include "TritonHCUGPUTransforms/LayoutDPGraph.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/StringSet.h"

#include <deque>
#include <functional>
#include <set>

using namespace mlir;

namespace layoutdp {

namespace {

//: 名字前缀（和 `dp.py` 里那条正则的候选一致）。只数这些 op 行，行号才能和离线对上。
bool counted(StringRef name) {
  static const char *kPrefixes[] = {"tt.", "ttg.", "hcug.", "arith.", "math.",
                                    "scf.", "cf."};
  for (const char *p : kPrefixes)
    if (name.starts_with(p))
      return true;
  return false;
}

bool isDecide(StringRef n) {
  return n == "tt.dot" || n == "tt.load" || n == "tt.store" ||
         n == "hcug.buffer_load" || n == "hcug.buffer_store";
}

bool isSmem(StringRef n) {
  return n == "ttg.local_alloc" || n == "ttg.local_load" ||
         n == "ttg.local_store" || n == "ttg.local_dealloc";
}

bool isView(StringRef n) { return n == "ttg.memdesc_index" || n == "ttg.slice"; }

bool isTransparent(StringRef n) {
  return n == "tt.splat" || n == "tt.broadcast" || n == "tt.expand_dims" ||
         isView(n) || n == "tt.make_range" || n == "ttg.convert_layout";
}

//: `dp.py` 的 DELETE：没有 tensor 语义的地址算术 / 常量 / 循环收尾。
bool isDelete(StringRef n) {
  static const char *kDel[] = {
      "arith.constant", "arith.addi",  "arith.muli",   "arith.subi",
      "arith.cmpi",     "arith.divsi", "arith.remsi",  "arith.minsi",
      "arith.andi",     "arith.extsi", "arith.trunci", "arith.truncf",
      "tt.get_program_id", "scf.yield"};
  for (const char *d : kDel)
    if (n == d)
      return true;
  return false;
}

//: 浮点数据张量上的 elementwise 才是有自由度的决策（index/i1 张量上的不是）。
bool isElemwiseData(Operation *op) {
  StringRef n = op->getName().getStringRef();
  if (!n.starts_with("arith.") && !n.starts_with("math."))
    return false;
  //: `dp.py` 的判据是"**不在 DELETE 里**且 arith./math. 且结果带浮点张量 encoding"——
  //: 少了"不在 DELETE 里"这一半，`arith.constant dense<0> : tensor<…, #blocked>` 会被
  //: 当成决策单元（实测就是这么冒出来的第一个单元）。
  if (isDelete(n))
    return false;
  for (Value r : op->getResults()) {
    auto t = dyn_cast<RankedTensorType>(r.getType());
    if (!t || !t.getEncoding())
      continue;
    auto f = dyn_cast<FloatType>(t.getElementType());
    if (f)
      return true;
  }
  return false;
}

//: 一个 value 的 encoding（张量 / memdesc 都取得到）。
Attribute encOf(Value v) {
  Type t = v.getType();
  if (auto r = dyn_cast<RankedTensorType>(t))
    return r.getEncoding();
  if (auto m = dyn_cast<mlir::triton::gpu::MemDescType>(t))
    return m.getEncoding();
  return {};
}

//: `#ttg.slice<{dim, parent}>` 的价签是 **parent 的**（`fieldsOfEncoding` 递归到
//: parent），但 value 自己的 rank 比 parent 少一维。DP 的价轴按 `Term::shape`
//: 查价，所以这里必须把被切掉的那一维补成 1，否则 rank-2 的 seed 价签配 rank-1
//: 的 shape 会在 `axisValueOf` 的 rank 门直接变成洞（cross_entropy 的 index load）。
bool isSliceValue(Value v) {
  if (auto r = dyn_cast<RankedTensorType>(v.getType()))
    return isa<mlir::triton::gpu::SliceEncodingAttr>(r.getEncoding());
  if (auto m = dyn_cast<mlir::triton::gpu::MemDescType>(v.getType()))
    return isa<mlir::triton::gpu::SliceEncodingAttr>(m.getEncoding());
  return false;
}

std::vector<int64_t> priceShapeOf(Value v) {
  std::vector<int64_t> shape;
  auto r = dyn_cast<RankedTensorType>(v.getType());
  if (!r)
    return shape;
  shape.assign(r.getShape().begin(), r.getShape().end());
  if (auto se = dyn_cast<mlir::triton::gpu::SliceEncodingAttr>(r.getEncoding())) {
    unsigned dim = se.getDim();
    if (dim <= shape.size())
      shape.insert(shape.begin() + dim, 1);
  }
  return shape;
}

std::string nameOf(Value v, const DenseMap<Operation *, unsigned> &nodeIdx) {
  if (!v)                                   // 无结果的 op（store / dealloc）
    return "%none";
  if (auto ba = dyn_cast<BlockArgument>(v))
    return ("%arg" + std::to_string(ba.getArgNumber()));
  Operation *def = v.getDefiningOp();
  auto it = nodeIdx.find(def);
  unsigned idx = (it == nodeIdx.end()) ? 0u : it->second;
  return "%n" + std::to_string(idx) + "#" +
         std::to_string(llvm::cast<OpResult>(v).getResultNumber());
}

struct Node {
  unsigned idx = 0;
  Operation *op = nullptr;
  Value result;
  unsigned unit = ~0u;                 // 属于哪个单元（~0u = 不在任何单元里）
};

} // namespace

GraphBuildResult buildGraphFromIR(ModuleOp mod, const PriceTable &price,
                                  const LabelTable &labels, unsigned topK) {
  GraphBuildResult out;
  std::vector<Node> nodes;
  DenseMap<Operation *, unsigned> nodeIdx;   // op -> 行号
  DenseMap<Operation *, unsigned> nodePos;   // op -> nodes 下标

  // ---- 1) 收集 op 行（行号只数"认得出来"的 op，和 dp.py 的 ops[] 对齐） --------
  mod.walk([&](Operation *op) {
    StringRef n = op->getName().getStringRef();
    if (!counted(n))
      return;
    unsigned idx = static_cast<unsigned>(nodes.size());
    Node nd;
    nd.idx = idx;
    nd.op = op;
    nd.result = op->getNumResults() == 1 ? op->getResult(0) : Value();
    nodes.push_back(nd);
    nodeIdx[op] = idx;
    nodePos[op] = idx;
    ++out.nOps;
  });
  if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
    llvm::errs() << "[nice-tree-dp]   建图 1/6: op 行 " << nodes.size() << "\n";

  // ---- 2) 建单元 -----------------------------------------------------------
  auto nameAt = [&](Value v) { return nameOf(v, nodeIdx); };
  struct UnitRec {
    Operation *anchor = nullptr;
    unsigned index = 0;
    std::string op;
    std::vector<unsigned> members;     // nodes 下标
    std::vector<Value> outs;
    std::vector<Value> ins;
    Value mmaValue;
  };
  std::vector<UnitRec> units;
  auto addUnit = [&](unsigned nodePosIdx, Operation *op) -> unsigned {
    UnitRec u;
    u.anchor = op;
    u.index = nodes[nodePosIdx].idx;
    u.op = op->getName().getStringRef().str();
    u.members.push_back(nodePosIdx);
    units.push_back(std::move(u));
    return static_cast<unsigned>(units.size()) - 1;
  };
  for (unsigned i = 0; i < nodes.size(); ++i) {
    Operation *op = nodes[i].op;
    StringRef n = op->getName().getStringRef();
    //: 标量 `tt.load`/`tt.store`（`tl.load(ptr + batch_idx)` 那类）没有 tensor encoding，
    //: 不是布局决策点；把它当决策单元只会得到"没有 encoding"的 Hole（实测索引 kernel 的
    //: `query_start_loc/seq_lens/gather_lens` 标量载入就是）。
    bool tensorDecide = isDecide(n);
    if (n == "tt.load" || n == "hcug.buffer_load")
      tensorDecide = op->getNumResults() >= 1 && encOf(op->getResult(0)) != nullptr;
    else if (n == "tt.store")
      tensorDecide = op->getNumOperands() >= 2 && encOf(op->getOperand(1)) != nullptr;
    else if (n == "hcug.buffer_store")
      tensorDecide = op->getNumOperands() >= 1 && encOf(op->getOperand(0)) != nullptr;
    if (tensorDecide || isElemwiseData(op)) {
      unsigned u = addUnit(i, op);
      nodes[i].unit = u;
      ++out.nDecide;
    }
  }
  if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
    llvm::errs() << "[nice-tree-dp]   建图 2/6: 决策单元 " << units.size() << "\n";
  //: smem 流水线：沿 def-use 往下游找第一个 `tt.dot`，找到就并进去（`_downstream_dot`）。
  for (unsigned i = 0; i < nodes.size(); ++i) {
    Operation *op = nodes[i].op;
    if (!isSmem(op->getName().getStringRef()))
      continue;
    unsigned hit = ~0u;
    std::set<Operation *> seen{op};
    std::deque<Operation *> q;
    for (Value r : op->getResults())
      for (Operation *user : r.getUsers())
        q.push_back(user);
    while (!q.empty() && hit == ~0u) {
      Operation *cur = q.front();
      q.pop_front();
      if (!seen.insert(cur).second)
        continue;
      auto pit = nodePos.find(cur);
      if (pit != nodePos.end() && nodes[pit->second].unit != ~0u &&
          cur->getName().getStringRef() == "tt.dot") {
        hit = nodes[pit->second].unit;
        break;
      }
      if (pit == nodePos.end() || nodes[pit->second].unit == ~0u)
        for (Value r : cur->getResults())
          for (Operation *user : r.getUsers())
            q.push_back(user);
    }
    if (hit == ~0u) {
      unsigned u = addUnit(i, op);
      nodes[i].unit = u;
    } else {
      units[hit].members.push_back(i);
      nodes[i].unit = hit;
    }
    ++out.nSmem;
  }
  //: 其余三类只记数（透传会被收缩掉、删除直接丢掉、其它不认识）。
  for (unsigned i = 0; i < nodes.size(); ++i) {
    if (nodes[i].unit != ~0u)
      continue;
    StringRef n = nodes[i].op->getName().getStringRef();
    if (isTransparent(n))
      ++out.nTransparent;
    else if (isDelete(n))
      ++out.nDelete;
    else
      ++out.nOther;
  }

  if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
    llvm::errs() << "[nice-tree-dp]   建图 3/6: 加完 smem 单元 " << units.size() << "\n";
  // ---- 3) 视图等价类（`_view_classes`） -----------------------------------
  //: `FLAGTREE_NICETREE_DP_MERGE_CONVERT=1` 时**穿过 `ttg.convert_layout` 并类**
  //: （和 `dp.py::_view_classes` 一致）。并了之后"load 的 blocked 值"和"dot 的 dot_op
  //: 操作数"是同一个布局变量，DP 就必须为 `blocked→dot_op` 收一笔 convert —— 那笔在
  //: 最终管线里是 **smem 往返**（不是 convert_layout），由 `Solver::convert` 的**两跳代理**
  //: 定价（见 `LayoutDPCore.cpp` 的"三级查找"）。不并（默认）时那个操作数是前沿量、
  //: 那笔搬运不记账 —— 两种口径都留着，用来 A/B。
  const char *mergeEnv = std::getenv("FLAGTREE_NICETREE_DP_MERGE_CONVERT");
  const bool mergeConvert = mergeEnv && *mergeEnv && std::string(mergeEnv) != "0" &&
                            std::string(mergeEnv) != "false";
  DenseMap<Value, Value> parent;
  std::function<Value(Value)> find = [&](Value v) {
    auto it = parent.find(v);
    if (it == parent.end()) {
      parent[v] = v;
      return v;
    }
    if (it->second == v)
      return v;
    Value r = find(it->second);
    parent[v] = r;
    return r;
  };
  auto uni = [&](Value a, Value b) {
    Value ra = find(a), rb = find(b);
    if (ra == rb)
      return;
    //: 代表元取"先定义"的那个（`dp.py` 也是这么定的），名字/编号才稳定。
    Operation *oa = ra.getDefiningOp(), *ob = rb.getDefiningOp();
    unsigned ia = oa ? nodeIdx.lookup(oa) : 0, ib = ob ? nodeIdx.lookup(ob) : 0;
    if (ia <= ib)
      parent[rb] = ra;
    else
      parent[ra] = rb;
  };
  for (unsigned i = 0; i < nodes.size(); ++i) {
    Operation *op = nodes[i].op;
    StringRef n = op->getName().getStringRef();
    if (op->getNumResults() == 0)
      continue;
    Value res = op->getResult(0);
    if (isView(n)) {
      for (Value operand : op->getOperands())
        if (isa<RankedTensorType>(operand.getType()) || isa<mlir::triton::gpu::MemDescType>(operand.getType()) ||
            operand.getDefiningOp())
          uni(res, operand);
    } else if ((mergeConvert && n == "ttg.convert_layout") ||
               (isDelete(n) && encOf(res))) {
      //: 被删掉但保持 layout 的 op（`arith.truncf` 这类）：结果是**同一块存储、只是元素类型
      //: 变了**，并成一个布局变量（和 `dp.py` 一致）。
      for (Value operand : op->getOperands())
        if (encOf(operand))
          uni(res, operand);
      //: **`ttg.convert_layout` 只在 `MERGE_CONVERT=1` 时并**（并了才和
      //: `dp.py::_view_classes` 一致）。在 mls 这一格上，并进去会让 load 的 `blocked`
      //: 结果和 dot 的 `dot_op` 操作数变成同一个布局变量，DP 于是必须为
      //: `blocked → dot_op` 收一笔 convert —— 那笔在最终管线里是 **smem 往返**，由
      //: `Solver::convert` 的两跳代理定价（见 `LayoutDPCore.cpp`）。不并（默认）时那个
      //: 操作数是"前沿量"、搬运不记账 —— 那是 kW/mma 变成噪声的口径，只留作 A/B。
      //: （旧注释说"P5 没这一对 → 274776 全灭"已经过时：两跳代理补上了这一格。）
    } else if (n == "tt.broadcast") {
      //: `tt.broadcast` 只改形状、encoding 不变（verifier 同 `SameOperandsAndResultType`
      //: 含 encoding），和回写端 `sameType` 同一条规则。不并的话，conv2d 的地址链会被
      //: DP 把广播源/结果拆成两个 layout，回写跳过硬约束块后留下编码不一致的 IR。
      for (Value operand : op->getOperands())
        if (encOf(operand))
          uni(res, operand);
    } else if (n == "scf.for") {
      //: **P3**：循环携带值是一条控制流边界 —— `init == iter_arg == yield == result`
      //: 必须是同一个布局变量（回写 `applyAssign` 里 `scf.for` 的 `sameType` 是同一条
      //: 规则）。不并的话，`tt.dot#76` 的累加器槽是 `%arg1`（iter_arg）、`tt.dot#121`
      //: 的累加器槽是 `%n78#0`（循环 result），两者之间**没有边**，DP 会给两个 dot 选
      //: 不同的 mma，回写再插一条 C 边 `#mma -> #mma1` —— 那笔搬运没进目标函数。
      auto loop = cast<scf::ForOp>(op);
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      for (unsigned ri = 0; ri < loop.getNumResults(); ++ri) {
        Value init = loop.getInitArgs()[ri];
        Value arg = loop.getRegionIterArgs()[ri];
        Value y = ri < yield.getNumOperands() ? yield.getOperand(ri) : Value();
        Value r = loop.getResult(ri);
        if (init && arg && encOf(init) && encOf(arg))
          uni(init, arg);
        if (arg && y && encOf(arg) && encOf(y))
          uni(arg, y);
        if (y && r && encOf(y) && encOf(r))
          uni(y, r);
      }
    } else if (n == "scf.if") {
      //: **P3（scf.if 版）**：`scf.if` 的 result 是两个分支 yield 的同一块存储 ——
      //: `result == then.yield == else.yield` 必须是同一个布局变量。addmm 的 epilogue
      //: 正是 `scf.if` 双分支各乘一次累加器：不并的话，同一个累加器值会被两个分支的
      //: `arith.mulf` 各拿一个 mma，DP 再借 `mma -> mma` 的 0 价搬运把分歧洗掉，
      //: 回写端就得到"同一个 value 两个 encoding"。
      auto ifOp = cast<scf::IfOp>(op);
      auto thenYield =
          cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());
      auto elseYield =
          cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());
      for (unsigned ri = 0; ri < ifOp.getNumResults(); ++ri) {
        Value r = ifOp.getResult(ri);
        Value ty =
            ri < thenYield.getNumOperands() ? thenYield.getOperand(ri) : Value();
        Value ey =
            ri < elseYield.getNumOperands() ? elseYield.getOperand(ri) : Value();
        if (r && ty && encOf(r) && encOf(ty))
          uni(r, ty);
        if (r && ey && encOf(r) && encOf(ey))
          uni(r, ey);
      }
    } else if (isElemwiseData(op)) {
      //: `arith.*`/`math.*` 的浮点张量 elementwise 是 `SameOperandsAndResultType`
      //: （含 encoding），和回写端 `applyAssign` 的 `sameType` 是同一条规则。不并的话，
      //: `scf.if` 并类把分支输出并成一个变量之后，mulf 的输入（累加器）和输出（yield）
      //: 会被 DP 各拿一个 mma，回写端只能跳过那个硬约束块，留下 `arith.mulf` 编码
      //: 不一致的 IR（verifier 报 `requires the same encoding for all operands and results`）。
      for (Value operand : op->getOperands())
        if (encOf(operand))
          uni(res, operand);
    } else if (n == "tt.load" || n == "hcug.buffer_load") {
      //: masked load 的 `ptr`/`other` 和结果必须同型（verifier）。不并的话 DP 会给
      //: `other` 的 splat 和 load 结果各一个 blocked 档，再靠 convert 把拆开的链拼回去
      //: （rms_norm/skip_layer_norm 的 +9%/+13% 回归就是"模型允许拆、回写被迫兜底"）。
      if (op->getNumResults() >= 1) {
        Value r = op->getResult(0);
        unsigned otherIdx = (n == "tt.load") ? 2u : 3u;
        for (unsigned i : {0u, otherIdx})
          if (i < op->getNumOperands()) {
            Value v = op->getOperand(i);
            if (encOf(r) && encOf(v))
              uni(r, v);
          }
      }
    } else if (n == "tt.dot") {
      //: `D = A*B + C` 里 C 和 D 是同一个布局；累加器是第 3 个操作数。
      if (op->getNumOperands() >= 3)
        uni(res, op->getOperand(2));
    }
  }
  DenseMap<Value, Value> canon;
  for (auto &kv : parent)
    canon[kv.first] = find(kv.first);
  //: 代表元：**不在等价类里的 value 就是它自己**（`dp.py` 的 `_canon.get(v, v)`）。
  //: 少这个兜底会返回一个 **null Value** —— 之后 `ins/outs` 里就混进空值，
  //: `v.getType()` 直接崩（这一条卡了一轮，症状是"pass 没有任何诊断地失败"）。
  auto C = [&](Value v) -> Value {
    if (!v)
      return v;
    Value r = canon.lookup(v);
    return r ? r : v;
  };
  if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
    llvm::errs() << "[nice-tree-dp]   建图 4/6: 等价类 " << canon.size() << " 个 value\n";

  // ---- 4) ins / outs（并类之后） ------------------------------------------
  //: 每个 value 的消费者（按代表元记账）。
  DenseMap<Value, SmallVector<unsigned>> users;
  for (unsigned i = 0; i < nodes.size(); ++i)
    for (Value r : nodes[i].op->getResults())
      for (Operation *user : r.getUsers()) {
        auto pit = nodePos.find(user);
        if (pit != nodePos.end())
          users[C(r)].push_back(pit->second);
      }
  for (UnitRec &u : units) {
    for (unsigned mi : u.members) {
      if (nodes[mi].result)
        u.outs.push_back(C(nodes[mi].result));
      auto pit = nodePos.find(nodes[mi].op);
      if (pit == nodePos.end())
        continue;
      for (Value operand : nodes[mi].op->getOperands()) {
        if (!encOf(operand))
          continue;
        Value c = C(operand);
        if (!llvm::is_contained(u.ins, c))
          u.ins.push_back(c);
      }
    }
    llvm::sort(u.outs, [&](Value a, Value b) { return nameAt(a) < nameAt(b); });
    llvm::sort(u.ins, [&](Value a, Value b) { return nameAt(a) < nameAt(b); });
  }

  if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
    llvm::errs() << "[nice-tree-dp]   建图 5/6: ins/outs 好了\n";
  // ---- 5) owner_of + 边 ----------------------------------------------------
  //: `producer_link`：沿定义侧往上找产出这个 value 的单元（穿过透明/带 encoding 的删除 op）。
  std::function<std::pair<unsigned, Value>(Value, int)> producerLink =
      [&](Value v, int depth) -> std::pair<unsigned, Value> {
    if (depth > 32)
      return {~0u, Value()};
    Operation *def = v.getDefiningOp();
    if (!def)
      return {~0u, Value()};
    auto pit = nodePos.find(def);
    if (pit == nodePos.end())
      return {~0u, Value()};
    if (nodes[pit->second].unit != ~0u)
      return {nodes[pit->second].unit, v};
    StringRef n = def->getName().getStringRef();
    if (n == "scf.for") {
      //: 循环结果的"真正生产者"是这一轮的 `scf.yield` 操作数（累加器由循环体内的
      //: dot 产出）。穿过它，`owner_of` 才会指向那个 dot、`producer -> consumer` 的
      //: 边才会补上 —— 否则 `iter_arg`/`result` 两端各自为政，跨 dot 的 mma 不一致
      //: 收不到 convert（P3）。
      auto loop = cast<scf::ForOp>(def);
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      unsigned rn = llvm::cast<OpResult>(v).getResultNumber();
      if (rn < yield.getNumOperands()) {
        auto got = producerLink(yield.getOperand(rn), depth + 1);
        if (got.first != ~0u)
          return got;
      }
      return {~0u, Value()};
    }
    if (n == "scf.if") {
      //: `scf.if` 的 result 是两个分支 yield 的汇合。两个分支 yield 已在并类阶段
      //: 并成同一个布局变量，所以"谁产出它"取任一分支的 producer 即可；两边都解析
      //: 不到就退回无 owner（不造假边）。不穿它的话，addmm 的 epilogue 会把
      //: `mma -> blocked` 的 store 搬运边整条丢掉，store 的 blocked 档变成自由变量。
      auto ifOp = cast<scf::IfOp>(def);
      unsigned rn = llvm::cast<OpResult>(v).getResultNumber();
      auto thenYield =
          cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());
      auto elseYield =
          cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());
      std::pair<unsigned, Value> got{~0u, Value()};
      if (rn < thenYield.getNumOperands())
        got = producerLink(thenYield.getOperand(rn), depth + 1);
      if (got.first == ~0u && rn < elseYield.getNumOperands())
        got = producerLink(elseYield.getOperand(rn), depth + 1);
      return got;
    }
    bool keep = encOf(v) != nullptr || !isa<RankedTensorType>(v.getType());
    if (!isTransparent(n) && !(isDelete(n) && keep))
      return {~0u, Value()};
    for (Value operand : def->getOperands())
      if (encOf(operand)) {
        auto got = producerLink(operand, depth + 1);
        if (got.first != ~0u)
          return got;
        return {~0u, Value()};
      }
    return {~0u, Value()};
  };
  DenseMap<Value, unsigned> ownerOf;
  std::set<std::pair<unsigned, unsigned>> edges;
  //: (a) 数据流边：`resolve(定义侧) -> resolve(使用侧)`。
  auto resolveNode = [&](unsigned nodePosIdx) -> unsigned {
    if (nodes[nodePosIdx].unit != ~0u)
      return nodes[nodePosIdx].unit;
    if (!isTransparent(nodes[nodePosIdx].op->getName().getStringRef()))
      return ~0u;
    std::set<unsigned> seen{nodePosIdx};
    std::deque<unsigned> q;
    for (Value r : nodes[nodePosIdx].op->getResults())
      for (Operation *user : r.getUsers()) {
        auto pit = nodePos.find(user);
        if (pit != nodePos.end())
          q.push_back(pit->second);
      }
    while (!q.empty()) {
      unsigned cur = q.front();
      q.pop_front();
      if (!seen.insert(cur).second)
        continue;
      if (nodes[cur].unit != ~0u)
        return nodes[cur].unit;
      for (Value r : nodes[cur].op->getResults())
        for (Operation *user : r.getUsers()) {
          auto pit = nodePos.find(user);
          if (pit != nodePos.end())
            q.push_back(pit->second);
        }
    }
    return ~0u;
  };
  for (unsigned i = 0; i < nodes.size(); ++i) {
    unsigned src = resolveNode(i);
    if (src == ~0u || nodes[i].result == Value())
      continue;
    for (Operation *user : nodes[i].result.getUsers()) {
      auto pit = nodePos.find(user);
      if (pit == nodePos.end())
        continue;
      unsigned dst = resolveNode(pit->second);
      if (dst == ~0u || dst == src)
        continue;
      edges.insert({src, dst});
    }
  }
  //: (b) owner：每个 tensor 只让"离消费者最近的产出单元"结账；顺带补上
  //: `owner -> 消费者` 的边（被删除 op 夹断的链要靠它，否则逆拓扑序会错）。
  for (unsigned ui = 0; ui < units.size(); ++ui) {
    UnitRec &u = units[ui];
    for (Value t : u.ins) {
      for (unsigned mi : u.members) {
        for (Value operand : nodes[mi].op->getOperands()) {
          if (C(operand) != t)
            continue;
          auto hit = producerLink(operand, 0);
          if (hit.first == ~0u)
            continue;
          if (!ownerOf.count(t))
            ownerOf[t] = hit.first;
          if (hit.first != ui)
            edges.insert({hit.first, ui});
          break;
        }
      }
    }
  }

  //: 现在才去掉"自请求"：只有**本单元自己产出、且本单元就是它的 owner** 的 value
  //: 才是自请求。循环携带值（`tt.dot#76` 产出 -> `scf.for` -> `tt.dot#121` 消费）在
  //: 两个 dot 的 `outs` 里**都**出现（C==D 并类 + 循环边界并类），但 owner 只有一个；
  //: 盲删会把外层 dot 对它的请求当成"自请求"抹掉，跨 dot 的 mma 不一致就收不到
  //: convert（P3）。
  for (unsigned ui = 0; ui < units.size(); ++ui) {
    UnitRec &u = units[ui];
    u.ins.erase(std::remove_if(u.ins.begin(), u.ins.end(),
                               [&](Value v) {
                                 if (!llvm::is_contained(u.outs, v))
                                   return false;
                                 auto it = ownerOf.find(v);
                                 return it == ownerOf.end() || it->second == ui;
                               }),
                u.ins.end());
  }

  if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
    llvm::errs() << "[nice-tree-dp]   建图 6/6: 边 " << edges.size() << " owner " << ownerOf.size() << "\n";
  // ---- 6) 域：每个槽位的候选价签 ------------------------------------------
  auto famOf = [&](Value v) {
    std::string family;
    Fields f;
    if (!fieldsOfEncoding(encOf(v), family, f))
      return std::string();
    return family;
  };
  //: module 的 num_warps —— blocked 候选的 `warpsPerCTA` 乘积必须等于它，否则 verifier
  //: 报 `Layout has N warps per CTA, but the context requires M`（实测：1-D 价表补了
  //: warps=2/8 之后，DP 给一个 num_warps=4 的小 kernel 挑了 `warpsPerCTA=[2]`）。
  int64_t numWarps = 0;
  if (auto a = mod->getAttrOfType<IntegerAttr>("ttg.num-warps"))
    numWarps = a.getInt();
  //: 一个价签的 `warpsPerCTA` 乘积（没有这条字段 = 1）。
  auto warpsOf = [&](const LabelInfo &info) {
    int64_t wp = 1;
    auto wf = info.fields.find("warps_per_cta");
    if (wf != info.fields.end())
      for (int64_t v : wf->second)
        wp *= v;
    return wp;
  };
  auto candsFor = [&](Value raw, const std::string &seed, const std::string &family) {
    std::vector<std::string> out;
    auto it = price.domains.find(family);
    if (it == price.domains.end())
      return out;
    if (family == "dot_op") {
      //: 和 `dp_price._kw_grid` 同一条：kW 是自变量、parent 由单元的 mma 槽位现拼。
      auto at = seed.find('@');
      if (at == std::string::npos)
        return out;
      std::string prefix = seed.substr(0, at);          // `dop_op_0_k_w4`
      auto pos = prefix.find("_k_w");
      if (pos == std::string::npos)
        return out;
      std::string head = prefix.substr(0, pos);         // `dop_op_0`
      std::string parent = seed.substr(at + 1);
      for (int k : {1, 2, 4, 8}) {
        std::string lab = head + "_k_w" + std::to_string(k) + "@" + parent;
        if (llvm::is_contained(it->second, lab))
          out.push_back(lab);
      }
      return out;
    }
    if (family == "blocked") {
      //: 1-D / 2-D blocked 域要按 seed 的 rank 分开。混在一起会让 DP 给 2-D 张量挑
      //: 1-D blocked（或反过来），回写时 `BlockedEncodingAttr` 与 `CTALayout` rank
      //: 对不上（verifier 报 `fields must have the same rank`）。
      size_t rank = 0;
      if (auto rt = dyn_cast_or_null<RankedTensorType>(raw.getType()))
        rank = rt.getShape().size();
      else if (Attribute enc = encOf(raw))
        if (auto blk = dyn_cast<mlir::triton::gpu::BlockedEncodingAttr>(enc))
          rank = blk.getSizePerThread().size();
      for (const std::string &lab : it->second) {
        auto lit = labels.byLabel.find(lab);
        if (lit == labels.byLabel.end())
          continue;
        auto lf = lit->second.fields.find("size_per_thread");
        size_t lrank = (lf == lit->second.fields.end()) ? 0 : lf->second.size();
        if (rank != 0 && lrank != rank)
          continue;
        //: 线程数（warp 数）必须和 module 一致。
        if (numWarps > 0 && warpsOf(lit->second) != numWarps)
          continue;
        out.push_back(lab);
      }
      return out;
    }
    if (family == "amd_mfma") {
      //: **和 blocked 同一条约束**：`#ttg.amd_mfma` 的 `warpsPerCTA` 乘积也必须等于 module
      //: 的 num-warps。补了 w8 的 mma 价表之后，w4 kernel 的 mma 槽位候选里混进了
      //: `mma_war42_*`（`warpsPerCTA = [4, 2]`）——而它在 64×64 上实测 86.4 ns，比全部
      //: w4 候选（88.4..91.8）都便宜，于是 solver 挑它、回写出一个 8-warp 的 mma：
      //:   error: Result has an invalid layout:
      //:     #ttg.dot_op<{opIdx = 0, parent = #ttg.amd_mfma<{... warpsPerCTA = [4, 2] ...}>}>
      //:   Layout has 8 warps per CTA, but the context requires 4 warps per CTA.
      //: （实测：vLLM fused-MoE 的 DP 因此整个 pass 挂掉。）域里有几条价是"别的
      //: num_warps 上量的"这件事 solver 自己看不出来，必须在候选集合这一层挡掉。
      for (const std::string &lab : it->second) {
        auto lit = labels.byLabel.find(lab);
        if (lit == labels.byLabel.end())
          continue;
        if (numWarps > 0 && warpsOf(lit->second) != numWarps)
          continue;
        out.push_back(lab);
      }
      return out;
    }
    out = it->second;
    return out;
  };

  // ---- 7) 落成 `layoutdp::Graph` ------------------------------------------
  //: 槽位的候选集合 = **该布局变量所有用途的并集**（`dp_price.domains()` 的口径）。
  //: 为什么不能只用"代表元那一种族"：同一个布局变量在不同单元里的 encoding 是**不同**的
  //: —— 累加器在 `tt.dot` 那边是 `#mma`、在 `tt.store` 那边是 `#blocked`；上一版按代表元
  //: 只给了 `#blocked` 的 210 个候选，于是 `tt.dot` 的项拿到一个 blocked 价签去查 `dot_op`
  //: 的轴（查不到）→ **每个状态都是洞** → DP 报 `INF`（实测 264600/264600 全落洞）。
  std::map<std::string, std::set<std::string>> slotCands;
  //: `FLAGTREE_NICETREE_DP_UNIT_LIMIT=N` 只处理前 N 个单元 —— 用来二分"到底是哪一步
  //: 把 pass 弄挂的"（默认全做）。
  size_t unitLimit = units.size();
  if (const char *e = std::getenv("FLAGTREE_NICETREE_DP_UNIT_LIMIT"))
    unitLimit = static_cast<size_t>(std::atoi(e));
  for (unsigned ui = 0; ui < units.size() && ui < unitLimit; ++ui) {
    UnitRec &u = units[ui];
    if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
      llvm::errs() << "[nice-tree-dp]     单元 " << ui + 1 << "/" << units.size()
                   << " " << u.op << "#" << u.index << "（成员 " << u.members.size()
                   << "，ins " << u.ins.size() << "，outs " << u.outs.size() << "）\n";
    Unit gu;
    gu.key = u.op + "#" + std::to_string(u.index);
    gu.op = u.op;
    //: 槽位顺序 = ins + outs（去重），和 `unit_slots` 一致。
    std::vector<Value> slotVals;
    for (Value v : u.ins)
      if (!llvm::is_contained(slotVals, v))
        slotVals.push_back(v);
    for (Value v : u.outs)
      if (!llvm::is_contained(slotVals, v))
        slotVals.push_back(v);
    for (Value v : slotVals) {
      Attribute enc = encOf(v);
      if (!enc) {
        out.warnings.push_back(gu.key + ": 槽位 " + nameAt(v) + " 没有 encoding");
        continue;
      }
      Slot s;
      s.value = nameAt(v);
      if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG")) {
        llvm::errs() << "[nice-tree-dp]         槽 " << s.value << " enc=";
        enc.print(llvm::errs());
        llvm::errs() << "\n";
      }
      s.seed = labelOfEncoding(enc, labels);
      std::string fam = famOf(v);
      if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
        llvm::errs() << "[nice-tree-dp]           seed='" << s.seed << "' fam='" << fam << "'\n";
      if (s.seed.empty() || fam.empty())
        out.warnings.push_back(gu.key + ": 槽位 " + s.value +
                               " 的 encoding 认不出（或不在 label_fields 里）");
      //: `dot_op` 的 parent 要拿单元的 mma 槽位现拼 —— 那一格就是累加器
      //: （encoding 是 `#ttg.amd_mfma<…>`）。
      if (isa<mlir::triton::gpu::AMDMfmaEncodingAttr>(enc))
        gu.mmaSlot = static_cast<int>(gu.slots.size());
      gu.slots.push_back(std::move(s));
    }
    for (Value v : u.ins)
      gu.ins.push_back(nameAt(v));
    for (Value v : u.outs)
      gu.outs.push_back(nameAt(v));
    if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
      llvm::errs() << "[nice-tree-dp]       7a 槽位 " << gu.slots.size() << " 个\n";
    // ---- 成员（价要从这里出）：每条 op 的自变量项 -------------------------
    for (unsigned mi : u.members) {
      Operation *op = nodes[mi].op;
      StringRef mn = op->getName().getStringRef();
      Member m;
      m.op = mn.str();
      m.inLoop = op->getParentOfType<scf::ForOp>() != nullptr;
      m.hasReg = false;
      //: 自变量项：`instance.FACTOR_SPEC` 的位置 -> (value, 是不是 dot_op 操作数)
      SmallVector<std::pair<Value, bool>> pairs;
      //: 早段 IR 里还是 `tt.load` / `tt.store` —— `tritonhcugpu-convert-buffer-ops` 才把它们
      //: 改写成 `hcug.buffer_load/store`（**在管线很后面**）。两者是同一个操作，价表是按
      //: 后者测的，所以这里**按价表的键计价**（`m.op` 换成 buffer 的那两个名字）。
      //: `tt.store %ptr, %val` 里的价槽是 **%val**（operand 1）—— 改写成 buffer_store 之后
      //: 它就是 operand 0（`hcug.buffer_store %val, %ptr, %mask`）。
      if (mn == "hcug.buffer_load" && op->getNumResults() == 1)
        pairs.push_back({op->getResult(0), false});
      else if (mn == "hcug.buffer_store" && op->getNumOperands() >= 1)
        pairs.push_back({op->getOperand(0), false});
      else if (mn == "tt.load" && op->getNumResults() == 1) {
        m.op = "hcug.buffer_load";
        pairs.push_back({op->getResult(0), false});
      } else if (mn == "tt.store" && op->getNumOperands() >= 2) {
        m.op = "hcug.buffer_store";
        pairs.push_back({op->getOperand(1), false});
      }
      else if (mn == "ttg.local_store" && op->getNumOperands() >= 2) {
        pairs.push_back({op->getOperand(0), false});
        pairs.push_back({op->getOperand(1), false});
      } else if (mn == "ttg.local_load" && op->getNumOperands() >= 1 &&
                 op->getNumResults() == 1) {
        pairs.push_back({op->getOperand(0), false});
        pairs.push_back({op->getResult(0), false});
      } else if (mn == "tt.dot" && op->getNumOperands() >= 3 &&
                 op->getNumResults() == 1) {
        pairs.push_back({op->getOperand(0), true});
        pairs.push_back({op->getOperand(1), true});
        pairs.push_back({op->getResult(0), false});
      }
      if (pairs.empty() && !isSmem(mn) && !isDecide(mn)) {
        m.kind = Member::Zero;             // 论文口径：layout 无关的 elementwise = 常数
        gu.members.push_back(std::move(m));
        continue;
      }
      if (pairs.empty()) {
        m.kind = Member::Zero;             // 纯 smem（alloc/dealloc）不计价
        gu.members.push_back(std::move(m));
        continue;
      }
      bool hasSmem = false, hasDotOp = false;
      unsigned dotOpIdx = 0;
      for (auto &pr : pairs) {
        Term t;
        std::string family;
        Fields f;
        Attribute penc = encOf(pr.first);
        if (!penc || !fieldsOfEncoding(penc, family, f)) {
          m.kind = Member::Hole;
          break;
        }
        t.axis = family;
        t.seed = labelOfEncoding(penc, labels);
        //: 这一项 tensor 的真实 shape（load 的 tile / store 的 value）。1-D 张量
        //: 按元素数缩放锚点价（`axisValueOf`），所以这里必须带 shape，否则 DP 拿
        //: `meta.shape=64×64` 兜底，1-D 的 `N=32/64/1024` 会被当成 4096 元素计价。
        t.shape = priceShapeOf(pr.first);
        t.isKw = (family == "dot_op");
        //: `dot_op` 的 parent **不是操作数自己的那个 `#mma` 别名**，而是**本单元 mma 槽位**
        //: 的那条 mma（`dp_price.PriceAdapter.dot_op_label` / `instance.Term.label()` 同一条
        //: 规则：操作数布局是为"哪条 mma"排的，物理上没得选）。用操作数自己那个别名会取到
        //: 一个**被正确性门挡掉**的 parent（实测拿到的是 `..._is_True`），于是价签查不到
        //: → 每个状态都是洞。这里把 seed 也按同一条规则拼。
        if (family == "dot_op" && gu.mmaSlot >= 0 &&
            static_cast<size_t>(gu.mmaSlot) < gu.slots.size()) {
          auto at = t.seed.find('@');
          std::string base = (at == std::string::npos) ? t.seed : t.seed.substr(0, at);
          t.seed = base + "@" + gu.slots[gu.mmaSlot].seed;
        }
        if (t.seed.empty()) {
          m.kind = Member::Hole;
          break;
        }
        Value c = C(pr.first);
        t.slot = -1;
        for (size_t si = 0; si < slotVals.size(); ++si)
          if (slotVals[si] == c) {
            t.slot = static_cast<int>(si);
            break;
          }
        if (t.slot < 0) {
          //: 不在本单元槽位表里（理论上不该发生）—— 当洞，别静默按 0 记账。
          m.kind = Member::Hole;
          out.warnings.push_back(gu.key + ": 成员 " + m.op + " 的项不在槽位表里");
          break;
        }
        //: **按单元定 seed**（`dp_price.unit_slots()` 的"成员 op 的价槽覆盖 ins/outs"）：
        //: 同一个布局变量在不同单元里的 encoding 是不同的 —— `%n45#0` 在 load 那边是
        //: `#blocked`、在 `tt.dot` 那边是 `#ttg.dot_op<{…parent = #mma}>`。槽位名用的是
        //: **类代表元**（先定义的那个 value），所以上面按代表元算出来的 seed 只有一个族；
        //: 不覆盖的话 `tt.dot` 这个单元会拿着 `blocked` 的 seed 去问 `dot_op` 的价轴，
        //: 于是 `Local`/`Greedy` 的逐槽位搜索永远停在错的族上 → 整条报 `INF`
        //: （看着像"基线方法不行"，其实是建图口径和离线不一致）。
        if (t.slot >= 0 && static_cast<size_t>(t.slot) < gu.slots.size() &&
            !t.seed.empty() && gu.slots[t.slot].seed != t.seed) {
          //: 同一条布局变量的不同用途可以有不同族（blocked vs dot_op），但 **rank
          //: 必须一致**：`#ttg.slice` 的 seed 是 parent 的 rank-2 价签，而同一个槽位
          //: 里还可能有真正的 rank-1 value。用 rank 不符的 seed 覆盖只会让后面每个
          //: 项都查不到价 —— 保留原 seed，让 rank 门在回写时跳过这个 value。
          auto rankOf = [&](const std::string &lab) -> size_t {
            auto it = labels.byLabel.find(lab);
            if (it == labels.byLabel.end())
              return 0;
            auto f = it->second.fields.find("size_per_thread");
            return f == it->second.fields.end() ? 0 : f->second.size();
          };
          size_t oldRank = rankOf(gu.slots[t.slot].seed);
          size_t newRank = rankOf(t.seed);
          if (oldRank == 0 || newRank == 0 || oldRank == newRank) {
            if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
              llvm::errs() << "[nice-tree-dp]         seed 按单元覆盖 " << gu.key << "/"
                           << gu.slots[t.slot].value << ": " << gu.slots[t.slot].seed
                           << " -> " << t.seed << "\n";
            gu.slots[t.slot].seed = t.seed;
          } else if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG")) {
            llvm::errs() << "[nice-tree-dp]         seed 覆盖跳过（rank 不符）"
                         << gu.key << "/" << gu.slots[t.slot].value << ": "
                         << gu.slots[t.slot].seed << " -> " << t.seed << "\n";
          }
        }
        //: 这一项自己的候选集合（族域；`dot_op` 按 kW 收一维）→ 并进槽位的域。
        if (t.slot >= 0 && static_cast<size_t>(t.slot) < slotVals.size()) {
          std::string slotName = nameAt(slotVals[t.slot]);
          //: `#ttg.slice` 的槽位价格跟着 parent 走，但候选是 parent 的 rank；
          //: 当前价表没有按 slice 的 dim 投影的价签，硬改会写出 rank 不匹配的
          //: `BlockedEncodingAttr`。这一格先 **钉在 seed**，把自由度留给同 unit
          //: 里真正的 rank-2 value（cross/router 的 index load 就是这一类）。
          if (!isSliceValue(pr.first)) {
            auto seedIt = labels.byLabel.find(t.seed);
            size_t seedRank = 0;
            if (seedIt != labels.byLabel.end()) {
              auto sf = seedIt->second.fields.find("size_per_thread");
              if (sf != seedIt->second.fields.end())
                seedRank = sf->second.size();
            }
            for (const auto &lab : candsFor(pr.first, t.seed, family)) {
              auto lit = labels.byLabel.find(lab);
              if (seedRank && lit != labels.byLabel.end()) {
                auto lf = lit->second.fields.find("size_per_thread");
                if (lf == lit->second.fields.end() || lf->second.size() != seedRank)
                  continue;
              }
              slotCands[slotName].insert(lab);
            }
          }
        }
        if (family == "swizzled_shared")
          hasSmem = true;
        if (family == "dot_op") {
          hasDotOp = true;
          if (auto dot = dyn_cast<mlir::triton::gpu::DotOperandEncodingAttr>(penc))
            dotOpIdx = dot.getOpIdx();
          t.dotOpIdx = static_cast<int>(dotOpIdx);
        }
        m.terms.push_back(std::move(t));
      }
      //: `tt.dot` 的 `amd_mfma` 项额外带 **K**（`Term::dotK`）：`mmaWorkPrice` 要用它
      //: 算"结构性 mma 工作量 × 单价"（见那里）。K 只出现在操作数的那个维度上 ——
      //: `opIdx = 0` 的操作数是 `(M,K)`、`opIdx = 1` 是 `(K,N)`（bmm 在前面还多一维
      //: batch，所以取**最后一维/倒数第二维**而不是固定下标）。挖不到就别硬猜（保持 0）。
      if (mn == "tt.dot") {
        int64_t dotK = 0;
        for (const Term &t : m.terms)
          if (t.axis == "dot_op" && t.shape.size() >= 2 && t.dotOpIdx >= 0)
            dotK = (t.dotOpIdx == 0) ? t.shape.back()
                                     : t.shape[t.shape.size() - 2];
        if (dotK > 0)
          for (Term &t : m.terms)
            if (t.axis == "amd_mfma")
              t.dotK = dotK;
      }
      if (m.kind != Member::Hole) {
        m.kind = Member::Priced;
        //: smem 轴的价随"另一侧"变（`PriceTable.reg_side` 的规则）。
        if (hasSmem) {
          m.hasReg = true;
          if (hasDotOp)
            m.reg = (dotOpIdx == 1) ? "dot_op1" : "dot_op";
          else
            for (const Term &t : m.terms)
              if (t.axis != "swizzled_shared") {
                m.reg = t.axis;
                break;
              }
        }
      }
      gu.members.push_back(std::move(m));
    }
    if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
      llvm::errs() << "[nice-tree-dp]       7b 成员 " << gu.members.size() << " 条\n";
    out.slotNames[gu.key] = {};
    for (const Slot &s : gu.slots)
      out.slotNames[gu.key].push_back(s.value);
    //: `value -> 产出它的单元`（成员 op 的结果）；回写"这个 value 听谁的"要靠它。
    for (unsigned mi : u.members)
      if (nodes[mi].result && encOf(nodes[mi].result))
        out.valueUnit[nodes[mi].result] = gu.key;
    if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
      llvm::errs() << "[nice-tree-dp]       7c 准备 push 单元\n";
    out.graph.units.push_back(std::move(gu));
    if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
      llvm::errs() << "[nice-tree-dp]       7d 单元已入表 " << out.graph.units.size() << "\n";
  }
  //: ---- 填域 + **裁剪**（"启发式 DP"这一版）---------------------------------
  //:
  //: 原来是把"该布局变量**所有用途**的候选并起来"直接当域。这在**真实内核**上会爆：
  //: FlagGems 的 mm 上 `tt.dot#121` 的累加器槽位域 = **216**（210 blocked + 6 mma，
  //: 因为 store 和 dot 共用了那个累加器类），而 blocked 那 210 个在 dot 这一侧
  //: **全是洞**（dot 的累加器轴只吃 mma）→ 单元状态 9,891,936 → DP 要枚举 ≥8×10⁹ 次，
  //: 本机 2 分钟就吃到 3.2 GB 内存（手写 mm 上只有 274,776，所以一直没露出来）。
  //:
  //: 裁剪规则（`FLAGTREE_NICETREE_DP_PRUNE`，默认 `topk`；`union` = 不裁剪）：
  //:   1) 每个候选按"**本单元这一项**上的单轴价"打分，只留 top-`k` 个有价的
  //:      （`k` = `--top-k` / `FLAGTREE_NICETREE_DP_TOPK`）；
  //:      **认不出族的候选自然拿不到价**，于是这一步同时也是"按单元裁族"。
  //: 默认**不夹带编译器信息**：seed（编译器选的布局）只用来钉死"没有成员项可动"的
  //: 槽位（指针/常量那类），不进决策槽位的候选域 —— DP 只能从按价排序的 top-k 里挑，
  //: 不能预知 compiler 选了哪个。`topk-seed` 才是旧的"top-k + 强制保留本槽位 seed /
  //: 邻居 seed"行为，保留下来只用于 A/B 对照。
  const char *pruneEnv = std::getenv("FLAGTREE_NICETREE_DP_PRUNE");
  const bool pruneDomains =
      !(pruneEnv && (std::string(pruneEnv) == "union" || std::string(pruneEnv) == "0"));
  //: `topk` / `topk-noseed` / 未设置 = 只留 top-k；`topk-seed` = 旧行为（夹带 seed）。
  const bool noseed = !(pruneEnv &&
                        (std::string(pruneEnv) == "topk-seed" ||
                         std::string(pruneEnv) == "union"));
  //: 每个类在"别的单元"里的 seed（就是规则 3 要的那一组）。
  std::map<std::string, std::set<std::string>> seedsOfClass;
  for (const Unit &gu : out.graph.units)
    for (const Slot &s : gu.slots)
      if (!s.seed.empty())
        seedsOfClass[s.value].insert(s.seed);
  //: 候选打分：本单元成员项里，**用到这个槽位**的那些项上的单轴价，取最小。
  auto scoreCandidate = [&](const Unit &u, const Slot &s, const std::string &lab) {
    std::optional<double> best;
    for (const Member &m : u.members)
      for (const Term &t : m.terms)
        if (t.slot >= 0 && static_cast<size_t>(t.slot) < u.slots.size() &&
            u.slots[t.slot].value == s.value) {
          auto v = axisValueOf(price, m.op, t.axis, lab, t.shape,
                               m.hasReg ? m.reg : std::string(), t.dotK);
          if (v && (!best || *v < *best))
            best = v;
        }
    return best;
  };
  size_t nPruned = 0;
  //: 邻居 seed 只能在**同族**里加：`tt.dot` 的操作数槽位如果被塞进一个 `blocked`
  //: 价签（load 那侧的 seed），DP 就可能挑它 —— 而 dot 的操作数**只能是 `dot_op`**，
  //: 拿到 blocked 的 A 之后 verifier / 收尾都没法处理（实测就是这么报的
  //: `'tt.dot' op failed to verify that result's type matches accumulator's type`：
  //: 那条 dot 的 A 不是 dot_op，收尾直接跳过了它）。
  auto famsOfSlot = [&](const Unit &u, const Slot &s) {
    std::set<std::string> fams;
    for (const Member &m : u.members)
      for (const Term &t : m.terms)
        if (t.slot >= 0 && static_cast<size_t>(t.slot) < u.slots.size() &&
            u.slots[t.slot].value == s.value)
          fams.insert(t.axis);
    return fams;
  };
  //: 只被"钉住"的槽位（指针/常量那类，没有成员项用到）保持空 -> 求解器按 seed 钉死
  //: （`dp_price.domains()` 里"退化成一个点"的同一条）。
  for (auto &gu : out.graph.units)
    for (Slot &s : gu.slots) {
      auto it = slotCands.find(s.value);
      if (it == slotCands.end())
        continue;
      std::vector<std::string> cands(it->second.begin(), it->second.end());
      if (!pruneDomains || topK == 0 || cands.size() <= topK) {
        s.cands = std::move(cands);
        continue;
      }
      std::vector<std::pair<double, std::string>> scored;
      for (const std::string &lab : cands)
        if (auto v = scoreCandidate(gu, s, lab))
          scored.emplace_back(*v, lab);
      std::sort(scored.begin(), scored.end());
      std::set<std::string> keep;
      for (const auto &pr : scored) {
        if (keep.size() >= topK)
          break;
        keep.insert(pr.second);
      }
      size_t before = keep.size();
      std::set<std::string> useFams = famsOfSlot(gu, s);
      auto blockedRank = [&](const std::string &lab) -> size_t {
        auto it = labels.byLabel.find(lab);
        if (it == labels.byLabel.end())
          return 0;
        auto f = it->second.fields.find("size_per_thread");
        return f == it->second.fields.end() ? 0 : f->second.size();
      };
      if (!noseed) {
        if (!s.seed.empty())
          keep.insert(s.seed);                        // 规则 2
        size_t seedRank = blockedRank(s.seed);
        for (const std::string &o : seedsOfClass[s.value]) {
          if (useFams.empty())
            continue;
          //: 规则 3（生产者/消费者那一侧）**只加同族的**。
          auto fit = labels.byLabel.find(o);
          if (fit == labels.byLabel.end() || !useFams.count(fit->second.family))
            continue;
          //: 1-D / 2-D blocked 混在同一族：邻居 seed 还要 rank 一致，否则给 2-D
          //: 槽位塞 1-D blocked，回写 verifier 报 `fields must have the same rank`。
          if (fit->second.family == "blocked" && seedRank != 0 &&
              blockedRank(o) != seedRank)
            continue;
          keep.insert(o);
        }
      }
      //: `dot_op` 域只有 4 个候选（kW 1/2/4/8），但裁剪的打分用的是 `tt.dot` 的
      //: `dot_op` 轴 —— 那条轴几乎平（全距 ~1.6%），会把真正由"操作数搬运价"决定的
      //: kW 档位裁掉（例如 `topk=3` 时留 kW=1/2/8、丢 kW=4）。kW 的**真实代价**在
      //: `Solver::convert(blocked→dot_op{k})` 那一跳里，`scoreCandidate` 看不到；所以
      //: 这里只要槽位有 `dot_op` 用途，就把它的**全部** kW 候选强制留下。
      if (useFams.count("dot_op"))
        for (const std::string &lab : cands)
          if (labels.byLabel.count(lab) &&
              labels.byLabel.find(lab)->second.family == "dot_op")
            keep.insert(lab);
      if (keep.size() != before)
        ++nPruned;
      s.cands.assign(keep.begin(), keep.end());
    }
  if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
    llvm::errs() << "[nice-tree-dp]   域裁剪 " << (pruneDomains ? "topk" : "union")
                 << (noseed ? "" : "+seed")
                 << "（k=" << topK << "，补 seed/邻居 seed 的槽位 " << nPruned << " 个）\n";
  for (const auto &e : edges) {
    if (e.first >= out.graph.units.size() || e.second >= out.graph.units.size())
      continue;                          // `UNIT_LIMIT` 截断时会有悬空下标
    out.graph.edges[out.graph.units[e.first].key].push_back(
        out.graph.units[e.second].key);
  }
  if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
    llvm::errs() << "[nice-tree-dp]   建图 7/6: 单元 " << out.graph.units.size()
                 << " 边 " << out.graph.edges.size() << " owner "
                 << out.graph.ownerOf.size() << " 警告 " << out.warnings.size()
                 << "\n";
  for (const auto &kv : ownerOf)
    if (kv.second < out.graph.units.size())
      out.graph.ownerOf[nameAt(kv.first)] = out.graph.units[kv.second].key;
  //: 布局回写要按**类**改：一个布局变量对应好几个 IR value（视图、跨 encoding 合并的）。
  for (auto &kv : canon) {
    std::string nm = nameAt(kv.second);
    out.classValues[nm].push_back(kv.first);
    if (!out.classLike.count(nm))
      out.classLike[nm] = encOf(kv.first);
  }
  out.nViewShared = canon.size();
  return out;
}

} // namespace layoutdp
