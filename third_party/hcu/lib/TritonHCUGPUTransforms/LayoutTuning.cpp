// Native, bounded layout tuning. Legacy DP/price-table files remain reusable.
#include "Analysis/MatrixLayout.h"
#include "TritonHCUGPUTransforms/LayoutTuning.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticScore.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutTuningSSA.h"
#include "TritonHCUGPUTransforms/LayoutTuningLearned.h"
#include "TritonHCUGPUTransforms/LayoutTuningUnified.h"
#include "TritonHCUGPUTransforms/LayoutDPBridge.h"
#include "TritonHCUGPUTransforms/LayoutTuningCost.h"
#include "TritonHCUGPUTransforms/LayoutTuningJoint.h"
#include "TritonHCUGPUTransforms/LayoutTuningCandidate.h"
#include "TritonHCUGPUTransforms/LayoutTuningContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningOrdinal.h"
#include "TritonHCUGPUTransforms/LayoutTuningTyped.h"
#include "TritonHCUGPUTransforms/LayoutTuningDomain.h"
#include "TritonHCUGPUTransforms/LayoutTuningDP.h"
#include "TritonHCUGPUTransforms/LayoutTuningResources.h"
#include "TritonHCUGPUTransforms/LayoutTuningIndex.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "Analysis/HCUGPUAllocation.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/ADT/StringExtras.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace hcu = mlir::triton::hcugpu;

namespace layoutdp {
namespace {
Attribute encoding(Value v) {
  if (auto t = dyn_cast<RankedTensorType>(v.getType()))
    return t.getEncoding();
  if (auto t = dyn_cast<ttg::MemDescType>(v.getType()))
    return t.getEncoding();
  return {};
}
std::string printed(Attribute a) {
  std::string s;
  llvm::raw_string_ostream os(s);
  if (a) a.print(os);
  return s;
}
std::string printed(Type t) {
  std::string s;
  llvm::raw_string_ostream os(s);
  t.print(os);
  return s;
}
Attribute rootEncoding(Attribute a) {
  while (a) {
    auto slice = dyn_cast<ttg::SliceEncodingAttr>(a);
    if (!slice) break;
    a = slice.getParent();
  }
  return a;
}
Attribute replaceRoot(Attribute like, Attribute root) {
  if (auto slice = dyn_cast<ttg::SliceEncodingAttr>(like))
    return ttg::SliceEncodingAttr::get(like.getContext(), slice.getDim(),
              cast<ttg::DistributedEncodingTrait>(replaceRoot(slice.getParent(), root)));
  return root;
}

// Canonicalize redundant order spellings only when the complete LinearLayout
// (including register order, broadcasts and CTA mapping) is exactly equal.
// Work on an analysis clone: executable identities and historical timings stay
// valid. Do not merge by shape, register count or a binary/case identity.
llvm::json::Object normalizeSemanticFeatures(ModuleOp module) {
  DenseMap<Type, Type> types;
  DenseMap<Attribute, SmallVector<RankedTensorType>> families;
  DenseSet<Attribute> coupledDotParents;
  auto familyKey = [&](ttg::BlockedEncodingAttr blocked) {
    SmallVector<unsigned> order(blocked.getOrder().size());
    std::iota(order.begin(), order.end(), 0);
    return ttg::BlockedEncodingAttr::get(
        module.getContext(), blocked.getSizePerThread(),
        blocked.getThreadsPerWarp(), blocked.getWarpsPerCTA(), order,
        blocked.getCTALayout());
  };
  auto collect = [&](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor || !tensor.getEncoding()) return;
    // At the new early insertion point, dot operands still refer to blocked
    // parents. Equal LinearLayouts do not imply identical parent attributes:
    // independently changing only a blocked result breaks tt.dot verification.
    if (auto dot = dyn_cast<ttg::DotOperandEncodingAttr>(rootEncoding(tensor.getEncoding())))
      if (auto parent = dyn_cast<ttg::BlockedEncodingAttr>(rootEncoding(dot.getParent())))
        coupledDotParents.insert(familyKey(parent));
    auto blocked = dyn_cast_or_null<ttg::BlockedEncodingAttr>(
        rootEncoding(tensor.getEncoding()));
    if (blocked && blocked.getOrder().size() <= 4)
      if (!llvm::is_contained(families[familyKey(blocked)], tensor))
        families[familyKey(blocked)].push_back(tensor);
  };
  module.walk([&](Operation *op) {
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Value arg : block.getArguments()) collect(arg.getType());
    for (Value result : op->getResults()) collect(result.getType());
    if (auto function = dyn_cast<tt::FuncOp>(op)) {
      for (Type t : function.getFunctionType().getInputs()) collect(t);
      for (Type t : function.getFunctionType().getResults()) collect(t);
    }
  });
  DenseMap<Attribute, Attribute> canonicalRoots;
  for (auto &entry : families) {
    if (coupledDotParents.contains(entry.first)) continue;
    auto blocked = cast<ttg::BlockedEncodingAttr>(entry.first);
    SmallVector<unsigned> order(blocked.getOrder().size());
    std::iota(order.begin(), order.end(), 0);
    do {
      auto candidate = ttg::BlockedEncodingAttr::get(
          module.getContext(), blocked.getSizePerThread(),
          blocked.getThreadsPerWarp(), blocked.getWarpsPerCTA(), order,
          blocked.getCTALayout());
      // All shapes and slice views sharing these hierarchy fields must agree.
      // Shape-local canonicalization alone can violate broadcast interfaces.
      if (llvm::all_of(entry.second, [&](RankedTensorType type) {
            auto changed = type.cloneWithEncoding(
                replaceRoot(type.getEncoding(), candidate));
            return ttg::toLinearLayout(type) == ttg::toLinearLayout(changed);
          })) {
        canonicalRoots[entry.first] = candidate;
        break;
      }
    } while (std::next_permutation(order.begin(), order.end()));
  }
  unsigned changedValues = 0, removed = 0;
  auto canonical = [&](Type original) -> Type {
    auto found = types.find(original);
    if (found != types.end()) return found->second;
    Type result = original;
    auto tensor = dyn_cast<RankedTensorType>(original);
    if (tensor && tensor.getEncoding()) {
      auto blocked = dyn_cast_or_null<ttg::BlockedEncodingAttr>(
          rootEncoding(tensor.getEncoding()));
      if (blocked && blocked.getOrder().size() <= 4) {
        if (auto base = canonicalRoots.lookup(familyKey(blocked)))
          result = tensor.cloneWithEncoding(
              replaceRoot(tensor.getEncoding(), base));
      }
    }
    types[original] = result;
    return result;
  };
  auto update = [&](Value value) {
    Type type = canonical(value.getType());
    changedValues += type != value.getType();
    value.setType(type);
  };
  module.walk([&](Operation *op) {
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Value arg : block.getArguments()) update(arg);
    for (Value result : op->getResults()) update(result);
    if (auto constant = dyn_cast<arith::ConstantOp>(op))
      if (auto dense = dyn_cast<DenseElementsAttr>(constant.getValue()))
        constant->setAttr("value", dense.reshape(
            cast<ShapedType>(constant.getType())));
    if (auto function = dyn_cast<tt::FuncOp>(op)) {
      auto type = function.getFunctionType();
      SmallVector<Type> inputs, outputs;
      for (Type t : type.getInputs()) inputs.push_back(canonical(t));
      for (Type t : type.getResults()) outputs.push_back(canonical(t));
      function.setType(FunctionType::get(module.getContext(), inputs, outputs));
    }
  });
  DenseMap<Block *, DenseMap<std::pair<Value, Type>, Value>> available;
  SmallVector<ttg::ConvertLayoutOp> redundant;
  module.walk<WalkOrder::PreOrder>([&](ttg::ConvertLayoutOp cvt) {
    // Same-block, SSA-source-identical reuse only; never hoist across regions.
    if (cvt.getSrc().getType() == cvt.getType()) {
      cvt.replaceAllUsesWith(cvt.getSrc());
      redundant.push_back(cvt);
      return;
    }
    auto &block = available[cvt->getBlock()];
    std::pair<Value, Type> key{cvt.getSrc(), cvt.getType()};
    auto it = block.find(key);
    if (it == block.end()) block[key] = cvt.getResult();
    else {
      cvt.replaceAllUsesWith(it->second);
      redundant.push_back(cvt);
    }
  });
  for (auto cvt : redundant) { cvt.erase(); ++removed; }
  return llvm::json::Object{
      {"version", "exact-linearlayout-order-reuse-v25"},
      {"changed_values", int64_t(changedValues)},
      {"removed_conversions", int64_t(removed)},
      {"analysis_clone_only", true},
      {"scope", "blocked/slice order equivalence; same-block conversion reuse"}};
}
bool explicitLayout(Operation *op) {
  for (NamedAttribute attr : op->getAttrs())
    if (attr.getName().strref().starts_with("tle.explicit_")) return true;
  return false;
}
bool memoryOp(Operation *op) {
  StringRef n = op->getName().getStringRef();
  return n == "tt.load" || n == "tt.store" || n == "hcug.buffer_load" ||
         n == "hcug.buffer_store";
}
bool sourceOp(Operation *op) {
  StringRef n = op->getName().getStringRef();
  return n == "arith.constant" || n == "tt.splat" || n == "tt.make_range";
}
bool uniformOp(Operation *op) {
  return memoryOp(op) || op->hasTrait<OpTrait::Elementwise>() ||
         op->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
         op->hasTrait<OpTrait::SameLoadStoreOperandsAndResultEncoding>() ||
         op->getName().getStringRef() == "tt.broadcast";
}
bool transferOp(Operation *op) {
  StringRef n = op->getName().getStringRef();
  return n == "tt.expand_dims" || n == "tt.trans" || n == "tt.reshape" ||
         n == "tt.reduce" || n == "tt.join" || n == "tt.split";
}
bool controlOp(Operation *op) { return isa<scf::ForOp, scf::IfOp>(op); }
bool convertOp(Operation *op) { return isa<ttg::ConvertLayoutOp>(op); }

double executionWeight(Operation *op) {
  double weight = 1;
  auto integer = [](Value v) -> std::optional<int64_t> {
    if (auto c = v.getDefiningOp<arith::ConstantOp>())
      if (auto i = dyn_cast<IntegerAttr>(c.getValue())) return i.getInt();
    return std::nullopt;
  };
  for (Operation *parent = op->getParentOp(); parent; parent = parent->getParentOp())
    if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      auto a = integer(loop.getLowerBound()), b = integer(loop.getUpperBound()),
           s = integer(loop.getStep());
      if (a && b && s && *s > 0)
        weight *= std::max<int64_t>(0, (*b - *a + *s - 1) / *s);
    }
  return weight;
}

// A producer has one encoding. Each operand use may request another encoding;
// conversions are values of their own, never competing assignments to SSA.
struct Plan : std::vector<Attribute> {
  std::vector<std::vector<Attribute>> requests;
  bool operator==(const Plan &other) const {
    return static_cast<const std::vector<Attribute> &>(*this) ==
               static_cast<const std::vector<Attribute> &>(other) && requests == other.requests;
  }
  bool operator!=(const Plan &other) const { return !(*this == other); }
};
struct UseInfo { unsigned value, op, operand; };
struct Edge {
  unsigned from, to;
  Operation *op;
  bool identity, forward;
};
struct ValueInfo {
  Value value;
  std::string fixed;
};

// This model is independent of prices, labels and the search algorithm.
class LayoutModel {
public:
  ModuleOp mod;
  std::vector<ValueInfo> values;
  DenseMap<Value, unsigned> ids;
  DenseMap<Operation *, unsigned> opIds;
  std::vector<Operation *> operations;
  std::vector<UseInfo> uses;
  std::vector<unsigned> boundaryOps;
  std::vector<Attribute> localTemplates;
  std::vector<Edge> edges;
  std::vector<std::vector<unsigned>> adjacency;
  std::vector<unsigned> anchors;
  DenseSet<Operation *> supported;
  Plan seed;

  explicit LayoutModel(ModuleOp module) : mod(module) {
    mod.walk<WalkOrder::PreOrder>([&](Operation *op) {
      opIds[op] = operations.size();
      operations.push_back(op);
      for (Value result : op->getResults()) addValue(result, "");
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (BlockArgument arg : block.getArguments())
            addValue(arg, "unmodeled block argument / function ABI");
    });
    seed.requests.resize(operations.size());
    localTemplates.resize(operations.size());
    for (unsigned oi = 0; oi < operations.size(); ++oi) {
      Operation *op = operations[oi];
      seed.requests[oi].resize(op->getNumOperands());
      for (OpOperand &use : op->getOpOperands()) {
        auto it = ids.find(use.get());
        if (it == ids.end()) continue;
        unsigned port = use.getOperandNumber();
        uses.push_back({it->second, oi, port});
        // Existing conversions accept the producer's actual encoding. Their
        // result type already expresses the requested destination.
        if (!convertOp(op)) seed.requests[oi][port] = encoding(use.get());
      }
      if (!uniformOp(op) || sourceOp(op) || convertOp(op) || explicitLayout(op) || op->getNumRegions()) continue;
      Attribute like;
      bool eligible = true;
      auto inspect = [&](Value v) {
        auto attr = encoding(v);
        if (!attr) return;
        if (!isa<RankedTensorType>(v.getType()) || !isa<ttg::BlockedEncodingAttr>(rootEncoding(attr))) {
          eligible = false; return;
        }
        if (like && like != attr) eligible = false;
        like = attr;
      };
      for (Value v : op->getOperands()) inspect(v);
      for (Value v : op->getResults()) inspect(v);
      if (eligible && like) {
        localTemplates[oi] = like;
        boundaryOps.push_back(oi);
      }
    }
    std::stable_sort(boundaryOps.begin(), boundaryOps.end(), [&](unsigned a, unsigned b) {
      return memoryOp(operations[a]) > memoryOp(operations[b]);
    });
    adjacency.resize(values.size());
    mod.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        supported.insert(op);
        auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
        if (!yield) return;
        supported.insert(yield);
        for (unsigned i = 0; i < loop.getNumResults(); ++i) {
          Value arg = loop.getRegionIterArgs()[i];
          if (ids.count(arg)) values[ids.lookup(arg)].fixed.clear();
          tie(loop.getInitArgs()[i], arg, op);
          tie(arg, yield.getOperand(i), op);
          tie(arg, loop.getResult(i), op);
        }
      } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
        supported.insert(op);
        for (Region &region : op->getRegions()) {
          if (region.empty()) continue;
          auto yield = dyn_cast<scf::YieldOp>(region.front().getTerminator());
          if (!yield) continue;
          supported.insert(yield);
          for (unsigned i = 0; i < branch.getNumResults(); ++i)
            tie(branch.getResult(i), yield.getOperand(i), op);
        }
      } else if (sourceOp(op) || convertOp(op)) {
        supported.insert(op);
      } else if (transferOp(op)) {
        supported.insert(op);
        for (Value input : op->getOperands())
          for (Value output : op->getResults())
            connect(input, output, op, false);
      } else if (uniformOp(op) && !op->getNumRegions()) {
        supported.insert(op);
        SmallVector<Value> related;
        for (Value v : op->getOperands()) if (ids.count(v)) related.push_back(v);
        for (Value v : op->getResults()) if (ids.count(v)) related.push_back(v);
        for (unsigned i = 1; i < related.size(); ++i) tie(related[0], related[i], op);
      }
      if (!supported.count(op))
        for (Value result : op->getResults())
          if (ids.count(result))
            values[ids.lookup(result)].fixed = "unsupported producer: " + op->getName().getStringRef().str();
      if (explicitLayout(op)) {
        for (Value v : op->getResults()) pin(v, "explicit TLE layout");
        for (Value v : op->getOperands()) pin(v, "explicit TLE layout");
      }
      if (memoryOp(op) || op->getName().getStringRef() == "tt.reduce") {
        for (Value v : op->getOperands()) addAnchor(v);
        for (Value v : op->getResults()) addAnchor(v);
      }
    });
    // One anchor per connected constraint component. Repeating every pointer,
    // mask and data value in the same chain would waste the proposal budget.
    DenseSet<unsigned> covered;
    std::vector<unsigned> unique;
    for (unsigned anchor : anchors) {
      if (!covered.insert(anchor).second) continue;
      unique.push_back(anchor);
      std::deque<unsigned> work{anchor};
      while (!work.empty()) {
        unsigned id = work.front(); work.pop_front();
        for (unsigned ei : adjacency[id])
          if (covered.insert(edges[ei].to).second) work.push_back(edges[ei].to);
      }
    }
    anchors = std::move(unique);
  }

  void addValue(Value value, StringRef fixed) {
    if (!encoding(value) || ids.count(value)) return;
    unsigned id = values.size();
    ids[value] = id;
    values.push_back({value, fixed.str()});
    seed.push_back(encoding(value));
    if (!isa<RankedTensorType>(value.getType())) values.back().fixed = "memdesc interface";
  }
  void pin(Value v, const std::string &reason) {
    auto it = ids.find(v);
    if (it != ids.end()) values[it->second].fixed = reason;
  }
  void addAnchor(Value v) {
    auto it = ids.find(v);
    if (it == ids.end() || !values[it->second].fixed.empty() ||
        !isa<ttg::BlockedEncodingAttr>(rootEncoding(seed[it->second]))) return;
    if (!llvm::is_contained(anchors, it->second)) anchors.push_back(it->second);
  }
  void connect(Value a, Value b, Operation *op, bool identity) {
    if (!ids.count(a) || !ids.count(b)) return;
    unsigned x = ids.lookup(a), y = ids.lookup(b);
    if (x == y) return;
    adjacency[x].push_back(edges.size());
    edges.push_back({x, y, op, identity, true});
    adjacency[y].push_back(edges.size());
    edges.push_back({y, x, op, identity, false});
  }
  void tie(Value a, Value b, Operation *op) { connect(a, b, op, true); }

  std::optional<Plan> propose(const Plan &base, unsigned anchor, Attribute enc) const {
    DenseMap<unsigned, Attribute> assigned;
    std::deque<unsigned> work;
    auto assign = [&](unsigned id, Attribute attr) {
      if (!attr || (!values[id].fixed.empty() && attr != seed[id])) return false;
      auto it = assigned.find(id);
      if (it != assigned.end()) return it->second == attr;
      // Every changed register value must remain a rank-compatible blocked/slice
      // encoding. MMA/shared changes are a separately gated future extension.
      if (attr != seed[id]) {
        auto type = dyn_cast<RankedTensorType>(values[id].value.getType());
        auto root = dyn_cast<ttg::BlockedEncodingAttr>(rootEncoding(attr));
        if (!type || !root) return false;
        unsigned rank = root.getSizePerThread().size();
        for (Attribute a = attr; auto slice = dyn_cast<ttg::SliceEncodingAttr>(a); a = slice.getParent()) {
          if (!rank || slice.getDim() >= rank) return false;
          --rank;
        }
        if (rank != static_cast<unsigned>(type.getRank())) return false;
      }
      assigned[id] = attr;
      work.push_back(id);
      return true;
    };
    if (!assign(anchor, enc)) return std::nullopt;
    while (!work.empty()) {
      unsigned id = work.front(); work.pop_front();
      for (unsigned ei : adjacency[id]) {
        const Edge &e = edges[ei];
        Attribute next = e.identity ? assigned.lookup(id)
                                   : (e.forward ? inferDstEncoding(e.op, assigned.lookup(id))
                                                : inferSrcEncoding(e.op, assigned.lookup(id)));
        if (!assign(e.to, next)) return std::nullopt;
      }
    }
    Plan result = base;
    for (auto &kv : assigned) result[kv.first] = kv.second;
    for (const auto &use : uses) {
      auto it = assigned.find(use.value);
      Operation *consumer = operations[use.op];
      if (it != assigned.end() && supported.count(consumer) && !convertOp(consumer))
        result.requests[use.op][use.operand] = it->second;
    }
    return result;
  }

  // Cross disconnected constraint components transactionally. Single-anchor
  // moves can otherwise leave compensating conversions in a loop/interface,
  // so no prefix of a useful complete assignment survives the beam.
  std::optional<Plan> proposeCoherentSPT(const Plan &base, unsigned spt) const {
    Plan result=base;
    for (unsigned id=0;id<values.size();++id) {
      if (!values[id].fixed.empty()) continue;
      auto root=dyn_cast<ttg::BlockedEncodingAttr>(rootEncoding(base[id]));
      if (!root || root.getOrder().empty()) continue;
      SmallVector<unsigned> sizes(root.getSizePerThread().begin(),root.getSizePerThread().end());
      sizes[root.getOrder().front()]=spt;
      uint64_t product=1;for (unsigned size:sizes) product*=size;
      if (product>16) return std::nullopt;
      result[id]=replaceRoot(base[id],ttg::BlockedEncodingAttr::get(
          root.getContext(),sizes,root.getThreadsPerWarp(),root.getWarpsPerCTA(),root.getOrder(),root.getCTALayout()));
    }
    // Do not route this complete assignment through the one-anchor inference
    // graph: its pairwise equality constraints can reject jointly legal type
    // changes. Preserve pinned/unknown interfaces, update supported uses, then
    // let transactional materialization and the actual IR verifier decide.
    for (const auto &use:uses)
      if (supported.count(operations[use.op]) && !convertOp(operations[use.op]))
        result.requests[use.op][use.operand]=result[use.value];
    return result;
  }

  Attribute localEncoding(const Plan &plan, unsigned oi) const {
    for (Value result : operations[oi]->getResults())
      if (ids.count(result)) return plan[ids.lookup(result)];
    for (Attribute request : plan.requests[oi]) if (request) return request;
    return localTemplates[oi];
  }

  std::optional<Plan> proposeLocal(const Plan &base, unsigned oi, Attribute attr) const {
    if (oi >= localTemplates.size() || !localTemplates[oi] || !attr) return std::nullopt;
    Plan result = base;
    Operation *op = operations[oi];
    for (Value value : op->getResults()) {
      auto it = ids.find(value);
      if (it == ids.end()) continue;
      unsigned id = it->second;
      if (!values[id].fixed.empty() && attr != seed[id]) return std::nullopt;
      result[id] = attr;
    }
    for (unsigned port = 0; port < result.requests[oi].size(); ++port)
      if (seed.requests[oi][port]) result.requests[oi][port] = attr;
    return result;
  }

  llvm::json::Array dumpUseAssignment(const Plan &plan, bool changesOnly = false) const {
    llvm::json::Array result;
    for (const auto &use : uses) {
      Attribute required = plan.requests[use.op][use.operand];
      if (changesOnly && required == seed.requests[use.op][use.operand]) continue;
      result.push_back(llvm::json::Object{{"value", int64_t(use.value)}, {"consumer", int64_t(use.op)},
          {"operand", int64_t(use.operand)}, {"requested_encoding", printed(required)},
          {"producer_encoding", printed(plan[use.value])},
          {"needs_conversion", required && required != plan[use.value]}});
    }
    return result;
  }

  // Complete, transactional materialization. Unknown consumers keep their
  // interface encoding using a per-use conversion inserted at a dominating
  // position immediately before the use (no cross-region conversion reuse).
  OwningOpRef<ModuleOp> materialize(const Plan &plan, std::string &reason) const {
    IRMapping mapping;
    OwningOpRef<ModuleOp> clone(cast<ModuleOp>(mod->clone(mapping)));
    if (plan.size() != values.size()) { reason = "incomplete plan"; return {}; }
    for (unsigned i = 0; i < values.size(); ++i) {
      Value v = mapping.lookupOrDefault(values[i].value);
      if (plan[i] == seed[i]) continue;
      auto type = dyn_cast<RankedTensorType>(v.getType());
      if (!type || !values[i].fixed.empty()) { reason = "fixed value changed"; return {}; }
      v.setType(type.cloneWithEncoding(plan[i]));
      if (auto constant = v.getDefiningOp<arith::ConstantOp>()) {
        auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
        if (dense) constant->setAttr("value", dense.reshape(cast<ShapedType>(v.getType())));
      }
    }
    if (plan.requests.size() != operations.size()) { reason = "incomplete use plan"; return {}; }
    for (unsigned oi = 0; oi < operations.size(); ++oi) {
      Operation *old = operations[oi];
      Operation *op = mapping.lookupOrDefault(old);
      if (plan.requests[oi].size() != old->getNumOperands()) { reason = "incomplete operand plan"; return {}; }
      for (unsigned port = 0; port < old->getNumOperands(); ++port) {
        Value after = op->getOperand(port);
        Attribute required = plan.requests[oi][port];
        if (!required || encoding(after) == required) continue;
        auto type = dyn_cast<RankedTensorType>(after.getType());
        if (!type) { reason = "cannot convert a memdesc interface"; return {}; }
        OpBuilder builder(op);
        auto cvt = ttg::ConvertLayoutOp::create(builder, op->getLoc(),
                                               type.cloneWithEncoding(required), after);
        op->setOperand(port, cvt.getResult());
      }
    }
    SmallVector<ttg::ConvertLayoutOp> redundant;
    DenseMap<Block *, DenseMap<std::pair<Value, Type>, Value>> available;
    // The original assignment is an ordinary scoring candidate. Normalize
    // conversions uniformly, regardless of how this assignment was reached.
    clone->walk<WalkOrder::PreOrder>([&](ttg::ConvertLayoutOp cvt) {
      if (explicitLayout(cvt)) return;
      if (cvt.getSrc().getType() == cvt.getType()) {
        cvt.replaceAllUsesWith(cvt.getSrc()); redundant.push_back(cvt); return;
      }
      auto &block = available[cvt->getBlock()];
      std::pair<Value, Type> key{cvt.getSrc(), cvt.getType()};
      auto it = block.find(key);
      if (it != block.end()) {
        cvt.replaceAllUsesWith(it->second); redundant.push_back(cvt);
      } else block[key] = cvt.getResult();
    });
    for (auto cvt : redundant) cvt.erase();
    // Capture candidate verifier diagnostics in the report; never emit errors
    // for rejected candidates into the user's otherwise valid compilation.
    ScopedDiagnosticHandler handler(mod->getContext(), [&](Diagnostic &diag) {
      llvm::raw_string_ostream os(reason); diag.print(os); return success();
    });
    if (failed(verify(*clone))) return {};
    return clone;
  }

  llvm::json::Object dump() const {
    llvm::json::Array vs, es, uses, ops;
    for (unsigned i = 0; i < values.size(); ++i) {
      llvm::json::Object row{{"id", int64_t(i)}, {"type", printed(values[i].value.getType())},
                             {"encoding", printed(seed[i])}, {"fixed", values[i].fixed}};
      if (auto result = dyn_cast<OpResult>(values[i].value)) {
        row["producer"] = int64_t(opIds.lookup(result.getOwner()));
        row["result"] = int64_t(result.getResultNumber());
      } else if (auto arg = dyn_cast<BlockArgument>(values[i].value)) {
        Operation *owner = arg.getOwner()->getParentOp();
        row["region_owner"] = int64_t(opIds.lookup(owner));
        for (unsigned r = 0; r < owner->getNumRegions(); ++r) {
          unsigned b = 0;
          for (Block &block : owner->getRegion(r)) {
            if (&block == arg.getOwner()) {
              row["region"] = int64_t(r); row["block"] = int64_t(b);
            }
            ++b;
          }
        }
        row["argument"] = int64_t(arg.getArgNumber());
      }
      vs.push_back(std::move(row));
    }
    std::vector<Operation *> ordered(opIds.size());
    for (auto &kv : opIds) ordered[kv.second] = kv.first;
    for (Operation *op : ordered) {
      ops.push_back(llvm::json::Object{{"id", int64_t(opIds.lookup(op))},
                                      {"name", op->getName().getStringRef().str()},
                                      {"supported", supported.count(op) != 0}});
      for (OpOperand &use : op->getOpOperands()) {
        auto it = ids.find(use.get());
        if (it == ids.end()) continue;
        uses.push_back(llvm::json::Object{{"value", int64_t(it->second)},
             {"consumer", int64_t(opIds.lookup(op))}, {"operand", int64_t(use.getOperandNumber())},
             {"boundary", !supported.count(op)}, {"required_encoding", printed(encoding(use.get()))}});
      }
    }
    for (const Edge &e : edges) if (e.forward)
      es.push_back(llvm::json::Object{{"from", int64_t(e.from)}, {"to", int64_t(e.to)},
           {"op", int64_t(opIds.lookup(e.op))}, {"kind", e.identity ? "identity" : "transfer"}});
    llvm::json::Array boundaries;
    for (unsigned oi : boundaryOps) boundaries.push_back(int64_t(oi));
    return llvm::json::Object{{"values", std::move(vs)}, {"ops", std::move(ops)},
                              {"local_boundary_ops", std::move(boundaries)},
                              {"constraints", std::move(es)}, {"uses", std::move(uses)}};
  }
};

// Enumerate field mutations independently of price coverage. The original
// attribute (including CTA partition and slice parents) is always preserved.
std::vector<Attribute> candidates(Attribute like, unsigned limit) {
  std::vector<Attribute> result{like};
  auto base = dyn_cast<ttg::BlockedEncodingAttr>(rootEncoding(like));
  if (!base || !limit) return result;
  auto add = [&](ArrayRef<unsigned> spt, ArrayRef<unsigned> tpw,
                 ArrayRef<unsigned> wpc, ArrayRef<unsigned> order) {
    if (result.size() >= limit) return;
    auto attr = ttg::BlockedEncodingAttr::get(like.getContext(), spt, tpw, wpc,
                                             order, base.getCTALayout());
    Attribute full = replaceRoot(like, attr);
    if (!llvm::is_contained(result, full)) result.push_back(full);
  };
  // Structural neighbors are generated first. A small budget must not turn
  // into an implicit filter by the availability of legacy table entries.
  unsigned rank = base.getSizePerThread().size();
  SmallVector<unsigned> spt(base.getSizePerThread()), tpw(base.getThreadsPerWarp()),
                        wpc(base.getWarpsPerCTA()), order(base.getOrder());
  SmallVector<unsigned> scalar(rank, 1);
  add(scalar, tpw, wpc, order);
  for (unsigned d = 0; d < rank; ++d)
    for (unsigned j = d + 1; j < rank; ++j) {
      auto t = tpw; std::swap(t[d], t[j]); add(spt, t, wpc, order);
      auto w = wpc; std::swap(w[d], w[j]); add(spt, tpw, w, order);
      auto o = order; std::swap(o[d], o[j]); add(spt, tpw, wpc, o);
    }
  for (unsigned width : {2u, 4u, 8u}) {
    for (unsigned d = 0; d < rank; ++d) {
      auto s = scalar; s[d] = width; add(s, tpw, wpc, order);
    }
  }
  for (unsigned d = 0; d < rank; ++d)
    for (unsigned j = d + 1; j < rank; ++j) {
      unsigned lanes = tpw[d] * tpw[j];
      for (unsigned split = 2; split < lanes; split *= 2) {
        auto t = tpw; t[d] = split; t[j] = lanes / split; add(spt, t, wpc, order);
      }
    }
  return result;
}

struct MemoryTerm {
  unsigned id;
  unsigned operation, valuePort = 0;
  bool load = false;
  std::string op;
  MemoryPattern pattern;
  std::vector<int64_t> valueShape;
  bool unconditional = false;
  std::string priceMismatch;
  double weight = 1;
  unsigned dynamicLoopDepth = 0;
  bool underIf = false, scopeAvailable = true;
};
struct Score : ProgramCost {
  bool modelOnly = false;
  llvm::json::Object layoutFacts;
  bool jointActive = false;
  double jointTotal = std::numeric_limits<double>::infinity();
  llvm::json::Object jointRanking;
  std::string jointFailure;
  double ranking() const { return jointActive ? jointTotal : total; }
  const std::string &rankingFailure() const { return jointActive ? jointFailure : failure; }
  unsigned conversions = 0;
  unsigned arithmeticMaxElemsPerThread = 0;
  llvm::json::Array conversionPlan;
  llvm::json::Object resources;
  llvm::json::Object indexDAG;
  llvm::json::Array jointMemory, jointPayload;
  llvm::json::Object payloadExecution;
  llvm::json::Object jointFeatures;
  llvm::json::Object reductionPlan, jointFeaturesV2;
  llvm::json::Object candidateFeatures;
  llvm::json::Object candidateContextFeatures;
  llvm::json::Object typedFeatureEvidence;
  void add(double cost, const std::string &component, const std::string &source,
           const std::string &key, const std::string &scope, unsigned operation) {
    // Preserve legacy floating-point evaluation order: cost is already
    // weighted by its current static loop prior, never weighted twice here.
    charge({key, component, source, scope, operation, cost, 1});
  }
};

llvm::json::Value number(double n) {
  return std::isfinite(n) ? llvm::json::Value(n) : llvm::json::Value(nullptr);
}
llvm::json::Object scoreDetails(const Score &score) {
  if (score.modelOnly)
    return llvm::json::Object{{"ranking", llvm::json::Object(score.jointRanking)},
        {"layout_facts", llvm::json::Object(score.layoutFacts)},
        {"seed_reference_input", false}, {"fallback_allowed", false}};
  llvm::json::Object components, sources;
  llvm::json::Array charges;
  std::set<unsigned> indexOps;
  if (auto *ops = score.indexDAG.getArray("operations"))
    for (const auto &item : *ops) indexOps.insert(*item.getAsObject()->getInteger("operation"));
  for (const auto &c : score.charges) {
    bool indexOverlap = c.component == "arithmetic" && c.idScope == "materialized-candidate" && indexOps.count(c.operation);
    charges.push_back(llvm::json::Object{{"key", c.key}, {"component", c.component}, {"source", c.source},
        {"id_scope", c.idScope}, {"operation", int64_t(c.operation)}, {"estimate", number(c.estimate)},
        {"multiplicity", c.multiplicity}, {"weighted_cost", number(c.estimate * c.multiplicity)},
        {"index_overlap", indexOverlap}, {"confidence", c.source == "measured" || c.source == "measured-convert" ? "compatible-legacy-microbenchmark-not-whole-kernel" : "uncalibrated-prior"}});
  }
  for (const auto &kv : score.components) components[kv.first] = number(kv.second);
  for (const auto &kv : score.sources) sources[kv.first] = int64_t(kv.second);
  llvm::json::Object result{{"total", number(score.total)}, {"components", std::move(components)},
                           {"sources", std::move(sources)}, {"convert_count", int64_t(score.conversions)},
                           {"arithmetic_max_elems_per_thread", int64_t(score.arithmeticMaxElemsPerThread)},
                           {"conversion_plan", llvm::json::Array(score.conversionPlan)},
                           {"resources", llvm::json::Object(score.resources)},
                           {"index_dag", llvm::json::Object(score.indexDAG)},
                           {"calibration_features", llvm::json::Object(score.jointFeatures)},
                           {"payload_execution_features", llvm::json::Object(score.payloadExecution)},
                           {"reduction_plan", llvm::json::Object(score.reductionPlan)},
                           {"calibration_features_v2", llvm::json::Object(score.jointFeaturesV2)},
                           {"candidate_features", llvm::json::Object(score.candidateFeatures)},
                           {"program_cost", llvm::json::Object{{"schema", 1}, {"units", "ranking-score-not-calibrated-kernel-ns"},
                               {"context", llvm::json::Object{{"target", score.context.target}, {"num_warps", int64_t(score.context.numWarps)},
                                   {"threads_per_warp", int64_t(score.context.threadsPerWarp)}, {"num_ctas", int64_t(score.context.numCTAs)},
                                   {"runtime_cache_policy", score.context.runtimeCachePolicy}, {"model", score.context.model}}},
                               {"charges", std::move(charges)}, {"failure", score.failure},
                               {"total", number(score.total)}, {"index_weight", 0}, {"resource_weight", 0},
                               {"conversion_accounting", "one charge per actual materialized convert definition, not per consumer"},
                               {"overlap_policy", "memory/convert prices can include index/sync; index arithmetic already charged where marked; raw resource/index proxies not independently added"}}}};
  // Legacy total/ledger stay auditable in their original units. Only this
  // explicitly labelled field is used for learned ranking; never add them.
  if (score.jointActive) result["ranking"] = llvm::json::Object(score.jointRanking);
  if (!score.typedFeatureEvidence.empty()) result["typed_feature_evidence"] = llvm::json::Object(score.typedFeatureEvidence);
  if (!score.candidateContextFeatures.empty())
    result["candidate_context_features"] = llvm::json::Object(score.candidateContextFeatures);
  return result;
}

struct ConversionAnalysis {
  llvm::json::Object fields;
  double cost = 0;
};

// Reuse the native lowering's physical mapping, not blocked attribute equality.
// Counts describe the current generic/HCU paths; latency constants remain
// explicit uncalibrated priors. Scratch alternatives are NOT final allocation.
ConversionAnalysis analyzeConversion(ttg::ConvertLayoutOp op) {
  ConversionAnalysis result;
  result.fields = analyzeLayoutConversionFacts(op);
  auto qty = [&](const char *key) { return result.fields.getNumber(key).value_or(0); };
  auto route = result.fields.getString("route").value_or("");
  double srcRegs=qty("src_unique_elems_per_thread"), dstRegs=qty("dst_unique_elems_per_thread");
  if (route == "cross-cta-unsupported") result.cost=std::numeric_limits<double>::infinity();
  else if (route == "warp-shuffle") {
    result.cost=20.0*std::max(1.0,qty("mixed_transpositions")+double(result.fields.getBoolean("lane_permutation").value_or(false)))*
        std::max(1.0,qty("packed_register_words")/16.0);
    if(qty("bitwidth")<32)result.cost+=0.1*(srcRegs+dstRegs);
  } else if(route == "lds")
    result.cost=80.0*qty("swizzled_repetitions")+0.5*qty("padded_vector_ops_proxy")+0.1*(srcRegs+dstRegs);
  return result;
}

// Replacement feature view, never an extra charge on top of legacy prices.
// All inputs exist before lowering; actual VGPR/ISA/timing are NOT features.
llvm::json::Object buildJointFeatures(const Score &score) {
  std::map<std::string, double> values;
  for (auto key : jointFeatureNames) values[key] = 0;
  llvm::json::Array issues, payload;
  auto qty = [&](const llvm::json::Object &obj, StringRef key) {
    std::optional<double> n;
    if (auto i = obj.getInteger(key)) n = double(*i);
    else n = obj.getNumber(key);
    if (!n || !std::isfinite(*n) || *n < 0) {
      issues.push_back("missing/invalid " + key.str()); return 0.0;
    }
    return *n;
  };
  for (const auto &item : score.jointMemory) {
    const auto &m = *item.getAsObject();
    if (!m.getBoolean("available").value_or(false)) issues.push_back("unknown memory geometry");
    values[m.getBoolean("load").value_or(false) ? "memory_load_work" : "memory_store_work"] += qty(m, "work_proxy") * qty(m, "frequency");
  }
  std::set<unsigned> indexOps;
  std::map<unsigned, double> frequency;
  const auto *ops = score.indexDAG.getArray("operations");
  if (!ops) issues.push_back("missing native index operations");
  else for (const auto &item : *ops) {
    const auto &op = *item.getAsObject();
    unsigned id = qty(op, "operation"); indexOps.insert(id);
    if (auto *f = op.getObject("frequency")) frequency[id] = qty(*f, "static_execution_weight");
    else issues.push_back("missing index frequency");
    auto category = op.getString("category").value_or("");
    if (op.getString("owner").value_or("") != "index-expression") continue;
    if (category == "constant" || category == "program-coordinate" || category == "layout-coordinate" ||
        category == "shape-view" || category == "descriptor-view" || category == "pointer-integer-cast") continue;
    if (category == "div-rem-zero-undefined") issues.push_back("undefined index divisor");
    values[category == "div-rem-dynamic" ? "index_dynamic_divrem_work" : "index_regular_work"] += qty(op, "weighted_work_proxy");
  }
  for (const auto &item : score.jointPayload) {
    const auto &term = *item.getAsObject();
    if (indexOps.count(unsigned(qty(term, "operation")))) continue;
    values[term.getBoolean("division_like").value_or(false) ? "payload_divrem_work" : "payload_arith_work"] +=
        qty(term, "frequency") * qty(term, "elements_per_thread");
    payload.push_back(item);
  }
  auto reduction = score.components.find("reduce");
  if (reduction != score.components.end()) values["reduce_prior"] = reduction->second;
  std::map<unsigned, const llvm::json::Object *> conversionIndices;
  std::set<unsigned> coordinates;
  if (auto *implicit = score.indexDAG.getArray("implicit_lowering")) for (const auto &item : *implicit) {
    const auto &row = *item.getAsObject(); unsigned oi = qty(row, "operation");
    if (row.getString("owner").value_or("") == "conversion") conversionIndices[oi] = &row;
    else if (row.getString("kind").value_or("") == "make-range-coordinate" && coordinates.insert(oi).second) {
      auto *mapping = row.getObject("mapping");
      if (!mapping || !frequency.count(oi)) issues.push_back("unknown coordinate mapping/frequency");
      else values["index_coordinate_work"] += frequency[oi] * qty(*mapping, "lane_warp_output_terms");
    }
  }
  for (const auto &item : score.conversionPlan) {
    const auto &c = *item.getAsObject();
    double weight = qty(c, "execution_weight"); auto route = c.getString("route").value_or("");
    if (route == "register-only") continue;
    if (route == "warp-shuffle") {
      values["shuffle_word_ops"] += weight * qty(c, "packed_register_words") *
          std::max(1.0, qty(c, "mixed_transpositions") + double(c.getBoolean("lane_permutation").value_or(false)));
      continue;
    }
    if (route != "lds") { issues.push_back("unsupported conversion route"); continue; }
    unsigned oi = qty(c, "operation");
    auto found = conversionIndices.find(oi);
    auto *scenarios = found == conversionIndices.end() ? nullptr : found->second->getArray("scratch_address_scenarios");
    auto strategy = c.getString("strategy").value_or("");
    StringRef wanted = strategy == "padded" ? "padded" : "swizzled";
    if (strategy != "padded" && strategy != "swizzled-current") issues.push_back("unknown LDS strategy");
    const llvm::json::Object *chosen = nullptr;
    if (scenarios) for (const auto &scenario : *scenarios)
      if (scenario.getAsObject()->getString("strategy").value_or("") == wanted) chosen = scenario.getAsObject();
    if (!chosen) { issues.push_back("missing active scratch scenario"); continue; }
    double repetitions = 0;
    for (auto side : {"store", "load"}) {
      auto *s = chosen->getObject(side);
      if (!s || !s->getBoolean("available").value_or(false)) { issues.push_back("unknown active scratch address"); continue; }
      values["lds_vector_ops"] += weight * qty(*s, "vector_addresses_before_cse");
      repetitions = std::max(repetitions, qty(*s, "repetitions"));
      if (auto *dag = s->getArray("address_template_dag")) for (const auto &node : *dag) {
        const auto &n = *node.getAsObject();
        if (!n.getString("op").value_or("").starts_with("linear-layout-"))
          values["conversion_address_work"] += weight * qty(n, "instances_before_cse");
      } else issues.push_back("missing scratch DAG");
    }
    if (repetitions < 1) issues.push_back("invalid LDS repetitions");
    values[c.getBoolean("warp_sync").value_or(false) ? "lds_warp_sync_sites" : "lds_block_sync_sites"] +=
        weight * std::max(0.0, 2 * repetitions - 1);
  }
  if (auto *p = score.resources.getObject("packed_peak")) values["packed_live_words"] = qty(*p, "packed_words");
  else issues.push_back("missing packed liveness");
  if (auto *p = score.resources.getObject("with_conversion_temporaries_peak")) values["conversion_temporary_words"] = qty(*p, "extra_temporary_words_proxy");
  else issues.push_back("missing conversion temporaries");
  if (auto *p = score.resources.getObject("lds_current")) {
    if (!p->getBoolean("available").value_or(false)) issues.push_back("unknown LDS allocation");
    values["lds_allocated_bytes"] = qty(*p, "allocated_bytes");
  } else issues.push_back("missing LDS allocation");
  llvm::json::Object numeric;
  for (const auto &[key, value] : values) {
    if (!std::isfinite(value) || value < 0) issues.push_back("non-finite feature " + key);
    numeric[key] = number(value);
  }
  bool available = issues.empty();
  return llvm::json::Object{{"schema", 1}, {"version", "native-joint-replacement-v1"}, {"available", available},
      {"active_scorer", false}, {"units", "compiler-work-proxies-not-kernel-ns"},
      {"ownership", "replacement: no legacy memory/convert totals; index excluded from payload; active scratch scenario only"},
      {"frequency_policy", "known static counts; unknown dynamic loops use one; not runtime instruction counts"},
      {"values", std::move(numeric)}, {"issues", std::move(issues)},
      {"memory_terms", llvm::json::Array(score.jointMemory)}, {"payload_terms", std::move(payload)}};
}

bool extractJointFeatures(const Score &score, JointFeatures &features) {
  if (!score.jointFeatures.getBoolean("available").value_or(false) ||
      score.jointFeatures.getString("version").value_or("") != jointFeatureVersion) return false;
  auto *values = score.jointFeatures.getObject("values");
  if (!values || values->size() != jointFeatureNames.size()) return false;
  for (size_t i = 0; i < features.size(); ++i) {
    auto value = values->getNumber(jointFeatureNames[i]);
    if (!value) return false;
    features[i] = *value;
  }
  return validJointFeatures(features);
}

// Reuse the lowering's ReduceOpHelper and linear register mapping. These are
// generic lowering work proxies BEFORE predicate/CSE/target specialization,
// never a 40-point sync bonus or an assertion about final dynamic instructions.
llvm::json::Object analyzeReductions(ModuleOp module,
                                   const DenseMap<Operation *, unsigned> &ids) {
  return analyzeLayoutReductionFacts(module, ids);
}

llvm::json::Object buildReductionFeatures(const Score &score) {
  llvm::json::Object values;
  const auto *original = score.jointFeatures.getObject("values");
  for (auto key : jointFeatureNames)
    if (StringRef(key) != "reduce_prior") values[key] = number(original->getNumber(key).value_or(std::numeric_limits<double>::quiet_NaN()));
  for (const auto &kv : *score.reductionPlan.getObject("totals")) values[kv.first] = kv.second;
  bool available = score.jointFeatures.getBoolean("available").value_or(false) && score.reductionPlan.getBoolean("available").value_or(false);
  std::set<int64_t> indexOps;
  if (const auto *ops = score.indexDAG.getArray("operations"))
    for (const auto &item : *ops) indexOps.insert(item.getAsObject()->getInteger("operation").value_or(-1));
  for (const auto &item : *score.reductionPlan.getArray("operations"))
    if (const auto *ids = item.getAsObject()->getArray("combiner_operation_ids"))
      for (const auto &id : *ids) if (indexOps.count(id.getAsInteger().value_or(-1))) available = false;
  return llvm::json::Object{{"schema", 1}, {"version", "native-joint-reduction-v2"}, {"available", available},
      {"active_scorer", false}, {"values", std::move(values)}, {"units", "compiler-work-proxies-not-kernel-ns"},
      {"scope", "diagnostic-only until fresh v2 calibration; v1 prior not added to replacement features"}};
}

bool currentAccessOrdinalFeatures(const llvm::json::Object &dag, std::vector<double> &features, bool typedV2 = false) {
  const auto *rel = dag.getObject("access_relations");
  if (!rel || rel->getString("version") != (typedV2 ? "native-access-relations-v2" : "native-access-relations-v1") ||
      rel->getString("id_scope") != "materialized-candidate" || !rel->getBoolean("available").value_or(false)) return false;
  const auto *accesses = rel->getArray("accesses");
  if (!accesses) return false;
  std::vector<OrdinalAccessRow> rows;
  for (const auto &item : *accesses) {
    const auto *row = item.getAsObject();
    if (!row || !row->getBoolean("available").value_or(false) || !row->getBoolean("load") || !row->getBoolean("masked")) return false;
    for (const char *key : {"address", "base", "mask", "data_path"})
      if (const auto *slice = row->getObject(key))
        if (!slice->getBoolean("available").value_or(false) || slice->getNumber("opaque_frontiers") != 0.) return false;
    auto *address = row->getObject("address"), *data = row->getObject("data_path"),
         *geometry = row->getObject("geometry"), *frequency = row->getObject("frequency");
    if (!address || !data || !geometry || !frequency) return false;
    auto *pid = address->getArray("program_id_axes");
    auto *categories = address->getObject("operation_categories"), *counts = data->getObject("operation_counts");
    auto work = geometry->getNumber("work"), instructions = geometry->getNumber("instructions"),
         weight = frequency->getNumber("static_execution_weight"), boundary = address->getNumber("boundary_edges");
    if (!pid || !categories || !counts || !work || !instructions || !weight || !boundary) return false;
    OrdinalAccessRow projected;
    projected.load = *row->getBoolean("load"); projected.masked = *row->getBoolean("masked");
    projected.pid = !pid->empty();
    if (auto *base = row->getObject("base")) {
      auto *axes = base->getArray("program_id_axes");
      if (!axes) return false;
      projected.pid |= !axes->empty();
    }
    projected.work = *work; projected.instructions = *instructions; projected.weight = *weight;
    projected.associations[1] = *boundary;
    for (const auto &entry : *categories) {
      auto value = entry.second.getAsNumber();
      if (!value || !std::isfinite(*value) || *value < 0) return false;
      llvm::StringRef name = entry.first;
      if (name.starts_with("div-rem-")) projected.associations[0] += *value;
    }
    for (const auto &entry : *counts) {
      auto value = entry.second.getAsNumber();
      if (!value || !std::isfinite(*value) || *value < 0) return false;
      llvm::StringRef name = entry.first;
      if (name.starts_with("math.")) projected.associations[2] += *value;
      if (name == "arith.mulf" || name == "arith.muli") projected.associations[3] += *value;
      if (name == "arith.addf" || name == "arith.addi") projected.associations[4] += *value;
      if (name == "tt.reduce") projected.associations[5] += *value;
      if (name.contains("dot")) projected.associations[6] += *value;
    }
    rows.push_back(projected);
  }
  return buildAccessOrdinalFeatures(rows, features);
}

bool typedCurrentFeatures(ModuleOp, const CandidateWorkload &, std::vector<double> &, std::string &, llvm::json::Object &);

class CostModel {
  const LayoutModel &model;
  const PriceTable *price;
  const LabelTable &labels;
  std::vector<MemoryTerm> memory;
  const CandidateModel *joint = nullptr;
  const OrdinalModel *ordinal = nullptr;
  const TypedModel *typed = nullptr;
  std::vector<double> typedContext, typedAxis;
  unsigned typedDtype = 0;
  std::optional<CandidateWorkload> workload;
  std::string deploymentSHA;
  bool extendedAccess = false;
  static void setFields(MemoryPattern &p, Attribute attr) {
    auto b = dyn_cast<ttg::BlockedEncodingAttr>(attr);
    if (!b) return;
    p.sizePerThread.assign(b.getSizePerThread().begin(), b.getSizePerThread().end());
    p.threadsPerWarp.assign(b.getThreadsPerWarp().begin(), b.getThreadsPerWarp().end());
    p.warpsPerCTA.assign(b.getWarpsPerCTA().begin(), b.getWarpsPerCTA().end());
    p.order.assign(b.getOrder().begin(), b.getOrder().end());
  }
public:
  void enableTyped(const TypedModel &frozen, const std::string &sha, const std::vector<double> &context, const std::vector<double> &axis, unsigned dtype) {
    typed = &frozen; deploymentSHA = sha; typedContext = context; typedAxis = axis; typedDtype = dtype;
  }
  void enableJoint(const CandidateModel &frozen, const std::string &sha) {
    joint = &frozen; deploymentSHA = sha;
  }
  void enableOrdinal(const OrdinalModel &frozen, const std::string &sha) {
    ordinal = &frozen; deploymentSHA = sha;
  }
  CostModel(const LayoutModel &m, const PriceTable *p, const LabelTable &l,
            std::optional<CandidateWorkload> context = std::nullopt,
            bool extended = false)
      : model(m), price(p), labels(l), workload(std::move(context)), extendedAccess(extended) {
    tt::ModuleAxisInfoAnalysis axes(m.mod);
    m.mod->walk([&](Operation *op) {
      if (!memoryOp(op)) return;
      Value value, address, mask, base;
      bool load = false;
      if (auto access = dyn_cast<tt::LoadOp>(op)) {
        load = true; value = access.getResult(); address = access.getPtr(); mask = access.getMask();
      } else if (auto access = dyn_cast<tt::StoreOp>(op)) {
        value = access.getValue(); address = access.getPtr(); mask = access.getMask();
      } else if (auto access = dyn_cast<hcu::BufferLoadOp>(op)) {
        load = true; value = access.getResult(); address = access.getOffsets();
        mask = access.getMask(); base = access.getPtr();
      } else if (auto access = dyn_cast<hcu::BufferStoreOp>(op)) {
        value = access.getValue(); address = access.getOffsets();
        mask = access.getMask(); base = access.getPtr();
      } else return;
      auto it = m.ids.find(value);
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (it == m.ids.end() || !type || !isa<ttg::BlockedEncodingAttr>(rootEncoding(encoding(value)))) return;
      MemoryTerm term;
      term.id = it->second;
      term.operation = m.opIds.lookup(op);
      term.load = load;
      if (!load)
        for (OpOperand &operand : op->getOpOperands())
          if (operand.get() == value) { term.valuePort = operand.getOperandNumber(); break; }
      term.op = load ? "hcug.buffer_load" : "hcug.buffer_store";
      term.pattern.shape.assign(type.getShape().begin(), type.getShape().end());
      term.valueShape = term.pattern.shape;
      term.pattern.elementBytes = std::max(1u, type.getElementTypeBitWidth() / 8);
      // Typed accessors distinguish offsets from integer store data. AxisInfo
      // pointer divisibility is in bytes; integer offsets are in elements.
      if (auto *info = axes.getAxisInfo(address)) {
          term.pattern.contiguity.assign(info->getContiguity().begin(), info->getContiguity().end());
          term.pattern.alignment.assign(info->getDivisibility().begin(), info->getDivisibility().end());
          bool pointer = isa<tt::PointerType>(cast<RankedTensorType>(address.getType()).getElementType());
          int64_t baseAlignment = 1;
          if (base)
            if (auto *baseInfo = axes.getAxisInfo(base))
              baseAlignment = std::max<int64_t>(1, baseInfo->getDivisibility(0) / term.pattern.elementBytes);
          for (auto &alignment : term.pattern.alignment) {
            if (pointer) alignment = std::max<int64_t>(1, alignment / term.pattern.elementBytes);
            if (base) alignment = std::min(alignment, baseAlignment);
          }
      }
      term.unconditional = !mask;
      if (mask) {
        Attribute constant;
        if (matchPattern(mask, m_Constant(&constant)))
          if (auto dense = dyn_cast<DenseIntElementsAttr>(constant))
            term.unconditional = dense.isSplat() && dense.getSplatValue<APInt>().isAllOnes();
        term.pattern.maskAlignment.assign(type.getRank(), 1);
        if (auto *info = axes.getAxisInfo(mask))
          term.pattern.maskAlignment.assign(info->getConstancy().begin(), info->getConstancy().end());
      }
      for (Attribute a = encoding(value); auto slice = dyn_cast<ttg::SliceEncodingAttr>(a); a = slice.getParent()) {
        unsigned dim = slice.getDim();
        term.pattern.shape.insert(term.pattern.shape.begin() + dim, 1);
        if (!term.pattern.contiguity.empty()) term.pattern.contiguity.insert(term.pattern.contiguity.begin() + dim, 1);
        if (!term.pattern.alignment.empty()) term.pattern.alignment.insert(term.pattern.alignment.begin() + dim, 1);
        if (!term.pattern.maskAlignment.empty()) term.pattern.maskAlignment.insert(term.pattern.maskAlignment.begin() + dim, 1);
      }
      term.priceMismatch = legacyMemoryMismatch(term.pattern, type.getElementType().isF16(),
          isa<ttg::BlockedEncodingAttr>(encoding(value)), term.unconditional);
      term.weight = executionWeight(op);
      // Partition only; never pretend that an arbitrary if is beta's branch
      // or that every dynamic loop has exactly ceil(K/BLOCK_K) iterations.
      for (Operation *parent = op->getParentOp(); parent; parent = parent->getParentOp()) {
        term.underIf |= isa<scf::IfOp>(parent);
        if (auto loop = dyn_cast<scf::ForOp>(parent)) {
          auto constant = [](Value v) -> std::optional<int64_t> {
            if (auto c = v.getDefiningOp<arith::ConstantOp>())
              if (auto i = dyn_cast<IntegerAttr>(c.getValue())) return i.getInt();
            return std::nullopt;
          };
          auto a = constant(loop.getLowerBound()), b = constant(loop.getUpperBound()), s = constant(loop.getStep());
          if (!(a && b && s && *s > 0)) ++term.dynamicLoopDepth;
        } else if (!isa<scf::IfOp, tt::FuncOp, ModuleOp>(parent)) term.scopeAvailable = false;
        for (Region &region : parent->getRegions())
          if (!region.empty() && !llvm::hasSingleElement(region)) term.scopeAvailable = false;
      }
      term.scopeAvailable &= term.dynamicLoopDepth <= 1;
      memory.push_back(std::move(term));
    });
  }
  CostEstimate memoryCost(const MemoryTerm &term, Attribute attr) const {
    MemoryPattern pattern = term.pattern;
    setFields(pattern, rootEncoding(attr));
    auto heuristic = candidateMemoryWork(pattern);
    if (!heuristic) return {std::nullopt, CostSource::Unknown, "unsupported memory mapping"};
    if (price && term.priceMismatch.empty()) {
      auto label = labelOfEncoding(attr, labels);
      auto estimate = estimateAxisCost(*price, term.op, "blocked", label, pattern.shape);
      if (estimate.ns) return estimate;
    }
    return {heuristic->work * 13.5, CostSource::Structural, "candidate-lane-segments-v3 uncalibrated prior"};
  }
  Attribute memoryEncoding(const MemoryTerm &term, const Plan &plan) const {
    if (term.load) return plan[term.id];
    Attribute request = plan.requests[term.operation][term.valuePort];
    return request ? request : plan[term.id];
  }
  llvm::json::Array dumpMemoryContext(const Plan &plan) const {
    llvm::json::Array result;
    auto array = [](const std::vector<int64_t> &values) {
      llvm::json::Array out;
      for (int64_t v : values) out.push_back(v);
      return out;
    };
    for (const auto &term : memory) {
      Attribute actual = memoryEncoding(term, plan);
      auto cost = memoryCost(term, actual);
      result.push_back(llvm::json::Object{{"value", int64_t(term.id)}, {"op", term.op},
          {"operation", int64_t(term.operation)}, {"access_encoding", printed(actual)},
          {"producer_encoding", printed(plan[term.id])},
          {"elements_per_thread", int64_t(ttg::getTotalElemsPerThread(actual, term.valueShape))},
          {"unconditional", term.unconditional}, {"shape", array(term.pattern.shape)},
          {"contiguity", array(term.pattern.contiguity)}, {"alignment_elements", array(term.pattern.alignment)},
          {"mask_alignment_elements", array(term.pattern.maskAlignment)},
          {"legacy_eligible", term.priceMismatch.empty()}, {"legacy_mismatch", term.priceMismatch},
          {"source", costSourceName(cost.source)}, {"reason", cost.reason}});
    }
    return result;
  }
  Score evaluate(const Plan &plan, ModuleOp materialized) const {
    Score score;
    score.context.model = "candidate-memory-v3+program-cost-v1";
    if (auto target = materialized->getAttrOfType<StringAttr>("ttg.target")) score.context.target = target.getValue().str();
    auto count = [&](StringRef key) {
      auto value = materialized->getAttrOfType<IntegerAttr>(key);
      return value && value.getInt() > 0 ? unsigned(value.getInt()) : 0u;
    };
    score.context.numWarps = count("ttg.num-warps");
    score.context.threadsPerWarp = count("ttg.threads-per-warp");
    score.context.numCTAs = count("ttg.num-ctas");
    for (const auto &term : memory) {
      MemoryPattern raw = term.pattern;
      setFields(raw, rootEncoding(memoryEncoding(term, plan)));
      auto work = memoryTransactionWork(raw);
      auto array = [](const std::vector<int64_t> &v) { llvm::json::Array a; for (auto x : v) a.push_back(x); return a; };
      score.jointMemory.push_back(llvm::json::Object{{"operation", int64_t(term.operation)}, {"id_scope", "model"},
          {"load", term.load}, {"available", bool(work)}, {"work_proxy", work ? *work : 0}, {"frequency", term.weight},
          {"pattern", llvm::json::Object{{"shape", array(raw.shape)}, {"size_per_thread", array(raw.sizePerThread)},
              {"threads_per_warp", array(raw.threadsPerWarp)}, {"warps_per_cta", array(raw.warpsPerCTA)},
              {"order", array(raw.order)}, {"contiguity", array(raw.contiguity)}, {"alignment", array(raw.alignment)},
              {"mask_alignment", array(raw.maskAlignment)}, {"element_bytes", int64_t(raw.elementBytes)}}}});
      auto cost = memoryCost(term, memoryEncoding(term, plan));
      if (!cost.ns) {
        score.add(std::numeric_limits<double>::infinity(), "memory", costSourceName(cost.source),
                  "model:memory:" + std::to_string(term.operation), "model", term.operation);
        continue;
      }
      score.add(term.weight * *cost.ns, "memory", costSourceName(cost.source),
                "model:memory:" + std::to_string(term.operation), "model", term.operation);
    }
    // IDs are local to this materialized candidate, not the original model.
    DenseMap<Operation *, unsigned> actualOps;
    DenseMap<Block *, unsigned> actualBlocks;
    DenseMap<Value, unsigned> actualValues;
    materialized.walk<WalkOrder::PreOrder>([&](Operation *op) {
      actualOps[op] = actualOps.size();
      if (Block *block = op->getBlock()) {
        if (!actualBlocks.count(block)) actualBlocks[block] = actualBlocks.size();
        for (Value arg : block->getArguments())
          if (!actualValues.count(arg)) actualValues[arg] = actualValues.size();
      }
      for (Value result : op->getResults()) actualValues[result] = actualValues.size();
    });
    materialized.walk([&](ttg::ConvertLayoutOp cvt) {
      Attribute src = encoding(cvt.getSrc()), dst = encoding(cvt.getResult());
      if (src != dst) ++score.conversions;
      auto analysis = analyzeConversion(cvt);
      std::string source = "structural-convert-native";
      auto type = cast<RankedTensorType>(cvt.getType());
      auto sl = labelOfEncoding(rootEncoding(src), labels), dl = labelOfEncoding(rootEncoding(dst), labels);
      if (std::isfinite(analysis.cost) && analysis.cost > 0 && price && isa<ttg::BlockedEncodingAttr>(src) && isa<ttg::BlockedEncodingAttr>(dst) && type.getElementType().isF16() &&
          std::vector<int64_t>(type.getShape().begin(), type.getShape().end()) == price->shape) {
        auto sf = price->labelFamily.find(sl), df = price->labelFamily.find(dl);
        if (sf != price->labelFamily.end() && df != price->labelFamily.end()) {
          auto measured = price->convert.find({sf->second, sl, df->second, dl});
          if (measured != price->convert.end() && std::isfinite(measured->second)) {
            analysis.cost = std::max(0.0, measured->second);
            analysis.fields["calibrated"] = true;
            source = "measured-convert";
          }
        }
      }
      analysis.fields["execution_weight"] = executionWeight(cvt);
      analysis.fields["estimate"] = number(analysis.cost);
      analysis.fields["source"] = source;
      analysis.fields["users"] = int64_t(std::distance(cvt.getResult().use_begin(), cvt.getResult().use_end()));
      analysis.fields["id_scope"] = "materialized-candidate";
      analysis.fields["operation"] = int64_t(actualOps.lookup(cvt));
      analysis.fields["block"] = int64_t(actualBlocks.lookup(cvt->getBlock()));
      analysis.fields["block_owner"] = cvt->getBlock()->getParentOp()->getName().getStringRef().str();
      analysis.fields["source_value"] = int64_t(actualValues.lookup(cvt.getSrc()));
      llvm::json::Array consumers;
      for (OpOperand &use : cvt.getResult().getUses())
        consumers.push_back(llvm::json::Object{{"operation", int64_t(actualOps.lookup(use.getOwner()))},
            {"operand", int64_t(use.getOperandNumber())},
            {"block", int64_t(actualBlocks.lookup(use.getOwner()->getBlock()))}});
      analysis.fields["consumers"] = std::move(consumers);
      score.conversionPlan.push_back(std::move(analysis.fields));
      score.add(executionWeight(cvt) * analysis.cost, "convert", source,
                "materialized:convert:" + std::to_string(actualOps.lookup(cvt)), "materialized-candidate", actualOps.lookup(cvt));
    });
    // Count tensor arithmetic in context instead of deleting index operations.
    // Resource/latency weights are heuristic and explicitly reported.
    materialized.walk([&](Operation *op) {
      StringRef n = op->getName().getStringRef();
      if ((!n.starts_with("arith.") && !n.starts_with("math.")) || sourceOp(op)) return;
      for (Value result : op->getResults()) {
        auto type = dyn_cast<RankedTensorType>(result.getType());
        if (!type || !type.getEncoding()) continue;
        auto layout = dyn_cast<ttg::BlockedEncodingAttr>(rootEncoding(type.getEncoding()));
        if (!layout) continue;
        // Use shape-aware native layout accounting, including Slice and
        // replication on dimensions smaller than their lane/warp allocation.
        unsigned elementsPerThread = ttg::getTotalElemsPerThread(type);
        auto linear = ttg::toLinearLayout(type);
        auto unique = tt::actionRemoveBroadcastedRegs(linear).apply(linear);
        auto registerName = StringAttr::get(op->getContext(), "register");
        unsigned uniqueElements = unique.getInDimSize(registerName);
        score.arithmeticMaxElemsPerThread = std::max(score.arithmeticMaxElemsPerThread, elementsPerThread);
        double factor = n.contains("div") || n.contains("rem") ? 1.0 : 0.1;
        score.jointPayload.push_back(llvm::json::Object{{"operation", int64_t(actualOps.lookup(op))},
            {"result", int64_t(cast<OpResult>(result).getResultNumber())}, {"id_scope", "materialized-candidate"},
            {"elements_per_thread", int64_t(elementsPerThread)}, {"frequency", executionWeight(op)},
            {"unique_register_elements", int64_t(uniqueElements)},
            {"register_free_mask", int64_t(linear.getFreeVariableMasks().lookup(registerName))},
            {"operation_name", n.str()},
            {"division_like", n.contains("div") || n.contains("rem")}});
        score.add(executionWeight(op) * factor * elementsPerThread * (1 + 0.002 * elementsPerThread),
                  "arithmetic", "structural-arithmetic",
                  "materialized:arithmetic:" + std::to_string(actualOps.lookup(op)) + ":" + std::to_string(cast<OpResult>(result).getResultNumber()),
                  "materialized-candidate", actualOps.lookup(op));
      }
    });
    materialized.walk([&](tt::ReduceOp op) {
      if (!op->getNumOperands()) return;
      Value input = op->getOperand(0);
      auto type = dyn_cast<RankedTensorType>(input.getType());
      if (!type || !type.getEncoding()) return;
      auto b = dyn_cast<ttg::BlockedEncodingAttr>(rootEncoding(type.getEncoding()));
      if (!b) return;
      unsigned axis = op.getAxis();
      for (Attribute a = type.getEncoding(); auto slice = dyn_cast<ttg::SliceEncodingAttr>(a); a = slice.getParent())
        if (slice.getDim() <= axis) ++axis;
      if (axis >= b.getThreadsPerWarp().size()) return;
      double lanes = b.getThreadsPerWarp()[axis], warps = b.getWarpsPerCTA()[axis];
      double local = ttg::getElemsPerThread(type)[op.getAxis()];
      double reduction = 0.1 * local + 2.0 * std::log2(lanes) + (warps > 1 ? 40.0 : 0.0);
      score.add(executionWeight(op) * reduction, "reduce", "structural-reduce",
                "materialized:reduce:" + std::to_string(actualOps.lookup(op)), "materialized-candidate", actualOps.lookup(op));
    });
    score.resources = analyzeLayoutResources(materialized, score.conversionPlan);
    score.indexDAG = analyzeLayoutIndex(materialized, score.conversionPlan, extendedAccess);
    // Keep the deployed feature ABI unchanged. This independent view removes
    // zero register bases before arithmetic accounting; final CSE, packing and
    // instruction selection still require backend artifact checks.
    std::set<unsigned> indexOps;
    if (auto *ops = score.indexDAG.getArray("operations"))
      for (const auto &item : *ops)
        indexOps.insert(*item.getAsObject()->getInteger("operation"));
    double uniqueArithmetic = 0, uniqueDivision = 0;
    llvm::json::Array payloadTerms;
    for (const auto &item : score.jointPayload) {
      const auto &term = *item.getAsObject();
      if (indexOps.count(*term.getInteger("operation"))) continue;
      double work = *term.getInteger("unique_register_elements") *
                    *term.getNumber("frequency");
      (term.getBoolean("division_like").value_or(false) ? uniqueDivision :
                                                           uniqueArithmetic) += work;
      payloadTerms.push_back(llvm::json::Object(term));
    }
    score.payloadExecution = llvm::json::Object{
        {"schema", 1}, {"version", "native-unique-register-payload-v22"},
        {"available", true}, {"used_by_scorer", false},
        {"units", "compiler-work-proxies-not-kernel-ns"},
        {"values", llvm::json::Object{{"unique_payload_arith_work", uniqueArithmetic},
                                      {"unique_payload_divrem_work", uniqueDivision}}},
        {"terms", std::move(payloadTerms)},
        {"limitations", "zero register bases removed; not final ISA/CSE, axis constancy, packing or dynamic execution counts"}};
    score.jointFeatures = buildJointFeatures(score);
    score.reductionPlan = analyzeReductions(materialized, actualOps);
    score.jointFeaturesV2 = buildReductionFeatures(score);
    llvm::json::Object values(*score.jointFeaturesV2.getObject("values"));
    values["memory_load_work"] = 0.0; values["memory_store_work"] = 0.0;
    bool available = score.jointFeaturesV2.getBoolean("available").value_or(false);
    llvm::json::Array accesses;
    ScopedMemory scoped{};
    bool scopesAvailable = true;
    for (const auto &term : memory) {
      MemoryPattern pattern = term.pattern;
      setFields(pattern, rootEncoding(memoryEncoding(term, plan)));
      auto work = candidateMemoryWork(pattern);
      available &= bool(work);
      llvm::json::Object row{{"operation", int64_t(term.operation)}, {"available", bool(work)}};
      unsigned scope = 4 * std::min(term.dynamicLoopDepth, 1u) + 2 * unsigned(term.underIf) + unsigned(!term.load);
      scopesAvailable &= term.scopeAvailable;
      row["scope_available"] = term.scopeAvailable;
      row["dynamic_loop_depth"] = int64_t(term.dynamicLoopDepth);
      row["under_if"] = term.underIf;
      row["scope"] = term.scopeAvailable ? scopedMemoryNames[scope] : "unknown";
      row["frequency"] = term.weight;
      row["load"] = term.load;
      if (work) {
        auto key = term.load ? "memory_load_work" : "memory_store_work";
        values[key] = *values.getNumber(key) + term.weight * work->work;
        row["work"] = work->work; row["instructions"] = work->instructions;
        row["vector_elements"] = int64_t(work->vectorElements);
        row["unique_lanes"] = int64_t(work->uniqueLanes);
        row["lane_stride_bytes"] = int64_t(work->laneStrideBytes);
        row["segments"] = int64_t(work->segments);
        row["segment_utilization"] = work->segmentUtilization;
        if (term.scopeAvailable) scoped[scope] += term.weight * work->work;
      }
      accesses.push_back(std::move(row));
    }
    score.candidateFeatures = llvm::json::Object{{"schema", 3}, {"version", candidateFeatureVersion},
        {"available", available}, {"values", std::move(values)}, {"memory_accesses", std::move(accesses)},
        {"memory_policy", "blocked-contiguous-lane-groups-worst-alignment-32byte-segments-v3"},
        {"units", "compiler-work-proxies-not-kernel-ns"}, {"active_scorer", bool(joint || ordinal)}};
    if (workload) {
      CandidateFeatures candidate{};
      const auto *v = score.candidateFeatures.getObject("values");
      for (unsigned i = 0; i < candidate.size(); ++i)
        candidate[i] = v->getNumber(candidateFeatureNames[i]).value_or(std::numeric_limits<double>::quiet_NaN());
      ContextFeatures expanded{};
      std::string reason = !available ? "unknown-candidate-features" : "unknown-memory-scope";
      bool known = available && scopesAvailable && buildContextFeatures(candidate, scoped, *workload, expanded, reason);
      llvm::json::Object partition, features;
      if (scopesAvailable) for (unsigned i = 0; i < scoped.size(); ++i) partition[scopedMemoryNames[i]] = scoped[i];
      auto names = contextFeatureNames();
      if (known) for (unsigned i = 0; i < expanded.size(); ++i) features[names[i]] = expanded[i];
      score.candidateContextFeatures = llvm::json::Object{{"version", contextFeatureVersion},
          {"available", known}, {"reason", reason}, {"memory_partition", std::move(partition)},
          {"values", std::move(features)}, {"used_by_scorer", false},
          {"scope_policy", "static-loop-weighted; dynamic-loop depth 0/1; if means structural control, not beta attribution"},
          {"units", "log-work and statistical interactions; not runtime execution counts or kernel duration"}};
    }
    if (joint) {
      score.jointActive = true;
      CandidateFeatures candidate{};
      CandidateSupport confidence;
      double rawPrediction = std::numeric_limits<double>::infinity();
      if (available) {
        auto *features = score.candidateFeatures.getObject("values");
        for (size_t j = 0; j < candidate.size(); ++j)
          candidate[j] = features->getNumber(candidateFeatureNames[j]).value_or(std::numeric_limits<double>::quiet_NaN());
        rawPrediction = predictCandidate(*joint, candidate);
        confidence = assessCandidate(*joint, candidate);
        if (confidence.accepted) score.jointTotal = rawPrediction;
      }
      if (!std::isfinite(score.jointTotal)) score.jointFailure = "support: " + confidence.reason;
      score.jointRanking = llvm::json::Object{{"schema", 3}, {"scorer", "native-candidate-v3"},
          {"units", "candidate-log-time-score"}, {"total", number(score.jointTotal)},
          {"model_sha256", joint->modelSHA}, {"deployment_sha256", deploymentSHA},
          {"policy", candidatePolicy}, {"feature_version", candidateFeatureVersion},
          {"raw_prediction", number(rawPrediction)},
          {"confidence", llvm::json::Object{{"accepted", confidence.accepted}, {"reason", confidence.reason},
              {"distance_squared", number(confidence.distanceSquared)},
              {"residual_squared", number(confidence.residualSquared)}, {"kind", "empirical-applicability-not-probability"}}},
          {"failure", score.jointFailure},
          {"legacy_total_role", "diagnostic-only-not-added"}};
    }
    if (ordinal) {
      score.jointActive = true;
      CandidateSupport confidence;
      confidence.reason = "unknown-current-layout-features";
      std::vector<double> features;
      if (workload && score.candidateContextFeatures.getBoolean("available").value_or(false)) {
        auto *values = score.candidateContextFeatures.getObject("values");
        for (const auto &name : contextFeatureNames()) features.push_back(*values->getNumber(name));
        bool known = true;
        if (ordinal->dimensions == 88) {
          std::vector<double> extra;
          known = currentAccessOrdinalFeatures(score.indexDAG, extra);
          if (known) features.insert(features.end(), extra.begin(), extra.end());
        }
        if (known) confidence = assessOrdinal(*ordinal, features, *workload, score.jointTotal);
        score.candidateContextFeatures["used_by_scorer"] = true;
      }
      if (!confidence.accepted) score.jointFailure = "support: "+confidence.reason;
      llvm::json::Object inputs;
      auto names = contextFeatureNames();
      if (ordinal->dimensions == 88) { auto extra = accessOrdinalFeatureNames(); names.insert(names.end(), extra.begin(), extra.end()); }
      if (features.size() == names.size()) for (unsigned i = 0; i < names.size(); ++i) inputs[names[i]] = features[i];
      score.jointRanking = llvm::json::Object{{"schema", 1}, {"scorer", "native-current-ordinal-v19"},
          {"units", "ordinal-score-not-kernel-duration"}, {"total", number(score.jointTotal)},
          {"model_id", ordinal->id}, {"model_sha256", ordinal->sha}, {"deployment_sha256", deploymentSHA},
          {"policy", ordinalPolicy}, {"input_features", std::move(inputs)},
          {"seed_reference_input", false}, {"access_projection_active", ordinal->dimensions == 88},
          {"confidence", llvm::json::Object{{"accepted", confidence.accepted}, {"reason", confidence.reason},
              {"distance_squared", number(confidence.distanceSquared)}, {"residual_squared", number(confidence.residualSquared)}}},
          {"failure", score.jointFailure}, {"legacy_total_role", "diagnostic-only-not-added"}};
    }
    if (typed) {
      score.jointActive = true;
      std::vector<double> base;
      std::string reason;
      CandidateSupport confidence;
      double raw = std::numeric_limits<double>::infinity();
      if (workload && typedCurrentFeatures(materialized, *workload, base, reason, score.typedFeatureEvidence))
        confidence = assessTyped(*typed, base, typedContext, typedAxis, workload->family, typedDtype, score.jointTotal, raw);
      else confidence.reason = reason.empty() ? "unknown-workload-context" : reason;
      if (!confidence.accepted) score.jointFailure = "support: " + confidence.reason;
      llvm::json::Array inputs, contextInputs, axisInputs;
      for (double x : base) inputs.push_back(x);
      for (double x : typedContext) contextInputs.push_back(x);
      for (double x : typedAxis) axisInputs.push_back(x);
      score.jointRanking = llvm::json::Object{{"schema", 1}, {"scorer", "native-current-typed-v37"},
          {"units", "ordinal-score-not-kernel-duration"}, {"total", number(score.jointTotal)},
          {"raw_prediction", number(raw)}, {"model_id", typed->id}, {"deployment_sha256", deploymentSHA},
          {"policy", typedPolicy}, {"base88", std::move(inputs)}, {"context24", std::move(contextInputs)},
          {"axis4", std::move(axisInputs)}, {"seed_reference_input", false},
          {"confidence", llvm::json::Object{{"accepted", confidence.accepted}, {"reason", confidence.reason},
              {"distance_squared", number(confidence.distanceSquared)}, {"residual_squared", number(confidence.residualSquared)}}},
          {"failure", score.jointFailure}, {"legacy_total_role", "diagnostic-only-not-added"}};
    }
    return score;
  }
};

bool typedCurrentFeatures(ModuleOp candidate, const CandidateWorkload &context, std::vector<double> &base, std::string &reason, llvm::json::Object &evidence) {
  // Every candidate is analyzed independently on its own normalized clone.
  OwningOpRef<ModuleOp> normalized = cast<ModuleOp>(candidate->clone());
  auto normalization = normalizeSemanticFeatures(*normalized);
  if (failed(verify(*normalized))) { reason = "semantic-clone-verifier"; return false; }
  LayoutModel current(*normalized);
  auto materialized = current.materialize(current.seed, reason);
  if (!materialized) return false;
  LabelTable labels;
  CostModel analyzer(current, nullptr, labels, context, true);
  Score facts = analyzer.evaluate(current.seed, *materialized);
  if (!facts.candidateFeatures.getBoolean("available").value_or(false) ||
      !facts.candidateContextFeatures.getBoolean("available").value_or(false)) { reason = "unknown-semantic-candidate-facts"; return false; }
  const auto *values = facts.candidateFeatures.getObject("values");
  const auto *unique = facts.payloadExecution.getObject("values");
  const auto *partition = facts.candidateContextFeatures.getObject("memory_partition");
  if (!values || !unique || !partition) { reason = "missing-semantic-facts"; return false; }
  CandidateFeatures candidateFacts{}; ScopedMemory memory{}; ContextFeatures expanded{};
  for (unsigned i=0; i<candidateFacts.size(); ++i) candidateFacts[i] = values->getNumber(candidateFeatureNames[i]).value_or(std::numeric_limits<double>::quiet_NaN());
  candidateFacts[2] = unique->getNumber("unique_payload_arith_work").value_or(std::numeric_limits<double>::quiet_NaN());
  candidateFacts[3] = unique->getNumber("unique_payload_divrem_work").value_or(std::numeric_limits<double>::quiet_NaN());
  for (unsigned i=0; i<memory.size(); ++i) memory[i] = partition->getNumber(scopedMemoryNames[i]).value_or(std::numeric_limits<double>::quiet_NaN());
  if (!buildContextFeatures(candidateFacts, memory, context, expanded, reason)) return false;
  base.assign(expanded.begin(), expanded.end());
  std::vector<double> access;
  const auto *graph = facts.indexDAG.getObject("access_graph_v2");
  if (!graph || !currentAccessOrdinalFeatures(*graph, access, true)) { reason = "unknown-access-v2-facts"; return false; }
  base.insert(base.end(), access.begin(), access.end());
  evidence = llvm::json::Object{{"normalization", std::move(normalization)}, {"score", scoreDetails(facts)},
      {"current_candidate_only", true}, {"analysis_clone_only", true}};
  return base.size() == 88;
}

// Read-only preselection proxies. No learned coefficients, seed deltas or
// ProgramCost; the final scorer still analyzes a complete materialized program.
class ProposalHeuristic {
  const LayoutModel &model;
  tt::ModuleAxisInfoAnalysis axes;
  DenseMap<std::pair<Operation *, Attribute>, std::pair<double, double>> memory;
  DenseMap<RankedTensorType, double> registers;
public:
  explicit ProposalHeuristic(const LayoutModel &m) : model(m), axes(m.mod) {}
  LayoutProposalMetrics evaluate(const Plan &plan) {
    LayoutProposalMetrics result; result.available = true;
    auto typeFor = [&](Value v, Attribute requested = {}) -> RankedTensorType {
      auto type = dyn_cast<RankedTensorType>(v.getType());
      if (!type) return {};
      auto it = model.ids.find(v);
      Attribute attr = requested ? requested : it == model.ids.end() ? type.getEncoding() : plan[it->second];
      if (!attr || !isa<ttg::DistributedEncodingTrait>(attr)) return {};
      return type.cloneWithEncoding(attr);
    };
    auto registerWords = [&](RankedTensorType type) -> double {
      if (!type) return 0;
      auto it = registers.find(type); if (it != registers.end()) return it->second;
      auto layout = ttg::toLinearLayout(type);
      auto unique = tt::actionRemoveBroadcastedRegs(layout).apply(layout);
      unsigned bits = isa<tt::PointerType>(type.getElementType()) ? 64 : tt::getBitwidth(type);
      double words = double(unique.getInDimSize(StringAttr::get(type.getContext(), "register"))) * ((bits + 31) / 32);
      registers[type] = words; return words;
    };
    auto conversion = [&](RankedTensorType src, RankedTensorType dst, double weight) {
      if (!src || !dst || src == dst) return;
      if (src.getShape() != dst.getShape()) { result.available = false; return; }
      if (mlir::cvtReordersRegisters(src, dst)) return;
      double words = weight * (registerWords(src) + registerWords(dst));
      if (mlir::cvtNeedsWarpShuffle(src, dst)) result.costs[2] += words;
      else {
        result.costs[3] += words;
        result.costs[4] += weight * !mlir::isCvtWarpSync(ttg::toLinearLayout(src), ttg::toLinearLayout(dst));
      }
    };
    for (const auto &v : model.values) result.costs[5] += registerWords(typeFor(v.value));
    for (const auto &use : model.uses) {
      Attribute attr = plan.requests[use.op][use.operand];
      if (attr) conversion(typeFor(model.values[use.value].value),
                           typeFor(model.values[use.value].value, attr), executionWeight(model.operations[use.op]));
    }
    for (unsigned oi = 0; oi < model.operations.size(); ++oi) {
      Operation *op = model.operations[oi]; double weight = executionWeight(op);
      if (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(op))
        conversion(typeFor(cvt.getSrc()), typeFor(cvt.getResult()), weight);
      Value value, address, mask, base;
      if (auto a = dyn_cast<tt::LoadOp>(op)) { value=a.getResult(); address=a.getPtr(); mask=a.getMask(); }
      else if (auto a = dyn_cast<tt::StoreOp>(op)) { value=a.getValue(); address=a.getPtr(); mask=a.getMask(); }
      else if (auto a = dyn_cast<hcu::BufferLoadOp>(op)) { value=a.getResult(); address=a.getOffsets(); mask=a.getMask(); base=a.getPtr(); }
      else if (auto a = dyn_cast<hcu::BufferStoreOp>(op)) { value=a.getValue(); address=a.getOffsets(); mask=a.getMask(); base=a.getPtr(); }
      if (value && isa<RankedTensorType>(value.getType())) {
        Attribute requested;
        if (!isa<OpResult>(value) || value.getDefiningOp() != op)
          for (unsigned port=0; port<op->getNumOperands(); ++port)
            if (op->getOperand(port)==value) { requested=plan.requests[oi][port]; break; }
        auto type=typeFor(value,requested);
        if (!type) { result.available=false; continue; }
        auto key=std::make_pair(op,type.getEncoding());
        auto it=memory.find(key);
        if (it==memory.end()) {
          auto facts=analyzeLayoutAccessHeuristic(value,address,mask,base,axes,type);
          std::pair<double,double> metrics{-1,-1};
          if (facts.getBoolean("available").value_or(false))
            metrics={facts.getNumber("work").value_or(0),facts.getNumber("instructions").value_or(0)};
          it=memory.insert({key,metrics}).first;
        }
        if (it->second.first < 0) result.available=false;
        else { result.costs[0]+=weight*it->second.first; result.costs[1]+=weight*it->second.second; }
      }
      if (auto reduce=dyn_cast<tt::ReduceOp>(op)) {
        for (unsigned port=0; port<reduce->getNumOperands(); ++port) {
          auto type=typeFor(reduce->getOperand(port),plan.requests[oi][port]);
          if (!type) { result.available=false; continue; }
          auto ll=ttg::toLinearLayout(type);
          unsigned laneSteps=0,warpSteps=0;
          for (const auto &item:ll.getBases()) for (const auto &basis:item.second) {
            if (basis[reduce.getAxis()]==0) continue;
            if (item.first.getValue()=="lane") ++laneSteps;
            if (item.first.getValue()=="warp") ++warpSteps;
          }
          result.costs[2]+=weight*laneSteps*registerWords(type);
          if (warpSteps) { result.costs[3]+=2*weight*registerWords(type); result.costs[4]+=weight; }
        }
      }
    }
    for (double value:result.costs) result.available &= std::isfinite(value) && value>=0;
    return result;
  }
};

std::string planKey(const Plan &plan) {
  std::string key;
  for (Attribute attr : plan) { key += printed(attr); key.push_back('\n'); }
  key += "--uses--\n";
  for (const auto &ports : plan.requests) {
    for (Attribute attr : ports) { key += printed(attr); key.push_back('|'); }
    key.push_back('\n');
  }
  return key;
}
std::string layoutFactsKey(const Score &score) {
  std::string key;
  llvm::raw_string_ostream stream(key);
  stream << llvm::json::Value(llvm::json::Object(score.layoutFacts));
  return key;
}
// getAsInteger accepts integral doubles; payload integer roles must retain
// their JSON integer type. All accepted values here are nonnegative.
std::optional<uint64_t> contextUnsigned(const llvm::json::Object &object, llvm::StringRef key) {
  const auto *value = object.get(key);
  return value ? value->getAsUINT64() : std::nullopt;
}
// Validate operator semantics independently of the Python launch adapter.
// No measured grid, case identifier or reference layout is accepted.
bool parseOperatorWorkload(const llvm::json::Object &doc, CandidateWorkload &out) {
  auto family = doc.getString("family");
  if (!family || *family == "mm" || *family == "addmm" || !workloadFamilyBit(family->str())) return false;
  auto *roles = doc.getObject("roles"), *values = doc.getObject("values"), *derived = doc.getObject("derived");
  if (!roles || !values || !derived || derived->size() != 4) return false;
  using Bindings = std::vector<std::pair<std::string, std::string>>;
  Bindings mapping;
  if (*family == "gemma_rms_norm")
    mapping = {{"rows","M"},{"columns","N"},{"tile_rows","BLOCK_M"},{"tile_columns","BLOCK_N"}};
  else if (*family == "moe_sum")
    mapping = {{"tokens","num_tokens"},{"hidden","hidden_size"},{"experts","topk"},
               {"tile_tokens","TOKENS"},{"tile_hidden","BLOCK_H"}};
  else if (*family == "apply_rotary_pos_emb")
    mapping = {{"tokens","seq_len"},{"q_heads","NUM_Q_HEADS"},{"k_heads","NUM_K_HEADS"},
               {"head_dim","HEAD_DIM"},{"padded_head_dim","PADDED_HEAD_DIM"},{"interleaved","ROTARY_INTERLEAVED"}};
  else if (*family == "skip_layer_norm")
    mapping = {{"rows",""},{"columns","N"},{"tile_columns","BLOCK_SIZE"}};
  else
    mapping = {{"rows","M"},{"width","H"},{"tile_rows","BLOCK_SIZE_M"},{"tile_width","BLOCK_SIZE_H"}};
  if (roles->size() != mapping.size() || values->size() != mapping.size()) return false;
  std::map<std::string, int64_t> v;
  for (const auto &[role, parameter] : mapping) {
    if (parameter.empty()) {
      auto *metadata = roles->getObject(role);
      if (!metadata || metadata->size() != 2 || metadata->getString("tensor") != "X" || contextUnsigned(*metadata,"axis") != 0)
        return false;
    } else if (roles->getString(role) != parameter) return false;
    if (role == "interleaved") {
      if (!values->getBoolean(role)) return false;
    } else {
      auto value = contextUnsigned(*values,role);
      if (!value || *value <= 0 || *value > INT32_MAX) return false;
      v[role] = *value;
    }
  }
  auto ceil = [](int64_t x, int64_t y) { return (x+y-1)/y; };
  auto padded = [](int64_t x) { return x > 0 && !(x & (x-1)); };
  int64_t gx = 1, gy = 1;
  if (*family == "gemma_rms_norm" || *family == "skip_layer_norm") {
    if (!padded(v["tile_columns"]) || v["tile_columns"] < v["columns"]) return false;
    gx = *family == "gemma_rms_norm" ? ceil(v["rows"],v["tile_rows"]) : v["rows"];
  } else if (*family == "moe_sum") {
    gx = ceil(v["hidden"],v["tile_hidden"]); gy = ceil(v["tokens"],v["tile_tokens"]);
  } else if (*family == "apply_rotary_pos_emb") {
    if (v["head_dim"] % 2 || !padded(v["padded_head_dim"]) || v["padded_head_dim"] < v["head_dim"]) return false;
    gx = v["tokens"];
  } else {
    gx = ceil(v["rows"],v["tile_rows"]); gy = ceil(v["width"],v["tile_width"]);
  }
  int64_t tiles = gx*gy;
  auto *grid = derived->getArray("grid");
  if (tiles > 9007199254740991LL || contextUnsigned(*derived,"loop_tiles") != 1 ||
      contextUnsigned(*derived,"output_tiles") != tiles || contextUnsigned(*derived,"bias_enabled") != 0 ||
      !grid || grid->size() != 3 || (*grid)[0].getAsUINT64() != gx ||
      (*grid)[1].getAsUINT64() != gy || (*grid)[2].getAsUINT64() != 1) return false;
  out = CandidateWorkload{family->str(), {1.0, double(tiles), 0.0}};
  return validWorkload(out);
}
bool typedLaunchContext(ModuleOp mod, const llvm::json::Object &doc, unsigned stages,
    std::vector<double> &context, std::vector<double> &axis, unsigned &dtype) {
  auto family = doc.getString("family");
  const auto *v = doc.getObject("values"), *d = doc.getObject("derived");
  if (!family || !v || !d || !stages) return false;
  auto get = [&](const char *key, double fallback = 0.) { return v->getNumber(key).value_or(fallback); };
  std::vector<double> a, t; unsigned column=1; double reduction=1;
  if (*family=="mm" || *family=="addmm") {
    a={get("M"),get("N"),get("K")}; t={get("BLOCK_M"),get("BLOCK_N"),get("BLOCK_K")}; reduction=a[2];
  } else if (*family=="gemma_rms_norm" || *family=="skip_layer_norm") {
    a={get("rows"),1,get("columns")};t={get("tile_rows",1),1,get("tile_columns")};column=2;reduction=a[2];
  } else if (*family=="moe_sum") {
    a={get("tokens"),get("hidden"),get("experts")};t={get("tile_tokens"),get("tile_hidden"),1};reduction=a[2];
  } else if (*family=="apply_rotary_pos_emb") {
    a={get("tokens"),get("q_heads")+get("k_heads"),get("head_dim")};t={1,a[1],get("padded_head_dim")};column=2;
  } else if (*family=="swiglu" || *family=="dswiglu") {
    a={get("rows"),get("width"),1};t={get("tile_rows"),get("tile_width"),1};
  } else return false;
  for(double x:a)if(!std::isfinite(x)||x<1)return false;
  for(double x:t)if(!std::isfinite(x)||x<1)return false;
  // Declared adapters use the first floating pointer as primary tensor input.
  // Ignore scalar controls and integer index pointers; never infer from a seed.
  Type input;
  for(auto fn:mod.getOps<tt::FuncOp>()) {
    for(Type type:fn.getFunctionType().getInputs()) {
      auto pointer=dyn_cast<tt::PointerType>(type);
      if(pointer && isa<FloatType>(pointer.getPointeeType())) {input=pointer.getPointeeType();break;}
    }
    if(input)break;
  }
  if(!input)return false;
  if(input.isF16())dtype=1;else if(input.isBF16())dtype=2;else if(input.isF32())dtype=4;else return false;
  auto nw=mod->getAttrOfType<IntegerAttr>("ttg.num-warps");if(!nw || nw.getInt()<1)return false;
  double size=1,padded=1,tile=1;
  for(unsigned i=0;i<3;++i){size*=a[i];padded*=std::ceil(a[i]/t[i])*t[i];tile*=t[i];}
  context=a;context.insert(context.end(),t.begin(),t.end());
  context.insert(context.end(),{d->getNumber("loop_tiles").value_or(0),d->getNumber("output_tiles").value_or(0),double(nw.getInt()),reduction,tile});
  for(double &x:context)x=std::log1p(x);
  context.insert(context.end(),{1-size/padded,std::log1p(double(stages)),double(dtype==2)});
  for(const char *f:{"mm","addmm","gemma_rms_norm","moe_sum","apply_rotary_pos_emb","skip_layer_norm","swiglu","dswiglu"})context.push_back(double(*family==f));
  context.insert(context.end(),{double(dtype==4),std::log1p(dtype==4?4.:2.)});
  axis={double(std::fmod(a[0],t[0])!=0),double(std::fmod(a[column],t[column])!=0),
    1-a[0]/(std::ceil(a[0]/t[0])*t[0]),1-a[column]/(std::ceil(a[column]/t[column])*t[column])};
  return context.size()==24;
}
} // namespace

// Preorder is identical to the resource/index diagnostics, and every record
// comes from this very module. Python never guesses cross-clone identities.
static llvm::json::Object exportCurrentLayoutSSA(
    ModuleOp module, const llvm::json::Object &resources) {
  DenseMap<Operation *, unsigned> operationIds;
  DenseMap<Value, unsigned> valueIds;
  DenseMap<Block *, unsigned> blockIds;
  SmallVector<Operation *> operations;
  SmallVector<Block *> blocks;
  auto value = [&](Value v) {
    if (!valueIds.count(v)) valueIds[v] = valueIds.size();
  };
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    operationIds[op] = operations.size(); operations.push_back(op);
    if (Block *block = op->getBlock()) {
      if (!blockIds.count(block)) {
        blockIds[block] = blocks.size(); blocks.push_back(block);
      }
      for (Value arg : block->getArguments()) value(arg);
    }
    for (Value result : op->getResults()) value(result);
  });
  llvm::json::Array operationRows, blockRows;
  for (Operation *op : operations) {
    llvm::json::Array operands, results, regions;
    for (Value v : op->getOperands()) operands.push_back(int64_t(valueIds.lookup(v)));
    for (Value v : op->getResults()) results.push_back(int64_t(valueIds.lookup(v)));
    unsigned index = 0;
    for (Region &region : op->getRegions()) {
      llvm::json::Array body;
      for (Block &block : region) {
        if (!blockIds.count(&block))
          return llvm::json::Object{{"available", false}, {"reason", "unobserved empty block"}};
        body.push_back(int64_t(blockIds.lookup(&block)));
      }
      regions.push_back(llvm::json::Object{{"region", int64_t(index++)}, {"blocks", std::move(body)}});
    }
    llvm::json::Object row{{"operation", int64_t(operationIds.lookup(op))},
        {"name", op->getName().getStringRef().str()}, {"operands", std::move(operands)},
        {"results", std::move(results)}, {"regions", std::move(regions)}};
    row["block"] = op->getBlock() ? llvm::json::Value(int64_t(blockIds.lookup(op->getBlock()))) : llvm::json::Value(nullptr);
    operationRows.push_back(std::move(row));
  }
  for (Block *block : blocks) {
    llvm::json::Array arguments, body;
    for (Value v : block->getArguments()) arguments.push_back(int64_t(valueIds.lookup(v)));
    for (Operation &op : *block) body.push_back(int64_t(operationIds.lookup(&op)));
    Operation *parent = block->getParentOp(); unsigned regionIndex = 0;
    for (Region &region : parent->getRegions()) {
      if (&region == block->getParent()) break;
      ++regionIndex;
    }
    blockRows.push_back(llvm::json::Object{{"block", int64_t(blockIds.lookup(block))},
        {"arguments", std::move(arguments)}, {"operations", std::move(body)},
        {"parent_operation", int64_t(operationIds.lookup(parent))}, {"parent_region", int64_t(regionIndex)}});
  }
  const auto *values = resources.getArray("values");
  if (!values || values->size() != valueIds.size())
    return llvm::json::Object{{"available", false}, {"reason", "resource Value cardinality differs"}};
  llvm::json::Array valueRows;
  for (const auto &row : *values) valueRows.push_back(row);
  // Export the actual payload rank, not the expanded parent rank of a slice.
  // Matrix columns and AxisInfo axes therefore share one coordinate system.
  tt::ModuleAxisInfoAnalysis axes(module);
  llvm::json::Array coordinates;
  for (Operation *op : operations) {
    Value data, address;
    bool load = false;
    if (auto access = dyn_cast<tt::LoadOp>(op)) {
      data = access.getResult(); address = access.getPtr(); load = true;
    } else if (auto access = dyn_cast<tt::StoreOp>(op)) {
      data = access.getValue(); address = access.getPtr();
    } else continue;
    llvm::json::Object row{{"operation", int64_t(operationIds.lookup(op))},
        {"load", load}, {"data_value", int64_t(valueIds.lookup(data))},
        {"address_value", int64_t(valueIds.lookup(address))}, {"available", true}};
    if (auto type = dyn_cast<RankedTensorType>(data.getType())) {
      row["kind"] = "tensor";
      const auto *info = axes.getAxisInfo(address);
      if (!type.getEncoding() || !isa<ttg::DistributedEncodingTrait>(type.getEncoding()) ||
          !info || info->getContiguity().size() != unsigned(type.getRank())) {
        row["available"] = false; row["reason"] = "missing actual-rank layout or AxisInfo";
      } else {
        auto layout = ttg::toLinearLayout(type);
        llvm::json::Array inputs, outputs, shape, contiguity;
        for (int64_t dim : type.getShape()) shape.push_back(dim);
        for (int64_t n : info->getContiguity()) contiguity.push_back(n);
        for (auto name : layout.getOutDimNames()) outputs.push_back(name.getValue().str());
        for (const auto &[name, bases] : layout.getBases()) {
          llvm::json::Array vectors;
          for (const auto &basis : bases) {
            llvm::json::Array vector;
            for (int32_t n : basis) vector.push_back(int64_t(n));
            vectors.push_back(std::move(vector));
          }
          inputs.push_back(llvm::json::Object{{"dimension", name.getValue().str()},
              {"size", int64_t(layout.getInDimSize(name))}, {"bases", std::move(vectors)}});
        }
        row["mapping"] = llvm::json::Object{{"inputs", std::move(inputs)}, {"outputs", std::move(outputs)}};
        row["shape"] = std::move(shape); row["contiguity"] = std::move(contiguity);
      }
    } else row["kind"] = "scalar";
    coordinates.push_back(std::move(row));
  }
  return llvm::json::Object{{"schema", "native-ssa-region-graph-v199"}, {"available", true},
      {"operations", std::move(operationRows)}, {"blocks", std::move(blockRows)}, {"values", std::move(valueRows)},
      {"coordinate_mappings", std::move(coordinates)}, {"coordinate_axis_scope", "actual-payload-rank"},
      {"id_scope", "one-normalized-materialized-module"}, {"ids_are_inference_features", false},
      {"native_associations_checked", true}, {"exported_from_facts_clone", true}};
}

static llvm::json::Object analyzeCurrentLayoutFactsImpl(ModuleOp candidate,
    unsigned numStages, bool diagnostics, llvm::StringRef executionContext,
    bool includeSSA, bool includeResourceContract = false) {
  OwningOpRef<ModuleOp> normalized = cast<ModuleOp>(candidate->clone());
  auto normalization = normalizeSemanticFeatures(*normalized);
  if (failed(verify(*normalized)))
    return llvm::json::Object{{"feature_version", layoutFactsVersion},
        {"pipeline_stage", layoutTuningStage}, {"complete", false},
        {"issues", llvm::json::Array{"normalized analysis clone failed verification"}},
        {"values", llvm::json::Object{}}, {"feature_names", llvm::json::Array{}},
        {"semantic_normalization", std::move(normalization)}};
  auto facts = analyzeLayoutFacts(*normalized, numStages, diagnostics, executionContext);
  if (includeResourceContract)
    facts["resource_contract"] = analyzeLayoutResourceContract(*normalized);
  if (includeSSA) {
    if (const auto *resources = facts.getObject("resources"))
      facts["ssa_graph"] = exportCurrentLayoutSSA(*normalized, *resources);
    else
      facts["ssa_graph"] = llvm::json::Object{{"available", false}, {"reason", "missing diagnostic resources"}};
  }
  facts["semantic_normalization"] = std::move(normalization);
  return facts;
}

llvm::json::Object analyzeCurrentLayoutFacts(ModuleOp candidate,
    unsigned numStages, bool diagnostics, llvm::StringRef executionContext) {
  return analyzeCurrentLayoutFactsImpl(candidate, numStages, diagnostics, executionContext, false);
}

llvm::json::Object analyzeCurrentLayoutSSAFacts(ModuleOp candidate,
    unsigned numStages, llvm::StringRef executionContext) {
  return analyzeCurrentLayoutFactsImpl(candidate, numStages, true, executionContext, true);
}

llvm::json::Object analyzeCurrentLayoutResourceContractFacts(ModuleOp candidate,
    unsigned numStages, llvm::StringRef executionContext, bool includeSSA) {
  return analyzeCurrentLayoutFactsImpl(candidate, numStages, true, executionContext,
                                       includeSSA, true);
}

// A layout-independent signature of the logical program. Conversion nodes are
// semantic identities here; their actual cost remains in the scoring graph.
// Preserve shapes, element types, scalar attrs, SSA, regions and block ABI.
static std::string earlyLogicalFingerprint(ModuleOp module) {
  std::string text; llvm::raw_string_ostream out(text); DenseMap<Value,unsigned> ids;
  auto logical = [&](Value v) {
    while (auto cvt=v.getDefiningOp<ttg::ConvertLayoutOp>()) v=cvt.getSrc();
    if (!ids.count(v)) ids[v]=ids.size(); return ids.lookup(v);
  };
  auto type = [&](Type t) {
    if (auto tensor=dyn_cast<RankedTensorType>(t)) t=RankedTensorType::get(tensor.getShape(),tensor.getElementType());
    t.print(out);
  };
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<ttg::ConvertLayoutOp>(op)) return;
    out << op->getName().getStringRef() << "{";
    for (auto attr : op->getAttrs()) {
      if (attr.getName().getValue() == "function_type" ||
          mlir::LLVM::HCU::isProvenMatrixWarpSplit(op, attr))
        continue;
      out << attr.getName() << "=";
      Attribute value=attr.getValue();
      if (auto dense=dyn_cast<DenseElementsAttr>(value))
        if (auto tensor=dyn_cast<RankedTensorType>(dense.getType()))
          value=dense.reshape(RankedTensorType::get(tensor.getShape(),tensor.getElementType()));
      value.print(out); out << ";";
    }
    out << "} inputs:";
    for (auto v : op->getOperands()) { out << logical(v) << ":"; type(v.getType()); out << ";"; }
    out << " outputs:";
    for (auto v : op->getResults()) { out << logical(v) << ":"; type(v.getType()); out << ";"; }
    for (auto &region : op->getRegions()) {
      out << " region:";
      for (auto &block : region) {
        out << " block:";
        for (auto v : block.getArguments()) { out << logical(v) << ":"; type(v.getType()); out << ";"; }
      }
    }
    out << "\n";
  });
  out.flush(); llvm::SHA256 hash;hash.update(text);return llvm::toHex(hash.final(),true);
}

static std::string earlyPhysicalFingerprint(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream, OpPrintingFlags().assumeVerified());
  stream.flush();
  llvm::SHA256 hash;
  hash.update(text);
  return llvm::toHex(hash.final(), true);
}

static LogicalResult projectEarlyLayouts(ModuleOp module,
                                         const LayoutAddressOptions &options,
                                         bool normalizeTleEncodings,
                                         std::string &reason) {
  ScopedDiagnosticHandler handler(module.getContext(), [&](Diagnostic &diag) {
    llvm::raw_string_ostream stream(reason);
    diag.print(stream);
    return success();
  });
  PassManager pm(module.getContext());
  addEarlyLayoutScoreProjection(pm, options, normalizeTleEncodings);
  return pm.run(module);
}

static LogicalResult tuneEarlyAnalyticLayouts(ModuleOp mod, const LayoutTuningOptions &options,
                                              std::string *reportJSON) {
  using Clock=std::chrono::steady_clock;auto started=Clock::now();
  llvm::json::Object report{{"schema","early-analytic-search-v1"},{"available",false},
      {"active_scorer","early-analytic"},{"fallback_allowed",false},{"learned_model_used",false},
      {"program_cost_used",false},{"projection_calls",int64_t(0)},{"backend_lowering_calls",int64_t(0)},
      {"pipeline_stage",layoutTuningStage},{"time_unit","ns"},{"ranking_frozen_before_backend_validation",true}};
  if (options.analyticProjectLayouts && !options.analyticAddressOptions.hoistLoopOffsets)
    report["hoist_loop_offsets_after_buffer_conversion"] = false;
  if (options.analyticProjectLayouts && options.analyticAddressOptions.projectThreadLocality)
    report["thread_locality_before_address_projection"] = true;
  auto publish=[&]() {
    if (reportJSON) { reportJSON->clear();llvm::raw_string_ostream out(*reportJSON);out<<llvm::json::Value(llvm::json::Object(report));out.flush(); }
    if (!options.dumpPath.empty()) {
      std::error_code ec;llvm::raw_fd_ostream out(options.dumpPath,ec,llvm::sys::fs::OF_Text);
      if (ec) return failure();out<<llvm::json::Value(llvm::json::Object(report))<<"\n";
    }
    return success();
  };
  auto fail=[&](StringRef message) {
    report["available"]=false;report["ir_committed"]=false;
    report["failure"]=message.str();(void)publish();return failure();
  };
  const bool deferCalendar = options.algorithm == "unified-project";
  const bool unifiedAnalyticSearch = deferCalendar || options.algorithm == "unified-beam";
  if (unifiedAnalyticSearch && options.analyticProjectLayouts)
    report["scoring_projection"] = unifiedLayoutScoreProjectionVersion;
  if (options.mode!="search" || (options.algorithm!="beam" && !unifiedAnalyticSearch) || !options.maxTrials || options.maxTrials>4096 ||
      !options.maxCandidates || options.maxCandidates>32 || !options.beamWidth || options.beamWidth>32)
    return fail("early analytic search requires beam mode, 1..4096 total trials and 1..32 candidates/beam");
  if (!options.jointModelPath.empty() || !options.jointModelSHA256.empty() || !options.jointPolicy.empty() ||
      !options.pricePath.empty() || options.semanticFeatures || options.extendedAccessFeatures ||
      options.candidatePolicy!="legacy")
    return fail("early analytic search accepts structural legacy proposals and its own semantic profile");
  if (options.fixedProgramSHA256.size()!=64 || !llvm::all_of(options.fixedProgramSHA256,[](char c) {
        return (c>='0' && c<='9') || (c>='a' && c<='f'); })) return fail("fixed-program SHA256 required");
  if (failed(verify(mod))) return fail("invalid early module");
  std::string logicalSHA=earlyLogicalFingerprint(mod);
  report["fixed_program_sha256"]=options.fixedProgramSHA256;report["logical_program_sha256"]=logicalSHA;
  if (!options.tracePath.empty()) {
    if (auto ec=llvm::sys::fs::create_directories(options.tracePath)) return fail("cannot create analytic trace directory");
  }
  LayoutModel model(mod);std::string reason;unsigned trials=0,scoreCalls=0;double best=std::numeric_limits<double>::infinity();
  bool traceFailed=false;
  report["candidate_graph"]=model.dump();
  unsigned selectedTrial=0;llvm::json::Object bestScore;OwningOpRef<ModuleOp> bestModule;
  llvm::json::Array rows;
  rows.reserve(options.maxTrials);
  std::set<std::string> seen;
  std::map<std::string, unsigned> projectedScores;
  unsigned earlyRewrites = 0, reusedScores = 0;
  struct State { Plan plan; double time, demand; std::string key; unsigned trial; };
  std::vector<State> beam;
  EarlyLayoutScorer scorer(options.analyticProfile, options.analyticAllowAssumptions);
  if (unifiedAnalyticSearch && options.structuralBeamOnly)
    return fail("unified analytic search uses its own candidate projection");
  std::set<std::string> expanded;
  if (options.structuralBeamOnly && !scorer.serviceDemandEnabled())
    return fail("structural beam requires an enabled service-demand profile");
  auto evaluate=[&](const Plan &plan,unsigned parent,StringRef kind) {
    if (trials>=options.maxTrials) return;
    auto key=planKey(plan);if (!seen.insert(key).second) return;
    unsigned id=trials++;llvm::json::Object row{{"trial",int64_t(id)},{"parent",int64_t(parent)},
        {"move",kind.str()},{"ir_legal",false},{"model_supported",false},{"backend_compilable",nullptr}};
    // The unmodified warp branch is the comparator. Materializing a plan
    // folds and deduplicates conversions, even when no ownership changed.
    // Keep its original IR so that its score and compiled binary can both
    // be compared against the ordinary compiler at this exact boundary.
    auto candidate = (options.structuralBeamOnly || unifiedAnalyticSearch) && kind == "seed"
                         ? OwningOpRef<ModuleOp>(cast<ModuleOp>(mod->clone()))
                         : model.materialize(plan, reason);
    if (!candidate) { row["reason"]=reason;rows.push_back(std::move(row));return; }
    row["ir_legal"]=true;
    if (unifiedAnalyticSearch)
      row["materialized_input_sha256"] = earlyPhysicalFingerprint(*candidate);
    llvm::json::Array changes;
    for (unsigned i=0;i<plan.size();++i) if (plan[i]!=model.seed[i])
      changes.push_back(llvm::json::Object{{"value",int64_t(i)},{"encoding",printed(plan[i])}});
    row["layout_changes"]=std::move(changes);row["use_changes"]=model.dumpUseAssignment(plan,true);
    if (earlyLogicalFingerprint(*candidate)!=logicalSHA) {
      row["reason"]="candidate changed logical shapes, types, attributes or SSA";rows.push_back(std::move(row));return;
    }
    auto write = [&](ModuleOp module, StringRef prefix, StringRef field) {
      std::string file = prefix.str() + std::to_string(id) + ".ttgir";
      std::error_code ec;
      llvm::raw_fd_ostream out(options.tracePath + "/" + file, ec, llvm::sys::fs::OF_Text);
      if (ec) {
        row["trace_write_failure"] = ec.message();
        traceFailed = true;
        return;
      }
      module.print(out, OpPrintingFlags().enableDebugInfo());
      out << "\n";
      row[field] = file;
    };
    if (!options.tracePath.empty())
      write(*candidate, "candidate-", "ir_file");
    double serviceDemand = std::numeric_limits<double>::infinity();
    if (!unifiedAnalyticSearch && scorer.serviceDemandEnabled()) {
      auto demand = scorer.serviceDemand(*candidate, options.workloadContext,
          layoutTuningStage, options.analyticGrid,
          options.structuralMmacOptions ? &*options.structuralMmacOptions : nullptr);
      auto fingerprint = earlyPhysicalFingerprint(*candidate);
      row["structural_input_sha256"] = fingerprint;
      if (demand.getBoolean("available").value_or(false)) {
        if (auto price = demand.getNumber("service_demand_ns"))
          serviceDemand = *price;
        // The exploration objective uses only a priced aggregate. Keep an
        // unpriced candidate's identity for structural replay and pairing.
        if (options.structuralBeamOnly)
          if (auto *exposure = demand.getObject("wave_exposure"))
            if (auto price = exposure->getNumber("base_service_demand_ns"))
              serviceDemand = *price;
        demand["input_sha256"] = std::move(fingerprint);
      }
      row["structural_score"] = std::move(demand);
    }
    if (options.structuralBeamOnly) {
      row["reason"] = "resource calendar not requested for structural beam";
      const auto *demand = row.getObject("structural_score");
      const bool unresolvedAggregate = demand && demand->getBoolean("available").value_or(false) &&
          !demand->getBoolean("aggregate_execution_available").value_or(true);
      rows.push_back(std::move(row));
      if (std::isfinite(serviceDemand) || unresolvedAggregate)
        beam.push_back({plan, std::numeric_limits<double>::infinity(), serviceDemand, key, id});
      return;
    }
    OwningOpRef<ModuleOp> projection;
    ModuleOp scored = *candidate;
    std::string scoreKey;
    if (options.analyticProjectLayouts) {
      projection = cast<ModuleOp>(candidate->clone());
      std::string failureReason;
      ++earlyRewrites;
      if (failed(projectEarlyLayouts(*projection, options.analyticAddressOptions,
                                     unifiedAnalyticSearch, failureReason))) {
        row["reason"] = "pre-score TTGIR layout cleanup failed";
        row["layout_cleanup_diagnostic"] = std::move(failureReason);
        rows.push_back(std::move(row));
        return;
      }
      scoreKey = earlyPhysicalFingerprint(*projection);
      auto sourceSHA = earlyPhysicalFingerprint(*candidate);
      if (sourceSHA != scoreKey) {
        row["materialized_input_sha256"] = std::move(sourceSHA);
        scored = *projection;
      }
    }
    if (scorer.serviceDemandEnabled() || unifiedAnalyticSearch)
      row["scored_input_sha256"] = scoreKey.empty() ? earlyPhysicalFingerprint(scored) : scoreKey;
    llvm::json::Object score;
    auto previous = projectedScores.find(scoreKey);
    if (deferCalendar) {
      row["event_score_deferred"] = true;
    } else if (previous != projectedScores.end()) {
      score = llvm::json::Object(*rows[previous->second].getAsObject()->getObject("score"));
      row["reused_projection_score_from"] = int64_t(previous->second);
      ++reusedScores;
    } else {
      score = scorer.score(scored, options.workloadContext, layoutTuningStage,
                           options.analyticGrid);
      ++scoreCalls;
      if (!scoreKey.empty())
        projectedScores.emplace(std::move(scoreKey), id);
    }
    bool supported=score.getBoolean("score_available").value_or(false);
    double time=score.getNumber("predicted_kernel_time_ns").value_or(std::numeric_limits<double>::infinity());
    supported &= std::isfinite(time) && time>=0;
    row["model_supported"]=supported;
    if (!supported && !deferCalendar)
      row["reason"] = score.getString("failure").value_or("no finite complete score").str();
    if (!options.tracePath.empty() && scored.getOperation() != candidate->getOperation())
      write(scored, "scored-candidate-", "scored_ir_file");
    if (!unifiedAnalyticSearch && supported && time<best) {
      best=time;selectedTrial=id;bestScore=llvm::json::Object(score);bestModule=std::move(candidate);
    }
    row["score"] = std::move(score);
    rows.push_back(std::move(row));
    beam.push_back({plan,supported ? time : std::numeric_limits<double>::infinity(),serviceDemand,key,id});
  };
  auto rejectProposal=[&](unsigned parent,StringRef kind) {
    if (trials>=options.maxTrials) return;
    rows.push_back(llvm::json::Object{{"trial",int64_t(trials++)},{"parent",int64_t(parent)},
        {"move",kind.str()},{"ir_legal",false},{"model_supported",false},{"backend_compilable",nullptr},
        {"reason","structural proposal violates fixed interface or layout constraints"}});
  };
  evaluate(model.seed,0,"seed");
  // Whole-component SPT changes are structural proposals. They introduce no
  // mandatory per-use exchange and use the same global trial budget as beam.
  for (unsigned spt : {1u,2u,4u,8u,16u}) {
    if (trials>=options.maxTrials) break;
    auto proposed=model.proposeCoherentSPT(model.seed,spt);
    if (proposed) evaluate(*proposed,0,"coherent-spt");else rejectProposal(0,"coherent-spt");
  }
  auto trim=[&]() {
    // In unified mode visit the FIFO frontier in bounded batches. Missing
    // prices must not exclude parents from the search.
    if (unifiedAnalyticSearch) {
      beam.erase(std::remove_if(beam.begin(), beam.end(), [&](const State &state) {
        return expanded.count(state.key) != 0;
      }), beam.end());
      return;
    }
    std::stable_sort(beam.begin(),beam.end(),[](const State &a,const State &b) {
      if (a.time != b.time) return a.time < b.time;
      // The structural scenario orders parents only when neither has a
      // calibrated calendar estimate. Exact-score ties retain their order.
      if (!std::isfinite(a.time) && a.demand != b.demand) return a.demand < b.demand;
      return a.trial < b.trial;
    });
    if (beam.size()>options.beamWidth) beam.resize(options.beamWidth);
  };
  // Visit the first neighbor at several sites before spending a tight budget
  // on the later neighbors of one site. The domain itself is unchanged.
  struct Site {
    bool local;
    unsigned id;
    std::vector<std::vector<Attribute>> domains;
  };
  std::vector<Site> sites;
  for (size_t i=0;i<std::max(model.anchors.size(),model.boundaryOps.size());++i) {
    if (i<model.anchors.size()) sites.push_back({false,model.anchors[i],{}});
    if (i<model.boundaryOps.size()) sites.push_back({true,model.boundaryOps[i],{}});
  }
  trim();llvm::json::Array rounds;
  while (trials<options.maxTrials) {
    std::vector<State> parents;
    for (const auto &state : beam) {
      if (expanded.insert(state.key).second) parents.push_back(state);
      if (unifiedAnalyticSearch && parents.size() == options.beamWidth)
        break;
    }
    if (parents.empty()) break;

    llvm::json::Array parentTrials;
    for (const auto &state : parents) parentTrials.push_back(int64_t(state.trial));
    const unsigned firstTrial=trials;
    for (unsigned neighbor=1;neighbor<options.maxCandidates && trials<options.maxTrials;++neighbor) {
      for (auto &site : sites) {
        if (trials>=options.maxTrials) break;
        if (neighbor==1) {
          site.domains.clear();
          for (const auto &state : parents) {
            auto encoding=site.local ? model.localEncoding(state.plan,site.id) : state.plan[site.id];
            site.domains.push_back(candidates(encoding,options.maxCandidates));
          }
        }
        for (size_t p=0;p<parents.size() && trials<options.maxTrials;++p) {
          const auto &domain=site.domains[p];
          if (neighbor>=domain.size()) continue;
          const auto &state=parents[p];
          auto attr=domain[neighbor];
          auto proposed=site.local ? model.proposeLocal(state.plan,site.id,attr) : model.propose(state.plan,site.id,attr);
          StringRef kind=site.local ? "local-use" : "component";
          const unsigned trial=trials;
          if (proposed) evaluate(*proposed,state.trial,kind);else rejectProposal(state.trial,kind);
          if (trial==trials) continue;
          auto &row=*rows.back().getAsObject();
          row["expansion_round"]=int64_t(rounds.size()+1);
          row["target"]=int64_t(site.id);
          row["neighbor"]=int64_t(neighbor);
          row["proposed_encoding"]=printed(attr);
        }
      }
    }
    rounds.push_back(llvm::json::Object{{"parent_trials",std::move(parentTrials)},
        {"first_trial",int64_t(firstTrial)},{"trials_consumed",int64_t(trials-firstTrial)}});
    trim();
  }
  report["trials"]=std::move(rows);report["trials_consumed"]=int64_t(trials);
  report["trial_budget_includes_seed"]=true;report["trial_budget"]=int64_t(options.maxTrials);
  report["native_score_calls"]=int64_t(scoreCalls);report["selected_trial"]=int64_t(selectedTrial);
  if (options.analyticProjectLayouts) {
    report["early_layout_cleanup_calls"] = int64_t(earlyRewrites);
    report["reused_projection_scores"] = int64_t(reusedScores);
    report["committed_representation"] = "materialized-before-cleanup";
  }
  report["candidate_policy"]="structural coherent SPT then bounded component/use beam; no price or model admission filter";
  report["beam_traversal"]="neighbor-site-parent-round-robin-v1";
  report["beam_width"]=int64_t(options.beamWidth);
  report["site_domain_limit_including_parent"]=int64_t(options.maxCandidates);
  report["beam_rounds"]=std::move(rounds);
  report["elapsed_seconds"]=std::chrono::duration<double>(Clock::now()-started).count();
  if (traceFailed) return fail("cannot save a materialized analytic candidate; IR preserved");
  if (options.structuralBeamOnly) {
    report["beam_objective"] = "structural-service-demand";
    report["calendar_requested"] = false;
    report["ir_committed"] = false;
    return publish();
  }
  if (unifiedAnalyticSearch) {
    report["available"] = true;
    report["beam_objective"] = "deterministic-frontier";
    report["ir_committed"] = false;
    return publish();
  }
  if (!bestModule) return fail("no finite complete analytic candidate; no fallback");
  if (failed(verify(*bestModule)) || earlyLogicalFingerprint(*bestModule)!=logicalSHA) return fail("selected frozen candidate failed verification");
  report["available"]=true;report["selected_cost_ns"]=best;report["selected_score"]=std::move(bestScore);
  report["ir_committed"]=true;report["selection_status"]="finite-complete-candidate";
  if (failed(publish())) return fail("cannot write analytic search report; IR preserved");
  // Commit the frozen materialized clone. Guarded projected trials replay
  // its normal suffix and check the exact separately scored representation.
  mod.getBodyRegion().takeBody(bestModule->getBodyRegion());
  return success();
}

LogicalResult tuneLayouts(ModuleOp mod, const LayoutTuningOptions &options,
                          std::string *reportJSON) {
  if (options.scorer=="early-analytic") return tuneEarlyAnalyticLayouts(mod,options,reportJSON);
  using Clock = std::chrono::steady_clock;
  auto passStart = Clock::now();
  auto elapsed = [](Clock::time_point start) { return std::chrono::duration<double>(Clock::now()-start).count(); };
  double fullScoreSeconds=0, proposalSeconds=0;
  uint64_t fullScoreCalls=0, proposalCalls=0, poolGenerated=0, heuristicCalls=0;
  if (options.scorer != "model" && options.scorer != "program-cost")
    return mod.emitError("layout scorer must be selected by an independent model or program-cost pass");
  bool hasModelOption = !options.jointModelPath.empty() || !options.jointModelSHA256.empty() || !options.jointPolicy.empty();
  bool factsOnly = options.scorer == "model" &&
                   (options.mode == "analyze" || options.mode == "enumerate" ||
                    options.mode == "probe" || options.mode == "replay") && !hasModelOption;
  if (options.scorer == "program-cost" && hasModelOption)
    return mod.emitError("ProgramCost pass cannot load learned weights; select the independent layout-model-tuning pass");
  if (options.scorer == "model" && !options.pricePath.empty())
    return mod.emitError("model pass cannot read a price table or fall back to ProgramCost");
  if (options.scorer == "model" && options.semanticFeatures)
    return mod.emitError("model pass performs its own read-only semantic normalization");
  if (options.extendedAccessFeatures && !options.semanticFeatures)
    return mod.emitError("extended access features require read-only semantic analysis");
  OwningOpRef<ModuleOp> semanticClone;
  llvm::json::Object semanticNormalization;
  if (options.semanticFeatures) {
    if (options.mode != "analyze" || !options.jointModelPath.empty())
      return mod.emitError("semantic feature experiment requires analyze mode without deployed weights");
    semanticClone = cast<ModuleOp>(mod->clone());
    mod = *semanticClone;
    semanticNormalization = normalizeSemanticFeatures(mod);
    if (failed(verify(mod)))
      return mod.emitError("semantic feature analysis clone failed verification");
  }
  // Explicit pass input, never read from the environment or a seed artifact.
  // v10 exposes scoped interaction features; the active v3 scorer is unchanged.
  std::optional<llvm::json::Value> workloadContext;
  std::optional<CandidateWorkload> candidateWorkload;
  if (!options.workloadContext.empty() && options.scorer == "program-cost") {
    auto parsed = llvm::json::parse(options.workloadContext);
    if (!parsed) {
      llvm::consumeError(parsed.takeError());
      return mod.emitError("invalid layout workload context JSON");
    }
    auto *doc = parsed->getAsObject();
    if (!doc || doc->size() != 6 || doc->getString("origin") != "jit.bound_args")
      return mod.emitError("invalid layout workload context schema");
    if (doc->getString("schema") == "hcu-operator-launch-context-v1") {
      CandidateWorkload parsedWorkload;
      if (!parseOperatorWorkload(*doc, parsedWorkload))
        return mod.emitError("invalid operator layout workload context");
      candidateWorkload = parsedWorkload;
    } else {
      if (doc->getString("schema") != "hcu-matmul-launch-context-v1")
        return mod.emitError("invalid layout workload context schema");
      auto family = doc->getString("family");
      if (family != "mm" && family != "addmm")
        return mod.emitError("unsupported layout workload adapter");
      auto *roles = doc->getObject("roles"), *values = doc->getObject("values");
      auto *derived = doc->getObject("derived");
      bool addmm = family == "addmm";
      if (!roles || !values || !derived || roles->size() != (addmm ? 7 : 6) ||
          values->size() != roles->size() || derived->size() != 4)
        return mod.emitError("invalid layout workload context fields");
      int64_t dims[6];
      unsigned i = 0;
      for (llvm::StringRef role : {"M", "N", "K", "BLOCK_M", "BLOCK_N", "BLOCK_K"}) {
        auto value = contextUnsigned(*values,role);
        std::string parameter = addmm && role.starts_with("BLOCK_")
                                    ? "BLOCK_SIZE_" + role.take_back().str() : role.str();
        if (!value || *value <= 0 || *value > INT32_MAX || roles->getString(role) != parameter)
          return mod.emitError("invalid layout workload geometry/role");
        dims[i++] = *value;
      }
      auto beta = values->getNumber("beta");
      if (addmm && (!beta || !std::isfinite(*beta) ||
                    std::abs(*beta) > std::numeric_limits<float>::max() ||
                    double(float(*beta)) != *beta || roles->getString("beta") != "beta"))
        return mod.emitError("invalid layout workload beta");
      int64_t mt = (dims[0] + dims[3] - 1) / dims[3];
      int64_t nt = (dims[1] + dims[4] - 1) / dims[4];
      auto *grid = derived->getArray("grid");
      if (contextUnsigned(*derived,"loop_tiles") != (dims[2] + dims[5] - 1) / dims[5] ||
          contextUnsigned(*derived,"output_tiles") != mt * nt ||
          contextUnsigned(*derived,"bias_enabled") != int64_t(addmm && *beta != 0) ||
          !grid || grid->size() != 3 || (*grid)[0].getAsUINT64() != (addmm ? mt : mt * nt) ||
          (*grid)[1].getAsUINT64() != (addmm ? nt : 1) || (*grid)[2].getAsUINT64() != 1)
        return mod.emitError("inconsistent derived layout workload context");
      candidateWorkload = CandidateWorkload{family->str(),
          {double(*contextUnsigned(*derived,"loop_tiles")), double(*contextUnsigned(*derived,"output_tiles")),
           double(*contextUnsigned(*derived,"bias_enabled"))}};
    }
    workloadContext = std::move(*parsed);
  }
  if (options.mode != "analyze" && options.mode != "replay" && options.mode != "search" && options.mode != "enumerate" && options.mode != "probe")
    return mod.emitError("layout tuning mode must be analyze, replay, search, enumerate or probe");
  if (options.mode == "probe" && (options.scorer != "model" || hasModelOption ||
      options.tracePath.empty() || !options.maxTrials || options.maxTrials > 4096 || options.maxCandidates > 32))
    return mod.emitError("read-only probe requires model pass without weights, trace directory, 1..4096 trials and <=32 candidates");
  if (options.mode == "replay" && (options.scorer != "model" || hasModelOption ||
      !options.maxTrials || options.maxTrials > 4096 || options.maxCandidates > 32 ||
      options.replayTrial > options.maxTrials))
    return mod.emitError("probe replay requires model pass without weights, replay trial within 0..maxTrials, 1..4096 trials and <=32 candidates");
  if (options.mode == "enumerate" && (options.tracePath.empty() || options.maxTrials > 4096 ||
      !options.oracleSptCap || options.oracleSptCap > 16 || (options.oracleSptCap & (options.oracleSptCap - 1))))
    return mod.emitError("oracle requires trace directory, <=4096 trials and power-of-two SPT cap 1..16");
  if (options.mode == "enumerate" && (!options.jointModelPath.empty() || !options.jointModelSHA256.empty() || !options.jointPolicy.empty()))
    return mod.emitError("oracle enumeration must not be filtered by a learned cost/support model");
  if ((options.candidatePolicy != "legacy" && options.candidatePolicy != "balanced" && options.candidatePolicy != "balanced-coherent" && options.candidatePolicy != "cost-diverse") ||
      options.candidatePool < options.maxCandidates || options.candidatePool > 512)
    return mod.emitError("candidate policy must be legacy/balanced/balanced-coherent/cost-diverse, pool between subset budget and 512");
  if (options.candidatePolicy=="balanced-coherent" && (options.scorer!="model" || options.algorithm!="beam"))
    return mod.emitError("balanced-coherent requires the model beam pass");
  if (!options.maxCandidates || !options.beamWidth)
    return mod.emitError("layout tuning candidate and beam budgets must be positive");
  if (options.algorithm != "local" && options.algorithm != "beam" && options.algorithm != "dp")
    return mod.emitError("layout tuning algorithm must be local, beam or dp");
  if (!options.dpVariables || options.dpVariables > 8 || !options.dpStates)
    return mod.emitError("DP variables must be 1..8 and DP state budget positive");
  std::optional<LayoutLearnedModel> learned;
  if (options.scorer == "model" && !factsOnly) {
    if (options.jointModelPath.empty() || options.jointModelSHA256.size() != 64 ||
        options.jointPolicy != layoutLearnedPolicy)
      return mod.emitError("model pass requires a stage-bound generic-current-layout-v114 model, SHA256 and policy; older facts require retraining");
    auto buffer=llvm::MemoryBuffer::getFile(options.jointModelPath);
    if(!buffer)return mod.emitError("cannot read learned layout model");
    llvm::SHA256 sha;sha.update((*buffer)->getBuffer());
    if(llvm::toHex(sha.final(),true)!=options.jointModelSHA256)
      return mod.emitError("learned layout model SHA256 mismatch");
    auto document=llvm::json::parse((*buffer)->getBuffer());
    if(!document){llvm::consumeError(document.takeError());return mod.emitError("invalid learned layout model JSON");}
    LayoutLearnedModel parsed;std::string error;
    if(!readLayoutLearnedModel(*document,parsed,error))return mod.emitError(error);
    learned=std::move(parsed);
  }
  LayoutModel model(mod);
  std::optional<PriceTable> price;
  LabelTable labels;
  if (!options.pricePath.empty()) {
    auto doc = parseJsonFile(options.pricePath);
    if (!doc) return failure();
    if (!doc->getAsObject())
      return mod.emitError("layout tuning price table must be a JSON object");
    price = priceTableFromJson(*doc);
    labels = labelTableFromJson(*doc);
  }
  llvm::json::Object report{{"schema", 2}, {"pass", options.scorer == "model" ? "tritonhcugpu-layout-model-tuning" : "tritonhcugpu-layout-program-cost-tuning"},
                            {"mode", options.mode}, {"algorithm", options.algorithm}, {"model", model.dump()}};
  report["pipeline_stage"] = layoutTuningStage;
  report["scoring_contract"] = options.scorer;
  report["fallback_allowed"] = false;
  if (options.semanticFeatures)
    report["semantic_normalization"] = std::move(semanticNormalization);
  if (workloadContext) {
    report["workload_context"] = llvm::json::Object(*workloadContext->getAsObject());
    report["workload_context_used_by_scorer"] = false;
  }
  unsigned trials = 0, rejected = 0, changed = 0, coherentTrials = 0;
  std::string reason, firstRejection;
  Plan selected = model.seed;
  auto original = model.materialize(model.seed, reason);
  if (!original) return mod.emitError("layout seed replay failed: ") << reason;
  std::unique_ptr<CostModel> legacy;
  if (options.scorer == "program-cost")
    legacy=std::make_unique<CostModel>(model,price ? &*price : nullptr,labels,candidateWorkload,options.extendedAccessFeatures);
  auto evaluate = [&](const Plan &plan, ModuleOp candidate) {
    if (legacy) return legacy->evaluate(plan,candidate);
    auto scoreStart=Clock::now(); ++fullScoreCalls;
    Score score;score.modelOnly=true;score.jointActive=true;
    auto projection = options.projection;
    projection.numStages = options.numStages;
    score.layoutFacts=learned && learned->unified183 ?
        projectLayoutUnifiedFacts(candidate,projection) : projectLayoutFacts(candidate,projection);
    if(learned) {
      score.jointRanking=scoreLayoutFacts(*learned,score.layoutFacts,options.jointModelSHA256);
      score.jointTotal=score.jointRanking.getNumber("total").value_or(std::numeric_limits<double>::infinity());
      score.jointFailure=score.jointRanking.getString("failure").value_or("").str();
    } else {
      score.jointFailure="facts-only analysis; no model loaded or score claimed";
      score.jointRanking=llvm::json::Object{{"scorer","facts-only"},{"total",nullptr},
          {"failure",score.jointFailure},{"fallback_allowed",false}};
    }
    fullScoreSeconds+=elapsed(scoreStart);
    return score;
  };
  std::unique_ptr<ProposalHeuristic> proposalHeuristic;
  if (options.mode=="search" && options.candidatePolicy=="cost-diverse")
    proposalHeuristic=std::make_unique<ProposalHeuristic>(model);
  auto domainFor = [&](const Plan &plan, unsigned target, bool local) {
    Attribute like=local ? model.localEncoding(plan,target) : plan[target];
    if (options.candidatePolicy=="legacy") return candidates(like,options.maxCandidates);
    auto start=Clock::now(); ++proposalCalls;
    std::vector<Attribute> result{like};
    auto root=dyn_cast<ttg::BlockedEncodingAttr>(rootEncoding(like));
    if (!root) return result;
    BlockedLayoutChoice choice{{root.getSizePerThread().begin(),root.getSizePerThread().end()},
      {root.getThreadsPerWarp().begin(),root.getThreadsPerWarp().end()},
      {root.getWarpsPerCTA().begin(),root.getWarpsPerCTA().end()}, {root.getOrder().begin(),root.getOrder().end()}};
    auto pool=generateBlockedProposalPool(choice,options.candidatePool);
    poolGenerated+=pool.size();
    std::vector<Attribute> attrs;
    std::vector<LayoutProposalMetrics> metrics(pool.size());
    for (unsigned i=0;i<pool.size();++i) {
      const auto &c=pool[i];
      Attribute attr=replaceRoot(like,ttg::BlockedEncodingAttr::get(mod.getContext(),c.sizePerThread,c.threadsPerWarp,c.warpsPerCTA,c.order,root.getCTALayout()));
      attrs.push_back(attr);
      if (proposalHeuristic) {
        auto proposed=local ? model.proposeLocal(plan,target,attr) : model.propose(plan,target,attr);
        if (proposed) { metrics[i]=proposalHeuristic->evaluate(*proposed); ++heuristicCalls; }
      }
    }
    result.clear();
    for (unsigned i:selectBlockedProposals(pool,metrics,options.maxCandidates,bool(proposalHeuristic),target))
      result.push_back(attrs[i]);
    proposalSeconds+=elapsed(start); return result;
  };
  Score seedScore=evaluate(model.seed,*original),bestScore=seedScore;
  unsigned searchBudget=options.maxTrials;
  bool learnedActive=bool(learned);
  const char *finalScorer=learned ? layoutLearnedPolicy : factsOnly ? "facts-only" : "ProgramCost";
  report["active_scorer"]=finalScorer;
  report["model_active"]=bool(learned);
  report["workload_context_used_by_scorer"]=false;
  llvm::json::Array trialDetails;
  unsigned selectedTrial = 0;
  bool traceFailed = false;
  if (!options.tracePath.empty()) {
    if (auto ec = llvm::sys::fs::create_directories(options.tracePath))
      return mod.emitError("cannot create layout trace directory: ") << ec.message();
    std::error_code ec;
    llvm::raw_fd_ostream input(options.tracePath + "/pass-input.ttgir", ec, llvm::sys::fs::OF_Text);
    if (ec) return mod.emitError("cannot write layout pass input: ") << ec.message();
    mod.print(input, OpPrintingFlags().enableDebugInfo()); input << "\n";
  }
  auto record = [&](unsigned id, unsigned parent, unsigned anchor, Attribute requested,
                    StringRef status, StringRef diagnostic, const Plan *plan,
                    const Score *score, ModuleOp candidate, StringRef move = "component", int dpWindow = -1,
                    const std::vector<unsigned> *oracleAssignment = nullptr) {
    if (options.tracePath.empty()) return;
    llvm::json::Object row{{"id", int64_t(id)}, {"parent", int64_t(parent)},
                          {"status", status.str()}, {"reason", diagnostic.str()}, {"move_kind", move.str()}};
    if (dpWindow >= 0) row["dp_window"] = int64_t(dpWindow);
    if (oracleAssignment) {
      llvm::json::Array digits; for (unsigned digit : *oracleAssignment) digits.push_back(int64_t(digit));
      row["oracle_assignment"] = std::move(digits);
    }
    if (requested) {
      row["anchor"] = int64_t(anchor);
      row["requested_encoding"] = printed(requested);
    }
    if (score) row["score"] = scoreDetails(*score);
    if (plan) {
      llvm::json::Array changes;
      for (unsigned i = 0; i < plan->size(); ++i)
        if ((*plan)[i] != model.seed[i])
          changes.push_back(llvm::json::Object{{"value", int64_t(i)},
                                              {"encoding", printed((*plan)[i])}});
      row["changes"] = std::move(changes);
      row["use_changes"] = model.dumpUseAssignment(*plan, true);
    }
    if (candidate) {
      std::string file = "candidate-" + std::to_string(id) + ".ttgir";
      std::error_code ec;
      llvm::raw_fd_ostream out(options.tracePath + "/" + file, ec, llvm::sys::fs::OF_Text);
      if (ec) {
        mod.emitError("cannot write layout candidate: ") << ec.message(); traceFailed = true;
      } else {
        // Preserve original source/NameLocs. Dropping them makes reparsing
        // assign snapshot-file locations and can change the generated binary.
        candidate.print(out, OpPrintingFlags().enableDebugInfo()); out << "\n";
        row["ir_file"] = file;
      }
    }
    trialDetails.push_back(std::move(row));
  };
  record(0, 0, 0, {}, "seed", "", &model.seed, &seedScore, *original, "seed");
  if (options.mode == "probe" || options.mode == "replay") {
    // Unranked one-hop diagnostics reuse exactly the production primitives.
    // Stratify local-use targets by IR operation kind so a small budget does
    // not sample only the first loads. This ordering is never a model input
    // and does not alter local/beam/DP search behavior or their candidate set.
    struct Target { bool local; unsigned id; std::vector<Attribute> domain; };
    std::vector<Target> components, locals, targets;
    std::map<std::string, std::vector<unsigned>> groups;
    for (unsigned anchor : model.anchors)
      components.push_back({false, anchor, candidates(model.seed[anchor], options.maxCandidates)});
    for (unsigned oi : model.boundaryOps)
      groups[model.operations[oi]->getName().getStringRef().str()].push_back(oi);
    size_t longest = 0;
    for (const auto &g : groups) longest = std::max(longest, g.second.size());
    for (size_t j = 0; j < longest; ++j)
      for (const auto &g : groups) if (j < g.second.size()) {
        unsigned oi = g.second[j];
        locals.push_back({true, oi, candidates(model.localEncoding(model.seed, oi), options.maxCandidates)});
      }
    for (size_t j = 0; j < std::max(components.size(), locals.size()); ++j) {
      if (j < components.size()) targets.push_back(std::move(components[j]));
      if (j < locals.size()) targets.push_back(std::move(locals[j]));
    }
    struct ProbeMove { size_t targetIndex; Attribute attr; Plan plan; unsigned trial; };
    std::vector<ProbeMove> oneHopMoves;
    std::set<std::string> seen{planKey(model.seed)};
    std::set<std::string> seenFacts{layoutFactsKey(seedScore)};
    unsigned considered = 0, duplicates = 0, verified = 0;
    unsigned twoHopConsidered = 0, twoHopVerified = 0, duplicateFacts = 0;
    bool replayFound = options.mode == "replay" && options.replayTrial == 0;
    uint64_t availableMoves = 0;
    for (const auto &target : targets) availableMoves += target.domain.size() - 1;
    // Preserve at least the original 32-trial diagnostic breadth.  With a
    // larger frozen budget, admit up to 64 one-hop programs before forming
    // combinations.  The later half reaches size-per-thread and lane-split
    // neighbors that were systematically absent when workloads exposed many
    // component/per-use targets.  Ordering depends only on the IR/domain;
    // neither model scores nor timing labels can affect admission.
    unsigned oneHopLimit = std::min(options.maxTrials, 64u);
    for (unsigned neighbor = 1; neighbor < options.maxCandidates &&
         trials < oneHopLimit && !replayFound; ++neighbor)
      for (size_t targetIndex = 0; targetIndex < targets.size(); ++targetIndex) {
        if (trials >= oneHopLimit || replayFound) break;
        const auto &target = targets[targetIndex];
        if (neighbor >= target.domain.size()) continue;
        ++considered;
        auto attr = target.domain[neighbor];
        StringRef kind = target.local ? "probe-local-use-boundary" : "probe-component";
        reason.clear();
        std::optional<Plan> proposed;
        {
          ScopedDiagnosticHandler handler(mod.getContext(), [&](Diagnostic &diag) {
            llvm::raw_string_ostream os(reason); diag.print(os); return success();
          });
          proposed = target.local ? model.proposeLocal(model.seed, target.id, attr)
                                  : model.propose(model.seed, target.id, attr);
        }
        if (!proposed) {
          ++trials; ++rejected;
          record(trials, 0, target.id, attr, "constraint-rejected", "fixed interface or constraint conflict",
                 nullptr, nullptr, {}, kind);
          continue;
        }
        if (!seen.insert(planKey(*proposed)).second) { ++duplicates; continue; }
        ++trials;
        auto clone = model.materialize(*proposed, reason);
        if (!clone) {
          ++rejected;
          record(trials, 0, target.id, attr, "verifier-rejected", reason, &*proposed, nullptr, {}, kind);
          continue;
        }
        auto facts = evaluate(*proposed, *clone);
        seenFacts.insert(layoutFactsKey(facts));
        ++verified;
        record(trials, 0, target.id, attr, "verified", "unranked facts, including explicit coverage gaps",
               &*proposed, &facts, *clone, kind);
        oneHopMoves.push_back({targetIndex, attr, *proposed, trials});
        if (options.mode == "replay" && trials == options.replayTrial) {
          selected = *proposed;
          bestScore = facts;
          selectedTrial = trials;
          replayFound = true;
        }
      }
    // Deterministic cyclic pairing avoids model/price/timing selection while
    // covering combinations across component and per-use targets.  Plan-key
    // deduplication makes equivalent move orders aliases rather than samples.
    for (size_t gap = 1; gap < oneHopMoves.size() &&
         trials < options.maxTrials && !replayFound; ++gap)
      for (size_t i = 0; i < oneHopMoves.size(); ++i) {
        if (trials >= options.maxTrials || replayFound) break;
        size_t j = (i + gap) % oneHopMoves.size();
        if (i >= j || oneHopMoves[i].targetIndex == oneHopMoves[j].targetIndex) continue;
        ++twoHopConsidered;
        const auto &first = oneHopMoves[i];
        const auto &second = oneHopMoves[j];
        const auto &target = targets[second.targetIndex];
        reason.clear();
        std::optional<Plan> proposed;
        {
          ScopedDiagnosticHandler handler(mod.getContext(), [&](Diagnostic &diag) {
            llvm::raw_string_ostream os(reason); diag.print(os); return success();
          });
          proposed = target.local ? model.proposeLocal(first.plan, target.id, second.attr)
                                  : model.propose(first.plan, target.id, second.attr);
        }
        if (!proposed) {
          ++trials; ++rejected;
          record(trials, first.trial, target.id, second.attr, "constraint-rejected",
                 "fixed interface or two-hop constraint conflict", nullptr, nullptr, {}, "probe-two-hop");
          continue;
        }
        if (!seen.insert(planKey(*proposed)).second) { ++duplicates; continue; }
        ++trials;
        auto clone = model.materialize(*proposed, reason);
        if (!clone) {
          ++rejected;
          record(trials, first.trial, target.id, second.attr, "verifier-rejected", reason,
                 &*proposed, nullptr, {}, "probe-two-hop");
          continue;
        }
        auto facts = evaluate(*proposed, *clone);
        // The learned pass can distinguish candidates only through this
        // complete current-layout fact vector.  Continue enumerating pairs
        // when a different plan projects to facts already represented by the
        // seed or a one-hop candidate; spending a trial on it would add no
        // scoring state and would hide later, distinguishable combinations.
        if (!seenFacts.insert(layoutFactsKey(facts)).second) {
          ++duplicateFacts;
          continue;
        }
        ++verified; ++twoHopVerified;
        record(trials, first.trial, target.id, second.attr, "verified",
               "unranked two-hop facts, including explicit coverage gaps",
               &*proposed, &facts, *clone, "probe-two-hop");
        if (options.mode == "replay" && trials == options.replayTrial) {
          selected = *proposed;
          bestScore = facts;
          selectedTrial = trials;
          replayFound = true;
        }
      }
    report["probe"] = llvm::json::Object{{"version", "stratified-two-hop-fact-dedup-v4"},
        {"available_move_proposals", int64_t(availableMoves)}, {"considered", int64_t(considered)},
        {"duplicate_plans", int64_t(duplicates)}, {"verified_nonseed", int64_t(verified)},
        {"one_hop_trial_budget", int64_t(oneHopLimit)},
        {"verified_one_hop", int64_t(oneHopMoves.size())},
        {"two_hop_considered", int64_t(twoHopConsidered)},
        {"verified_two_hop", int64_t(twoHopVerified)},
        {"duplicate_two_hop_facts", int64_t(duplicateFacts)},
        {"unique_fact_vectors", int64_t(seenFacts.size())},
        {"one_hop_complete", uint64_t(considered) == availableMoves},
        {"global_domain_complete", false}, {"score_filters_candidates", false},
        {"model_weights_loaded", false}, {"commits_layout", options.mode == "replay"},
        {"scope", "up to 64 stratified one-hop programs followed by bounded fact-deduplicated two-hop component/per-use combinations; CTA partition/tile/launch/MMA/shared and unsupported interfaces fixed"}};
    if (options.mode == "replay" && selectedTrial != options.replayTrial)
      return mod.emitError("requested probe replay trial was not a verified candidate: ") << options.replayTrial;
  }
  if (options.mode == "enumerate") {
    uint64_t product = 1;
    bool complete = true, overflow = false, countUnknown = false;
    std::vector<std::vector<Attribute>> domains;
    llvm::json::Array descriptions;
    for (unsigned anchor : model.anchors) {
      auto root = cast<ttg::BlockedEncodingAttr>(rootEncoding(model.seed[anchor]));
      BlockedLayoutChoice seed{{root.getSizePerThread().begin(), root.getSizePerThread().end()},
          {root.getThreadsPerWarp().begin(), root.getThreadsPerWarp().end()},
          {root.getWarpsPerCTA().begin(), root.getWarpsPerCTA().end()}, {root.getOrder().begin(), root.getOrder().end()}};
      auto domain = enumerateBlockedDomain(seed, options.oracleSptCap, uint64_t(options.maxTrials) + 1);
      if (!domain.count) {
        complete = false; countUnknown = true;
      } else if (product > std::numeric_limits<uint64_t>::max() / domain.count) {
        complete = false; overflow = true;
      } else if (!overflow) product *= domain.count;
      complete &= domain.complete;
      std::vector<Attribute> labels;
      llvm::json::Array encodings;
      for (const auto &choice : domain.choices) {
        auto blocked = ttg::BlockedEncodingAttr::get(mod.getContext(), choice.sizePerThread, choice.threadsPerWarp,
            choice.warpsPerCTA, choice.order, root.getCTALayout());
        Attribute full = replaceRoot(model.seed[anchor], blocked);
        labels.push_back(full); encodings.push_back(printed(full));
      }
      descriptions.push_back(llvm::json::Object{{"anchor", int64_t(anchor)}, {"rank", int64_t(seed.order.size())},
          {"count", int64_t(domain.count)}, {"seed", printed(model.seed[anchor])}, {"encodings", std::move(encodings)},
          {"domain_status", domain.reason}});
      domains.push_back(std::move(labels));
    }
    complete &= !overflow && product <= uint64_t(options.maxTrials) + 1;
    if (complete) {
      // Every Cartesian assignment is accounted for, including conflicts and
      // verifier failures. No price/support/non-finite-cost filtering or top-K.
      for (uint64_t ordinal = 1; ordinal < product; ++ordinal) {
        std::vector<unsigned> digits(domains.size(), 0);
        uint64_t remaining = ordinal;
        for (size_t j = domains.size(); j-- > 0;) { digits[j] = remaining % domains[j].size(); remaining /= domains[j].size(); }
        std::optional<Plan> proposed = model.seed;
        reason.clear();
        {
          ScopedDiagnosticHandler handler(mod.getContext(), [&](Diagnostic &diag) {
            llvm::raw_string_ostream os(reason); diag.print(os); return success();
          });
          for (size_t j = 0; j < domains.size() && proposed; ++j)
            proposed = model.propose(*proposed, model.anchors[j], domains[j][digits[j]]);
        }
        ++trials;
        if (!proposed) {
          ++rejected;
          record(trials, 0, 0, {}, "constraint-rejected", reason.empty() ? "component product conflicts with fixed interface" : reason,
                 nullptr, nullptr, {}, "exhaustive-component-product", -1, &digits);
          continue;
        }
        reason.clear();
        auto clone = model.materialize(*proposed, reason);
        if (!clone) {
          ++rejected;
          record(trials, 0, 0, {}, "verifier-rejected", reason, &*proposed, nullptr, {}, "exhaustive-component-product", -1, &digits);
          continue;
        }
        auto score = evaluate(*proposed, *clone);
        record(trials, 0, 0, {}, "verified", "oracle cost is diagnostic only", &*proposed, &score,
               *clone, "exhaustive-component-product", -1, &digits);
      }
    }
    report["oracle"] = llvm::json::Object{{"schema", 1}, {"version", "bounded-component-product-v1"},
        {"complete", complete}, {"domain_product", countUnknown || overflow || product > uint64_t(std::numeric_limits<int64_t>::max()) ? llvm::json::Value(nullptr) : llvm::json::Value(int64_t(product))},
        {"assignments_accounted", int64_t(trials + 1)}, {"count_overflow", overflow}, {"count_unavailable", countUnknown},
        {"reason", complete ? "all assignments emitted or definitively constraint/verifier rejected" : "domain exceeds budget or unsupported; no partial optimum claim"},
        {"spt_cap", int64_t(options.oracleSptCap)}, {"domains", std::move(descriptions)},
        {"scope", "native constraint-feasible component blocked/slice Cartesian product; use-boundary modifiers, MMA/shared, CTA partition, tile and launch config fixed; seed union"},
        {"cost_filters_domain", false}, {"device_measurements_in_pass", false}, {"global_hardware_optimum_claim", false}};
  }
  if (options.mode == "search" && (options.algorithm == "beam" || options.algorithm == "local")) {
    struct State { Plan plan; Score score; std::string key; unsigned trial; };
    std::vector<State> beam{{model.seed, seedScore, planKey(model.seed), 0}};
    std::set<std::string> seen{beam.front().key};
    std::set<std::string> expanded;
    if (learned && options.algorithm=="beam" && options.candidatePolicy=="balanced-coherent") {
      for (unsigned spt:{1u,2u,4u,8u,16u}) {
        if (trials>=searchBudget) break;
        reason.clear();
        std::optional<Plan> proposed;
        {
          ScopedDiagnosticHandler handler(mod.getContext(),[&](Diagnostic &diag) {
            llvm::raw_string_ostream os(reason);diag.print(os);return success();
          });
          proposed=model.proposeCoherentSPT(model.seed,spt);
        }
        if (!proposed) {
          ++trials;++coherentTrials;++rejected;
          record(trials,0,0,{},"constraint-rejected","coherent SPT conflicts with a fixed/rank interface",nullptr,nullptr,{},"coherent-blocked-spt");
          continue;
        }
        auto key=planKey(*proposed);if (!seen.insert(key).second) continue;
        ++trials;++coherentTrials;
        auto clone=model.materialize(*proposed,reason);
        if (!clone) {
          ++rejected;record(trials,0,0,{},"verifier-rejected",reason,&*proposed,nullptr,{},"coherent-blocked-spt");continue;
        }
        auto score=evaluate(*proposed,*clone);
        if (!std::isfinite(score.ranking())) {
          ++rejected;record(trials,0,0,{},"cost-unknown",score.rankingFailure(),&*proposed,&score,{},"coherent-blocked-spt");continue;
        }
        record(trials,0,0,{},"verified","",&*proposed,&score,*clone,"coherent-blocked-spt");
        if (score.ranking()+1e-9<bestScore.ranking()) {
          bestScore=score;selected=*proposed;selectedTrial=trials;
        }
        beam.push_back({std::move(*proposed),std::move(score),std::move(key),trials});
      }
      std::stable_sort(beam.begin(),beam.end(),[](const State &a,const State &b) {
        return a.score.ranking()<b.score.ranking() || (a.score.ranking()==b.score.ranking() && a.key<b.key);
      });
      if (beam.size()>options.beamWidth) beam.resize(options.beamWidth);
    }
    while (trials < searchBudget) {
      bool progressed = false;
      std::vector<State> next = beam;
      for (const State &state : beam) {
        if (!expanded.insert(state.key).second) continue;
        progressed = true;
        struct Move { bool local; unsigned anchor; Attribute attr; };
        std::vector<Move> componentMoves, localMoves, moves;
        for (unsigned anchor : model.anchors)
          for (Attribute attr : domainFor(state.plan,anchor,false))
            if (attr != state.plan[anchor]) componentMoves.push_back({false, anchor, attr});
        // Round-robin over operations so a small budget reaches multiple use
        // boundaries rather than exhausting all neighbors of one load first.
        std::vector<std::vector<Attribute>> localDomains;
        for (unsigned oi : model.boundaryOps)
          localDomains.push_back(domainFor(state.plan,oi,true));
        for (unsigned neighbor = 1; neighbor < options.maxCandidates; ++neighbor)
          for (unsigned i = 0; i < localDomains.size(); ++i)
            if (neighbor < localDomains[i].size())
              localMoves.push_back({true, model.boundaryOps[i], localDomains[i][neighbor]});
        for (unsigned i = 0; i < std::max(componentMoves.size(), localMoves.size()); ++i) {
          if (i < componentMoves.size()) moves.push_back(componentMoves[i]);
          if (i < localMoves.size()) moves.push_back(localMoves[i]);
        }
        for (const Move &move : moves) {
            unsigned anchor = move.anchor;
            Attribute attr = move.attr;
            StringRef kind = move.local ? "local-use-boundary" : "component";
            if (trials >= searchBudget) break;
            reason.clear();
            std::optional<Plan> proposed;
            {
              ScopedDiagnosticHandler handler(mod.getContext(), [&](Diagnostic &diag) {
                llvm::raw_string_ostream os(reason); diag.print(os); return success();
              });
              proposed = move.local ? model.proposeLocal(state.plan, anchor, attr)
                                    : model.propose(state.plan, anchor, attr);
            }
            if (!proposed) {
              ++trials; ++rejected;
              if (firstRejection.empty()) firstRejection = reason.empty() ? "constraint conflict or fixed interface" : reason;
              record(trials, state.trial, anchor, attr, "constraint-rejected",
                     reason.empty() ? "constraint conflict or fixed interface" : reason, nullptr, nullptr, {}, kind);
              continue;
            }
            auto key = planKey(*proposed);
            if (!seen.insert(key).second) continue;
            ++trials;
            reason.clear();
            auto clone = model.materialize(*proposed, reason);
            if (!clone) {
              ++rejected;
              if (firstRejection.empty()) firstRejection = reason;
              record(trials, state.trial, anchor, attr, "verifier-rejected", reason, &*proposed, nullptr, {}, kind);
              continue;
            }
            auto score = evaluate(*proposed, *clone);
            if (!std::isfinite(score.ranking())) {
              ++rejected;
              record(trials, state.trial, anchor, attr, "cost-unknown", learnedActive ? score.rankingFailure() : "non-finite estimate", &*proposed, &score, {}, kind);
              continue;
            }
            record(trials, state.trial, anchor, attr, "verified", "", &*proposed, &score, *clone, kind);
            if (score.ranking() + 1e-9 < bestScore.ranking()) {
              bestScore = score; selected = *proposed; selectedTrial = trials;
            }
            next.push_back({std::move(*proposed), std::move(score), std::move(key), trials});
        }
        if (trials >= searchBudget) break;
      }
      std::stable_sort(next.begin(), next.end(), [](const State &a, const State &b) {
        return a.score.ranking() < b.score.ranking() || (a.score.ranking() == b.score.ranking() && a.key < b.key);
      });
      unsigned width = options.algorithm == "local" ? 1u : options.beamWidth;
      if (next.size() > width) next.resize(width);
      beam = std::move(next);
      if (!progressed) break;
    }
  }
  if (options.mode == "search" && options.algorithm == "dp") {
    // DP solves a bounded local *projection*. Probe complete verified programs
    // to learn unary/pair interactions, including actual hidden converts.
    // Shared fanout >=3 and global resource effects need not be pairwise;
    // every proposal is therefore reranked by the SAME complete ProgramCost.
    std::vector<unsigned> poolOps;
    std::vector<std::vector<Attribute>> poolDomains;
    for (unsigned oi : model.boundaryOps) {
      std::vector<Attribute> domain{model.localEncoding(model.seed, oi)};
      for (Attribute attr : domainFor(model.seed,oi,true))
        if (attr != domain.front() && model.proposeLocal(model.seed, oi, attr)) domain.push_back(attr);
      if (domain.size() < 2) continue;
      poolOps.push_back(oi); poolDomains.push_back(std::move(domain));
    }
    unsigned topK = std::min(16u, options.beamWidth);
    DenseMap<Operation *, unsigned> poolIds;
    for (unsigned i = 0; i < poolOps.size(); ++i) poolIds[model.operations[poolOps[i]]] = i;
    std::vector<std::set<unsigned>> neighbors(poolOps.size());
    for (unsigned i = 0; i < poolOps.size(); ++i) {
      Operation *op = model.operations[poolOps[i]];
      auto connect = [&](Operation *other) {
        auto found = poolIds.find(other);
        if (found == poolIds.end() || found->second == i || other->getBlock() != op->getBlock()) return;
        neighbors[i].insert(found->second); neighbors[found->second].insert(i);
      };
      for (Value input : op->getOperands()) if (encoding(input)) {
        connect(input.getDefiningOp());
        for (Operation *user : input.getUsers()) connect(user);
      }
    }
    std::vector<LayoutWindowVariable> schedulingVariables;
    llvm::json::Array poolRows;
    for (unsigned i = 0; i < poolOps.size(); ++i) {
      schedulingVariables.push_back({unsigned(poolDomains[i].size()), {neighbors[i].begin(), neighbors[i].end()}});
      llvm::json::Array encodings, adjacent;
      for (Attribute attr : poolDomains[i]) encodings.push_back(printed(attr));
      for (unsigned j : neighbors[i]) adjacent.push_back(int64_t(j));
      poolRows.push_back(llvm::json::Object{{"variable", int64_t(i)}, {"model_operation", int64_t(poolOps[i])},
          {"encodings", std::move(encodings)}, {"neighbors", std::move(adjacent)}});
    }
    // If the starting layout is outside learned support, probe ordinary
    // candidates until a finite working assignment is found. No fake zero
    // score, seed-control exception, or legacy/learned score mixing.
    if (learnedActive && !std::isfinite(bestScore.ranking())) {
      for (unsigned i = 0; i < poolOps.size() && !std::isfinite(bestScore.ranking()); ++i) {
        for (unsigned a = 1; a < poolDomains[i].size() && trials < searchBudget; ++a) {
          auto proposed = model.proposeLocal(model.seed, poolOps[i], poolDomains[i][a]);
          if (!proposed) continue;
          ++trials;
          auto clone = model.materialize(*proposed, reason);
          if (!clone) {
            ++rejected;
            record(trials, 0, 0, {}, "verifier-rejected", reason, &*proposed, nullptr, {}, "dp-support-bootstrap");
            continue;
          }
          auto score = evaluate(*proposed, *clone);
          bool accepted = std::isfinite(score.ranking());
          if (!accepted) ++rejected;
          record(trials, 0, 0, {}, accepted ? "verified" : "cost-unknown", score.rankingFailure(),
                 &*proposed, &score, accepted ? *clone : ModuleOp{}, "dp-support-bootstrap");
          if (accepted) { bestScore = score; selected = *proposed; selectedTrial = trials; break; }
        }
      }
    }
    unsigned bootstrapTrials = trials;
    auto schedule = scheduleLayoutWindows(schedulingVariables, options.dpVariables, topK,
        std::isfinite(bestScore.ranking()) ? searchBudget - trials : 0);
    if (!schedule.valid) return mod.emitError("invalid native DP window schedule: ") << schedule.reason;
    llvm::json::Array scheduledRows, windowReports;
    for (const auto &window : schedule.windows) {
      llvm::json::Array vars, ranks;
      for (unsigned v : window.variables) vars.push_back(int64_t(v));
      for (unsigned r : window.candidateRanks) ranks.push_back(int64_t(r));
      scheduledRows.push_back(llvm::json::Object{{"variables", std::move(vars)}, {"candidate_ranks", std::move(ranks)},
          {"reserved_trials", int64_t(window.reservedTrials)}});
    }
    std::map<std::string, std::pair<double, unsigned>> cache;
    cache[planKey(model.seed)] = {seedScore.ranking(), 0};
    cache[planKey(selected)] = {bestScore.ranking(), selectedTrial};
    unsigned transitions = 0;
    for (unsigned wi = 0; wi < schedule.windows.size(); ++wi) {
      if (!std::isfinite(bestScore.ranking()) || transitions >= options.dpStates) break;
      const Plan basePlan = selected;
      const double baseScore = bestScore.ranking();
      const unsigned baseTrial = selectedTrial;
      const auto &window = schedule.windows[wi];
      std::vector<unsigned> variables;
      std::vector<std::vector<Attribute>> domains;
      for (unsigned i = 0; i < window.variables.size(); ++i) {
        unsigned v = window.variables[i];
        variables.push_back(poolOps[v]);
        domains.push_back({model.localEncoding(basePlan, poolOps[v]), poolDomains[v][window.candidateRanks[i]]});
      }
      llvm::json::Object projection{{"schema", 1}, {"kind", "complete-program-unary-pair-projection"},
        {"window", int64_t(wi)}, {"trial_begin", int64_t(trials)},
        {"base_trial", int64_t(baseTrial)}, {"base_policy", "current-best-complete-candidate-v3"},
        {"final_scorer", finalScorer}, {"global_optimum_claim", false}, {"domain_cap", 2},
        {"shared_conversion_policy", "actual definitions in complete score; higher-order sharing may be absent from pair projection"},
        {"resource_index_policy", "complete candidate features retained; zero new weights until calibrated"}};
      llvm::json::Array probeRows;
      auto compose = [&](const std::vector<unsigned> &labels) -> std::optional<Plan> {
        Plan plan = basePlan;
        for (unsigned i = 0; i < labels.size(); ++i) {
          if (labels[i] == 0) continue;
          auto next = model.proposeLocal(plan, variables[i], domains[i][labels[i]]);
          if (!next) return {};
          plan = std::move(*next);
        }
        return plan;
      };
      auto probeImpl = [&](const std::vector<unsigned> &labels, StringRef kind) {
        auto proposed = compose(labels);
        auto key = proposed ? planKey(*proposed) : std::string{};
        auto found = cache.find(key);
        if (found != cache.end()) return found->second;
        if (trials >= searchBudget) {
          mod.emitError("native DP window exceeded reserved proposal budget"); traceFailed = true;
          return std::make_pair(std::numeric_limits<double>::infinity(), 0u);
        }
        ++trials;
        std::string diagnostic;
        if (!proposed) {
          ++rejected;
          if (firstRejection.empty()) firstRejection = "DP local interface conflict";
          record(trials, baseTrial, 0, {}, "constraint-rejected", "DP local interface conflict", nullptr, nullptr, {}, kind, wi);
          return std::make_pair(std::numeric_limits<double>::infinity(), trials);
        }
        auto clone = model.materialize(*proposed, diagnostic);
        if (!clone) {
          ++rejected;
          if (firstRejection.empty()) firstRejection = diagnostic;
          record(trials, baseTrial, 0, {}, "verifier-rejected", diagnostic, &*proposed, nullptr, {}, kind, wi);
          cache[key] = {std::numeric_limits<double>::infinity(), trials};
        } else {
          auto score = evaluate(*proposed, *clone);
          if (!std::isfinite(score.ranking())) ++rejected;
          record(trials, baseTrial, 0, {}, std::isfinite(score.ranking()) ? "verified" : "cost-unknown",
                 score.rankingFailure(), &*proposed, &score, std::isfinite(score.ranking()) ? *clone : ModuleOp{}, kind, wi);
          cache[key] = {score.ranking(), trials};
          if (std::isfinite(score.ranking()) && score.ranking() + 1.e-9 < bestScore.ranking()) {
            bestScore = score; selected = *proposed; selectedTrial = trials;
          }
        }
        return cache.at(key);
      };
      auto probe = [&](const std::vector<unsigned> &labels, StringRef kind) {
        auto actual = probeImpl(labels, kind);
        llvm::json::Array assignment;
        for (unsigned label : labels) assignment.push_back(int64_t(label));
        probeRows.push_back(llvm::json::Object{{"labels", std::move(assignment)}, {"move_kind", kind.str()},
            {"trial", int64_t(actual.second)}, {"complete_score", number(actual.first)}});
        return actual;
      };
      LayoutFactorProblem problem;
      problem.factors.push_back({{}, {baseScore}});
      std::vector<std::vector<double>> unary;
      std::vector<unsigned> labels(variables.size(), 0);
      llvm::json::Array variableRows, factorRows;
      for (unsigned i = 0; i < variables.size(); ++i) {
        problem.domains.push_back(domains[i].size());
        std::vector<double> costs(domains[i].size(), 0), full(domains[i].size(), baseScore);
        for (unsigned label = 1; label < domains[i].size(); ++label) {
          labels[i] = label; full[label] = probe(labels, "dp-unary-probe").first; labels[i] = 0;
          costs[label] = full[label] - baseScore;
        }
        unary.push_back(std::move(full));
        problem.factors.push_back({{i}, std::move(costs)});
        llvm::json::Array encodings;
        for (Attribute attr : domains[i]) encodings.push_back(printed(attr));
        variableRows.push_back(llvm::json::Object{{"variable", int64_t(i)}, {"model_operation", int64_t(variables[i])},
            {"pool_variable", int64_t(window.variables[i])}, {"candidate_rank", int64_t(window.candidateRanks[i])},
            {"encodings", std::move(encodings)}});
      }
      for (unsigned i = 0; i < variables.size(); ++i) for (unsigned j = i + 1; j < variables.size(); ++j) {
        std::vector<double> interaction(domains[i].size() * domains[j].size(), 0);
        for (unsigned a = 1; a < domains[i].size(); ++a) for (unsigned b = 1; b < domains[j].size(); ++b) {
          labels[i] = a; labels[j] = b;
          double full = probe(labels, "dp-pair-probe").first;
          labels[i] = labels[j] = 0;
          interaction[a * domains[j].size() + b] = std::isfinite(full) && std::isfinite(unary[i][a]) && std::isfinite(unary[j][b]) ?
              full - unary[i][a] - unary[j][b] + baseScore : std::numeric_limits<double>::infinity();
        }
        problem.factors.push_back({{i, j}, std::move(interaction)});
      }
      for (const auto &factor : problem.factors) {
        llvm::json::Array scope, table;
        for (unsigned var : factor.variables) scope.push_back(int64_t(var));
        for (double cost : factor.costs) table.push_back(number(cost));
        factorRows.push_back(llvm::json::Object{{"variables", std::move(scope)}, {"costs", std::move(table)}});
      }
      unsigned remainingStates = options.dpStates - transitions;
      auto dp = solveLayoutFactors(problem, topK, remainingStates);
      transitions += dp.transitions;
      projection["status"] = dp.complete ? "complete-projection-full-rerank" : "projection-unavailable-best-verified-probe";
      projection["reason"] = dp.reason;
      projection["transitions"] = int64_t(dp.transitions);
      projection["holes"] = int64_t(dp.holes);
      projection["max_frontier"] = int64_t(dp.maxFrontier);
      projection["peak_states"] = int64_t(dp.peakStates);
      projection["state_budget"] = int64_t(remainingStates);
      projection["variables"] = std::move(variableRows);
      projection["factors"] = std::move(factorRows);
      llvm::json::Array reranked;
      for (const auto &candidate : dp.candidates) {
        auto actual = probe(candidate.labels, "dp-global-rerank");
        llvm::json::Array assignment;
        for (unsigned label : candidate.labels) assignment.push_back(int64_t(label));
        reranked.push_back(llvm::json::Object{{"labels", std::move(assignment)}, {"projected_score", candidate.cost},
            {"complete_score", number(actual.first)}, {"trial", int64_t(actual.second)}});
      }
      projection["reranked"] = std::move(reranked);
      projection["probes"] = std::move(probeRows);
      projection["proposal_budget"] = int64_t(searchBudget);
      projection["trial_end"] = int64_t(trials);
      windowReports.push_back(std::move(projection));
    }
    unsigned executed = windowReports.size();
    report["dp_projection"] = llvm::json::Object{{"schema", 3}, {"kind", "complete-program-window-projections"}, {"bootstrap_trials", int64_t(bootstrapTrials)},
        {"status", executed ? "windowed-projection-full-rerank" : "seed-only"},
        {"reason", !std::isfinite(bestScore.ranking()) ? "no supported complete candidate" : schedule.windows.empty() ? "no eligible window within proposal budget" : transitions >= options.dpStates ? "global DP transition budget exhausted" : "scheduled proposal reservations complete"},
        {"final_scorer", finalScorer}, {"global_optimum_claim", false},
        {"scheduling_policy", "least-visits-then-native-ssa-adjacency-v1"}, {"domain_policy", "current-best-plus-rotating-alternative-v3"},
        {"max_window_variables", int64_t(options.dpVariables)}, {"domain_cap", 2}, {"top_k", int64_t(topK)},
        {"proposal_budget", int64_t(searchBudget)}, {"reserved_trials", int64_t(schedule.reservedTrials)},
        {"transition_budget", int64_t(options.dpStates)}, {"transitions", int64_t(transitions)},
        {"eligible_variables", std::move(poolRows)}, {"schedule", std::move(scheduledRows)}, {"windows", std::move(windowReports)}};
  }
  if (traceFailed) return failure();
  for (unsigned i = 0; i < selected.size(); ++i) changed += selected[i] != model.seed[i];
  reason.clear();
  auto final = model.materialize(selected, reason);
  if (!final) return mod.emitError("selected layout plan failed verification: ") << reason;
  auto committedScore = evaluate(selected, *final);
  if (std::abs(committedScore.ranking() - bestScore.ranking()) > 1.e-6 ||
      committedScore.conversions != bestScore.conversions ||
      llvm::json::Value(llvm::json::Object(committedScore.resources)) !=
          llvm::json::Value(llvm::json::Object(bestScore.resources)) ||
      llvm::json::Value(llvm::json::Object(committedScore.indexDAG)) !=
          llvm::json::Value(llvm::json::Object(bestScore.indexDAG)) ||
      llvm::json::Value(scoreDetails(committedScore)) != llvm::json::Value(scoreDetails(bestScore)))
    return mod.emitError("selected conversion plan differs from evaluated candidate");
  report["candidate_domain"] = llvm::json::Object{
      {"policy",options.candidatePolicy}, {"pool_cap",int64_t(options.candidatePool)},
      {"subset_cap",int64_t(options.maxCandidates)}, {"calls",int64_t(proposalCalls)},
      {"raw_proposals",int64_t(poolGenerated)}, {"heuristic_calls",int64_t(heuristicCalls)},
      {"coherent_spt_trials",int64_t(coherentTrials)},
      {"coherent_spt_policy","model beam only; legal whole-component products; same full scorer and global trial budget"},
      {"heuristic", "Pareto priority of current complete-plan memory/conversion/reduction/register proxies; no scalar weights"},
      {"full_domain_enumerated",false}, {"final_scorer_unchanged",true}};
  report["compile_timing"] = llvm::json::Object{
      {"schema","native-layout-pass-timing-v186"}, {"unit","seconds"},
      {"pass_until_report_seconds",elapsed(passStart)}, {"full_score_seconds",fullScoreSeconds},
      {"proposal_selection_seconds",proposalSeconds}, {"full_score_calls",int64_t(fullScoreCalls)},
      {"kernel_runtime_included",false}};
  report["trials"] = int64_t(trials);
  report["rejected"] = int64_t(rejected);
  report["changed_values"] = int64_t(changed);
  report["budget_exhausted"] = trials >= options.maxTrials && options.mode == "search";
  report["first_rejection"] = firstRejection;
  report["seed_cost"] = number(seedScore.ranking());
  report["selected_cost"] = number(bestScore.ranking());
  report["seed_score"] = scoreDetails(seedScore);
  report["selected_score"] = scoreDetails(bestScore);
  report["selected_trial"] = int64_t(selectedTrial);
  report["selection_status"] = factsOnly ? "facts-only-no-ranking" :
      std::isfinite(bestScore.ranking()) ? "finite-complete-candidate" :
      options.scorer == "model" ? "coverage-failure-no-fallback" : "no-supported-candidate-original-preserved";
  if (!options.tracePath.empty()) {
    llvm::json::Object trace{{"schema", 2}, {"selected_trial", int64_t(selectedTrial)},
                             {"trials", std::move(trialDetails)}};
    std::error_code ec;
    llvm::raw_fd_ostream out(options.tracePath + "/trials.json", ec, llvm::sys::fs::OF_Text);
    if (ec) return mod.emitError("cannot write layout trial trace: ") << ec.message();
    out << llvm::json::Value(std::move(trace)) << "\n";
  }
  llvm::json::Object provenance;
  for (const auto &kv : bestScore.sources) provenance[kv.first] = int64_t(kv.second);
  report["cost_sources"] = std::move(provenance);
  if (legacy) report["memory_context"] = legacy->dumpMemoryContext(selected);
  llvm::json::Array assignments;
  for (unsigned i = 0; i < selected.size(); ++i)
    assignments.push_back(llvm::json::Object{{"value", int64_t(i)}, {"encoding", printed(selected[i])}});
  report["assignment"] = std::move(assignments);
  report["use_assignment"] = model.dumpUseAssignment(selected);
  report["changed_uses"] = int64_t(model.dumpUseAssignment(selected, true).size());
  if (reportJSON) {
    llvm::raw_string_ostream out(*reportJSON);
    out << llvm::json::Value(llvm::json::Object(report));
    out.flush();
  }
  if (!options.dumpPath.empty()) {
    std::error_code ec;
    llvm::raw_fd_ostream out(options.dumpPath, ec, llvm::sys::fs::OF_Text);
    if (ec) return mod.emitError("cannot write layout tuning report: ") << ec.message();
    out << llvm::json::Value(std::move(report)) << "\n";
  }
  if (options.scorer == "model" && !factsOnly && !std::isfinite(bestScore.ranking()))
    return mod.emitError("model pass could not score a complete candidate; coverage failure, no ProgramCost fallback: ") << bestScore.rankingFailure();
  // Commit only after verification, score consistency and diagnostic I/O.
  if ((options.mode == "search" || options.mode == "replay") && selected != model.seed &&
      (!learnedActive || std::isfinite(bestScore.ranking()))) mod.getBodyRegion().takeBody(final->getBodyRegion());
  llvm::errs() << "[layout-tuning] mode=" << options.mode << " values=" << selected.size()
               << " trials=" << trials << " rejected=" << rejected << " changed=" << changed << "\n";
  return success();
}
} // namespace layoutdp
