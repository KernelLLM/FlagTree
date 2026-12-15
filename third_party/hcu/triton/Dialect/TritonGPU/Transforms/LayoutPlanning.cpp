#include "triton/Dialect/TritonGPU/Transforms/LayoutPlanning.h"
#include "TritonHCUGPUTransforms/LDSBypass.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Analysis/Utility.h"
#include "LayoutPlanningSnapshot.h"
#include "llvm/Support/Process.h"
#include <atomic>
#include <array>
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <functional>
#include <numeric>
#include <mutex>
#include <optional>
#include <tuple>

namespace mlir::triton::gpu {
namespace {
using Object = llvm::json::Object;
using Array = llvm::json::Array;

std::string printAttribute(Attribute attr) {
  std::string text;
  llvm::raw_string_ostream out(text);
  attr.print(out);
  return text;
}

// Native-owned semantic evidence for offline correspondence. This is read-only
// analysis, not a new optimization pass or a second source of operator rules.
// Bound diagnostic text without dropping the identity of large attributes.
Object operationAttributesJSON(Operation *op) {
  Object out;
  for (NamedAttribute attribute : op->getAttrs()) {
    StringRef name = attribute.getName().getValue();
    if (name.starts_with("hcu.layout.")) continue;
    std::string text = printAttribute(attribute.getValue());
    if (text.size() <= 4096) {
      out[name] = text;
    } else {
      llvm::SHA256 hash; hash.update(text);
      auto bytes = hash.final();
      out[name] = Object{{"text_sha256", llvm::toHex(ArrayRef<uint8_t>(bytes), true)},
                         {"text_bytes", static_cast<int64_t>(text.size())}};
    }
  }
  return out;
}

std::string encodingKind(Attribute encoding) {
  if (isa<BlockedEncodingAttr>(encoding)) return "blocked";
  if (isa<LinearEncodingAttr>(encoding)) return "linear";
  if (isa<SliceEncodingAttr>(encoding)) return "slice";
  if (isa<DotOperandEncodingAttr>(encoding)) return "dot_operand";
  if (isa<MmaEncodingTrait>(encoding)) return "mma";
  return "other_distributed";
}

Object layoutGeometryJSON(Attribute encoding) {
  Object result;
  auto numbers = [](ArrayRef<unsigned> values) {
    Array out; for (unsigned value : values) out.push_back(int64_t(value)); return out;
  };
  if (auto blocked = dyn_cast<BlockedEncodingAttr>(encoding)) {
    result["size_per_thread"] = numbers(blocked.getSizePerThread());
    result["threads_per_warp"] = numbers(blocked.getThreadsPerWarp());
    result["warps_per_cta"] = numbers(blocked.getWarpsPerCTA());
    result["order"] = numbers(blocked.getOrder());
  } else if (auto mma = dyn_cast<AMDMfmaEncodingAttr>(encoding)) {
    result["warps_per_cta"] = numbers(mma.getWarpsPerCTA());
    result["instruction_shape"] = numbers(mma.getInstrShape());
  }
  return result;
}

std::string printType(Type type) {
  std::string text;
  llvm::raw_string_ostream out(text);
  type.print(out);
  return text;
}

Array originJSON(Location location, StringRef prefix = "hcu.layout.origin.") {
  Array result;
  SmallVector<std::string, 4> seen;
  std::function<void(Location)> visit = [&](Location loc) {
    if (auto named = dyn_cast<NameLoc>(loc)) {
      StringRef name = named.getName().getValue();
      if (name.consume_front(prefix) && !llvm::is_contained(seen, name.str())) {
        seen.push_back(name.str()); result.push_back(name.str());
      }
      visit(named.getChildLoc());
    } else if (auto fused = dyn_cast<FusedLoc>(loc)) {
      for (Location child : fused.getLocations()) visit(child);
    } else if (auto call = dyn_cast<CallSiteLoc>(loc)) {
      visit(call.getCallee()); visit(call.getCaller());
    }
  };
  visit(location);
  return result;
}

Array sourceNamesJSON(Location location) {
  Array result;
  std::function<void(Location)> visit = [&](Location loc) {
    if (auto named = dyn_cast<NameLoc>(loc)) {
      StringRef name = named.getName().getValue();
      if (!name.starts_with("hcu.layout.origin.")) result.push_back(name.str());
      visit(named.getChildLoc());
    } else if (auto fused = dyn_cast<FusedLoc>(loc)) {
      for (Location child : fused.getLocations()) visit(child);
    } else if (auto call = dyn_cast<CallSiteLoc>(loc)) {
      visit(call.getCallee()); visit(call.getCaller());
    }
  };
  visit(location);
  return result;
}

Array shapeJSON(ArrayRef<int64_t> shape) {
  Array out;
  for (int64_t value : shape)
    out.push_back(value);
  return out;
}

Object physicalJSON(RankedTensorType type, Attribute encoding) {
  Object out;
  LinearLayout layout = toLinearLayout(type.getShape(), encoding);
  for (const auto &dimension : layout.getBases()) {
    Array bases;
    for (const auto &basis : dimension.second) {
      Array vector;
      for (auto coordinate : basis)
        vector.push_back(static_cast<int64_t>(coordinate));
      // Keep zero bases and their order: they encode real redundant ownership.
      bases.push_back(std::move(vector));
    }
    out[dimension.first.getValue().str()] = std::move(bases);
  }
  return out;
}

// Stable ABI-root provenance for offline typed-port audits. This follows SSA
// dependencies, including individual SCF fields, not source names or locations.
// A shared allocation without an SSA initializer deliberately has no invented
// global root; shared-memory structure is audited independently.
void sourceRootInputs(Value value, SmallVectorImpl<Value> &inputs,
                      SmallVectorImpl<unsigned> &roots) {
    auto visit = [&](Value input) { inputs.push_back(input); };
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      Operation *owner = arg.getOwner()->getParentOp();
      unsigned i = arg.getArgNumber();
      if (auto function = dyn_cast<triton::FuncOp>(owner)) {
        if (arg.getOwner() == &function.getBody().front()) {
          if (isa<triton::PointerType, RankedTensorType>(arg.getType())) roots.push_back(i);
        } else {
          // Non-entry CF block arguments are phi fields, not ABI positions.
          // Following just their argument number can falsely assign an
          // unrelated function pointer as a provenance root.
          for (Block *predecessor : arg.getOwner()->getPredecessors()) {
            Operation *terminator = predecessor->getTerminator();
            if (auto branch = dyn_cast<cf::BranchOp>(terminator)) {
              if (branch.getDest() == arg.getOwner()) visit(branch.getDestOperands()[i]);
            } else if (auto branch = dyn_cast<cf::CondBranchOp>(terminator)) {
              if (branch.getTrueDest() == arg.getOwner()) visit(branch.getTrueDestOperands()[i]);
              if (branch.getFalseDest() == arg.getOwner()) visit(branch.getFalseDestOperands()[i]);
            }
          }
        }
      } else if (auto loop = dyn_cast<scf::ForOp>(owner); loop && i > 0) {
        visit(loop.getInitArgs()[i - 1]);
        visit(loop.getBody()->getTerminator()->getOperand(i - 1));
      } else if (auto loop = dyn_cast<scf::WhileOp>(owner)) {
        if (arg.getOwner() == &loop.getBefore().front()) {
          visit(loop.getOperand(i)); visit(loop.getAfter().front().getTerminator()->getOperand(i));
        } else visit(loop.getBefore().front().getTerminator()->getOperand(i + 1));
      }
      return;
    }
    auto result = dyn_cast<OpResult>(value);
    if (!result) return;
    Operation *op = result.getOwner(); unsigned i = result.getResultNumber();
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      visit(loop.getInitArgs()[i]); visit(loop.getBody()->getTerminator()->getOperand(i));
    } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
      for (Region &region : branch->getRegions())
        if (!region.empty()) visit(region.front().getTerminator()->getOperand(i));
    } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      visit(loop.getBefore().front().getTerminator()->getOperand(i + 1));
    } else {
      for (Value operand : op->getOperands()) visit(operand);
    }
}

// The provenance graph is immutable during catalog export. Solve all ABI-root
// reachability together, including cyclic SCF/CF fields. Caching a partially
// visited recursive result would be unsound for those cycles; monotone bitset
// propagation computes the same complete reachable-root set for every value.
class SourceRootIndex {
  llvm::DenseMap<Value, unsigned> indices;
  SmallVector<llvm::SmallBitVector> roots;

public:
  explicit SourceRootIndex(ArrayRef<Operation *> operations) {
    SmallVector<Value> values;
    unsigned width = 0;
    auto remember = [&](Value value) {
      if (indices.try_emplace(value, values.size()).second) values.push_back(value);
    };
    for (Operation *op : operations) {
      if (auto function = dyn_cast<triton::FuncOp>(op))
        width = std::max(width, static_cast<unsigned>(function.getNumArguments()));
      for (Value value : op->getResults()) remember(value);
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (BlockArgument value : block.getArguments()) remember(value);
    }
    roots.assign(values.size(), llvm::SmallBitVector(width));
    SmallVector<SmallVector<unsigned>> users(values.size());
    SmallVector<unsigned> pending;
    llvm::SmallBitVector queued(values.size());
    for (auto entry : llvm::enumerate(values)) {
      SmallVector<Value> inputs;
      SmallVector<unsigned> direct;
      sourceRootInputs(entry.value(), inputs, direct);
      unsigned index = entry.index();
      for (unsigned root : direct) roots[index].set(root);
      if (!direct.empty()) {
        pending.push_back(index); queued.set(index);
      }
      for (Value input : inputs) {
        auto found = indices.find(input);
        assert(found != indices.end() && "provenance input outside the module");
        users[found->second].push_back(index);
      }
    }
    for (size_t next = 0; next < pending.size(); ++next) {
      unsigned source = pending[next]; queued.reset(source);
      for (unsigned user : users[source]) {
        auto previous = roots[user];
        roots[user] |= roots[source];
        if (previous != roots[user] && !queued.test(user)) {
          pending.push_back(user); queued.set(user);
        }
      }
    }
  }

  Array get(Value value) const {
    Array out;
    auto found = indices.find(value);
    if (found != indices.end())
      for (int root = roots[found->second].find_first(); root >= 0;
           root = roots[found->second].find_next(root))
        out.push_back(static_cast<int64_t>(root));
    return out;
  }
};

Object semanticRoles(Operation *op) {
  Object roles;
  auto append = [&](StringRef role, Value value, Type logicalElement = Type{}) {
    if (!value) return;
    Object reference;
    if (auto result = dyn_cast<OpResult>(value); result && result.getOwner() == op) {
      reference["side"] = "result";
      reference["index"] = static_cast<int64_t>(result.getResultNumber());
    } else {
      bool found = false;
      for (auto operand : llvm::enumerate(op->getOperands()))
        if (operand.value() == value) {
          reference["side"] = "operand";
          reference["index"] = static_cast<int64_t>(operand.index());
          found = true; break;
        }
      if (!found) return;
    }
    if (logicalElement) reference["logical_dtype"] = printType(logicalElement);
    if (!roles.getArray(role)) roles[role] = Array{};
    roles.getArray(role)->push_back(std::move(reference));
  };
  if (auto load = dyn_cast<LoadOp>(op)) {
    append("load-value", load.getResult()); append("address", load.getPtr()); append("mask", load.getMask());
  } else if (auto load = dyn_cast<triton::hcugpu::BufferLoadOp>(op)) {
    append("load-value", load.getResult()); append("address", load.getPtr());
    append("offsets", load.getOffsets()); append("mask", load.getMask());
  } else if (auto atomic = dyn_cast<triton::AtomicRMWOp>(op)) {
    append("atomic-value", atomic.getVal()); append("address", atomic.getPtr());
    append("mask", atomic.getMask()); append("atomic-result", atomic.getResult());
  } else if (auto atomic = dyn_cast<triton::hcugpu::BufferAtomicRMWOp>(op)) {
    // Buffer lowering splits the old tensor of pointers into a uniform
    // base and distributed offsets. Value/return remain the logical anchors.
    append("atomic-value", atomic.getValue());
    append("atomic-result", atomic.getResult());
    append("address", atomic.getPtr());
    append("offsets", atomic.getOffsets());
    append("mask", atomic.getMask());
  } else if (auto allocation = dyn_cast<LocalAllocOp>(op)) {
    if (allocation.getSrc()) {
      append("store-value", allocation.getSrc());
      append("shared-destination", allocation.getResult());
    }
  } else if (auto load = dyn_cast<LocalLoadOp>(op)) {
    append("load-value", load.getResult()); append("shared-source", load.getSrc());
  } else if (auto store = dyn_cast<StoreOp>(op)) {
    append("store-value", store.getValue()); append("address", store.getPtr()); append("mask", store.getMask());
  } else if (auto store = dyn_cast<triton::hcugpu::BufferStoreOp>(op)) {
    append("store-value", store.getValue()); append("address", store.getPtr());
    append("offsets", store.getOffsets()); append("mask", store.getMask());
  } else if (auto store = dyn_cast<LocalStoreOp>(op)) {
    append("store-value", store.getSrc()); append("shared-destination", store.getDst());
  } else if (auto store = dyn_cast<triton::DescriptorStoreLikeOpInterface>(op)) {
    Value desc = cast<triton::DescriptorOpInterface>(op).getDesc();
    append("store-value", store.getSrc()); append("address", desc);
    for (Value operand : op->getOperands())
      if (operand != desc && operand != store.getSrc()) append("offsets", operand);
  } else if (auto load = dyn_cast<triton::DescriptorOpInterface>(op); load && op->getNumResults() == 1) {
    append("load-value", op->getResult(0)); append("address", load.getDesc());
    for (Value operand : op->getOperands())
      if (operand != load.getDesc()) append("offsets", operand);
  } else if (auto copy = dyn_cast<AsyncCopyGlobalToLocalOp>(op)) {
    auto source = cast<RankedTensorType>(copy.getSrc().getType());
    auto pointer = cast<triton::PointerType>(source.getElementType());
    append("load-value", copy.getSrc(), pointer.getPointeeType());
    append("address", copy.getSrc());
  } else if (auto copy = dyn_cast<triton::hcugpu::BufferLoadToLocalOp>(op)) {
    auto pointer = cast<triton::PointerType>(copy.getPtr().getType());
    append("load-value", copy.getOffsets(), pointer.getPointeeType());
    append("address", copy.getPtr()); append("offsets", copy.getOffsets());
  } else if (auto gather = dyn_cast<GatherOp>(op)) {
    append("gather-source", gather.getSrc()); append("gather-index", gather.getIndices());
    append("gather-result", gather.getResult());
  } else if (isa<ScanOp>(op) || op->getName().getStringRef() == "tle.exclusive_cumsum") {
    for (Value input : op->getOperands()) append("scan-input", input);
    for (Value output : op->getResults()) append("scan-result", output);
  } else if (isa<ReduceOp>(op)) {
    for (Value input : op->getOperands()) append("reduce-input", input);
    for (Value output : op->getResults()) append("reduce-result", output);
  } else if (auto dot = dyn_cast<DotOp>(op)) {
    append("mma-lhs", dot.getA()); append("mma-rhs", dot.getB()); append("mma-accumulator", dot.getC());
    append("mma-result", dot.getResult());
  }
  return roles;
}

std::string anchorKind(Operation *op) {
  if (isa<triton::AtomicRMWOp, triton::AtomicCASOp,
          triton::hcugpu::BufferAtomicRMWOp>(op))
    return "hard-atomic";
  if (isa<triton::ReduceOp>(op))
    return "reduction-input";
  if (isa<triton::DotOp, triton::DotScaledOp>(op))
    return "coupled-compute";
  if (isa<triton::LoadOp, triton::StoreOp, LocalLoadOp, LocalStoreOp, LocalAllocOp,
          triton::hcugpu::BufferLoadOp, triton::hcugpu::BufferStoreOp>(op) ||
      isa<triton::DescriptorOpInterface>(op))
    return "soft-memory";
  if (isa<triton::GatherOp, triton::ScanOp>(op) || op->getName().getStringRef() == "tle.exclusive_cumsum")
    return "constrained-collective";
  if (op->hasTrait<OpTrait::Elementwise>() ||
      op->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
      isa<triton::ExpandDimsOp, triton::BroadcastOp, triton::TransOp,
          triton::ReshapeOp, triton::JoinOp, triton::SplitOp,
          ConvertLayoutOp>(op))
    return "transfer";
  return "boundary";
}

// Preserve all non-searchable matrix-instruction fields. In particular, HCU's
// mmacLayout is not interchangeable with an ordinary AMD MFMA example.
SmallVector<Attribute> matrixVariants(Attribute encoding, unsigned numWarps) {
  SmallVector<Attribute> result;
  if (auto mma = dyn_cast<AMDMfmaEncodingAttr>(encoding)) {
    if (mma.getWarpsPerCTA().size() != 2)
      return result;
    for (unsigned first = 1; first <= numWarps; first *= 2) {
      SmallVector<unsigned> warps{first, numWarps / first};
      result.push_back(AMDMfmaEncodingAttr::get(
          encoding.getContext(), mma.getVersion(), warps, mma.getInstrShape(),
          mma.getIsTransposed(), mma.getCTALayout(), mma.getTilesPerWarp(),
          mma.getElementBitWidth(), mma.getMmacLayout()));
    }
  } else if (auto dot = dyn_cast<DotOperandEncodingAttr>(encoding)) {
    for (Attribute parent : matrixVariants(dot.getParent(), numWarps))
      result.push_back(DotOperandEncodingAttr::get(
          encoding.getContext(), dot.getOpIdx(), parent, dot.getKWidth()));
  } else if (auto slice = dyn_cast<SliceEncodingAttr>(encoding)) {
    for (Attribute parent : matrixVariants(slice.getParent(), numWarps))
      result.push_back(SliceEncodingAttr::get(
          encoding.getContext(), slice.getDim(),
          cast<DistributedEncodingTrait>(parent)));
  }
  return result;
}

struct CandidateSet {
  explicit CandidateSet(unsigned limit) : limit(limit) {}
  unsigned limit;
  llvm::SmallSetVector<Attribute, 32> seen;
  SmallVector<std::pair<Attribute, std::string>> values;
  bool truncated = false;

  void add(Attribute encoding, StringRef family, unsigned rank) {
    auto layout = dyn_cast<LayoutEncodingTrait>(encoding);
    if (!layout || layout.getRank() != rank || !isa<DistributedEncodingTrait>(encoding))
      return;
    if (seen.contains(encoding)) {
      // A heuristic can equal the baseline. Preserve its recipe alias for
      // cross-kernel co-planning without introducing another layout candidate.
      if (!limit && !llvm::any_of(values, [&](const auto &entry) {
            return entry.first == encoding && entry.second == family;
          })) values.emplace_back(encoding, family.str());
      return;
    }
    if (limit && values.size() >= limit) {
      truncated = true;
      return;
    }
    seen.insert(encoding);
    values.emplace_back(encoding, family.str());
  }
};

void addBlockedFamilies(CandidateSet &candidates, RankedTensorType type,
                        unsigned numWarps) {
  unsigned rank = type.getRank();
  if (rank == 0 || rank > 3)
    return;
  auto encoding = cast<LayoutEncodingTrait>(type.getEncoding());
  SmallVector<unsigned> order(rank);
  std::iota(order.begin(), order.end(), 0u);
  SmallVector<SmallVector<unsigned>> orders;
  do { orders.push_back(order); } while (std::next_permutation(order.begin(), order.end()));
  SmallVector<BlockedEncodingAttr> canonicalSeeds;
  // Cover every axis order before alternative warp placements can exhaust the
  // cap. Rank-3 broadcast/coalescing layouts otherwise never see late orders.
  for (unsigned width : {1u, 4u, 8u, 2u, 16u}) {
    for (const auto &candidateOrder : orders) {
      SmallVector<unsigned> perThread(rank, 1);
      perThread[candidateOrder[0]] = width;
      auto canonical = BlockedEncodingAttr::get(
          type.getContext(), type.getShape(), perThread, candidateOrder, numWarps, 64,
          encoding.getCTALayout());
      candidates.add(canonical, "blocked-vectorization", rank);
      canonicalSeeds.push_back(canonical);
    }
  }
  for (auto canonical : canonicalSeeds) {
    for (unsigned axis = 0; axis < rank; ++axis) {
      SmallVector<unsigned> warps(rank, 1);
      warps[axis] = numWarps;
      candidates.add(BlockedEncodingAttr::get(
                         type.getContext(), canonical.getSizePerThread(),
                         canonical.getThreadsPerWarp(), warps, canonical.getOrder(),
                         encoding.getCTALayout()),
                     "blocked-warp-factorization", rank);
    }
  }
}

// Data ports, not addresses/masks or LDS allocation contracts, own memory
// proposals. A successful encoding parse alone must not make a port editable.
bool isGlobalDataPort(Operation *op, Value value, StringRef direction) {
  if (auto load = dyn_cast<LoadOp>(op)) {
    auto pointer = dyn_cast<triton::PointerType>(
        getElementTypeOrSelf(load.getPtr().getType()));
    return direction == "result" && value == load.getResult() && pointer &&
           pointer.getAddressSpace() != 3;
  }
  if (auto store = dyn_cast<StoreOp>(op)) {
    auto pointer = dyn_cast<triton::PointerType>(
        getElementTypeOrSelf(store.getPtr().getType()));
    return direction == "operand" && value == store.getValue() && pointer &&
           pointer.getAddressSpace() != 3;
  }
  if (auto load = dyn_cast<triton::hcugpu::BufferLoadOp>(op))
    return direction == "result" && value == load.getResult();
  if (auto store = dyn_cast<triton::hcugpu::BufferStoreOp>(op))
    return direction == "operand" && value == store.getValue();
  return false;
}

// The scheduler can also see descriptor reads. Only ordinary global loads
// have a coupled pointer/mask/result relation in the candidate planner.
HCU::LDSBypassPath candidateBypassPath(Operation *dot, Value operand) {
  if (!isa<DotOp>(dot) || !dot->getParentOfType<scf::ForOp>())
    return {};
  auto path = HCU::inferLDSBypass(dot, operand);
  if (path.empty())
    return {};
  auto [load, encoding] = path.back();
  Value result = load->getResult(0);
  if (load->getBlock() != dot->getBlock() ||
      !isGlobalDataPort(load, result, "result"))
    return {};
  auto original = cast<RankedTensorType>(result.getType());
  if (original.getEncoding() == encoding ||
      !HCU::isCoalescedBypass(original, encoding))
    return {};
  return path;
}

bool changesAxes(Operation *op) {
  if (isa<SplitOp, JoinOp>(op)) return true;
  if (auto trans = dyn_cast<TransOp>(op)) {
    auto order = trans.getOrder();
    for (unsigned i = 0; i < order.size(); ++i)
      if (order[i] != i) return true;
  }
  if (auto reshape = dyn_cast<ReshapeOp>(op))
    return reshape.getSrc().getType().getShape() != reshape.getType().getShape();
  return false;
}

Value storePayload(Operation *op) {
  if (auto store = dyn_cast<StoreOp>(op)) return store.getValue();
  if (auto store = dyn_cast<triton::hcugpu::BufferStoreOp>(op)) return store.getValue();
  return {};
}

bool isPointwiseStoreTransfer(Operation *op) {
  return (op->hasTrait<OpTrait::Elementwise>() || isa<ConvertLayoutOp>(op)) &&
         isMemoryEffectFree(op);
}

// A consumer's operands are witnesses even if the consumer itself is not
// transparent. For every other edge, visiting a result's defining op takes
// exactly the reverse of the original operand-to-result step.
template <typename Transfer>
llvm::DenseSet<Value> consumerInputs(SmallVector<Value> pending, Transfer follows) {
  llvm::DenseSet<Value> reached;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!reached.insert(value).second) continue;
    if (Operation *op = value.getDefiningOp(); op && follows(op, value))
      llvm::append_range(pending, op->getOperands());
  }
  return reached;
}

struct CatalogConsumers {
  llvm::DenseSet<Value> axisChanging, orderedCollective, pointwiseStore;

  explicit CatalogConsumers(ArrayRef<Operation *> ops) {
    SmallVector<Value> axes, collective, stores;
    for (Operation *op : ops) {
      if (changesAxes(op)) llvm::append_range(axes, op->getOperands());
      if (isa<ScanOp, GatherOp>(op)) llvm::append_range(collective, op->getOperands());
      if (Value payload = storePayload(op)) stores.push_back(payload);
    }
    // Traversal rules differ: axis transport admits elementwise effects,
    // collective transport also admits shape changes but requires purity,
    // and pointwise stores only admit tensor results on a narrower corridor.
    axisChanging = consumerInputs(std::move(axes), [](Operation *op, Value) {
      return op->hasTrait<OpTrait::Elementwise>() ||
             isa<ConvertLayoutOp, ExpandDimsOp, BroadcastOp>(op);
    });
    orderedCollective = consumerInputs(std::move(collective), [](Operation *op, Value) {
      return (op->hasTrait<OpTrait::Elementwise>() ||
              isa<ConvertLayoutOp, ReshapeOp, TransOp, ExpandDimsOp, BroadcastOp>(op)) &&
             isMemoryEffectFree(op);
    });
    pointwiseStore = consumerInputs(std::move(stores), [](Operation *op, Value result) {
      return isa<RankedTensorType>(result.getType()) && isPointwiseStoreTransfer(op);
    });
  }
};

// Pointwise tensor fanout is a structural reason to explore a resource seam.
// Follow payload SSA only; scalar reductions, dot/scan and SCF state are not
// transparent corridors. Ordinary long row reductions do not need arbitrary
// lane permutations merely because they have rank-one memory accesses.
bool hasPointwiseFanout(Value start) {
  SmallVector<Value> pending{start};
  llvm::SmallSetVector<Value, 32> seen;
  llvm::SmallSetVector<Operation *, 8> stores;
  auto corridor = [](Operation *op) {
    return isMemoryEffectFree(op) &&
           (op->hasTrait<OpTrait::Elementwise>() ||
            isa<ConvertLayoutOp, ReshapeOp, TransOp, BroadcastOp, ExpandDimsOp>(op));
  };
  auto collective = [](Operation *op) {
    return isa<ReduceOp, ScanOp, DotOp, DotScaledOp, AtomicRMWOp, AtomicCASOp,
               ElementwiseInlineAsmOp>(op);
  };
  auto appendTensor = [&](Value value) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (type && type.getElementType().isIntOrFloat()) pending.push_back(value);
  };
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!seen.insert(value)) continue;
    if (Operation *producer = value.getDefiningOp()) {
      if (collective(producer)) return false;
      if (corridor(producer))
        for (Value input : producer->getOperands()) appendTensor(input);
    }
    for (Operation *user : value.getUsers()) {
      if (collective(user)) return false;
      if (isGlobalDataPort(user, value, "operand")) stores.insert(user);
      else if (corridor(user))
        for (Value output : user->getResults()) appendTensor(output);
    }
  }
  return stores.size() > 1;
}

bool hasReductionCorridor(Value start) {
  SmallVector<Value> pending{start};
  llvm::SmallSetVector<Value, 32> seen;
  auto transfer = [](Operation *op) {
    return isMemoryEffectFree(op) &&
           (op->hasTrait<OpTrait::Elementwise>() ||
            isa<ConvertLayoutOp, ReshapeOp, TransOp, BroadcastOp, ExpandDimsOp>(op));
  };
  auto append = [&](Value value) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (type && type.getElementType().isIntOrFloat()) pending.push_back(value);
  };
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!seen.insert(value)) continue;
    if (Operation *producer = value.getDefiningOp()) {
      if (auto reduce = dyn_cast<ReduceOp>(producer))
        if (cast<RankedTensorType>(reduce->getOperand(0).getType()).getRank() == 1) return true;
      if (transfer(producer)) for (Value input : producer->getOperands()) append(input);
    }
    for (Operation *user : value.getUsers()) {
      if (auto reduce = dyn_cast<ReduceOp>(user))
        if (cast<RankedTensorType>(reduce->getOperand(0).getType()).getRank() == 1) return true;
      if (transfer(user)) for (Value output : user->getResults()) append(output);
    }
  }
  return false;
}

SmallVector<unsigned> dotConsumerAxes(Value start, SmallVector<std::pair<unsigned, unsigned>> *roles = nullptr) {
  SmallVector<std::pair<Value, bool>> pending{{start, false}};
  llvm::DenseMap<Value, unsigned> seen;
  llvm::SmallSetVector<unsigned, 2> axes;
  while (!pending.empty()) {
    auto [value, swapped] = pending.pop_back_val();
    unsigned bit = swapped ? 2 : 1;
    if (seen[value] & bit) continue;
    seen[value] |= bit;
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || type.getRank() != 2) continue;
    for (Operation *user : value.getUsers()) {
      if (auto dot = dyn_cast<DotOp>(user)) {
        if (dot.getA() == value) {
          axes.insert(swapped ? 0 : 1);
          if (roles && !llvm::is_contained(*roles, std::make_pair(swapped ? 0u : 1u, 0u)))
            roles->emplace_back(swapped ? 0u : 1u, 0u);
        }
        if (dot.getB() == value) {
          axes.insert(swapped ? 1 : 0);
          if (roles && !llvm::is_contained(*roles, std::make_pair(swapped ? 1u : 0u, 1u)))
            roles->emplace_back(swapped ? 1u : 0u, 1u);
        }
      } else if (auto trans = dyn_cast<TransOp>(user)) {
        if (trans.getOrder() == ArrayRef<int32_t>{1, 0}) pending.emplace_back(trans.getResult(), !swapped);
        else if (trans.getOrder() == ArrayRef<int32_t>{0, 1}) pending.emplace_back(trans.getResult(), swapped);
      } else if (auto loop = dyn_cast<scf::ForOp>(user)) {
        for (auto init : llvm::enumerate(loop.getInitArgs()))
          if (init.value() == value) pending.emplace_back(loop.getRegionIterArg(init.index()), swapped);
      } else if (auto yield = dyn_cast<scf::YieldOp>(user)) {
        for (auto output : llvm::enumerate(yield->getOperands())) {
          if (output.value() != value) continue;
          if (auto loop = dyn_cast<scf::ForOp>(yield->getParentOp())) {
            pending.emplace_back(loop.getRegionIterArg(output.index()), swapped);
            pending.emplace_back(loop.getResult(output.index()), swapped);
          } else if (auto branch = dyn_cast<scf::IfOp>(yield->getParentOp())) {
            pending.emplace_back(branch.getResult(output.index()), swapped);
          }
        }
      } else if (isMemoryEffectFree(user) && !user->getNumRegions() &&
                 (user->hasTrait<OpTrait::Elementwise>() ||
                  isa<ConvertLayoutOp, triton::BitcastOp, triton::FpToFpOp>(user))) {
        for (Value result : user->getResults())
          if (auto output = dyn_cast<RankedTensorType>(result.getType()); output && output.getShape() == type.getShape())
            pending.emplace_back(result, swapped);
      }
    }
  }
  return llvm::to_vector(axes);
}

void addComputeAxisAlternatives(CandidateSet &set, RankedTensorType type, unsigned axis) {
  auto blocked = dyn_cast<BlockedEncodingAttr>(type.getEncoding());
  if (!blocked || type.getRank() != 2 || type.getDimSize(0) <= 1 || type.getDimSize(1) <= 1) return;
  auto registers = llvm::to_vector(blocked.getSizePerThread());
  auto lanes = llvm::to_vector(blocked.getThreadsPerWarp());
  auto waves = llvm::to_vector(blocked.getWarpsPerCTA());
  if (axis != blocked.getOrder()[0]) {
    std::swap(registers[0], registers[1]); std::swap(lanes[0], lanes[1]); std::swap(waves[0], waves[1]);
    set.add(BlockedEncodingAttr::get(type.getContext(), registers, lanes, waves,
        {axis, 1 - axis}, blocked.getCTALayout()), "compute-axis-direction", 2);
  }
  if (type.getDimSize(0) >= 8 && type.getDimSize(1) >= 8)
    set.add(BlockedEncodingAttr::get(type.getContext(), registers, {8, 8}, waves,
        {axis, 1 - axis}, blocked.getCTALayout()), "compute-axis-balanced-lanes", 2);
  unsigned total = std::accumulate(waves.begin(), waves.end(), 1u, std::multiplies<unsigned>());
  for (unsigned partition : {axis, 1 - axis}) {
    SmallVector<unsigned> endpoint(2, 1); endpoint[partition] = total;
    set.add(BlockedEncodingAttr::get(type.getContext(), blocked.getSizePerThread(),
        blocked.getThreadsPerWarp(), endpoint, blocked.getOrder(), blocked.getCTALayout()),
        partition == axis ? "compute-axis-warp-contract" : "compute-axis-warp-survivor", 2);
  }
}

void addAtomicInterfaceAlternatives(CandidateSet &set, RankedTensorType type,
                                    Operation *op, unsigned waves) {
  if (!supportsHcuAtomicLayout(op) ||
      !type.getElementType().isInteger(32)) return;
  auto layout = cast<LayoutEncodingTrait>(type.getEncoding());
  if (type.getRank() == 1) {
    set.add(BlockedEncodingAttr::get(type.getContext(), type.getShape(),
        {1}, {0}, waves, 64, layout.getCTALayout()), "atomic-producer-interface", 1);
    return;
  }
  if (type.getRank() != 2) return;
  for (unsigned field = 0; field < 2; ++field) {
    unsigned item = 1 - field;
    uint64_t fields = type.getDimSize(field);
    if (fields <= 1 || fields > 64 || fields >= uint64_t(type.getDimSize(item)) ||
        !llvm::isPowerOf2_64(fields)) continue;
    SmallVector<unsigned> lanes(2, 1), warps(2, 1);
    lanes[field] = fields; lanes[item] = 64 / fields; warps[item] = waves;
    set.add(BlockedEncodingAttr::get(type.getContext(), {1, 1}, lanes, warps,
                {field, item}, layout.getCTALayout()), "atomic-field-subgroup", 2);
  }
  SmallVector<Value> pending(op->operand_begin(), op->operand_end());
  llvm::SmallSetVector<Value, 32> seen;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!seen.insert(value)) continue;
    Operation *producer = value.getDefiningOp();
    if (!producer) continue;
    if (isa<LoadOp, triton::hcugpu::BufferLoadOp>(producer)) {
      auto loaded = dyn_cast<RankedTensorType>(value.getType());
      if (loaded && loaded.getShape() == type.getShape() &&
          isa<BlockedEncodingAttr, LinearEncodingAttr>(loaded.getEncoding()))
        set.add(loaded.getEncoding(), "atomic-producer-interface", 2);
    } else if (isMemoryEffectFree(producer) &&
               (producer->hasTrait<OpTrait::Elementwise>() ||
                isa<ConvertLayoutOp, ExpandDimsOp, BroadcastOp, AddPtrOp,
                    triton::BitcastOp, triton::FpToFpOp>(producer))) {
      pending.append(producer->operand_begin(), producer->operand_end());
    }
  }
}

// These transformations exchange resource bits, including replicated bits;
// they are not equivalence normalizations. Keep every ordered basis slot.
void addResourceBoundaryAlternatives(CandidateSet &set, RankedTensorType type) {
  if (!isa<BlockedEncodingAttr, LinearEncodingAttr>(type.getEncoding()) ||
      type.getRank() < 1 || type.getRank() > 2) return;
  auto original = toLinearLayout(type.getShape(), type.getEncoding());
  if (!original.isSurjective()) return;
  auto lane = StringAttr::get(type.getContext(), "lane");
  auto reg = StringAttr::get(type.getContext(), "register");
  auto warp = StringAttr::get(type.getContext(), "warp");
  auto emit = [&](LinearLayout::BasesT bases, StringRef family) {
    set.add(LinearEncodingAttr::get(type.getContext(),
        LinearLayout(std::move(bases), original.getOutDims(), true)), family, type.getRank());
  };
  if (type.getRank() == 1 && type.getNumElements() <= 64) {
    auto bases = original.getBases();
    auto &bits = bases[lane];
    SmallVector<unsigned> active;
    for (unsigned i = 0; i < bits.size(); ++i)
      if (bits[i][0]) active.push_back(i);
    if (active.size() >= 2) {
      std::swap(bits[active.front()], bits[active.back()]);
      emit(std::move(bases), "resource-lane-endpoint-exchange");
    }
  }
  if (type.getRank() == 2) {
    auto bases = original.getBases();
    auto &waves = bases[warp];
    if (waves.empty() || llvm::any_of(waves.back(), [](int32_t x) { return x != 0; })) return;
    auto &registers = bases[reg];
    // Move the last low register-grain bit into the outer replica slot.
    // High register bits completing the tile are not interchangeable with
    // low grain bits; a Blocked parent provides the required distinction.
    auto blocked = dyn_cast<BlockedEncodingAttr>(type.getEncoding());
    if (!blocked) return;
    unsigned axis = blocked.getOrder()[0];
    unsigned grain = blocked.getSizePerThread()[axis];
    if (grain < 2) return;
    for (unsigned i = 0; i < registers.size(); ++i)
      if (registers[i][axis] == int32_t(grain / 2) && registers[i][1 - axis] == 0) {
        std::swap(registers[i], waves.back());
        emit(std::move(bases), "resource-register-warp-replica-exchange");
        break;
      }
  }
}

bool hasPointwiseStoreUser(Value value) {
  SmallVector<Value> pending{value};
  llvm::SmallSetVector<Value, 16> seen;
  while (!pending.empty()) {
    Value current = pending.pop_back_val();
    if (!seen.insert(current)) continue;
    for (Operation *user : current.getUsers()) {
      if (Value payload = storePayload(user)) {
        if (payload == current) return true;
      } else if (isPointwiseStoreTransfer(user)) {
        for (Value result : user->getResults())
          if (isa<RankedTensorType>(result.getType())) pending.push_back(result);
      }
    }
  }
  return false;
}

// A logical record/reduction is an independent ownership unit. Saturate its
// lane subgroup before assigning waves to independent records; coordinate bits
// beyond that subgroup remain in registers. This is distinct from filling the
// contiguous dimension with waves, and from changing its low register grain.
void addRecordSubgroupAlternatives(CandidateSet &set, RankedTensorType type,
                                  unsigned waves, unsigned axis,
                                  StringRef family, bool transport = false) {
  unsigned rank = type.getRank();
  if (rank < 2 || rank > 3 || !type.getElementType().isIntOrFloat() ||
      !isa<BlockedEncodingAttr, LinearEncodingAttr>(type.getEncoding())) return;
  SmallVector<unsigned> active;
  for (unsigned i = 0; i < rank; ++i) if (type.getDimSize(i) > 1) active.push_back(i);
  if (active.size() != 2 || !llvm::is_contained(active, axis)) return;
  unsigned kept = active[0] == axis ? active[1] : active[0];
  auto blocked = dyn_cast<BlockedEncodingAttr>(type.getEncoding());
  auto layout = cast<LayoutEncodingTrait>(type.getEncoding());
  SmallVector<unsigned> grains{1};
  if (blocked) grains.push_back(blocked.getSizePerThread()[axis]);
  SmallVector<unsigned> order{axis};
  for (unsigned i = 0; i < rank; ++i) if (i != axis && i != kept) order.push_back(i);
  order.push_back(kept);
  for (unsigned grain : grains) {
    if (grain > static_cast<uint64_t>(type.getDimSize(axis))) continue;
    unsigned subgroup = 1;
    uint64_t elements = llvm::divideCeil(uint64_t(type.getDimSize(axis)), uint64_t(grain));
    while (subgroup < 64 && subgroup < elements) subgroup *= 2;
    SmallVector<unsigned> registers(rank, 1), lanes(rank, 1), warps(rank, 1);
    registers[axis] = grain;
    lanes[axis] = subgroup; lanes[kept] = 64 / subgroup;
    warps[kept] = waves;
    auto parent = BlockedEncodingAttr::get(type.getContext(), registers, lanes, warps,
                                          order, layout.getCTALayout());
    set.add(parent, family, rank);
    if (transport)
      addResourceBoundaryAlternatives(set, RankedTensorType::get(type.getShape(), type.getElementType(), parent));
  }
}

// Contiguous memory sources use scalar and 32/64/128-bit transport grains,
// plus ONE widening step from the actual natural register grain. A fixed
// {1,2,4,8,16}-element sweep needlessly gives f64 the same large groups as i8.
// Larger groups remain legal: field packing, compute arrivals and footprint
// migration supply them when there is a structural source. This is a source
// policy, not an instruction-width legality test or a performance score.
void addMemoryRegisterAlternatives(CandidateSet &set, RankedTensorType type,
                                   unsigned waves, bool axisChangingConsumer = false,
                                   unsigned fields = 0, bool packedStore = false,
                                   bool halfField = false,
                                   bool pointwiseTransport = false,
                                   ArrayRef<int64_t> addressContiguity = {},
                                   bool constrainToAddress = false) {
  auto blocked = dyn_cast<BlockedEncodingAttr>(type.getEncoding());
  unsigned rank = type.getRank();
  if (!rank || rank > 3 || (!blocked && rank != 1) ||
      !type.getElementType().isIntOrFloat() ||
      type.getElementType().getIntOrFloatBitWidth() < 8)
    return;
  if (!blocked && !isa<LinearEncodingAttr>(type.getEncoding())) return;
  auto layout = cast<LayoutEncodingTrait>(type.getEncoding());
  SmallVector<unsigned> order(rank);
  if (blocked) llvm::copy(blocked.getOrder(), order.begin());
  else std::iota(order.begin(), order.end(), 0u);
  unsigned elementBits = type.getElementType().getIntOrFloatBitWidth();
  if (!fields && blocked && rank == 2)
    addRecordSubgroupAlternatives(set, type, waves, order[0], "memory-record-subgroup");
  SmallVector<unsigned> grains{1};
  auto supportedGrain = [&](unsigned width) {
    return !constrainToAddress || width == 1 ||
           (addressContiguity.size() == rank && width <= addressContiguity[order[0]]);
  };
  for (unsigned bytes : {4u, 8u, 16u}) {
    unsigned width = std::max(1u, bytes * 8 / elementBits);
    if (supportedGrain(width)) grains.push_back(width);
  }
  if (blocked) {
    unsigned natural = blocked.getSizePerThread()[order[0]];
    // This one neighbour explores register ownership/ILP, including strided
    // accesses; it is distinct from a claimed contiguous transport grain.
    if (natural <= static_cast<uint64_t>(type.getDimSize(order[0])) / 2)
      grains.push_back(natural * 2);
  }
  if (fields) {
    grains = {fields};
    if (halfField && fields > 1) grains.push_back(fields / 2);
    if (packedStore) grains.push_back(std::max(1u, 128 / type.getElementType().getIntOrFloatBitWidth()));
  }
  for (unsigned width : grains) {
    // A width larger than the actual axis supplies only replicated registers.
    // Do not construct it; physical duplicates of remaining seeds alias later.
    if (width > static_cast<uint64_t>(type.getDimSize(order[0]))) continue;
    SmallVector<unsigned> perThread(rank, 1);
    perThread[order[0]] = width;
    auto canonical = BlockedEncodingAttr::get(type.getContext(), type.getShape(),
                perThread, order, waves, 64, layout.getCTALayout());
    set.add(canonical, "memory-register-group-" + std::to_string(width), rank);
    if (!fields && rank == 2) {
      auto arrived = RankedTensorType::get(type.getShape(), type.getElementType(), canonical);
      addRecordSubgroupAlternatives(set, arrived, waves, order[0],
          "memory-record-subgroup-" + std::to_string(width), pointwiseTransport);
    }
    if (axisChangingConsumer && rank == 2) {
      SmallVector<unsigned> registerOrder{order[1], order[0]};
      set.add(BlockedEncodingAttr::get(type.getContext(),
                  canonical.getSizePerThread(), canonical.getThreadsPerWarp(),
                  canonical.getWarpsPerCTA(), registerOrder, layout.getCTALayout()),
              "memory-register-order-" + std::to_string(width), rank);
    }
  }
  if (!fields && axisChangingConsumer && rank == 3 && blocked) {
    // One field-axis alternative at scalar grain, not width x permutation.
    // The contiguous axis is fixed; only its two remaining record axes swap.
    auto fieldOrder = order;
    std::swap(fieldOrder[1], fieldOrder[2]);
    set.add(BlockedEncodingAttr::get(type.getContext(), type.getShape(),
        SmallVector<unsigned>(3, 1), fieldOrder, waves, 64, layout.getCTALayout()),
        "memory-register-order-field-axis", rank);
  }
}

// A cast edge supplies a compute register grain even for strided addresses.
// Contiguity limits vector memory instructions, not legal per-thread ownership.
// Keep one grain from the widest adjacent floating computation; don't treat
// unknown strides as unit stride or enumerate larger transaction widths.
void addCastTransportGrain(CandidateSet &set, Value value, StringRef direction,
                          unsigned waves) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getRank() != 1 || !isa<FloatType>(type.getElementType()) ||
      !isa<BlockedEncodingAttr, LinearEncodingAttr>(type.getEncoding())) return;
  unsigned bits = type.getElementTypeBitWidth();
  auto inspect = [&](Operation *op) {
    if (!op || !isa<arith::ExtFOp, arith::TruncFOp>(op)) return;
    for (Type t : op->getOperandTypes())
      if (auto tensor = dyn_cast<RankedTensorType>(t); tensor && tensor.getShape() == type.getShape())
        bits = std::max(bits, tensor.getElementTypeBitWidth());
    for (Type t : op->getResultTypes())
      if (auto tensor = dyn_cast<RankedTensorType>(t); tensor && tensor.getShape() == type.getShape())
        bits = std::max(bits, tensor.getElementTypeBitWidth());
  };
  if (direction == "result") for (Operation *user : value.getUsers()) inspect(user);
  else inspect(value.getDefiningOp());
  if (bits <= type.getElementTypeBitWidth() || bits > 128) return;
  unsigned grain = 128 / bits;
  if (grain > uint64_t(type.getDimSize(0))) return;
  auto layout = cast<LayoutEncodingTrait>(type.getEncoding());
  set.add(BlockedEncodingAttr::get(type.getContext(), type.getShape(), {grain}, {0},
      waves, 64, layout.getCTALayout()), "memory-register-group-" + std::to_string(grain), 1);
}

// Ordered one-dimensional ownership transforms. These are invertible input-bit
// permutations/shears, not equivalence normalizations. They preserve shape,
// resource cardinalities and replication count. They apply only to plain
// distributed ownership, never Slice/dot/MMA instruction relationships. Each
// transform starts from the natural anchor, not every vector seed, so the
// family is additive rather than a seed x permutation Cartesian product.
void addOrderedLinearAlternatives(CandidateSet &set, RankedTensorType type,
                                  bool pointwiseFanout, bool storePort,
                                  bool reductionCorridor) {
  if (type.getRank() != 1 ||
      !isa<BlockedEncodingAttr, LinearEncodingAttr>(type.getEncoding())) return;
  LinearLayout original = toLinearLayout(type.getShape(), type.getEncoding());
  if (!original.isSurjective()) return;
  auto lane = StringAttr::get(type.getContext(), "lane");
  auto reg = StringAttr::get(type.getContext(), "register");
  auto warp = StringAttr::get(type.getContext(), "warp");
  auto emit = [&](LinearLayout::BasesT bases, StringRef family) {
    set.add(LinearEncodingAttr::get(type.getContext(),
                LinearLayout(std::move(bases), original.getOutDims(), true)),
            family, 1);
  };
  auto reverseActive = [](auto &bases) {
    SmallVector<unsigned> active;
    for (unsigned i = 0; i < bases.size(); ++i)
      if (bases[i][0]) active.push_back(i);
    for (unsigned i = 0; i < active.size() / 2; ++i)
      std::swap(bases[active[i]], bases[active[active.size() - 1 - i]]);
  };
  auto bases = original.getBases();
  bool shortOwnership = type.getNumElements() <= 64;
  if (storePort && pointwiseFanout) {
    reverseActive(bases[reg]); emit(bases, "ordered-register-reverse");
  }
  // Lane shears/directions are generated below only when a real replicated
  // lane group supplies the zero-embedding structure. Avoid unconditional
  // high-bit XOR and arbitrary direction seeds on every contiguous IO anchor.
  // One adjacent exchange, never all lane permutations (Wave64: at most 5).
  const auto &laneBits = original.getBases().find(lane)->second;
  unsigned activeLanes = llvm::count_if(laneBits, [](const auto &bit) { return bit[0] != 0; });
  for (unsigned i = 1; shortOwnership && reductionCorridor && activeLanes >= 2 && i < laneBits.size(); ++i) {
    if (laneBits[i] == laneBits[i - 1]) continue;
    bases = original.getBases();
    std::swap(bases[lane][i - 1], bases[lane][i]);
    emit(bases, "ordered-lane-adjacent-" + std::to_string(i - 1));
  }
  // Collective token ownership with replicated lanes: identity/Gray/inverse
  // Gray, two directions, three positions for the existing zero-bit group.
  // Active basis order is significant and is never sorted for equivalence.
  SmallVector<int32_t> active;
  for (const auto &bit : laneBits) if (bit[0]) active.push_back(bit[0]);
  unsigned zeros = laneBits.size() - active.size();
  if (shortOwnership && (pointwiseFanout || reductionCorridor) && zeros && active.size() >= 2) {
    for (unsigned family = 0; family < 3; ++family) {
      auto transformed = active;
      int32_t prefix = 0;
      for (unsigned i = 0; i < active.size(); ++i) {
        if (family == 1) transformed[i] = active[i] ^ (i ? active[i - 1] : 0);
        if (family == 2) { prefix ^= active[i]; transformed[i] = prefix; }
      }
      for (unsigned reverse = 0; reverse < 2; ++reverse) {
        auto ordered = transformed;
        if (reverse) std::reverse(ordered.begin(), ordered.end());
        for (unsigned position : {0u, static_cast<unsigned>((active.size() + 1) / 2),
                                  static_cast<unsigned>(active.size())}) {
          bases = original.getBases();
          auto &output = bases[lane]; output.clear();
          for (unsigned i = 0; i <= ordered.size(); ++i) {
            if (i == position)
              for (unsigned j = 0; j < zeros; ++j) output.push_back({0});
            if (i < ordered.size()) output.push_back({ordered[i]});
          }
          emit(bases, "ordered-gray-zero-" + std::to_string(family) + "-" +
                      std::to_string(reverse) + "-" + std::to_string(position));
        }
      }
    }
  }
  // Resource-seam three-bit rotations: two high lane bits and low warp bit.
  // Register order is a separate two-point neighbourhood, not arbitrary rank!.
  const auto &warpBits = original.getBases().find(warp)->second;
  bool wideFanout = pointwiseFanout && !shortOwnership;
  if (wideFanout && laneBits.size() >= 2 && !warpBits.empty()) {
    for (unsigned rotation = 1; rotation <= 2; ++rotation) {
      bases = original.getBases();
      auto &a = bases[lane][laneBits.size() - 2];
      auto &b = bases[lane].back();
      auto &c = bases[warp][0];
      for (unsigned step = 0; step < rotation; ++step) {
        auto old = a; a = b; b = c; c = old;
      }
      emit(bases, "ordered-seam-cycle-" + std::to_string(rotation));
      if (bases[reg].size() >= 2) {
        std::swap(bases[reg][0], bases[reg][1]);
        emit(bases, "ordered-seam-cycle-register-adjacent-" + std::to_string(rotation));
      }
    }
  }
  const auto &naturalLanes = original.getBases().find(lane)->second;
  if (naturalLanes.empty()) return;
  // The seam is the adjacent high-lane/low-warp boundary, not every warp
  // bit. This source restriction controls scale before propagation; it is not
  // truncation of a larger generated candidate pool.
  if (wideFanout && !warpBits.empty()) {
    bases = original.getBases();
    std::swap(bases[lane].back(), bases[warp][0]);
    emit(bases, "ordered-lane-warp-seam-0");
    reverseActive(bases[reg]);
    emit(bases, "ordered-lane-warp-seam-register-reverse-0");
  }
}

// Directional exploration around an actual (possibly propagated) ownership.
// Move one bit between register and lane on two semantic axes; keep the
// contiguous footprint, ordered axes, CTA topology and warp factors intact.
void addFootprintAlternatives(CandidateSet &set, RankedTensorType type) {
  auto b = dyn_cast<BlockedEncodingAttr>(type.getEncoding());
  // The trade is between two real semantic axes. Broadcast/unit-axis views
  // are not an extra lane-allocation dimension; projected stores have their
  // own explicit compacting rule instead.
  if (!b || type.getRank() != 2 || type.getDimSize(0) <= 1 || type.getDimSize(1) <= 1) return;
  for (unsigned axis = 0; axis < 2; ++axis) {
    unsigned peer = 1 - axis;
    auto spt = llvm::to_vector(b.getSizePerThread());
    auto lanes = llvm::to_vector(b.getThreadsPerWarp());
    if (spt[axis] >= 2 && lanes[peer] >= 2) {
      spt[axis] /= 2; lanes[axis] *= 2; lanes[peer] /= 2;
      set.add(BlockedEncodingAttr::get(type.getContext(), spt, lanes,
                  b.getWarpsPerCTA(), b.getOrder(), b.getCTALayout()),
              "footprint-register-lane-step", 2);
    }
    spt = llvm::to_vector(b.getSizePerThread());
    lanes = llvm::to_vector(b.getThreadsPerWarp());
    if (lanes[axis] >= 2 && 2 * spt[axis] <= type.getDimSize(axis)) {
      spt[axis] *= 2; lanes[axis] /= 2; lanes[peer] *= 2;
      set.add(BlockedEncodingAttr::get(type.getContext(), spt, lanes,
                  b.getWarpsPerCTA(), b.getOrder(), b.getCTALayout()),
              "footprint-lane-register-step", 2);
    }
  }
}

// A packed-byte MMA stream has two finite memory endpoints: a coalesced
// wave-local transaction view, and the same view with its highest remaining
// non-contiguous register bits distributed over waves. Both keep lane order
// and the logical tile; they are not arbitrary lane/warp permutations.
void addMatrixByteFrontiers(CandidateSet &set, RankedTensorType type,
                            unsigned contiguousAxis) {
  if (type.getRank() != 2 || !type.getElementType().isIntOrFloat() ||
      type.getElementTypeBitWidth() != 8 || type.getDimSize(contiguousAxis) < 16) return;
  auto layout = cast<LayoutEncodingTrait>(type.getEncoding());
  SmallVector<unsigned> perThread(2, 1), order{contiguousAxis, 1 - contiguousAxis};
  perThread[contiguousAxis] = 16;
  auto local = BlockedEncodingAttr::get(type.getContext(), type.getShape(), perThread,
                                      order, 1, 64, layout.getCTALayout());
  auto linear = toLinearLayout(type.getShape(), local);
  auto original = toLinearLayout(type.getShape(), type.getEncoding());
  auto reg = StringAttr::get(type.getContext(), "register");
  auto warp = StringAttr::get(type.getContext(), "warp");
  auto bases = linear.getBases();
  auto &warps = bases[warp]; warps.clear();
  for (unsigned i = 0; i < original.getBases().find(warp)->second.size(); ++i)
    warps.push_back({0, 0});
  auto emit = [&](StringRef family) {
    set.add(LinearEncodingAttr::get(type.getContext(),
                LinearLayout(bases, linear.getOutDims(), true)), family, 2);
  };
  emit("matrix-byte-wave-local");
  auto &registers = bases[reg];
  unsigned other = 1 - contiguousAxis;
  SmallVector<unsigned> bits;
  for (unsigned i = 0; i < registers.size(); ++i)
    if (registers[i][contiguousAxis] == 0 && registers[i][other] > 0 &&
        llvm::isPowerOf2_32(registers[i][other])) bits.push_back(i);
  if (bits.empty()) return;
  // Both stable endpoints have a structural meaning: coarse record blocks
  // use the highest remaining bits; compact interleaving uses the lowest.
  // Keep all resource slots, including replicated warps, in their order.
  auto localRegisters = registers, localWarps = warps;
  for (bool compact : {false, true}) {
    registers = localRegisters; warps = localWarps;
    auto chosen = bits;
    llvm::stable_sort(chosen, [&](unsigned a, unsigned b) {
      return compact ? registers[a][other] < registers[b][other]
                     : registers[a][other] > registers[b][other];
    });
    chosen.resize(std::min(chosen.size(), warps.size()));
    llvm::sort(chosen);
    for (unsigned i = 0; i < chosen.size(); ++i) warps[i] = registers[chosen[i]];
    for (unsigned i : llvm::reverse(chosen)) registers.erase(registers.begin() + i);
    emit(compact ? "matrix-byte-warp-compact" : "matrix-byte-warp-partition");
  }
}

// A projected terminal output can have holes between its active lane bits.
// Compact those bits stably at the STORE boundary, retaining their order and
// all register/warp ownership. This is an actual relayout, not normalization
// for equivalence. In particular it must not retag the producer's parent.
void addTerminalProjectionAlternative(CandidateSet &set, RankedTensorType type) {
  if (type.getRank() != 1 || !isa<SliceEncodingAttr>(type.getEncoding())) return;
  auto slice = cast<SliceEncodingAttr>(type.getEncoding());
  if (auto parent = dyn_cast<BlockedEncodingAttr>(slice.getParent()); parent && parent.getSizePerThread().size() == 2)
    set.add(SliceEncodingAttr::get(type.getContext(), 1 - slice.getDim(), cast<DistributedEncodingTrait>(parent)),
            "terminal-sibling-projection", 1);
  auto original = toLinearLayout(type.getShape(), type.getEncoding());
  if (!original.isSurjective()) return;
  auto lane = StringAttr::get(type.getContext(), "lane");
  auto bases = original.getBases();
  auto &bits = bases[lane];
  auto previous = bits;
  std::stable_partition(bits.begin(), bits.end(), [](const auto &bit) { return bit[0] != 0; });
  if (bits == previous) return;
  set.add(LinearEncodingAttr::get(type.getContext(),
              LinearLayout(std::move(bases), original.getOutDims(), true)),
          "terminal-projection-compact", 1);
}

bool isAddressExtremaReduction(triton::ReduceOp reduce);

bool isSingleFloatSum(triton::ReduceOp reduce) {
  return reduce->getNumOperands() == 1 && reduce->getNumResults() == 1 &&
      getElementTypeOrSelf(reduce->getOperand(0).getType()).isFloat() &&
      reduce->getRegion(0).front().getOperations().size() == 2 &&
      isa<arith::AddFOp>(reduce->getRegion(0).front().front());
}

// Reduction-specific seeds supplement the common memory/ordered families.
// Preserve their coupled input/output relation, rather than independently
// choosing each port: row reductions use 128/256-bit accumulator
// groups; partial reductions use 64/128-bit groups. Keep the existing axis order
// and the native shape-aware lane allocator. Put partial-reduction warps on the
// reduced dimension, rather than enumerating every lane/warp factorization.
void addReductionAlternatives(CandidateSet &set, RankedTensorType type,
                              triton::ReduceOp reduce, unsigned waves) {
  // A max/min query selecting an address has no floating accumulator grain.
  // Its natural parent, payload projections and finite footprint neighbours
  // remain available. Integer sums and coupled argmax are different domains.
  if (isAddressExtremaReduction(reduce)) return;
  unsigned rank = type.getRank();
  if (!rank || rank > 3) return;
  auto layout = cast<LayoutEncodingTrait>(type.getEncoding());
  unsigned axis = reduce.getAxis();
  addRecordSubgroupAlternatives(set, type, waves, axis, "reduction-record-subgroup");
  if (auto mma = dyn_cast<AMDMfmaEncodingAttr>(layout)) {
    if (rank != 2) return;
    unsigned kept = 1 - axis;
    auto instruction = mma.getInstrShape();
    int64_t granule = instruction[kept];
    if (!mma.getTilesPerWarp().empty()) granule *= mma.getTilesPerWarp()[kept];
    unsigned useful = 1;
    while (useful < waves && useful * 2 <=
           static_cast<uint64_t>(llvm::divideCeil(type.getDimSize(kept), granule)))
      useful *= 2;
    SmallVector<unsigned> warps(2, 1);
    warps[kept] = useful; warps[axis] = waves / useful;
    set.add(AMDMfmaEncodingAttr::get(type.getContext(), mma.getVersion(), warps,
        mma.getInstrShape(), mma.getIsTransposed(), mma.getCTALayout(),
        mma.getTilesPerWarp(), mma.getElementBitWidth(), mma.getMmacLayout()),
        "reduction-mma-survivor", rank);
    return;
  }
  // Do not replace instruction-specific or sliced ownership with a generic
  // Blocked seed. Linear ownership from an allow-reorder full reduction can be
  // expressed with the same row candidates, using its sole axis.
  auto blocked = dyn_cast<BlockedEncodingAttr>(layout);
  if (!blocked && rank != 1) return;
  SmallVector<unsigned> order(rank);
  if (blocked) llvm::copy(blocked.getOrder(), order.begin());
  else std::iota(order.begin(), order.end(), 0u);
  unsigned bits = type.getElementType().getIntOrFloatBitWidth();
  auto emit = [&](ArrayRef<unsigned> perThread, StringRef family) {
    auto canonical = BlockedEncodingAttr::get(type.getContext(), type.getShape(),
        perThread, order, waves, 64, layout.getCTALayout());
    SmallVector<unsigned> warps(rank, 1);
    warps[axis] = waves;
    set.add(BlockedEncodingAttr::get(type.getContext(), perThread,
        canonical.getThreadsPerWarp(), warps, order, layout.getCTALayout()), family, rank);
    if (rank != 2 || waves == 1) return;
    // Independent kept coordinates may occupy different waves. Allocate
    // those waves FIRST, then enough lanes to cover the kept axis; remaining
    // lanes/registers reduce r. Moving WPC alone misses e.g. a 32-column,
    // grain-4 parent: W2 requires TPW=[16,4], WPC=[1,2].
    unsigned kept = 1 - axis;
    uint64_t groups = llvm::divideCeil(uint64_t(type.getDimSize(kept)),
                                     uint64_t(perThread[kept]));
    unsigned keptWaves = 1, keptLanes = 1;
    while (keptWaves < waves && keptWaves * 2 <= groups) keptWaves *= 2;
    if (keptWaves == 1) return;
    while (keptLanes < 64 && keptLanes * 2 <= llvm::divideCeil(groups, uint64_t(keptWaves)))
      keptLanes *= 2;
    SmallVector<unsigned> lanes(2, 1);
    lanes[kept] = keptLanes; lanes[axis] = 64 / keptLanes;
    warps[kept] = keptWaves; warps[axis] = waves / keptWaves;
    set.add(BlockedEncodingAttr::get(type.getContext(), perThread, lanes,
                warps, order, layout.getCTALayout()),
            (family + "-survivor").str(), rank);
  };
  // A complete scalar reduction may keep its IO grain and consume a
  // canonical input through an explicit conversion/view boundary. Supply this
  // endpoint even when the natural input already has a wider register grain.
  if (rank == 1) emit(SmallVector<unsigned>{1}, "reduction-scalar-input");
  auto grains = rank == 1 ? SmallVector<unsigned>{128, 256} :
                rank == 2 && isSingleFloatSum(reduce) ? SmallVector<unsigned>{128} : SmallVector<unsigned>{64, 128};
  for (unsigned registerBits : grains) {
    unsigned width = std::max(1u, registerBits / bits);
    // Seed widths are register granularities, not new tensor tiles.
    if (!llvm::isPowerOf2_32(width) || width > 8 || width > type.getDimSize(order[0])) continue;
    SmallVector<unsigned> perThread(rank, 1);
    perThread[order[0]] = width;
    emit(perThread, "reduction-register-vector-" + std::to_string(registerBits));
    // Partial, strided reductions can accumulate two rows locally while
    // retaining a transaction-sized kept-axis group. Mean-pooling evidence
    // needs [2,4], not only [1,4] or [4,1]. This is ONE extra reduction bit at
    // the 128-bit kept-axis source, not the product of register factors.
    if (rank == 2 && axis != order[0] && registerBits == 128 &&
        type.getElementType().isFloat() && type.getDimSize(axis) >= 2 &&
        width <= type.getDimSize(order[0])) {
      perThread[axis] = 2;
      emit(perThread, "reduction-kept-grain-local-pair");
    }
  }
  if (rank == 2 && blocked && isSingleFloatSum(reduce)) {
    // A wave can own a complete reduction while waves distribute kept
    // coordinates; any remaining columns stay in registers. RWKV's small
    // kept tile needs [1,1]/[64,1]/[1,W], not a transport grain on columns.
    unsigned kept = 1 - axis;
    auto perThread = blocked.getSizePerThread();
    uint64_t groups = llvm::divideCeil(uint64_t(type.getDimSize(kept)), uint64_t(perThread[kept]));
    unsigned keptWaves = 1;
    while (keptWaves < waves && keptWaves * 2 <= groups) keptWaves *= 2;
    SmallVector<unsigned> lanes(2, 1), warps(2, 1);
    lanes[axis] = 64; warps[kept] = keptWaves; warps[axis] = waves / keptWaves;
    set.add(BlockedEncodingAttr::get(type.getContext(), perThread, lanes,
                warps, order, layout.getCTALayout()), "reduction-wave-owned", 2);
  }
  // Strided partial reductions have two ownership directions: keep-column
  // transport (above), or one local pair on the reduced axis. The selected
  // mean/RWKV results support that extra reduction bit, not a second sweep of
  // all transport widths along a non-contiguous accumulator axis.
  if (rank > 1 && axis != order[0] && type.getDimSize(axis) >= 2) {
    SmallVector<unsigned> reducedRegisters(rank, 1);
    reducedRegisters[axis] = 2;
    emit(reducedRegisters, "reduction-axis-local-pair");
    // One symmetric Wave64 representative complements the natural lane
    // allocator: a 16-column RWKV reduction needs [2,1]/[8,8], whereas the
    // kept-axis-first allocator gives [2,1]/[4,16]. Keep this paired source
    // finite; do not multiply every grain by all lane factorizations.
    if (rank == 2 && type.getElementType().isFloat() &&
        type.getDimSize(0) >= 8 && type.getDimSize(1) >= 8) {
      SmallVector<unsigned> warps(2, 1);
      warps[axis] = waves;
      set.add(BlockedEncodingAttr::get(type.getContext(), reducedRegisters,
                  {8, 8}, warps, order, layout.getCTALayout()),
              "reduction-axis-local-pair-balanced-lanes", 2);
    }
  }
}

// A dot fed by real global loads is a structural corridor: the useful MMA
// warp split is constrained by the M/N tile coverage, while each operand may
// retain its own row/column ownership.  This deliberately emits at most the
// coverage-oriented parents plus one-bit neighbours at a replication boundary;
// it is not a general MMA factor sweep.
bool hasGlobalLoadProducer(Value value) {
  SmallVector<Value> pending{value};
  llvm::SmallSetVector<Value, 16> seen;
  while (!pending.empty()) {
    Value current = pending.pop_back_val();
    if (!seen.insert(current)) continue;
    Operation *producer = current.getDefiningOp();
    if (!producer) continue;
    if (auto load = dyn_cast<LoadOp>(producer)) {
      auto pointer = dyn_cast<triton::PointerType>(
          getElementTypeOrSelf(load.getPtr().getType()));
      if (pointer && pointer.getAddressSpace() != 3) return true;
      continue;
    }
    if (isa<triton::hcugpu::BufferLoadOp>(producer)) return true;
    if (producer->hasTrait<OpTrait::Elementwise>() ||
        isa<ConvertLayoutOp, triton::TransOp, triton::ReshapeOp,
            triton::ExpandDimsOp, triton::BroadcastOp>(producer))
      llvm::append_range(pending, producer->getOperands());
  }
  return false;
}

void addMmaLoadAlternatives(CandidateSet &set, RankedTensorType type,
                            AMDMfmaEncodingAttr current, Operation *dot,
                            unsigned waves) {
  if (type.getRank() != 2 || current.getWarpsPerCTA().size() != 2 ||
      current.getInstrShape().size() < 2)
    return;
  SmallVector<int64_t> granule{current.getInstrShape()[0],
                               current.getInstrShape()[1]};
  if (!current.getTilesPerWarp().empty() &&
      current.getTilesPerWarp().size() >= 2)
    for (unsigned axis = 0; axis < 2; ++axis)
      granule[axis] *= current.getTilesPerWarp()[axis];
  auto usefulFactor = [&](int64_t extent, int64_t tile) {
    unsigned useful = 1;
    int64_t tiles = llvm::divideCeil(extent, std::max<int64_t>(1, tile));
    while (useful * 2 <= waves && useful * 2 <= tiles) useful *= 2;
    return useful;
  };
  unsigned rowWarps = usefulFactor(type.getDimSize(0), granule[0]);
  unsigned colWarps = usefulFactor(type.getDimSize(1), granule[1]);
  auto emit = [&](unsigned row, StringRef family) {
    if (!row || waves % row) return;
    SmallVector<unsigned> warps{row, waves / row};
    if (warps == current.getWarpsPerCTA()) return;
    set.add(AMDMfmaEncodingAttr::get(
                type.getContext(), current.getVersion(), warps,
                current.getInstrShape(), current.getIsTransposed(),
                current.getCTALayout(), current.getTilesPerWarp(),
                current.getElementBitWidth(), current.getMmacLayout()),
            family, type.getRank());
  };
  // One choice follows useful M coverage, the other follows useful N
  // coverage. CandidateSet merges physically identical source expressions.
  if (hasGlobalLoadProducer(dot->getOperand(0)) || hasGlobalLoadProducer(dot->getOperand(1))) {
    emit(rowWarps, "mma-load-balanced");
    emit(waves / colWarps, "mma-load-balanced");
  } else {
    // The same output tile remains visible after operand staging in LDS.
    // Instruction coverage is independent of whether the global producer is
    // still on the SSA path. Retain the finite M/N saturation endpoints at
    // the late stage; a single replicated-warp neighbour cannot reach them.
    emit(rowWarps, "mma-tile-coverage");
    emit(waves / colWarps, "mma-tile-coverage");
  }
  // A saturated instruction axis is not a legality/performance cutoff.
  // For a [16,64] accumulator, [1,4] -> [2,2] introduces a replicated row
  // warp but is a measured useful layout. Explore ONE resource-bit transfer
  // at that boundary, preserving instruction shape, tiles, mmac and operands.
  // Shared/dot-chain operands need the same boundary alternative; their
  // coupled native relation, not global-load ancestry, decides legality.
  // Fully populated larger tiles keep their coverage sources; do not add an
  // unconditional warp-factor product to every MMA.
  auto natural = current.getWarpsPerCTA();
  SmallVector<unsigned> useful{rowWarps, colWarps};
  for (unsigned axis = 0; axis < 2; ++axis) {
    unsigned peer = 1 - axis;
    if (natural[peer] < 2) continue;
    SmallVector<unsigned> neighbour{natural[0], natural[1]};
    neighbour[axis] *= 2; neighbour[peer] /= 2;
    bool boundary = natural[0] > useful[0] || natural[1] > useful[1] ||
                    neighbour[0] > useful[0] || neighbour[1] > useful[1];
    if (boundary) emit(neighbour[0], "mma-replication-warp-step");
  }
}

bool isGlobalIndexLoad(Operation *op) {
  if (isa<triton::hcugpu::BufferLoadOp>(op)) return true;
  auto load = dyn_cast<LoadOp>(op);
  if (!load) return false;
  Type type = load.getPtr().getType();
  if (auto tensor = dyn_cast<RankedTensorType>(type)) type = tensor.getElementType();
  auto pointer = dyn_cast<triton::PointerType>(type);
  return pointer && pointer.getAddressSpace() != 3;
}

bool isIntegerExtremaReduction(triton::ReduceOp reduce) {
  if (reduce->getNumOperands() != 1 || reduce->getNumResults() != 1 ||
      !getElementTypeOrSelf(reduce->getOperand(0).getType()).isIntOrIndex()) return false;
  Block &body = reduce->getRegion(0).front();
  if (body.getOperations().size() != 2 || body.getNumArguments() != 2) return false;
  Operation &combine = body.front();
  if (!isa<arith::MaxSIOp, arith::MaxUIOp, arith::MinSIOp, arith::MinUIOp>(&combine) ||
      combine.getOperand(0) != body.getArgument(0) ||
      combine.getOperand(1) != body.getArgument(1)) return false;
  return body.getTerminator()->getOperand(0) == combine.getResult(0);
}

// Metadata candidates require an actual address OR memory-predicate use.
// A route may be folded out of the address while still controlling its mask.
// Neither integer dtype alone nor a reduction count is a metadata certificate.
bool isTensorIndexProducer(Value value) {
  SmallVector<Value> pending{value};
  llvm::SmallSetVector<Value, 16> seen;
  while (!pending.empty()) {
    Value current = pending.pop_back_val();
    if (!seen.insert(current)) continue;
    for (Operation *user : current.getUsers()) {
      if (auto add = dyn_cast<triton::AddPtrOp>(user)) {
        if (add->getOperand(1) == current) return true;
      } else if (auto load = dyn_cast<triton::LoadOp>(user)) {
        if (load.getMask() == current) return true;
      } else if (auto store = dyn_cast<triton::StoreOp>(user)) {
        if (store.getMask() == current) return true;
      } else if (auto load = dyn_cast<triton::hcugpu::BufferLoadOp>(user)) {
        if (load.getOffsets() == current || load.getMask() == current) return true;
      } else if (auto store = dyn_cast<triton::hcugpu::BufferStoreOp>(user)) {
        if (store.getOffsets() == current || store.getMask() == current) return true;
      } else if (auto reduce = dyn_cast<triton::ReduceOp>(user)) {
        // A batch-ID lookup can pass through max/min before becoming a
        // pointer offset. Do not stop there and accidentally treat the load
        // as an independently tunable payload stream. Sum/count and coupled
        // argmax remain collective boundaries.
        if (isIntegerExtremaReduction(reduce)) pending.push_back(reduce->getResult(0));
      } else if (user->hasTrait<OpTrait::Elementwise>() ||
                 isa<ConvertLayoutOp, triton::ExpandDimsOp, triton::BroadcastOp,
                     triton::TransOp, triton::ReshapeOp>(user)) {
        for (Value result : user->getResults())
          if (auto type = dyn_cast<RankedTensorType>(result.getType());
              type && type.getElementType().isIntOrIndex())
            pending.push_back(result);
      }
    }
  }
  return false;
}

bool isAddressExtremaReduction(triton::ReduceOp reduce) {
  return isIntegerExtremaReduction(reduce) && isTensorIndexProducer(reduce->getResult(0));
}

// The official MMA is the baseline. Also consider the partition that covers
// the most instruction tiles, then minimizes the aspect ratio of each wave's
// work. Prefer M on an exact tie, as in the former gfx936 MMA heuristic.
AMDMfmaEncodingAttr balancedMmaPartition(RankedTensorType type,
                                         AMDMfmaEncodingAttr mma) {
  auto warps = mma.getWarpsPerCTA();
  if (type.getRank() != 2 || warps.size() != 2)
    return {};
  auto tiles = mma.getTilesPerWarp();
  int64_t tileM = mma.getInstrShape()[0] * (tiles.empty() ? 1 : tiles[0]);
  int64_t tileN = mma.getInstrShape()[1] * (tiles.empty() ? 1 : tiles[1]);
  int64_t rows = llvm::divideCeil(type.getDimSize(0), tileM);
  int64_t cols = llvm::divideCeil(type.getDimSize(1), tileN);
  unsigned waves = warps[0] * warps[1];
  unsigned bestM = 1;
  int64_t bestUseful = -1, bestLong = 1, bestShort = 1;
  for (unsigned wm = 1; wm <= waves; wm *= 2) {
    unsigned wn = waves / wm;
    int64_t useful = std::min<int64_t>(rows, wm) * std::min<int64_t>(cols, wn);
    int64_t m = llvm::divideCeil(rows, wm) * tileM;
    int64_t n = llvm::divideCeil(cols, wn) * tileN;
    auto [shortSide, longSide] = std::minmax(m, n);
    if (useful > bestUseful ||
        (useful == bestUseful && longSide * bestShort <= bestLong * shortSide)) {
      bestM = wm;
      bestUseful = useful;
      bestLong = longSide;
      bestShort = shortSide;
    }
  }
  if (bestM == warps[0])
    return {};
  return AMDMfmaEncodingAttr::get(
      type.getContext(), mma.getVersion(), {bestM, waves / bestM},
      mma.getInstrShape(), mma.getIsTransposed(), mma.getCTALayout(), tiles,
      mma.getElementBitWidth(), mma.getMmacLayout());
}

// Follow only shape/axis-preserving pointwise transfers. A matrix consumer
// reduction can justify ONE survivor-oriented MMA alternative even when the
// existing conversion before the reduction uses a Blocked encoding. Do not
// sweep MMA factors or infer axes across transpose/reshape/another dot.
triton::ReduceOp pointwiseReductionUser(Value value) {
  // A tail dot must not independently change a real upstream dot's warp ABI.
  Operation *owner = value.getDefiningOp();
  SmallVector<Value> inputs(owner->getOperands());
  llvm::SmallSetVector<Value, 16> visitedInputs;
  while (!inputs.empty()) {
    Value input = inputs.pop_back_val();
    if (!visitedInputs.insert(input)) continue;
    Operation *producer = input.getDefiningOp();
    if (!producer || producer->getParentRegion() != owner->getParentRegion()) continue;
    if (isa<triton::DotOp, triton::DotScaledOp>(producer)) return {};
    if (producer->hasTrait<OpTrait::Elementwise>() ||
        isa<ConvertLayoutOp, triton::TransOp, triton::ReshapeOp>(producer))
      llvm::append_range(inputs, producer->getOperands());
  }
  SmallVector<Value> pending{value};
  llvm::SmallSetVector<Value, 16> seen;
  triton::ReduceOp found;
  auto shape = cast<RankedTensorType>(value.getType()).getShape();
  while (!pending.empty()) {
    Value current = pending.pop_back_val();
    if (!seen.insert(current)) continue;
    for (Operation *user : current.getUsers()) {
      if (auto reduce = dyn_cast<triton::ReduceOp>(user)) {
        if (found && found.getAxis() != reduce.getAxis()) return {};
        found = reduce;
      } else if (isa<triton::DotOp, triton::DotScaledOp>(user)) {
        // Keep real chain-dot warp coupling untouched.
        return {};
      } else if (user->hasTrait<OpTrait::Elementwise>() || isa<ConvertLayoutOp>(user)) {
        for (Value result : user->getResults())
          if (auto type = dyn_cast<RankedTensorType>(result.getType());
              type && type.getShape() == shape)
            pending.push_back(result);
      }
    }
  }
  return found;
}

bool isUnaryNumericCast(Operation *op) {
  if (!op || op->getNumOperands() != 1 || op->getNumResults() != 1 ||
      op->getNumRegions() || !isMemoryEffectFree(op))
    return false;
  StringRef name = op->getName().getStringRef();
  return name == "arith.truncf" || name == "arith.trunci" ||
         name == "arith.extf" || name == "arith.extsi" ||
         name == "arith.extui" || name == "tt.fp_to_fp" ||
         name == "tt.bitcast";
}

class WidthAwareLayoutConvert : public RewritePattern {
public:
  explicit WidthAwareLayoutConvert(MLIRContext *context)
      : RewritePattern(MatchAnyOpTypeTag(), 1, context) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    if (op->hasAttr("hcu.layout.frozen") ||
        llvm::any_of(op->getOperands(), [](Value v) {
          Operation *producer = v.getDefiningOp();
          return producer && producer->hasAttr("hcu.layout.frozen");
        }))
      return failure();
    // Cast(convert(x)): put a narrowing cast before the conversion. Require
    // a single-use conversion so that this cannot add a second data movement
    // while the original wider conversion remains live for another consumer.
    if (isUnaryNumericCast(op)) {
      auto cvt = op->getOperand(0).getDefiningOp<ConvertLayoutOp>();
      auto before = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      auto after = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      if (cvt && cvt.getResult().hasOneUse() && before && after &&
          before.getShape() == after.getShape() &&
          before.getEncoding() == after.getEncoding() &&
          before.getElementType().isIntOrFloat() && after.getElementType().isIntOrFloat() &&
          before.getElementTypeBitWidth() > after.getElementTypeBitWidth() &&
          after.getElementTypeBitWidth() >= 8) {
        auto source = cvt.getSrc();
        auto sourceType = cast<RankedTensorType>(source.getType());
        Operation *narrow = rewriter.clone(*op);
        narrow->setOperand(0, source);
        narrow->getResult(0).setType(after.cloneWithEncoding(sourceType.getEncoding()));
        auto replacement = ConvertLayoutOp::create(rewriter, op->getLoc(), after,
                                                    narrow->getResult(0));
        rewriter.replaceOp(op, replacement.getResult());
        return success();
      }
    }
    // Convert(cast(x)): put the conversion before widening, including the
    // byte-preserving int8->FP8 bitcast. Cast attributes/order are unchanged.
    if (auto cvt = dyn_cast<ConvertLayoutOp>(op)) {
      Operation *castOp = cvt.getSrc().getDefiningOp();
      if (!isUnaryNumericCast(castOp) || !castOp->getResult(0).hasOneUse())
        return failure();
      auto before = dyn_cast<RankedTensorType>(castOp->getOperand(0).getType());
      auto after = dyn_cast<RankedTensorType>(castOp->getResult(0).getType());
      if (!before || !after || before.getShape() != after.getShape() ||
          before.getEncoding() != after.getEncoding() ||
          !before.getElementType().isIntOrFloat() || !after.getElementType().isIntOrFloat())
        return failure();
      unsigned sourceBits = before.getElementTypeBitWidth();
      unsigned resultBits = after.getElementTypeBitWidth();
      bool byteBitcast = castOp->getName().getStringRef() == "tt.bitcast" &&
          before.getElementType().isInteger(8) && isa<FloatType>(after.getElementType()) &&
          resultBits == 8;
      if (sourceBits < 8 || !(sourceBits < resultBits || byteBitcast))
        return failure();
      auto destination = cvt.getType().getEncoding();
      auto moved = ConvertLayoutOp::create(rewriter, op->getLoc(),
                                            before.cloneWithEncoding(destination),
                                            castOp->getOperand(0));
      Operation *widen = rewriter.clone(*castOp);
      widen->setOperand(0, moved.getResult());
      widen->getResult(0).setType(cvt.getType());
      rewriter.replaceOp(op, widen->getResult(0));
      return success();
    }
    return failure();
  }
};
} // namespace

bool supportsHcuAtomicLayout(Operation *op) {
  auto atomic = dyn_cast<triton::AtomicRMWOp>(op);
  if (!atomic || atomic.getAtomicRmwOp() != triton::RMWOp::ADD ||
      atomic.getSem() != triton::MemSemantic::RELAXED) return false;
  // The operation's inter-element serialization is unspecified. A used return
  // value must travel with its own logical address/increment/mask; inference
  // therefore changes all four ports together. Integer ADD is exact modulo
  // its width, unlike floating reassociation or stronger-order atomics.
  auto type = dyn_cast<RankedTensorType>(atomic.getVal().getType());
  auto pointers = dyn_cast<RankedTensorType>(atomic.getPtr().getType());
  if (!type || !pointers || !type.getElementType().isInteger(32) ||
      type.getShape() != pointers.getShape()) return false;
  auto pointer = dyn_cast<triton::PointerType>(pointers.getElementType());
  return pointer && pointer.getAddressSpace() == 3 &&
         pointer.getPointeeType() == type.getElementType();
}

std::string hcuLayoutModuleFingerprint(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream);
  stream.flush();
  llvm::SHA256 hash;
  hash.update(text);
  auto bytes = hash.final();
  return llvm::toHex(ArrayRef<uint8_t>(bytes), true);
}

bool supportsHcuPointwiseTopology(ModuleOp module) {
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  auto lanes = module->getAttrOfType<IntegerAttr>("ttg.threads-per-warp");
  auto ctas = module->getAttrOfType<IntegerAttr>("ttg.num-ctas");
  if (!target || target.getValue() != "hip:gfx936" || !lanes || lanes.getInt() != 64 ||
      (ctas && ctas.getInt() != 1)) return false;
  bool supported = true;
  auto checkType = [&](Type type) {
    if (auto tensor = dyn_cast<RankedTensorType>(type)) {
      auto blocked = dyn_cast_or_null<BlockedEncodingAttr>(tensor.getEncoding());
      supported &= tensor.getRank() == 1 && blocked && blocked.getRank() == 1;
      if (auto pointer = dyn_cast<triton::PointerType>(tensor.getElementType()))
        supported &= pointer.getAddressSpace() != 3;
    } else if (auto pointer = dyn_cast<triton::PointerType>(type)) {
      supported &= pointer.getAddressSpace() != 3 && pointer.getPointeeType().isIntOrFloat();
    } else {
      supported &= type.isIntOrFloat() || type.isIndex();
    }
  };
  module.walk([&](Operation *op) {
    StringRef name = op->getName().getStringRef();
    bool pointwise = name.starts_with("arith.") || name.starts_with("math.") ||
        isa<ModuleOp, triton::FuncOp, triton::ReturnOp, LoadOp, StoreOp, AddPtrOp,
            SplatOp, MakeRangeOp, ConvertLayoutOp, GetProgramIdOp, GetNumProgramsOp,
            scf::ForOp, scf::IfOp, scf::WhileOp, scf::YieldOp, scf::ConditionOp,
            cf::BranchOp, cf::CondBranchOp,
            triton::hcugpu::BufferLoadOp, triton::hcugpu::BufferStoreOp>(op);
    supported &= pointwise;
    for (Type type : op->getOperandTypes()) checkType(type);
    for (Type type : op->getResultTypes()) checkType(type);
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (BlockArgument argument : block.getArguments()) checkType(argument.getType());
  });
  return supported;
}

llvm::Expected<ModuleOp> retargetHcuPointwiseTopology(ModuleOp module, unsigned numWarps) {
  if (!numWarps || numWarps > 16 || !llvm::isPowerOf2_32(numWarps) ||
      !supportsHcuPointwiseTopology(module))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
        "Encoded topology changes require rank-one Blocked pointwise gfx936/Wave64 IR");
  OwningOpRef<ModuleOp> clone(cast<ModuleOp>(module->clone()));
  // Rank one has one warp factor: preserve SPT, ordered lane bits and CTA
  // ownership, and replace only that factor. Shape, dtype, SSA, masks, scalar
  // loop fields and every memory operation remain unchanged. Implicit
  // registers cover coordinates no longer owned by warps (or vice versa).
  AttrTypeReplacer replacer;
  replacer.addReplacement([&](BlockedEncodingAttr encoding) -> Attribute {
    if (encoding.getRank() != 1) return encoding;
    return BlockedEncodingAttr::get(module.getContext(), encoding.getSizePerThread(),
        encoding.getThreadsPerWarp(), {numWarps}, encoding.getOrder(), encoding.getCTALayout());
  });
  replacer.recursivelyReplaceElementsIn(*clone, /*replaceAttrs=*/true,
                                      /*replaceLocs=*/false, /*replaceTypes=*/true);
  // Constant payloads are inherent properties, not ordinary discardable
  // attributes visited by AttrTypeReplacer. Reshape only their encoded type;
  // element shape/type and the exact stored bit pattern are unchanged.
  (*clone).walk([&](arith::ConstantOp constant) {
    auto type = dyn_cast<RankedTensorType>(constant.getType());
    auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
    if (type && dense) constant.setValueAttr(dense.reshape(type));
  });
  (*clone)->setAttr("ttg.num-warps", IntegerAttr::get(IntegerType::get(module.getContext(), 32), numWarps));
  if (failed(verify(*clone)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Retargeted pointwise snapshot failed verification");
  return clone.release();
}

llvm::Expected<ModuleOp> prepareHcuLayoutModule(ModuleOp module) {
  OwningOpRef<ModuleOp> clone(cast<ModuleOp>(module->clone()));
  if (auto error = prepareHcuLayoutModuleInPlace(*clone)) return std::move(error);
  return clone.release();
}

llvm::Error prepareHcuLayoutModuleInPlace(ModuleOp module) {
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  if (!target || target.getValue() != "hip:gfx936")
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "HCU preparation requires gfx936");
  RewritePatternSet patterns(module.getContext());
  patterns.add<WidthAwareLayoutConvert>(module.getContext());
  ConvertLayoutOp::getCanonicalizationPatterns(patterns, module.getContext());
  if (failed(applyPatternsGreedily(module, std::move(patterns))) || failed(verify(module)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Width-aware preparation failed verification");
  return llvm::Error::success();
}

llvm::Error checkHcuLayoutConfig(Operation *op, ArrayRef<Attribute> operands,
                               ArrayRef<Attribute> results) {
  // A pure dead operation (including one inside a dead region) never reaches
  // its LLVM pattern. Do not reject a compilable plan for such an interface.
  for (Operation *owner = op; owner && !isa<FuncOp, ModuleOp>(owner);
       owner = owner->getParentOp())
    if (isOpTriviallyDead(owner)) return llvm::Error::success();
  auto unsupported = [&](StringRef reason) {
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
        "HCU layout capability: %s: %s", op->getName().getStringRef().str().c_str(),
        reason.str().c_str());
  };
  // MLS reads dispatch to a dedicated instruction. Keep the already
  // specialized result and allow another encoding on an external use.
  if (auto read = dyn_cast<LocalLoadOp>(op)) {
    if (isa<HCUMlsSharedEncodingAttr>(read.getSrc().getType().getEncoding())) {
      auto encoding = read.getType().getEncoding();
      auto dot = dyn_cast_or_null<DotOperandEncodingAttr>(encoding);
      if (!dot || !isa<AMDMfmaEncodingAttr>(dot.getParent()) ||
          results.size() != 1 || results.front() != encoding)
        return unsupported("MLS local_load requires its specialized MFMA dot operand");
    }
  }
  // Analysis/Utility.cpp: ScanLoweringHelper::isSupported tests the nominal
  // encoding, not its LinearLayout. All Blocked geometries remain admissible.
  if (isa<ScanOp>(op)) {
    for (Attribute encoding : operands)
      if (encoding && !isa<BlockedEncodingAttr>(encoding))
        return unsupported("scan requires Blocked encoding at the operation boundary");
    for (Attribute encoding : results)
      if (encoding && !isa<BlockedEncodingAttr>(encoding))
        return unsupported("scan requires Blocked encoding at the operation boundary");
  }
  if (auto reduce = dyn_cast<ReduceOp>(op)) {
    for (Attribute encoding : operands)
      if (encoding && getCTASplitNum(encoding)[reduce.getAxis()] != 1)
        return unsupported("cross-CTA reduction is not supported");
    // Result Slice/parent/axis are already enforced by ReduceOp type inference
    // and the IR verifier; they are not another backend capability restriction.
  }
  // TritonHCUGPUToLLVM/DotOpToLLVM.cpp dispatches on the result encoding.
  // Instruction geometry, operand identity/kWidth and dtype stay with the
  // existing dot verifier and the fixed instruction family in inference.
  if (isa<DotOp, DotScaledOp>(op) && !results.empty()) {
    Attribute encoding = results.front();
    bool matrix = isa_and_nonnull<AMDMfmaEncodingAttr, AMDWmmaEncodingAttr>(encoding);
    if (!matrix && !(isa<DotOp>(op) && isa_and_nonnull<BlockedEncodingAttr>(encoding)))
      return unsupported("dot result has no HCU instruction lowering");
  }
  // The array-constant LLVM pattern requires all literals per thread, but
  // folding/DCE can remove that operation first. Applying its local packing
  // requirement here would reject valid kernels; leave it to the real pattern.
  return llvm::Error::success();
}

// Keep typed constraints in the private IR so cloning carries them to every
// unrolled instance. The key is structural, never an operation serial number.
// In particular this does not pin SSA names or inhibit CSE of identical plans.
static ArrayAttr frozenSignature(Operation *op, ArrayAttr expected = {}) {
  SmallVector<Attribute> attrs;
  auto *ctx = op->getContext();
  attrs.push_back(StringAttr::get(ctx, op->getName().getStringRef()));
  // Software pipelining can append new state. Freeze the original field
  // count as well as its indexed types. Never match a moved or lost field by
  // searching for the same type elsewhere in the expanded signature.
  bool loop = isa<scf::ForOp>(op);
  bool yield = isa<scf::YieldOp>(op) && isa<scf::ForOp>(op->getParentOp());
  bool load = isa<LoadOp>(op);
  unsigned fields = loop ? op->getNumResults() : op->getNumOperands();
  if (loop || yield || load) {
    if (expected) {
      if (expected.size() < 2)
        return {};
      auto arity = dyn_cast<IntegerAttr>(expected[1]);
      if (!arity || arity.getInt() < 0 || arity.getInt() > fields)
        return {};
      if (load && fields != arity.getInt()) {
        // Predicate insertion may add an i1 mask to an unmasked load.
        auto read = cast<LoadOp>(op);
        auto result = dyn_cast<RankedTensorType>(read.getType());
        auto mask = read.getMask() ? dyn_cast<RankedTensorType>(read.getMask().getType())
                                   : RankedTensorType{};
        if (arity.getInt() != 1 || fields != 2 || !result || !mask ||
            !mask.getElementType().isInteger(1) || mask.getShape() != result.getShape() ||
            mask.getEncoding() != result.getEncoding())
          return {};
      }
      fields = arity.getInt();
    }
    attrs.push_back(IntegerAttr::get(IntegerType::get(ctx, 32), fields));
  }
  auto append = [&](TypeRange types, unsigned limit) {
    for (auto [index, type] : llvm::enumerate(types)) {
      if (index >= limit)
        break;
      if (!isa<RankedTensorType>(type))
        continue;
      attrs.push_back(IntegerAttr::get(IntegerType::get(ctx, 32), index));
      attrs.push_back(TypeAttr::get(type));
    }
    attrs.push_back(UnitAttr::get(ctx));
  };
  append(op->getOperandTypes(), loop ? 3 + fields : fields);
  append(op->getResultTypes(), loop ? fields : op->getNumResults());
  for (Region &region : op->getRegions())
    for (Block &block : region)
      append(block.getArgumentTypes(), loop ? 1 + fields : block.getNumArguments());
  return ArrayAttr::get(ctx, attrs);
}

void freezeHcuLayoutPorts(Operation *op) {
  op->setAttr("hcu.layout.frozen", frozenSignature(op));
}

llvm::Error checkFrozenHcuLayoutPorts(Operation *root) {
  Operation *mismatch = nullptr;
  root->walk([&](Operation *op) -> WalkResult {
    auto signature = op->getAttrOfType<ArrayAttr>("hcu.layout.frozen");
    // A replacement instruction, e.g. buffer_load, uses different operand
    // indices. Its logical roles are checked by the origin-based audit.
    if (signature && !signature.empty() &&
        signature[0] == op->getName().getIdentifier() &&
        signature != frozenSignature(op, signature)) {
      mismatch = op;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (mismatch)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
        "Frozen layout changed at %s", mismatch->getName().getStringRef().str().c_str());
  return llvm::Error::success();
}

namespace {
class LayoutTrace final : public PassInstrumentation {
public:
  explicit LayoutTrace(std::shared_ptr<std::string> first) : first(std::move(first)) {}
  void runAfterPass(Pass *pass, Operation *op) override {
    // Nested passes may run in parallel, on a function rather than a module.
    std::lock_guard<std::mutex> lock(mutex);
    if (!first->empty()) return;
    std::string name = pass->getArgument().str();
    unsigned occurrence = ++counts[name];
    if (auto error = checkFrozenHcuLayoutPorts(op))
      *first = name + "#" + std::to_string(occurrence) + ": " +
               llvm::toString(std::move(error));
  }
private:
  std::mutex mutex;
  llvm::StringMap<unsigned> counts;
  std::shared_ptr<std::string> first;
};
} // namespace

std::shared_ptr<std::string> traceFrozenHcuLayouts(PassManager &pm) {
  auto first = std::make_shared<std::string>();
  pm.addInstrumentation(std::make_unique<LayoutTrace>(first));
  return first;
}

llvm::Error checkHcuLayoutCapabilities(ModuleOp module) {
  if (module->hasAttr("hcu.layout.candidate"))
    if (auto error = checkFrozenHcuLayoutPorts(module)) return error;
  llvm::Error result = llvm::Error::success();
  module.walk([&](Operation *op) -> WalkResult {
    SmallVector<Attribute> inputs, outputs;
    auto append = [](TypeRange types, SmallVectorImpl<Attribute> &encodings) {
      for (Type type : types) {
        auto tensor = dyn_cast<RankedTensorType>(type);
        encodings.push_back(tensor ? tensor.getEncoding() : Attribute{});
      }
    };
    append(op->getOperandTypes(), inputs);
    append(op->getResultTypes(), outputs);
    if (auto error = checkHcuLayoutConfig(op, inputs, outputs)) {
      result = llvm::joinErrors(std::move(result), std::move(error));
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return result;
}

unsigned reconcileHcuLayoutCasts(ModuleOp module) {
  SmallVector<UnrealizedConversionCastOp> bridges;
  module.walk([&](UnrealizedConversionCastOp cast) {
    if (cast.getNumOperands() == 1 && cast.getNumResults() == 1 &&
        isa<RankedTensorType>(cast.getOperand(0).getType()) &&
        isa<RankedTensorType>(cast.getResult(0).getType())) bridges.push_back(cast);
  });
  unsigned reconciled = 0;
  for (auto bridge : bridges) {
    auto before = cast<RankedTensorType>(bridge.getOperand(0).getType());
    auto after = cast<RankedTensorType>(bridge.getResult(0).getType());
    if (!before.hasStaticShape() || before.getShape() != after.getShape() ||
        before.getElementType() != after.getElementType() ||
        !isa_and_nonnull<DistributedEncodingTrait>(before.getEncoding()) ||
        !isa_and_nonnull<DistributedEncodingTrait>(after.getEncoding()) ||
        toLinearLayout(before) != toLinearLayout(after)) continue;
    auto input = bridge.getOperand(0).getDefiningOp<UnrealizedConversionCastOp>();
    if (!input || input.getNumOperands() != 1 || input.getNumResults() != 1 ||
        isa<RankedTensorType>(input.getOperand(0).getType())) continue;
    // Do not infer data movement from equal LLVM struct sizes. The exact
    // physical proof above is required before bypassing this ABI -> tensor A
    // -> tensor B -> ABI chain. Dot instruction metadata has already lowered.
    for (Operation *user : llvm::to_vector(bridge.getResult(0).getUsers())) {
      auto output = dyn_cast<UnrealizedConversionCastOp>(user);
      if (!output || output.getNumOperands() != 1 || output.getNumResults() != 1 ||
          output.getResult(0).getType() != input.getOperand(0).getType()) continue;
      output.getResult(0).replaceAllUsesWith(input.getOperand(0));
      output.erase();
      ++reconciled;
    }
    if (bridge->use_empty()) bridge.erase();
    if (input->use_empty()) input.erase();
  }
  return reconciled;
}

llvm::Expected<HcuStaticPackingResult> canonicalizeHcuPhysicalEncodings(ModuleOp module) {
  if (failed(verify(module)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Physical encoding normalization requires verified IR");
  if (auto error = checkHcuLayoutCapabilities(module)) return std::move(error);
  const std::string sourceFingerprint = hcuLayoutModuleFingerprint(module);
  Object proof{{"schema", "hcu-physical-encoding-normalization.v1"},
      {"source_fingerprint", sourceFingerprint},
      {"changed", false}, {"ordered_resource_maps_preserved", true},
      {"shapes_dtypes_and_memory_operations_preserved", true},
      {"resource_slots_deleted_or_sorted", false}, {"gpu_correctness_checked", false}};
  auto finish = [&](ModuleOp result, StringRef fingerprint) {
    proof["transformed_fingerprint"] = fingerprint;
    return HcuStaticPackingResult{result, llvm::formatv("{0}", llvm::json::Value(std::move(proof))).str()};
  };
  auto retain = [&]() {
    return finish(cast<ModuleOp>(module->clone()), sourceFingerprint);
  };
  if (module->hasAttr("hcu.layout.candidate")) {
    proof["reason"] = "retain frozen nominal interfaces";
    return retain();
  }
  // Tensor ABI types are nominal contracts. Ordinary kernel arguments are
  // pointers/scalars/descriptors, and need no ABI rewrite for this operation.
  for (auto function : module.getOps<triton::FuncOp>())
    if (llvm::any_of(function.getArgumentTypes(), [](Type t) { return isa<RankedTensorType>(t); }) ||
        llvm::any_of(function.getFunctionType().getResults(), [](Type t) { return isa<RankedTensorType>(t); })) {
      proof["reason"] = "tensor ABI retained";
      return retain();
    }
  auto tensorTypes = [](ModuleOp source) {
    SmallVector<RankedTensorType> types;
    auto append = [&](Type type) {
      auto tensor = dyn_cast<RankedTensorType>(type);
      if (tensor && isa_and_nonnull<DistributedEncodingTrait>(tensor.getEncoding()))
        types.push_back(tensor);
    };
    source.walk([&](Operation *op) {
      for (Type type : op->getOperandTypes()) append(type);
      for (Type type : op->getResultTypes()) append(type);
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (BlockArgument argument : block.getArguments()) append(argument.getType());
    });
    return types;
  };
  auto original = tensorTypes(module);
  llvm::DenseMap<Attribute, SmallVector<int64_t>> extents;
  for (RankedTensorType type : original) {
    Attribute encoding = type.getEncoding();
    if (!isa<BlockedEncodingAttr, LinearEncodingAttr>(encoding) || !type.hasStaticShape()) continue;
    auto [position, inserted] = extents.try_emplace(encoding, llvm::to_vector(type.getShape()));
    if (!inserted)
      for (unsigned i = 0; i < static_cast<unsigned>(type.getRank()); ++i)
        position->second[i] = std::max(position->second[i], type.getDimSize(i));
  }
  llvm::DenseMap<Attribute, Attribute> replacements;
  for (const auto &entry : extents) {
    auto canonical = LinearEncodingAttr::get(module.getContext(), toLinearLayout(entry.second, entry.first));
    if (canonical != entry.first) replacements[entry.first] = canonical;
  }
  if (replacements.empty()) return retain();
  AttrTypeReplacer replacer;
  replacer.addReplacement([&](BlockedEncodingAttr encoding) -> Attribute {
    Attribute target = replacements.lookup(encoding);
    return target ? target : encoding;
  });
  replacer.addReplacement([&](LinearEncodingAttr encoding) -> Attribute {
    Attribute target = replacements.lookup(encoding);
    return target ? target : encoding;
  });
  replacer.addReplacement([](DotOperandEncodingAttr encoding) -> std::pair<Attribute, WalkResult> {
    // The parent selects the dot instruction/operand interface, even when a
    // Blocked FMA parent has an equivalent Linear representation.
    return {encoding, WalkResult::skip()};
  });
  replacer.addReplacement([](MemDescType type) -> std::pair<Type, WalkResult> {
    return {type, WalkResult::skip()};
  });
  replacer.addReplacement([](TensorDescType type) -> std::pair<Type, WalkResult> {
    return {type, WalkResult::skip()};
  });
  replacer.addReplacement([](triton::PointerType type) -> std::pair<Type, WalkResult> {
    return {type, WalkResult::skip()};
  });
  auto exactMapping = [](RankedTensorType before, RankedTensorType after) {
    return before == after ||
           (before.getShape() == after.getShape() &&
            before.getElementType() == after.getElementType() &&
            toLinearLayout(before.getShape(), before.getEncoding()) ==
                toLinearLayout(after.getShape(), after.getEncoding()));
  };
  // Use the same replacer for the preflight and the actual rewrite. A parent
  // layout may be shared by Slice types whose concrete shapes require
  // different maps, even when the replacement's maximum extent is exact.
  proof["checked_tensor_occurrences"] = static_cast<int64_t>(original.size());
  llvm::DenseSet<RankedTensorType> checked;
  for (RankedTensorType type : original) {
    if (checked.insert(type).second && !exactMapping(type, cast<RankedTensorType>(replacer.replace(type)))) {
      proof["reason"] = "shape-specific physical mapping retained";
      return retain();
    }
  }

  OwningOpRef<ModuleOp> clone(cast<ModuleOp>(module->clone()));
  // Keep the nominal Scan and Blocked FMA interfaces at their operations.
  struct Interface {
    Operation *op;
    SmallVector<Type> operands, results;
  };
  SmallVector<Interface> interfaces;
  clone->walk([&](Operation *op) {
    if (isa<ScanOp>(op) || (isa<DotOp>(op) &&
        isa<BlockedEncodingAttr>(cast<RankedTensorType>(op->getResult(0).getType()).getEncoding())))
      interfaces.push_back({op, llvm::to_vector(op->getOperandTypes()),
                                llvm::to_vector(op->getResultTypes())});
  });
  // Allocation/descriptor types and semantic operation attributes retain
  // their exact contracts. Only distributed SSA tensor types are rewritten.
  replacer.recursivelyReplaceElementsIn(*clone, /*replaceAttrs=*/false,
                                      /*replaceLocs=*/false, /*replaceTypes=*/true);
  (*clone).walk([&](arith::ConstantOp constant) {
    auto type = dyn_cast<RankedTensorType>(constant.getType());
    auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
    if (type && dense) constant.setValueAttr(dense.reshape(type));
  });
  auto transformed = tensorTypes(*clone);
  bool exact = original.size() == transformed.size();
  for (auto pair : llvm::zip(original, transformed)) {
    auto before = std::get<0>(pair), after = std::get<1>(pair);
    // Native LinearLayout equality retains input dimension order, every
    // ordered register/lane/warp/block basis and each replicated zero slot.
    // It is stricter than coordinate-set or transaction-shape equality.
    exact &= exactMapping(before, after);
  }
  unsigned conversions = 0;
  if (exact) for (auto &interface : interfaces) {
    OpBuilder builder(interface.op);
    for (auto entry : llvm::enumerate(interface.operands)) {
      Value value = interface.op->getOperand(entry.index());
      if (value.getType() != entry.value()) {
        auto target = cast<RankedTensorType>(entry.value());
        interface.op->setOperand(entry.index(),
            ConvertLayoutOp::create(builder, interface.op->getLoc(), target, value));
        ++conversions;
      }
    }
    builder.setInsertionPointAfter(interface.op);
    for (auto entry : llvm::enumerate(interface.results)) {
      Value value = interface.op->getResult(entry.index());
      Type external = value.getType();
      if (external == entry.value()) continue;
      value.setType(entry.value());
      auto conversion = ConvertLayoutOp::create(builder, interface.op->getLoc(),
                                                cast<RankedTensorType>(external), value);
      value.replaceAllUsesExcept(conversion.getResult(), conversion);
      ++conversions;
    }
  }
  if (!exact || failed(verify(*clone))) {
    // A shared parent can occur through distinct shape views. Refuse the
    // entire rewrite if even one occurrence fails the exact physical proof
    // or an operation's coupled encoding verifier. No candidate is dropped.
    proof["reason"] = exact ? "coupled encoding contract retained" : "shape-specific physical mapping retained";
    return retain();
  }
  if (auto error = checkHcuLayoutCapabilities(*clone)) return std::move(error);
  proof["changed"] = true;
  proof["backend_interface_conversions"] = int64_t(conversions);
  proof["canonicalized_encoding_expressions"] = static_cast<int64_t>(replacements.size());
  std::string transformedFingerprint = hcuLayoutModuleFingerprint(*clone);
  return finish(clone.release(), transformedFingerprint);
}

// Source lineage is debug provenance, not a semantic attribute. Pipeline
// clones of the same source dot therefore remain one logical anchor cohort.
llvm::Expected<ModuleOp> markHcuLayoutLineage(ModuleOp module) {
  OwningOpRef<ModuleOp> clone(cast<ModuleOp>(module->clone()));
  llvm::StringMap<unsigned> dotLocations;
  unsigned ordinal = 0;
  clone->walk([&](Operation *op) {
    unsigned id = ordinal++;
    if (isa<triton::DotOp, triton::DotScaledOp>(op) && !isa<UnknownLoc>(op->getLoc())) {
      std::string key;
      llvm::raw_string_ostream stream(key);
      stream << op->getName().getStringRef() << ":";
      op->getLoc().print(stream); stream.flush();
      auto entry = dotLocations.try_emplace(key, id);
      id = entry.first->second;
    }
    Location location = op->getLoc();
    if (auto load = dyn_cast<LoadOp>(op)) {
      if (auto type = dyn_cast<RankedTensorType>(load.getType()); type && type.getRank() == 2) {
        SmallVector<std::pair<unsigned, unsigned>> roles;
        dotConsumerAxes(load.getResult(), &roles);
        for (auto [axis, operand] : roles)
          location = NameLoc::get(StringAttr::get(module.getContext(),
              "hcu.layout.contract_axis." + std::to_string(axis) + "." + std::to_string(operand) + "." +
              std::to_string(type.getDimSize(0)) + "." + std::to_string(type.getDimSize(1))), location);
      }
    }
    op->setLoc(NameLoc::get(StringAttr::get(module.getContext(),
        "hcu.layout.lineage." + std::to_string(id)), location));
  });
  if (failed(verify(clone.get())))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Source lineage failed verification");
  return clone.release();
}

// Preserve provenance through actual SSA CSE, not a guessed same-shape/root
// equivalence. Temporary opaque calls at BLOCK END keep each original result
// observable while CSE redirects their operands to the surviving definition.
// They never separate original reads/writes, and are erased before verification
// or code generation. Real intervening writes still prohibit read CSE.
llvm::Expected<ModuleOp> cseHcuLayoutModule(ModuleOp module) {
  if (failed(verify(module)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Invalid module before provenance CSE");
  OwningOpRef<ModuleOp> storage(cast<ModuleOp>(module->clone()));
  if (auto error = cseHcuLayoutModuleInPlace(*storage)) return std::move(error);
  return storage.release();
}

namespace {
LogicalResult runCSEWithOrigins(ModuleOp module) {
  SmallVector<std::pair<Operation *, Location>> probes;
  SmallVector<Operation *> anchors;
  module->walk([&](Operation *op) {
    auto kind = anchorKind(op);
    if (kind == "soft-memory" || kind == "reduction-input" ||
        kind == "coupled-compute" || kind == "constrained-collective")
      anchors.push_back(op);
  });
  for (Operation *anchor : anchors) {
    if (originJSON(anchor->getLoc()).empty()) continue;
    for (Value value : anchor->getResults()) {
      OpBuilder builder(anchor->getBlock()->getTerminator());
      OperationState state(anchor->getLoc(), triton::CallOp::getOperationName());
      state.addOperands(value);
      state.addAttribute("callee", FlatSymbolRefAttr::get(module.getContext(), "__hcu_layout_provenance_probe"));
      probes.emplace_back(builder.create(state), anchor->getLoc());
    }
  }
  PassManager manager(module.getContext());
  // The temporary calls deliberately have no callee; only SSA CSE runs while
  // they exist. The input and the cleaned result are independently verified.
  manager.enableVerifier(false);
  manager.addPass(createCSEPass());
  LogicalResult result = manager.run(module);
  llvm::DenseMap<Operation *, SmallVector<Location>> origins;
  for (auto [probe, origin] : probes)
    if (Operation *definition = probe->getOperand(0).getDefiningOp()) {
      auto &locations = origins[definition];
      if (!llvm::is_contained(locations, definition->getLoc())) locations.push_back(definition->getLoc());
      if (!llvm::is_contained(locations, origin)) locations.push_back(origin);
    }
  for (auto &entry : origins)
    entry.first->setLoc(FusedLoc::get(module.getContext(), entry.second));
  for (auto [probe, origin] : probes) probe->erase();
  return result;
}

// A second walk after CSE erased a definition cannot recover its origin.
// The surrounding pass manager verifies the probe-free IR.
struct HcuLayoutCSE final : PassWrapper<HcuLayoutCSE, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(HcuLayoutCSE)
  StringRef getArgument() const final { return "hcu-layout-cse"; }
  void runOnOperation() override {
    if (failed(runCSEWithOrigins(getOperation())))
      signalPassFailure();
  }
};
} // namespace

void addHcuLayoutCSE(PassManager &pm) {
  pm.addPass(std::make_unique<HcuLayoutCSE>());
}

llvm::Error cseHcuLayoutModuleInPlace(ModuleOp clone) {
  if (failed(runCSEWithOrigins(clone)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Provenance CSE failed");
  // Identity and exact A->B->A round trips cannot change a logical tensor.
  // Keep general A->B->C routes: their intermediate ownership can affect real
  // communication. A pair of strictly register-local conversions is different:
  // the LLVM lowering only selects/reorders SSA register values and emits no
  // transfer instruction. Composing these two maps preserves the endpoints
  // and the exact per-thread values. No resource bit or dtype is normalized.
  SmallVector<ConvertLayoutOp> conversions;
  llvm::DenseSet<Operation *> scheduled, erased;
  auto enqueue = [&](ConvertLayoutOp op) {
    if (scheduled.insert(op.getOperation()).second) conversions.push_back(op);
  };
  clone->walk([&](ConvertLayoutOp op) { enqueue(op); });
  while (!conversions.empty()) {
    ConvertLayoutOp op = conversions.pop_back_val();
    scheduled.erase(op.getOperation());
    if (erased.contains(op.getOperation())) continue;
    Value replacement;
    auto inner = op.getSrc().getDefiningOp<ConvertLayoutOp>();
    if (op.getSrc().getType() == op.getType()) replacement = op.getSrc();
    else if (op->hasAttr("hcu.layout.frozen") ||
             (inner && inner->hasAttr("hcu.layout.frozen"))) continue;
    else if (inner && inner.getSrc().getType() == op.getType()) replacement = inner.getSrc();
    else if (inner && cvtReordersRegisters(inner.getSrc().getType(), inner.getType()) &&
             cvtReordersRegisters(op.getSrc().getType(), op.getType())) {
      op->setOperand(0, inner.getSrc());
      if (inner->use_empty()) {
        erased.insert(inner.getOperation());
        inner->erase();
      }
      enqueue(op);
      continue;
    }
    if (!replacement) continue;
    for (Operation *user : op.getResult().getUsers())
      if (auto conversion = dyn_cast<ConvertLayoutOp>(user)) enqueue(conversion);
    op.getResult().replaceAllUsesWith(replacement);
    erased.insert(op.getOperation());
    op->erase();
    if (inner && inner->use_empty()) {
      erased.insert(inner.getOperation());
      inner->erase();
    }
  }
  if (failed(verify(clone)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Provenance CSE failed verification");
  return checkFrozenHcuLayoutPorts(clone);
}

llvm::Expected<std::string> exportHcuKernelArguments(ModuleOp module) {
  Array abi;
  unsigned kernels = 0;
  for (auto function : module.getOps<triton::FuncOp>()) {
    if (!triton::isKernel(function)) continue;
    ++kernels;
    for (auto argument : llvm::enumerate(function.getArguments()))
      abi.push_back(Object{{"index", static_cast<int64_t>(argument.index())},
                           {"type", printType(argument.value().getType())},
                           {"source_names", sourceNamesJSON(argument.value().getLoc())}});
  }
  if (kernels != 1)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                  "Exactly one public kernel is required for ABI export");
  return llvm::formatv("{0}", llvm::json::Value(std::move(abi))).str();
}

// The base pointer follows only pointer-preserving operations. Offset SSA may
// itself read other arguments (e.g. a page table) and is not a memory base.
static std::optional<unsigned> globalPointerArgument(Value pointer) {
  while (pointer) {
    if (auto arg = dyn_cast<BlockArgument>(pointer)) {
      auto fn = dyn_cast<triton::FuncOp>(arg.getOwner()->getParentOp());
      auto type = dyn_cast<triton::PointerType>(arg.getType());
      if (fn && triton::isKernel(fn) && arg.getOwner() == &fn.getBody().front() &&
          type && type.getAddressSpace() == 1)
        return arg.getArgNumber();
      return std::nullopt;
    }
    Operation *producer = pointer.getDefiningOp();
    if (auto add = dyn_cast_or_null<AddPtrOp>(producer))
      pointer = add.getPtr();
    else if (isa_and_nonnull<SplatOp, BroadcastOp, ExpandDimsOp, TransOp,
                             ReshapeOp, ConvertLayoutOp>(producer))
      pointer = producer->getOperand(0);
    else
      return std::nullopt;
  }
  return std::nullopt;
}

static llvm::Expected<std::string> layoutCatalog(ModuleOp module, unsigned maxCandidates, bool discover,
                                                  ArrayRef<std::string> roles = {}, bool emitCandidates = true,
                                                  const llvm::StringSet<> *origins = nullptr,
                                                  HcuPlanningSnapshot *snapshot = nullptr) {
  if (maxCandidates > 4096)
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "HCU layout domain cap must be zero (constrained anchors) or in [1,4096]");
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  auto waves = module->getAttrOfType<IntegerAttr>("ttg.num-warps");
  auto lanes = module->getAttrOfType<IntegerAttr>("ttg.threads-per-warp");
  if (!target || target.getValue() != "hip:gfx936" || !waves || !lanes ||
      lanes.getInt() != 64)
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "HCU layout analysis requires explicit gfx936/Wave64 TTGIR");
  int64_t numWarps = waves.getInt();
  if (numWarps < 1 || numWarps > 16 || (numWarps & (numWarps - 1)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Unsupported HCU layout-analysis wave count");
  unsigned functions = 0;
  for (auto function : module.getOps<triton::FuncOp>()) {
    (void)function;
    ++functions;
  }
  if (functions != 1)
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Inline/specialize to one kernel before layout analysis");

  SmallVector<Operation *> localOperations;
  auto &operations = snapshot ? snapshot->operations : localOperations;
  bool unsupportedPartition = false;
  bool hasLocationSensitiveOp = false;
  std::function<void(Operation *)> collect = [&](Operation *op) {
    if (op->getName().getStringRef().contains("warp_specialize")) {
      unsupportedPartition = true;
      return;
    }
    operations.push_back(op);
    hasLocationSensitiveOp |= isa<triton::AssertOp, cf::AssertOp>(op);
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Operation &nested : block)
          collect(&nested);
  };
  if (snapshot) {
    for (Operation *op : operations) {
      unsupportedPartition |= op->getName().getStringRef().contains("warp_specialize");
      hasLocationSensitiveOp |= isa<triton::AssertOp, cf::AssertOp>(op);
    }
  } else {
    collect(module);
  }
  if (unsupportedPartition)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                  "Warp-specialized layout analysis is not validated");
  llvm::DenseMap<Operation *, std::string> localIds;
  auto &ids = snapshot ? snapshot->ids : localIds;
  llvm::DenseMap<Value, std::string> valueIds;
  llvm::MapVector<unsigned, llvm::SmallSetVector<Attribute, 32>> existing;
  for (auto indexed : llvm::enumerate(operations)) {
    Operation *op = indexed.value();
    std::string id = "op" + std::to_string(indexed.index());
    if (!snapshot) ids[op] = id;
    for (auto result : llvm::enumerate(op->getResults()))
      valueIds[result.value()] = id + ".result" + std::to_string(result.index());
    for (auto region : llvm::enumerate(op->getRegions()))
      for (auto block : llvm::enumerate(region.value()))
        for (auto argument : llvm::enumerate(block.value().getArguments()))
          valueIds[argument.value()] = id + ".region" + std::to_string(region.index()) +
              ".block" + std::to_string(block.index()) + ".arg" + std::to_string(argument.index());
    auto remember = [&](Type valueType) {
      auto tensor = dyn_cast<RankedTensorType>(valueType);
      if (tensor && isa_and_nonnull<DistributedEncodingTrait>(tensor.getEncoding()))
        existing[tensor.getRank()].insert(tensor.getEncoding());
    };
    if (discover && emitCandidates && maxCandidates != 0) {
      for (Type type : op->getOperandTypes()) remember(type);
      for (Type type : op->getResultTypes()) remember(type);
    }
  }

  std::unique_ptr<SourceRootIndex> sourceRoots;
  if (discover) sourceRoots = std::make_unique<SourceRootIndex>(operations);
  const CatalogConsumers consumers(discover && emitCandidates && maxCandidates == 0
                                       ? ArrayRef<Operation *>(operations)
                                       : ArrayRef<Operation *>());
  llvm::DenseMap<Type, std::string> typeSpellings;
  llvm::DenseMap<Attribute, std::string> encodingSpellings;
  llvm::DenseMap<Attribute, Object> geometries;
  llvm::DenseMap<RankedTensorType, Object> physicalMappings;
  auto typeText = [&](Type type) -> const std::string & {
    auto found = typeSpellings.find(type);
    if (found == typeSpellings.end()) found = typeSpellings.insert({type, printType(type)}).first;
    return found->second;
  };
  auto encodingText = [&](Attribute encoding) -> const std::string & {
    auto found = encodingSpellings.find(encoding);
    if (found == encodingSpellings.end()) {
      found = encodingSpellings.insert({encoding, printAttribute(encoding)}).first;
      if (snapshot)
        snapshot->encodings.try_emplace(found->second, encoding);
    }
    return found->second;
  };
  auto geometryJSON = [&](Attribute encoding) -> Object {
    auto found = geometries.find(encoding);
    if (found == geometries.end()) found = geometries.insert({encoding, layoutGeometryJSON(encoding)}).first;
    return found->second;
  };
  auto physicalMapping = [&](RankedTensorType type, Attribute encoding) -> Object {
    auto key = RankedTensorType::get(type.getShape(), type.getElementType(), encoding);
    auto found = physicalMappings.find(key);
    if (found == physicalMappings.end()) found = physicalMappings.insert({key, physicalJSON(type, encoding)}).first;
    return found->second;
  };
  Array records;
  std::unique_ptr<ModuleAxisInfoAnalysis> localAxisInfo;
  auto &axisInfo = snapshot ? snapshot->axisInfo : localAxisInfo;
  bool truncated = false;
  for (Operation *op : operations) {
    if (origins && origins->empty()) break;
    Object semantics = semanticRoles(op);
    if (!roles.empty() && !llvm::any_of(roles, [&](const std::string &role) {
          return semantics.getArray(role) != nullptr;
        })) continue;
    Array operationOrigins = originJSON(op->getLoc());
    if (origins && !llvm::any_of(operationOrigins, [&](const llvm::json::Value &id) {
          auto name = id.getAsString();
          return name && origins->contains(*name);
        })) continue;
    std::string kind = anchorKind(op);
    bool editableAnchor = kind == "soft-memory" || kind == "reduction-input" ||
                          kind == "coupled-compute" || supportsHcuAtomicLayout(op);
    Object accessInfo;
    SmallVector<int64_t> addressContiguity;
    if (discover && maxCandidates == 0 && kind == "soft-memory") {
      Value pointer, offset, mask;
      if (auto load = dyn_cast<LoadOp>(op)) {
        pointer = load.getPtr();
        mask = load.getMask();
      } else if (auto store = dyn_cast<StoreOp>(op)) {
        pointer = store.getPtr();
        mask = store.getMask();
      } else if (auto load = dyn_cast<triton::hcugpu::BufferLoadOp>(op)) {
        pointer = load.getPtr();
        offset = load.getOffsets();
        mask = load.getMask();
      } else if (auto store = dyn_cast<triton::hcugpu::BufferStoreOp>(op)) {
        pointer = store.getPtr();
        offset = store.getOffsets();
        mask = store.getMask();
      }
      if (auto argument = globalPointerArgument(pointer))
        accessInfo["argument_index"] = static_cast<int64_t>(*argument);
      Value access = offset ? offset : pointer;
      auto type = access ? dyn_cast<RankedTensorType>(access.getType()) : RankedTensorType{};
      if (type) {
        if (!axisInfo) axisInfo = std::make_unique<ModuleAxisInfoAnalysis>(module);
        if (auto *info = axisInfo->getAxisInfo(access);
            info && info->getConstancy().size() == static_cast<unsigned>(type.getRank())) {
          Array varying, constancy, contiguity, divisibility;
          Array alignmentElements, maskRuns;
          const int64_t bits = std::max<unsigned>(1, triton::getPointeeBitWidth(pointer.getType()));
          const int64_t elementBytes = std::max<int64_t>(1, bits / 8);
          auto *pointerInfo = offset ? axisInfo->getAxisInfo(pointer) : nullptr;
          auto *maskInfo = mask ? axisInfo->getAxisInfo(mask) : nullptr;
          for (unsigned axis = 0; axis < static_cast<unsigned>(type.getRank()); ++axis) {
            int64_t constant = info->getConstancy(axis);
            int64_t alignment = info->getDivisibility(axis);
            constancy.push_back(constant);
            contiguity.push_back(info->getContiguity(axis));
            addressContiguity.push_back(info->getContiguity(axis));
            divisibility.push_back(alignment);
            if (offset) {
              int64_t base = pointerInfo ? pointerInfo->getDivisibility(0) / elementBytes : 1;
              alignment = std::min(alignment, base);
            } else {
              alignment /= elementBytes;
            }
            alignmentElements.push_back(std::max<int64_t>(1, alignment));
            maskRuns.push_back(!mask ? type.getDimSize(axis) :
                maskInfo && maskInfo->getConstancy().size() == static_cast<unsigned>(type.getRank()) ?
                    maskInfo->getConstancy(axis) : 1);
            if (type.getDimSize(axis) > 1 && constant < type.getDimSize(axis))
              varying.push_back(static_cast<int64_t>(axis));
          }
          accessInfo["varying_axes"] = std::move(varying);
          accessInfo["constancy"] = std::move(constancy);
          accessInfo["contiguity"] = std::move(contiguity);
          accessInfo["divisibility"] = std::move(divisibility);
          accessInfo["alignment_elements"] = std::move(alignmentElements);
          accessInfo["mask_run"] = std::move(maskRuns);
          accessInfo["instruction_limit"] = std::max<int64_t>(1, 128 / bits);
          accessInfo["shape"] = shapeJSON(type.getShape());
        }
      }
    }
    auto ports = [&](ValueRange values, StringRef direction) {
      Array out;
      for (auto entry : llvm::enumerate(values)) {
        Value value = entry.value();
        Object port{{"index", static_cast<int64_t>(entry.index())},
                    {"value_id", valueIds.lookup(value)},
                    {"type", typeText(value.getType())},
                    {"direction", direction.str()}};
        if (sourceRoots && editableAnchor) port["source_roots"] = sourceRoots->get(value);
        if (auto pointer = dyn_cast<triton::PointerType>(value.getType())) {
          port["pointer_address_space"] = static_cast<int64_t>(pointer.getAddressSpace());
        }
        if (auto descriptor = dyn_cast<MemDescType>(value.getType())) {
          port["memdesc"] = true;
          port["shared_encoding"] = encodingText(descriptor.getEncoding());
          port["shape"] = shapeJSON(descriptor.getShape());
          port["allocation_shape"] = shapeJSON(descriptor.getAllocShape());
          port["element_type"] = typeText(descriptor.getElementType());
          if (auto shared = dyn_cast<SwizzledSharedEncodingAttr>(descriptor.getEncoding())) {
            Array order; for (unsigned axis : shared.getOrder()) order.push_back(int64_t(axis));
            port["shared_order"] = std::move(order);
          }
        }
        auto type = dyn_cast<RankedTensorType>(value.getType());
        bool distributed = type && isa_and_nonnull<DistributedEncodingTrait>(type.getEncoding());
        port["tensor"] = static_cast<bool>(type);
        if (distributed) {
          port["shape"] = shapeJSON(type.getShape());
          port["encoding"] = encodingText(type.getEncoding());
          port["encoding_kind"] = encodingKind(type.getEncoding());
          port["geometry"] = geometryJSON(type.getEncoding());
          Type element = type.getElementType();
          port["element_type"] = typeText(element);
          if (element.isIntOrFloat())
            port["element_bits"] = static_cast<int64_t>(element.getIntOrFloatBitWidth());
          else if (auto pointer = dyn_cast<triton::PointerType>(element)) {
            port["element_bits"] = 64;
            port["pointer_address_space"] = static_cast<int64_t>(pointer.getAddressSpace());
          }
          port["physical"] = physicalMapping(type, type.getEncoding());
          if (discover && emitCandidates && maxCandidates == 0 && type.getRank() >= 1 && type.getRank() <= 2 && direction == "operand" &&
              isGlobalDataPort(op, value, direction) && element.isIntOrFloat()) {
            auto layout = cast<LayoutEncodingTrait>(type.getEncoding());
            SmallVector<unsigned> order(type.getRank()), grain(type.getRank(), 1);
            std::iota(order.rbegin(), order.rend(), 0u);
            if (type.getRank() == 2)
              grain[order[0]] = std::max(1u, 128 / element.getIntOrFloatBitWidth());
            auto canonical = BlockedEncodingAttr::get(type.getContext(), type.getShape(),
                grain, order, numWarps, 64, layout.getCTALayout());
            // A structural compute/IO mode may request this endpoint even
            // when it aliases the baseline. It is not a standalone grain sweep.
            port["terminal_canonical"] = encodingText(canonical);
            port["terminal_canonical_physical"] = physicalMapping(type, canonical);
          }
          AMDMfmaEncodingAttr balanced;
          if (auto mma = dyn_cast<AMDMfmaEncodingAttr>(type.getEncoding())) {
            if (discover && direction == "result" && isa<DotOp>(op)) {
              balanced = balancedMmaPartition(type, mma);
              if (balanced) {
                auto partition = balanced.getWarpsPerCTA();
                port["balanced_warps_per_cta"] = Array{int64_t(partition[0]), int64_t(partition[1])};
              }
            }
            Array geometry, instruction, tiles;
            for (unsigned x : mma.getWarpsPerCTA()) geometry.push_back(static_cast<int64_t>(x));
            for (unsigned x : mma.getInstrShape()) instruction.push_back(static_cast<int64_t>(x));
            for (unsigned x : mma.getTilesPerWarp()) tiles.push_back(static_cast<int64_t>(x));
            port["matrix_geometry"] = Object{{"warps_per_cta", std::move(geometry)},
                {"instruction_shape", std::move(instruction)}, {"tiles_per_warp", std::move(tiles)}};
          }
          if (auto operand = dyn_cast<DotOperandEncodingAttr>(type.getEncoding())) {
            port["instruction_operand"] = Object{
                {"parent_encoding", encodingText(operand.getParent())},
                {"operand_index", static_cast<int64_t>(operand.getOpIdx())},
                {"k_width", static_cast<int64_t>(operand.getKWidth())}};
            // Production discovery also needs these facts without catalog seeds.
            if (discover && direction == "operand" && entry.index() < 2) {
              auto path = candidateBypassPath(op, value);
              Array requests;
              for (auto [step, target] : llvm::reverse(path))
                requests.push_back(Object{{"operation", ids.lookup(step)},
                                          {"encoding", encodingText(target)}});
              if (!requests.empty())
                port["lds_bypass"] = std::move(requests);
            }
          }
          CandidateSet set{maxCandidates};
          bool indexSource = kind == "soft-memory" && direction == "result" &&
              (element.isInteger(32) || element.isInteger(64)) &&
              isGlobalIndexLoad(op) && isTensorIndexProducer(value);
          if (indexSource) port["index_source"] = true;
          if (!emitCandidates) {
            out.push_back(std::move(port));
            continue;
          }
          set.add(type.getEncoding(), "baseline", type.getRank());
          if (discover && emitCandidates && editableAnchor && maxCandidates == 0) {
            // Zero selects the finite structural rule families, not an
            // unbounded factor/order catalog. All seeds still require coupled
            // native inference and a surviving final-TTGIR materialization.
            if (isGlobalDataPort(op, value, direction)) {
              auto fields = op->getAttrOfType<IntegerAttr>("hcu.layout.packing_fields");
              // Pure index queries have natural/canonical ownership and
              // consumer projections. An element-grain sweep is not an
              // independent source for each metadata lookup.
              if (!indexSource || fields)
                addMemoryRegisterAlternatives(set, type, numWarps,
                    direction == "result" && consumers.axisChanging.contains(value),
                    fields ? static_cast<unsigned>(fields.getInt()) : 0, direction == "operand",
                    op->hasAttr("hcu.layout.packing_half_field"),
                    direction == "operand" || consumers.pointwiseStore.contains(value), addressContiguity,
                    isa<LoadOp, StoreOp>(op));
              if (!fields) addCastTransportGrain(set, value, direction, numWarps);
              if (!fields && direction == "result" && type.getRank() == 1 &&
                  element.isIntOrFloat() && consumers.orderedCollective.contains(value)) {
                auto layout = cast<LayoutEncodingTrait>(type.getEncoding());
                unsigned bits = element.getIntOrFloatBitWidth();
                for (unsigned registerBits : {32u, 64u, 128u}) {
                  unsigned width = std::max(1u, registerBits / bits);
                  if (width > static_cast<uint64_t>(type.getDimSize(0))) continue;
                  auto endpoint = BlockedEncodingAttr::get(type.getContext(), type.getShape(),
                      {width}, {0}, numWarps, 64, layout.getCTALayout());
                  set.add(endpoint, "metadata-collective-transport-" + std::to_string(width), 1);
                }
              }
            }
            if (supportsHcuAtomicLayout(op) && direction == "operand")
              addAtomicInterfaceAlternatives(set, type, op, numWarps);
            if (auto reduce = dyn_cast<triton::ReduceOp>(op)) {
              if (direction == "operand") {
                addReductionAlternatives(set, type, reduce, numWarps);
              }
            } else if (kind == "coupled-compute" && direction == "result" &&
                       isa<AMDMfmaEncodingAttr>(type.getEncoding())) {
              auto current = cast<AMDMfmaEncodingAttr>(type.getEncoding());
              addMmaLoadAlternatives(set, type, current, op, numWarps);
              if (auto reduce = pointwiseReductionUser(value))
                addReductionAlternatives(set, type, reduce, numWarps);
              if (balanced)
                set.add(balanced, "mma-balanced-partition", type.getRank());
            } else if (indexSource && type.getRank() == 1) {
              // A tensor index can inherit a data consumer's warp split.
              // Keep ONE native contiguous index-load heuristic as a common
              // metadata frontier; no width/order/lane/warp enumeration.
              auto layout = cast<LayoutEncodingTrait>(type.getEncoding());
              auto canonical = BlockedEncodingAttr::get(type.getContext(), type.getShape(),
                          {1}, {0}, numWarps, 64, layout.getCTALayout());
              // Keep the frontier even if it aliases the natural layout;
              // another root may later propagate a consumer Slice here.
              port["index_canonical"] = encodingText(canonical);
              set.add(canonical, "index-coalescing", 1);
            }
          } else if (discover && emitCandidates && editableAnchor) {
            for (Attribute encoding : existing[type.getRank()])
              set.add(encoding, "other-anchor", type.getRank());
            for (Attribute encoding : existing[type.getRank()])
              for (Attribute variant : matrixVariants(encoding, numWarps))
                set.add(variant, "mma-warp-factorization", type.getRank());
            addBlockedFamilies(set, type, numWarps);
          }
          Array encodings;
          for (const auto &candidate : set.values)
            encodings.push_back(Object{{"encoding", encodingText(candidate.first)},
                                       {"family", candidate.second},
                                       {"encoding_kind", encodingKind(candidate.first)},
                                       {"geometry", geometryJSON(candidate.first)},
                                       {"physical", physicalMapping(type, candidate.first)},
                                       {"legality", "requires_complete_op_config"}});
          port["candidates"] = std::move(encodings);
          port["domain_truncated"] = set.truncated;
          truncated |= set.truncated;
        }
        out.push_back(std::move(port));
      }
      return out;
    };
    int64_t parentRegion = -1, parentBlock = -1;
    if (Region *region = op->getParentRegion()) {
      parentRegion = region->getRegionNumber();
      for (auto block : llvm::enumerate(*region))
        if (&block.value() == op->getBlock()) parentBlock = block.index();
    }
    records.push_back(Object{{"id", ids.lookup(op)},
                             {"name", op->getName().getStringRef().str()},
                             {"parent_id", ids.lookup(op->getParentOp())},
                             {"parent_region", parentRegion},
                             {"parent_block", parentBlock},
                             {"attributes", operationAttributesJSON(op)},
                             {"kind", kind},
                             {"layout_mutable", supportsHcuAtomicLayout(op)},
                             {"memory_effect_free", isMemoryEffectFree(op)},
                             {"memory_access", std::move(accessInfo)},
                             {"packing_fields", op->getAttrOfType<IntegerAttr>("hcu.layout.packing_fields")
                                                    ? op->getAttrOfType<IntegerAttr>("hcu.layout.packing_fields").getInt()
                                                    : int64_t(0)},
                             {"origin_ids", std::move(operationOrigins)},
                             {"packing_ids", originJSON(op->getLoc(), "hcu.layout.packing.")},
                             {"lineage_ids", originJSON(op->getLoc(), "hcu.layout.lineage.")},
                             {"semantic_roles", std::move(semantics)},
                             {"operands", ports(op->getOperands(), "operand")},
                             {"results", ports(op->getResults(), "result")}});
  }
  if (!roles.empty() || origins) {
    // Survival auditing needs the actual role ports and public ABI. In
    // particular, do not serialize every transfer's types/attributes, build
    // SCF dataflow tables or print a whole-module fingerprint for each plan.
    auto exported = exportHcuKernelArguments(module);
    if (!exported) return exported.takeError();
    auto abi = llvm::json::parse(*exported);
    if (!abi) return abi.takeError();
    Object facts{{"schema", "hcu-layout-role-facts.v1"},
                 {"has_location_sensitive_op", hasLocationSensitiveOp},
                 {"arguments", std::move(*abi)}, {"operations", std::move(records)}};
    return llvm::formatv("{0}", llvm::json::Value(std::move(facts))).str();
  }
  // Explicit per-field SCF equality groups. Consumers may need conversions,
  // but loop/branch ABI fields themselves must agree atomically.
  Array links, controlDataflow;
  Object arguments;
  auto flow = [&](Value source, Value target) {
    std::string from = valueIds.lookup(source), to = valueIds.lookup(target);
    if (!from.empty() && !to.empty() && from != to)
      controlDataflow.push_back(Array{from, to});
  };
  auto portKey = [&](Operation *op, StringRef side, unsigned index) {
    return ids.lookup(op) + ":" + side.str() + ":" + std::to_string(index);
  };
  auto argKey = [&](Value value) { return "arg:" + valueIds.lookup(value); };
  for (Operation *op : operations) {
    // Directed value dependence is not layout equality: loop yields do not
    // make their original initializers depend on the body. Include scalar
    // channels too, so offline role matching need not guess SCF ABIs.
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      for (auto indexed : llvm::enumerate(loop.getInitArgs())) {
        unsigned i = indexed.index();
        Value carried = loop.getRegionIterArg(i);
        Value yielded = loop.getBody()->getTerminator()->getOperand(i);
        flow(indexed.value(), carried); flow(indexed.value(), loop.getResult(i));
        flow(yielded, carried); flow(yielded, loop.getResult(i));
      }
    } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
      for (Region &region : branch->getRegions())
        if (!region.empty())
          for (auto result : llvm::enumerate(branch->getResults()))
            flow(region.front().getTerminator()->getOperand(result.index()), result.value());
    } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      for (auto init : llvm::enumerate(loop->getOperands())) {
        flow(init.value(), loop.getBeforeArguments()[init.index()]);
        flow(loop.getAfter().front().getTerminator()->getOperand(init.index()),
             loop.getBeforeArguments()[init.index()]);
      }
      for (auto result : llvm::enumerate(loop->getResults())) {
        Value forwarded = loop.getBefore().front().getTerminator()->getOperand(result.index() + 1);
        flow(forwarded, loop.getAfterArguments()[result.index()]);
        flow(forwarded, result.value());
      }
    } else if (auto branch = dyn_cast<cf::BranchOp>(op)) {
      for (auto pair : llvm::zip(branch.getDestOperands(), branch.getDest()->getArguments()))
        flow(std::get<0>(pair), std::get<1>(pair));
    } else if (auto branch = dyn_cast<cf::CondBranchOp>(op)) {
      for (auto pair : llvm::zip(branch.getTrueDestOperands(), branch.getTrueDest()->getArguments()))
        flow(std::get<0>(pair), std::get<1>(pair));
      for (auto pair : llvm::zip(branch.getFalseDestOperands(), branch.getFalseDest()->getArguments()))
        flow(std::get<0>(pair), std::get<1>(pair));
    }
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (BlockArgument arg : block.getArguments())
          if (auto type = dyn_cast<RankedTensorType>(arg.getType());
              type && isa_and_nonnull<DistributedEncodingTrait>(type.getEncoding()))
            arguments[valueIds.lookup(arg)] = printAttribute(type.getEncoding());
    if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      // The before/init/yield channel and condition/after/result channel may
      // have different arities/types. They are not a single zipped ABI field.
      for (auto indexed : llvm::enumerate(loop->getOperands())) {
        auto type = dyn_cast<RankedTensorType>(indexed.value().getType());
        if (!type || !isa_and_nonnull<DistributedEncodingTrait>(type.getEncoding())) continue;
        unsigned i = indexed.index();
        Array group; group.push_back(portKey(op, "operand", i));
        group.push_back(argKey(loop.getBeforeArguments()[i]));
        group.push_back(portKey(loop.getAfter().front().getTerminator(), "operand", i));
        links.push_back(std::move(group));
      }
    }
    for (auto indexed : llvm::enumerate(op->getResults())) {
      auto type = dyn_cast<RankedTensorType>(indexed.value().getType());
      if (!type || !isa_and_nonnull<DistributedEncodingTrait>(type.getEncoding())) continue;
      unsigned i = indexed.index();
      Array group;
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        group.push_back(portKey(op, "operand", i + 3));
        group.push_back(portKey(op, "result", i));
        group.push_back(argKey(loop.getRegionIterArg(i)));
        group.push_back(portKey(loop.getBody()->getTerminator(), "operand", i));
      } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
        group.push_back(portKey(op, "result", i));
        for (Region &region : branch->getRegions())
          if (!region.empty()) group.push_back(portKey(region.front().getTerminator(), "operand", i));
      } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
        group.push_back(portKey(op, "result", i));
        group.push_back(argKey(loop.getAfterArguments()[i]));
        group.push_back(portKey(loop.getBefore().front().getTerminator(), "operand", i + 1));
      }
      if (!group.empty()) links.push_back(std::move(group));
    }
  }
  auto abiExport = exportHcuKernelArguments(module);
  if (!abiExport) return abiExport.takeError();
  auto abi = llvm::json::parse(*abiExport);
  if (!abi) return abi.takeError();
  Object catalog{{"schema", "hcu-layout-catalog.v1"},
                 {"layout_links", std::move(links)},
                 {"control_dataflow", std::move(controlDataflow)},
                 {"block_arguments", std::move(arguments)},
                 {"module_fingerprint", snapshot ? snapshot->fingerprint : hcuLayoutModuleFingerprint(module)},
                 {"target", "hip:gfx936"}, {"wave_size", 64},
                 {"num_warps", numWarps},
                 {"arguments", std::move(*abi)},
                 {"has_location_sensitive_op", hasLocationSensitiveOp},
                 {"read_only_analysis", true},
                 {"requires_constraint_solving", true},
                 {"status", "structural_catalog"},
                 {"domain_truncated", truncated},
                 {"operations", std::move(records)}};
  return llvm::formatv("{0}", llvm::json::Value(std::move(catalog))).str();
}

llvm::Expected<std::string> analyzeHcuLayoutModule(ModuleOp module, unsigned maxCandidates,
                                                   bool emitCandidates) {
  return layoutCatalog(module, maxCandidates, true, {}, emitCandidates);
}

llvm::Expected<std::string> exportHcuLayoutFacts(ModuleOp module, ArrayRef<std::string> roles) {
  // The physical mapping/origin/ABI code is identical to discovery. Auditing
  // existing IR does not construct alternative encodings or source-root graphs.
  return layoutCatalog(module, 1, false, roles);
}

llvm::Expected<std::string> exportHcuLayoutAnchorFacts(ModuleOp module, ArrayRef<std::string> roles,
                                                       ArrayRef<std::string> origins) {
  llvm::StringSet<> wanted;
  for (const std::string &origin : origins) wanted.insert(origin);
  return layoutCatalog(module, 1, false, roles, false, &wanted);
}

static llvm::Expected<std::string> inferHcuLayoutConfigIndexed(
    HcuPlanningSnapshot &snapshot, const std::string &operationId, const std::string &side,
    unsigned index, const std::string &spelling) {
  auto error = [](StringRef message) {
    return llvm::createStringError(llvm::inconvertibleErrorCode(), message);
  };
  ModuleOp module = snapshot.module;
  auto &operations = snapshot.operations;
  auto &ids = snapshot.ids;
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  if (!target || target.getValue() != "hip:gfx936")
    return error("Layout inference requires an explicit gfx936 planning snapshot");
  unsigned ordinal = 0;
  StringRef suffix(operationId);
  if (!suffix.consume_front("op") || suffix.getAsInteger(10, ordinal))
    return error("Invalid operation origin id");
  if (ordinal >= operations.size())
    return error("Foreign operation origin id");
  Operation *op = operations[ordinal];
  Attribute requested = snapshot.encoding(spelling);
  if (!requested || !isa<DistributedEncodingTrait>(requested))
    return error("Expected a distributed encoding");

  auto current = [](ValueRange values) {
    SmallVector<Attribute> result;
    for (Value value : values) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      result.push_back(type ? type.getEncoding() : Attribute{});
    }
    return result;
  };
  auto inputs = current(op->getOperands());
  auto outputs = current(op->getResults());
  Array configurations;
  Object blockArguments;
  Array equivalentRequests;
  auto equivalent = [&](Operation *operation, StringRef direction, unsigned port, Attribute attr) {
    if (attr)
      equivalentRequests.push_back(Array{ids.lookup(operation), direction.str(), int64_t(port), printAttribute(attr)});
  };
  auto emit = [&](Operation *operation, ArrayRef<Attribute> operands,
                  ArrayRef<Attribute> results) {
    Array in, out;
    for (Attribute attr : operands)
      in.push_back(attr ? llvm::json::Value(printAttribute(attr)) : llvm::json::Value(nullptr));
    for (Attribute attr : results)
      out.push_back(attr ? llvm::json::Value(printAttribute(attr)) : llvm::json::Value(nullptr));
    configurations.push_back(Object{{"id", ids.lookup(operation)},
                                    {"operands", std::move(in)},
                                    {"results", std::move(out)}});
  };
  if (auto yield = dyn_cast<scf::YieldOp>(op)) {
    if (side != "operand" || index >= yield.getNumOperands())
      return error("Invalid yield transfer");
    Operation *parent = yield->getParentOp();
    if (isa<scf::WhileOp>(parent))
      return inferHcuLayoutConfigIndexed(snapshot, ids.lookup(parent), "before_arg", index, spelling);
    if (!isa<scf::ForOp, scf::IfOp>(parent))
      return error("This structured yield boundary is not supported");
    return inferHcuLayoutConfigIndexed(snapshot, ids.lookup(parent), "result", index, spelling);
  }
  if (auto condition = dyn_cast<scf::ConditionOp>(op)) {
    if (side != "operand" || index == 0 || index >= condition.getNumOperands())
      return error("A while condition boolean has no tensor layout");
    return inferHcuLayoutConfigIndexed(snapshot, ids.lookup(condition->getParentOp()), "after_arg", index - 1, spelling);
  }
  if (auto loop = dyn_cast<scf::WhileOp>(op)) {
    bool before = side == "operand" || side == "before_arg";
    bool after = side == "result" || side == "after_arg";
    if (!before && !after) return error("Unknown while-loop transfer side");
    ValueRange arguments = before ? loop.getBeforeArguments() : loop.getAfterArguments();
    if (index >= arguments.size()) return error("While argument index out of bounds");
    auto type = dyn_cast<RankedTensorType>(arguments[index].getType());
    if (!type || cast<LayoutEncodingTrait>(requested).getRank() != static_cast<unsigned>(type.getRank()))
      return error("Expected a rank-compatible tensor while argument");
    if (before) {
      inputs[index] = requested;
      auto yield = loop.getAfter().front().getTerminator();
      auto yielded = current(yield->getOperands()); yielded[index] = requested;
      emit(op, inputs, outputs); emit(yield, yielded, {});
      blockArguments[operationId + ".region0.block0.arg" + std::to_string(index)] = printAttribute(requested);
      equivalent(op, "operand", index, requested);
      equivalent(op, "before_arg", index, requested);
      equivalent(yield, "operand", index, requested);
    } else {
      outputs[index] = requested;
      auto condition = loop.getBefore().front().getTerminator();
      auto forwarded = current(condition->getOperands()); forwarded[index + 1] = requested;
      emit(op, inputs, outputs); emit(condition, forwarded, {});
      blockArguments[operationId + ".region1.block0.arg" + std::to_string(index)] = printAttribute(requested);
      equivalent(op, "result", index, requested);
      equivalent(op, "after_arg", index, requested);
      equivalent(condition, "operand", index + 1, requested);
    }
  } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
    unsigned state = index;
    if (side == "operand") {
      if (index < loop.getNumControlOperands())
        return error("Loop control operands do not have tensor layouts");
      state = index - loop.getNumControlOperands();
    } else if (side != "result" && side != "iter_arg") {
      return error("Unknown for-loop transfer side");
    }
    if (state >= loop.getNumResults() || !isa<RankedTensorType>(loop.getResult(state).getType()))
      return error("Expected a tensor loop-carried value");
    if (cast<LayoutEncodingTrait>(requested).getRank() !=
        static_cast<unsigned>(cast<RankedTensorType>(loop.getResult(state).getType()).getRank()))
      return error("For-loop encoding rank mismatch");
    unsigned inputIndex = loop.getTiedLoopInit(loop.getRegionIterArg(state))->getOperandNumber();
    inputs[inputIndex] = requested;
    outputs[state] = requested;
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    auto yielded = current(yield.getOperands());
    yielded[state] = requested;
    emit(op, inputs, outputs);
    emit(yield, yielded, {});
    std::string argument = operationId + ".region0.block0.arg" + std::to_string(state + 1);
    blockArguments[argument] = printAttribute(requested);
    equivalent(op, "operand", inputIndex, requested);
    equivalent(op, "result", state, requested);
    equivalent(op, "iter_arg", state, requested);
    equivalent(yield, "operand", state, requested);
  } else if (auto conditional = dyn_cast<scf::IfOp>(op)) {
    if (side != "result" || index >= conditional.getNumResults() ||
        !isa<RankedTensorType>(conditional.getResult(index).getType()))
      return error("Only tensor result inference is supported for scf.if");
    outputs[index] = requested;
    auto thenYield = conditional.thenYield(), elseYield = conditional.elseYield();
    auto thenInputs = current(thenYield.getOperands());
    auto elseInputs = current(elseYield.getOperands());
    thenInputs[index] = requested; elseInputs[index] = requested;
    emit(op, inputs, outputs);
    emit(thenYield, thenInputs, {});
    emit(elseYield, elseInputs, {});
    equivalent(op, "result", index, requested);
    equivalent(thenYield, "operand", index, requested);
    equivalent(elseYield, "operand", index, requested);
  } else {
    bool equivalentTensorPorts = false;
    bool fromOperand = side == "operand";
    if ((!fromOperand && side != "result") ||
        index >= (fromOperand ? inputs.size() : outputs.size()))
      return error("Invalid layout transfer port");
    Value selected = fromOperand ? op->getOperand(index) : op->getResult(index);
    auto selectedType = dyn_cast<RankedTensorType>(selected.getType());
    if (!selectedType || cast<LayoutEncodingTrait>(requested).getRank() !=
                             static_cast<unsigned>(selectedType.getRank()))
      return error("Encoding rank does not match the selected tensor port");
    std::string kind = anchorKind(op);
    if ((kind == "hard-atomic" && !supportsHcuAtomicLayout(op)) ||
        isa<ElementwiseInlineAsmOp>(op))
      return error("The operation is a hard layout boundary");
    if (kind == "hard-atomic" && !isa<BlockedEncodingAttr, LinearEncodingAttr>(requested))
      return error("Shared atomic ownership requires a plain distributed layout");
    if (kind == "transfer" && !isMemoryEffectFree(op))
      return error("Side-effectful operations are not layout-polymorphic transfer functions");
    if (kind == "soft-memory" || supportsHcuAtomicLayout(op)) {
      for (auto port : llvm::enumerate(op->getOperands())) {
        if (auto type = dyn_cast<RankedTensorType>(port.value().getType())) {
          if (type.getRank() != selectedType.getRank())
            return error("Memory ports need a nonuniform coupled configuration");
          inputs[port.index()] = requested;
        }
      }
      for (auto port : llvm::enumerate(op->getResults())) {
        if (auto type = dyn_cast<RankedTensorType>(port.value().getType())) {
          if (type.getRank() != selectedType.getRank())
            return error("Memory result rank mismatch");
          outputs[port.index()] = requested;
        }
      }
      equivalentTensorPorts = true;
    } else if (isa<ScanOp>(op)) {
      for (Attribute &input : inputs) if (input) input = requested;
      for (Attribute &output : outputs) if (output) output = requested;
      equivalentTensorPorts = true;
    } else if (auto reduce = dyn_cast<ReduceOp>(op)) {
      Attribute parent = requested;
      if (!fromOperand) {
        auto slice = dyn_cast<SliceEncodingAttr>(requested);
        if (!slice || slice.getDim() != static_cast<unsigned>(reduce.getAxis()))
          return error("Reduction output must retain its input parent and axis");
        parent = slice.getParent();
      }
      for (Attribute &input : inputs)
        if (input) input = parent;
      for (auto output : llvm::enumerate(op->getResults()))
        if (isa<RankedTensorType>(output.value().getType()))
          outputs[output.index()] = SliceEncodingAttr::get(
              module.getContext(), reduce.getAxis(), cast<DistributedEncodingTrait>(parent));
      equivalentTensorPorts = true;
    } else if (auto dot = dyn_cast<DotOp>(op)) {
      Attribute parent = requested;
      if (fromOperand && index < 2) {
        auto operand = dyn_cast<DotOperandEncodingAttr>(requested);
        if (!operand || operand.getOpIdx() != index)
          return error("Dot operand identity is part of the coupled layout");
        parent = operand.getParent();
      }
      if (!isa<AMDMfmaEncodingAttr>(parent))
        return error("This dot instruction family has no supported layout transfer");
      for (unsigned i = 0; i < 2; ++i) {
        auto old = dyn_cast<DotOperandEncodingAttr>(inputs[i]);
        if (!old)
          return error("Accelerate the dot before enumerating its operand layouts");
        inputs[i] = DotOperandEncodingAttr::get(module.getContext(), i, parent, old.getKWidth());
      }
      inputs[2] = parent;
      outputs[0] = parent;
      equivalentTensorPorts = true;
    } else if (auto gather = dyn_cast<GatherOp>(op)) {
      unsigned indices = gather.getIndicesMutable().getOperandNumber();
      if (gather.getEfficientLayout())
        return error("Efficient gather retains its fixed source/index layout contract");
      if (fromOperand && index != indices) {
        // Generic GatherOp explicitly permits independent source ownership;
        // only indices/result must agree. Keep those coupled and unchanged.
        inputs[index] = requested;
      } else {
        inputs[indices] = requested;
        outputs[0] = requested;
      }
    } else if (isa<ConvertLayoutOp>(op)) {
      inputs[0] = requested;
      outputs[0] = requested;
      equivalentTensorPorts = true;
    } else if (auto reshape = dyn_cast<ReshapeOp>(op); reshape && reshape.getAllowReorder()) {
      // An allow-reorder view is not a hard anchor. In particular, a full
      // reduction may keep its producer ownership instead of being forced
      // through the thread-locality prefix's preferred permutation. Infer a
      // genuine zero-movement reshape of the requested ownership; never turn
      // the original cheap view into an implicit expensive conversion.
      auto src = reshape.getSrc().getType();
      auto dst = reshape.getType();
      Attribute inferred;
      auto *interface = requested.getDialect()
                            .getRegisteredInterface<triton::DialectInferLayoutInterface>();
      if (!interface || failed(interface->inferReshapeOpEncoding(
                            fromOperand ? src.getShape() : dst.getShape(), requested,
                            fromOperand ? dst.getShape() : src.getShape(), inferred,
                            std::nullopt)))
        return error("No zero-movement ownership for the requested reorder view");
      inputs[0] = fromOperand ? requested : inferred;
      outputs[0] = fromOperand ? inferred : requested;
      if (isExpensiveView(src.cloneWithEncoding(inputs[0]), dst.cloneWithEncoding(outputs[0])))
        return error("Reorder-view candidate would introduce data movement");
    } else if (kind == "transfer" || isa<MakeRangeOp, SplatOp, arith::ConstantOp>(op)) {
      if (auto gather = dyn_cast<GatherOp>(op)) {
        if (fromOperand && index != gather.getIndicesMutable().getOperandNumber())
          return error("Gather transfer applies only to indices");
      }
      Attribute result = fromOperand ? inferDstEncoding(op, requested) : requested;
      if (!result && isa<MakeRangeOp, SplatOp, arith::ConstantOp>(op))
        result = requested;
      if (!result)
        return error("No legal forward layout inference for this operation");
      Attribute source = inferSrcEncoding(op, result);
      for (auto input : llvm::enumerate(op->getOperands())) {
        if (!isa<RankedTensorType>(input.value().getType()))
          continue;
        if (!source)
          return error("No legal backward layout inference for this operand");
        inputs[input.index()] = source;
      }
      for (Attribute &output : outputs)
        if (output) output = result;
      // Only a same-shape pointwise identity channel is reversible here.
      // General views, gathers and SCF's untouched defaults are deliberately
      // excluded; their presence in a configuration is not an equivalence.
      auto sameShape = [&](Type type) {
        auto tensor = dyn_cast<RankedTensorType>(type);
        return !tensor || tensor.getShape() == selectedType.getShape();
      };
      equivalentTensorPorts = op->hasTrait<OpTrait::Elementwise>() &&
          source == requested && result == requested &&
          llvm::all_of(op->getOperandTypes(), sameShape) &&
          llvm::all_of(op->getResultTypes(), sameShape);
    } else {
      return error("Unknown operation layout semantics: keep the boundary fixed");
    }
    Attribute actual = fromOperand ? inputs[index] : outputs[index];
    if (actual != requested)
      return error("The requested port is incompatible with the coupled configuration");
    if (auto error = checkHcuLayoutConfig(op, inputs, outputs)) return std::move(error);
    emit(op, inputs, outputs);
    if (equivalentTensorPorts) {
      for (auto attr : llvm::enumerate(inputs)) equivalent(op, "operand", attr.index(), attr.value());
      for (auto attr : llvm::enumerate(outputs)) equivalent(op, "result", attr.index(), attr.value());
    }
  }
  Object result{{"schema", "hcu-local-layout-config.v1"},
                {"configurations", std::move(configurations)},
                {"block_arguments", std::move(blockArguments)},
                {"equivalent_requests", std::move(equivalentRequests)}};
  // A new reduction parent changes the survivor's physical projection.
  // Export it with the certified relation, without a second planning module.
  if (isa<ReduceOp>(op) && !inputs.empty() &&
      isa_and_nonnull<AMDMfmaEncodingAttr>(inputs.front()) && !outputs.empty() &&
      outputs.front()) {
    auto type = cast<RankedTensorType>(op->getResult(0).getType());
    result["survivor_physical"] = physicalJSON(type, outputs.front());
  }
  return llvm::formatv("{0}", llvm::json::Value(std::move(result))).str();
}
llvm::Expected<std::string> inferHcuLayoutConfig(
    ModuleOp module, const std::string &operationId, const std::string &side,
    unsigned index, const std::string &spelling) {
  HcuPlanningSnapshot snapshot(module, false);
  return inferHcuLayoutConfigIndexed(snapshot, operationId, side, index, spelling);
}

static HcuLayoutInference createGuidance(std::shared_ptr<HcuPlanningSnapshot> snapshot) {
  struct GuidanceState {
    llvm::DenseMap<Value, std::pair<bool, bool>> corridors;
    llvm::DenseMap<Value, bool> indexSources;
  };
  auto state = std::make_shared<GuidanceState>();
  return [snapshot, state](const std::string &operation, const std::string &side,
                    unsigned index, const std::string &encoding) -> llvm::Expected<std::string> {
    unsigned ordinal = 0;
    StringRef suffix(operation);
    auto fail = [](StringRef message) {
      return llvm::createStringError(llvm::inconvertibleErrorCode(), message);
    };
    auto target = snapshot->module->getAttrOfType<StringAttr>("ttg.target");
    if (!target || target.getValue() != "hip:gfx936")
      return fail("Guidance requires gfx936");
    if (!suffix.consume_front("op") || suffix.getAsInteger(10, ordinal) ||
        ordinal >= snapshot->operations.size()) return fail("Foreign guidance origin");
    Operation *op = snapshot->operations[ordinal];
    if (side != "operand" && side != "result") return fail("Invalid guidance side");
    ValueRange values = side == "operand" ? ValueRange(op->getOperands())
                                          : ValueRange(op->getResults());
    if (index >= values.size()) return fail("Invalid guidance port");
    auto type = dyn_cast<RankedTensorType>(values[index].getType());
    auto attr = snapshot->encoding(encoding);
    if (!type || !isa_and_nonnull<DistributedEncodingTrait>(attr) ||
        cast<LayoutEncodingTrait>(attr).getRank() != type.getRank())
      return fail("Guidance requires a matching distributed tensor");
    bool memory = isGlobalDataPort(op, values[index], side);
    bool reduction = isa<triton::ReduceOp>(op) && side == "operand";
    if (reduction && isAddressExtremaReduction(cast<triton::ReduceOp>(op)))
      return std::string("[]");
    if (memory && side == "result" &&
        (type.getElementType().isInteger(32) || type.getElementType().isInteger(64))) {
      auto found = state->indexSources.find(values[index]);
      if (found == state->indexSources.end())
        found = state->indexSources.insert({values[index], isTensorIndexProducer(values[index])}).first;
      if (found->second) return std::string("[]");
    }
    Array proposals;
    if (memory || reduction) {
      auto arrived = RankedTensorType::get(type.getShape(), type.getElementType(), attr);
      CandidateSet set{0};
      SmallVector<std::pair<unsigned, unsigned>> matrixRoles;
      addFootprintAlternatives(set, arrived);
      if (memory && side == "result" && type.getRank() == 2 && type.getDimSize(0) > 1 && type.getDimSize(1) > 1) {
        auto axes = dotConsumerAxes(values[index], &matrixRoles);
        for (const auto &tag : originJSON(op->getLoc(), "hcu.layout.contract_axis.")) {
          auto text = tag.getAsString();
          if (!text) continue;
          SmallVector<StringRef> pieces; text->split(pieces, '.');
          unsigned axis = 0, operand = 0; int64_t first = 0, second = 0;
          if (pieces.size() == 4 && !pieces[0].getAsInteger(10, axis) && axis < 2 &&
              !pieces[1].getAsInteger(10, operand) && operand < 2 &&
              !pieces[2].getAsInteger(10, first) && !pieces[3].getAsInteger(10, second) &&
              type.getShape() == ArrayRef<int64_t>{first, second}) {
            if (!llvm::is_contained(axes, axis)) axes.push_back(axis);
            if (!llvm::is_contained(matrixRoles, std::make_pair(axis, operand))) matrixRoles.emplace_back(axis, operand);
          }
        }
        for (unsigned axis : axes) addComputeAxisAlternatives(set, arrived, axis);
        if (!matrixRoles.empty() && isa<BlockedEncodingAttr>(type.getEncoding()))
          set.add(type.getEncoding(), "compute-axis-warp-baseline", 2);
      }
      if (memory && (side == "operand" || hasPointwiseStoreUser(values[index])))
        addResourceBoundaryAlternatives(set, arrived);
      // A proven address-contiguous axis can reorient the arriving factors.
      // Keep just the directional permutation and its Wave64 8x8 representative.
      if (memory && type.getRank() == 2) {
        Value address;
        if (auto load = dyn_cast<LoadOp>(op)) address = load.getPtr();
        else if (auto store = dyn_cast<StoreOp>(op)) address = store.getPtr();
        else if (auto load = dyn_cast<triton::hcugpu::BufferLoadOp>(op)) address = load.getOffsets();
        else if (auto store = dyn_cast<triton::hcugpu::BufferStoreOp>(op)) address = store.getOffsets();
        if (address) {
          if (!snapshot->axisInfo) snapshot->axisInfo = std::make_unique<ModuleAxisInfoAnalysis>(snapshot->module);
          if (auto *info = snapshot->axisInfo->getAxisInfo(address);
              info && info->getContiguity().size() == 2) {
            unsigned preferred = info->getContiguity(0) > info->getContiguity(1) ? 0 : 1;
            if (side == "result" && info->getContiguity(preferred) >= 16 &&
                info->getContiguity(preferred) > info->getContiguity(1 - preferred))
              addMatrixByteFrontiers(set, arrived, preferred);
            if (auto b = dyn_cast<BlockedEncodingAttr>(attr);
                b && info->getContiguity(preferred) > 1 && preferred != b.getOrder()[0]) {
              auto perThread = llvm::to_vector(b.getSizePerThread());
              auto lanes = llvm::to_vector(b.getThreadsPerWarp());
              auto waves = llvm::to_vector(b.getWarpsPerCTA());
              std::swap(perThread[0], perThread[1]);
              std::swap(lanes[0], lanes[1]); std::swap(waves[0], waves[1]);
              SmallVector<unsigned> order{preferred, 1 - preferred};
              set.add(BlockedEncodingAttr::get(type.getContext(), perThread, lanes,
                          waves, order, b.getCTALayout()), "address-axis-direction", 2);
              if (type.getDimSize(0) >= 8 && type.getDimSize(1) >= 8)
                set.add(BlockedEncodingAttr::get(type.getContext(), perThread,
                            {8, 8}, waves, order, b.getCTALayout()),
                        "address-axis-symmetric-lane", 2);
            }
          }
        }
      }
      // Ordered transforms consume the arriving mapping, not textual params.
      if (type.getRank() == 1) {
        auto found = state->corridors.find(values[index]);
        if (found == state->corridors.end())
          found = state->corridors.insert({values[index],
              {hasPointwiseFanout(values[index]), reduction || hasReductionCorridor(values[index])}}).first;
        addOrderedLinearAlternatives(set, arrived, found->second.first,
                                     memory && side == "operand", found->second.second);
      }
      if (memory && side == "operand") addTerminalProjectionAlternative(set, arrived);
      for (const auto &candidate : set.values) {
        if (candidate.first == attr && candidate.second != "compute-axis-warp-baseline") continue;
        Object proposal{{"encoding", printAttribute(candidate.first)},
            {"family", candidate.second}, {"encoding_kind", encodingKind(candidate.first)},
            {"physical", physicalJSON(arrived, candidate.first)},
            {"geometry", layoutGeometryJSON(candidate.first)}};
        if (!matrixRoles.empty() && StringRef(candidate.second).starts_with("compute-axis-")) {
          Array roles;
          for (auto [axis, operand] : matrixRoles) roles.push_back(Array{int64_t(axis), int64_t(operand)});
          proposal["matrix_input_roles"] = std::move(roles);
        }
        if (auto slice = dyn_cast<SliceEncodingAttr>(candidate.first)) {
          proposal["projection_parent"] = printAttribute(slice.getParent());
          proposal["projection_axis"] = static_cast<int64_t>(slice.getDim());
        }
        proposals.push_back(std::move(proposal));
      }
    }
    return llvm::formatv("{0}", llvm::json::Value(std::move(proposals))).str();
  };
}

static HcuLayoutInference createInference(std::shared_ptr<HcuPlanningSnapshot> snapshot) {
  return [snapshot](const std::string &operation, const std::string &side,
                    unsigned index, const std::string &encoding) {
    return inferHcuLayoutConfigIndexed(*snapshot, operation, side, index, encoding);
  };
}

HcuLayoutInference createHcuLayoutInference(ModuleOp module) {
  return createInference(std::make_shared<HcuPlanningSnapshot>(module, true));
}

HcuLayoutInference createHcuLayoutGuidance(ModuleOp module) {
  return createGuidance(std::make_shared<HcuPlanningSnapshot>(module, true));
}

namespace {
class LdsObserver : public mlir::PassInstrumentation {
public:
  LdsObserver(std::vector<std::string> origins, std::shared_ptr<std::string> facts)
      : origins(std::move(origins)), facts(std::move(facts)) {}

  void runAfterPass(mlir::Pass *pass, mlir::Operation *op) override {
    if (pass->getArgument() != "optimize-hcu-lds-usage") return;
    auto result = mlir::triton::gpu::exportHcuLayoutAnchorFacts(mlir::cast<mlir::ModuleOp>(op), {}, origins);
    if (result) *facts = std::move(*result);
    else *facts = llvm::toString(result.takeError());
  }

private:
  std::vector<std::string> origins;
  std::shared_ptr<std::string> facts;
};

} // namespace

std::shared_ptr<std::string> observeHcuSharedLayouts(PassManager &pm, std::vector<std::string> origins) {
  auto facts = std::make_shared<std::string>();
  pm.addInstrumentation(std::make_unique<LdsObserver>(std::move(origins), facts));
  return facts;
}

HcuLayoutSession createHcuLayoutSession(ModuleOp module) {
  auto snapshot = std::make_shared<HcuPlanningSnapshot>(module, true);
  snapshot->fingerprint = hcuLayoutModuleFingerprint(snapshot->module);
  // The token is private to one process and one resident encoding table.
  static std::atomic<uint64_t> nextSession{0};
  snapshot->token = std::to_string(llvm::sys::Process::getProcessId()) + "." +
                    std::to_string(++nextSession);
  return {createInference(snapshot), createGuidance(snapshot), createHcuLayoutMaterialization(snapshot),
          [snapshot](unsigned cap, bool seeds) {
            return layoutCatalog(snapshot->module, cap, true, {}, seeds, nullptr, snapshot.get());
          },
          [snapshot](const std::string &spelling) { return snapshot->intern(spelling); },
          [snapshot](const std::string &op, const std::string &side, unsigned index, unsigned id)
              -> llvm::Expected<std::string> {
            if (!id || id > snapshot->spellings.size())
              return llvm::createStringError(llvm::inconvertibleErrorCode(), "Unknown session encoding ID");
            return inferHcuLayoutConfigIndexed(*snapshot, op, side, index, snapshot->spellings[id - 1]);
          }, snapshot->token};
}

#include "ParallelReductionChains.inc"
#include "LayoutUseInterfaces.inc"
#include "SharedLayoutInterfaces.inc"
#include "ObservableLayoutState.inc"

namespace {
std::optional<int64_t> staticFieldConstant(Value value) {
  auto op = value.getDefiningOp<arith::ConstantOp>();
  if (!op) return std::nullopt;
  if (auto integer = dyn_cast<IntegerAttr>(op.getValue())) {
    if (integer.getValue().getBitWidth() > 64) return std::nullopt;
    return integer.getValue().getSExtValue();
  }
  if (auto dense = dyn_cast<DenseIntElementsAttr>(op.getValue());
      dense && dense.isSplat() && isa<IntegerType>(dense.getElementType()) &&
      cast<IntegerType>(dense.getElementType()).getWidth() <= 64)
    return dense.getSplatValue<APInt>().getSExtValue();
  return std::nullopt;
}

bool staticFieldUniformScalar(Value value) {
  if (isa<RankedTensorType>(value.getType())) return false;
  if (auto arg = dyn_cast<BlockArgument>(value))
    return isa<triton::FuncOp>(arg.getOwner()->getParentOp());
  Operation *op = value.getDefiningOp();
  if (!op || !isMemoryEffectFree(op) || op->getNumRegions()) return false;
  StringRef name = op->getName().getStringRef();
  if (name == "tt.get_program_id" || name == "tt.get_num_programs") return true;
  if (!name.starts_with("arith.") && !isa<AddPtrOp>(op)) return false;
  return llvm::all_of(op->getOperands(), staticFieldUniformScalar);
}

bool staticFieldUniformTensor(Value value) {
  if (auto splat = value.getDefiningOp<SplatOp>())
    return staticFieldUniformScalar(splat->getOperand(0));
  return staticFieldConstant(value).has_value();
}

bool staticFieldConsecutive(Value value, int64_t extent) {
  if (auto range = value.getDefiningOp<MakeRangeOp>())
    return range.getEndAttr().getInt() - range.getStartAttr().getInt() == extent;
  if (auto add = value.getDefiningOp<arith::AddIOp>())
    return (staticFieldConsecutive(add.getLhs(), extent) && staticFieldUniformTensor(add.getRhs())) ||
           (staticFieldConsecutive(add.getRhs(), extent) && staticFieldUniformTensor(add.getLhs()));
  return false;
}

struct StaticFieldAddress {
  Value base, dynamic;
  int64_t field = 0;
  bool valid = false;
};

std::pair<Value, int64_t> staticFieldOffset(Value value) {
  if (auto constant = staticFieldConstant(value)) return {{}, *constant};
  if (auto add = value.getDefiningOp<arith::AddIOp>()) {
    if (auto c = staticFieldConstant(add.getRhs())) return {add.getLhs(), *c};
    if (auto c = staticFieldConstant(add.getLhs())) return {add.getRhs(), *c};
  }
  return {value, 0};
}

StaticFieldAddress staticFieldAddress(Value ptr) {
  auto add = ptr.getDefiningOp<AddPtrOp>();
  if (!add) return {};
  auto [dynamic, field] = staticFieldOffset(add.getOffset());
  if (dynamic) return {add.getPtr(), dynamic, field, true};
  auto parent = staticFieldAddress(add.getPtr());
  if (parent.valid) {
    bool overflow = false;
    auto sum = APInt(64, uint64_t(parent.field)).sadd_ov(APInt(64, uint64_t(field)), overflow);
    if (overflow) return {};
    parent.field = sum.getSExtValue();
  }
  return parent;
}

struct StaticFieldGroup {
  Block *block;
  Value base, dynamic;
  RankedTensorType ptrType;
  DictionaryAttr attributes;
  bool load, mask, other;
  SmallVector<std::pair<Operation *, int64_t>> fields;
};
} // namespace

llvm::Expected<HcuStaticPackingResult> packHcuStaticFields(
    ModuleOp module, const std::string &mode) {
  if (mode == "chains") return batchHcuParallelReductionChains(module);
  auto [recipe, origin] = StringRef(mode).split('@');
  if (recipe == "shared-interfaces" || recipe == "shared-interface-potential" ||
      recipe == "shared-no-phase" || recipe == "shared-bank-phase" || recipe == "shared-rotating" ||
      recipe == "shared-padded" || recipe == "shared-linear")
    return refineHcuSharedInterfaces(module, recipe, origin);
  if (mode == "use-ownership" || mode == "scalar-views" || mode == "scalar-view-potential")
    return refineHcuUseInterfaces(module, mode);
  if (mode != "inputs" && mode != "outputs" && mode != "all")
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Unknown static packing mode");
  if (failed(verify(module)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Static packing requires verified source TTIR");
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  if (target && target.getValue() != "hip:gfx936")
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Static packing requires HCU TTIR");
  OwningOpRef<ModuleOp> storage(cast<ModuleOp>(module->clone()));
  ModuleOp clone = *storage;
  llvm::DenseMap<Operation *, std::string> originalIds;
  clone->walk<WalkOrder::PreOrder>([&](Operation *op) {
    originalIds[op] = "ttir" + std::to_string(originalIds.size());
  });
  std::string opaque;
  clone->walk([&](Operation *op) {
    StringRef name = op->getName().getStringRef();
    if (opaque.empty() && (isa<ElementwiseInlineAsmOp>(op) ||
        name == "gpu.thread_id" || name == "gpu.lane_id" || name == "gpu.subgroup_id"))
      opaque = originalIds.lookup(op);
  });
  SmallVector<StaticFieldGroup> groups;
  clone->walk([&](Operation *op) {
    if (!opaque.empty()) return;
    bool load = isa<LoadOp>(op), store = isa<StoreOp>(op);
    if (!load && !store) return;
    if (auto hints = op->getAttrOfType<StringAttr>("flagtree_hints");
        hints && !hints.getValue().empty()) return;
    if ((load && mode == "outputs") || (store && mode == "inputs")) return;
    if (auto ld = dyn_cast<LoadOp>(op))
      if (ld.getIsVolatile() || !ld.getBoundaryCheck().empty() || ld.getPadding()) return;
    if (auto st = dyn_cast<StoreOp>(op))
      if (!st.getBoundaryCheck().empty()) return;
    Value ptr = op->getOperand(0);
    auto type = dyn_cast<RankedTensorType>(ptr.getType());
    if (!type || type.getRank() != 1 || type.getEncoding() || type.getDimSize(0) <= 0) return;
    auto element = dyn_cast<triton::PointerType>(type.getElementType());
    if (!element || element.getAddressSpace() != 1 || !element.getPointeeType().isIntOrFloat()) return;
    unsigned bits = element.getPointeeType().getIntOrFloatBitWidth();
    if (bits < 8 || bits > 64 || !llvm::isPowerOf2_32(bits)) return;
    auto address = staticFieldAddress(ptr);
    if (!address.valid) return;
    auto splat = address.base.getDefiningOp<SplatOp>();
    if (!splat || !staticFieldUniformScalar(splat->getOperand(0))) return;
    auto offsetType = dyn_cast<RankedTensorType>(address.dynamic.getType());
    if (!offsetType || !offsetType.getElementType().isInteger(32)) return;
    bool hasMask = load ? bool(cast<LoadOp>(op).getMask()) : bool(cast<StoreOp>(op).getMask());
    bool hasOther = load && bool(cast<LoadOp>(op).getOther());
    auto found = llvm::find_if(groups, [&](const auto &g) {
      return g.block == op->getBlock() && g.base == address.base &&
             g.dynamic == address.dynamic && g.ptrType == type && g.load == load &&
             g.mask == hasMask && g.other == hasOther &&
             g.attributes == op->getAttrDictionary();
    });
    if (found == groups.end()) {
      groups.push_back({op->getBlock(), address.base, address.dynamic, type,
                        op->getAttrDictionary(), load, hasMask, hasOther, {}});
      found = std::prev(groups.end());
    }
    found->fields.emplace_back(op, address.field);
  });
  Array certificates, rejected;
  if (!opaque.empty())
    rejected.push_back(Object{{"first_operation", opaque},
        {"reason", "physical-thread-sensitive operation prevents structural packing"}});
  for (auto &group : groups) {
    unsigned count = group.fields.size();
    if (count < 2) continue;
    auto reject = [&](StringRef reason) {
      rejected.push_back(Object{{"first_operation", originalIds.lookup(group.fields[0].first)},
                                {"reason", reason.str()}});
    };
    if (!llvm::isPowerOf2_32(count) || count > 64) { reject("field group must be dyadic and at most one Wave64"); continue; }
    auto ordered = group.fields;
    llvm::sort(ordered, [](auto a, auto b) { return a.second < b.second; });
    bool residues = true;
    for (unsigned i = 0; i < count; ++i) residues &= ordered[i].second == i;
    if (!residues) { reject("fields are not the complete contiguous residue set"); continue; }
    auto multiply = group.dynamic.getDefiningOp<arith::MulIOp>();
    Value index;
    if (multiply) {
      if (staticFieldConstant(multiply.getRhs()) == int64_t(count)) index = multiply.getLhs();
      else if (staticFieldConstant(multiply.getLhs()) == int64_t(count)) index = multiply.getRhs();
    }
    int64_t extent = group.ptrType.getDimSize(0);
    // i32 consecutive coordinates modulo 2^32 are injective over this tile.
    // Require ample headroom; joined original pointers preserve overflow bits.
    if (!index || extent > (int64_t(1) << 30) / count ||
        !staticFieldConsecutive(index, extent)) {
      reject("missing dyadic-stride/consecutive-coordinate proof"); continue;
    }
    llvm::SmallSetVector<Operation *, 32> members;
    Operation *first = group.fields[0].first, *last = first;
    for (auto entry : group.fields) {
      members.insert(entry.first);
      if (entry.first->isBeforeInBlock(first)) first = entry.first;
      if (last->isBeforeInBlock(entry.first)) last = entry.first;
    }
    bool safe = true;
    for (Operation *op = first; op && op != last; op = op->getNextNode()) {
      if (members.contains(op)) continue;
      if (op->getNumRegions()) { safe = false; break; }
      if (isMemoryEffectFree(op)) continue;
      if (group.load) {
        if (auto read = dyn_cast<LoadOp>(op); read && !read.getIsVolatile()) continue;
      }
      safe = false; break;
    }
    if (group.load)
      for (auto entry : ordered)
        for (Operation *user : entry.first->getResult(0).getUsers()) {
          Operation *ancestor = user;
          while (ancestor && ancestor->getBlock() != group.block) ancestor = ancestor->getParentOp();
          if (!ancestor || !last->isBeforeInBlock(ancestor)) safe = false;
        }
    if (!safe) { reject("memory effects/control/dominance prevent movement to final access"); continue; }
    OpBuilder builder(last);
    std::string tag = "hcu.layout.packing.group" + std::to_string(certificates.size());
    SmallVector<Location> origins;
    for (auto entry : ordered) origins.push_back(entry.first->getLoc());
    auto loc = NameLoc::get(builder.getStringAttr(tag), FusedLoc::get(clone.getContext(), origins));
    auto pack = [&](ArrayRef<Value> values) {
      std::function<Value(ArrayRef<Value>)> tree = [&](ArrayRef<Value> inputs) -> Value {
        if (inputs.size() == 1) return inputs[0];
        SmallVector<Value> even, odd;
        for (unsigned i = 0; i < inputs.size(); ++i) (i % 2 ? odd : even).push_back(inputs[i]);
        return JoinOp::create(builder, loc, tree(even), tree(odd)).getResult();
      };
      Value joined = tree(values);
      return ReshapeOp::create(builder, loc, ArrayRef<int64_t>{extent * count}, joined, false).getResult();
    };
    SmallVector<Value> offsets, masks, others, values;
    bool haveMask = group.mask, haveOther = group.other;
    for (auto entry : ordered) {
      // Join INTEGER coordinates, never tensor pointers. Pointer join/reshape
      // cannot be represented by the HCU pointer-pair canonicalizer. Preserve
      // the exact original GEP semantics: extend each complete original
      // offset before summing, rather than rebuilding dynamic+field in i32
      // (which would change overflow/sign-extension at a field boundary).
      Value ptr = entry.first->getOperand(0), offset;
      while (ptr != group.base) {
        auto add = cast<AddPtrOp>(ptr.getDefiningOp());
        Value step = add.getOffset();
        Type wideType = builder.getI64Type();
        if (auto tensor = dyn_cast<RankedTensorType>(step.getType()))
          wideType = RankedTensorType::get(tensor.getShape(), builder.getI64Type());
        if (getElementTypeOrSelf(step.getType()).getIntOrFloatBitWidth() < 64)
          step = arith::ExtSIOp::create(builder, loc, wideType, step);
        if (!isa<RankedTensorType>(step.getType()))
          step = SplatOp::create(builder, loc,
              RankedTensorType::get({extent}, builder.getI64Type()), step);
        offset = offset ? arith::AddIOp::create(builder, loc, offset, step).getResult() : step;
        ptr = add.getPtr();
      }
      offsets.push_back(offset);
      if (group.load) {
        auto op = cast<LoadOp>(entry.first);
        if (haveMask) masks.push_back(op.getMask());
        if (haveOther) others.push_back(op.getOther());
      } else {
        auto op = cast<StoreOp>(entry.first);
        values.push_back(op.getValue());
        if (haveMask) masks.push_back(op.getMask());
      }
    }
    Operation *packed = builder.clone(*ordered[0].first);
    packed->setLoc(loc);
    packed->setAttr("hcu.layout.packing_fields", builder.getI32IntegerAttr(count));
    if (group.load && mode == "inputs")
      packed->setAttr("hcu.layout.packing_half_field", builder.getUnitAttr());
    // Insert join/view producers before the clone, without rebuilding indices.
    builder.setInsertionPoint(packed);
    auto packedPointerType = RankedTensorType::get({extent * count}, group.ptrType.getElementType());
    Value base = SplatOp::create(builder, loc, packedPointerType,
                                cast<SplatOp>(group.base.getDefiningOp()).getSrc());
    Value address = AddPtrOp::create(builder, loc, packedPointerType, base, pack(offsets));
    packed->setOperand(0, address);
    if (group.load) {
      if (haveMask) packed->setOperand(1, pack(masks));
      if (haveOther) packed->setOperand(haveMask ? 2 : 1, pack(others));
      Type element = cast<triton::PointerType>(group.ptrType.getElementType()).getPointeeType();
      packed->getResult(0).setType(RankedTensorType::get({extent * count}, element));
      builder.setInsertionPointAfter(packed);
      SmallVector<int64_t> treeShape{extent};
      for (unsigned n = count; n > 1; n /= 2) treeShape.push_back(2);
      Value shaped = ReshapeOp::create(builder, loc, treeShape, packed->getResult(0), false).getResult();
      SmallVector<Value> extracted(count);
      std::function<void(Value, SmallVector<unsigned>)> split = [&](Value v, SmallVector<unsigned> slots) {
        if (slots.size() == 1) { extracted[slots[0]] = v; return; }
        auto pair = SplitOp::create(builder, loc, v);
        SmallVector<unsigned> even, odd;
        for (unsigned i = 0; i < slots.size(); ++i) (i % 2 ? odd : even).push_back(slots[i]);
        split(pair->getResult(0), even); split(pair->getResult(1), odd);
      };
      SmallVector<unsigned> slots(count); std::iota(slots.begin(), slots.end(), 0u);
      split(shaped, slots);
      for (unsigned i = 0; i < count; ++i) ordered[i].first->getResult(0).replaceAllUsesWith(extracted[i]);
    } else {
      packed->setOperand(1, pack(values));
      if (haveMask) packed->setOperand(2, pack(masks));
    }
    Array ids;
    for (auto entry : ordered) ids.push_back(originalIds.lookup(entry.first));
    certificates.push_back(Object{{"tag", tag}, {"kind", group.load ? "load" : "store"},
        {"original_operations", std::move(ids)}, {"field_count", int64_t(count)},
        {"token_extent", extent}, {"original_pointer_type", printType(group.ptrType)},
        {"coordinate_map", "z=field_count*t+field; even/odd join tree"},
        {"pointer_offsets_masks_other_joined_exactly", true}, {"default_attributes_preserved", true},
        {"pointer_offset_extension", "sign-extend each original GEP operand to i64 before accumulation"},
        {"movement_effects_checked", true}, {"all_uses_dominated", true},
        {"store_address_injectivity_proven", !group.load}, {"argument_noalias_assumed", false}});
    for (auto entry : ordered) entry.first->erase();
  }
  if (failed(verify(clone)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Static packing failed native verification");
  Object proof{{"schema", "hcu-static-field-packing.v1"}, {"mode", mode},
      {"source_fingerprint", hcuLayoutModuleFingerprint(module)},
      {"transformed_fingerprint", hcuLayoutModuleFingerprint(clone)},
      {"groups", std::move(certificates)}, {"rejected", std::move(rejected)},
      {"gpu_correctness_checked", false}, {"semantic_proof_kind", "exact original GEP offsets and field joins with inverse split"}};
  return HcuStaticPackingResult{storage.release(), llvm::formatv("{0:2}", llvm::json::Value(std::move(proof))).str()};
}

} // namespace mlir::triton::gpu
