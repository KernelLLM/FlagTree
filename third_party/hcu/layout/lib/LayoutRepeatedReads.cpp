// Keep a small, repeatedly visited input tile in SSA between sibling
// workgroup phases. The loops retain their order, including all effects on
// private shared memory. A global write or unknown effect ends the lifetime.
#include "HCULayout/LayoutPlanning.h"
#include "HCULayout/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Dominance.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/CSE.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {
bool preservesReads(Operation *op) {
  if (auto store = dyn_cast<tt::StoreOp>(op))
    return ttg::isPrivateSharedWrite(store.getPtr());
  if (auto atomic = dyn_cast<tt::AtomicRMWOp>(op))
    return ttg::supportsHcuAtomicLayout(op) &&
           atomic.getScope() == tt::MemSyncScope::CTA &&
           ttg::isPrivateSharedWrite(atomic.getPtr());
  if (auto load = dyn_cast<tt::LoadOp>(op))
    return !load.getIsVolatile();
  return isa<ttg::LocalAllocOp>(op) ||
         (!isa<tt::ElementwiseInlineAsmOp>(op) && isMemoryEffectFree(op));
}

// Check pointer, predicate, other and attributes. Only induction variables
// with identical iteration numbers may differ. Never compare payload values.
struct SameRead {
  Value left, right;
  DenseSet<std::pair<Value, Value>> proved;

  bool equivalent(Operation *a, Operation *b) {
    return OperationEquivalence::isEquivalentTo(
        a, b, [&](Value x, Value y) { return success(equal(x, y)); }, nullptr,
        OperationEquivalence::IgnoreLocations);
  }

  bool equal(Value x, Value y) {
    if (x == y || (x == left && y == right) || proved.contains({x, y}))
      return true;
    auto *a = x.getDefiningOp(), *b = y.getDefiningOp();
    if (!a || !b || a->getNumResults() != 1 || b->getNumResults() != 1 ||
        a->getName() != b->getName() || a->getNumRegions() ||
        !(isa<tt::AddPtrOp, tt::SplatOp, tt::MakeRangeOp, tt::ExpandDimsOp,
              tt::BroadcastOp, tt::GetProgramIdOp>(a) ||
          a->getName().getDialectNamespace() == "arith"))
      return false;
    if (!equivalent(a, b))
      return false;
    proved.insert({x, y});
    return true;
  }
};

struct Phase {
  scf::ForOp loop;
  tt::LoadOp read;
  unsigned trips = 0;

  bool matches(Phase other) {
    return trips == other.trips &&
           SameRead{loop.getInductionVar(), other.loop.getInductionVar(), {}}
               .equivalent(read, other.read);
  }

  // A zero-based unit-stride loop visits each retained tile once. Map the
  // induction value explicitly and substitute only the proved load result.
  void expand(IRRewriter &b, SmallVectorImpl<Value> &values) {
    bool first = values.empty();
    b.setInsertionPoint(loop);
    for (unsigned i = 0; i < trips; ++i) {
      IRMapping mapping;
      Value iv = arith::ConstantOp::create(b, loop.getLoc(), b.getI32IntegerAttr(i));
      mapping.map(loop.getInductionVar(), iv);
      for (auto &op : loop.getBody()->without_terminator()) {
        if (!first && &op == read.getOperation())
          mapping.map(read.getResult(), values[i]);
        else
          b.clone(op, mapping);
      }
      if (first)
        values.push_back(mapping.lookup(read.getResult()));
    }
    b.eraseOp(loop);
  }
};

std::optional<Phase> candidate(scf::ForOp loop, unsigned threads) {
  APInt count, step;
  if (loop.getNumResults() || !loop.getInductionVar().getType().isInteger(32) ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_ConstantInt(&step)) || !step.isOne() ||
      !matchPattern(loop.getUpperBound(), m_ConstantInt(&count)) ||
      !count.isStrictlyPositive() || count.ult(2) || count.ugt(4))
    return std::nullopt;
  tt::LoadOp read;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (op.getNumRegions())
      return std::nullopt;
    auto load = dyn_cast<tt::LoadOp>(op);
    if (!load || !ttg::globalPointerArgument(load.getPtr()))
      continue;
    if (read || load.getIsVolatile() || !load.getBoundaryCheck().empty() ||
        (load.getMask() && !load.getOther()))
      return std::nullopt;
    read = load;
  }
  if (!read)
    return std::nullopt;
  auto type = dyn_cast<RankedTensorType>(read.getType());
  // Limit code growth to four copies, and retained data to one full
  // vector transaction (128 bits) per participating thread.
  if (!type || !type.getElementType().isIntOrFloat() ||
      uint64_t(type.getNumElements()) >
          uint64_t(threads) * 128 / type.getElementType().getIntOrFloatBitWidth() / count.getZExtValue())
    return std::nullopt;
  return Phase{loop, read, unsigned(count.getZExtValue())};
}

// Run after sibling reuse. Expanding the loops earlier would destroy
// the equivalence between induction variables used by SameRead.
static unsigned shortStream(scf::ForOp loop) {
  APInt bound, step;
  if (loop->hasAttr("tt.loop_unroll_factor") || loop->hasAttr(tt::kNumStagesAttrName) ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_ConstantInt(&step)) || !step.isOne() ||
      !matchPattern(loop.getUpperBound(), m_ConstantInt(&bound)) ||
      bound.ult(2) || bound.ugt(8))
    return 0;
  unsigned trips = bound.getZExtValue();
  unsigned operations = 0;
  int64_t bytes = 0;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (++operations * trips > 128 || op.getNumRegions() ||
        isa<tt::DotOp, tt::DotScaledOp, tt::ElementwiseInlineAsmOp>(op))
      return 0;
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      auto ty = dyn_cast<RankedTensorType>(load.getType());
      if (load.getIsVolatile() || !ty || !ty.getElementType().isIntOrFloat())
        return 0;
      bytes += ty.getNumElements() * ((ty.getElementTypeBitWidth() + 7) / 8);
    } else if (!isPure(&op)) {
      return 0;
    }
  }
  return bytes && bytes <= 16384 / trips ? trips : 0;
}

struct RepeatedReads : PassWrapper<RepeatedReads, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RepeatedReads)
  explicit RepeatedReads(unsigned waves) : threads(waves * 64) {}
  StringRef getArgument() const override { return "hcu-layout-repeated-reads"; }

  void runOnOperation() override {
    IRRewriter b(&getContext());
    bool changed = false;
    for (auto fn : getOperation().getOps<tt::FuncOp>()) {
      if (!tt::isKernel(fn) || !llvm::hasSingleElement(fn.getBody()))
        continue;
      SmallVector<Phase> phases;
      auto flush = [&] {
        if (phases.size() > 1) {
          SmallVector<Value> values;
          for (auto phase : phases)
            phase.expand(b, values);
          changed = true;
        }
        phases.clear();
      };
      for (auto &op : llvm::make_early_inc_range(fn.getBody().front())) {
        auto loop = dyn_cast<scf::ForOp>(op);
        if (!loop) {
          if (!preservesReads(&op))
            flush();
          continue;
        }
        if (!llvm::all_of(loop.getBody()->without_terminator(),
                          [](Operation &inner) { return preservesReads(&inner); })) {
          flush();
          continue;
        }
        if (auto phase = candidate(loop, threads)) {
          if (!phases.empty() && !phases.front().matches(*phase))
            flush();
          phases.push_back(*phase);
        }
      }
      flush();
      SmallVector<std::pair<scf::ForOp, unsigned>> streams;
      fn.walk([&](scf::ForOp loop) {
        if (unsigned trips = shortStream(loop))
          streams.emplace_back(loop, trips);
      });
      for (auto [loop, trips] : streams)
        changed |= succeeded(loopUnrollByFactor(loop, trips));
    }
    if (changed) {
      DominanceInfo dom(getOperation());
      eliminateCommonSubExpressions(b, dom, getOperation());
    }
  }
  unsigned threads;
};
} // namespace

std::unique_ptr<Pass> mlir::createHCULayoutRepeatedReadsPass(unsigned waves) {
  return std::make_unique<RepeatedReads>(waves);
}
