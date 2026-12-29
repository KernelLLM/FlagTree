// Singleton metadata can feed several memory packets with different layouts.
// Materialize it once as a scalar before any per-consumer broadcast. In the
// early variant also place independent indices before the first bulk read.
#include "HCULayout/LayoutPlanning.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {
// Recompose a packed address with no padding between segments.
// (x / n) * (stride * n) + (x % n) * stride == x * stride, also
// for negative x with truncating division and modulo-width arithmetic.
void collapseSegments(arith::AddIOp add) {
  for (unsigned side : {0u, 1u}) {
    auto major = add->getOperand(side).getDefiningOp<arith::MulIOp>();
    auto minor = add->getOperand(1 - side).getDefiningOp<arith::MulIOp>();
    if (!major || !minor)
      continue;
    auto q = major.getLhs().getDefiningOp<arith::DivSIOp>();
    auto r = minor.getLhs().getDefiningOp<arith::RemSIOp>();
    APInt width, page, stride;
    if (!q || !r || q.getLhs() != r.getLhs() || q.getRhs() != r.getRhs() ||
        !matchPattern(q.getRhs(), m_ConstantInt(&width)) ||
        !matchPattern(major.getRhs(), m_ConstantInt(&page)) ||
        !matchPattern(minor.getRhs(), m_ConstantInt(&stride)) ||
        !width.isStrictlyPositive() || width * stride != page)
      continue;
    IRRewriter b(add.getContext());
    b.setInsertionPoint(add);
    b.replaceOpWithNewOp<arith::MulIOp>(add, q.getLhs(), minor.getRhs());
    return;
  }
}
} // namespace

std::vector<std::vector<unsigned>>
ttg::scheduleIndexPackets(ModuleOp module,
                          const std::vector<unsigned> &distinct, bool early,
                          bool apply) {
  auto functions = module.getOps<tt::FuncOp>();
  if (!llvm::hasSingleElement(functions))
    return {};
  auto fn = *functions.begin();
  if (!tt::isKernel(fn) || !llvm::hasSingleElement(fn.getBody()))
    return {};
  auto &block = fn.getBody().front();
  llvm::SetVector<unsigned> reads, writes;
  SmallVector<tt::LoadOp> scalar;
  SmallVector<arith::AddIOp> sums;
  Operation *bulk = nullptr;
  bool crossing = false;
  for (Operation &op : block.without_terminator()) {
    if (op.getNumRegions() || isa<tt::ElementwiseInlineAsmOp>(&op))
      return {};
    if (auto store = dyn_cast<tt::StoreOp>(&op)) {
      if (early) {
        auto arg = globalPointerArgument(store.getPtr());
        if (!arg || !llvm::is_contained(distinct, *arg))
          return {};
        writes.insert(*arg);
      }
      continue;
    }
    if (auto load = dyn_cast<tt::LoadOp>(&op)) {
      if (load.getIsVolatile())
        return {};
      auto ty = dyn_cast<RankedTensorType>(load.getType());
      if (!ty || !ty.hasStaticShape())
        continue;
      if (ty.getNumElements() != 1) {
        if (!bulk && writes.empty())
          bulk = &op;
        continue;
      }
      if (!isa<IntegerType>(ty.getElementType()) ||
          !load.getPtr().getDefiningOp<tt::SplatOp>() || load.getMask() ||
          load.getOther() || !load.getBoundaryCheck().empty() ||
          (op.getAttrOfType<StringAttr>("flagtree_hints") &&
           !op.getAttrOfType<StringAttr>("flagtree_hints").getValue().empty()))
        continue;
      auto arg = globalPointerArgument(load.getPtr());
      if (!arg)
        return {};
      scalar.push_back(load);
      reads.insert(*arg);
      crossing |= !writes.empty();
      continue;
    }
    if (!isMemoryEffectFree(&op))
      return {};
    if (auto add = dyn_cast<arith::AddIOp>(&op))
      sums.push_back(add);
  }
  if (scalar.empty() || !bulk)
    return {};
  DenseSet<Operation *> move;
  if (early) {
    if (!crossing ||
        llvm::any_of(reads, [&](unsigned a) { return writes.contains(a); }))
      return {};
    SmallVector<Operation *> stack;
    for (auto load : scalar)
      stack.push_back(load);
    while (!stack.empty()) {
      Operation *op = stack.pop_back_val();
      if (op->isBeforeInBlock(bulk) || !move.insert(op).second)
        continue;
      if (isa<tt::LoadOp>(op)) {
        if (!llvm::is_contained(scalar, cast<tt::LoadOp>(op)))
          return {};
      } else if (!isSpeculatable(op)) {
        return {};
      }
      for (auto operand : op->getOperands())
        if (auto *def = operand.getDefiningOp())
          stack.push_back(def);
    }
  }
  if (apply) {
    for (auto &op : llvm::make_early_inc_range(block))
      if (move.contains(&op))
        op.moveBefore(bulk);
    for (auto load : scalar) {
      IRRewriter b(load.getContext());
      b.setInsertionPoint(load);
      auto ptr = load.getPtr().getDefiningOp<tt::SplatOp>().getSrc();
      Value single = tt::LoadOp::create(b, load.getLoc(), ptr, load.getCache(),
                                        load.getEvict(), false);
      b.replaceOpWithNewOp<tt::SplatOp>(load, load.getType(), single);
    }
    for (auto add : sums)
      collapseSegments(add);
  }
  return {std::vector<unsigned>(reads.begin(), reads.end()),
          std::vector<unsigned>(writes.begin(), writes.end())};
}

// Collect read packets on the producer side of a reduction instead of
// stalling its consumer on a fresh load. An address may depend on the
// induction variable, never on a crossed reduction, read or control edge.
// The only effect crossed other than ordinary reads is a store whose
// allocation is checked against the moved reads at launch.
std::vector<std::vector<unsigned>>
ttg::earlyReadPackets(ModuleOp module, const std::vector<unsigned> &distinct,
                      bool apply) {
  auto functions = module.getOps<tt::FuncOp>();
  if (!llvm::hasSingleElement(functions) || !tt::isKernel(*functions.begin()))
    return {};
  auto fn = *functions.begin();
  llvm::SetVector<Block *> blocks;
  fn.walk([&](tt::ReduceOp op) { blocks.insert(op->getBlock()); });
  for (auto *block : blocks) {
    llvm::SetVector<unsigned> reads, writes;
    SmallVector<Operation *> seeds;
    DenseSet<Operation *> move;
    Operation *anchor = nullptr;
    for (Operation &op : block->without_terminator()) {
      if (isa<tt::ReduceOp>(op) && isMemoryEffectFree(&op)) {
        if (!anchor)
          anchor = &op;
        continue;
      }
      if (!anchor)
        continue;
      if (auto store = dyn_cast<tt::StoreOp>(&op)) {
        auto arg = globalPointerArgument(store.getPtr());
        if (!arg || !llvm::is_contained(distinct, *arg))
          break;
        writes.insert(*arg);
        continue;
      }
      if (auto load = dyn_cast<tt::LoadOp>(&op)) {
        if (load.getIsVolatile())
          break;
        auto base = globalPointerArgument(load.getPtr());
        if (!base || writes.contains(*base))
          continue;
        DenseSet<Operation *> slice;
        SmallVector<Operation *> stack{&op};
        bool valid = true;
        while (!stack.empty()) {
          auto *def = stack.pop_back_val();
          if (def->getBlock() != block || def->isBeforeInBlock(anchor) ||
              !slice.insert(def).second)
            continue;
          if (def != &op && (def->getNumRegions() || !isSpeculatable(def) ||
                             !isMemoryEffectFree(def) ||
                             isa<tt::ElementwiseInlineAsmOp>(def))) {
            valid = false;
            break;
          }
          for (auto v : def->getOperands())
            if (auto *producer = v.getDefiningOp())
              stack.push_back(producer);
        }
        if (valid) {
          if (!writes.empty())
            reads.insert(*base);
          move.insert(slice.begin(), slice.end());
          seeds.push_back(&op);
        }
        continue;
      }
      if (!isMemoryEffectFree(&op) || op.getNumRegions() ||
          isa<tt::ElementwiseInlineAsmOp>(&op))
        break;
    }
    if (seeds.empty() ||
        llvm::any_of(reads, [&](unsigned a) { return writes.contains(a); }))
      continue;
    if (apply)
      for (auto &op : llvm::make_early_inc_range(*block))
        if (move.contains(&op))
          op.moveBefore(anchor);
    if (reads.empty())
      writes.clear();
    return {std::vector<unsigned>(reads.begin(), reads.end()),
            std::vector<unsigned>(writes.begin(), writes.end())};
  }
  return {};
}
