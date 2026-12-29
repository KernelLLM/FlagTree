// Loop-local choices consumed by the normal HCU software pipeline.
#include "HCULayout/LayoutPlanning.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"

using namespace mlir;
namespace tt = mlir::triton;

namespace {
int64_t tripCount(scf::ForOp loop) {
  APInt step, limit;
  if (!matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_ConstantInt(&step)) || !step.isOne() ||
      !matchPattern(loop.getUpperBound(), m_ConstantInt(&limit)) ||
      !limit.isStrictlyPositive() || !limit.isSignedIntN(64))
    return 0;
  return limit.getSExtValue();
}

bool compactBuffers(scf::ForOp loop, unsigned stages) {
  int64_t bytes = 0;
  bool contraction = false;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (op.getNumRegions())
      return false;
    contraction |= isa<tt::DotOp>(op);
    if (auto read = dyn_cast<tt::LoadOp>(op)) {
      if (read.getIsVolatile())
        return false;
      auto tile = dyn_cast<RankedTensorType>(read.getType());
      if (tile && tile.getRank() == 2 && tile.getElementType().isIntOrFloat())
        bytes += tile.getNumElements() * llvm::divideCeil(tile.getElementTypeBitWidth(), 8u);
    }
  }
  // Compare shallower staging when ramp-up dominates, or the fills alone
  // could prevent two CTAs from sharing the 64 KiB gfx936 LDS.
  int64_t ramp = stages - 1;
  int64_t trips = tripCount(loop);
  return contraction && bytes && (bytes > 32768 / ramp || (trips > 1 && trips <= 2 * ramp));
}

RankedTensorType wider(Value value, unsigned dim) {
  auto tensor = cast<RankedTensorType>(value.getType());
  SmallVector<int64_t> shape(tensor.getShape());
  shape[dim] *= 2;
  return cast<RankedTensorType>(tensor.clone(shape));
}

// Prove the stride in K before cloning any IR. The left and right slices
// have separate maps, even when a single range also indexes the output.
struct Strip {
  int64_t k;
  unsigned axis;
  unsigned slot;
  tt::LoadOp read;
  tt::AddPtrOp next;
  DenseMap<Value, unsigned> axes;
  DenseMap<Value, int> strides;
  SmallVector<Value> order;

  Strip(int64_t k, unsigned axis) : k(k), axis(axis) {}

  int stride(Value v, unsigned dim) {
    if (auto found = strides.find(v); found != strides.end())
      return axes.lookup(v) == dim ? found->second : -1;
    Operation *op = v.getDefiningOp();
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (!op || !ty || ty.getEncoding() || dim >= ty.getRank() ||
        ty.getDimSize(dim) != k || op->getNumResults() != 1)
      return -1;
    int result = 0;
    if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
      if (range.getStart() || range.getEnd() != k)
        return -1;
      result = 1;
    } else if (auto expand = dyn_cast<tt::ExpandDimsOp>(op)) {
      unsigned inserted = expand.getAxis();
      if (inserted == dim)
        return -1;
      result = stride(expand.getSrc(), dim - (inserted < dim));
    } else if (auto bcast = dyn_cast<tt::BroadcastOp>(op)) {
      Value src = bcast.getSrc();
      if (cast<RankedTensorType>(src.getType()).getDimSize(dim) != 1)
        result = stride(src, dim);
    } else if (isa<arith::ExtSIOp, arith::ExtUIOp>(op)) {
      result = stride(op->getOperand(0), dim);
    } else if (isa<tt::AddPtrOp, arith::AddIOp>(op)) {
      // Extending a wrapped i32 sum across a strip boundary is unsound.
      if (auto add = dyn_cast<arith::AddIOp>(op))
        if (!ty.getElementType().isInteger(64) ||
            add.getOverflowFlags() != arith::IntegerOverflowFlags::none)
          return -1;
      int a = stride(op->getOperand(0), dim);
      int b = stride(op->getOperand(1), dim);
      if (a < 0 || b < 0 || a + b > 1)
        return -1;
      result = a + b;
    } else if (auto literal = dyn_cast<arith::ConstantOp>(op)) {
      if (!isa<SplatElementsAttr>(literal.getValue()))
        return -1;
    } else if (!isa<tt::SplatOp>(op)) {
      return -1;
    }
    axes[v] = dim;
    strides[v] = result;
    order.push_back(v);
    return result;
  }

  bool analyze(scf::ForOp loop, Value operand) {
    read = operand.getDefiningOp<tt::LoadOp>();
    if (!read || read->getBlock() != loop.getBody() || !operand.hasOneUse() ||
        read.getIsVolatile() || read.getPadding() || !read.getBoundaryCheck().empty())
      return false;
    auto arg = dyn_cast<BlockArgument>(read.getPtr());
    if (!arg || !arg.getArgNumber() || arg.getOwner() != loop.getBody() ||
        !llvm::hasNItems(arg.getUses(), 2))
      return false;
    slot = arg.getArgNumber() - 1;
    next = loop.getBody()->getTerminator()->getOperand(slot).getDefiningOp<tt::AddPtrOp>();
    if (!next || next.getPtr() != arg || !loop.getResult(slot).use_empty())
      return false;
    auto delta = next.getOffset().getDefiningOp<arith::ConstantOp>();
    if (!delta || !isa<SplatElementsAttr>(delta.getValue()))
      return false;
    APInt step = cast<SplatElementsAttr>(delta.getValue()).getSplatValue<APInt>();
    if (step.getBitWidth() < 32 || step != uint64_t(k) ||
        stride(loop.getInitArgs()[slot], axis) != 1)
      return false;
    for (Value extra : read->getOperands().drop_front())
      if (stride(extra, axis) != 0)
        return false;
    return true;
  }

  void materialize(scf::ForOp loop, OpBuilder &b) {
    IRMapping map;
    for (Value original : order) {
      auto ty = wider(original, axes.lookup(original));
      Operation *copy = b.clone(*original.getDefiningOp(), map);
      copy->getResult(0).setType(ty);
      if (auto range = dyn_cast<tt::MakeRangeOp>(copy))
        range.setEndAttr(b.getI32IntegerAttr(2 * k));
      if (auto literal = dyn_cast<arith::ConstantOp>(copy)) {
        auto v = cast<SplatElementsAttr>(literal.getValue()).getSplatValue<Attribute>();
        literal.setValueAttr(SplatElementsAttr::get(ty, v));
      }
      for (StringRef name : {"tt.contiguity", "tt.divisibility", "tt.constancy"})
        copy->removeAttr(name);
    }
    Value ptr = map.lookup(loop.getInitArgs()[slot]);
    loop.getInitArgsMutable()[slot].assign(ptr);
    loop.getRegionIterArg(slot).setType(ptr.getType());
    loop.getResult(slot).setType(ptr.getType());
    next.getResult().setType(ptr.getType());
    auto ty = wider(next.getOffset(), axis);
    auto value = b.getIntegerAttr(ty.getElementType(), 2 * k);
    next->setOperand(1, arith::ConstantOp::create(b, next.getLoc(), SplatElementsAttr::get(ty, value)));
    for (unsigned i = 1; i < read->getNumOperands(); ++i)
      read->setOperand(i, map.lookup(read->getOperand(i)));
    read.getResult().setType(wider(read.getResult(), axis));
  }
};

bool pairStrips(scf::ForOp loop, bool apply) {
  // Exactly two reads, their two pointer advances, one dot and the yield.
  int64_t count = tripCount(loop);
  auto dots = loop.getBody()->getOps<tt::DotOp>();
  if (!count || count % 2 || !loop.getInductionVar().use_empty() ||
      loop.getNumResults() != 3 || !llvm::hasNItems(*loop.getBody(), 6) ||
      !llvm::hasSingleElement(dots))
    return false;
  auto dot = *dots.begin();
  auto a = dot.getA().getType(), b = dot.getB().getType();
  auto acc = dyn_cast<BlockArgument>(dot.getC());
  if (!acc || acc.getOwner() != loop.getBody() || !acc.getArgNumber() ||
      !dot.getC().getType().getElementType().isF32() ||
      loop.getBody()->getTerminator()->getOperand(acc.getArgNumber() - 1) != dot.getResult() ||
      a.getRank() != 2 || b.getRank() != 2 || a.getElementType() != b.getElementType() ||
      !(a.getElementType().isF16() || a.getElementType().isBF16()) ||
      a.getNumElements() + b.getNumElements() > 16384)
    return false;
  int64_t k = a.getDimSize(1);
  Strip lhs(k, 1), rhs(k, 0);
  if (k < 16 || k > 128 || k % 16 || !lhs.analyze(loop, dot.getA()) ||
      !rhs.analyze(loop, dot.getB()) || lhs.slot == rhs.slot)
    return false;
  if (apply) {
    OpBuilder builder(loop);
    lhs.materialize(loop, builder);
    rhs.materialize(loop, builder);
    auto limit = builder.getIntegerAttr(loop.getUpperBound().getType(), count / 2);
    loop.getUpperBoundMutable().assign(arith::ConstantOp::create(builder, loop.getLoc(), limit));
  }
  return true;
}
} // namespace

unsigned tt::gpu::planMatrixFeed(ModuleOp module, unsigned stages, unsigned depth, bool widen) {
  if (stages < 2 || depth > 2 || (!widen && depth >= stages))
    return 0;
  unsigned eligible = 0;
  module.walk([&](scf::ForOp loop) {
    if (loop->hasAttr(tt::kNumStagesAttrName) || loop->hasAttr("tt.loop_unroll_factor"))
      return;
    if (widen ? pairStrips(loop, depth != 0) : compactBuffers(loop, stages)) {
      ++eligible;
      if (depth)
        loop->setAttr(tt::kNumStagesAttrName, Builder(loop).getI32IntegerAttr(depth));
    }
  });
  return eligible;
}
