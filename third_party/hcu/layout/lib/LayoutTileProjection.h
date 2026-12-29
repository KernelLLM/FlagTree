#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <optional>

namespace mlir::triton::gpu {
namespace tt = mlir::triton;

// Exclusive upper bound on coordinates that can pass the predicate.
// An unknown mask conservatively retains the entire dimension.
int64_t activeTilePrefix(Value mask, unsigned axis, int64_t extent);

// Trace one output dimension backwards through SSA. Shared ranges (including
// a range also used for K) and constants are projected at their *uses*. All
// other values must have a single projection covering every consumer.
class LayoutTileProjection {
  unsigned extent;
  bool allowExternal;
  DenseMap<Value, unsigned> dimensions;
  DenseSet<OpOperand *> projected;
  SmallVector<std::pair<OpOperand *, unsigned>> leaves;
  unsigned fragmentArea = 0;

  bool loopField(scf::ForOp loop, unsigned field, unsigned axis) {
    Value result = loop.getResult(field);
    auto arg = loop.getRegionIterArgs()[field];
    auto [it, inserted] = dimensions.try_emplace(result, axis);
    if (!inserted)
      return it->second == axis;
    dimensions.try_emplace(arg, axis);
    auto first = loop.getNumOperands() - loop.getInitArgs().size();
    return take(loop->getOpOperand(first + field), axis) &&
           take(loop.getBody()->getTerminator()->getOpOperand(field), axis);
  }

  bool take(OpOperand &edge, unsigned axis) {
    Value v = edge.get();
    auto type = dyn_cast<RankedTensorType>(v.getType());
    if (!type || type.getEncoding() || axis >= type.getRank() ||
        type.getDimSize(axis) != extent)
      return false;
    projected.insert(&edge);
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
      return loop && arg.getArgNumber() > 0 &&
             loopField(loop, arg.getArgNumber() - 1, axis);
    }
    Operation *op = v.getDefiningOp();
    if (auto loop = dyn_cast<scf::ForOp>(op))
      return loopField(loop, cast<OpResult>(v).getResultNumber(), axis);
    if (!op || op->getNumResults() != 1)
      return false;
    if (isa<tt::MakeRangeOp, arith::ConstantOp, tt::SplatOp>(op)) {
      if (auto range = dyn_cast<tt::MakeRangeOp>(op))
        if (range.getStart() != 0 || range.getEnd() != extent)
          return false;
      if (auto constant = dyn_cast<arith::ConstantOp>(op))
        if (!isa<SplatElementsAttr>(constant.getValue()))
          return false;
      leaves.emplace_back(&edge, axis);
      return true;
    }
    auto [it, inserted] = dimensions.try_emplace(v, axis);
    if (!inserted)
      return it->second == axis;
    auto input = [&](unsigned n, unsigned dim) {
      return take(op->getOpOperand(n), dim);
    };
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      // Only single-result conditionals reach here. Their scalar predicate
      // and all control edges stay intact. Both yields must be sliceable.
      return !branch.getElseRegion().empty() &&
             take(branch.thenYield()->getOpOperand(0), axis) &&
             take(branch.elseYield()->getOpOperand(0), axis);
    }
    if (auto load = dyn_cast<tt::LoadOp>(op))
      if (load.getIsVolatile() || !load.getBoundaryCheck().empty())
        return false;
    if (isa<tt::DotOp>(op)) {
      if (type.getRank() != 2 || type.getNumElements() > UINT32_MAX)
        return false;
      unsigned area = type.getNumElements();
      fragmentArea = fragmentArea ? std::min(fragmentArea, area) : area;
      return input(axis, axis) && input(2, axis);
    }
    if (auto reduce = dyn_cast<tt::ReduceOp>(op))
      return input(0, axis + (axis >= reduce.getAxis()));
    if (auto trans = dyn_cast<tt::TransOp>(op))
      return input(0, trans.getOrder()[axis]);
    if (auto expand = dyn_cast<tt::ExpandDimsOp>(op))
      return axis != expand.getAxis() && input(0, axis - (axis > expand.getAxis()));
    if (auto bcast = dyn_cast<tt::BroadcastOp>(op))
      return cast<RankedTensorType>(bcast.getSrc().getType()).getDimSize(axis) == 1 ||
             input(0, axis);
    auto dialect = op->getName().getDialectNamespace();
    auto external = dyn_cast<tt::ExternElementwiseOp>(op);
    if (!(allowExternal && external && external.getPure()) &&
        !isa<tt::LoadOp, tt::AddPtrOp, tt::BitcastOp, tt::FpToFpOp, tt::ClampFOp>(op) &&
        !((dialect == "arith" || dialect == "math") && op->hasTrait<OpTrait::Elementwise>()))
      return false;
    return llvm::all_of(op->getOpOperands(), [&](OpOperand &operand) {
      return take(operand, axis);
    });
  }

public:
  explicit LayoutTileProjection(unsigned extent, bool allowExternal = false)
      : extent(extent), allowExternal(allowExternal) {}

  bool addStore(tt::StoreOp store, unsigned axis) {
    if (!store.getBoundaryCheck().empty())
      return false;
    for (auto &edge : store->getOpOperands())
      if (!take(edge, axis))
        return false;
    return true;
  }

  bool closed() const {
    for (const auto &entry : dimensions)
      for (auto &use : entry.first.getUses())
        if (!projected.contains(&use))
          return false;
    return true;
  }

  unsigned matrixArea() const { return fragmentArea; }

  void visitReads(llvm::function_ref<void(tt::LoadOp, unsigned)> visit) const {
    for (auto [value, axis] : dimensions)
      if (auto load = value.getDefiningOp<tt::LoadOp>())
        visit(load, axis);
  }

  // A prefix uses the original coordinates. A distributed tile additionally
  // translates its range by the physical workgroup offset.
  void materialize(tt::FuncOp fn, unsigned length,
                   std::optional<unsigned> gridAxis = std::nullopt) {
    auto narrowed = [&](Value value, unsigned axis) {
      auto type = cast<RankedTensorType>(value.getType());
      SmallVector<int64_t> shape(type.getShape());
      shape[axis] = length;
      return cast<RankedTensorType>(type.clone(shape));
    };
    IRRewriter b(fn.getContext());
    b.setInsertionPointToStart(&fn.getBody().front());
    auto loc = fn.getLoc();
    Value start;
    if (gridAxis) {
      Value pid = tt::GetProgramIdOp::create(b, loc, int(*gridAxis));
      Value step = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(length));
      start = arith::MulIOp::create(b, loc, pid, step);
    }
    llvm::SetVector<Operation *> originals;
    DenseMap<std::pair<Value, unsigned>, Value> sliced;
    for (auto [edge, axis] : leaves) {
      auto src = edge->get();
      Value &replacement = sliced[{src, axis}];
      if (!replacement) {
        Operation *op = src.getDefiningOp();
        originals.insert(op);
        auto ty = narrowed(src, axis);
        auto where = op->getLoc();
        b.setInsertionPoint(op);
        if (auto c = dyn_cast<arith::ConstantOp>(op)) {
          auto v = cast<SplatElementsAttr>(c.getValue()).getSplatValue<Attribute>();
          replacement = arith::ConstantOp::create(b, where, SplatElementsAttr::get(ty, v));
        } else if (auto splat = dyn_cast<tt::SplatOp>(op)) {
          replacement = tt::SplatOp::create(b, where, ty, splat.getSrc());
        } else {
          Value index = tt::MakeRangeOp::create(b, where, ty, 0, length);
          replacement = index;
          if (start) {
            Value base = tt::SplatOp::create(b, where, ty, start);
            replacement = arith::AddIOp::create(b, where, index, base);
          }
        }
      }
      edge->set(replacement);
    }
    for (const auto &entry : dimensions) {
      Value value = entry.first;
      value.setType(narrowed(value, entry.second));
      // A new subrange can start between the original alignment groups.
      // Never forward assumptions about the full tensor to another origin.
      if (Operation *op = value.getDefiningOp())
        for (StringRef key : {"tt.contiguity", "tt.divisibility", "tt.constancy"})
          op->removeAttr(key);
    }
    for (auto *op : originals)
      if (op->use_empty())
        b.eraseOp(op);
  }
};
} // namespace mlir::triton::gpu
