#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::gpu {
namespace tt = mlir::triton;

// Lift the SSA slice dependent on one program ID, using an explicit leading
// row dimension. The other coordinates, including every reduction dimension,
// stay inside their own row. This form can assign several independent rows
// to a wave without unrolling identical reduction chains.
class ProgramRows {
  SmallVector<Operation *> slice;
  DenseSet<Value> varying;

  bool supported(Operation *op) const {
    if (auto r = dyn_cast<tt::ReduceOp>(op))
      return r.getAxis() == 0 && op->getNumOperands() == 1 &&
             op->getNumResults() == 1 && r.getSingleCombiner();
    if (auto view = dyn_cast<tt::ReshapeOp>(op))
      return view.getSrc().getType() == view.getResult().getType();
    if (isa<tt::SplatOp>(op))
      return true;
    if (!isa<tt::AddPtrOp, tt::LoadOp, tt::StoreOp, tt::FpToFpOp,
             tt::BitcastOp>(op) &&
        !op->hasTrait<OpTrait::Elementwise>())
      return false;
    // Scalar conditions of tensor selects would require an additional
    // broadcast. Reject mixed ranks instead of relying on implicit rules.
    auto shape = [](Value v) -> ArrayRef<int64_t> {
      if (auto type = dyn_cast<RankedTensorType>(v.getType()))
        return type.getShape();
      return {};
    };
    auto dims = shape(op->getOperand(0));
    auto same = [&](Value v) { return shape(v) == dims; };
    return llvm::all_of(op->getOperands(), same) &&
           llvm::all_of(op->getResults(), same);
  }

public:
  bool analyze(tt::FuncOp fn, unsigned axis) {
    for (Operation &op : fn.getBody().front().without_terminator()) {
      if (auto id = dyn_cast<tt::GetProgramIdOp>(&op)) {
        if (id.getAxisAsInt() != axis)
          continue;
      } else {
        if (auto store = dyn_cast<tt::StoreOp>(&op))
          if (!varying.contains(store.getPtr()))
            return false;
        if (llvm::none_of(op.getOperands(),
                          [&](Value v) { return varying.contains(v); }))
          continue;
        for (Value v : op.getOperands())
          if (auto ty = dyn_cast<RankedTensorType>(v.getType()))
            if (ty.getRank() != 1 || ty.getEncoding())
              return false;
        if (!supported(&op))
          return false;
      }
      slice.push_back(&op);
      for (auto result : op.getResults())
        varying.insert(result);
    }
    // A reduction body may use its own scalar arguments, not a broadcast
    // value whose type changes with the outer program domain.
    return llvm::all_of(varying, [&](Value value) {
      return llvm::all_of(value.getUsers(), [&](Operation *user) {
        return user->getParentOp() == fn.getOperation();
      });
    });
  }

  void materialize(tt::FuncOp fn, unsigned axis, unsigned count) {
    auto loc = fn.getLoc();
    OpBuilder b(&fn.getBody().front().front());
    Value physical = tt::GetProgramIdOp::create(b, loc, int(axis));
    Value size = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(count));
    Value start = arith::MulIOp::create(b, loc, physical, size);
    auto type = RankedTensorType::get({count}, b.getI32Type());
    Value bases = tt::SplatOp::create(b, loc, type, start);
    Value indices = tt::MakeRangeOp::create(b, loc, type, 0, count);
    Value ids = arith::AddIOp::create(b, loc, bases, indices);
    auto rows = [&](Value v) {
      SmallVector<int64_t> dims{count};
      if (auto original = dyn_cast<RankedTensorType>(v.getType()))
        llvm::append_range(dims, original.getShape());
      return RankedTensorType::get(dims, getElementTypeOrSelf(v.getType()));
    };
    IRMapping mapping;
    for (auto *op : slice) {
      if (isa<tt::GetProgramIdOp>(op)) {
        mapping.map(op->getResult(0), ids);
        continue;
      }
      b.setInsertionPoint(op);
      auto where = op->getLoc();
      for (auto v : op->getOperands()) {
        if (mapping.contains(v))
          continue;
        if (isa<RankedTensorType>(v.getType())) {
          Value expanded = tt::ExpandDimsOp::create(b, where, v, 0);
          mapping.map(
              v,
              tt::BroadcastOp::create(b, where, rows(v), expanded).getResult());
        } else {
          mapping.map(v, tt::SplatOp::create(b, where, rows(v), v).getResult());
        }
      }
      if (auto splat = dyn_cast<tt::SplatOp>(op)) {
        Value expanded = tt::ExpandDimsOp::create(
            b, where, mapping.lookup(splat.getSrc()), 1);
        mapping.map(
            splat.getResult(),
            tt::BroadcastOp::create(b, where, rows(splat.getResult()), expanded)
                .getResult());
      } else if (isa<tt::ReshapeOp>(op)) {
        mapping.map(op->getResult(0), mapping.lookup(op->getOperand(0)));
      } else if (auto reduction = dyn_cast<tt::ReduceOp>(op)) {
        auto reduced = tt::ReduceOp::create(
            b, where, ValueRange{mapping.lookup(op->getOperand(0))}, 1);
        IRMapping region;
        reduction.getCombineOp().cloneInto(&reduced.getCombineOp(), region);
        mapping.map(op->getResult(0), reduced->getResult(0));
      } else {
        Operation *copy = b.clone(*op, mapping);
        for (auto [input, output] :
             llvm::zip(op->getResults(), copy->getResults()))
          output.setType(rows(input));
        for (StringRef attr :
             {"tt.contiguity", "tt.divisibility", "tt.constancy"})
          copy->removeAttr(attr);
      }
    }
    for (auto *op : llvm::reverse(slice))
      op->erase();
  }
};
} // namespace mlir::triton::gpu
