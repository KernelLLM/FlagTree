#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton::gpu {
namespace tt = mlir::triton;

// Coalesce whole adjacent programs and the active tail into unmasked,
// power-of-two register tiles. This form only applies after proving that
// inputs and outputs are separate and all scalar reads can be shared.
class DenseTail {
  Value coordinate, mask;
  unsigned full = 0, tail = 0, packet = 0;
  SmallVector<Operation *> vectors;

  bool matchIndex(tt::GetProgramIdOp pid, unsigned width) {
    auto add = coordinate.getDefiningOp<arith::AddIOp>();
    if (!add || !pid->hasOneUse())
      return false;
    for (unsigned i : {0u, 1u}) {
      auto range = add->getOperand(i).getDefiningOp<tt::MakeRangeOp>();
      auto base = add->getOperand(1 - i).getDefiningOp<tt::SplatOp>();
      if (!range || range.getStart() || range.getEnd() != width ||
          !range->hasOneUse() || !base || !base->hasOneUse())
        continue;
      auto mul = base.getSrc().getDefiningOp<arith::MulIOp>();
      if (!mul || !mul->hasOneUse())
        continue;
      for (unsigned side : {0u, 1u}) {
        APInt n;
        if (mul->getOperand(side) == pid.getResult() &&
            matchPattern(mul->getOperand(1 - side), m_ConstantInt(&n)) &&
            n == width)
          return true;
      }
    }
    return false;
  }

public:
  bool analyze(tt::FuncOp fn, tt::GetProgramIdOp pid, unsigned count,
               bool join) {
    unsigned width = 0;
    for (auto &op : fn.getBody().front().without_terminator()) {
      if (op.getNumRegions())
        return false;
      bool vector = false;
      SmallVector<Type> types(op.getOperandTypes());
      llvm::append_range(types, op.getResultTypes());
      for (Type ty : types) {
        auto tensor = dyn_cast<RankedTensorType>(ty);
        if (!tensor)
          continue;
        if (tensor.getRank() != 1 || tensor.getEncoding() ||
            !llvm::isPowerOf2_64(tensor.getNumElements()) ||
            tensor.getNumElements() > INT32_MAX / count ||
            (width && width != tensor.getNumElements()))
          return false;
        vector = true;
        width = tensor.getNumElements();
      }
      if (!vector)
        continue;
      vectors.push_back(&op);
      if (isa<tt::LoadOp, tt::StoreOp>(&op)) {
        Value pred = isa<tt::LoadOp>(&op) ? cast<tt::LoadOp>(&op).getMask()
                                          : cast<tt::StoreOp>(&op).getMask();
        if (!pred || (mask && pred != mask))
          return false;
        mask = pred;
      } else if (auto c = dyn_cast<arith::ConstantOp>(&op)) {
        if (!isa<SplatElementsAttr>(c.getValue()))
          return false;
      } else if (!isa<tt::SplatOp, tt::MakeRangeOp, tt::AddPtrOp>(&op) &&
                 !op.hasTrait<OpTrait::Elementwise>()) {
        return false;
      }
      if (llvm::any_of(op.getResultTypes(),
                       [](Type type) { return !isa<RankedTensorType>(type); }))
        return false;
    }
    if (!mask)
      return false;
    auto cmp = mask.getDefiningOp<arith::CmpIOp>();
    if (!cmp || (cmp.getPredicate() != arith::CmpIPredicate::slt &&
                 cmp.getPredicate() != arith::CmpIPredicate::ult))
      return false;
    auto c = cmp.getRhs().getDefiningOp<arith::ConstantOp>();
    auto n =
        c ? dyn_cast<SplatElementsAttr>(c.getValue()) : SplatElementsAttr{};
    if (!n || !n.getElementType().isInteger(32))
      return false;
    coordinate = cmp.getLhs();
    auto extent = n.getSplatValue<APInt>().getZExtValue();
    if (!matchIndex(pid, width) || extent <= (count - 1) * width ||
        extent >= count * width)
      return false;
    // No active original program is split by this transformation.
    full = (count - 1) * width;
    tail = extent - full;
    // Keep both a wide contiguous prefix and the original packet width.
    // The latter reduces live values when there are several output streams.
    packet = join ? full : width;
    return (join || count > 2) && llvm::isPowerOf2_32(packet) &&
           llvm::isPowerOf2_32(tail) &&
           llvm::count_if(vectors, [](Operation *op) {
             return isa<tt::MakeRangeOp>(op);
           }) == 1;
  }

  void apply(tt::FuncOp fn) {
    OpBuilder b(fn.getBody().front().getTerminator());
    auto loc = coordinate.getLoc();
    for (unsigned offset = 0; offset <= full; offset += packet) {
      const unsigned extent = offset < full ? packet : tail;
      IRMapping map;
      auto ints = RankedTensorType::get({extent}, b.getI32Type());
      Value index = tt::MakeRangeOp::create(b, loc, ints, 0, extent);
      if (offset) {
        Value start = arith::ConstantOp::create(
            b, loc, DenseElementsAttr::get(ints, APInt(32, offset)));
        index = arith::AddIOp::create(b, loc, index, start);
      }
      map.map(coordinate, index);
      auto bools = RankedTensorType::get({extent}, b.getI1Type());
      map.map(mask, arith::ConstantOp::create(
                        b, loc, DenseElementsAttr::get(bools, APInt(1, 1)))
                        .getResult());
      for (Operation *op : vectors) {
        if (isa<tt::MakeRangeOp>(op) ||
            (op->getNumResults() && map.contains(op->getResult(0))))
          continue;
        if (auto c = dyn_cast<arith::ConstantOp>(op)) {
          auto attr =
              cast<SplatElementsAttr>(c.getValue()).getSplatValue<Attribute>();
          auto type = RankedTensorType::get({extent},
                                            getElementTypeOrSelf(c.getType()));
          map.map(c.getResult(),
                  arith::ConstantOp::create(b, c.getLoc(),
                                            SplatElementsAttr::get(type, attr))
                      .getResult());
          continue;
        }
        auto copy = b.clone(*op, map);
        for (Value result : copy->getResults())
          result.setType(RankedTensorType::get(
              {extent}, getElementTypeOrSelf(result.getType())));
        for (StringRef attr :
             {"tt.contiguity", "tt.divisibility", "tt.constancy"})
          copy->removeAttr(attr);
      }
    }
    for (auto *op : llvm::reverse(vectors))
      op->erase();
  }
};
} // namespace mlir::triton::gpu
