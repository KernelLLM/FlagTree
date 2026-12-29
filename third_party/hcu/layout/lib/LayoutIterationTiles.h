#pragma once
// Prove that interleaving a loop across CTAs cannot distribute two writes
// to the same address. Only the low bits of pointer differences are needed.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton::gpu {
namespace tt = mlir::triton;

class IterationTiles {
  // In element units, a destination is base + pitch * induction + [0, last]
  // modulo 2^32. Restrict the proof to nonnegative, bounded coefficients.
  struct Offset {
    uint64_t pitch, last;
    bool fits() const { return pitch <= UINT32_MAX && last <= UINT32_MAX; }
  };
  scf::ForOp loop;
  Value base;
  uint32_t pitch = 0;
  uint32_t span = 0;
  uint32_t step = 0;

  static std::optional<unsigned> constant(Value value) {
    APInt n;
    if (!matchPattern(value, m_ConstantInt(&n)) || n.isNegative() ||
        n.getActiveBits() > 31)
      return std::nullopt;
    return n.getZExtValue();
  }

  std::optional<Offset> offset(Value v) {
    if (!getElementTypeOrSelf(v.getType()).isInteger(32))
      return std::nullopt;
    if (v == loop.getInductionVar())
      return Offset{1, 0};
    if (auto n = constant(v))
      return Offset{0, *n};
    if (auto range = v.getDefiningOp<tt::MakeRangeOp>()) {
      if (!range.getStart() && range.getEnd())
        return Offset{0, range.getEnd() - 1};
    } else if (auto splat = v.getDefiningOp<tt::SplatOp>()) {
      return offset(splat.getSrc());
    } else if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      auto lhs = offset(add.getLhs());
      auto rhs = offset(add.getRhs());
      if (lhs && rhs) {
        Offset sum{lhs->pitch + rhs->pitch, lhs->last + rhs->last};
        if (sum.fits())
          return sum;
      }
    } else if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
      for (unsigned side : {0u, 1u}) {
        auto n = constant(mul->getOperand(side));
        if (!n)
          continue;
        if (auto term = offset(mul->getOperand(1 - side))) {
          Offset product{term->pitch * *n, term->last * *n};
          if (product.fits())
            return product;
        }
      }
    }
    return std::nullopt;
  }

  bool addWrite(tt::StoreOp store) {
    if (store->getParentOp() != loop.getOperation())
      return false;
    Value ptr = store.getPtr();
    Offset sum{0, 0};
    while (!loop.isDefinedOutsideOfLoop(ptr)) {
      if (auto splat = ptr.getDefiningOp<tt::SplatOp>()) {
        ptr = splat.getSrc();
        continue;
      }
      auto add = ptr.getDefiningOp<tt::AddPtrOp>();
      if (!add)
        return false;
      auto term = offset(add.getOffset());
      if (!term)
        return false;
      sum.pitch += term->pitch;
      sum.last += term->last;
      if (!sum.fits())
        return false;
      ptr = add.getPtr();
    }
    if (!isa<tt::PointerType>(ptr.getType()) || !sum.pitch ||
        (base && (ptr != base || pitch != sum.pitch)))
      return false;
    base = ptr;
    pitch = sum.pitch;
    span = std::max(span, uint32_t(sum.last));
    return true;
  }

public:
  bool canSplit(ArrayRef<tt::StoreOp> stores, unsigned factor) {
    loop = dyn_cast<scf::ForOp>(stores.front()->getParentOp());
    if (!loop || !isa<tt::FuncOp>(loop->getParentOp()) ||
        loop.getNumResults() || loop.getUnsignedCmp() ||
        !loop.getInductionVar().getType().isInteger(32))
      return false;
    auto stride = constant(loop.getStep());
    if (!stride || !*stride || !llvm::all_of(stores, [&](tt::StoreOp store) {
          return addWrite(store);
        }))
      return false;
    step = *stride;
    // Strip k shifts all writes by k * pitch * step. If the span fits
    // below the least varying bit, a collision requires equal low offsets.
    // The next log2(factor) bits then uniquely identify k modulo factor.
    uint32_t delta = pitch * step;
    uint32_t low = delta & -delta;
    return low > span && uint64_t(low) * factor <= (uint64_t(1) << 32);
  }

  void split(unsigned gridAxis, unsigned factor) {
    IRRewriter b(loop.getContext());
    b.setInsertionPoint(loop);
    auto loc = loop.getLoc();
    auto wide = [&](Value v) {
      return arith::ExtSIOp::create(b, loc, b.getI64Type(), v);
    };
    auto literal = [&](int64_t n) {
      return arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(n));
    };
    // A new lower bound or final increment can exceed the old signed type
    // even though every executed original induction value fits in i32.
    Value id = tt::GetProgramIdOp::create(b, loc, int(gridAxis));
    Value first = arith::MulIOp::create(b, loc, wide(id), literal(step));
    Value lower =
        arith::AddIOp::create(b, loc, wide(loop.getLowerBound()), first);
    Value upper = wide(loop.getUpperBound());
    Value stride = literal(int64_t(step) * factor);
    auto next = scf::ForOp::create(b, loc, lower, upper, stride);
    next->setAttrs(loop->getAttrs());
    b.setInsertionPointToStart(next.getBody());
    Value index =
        arith::TruncIOp::create(b, loc, b.getI32Type(), next.getInductionVar());
    loop.getInductionVar().replaceAllUsesWith(index);
    for (auto &op :
         llvm::make_early_inc_range(loop.getBody()->without_terminator()))
      op.moveBefore(next.getBody()->getTerminator());
    b.eraseOp(loop);
  }
};
} // namespace mlir::triton::gpu
