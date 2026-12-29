// Keep software FP8 conversions local to the register packet chosen by a
// layout. Expand before scoring so the model and LLVM consume the same TTGIR.
#include "HCULayout/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {
// E4M3FN has a 7-bit magnitude, exponent bias 7, step 2^-9 below
// 2^-6, and a single NaN magnitude. Its nonzero values are all normal
// in both binary16 and binary32.
struct FloatPacket {
  IRRewriter &b;
  Location loc;
  RankedTensorType floats, ints, bytes;
  unsigned width, fraction, bias;

  FloatPacket(IRRewriter &b, Location loc, RankedTensorType type)
      : b(b), loc(loc), floats(type),
        ints(type.clone(b.getIntegerType(type.getElementTypeBitWidth()))),
        bytes(type.clone(b.getI8Type())), width(type.getElementTypeBitWidth()),
        fraction(width == 16 ? 10 : 23), bias(width == 16 ? 15 : 127) {}

  Value bits(unsigned v) const {
    return arith::ConstantOp::create(b, loc,
                                    DenseElementsAttr::get(ints, APInt(width, v)));
  }

  Value fp(double v) const {
    auto attr = b.getFloatAttr(floats.getElementType(), v);
    return arith::ConstantOp::create(b, loc,
                                    DenseElementsAttr::get(floats, attr.getValue()));
  }

  Value widen(Value input) const {
    auto raw = tt::BitcastOp::create(b, loc, bytes, input);
    Value x = arith::ExtUIOp::create(b, loc, ints, raw);
    Value sign = arith::ShLIOp::create(
        b, loc, arith::AndIOp::create(b, loc, x, bits(0x80)), bits(width - 8));
    Value mag = arith::AndIOp::create(b, loc, x, bits(0x7f));
    Value field = arith::ShLIOp::create(b, loc, mag, bits(fraction - 3));
    Value normal = arith::AddIOp::create(b, loc, field, bits((bias - 7) << fraction));

    // For a subnormal code m in [0,7], construct (1 + m/8) * 2^-6
    // and subtract 2^-6 exactly. No floating subnormal or lookup table.
    Value small = arith::OrIOp::create(b, loc, field, bits((bias - 6) << fraction));
    auto scaled = tt::BitcastOp::create(b, loc, floats, small);
    auto difference = arith::SubFOp::create(b, loc, scaled, fp(0x1p-6));
    auto denorm = tt::BitcastOp::create(b, loc, ints, difference);
    Value isSmall = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, mag, bits(8));
    Value value = arith::SelectOp::create(b, loc, isSmall, denorm, normal);
    Value nan = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, mag, bits(0x7f));
    value = arith::SelectOp::create(b, loc, nan, bits(width == 16 ? 0x7e00 : 0x7fc00000), value);
    return tt::BitcastOp::create(b, loc, floats, arith::OrIOp::create(b, loc, value, sign));
  }

  Value narrow(Value input, RankedTensorType result) const {
    auto raw = tt::BitcastOp::create(b, loc, ints, input);
    unsigned signBit = 1u << (width - 1);
    Value sign = arith::ShRUIOp::create(
        b, loc, arith::AndIOp::create(b, loc, raw, bits(signBit)), bits(width - 8));
    Value mag = arith::AndIOp::create(b, loc, raw, bits(signBit - 1));
    unsigned shift = fraction - 3;
    // Round normal magnitudes to nearest even before dropping low bits.
    // The integer carry also advances the exponent at a binade boundary.
    Value lsb = arith::AndIOp::create(
        b, loc, arith::ShRUIOp::create(b, loc, mag, bits(shift)), bits(1));
    unsigned rebase = ((bias - 7) << fraction) - ((1u << (shift - 1)) - 1);
    Value rounded = arith::SubIOp::create(b, loc, mag, bits(rebase));
    rounded = arith::AddIOp::create(b, loc, rounded, lsb);
    Value normal = arith::ShRUIOp::create(b, loc, rounded, bits(shift));
    // Preserve the source-bit overflow boundary of the gfx936 software
    // lowering (downcastToFp8_RTNE_oneValue). Clamping the rounded code
    // instead would change both signs of binary16 0x5f41 through 0x5f7f.
    unsigned limit = width == 16 ? 0x5f7f : 0x43e7ffff;
    auto overflow = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ugt,
                                          mag, bits(limit));
    normal = arith::SelectOp::create(b, loc, overflow, bits(0x7e), normal);

    // The ULP at 2^(fraction - 9) is exactly 2^-9. One RN addition
    // gives the rounded subnormal code in the low byte, including the
    // carry to 8. The final truncation discards the bias bits.
    auto positive = tt::BitcastOp::create(b, loc, floats, mag);
    auto sum = arith::AddFOp::create(b, loc, positive, fp(1u << (fraction - 9)));
    auto denorm = tt::BitcastOp::create(b, loc, ints, sum);
    Value isSmall = arith::CmpIOp::create(
        b, loc, arith::CmpIPredicate::ult, mag, bits((bias - 6) << fraction));
    Value value = arith::SelectOp::create(b, loc, isSmall, denorm, normal);
    Value nan = arith::CmpIOp::create(
        b, loc, arith::CmpIPredicate::ugt, mag, bits(width == 16 ? 0x7c00 : 0x7f800000));
    value = arith::SelectOp::create(b, loc, nan, bits(0x7f), value);
    Value code = arith::OrIOp::create(b, loc, value, sign);
    return tt::BitcastOp::create(b, loc, result,
                                 arith::TruncIOp::create(b, loc, bytes, code));
  }
};

struct LayoutFp8Conversions
    : PassWrapper<LayoutFp8Conversions, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LayoutFp8Conversions)

  StringRef getArgument() const override { return "hcu-layout-fp8-conversions"; }

  void runOnOperation() override {
    IRRewriter b(&getContext());
    getOperation().walk([&](tt::FpToFpOp op) {
      auto src = dyn_cast<RankedTensorType>(op.getSrc().getType());
      auto dst = dyn_cast<RankedTensorType>(op.getType());
      if (!src || !dst || src.getEncoding() != dst.getEncoding() ||
          !isa_and_nonnull<ttg::BlockedEncodingAttr, ttg::DotOperandEncodingAttr,
                           ttg::LinearEncodingAttr>(src.getEncoding()) ||
          ttg::getTotalElemsPerThread(src) < 2)
        return;
      bool widen = isa<Float8E4M3FNType>(src.getElementType());
      auto wide = widen ? dst : src;
      if (!isa<Float16Type, Float32Type>(wide.getElementType()) ||
          (!widen && !isa<Float8E4M3FNType>(dst.getElementType())) ||
          (widen ? op.getRounding().has_value()
                 : op.getRounding() != tt::RoundingMode::RTNE))
        return;
      b.setInsertionPoint(op);
      FloatPacket packet(b, op.getLoc(), wide);
      b.replaceOp(op, widen ? packet.widen(op.getSrc())
                            : packet.narrow(op.getSrc(), dst));
    });
  }
};
} // namespace

std::unique_ptr<Pass> mlir::createHCULayoutFp8ConversionsPass() {
  return std::make_unique<LayoutFp8Conversions>();
}
