// Static register work for typed services missing from a development profile.
// A family never matches a decorated key, a collective, or an unproved layout.
#ifndef TRITON_HCU_LAYOUT_TUNING_INSTRUCTION_PRICING_H
#define TRITON_HCU_LAYOUT_TUNING_INSTRUCTION_PRICING_H

#include "LayoutTuningSemanticLocalPricing.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/Support/JSON.h"
#include <optional>

namespace layoutdp::instruction_pricing {

using semantic_local::Context;
using semantic_local::Rule;

// The front end verifies types and ownership. Tensor length, shape, grid and
// CTA width are NOT multipliers of an instruction tariff. The task builder
// counts the actual register groups, waves and executed CTA instances once.
struct Work {
  Rule rule;
  const char *family;
  const char *representation;
  unsigned bits;
  unsigned wordBits;
  llvm::json::Object describe() const {
    return llvm::json::Object{{"schema", "gfx936-register-work-v1"}, {"family", family},
            {"representation", representation}, {"bits", int64_t(bits)}, {"word_bits", int64_t(wordBits)},
            {"words", int64_t((bits + wordBits - 1) / wordBits)},
            {"scope", "one-physical-wave-register-group"},
            {"multiplicity_owner", "native-task-builder"},
            {"isa_equivalence_claimed", false}};
  }
};

inline bool supported(mlir::Type type) {
  if (!type.isIntOrFloat()) return false;
  const auto n = type.getIntOrFloatBitWidth();
  return n == 8 || n == 16 || n == 32 || n == 64;
}

inline Work words(const char *family, unsigned bits, const char *anchor,
                  const char *pipeline, const char *model, bool assumed = false) {
  const int count = (bits + 31) / 32;
  return {Rule{anchor, pipeline, model, 1, count, assumed, count > 1},
          family, llvm::StringRef(pipeline) == "valu" ? "lane-dwords" : "uniform-dwords", bits, 32};
}

// Recognize a materialized lane predicate from its producers. A scalar
// broadcast needs a separate SALU-to-wave-mask bridge. The graph may crop
// or permute an existing mask but it cannot invent that bridge for free.
inline bool laneSource(mlir::Value value, unsigned depth, unsigned &budget) {
  using namespace mlir;
  if (!budget || !depth || !isa<RankedTensorType>(value.getType()))
    return false;
  --budget;
  auto *producer = value.getDefiningOp();
  if (!producer)
    return false;
  auto name = producer->getName().getStringRef();
  if (name == "tt.splat" || name == "arith.constant")
    return false;
  if (name == "tt.make_range" || name == "tt.load" || name == "hcug.buffer_load")
    return true;
  // A type-only bitcast preserves the per-lane producer. It cannot turn
  // an ABI splat or a relayout into an independently generated lane mask.
  if (name == "tt.bitcast" || name == "arith.bitcast") {
    if (producer->getNumOperands() != 1)
      return false;
    auto input = producer->getOperand(0);
    auto from = dyn_cast<RankedTensorType>(input.getType());
    auto to = cast<RankedTensorType>(value.getType());
    return from && from.getShape() == to.getShape() &&
           from.getEncoding() == to.getEncoding() &&
           supported(from.getElementType()) && supported(to.getElementType()) &&
           from.getElementType().getIntOrFloatBitWidth() ==
               to.getElementType().getIntOrFloatBitWidth() &&
           laneSource(input, depth - 1, budget);
  }
  if (!name.starts_with("arith.") && !name.starts_with("math.") &&
      name != "ttg.convert_layout" && name != "tt.trans" &&
      name != "tt.expand_dims" && name != "tt.broadcast")
    return false;
  return llvm::any_of(producer->getOperands(), [&](Value v) {
    return laneSource(v, depth - 1, budget);
  });
}

inline bool laneMask(mlir::Value value, unsigned depth, unsigned &budget) {
  using namespace mlir;
  if (!budget || !depth || !isa<RankedTensorType>(value.getType()))
    return false;
  auto *producer = value.getDefiningOp();
  if (!producer)
    return false;
  --budget;
  if (isa<arith::CmpIOp, arith::CmpFOp>(producer))
    return laneSource(value, depth, budget);
  if (isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(producer))
    return llvm::all_of(producer->getOperands(), [&](Value input) {
      return laneMask(input, depth - 1, budget);
    });
  return false;
}

// Only follow scalar floating-point arithmetic back to an actual reduction.
// A uniform argument, a load or a loop parameter need independent evidence.
inline bool reductionValue(mlir::Value value, unsigned depth = 8) {
  using namespace mlir;
  if (!depth || !isa<FloatType>(value.getType()))
    return false;
  auto *producer = value.getDefiningOp();
  if (!producer)
    return false;
  if (producer->getName().getStringRef() == "tt.reduce")
    return producer->getNumResults() == 1;
  if (!isa<arith::TruncFOp, arith::ExtFOp, arith::MulFOp,
           arith::AddFOp, arith::SubFOp>(producer))
    return false;
  return llvm::any_of(producer->getOperands(), [&](Value input) {
    return reductionValue(input, depth - 1);
  });
}

inline bool vectorMaskConsumer(mlir::Operation *op) {
  using namespace mlir;
  if (op->use_empty() || !llvm::any_of(op->getOperands(), [](Value v) { return reductionValue(v); }))
    return false;
  return llvm::all_of(op->getUsers(), [&](Operation *user) {
    auto select = dyn_cast<arith::SelectOp>(user);
    return select && select.getCondition() == op->getResult(0) &&
           isa<FloatType>(select.getResult().getType());
  });
}

inline std::optional<Work> classify(mlir::Operation *op, const Context &ctx) {
  using namespace mlir;
  if (!op || ctx.waves < 1 || ctx.waves > 16 || (ctx.waves & (ctx.waves - 1)) ||
      op->getNumRegions() || op->getNumResults() != 1)
    return std::nullopt;
  Type result = op->getResult(0).getType();
  bool tensor = isa<RankedTensorType>(result);
  if (tensor != ctx.localTensor || (!tensor && !result.isIntOrFloat()))
    return std::nullopt;
  auto element = getElementTypeOrSelf(result);
  auto name = op->getName().getStringRef();
  // The predicate is a dependency, never a second select service. With
  // distinct lane predicates, unpacked narrow elements still occupy one
  // register slot. No speculative packing of two unrelated predicates.
  if (auto select = dyn_cast<arith::SelectOp>(op)) {
    if (!supported(element) || select.getTrueValue().getType() != result ||
        select.getFalseValue().getType() != result ||
        !getElementTypeOrSelf(select.getCondition().getType()).isInteger(1) ||
        select.getTrueValue() == select.getFalseValue() ||
        select.getCondition().getDefiningOp<arith::ConstantOp>())
      return std::nullopt;
    auto bits = element.getIntOrFloatBitWidth();
    unsigned budget = 128;
    if (tensor && !laneMask(select.getCondition(), 16, budget))
      return std::nullopt;
    if (tensor)
      return words("select", bits, "arith.select|tensor:i1,tensor:i32,tensor:i32->tensor:i32",
                   "valu", "one conditional lane selection per independent register word");
    if (ctx.scalarALUOperands && isa<IntegerType>(element))
      return words("select", bits, "arith.select|scalar:i1,scalar:i32,scalar:i32->scalar:i32",
                   "scalar_alu", "uniform integer predicate and data, independent scalar word selections");
    return std::nullopt;
  }
  if (tensor && isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op) &&
      supported(element) && isa<IntegerType>(element))
    return words("bitwise", element.getIntOrFloatBitWidth(),
                 "arith.andi|tensor:i32,tensor:i32->tensor:i32", "valu",
                 "one lane logic operation per independent register word");

  // One compare result materialized as an ordinary scalar integer: choose
  // between the literal words 1 and 0. A divergent predicate is out of scope.
  if (!tensor && isa<arith::ExtUIOp>(op) && element.isInteger(32) &&
      op->getOperand(0).getType().isInteger(1) && ctx.scalarALUOperands &&
      op->getOperand(0).getDefiningOp<arith::CmpIOp>())
    return words("scalar-boolean-word", 32,
                 "arith.select|scalar:i1,scalar:i32,scalar:i32->scalar:i32", "scalar_alu",
                 "unfolded uniform comparison converted to one scalar integer word");

  // The physical work is a floating-point register operation, even when
  // there is only a single logical scalar. Only premeasured dword rounding
  // is admitted. Integer conversion and a change of precision are distinct.
  if ((name == "math.ceil" || name == "math.floor" || name == "math.trunc") &&
      element.isF32() && op->getNumOperands() == 1 && op->getOperand(0).getType() == result)
    return words("round-f32", 32, "math.ceil|tensor:f32->tensor:f32", "valu",
                 "one FP32 register rounding instruction per physical group");

  // A scalar FP32 result on this path still issues one vector exponential.
  // Transfer only the measured native exp2 anchor. OCML exp and a
  // compile-time exponent are different lowerings.
  if (!tensor && name == "math.exp2" && element.isF32() && ctx.scalarVectorSource &&
      op->getNumOperands() == 1 && op->getOperand(0).getType() == result &&
      !op->getOperand(0).getDefiningOp<arith::ConstantOp>())
    return words("exp2-f32", 32, "math.exp2|tensor:f32->tensor:f32", "valu",
                 "one native FP32 wave exponential with a scalar result");

  // The 16- and 32-bit data paths have the same measured independent issue
  // shape. This is not a claim that a following bitwise operation cannot fuse.
  if (tensor && isa<arith::ShLIOp>(op) && element.isInteger(16))
    return words("word-left-shift", 16, "arith.shli|tensor:i32,tensor:i32->tensor:i32",
                 "valu", "one unpacked 16-bit shift in a vector dword");

  // Native halfword shifts have separate signed and unsigned operations.
  // One unpacked value occupies one lane register. A broadcast alone does
  // not prove a vector service and a 64-bit shift crosses word boundaries.
  if (tensor && element.isInteger(16) && isa<arith::ShRUIOp, arith::ShRSIOp>(op)) {
    unsigned budget = 128;
    if (!laneSource(op->getResult(0), 16, budget))
      return std::nullopt;
    if (isa<arith::ShRUIOp>(op))
      return words("word-logical-right-shift", 16,
                   "arith.shrui|tensor:i32,tensor:i32->tensor:i32", "valu",
                   "one unpacked logical shift per 16-bit lane");
    return words("word-arithmetic-right-shift", 16,
                 "arith.shrsi|tensor:i32,tensor:i32->tensor:i32", "valu",
                 "one unpacked signed shift per 16-bit lane");
  }

  if (auto compare = dyn_cast<arith::CmpIOp>(op)) {
    unsigned budget = 128;
    if (tensor && element.isInteger(1) && compare.getLhs() != compare.getRhs() &&
        getElementTypeOrSelf(compare.getLhs().getType()).isInteger(16) &&
        laneSource(op->getResult(0), 16, budget))
      // Count the predicate producer once. A later conversion to integers
      // or a lane select is a distinct service with its own price.
      return words("compare-i16", 16, "arith.cmpi|tensor:i32,tensor:i32->tensor:i1", "valu",
                   "one halfword vector comparison producing a wave predicate", true);
  }

  if (!tensor && name == "math.absf" && element.isF32() && reductionValue(op->getOperand(0)))
    return words("clear-sign", 32, "arith.andi|tensor:i32,tensor:i32->tensor:i32", "valu",
                 "unfolded sign clear on a physical reduction result");

  // A separate narrow zero extension can be one register mask or absorbed
  // by the producer. Use the measured explicit extension as an assumption;
  // existing alias proofs and exact combined prices take precedence.
  if (tensor && isa<arith::ExtUIOp>(op) && isa<IntegerType>(element)) {
    auto input = getElementTypeOrSelf(op->getOperand(0).getType());
    if (supported(input) && supported(element) && element.getIntOrFloatBitWidth() <= 32 &&
        input.getIntOrFloatBitWidth() < element.getIntOrFloatBitWidth())
      return words("zero-extension", input.getIntOrFloatBitWidth(),
                   "arith.extui|tensor:i8->tensor:i32", "valu",
                   "unsigned low subword to dword register, explicit mask assumption");
  }
  if (tensor && name == "math.absf" && (element.isF16() || element.isBF16() || element.isF32()))
    return words("clear-sign", element.getIntOrFloatBitWidth(),
                 "arith.andi|tensor:i32,tensor:i32->tensor:i32", "valu",
                 "unfolded lane sign-bit clear in a dword register");

  // F32 predicates use a vector compare even for a source-level scalar.
  // The result lives in the wave mask, so the result bit width must never
  // determine issue multiplicity. Constant true/false need a separate proof.
  if (auto compare = dyn_cast<arith::CmpFOp>(op)) {
    auto source = getElementTypeOrSelf(compare.getLhs().getType());
    auto predicate = compare.getPredicate();
    if ((!tensor && !vectorMaskConsumer(op)) || !source.isF32() || !element.isInteger(1) ||
        predicate == arith::CmpFPredicate::AlwaysFalse || predicate == arith::CmpFPredicate::AlwaysTrue ||
        (compare.getLhs().getDefiningOp<arith::ConstantOp>() &&
         compare.getRhs().getDefiningOp<arith::ConstantOp>()))
      return std::nullopt;
    return words("compare-f32", 32, "arith.cmpi|tensor:i32,tensor:i32->tensor:i1", "valu",
                 "dword vector compare issuing one wave predicate, FP32 pipeline transfer", true);
  }
  return std::nullopt;
}

} // namespace layoutdp::instruction_pricing
#endif
