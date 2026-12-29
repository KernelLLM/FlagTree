#ifndef TRITON_HCU_LAYOUT_TUNING_REGION_PRICING_H
#define TRITON_HCU_LAYOUT_TUNING_REGION_PRICING_H

#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"

namespace layoutdp {
namespace region_pricing {
inline constexpr llvm::StringLiteral mode = "gfx936-wave64-v1";

struct RegisterJoinSplit {
  unsigned registerBit;
  int64_t combinedRegisterSlots;
  int64_t partRegisterSlots;
};

// Reproduce the layout contract of JoinOpConversion/SplitOpConversion in
// ViewOpToLLVM.cpp. Remove exactly the register bit for the new minor
// dimension; the remaining register, lane, warp and block basis vectors
// must match both part layouts. No communication or register ALU is implied.
inline std::optional<RegisterJoinSplit>
registerJoinSplit(mlir::Operation *op) {
  using namespace mlir;
  namespace tt = mlir::triton;
  namespace ttg = mlir::triton::gpu;
  RankedTensorType combined, first, second;
  if (auto join = dyn_cast<tt::JoinOp>(op)) {
    combined = dyn_cast<RankedTensorType>(join.getType());
    first = dyn_cast<RankedTensorType>(join.getLhs().getType());
    second = dyn_cast<RankedTensorType>(join.getRhs().getType());
  } else if (auto split = dyn_cast<tt::SplitOp>(op)) {
    combined = dyn_cast<RankedTensorType>(split.getSrc().getType());
    first = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    second = dyn_cast<RankedTensorType>(op->getResult(1).getType());
  } else {
    return std::nullopt;
  }
  if (!hasEarlyDistributedOwnership(combined) ||
      !hasEarlyDistributedOwnership(first) || first != second ||
      combined.getRank() != first.getRank() + 1 ||
      combined.getDimSize(combined.getRank() - 1) != 2 ||
      combined.getShape().drop_back() != first.getShape() ||
      combined.getElementType() != first.getElementType() ||
      ttg::getNumCTAs(combined.getEncoding()) != 1 ||
      ttg::getNumCTAs(first.getEncoding()) != 1)
    return std::nullopt;

  auto *ctx = op->getContext();
  auto reg = StringAttr::get(ctx, "register");
  auto lane = StringAttr::get(ctx, "lane");
  auto warp = StringAttr::get(ctx, "warp");
  auto block = StringAttr::get(ctx, "block");
  auto large = ttg::toLinearLayout(combined);
  auto small = ttg::toLinearLayout(first);
  std::optional<unsigned> bit;
  for (auto dim : {reg, lane, warp, block}) {
    auto largeIt = large.getBases().find(dim);
    auto smallIt = small.getBases().find(dim);
    if (largeIt == large.getBases().end() || smallIt == small.getBases().end())
      return std::nullopt;
    const auto &largeBases = largeIt->second;
    const auto &smallBases = smallIt->second;
    unsigned index = 0;
    for (auto [i, column] : llvm::enumerate(largeBases)) {
      if (column.size() != unsigned(combined.getRank()))
        return std::nullopt;
      llvm::ArrayRef<int32_t> prefix(column);
      prefix = prefix.drop_back();
      if (column.back() != 0) {
        if (dim != reg || bit || column.back() != 1 ||
            llvm::any_of(prefix, [](int32_t value) { return value != 0; }))
          return std::nullopt;
        bit = i;
        continue;
      }
      if (index >= smallBases.size() ||
          prefix != llvm::ArrayRef<int32_t>(smallBases[index++]))
        return std::nullopt;
    }
    if (index != smallBases.size())
      return std::nullopt;
  }
  if (!bit || large.getInDimSize(reg) != 2 * small.getInDimSize(reg) ||
      large.getInDimSize(lane) != 64 || small.getInDimSize(lane) != 64)
    return std::nullopt;
  return RegisterJoinSplit{*bit, large.getInDimSize(reg), small.getInDimSize(reg)};
}

// Limit the scratch proof to default-library, pure, scalar FP32 functions
// with exactly matching ownership across tensor operands and the result.
// The fast divide lowers to an rcp intrinsic and fmul in HCU BuiltinFuncToLLVM.
// The default OCML exp symbol in the sealed library is a memory(none) call to
// llvm.exp.f32. This proves no new LDS allocation; it supplies no ALU price.
inline llvm::StringRef externVariant(mlir::Operation *op) {
  using namespace mlir;
  namespace tt = mlir::triton;
  auto external = dyn_cast<tt::ExternElementwiseOp>(op);
  if (!external || !external.getPure() || !external.getLibname().empty() ||
      !external.getLibpath().empty() || op->getNumResults() != 1)
    return {};
  auto result = op->getResult(0).getType();
  if (!getElementTypeOrSelf(result).isF32()) return {};
  if (auto tensor = dyn_cast<RankedTensorType>(result);
      tensor && !hasEarlyDistributedOwnership(tensor)) return {};
  if (llvm::any_of(op->getOperandTypes(), [result](Type value) { return value != result; }))
    return {};
  if (external.getSymbol() == "__ocml_exp_f32" && op->getNumOperands() == 1)
    return "|symbol=__ocml_exp_f32";
  if (external.getSymbol() == "__triton_hip_fast_fdividef" && op->getNumOperands() == 2)
    return "|symbol=__triton_hip_fast_fdividef";
  return {};
}
// LLVM folds the multiply-by-positive-one following llvm.amdgcn.rcp.f32.
// Only an exact literal or splat f32 numerator proves this cheaper lowering.
// Do not infer uniformity or constant-fold other producers in this contract.
inline bool hasUnitFastDivideNumerator(mlir::Operation *op) {
  using namespace mlir;
  if (externVariant(op) != "|symbol=__triton_hip_fast_fdividef")
    return false;
  auto constant = op->getOperand(0).getDefiningOp<arith::ConstantOp>();
  if (!constant) return false;
  auto equalOne = [](const llvm::APFloat &value) {
    return value.compare(llvm::APFloat(1.0f)) == llvm::APFloat::cmpEqual;
  };
  if (auto scalar = dyn_cast<FloatAttr>(constant.getValue()))
    return equalOne(scalar.getValue());
  auto dense = dyn_cast<DenseFPElementsAttr>(constant.getValue());
  return dense && dense.isSplat() && equalOne(dense.getSplatValue<llvm::APFloat>());
}

// A conversion to an unselected dot operand is a boundary of a matrix region,
// not an ordinary blocked-layout transfer. Require an exclusive dot user with
// matching operand number and result parent. The source ownership is proved;
// until a concrete matrix layout is chosen, destination wave owners, staging
// scratch and latency are deliberately unknown.
struct DotOperandRegion {
  mlir::Operation *dot;
  unsigned operand;
  int64_t sourceRegisterSlots;
  int64_t sourceWaves;
  mlir::RankedTensorType sourceType;
};

inline std::optional<DotOperandRegion> dotOperandRegion(mlir::Operation *op) {
  using namespace mlir;
  namespace tt = mlir::triton;
  namespace ttg = mlir::triton::gpu;
  auto convert = dyn_cast<ttg::ConvertLayoutOp>(op);
  if (!convert || !convert.getResult().hasOneUse()) return std::nullopt;
  auto src = dyn_cast<RankedTensorType>(convert.getSrc().getType());
  auto dst = dyn_cast<RankedTensorType>(convert.getType());
  if (!hasEarlyDistributedOwnership(src) || !dst ||
      src.getShape() != dst.getShape() || src.getElementType() != dst.getElementType() ||
      src.getRank() != 2 || ttg::getNumCTAs(src.getEncoding()) != 1)
    return std::nullopt;
  auto encoding = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(dst.getEncoding());
  if (!encoding || encoding.getOpIdx() > 1) return std::nullopt;
  auto &use = *convert.getResult().use_begin();
  auto dot = dyn_cast<tt::DotOp>(use.getOwner());
  auto dotResult = dot ? dyn_cast<RankedTensorType>(dot.getResult().getType()) : RankedTensorType{};
  if (!dot || use.getOperandNumber() != encoding.getOpIdx() ||
      !hasEarlyDistributedOwnership(dotResult) ||
      dotResult.getEncoding() != encoding.getParent())
    return std::nullopt;
  auto layout = ttg::toLinearLayout(src);
  auto reg = StringAttr::get(op->getContext(), "register");
  auto warp = StringAttr::get(op->getContext(), "warp");
  return DotOperandRegion{dot.getOperation(), encoding.getOpIdx(),
      layout.getInDimSize(reg), layout.getInDimSize(warp), src};
}
} // namespace region_pricing

// Reuse immutable operation/value IDs and the existing allocation analysis.
// This is opt-in at the score boundary and never changes the default scene API.
llvm::json::Object analyzeEarlyRegionResources(
    mlir::ModuleOp module, const llvm::json::Array &communications,
    const llvm::json::Array &reductions, bool exportLiveSets = false);
} // namespace layoutdp
#endif
