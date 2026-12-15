#ifndef TRITON_HCU_GPU_TRANSFORMS_LDS_BYPASS_H
#define TRITON_HCU_GPU_TRANSFORMS_LDS_BYPASS_H

#include "mlir/Analysis/SliceAnalysis.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"

namespace mlir::triton::HCU {

// Ordered from the dot operand back to the global read. A convert on this
// path can disappear when its input and output both adopt the requested type.
using LDSBypassPath = SmallVector<std::pair<Operation *, Attribute>>;

inline LDSBypassPath inferLDSBypass(Operation *dot, Value operand) {
  auto type = dyn_cast<RankedTensorType>(operand.getType());
  if (!type || !type.getEncoding())
    return {};
  Attribute encoding = type.getEncoding();
  LDSBypassPath path;
  bool hasView = false;
  Operation *op = operand.getDefiningOp();
  while (op && isa<ReshapeOp, TransposeOpInterface, gpu::ConvertLayoutOp>(op)) {
    path.emplace_back(op, encoding);
    if (!isa<gpu::ConvertLayoutOp>(op)) {
      encoding = inferSrcEncoding(op, encoding);
      if (!encoding)
        return {};
      hasView = true;
    }
    op = op->getOperand(0).getDefiningOp();
  }
  if (!hasView || !op || !isa<LoadOp, DescriptorLoadOp, DescriptorGatherOp>(op) ||
      !isa<gpu::DistributedEncodingTrait>(encoding))
    return {};

  // One load may have other users, but the scheduler must identify a
  // unique operand of this dot. Other consumers retain their own interfaces.
  path.emplace_back(op, encoding);
  if (llvm::any_of(path, [](const auto &step) {
        return !step.first->hasOneUse();
      })) {
    SetVector<Operation *> slice;
    getForwardSlice(op, &slice);
    if (llvm::count_if(dot->getOperands(), [&](Value value) {
          Operation *def = value.getDefiningOp();
          return def == op || slice.contains(def);
        }) != 1)
      return {};
  }
  return path;
}

// Check the original Blocked read against the inferred load, using the
// shape-clipped lane coverage of each layout. Replicated waves would issue
// additional global reads even if each individual wave were coalesced.
inline bool isCoalescedBypass(RankedTensorType original, Attribute inferred) {
  auto blocked =
      dyn_cast_or_null<gpu::BlockedEncodingAttr>(original.getEncoding());
  if (!blocked)
    return false;
  unsigned axis = blocked.getOrder().front();
  auto source = gpu::toLinearEncoding(original);
  auto target = gpu::toLinearEncoding(
      cast<gpu::DistributedEncodingTrait>(inferred), original.getShape());
  if (target.getContigPerThread()[axis] < blocked.getSizePerThread()[axis] ||
      target.getContigPerWarp()[axis] < source.getContigPerWarp()[axis])
    return false;

  auto layout = target.toLinearLayout(original.getShape());
  auto warp = StringAttr::get(original.getContext(), "warp");
  auto it = layout.getBases().find(warp);
  if (it == layout.getBases().end())
    return false;
  return llvm::none_of(it->second, [](const auto &basis) {
    return llvm::all_of(basis, [](int32_t offset) { return offset == 0; });
  });
}

} // namespace mlir::triton::HCU
#endif
