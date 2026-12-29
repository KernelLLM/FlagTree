#include "TritonHCUGPUTransforms/LayoutTuningCastPlacement.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include <cstdint>

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace layoutdp {
namespace {

std::vector<unsigned> rewrite(ModuleOp module) {
  // The software cast is pure and preserves the coordinates of every
  // element. Require a single consumer of the layout conversion. Do not
  // introduce a transfer, change a load or move work across another op.
  SmallVector<tt::FpToFpOp> conversions;
  module.walk([&](tt::FpToFpOp op) { conversions.push_back(op); });
  if (conversions.size() != 1)
    return {};
  auto castOp = conversions.front();
  if (castOp->getNumOperands() != 1 || castOp->getNumResults() != 1)
    return {};
  auto transfer = castOp->getOperand(0).getDefiningOp<ttg::ConvertLayoutOp>();
  if (!transfer || !transfer->hasOneUse() ||
      transfer->getNextNode() != castOp.getOperation())
    return {};
  auto src = transfer->getOperand(0);
  auto input = dyn_cast<RankedTensorType>(src.getType());
  auto copied = dyn_cast<RankedTensorType>(transfer->getResult(0).getType());
  auto output = dyn_cast<RankedTensorType>(castOp->getResult(0).getType());
  if (!input || !copied || !output || !input.hasStaticShape() ||
      input.getRank() != 2 || input.getShape() != copied.getShape() ||
      input.getShape() != output.getShape() ||
      !isa<Float8E4M3FNType>(input.getElementType()) ||
      input.getElementType() != copied.getElementType() ||
      !output.getElementType().isF16() ||
      !isa_and_nonnull<ttg::BlockedEncodingAttr>(input.getEncoding()) ||
      !isa_and_nonnull<ttg::LinearEncodingAttr>(copied.getEncoding()) ||
      copied.getEncoding() != output.getEncoding())
    return {};
  auto owner = cast<ttg::BlockedEncodingAttr>(input.getEncoding());
  auto size = owner.getSizePerThread();
  auto lanes = owner.getThreadsPerWarp();
  auto warps = owner.getWarpsPerCTA();
  // Exactly one complete CTA tile: no partial, unused or repeated lanes.
  for (unsigned i = 0; i < input.getRank(); ++i) {
    uint64_t elements = uint64_t(size[i]) * lanes[i] * warps[i];
    if (!elements || elements != uint64_t(input.getDimSize(i)))
      return {};
  }
  unsigned before = ttg::getTotalElemsPerThread(output);
  unsigned after = ttg::getTotalElemsPerThread(input);
  if (!after || before <= after || before % after)
    return {};

  // Cloning preserves the exact FP conversion mode and location. Retain
  // the consumer type and every attribute of the original layout change.
  OpBuilder builder(transfer);
  auto *newCast = builder.clone(*castOp.getOperation());
  newCast->setOperand(0, src);
  newCast->getResult(0).setType(output.cloneWithEncoding(input.getEncoding()));
  transfer->setOperand(0, newCast->getResult(0));
  transfer->getResult(0).setType(output);
  castOp->getResult(0).replaceAllUsesWith(transfer->getResult(0));
  castOp->erase();
  if (failed(verify(module)))
    return {};
  return {before, after};
}

} // namespace

std::vector<unsigned> moveCastBeforeReplica(ModuleOp module) {
  OwningOpRef<ModuleOp> copy(cast<ModuleOp>(module->clone()));
  auto result = rewrite(*copy);
  if (!result.empty())
    module.getBodyRegion().takeBody(copy->getBodyRegion());
  return result;
}
} // namespace layoutdp
