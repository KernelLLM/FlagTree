#include "TritonHCUGPUTransforms/LayoutTuningReplicatedReads.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace layoutdp {
namespace {

// Count independent physical wave bits for a vector. A zero bit in the
// original encoding replicates ownership without increasing coverage.
unsigned distributedBits(RankedTensorType type) {
  auto layout = ttg::toLinearLayout(type);
  unsigned result = 0;
  for (const auto &entry : layout.getBases())
    if (entry.first.getValue() == "warp")
      for (const auto &basis : entry.second)
        result += basis[0] != 0;
  return result;
}

bool supportedProducer(Operation *op) {
  if (op->getNumRegions() || op->getNumResults() != 1)
    return false;
  if (auto constant = dyn_cast<arith::ConstantOp>(op))
    return isa<DenseElementsAttr>(constant.getValue());
  if (auto load = dyn_cast<tt::LoadOp>(op))
    return !load.getIsVolatile();
  if (isa<tt::MakeRangeOp, tt::SplatOp, tt::AddPtrOp,
          tt::hcugpu::BufferLoadOp>(op))
    return true;
  auto dialect = op->getName().getDialectNamespace();
  return (dialect == "arith" || dialect == "math") &&
         op->hasTrait<OpTrait::Elementwise>();
}

unsigned rewrite(ModuleOp module) {
  // Keep every consumer of the reshape, including reductions and stores,
  // fixed. Only the read-only subgraph ending at the widening cast can move.
  Operation *cut = nullptr;
  RankedTensorType src;
  bool conflict = false;
  module.walk([&](tt::ReshapeOp reshape) {
    auto ext = reshape->getOperand(0).getDefiningOp<arith::ExtFOp>();
    if (!ext || !ext->hasOneUse())
      return;
    auto type = dyn_cast<RankedTensorType>(ext.getIn().getType());
    if (!type || type.getRank() != 1 ||
        !isa_and_nonnull<ttg::LinearEncodingAttr>(type.getEncoding()) ||
        !type.hasStaticShape() || distributedBits(type))
      return;
    auto branch = dyn_cast<scf::IfOp>(ext->getParentOp());
    if (!branch || !isa<scf::ForOp>(branch->getParentOp()) ||
        reshape->getBlock() != ext->getBlock())
      return;
    conflict |= cut != nullptr;
    cut = ext.getOperation();
    src = type;
  });
  if (conflict || !cut)
    return 0;

  // Borrow an existing, non-vectorized blocked assignment of this extent.
  // All interfaces are explicit. No derived shape or hardware constants.
  auto extent = src.getShape();
  auto old = src.getEncoding();
  ttg::BlockedEncodingAttr next;
  module.walk([&](Operation *op) {
    for (auto output : op->getResults()) {
      auto type = dyn_cast<RankedTensorType>(output.getType());
      if (!type || type.getShape() != extent)
        continue;
      auto layout = dyn_cast_or_null<ttg::BlockedEncodingAttr>(type.getEncoding());
      if (!layout || layout.getSizePerThread()[0] != 1 ||
          !distributedBits(type))
        continue;
      conflict |= next && next != layout;
      next = layout;
    }
  });
  if (conflict || !next)
    return 0;

  // Follow actual tensor operands. Reject block arguments, region results,
  // mixed layouts, side effects and every escape except the cut.
  SmallVector<Value> pending{cut->getOperand(0)};
  llvm::DenseSet<Operation *> region;
  unsigned reads = 0;
  while (!pending.empty()) {
    auto value = pending.pop_back_val();
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || type.getEncoding() != old || type.getShape() != extent)
      return 0;
    auto *op = value.getDefiningOp();
    if (!op || !supportedProducer(op))
      return 0;
    if (!region.insert(op).second)
      continue;
    reads += isa<tt::LoadOp, tt::hcugpu::BufferLoadOp>(op);
    for (auto operand : op->getOperands()) {
      if (isa<RankedTensorType>(operand.getType()))
        pending.push_back(operand);
      else if (isa<ShapedType>(operand.getType()))
        return 0;
    }
  }
  if (reads < 2)
    return 0;
  for (auto *op : region)
    for (auto *user : op->getUsers())
      if (user != cut && !region.count(user))
        return 0;

  for (auto *op : region) {
    auto result = op->getResult(0);
    auto type = cast<RankedTensorType>(result.getType()).cloneWithEncoding(next);
    result.setType(type);
    if (auto cst = dyn_cast<arith::ConstantOp>(op))
      cst->setAttr("value", cast<DenseElementsAttr>(cst.getValue()).reshape(type));
  }
  OpBuilder builder(cut);
  auto convert = ttg::ConvertLayoutOp::create(builder, cut->getLoc(), src,
                                               cut->getOperand(0));
  cut->setOperand(0, convert.getResult());
  if (failed(verify(module)))
    return 0;

  // Remove only redundancies recognized by MLIR, respecting memory effects.
  PassManager cleanup(module.getContext());
  cleanup.addPass(createCSEPass());
  if (failed(cleanup.run(module)) || failed(verify(module)))
    return 0;
  return reads;
}
} // namespace

unsigned localizeReplicatedReads(ModuleOp module) {
  OwningOpRef<ModuleOp> copy(cast<ModuleOp>(module->clone()));
  auto changed = rewrite(*copy);
  if (changed)
    module.getBodyRegion().takeBody(copy->getBodyRegion());
  return changed;
}
} // namespace layoutdp
