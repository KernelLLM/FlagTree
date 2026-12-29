#ifndef TRITON_HCU_BUFFERLOADREGISTERALIAS_H
#define TRITON_HCU_BUFFERLOADREGISTERALIAS_H

#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"

namespace mlir::triton::hcugpu {

// Restrict the offset DAG to the form whose released lowering generates
// identical scalar operands for identical register coordinates. The released
// LLVM-dialect canonicalization and CSE collapse the readonly intrinsics.
inline bool hasCanonicalRangeBufferOffsets(Value value) {
  auto trunc = value.getDefiningOp<arith::TruncIOp>();
  auto add = trunc ? trunc.getIn().getDefiningOp<arith::AddIOp>()
                   : value.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;
  auto uniformBase = [](Value operand) {
    return bool(operand.getDefiningOp<mlir::triton::SplatOp>());
  };
  auto range = [](Value operand) {
    if (auto extend = operand.getDefiningOp<arith::ExtSIOp>())
      operand = extend.getIn();
    auto expand = operand.getDefiningOp<mlir::triton::ExpandDimsOp>();
    return expand && bool(expand.getSrc().getDefiningOp<mlir::triton::MakeRangeOp>());
  };
  return (uniformBase(add.getLhs()) && range(add.getRhs())) ||
         (uniformBase(add.getRhs()) && range(add.getLhs()));
}

inline std::optional<SmallVector<int32_t, 8>>
bufferRangeLaneBases(BufferLoadOp load) {
  if (!load || !hasCanonicalRangeBufferOffsets(load.getOffsets()))
    return std::nullopt;
  auto offsets = dyn_cast<RankedTensorType>(load.getOffsets().getType());
  if (!offsets)
    return std::nullopt;
  auto dimensions = offsets.getShape();
  auto axis = llvm::find_if(dimensions, [](int64_t extent) { return extent > 1; });
  if (axis == dimensions.end() ||
      llvm::count_if(dimensions, [](int64_t extent) { return extent != 1; }) != 1)
    return std::nullopt;
  auto layout = gpu::toLinearLayout(offsets);
  auto lane = StringAttr::get(load.getContext(), "lane");
  if (!layout.hasInDim(lane) || layout.getInDimSize(lane) != 64)
    return std::nullopt;
  SmallVector<int32_t, 8> bases;
  for (int bit = 0; bit < 6; ++bit)
    bases.push_back(layout.getBasis(lane, bit)[axis - dimensions.begin()]);
  return bases;
}

// Scope the alias to replicas within one plain global read. In particular,
// equal addresses in separate operations do not share a loaded SSA result.
inline bool hasFourBufferLoadRegisterReplicas(BufferLoadOp load) {
  if (!load || load.getMask() || load.getOther() || load.getStride() ||
      load.getCache() != CacheModifier::NONE ||
      !load->getBlock()->isEntryBlock() ||
      !mlir::isa<mlir::triton::FuncOp>(load->getParentOp()))
    return false;
  auto pointer = dyn_cast<PointerType>(load.getPtr().getType());
  auto offsets = dyn_cast<RankedTensorType>(load.getOffsets().getType());
  auto result = dyn_cast<RankedTensorType>(load.getType());
  if (!pointer || pointer.getAddressSpace() != 1 || !offsets || !result ||
      offsets.getShape() != result.getShape() ||
      offsets.getEncoding() != result.getEncoding() ||
      !hasCanonicalRangeBufferOffsets(load.getOffsets()) ||
      !result.getElementType().isIntOrFloat() || result.getElementTypeBitWidth() != 16)
    return false;
  auto laneBases = bufferRangeLaneBases(load);
  if (!laneBases)
    return false;
  // Exclude earlier writes and possible CSE with another read in either
  // direction. For canonical range offsets, distinct lane coefficients
  // exclude equal vector offset operands irrespective of each scalar base.
  bool beforeLoad = true;
  for (auto &peer : *load->getBlock()) {
    if (&peer == load.getOperation()) {
      beforeLoad = false;
      continue;
    }
    if (auto otherLoad = dyn_cast<BufferLoadOp>(&peer)) {
      auto otherBases = bufferRangeLaneBases(otherLoad);
      if (!otherBases || *laneBases == *otherBases)
        return false;
      continue;
    }
    if (isa<mlir::triton::LoadOp>(&peer))
      return false;
    if (!beforeLoad || isMemoryEffectFree(&peer))
      continue;
    auto effects = dyn_cast<MemoryEffectOpInterface>(&peer);
    if (!effects)
      return false;
    SmallVector<MemoryEffects::EffectInstance> found;
    effects.getEffects(found);
    if (llvm::any_of(found, [](const auto &effect) {
          return !isa<MemoryEffects::Read>(effect.getEffect());
        }))
      return false;
  }
  auto layout = gpu::toLinearLayout(offsets);
  auto reg = StringAttr::get(load.getContext(), "register");
  if (!layout.hasInDim(reg) || layout.getInDimSize(reg) < 4 ||
      layout.getFreeVariableMasks().lookup(reg) != 3)
    return false;
  // RREF free variables need not have zero bases. Clearing only true zero
  // columns preserves the same tensor coordinate for every lane and warp.
  auto zero = [](ArrayRef<int32_t> basis) {
    return llvm::all_of(basis, [](int32_t coordinate) { return coordinate == 0; });
  };
  return zero(layout.getBasis(reg, 0)) && zero(layout.getBasis(reg, 1));
}

} // namespace mlir::triton::hcugpu
#endif
