// Trim statically inactive coordinates before assigning TTGIR encodings.
// The logical coordinates of surviving accesses, reductions and matrix
// contractions are preserved, as are the public grid and ABI.
#include "HCULayout/Passes.h"
#include "LayoutTileProjection.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {
// Follow exactly one logical dimension through shape operations. Equal
// extents do not imply equal coordinates, even for two uses of one range.
bool projectView(Value &value, unsigned &axis) {
  if (auto expand = value.getDefiningOp<tt::ExpandDimsOp>()) {
    if (axis == expand.getAxis())
      return false;
    axis -= axis > expand.getAxis();
    value = expand.getSrc();
  } else if (auto trans = value.getDefiningOp<tt::TransOp>()) {
    axis = trans.getOrder()[axis];
    value = trans.getSrc();
  } else if (auto broadcast = value.getDefiningOp<tt::BroadcastOp>()) {
    if (cast<RankedTensorType>(broadcast.getSrc().getType()).getDimSize(axis) == 1)
      return false;
    value = broadcast.getSrc();
  } else {
    return false;
  }
  return true;
}

} // namespace

int64_t ttg::activeTilePrefix(Value mask, unsigned axis, int64_t extent) {
  if (!mask)
    return extent;
  while (projectView(mask, axis)) {}
  if (auto both = mask.getDefiningOp<arith::AndIOp>())
    return std::min(activeTilePrefix(both.getLhs(), axis, extent),
                    activeTilePrefix(both.getRhs(), axis, extent));
  if (auto either = mask.getDefiningOp<arith::OrIOp>())
    return std::max(activeTilePrefix(either.getLhs(), axis, extent),
                    activeTilePrefix(either.getRhs(), axis, extent));
  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return extent;
  auto constant = cmp.getRhs().getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return extent;
  auto limit = dyn_cast<DenseIntElementsAttr>(constant.getValue());
  if (!limit || !limit.isSplat() || limit.getElementType().getIntOrFloatBitWidth() > 64)
    return extent;
  Value lhs = cmp.getLhs();
  while (auto *def = lhs.getDefiningOp()) {
    if (projectView(lhs, axis))
      continue;
    if (!isa<arith::ExtSIOp, arith::ExtUIOp>(def))
      break;
    lhs = def->getOperand(0);
  }
  auto range = lhs.getDefiningOp<tt::MakeRangeOp>();
  if (!range || axis || range.getStart() != 0 || range.getEnd() != extent)
    return extent;
  int64_t n = limit.getSplatValue<APInt>().getSExtValue();
  if (n < 0 || n >= extent)
    return extent;
  switch (cmp.getPredicate()) {
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::ult:
    return n;
  case arith::CmpIPredicate::sle:
  case arith::CmpIPredicate::ule:
  case arith::CmpIPredicate::eq:
    return n + 1;
  default:
    return extent;
  }
}

namespace {
void trim(tt::FuncOp fn, unsigned axis, int64_t extent, int64_t minimum) {
  ttg::LayoutTileProjection projection(extent);
  int64_t active = 0;
  // All dependent writes must agree. An unrelated full-width write can
  // stay intact when it shares only constants or the original range.
  auto proof = fn.walk([&](tt::StoreOp store) {
    auto type = dyn_cast<RankedTensorType>(store.getValue().getType());
    if (!type || type.getRank() <= axis || type.getDimSize(axis) != extent)
      return WalkResult::advance();
    int64_t n = ttg::activeTilePrefix(store.getMask(), axis, extent);
    if (n == extent)
      return WalkResult::advance();
    active = std::max(n, active);
    return projection.addStore(store, axis) ? WalkResult::advance()
                                            : WalkResult::interrupt();
  });
  if (proof.wasInterrupted() || !active || !projection.closed())
    return;
  projection.visitReads([&](tt::LoadOp load, unsigned dim) {
    active = std::max(active, ttg::activeTilePrefix(load.getMask(), dim, extent));
  });
  if (projection.matrixArea())
    active = std::max(active, minimum);
  int64_t length = llvm::PowerOf2Ceil(active);
  if (length < extent)
    projection.materialize(fn, length);
}

struct ActiveTile : PassWrapper<ActiveTile, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ActiveTile)
  explicit ActiveTile(int instructionSize) : minMatrixSize(std::max(16, instructionSize)) {}
  StringRef getArgument() const override { return "hcu-layout-active-tile"; }
  void runOnOperation() override {
    for (auto fn : getOperation().getOps<tt::FuncOp>()) {
      if (!tt::isKernel(fn))
        continue;
      llvm::SetVector<std::pair<unsigned, int64_t>> axes;
      fn.walk([&](tt::StoreOp store) {
        if (auto ty = dyn_cast<RankedTensorType>(store.getValue().getType()))
          for (auto [axis, size] : llvm::enumerate(ty.getShape()))
            if (size > 1 && size <= INT32_MAX && store.getMask())
              axes.insert({axis, size});
      });
      for (auto [axis, size] : axes)
        trim(fn, axis, size, minMatrixSize);
    }
  }
  int64_t minMatrixSize;
};
} // namespace

std::unique_ptr<Pass> mlir::createHCULayoutActiveTilePass(int instructionSize) {
  return std::make_unique<ActiveTile>(instructionSize);
}
