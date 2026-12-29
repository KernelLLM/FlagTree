#include "TritonHCUGPUTransforms/LayoutTuningBeforeBroadcast.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace layoutdp {
namespace {

bool cheapToClone(Operation *op) {
  if (isa<arith::ConstantOp, tt::SplatOp, tt::MakeRangeOp, tt::AddPtrOp,
          ttg::ConvertLayoutOp>(op))
    return true;
  auto result = cast<RankedTensorType>(op->getResult(0).getType());
  return op->getName().getDialectNamespace() == "arith" &&
         result.getElementType().isInteger();
}

bool loadOp(Operation *op) {
  return isa<tt::LoadOp, tt::hcugpu::BufferLoadOp>(op);
}

bool producer(Operation *op) {
  if (op->getNumResults() != 1 || op->getNumRegions() || op->getNumSuccessors())
    return false;
  if (auto c = dyn_cast<arith::ConstantOp>(op))
    return isa<DenseElementsAttr>(c.getValue());
  if (auto read = dyn_cast<tt::LoadOp>(op))
    return !read.getIsVolatile();
  if (isa<tt::MakeRangeOp, tt::SplatOp, tt::AddPtrOp, tt::FpToFpOp,
          tt::hcugpu::BufferLoadOp, ttg::ConvertLayoutOp>(op))
    return true;
  auto dialect = op->getName().getDialectNamespace();
  return (dialect == "arith" || dialect == "math") &&
         op->hasTrait<OpTrait::Elementwise>();
}

// A repeated lane basis vector of zero means that flipping the lane bit
// does not change the logical element. Count only distinct register slots.
bool replicated(RankedTensorType type) {
  unsigned reg = 0, redundant = 0;
  auto map = ttg::toLinearLayout(type);
  for (const auto &entry : map.getBases()) {
    for (const auto &basis : entry.second) {
      if (entry.first.getValue() == "lane")
        redundant += basis[0] == 0;
      if (entry.first.getValue() == "register")
        reg += basis[0] != 0;
    }
  }
  return reg && redundant;
}

unsigned rewrite(ModuleOp module) {
  auto waves = module->getAttrOfType<IntegerAttr>("ttg.num-warps");
  auto ctas = module->getAttrOfType<IntegerAttr>("ttg.num-ctas");
  if (!waves || waves.getInt() != 1 || !ctas || ctas.getInt() != 1)
    return 0;

  // Borrow a verified rank-one blocked assignment with a single element
  // per thread. The consumer may be a slice of any rank-two blocked tile.
  ttg::BlockedEncodingAttr next;
  Operation *cut = nullptr;
  bool ambiguous = false;
  module.walk([&](Operation *op) {
    for (auto value : op->getResults()) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type || type.getRank() != 1)
        continue;
      auto enc = dyn_cast_or_null<ttg::BlockedEncodingAttr>(type.getEncoding());
      if (!enc || enc.getSizePerThread()[0] != 1 || enc.getWarpsPerCTA()[0] != 1)
        continue;
      ambiguous |= next && next != enc;
      next = enc;
    }
    if (!isa<tt::ExpandDimsOp>(op) || !op->hasOneUse() ||
        !isa<tt::BroadcastOp>(*op->user_begin()) ||
        !isa<scf::ForOp>(op->getParentOp()))
      return;
    auto type = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (!type || type.getRank() != 1 || !type.getElementType().isF32() ||
        !type.hasStaticShape() || type.getNumElements() < 2)
      return;
    auto slice = dyn_cast_or_null<ttg::SliceEncodingAttr>(type.getEncoding());
    if (!slice || !isa<ttg::BlockedEncodingAttr>(slice.getParent()) ||
        !replicated(type))
      return;
    ambiguous |= cut != nullptr;
    cut = op;
  });
  if (ambiguous || !cut || !next)
    return 0;
  auto src = cast<RankedTensorType>(cut->getOperand(0).getType());
  if (src.getNumElements() > next.getThreadsPerWarp()[0])
    return 0;

  // Follow the tensor dataflow. Do not cross a loop-carried value, clone
  // a memory access or change any of the consumers after expand_dims.
  llvm::DenseSet<Operation *> region;
  SmallVector<Value> pending{cut->getOperand(0)};
  unsigned loads = 0;
  while (!pending.empty()) {
    auto v = pending.pop_back_val();
    auto *op = v.getDefiningOp();
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (!op || !t || t.getShape() != src.getShape() || !producer(op))
      return 0;
    auto slice = dyn_cast_or_null<ttg::SliceEncodingAttr>(t.getEncoding());
    if (!slice || !isa<ttg::BlockedEncodingAttr>(slice.getParent()))
      return 0;
    if (!region.insert(op).second)
      continue;
    if (loadOp(op)) {
      if (op->getBlock() != cut->getBlock())
        return 0;
      ++loads;
    }
    for (Value operand : op->getOperands()) {
      if (isa<RankedTensorType>(operand.getType()))
        pending.push_back(operand);
      else if (isa<ShapedType>(operand.getType()))
        return 0;
    }
  }
  if (loads < 2)
    return 0;

  // The private copy can be discarded on any failed proof. Each read stays
  // at its original program point. Only pure shared index expressions may
  // survive in both layouts. Emit one conversion at the cut.
  SmallVector<Operation *> order;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (region.count(op))
      order.push_back(op);
  });
  IRMapping values;
  for (auto *op : order) {
    for (auto input : op->getOperands())
      if (isa<RankedTensorType>(input.getType()) && !values.contains(input))
        return 0;
    if (isa<ttg::ConvertLayoutOp>(op)) {
      values.map(op->getResult(0), values.lookup(op->getOperand(0)));
      continue;
    }
    OpBuilder builder(op);
    auto *clone = builder.clone(*op, values);
    auto result = clone->getResult(0);
    auto type = cast<RankedTensorType>(result.getType()).cloneWithEncoding(next);
    result.setType(type);
    if (auto c = dyn_cast<arith::ConstantOp>(clone))
      c->setAttr("value", cast<DenseElementsAttr>(c.getValue()).reshape(type));
  }
  OpBuilder builder(cut);
  auto before = values.lookup(cut->getOperand(0));
  auto cvt = ttg::ConvertLayoutOp::create(builder, cut->getLoc(), src, before);
  cut->setOperand(0, cvt.getResult());
  for (Operation *op : llvm::reverse(order)) {
    if (op->use_empty())
      op->erase();
    else if (!cheapToClone(op))
      return 0;
  }
  return succeeded(verify(module)) ? loads : 0;
}
} // namespace

unsigned distributeBeforeBroadcast(ModuleOp module) {
  OwningOpRef<ModuleOp> copy(cast<ModuleOp>(module->clone()));
  unsigned count = rewrite(*copy);
  if (count)
    module.getBodyRegion().takeBody(copy->getBodyRegion());
  return count;
}

int broadcastSoftwareCastGroups(ModuleOp module) {
  unsigned loops = 0;
  module.walk([&](scf::ForOp) { ++loops; });
  int groups = 0;
  module.walk([&](tt::FpToFpOp cast) {
    auto input = dyn_cast<RankedTensorType>(cast->getOperand(0).getType());
    auto output = dyn_cast<RankedTensorType>(cast->getResult(0).getType());
    unsigned depth = 0;
    for (auto *p = cast->getParentOp(); isa_and_nonnull<scf::ForOp>(p);
         p = p->getParentOp())
      ++depth;
    if (groups || !input || !output || !loops || depth != loops ||
        !isa<Float8E4M3FNType>(input.getElementType()) ||
        !output.getElementType().isF32() || output.getRank() != 1 ||
        !input.hasStaticShape() || input.getShape() != output.getShape() ||
        !isa_and_nonnull<ttg::SliceEncodingAttr, ttg::BlockedEncodingAttr>(
            output.getEncoding()) ||
        input.getEncoding() != output.getEncoding()) {
      groups = -1;
      return;
    }
    groups = ttg::getTotalElemsPerThread(output);
  });
  return groups;
}
} // namespace layoutdp
