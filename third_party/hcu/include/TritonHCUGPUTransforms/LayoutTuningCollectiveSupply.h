#ifndef TRITON_HCU_LAYOUT_TUNING_COLLECTIVE_SUPPLY_H
#define TRITON_HCU_LAYOUT_TUNING_COLLECTIVE_SUPPLY_H

#include "Analysis/MemoryAccess.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include <array>
#include <set>

namespace layoutdp::collective_supply {
using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace json = llvm::json;

inline llvm::StringRef route(ttg::ConvertLayoutOp convert) {
  auto src = cast<RankedTensorType>(convert.getSrc().getType());
  auto dst = cast<RankedTensorType>(convert.getType());
  if (!layoutdp::hasEarlyDistributedOwnership(src) ||
      !layoutdp::hasEarlyDistributedOwnership(dst))
    return "unknown-encoding";
  if (mlir::cvtReordersRegisters(src, dst))
    return "register-only";
  if (mlir::cvtNeedsWarpShuffle(src, dst))
    return "intra-wave-shuffle";
  return "shared-transfer";
}

inline bool isCollective(llvm::StringRef name) {
  return name == "tt.reduce" || name == "tt.scan" || name == "tt.gather" ||
         name == "tt.sort" || name == "tle.exclusive_cumsum";
}

inline unsigned axisRank(const tt::LinearLayout &layout, StringAttr dimension, unsigned axis) {
  std::array<uint32_t, 32> pivots{};
  unsigned rank = 0;
  for (const auto &coordinates : layout.getBases().lookup(dimension)) {
    uint32_t bits = coordinates[axis];
    while (bits) {
      unsigned pivot = llvm::Log2_32(bits);
      if (!pivots[pivot]) {
        pivots[pivot] = bits;
        ++rank;
        break;
      }
      bits ^= pivots[pivot];
    }
  }
  return rank;
}

inline json::Object conversionConsumers(ttg::ConvertLayoutOp conversion) {
  llvm::SmallVector<Value> pending{conversion.getResult()};
  llvm::SmallDenseSet<Value, 16> visited;
  bool closed = true, sameBlock = true;
  std::set<std::string> sinks;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    if (visited.size() > 256) {
      closed = false;
      break;
    }
    for (OpOperand &edge : value.getUses()) {
      Operation *use = edge.getOwner();
      auto name = use->getName().getStringRef();
      sameBlock &= use->getBlock() == conversion->getBlock();
      if (isa<scf::YieldOp>(use)) {
        sameBlock = false;
        unsigned position = edge.getOperandNumber();
        if (auto conditional = dyn_cast<scf::IfOp>(use->getParentOp())) {
          pending.push_back(conditional->getResult(position));
        } else if (auto loop = dyn_cast<scf::ForOp>(use->getParentOp())) {
          pending.push_back(loop->getResult(position));
          pending.push_back(loop.getRegionIterArgs()[position]);
        } else {
          closed = false;
        }
      } else if (auto memory = tt::HCU::describeMemoryAccess(use)) {
        sinks.insert(memory->store ? "global-or-shared-store" : "global-or-shared-load");
      } else if (isa<tt::AtomicRMWOp, tt::AtomicCASOp>(use) || name.starts_with("hcug.buffer_atomic")) {
        sinks.insert("atomic-memory");
      } else if (isa<ttg::LocalStoreOp, ttg::LocalAllocOp>(use)) {
        sinks.insert("explicit-lds-store");
      } else if (isCollective(name)) {
        sinks.insert(name.str());
      } else if (!use->getNumRegions() && !use->hasTrait<OpTrait::IsTerminator>() && isMemoryEffectFree(use)) {
        for (Value result : use->getResults()) pending.push_back(result);
      } else {
        closed = false;
      }
    }
  }
  json::Array terminal;
  for (const auto &sink : sinks) terminal.emplace_back(sink);
  return json::Object{{"same_block_ssa_closed", closed && sameBlock}, {"value_flow_closed", closed},
                      {"observable_consumers", std::move(terminal)}};
}

inline json::Object collectiveSite(Operation *op) {
  json::Object item{{"operation", op->getName().getStringRef()}};
  auto tensor = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto axis = op->getAttrOfType<IntegerAttr>("axis");
  int64_t dimension = axis ? axis.getInt() : (tensor && tensor.getRank() == 1 ? 0 : -1);
  if (layoutdp::hasEarlyDistributedOwnership(tensor) && dimension >= 0 && dimension < tensor.getRank()) {
    auto layout = ttg::toLinearLayout(tensor);
    for (const char *owner : {"register", "lane", "warp"})
      item[std::string(owner) + "_axis_rank"] = axisRank(layout, StringAttr::get(op->getContext(), owner), dimension);
    item["axis"] = dimension;
    item["axis_elements"] = tensor.getDimSize(dimension);
    item["axis_groups"] = tensor.getNumElements() / tensor.getDimSize(dimension);
  }
  return item;
}

inline json::Object inspect(ModuleOp module) {
  json::Array conversions, collectives;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto convert = dyn_cast<ttg::ConvertLayoutOp>(op)) {
      conversions.emplace_back(
          json::Object{{"route", route(convert)}, {"dependency", conversionConsumers(convert)}});
    }
    if (isCollective(op->getName().getStringRef()) && op->getNumOperands())
      collectives.emplace_back(collectiveSite(op));
  });
  return json::Object{{"collective_sites", std::move(collectives)},
                      {"conversion_sites", std::move(conversions)}};
}
} // namespace layoutdp::collective_supply

#endif
