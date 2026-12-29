#ifndef TRITON_HCU_LAYOUT_TUNING_NORMAL_SYNC_H
#define TRITON_HCU_LAYOUT_TUNING_NORMAL_SYNC_H

#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "TritonHCUGPUToLLVM/MembarUtility.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Membar.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/JSON.h"

namespace layoutdp {

inline constexpr llvm::StringLiteral normalSyncMarker = "layout.normal_sync_site.";

inline std::optional<int64_t> normalSyncSite(mlir::Operation *operation) {
  auto location = mlir::dyn_cast<mlir::NameLoc>(operation->getLoc());
  if (!location)
    return std::nullopt;
  auto name = location.getName().getValue();
  int64_t site;
  if (!name.consume_front(normalSyncMarker) || name.getAsInteger(10, site) || site < 0)
    return std::nullopt;
  return site;
}

inline void markNormalSyncSites(mlir::ModuleOp clone) {
  int64_t index = 0;
  clone.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    auto name = (llvm::Twine(normalSyncMarker) + llvm::Twine(index++)).str();
    op->setLoc(mlir::NameLoc::get(mlir::StringAttr::get(clone.getContext(), name), op->getLoc()));
  });
}

inline llvm::json::Object observeNormalSyncSites(mlir::ModuleOp clone) {
  using namespace mlir;
  namespace tt = mlir::triton;
  namespace ttg = mlir::triton::gpu;
  auto fail = [](llvm::StringRef reason) {
    return llvm::json::Object{{"available", false}, {"reason", reason}};
  };
  bool unsupported = false;
  llvm::SmallDenseSet<Operation *> existing;
  clone.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    unsupported |= name.contains("async") || name.contains("wait") ||
                   name.starts_with("scf.") || isa<CallOpInterface>(op);
    if (auto store = dyn_cast<tt::hcugpu::BufferStoreOp>(op))
      unsupported |= store.getCache() == tt::CacheModifier::WT;
    if (isa<ttg::LocalBarrierOp>(op))
      existing.insert(op);
  });
  if (unsupported)
    return fail("not synchronous, allocated CFG TTGIR");

  ModuleAllocation allocation(clone);
  ModuleMembarAnalysis(&allocation, tt::HCU::membarFilter).run();
  llvm::json::Array fences, effects;
  bool valid = true;
  clone.walk([&](tt::FuncOp function) {
    auto *buffers = allocation.getFuncData(function);
    for (auto &block : function.getBody()) {
      for (auto &op : block) {
        auto site = normalSyncSite(&op);
        if (isa<ttg::LocalBarrierOp>(op)) {
          bool inserted = !existing.contains(&op);
          if (!site || (inserted && (!op.getNextNode() || normalSyncSite(op.getNextNode()) != site))) {
            valid = false;
            continue;
          }
          fences.push_back(llvm::json::Object{{"site", *site}, {"inserted", inserted}});
          continue;
        }
        Value descriptor;
        if (auto access = dyn_cast<ttg::LocalLoadOp>(op))
          descriptor = access.getSrc();
        else if (auto access = dyn_cast<ttg::LocalStoreOp>(op))
          descriptor = access.getDst();
        else if (auto access = dyn_cast<ttg::LocalAllocOp>(op); access && access.getSrc())
          descriptor = access.getResult();
        llvm::SmallVector<Allocation::BufferId> ids;
        if (descriptor) {
          for (auto id : buffers->getBufferIds(descriptor))
            ids.push_back(id);
          if (ids.empty())
            valid = false;
        } else if (auto id = buffers->getBufferId(&op); id != Allocation::InvalidBufferId) {
          ids.push_back(id);
        }
        if (ids.empty())
          continue;
        if (!site) {
          valid = false;
          continue;
        }
        llvm::sort(ids);
        llvm::json::Array intervals;
        for (auto id : ids)
          intervals.push_back(llvm::json::Array{int64_t(buffers->getOffset(id)),
                                               int64_t(buffers->getAllocatedSize(id))});
        effects.push_back(llvm::json::Object{{"site", *site}, {"intervals", std::move(intervals)},
                                            {"name", op.getName().getStringRef()}});
      }
    }
  });
  if (!valid)
    return fail("synchronization or shared effect lost its ordinary site");
  return llvm::json::Object{{"available", true}, {"fences", std::move(fences)},
                            {"effects", std::move(effects)}};
}

inline llvm::json::Object normalIntegerConstants(mlir::ModuleOp module) {
  using namespace mlir;
  int64_t index = 0;
  llvm::json::Object rows;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    int64_t site = index++;
    auto constant = dyn_cast<arith::ConstantOp>(op);
    if (!constant)
      return;
    auto dense = dyn_cast<DenseIntElementsAttr>(constant.getValue());
    if (!dense || (!dense.isSplat() && dense.getNumElements() > 4096))
      return;
    llvm::json::Array values;
    auto append = [&](const llvm::APInt &value) {
      llvm::SmallString<32> encoded;
      value.toString(encoded, 16, false);
      values.push_back(encoded.str().str());
    };
    if (dense.isSplat())
      append(dense.getSplatValue<llvm::APInt>());
    else
      for (const auto &value : dense.getValues<llvm::APInt>())
        append(value);
    rows[std::to_string(site)] = llvm::json::Object{{"splat", dense.isSplat()}, {"elements", std::move(values)}};
  });
  return rows;
}

} // namespace layoutdp

#endif
