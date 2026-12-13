#pragma once

#include "triton/Dialect/TritonGPU/Transforms/LayoutPlanning.h"
#include "mlir/AsmParser/AsmParser.h"
#include "triton/Analysis/AxisInfo.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"

namespace mlir::triton::gpu {
struct HcuPlanningSnapshot {
  OwningOpRef<ModuleOp> storage;
  ModuleOp module;
  SmallVector<Operation *> operations;
  llvm::DenseMap<Operation *, std::string> ids;
  llvm::StringMap<Attribute> encodings;
  llvm::DenseSet<RankedTensorType> checkedTopologies;
  std::string fingerprint;
  std::string token;
  std::unique_ptr<ModuleAxisInfoAnalysis> axisInfo;
  SmallVector<std::string> spellings;
  llvm::StringMap<unsigned> encodingIds;

  unsigned intern(StringRef spelling) {
    auto [it, inserted] = encodingIds.try_emplace(spelling, spellings.size() + 1);
    if (inserted) spellings.push_back(spelling.str());
    return it->second;
  }
  Attribute encoding(StringRef spelling) {
    auto found = encodings.find(spelling);
    if (found != encodings.end()) return found->second;
    Attribute parsed = parseAttribute(spelling, module.getContext());
    encodings.insert({spelling, parsed});
    return parsed;
  }
  explicit HcuPlanningSnapshot(ModuleOp source, bool clone) : module(source) {
    if (clone) {
      storage = OwningOpRef<ModuleOp>(cast<ModuleOp>(source->clone()));
      module = *storage;
    }
    std::function<void(Operation *)> collect = [&](Operation *op) {
      ids[op] = "op" + std::to_string(operations.size());
      operations.push_back(op);
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (Operation &nested : block)
            collect(&nested);
    };
    collect(module);
  }
};

HcuLayoutMaterialization createHcuLayoutMaterialization(std::shared_ptr<HcuPlanningSnapshot> snapshot);
} // namespace mlir::triton::gpu
