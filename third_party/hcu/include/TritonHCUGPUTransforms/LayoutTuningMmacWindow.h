#ifndef TRITON_HCU_LAYOUT_TUNING_MMAC_WINDOW_H
#define TRITON_HCU_LAYOUT_TUNING_MMAC_WINDOW_H

#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutTuningServiceDemand.h"
#include <map>
#include <tuple>

namespace layoutdp {
struct EarlyMmacWindowProfile {
  using Key = std::tuple<std::string, int64_t, int64_t, int64_t>;
  std::map<Key, StructuralMmacWindow> anchors;
  int64_t maximumGrid = 0;
  std::string source;
};

bool readEarlyMmacWindowProfile(const llvm::json::Object *data,
                                const EarlyHardwareProfile &hardware,
                                EarlyMmacWindowProfile &profile,
                                std::string &error);

struct EarlyMmacWindowMatches {
  llvm::DenseMap<mlir::Operation *, StructuralMmacWindow> prices;
  llvm::json::Object report;
};

EarlyMmacWindowMatches matchEarlyMmacWindows(
    mlir::ModuleOp module, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> grid, const EarlyMmacOptions *options,
    const EarlyMmacWindowProfile &profile);
} // namespace layoutdp
#endif
