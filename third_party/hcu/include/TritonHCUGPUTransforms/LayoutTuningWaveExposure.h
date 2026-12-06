#ifndef TRITON_HCU_LAYOUT_TUNING_WAVE_EXPOSURE_H
#define TRITON_HCU_LAYOUT_TUNING_WAVE_EXPOSURE_H

#include "TritonHCUGPUTransforms/LayoutTuningAnalyticProfile.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <optional>

namespace layoutdp {
struct EarlyWaveService {
  double latencyNs, ratePerCU;
  bool partitioned;
};

void applyEarlyWaveExposure(
    llvm::json::Object &score, mlir::ModuleOp module, llvm::StringRef context,
    llvm::ArrayRef<int64_t> grid, const EarlyHardwareProfile &hardware,
    int64_t partitions, double gridTurnoverNs,
    llvm::function_ref<std::optional<EarlyWaveService>(mlir::Operation *)> service,
    llvm::function_ref<std::optional<double>(int64_t)> firstBufferLoadNs);
}
#endif
