#ifndef TRITON_HCU_LAYOUT_TUNING_READY_WINDOW_H
#define TRITON_HCU_LAYOUT_TUNING_READY_WINDOW_H
#include "TritonHCUGPUTransforms/LayoutTuningWaveExposure.h"

namespace layoutdp {
llvm::json::Object describeEarlyReadyWindow(
    mlir::ModuleOp module, llvm::StringRef executionContext,
    const EarlyHardwareProfile &hardware,
    llvm::function_ref<std::optional<EarlyWaveService>(mlir::Operation *)> service,
    llvm::function_ref<std::optional<double>(int64_t)> bufferLoadLatency);
}
#endif
