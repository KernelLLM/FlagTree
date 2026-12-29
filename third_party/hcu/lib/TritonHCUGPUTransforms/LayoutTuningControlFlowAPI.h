#ifndef HCU_LAYOUT_TUNING_CONTROL_FLOW_API_H
#define HCU_LAYOUT_TUNING_CONTROL_FLOW_API_H
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"

namespace layoutdp {
// Called only when the old execution expansion rejects a loop. Returns the
// same bounded facts and abstention as branch analysis, without overriding
// previously valid loop scheduling paths.
EarlyControlFlowAnalysis diagnoseEarlyLoopControl(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid, int64_t total);
}
#endif
