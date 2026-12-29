#ifndef TRITON_HCU_LAYOUT_TUNING_SERVICE_DEMAND_H
#define TRITON_HCU_LAYOUT_TUNING_SERVICE_DEMAND_H
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticProfile.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <optional>

namespace layoutdp {
// Each rate applies to one CU, in elements/ns, at the shape/dtype of this
// operation. An absent rate selects the explicitly reported VALU scenario.
using OperationRate = llvm::function_ref<std::optional<double>(mlir::Operation *)>;
struct StructuralMmacWindow {
  double calibratedNs = 0.;
  double lowerNs = 0.;
  double upperNs = 0.;
};
using OperationMmacWindow =
    llvm::function_ref<std::optional<StructuralMmacWindow>(mlir::Operation *)>;
// Path endpoints for a verified three-block kernel, leaving the IR unchanged.
struct EarlyReturnResourceCFG {
  mlir::Operation *guard;
  mlir::Block *onTrue;
  mlir::Block *onFalse;
  bool activeArm;
};
std::optional<EarlyReturnResourceCFG> proveEarlyReturnResourceCFG(mlir::ModuleOp module);
llvm::json::Object scoreEarlyReturnResourcePath(
    mlir::ModuleOp module, llvm::StringRef executionContext,
    llvm::ArrayRef<int64_t> grid, const EarlyHardwareProfile &hardware,
    OperationRate rate, OperationMmacWindow mmacWindow, mlir::Block *taken);

llvm::json::Object scoreServiceDemand(
    mlir::ModuleOp module, llvm::StringRef executionContext,
    llvm::ArrayRef<int64_t> grid, const EarlyHardwareProfile &hardware,
    OperationRate rate, OperationMmacWindow mmacWindow = nullptr,
    bool explicitLds = false);
}
#endif
