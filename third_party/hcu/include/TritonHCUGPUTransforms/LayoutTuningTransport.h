// Opt-in transport closure: existing explicit transfers plus implicit LDS
// layout conversions. Same four columns, explicit semantic binding, no prices.
#ifndef TRITON_HCU_LAYOUT_TUNING_TRANSPORT_H
#define TRITON_HCU_LAYOUT_TUNING_TRANSPORT_H
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/JSON.h"
#include <optional>
namespace layoutdp {
class LayoutExecutionContext;
llvm::json::Object layoutTransportFrequency(
    mlir::Operation *op, const LayoutExecutionContext &context);
// Existing strict uniform visit proof: exact loop/branch path and signed induction range.
std::optional<int64_t> exactLayoutUniformVisits(
    mlir::Operation *op, const LayoutExecutionContext &context, mlir::Operation *entry);
// Diagnostic visit bounds for the typed inventory in this same module.
llvm::json::Object typedDotVisitInventory(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::StringRef executionContext, const llvm::json::Object &matrix);
llvm::json::Object addLayoutConversionTransport(
    mlir::ModuleOp module, llvm::json::Object explicitTransport,
    llvm::StringRef executionContext);
}
#endif
