#ifndef TRITON_HCU_LAYOUT_TUNING_ANALYTIC_SCORE_H
#define TRITON_HCU_LAYOUT_TUNING_ANALYTIC_SCORE_H
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include <memory>
namespace layoutdp {
struct EarlyMmacOptions;
// Validate an immutable service profile once for a batch of early candidates.
class EarlyLayoutScorer {
public:
  EarlyLayoutScorer(llvm::StringRef serviceProfile, bool allowAssumptions);
  ~EarlyLayoutScorer();
  bool serviceDemandEnabled() const;
  llvm::json::Object serviceDemand(mlir::ModuleOp module,
      llvm::StringRef executionContext, llvm::StringRef declaredStage,
      llvm::ArrayRef<int64_t> grid,
      const EarlyMmacOptions *matrixOptions = nullptr) const;
  llvm::json::Object serviceDemand(mlir::ModuleOp module,
      llvm::StringRef executionContext, llvm::StringRef declaredStage,
      llvm::ArrayRef<int64_t> grid, const EarlyMmacOptions *matrixOptions,
      bool explicitLds) const;
  llvm::json::Object earlyReturnResourcePaths(mlir::ModuleOp module,
      llvm::StringRef executionContext, llvm::StringRef declaredStage,
      llvm::ArrayRef<int64_t> grid) const;
  llvm::json::Object score(mlir::ModuleOp module,
      llvm::StringRef executionContext, llvm::StringRef declaredStage,
      llvm::ArrayRef<int64_t> grid, bool includeTrace = false,
      unsigned taskBudget = 1000000, uint64_t ownershipPointBudget = 1048576,
      const EarlyMmacOptions *matrixOptions = nullptr,
      bool collectPriceKeys = false, double calendarLimit = 0.) const;

  // An optional trace of service ownership within inspected CTA templates.
  llvm::json::Object score(mlir::ModuleOp module,
      llvm::StringRef executionContext, llvm::StringRef declaredStage,
      llvm::ArrayRef<int64_t> grid, bool includeTrace, unsigned taskBudget,
      uint64_t ownershipPointBudget, const EarlyMmacOptions *matrixOptions,
      bool collectPriceKeys, double calendarLimit, unsigned bindingBudget) const;

private:
  llvm::json::Object serviceDemandImpl(mlir::ModuleOp module,
      llvm::StringRef executionContext, llvm::StringRef declaredStage,
      llvm::ArrayRef<int64_t> grid, const EarlyMmacOptions *matrixOptions,
      bool explicitLds, mlir::Block *taken) const;
  struct Impl;
  std::unique_ptr<const Impl> impl;
};

// Whole-grid, per-wave semantic/resource schedule on the unchanged early IR.
// Bounded for-loops need uniform-control proof and explicit control prices.
// Other control regions and nonlocal collectives remain unsupported.
// Every non-view operation needs an explicitly typed semantic service entry;
// there is no generic arithmetic price or learned-model fallback.
llvm::json::Object scoreEarlyLayout(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::StringRef serviceProfile, llvm::ArrayRef<int64_t> grid,
    bool allowAssumptions = false, bool includeTrace = false,
    unsigned taskBudget = 1000000, uint64_t ownershipPointBudget = 1048576,
    const EarlyMmacOptions *matrixOptions = nullptr,
    bool collectPriceKeys = false, double calendarLimit = 0.);

// Price the proved operand-copy fragment for a single CTA with inputs ready.
llvm::json::Object scoreMmacOperandStaging(
    const llvm::json::Object &matrix, const llvm::json::Object &execution,
    llvm::StringRef serviceProfile, bool allowAssumptions);
// Price same-block retained and just-in-time operand scenarios with ready
// producers, calibrated LDS service, and the projected live-word effects.
llvm::json::Object scoreCrossDotOperandSupply(
    const llvm::json::Object &matrix, llvm::StringRef serviceProfile,
    bool allowAssumptions);
} // namespace layoutdp
#endif
