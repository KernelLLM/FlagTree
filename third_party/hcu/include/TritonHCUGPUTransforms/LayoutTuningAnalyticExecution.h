#ifndef TRITON_HCU_LAYOUT_TUNING_ANALYTIC_EXECUTION_H
#define TRITON_HCU_LAYOUT_TUNING_ANALYTIC_EXECUTION_H
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include <vector>

namespace layoutdp {
struct EarlyExecutionInstance {
  int64_t operation;
  llvm::StringRef name;
  int64_t scene;
  bool memoryEffectNone;
  bool inLoop;
  llvm::SmallVector<int64_t, 4> dependencies;
};

// Expand only known structured control, on the unchanged early module. Each
// instance retains the exact scene used for branch/access evaluation. Unknown
// control or finite analysis budget exhaustion rejects the whole expansion.
// inputAlreadyVerified requires a verifier pass on this same unchanged module.
// Native scoring can receive task records directly. The returned analysis
// owns the operation names used by the records and must outlive them.
llvm::json::Object expandEarlyLayoutExecution(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> programId = {}, unsigned instanceBudget = 100000,
    uint64_t ownershipPointBudget = 1048576, unsigned segmentBytes = 0,
    unsigned maxLaneAccessBytes = 0, bool includeControlEvents = false,
    bool exportOwnershipSlots = true,
    const EarlyMemoryVectorCaps *vectorCaps = nullptr, bool scalarMemory = false,
    bool symbolicLoads = false,
    UniformLoadGuard guard = UniformLoadGuard::Unknown,
    bool inputAlreadyVerified = false,
    std::optional<bool> scalarLoadNonnegative = std::nullopt,
    bool validUniformBufferTranslation = false,
    const BufferRowActivity *rowActivity = nullptr,
    std::vector<EarlyExecutionInstance> *nativeTasks = nullptr,
    bool refineGlobalMemoryOrder = false,
    const BufferPredicateActivity *predicateActivity = nullptr);
// Opt-in branch-aware execution. The ordinary entry point retains its ABI.
llvm::json::Object expandEarlyLayoutExecutionWithControl(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> programId, unsigned instanceBudget,
    uint64_t ownershipPointBudget, unsigned segmentBytes,
    unsigned maxLaneAccessBytes, bool includeControlEvents,
    bool exportOwnershipSlots,
    const EarlyMemoryVectorCaps *vectorCaps, bool scalarMemory,
    bool symbolicLoads,
    UniformLoadGuard guard,
    bool inputAlreadyVerified,
    std::optional<bool> scalarLoadNonnegative,
    bool validUniformBufferTranslation,
    const BufferRowActivity *rowActivity,
    std::vector<EarlyExecutionInstance> *nativeTasks,
    bool refineGlobalMemoryOrder,
    const BufferPredicateActivity *predicateActivity);
// Internal option-aware scoring entry; legacy symbol keeps its defaults.
llvm::json::Object expandEarlyLayoutExecutionWithOptions(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> programId, unsigned instanceBudget,
    uint64_t ownershipPointBudget, unsigned segmentBytes,
    unsigned maxLaneAccessBytes, bool includeControlEvents,
    bool exportOwnershipSlots,
    const EarlyMemoryVectorCaps *vectorCaps, bool scalarMemory,
    bool symbolicLoads,
    UniformLoadGuard guard,
    bool inputAlreadyVerified,
    std::optional<bool> scalarLoadNonnegative,
    bool validUniformBufferTranslation,
    const BufferRowActivity *rowActivity,
    std::vector<EarlyExecutionInstance> *nativeTasks,
    bool refineGlobalMemoryOrder,
    const BufferPredicateActivity *predicateActivity, bool programControlFlow, bool literalTrueScalarMask);
} // namespace layoutdp
#endif
