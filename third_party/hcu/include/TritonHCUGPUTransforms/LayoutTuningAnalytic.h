#ifndef TRITON_HCU_LAYOUT_TUNING_ANALYTIC_H
#define TRITON_HCU_LAYOUT_TUNING_ANALYTIC_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/JSON.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <array>
#include <optional>
#include <utility>
#include <vector>

namespace layoutdp {
class LayoutExecutionContext;
// Encodings whose register/lane/wave ownership can be read as a LinearLayout.
bool hasEarlyDistributedOwnership(mlir::RankedTensorType type);
// An explicitly recognized register-only HCU pointwise implementation.
// The suffix identifies a typed service profile entry for that implementation.
llvm::StringRef earlyPointwiseServiceVariant(mlir::Operation *op);
using EarlyMemoryVectorCaps = llvm::DenseMap<mlir::Operation *, unsigned>;
EarlyMemoryVectorCaps getEarlyMemoryVectorCaps(mlir::ModuleOp module);
llvm::json::Array inspectEarlyLoopBufferAddresses(mlir::ModuleOp module,
                                                  const EarlyMemoryVectorCaps &vectorCaps);
enum class UniformLoadGuard {
  Unknown, Active, Inactive, ActiveWithSignedPrefix, InactiveWithSignedPrefix
};

inline bool isActiveLoadGuard(UniformLoadGuard guard) {
  return guard == UniformLoadGuard::Active ||
         guard == UniformLoadGuard::ActiveWithSignedPrefix;
}

inline bool includesSignedPrefix(UniformLoadGuard guard) {
  return guard == UniformLoadGuard::ActiveWithSignedPrefix ||
         guard == UniformLoadGuard::InactiveWithSignedPrefix;
}
struct BufferRowActivity {
  unsigned activeRowsPer64;
  bool spread;
  bool enabled(unsigned row) const {
    if (!activeRowsPer64)
      return false;
    return spread ? row % (64 / activeRowsPer64) == 0 : row % 64 < activeRowsPer64;
  }
};
struct BufferPredicateActivity {
  unsigned groupLanes;
  unsigned activeGroups;
};
// Candidate-independent provenance and a physical packet projection of
// statically known or hypothetical mask activity. The projection does not
// presume address coalescing or examine runtime tensor data.
bool hasEarlyDataDependency(mlir::Value value);
struct EarlyMaskActivity {
  static constexpr unsigned scenarioCount = 5;
  struct Work {
    uint64_t elements = 0;
    uint64_t requestElements = 0;
    uint64_t nonemptyWavePackets = 0;
  };
  std::array<Work, scenarioCount> scenarios;
  uint64_t knownActiveElements = 0;
  uint64_t possibleElements = 0;
  uint64_t unmaskedWavePackets = 0;
};
std::optional<EarlyMaskActivity> estimateEarlyMaskActivity(
    mlir::RankedTensorType type, mlir::Value mask, const LayoutExecutionContext &context,
    unsigned vectorCap, bool canonicalReplicas, bool compactLoadRegisters = false);
struct EarlyLayoutScenario {
  bool reportWaveStride = false;
  bool programControlFlow = false;
  std::optional<std::array<int64_t, 3>> programId;
  llvm::DenseMap<mlir::Value, llvm::APInt> loopInductions;
  llvm::DenseMap<mlir::Operation *, int64_t> loopIterations;
};
// A cache belongs to one unchanged module, bound execution context and
// predicate profile. Across-CTA entries depend only on this bound context.
// Loop-independent access rows belong to the current program ID.
struct EarlyAccessCache {
  struct GroupProjection {
    mlir::Value source;
    bool sceneIndependent;
  };
  struct GroupSelection {
    mlir::Value source;
    std::optional<unsigned> activeGroups;
  };
  llvm::DenseMap<mlir::Value, bool> scalarAlwaysActive;
  llvm::DenseMap<mlir::Operation *, GroupProjection> groupProjections;
  llvm::DenseMap<mlir::Operation *, GroupSelection> groupSelections;
  llvm::DenseMap<mlir::Operation *, bool> loopIndependentAccesses;
  llvm::DenseMap<mlir::Operation *, llvm::json::Object> loopIndependentRows;
  std::optional<std::array<int64_t, 3>> currentProgramId;
  // The exact address, vector-width, and packet proofs still run. Omit
  // segment accounting that is consumed only by the service calendar.
  bool priceKeysOnly = false;
  // Bound fresh physical ownership enumeration across all CTA scenes. Cache
  // hits use an already materialized result and do not consume this budget.
  std::optional<uint64_t> remainingOwnershipPoints;
  bool ownershipBudgetExhausted = false;
};
bool readEarlyLayoutScenario(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    llvm::StringRef executionContext, llvm::StringRef scenarioJSON,
    EarlyLayoutScenario &scenario, std::string &reason);
struct EarlyStaticLoopGroups {
  std::vector<unsigned> groupOfCTA;
  std::vector<unsigned> groupSizes;
};
// A class shares all absolute bounds and steps, including induction origins.
// The proof uses only bound launch scalars and integer SSA, across the exact grid.
std::optional<EarlyStaticLoopGroups> groupEarlyStaticLoops(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid, int64_t total);
struct EarlyControlFlowAnalysis {
  bool applicable = false;
  std::optional<EarlyStaticLoopGroups> groups;
  llvm::json::Object evidence;
};
// Exact launch-order control classes, or conservative per-operation visit
// intervals. No runtime load value or branch probability is assumed.
EarlyControlFlowAnalysis analyzeEarlyControlFlow(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid, int64_t total);
llvm::json::Object analyzeEarlyExecutionGraph(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    const llvm::DenseMap<mlir::Value, unsigned> &valueIds,
    const EarlyLayoutScenario &scenario, bool exportDiagnosticEdges = true);
llvm::json::Object analyzeEarlyResources(
    mlir::ModuleOp module,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    const llvm::DenseMap<mlir::Value, unsigned> &valueIds,
    const llvm::json::Array &communications, const llvm::json::Array &reductions,
    bool exportLiveSets = true, bool includeSharedAndAddressDetails = true);
// Reuse SSA register liveness for another verified distributed encoding.
// Shared allocation and machine register assignment are outside this query.
llvm::json::Object analyzeEncodedRegisterResources(
    mlir::ModuleOp module, llvm::function_ref<bool(mlir::RankedTensorType)> additionalEncoding,
    bool exportLiveSets = false);
struct EarlyLdsPointer {
  mlir::Value allocation;
  mlir::Value indices;
  int64_t words;
};
// Plain rank-one I32 LDS allocation and a directly derived TLE pointer view.
bool isEarlyLdsAllocation(mlir::Operation *op);
std::optional<EarlyLdsPointer> describeEarlyLdsPointer(mlir::Value pointer);
bool hasEarlyLdsStoreContract(mlir::Operation *op);
bool hasEarlyLdsAtomicContract(mlir::Operation *op);
llvm::json::Array analyzeEarlyAccess(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    unsigned segmentBytes, uint64_t pointBudget, unsigned maxLaneAccessBytes,
    const EarlyLayoutScenario &scenario, bool canonicalStores = false,
    const EarlyMemoryVectorCaps *vectorCaps = nullptr, bool scalarMemory = false,
    bool symbolicLoads = false,
    UniformLoadGuard guard = UniformLoadGuard::Unknown,
    bool exportThreadWork = true,
    bool validUniformBufferTranslation = false,
    const BufferRowActivity *rowActivity = nullptr,
    const BufferPredicateActivity *predicateActivity = nullptr,
    EarlyAccessCache *accessCache = nullptr);
// Internal option-aware scoring entry; legacy symbol keeps its defaults.
llvm::json::Array analyzeEarlyAccessWithOptions(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    unsigned segmentBytes, uint64_t pointBudget, unsigned maxLaneAccessBytes,
    const EarlyLayoutScenario &scenario, bool canonicalStores,
    const EarlyMemoryVectorCaps *vectorCaps, bool scalarMemory,
    bool symbolicLoads,
    UniformLoadGuard guard,
    bool exportThreadWork,
    bool validUniformBufferTranslation,
    const BufferRowActivity *rowActivity,
    const BufferPredicateActivity *predicateActivity,
    EarlyAccessCache *accessCache, bool literalTrueScalarMask);
// Explicit, read-only single-operation geometry diagnostic, independent of the
// full ownership graph and price walk. Operation IDs are preorder IDs in this
// unchanged module. A direct-entry-byte mode allows only the tautological
// one-byte alignment for an unannotated direct buffer-load source pointer.
llvm::json::Object analyzeEarlyMemoryObligation(
    mlir::ModuleOp module, llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::StringRef scenarioJSON, unsigned operationID, unsigned segmentBytes,
    unsigned maxLaneAccessBytes, llvm::StringRef relativeAlignmentMode,
    bool enforceAxisVectorCaps, bool exportThreadWork, uint64_t pointBudget);
// Proves that every CTA has the same per-wave batch/segment counts. Addresses
// themselves are translated and must not be exported as if they were equal.
bool proveEarlyGridMemoryGeometry(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid, unsigned segmentBytes,
    unsigned maxLaneAccessBytes, bool scalarMemory = false,
    const llvm::DenseSet<mlir::Operation *> *executed = nullptr,
    bool validUniformBufferTranslation = false);
// Proves that an unmasked direct buffer store has a fixed affine CTA shift
// for all loop iterations. The shift cancels when comparing two instances
// of this same store within one CTA.
bool proveEarlyAffineBufferStore(mlir::Operation *op, const LayoutExecutionContext &context);
// A segment-aligned affine translation of the complete address span. The
// interval is relative to the allocation root at program ID (0, 0, 0).
struct EarlyAffineBufferRead {
  unsigned argument;
  std::array<int64_t, 3> byteStride;
  int64_t firstByte, endByte;
  bool writeIsolationProved = false;
};
// AddressDiagnostics exposes already-proved address/mask/range facts even
// when write-storage isolation is absent. Existing pricing callers keep
// the default mandatory read/write isolation.
enum class EarlyAffineReadScope { IsolatedService, AddressDiagnostics };
llvm::DenseMap<mlir::Operation *, EarlyAffineBufferRead> proveEarlyAffineBufferReads(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    unsigned segmentBytes, const llvm::DenseSet<mlir::Operation *> *executed = nullptr,
    EarlyAffineReadScope scope = EarlyAffineReadScope::IsolatedService);
// Returns ordinary buffer reads whose complete active address set is the
// same for all CTAs and whose storage is separate from every executed write.
llvm::DenseSet<mlir::Operation *> proveEarlyInvariantGridBufferReads(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid, unsigned segmentBytes,
    const llvm::DenseSet<mlir::Operation *> &executed);
// Returns zero for unproven geometry, or the number of distinct x-residue
// classes whose per-wave memory geometry is invariant under translation.
unsigned proveEarlyPeriodicGridMemoryGeometry(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid, unsigned segmentBytes,
    unsigned maxLaneAccessBytes, bool scalarMemory = false,
    UniformLoadGuard guard = UniformLoadGuard::Unknown,
    const llvm::DenseSet<mlir::Operation *> *executed = nullptr,
    bool validUniformBufferTranslation = false);
struct EarlyDivRemBounds {
  std::pair<int64_t, int64_t> numerator;
  std::pair<int64_t, int64_t> divisor;
};
// Conservative signed intervals over all CTAs and logical tensor coordinates
// of a launch. Unknown data and unsupported operations have no proof.
llvm::DenseMap<mlir::Operation *, EarlyDivRemBounds> inferEarlyDivRemBounds(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid);
struct EarlyCFGProof {
  llvm::DenseMap<mlir::Operation *, mlir::Block *> successors;
  mlir::Operation *scalarLoadBranch = nullptr;
};
// Forward function edges with a common destination for every bound CTA.
// An explicit diagnostic scenario may additionally select a single scalar
// load's sign. Both possible destinations then need to be supported.
EarlyCFGProof proveEarlyUniformCFGEdges(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    std::optional<bool> scalarLoadNonnegative = std::nullopt);
// Read-only semantic graph and ownership map of the current early module.
// This API neither runs passes nor computes a performance score.
// inputAlreadyVerified requires a verifier pass on this same unchanged module.
llvm::json::Object analyzeEarlyLayout(
    mlir::ModuleOp module, llvm::StringRef executionContext,
    llvm::StringRef declaredStage, uint64_t ownershipPointBudget = 1048576,
    unsigned segmentBytes = 0, unsigned maxLaneAccessBytes = 0,
    llvm::StringRef scenarioJSON = "", bool exportOwnershipSlots = true,
    const EarlyMemoryVectorCaps *vectorCaps = nullptr, bool scalarMemory = false,
    bool symbolicLoads = false,
    UniformLoadGuard guard = UniformLoadGuard::Unknown,
    bool inputAlreadyVerified = false,
    bool validUniformBufferTranslation = false,
    const BufferRowActivity *rowActivity = nullptr,
    const BufferPredicateActivity *predicateActivity = nullptr);
// Internal option-aware scoring entry; legacy symbol keeps its defaults.
llvm::json::Object analyzeEarlyLayoutWithOptions(
    mlir::ModuleOp module, llvm::StringRef executionContext,
    llvm::StringRef declaredStage, uint64_t ownershipPointBudget,
    unsigned segmentBytes, unsigned maxLaneAccessBytes,
    llvm::StringRef scenarioJSON, bool exportOwnershipSlots,
    const EarlyMemoryVectorCaps *vectorCaps, bool scalarMemory,
    bool symbolicLoads,
    UniformLoadGuard guard,
    bool inputAlreadyVerified,
    bool validUniformBufferTranslation,
    const BufferRowActivity *rowActivity,
    const BufferPredicateActivity *predicateActivity, bool literalTrueScalarMask);

// Geometry of a fixed MMAC encoding in TTGIR, before LLVM conversion.
// Unencoded dots require a separate matrix-layout selection contract.
llvm::json::Object inspectEncodedMmac(mlir::ModuleOp module);
// Default shared-memory convert_layout geometry, with no hardware prices.
llvm::json::Object describeOptimizedLayoutExchange(
    mlir::RankedTensorType source, mlir::RankedTensorType destination);
struct EarlyMmacOptions {
  int kPack = 1;
  int nonKDim = 0;
  int layoutForce = -1;
  int pipelineStages = 0;
  bool synchronousStream = false;
  bool registerPressure = false;
};
llvm::json::Object planEarlyMmac(mlir::ModuleOp module,
                                llvm::StringRef declaredStage,
                                EarlyMmacOptions options,
                                mlir::RankedTensorType *singleResultType = nullptr);
llvm::json::Object inspectEarlyMmacRecurrence(mlir::ModuleOp module,
                                             llvm::StringRef executionContext,
                                             llvm::StringRef declaredStage,
                                             EarlyMmacOptions options);
llvm::json::Object selectEarlyMmacOperandPlacement(
    mlir::ModuleOp module, llvm::StringRef declaredStage,
    EarlyMmacOptions options);
llvm::json::Object applyEarlyMmacOperandPlacement(
    mlir::ModuleOp module, const llvm::json::Object &selection);
// Compose a matrix report with bounded execution on the same unchanged
// module. The result describes one CTA's work and operand dependencies.
llvm::json::Object summarizeMmacExecution(
    mlir::ModuleOp module, const llvm::json::Object &matrixReport,
    const llvm::json::Object &expanded, bool encoded);
}
#endif
