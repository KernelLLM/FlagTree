#ifndef TRITON_HCU_GPU_LAYOUT_PLANNING_H
#define TRITON_HCU_GPU_LAYOUT_PLANNING_H

#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/Error.h"
#include <string>
#include <functional>
#include <memory>
#include <optional>

namespace mlir { class PassManager; }

namespace mlir::triton::gpu {
std::shared_ptr<std::string> observeHcuSharedLayouts(PassManager &pm, std::vector<std::string> origins);
std::string hcuLayoutModuleFingerprint(ModuleOp module);
// Actual public ABI/source-name export, also available before GPU layout conversion.
llvm::Expected<std::string> exportHcuKernelArguments(ModuleOp module);

// Read-only structural catalog. Candidate encodings still require whole-op
// constraint solving and materialization; this function does not pick a winner.
// maxCandidates=0 selects the constrained anchor catalog: natural encodings,
// two reduction granularities, one original MMA-heuristic tie / reduction
// alternative, and proven integer-address-load coalescing. No factor sweep or
// disconnected rank-only injection. Positive caps retain the legacy diagnostic API.
llvm::Expected<std::string> analyzeHcuLayoutModule(ModuleOp module, unsigned maxCandidates = 64,
                                                    bool emitCandidates = true);
// Actual existing physical ownership/origins/ABI, without candidate discovery.
// A nonempty role list projects exactly those operations, retaining full ports.
llvm::Expected<std::string> exportHcuLayoutFacts(ModuleOp module, ArrayRef<std::string> roles = {});
llvm::Expected<std::string> exportHcuLayoutAnchorFacts(ModuleOp module, ArrayRef<std::string> roles,
                                                       ArrayRef<std::string> origins);
// Deterministic, semantics-preserving width-aware preparation on a clone;
// does not rank layouts or duplicate a shared conversion/cast.
llvm::Expected<ModuleOp> prepareHcuLayoutModule(ModuleOp module);
// The compiler continuation already owns its candidate. Keep the same rewrite
// and verified-result contract without cloning that private module again.
llvm::Error prepareHcuLayoutModuleInPlace(ModuleOp module);
// Encoded pointwise snapshots may change topology without re-running a
// pipeline. Only rank-one Blocked ownership and an explicit lane-independent
// operation set are supported; shared/MMA/collectives/inline assembly refuse.
bool supportsHcuPointwiseTopology(ModuleOp module);
llvm::Expected<ModuleOp> retargetHcuPointwiseTopology(ModuleOp module, unsigned numWarps);
// Tag source operations before the normal pipeline, grouping only source-location dot clones.
llvm::Expected<ModuleOp> markHcuLayoutLineage(ModuleOp module);
// Exact SSA CSE with fused ownership origins; no temporary probe reaches codegen.
llvm::Expected<ModuleOp> cseHcuLayoutModule(ModuleOp module);
// Internal fused materialization continuation. Its private input has already
// passed complete-plan verification; the cleaned result is verified again.
llvm::Error cseHcuLayoutModuleInPlace(ModuleOp module);
// Run the official CSE with live SSA probes around its actual replacements.
void addHcuLayoutCSE(PassManager &pm);
// Infer a complete local configuration (and linked SCF constraints) from one
// concrete port. This is type/layout inference, never a performance decision.
llvm::Expected<std::string> inferHcuLayoutConfig(
    ModuleOp module, const std::string &operationId, const std::string &side,
    unsigned index, const std::string &encoding);
// A read-only private clone owns its operation index for the entire session.
// No pointer cache is shared with a mutable/foreign ModuleOp.
using HcuLayoutInference = std::function<llvm::Expected<std::string>(
    const std::string &, const std::string &, unsigned, const std::string &)>;
HcuLayoutInference createHcuLayoutInference(ModuleOp module);
// Finite direction-guided proposals around a validated arriving ownership.
HcuLayoutInference createHcuLayoutGuidance(ModuleOp module);
struct HcuStaticPackingResult {
  ModuleOp module;
  std::string proof;
};
// Pure dead SSA and dead SCF fields only; all memory effects and control
// predicates/bounds are preserved on a private verified clone.
llvm::Expected<HcuStaticPackingResult> canonicalizeHcuObservableState(ModuleOp module);
// Represent equivalent Blocked/Linear encodings consistently, including Slice
// parents. Every actual tensor type must keep its complete ordered LinearLayout
// (zeros and all resource dimensions included). Unsupported rewrites fall back
// to an unchanged private clone; the result is verified before returning.
llvm::Expected<HcuStaticPackingResult> canonicalizeHcuPhysicalEncodings(ModuleOp module);
// Private structural variants: field/chains operate on TTIR; use-ownership
// and scalar-views on a verified planning TTGIR. No argument noalias assumptions.
llvm::Expected<HcuStaticPackingResult> packHcuStaticFields(
    ModuleOp module, const std::string &mode);
// Only relaxed shared integer additions admit the atomic ownership protocol.
// Address/increment/mask/return are inseparable, including when the return
// computes a scatter address. Inference and materialization share this gate.
bool supportsHcuAtomicLayout(Operation *op);

// Lowering restrictions beyond MLIR layout legality. Shared by local inference,
// complete-plan validation and the final TTGIR continuation. These checks do
// not replace instruction/type verification or prove successful LLVM codegen.
llvm::Error checkHcuLayoutConfig(Operation *op, ArrayRef<Attribute> operands,
                               ArrayRef<Attribute> results);
llvm::Error checkHcuLayoutCapabilities(ModuleOp module);
// These checks apply only to private clones. Discard all temporary contracts
// before publishing the verified TTGIR.
void freezeHcuLayoutPorts(Operation *op);
// On an already materialized private graph, expose direct, single-use dot
// supplies. The ordinary RDD pass remains responsible for all other edges.
unsigned projectHcuDotSupplies(ModuleOp module,
                              std::optional<ArrayRef<unsigned>> selected = std::nullopt);
llvm::Error checkFrozenHcuLayoutPorts(Operation *root);
std::shared_ptr<std::string> traceFrozenHcuLayouts(PassManager &pm);
// After LLVM dialect conversion, remove only ABI round trips whose intervening
// tensor layout cast preserves every ordered physical resource slot.
unsigned reconcileHcuLayoutCasts(ModuleOp module);

// Materialize an explicitly complete assignment on a private clone. No legacy
// conflict resolution, rematerialization cost model, or candidate execution.
llvm::Expected<ModuleOp> materializeHcuLayoutModule(ModuleOp module, const std::string &planJSON);
// Cache syntax/topology checks only within an owned immutable planning clone.
// Complete assignments, SCF links, hard boundaries and result IR are still
// checked independently for every plan. The returned module also receives
// provenance-preserving CSE, without cloning the just-materialized module.
using HcuLayoutMaterialization = std::function<llvm::Expected<ModuleOp>(const std::string &)>;
HcuLayoutMaterialization createHcuLayoutMaterialization(ModuleOp module);
struct HcuLayoutSession {
  HcuLayoutInference infer;
  HcuLayoutInference guide;
  HcuLayoutMaterialization materialize;
  std::function<llvm::Expected<std::string>(unsigned, bool)> catalog;
  std::function<unsigned(const std::string &)> intern;
  std::function<llvm::Expected<std::string>(const std::string &, const std::string &, unsigned, unsigned)> inferById;
  std::string token;
};
HcuLayoutSession createHcuLayoutSession(ModuleOp module);
} // namespace mlir::triton::gpu

#endif
