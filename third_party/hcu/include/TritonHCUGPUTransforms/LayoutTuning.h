#ifndef TRITON_HCU_LAYOUT_TUNING_H
#define TRITON_HCU_LAYOUT_TUNING_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "TritonHCUGPUTransforms/LayoutTuningProjection.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include <string>
#include <vector>

namespace layoutdp {
struct LayoutTuningOptions {
  std::string scorer = "program-cost"; // program-cost | model | early-analytic
  std::string analyticProfile, fixedProgramSHA256;
  std::vector<int64_t> analyticGrid;
  bool analyticAllowAssumptions = false;
  bool analyticProjectLayouts = false;
  bool structuralBeamOnly = false;
  LayoutAddressOptions analyticAddressOptions;
  std::optional<EarlyMmacOptions> structuralMmacOptions;
  std::string mode = "analyze"; // analyze | replay | search | enumerate | probe (read-only, unranked)
  std::string algorithm = "beam"; // local | beam | dp (local projection + full rerank)
  std::string pricePath, dumpPath, tracePath;
  std::string workloadContext;
  unsigned numStages = 0; // Explicit launch metadata; zero means unavailable for typed scoring.
  LayoutProjectionConfig projection;
  // Read-only feature experiment. Never changes the compiled module or uses
  // existing weights with a different feature representation.
  bool semanticFeatures = false;
  bool extendedAccessFeatures = false;
  // All three required together. Off by default; never auto-installed.
  std::string jointModelPath, jointModelSHA256, jointPolicy;
  unsigned maxTrials = 64, maxCandidates = 12, beamWidth = 3;
  std::string candidatePolicy = "legacy"; // legacy | balanced | balanced-coherent (model beam) | cost-diverse
  unsigned candidatePool = 128;
  // In replay mode, deterministically regenerate the unranked probe sequence
  // from the compiler input and commit this exact trial.  Zero is the seed.
  unsigned replayTrial = 0;
  unsigned dpVariables = 3, dpStates = 4096;
  unsigned oracleSptCap = 1;
};
mlir::LogicalResult tuneLayouts(mlir::ModuleOp mod,
                                const LayoutTuningOptions &options,
                                std::string *reportJSON = nullptr);
} // namespace layoutdp
#endif
