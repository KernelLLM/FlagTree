#include "TritonHCUGPUTransforms/Passes.h"
#include "TritonHCUGPUTransforms/LayoutTuning.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include <cstdlib>
#include <limits>

namespace mlir {
#define GEN_PASS_DEF_TRITONHCUGPULAYOUTTUNING
#define GEN_PASS_DEF_TRITONHCUGPULAYOUTMODELTUNING
#define GEN_PASS_DEF_TRITONHCUGPULAYOUTPROGRAMCOSTTUNING
#include "TritonHCUGPUTransforms/Passes.h.inc"
namespace {
bool runLayoutConfiguration(ModuleOp module, layoutdp::LayoutTuningOptions config) {
    auto env = [](const char *name, std::string &value) {
      if (const char *s = std::getenv(name)) value = s;
    };
    env("FLAGTREE_LAYOUT_TUNING_MODE", config.mode);
    env("FLAGTREE_LAYOUT_TUNING_CANDIDATE_POLICY", config.candidatePolicy);
    env("FLAGTREE_LAYOUT_TUNING_ALGORITHM", config.algorithm);
    env("FLAGTREE_LAYOUT_TUNING_PRICE", config.pricePath);
    env("FLAGTREE_LAYOUT_TUNING_JOINT_MODEL", config.jointModelPath);
    env("FLAGTREE_LAYOUT_TUNING_JOINT_MODEL_SHA256", config.jointModelSHA256);
    env("FLAGTREE_LAYOUT_TUNING_JOINT_POLICY", config.jointPolicy);
    env("FLAGTREE_LAYOUT_TUNING_DUMP", config.dumpPath);
    env("FLAGTREE_LAYOUT_TUNING_TRACE", config.tracePath);
    if (const char *s = std::getenv("FLAGTREE_LAYOUT_TUNING_SEMANTIC_FEATURES")) {
      if (std::string(s) != "0" && std::string(s) != "1") {
        module.emitError("semantic features must be 0 or 1");
        return false;
      }
      config.semanticFeatures = std::string(s) == "1";
    }
    if (const char *s = std::getenv("FLAGTREE_LAYOUT_TUNING_EXTENDED_ACCESS")) {
      if (std::string(s) != "0" && std::string(s) != "1") {
        module.emitError("extended access features must be 0 or 1");
        return false;
      }
      config.extendedAccessFeatures = std::string(s) == "1";
    }
    auto budget = [&](const char *name, unsigned &value) {
      const char *s = std::getenv(name);
      if (!s) return true;
      char *end = nullptr;
      unsigned long n = std::strtoul(s, &end, 10);
      if (!*s || *s == '-' || *end || n > std::numeric_limits<unsigned>::max()) {
        module.emitError("invalid layout tuning budget: ") << name;
        return false;
      }
      value = n;
      return true;
    };
    return budget("FLAGTREE_LAYOUT_TUNING_TRIALS", config.maxTrials) &&
        budget("FLAGTREE_LAYOUT_TUNING_CANDIDATES", config.maxCandidates) &&
        budget("FLAGTREE_LAYOUT_TUNING_CANDIDATE_POOL", config.candidatePool) &&
        budget("FLAGTREE_LAYOUT_TUNING_BEAM", config.beamWidth) &&
        budget("FLAGTREE_LAYOUT_TUNING_REPLAY_TRIAL", config.replayTrial) &&
        budget("FLAGTREE_LAYOUT_TUNING_DP_VARIABLES", config.dpVariables) &&
        budget("FLAGTREE_LAYOUT_TUNING_DP_STATES", config.dpStates) &&
        budget("FLAGTREE_LAYOUT_TUNING_ORACLE_SPT_CAP", config.oracleSptCap) &&
        succeeded(layoutdp::tuneLayouts(module, config));
}

struct LayoutTuningPass : impl::TritonHCUGPULayoutTuningBase<LayoutTuningPass> {
  using Base::Base;
  void runOnOperation() override {
    layoutdp::LayoutTuningOptions config;
    config.scorer = "program-cost";
    config.workloadContext = workloadContext;
    config.numStages = numStages;
    config.mode = mode;
    config.algorithm = algorithm;
    config.dpVariables = dpVariables;
    config.dpStates = dpStates;
    config.oracleSptCap = oracleSptCap;
    config.dumpPath = dumpPath;
    config.tracePath = tracePath;
    config.maxTrials = maxTrials;
    config.maxCandidates = maxCandidates;
    config.beamWidth = beamWidth;
    config.pricePath = pricePath;
    config.jointModelPath = jointModelPath;
    config.jointModelSHA256 = jointModelSHA256;
    config.jointPolicy = jointPolicy;
    if (!runLayoutConfiguration(getOperation(), std::move(config))) signalPassFailure();
  }
};
struct LayoutProgramCostTuningPass : impl::TritonHCUGPULayoutProgramCostTuningBase<LayoutProgramCostTuningPass> {
  using Base::Base;
  void runOnOperation() override {
    layoutdp::LayoutTuningOptions config;
    config.scorer = "program-cost";
    config.workloadContext = workloadContext;
    config.numStages = numStages;
    config.mode = mode;
    config.algorithm = algorithm;
    config.dpVariables = dpVariables;
    config.dpStates = dpStates;
    config.oracleSptCap = oracleSptCap;
    config.dumpPath = dumpPath;
    config.tracePath = tracePath;
    config.maxTrials = maxTrials;
    config.maxCandidates = maxCandidates;
    config.beamWidth = beamWidth;
    config.pricePath = pricePath;
    if (!runLayoutConfiguration(getOperation(), std::move(config))) signalPassFailure();
  }
};
struct LayoutModelTuningPass : impl::TritonHCUGPULayoutModelTuningBase<LayoutModelTuningPass> {
  using Base::Base;
  void runOnOperation() override {
    layoutdp::LayoutTuningOptions config;
    config.scorer = "model";
    config.projection.arch = projectionArch;
    config.projection.executionContext = executionContext;
    config.projection.matrixInstructionSize = projectionMatrixInstructionSize;
    config.projection.kPack = projectionKPack;
    config.projection.mmacLayoutForce = projectionMmacLayoutForce;
    config.workloadContext = workloadContext;
    config.numStages = numStages;
    config.mode = mode;
    config.algorithm = algorithm;
    config.dpVariables = dpVariables;
    config.dpStates = dpStates;
    config.oracleSptCap = oracleSptCap;
    config.dumpPath = dumpPath;
    config.tracePath = tracePath;
    config.maxTrials = maxTrials;
    config.maxCandidates = maxCandidates;
    config.beamWidth = beamWidth;
    config.jointModelPath = jointModelPath;
    config.jointModelSHA256 = jointModelSHA256;
    config.jointPolicy = jointPolicy;
    if (!runLayoutConfiguration(getOperation(), std::move(config))) signalPassFailure();
  }
};

} // namespace
} // namespace mlir
