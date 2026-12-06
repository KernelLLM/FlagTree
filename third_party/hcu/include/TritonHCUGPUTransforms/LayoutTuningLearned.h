// Stage-bound learned scorer. Never evaluates or falls back to ProgramCost.
#ifndef TRITON_HCU_LAYOUT_TUNING_LEARNED_H
#define TRITON_HCU_LAYOUT_TUNING_LEARNED_H

#include "llvm/Support/JSON.h"
#include <memory>
#include <string>
#include <vector>

namespace layoutdp {
inline constexpr const char *layoutLearnedPolicy = "generic-current-layout-v114";
inline constexpr const char *layoutMemoryConditionedSchema =
    "generic-current-layout-v114-memory-conditioned-v1";
// A distinct schema prevents older runtimes from silently scoring only the
// linear base when an artifact requires an additive tree correction.
inline constexpr const char *layoutDefaultTreeSchema =
    "generic-current-layout-v114-default-tree-v1";
struct LayoutLearnedModel {
  struct Interaction {
    unsigned left, right;
    double center, scale, coefficient, lower, upper;
    std::string name;
  };
  std::string id, target;
  std::vector<std::string> features;
  std::vector<double> center, scale, coefficients, lower, upper;
  std::vector<Interaction> interactions;
  struct TreeNode {
    unsigned feature = 0, left = 0, right = 0;
    double threshold = 0, value = 0;
    bool leaf = false;
  };
  // Each tree uses raw log1p facts. Leaf values round-trip through FP32, while
  // the base score and sequential leaf accumulation retain FP64 precision.
  std::vector<std::vector<TreeNode>> correctionTrees;
  bool treeCorrectionEnabled = false;
  std::shared_ptr<LayoutLearnedModel> memoryParameters;
  std::vector<unsigned> memoryZeroFeatures, memoryPositiveFeatures;
  double intercept = 0;
  bool unified183 = false;
  std::string inputContractSHA;
};
bool readLayoutLearnedModel(const llvm::json::Value &document,
                           LayoutLearnedModel &model, std::string &reason);
llvm::json::Object scoreLayoutFacts(const LayoutLearnedModel &model,
                                   const llvm::json::Object &facts,
                                   const std::string &deploymentSHA);
} // namespace layoutdp
#endif
