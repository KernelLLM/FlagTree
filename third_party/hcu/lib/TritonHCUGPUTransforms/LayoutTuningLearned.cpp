#include "TritonHCUGPUTransforms/LayoutTuningLearned.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutTuningProjection.h"
#include "TritonHCUGPUTransforms/LayoutTuningUnified.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <set>

namespace layoutdp {
bool readLayoutLearnedModel(const llvm::json::Value &document,
                           LayoutLearnedModel &model, std::string &reason) {
  auto fail = [&](const char *message) { reason = message; return false; };
  const auto *doc = document.getAsObject();
  if (!doc || (doc->getString("schema") != layoutLearnedPolicy &&
               doc->getString("schema") != layoutMemoryConditionedSchema &&
               doc->getString("schema") != layoutDefaultTreeSchema) ||
      doc->getString("feature_version") != layoutProjectedFactsVersion)
    return fail("expected generic-current-layout-v114/projected-layout-facts-v114 artifact; older facts require retraining");
  if (doc->getString("pipeline_stage") != layoutTuningStage)
    return fail("learned model pipeline stage mismatch");
  if (doc->getString("producer_schema") != layoutProjectionVersion ||
      doc->getString("analysis_stage") != layoutProjectionAnalysisStage)
    return fail("learned model projection producer/analysis stage mismatch");
  auto id = doc->getString("model_id"), target = doc->getString("target");
  auto *features = doc->getArray("features");
  auto intercept = doc->getNumber("intercept");
  if (!id || id->empty() || !target || target->empty() || !features ||
      features->empty() || features->size() > 4096 || !intercept ||
      !std::isfinite(*intercept)) return fail("invalid learned model metadata");
  LayoutLearnedModel parsed;
  parsed.id = id->str(); parsed.target = target->str();
  parsed.intercept = *intercept;
  std::set<std::string> unique;
  for (const auto &item : *features) {
    auto name = item.getAsString();
    if (!name || name->empty() || !unique.insert(name->str()).second)
      return fail("invalid/duplicate learned feature name");
    parsed.features.push_back(name->str());
  }
  if (parsed.features==layoutUnifiedFeatureNames()) {
    const auto *contract=doc->getObject("input_contract");
    if (!contract || contract->getString("schema")!=layoutUnifiedContract ||
        doc->getString("input_contract_sha256")!=layoutUnifiedContractSHA)
      return fail("unified183 extraction contract mismatch");
    parsed.unified183=true;parsed.inputContractSHA=layoutUnifiedContractSHA;
  }
  auto vector = [&](const char *key, std::vector<double> &out,
                    bool positive = false) {
    const auto *values = doc->getArray(key);
    if (!values || values->size() != features->size()) return false;
    for (const auto &item : *values) {
      auto value = item.getAsNumber();
      if (!value || !std::isfinite(*value) || (positive && *value <= 0)) return false;
      out.push_back(*value);
    }
    return true;
  };
  if (!vector("center", parsed.center) || !vector("scale", parsed.scale, true) ||
      !vector("coefficients", parsed.coefficients) ||
      !vector("lower", parsed.lower) || !vector("upper", parsed.upper))
    return fail("invalid learned model vectors");
  for (unsigned i = 0; i < parsed.features.size(); ++i)
    if (parsed.lower[i] > parsed.upper[i]) return fail("invalid learned feature bounds");
  if (doc->get("interactions")) {
    const auto *terms=doc->getArray("interactions");
    if (!parsed.unified183 || !terms || terms->size()>32 ||
        doc->getString("interaction_transform")!="log1p-product")
      return fail("invalid learned interaction contract");
    std::set<std::pair<unsigned,unsigned>> seen;
    for (const auto &value:*terms) {
      const auto *term=value.getAsObject();if (!term || term->size()!=7) return fail("invalid learned interaction fields");
      auto left=term->getString("left"),right=term->getString("right");
      auto center=term->getNumber("center"),scale=term->getNumber("scale"),coefficient=term->getNumber("coefficient");
      auto lower=term->getNumber("lower"),upper=term->getNumber("upper");
      if (!left || !right || !center || !scale || !coefficient || !lower || !upper ||
          !std::isfinite(*center) || !std::isfinite(*scale) || *scale<=0 || !std::isfinite(*coefficient) ||
          !std::isfinite(*lower) || !std::isfinite(*upper) || *lower>*upper)
        return fail("invalid learned interaction parameters");
      auto l=std::find(parsed.features.begin(),parsed.features.end(),left->str());
      auto r=std::find(parsed.features.begin(),parsed.features.end(),right->str());
      if (l==parsed.features.end() || r==parsed.features.end()) return fail("unknown learned interaction feature");
      unsigned li=l-parsed.features.begin(),ri=r-parsed.features.begin();
      if (!seen.emplace(std::min(li,ri),std::max(li,ri)).second) return fail("duplicate learned interaction");
      parsed.interactions.push_back({li,ri,*center,*scale,*coefficient,*lower,*upper,
          "log1p("+left->str()+")*log1p("+right->str()+")"});
    }
  } else if (doc->get("interaction_transform")) return fail("interaction transform without terms");
  bool treeModel = doc->getString("schema") == layoutDefaultTreeSchema;
  auto baseSchema = doc->getString("base_schema");
  if ((treeModel && (!parsed.unified183 ||
                    (baseSchema != layoutLearnedPolicy &&
                     baseSchema != layoutMemoryConditionedSchema))) ||
      (!treeModel && doc->get("base_schema")))
    return fail("invalid tree base schema");
  bool conditioned = doc->getString("schema") == layoutMemoryConditionedSchema ||
                     (treeModel && baseSchema == layoutMemoryConditionedSchema);
  const auto *condition = doc->getObject("conditional_memory");
  if (conditioned != static_cast<bool>(condition) ||
      (!conditioned && doc->get("conditional_memory")))
    return fail("conditional memory schema/parameters mismatch");
  if (conditioned) {
    // The default checkpoint has separate parameters for pure memory work.
    // Preserve that operation-based predicate before applying tree corrections.
    if (!parsed.unified183 || condition->size() != 4 ||
        condition->getString("schema") != "zero-payload-memory-v1")
      return fail("invalid conditional memory contract");
    const auto *nested = condition->getObject("model");
    if (!nested || nested->getString("schema") != layoutLearnedPolicy ||
        nested->get("conditional_memory"))
      return fail("conditional memory requires one non-nested parameter set");
    auto memory = std::make_shared<LayoutLearnedModel>();
    if (!readLayoutLearnedModel(llvm::json::Value(llvm::json::Object(*nested)),
                                *memory, reason)) return false;
    if (memory->features != parsed.features || memory->target != parsed.target ||
        memory->inputContractSHA != parsed.inputContractSHA)
      return fail("conditional memory feature contract mismatch");
    std::set<unsigned> predicates;
    auto indices = [&](const char *key, std::vector<unsigned> &out) {
      const auto *names = condition->getArray(key);
      if (!names || names->empty() || names->size() > parsed.features.size()) return false;
      for (const auto &item : *names) {
        auto name = item.getAsString(); if (!name) return false;
        auto found = std::find(parsed.features.begin(), parsed.features.end(), name->str());
        if (found == parsed.features.end()) return false;
        unsigned index = found - parsed.features.begin();
        if (!predicates.insert(index).second) return false;
        out.push_back(index);
      }
      return true;
    };
    if (!indices("zero_features", parsed.memoryZeroFeatures) ||
        !indices("positive_features", parsed.memoryPositiveFeatures))
      return fail("invalid conditional memory feature predicates");
    parsed.memoryParameters = std::move(memory);
  }
  const auto *correction = doc->getObject("tree_correction");
  if (treeModel != static_cast<bool>(correction) ||
      (!treeModel && doc->get("tree_correction")))
    return fail("tree schema/parameters mismatch");
  if (treeModel) {
    // Validate the entire contract at load time. Incomplete facts, malformed
    // trees, or incompatible feature ordering must not become base-only scores.
    parsed.treeCorrectionEnabled = true;
    if (correction->size() != 5 || correction->getString("schema") !=
        "raw183-log1p-fp32-leaves-fp64-sequential-v1")
      return fail("invalid tree correction contract");
    auto validSHA = [&](const char *key) {
      auto value = correction->getString(key);
      return value && value->size() == 64 &&
             value->find_first_not_of("0123456789abcdef") == llvm::StringRef::npos;
    };
    if (!validSHA("reference_default_sha256") ||
        !validSHA("training_candidate_sha256"))
      return fail("invalid tree provenance hashes");
    const auto *names = correction->getArray("feature_names");
    const auto *trees = correction->getArray("trees");
    if (!names || names->size() != parsed.features.size() || !trees ||
        trees->size() > 1024)
      return fail("invalid tree features/count");
    for (unsigned i = 0; i < names->size(); ++i)
      if ((*names)[i].getAsString() != parsed.features[i])
        return fail("tree feature order mismatch");
    for (const auto &tree : *trees) {
      std::vector<LayoutLearnedModel::TreeNode> nodes;
      std::function<bool(const llvm::json::Value &, unsigned, unsigned &)> parse;
      parse = [&](const llvm::json::Value &value, unsigned depth, unsigned &index) {
        const auto *node = value.getAsObject();
        if (!node || depth > 16 || nodes.size() >= 4095) return false;
        index = nodes.size(); nodes.emplace_back();
        if (node->get("value")) {
          auto leaf = node->getNumber("value");
          if (node->size() != 1 || !leaf || !std::isfinite(*leaf) ||
              static_cast<double>(static_cast<float>(*leaf)) != *leaf)
            return false;
          nodes[index].leaf = true; nodes[index].value = *leaf;
          return true;
        }
        auto feature = node->getInteger("feature");
        auto threshold = node->getNumber("threshold");
        const auto *left = node->get("left"), *right = node->get("right");
        if (node->size() != 4 || !feature || *feature < 0 ||
            static_cast<uint64_t>(*feature) >= parsed.features.size() ||
            !threshold || !std::isfinite(*threshold) || !left || !right)
          return false;
        unsigned l, r;
        if (!parse(*left, depth + 1, l) || !parse(*right, depth + 1, r))
          return false;
        nodes[index].feature = *feature; nodes[index].threshold = *threshold;
        nodes[index].left = l; nodes[index].right = r;
        return true;
      };
      unsigned root;
      if (!parse(tree, 0, root)) return fail("invalid correction tree");
      parsed.correctionTrees.push_back(std::move(nodes));
    }
  }
  model = std::move(parsed);
  return true;
}

llvm::json::Object scoreLayoutFacts(const LayoutLearnedModel &model,
                                   const llvm::json::Object &facts,
                                   const std::string &deploymentSHA) {
  llvm::json::Object result{{"scorer", layoutLearnedPolicy},
      {"model_id", model.id}, {"deployment_sha256", deploymentSHA},
      {"pipeline_stage", layoutTuningStage}, {"feature_version", layoutProjectedFactsVersion},
      {"producer_schema", layoutProjectionVersion}, {"analysis_stage", layoutProjectionAnalysisStage},
      {"seed_reference_input", false}, {"fallback_allowed", false},
      {"units", "ordinal-score-not-kernel-duration"}};
  auto fail = [&](const char *reason) {
    result["failure"] = reason; result["total"] = nullptr;
    return std::move(result);
  };
  if (facts.getString("feature_version") != layoutProjectedFactsVersion ||
      facts.getString("pipeline_stage") != layoutTuningStage ||
      facts.getString("schema") != layoutProjectionVersion ||
      facts.getString("analysis_stage") != layoutProjectionAnalysisStage)
    return fail("facts stage/schema mismatch");
  if (facts.getString("target") != model.target) return fail("model target mismatch");
  if (model.unified183 && facts.getString("input_contract_sha256")!=model.inputContractSHA)
    return fail("unified183 facts input contract mismatch");
  if (!facts.getBoolean("complete").value_or(false)) return fail("incomplete layout facts");
  const auto *values = facts.getObject("values");
  if (!values) return fail("missing layout facts");
  if (model.treeCorrectionEnabled && values->size() != model.features.size())
    return fail("tree scorer requires exact complete feature set");
  llvm::json::Array inputs, outside;
  std::vector<double> logs;
  for (unsigned i = 0; i < model.features.size(); ++i) {
    auto value = values->getNumber(model.features[i]);
    if (!value || !std::isfinite(*value) || *value < 0)
      return fail("required layout fact missing or non-finite");
    // The current schema fixes log1p before train-only centering/scaling.
    logs.push_back(std::log1p(*value));
  }
  const LayoutLearnedModel *parameters = &model;
  if (model.memoryParameters) {
    bool memory = true;
    for (unsigned i : model.memoryZeroFeatures) memory &= logs[i] == 0;
    for (unsigned i : model.memoryPositiveFeatures) memory &= logs[i] > 0;
    if (memory) parameters = model.memoryParameters.get();
    result["active_parameter_set"] = memory ? "memory" : "base";
    result["conditional_expression"] = "zero-payload-memory-v1";
  }
  const auto &active = *parameters;
  double score = active.intercept;
  for (unsigned i = 0; i < model.features.size(); ++i) {
    double x = (logs[i] - active.center[i]) / active.scale[i];
    inputs.push_back(x);
    if (x < active.lower[i] || x > active.upper[i]) outside.push_back(model.features[i]);
    score += x * active.coefficients[i];
  }
  llvm::json::Array interactionInputs;
  for (const auto &term:active.interactions) {
    double x=(logs[term.left]*logs[term.right]-term.center)/term.scale;
    interactionInputs.push_back(x);
    if (x<term.lower || x>term.upper) outside.push_back(term.name);
    score+=x*term.coefficient;
  }
  double baseScore = score;
  for (const auto &tree : model.correctionTrees) {
    unsigned node = 0;
    while (!tree[node].leaf)
      node = logs[tree[node].feature] < tree[node].threshold ?
             tree[node].left : tree[node].right;
    // Leaves are stored as exact FP32 values; additions stay sequential FP64.
    score += tree[node].value;
  }
  if (model.treeCorrectionEnabled) {
    result["base_total"] = baseScore;
    result["tree_count"] = static_cast<int64_t>(model.correctionTrees.size());
    result["tree_correction_total"] = score - baseScore;
  }
  if (!std::isfinite(score)) return fail("non-finite learned score");
  result["total"] = score;
  result["failure"] = "";
  result["inputs"] = std::move(inputs);
  if (!active.interactions.empty()) result["interaction_inputs"] = std::move(interactionInputs);
  result["outside_training_bounds"] = std::move(outside);
  result["support_policy"] = "valid facts are scored; distribution shift is reported, never a switch of scorer";
  return result;
}
} // namespace layoutdp
