#include "TritonHCUGPUTransforms/LayoutTuningAnalyticScore.h"
#include "LayoutTuningRegionPricing.h"
#include "LayoutTuningLdsPhaseGeometry.h"
#include "LayoutTuningServiceEvidence.h"
#include "LayoutTuningInstructionPricing.h"
#include "LayoutTuningLaunchArgument.h"
#include "LayoutTuningBufferLinear.h"
#include "LayoutTuningBufferRowCalibration.h"
#include "LayoutTuningBufferServiceDomain.h"
#include "LayoutTuningSemanticLocalPricing.h"
#include "TritonHCUGPUTransforms/LayoutTuningServiceDemand.h"
#include "TritonHCUGPUTransforms/LayoutTuningTransport.h"
#include "TritonHCUGPUTransforms/LayoutTuningWaveExposure.h"
#include "TritonHCUGPUTransforms/LayoutTuningReadyWindow.h"
#include "TritonHCUGPUTransforms/LayoutTuningMmacWindow.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.h"
#include "LayoutTuningControlFlowAPI.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticProfile.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.h"
#include "Analysis/AxisInfoExt.h"
#include "Analysis/HCUGPUAllocation.h"
#include "Analysis/MemoryAccess.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "Dialect/TritonHCUGPU/IR/BufferLoadRegisterAlias.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/Sys/GetEnv.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <tuple>
#include <vector>
#include "layout_opt/BufferPricing.h"
#include "layout_opt/BufferServiceReport.h"
#include "layout_opt/MatrixPricing.h"
#include "layout_opt/MemoryPackets.h"
#include "layout_opt/PriceInventory.h"
#include "layout_opt/ReductionPlans.h"
#include "layout_opt/RegisterChain.h"
#include "layout_opt/ServiceGraphBuilder.h"
#include "layout_opt/ScheduleReport.h"

namespace layoutdp {
using namespace scoring;

// Profiles are immutable after readProfile. Share only the validated price
// data, never an execution context, IR handle, task graph or score.
namespace {
struct ParsedPrices {
  Profile profile;
  std::string profileError;
  bool profileValid;

  ParsedPrices(llvm::StringRef payload, bool allowAssumptions)
      : profileValid(readProfile(payload, allowAssumptions, profile, profileError)) {}
};

struct PriceEntry {
  std::string payload;
  bool assumptions;
  std::shared_ptr<const ParsedPrices> prices;
};

std::shared_ptr<const ParsedPrices>
pricesFor(llvm::StringRef payload, bool allowAssumptions) {
  // A complete six-profile sweep and its two producer profiles fit in the
  // same cache. The parser already bounds each valid payload at 8 MiB.
  constexpr size_t capacity = 8;
  static std::mutex mutex;
  static std::list<PriceEntry> entries;
  auto lookup = [&]() -> std::shared_ptr<const ParsedPrices> {
    for (auto i = entries.begin(); i != entries.end(); ++i) {
      if (i->assumptions == allowAssumptions && payload == i->payload) {
        entries.splice(entries.begin(), entries, i);
        return entries.front().prices;
      }
    }
    return {};
  };
  {
    std::unique_lock<std::mutex> guard(mutex, std::try_to_lock);
    if (guard.owns_lock())
      if (auto hit = lookup())
        return hit;
  }

  // Concurrent misses may repeat parsing. Never hold the cache lock while
  // parsing or require it for progress. Failed validations remain local.
  auto parsed = std::make_shared<const ParsedPrices>(payload, allowAssumptions);
  if (!parsed->profileValid)
    return parsed;
  PriceEntry pending{payload.str(), allowAssumptions, parsed};
  std::unique_lock<std::mutex> guard(mutex, std::try_to_lock);
  if (!guard.owns_lock())
    return parsed;
  if (auto hit = lookup())
    return hit;
  entries.push_front(std::move(pending));
  if (entries.size() > capacity)
    entries.pop_back();
  return parsed;
}
} // namespace

struct EarlyLayoutScorer::Impl {
  std::shared_ptr<const ParsedPrices> prices;

  Impl(llvm::StringRef payload, bool allowAssumptions)
      : prices(pricesFor(payload, allowAssumptions)) {}
};

EarlyLayoutScorer::EarlyLayoutScorer(llvm::StringRef serviceProfile,
                                     bool allowAssumptions)
    : impl(std::make_unique<Impl>(serviceProfile, allowAssumptions)) {}

EarlyLayoutScorer::~EarlyLayoutScorer() = default;

bool EarlyLayoutScorer::serviceDemandEnabled() const {
  return impl->prices->profileValid && impl->prices->profile.serviceDemand;
}

Object EarlyLayoutScorer::serviceDemand(mlir::ModuleOp module, llvm::StringRef executionContext,
    llvm::StringRef stage, llvm::ArrayRef<int64_t> grid,
    const EarlyMmacOptions *matrixOptions) const {
  return serviceDemand(module, executionContext, stage, grid, matrixOptions, false);
}

Object EarlyLayoutScorer::serviceDemand(mlir::ModuleOp module, llvm::StringRef executionContext,
    llvm::StringRef stage, llvm::ArrayRef<int64_t> grid,
    const EarlyMmacOptions *matrixOptions, bool explicitLds) const {
  return serviceDemandImpl(module, executionContext, stage, grid, matrixOptions,
                           explicitLds, nullptr);
}

Object EarlyLayoutScorer::serviceDemandImpl(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef stage, llvm::ArrayRef<int64_t> grid,
    const EarlyMmacOptions *matrixOptions, bool explicitLds, mlir::Block *taken) const {
  if (!serviceDemandEnabled() || stage != layoutTuningStage)
    return Object{{"available", false}, {"failure", "structural scoring requires a valid enabled early profile and stage"}};
  auto &profile = impl->prices->profile;
  auto typeKey = [](mlir::Type type) {
    std::string key = mlir::isa<mlir::RankedTensorType>(type) ? "tensor:" : "scalar:";
    llvm::raw_string_ostream stream(key);
    mlir::getElementTypeOrSelf(type).print(stream);
    return key;
  };
  auto priceFor = [&](mlir::Operation *op) -> const Price * {
    std::string key = op->getName().getStringRef().str() + "|";
    for (auto [i, type] : llvm::enumerate(op->getOperandTypes()))
      key += (i ? "," : "") + typeKey(type);
    key += "->";
    for (auto [i, type] : llvm::enumerate(op->getResultTypes()))
      key += (i ? "," : "") + typeKey(type);
    auto found = profile.prices.find(key);
    return found == profile.prices.end() ? nullptr : &found->second;
  };
  auto rate = [&](mlir::Operation *op) -> std::optional<double> {
    auto *price = priceFor(op);
    return price ? std::optional<double>(price->rate) : std::nullopt;
  };
  std::optional<EarlyMmacWindowMatches> matches;
  if (profile.structuralMmacWindows)
    matches = matchEarlyMmacWindows(module, stage, grid, matrixOptions, *profile.structuralMmacWindows);
  auto window = [&](mlir::Operation *op) -> std::optional<StructuralMmacWindow> {
    auto match = matches->prices.find(op);
    return match == matches->prices.end() ? std::nullopt : std::optional(match->second);
  };
  bool complete = matches && matches->report.getBoolean("complete").value_or(false);
  auto modeledMatrix = complete ? OperationMmacWindow(window) : OperationMmacWindow();
  auto result = taken ?
      scoreEarlyReturnResourcePath(module, executionContext, grid, profile.hardware,
                                   rate, modeledMatrix, taken) :
      scoreServiceDemand(module, executionContext, grid, profile.hardware, rate,
                         modeledMatrix, explicitLds);
  if (matches)
    result["mmac_window_model"] = std::move(matches->report);
  if (profile.waveExposure && result.getBoolean("available").value_or(false)) {
    double floor = 0;
    auto cluster = module->getAttrOfType<mlir::IntegerAttr>("ttg.num-ctas");
    auto warps = module->getAttrOfType<mlir::IntegerAttr>("ttg.num-warps").getInt();
    if (profile.ctaTurnover && grid[1] == 1 && grid[2] == 1 && cluster && cluster.getInt() == 1 &&
        llvm::is_contained({1, 2, 4, 8}, warps) && grid[0] >= profile.ctaTurnover->minimumGridCTAs &&
        grid[0] <= profile.ctaTurnover->maximumGridCTAs)
      floor = grid[0] * profile.ctaTurnover->nsPerGridCTA;
    auto typed = [&](mlir::Operation *op) -> std::optional<EarlyWaveService> {
      if (auto *p = priceFor(op))
        return EarlyWaveService{p->latency, p->rate, profile.partitionedPipelines.count(p->pipeline) != 0};
      return std::nullopt;
    };
    auto buffer = [&](int64_t bytesPerLane) -> std::optional<double> {
      auto it = profile.bufferMemoryPrices.find({false, bytesPerLane, 1});
      return it == profile.bufferMemoryPrices.end() ? std::nullopt : std::optional<double>(it->second.completion);
    };
    applyEarlyWaveExposure(result, module, executionContext, grid, profile.hardware,
                           profile.partitionsPerCU, floor, typed, buffer);
    if (profile.readyWindow)
      result["structured_ready_window"] = describeEarlyReadyWindow(module, executionContext, profile.hardware, typed, buffer);
  }
  result["profile_payload_sha256"] = profile.sha;
  result["execution_context_sha256"] = digest(executionContext);
  return result;
}

Object EarlyLayoutScorer::earlyReturnResourcePaths(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef stage,
    llvm::ArrayRef<int64_t> grid) const {
  auto proof = proveEarlyReturnResourceCFG(module);
  if (!proof)
    return Object{{"available", false}, {"reason", "unsupported early return CFG"}};
  LayoutExecutionContext context(module, executionContext);
  if (!context.valid() || context.launchGrid() != grid)
    return Object{{"available", false}, {"reason", "unbound CFG launch context"}};
  auto onTrue = serviceDemandImpl(module, executionContext, stage, grid, nullptr, false, proof->onTrue);
  auto onFalse = serviceDemandImpl(module, executionContext, stage, grid, nullptr, false, proof->onFalse);
  auto priced = [](const Object &path) {
    return path.getBoolean("available").value_or(false) &&
           path.getBoolean("aggregate_execution_available").value_or(false) &&
           path.getObject("wave_exposure") != nullptr;
  };
  if (!priced(onTrue) || !priced(onFalse))
    return Object{{"available", false}, {"reason", "unpriced early return resource path"},
                  {"paths", Object{{"true", std::move(onTrue)}, {"false", std::move(onFalse)}}}};
  std::string input;
  llvm::raw_string_ostream stream(input);
  module.print(stream);
  stream.flush();
  unsigned ordinal = 0, guardId = 0;
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    if (op == proof->guard) guardId = ordinal;
    ++ordinal;
  });
  auto region = [&](mlir::Operation *op) {
    auto frequency = layoutTransportFrequency(op, context);
    return frequency.getString("control_region")->str();
  };
  auto guard = Object{{"operation", int64_t(guardId)}, {"active_arm", proof->activeArm},
                      {"entry_region", region(proof->guard)},
                      {"true_region", region(proof->onTrue->getTerminator())},
                      {"false_region", region(proof->onFalse->getTerminator())}};
  return Object{{"available", true}, {"schema", "hcu-early-return-resource-paths-v1"},
                {"input_sha256", digest(input)}, {"execution_context_sha256", digest(executionContext)},
                {"profile_payload_sha256", impl->prices->profile.sha}, {"guard", std::move(guard)},
                {"paths", Object{{"true", std::move(onTrue)}, {"false", std::move(onFalse)}}}};
}

Object scoreEarlyLayout(mlir::ModuleOp module, llvm::StringRef executionContext,
    llvm::StringRef declaredStage, llvm::StringRef profilePayload,
    llvm::ArrayRef<int64_t> grid, bool allowAssumptions, bool includeTrace,
    unsigned taskBudget, uint64_t ownershipPointBudget,
    const EarlyMmacOptions *matrixOptions, bool collectPriceKeys, double calendarLimit) {
  return EarlyLayoutScorer(profilePayload, allowAssumptions)
      .score(module, executionContext, declaredStage, grid, includeTrace,
             taskBudget, ownershipPointBudget, matrixOptions, collectPriceKeys, calendarLimit);
}

Object EarlyLayoutScorer::score(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> grid, bool includeTrace, unsigned taskBudget,
    uint64_t ownershipPointBudget, const EarlyMmacOptions *matrixOptions,
    bool collectPriceKeys, double calendarLimit) const {
  return score(module, executionContext, declaredStage, grid, includeTrace, taskBudget,
               ownershipPointBudget, matrixOptions, collectPriceKeys, calendarLimit, 0);
}

Object EarlyLayoutScorer::score(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> grid, bool includeTrace, unsigned taskBudget,
    uint64_t ownershipPointBudget, const EarlyMmacOptions *matrixOptions,
    bool collectPriceKeys, double calendarLimit, unsigned bindingBudget) const {
  Object result{{"schema","early-analytic-score-v1"},{"available",false},{"score_available",false},
      {"time_unit","ns"},{"model_version","per-wave-resource-calendar-v5-cu-partitions"},
      {"passes_executed",0},{"ISA_instructions_counted",false},{"learned_model_used",false},
      {"target_candidate_timings_used",false},{"backend_consistency_validated",false},
      {"hardware_performance_claimed",false}};
  BufferPricing bufferPricing(impl->prices->profile, impl->prices->profileValid, result);
  int64_t broadcastPackets = 0, broadcastRegisters = 0, broadcastSegments = 0;
  int64_t broadcastSharedPackets = 0;
  auto recordBufferRegisterAliases = [&](bool partial) {
    if (broadcastPackets)
      result["buffer_register_aliases"] = Object{
          {"physical_packets", broadcastPackets}, {"logical_registers_released", broadcastRegisters},
          {"covered_physical_segments", broadcastSegments}, {"shared_service_packets", broadcastSharedPackets},
          {"partial_schedule", partial}, {"target_candidate_timings_used", false}};
  };
  PriceKeyInventory inventory;
  inventory.bindingBudget = bindingBudget;
  auto fail = [&](llvm::StringRef message) {
    recordBufferRegisterAliases(true);
    if (collectPriceKeys) {
      inventory.block(message, -1, [] { return Object{}; });
      result["price_key_inventory"] = inventory.finish(false);
    }
    bufferPricing.reportResidencyInterpolation();
    bufferPricing.reportLinearPricing(true);
    bufferPricing.reportBufferPhaseSupplement(true);
    result["failure"] = message.str();
    return std::move(result);
  };
  auto restrictDeployment = [&](llvm::StringRef reason, bool primary = true) {
    if (!result.getArray("deployment_ineligible_reasons"))
      result["deployment_ineligible_reasons"] = Array{};
    result.getArray("deployment_ineligible_reasons")->push_back(reason.str());
    if (primary)
      result["deployment_ineligible_reason"] = reason.str();
  };
  result["pipeline_stage"]=declaredStage.str();
  if (bindingBudget && !collectPriceKeys)
    return fail("price binding requires inventory mode");
  if (!impl->prices->profileValid) return fail(impl->prices->profileError);
  const auto &profile = impl->prices->profile;
  auto priceElementwise = [&](llvm::StringRef name) {
    return elementwise(name) || (profile.semanticLocalPricing &&
        (name == "arith.minui" || (profile.unifiedPolicy && (name == "math.floor" || name == "math.trunc"))));
  };
  if (collectPriceKeys && (includeTrace || matrixOptions))
    return fail("price key inventory requires a non-matrix, non-trace invocation");
  const auto *rowActivity = profile.bufferRowActivity ? &*profile.bufferRowActivity : nullptr;
  const auto *predicateActivity = profile.groupedPredicateReads
      ? &profile.groupedPredicateReads->activity : nullptr;
  std::string error;
  if (profile.version3)
    result["model_version"] = "hcu-ownership-resource-calendar-v7";
  result["profile_payload_sha256"] = profile.sha;
  result["execution_context_sha256"] = digest(executionContext);
  result["contains_assumed_parameters"] = profile.containsAssumptions;
  constexpr unsigned maxExecutionInstances = 1000000;
  constexpr unsigned maxScheduleTasks = 4000000;
  if (grid.size() != 3 || !taskBudget || taskBudget > maxScheduleTasks)
    return fail("invalid grid/task budget");
  if (mlir::failed(mlir::verify(module)))return fail("invalid input module");
  constexpr int64_t exactSceneLimit = 65536;
  const bool canRepeatGrid = profile.repeatedGrid && !includeTrace && !profile.scalarBranchMixture;
  const int64_t gridLimit = canRepeatGrid ? maxRepeatedGridCTAs : exactSceneLimit;
  int64_t total = 1;
  for (int64_t extent : grid) {
    if (extent <= 0)
      return fail("version 1 requires positive grid extents");
    if (total > gridLimit / extent)
      return fail(canRepeatGrid ? "grid exceeds repeated scheduling event budget"
                                : "grid exceeds exact-scene budget of 65536 CTAs");
    total *= extent;
  }
  namespace tt = mlir::triton;
  auto &h = profile.hardware;
  int64_t cus = h.resources.at("compute_units");
  if (cus > 1024) return fail("CU count exceeds scheduling budget");
  Object matrixProjection;
  tt::DotOp matrixDot;
  mlir::scf::ForOp matrixLoop;
  mlir::RankedTensorType matrixResultType;
  llvm::DenseSet<mlir::Operation *> matrixOperands;
  if (matrixOptions) {
    if (matrixOptions->pipelineStages != 1 || matrixOptions->synchronousStream)
      return fail("matrix kernel scenario requires the fixed program to use one pipeline stage");
    if (total > cus)
      return fail("matrix kernel scenario requires a single CTA round");
    if (profile.synchronousBatchAnchors.empty() || profile.i8MmacConsumers.empty())
      return fail("matrix kernel scenario requires independent I8 operand staging and MMAC services");
    matrixProjection = planEarlyMmac(module, declaredStage, *matrixOptions, &matrixResultType);
    if (!matrixResultType || !matrixProjection.getBoolean("complete").value_or(false))
      return fail("matrix kernel scenario requires one projected contraction");
    module.walk([&](tt::DotOp dot) { matrixDot = dot; });
    const auto &projection = *matrixProjection.getArray("dots")->front().getAsObject();
    if (projection.getObject("replicated_wave_work"))
      return fail("matrix kernel scenario requires priced replicated wave operand supply");
    const auto *carry = projection.getObject("direct_accumulator_carry");
    matrixLoop = mlir::dyn_cast<mlir::scf::ForOp>(matrixDot->getParentOp());
    if (!matrixLoop || !carry || projection.getString("service") != "i8_i32_16x16x32")
      return fail("matrix kernel scenario requires a directly carried I8 accumulator");
    auto slot = *carry->getInteger("iter_arg");
    auto init = matrixLoop.getInitArgs()[slot].getDefiningOp<mlir::arith::ConstantOp>();
    auto data = init ? mlir::dyn_cast<mlir::DenseIntElementsAttr>(init.getValue())
                     : mlir::DenseIntElementsAttr();
    if (!data || !data.isSplat() || !data.getSplatValue<llvm::APInt>().isZero())
      return fail("matrix kernel scenario requires a zero-initialized accumulator");
    for (auto [index, value] : llvm::enumerate(matrixLoop.getResults()))
      if (int64_t(index) != slot && !value.use_empty())
        return fail("matrix kernel scenario requires a single externally used loop result");
    for (auto operand : {matrixDot.getA(), matrixDot.getB()}) {
      auto conversion = operand.getDefiningOp<tt::gpu::ConvertLayoutOp>();
      if (!conversion || !operand.hasOneUse())
        return fail("matrix kernel scenario requires exclusive operand conversions");
      matrixOperands.insert(conversion);
    }
  }
  LayoutExecutionContext scalarContext(module,executionContext);
  if (profile.unifiedPolicy && !scalarContext.valid()) {
    result["service_gap"] = service_evidence::contextGap(module, executionContext, scalarContext.failure());
    return fail("early analyzer rejected execution scene: " + scalarContext.failure());
  }
  const bool allowNewControl = profile.controlFlowScenarios && !profile.scalarBranchMixture &&
                               !profile.scalarLoadNonnegative.has_value();
  auto controlAnalysis = allowNewControl
      ? analyzeEarlyControlFlow(module, scalarContext, grid, total)
      : EarlyControlFlowAnalysis{};
  const bool useControl = controlAnalysis.applicable;
  auto attachControlProof = [&](EarlyControlFlowAnalysis &analysis) {
    std::string controlInput;
    llvm::raw_string_ostream stream(controlInput);
    module.print(stream, mlir::OpPrintingFlags().assumeVerified());
    stream.flush();
    result["input_sha256"] = digest(controlInput);
    analysis.evidence["input_sha256"] = digest(controlInput);
    analysis.evidence["execution_context_sha256"] = digest(executionContext);
    if (auto warps = module->getAttrOfType<mlir::IntegerAttr>("ttg.num-warps"))
      analysis.evidence["physical_waves_per_cta"] = warps.getInt();
    analysis.evidence["score_used"] = false;
    result["control_flow_scenarios"] = std::move(analysis.evidence);
  };
  auto attachLoopFailureProof = [&]() {
    if (!allowNewControl || useControl) return;
    auto diagnostic = diagnoseEarlyLoopControl(module, scalarContext, grid, total);
    if (diagnostic.applicable) attachControlProof(diagnostic);
  };
  if (useControl) {
    attachControlProof(controlAnalysis);
    if (!controlAnalysis.groups)
      return fail(result.getObject("control_flow_scenarios")->getString("failure").value_or(
          "control flow lacks a comparable, exact per-CTA path proof"));
    if (matrixDot || profile.scalarBranchMixture || profile.scalarLoadNonnegative.has_value() ||
        profile.refineGlobalMemoryOrder)
      return fail("CTA control proof requires ordinary non-matrix execution without sign or memory-order assumptions");
    restrictDeployment("cta-static-control-lowering-unvalidated");
    result["contains_assumed_parameters"] = true;
    auto &proof = *result.getObject("control_flow_scenarios");
    proof["control_lowering"] = Object{
        {"source", "standard structured if to conditional/unconditional CFG edges"},
        {"enter_service", "cf.cond_br|scalar:i1->"}, {"arm_exit_service", "cf.br|->"},
        {"without_else_false_has_exit", false}, {"physical_groups_per_event", "one per physical wave"},
        {"overlap_with_existing_cfg_events", false},
        {"final_branch_elimination_or_folding_proved", false},
        {"deployment_eligible", false}};
    // Report actual used service keys and exact CTA occurrences, retaining
    // separate semantics for synthetic SCF enter/exit and direct CFG edges.
    std::map<std::pair<std::string, std::string>, int64_t> visits;
    for (const auto &value : *proof.getArray("structured_branch_service_visit_bounds")) {
      const auto &row = *value.getAsObject();
      auto semantic = row.getString("semantic").value_or("");
      auto count = row.getInteger("lower").value_or(0);
      if (count > 0)
        visits[{semantic.str(), semantic == "scf.if.enter" ? "cf.cond_br|scalar:i1->" : "cf.br|->"}] += count;
    }
    for (const auto &value : *proof.getArray("operations")) {
      const auto &row = *value.getAsObject();
      auto semantic = row.getString("name").value_or("");
      auto count = row.getInteger("lower").value_or(0);
      if (count > 0 && (semantic == "cf.cond_br" || semantic == "cf.br"))
        visits[{semantic.str(), semantic == "cf.cond_br" ? "cf.cond_br|scalar:i1->" : "cf.br|->"}] += count;
    }
    Array anchors;
    for (const auto &[identity, count] : visits) {
      const auto &[semantic, key] = identity;
      Object row{{"semantic", semantic}, {"profile_key", key}, {"cta_occurrences", count}};
      if (auto warps = proof.getInteger("physical_waves_per_cta"))
        row["physical_wave_occurrences"] = count * *warps;
      auto anchor = profile.prices.find(key);
      const bool available = anchor != profile.prices.end();
      row["available"] = available;
      if (available) {
        row["pipeline"] = anchor->second.pipeline;
        row["scalar_pipeline_compatible"] = anchor->second.pipeline == "scalar_alu";
        row["latency_ns"] = anchor->second.latency;
        row["rate_elements_per_ns_cu"] = anchor->second.rate;
      }
      if (auto provenance = profile.semanticPriceProvenance.find(key);
          provenance != profile.semanticPriceProvenance.end()) {
        row["anchor_status"] = provenance->second.first;
        row["anchor_source"] = provenance->second.second;
      }
      anchors.push_back(std::move(row));
    }
    (*proof.getObject("control_lowering"))["used_anchors"] = std::move(anchors);
  }
  llvm::DenseSet<unsigned> regionForwarding;
  llvm::DenseMap<unsigned, llvm::StringRef> regionExternVariants;
  if (profile.regionPricing) {
    llvm::DenseMap<mlir::Operation *, unsigned> regionIds;
    module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
      regionIds.try_emplace(op, regionIds.size());
    });
    Array forwarding, external, matrixOperands;
    module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
      auto id = regionIds.lookup(op);
      if (auto proof = region_pricing::registerJoinSplit(op)) {
        regionForwarding.insert(id);
        forwarding.push_back(Object{{"operation", int64_t(id)},
            {"kind", op->getName().getStringRef().str()},
            {"register_bit", int64_t(proof->registerBit)},
            {"combined_register_slots", proof->combinedRegisterSlots},
            {"part_register_slots", proof->partRegisterSlots},
            {"cross_lane_or_wave_work", false}, {"new_scratch_bytes", 0}});
      }
      if (auto variant = region_pricing::externVariant(op); !variant.empty()) {
        regionExternVariants.try_emplace(id, variant);
        external.push_back(Object{{"operation", int64_t(id)},
            {"variant", variant.str()}, {"new_scratch_bytes", 0},
            {"typed_compute_price_required", true}});
      }
      if (auto operand = region_pricing::dotOperandRegion(op)) {
        Array shape;
        for (auto dimension : operand->sourceType.getShape()) shape.push_back(dimension);
        matrixOperands.push_back(Object{{"operation", int64_t(id)},
            {"dot", int64_t(regionIds.lookup(operand->dot))},
            {"operand", int64_t(operand->operand)}, {"source_shape", std::move(shape)},
            {"source_register_slots", operand->sourceRegisterSlots},
            {"source_physical_waves", operand->sourceWaves},
            {"exclusive_consumer_and_parent_proved", true},
            {"destination_ownership_available", false}, {"scratch_bytes", nullptr},
            {"matrix_region_price_available", false}});
      }
    });
    if (!forwarding.empty() || !external.empty() || !matrixOperands.empty())
      restrictDeployment("layout-region-pricing-unvalidated", false);
    result["layout_region_pricing"] = Object{{"mode", region_pricing::mode.str()},
        {"register_forwarding", std::move(forwarding)},
        {"extern_scratch_proofs", std::move(external)}, {"extern_price_quotes", Array{}},
        {"matrix_operand_regions", std::move(matrixOperands)},
        {"shared_plan_recovered", false}, {"target_candidate_timings_used", false}};
  }
  // Reuse the execution shape across PIDs only after proving that loop bounds
  // cannot depend on PID. Bound scalar arguments and enclosing uniform IVs
  // are invariant across CTAs; data-dependent counts still fail expansion.
  bool unsupportedRegion = false, unsupportedConstant = false, nonuniformLoop = false,expensiveView=false,nonlocalConversion=false;
  llvm::DenseMap<mlir::Operation *,Reduction> reductionPlans;
  llvm::DenseMap<mlir::Operation *, LayoutExchange> exchangePlans;
  llvm::DenseMap<mlir::Operation *, std::string> waveScans;
  llvm::DenseMap<mlir::Operation *, ScanDecomposition> scanDecompositions;
  std::function<bool(mlir::Value,unsigned)> dependsOnPID = [&](mlir::Value value,unsigned depth) {
    if (depth>64) return true;
    if (auto *op=value.getDefiningOp()) {
      if (op->getName().getStringRef()=="tt.get_program_id" || op->getNumRegions()) return true;
      for (auto input : op->getOperands()) if (dependsOnPID(input,depth+1)) return true;
      return false;
    }
    auto arg=mlir::dyn_cast<mlir::BlockArgument>(value);if (!arg) return true;
    auto *owner=arg.getOwner()->getParentOp();
    if (owner->getName().getStringRef()=="tt.func") return false;
    if (auto loop=mlir::dyn_cast<mlir::scf::ForOp>(owner)) {
      if (arg.getArgNumber()!=0) return true;
      return dependsOnPID(loop.getLowerBound(),depth+1) || dependsOnPID(loop.getUpperBound(),depth+1) || dependsOnPID(loop.getStep(),depth+1);
    }
    return true;
  };
  module.walk([&](mlir::Operation *op) {
    auto name = op->getName().getStringRef();
    unsupportedRegion |= op->getNumRegions() && name != "builtin.module" && name != "tt.func" &&
                         name != "scf.for" && name != "tt.reduce" && name != "tt.scan" &&
                         !(useControl && name == "scf.if");
    if (auto reshape=mlir::dyn_cast<mlir::triton::ReshapeOp>(op))
      expensiveView |= mlir::triton::gpu::isExpensiveView(reshape.getSrc().getType(),reshape.getType());
    if (auto convert=mlir::dyn_cast<mlir::triton::gpu::ConvertLayoutOp>(op);
        convert && !matrixOperands.contains(op)) {
      auto src = convert.getSrc().getType(), dst = convert.getType();
      if (!hasEarlyDistributedOwnership(src) || !hasEarlyDistributedOwnership(dst)) {
        nonlocalConversion = true;
      } else if (!mlir::cvtReordersRegisters(src, dst)) {
        if (profile.exchangeSource.empty()) {
          nonlocalConversion = true;
        } else if (error.empty()) {
          auto plan = planLayoutExchange(
              src, dst, convert->hasAttr(mlir::triton::HCU::AttrSharedMemPadded),
              profile, ownershipPointBudget, error);
          if (plan) exchangePlans.try_emplace(op, std::move(*plan));
        }
      }
    }
    if (auto reduce=mlir::dyn_cast<mlir::triton::ReduceOp>(op)) {
      Reduction plan;
      if (reductionContract(reduce, profile, ownershipPointBudget, plan, error))
        reductionPlans[op] = std::move(plan);
    }
    if (auto scan = mlir::dyn_cast<tt::ScanOp>(op)) {
      auto lanes = contiguousI32WaveScan(scan);
      std::optional<std::string> key;
      if (lanes && h.target == "gfx936") {
        key = scan.getReverse()
            ? reverseI32WaveScanKey(scan, *lanes, h.waveSize)
            : std::optional<std::string>("wave.scan.arith.addi|i32|lanes=" +
                                         std::to_string(*lanes) + "|stride=1");
      }
      if (key) {
        auto price = profile.prices.find(*key);
        if (scan.getReverse() && price != profile.prices.end() &&
            price->second.pipeline != "valu" && error.empty())
          error = "reverse scan service requires the vector issue pipeline";
        waveScans.try_emplace(op, std::move(*key));
      } else if (error.empty()) {
        if (profile.scanDecomposition) {
          if (auto plan = decomposeForwardScan(scan, profile, error))
            scanDecompositions.try_emplace(op, std::move(*plan));
        } else {
          error = "scan requires a priced I32 single-register wave implementation";
        }
      }
    }
    if (auto loop=mlir::dyn_cast<mlir::scf::ForOp>(op))
      nonuniformLoop |= dependsOnPID(loop.getLowerBound(),0) || dependsOnPID(loop.getUpperBound(),0) || dependsOnPID(loop.getStep(),0);
    if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(op))
      if (auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(constant.getValue())) unsupportedConstant |= !dense.isSplat();
  });
  if (unsupportedRegion) return fail("reduction or control beyond uniform for requires a priced implementation contract");
  if (!error.empty())return fail(error);
  if (expensiveView)return fail("reshape requires data movement beyond the supported view contract");
  if (nonlocalConversion)return fail("nonlocal layout conversion requires a priced backend implementation contract");
  if (unsupportedConstant) return fail("non-splat dense constant needs a constant-materialization service");
  if (matrixDot && !reductionPlans.empty())
    return fail("matrix kernel scenario requires separately scheduled reduction scratch");
  std::optional<EarlyMemoryVectorCaps> vectorCaps;
  if (profile.version3)
    vectorCaps = getEarlyMemoryVectorCaps(module);
  const auto *memoryCaps = vectorCaps ? &*vectorCaps : nullptr;
  if (const auto &addressCapacity = profile.loopBufferAddressCapacity; addressCapacity && !matrixDot) {
    auto loops = inspectEarlyLoopBufferAddresses(module, *memoryCaps);
    const bool fits = llvm::all_of(loops, [&](const auto &row) {
      return row.getAsObject()->getInteger("distinct_base_words_if_one_base_per_packet")
                 .value_or(0) <= addressCapacity->encodedVaddrValues;
    });
    result["loop_buffer_address_capacity"] = Object{
        {"source", addressCapacity->source},
        {"encoded_vaddr_values", addressCapacity->encodedVaddrValues},
        {"if_packet_bases_retained_without_folding", fits ? "fits_address_range" : "exceeds_address_range"},
        {"allocator_behavior_claimed", false},
        {"loops", std::move(loops)}};
    if (!fits)
      return fail("loop buffer addresses exceed direct VGPR range under the distinct retained packet scenario");
  }
  const bool useScalarMemory = !profile.scalarMemory.empty();
  const bool literalTrueScalarMask = profile.unifiedPolicy && useScalarMemory;
  const bool useSymbolicLoads = !profile.symbolicLoadSource.empty();
  std::array<int64_t,3> firstPID{0,0,0};
  const auto &mixture = profile.scalarBranchMixture;
  if (mixture && (matrixDot || uint64_t(mixture->nonnegativeCTAs) >= total))
    return fail("scalar branch mixture needs both CTA paths and non-matrix execution");
  std::vector<EarlyExecutionInstance> positiveInstances, negativeInstances;
  std::optional<EarlyStaticLoopGroups> loopGroups;
  if (useControl) loopGroups = std::move(controlAnalysis.groups);
  else if (nonuniformLoop) {
    if (!matrixDot && !mixture && !profile.refineGlobalMemoryOrder &&
        total <= exactSceneLimit)
      loopGroups = groupEarlyStaticLoops(module, scalarContext, grid, total);
    if (!loopGroups) {
      attachLoopFailureProof();
      return fail("loop bounds lack a proof of independence from program ID");
    }
  }
  if (profile.refineGlobalMemoryOrder && (scalarContext.launchGrid() != grid || mixture || matrixDot))
    return fail("refined global memory order requires the bound grid and ordinary uniform execution");
  auto expandPath = [&](std::optional<bool> nonnegative,
                        std::vector<EarlyExecutionInstance> &instances,
                        llvm::ArrayRef<int64_t> pid) {
    return expandEarlyLayoutExecutionWithOptions(module,executionContext,declaredStage,pid,
        std::min(taskBudget, maxExecutionInstances),ownershipPointBudget,
        h.resources.at("memory_segment_bytes"),16,true,false,
        memoryCaps,useScalarMemory,useSymbolicLoads,profile.uniformLoadGuard,
        /*inputAlreadyVerified=*/true, nonnegative, profile.validUniformBufferTranslation,
        rowActivity, matrixDot ? nullptr : &instances, profile.refineGlobalMemoryOrder,
        predicateActivity, useControl, literalTrueScalarMask);
  };
  auto expanded = expandPath(mixture ? std::optional<bool>(true) : profile.scalarLoadNonnegative,
                             positiveInstances, firstPID);
  if (!expanded.getBoolean("available").value_or(false)) {
    auto reason = expanded.getString("failure").value_or("execution expansion failed");
    if (reason.contains("loop")) attachLoopFailureProof();
    return fail(reason);
  }
  if (profile.refineGlobalMemoryOrder)
    result["refined_global_memory_order"] = Object(*expanded.getObject("refined_global_memory_order"));
  auto cfgEdges = expanded.getInteger("uniform_cfg_edges_traversed").value_or(0);
  auto *scalarBranchScenario = expanded.getObject("scalar_load_branch_scenario");
  int64_t scalarBranchId = -1, scalarBranchCompareId = -1;
  if ((cfgEdges || scalarBranchScenario) && scalarContext.launchGrid() != grid)
    return fail("uniform CFG proof requires the scored grid to match the JIT binding");
  result["uniform_cfg_edges_traversed"] = cfgEdges;
  if (scalarBranchScenario) {
    result["scalar_load_branch_scenario"] = Object(*scalarBranchScenario);
    scalarBranchId = *scalarBranchScenario->getInteger("operation");
    scalarBranchCompareId = *scalarBranchScenario->getInteger("comparison_operation");
  }
  Object negativeExpansion;
  if (mixture) {
    if (!scalarBranchScenario)
      return fail("scalar branch mixture requires a supported data-driven branch");
    negativeExpansion = expandPath(false, negativeInstances, firstPID);
    if (!negativeExpansion.getBoolean("available").value_or(false))
      return fail(negativeExpansion.getString("failure").value_or("negative execution expansion failed"));
    auto *negative = negativeExpansion.getObject("scalar_load_branch_scenario");
    if (!negative || negative->getInteger("operation") != scalarBranchId)
      return fail("scalar branch mixture paths disagree on branch identity");
    result.erase("scalar_load_branch_scenario");
    result["scalar_load_branch_mixture"] = Object{
        {"operation", scalarBranchId}, {"pattern", mixture->spread ? "spread" : "prefix"},
        {"nonnegative_ctas", mixture->nonnegativeCTAs},
        {"negative_ctas", int64_t(total) - mixture->nonnegativeCTAs},
        {"target_load_values_used", false}};
  }
  auto &report = *expanded.getArray("scene_reports")->front().getAsObject()->getObject("analysis");
  if (report.getString("target") != "hip:"+h.target || report.getInteger("wave_size") != h.waveSize)
    return fail("module/profile target or wave mismatch");
  int64_t warps = *report.getInteger("num_warps"), resident = 0, sharedCapacity = 0;
  std::optional<LayoutExchange> matrixResultExchange;
  double matrixIterationNs = 0., matrixReturnNs = 0.;
  IDs matrixOperandIds;
  int64_t matrixDotId = -1, matrixLoopId = -1;
  if (matrixDot) {
    const auto &staticDot = *matrixProjection.getArray("dots")->front().getAsObject();
    matrixDotId = *staticDot.getInteger("operation");
    matrixLoopId = *staticDot.getObject("direct_accumulator_carry")->getInteger("loop");
    const auto &operands = *staticDot.getObject("conditional_operand_transport");
    for (auto side : {"lhs", "rhs"})
      matrixOperandIds.insert(*operands.getObject(side)->getInteger("conversion_operation"));
    auto execution = summarizeMmacExecution(module, matrixProjection, expanded, false);
    if (!execution.getBoolean("available").value_or(false))
      return fail(execution.getString("failure").value_or("matrix execution unavailable"));
    const auto *placement = execution.getObject("unpipelined_operand_membar");
    if (!placement || !placement->getBoolean("available").value_or(false))
      return fail(placement ? placement->getString("failure").value_or("matrix synchronization unavailable")
                            : "matrix synchronization unavailable");
    auto phases = planMmacStagingPhases(profile, staticDot, *placement, error);
    if (!phases)
      return fail(error);
    auto scenario = profile.narrowLdsCredits ? MmacReadScenario::BoundedLayoutOrder
                                            : MmacReadScenario::WholeBatch;
    MmacWaveOperands waveOperands;
    std::array inputs{matrixDot.getA(), matrixDot.getB()};
    for (auto [index, value] : llvm::enumerate(inputs)) {
      const auto &operand = *operands.getObject(index == 0 ? "lhs" : "rhs");
      auto route = operand.getString("if_conversion_survives");
      if (route == "lds_staging")
        continue;
      if (operand.getObject("matrix_source_alternative"))
        return fail("non-LDS matrix operand requires an unambiguous early source layout");
      auto convert = value.getDefiningOp<tt::gpu::ConvertLayoutOp>();
      auto src = mlir::cast<mlir::RankedTensorType>(convert.getSrc().getType());
      auto encoding = tt::gpu::DotOperandEncodingAttr::get(module.getContext(), index,
          matrixResultType.getEncoding(), *staticDot.getInteger("operand_k_width"));
      auto dst = mlir::RankedTensorType::get(src.getShape(), src.getElementType(), encoding);
      if (route == "register" && mlir::cvtReordersRegisters(src, dst)) {
        waveOperands[index] = LayoutExchange{};
      } else if (route == "wave_shuffle" && mlir::cvtNeedsWarpShuffle(src, dst)) {
        auto exchange = planLayoutExchange(src, dst, false, profile, ownershipPointBudget, error);
        if (!exchange || exchange->write || exchange->waveStages.empty())
          return fail("matrix wave operand: " + (error.empty() ? "unpriced wave route" : error));
        waveOperands[index] = std::move(exchange);
      } else {
        return fail("matrix operand transport differs from its early layout proof");
      }
    }
    auto core = scheduleMmacConsumers(profile, staticDot, *phases,
                                     execution.getArray("dot_instances")->size(), scenario, &waveOperands);
    if (!core.getBoolean("available").value_or(false))
      return fail(core.getString("failure").value_or("matrix core schedule unavailable"));
    matrixIterationNs = *core.getNumber("iteration_ns");
    if (!mlir::cvtReordersRegisters(matrixResultType, matrixDot.getType())) {
      matrixResultExchange = planLayoutExchange(matrixResultType, matrixDot.getType(),
                                                false, profile, ownershipPointBudget, error);
      if (!matrixResultExchange)
        return fail("matrix return conversion: " + error);
      if (matrixResultExchange->write) {
        auto write = priceSynchronousSharedBatch(profile, *matrixResultExchange->write, false, warps);
        auto read = priceSynchronousSharedBatch(profile, *matrixResultExchange->read, true, warps);
        if (!write || !read)
          return fail("matrix return conversion LDS geometry is outside the calibrated batch profile");
        auto repetitions = matrixResultExchange->repetitions;
        matrixReturnNs = repetitions * (*write + *read);
        if (!matrixResultExchange->waveSync)
          matrixReturnNs += (2 * repetitions - 1) * h.parameters.at("barrier_latency");
      } else {
        for (const auto &stage : matrixResultExchange->waveStages)
          matrixReturnNs += stage.price.completion + (stage.groups - 1) * stage.price.issue;
      }
    }
    sharedCapacity = *placement->getInteger("operand_staging_peak_bytes");
    if (matrixResultExchange)
      sharedCapacity = std::max(sharedCapacity, matrixResultExchange->scratchBytes);
    for (const auto &[op, exchange] : exchangePlans)
      sharedCapacity = std::max(sharedCapacity, exchange.scratchBytes);
    if (warps * h.waveSize > h.resources.at("max_threads_per_cta") ||
        warps > h.resources.at("max_waves_per_cu") ||
        sharedCapacity > h.resources.at("shared_bytes_per_cu"))
      return fail("matrix kernel exceeds one CTA's wave or shared-memory bounds");
    resident = 1;
    result["capacity"] = Object{{"available", true}, {"resident_ctas_per_cu", resident},
        {"shared_bytes_per_cta", sharedCapacity}, {"policy", "single-round one CTA per CU scenario"}};
    result["matrix_kernel"] = Object{{"core", std::move(core)},
        {"iterations", int64_t(execution.getArray("dot_instances")->size())},
        {"result_conversion", matrixResultExchange ? matrixResultExchange->route() : "register"},
        {"result_conversion_ns", matrixReturnNs},
        {"result_conversion_scratch_bytes", matrixResultExchange ? matrixResultExchange->scratchBytes : 0}};
  } else {
    if (!report.getBoolean("ownership_complete").value_or(false))
      return fail("complete distributed ownership required");
    if (profile.regionPricing && (!regionForwarding.empty() || !regionExternVariants.empty())) {
      auto *resources = report.getObject("resources");
      auto *prior = resources ? resources->getObject("shared_plan") : nullptr;
      if (!prior || !prior->getBoolean("available").value_or(false)) {
        if (!resources) return fail("region resource evidence missing original analysis");
        auto updated = analyzeEarlyRegionResources(module, *report.getArray("communication_requirements"),
                                                    *report.getArray("reduction_requirements"));
        auto *shared = updated.getObject("shared_plan");
        if (!shared) return fail("region resource recovery did not return shared plan");
        auto *receipt = result.getObject("layout_region_pricing");
        (*receipt)["shared_plan_recovered"] = shared->getBoolean("available").value_or(false);
        if (auto *rejected = shared->getArray("unsupported"))
          (*receipt)["residual_shared_unsupported"] = Array(*rejected);
        (*resources)["shared_plan"] = Object(*shared);
      }
    }
    auto capacity = estimateEarlyCapacity(report, profile.hardware, grid);
    if (!capacity.getBoolean("available").value_or(false)) return fail(capacity.getString("failure").value_or("capacity unavailable"));
    auto *scenarios = capacity.getObject("scenarios");
    auto *selected = scenarios ? scenarios->getObject("unpacked:current_attributes") : nullptr;
    if (!selected || !selected->getBoolean("available").value_or(false)) {
      if (profile.unifiedPolicy) {
        Object attempted{{"domain", "capacity"}, {"scenario", "unpacked:current_attributes"},
                         {"duration_available", false}, {"hardware_failure_claimed", false}};
        if (selected)
          attempted["attempt"] = Object(*selected);
        result["service_gap"] = std::move(attempted);
      }
      return fail("conservative current-attribute capacity unavailable");
    }
    resident = *selected->getInteger("resident_ctas_per_cu");
    sharedCapacity = selected->getInteger("shared_bytes_per_cta").value_or(0);
    result["capacity"] = std::move(capacity);
  }
  result["input_sha256"] = report.getString("input_sha256")->str();
  Rows nodes,values; std::map<int64_t,std::vector<int64_t>> staticWork;
  for (auto &v : *report.getArray("nodes")) { auto *row=v.getAsObject(); nodes[*row->getInteger("id")]=row; }
  for (auto &v : *report.getArray("values")) {
    auto *row=v.getAsObject();values[*row->getInteger("id")]=row;
    if (matrixDot && row->getBoolean("ownership_available") == false &&
        !matrixOperandIds.count(row->getInteger("producer").value_or(-1)))
      return fail("matrix scenario only replaces the proved dot operand ownership");
    if (auto *counts=row->getArray("register_groups_per_wave"))
      if (counts->size()!=size_t(warps)) return fail("value encoding has a different warp extent from the launch");
  }
  for (auto &[id,node] : nodes) staticWork[id]=groups(*node,values,warps);
  llvm::DenseSet<unsigned> executedIDs;
  llvm::DenseSet<mlir::Operation *> executed;
  bool accountInvariant = !useControl && profile.invariantGridDeviceAccounting != Profile::InvariantGridDeviceAccounting::Regular;
  bool accountInvariantOnce = !useControl && profile.invariantGridDeviceAccounting == Profile::InvariantGridDeviceAccounting::Once;
  if (matrixDot)
    positiveInstances = readScoreInstances(*expanded.getArray("tasks"));
  if (scalarBranchScenario || accountInvariant)
    for (const auto *instances : {&positiveInstances, &negativeInstances})
      for (const auto &task : *instances)
        executedIDs.insert(task.operation);
  llvm::DenseMap<mlir::Operation *,unsigned> operationIDs;
  std::vector<mlir::Operation *> semanticOperations;
  llvm::SmallDenseSet<unsigned, 4> registerAliasLoads;
  const auto llvmOpt = mlir::triton::tools::getStrEnv("DISABLE_LLVM_OPT");
  const bool ordinaryLLVMPipeline = (llvmOpt.empty() || llvmOpt == "0") &&
      mlir::triton::tools::getStrEnv("LLVM_PASS_PLUGIN_PATH").empty() &&
      !mlir::triton::tools::getBoolEnv("TRITON_ENABLE_ASAN");
  launch_argument::Scope launchArgumentScope;
  int64_t modeledLaunchArgumentPackets = 0, forwardedLaunchArgumentReads = 0;
  // Exact typed services have precedence over a conditional joint-wait
  // scenario. The graph and the inventory must make the same choice.
  const bool priceLaunchArgument = profile.launchArguments &&
      !profile.prices.count("tt.get_num_programs|->scalar:i32");
  if (priceLaunchArgument) {
    launchArgumentScope = launch_argument::classify(
        module, ordinaryLLVMPipeline, total, cus, warps);
    if (!launchArgumentScope.reads.empty()) {
      result["launch_argument_pricing"] = launch_argument::evidence(
          launchArgumentScope, *profile.launchArguments, warps);
      if (launchArgumentScope.applicable())
        restrictDeployment("launch-argument-warm-joint-unvalidated", false);
    }
  }
  IDs lowRegisterWordTruncations;
  llvm::DenseSet<unsigned> ldsAliases, ldsAtomics, ldsStores;
  llvm::DenseSet<unsigned> waveCacheLoads;
  std::map<int64_t, std::string> specializedKeys;
  const bool priceDivRemPair = profile.prices.count(narrowDivRemKey.str());
  const bool priceNarrowDivision = priceDivRemPair || profile.prices.count(narrowQuotientKey.str()) ||
                                   profile.prices.count(narrowRemainderKey.str());
  const bool priceScalarSignExtendedSge = profile.prices.count(scalarSignExtendedSgeKey.str());
  auto divisionBounds = priceNarrowDivision
      ? inferEarlyDivRemBounds(module, scalarContext, grid)
      : llvm::DenseMap<mlir::Operation *, EarlyDivRemBounds>{};
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    auto id = operationIDs.size();
    operationIDs[op] = id;
    if (profile.semanticLocalPricing || profile.unifiedPolicy)
      semanticOperations.push_back(op);

    if (profile.foldRegisterAliases && ordinaryLLVMPipeline &&
        mlir::triton::hcugpu::hasFourBufferLoadRegisterReplicas(
            mlir::dyn_cast<mlir::triton::hcugpu::BufferLoadOp>(op)))
      registerAliasLoads.insert(id);
    if (executedIDs.contains(id))
      executed.insert(op);
    if (h.target == "gfx936" && mlir::isa<mlir::arith::TruncIOp>(op)) {
      auto dst = localPointwiseTensor(*op);
      if (dst && dst.getElementType().isInteger(32) &&
          mlir::getElementTypeOrSelf(op->getOperand(0)).isInteger(64))
        lowRegisterWordTruncations.insert(id);
    }
    if (auto load = mlir::dyn_cast<mlir::triton::LoadOp>(op);
        profile.retainWaveReadSegments && load && !load.getIsVolatile() &&
        load.getCache() == mlir::triton::CacheModifier::NONE &&
        load.getEvict() == mlir::triton::EvictionPolicy::NORMAL) {
      auto pointer = mlir::dyn_cast<mlir::triton::PointerType>(
          mlir::getElementTypeOrSelf(load.getPtr().getType()));
      if (pointer && pointer.getAddressSpace() == 1)
        waveCacheLoads.insert(id);
    }
    if (auto variant = earlyPointwiseServiceVariant(op); !variant.empty())
      specializedKeys.emplace(id, serviceKey(*nodes.at(id), values) + variant.str());
    if (auto variant = regionExternVariants.find(id); variant != regionExternVariants.end()) {
      auto key = serviceKey(*nodes.at(id), values) + variant->second.str();
      if (ordinaryLLVMPipeline && region_pricing::hasUnitFastDivideNumerator(op))
        key += "|lowering=reciprocal";
      specializedKeys.emplace(id, std::move(key));
    }
    if (op->getName().getStringRef() == "tle.local_pointers" && op->getNumResults() == 1) {
      auto pointer = describeEarlyLdsPointer(op->getResult(0));
      if (pointer) {
        ldsAliases.insert(operationIDs.lookup(pointer->allocation.getDefiningOp()));
        llvm::APInt constant;
        if (mlir::matchPattern(pointer->indices, mlir::m_ConstantInt(&constant)))
          ldsAliases.insert(id);
        else if (mlir::isa<mlir::RankedTensorType>(pointer->indices.getType()))
          specializedKeys.emplace(id, "lds.local_pointer|i32|word_shift");
      }
    }
    if (hasEarlyLdsAtomicContract(op))
      ldsAtomics.insert(id);
    if (hasEarlyLdsStoreContract(op))
      ldsStores.insert(id);
    if (auto found = waveScans.find(op); found != waveScans.end())
      specializedKeys.emplace(id, found->second);
    if (auto compare = mlir::dyn_cast<mlir::arith::CmpFOp>(op)) {
      auto key = serviceKey(*nodes.at(id), values) + "|predicate=" +
                 mlir::arith::stringifyCmpFPredicate(compare.getPredicate()).str();
      if (profile.prices.count(key))
        specializedKeys.emplace(id, std::move(key));
    }
    if (auto conversion = mlir::dyn_cast<tt::FpToFpOp>(op)) {
      if (auto rounding = conversion.getRounding()) {
        auto key = serviceKey(*nodes.at(id), values) + "|rounding=" +
                   tt::stringifyRoundingMode(*rounding).str();
        if (profile.prices.count(key))
          specializedKeys.emplace(id, std::move(key));
      }
    }
    if (priceScalarSignExtendedSge) {
      auto compare = mlir::dyn_cast<mlir::arith::CmpIOp>(op);
      if (compare && compare.getPredicate() == mlir::arith::CmpIPredicate::sge &&
          isSignExtendedUniformI32(compare.getLhs()) && isSignExtendedUniformI32(compare.getRhs()))
        specializedKeys.emplace(id, scalarSignExtendedSgeKey.str());
    }
    if (mlir::isa<mlir::arith::RemSIOp, mlir::arith::DivSIOp>(op)) {
      auto divisor = signedArithmeticDivisor(op->getOperand(1));
      if (!divisor.empty()) {
        auto signature = serviceKey(*nodes.at(id), values);
        if (usesNarrowSignedDivision(op, divisionBounds)) {
          auto key = signature + narrowDivisorSuffix.str();
          if (profile.prices.count(key)) {
            specializedKeys.emplace(id, std::move(key));
            return;
          }
        }
        auto key = signature + "|divisor=" + divisor;
        // A scalar i64 calculation with an explicitly sign-extended i32 input
        // and a positive i32 power-of-two divisor has a separate SALU path.
        auto numerator = op->getOperand(0).getDefiningOp<mlir::arith::ExtSIOp>();
        if (numerator && op->getOperand(0).getType().isInteger(64) &&
            numerator.getIn().getType().isInteger(32)) {
          auto power = scalarPowerOfTwo(op->getOperand(1));
          if (power && *power <= INT32_MAX) {
            auto narrow = key + "|numerator=scalar_i32_sext";
            if (profile.prices.count(narrow)) {
              specializedKeys.emplace(id, std::move(narrow));
              return;
            }
          }
        }
        if (profile.prices.count(key)) {
          specializedKeys.emplace(id, std::move(key));
          return;
        }
      }
      auto family = literalDivisorClass(op->getOperand(1));
      if (!family.empty()) {
        auto key = serviceKey(*nodes.at(id), values) + family;
        if (profile.prices.count(key))
          specializedKeys.emplace(id, std::move(key));
      }
    }
    if (auto multiply = mlir::dyn_cast<mlir::arith::MulIOp>(op)) {
      std::string operand;
      if (splatSignedI32Argument(multiply.getLhs()) ||
          splatSignedI32Argument(multiply.getRhs())) {
        operand = "splat_scalar_i32_arg_sext";
      } else {
        auto constant = integerSplatPowerOfTwo(multiply.getRhs(), 64);
        if (!constant) constant = integerSplatPowerOfTwo(multiply.getLhs(), 64);
        if (constant) {
          operand = "splat_pow2_" + std::to_string(*constant);
        } else {
          constant = integerSplatValue(multiply.getRhs(), 64);
          if (!constant) constant = integerSplatValue(multiply.getLhs(), 64);
          if (constant && (*constant > 1 || *constant < -1))
            operand = "splat_i64_" + std::to_string(*constant);
        }
      }
      if (!operand.empty()) {
        auto key = serviceKey(*nodes.at(id), values) + "|operand=" + operand;
        if (profile.prices.count(key))
          specializedKeys.emplace(id, std::move(key));
      }
    }
    if (useScalarMemory) {
      if (auto extension = mlir::dyn_cast<mlir::arith::ExtFOp>(op)) {
        auto load = extension.getIn().getDefiningOp<mlir::triton::LoadOp>();
        if (load && extension.getIn().getType().isBF16() &&
            extension.getType().isF32()) {
          auto key = serviceKey(*nodes.at(id), values) +
                     (load.getMask() ? "|masked_load" : "|plain_load");
          if (profile.prices.count(key))
            specializedKeys.emplace(id, std::move(key));
        }
      }
    }
  });
  if (h.target == "gfx936" && h.waveSize == 64 &&
      (warps == 1 || warps == 2 || warps == 4 || warps == 8)) {
    auto suffix = "|consumer=masked_i64_row_index|waves=" + std::to_string(warps);
    const std::array keys = {
        "arith.cmpi|scalar:i64,scalar:i64->scalar:i1|predicate=sge_zero" + suffix,
        "arith.cmpi|scalar:i64,scalar:i64->scalar:i1|predicate=slt_entry_i32_sext" + suffix,
        "arith.andi|scalar:i1,scalar:i1->scalar:i1|operands=wave64_sgpr_masks" + suffix};
    if (llvm::all_of(keys, [&](const std::string &key) { return profile.prices.count(key); })) {
      module.walk([&](mlir::arith::AndIOp op) {
        if (auto guard = maskedIndexRangePredicate(op)) {
          for (size_t i = 0; i < guard->size(); ++i)
            specializedKeys.emplace(operationIDs.lookup((*guard)[i]), keys[std::min(i, keys.size() - 1)]);
        }
      });
    }
  }
  const bool useRegisterDependencies = !profile.registerDependencySource.empty();
  IDs scalarGuards, bundledComparisons, compareSelectMembers;
  bool pricesSharedGuard = false;
  if (profile.prices.count(scalarGuardKey.str())) {
    module.walk([&](mlir::arith::AndIOp op) {
      if (auto comparisons = scalarGuardComparisons(op)) {
        pricesSharedGuard |= !op.getResult().hasOneUse();
        scalarGuards.insert(operationIDs.lookup(op));
        for (auto *comparison : *comparisons)
          bundledComparisons.insert(operationIDs.lookup(comparison));
      }
    });
  }
  module.walk([&](mlir::arith::SelectOp op) {
    if (auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(op.getResult().getType())) {
      if (auto splat = op.getCondition().getDefiningOp<mlir::triton::SplatOp>();
          tensor.getElementType().isInteger(64) && splat && splat.getSrc().getType().isInteger(1)) {
        auto id = operationIDs.lookup(op);
        auto key = serviceKey(*nodes.at(id), values) + "|predicate=scalar_splat";
        if (profile.prices.count(key))
          specializedKeys.emplace(id, std::move(key));
      }
    }
    auto bundle = compareSelectBundle(op);
    if (!bundle)
      return;
    auto id = operationIDs.lookup(op);
    auto key = serviceKey(*nodes.at(id), values) + bundle->suffix.str();
    if (!profile.prices.count(key))
      return;
    specializedKeys.emplace(id, std::move(key));
    compareSelectMembers.insert(operationIDs.lookup(bundle->compare));
    if (bundle->widening)
      compareSelectMembers.insert(operationIDs.lookup(bundle->widening));
  });
  mlir::Block *straightLineBody = nullptr;
  mlir::Block *registerBody = nullptr;
  mlir::Block *issueOrderBody = nullptr;
  if ((profile.storeConsumerWaves || useRegisterDependencies || priceDivRemPair ||
       !profile.waveIssueOrderSource.empty()) &&
      warps > 0 && warps <= 64) {
    auto functions = module.getOps<mlir::triton::FuncOp>();
    if (std::distance(functions.begin(), functions.end()) == 1) {
      auto &body = (*functions.begin()).getBody();
      if (body.hasOneBlock()) {
        if (llvm::none_of(body.front(), [](mlir::Operation &op) {
              return op.getNumRegions() != 0;
            }))
          straightLineBody = &body.front();
        if ((profile.registerReductionInputs || !profile.waveIssueOrderSource.empty()) &&
            llvm::all_of(body.front(), [&](mlir::Operation &op) {
              return !op.getNumRegions() || reductionPlans.count(&op);
            })) {
          if (profile.registerReductionInputs)
            registerBody = &body.front();
          if (!profile.waveIssueOrderSource.empty() && !profile.loopLocalWaveIssueOrder)
            issueOrderBody = &body.front();
        }
      }
    }
  }
  if (!registerBody)
    registerBody = straightLineBody;
  std::map<int64_t, RegisterView> viewRegisters;
  llvm::SmallVector<mlir::Operation *> registerOperations;
  const bool usePacketRegisterPlan = profile.bufferBatchProgress || !registerAliasLoads.empty();
  if (usePacketRegisterPlan) {
    module.walk([&](mlir::Operation *op) {
      registerOperations.push_back(op);
      if (auto mapping = localViewRegisters(*op); !mapping.empty())
        if (auto *producer = op->getOperand(0).getDefiningOp())
          viewRegisters.emplace(operationIDs.lookup(op),
                                RegisterView{operationIDs.lookup(producer), std::move(mapping)});
    });
  } else if (useRegisterDependencies && registerBody) {
    for (auto &op : *registerBody)
      registerOperations.push_back(&op);
  }
  auto registerPlan = registerInputs(registerOperations, operationIDs, viewRegisters,
                                     usePacketRegisterPlan);
  llvm::DenseMap<int64_t, const Price *> packedBufferLoads;
  if (profile.bufferBatchProgress && rowActivity &&
      profile.prices.count(packedCompareKey.str()) && profile.prices.count(packedAndKey.str()) &&
      profile.prices.count(packedSelectKey.str()) && profile.prices.count(packedSelectAfterAndKey.str())) {
    module.walk([&](tt::hcugpu::BufferLoadOp op) {
      if (op.getOther())
        return;
      PackedMaskPlan plan;
      unsigned budget = 64;
      collectPackedMask(op.getMask(), plan, budget);
      if (plan.comparisons.empty() || !budget)
        return;
      auto selectKey = mlir::isa_and_nonnull<mlir::arith::AndIOp>(op.getMask().getDefiningOp())
          ? packedSelectAfterAndKey : packedSelectKey;
      packedBufferLoads[operationIDs.lookup(op)] = &profile.prices.at(selectKey.str());
      for (auto *compare : plan.comparisons)
        specializedKeys[operationIDs.lookup(compare)] = packedCompareKey.str();
      for (auto *intersection : plan.intersections)
        specializedKeys[operationIDs.lookup(intersection)] = packedAndKey.str();
    });
  }
  IDs bundledBf16Widenings;
  auto packedBf16AbsWiden = profile.prices.find(packedBf16AbsWidenKey.str());
  if (declaredStage == layoutTuningStage && h.target == "gfx936" && h.waveSize == 64 &&
      packedBf16AbsWiden != profile.prices.end() &&
      packedBf16AbsWiden->second.pipeline == "valu") {
    tt::HCU::ModuleAxisInfoAnalysis axes(module);
    Array bundles;
    module.walk([&](mlir::arith::ExtFOp op) {
      auto bundle = matchPackedBf16AbsWiden(op, axes, warps);
      if (!bundle)
        return;
      auto absolute = operationIDs.lookup(bundle->absolute);
      auto extension = operationIDs.lookup(op);
      if (!llvm::all_of(staticWork.at(absolute), [&](int64_t count) { return count == bundle->registers; }) ||
          staticWork.at(absolute) != staticWork.at(extension))
        return;
      specializedKeys[absolute] = packedBf16AbsWidenKey.str();
      bundledBf16Widenings.insert(extension);
      bundles.push_back(Object{{"absolute", int64_t(absolute)},
          {"included_widening", int64_t(extension)},
          {"source_load", int64_t(operationIDs.lookup(bundle->load))},
          {"base_alignment_bytes", bundle->baseAlignment},
          {"vector_elements", int64_t(bundle->vectorElements)},
          {"mask_alignment_elements", int64_t(bundle->maskAlignment)},
          {"registers_per_lane", bundle->registers}});
    });
    if (!bundles.empty())
      result["packed_bf16_abs_widen"] = std::move(bundles);
  }
  llvm::DenseSet<int64_t> orderedWaveOperations;
  auto collectOrderedWaveOperation = [&](mlir::Operation &op) {
    if (!profile.bufferConcurrencyPrices.empty() &&
        mlir::isa<tt::hcugpu::BufferLoadOp, tt::hcugpu::BufferStoreOp>(op)) {
      orderedWaveOperations.insert(operationIDs.lookup(&op));
      return;
    }
    mlir::Type address;
    if (auto load = mlir::dyn_cast<mlir::triton::LoadOp>(op))
      address = load.getPtr().getType();
    else if (auto store = mlir::dyn_cast<mlir::triton::StoreOp>(op))
      address = store.getPtr().getType();
    if (auto tensor = mlir::dyn_cast_if_present<mlir::RankedTensorType>(address)) {
      auto pointer = mlir::dyn_cast<mlir::triton::PointerType>(tensor.getElementType());
      if (pointer && pointer.getAddressSpace() == 1)
        orderedWaveOperations.insert(operationIDs.lookup(&op));
    } else if (localPointwiseTensor(op, profile.semanticLocalPricing))
      orderedWaveOperations.insert(operationIDs.lookup(&op));
  };
  if (issueOrderBody)
    for (auto &op : *issueOrderBody)
      collectOrderedWaveOperation(op);
  llvm::DenseMap<int64_t, mlir::Block *> loopIssueBlocks;
  if (profile.loopLocalWaveIssueOrder)
    module.walk([&](mlir::Operation *op) {
      auto *owner = op->getParentOp();
      if (!mlir::isa_and_nonnull<mlir::scf::ForOp>(owner))
        return;
      do {
        owner = owner->getParentOp();
      } while (mlir::isa_and_nonnull<mlir::scf::ForOp>(owner));
      if (mlir::isa_and_nonnull<mlir::triton::FuncOp>(owner)) {
        loopIssueBlocks[operationIDs.lookup(op)] = op->getBlock();
        collectOrderedWaveOperation(*op);
      }
    });
  const bool waveIssueEnabled = issueOrderBody ||
      (profile.loopLocalWaveIssueOrder && !orderedWaveOperations.empty());
  struct RowInputPlan {
    int64_t producer;
    int64_t registersPerLane;
    std::vector<llvm::SmallVector<int32_t>> packets;
  };
  std::map<int64_t, RowInputPlan> rowInputPlans;
  if (profile.registerReductionInputs && registerBody) {
    for (const auto &[op, reduction] : reductionPlans) {
      if (reduction.rowPackets <= 1)
        continue;
      auto value = op->getOperand(0);
      auto *producer = value.getDefiningOp();
      if (!producer || producer->getBlock() != registerBody ||
          !(mlir::isa<mlir::triton::LoadOp>(producer) || localPointwiseTensor(*producer)))
        continue;
      auto layout = mlir::triton::gpu::toLinearLayout(mlir::cast<mlir::RankedTensorType>(value.getType()));
      auto reg = mlir::StringAttr::get(op->getContext(), "register");
      auto count = layout.getInDimSize(reg);
      auto axis = mlir::cast<mlir::triton::ReduceOp>(op).getAxis();
      auto packets = getRowPacketRegisters(layout, op->getContext(), axis);
      if (int64_t(packets.size()) != reduction.rowPackets ||
          llvm::any_of(packets, [&](const auto &entry) {
            return int64_t(entry.second.size()) != reduction.localSteps + 1;
          }))
        continue;
      auto producerId = operationIDs.lookup(producer);
      registerPlan[producerId].count = count;
      RowInputPlan plan{producerId, count, {}};
      for (auto &[_, registers] : packets)
        plan.packets.push_back(std::move(registers));
      rowInputPlans.emplace(operationIDs.lookup(op), std::move(plan));
    }
  }
  std::map<int64_t, int64_t> pairedDivRem;
  if (straightLineBody) {
    for (auto it = straightLineBody->begin(); it != straightLineBody->end(); ++it) {
      auto *first = &*it;
      bool quotient = mlir::isa<mlir::arith::DivSIOp>(first);
      if ((!quotient && !mlir::isa<mlir::arith::RemSIOp>(first)) ||
          first->getResult(0).use_empty())
        continue;
      auto next = std::next(it);
      if (next == straightLineBody->end() ||
          !(quotient ? mlir::isa<mlir::arith::RemSIOp>(*next) : mlir::isa<mlir::arith::DivSIOp>(*next)) ||
          next->getResult(0).use_empty() ||
          first->getResult(0).getType() != next->getResult(0).getType() ||
          !llvm::equal(first->getOperands(), next->getOperands()))
        continue;
      int64_t primary = operationIDs.lookup(first), secondary = operationIDs.lookup(&*next);
      std::string joint;
      if (priceDivRemPair && usesNarrowSignedDivision(first, divisionBounds)) {
        joint = narrowDivRemKey.str();
      } else {
        // Only combine consecutive operations with two live results. A pair
        // is an independently priced service, never a free remainder.
        auto family = literalDivisorClass(first->getOperand(1));
        if (family.empty())
          continue;
        auto type = typeKey(*values.at(*nodes.at(primary)->getArray("outputs")->front().getAsInteger()));
        joint = "arith.divrem|" + type + "," + type + "->" + type + "," + type + family;
        if (!profile.prices.count(joint))
          continue;
      }
      specializedKeys[primary] = std::move(joint);
      pairedDivRem.emplace(secondary, primary);
      it = next;
    }
  }
  std::map<int64_t, LayoutExchange> exchanges;
  for (auto &[op, plan] : exchangePlans)
    exchanges.emplace(operationIDs.lookup(op), std::move(plan));
  Array exchangeRows;
  bool hasLdsExchange = false;
  for (const auto &[id, plan] : exchanges) {
    Object row{{"operation", id}, {"route", plan.route()}};
    if (plan.write) {
      hasLdsExchange = true;
      if (plan.scratchBytes > sharedCapacity)
        return fail("layout exchange allocation disagrees with shared capacity");
      auto side = [&](const SharedSide &phase) {
        Object result{{"lane_bytes", phase.laneBytes}, {"groups_per_wave", phase.groupsPerWave},
                      {"bank_rounds", phase.bankRounds}};
        if (profile.exchangeCapacityDiagnostic) {
          if (phase.phaseGeometry)
            result["phase_geometry"] = Object(*phase.phaseGeometry);
          else
            result["phase_geometry"] = Object{{"available", false},
                {"reason", "padded LDS transfer has no proved phase-owner projection"}};
        }
        if (phase.rawBankRounds) {
          result["peak_logical_bank_rounds"] = phase.rawBankRounds;
          result["dynamic_padding_address"] = phase.paddingAddress.has_value();
        }
        return result;
      };
      row["write"] = side(*plan.write);
      row["read"] = side(*plan.read);
      row["repetitions"] = plan.repetitions;
      row["scratch_bytes"] = plan.scratchBytes;
      row["scope"] = plan.waveSync ? "wave" : "cta";
      row["synchronization_points"] = 2 * plan.repetitions - 1;
      row["cta_barriers"] = plan.waveSync ? 0 : 2 * plan.repetitions - 1;
      if (plan.padded) {
        row["unpadded_row_stride_elements"] = plan.rowStride;
        row["padding_per_row_elements"] = plan.paddingElements;
      }
    } else {
      Array stages;
      for (const auto &stage : plan.waveStages)
        stages.push_back(Object{{"mechanism", stage.mechanism}, {"word_groups_per_wave", stage.groups}});
      row["stages"] = std::move(stages);
    }
    exchangeRows.push_back(std::move(row));
  }
  if (!profile.exchangeSource.empty())
    result["layout_exchange"] = Object{{"source", profile.exchangeSource},
        {"geometry_source", "LinearLayout, native shuffle decomposition and HCU LDS scratch geometry"},
        {"exact_instruction_count", false}, {"operations", std::move(exchangeRows)}};
  // For the sign scenario the expansion identifies the executed operations
  // for every CTA. Prove translation only for those accesses, while keeping
  // residency based on the entire statically compiled kernel.
  const auto *memoryScope = scalarBranchScenario ? &executed : nullptr;
  bool gridMemoryReusable = !loopGroups && ldsAtomics.empty() && ldsStores.empty() &&
      proveEarlyGridMemoryGeometry(module, scalarContext, grid,
      h.resources.at("memory_segment_bytes"), 16, useScalarMemory, memoryScope,
      profile.validUniformBufferTranslation);
  unsigned memoryPeriod = gridMemoryReusable ? 1 : 0;
  if (!loopGroups && ldsAtomics.empty() && ldsStores.empty() &&
      !memoryPeriod && profile.periodicMemoryGeometry) {
    memoryPeriod = proveEarlyPeriodicGridMemoryGeometry(module, scalarContext, grid,
        h.resources.at("memory_segment_bytes"), 16, useScalarMemory,
        profile.uniformLoadGuard, memoryScope, profile.validUniformBufferTranslation);
    gridMemoryReusable = memoryPeriod == 1;
  }
  result["grid_memory_geometry_reuse_proved"] = gridMemoryReusable;
  if (profile.periodicMemoryGeometry && memoryPeriod)
    result["grid_memory_period_x"] = int64_t(memoryPeriod);
  llvm::DenseSet<int64_t> invariantGridReads;
  if (accountInvariant && gridMemoryReusable && !mixture && !scalarBranchScenario) {
    for (auto *op : proveEarlyInvariantGridBufferReads(module, scalarContext, grid,
             h.resources.at("memory_segment_bytes"), executed))
      invariantGridReads.insert(operationIDs.lookup(op));
  }
  const bool diagnoseBufferServiceDomain = profile.unifiedPolicy && !collectPriceKeys;
  std::map<int64_t, buffer_service_domain::PaidBatches> bufferServiceDomains;
  std::map<int64_t, buffer_service_domain::ReadAddressReuse> bufferReuseDomains;
  // Reuse already-proved invariant reads from the existing experiment.
  // The diagnostic never adds that experiment's device-byte adjustment.
  if (diagnoseBufferServiceDomain)
    for (auto id : invariantGridReads)
      bufferReuseDomains.emplace(id, buffer_service_domain::ReadAddressReuse{{total, 1, true}, true});
  llvm::DenseMap<int64_t, PrivateRevisitRead> privateRevisitReads;
  const bool simpleAffineReadScope = !mixture && !scalarBranchScenario &&
      !matrixDot && !profile.bufferReadWindows;
  // The existing private-revisit pricing gate remains a whole-grid
  // geometry condition. One unrelated periodic store must not suppress
  // a direct read's separately proved affine diagnostic facts.
  const bool canPricePrivateRevisit = profile.privateBufferRevisit &&
      gridMemoryReusable && simpleAffineReadScope;
  const bool needsReuseProof = diagnoseBufferServiceDomain && total > 1 &&
      simpleAffineReadScope && !useControl && !loopGroups &&
      llvm::any_of(semanticOperations, [&](mlir::Operation *op) {
        return mlir::isa<tt::hcugpu::BufferLoadOp>(op) &&
               !invariantGridReads.contains(operationIDs.lookup(op));
      });
  if (canPricePrivateRevisit || needsReuseProof) {
    // Reuse the existing affine/mask/range proof. Address diagnostics
    // retain a weaker logical address fact when write isolation is absent;
    // the private-revisit service remains restricted to isolated reads.
    const auto readScope = needsReuseProof ? EarlyAffineReadScope::AddressDiagnostics
                                          : EarlyAffineReadScope::IsolatedService;
    for (const auto &[op, address] : proveEarlyAffineBufferReads(module, scalarContext,
             h.resources.at("memory_segment_bytes"), nullptr, readScope)) {
      const auto id = operationIDs.lookup(op);
      if (needsReuseProof && !bufferReuseDomains.count(id)) {
        auto fact = buffer_service_domain::describeAffineReuse(
            {grid[0], grid[1], grid[2]}, address.byteStride,
            address.firstByte, address.endByte);
        if (fact)
          bufferReuseDomains.emplace(id, buffer_service_domain::ReadAddressReuse{*fact, address.writeIsolationProved});
      }
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(op->getParentOp());
      if (canPricePrivateRevisit && address.writeIsolationProved && loop && !invariantGridReads.contains(id))
        privateRevisitReads.try_emplace(id, PrivateRevisitRead{
            address, loop->getBlock(), operationIDs.lookup(loop)});
    }
  }
  std::map<int64_t,Reduction> reductions;Array reductionRows;
  bool hasCrossWaveRows = false;
  for (auto &[op,r]:reductionPlans) {
    if (scalarBranchScenario && !executed.contains(op))
      continue;
    int64_t id=operationIDs.lookup(op);reductions[id]=r;
  }
  for (auto &[id,r]:reductions) {
    Array keys;
    if (r.localPlan) {
      for (const auto &component : r.localPlan->combine)
        keys.push_back(component.key);
    } else {
      if (r.localSteps)keys.push_back(r.localKey);
      if (r.lanes>1)keys.push_back(waveKey(r,r.lanes,false));
      if (r.waves>1)keys.push_back(waveKey(r,r.waves,true));
    }
    for (const auto &key : keys) {
      const bool missing = !profile.prices.count(key.getAsString()->str());
      if (collectPriceKeys)
        inventory.add("semantic_services", Array{key}, missing,
                      Object{{"operation", id}, {"semantic", "tt.reduce"}});
      else if (missing)
        return fail("missing typed reduction service: " + key.getAsString()->str());
    }
    Object row{{"operation",id},{"strategy","hcu-rank-one-local-wave-shared-v1"},
        {"local_serial_combines",r.localSteps},{"lanes_per_wave_group",r.lanes},
        {"unique_waves",r.waves},{"lane_stride",r.laneStride},{"scratch_bytes",r.scratchBytes},
        {"services",std::move(keys)},{"barriers",int64_t(r.waves>1?2:0)},
        {"geometry_source","pure ReduceOpHelper and LinearLayout; no lowering"},
        {"implementation_committed",false}};
    if (r.rowPackets) {
      row["strategy"] = r.rowLds.empty() ? "hcu-wave-local-row-packets-v1"
                                        : "hcu-cta-row-packets-lds-v1";
      row["register_packets_per_wave"] = r.rowPackets;
      row["simultaneous_rows_per_packet"] = r.rowsPerPacket;
      row["physical_waves"] = warps;
      row["profile_source"] = profile.rowReductionSource;
    }
    if (!r.rowLds.empty()) {
      hasCrossWaveRows = true;
      if (r.rowLds.size() != size_t(warps) || r.scratchBytes > sharedCapacity)
        return fail("row reduction LDS plan disagrees with launch ownership or shared capacity");
      auto counts = [&](const std::vector<RowLdsBatch> &batches) {
        Array result;
        for (const auto &batch : batches) {
          Object geometry{{"transferred_words", batch.transferredWords},
                          {"bank_rounds", batch.bankRounds}};
          if (profile.exchangeCapacityDiagnostic) {
            geometry["active_lanes"] = batch.activeLanes;
            geometry["nonempty_half_wave_phases"] = batch.nonemptyHalfWaves;
            geometry["sum_logical_bank_rounds"] = batch.sumBankRounds;
          }
          result.push_back(std::move(geometry));
        }
        return result;
      };
      Array waves;
      for (const auto &wave : r.rowLds)
        waves.push_back(Object{{"partial_store", counts(wave.partialStores)},
                               {"partial_read", counts(wave.partialLoads)},
                               {"merged_store", counts(wave.mergedStores)},
                               {"result_read", counts(wave.resultLoads)}});
      row["wave_lds_batches"] = std::move(waves);
    }
    if (r.localPlan) {
      row["strategy"] = "hcu-wave-typed-reduction-components-v1";
      row["local_reduction_pricing"] = reduction_local::receipt(*r.localPlan, profile,
          r.localSteps, std::max<int64_t>(1, r.rowPackets), r.lanes, r.laneStride);
      restrictDeployment("local-reduction-component-pricing-unvalidated");
    }
    if (r.sliceScalarWarpLocal) {
      row["slice_scalar_warp_local"] = Object{
          {"route", r.lanes == 1 ? "slice-register-fold" : "slice-warp-xor"},
          {"logical_axis_elements", (r.localSteps + 1) * r.lanes},
          {"unique_lanes", r.lanes}, {"physical_waves", warps},
          {"register_values_per_lane", r.localSteps + 1},
          {"lane_stride", r.laneStride}, {"scratch_bytes", int64_t(0)},
          {"barriers", int64_t(0)}, {"register_lane_coverage_proved", true},
          {"warp_replica_coverage_proved", true},
          {"new_price_added", false},
          {"component_price_used", r.localPlan.has_value()},
          {"exact_isa_instruction_count", false},
          {"target_candidate_timings_used", false}};
    }
    if (r.sliceScalarCrossWave) {
      auto key = waveKey(r, r.waves, true);
      Object anchor{{"key", key}};
      if (auto price = profile.prices.find(key); price != profile.prices.end()) {
        anchor["pipeline"] = price->second.pipeline;
        anchor["latency_ns"] = price->second.latency;
        anchor["rate_elements_per_ns_cu"] = price->second.rate;
      }
      if (auto provenance = profile.semanticPriceProvenance.find(key);
          provenance != profile.semanticPriceProvenance.end()) {
        anchor["anchor_status"] = provenance->second.first;
        anchor["anchor_source"] = provenance->second.second;
      }
      row["local_reduction_pricing"] = Object{{"route", "slice-canonical-scalar-cross-wave"},
          {"partial_words", r.waves}, {"scratch_bytes", r.scratchBytes},
          {"lanes_replicated", int64_t(64)}, {"physical_waves", warps},
          {"price_transfer", "existing rank-one scalar block reduction contract"},
          {"masked_merge_service", std::move(anchor)},
          {"evidence", "assumption"}, {"deployment_eligible", false},
          {"target_candidate_timings_used", false}};
      restrictDeployment("slice-scalar-reduction-transfer-unvalidated");
    }
    reductionRows.push_back(std::move(row));
  }
  result["reduction_implementations"]=std::move(reductionRows);
  std::map<int64_t, ScanDecomposition> scans;
  Array scanRows;
  bool hasScanScratch = false;
  for (const auto &[op, scan] : scanDecompositions) {
    if (scalarBranchScenario && !executed.contains(op))
      continue;
    auto id = int64_t(operationIDs.lookup(op));
    if (scan.scratchBytes > sharedCapacity)
      return fail("scan scratch disagrees with the current shared capacity");
    hasScanScratch |= scan.ldsRead.has_value();
    scans.emplace(id, scan);
  }
  for (const auto &[id, scan] : scans)
    scanRows.push_back(Object{{"operation", id},
        {"strategy", scan.ldsRead ? "hcu-wave-prefix-with-lds-carry"
                                 : "hcu-wave-prefix-with-register-carry"},
        {"elements_per_thread_chunk", scan.elementsPerChunk}, {"chunks_per_thread", scan.chunks},
        {"lanes_along_axis", scan.lanes}, {"lane_stride", scan.laneStride},
        {"waves_along_axis", scan.axisWaves}, {"parallel_rows_per_wave", scan.rowsPerWave},
        {"scratch_bytes", scan.scratchBytes}, {"scan_axis_blocks", scan.axisBlocks},
        {"measured_wave_prefix_endpoint", scan.measuredPrefix.has_value()},
        {"cta_barriers_inside_scan", scan.ldsRead ? 1 : 0}});
  if (!scanRows.empty()) {
    result["scan_decomposition"] = Object{
        {"implementation", "HCU blocked scan geometry from ScanLoweringHelper"},
        {"pricing", "BW1000 prefix, wave exchange, LDS and typed VALU profiles"},
        {"operations", std::move(scanRows)}};
    restrictDeployment("decomposed-scan-services-unvalidated");
  }
  std::map<int64_t, IDs> scratchReuseBefore;
  if (!useControl && profile.scratchReuseBarriers && warps > 1 &&
      llvm::none_of(nodes, [](const auto &entry) {
        return entry.second->getString("operation") == "scf.for";
      })) {
    // Capacity analysis already computed scratch offsets from immutable early
    // types. A scratch operation starts with a write and ends with a read.
    // Follow the HCU Membar scratch rule for overlapping intervals in a
    // straight-line body. An internal CTA barrier clears earlier intervals.
    auto *shared = report.getObject("resources")->getObject("shared_plan");
    std::map<int64_t, std::pair<int64_t, int64_t>> intervals;
    for (const auto &value : *shared->getArray("scenarios")) {
      const auto &scenario = *value.getAsObject();
      if (scenario.getString("name") != "current_attributes")
        continue;
      for (const auto &request : *scenario.getArray("scratch_requests")) {
        const auto &row = *request.getAsObject();
        auto start = *row.getInteger("offset");
        intervals.emplace(*row.getInteger("operation"),
                          std::make_pair(start, start + *row.getInteger("bytes")));
      }
      break;
    }
    IDs pending;
    for (auto &[id, node] : nodes) {
      if (node->getString("operation") == "ttg.local_barrier")
        pending.clear();
      auto interval = intervals.find(id);
      if (interval == intervals.end())
        continue;
      auto exchange = exchanges.find(id);
      auto reduction = reductions.find(id);
      auto scan = scans.find(id);
      bool ldsExchange = exchange != exchanges.end() && exchange->second.write.has_value();
      bool ldsReduction = reduction != reductions.end() && reduction->second.waves > 1;
      bool ldsScan = scan != scans.end() && scan->second.ldsRead.has_value();
      if (!ldsExchange && !ldsReduction && !ldsScan) {
        scratchReuseBefore.clear();
        break;
      }
      auto [start, end] = interval->second;
      bool overlap = llvm::any_of(pending, [&](int64_t prior) {
        auto [priorStart, priorEnd] = intervals.at(prior);
        return start < priorEnd && priorStart < end;
      });
      if (overlap)
        scratchReuseBefore.emplace(id, pending);
      if (overlap || ldsReduction || ldsScan || (ldsExchange && !exchange->second.waveSync))
        pending.clear();
      pending.insert(id);
    }
  }
  if (profile.scratchReuseBarriers) {
    Array rows;
    for (const auto &[id, pending] : scratchReuseBefore) {
      Array dependencies;
      for (auto prior : pending)
        dependencies.push_back(prior);
      rows.push_back(Object{{"before_operation", id},
                            {"prior_scratch_operations", std::move(dependencies)}});
    }
    result["scratch_reuse_barriers"] = std::move(rows);
  }
  const auto &primaryScenes = *expanded.getArray("scene_reports");
  int64_t freshMemoryAnalyses=*expanded.getInteger("fresh_memory_access_analyses");
  int64_t dynamicScenes = int64_t(total) * int64_t(primaryScenes.size());
  if (mixture) {
    freshMemoryAnalyses += *negativeExpansion.getInteger("fresh_memory_access_analyses");
    dynamicScenes = mixture->nonnegativeCTAs * int64_t(primaryScenes.size()) +
                    (int64_t(total) - mixture->nonnegativeCTAs) *
                        int64_t(negativeExpansion.getArray("scene_reports")->size());
  }
  if (loopGroups) {
    dynamicScenes = int64_t(primaryScenes.size()) * loopGroups->groupSizes.front();
    if (!useControl)
      result["static_loop_groups"] = Object{
          {"classes", int64_t(loopGroups->groupSizes.size())}, {"grid_ctas", total},
          {"shared_loop_bounds_and_steps", true}, {"runtime_tensor_contents_used", false}};
  }
  result["uniform_loop_control_priced"] = !loopGroups;
  const int64_t slotCount = cus * resident;
  // In the current memory scenarios, all cache discounts are operation-local
  // within one CTA. A proved x-phase class preserves a slot's service graph
  // if advancing one resident ring preserves x or its residue. At x wrap a
  // ring may remain aligned only when the width also divides into phases.
  const bool residentPhasesRepeat = memoryPeriod > 1 &&
      (slotCount % grid[0] == 0 ||
       (slotCount % memoryPeriod == 0 &&
        (grid[0] % memoryPeriod == 0 || (grid[1] == 1 && grid[2] == 1))));
  const bool repeatGrid = canRepeatGrid && total > slotCount &&
                          (gridMemoryReusable || residentPhasesRepeat);
  if (total > exactSceneLimit && !repeatGrid)
    return fail("grid exceeds exact-scene budget of 65536 CTAs without a reusable CTA template");
  int64_t generatedCTAs = repeatGrid ? slotCount : int64_t(total);
  if (canRepeatGrid && !repeatGrid && memoryPeriod > 1 &&
      !profile.readyResourceOrder && !matrixDot && !loopGroups) {
    // A longer cycle can preserve both the resident slot and the proved
    // memory class when a single resident ring changes the address phase.
    // If x wraps out of phase, preserve x itself across the cycle.
    const int64_t phaseCycle =
        (grid[1] == 1 && grid[2] == 1) || grid[0] % memoryPeriod == 0
            ? int64_t(memoryPeriod)
            : grid[0];
    const int64_t cycle = std::lcm(slotCount, phaseCycle);
    if (cycle < generatedCTAs)
      generatedCTAs = cycle;
  }
  result["scheduled_cta_templates"] = generatedCTAs;
  const int64_t rings = int64_t(total) / generatedCTAs;
  const int64_t tail = int64_t(total) % generatedCTAs;
  // A repeated ring covers every resident slot on every CU. Since the grid
  // exceeds this ring, all CUs also have the same resident buffer window.
  // With invariant geometry, resident slot number is the only template key.
  const bool shareResidentTemplates = repeatGrid && cus > 1 && gridMemoryReusable &&
                                      !profile.readyResourceOrder && !matrixDot;
  // Some masks and indirect addresses need a proof at each CTA. Reuse
  // completed graphs for those CTAs only after exact structural comparison.
  const bool internCTATasks = canRepeatGrid && !repeatGrid && !gridMemoryReusable &&
                              total > slotCount && !profile.readyResourceOrder && !matrixDot;
  auto bufferResidents = [&](int64_t cu) {
    int64_t offset = cus - 1 - cu;
    if (profile.bufferWindowPolicy == "all-ctas-floor")
      offset = 0;
    if (profile.bufferWindowPolicy == "all-ctas-ceiling")
      offset = cus - 1;
    return std::clamp((int64_t(total) + offset) / cus, int64_t{1}, resident);
  };
  auto isMemoryService = [](llvm::StringRef name) {
    return name == "tt.load" || name == "tt.store" ||
           name == "hcug.buffer_load" || name == "hcug.buffer_store";
  };
  auto isRepresentationOnly = [&](llvm::StringRef name, int64_t operation) {
    return view(name) || ldsAliases.count(operation) || bundledComparisons.count(operation) ||
           compareSelectMembers.count(operation) || lowRegisterWordTruncations.count(operation) ||
           bundledBf16Widenings.count(operation) || regionForwarding.count(operation);
  };
  if (!collectPriceKeys && !mixture && !matrixDot && !internCTATasks && !loopGroups) {
    // Each materialized CTA has an admission and completion. Ordinary
    // non-forwarding elementwise operations and memory operations retain a
    // result node per wave, including waves that do no physical work.
    int64_t waveInstances = llvm::count_if(positiveInstances, [&](const auto &instance) {
      auto name = instance.name;
      auto operation = instance.operation;
      return isMemoryService(name) || (priceElementwise(name) && !pairedDivRem.count(operation) &&
                                      !isRepresentationOnly(name, operation));
    });
    int64_t templates = shareResidentTemplates ? resident : generatedCTAs;
    int64_t minimumTasks = templates * (2 + warps * waveInstances);
    if (minimumTasks > taskBudget) {
      result["minimum_scheduled_tasks"] = minimumTasks;
      return fail("whole-kernel semantic service task budget exceeded");
    }
  }
  // A fixed execution shape and invariant address geometry give the same
  // service graph for the first resident CTA on each CU. Slot, partition
  // selection and the number of active CTAs per visited CU are also equal.
  const bool singleRoundTemplate = !includeTrace && !mixture && !matrixDot &&
                                   gridMemoryReusable && total > 1 && total <= cus;
  llvm::SmallVector<unsigned> ctaEnds;
  std::vector<EarlyRepeatedSlot> sharedSlots(shareResidentTemplates ? generatedCTAs : 0);
  std::vector<EarlyRepeatedSlot> exactCTAs;
  std::map<std::vector<uint64_t>, CTATaskTemplate> ctaTemplates;
  if (internCTATasks)
    exactCTAs.reserve(generatedCTAs);
  std::vector<llvm::SmallVector<unsigned, 16>> localTemplateResources(shareResidentTemplates ? resident : 0);
  int64_t virtualTaskCount = 0;
  int64_t aliasedForwardingTasks = 0;
  llvm::DenseSet<int64_t> translatedBufferOps;
  bool hasIndirectBufferLoad = false;
  int64_t idealIndirectRequests = 0;
  int64_t measuredIndirectRequests = 0;
  int64_t omittedIndirectDeviceBytes = 0;
  int64_t invariantDeviceBytes = 0;
  int64_t bufferStoreDrainEdges = 0;
  EarlyServiceGraph graph;
  ServiceGraphBuilder builder(graph, profile.requestsPerWave != 0 || profile.bufferReadWindows.has_value(),
                              includeTrace);
  auto &tasks = graph.tasks;
  std::map<std::pair<int64_t,int64_t>,int64_t> slotFinish;
  std::map<std::string,int64_t> coverage; Array ctaRows;
  std::map<std::pair<bool, int64_t>, int64_t> requestCounts, bufferRequestCounts;
  std::map<BufferConcurrencyKey, int64_t> bufferConcurrentBatches;
  std::map<CompactBufferKey, int64_t> compactBufferBatches;
  std::map<StaticBufferKey, int64_t> staticBufferBatches;
  std::map<std::tuple<bool, int64_t, int64_t>, int64_t> isolatedBufferBatches;
  std::map<std::string, int64_t> scalarRequestCounts;
  int64_t scalarMaskDispatches = 0, scalarMaskRequests = 0;
  int64_t provedActiveScalarDispatches = 0;
  std::map<int64_t, int64_t> omittedGroups;
  llvm::DenseMap<unsigned, uint64_t> consumerMasks;
  std::map<std::pair<const Object *, int64_t>, std::vector<WaveMemoryBatches>> reusableMemoryBatches;
  const bool periodicGeometry = memoryPeriod > 1;
  std::array<std::vector<std::vector<Array>>, 2> phaseMemory;
  if (periodicGeometry) {
    phaseMemory[1].resize(memoryPeriod);
    if (mixture)
      phaseMemory[0].resize(memoryPeriod);
  }
  // The receipt is only populated for an explicit diagnostic profile. An omitted
  // CU-capacity request is unknown service, while the wave issue/return tasks
  // and all ordering edges remain priced. The legacy service is left intact.
  using ExchangeCapacityGeometry = std::tuple<bool, int64_t, int64_t, int64_t, bool>;
  std::map<ExchangeCapacityGeometry, std::array<int64_t, 2>> exchangeCapacityGeometries;
  using RowLdsCapacityGeometry = std::tuple<std::string, int64_t, int64_t, int64_t,
                                            int64_t, int64_t, bool>;
  std::map<RowLdsCapacityGeometry, int64_t> rowLdsCapacityGeometries;
  int64_t cacheReplicaBytes = 0;
  int64_t packetCount = 0;
  std::array<int64_t, 2> sharedGlobalPackets{};
  int64_t sharedBufferReadPackets = 0;
  int64_t sharedStripedBufferReadPackets = 0;
  int64_t symbolicRequests = 0, symbolicSegments = 0, exactAnchorRequests = 0;
  int64_t uniformGuardedLoads = 0, uniformGuardedRequests = 0;
  int64_t signedPrefixLoads = 0, signedPrefixRequests = 0;
  int64_t rowActivityLoads = 0, rowActivitySegments = 0, rowActivityRequests = 0;
  int64_t groupedLoads = 0, groupedSegments = 0, groupedRequests = 0, groupedFills = 0;
  int64_t provedGroupedLoads = 0, matchingGroupedLoads = 0;
  int64_t rowPrefixLoads = 0;
  int64_t releasedLoadPackets = 0, fragmentedWaveOps = 0, computeFragments = 0;
  int64_t bufferProgressPackets = 0, bufferLocalInputs = 0, forwardedViews = 0;
  int64_t packedOffsetSelections = 0;
  int64_t releasedRowPackets = 0;
  int64_t addedWaveIssueEdges = 0;
  bool usedBufferAddressBasis = false;
  MaskedReadWriteScope maskedReadWriteScope;
  EarlyAccessCache memoryAccessCache;
  memoryAccessCache.priceKeysOnly = collectPriceKeys;
  // Shared scalar guards can make previously unavailable event scoring reach
  // an expensive per-CTA geometry sweep. Bound the new work independently of
  // how many of the resulting service graphs can be interned later.
  if (pricesSharedGuard && !collectPriceKeys) {
    memoryAccessCache.remainingOwnershipPoints = ownershipPointBudget;
    // In a straight-line nonperiodic grid, each unconditional tensor access
    // must enumerate its physical ownership again for every fresh CTA scene.
    // Refuse provably oversized sweeps before spending the full budget.
    if (!gridMemoryReusable && !periodicGeometry && !mixture && !loopGroups &&
        !cfgEdges && !matrixDot && primaryScenes.size() == 1 && generatedCTAs > 1) {
      const uint64_t freshCTAs = generatedCTAs - 1;
      const uint64_t pointsPerCTA = ownershipPointBudget / freshCTAs;
      uint64_t points = 0;
      for (auto func : module.getOps<tt::FuncOp>()) {
        if (func.getBody().empty())
          continue;
        for (auto &op : func.getBody().front()) {
          auto access = tt::HCU::describeMemoryAccess(&op);
          if (!access)
            continue;
          auto type = mlir::dyn_cast<mlir::RankedTensorType>(access->payload.getType());
          if (!type || !type.hasStaticShape() || !type.getElementType().isIntOrFloat() ||
              !hasEarlyDistributedOwnership(type))
            continue;
          auto layout = tt::gpu::toLinearLayout(type);
          auto dim = [&](llvm::StringRef name) {
            return uint64_t(layout.getInDimSize(mlir::StringAttr::get(module.getContext(), name)));
          };
          if (dim("block") != 1)
            continue;
          const uint64_t capacity = pointsPerCTA - points;
          const uint64_t lanes = dim("lane"), waves = dim("warp"), registers = dim("register");
          if (registers > capacity / lanes / waves) {
            result["fresh_memory_geometry_ctas"] = int64_t(freshCTAs);
            return fail("whole-kernel memory geometry ownership budget exceeded");
          }
          points += registers * lanes * waves;
        }
      }
    }
  }
  std::optional<BufferReadWindow> readWindow;
  const int64_t segmentBytes = h.resources.at("memory_segment_bytes");
  // Local terms live in stable maps. Exact services are still referenced
  // directly from the validated profile, never copied into its price table.
  std::map<int64_t, Price> localSemanticPrices;
  std::map<int64_t, Object> localSemanticReceipts;
  llvm::DenseMap<std::pair<int64_t, llvm::StringRef>,
                 std::pair<std::string, const Price *>> semanticPrices;
  auto lookupSemanticPrice = [&](int64_t opId, llvm::StringRef name) -> const auto & {
    const auto &node = *nodes.at(opId);
    auto specialized = specializedKeys.find(opId);
    const bool loopControl = name == "scf.for.enter" || name == "scf.for.iteration" || name == "scf.for.exit";
    auto [cached, added] = semanticPrices.try_emplace({opId, name});
    auto &[key, price] = cached->second;
    if (added) {
      if (scalarGuards.count(opId))
        key = scalarGuardKey.str();
      else if (specialized != specializedKeys.end())
        key = specialized->second;
      else if (loopControl)
        key = name.str()+"|"+typeKey(*values.at(*node.getArray("inputs")->front().getAsInteger()));
      else if (name == "scf.if.enter")
        key = "cf.cond_br|scalar:i1->";
      else if (name == "scf.if.exit")
        key = "cf.br|->";
      else
        key = serviceKey(node,values);
      if (bundledComparisons.count(opId))
        key += "|scalar_guard_member";
      if (compareSelectMembers.count(opId))
        key += "|compare_select_member";
      if (bundledBf16Widenings.count(opId))
        key += "|packed_bf16_abs_widen_member";
      if (lowRegisterWordTruncations.count(opId))
        key += "|low_register_word";
      if (opId == scalarBranchId || opId == scalarBranchCompareId)
        key += "|scalar_load_sign";
      auto exact = profile.prices.find(key);
      price = exact == profile.prices.end() ? nullptr : &exact->second;
      if (regionExternVariants.count(opId)) {
        // A calibrated local semantic price is only valid with the ordinary
        // lowering pipeline. A symbol-level scratch proof may still stand.
        if (!ordinaryLLVMPipeline)
          price = nullptr;
        if (price) {
          const auto &provenance = profile.semanticPriceProvenance.at(key);
          result.getObject("layout_region_pricing")->getArray("extern_price_quotes")->push_back(Object{
              {"operation", opId}, {"key", key}, {"pipeline", price->pipeline},
              {"latency_ns", price->latency}, {"rate_elements_per_ns_cu", price->rate},
              {"evidence", provenance.first}, {"source", provenance.second},
              {"ordinary_llvm_pipeline", true}, {"target_candidate_timings_used", false}});
        }
      }
      if (useControl && price && price->pipeline != "scalar_alu" &&
          (name == "scf.if.enter" || name == "scf.if.exit" || name == "cf.cond_br" || name == "cf.br"))
        price = nullptr;
      if (!price && profile.semanticLocalPricing && ordinaryLLVMPipeline &&
          opId >= 0 && size_t(opId) < semanticOperations.size() &&
          priceElementwise(name) && key == serviceKey(node, values) &&
          !isRepresentationOnly(name, opId)) {
        auto *operation = semanticOperations[opId];
        auto ctx = localSemanticContext(operation, warps);
        // Reuse register-class evidence only from a previously priced
        // producer in the same profile and execution graph.
        auto scalarProducerPipeline = [&](mlir::Value input) -> llvm::StringRef {
          auto *producer = input.getDefiningOp();
          if (!producer)
            return {};
          auto operationName = producer->getName().getStringRef();
          bool integer = input.getType().isInteger(64) && operationName.starts_with("arith.");
          bool floating = input.getType().isF32() &&
              (operationName.starts_with("arith.") || operationName.starts_with("math."));
          if (!integer && !floating)
            return {};
          auto producerId = operationIDs.lookup(producer);
          auto found = semanticPrices.find({producerId, producer->getName().getStringRef()});
          if (found == semanticPrices.end() || !found->second.second)
            return {};
          return found->second.second->pipeline;
        };
        if (key == "arith.subi|scalar:i64,scalar:i64->scalar:i64") {
          bool known = true, vector = false;
          for (auto input : operation->getOperands()) {
            auto pipeline = scalarProducerPipeline(input);
            bool vectorInput = pipeline == "valu" || localScalarVectorSource(input);
            vector |= vectorInput;
            known &= vectorInput || pipeline == "scalar_alu" || localScalarALUValue(input);
          }
          ctx.scalarALUOperands = known && !vector;
          ctx.scalarVectorIntegerOperands = known && vector;
        }
        if (profile.unifiedPolicy && key == "math.exp2|scalar:f32->scalar:f32" &&
            operation->getNumOperands() == 1)
          ctx.scalarVectorSource |= scalarProducerPipeline(operation->getOperand(0)) == "valu";
        // Exact and compound services have already been matched. A register
        // family transfers one calibrated unit; shape and launch multiplicity
        // remain in the existing graph. Legacy profiles keep their old rules.
        auto work = profile.unifiedPolicy ? instruction_pricing::classify(operation, ctx)
                                          : std::nullopt;
        auto rule = work ? std::optional<semantic_local::Rule>(work->rule)
                         : semantic_local::ruleFor(key, ctx);
        if (profile.unifiedPolicy && !rule && name == "tt.addptr")
          rule = bytePointerAddition(operation, warps);
        // The old i64 convenience alias assumed a precomputed lane mask.
        // Reject it here if the typed register proof was unable to bind one.
        if (profile.unifiedPolicy && !work &&
            key == "arith.select|tensor:i1,tensor:i64,tensor:i64->tensor:i64")
          rule.reset();
        auto attachQuote = [&](Object quote) {
          localSemanticReceipts.emplace(opId, Object(quote));
          if (!result.get("semantic_local_pricing"))
            result["semantic_local_pricing"] = Object{
                {"schema", semantic_local::mode}, {"evidence", "assumption"},
                {"source", "validated profile anchor and static lowering-class transfer"},
                {"quotes", Array{}}, {"deployment_eligible", false},
                {"target_candidate_timings_used", false}};
          quote["operation"] = opId;
          result.getObject("semantic_local_pricing")->getArray("quotes")->push_back(std::move(quote));
          result["contains_assumed_parameters"] = true;
        };
        if (!rule && profile.unifiedPolicy) {
          if (auto chain = serialRegisterWork(operation, ctx))
            if (auto paid = resolveSerialRegisters(profile, *chain, key, warps)) {
              price = &localSemanticPrices.emplace(opId, std::move(paid->first)).first->second;
              attachQuote(std::move(paid->second));
            }
        }
        if (rule) {
          auto anchor = profile.prices.find(rule->anchor);
          auto provenance = profile.semanticPriceProvenance.find(rule->anchor);
          if (anchor != profile.prices.end() && provenance != profile.semanticPriceProvenance.end()) {
            const auto &[status, source] = provenance->second;
            const auto &calibrated = anchor->second;
            const bool partitioned = profile.partitionedPipelines.count(rule->pipeline);
            const auto partitions = partitioned ? profile.partitionsPerCU : 1;
            auto terms = semantic_local::evaluate(*rule, calibrated.latency, calibrated.rate,
                                                  calibrated.pipeline, status, source, partitions);
            if (terms) {
              price = &localSemanticPrices.emplace(opId, Price{
                  terms->latency, terms->rate, rule->pipeline}).first->second;
              Object quote{{"key", key}, {"evidence", "assumption"},
                           {"source", std::string(semantic_local::mode) + ": " + rule->description},
                           {"rule", rule->description}, {"latency_ns", terms->latency},
                           {"rate_elements_per_ns_cu", terms->rate}, {"pipeline", rule->pipeline},
                           {"scope", partitioned ? "partition" : "cu"},
                           {"interval_ns", terms->interval}, {"unit", "wave_group"},
                           {"anchor_keys", Array{rule->anchor}}, {"anchor_status", Array{status}},
                           {"anchor_sources", Array{source}}, {"waves_per_cta", warps},
                           {"latency_factor", rule->latencyFactor}, {"issue_factor", rule->issueFactor},
                           {"independent_words", rule->independentWords}};
              if (work)
                quote["register_work"] = work->describe();
              attachQuote(std::move(quote));
            }
          }
        }
      }
    }
    return cached->second;
  };
  // Some request builders reserve a conservative task count before emitting
  // nodes. Check the largest such count at the last replicated CTA as well.
  size_t taskHighWatermark = 0;
  size_t currentCTAStart = 0;
  auto exceedsTaskBudget = [&](size_t size) {
    taskHighWatermark = std::max(taskHighWatermark, size);
    if (internCTATasks)
      return size - currentCTAStart > taskBudget;
    return size > taskBudget;
  };
  llvm::DenseMap<unsigned, double> privateRevisitDiscounts;
  llvm::DenseSet<std::pair<int64_t, llvm::StringRef>> inspectedSemantic;
  std::set<const Object *> inspectedMemory;
  std::set<std::tuple<bool, unsigned, int64_t>> inspectedAccessClasses;
  std::array<std::vector<std::optional<EarlyLayoutScenario>>, 2> inventorySceneTemplates;
  const bool reuseInventoryScenarios =
      collectPriceKeys && !loopGroups && scalarContext.launchGrid() == grid;
  struct GroupExpansion {
    std::vector<EarlyExecutionInstance> instances;
    Object analysis;
  };
  std::vector<std::unique_ptr<GroupExpansion>> groupedExpansions(
      loopGroups ? loopGroups->groupSizes.size() : 0);
  auto groupRemaining = loopGroups ? loopGroups->groupSizes : std::vector<unsigned>{};
  int64_t inspectedCTATemplates = 0;
  double privateRevisitSavedBytes = 0.;
  int64_t privateRevisitConsideredBytes = 0;
  for (int64_t cta = 0; cta < generatedCTAs; ++cta) {
    const int64_t cu = cta % cus, slot = (cta / cus) % resident;
    if (shareResidentTemplates && cu != 0) {
      if (collectPriceKeys)
        continue;
      int64_t first = cta - cu;
      auto &entry = sharedSlots[cta];
      entry.begin = sharedSlots[first].begin;
      entry.end = sharedSlots[first].end;
      auto destination = "cu" + std::to_string(cu) + ":";
      for (unsigned id : localTemplateResources[slot]) {
        const auto &spec = graph.resources[id];
        // builder.resource() can reallocate the vector holding spec.
        auto name = destination + llvm::StringRef(spec.name).drop_front(llvm::StringRef("cu0:").size()).str();
        entry.resources[id] = builder.resource(name, spec.channels);
      }
      continue;
    }
    // A spread mixture has exactly the same endpoint counts as a prefix
    // mixture, with nonnegative CTAs distributed in x-fast launch order.
    bool nonnegative = !mixture ||
        (mixture->spread
             ? (cta + 1) * mixture->nonnegativeCTAs / int64_t(total) !=
                  cta * mixture->nonnegativeCTAs / int64_t(total)
             : cta < mixture->nonnegativeCTAs);
    std::array<int64_t,3> pid{cta % grid[0],(cta/grid[0]) % grid[1],cta/(grid[0]*grid[1])};
    const Object *ctaAnalysis = nonnegative ? &expanded : &negativeExpansion;
    const auto *ctaInstances = nonnegative ? &positiveInstances : &negativeInstances;
    std::unique_ptr<GroupExpansion> lastUse;
    bool ownsMemoryScene = !cta;
    if (loopGroups) {
      const unsigned group = loopGroups->groupOfCTA[cta];
      if (group) {
        auto &cached = groupedExpansions[group];
        if (!cached) {
          cached = std::make_unique<GroupExpansion>();
          cached->analysis = expandPath(profile.scalarLoadNonnegative, cached->instances, pid);
          if (!cached->analysis.getBoolean("available").value_or(false))
            return fail(cached->analysis.getString("failure").value_or(
                "static loop group expansion failed"));
          freshMemoryAnalyses += *cached->analysis.getInteger("fresh_memory_access_analyses");
          const auto *groupScenes = cached->analysis.getArray("scene_reports");
          dynamicScenes += int64_t(groupScenes->size()) * loopGroups->groupSizes[group];
          ownsMemoryScene = true;
        }
        ctaAnalysis = &cached->analysis;
        ctaInstances = &cached->instances;
        // The operation names in the instances belong to the analysis.
        // Keep that analysis alive through the group's last CTA.
        if (!--groupRemaining[group])
          lastUse = std::move(cached);
      }
    }
    const auto &path = *ctaAnalysis;
    const auto &instances = *ctaInstances;
    const auto &sceneReports = *path.getArray("scene_reports");
    const auto &pathReport = *sceneReports.front().getAsObject()->getObject("analysis");
    const int64_t occurrences = shareResidentTemplates
        ? rings * cus + std::clamp(tail - cta, int64_t{0}, cus)
        : rings + (cta < tail);
    auto memoryDemand = [&](Services &services, int64_t segments, int64_t replicas,
                            int64_t *adjustedDeviceBytes = nullptr,
                            std::optional<double> revisitDiscount = std::nullopt) {
      auto primaryBytes = (segments - replicas) * segmentBytes;
      double chargedBytes = primaryBytes;
      if (adjustedDeviceBytes) {
        *adjustedDeviceBytes += occurrences * primaryBytes;
        // Amortize the first CTA's data across equal task templates without
        // assuming a physical issue order or modeling the first miss latency.
        chargedBytes = adjustedDeviceBytes == &invariantDeviceBytes && accountInvariantOnce
            ? chargedBytes / total : 0.;
      }
      if (revisitDiscount && !adjustedDeviceBytes) {
        privateRevisitConsideredBytes += occurrences * primaryBytes;
        double saved = chargedBytes * *revisitDiscount;
        privateRevisitSavedBytes += occurrences * saved;
        chargedBytes -= saved;
      }
      if (chargedBytes)
        services.push_back(builder.service("global_device", chargedBytes / h.parameters.at("global_bandwidth")));
      if (replicas) {
        cacheReplicaBytes += occurrences * replicas * segmentBytes;
        services.push_back(builder.service("replicated_read_cache", replicas * segmentBytes / profile.replicaReadBandwidth));
      }
    };
    unsigned phase = periodicGeometry ? pid[0] % memoryPeriod : 0;
    // The normal grid proof preserves geometry within each phase. Search
    // only one representative per phase, scalar path and resident count.
    const int64_t activeBufferCTAs = bufferResidents(cu);
    if (collectPriceKeys && (gridMemoryReusable || periodicGeometry) &&
        !inspectedAccessClasses.emplace(nonnegative, phase, activeBufferCTAs).second)
      continue;
    bool useInitialMemory = ownsMemoryScene || gridMemoryReusable || (periodicGeometry && !phase);
    std::vector<Array> transientMemory;
    auto &dynamicAccesses = periodicGeometry ? phaseMemory[nonnegative][phase] : transientMemory;
    bool computeGeometry = !useInitialMemory && dynamicAccesses.empty();
    if (computeGeometry)
      dynamicAccesses.resize(sceneReports.size());
    std::vector<Rows> accesses(sceneReports.size());
    for (unsigned sceneIndex=0;sceneIndex<sceneReports.size();++sceneIndex) {
      auto &sceneRow=*sceneReports[sceneIndex].getAsObject();
      auto &analysis=*sceneRow.getObject("analysis");
      auto *accessRows=analysis.getArray("memory_accesses");
      auto reference=sceneRow.getInteger("memory_scene_index");
      if (reference)
        accessRows = useInitialMemory ? pathReport.getArray("memory_accesses") : &dynamicAccesses[*reference];
      else if (!useInitialMemory) {
        if (computeGeometry) {
          EarlyLayoutScenario scene;
          auto decodeScenario = [&] {
            auto scenario = Object(*analysis.getObject("scenario"));
            scenario["program_id"] = Array{pid[0], pid[1], pid[2]};
            return readEarlyLayoutScenario(module, scalarContext, operationIDs, executionContext,
                                           encode(std::move(scenario)), scene, error);
          };
          if (reuseInventoryScenarios) {
            auto &templates = inventorySceneTemplates[nonnegative];
            templates.resize(sceneReports.size());
            auto &cached = templates[sceneIndex];
            if (!cached) {
              if (!decodeScenario())
                return fail(error);
              cached = scene;
            } else {
              // The entry guard rejected PID-dependent loop bounds and
              // steps. The scored grid matches the validated bound grid.
              scene = *cached;
              scene.programId = pid;
            }
          } else if (!decodeScenario()) {
            return fail(error);
          }
          auto &rows = dynamicAccesses[sceneIndex];
          rows = analyzeEarlyAccessWithOptions(module, scalarContext, operationIDs,
              h.resources.at("memory_segment_bytes"), ownershipPointBudget, 16, scene, true,
              memoryCaps, useScalarMemory, useSymbolicLoads, profile.uniformLoadGuard, false,
              profile.validUniformBufferTranslation, rowActivity, predicateActivity,
              &memoryAccessCache, literalTrueScalarMask);
          if (memoryAccessCache.ownershipBudgetExhausted) {
            result["fresh_memory_ownership_points"] = int64_t(
                ownershipPointBudget - *memoryAccessCache.remainingOwnershipPoints);
            return fail("whole-kernel memory geometry ownership budget exceeded");
          }
          ++freshMemoryAnalyses;
        }
        accessRows=&dynamicAccesses[sceneIndex];
      }
      for (auto &v : *accessRows) { auto *row=v.getAsObject(); accesses[sceneIndex][*row->getInteger("operation")]=row; }
    }
    auto sceneAccess = [&](const EarlyExecutionInstance &instance) -> const Object * {
      auto &scene = accesses.at(instance.scene);
      auto found = scene.find(instance.operation);
      return found == scene.end() ? nullptr : found->second;
    };
    if (!collectPriceKeys && cta == 0 && !privateRevisitReads.empty())
      privateRevisitDiscounts = provePrivateBufferRevisits(*profile.privateBufferRevisit, instances,
          accesses, privateRevisitReads, grid, total, warps, h.waveSize, segmentBytes);
    if (!collectPriceKeys && predicateActivity && profile.scalarBF16Mask)
      maskedReadWriteScope.include(inspectMaskedReadWrite(instances, accesses, scalarContext));
    if (cta == 0 && profile.bufferReadWindows && !mixture && !matrixDot &&
        gridMemoryReusable && total <= unsigned(cus)) {
      readWindow = proveBufferReadWindow(*profile.bufferReadWindows, instances, accesses, total,
                                         warps, scalarContext);
      if (readWindow)
        result["buffer_read_window"] = Object{
            {"source", profile.bufferReadWindows->source},
            {"packets_per_wave", int64_t(readWindow->packetAt.size())},
            {"words_per_segment", readWindow->wordsPerSegment},
            {"unique_waves", readWindow->uniqueWaves},
            {"pointer_roots", readWindow->pointerRoots},
            {"argument_roots_assumed_disjoint", !readWindow->storageDisjoint},
            {"scalar_contract_checked", profile.bufferReadWindows->requireScalarContract},
            {"per_request_mask_offset", readWindow->perRequestMaskOffset},
            {"storage_disjoint_proved", readWindow->storageDisjoint},
            {"issue_ns", readWindow->endpoint.issue},
            {"completion_ns", readWindow->endpoint.completion},
            {"result_readiness", profile.bufferReadWindows->drain ? "batch-drain" : "uniform-progress"},
            {"separate_memory_service_charged", false},
            {"packet_timing_measured", false}};
    }
    if (!collectPriceKeys && profile.storeConsumerWaves && straightLineBody &&
        (cta == 0 || !gridMemoryReusable)) {
      consumerMasks = storeConsumerMasks(*straightLineBody, operationIDs, accesses.front(), warps);
      for (auto [secondary, primary] : pairedDivRem)
        consumerMasks[primary] |= consumerMasks.lookup(secondary);
    }
    std::map<std::pair<const Object *, int64_t>, std::vector<WaveMemoryBatches>> dynamicMemoryBatches;
    auto &memoryBatches = (gridMemoryReusable || periodicGeometry) ?
        reusableMemoryBatches : dynamicMemoryBatches;
    if (collectPriceKeys) {
      // Stop recording instances only at a template boundary. Keep walking
      // to retain prices and proof failures in all remaining CTA templates.
      if (inventory.tracing() && instances.size() > bindingBudget - inventory.bindings.size())
        inventory.bindingsTruncated = true;
      inspectedMemory.clear();
      for (auto [instanceIndex, instance] : llvm::enumerate(instances)) {
        const int64_t opId = instance.operation;
        auto name = instance.name;
        if (inventory.tracing()) {
          inventory.begin(cta, instanceIndex, instance, warps, activeBufferCTAs);
          auto &node = inventory.bindings.back().node;
          if (auto pair = pairedDivRem.find(opId); pair != pairedDivRem.end()) {
            if (!instanceIndex || instances[instanceIndex - 1].operation != pair->second)
              return fail("div/rem binding requires adjacent instances");
            node["joint_with"] = int64_t(instanceIndex - 1);
          } else if (isRepresentationOnly(name, opId)) {
            node["view"] = true;
          }
        }
        auto witness = [&] {
          return Object{{"cta", cta}, {"operation", opId}, {"semantic", name.str()},
                        {"scene", int64_t(instance.scene)}, {"waves_per_cta", warps},
                        {"active_ctas_per_cu", activeBufferCTAs}};
        };
        if (priceLaunchArgument && name == "tt.get_num_programs") {
          auto detail = witness();
          if (!launchArgumentScope.applicable()) {
            inventory.block("launch argument scope: " + launchArgumentScope.reason,
                            opId, witness);
          } else {
            detail["warm_joint_assumption"] = true;
            const bool forwarded = operationIDs.lookup(launchArgumentScope.primary) != opId;
            detail["source_packets_per_potential_wave"] = forwarded ? 0 : 1;
            detail["same_axis_forwarded"] = forwarded;
            inventory.add("launch_argument_pricing",
                Array{Object{{"scenario", profile.launchArguments->scenario},
                             {"axis", int64_t(*launchArgumentScope.axes.begin())},
                             {"same_axis_forwarded", forwarded}}},
                false, std::move(detail));
          }
          continue;
        }
        if (ldsStores.count(opId)) {
          const auto *access = sceneAccess(instance);
          if (!access || !access->getBoolean("available").value_or(false)) {
            inventory.block(access ? access->getString("reason").value_or("no ordinary LDS store geometry").str()
                                   : "no ordinary LDS store geometry", opId, witness);
            continue;
          }
          auto key = ldsOrdinaryStorePriceKey(*access);
          inventory.add("semantic_services", Array{key}, !profile.prices.count(key), witness());
          continue;
        }
        if (ldsAtomics.count(opId)) {
          auto *access = sceneAccess(instance);
          if (!access || !access->getBoolean("available").value_or(false)) {
            auto reason = access ? access->getString("reason").value_or("no LDS atomic geometry")
                                 : "no LDS atomic geometry";
            inventory.block(reason.str(), opId, witness);
            continue;
          }
          for (const auto &packet : *access->getArray("lds_atomic_packets")) {
            auto key = ldsAtomicPriceKey(*access, *packet.getAsObject());
            inventory.add("semantic_services", Array{key}, !profile.prices.count(key), witness());
          }
          continue;
        }
        if (!isMemoryService(name)) {
          if (isRepresentationOnly(name, opId) || name == "ttg.local_barrier" ||
              pairedDivRem.count(opId) || exchanges.count(opId) || reductions.count(opId) ||
              scans.count(opId) || (!inventory.tracing() && !inspectedSemantic.insert({opId, name}).second))
            continue;
          if (!priceElementwise(name) && !specializedKeys.count(opId) &&
              !name.starts_with("scf.for.") && !name.starts_with("scf.if.") &&
              name != "cf.cond_br" && name != "cf.br") {
            inventory.block("unpriced semantic operation: " + name.str(), opId, witness);
            continue;
          }
          const auto &[key, price] = lookupSemanticPrice(opId, name);
          if (auto local = localSemanticReceipts.find(opId); local != localSemanticReceipts.end()) {
            auto detail = witness();
            detail["local_price"] = Object(local->second);
            inventory.add("semantic_local_pricing", Array{key}, false, std::move(detail));
          } else {
            inventory.add("semantic_services", Array{key}, !price, witness());
          }
          continue;
        }
        if (readWindow && readWindow->packetAt.count(instanceIndex))
          continue;
        const auto &scene = accesses.at(instance.scene);
        auto access = scene.find(opId);
        if (access == scene.end() || !access->second->getBoolean("available").value_or(false)) {
          inventory.block("unresolved memory access", opId, [&] {
            auto detail = witness();
            if (access != scene.end())
              detail["access_reason"] = access->second->getString("reason").value_or("unknown").str();
            return detail;
          });
          continue;
        }
        const auto &row = *access->second;
        if (!inventory.tracing() && !inspectedMemory.insert(&row).second)
          continue;
        const bool store = name == "tt.store" || name == "hcug.buffer_store";
        const bool buffer = name == "hcug.buffer_load" || name == "hcug.buffer_store";
        const auto elements = row.getInteger("vector_elements").value_or(0);
        const auto width = elements * row.getInteger("element_bytes").value_or(0);
        auto globalKey = [&](int64_t bytes) {
          inventory.add("global_memory", Array{Object{{"direction", store ? "store" : "load"},
                                                       {"lane_bytes", bytes}}},
                        !profile.memoryPrices.count({store, bytes}), witness());
        };
        if (auto signature = row.getString("scalar_memory")) {
          if (const auto *mask = row.getObject("scalar_bf16_runtime_mask")) {
            if (!profile.scalarBF16Mask || !mask->getBoolean("nonzero_fill").value_or(false)) {
              inventory.block("runtime scalar BF16 mask has no matching service contract", opId, witness);
              continue;
            }
            inventory.add("scalar_bf16_mask", Array{Object{{"waves_per_cta", warps},
                                                           {"active_ctas_per_cu", activeBufferCTAs}}},
                          !profile.scalarBF16Mask->endpoints.count({warps, activeBufferCTAs}), witness());
          } else {
            inventory.add("scalar_memory", Array{signature->str()},
                          !profile.scalarMemory.count(signature->str()), witness());
            if (store || *signature == "load_bf16" || *signature == "load_bf16_masked")
              globalKey(*row.getInteger("element_bytes"));
          }
          continue;
        }
        if (!buffer) {
          if (profile.version3 && !profile.memoryPrices.empty() &&
              row.getInteger("active_element_slots").value_or(0) > 0)
            globalKey(width);
          continue;
        }
        if (row.getObject("buffer_grouped_predicate")) {
          const auto &endpoints = profile.groupedPredicateReads->endpoints;
          inventory.add("buffer_concurrency.grouped_predicate_reads", Array{Object{
              {"lane_bytes", width}, {"waves_per_cta", warps}, {"active_ctas_per_cu", activeBufferCTAs}}},
              !endpoints.count({width, warps, activeBufferCTAs}), witness());
          const std::string key = "arith.select|tensor:i1,tensor:i32,tensor:i32->tensor:i32";
          inventory.add("semantic_services", Array{key}, !profile.prices.count(key), witness());
          continue;
        }
        if (profile.bufferConcurrencyPrices.empty()) {
          const auto batches = row.getInteger("access_batches").value_or(0);
          if (total != 1 || warps != 1 ||
              !row.getBoolean("buffer_reference_instructions").value_or(false) || batches > 32 ||
              row.getInteger("active_element_slots") != batches * elements * h.waveSize) {
            inventory.block("isolated buffer service needs the dense unmasked single-wave reference", opId, witness);
            continue;
          }
          if (batches)
            inventory.add("buffer_memory", Array{Object{{"direction", store ? "store" : "load"},
                      {"lane_bytes", width}, {"packets", batches}}},
                      !profile.bufferMemoryPrices.count({store, width, batches}), witness());
          continue;
        }
        const auto *translation = row.getObject("buffer_uniform_translation");
        const bool measuredIndirect = translation && !store && !profile.indirectBufferPrices.empty();
        if (translation && !store && (measuredIndirect || profile.idealIndirectBufferData ||
            profile.omitIndirectBufferDeviceService) &&
            translation->getBoolean("descriptor_range_conditioned").value_or(true)) {
          inventory.block("indirect data pricing requires a proved descriptor range", opId, witness);
          continue;
        }
        auto proof = bufferLookupGeometry(profile, row, store, width, warps, activeBufferCTAs,
                                          measuredIndirect, /*inventory=*/true);
        Object physicalGeometry;
        useBufferRegisterAliases(registerAliasLoads.contains(opId), row, store, width,
                                      warps, activeBufferCTAs, profile, proof, physicalGeometry);
        bufferPricing.tryUnpricedOrdinaryStore(row, proof, store, width, warps, activeBufferCTAs, total, measuredIndirect);
        auto bufferWitness = [&] {
          auto detail = describeBufferProof(proof, cta, opId, name, width, warps, activeBufferCTAs);
          detail["scene"] = int64_t(instance.scene);
          return detail;
        };
        if (proof.compact) {
          if (measuredIndirect) {
            inventory.block("measured indirect read requires a matching full-wave endpoint", opId, bufferWitness);
            continue;
          }
          inventory.buffer(inventory.compactBuffers, *proof.compact, "buffer_concurrency.compact_cases", false, [&] {
            const auto &[isStore, laneBytes, residents, masks, basis, origin] = *proof.compact;
            Array waveMasks;
            for (auto mask : masks)
              waveMasks.push_back(llvm::utohexstr(mask, true));
            Object key{{"direction", isStore ? "store" : "load"}, {"lane_bytes", laneBytes},
                       {"active_ctas_per_cu", residents}, {"wave_masks", std::move(waveMasks)}};
            if (!basis.empty())
              key["address_basis"] = Object{{"lane_basis_bytes", Array(basis)},
                  {"wave_basis_bytes", Array{}}, {"packet_basis_bytes", Array{}}, {"origin_phase_bytes", origin}};
            return Array{std::move(key)};
          }, bufferWitness);
          continue;
        }
        if (proof.exact) {
          const bool haveStatic = profile.staticBufferPrices.count(*proof.exact);
          if (haveStatic || !proof.provedOrdinary() || profile.linearBuffer) {
            if (!haveStatic)
              if (const auto *quotes = bufferPricing.linearMasked(proof)) {
                for (auto [wave, quote] : llvm::enumerate(*quotes)) {
                  Object key{
                      {"geometry", "explicit-packet-offsets"}, {"method", quote.price.method},
                      {"direction", store ? "store" : "load"}, {"lane_bytes", width},
                      {"packets", *proof.count}, {"waves_per_cta", warps},
                      {"active_ctas_per_cu", activeBufferCTAs}, {"wave", int64_t(wave)},
                      {"issue_ns", quote.price.issue}, {"completion_ns", quote.price.completion}};
                  if (bufferPricing.workloadEnabled) {
                    key["pricing_level"] = quote.workload ? "workload" : "strict";
                    key["packet_offsets_sha256"] = digest(encode(Array(std::get<5>(*proof.exact))));
                  }
                  inventory.add("global_buffer_linear_pricing", Array{std::move(key)},
                      false, bufferWitness());
                }
                continue;
              }
            if (haveStatic || !proof.provedOrdinary()) {
              inventory.buffer(inventory.staticBuffers, *proof.exact, "buffer_concurrency.static_packet_cases", !haveStatic, [&] {
                const auto &[isStore, laneBytes, waves, packets, residents, offsets] = *proof.exact;
                return Array{Object{{"direction", isStore ? "store" : "load"}, {"lane_bytes", laneBytes},
                    {"waves_per_cta", waves}, {"packets", packets}, {"active_ctas_per_cu", residents},
                    {"offsets", Array(offsets)}}};
              }, bufferWitness);
              continue;
            }
          }
        }
        if (!proof.provedOrdinary()) {
          inventory.block("buffer concurrency requires a proved lane predicate and adjacent packet geometry", opId, bufferWitness);
          continue;
        }
        llvm::SmallDenseSet<llvm::StringRef, 4> roles;
        for (int64_t wave = 0; wave < warps; ++wave) {
          const bool firstRole = roles.insert(
              bufferWaveRole(*proof.lanes, wave, warps, proof.canonicalWaveMask)).second;
          if (!firstRole && !bufferPricing.linearEnabled)
            continue;
          auto key = proof.key(store, width, warps, activeBufferCTAs, wave);
          bool haveOrdinary = profile.bufferConcurrencyPrices.count(key);
          const bool eitherOrder = proof.eitherOrder();
          std::optional<BufferConcurrencyKey> alternate;
          if (eitherOrder) {
            alternate = key;
            std::get<6>(*alternate) = "packet-major";
          }
          const bool missing = !haveOrdinary && (!alternate || !profile.bufferConcurrencyPrices.count(*alternate));
          if (missing && !measuredIndirect) {
            auto quote = bufferPricing.linearRegular(row, alternate ? *alternate : key, proof, wave);
            const auto *supplement = bufferPricing.findBufferPhaseSupplement(row, proof, key, total);
            if (supplement && (!quote || quote->workload)) {
              Object terms{{"key", bufferPricing.phaseSupplementKey(supplement->first)},
                           {"scenario", profile.bufferPhaseSupplementScenario},
                           {"source", profile.bufferPhaseSupplementSource},
                           {"calibration_sha256", profile.bufferPhaseSupplementCalibrationSHA},
                           {"issue_ns", supplement->second.issue},
                           {"completion_ns", supplement->second.completion},
                           {"evidence", "assumption"}, {"unit", "physical_wave_batch"}};
              inventory.add("buffer_phase_supplement", Array{std::move(terms)}, false, bufferWitness());
              continue;
            }
            if (!quote || quote->workload)
              if (const auto *rowQuote = bufferPricing.findCalibratedRow(row, proof, key)) {
                inventory.add("buffer_phase_supplement", Array{bufferPricing.calibratedRowReceipt(key, *rowQuote)},
                              false, bufferWitness());
                continue;
              }
            if (quote) {
              Object quoteKey{
                  {"geometry", "regular"}, {"method", quote->price.method},
                  {"key", bufferPriceKey(alternate ? *alternate : key)}, {"wave", wave},
                  {"issue_ns", quote->price.issue}, {"completion_ns", quote->price.completion}};
              if (bufferPricing.workloadEnabled)
                quoteKey["pricing_level"] = quote->workload ? "workload" : "strict";
              inventory.add("global_buffer_linear_pricing", Array{std::move(quoteKey)},
                  false, bufferWitness());
              continue;
            }
          }
          if (!supportsBufferPriceKey(profile, key)) {
            inventory.block("buffer geometry lies outside the supported price key format", opId, bufferWitness);
            continue;
          }
          if (!firstRole && !missing)
            continue;
          inventory.buffer(inventory.ordinaryBuffers, std::make_pair(key, eitherOrder), "buffer_concurrency.cases", missing, [&] {
            Array keys{bufferPriceKey(key)};
            if (alternate)
              keys.push_back(bufferPriceKey(*alternate));
            return keys;
          }, bufferWitness);
          if (measuredIndirect) {
            const auto &selected = (!haveOrdinary && alternate) ? *alternate : key;
            inventory.buffer(inventory.indirectBuffers, selected, "buffer_concurrency.indirect_cases",
                !profile.indirectBufferPrices.count(selected), [&] { return Array{bufferPriceKey(selected)}; }, bufferWitness);
          }
        }
      }
      ++inspectedCTATemplates;
      if (singleRoundTemplate)
        break;
      continue;
    }
    std::string sharedMemoryResource;
    if (!profile.sharedGlobalMemory.empty())
      sharedMemoryResource = "cu" + std::to_string(cu) +
          (profile.sharedReadWrite ? ":global_memory_shared" : ":global_load_shared");
    const auto sharedBufferReadResource = profile.sharedBufferRead.empty() ? std::string()
        : "cu" + std::to_string(cu) + ":buffer_load_shared";
    struct PipelineResources {
      bool partitioned = false;
      int64_t partitions = 1;
      std::array<std::optional<unsigned>, 16> ids;
    };
    llvm::StringMap<PipelineResources> computeResources;
    auto computeService=[&](const Price &price,int64_t wave,int64_t count) {
      if (price.pipeline == "wave_predicate_issue") {
        std::string name = "cu" + std::to_string(cu) + ":slot" + std::to_string(slot) +
            ":wave" + std::to_string(wave) + ":predicate_issue";
        double interval = double(h.waveSize) / price.rate;
        return std::make_pair(interval, EarlyServiceRequest{builder.resource(name), count * interval});
      }
      auto [entry, added] = computeResources.try_emplace(price.pipeline);
      auto &pipeline = entry->second;
      if (added && profile.partitionedPipelines.count(price.pipeline)) {
        pipeline.partitioned = true;
        pipeline.partitions = profile.partitionsPerCU;
      }
      auto partition = (slot * warps + wave) % pipeline.partitions;
      auto &id = pipeline.ids[partition];
      if (!id) {
        std::string name = "cu" + std::to_string(cu) + ":";
        if (pipeline.partitioned)
          name += "partition" + std::to_string(partition) + ":";
        id = builder.resource(name + price.pipeline);
      }
      double interval=double(h.waveSize)*pipeline.partitions/price.rate;
      return std::make_pair(interval,EarlyServiceRequest{*id,count*interval});
    };
    currentCTAStart = tasks.size();
    IDs beginDeps;
    if (!internCTATasks)
      if (auto found = slotFinish.find({cu,slot}); found != slotFinish.end())
        beginDeps.insert(found->second);
    int64_t begin = builder.task("cta"+std::to_string(cta)+":admit",beginDeps,0.,{});
    using WaveResults = llvm::SmallVector<int64_t, 4>;
    std::vector<WaveResults> mapped;
    WaveResults launchArgumentOutput;
    mapped.reserve(instances.size());
    std::vector<int64_t> terminal;
    terminal.reserve(std::min<size_t>(instances.size() * warps, taskBudget));
    IDs priorScratchUsers;
    std::map<int64_t, IDs> scratchResults;
    std::map<std::pair<int64_t, int64_t>, RegisterReadiness> registerReady;
    llvm::SmallVector<int64_t, 16> waveIssueTail;
    std::vector<llvm::SmallVector<int64_t, 16>> bufferIssuePrefixes(
        profile.loopBufferIssueLookahead ? warps : 0);
    mlir::Block *waveIssueBlock = nullptr;
    llvm::SmallVector<int64_t, 8> readWindowTail(readWindow ? warps : 0, -1);
    int64_t lastBufferStore = -1;
    if (waveIssueEnabled)
      waveIssueTail.assign(warps, -1);
    auto appendWaveIssue = [&](int64_t wave, int64_t id, double releaseDelay) {
      auto &tail = waveIssueTail[wave];
      auto &node = tasks[id];
      if (tail >= 0 && !llvm::is_contained(node.dependencies, unsigned(tail)) &&
          !llvm::is_contained(node.issueDependencies, unsigned(tail))) {
        node.issueDependencies.push_back(tail);
        addedWaveIssueEdges += occurrences;
      }
      node.issueReleaseDelay = releaseDelay;
      tail = id;
    };
    auto appendBufferIssue = [&](int64_t wave, int64_t id, double releaseDelay) {
      auto &prefixes = bufferIssuePrefixes[wave];
      auto &node = tasks[id];
      const auto window = *profile.loopBufferIssueLookahead;
      if (prefixes.size() >= window) {
        node.issueDependencies.push_back(prefixes[prefixes.size() - window]);
        addedWaveIssueEdges += occurrences;
      }
      node.issueReleaseDelay = releaseDelay;
      // Prefix completion is the maximum issue release of every older
      // enrolled read. Thus the candidate may bypass at most window-1 reads.
      IDs issueDeps{id};
      if (!prefixes.empty())
        issueDeps.insert(prefixes.back());
      prefixes.push_back(builder.task("buffer_read_issue_prefix", IDs{}, 0., {}, issueDeps));
    };
    for (const auto &instance : instances) {
      const int64_t instanceIndex = mapped.size();
      const int64_t opId = instance.operation;
      const auto name = instance.name;
      const auto &node = *nodes.at(opId);
      const bool ordered = waveIssueEnabled && orderedWaveOperations.contains(opId) &&
                           !profile.loopBufferIssueLookahead;
      if (priceLaunchArgument && name == "tt.get_num_programs") {
        if (!launchArgumentScope.applicable())
          return fail("launch argument scope: " + launchArgumentScope.reason);
        if (operationIDs.lookup(launchArgumentScope.primary) != opId) {
          if (launchArgumentOutput.empty())
            return fail("same-axis launch argument source has no earlier SSA readiness");
          mapped.push_back(launchArgumentOutput);
          forwardedLaunchArgumentReads += occurrences;
          coverage["tt.get_num_programs|same-axis-forwarded"] += occurrences;
          continue;
        }
        uint64_t consumerWaves = 0;
        for (auto *read : launchArgumentScope.reads) {
          auto mask = consumerMasks.find(operationIDs.lookup(read));
          if (mask == consumerMasks.end()) {
            consumerWaves = (uint64_t(1) << warps) - 1;
            break;
          }
          consumerWaves |= mask->second;
        }
        const auto latency = profile.launchArguments->completion;
        if (exceedsTaskBudget(tasks.size() + warps))
          return fail("launch argument task budget exceeded");
        for (int64_t wave = 0; wave < warps; ++wave) {
          if (!(consumerWaves & (uint64_t(1) << wave))) {
            launchArgumentOutput.push_back(begin);
            continue;
          }
          auto label = includeTrace ? "cta" + std::to_string(cta) + ":w" +
              std::to_string(wave) + ":launch_argument:warm_joint_assumption" :
              std::string();
          // No generic VALU/SALU interval and no invented shared SMEM cap.
          // This is conditional marginal joint-wait readiness from admission.
          auto id = builder.task(label, IDs{begin}, latency, {});
          launchArgumentOutput.push_back(id);
          terminal.push_back(id);
          modeledLaunchArgumentPackets += occurrences;
        }
        mapped.push_back(launchArgumentOutput);
        coverage["tt.get_num_programs|warm-joint-assumption"] += occurrences;
        std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
        continue;
      }
      // Ordered runs must stay within a single expanded iteration. Loop
      // control events and unmodeled operations delimit runs in the body.
      if (profile.loopLocalWaveIssueOrder) {
        auto *block = instance.inLoop ? loopIssueBlocks.lookup(opId) : nullptr;
        if (block != waveIssueBlock) {
          std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
          for (auto &prefix : bufferIssuePrefixes)
            prefix.clear();
        }
        waveIssueBlock = block;
      }
      if (profile.loopBufferIssueLookahead &&
          ((!instance.memoryEffectNone && name != "hcug.buffer_load") ||
           name == "tt.reduce" || scans.count(opId) || name == "ttg.convert_layout" ||
           name.starts_with("scf.for.")))
        for (auto &prefix : bufferIssuePrefixes)
          prefix.clear();
      if (readWindow && readWindow->packetAt.count(instanceIndex)) {
        if (exceedsTaskBudget(tasks.size() + warps))
          return fail("whole-kernel buffer read window task budget exceeded");
        const auto packet = readWindow->packetAt.at(instanceIndex);
        const auto packets = int64_t(readWindow->packetAt.size());
        const auto spacing = readWindow->endpoint.issue / packets;
        const auto waitedPackets = profile.bufferReadWindows->drain ? packet : packets - 1;
        const auto latency = readWindow->endpoint.completion - waitedPackets * spacing;
        WaveResults output;
        for (int64_t wave = 0; wave < warps; ++wave) {
          IDs deps{begin}, issueDeps;
          for (auto dependency : instance.dependencies)
            deps.insert(mapped.at(dependency)[wave]);
          if (readWindowTail[wave] >= 0)
            issueDeps.insert(readWindowTail[wave]);
          const auto waveName = "cu" + std::to_string(cu) + ":slot" +
              std::to_string(slot) + ":wave" + std::to_string(wave);
          const auto label = includeTrace ? "cta" + std::to_string(cta) + ":w" + std::to_string(wave) +
              ":" + std::to_string(opId) + ":hcug.buffer_load:window_packet" + std::to_string(packet) : "";
          const auto id = builder.task(label, deps, latency,
                               Services{builder.service(waveName + ":memory_issue", spacing)}, issueDeps);
          // The measured window already includes the memory service of these
          // loads. Retain SSA completion per packet and reserve issue once.
          if (issueOrderBody || ordered)
            appendWaveIssue(wave, id, spacing);
          else
            tasks[id].issueReleaseDelay = spacing;
          readWindowTail[wave] = id;
          output.push_back(id);
          terminal.push_back(id);
        }
        bufferRequestCounts[{false, 4}] += occurrences * warps;
        coverage["hcug.buffer_load|independent-read-window"] += occurrences;
        mapped.push_back(std::move(output));
        continue;
      }
      auto syncScratch = [&](const std::string &prefix, llvm::MutableArrayRef<int64_t> ready) {
        auto found = scratchReuseBefore.find(opId);
        const bool pathScratchBarrier = useControl && !priorScratchUsers.empty();
        if (!pathScratchBarrier && found == scratchReuseBefore.end())
          return;
        IDs deps(ready.begin(), ready.end());
        if (pathScratchBarrier) {
          deps.insert(priorScratchUsers.begin(), priorScratchUsers.end());
        } else {
          for (auto before : found->second) {
            const auto &users = scratchResults.at(before);
            deps.insert(users.begin(), users.end());
          }
        }
        auto release = builder.task(prefix + ":scratch_reuse_barrier", deps,
                            h.parameters.at("barrier_latency"), {});
        std::fill(ready.begin(), ready.end(), release);
      };
      if (matrixOperandIds.count(opId)) {
        // The matrix service accounts for the conversion. Its inputs still
        // depend on the complete producer result in this wave.
        WaveResults output;
        for (int64_t wave = 0; wave < warps; ++wave) {
          IDs dependencies{begin};
          for (auto producer : instance.dependencies)
            dependencies.insert(mapped.at(producer)[wave]);
          output.push_back(builder.task("mmac_operand_input", dependencies, 0., {}));
        }
        mapped.push_back(std::move(output));
        coverage["ttg.convert_layout|integrated_mmac_operand"] += occurrences;
        continue;
      }
      if (opId == matrixDotId) {
        IDs ready{begin};
        for (auto producer : instance.dependencies) {
          const auto &outputs = mapped.at(producer);
          ready.insert(outputs.begin(), outputs.end());
        }
        ready.insert(priorScratchUsers.begin(), priorScratchUsers.end());
        auto complete = builder.task("mmac_core_iteration", ready, matrixIterationNs, {});
        mapped.emplace_back(warps, complete);
        terminal.push_back(complete);
        priorScratchUsers = IDs{complete};
        coverage["tt.dot|projected_gfx936_mmac"] += occurrences;
        continue;
      }
      if (auto pair = pairedDivRem.find(opId); pair != pairedDivRem.end()) {
        // Paired operations are adjacent in a region-free block. Both SSA
        // results wait on the preceding priced instance and any fragments.
        if (mapped.empty() || instances[mapped.size() - 1].operation != pair->second)
          return fail("div/rem packet is not consecutive in the execution plan");
        if (useRegisterDependencies)
          for (int64_t wave = 0; wave < warps; ++wave)
            if (auto ready = registerReady.find({instanceIndex - 1, wave}); ready != registerReady.end())
              registerReady[{instanceIndex, wave}] = ready->second;
        auto output = mapped.back();
        mapped.push_back(std::move(output));
        coverage["arith.divrem_shared_result"] += occurrences;
        continue;
      }
      auto exchange = exchanges.find(opId);
      if (exchange != exchanges.end()) {
        std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
        const auto &plan = exchange->second;
        std::string prefix = "cta" + std::to_string(cta) + ":convert" + std::to_string(opId);
        auto wavePath = [&](int64_t wave) { return prefix + ":w" + std::to_string(wave); };
        auto valuService = [&](const ExchangePrice &price, int64_t wave, int64_t groups) {
          auto partitions = profile.partitionedPipelines.count("valu") ? profile.partitionsPerCU : 1;
          Price priced{price.completion, double(h.waveSize) * partitions / price.issue, "valu"};
          return computeService(priced, wave, groups).second;
        };
        WaveResults output;
        for (int64_t wave = 0; wave < warps; ++wave) {
          IDs deps{begin};
          for (auto source : instance.dependencies)
            deps.insert(mapped.at(source)[wave]);
          if (plan.write) deps.insert(priorScratchUsers.begin(), priorScratchUsers.end());
          auto id = builder.task(wavePath(wave) + ":ready", deps, 0., {});
          for (const auto &stage : plan.waveStages) {
            auto interval = stage.price.issue;
            Services services;
            if (stage.mechanism == "lane_alu" || stage.mechanism == "dpp") {
              services.push_back(valuService(stage.price, wave, stage.groups));
            } else {
              auto issue = "cu" + std::to_string(cu) + ":slot" + std::to_string(slot) +
                  ":wave" + std::to_string(wave) + ":lgkm_issue";
              services.push_back(builder.service(issue, stage.groups * interval));
            }
            id = builder.task(wavePath(wave) + ":" + stage.mechanism, IDs{id},
                      stage.price.completion + (stage.groups - 1) * interval, std::move(services));
          }
          output.push_back(id);
        }
        if (plan.write) {
          syncScratch(prefix, output);
          auto exchangePhase = [&](const SharedSide &phase, bool read, int64_t wave, int64_t dep,
                                   const std::string &label) {
            auto cuName = "cu" + std::to_string(cu);
            auto issue = cuName + ":slot" + std::to_string(slot) + ":wave" + std::to_string(wave) + ":lgkm_issue";
            auto bytes = phase.laneBytes * h.waveSize * phase.groupsPerWave;
            if (phase.paddingAddress) {
              const auto &price = *phase.paddingAddress;
              // Dependent shift, shift and add use measured VALU as a proxy.
              // The addresses for distinct groups can be pipelined.
              auto groups = 3 * phase.groupsPerWave;
              dep = builder.task(label + ":padding_address", IDs{dep},
                         3 * price.completion + (groups - 3) * price.issue,
                         Services{valuService(price, wave, groups)});
            }
            Services services{builder.service(issue, phase.groupsPerWave * phase.price.issue)};
            const auto accounting = profile.exchangeCapacityAccounting;
            // The optional width4/no-conflict proxy is a sensitivity endpoint,
            // not an assertion that all ownership or occupancy conditions match.
            const bool useCapacity = accounting == Profile::ExchangeCapacityAccounting::Legacy ||
                (accounting == Profile::ExchangeCapacityAccounting::Width4NoConflictProxy &&
                 phase.laneBytes == 4 && phase.bankRounds == 1);
            if (useCapacity)
              services.push_back(builder.service(cuName + ":shared",
                  bytes * phase.bankRounds / h.parameters.at("shared_bandwidth")));
            if (profile.exchangeCapacityDiagnostic) {
              auto &geometry = exchangeCapacityGeometries[{read, phase.laneBytes,
                  phase.groupsPerWave, phase.bankRounds, useCapacity}];
              geometry[0] += occurrences;
              geometry[1] += occurrences * bytes;
            }
            return builder.task(label, IDs{dep}, phase.price.completion + (phase.groupsPerWave - 1) * phase.price.issue,
                        std::move(services));
          };
          auto sync = [&](const std::string &label) {
            if (plan.waveSync) return; // Same-wave release already follows its own LDS completion.
            auto release = builder.task(label, IDs(output.begin(), output.end()), h.parameters.at("barrier_latency"), {});
            std::fill(output.begin(), output.end(), release);
          };
          for (int64_t repetition = 0; repetition < plan.repetitions; ++repetition) {
            auto suffix = ":round" + std::to_string(repetition);
            if (repetition) sync(prefix + suffix + ":reuse");
            for (int64_t wave = 0; wave < warps; ++wave)
              output[wave] = exchangePhase(*plan.write, false, wave, output[wave], wavePath(wave) + suffix + ":lds_write");
            sync(prefix + suffix + ":release");
            for (int64_t wave = 0; wave < warps; ++wave)
              output[wave] = exchangePhase(*plan.read, true, wave, output[wave], wavePath(wave) + suffix + ":lds_read");
          }
          priorScratchUsers = IDs(output.begin(), output.end());
          if (!scratchReuseBefore.empty())
            scratchResults[opId] = priorScratchUsers;
        }
        if (exceedsTaskBudget(tasks.size())) return fail("whole-kernel layout exchange task budget exceeded");
        terminal.insert(terminal.end(), output.begin(), output.end());
        mapped.push_back(std::move(output));
        coverage["ttg.convert_layout|" + std::string(plan.route())] += occurrences;
        continue;
      }
      if (name=="tt.reduce") {
        std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
        auto found=reductions.find(opId);if(found==reductions.end())return fail("reduction implementation unavailable");
        auto &r=found->second;std::string prefix="cta"+std::to_string(cta)+":reduce"+std::to_string(opId);
        auto priced=[&](const std::string &key,const IDs &deps,const std::string &label,int64_t wave) {
          auto &p=profile.prices.at(key);auto issue=computeService(p,wave,1);
          return builder.task(label,deps,p.latency,Services{std::move(issue.second)});
        };
        auto shared=[&](const IDs &deps,int64_t bytes,const std::string &label) {
          return builder.task(label,deps,bytes?h.parameters.at("shared_latency"):0.,
              bytes?Services{builder.service("cu"+std::to_string(cu)+":shared",bytes/h.parameters.at("shared_bandwidth"))}:Services{});
        };
        auto rowLdsTask = [&](const RowLdsBatch &batch, const IDs &deps, int64_t wave,
                              const std::string &label, llvm::StringRef phase) {
          auto cuName = "cu" + std::to_string(cu);
          auto issue = cuName + ":slot" + std::to_string(slot) + ":wave" +
                       std::to_string(wave) + ":lgkm_issue";
          const auto accounting = profile.exchangeCapacityAccounting;
          // Reuse the ordinary layout exchange diagnostic scenario. Only
          // a full active B32 wave with no duplicate word within either
          // logical half wave and no conflict matches the legacy proxy.
          const bool useCapacity = accounting == Profile::ExchangeCapacityAccounting::Legacy ||
              (accounting == Profile::ExchangeCapacityAccounting::Width4NoConflictProxy &&
               batch.activeLanes == 64 && batch.transferredWords == 64 &&
               batch.nonemptyHalfWaves == 2 && batch.bankRounds == 1);
          Services services{builder.service(issue, batch.price.issue)};
          if (useCapacity)
            services.push_back(builder.service(cuName + ":shared", 4 * batch.transferredWords *
                batch.bankRounds / h.parameters.at("shared_bandwidth")));
          if (profile.exchangeCapacityDiagnostic && batch.transferredWords)
            rowLdsCapacityGeometries[{phase.str(), batch.activeLanes, batch.transferredWords,
                batch.nonemptyHalfWaves, batch.bankRounds, batch.sumBankRounds, useCapacity}] += occurrences;
          return builder.task(label, deps, batch.price.completion, std::move(services));
        };
        auto waveDependencies = [&](int64_t wave) {
          IDs deps{begin};
          for (auto dependency : instance.dependencies)
            deps.insert(mapped.at(dependency)[wave]);
          return deps;
        };
        if (r.localPlan) {
          const auto &plan = *r.localPlan;
          const int64_t fields = plan.tuple ? 2 : 1;
          const int64_t packets = std::max<int64_t>(1, r.rowPackets);
          size_t perPacket = size_t(r.localSteps) * plan.combine.size();
          for (const auto &step : plan.xorSteps)
            perPacket += fields * step.components.size() + plan.combine.size();
          if (exceedsTaskBudget(tasks.size() + warps * (1 + packets * perPacket)))
            return fail("whole-kernel local reduction component task budget exceeded");
          WaveResults output;
          for (int64_t wave = 0; wave < warps; ++wave) {
            auto initial = waveDependencies(wave);
            auto stem = prefix + ":w" + std::to_string(wave);
            auto combine = [&](const IDs &inputs, const std::string &label) {
              IDs results;
              std::vector<int64_t> componentTasks;
              for (const auto &component : plan.combine) {
                IDs deps;
                if (component.dependencies.empty()) deps = inputs;
                else for (auto predecessor : component.dependencies)
                  deps.insert(componentTasks[predecessor]);
                auto [interval, usage] = computeService(component.price, wave, 1);
                componentTasks.push_back(builder.task(label + ":" + component.key, deps,
                    component.price.latency, Services{std::move(usage)}));
              }
              for (auto index : plan.results) results.insert(componentTasks[index]);
              return results;
            };
            IDs completed;
            for (int64_t packet = 0; packet < packets; ++packet) {
              auto packetLabel = stem + ":packet" + std::to_string(packet);
              auto ready = initial;
              for (int64_t fold = 0; fold < r.localSteps; ++fold)
                ready = combine(ready, packetLabel + ":fold" + std::to_string(fold));
              for (const auto &step : plan.xorSteps) {
                auto stepLabel = packetLabel + ":xor" + std::to_string(step.mask);
                IDs merge = ready;
                for (int64_t field = 0; field < fields; ++field) {
                  auto deps = ready;
                  auto fieldLabel = stepLabel + ":field" + std::to_string(field);
                  unsigned stage = 0;
                  for (const auto &component : step.components) {
                    Services services;
                    if (component.mechanism == "dpp" || component.mechanism == "lane_alu") {
                      auto partitions = profile.partitionedPipelines.count("valu") ?
                          profile.partitionsPerCU : 1;
                      Price wavePrice{component.price.completion,
                          double(h.waveSize) * partitions / component.price.issue, "valu"};
                      services.push_back(computeService(wavePrice, wave, 1).second);
                    } else {
                      auto pipe = "cu" + std::to_string(cu) + ":slot" + std::to_string(slot) +
                          ":wave" + std::to_string(wave) + ":lgkm_issue";
                      services.push_back(builder.service(pipe, component.price.issue));
                    }
                    deps = {builder.task(fieldLabel + ":" + std::to_string(stage++) + ":" + component.mechanism,
                        deps, component.price.completion, std::move(services))};
                  }
                  merge.insert(deps.begin(), deps.end());
                }
                ready = combine(merge, stepLabel + ":combine");
              }
              completed.insert(ready.begin(), ready.end());
            }
            output.push_back(builder.task(stem + ":component_complete", completed, 0., {}));
          }
          terminal.insert(terminal.end(), output.begin(), output.end());
          mapped.push_back(std::move(output));
          coverage["tt.reduce|" + r.combiner + "|typed-components"] += occurrences;
          continue;
        }
        auto waveInput = [&](int64_t wave) {
          return builder.task(prefix + ":w" + std::to_string(wave) + ":ready",
                      waveDependencies(wave), 0., {});
        };
        auto packetInputs = [&](int64_t wave) -> std::vector<IDs> {
          auto plan = rowInputPlans.find(opId);
          if (plan == rowInputPlans.end())
            return {};
          auto whole = llvm::find_if(instance.dependencies, [&](auto dependency) {
            return instances[dependency].operation == plan->second.producer;
          });
          if (whole == instance.dependencies.end())
            return {};
          auto registerTimes = registerReady.find({*whole, wave});
          if (registerTimes == registerReady.end() ||
              int64_t(registerTimes->second.groups.size()) != plan->second.registersPerLane)
            return {};
          auto wholeWave = mapped.at(*whole)[wave];
          auto other = waveDependencies(wave);
          other.erase(wholeWave);
          other.insert(registerTimes->second.common.begin(), registerTimes->second.common.end());
          std::vector<IDs> ready;
          for (const auto &registers : plan->second.packets) {
            IDs deps = other;
            for (auto reg : registers) {
              auto result = registerTimes->second.groups[reg];
              deps.insert(result < 0 ? wholeWave : result);
            }
            // With any uncovered operand the original producer join already
            // covers all inputs of this row packet.
            if (deps.count(wholeWave))
              ready.emplace_back();
            else
              ready.push_back(std::move(deps));
          }
          return ready;
        };
        WaveResults inputs, output;
        IDs stores;
        if (scratchReuseBefore.count(opId) ||
            (useControl && r.waves > 1 && !priorScratchUsers.empty())) {
          for (int64_t wave = 0; wave < warps; ++wave)
            inputs.push_back(waveInput(wave));
          syncScratch(prefix, inputs);
        }
        for (int64_t wave=0;wave<warps;++wave) {
          int64_t id = inputs.empty() ? waveInput(wave) : inputs[wave];
          if (r.rowPackets) {
            auto wavePrefix = prefix + ":w" + std::to_string(wave);
            auto ready = inputs.empty() ? packetInputs(wave) : std::vector<IDs>{};
            IDs completed;
            for (int64_t packet = 0; packet < r.rowPackets; ++packet) {
              bool released = !ready.empty() && !ready[packet].empty();
              if (exceedsTaskBudget(tasks.size() + r.localSteps + 2 + released))
                return fail("whole-kernel row reduction packet task budget exceeded");
              auto packetPrefix = wavePrefix + ":row" + std::to_string(packet);
              auto part = id;
              if (released) {
                part = builder.task(packetPrefix + ":input_registers", ready[packet], 0., {});
                releasedRowPackets += occurrences;
              }
              for (int64_t step = 0; step < r.localSteps; ++step)
                part = priced(r.localKey, IDs{part}, packetPrefix + ":local" + std::to_string(step), wave);
              if (r.lanes > 1)
                part = priced(waveKey(r, r.lanes, false), IDs{part}, packetPrefix + ":wave", wave);
              completed.insert(part);
              if (!r.rowLds.empty()) {
                const auto &batch = r.rowLds[wave].partialStores[packet];
                if (batch.transferredWords) {
                  IDs ready = priorScratchUsers;
                  ready.insert(part);
                  stores.insert(rowLdsTask(batch, ready, wave, packetPrefix + ":partial_store", "partial_store"));
                }
              }
            }
            auto complete = builder.task(wavePrefix + ":rows_complete", completed, 0., {});
            output.push_back(complete);
            if (!r.rowLds.empty())
              stores.insert(complete); // Whole CTA arrives, including predicate-off waves.
            continue;
          }
          for(int64_t step=0;step<r.localSteps;++step)
            id=priced(r.localKey,IDs{id},prefix+":local"+std::to_string(step),wave);
          if(r.lanes>1)id=priced(waveKey(r,r.lanes,false),IDs{id},prefix+":wave",wave);
          output.push_back(id);
          if(r.waves>1) {
            IDs ready = priorScratchUsers;
            ready.insert(id);
            stores.insert(shared(ready,wave<r.waves?4:0,prefix+":partial-store"));
          }
        }
        if (!r.rowLds.empty()) {
          auto release = builder.task(prefix + ":barrier1", stores, h.parameters.at("barrier_latency"), {});
          IDs committed{release};
          for (int64_t wave = 0; wave < warps; ++wave) {
            const auto &path = r.rowLds[wave];
            auto stem = prefix + ":w" + std::to_string(wave);
            for (size_t round = 0; round < path.partialLoads.size(); ++round) {
              if (!path.partialLoads[round].transferredWords) continue;
              auto stage = stem + ":merge" + std::to_string(round);
              auto read = rowLdsTask(path.partialLoads[round], IDs{release}, wave, stage + ":read", "partial_read");
              auto merged = priced(waveKey(r, r.waves, true), IDs{read}, stage + ":wave", wave);
              committed.insert(rowLdsTask(path.mergedStores[round], IDs{merged}, wave, stage + ":write", "merged_store"));
            }
          }
          auto finished = builder.task(prefix + ":barrier2", committed, h.parameters.at("barrier_latency"), {});
          for (int64_t wave = 0; wave < warps; ++wave) {
            IDs ready{finished};
            auto stem = prefix + ":w" + std::to_string(wave);
            for (auto [packet, batch] : llvm::enumerate(r.rowLds[wave].resultLoads))
              ready.insert(rowLdsTask(batch, IDs{finished}, wave,
                                      stem + ":result_read" + std::to_string(packet), "result_read"));
            output[wave] = builder.task(stem + ":result_complete", ready, 0., {});
          }
          priorScratchUsers = IDs(output.begin(), output.end());
        } else if(r.waves>1) {
          auto sync=builder.task(prefix+":barrier1",stores,h.parameters.at("barrier_latency"),{});IDs commits;
          for(int64_t wave=0;wave<warps;++wave) {
            int64_t read=shared(IDs{sync},wave==0?r.waves*4:0,prefix+":partial-load");
            auto merged=priced(waveKey(r,r.waves,true),IDs{read},prefix+":partial-wave",wave);
            commits.insert(shared(IDs{merged},wave==0?4:0,prefix+":result-store"));
          }
          auto sync2=builder.task(prefix+":barrier2",commits,h.parameters.at("barrier_latency"),{});
          for(int64_t wave=0;wave<warps;++wave)output[wave]=shared(IDs{sync2},4,prefix+":result-load");
          if (useControl || hasLdsExchange || hasCrossWaveRows || hasScanScratch || !scratchReuseBefore.empty())
            priorScratchUsers = IDs(output.begin(), output.end());
        }
        if (r.waves > 1 && !scratchReuseBefore.empty())
          scratchResults[opId] = priorScratchUsers;
        if (exceedsTaskBudget(tasks.size())) return fail("whole-kernel semantic service task budget exceeded");
        terminal.insert(terminal.end(), output.begin(), output.end());
        mapped.push_back(std::move(output));
        coverage["tt.reduce|"+r.element] += occurrences;
        continue;
      }
      if (ldsStores.count(opId)) {
        std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
        const auto *access = sceneAccess(instance);
        if (!access || !access->getBoolean("available").value_or(false))
          return fail(access ? access->getString("reason").value_or("no ordinary LDS store geometry").str()
                             : "no ordinary LDS store geometry");
        const auto activeWaves = access->getInteger("lds_store_active_waves").value_or(0);
        IDs deps{begin};
        for (auto dependency : instance.dependencies)
          deps.insert(mapped.at(dependency).begin(), mapped.at(dependency).end());
        auto tag = includeTrace ? "cta" + std::to_string(cta) + ":" +
                       std::to_string(opId) + ":lds_store" : "";
        if (exceedsTaskBudget(tasks.size() + 1))
          return fail("whole-kernel LDS store task budget exceeded");
        auto key = ldsOrdinaryStorePriceKey(*access);
        auto found = profile.prices.find(key);
        if (found == profile.prices.end() || found->second.pipeline != "lds_store")
          return fail("missing ordinary LDS store service: " + key);
        const auto &price = found->second;
        // The measured completion covers the canonical EXEC controls.
        // Count the wave packets that contend for the shared LDS pipeline.
        const auto completed = builder.task(tag, deps, price.latency, Services{builder.service(
            "cu" + std::to_string(cu) + ":shared", 64. * activeWaves / price.rate)});
        mapped.emplace_back(warps, completed);
        terminal.push_back(completed);
        coverage[key] += occurrences;
        continue;
      }
      if (ldsAtomics.count(opId)) {
        std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
        auto *access = sceneAccess(instance);
        if (!access || !access->getBoolean("available").value_or(false)) {
          auto reason = access ? access->getString("reason").value_or("no LDS atomic geometry")
                               : "no LDS atomic geometry";
          if (access)
            result["failed_lds_atomic"] = Object(*access);
          return fail(reason.str());
        }
        const auto &packets = *access->getArray("lds_atomic_packets");
        if (exceedsTaskBudget(tasks.size() + packets.size()))
          return fail("whole-kernel LDS atomic task budget exceeded");
        IDs deps{begin};
        for (auto dependency : instance.dependencies)
          deps.insert(mapped.at(dependency).begin(), mapped.at(dependency).end());
        int64_t completed = -1;
        for (const auto &packet : packets) {
          auto key = ldsAtomicPriceKey(*access, *packet.getAsObject());
          auto found = profile.prices.find(key);
          if (found == profile.prices.end() || found->second.pipeline != "lds_atomic")
            return fail("missing LDS atomic service: " + key);
          const auto &price = found->second;
          // One measured packet is a CTA-wide submission to the same LDS
          // bins. Use its drain completion and share the CU LDS service.
          // Preserve packet order for repeated aliases in one instruction.
          auto label = includeTrace ? "cta" + std::to_string(cta) + ":" +
                         std::to_string(opId) + ":lds_atomic" : "";
          completed = builder.task(label, deps, price.latency, Services{builder.service(
              "cu" + std::to_string(cu) + ":shared", 64. * warps / price.rate)});
          deps = IDs{completed};
          coverage[key] += occurrences;
        }
        mapped.emplace_back(warps, completed);
        terminal.push_back(completed);
        continue;
      }
      if (auto found = scans.find(opId); found != scans.end()) {
        std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
        const auto &scan = found->second;
        const auto directionWords = scan.rowsPerWave * 4;
        const int64_t prefixSteps = llvm::Log2_64(scan.lanes);
        const auto prefix = "cta" + std::to_string(cta) + ":scan" + std::to_string(opId);
        WaveResults ready, output;
        IDs stores;
        // Fuse equivalent row packets into a stage. Completion for independent
        // chunks is one dependent prefix plus their additional issue windows.
        auto compute = [&](int64_t wave, const IDs &deps, const std::string &label,
                           double latency, double valuNs, double lgkmNs = 0.) {
          Services services;
          if (valuNs > 0.) {
            auto valu = computeService(scan.add, wave, 1).second;
            valu.duration = valuNs;
            services.push_back(valu);
          }
          if (lgkmNs > 0.) {
            auto lgkm = "cu" + std::to_string(cu) + ":slot" + std::to_string(slot) +
                        ":wave" + std::to_string(wave) + ":lgkm_issue";
            services.push_back(builder.service(lgkm, lgkmNs));
          }
          return builder.task(label, deps, latency, std::move(services));
        };
        auto shared = [&](int64_t wave, const IDs &deps, const std::string &label,
                          ExchangePrice price, int64_t groups) {
          const auto cuName = "cu" + std::to_string(cu);
          const auto lgkm = cuName + ":slot" + std::to_string(slot) + ":wave" +
                            std::to_string(wave) + ":lgkm_issue";
          return builder.task(label, deps, price.completion + (groups - 1) * price.issue,
                      Services{builder.service(lgkm, groups * price.issue),
                               builder.service(cuName + ":shared", groups * directionWords /
                                   h.parameters.at("shared_bandwidth"))});
        };
        for (int64_t wave = 0; wave < warps; ++wave) {
          IDs deps{begin};
          for (auto dependency : instance.dependencies)
            deps.insert(mapped.at(dependency)[wave]);
          const auto addIssue = computeService(scan.add, wave, 1).first;
          const auto selectIssue = computeService(scan.select, wave, 1).first;
          const auto compareIssue = computeService(scan.compare, wave, 1).first;
          // The HCU up-shuffle forms an offset, clamps a lane ID and
          // byte-scales it in VALU, then uses the Wave64 LDS permute route.
          const auto shiftLatency = 4 * scan.laneALU.completion + scan.permute.completion;
          const auto shiftIssue = 4 * scan.laneALU.issue;
          double prefixLatency = prefixSteps * (shiftLatency + scan.compare.latency +
                                                scan.add.latency + scan.select.latency);
          double prefixVALU = prefixSteps * (shiftIssue + compareIssue + addIssue + selectIssue);
          double prefixLGKM = prefixSteps * scan.permute.issue;
          if (scan.measuredPrefix) {
            prefixLatency = scan.measuredPrefix->latency;
            prefixVALU = computeService(*scan.measuredPrefix, wave, 1).first;
            prefixLGKM = 0.; // Already included in the composite wave service.
          }
          const auto local = scan.elementsPerChunk - 1;
          const auto chunkVALU = local * addIssue + prefixVALU;
          auto latency = local * scan.add.latency + prefixLatency +
                         (scan.chunks - 1) * std::max(chunkVALU, prefixLGKM);
          auto stage = compute(wave, deps, prefix + ":prefix", latency,
                               scan.chunks * chunkVALU, scan.chunks * prefixLGKM);
          ready.push_back(stage);
        }
        int64_t release = -1;
        if (scan.ldsWrite) {
          syncScratch(prefix, ready);
          for (int64_t wave = 0; wave < warps; ++wave) {
            IDs deps = priorScratchUsers;
            deps.insert(ready[wave]);
            stores.insert(shared(wave, deps, prefix + ":partial_store", *scan.ldsWrite,
                                 scan.chunks));
          }
          release = builder.task(prefix + ":cta_barrier", stores, h.parameters.at("barrier_latency"), {});
        }
        for (int64_t wave = 0; wave < warps; ++wave) {
          auto input = ready[wave];
          if (scan.ldsRead)
            input = shared(wave, IDs{release}, prefix + ":partial_reads", *scan.ldsRead,
                           scan.chunks * scan.axisWaves);
          const auto continuationChunks = scan.chunks - scan.chunks / scan.axisBlocks;
          const auto addIssue = computeService(scan.add, wave, 1).first;
          const auto selectIssue = computeService(scan.select, wave, 1).first;
          auto adds = scan.ldsRead
              ? scan.chunks * (scan.axisWaves - 1 + scan.elementsPerChunk) + continuationChunks
              : continuationChunks + ((scan.axisBlocks > 1 || scan.lanes > 1)
                  ? scan.chunks * (scan.elementsPerChunk - 1) : 0);
          auto shifts = scan.lanes > 1 && scan.elementsPerChunk > 1 ? scan.chunks : 0;
          auto broadcasts = !scan.ldsRead && scan.lanes > 1 && scan.axisBlocks > 1
              ? continuationChunks : 0;
          auto selects = shifts + (scan.ldsRead
              ? scan.chunks * (scan.axisWaves - 1) +
                    (scan.chunks / scan.axisBlocks) * scan.elementsPerChunk
              : adds - continuationChunks);
          auto valuNs = adds * addIssue + selects * selectIssue +
                        (4 * shifts + broadcasts) * scan.laneALU.issue;
          auto lgkmNs = (shifts + broadcasts) * scan.permute.issue;
          // Carry levels serialize along the logical scan axis. Parallel
          // register rows add issue demand even when their carries overlap.
          auto chainDepth = scan.axisBlocks * (scan.axisWaves + scan.elementsPerChunk - 1);
          auto latency = std::max({valuNs, lgkmNs,
              std::min(adds, chainDepth) * scan.add.latency +
              std::min(selects, chainDepth) * scan.select.latency +
              std::min(shifts + broadcasts, chainDepth) * scan.permute.completion});
          output.push_back(compute(wave, IDs{input}, prefix + ":carry", latency, valuNs, lgkmNs));
        }
        if (scan.ldsRead) {
          priorScratchUsers = IDs(output.begin(), output.end());
          if (!scratchReuseBefore.empty())
            scratchResults[opId] = priorScratchUsers;
        }
        if (exceedsTaskBudget(tasks.size())) return fail("whole-kernel scan task budget exceeded");
        terminal.insert(terminal.end(), output.begin(), output.end());
        mapped.push_back(std::move(output));
        coverage["tt.scan|decomposed-forward-prefix"] += occurrences;
        continue;
      }
      bool loopControl = name=="scf.for.enter" || name=="scf.for.iteration" || name=="scf.for.exit";
      bool control = loopControl || name=="cf.cond_br" || name=="cf.br" ||
                     name=="scf.if.enter" || name=="scf.if.exit";
      bool buffer = name == "hcug.buffer_load" || name == "hcug.buffer_store";
      bool memory = isMemoryService(name), barrier = name == "ttg.local_barrier";
      bool bundled = bundledComparisons.count(opId);
      bool bundledCompareSelect = compareSelectMembers.count(opId);
      // Gfx936 truncation from a lane's i64 pair reads its low 32-bit VGPR.
      // With identical element ownership the cast needs no execution service.
      bool lowRegisterWord = lowRegisterWordTruncations.count(opId);
      bool representationOnly = isRepresentationOnly(name, opId);
      auto specialized = specializedKeys.find(opId);
      if (!memory && !barrier && !control && !representationOnly && !priceElementwise(name) &&
          specialized == specializedKeys.end())
        return fail("unpriced semantic operation: "+name.str());
      auto &[key, price] = lookupSemanticPrice(opId, name);
      if (!memory && !barrier && !representationOnly && !price) return fail("missing typed semantic service: "+key);
      const auto &work=staticWork.at(opId); WaveResults output;
      auto consumers = consumerMasks.find(opId);
      auto registerInputs = registerPlan.find(opId);
      bool store = name == "tt.store" || name == "hcug.buffer_store";
      const std::vector<WaveMemoryBatches> *byWave = nullptr;
      const MemoryPrice *scalarVectorPrice = nullptr;
      llvm::SmallVector<const ExchangePrice *, 8> concurrentBufferPrices;
      llvm::SmallVector<ExchangePrice, 8> linearWavePrices;
      std::optional<llvm::StringRef> scalarSignature;
      const ScalarBF16MaskPrice *scalarMaskPrice = nullptr;
      double scalarCompletion = 0.;
      bool scalarActive = false;
      bool provedScalarActive = false;
      bool symbolicAccess = false;
      bool uniformGuarded = false;
      bool signedPrefixGuarded = false;
      bool rowMasked = false;
      const Price *groupedSelect = nullptr;
      bool groupedFill = false;
      bool packetizeBuffer = false;
      int64_t logicalGroupsPerPacket = 1;
      bool isolatedBufferFallback = false;
      bool bufferIssueCandidate = false;
      bool prefixBufferProgress = false;
      bool idealIndirectData = false;
      bool measuredIndirectData = false;
      bool omitIndirectDeviceService = false;
      const Price *packedSelect = packedBufferLoads.lookup(opId);
      const double *stripedBufferRead = nullptr;
      int64_t stripedReadStride = 0;
      int64_t width = 0, vectorElements = 0;
      if (memory) {
        const auto &sceneAccesses = accesses.at(instance.scene);
        auto access = sceneAccesses.find(opId);
        auto rememberAccess = [&] {
          if (profile.unifiedPolicy)
            result["service_gap"] = service_evidence::sceneGap(
                sceneAccesses, semanticOperations, cta, instance.scene, opId, int64_t(tasks.size()));
        };
        if (access == sceneAccesses.end() ||
            !access->second->getBoolean("available").value_or(false)) {
          rememberAccess();
          auto reason = "unresolved memory access: " + std::to_string(opId);
          if ((useScalarMemory || useSymbolicLoads || rowActivity || predicateActivity) &&
              access != sceneAccesses.end())
            reason += " (" + access->second->getString("reason").value_or("unknown").str() + ")";
          return fail(reason);
        }
        const auto *row = access->second;
        rowMasked = row->getObject("buffer_row_activity");
        if (rowMasked)
          rowActivityLoads += occurrences;
        const auto *translation = row->getObject("buffer_uniform_translation");
        if (translation && !store &&
            (profile.idealIndirectBufferData || !profile.indirectBufferPrices.empty() ||
             profile.omitIndirectBufferDeviceService)) {
          if (translation->getBoolean("descriptor_range_conditioned").value_or(true))
            return fail("indirect data pricing requires a proved descriptor range");
          idealIndirectData = profile.idealIndirectBufferData;
          measuredIndirectData = !profile.indirectBufferPrices.empty();
          omitIndirectDeviceService = profile.omitIndirectBufferDeviceService;
        }
        if (translation && translatedBufferOps.insert(opId).second) {
          hasIndirectBufferLoad |= !store;
          if (!result.get("buffer_uniform_translation"))
            result["buffer_uniform_translation"] = Array{};
          Object summary{{"operation", opId}, {"conditions", Object(*translation)}};
          if (const auto *geometry = row->getObject("buffer_batch_geometry"))
            summary["first_relative_geometry"] = Object(*geometry);
          result.getArray("buffer_uniform_translation")->push_back(std::move(summary));
        }
        scalarSignature = row->getString("scalar_memory");
        if (scalarSignature) {
          if (const auto *runtimeMask = row->getObject("scalar_bf16_runtime_mask")) {
            auto describe = [&] {
              result["unpriced_scalar_bf16_mask"] = Object{
                  {"operation", opId}, {"cta", cta}, {"waves_per_cta", warps},
                  {"active_ctas_per_cu", activeBufferCTAs},
                  {"proved_access", Object(*runtimeMask)}};
            };
            if (!profile.scalarBF16Mask || !runtimeMask->getBoolean("nonzero_fill").value_or(false)) {
              describe();
              return fail("missing runtime scalar BF16 mask service");
            }
            const auto &scenario = *profile.scalarBF16Mask;
            auto endpoint = scenario.endpoints.find({warps, activeBufferCTAs});
            if (endpoint == scenario.endpoints.end()) {
              describe();
              return fail("missing resident endpoint for runtime scalar BF16 mask");
            }
            scalarMaskPrice = &endpoint->second;
            scalarActive = scenario.assumeActive;
            provedScalarActive = runtimeMask->getBoolean("proved_always_active").value_or(false);
            scalarCompletion = scalarMaskPrice->load.completion;
          } else {
            auto completion = profile.scalarMemory.find(scalarSignature->str());
            if (completion == profile.scalarMemory.end())
              return fail("missing scalar memory service: " + scalarSignature->str());
            scalarCompletion = completion->second;
            scalarActive = row->getBoolean("scalar_active").value_or(false);
            // gfx936 uses VMEM for a BF16 load even with a uniform address.
            if (store || *scalarSignature == "load_bf16" || *scalarSignature == "load_bf16_masked") {
              auto price = profile.memoryPrices.find({store, *row->getInteger("element_bytes")});
              if (price == profile.memoryPrices.end())
                return fail("missing vector issue service for scalar memory: " + scalarSignature->str());
              scalarVectorPrice = &price->second;
            }
          }
        } else {
          vectorElements = row->getInteger("vector_elements").value_or(0);
          width = vectorElements * row->getInteger("element_bytes").value_or(0);
          if (profile.loopBufferIssueLookahead && waveIssueBlock && buffer && !store) {
            auto *geometry = row->getObject("buffer_batch_geometry");
            bufferIssueCandidate = geometry && geometry->getInteger("packets_per_wave") == 1 &&
                geometry->getString("lane_pattern") == "full" &&
                row->getBoolean("mask_known").value_or(false) &&
                row->getBoolean("buffer_reference_cache").value_or(false) &&
                !translation && !rowMasked && !row->get("symbolic_anchors");
          }
          if (buffer) {
            if (profile.bufferMemoryPrices.empty() && profile.bufferConcurrencyPrices.empty())
              return fail("missing buffer memory service table");
            if (const auto *grouped = row->getObject("buffer_grouped_predicate")) {
              auto &prices = profile.groupedPredicateReads->endpoints;
              auto endpoint = prices.find({width, warps, activeBufferCTAs});
              if (endpoint == prices.end())
                return fail("missing grouped predicate read endpoint for " +
                            std::to_string(width) + " bytes/lane, " +
                            std::to_string(warps) + " waves/CTA, " +
                            std::to_string(activeBufferCTAs) + " active CTAs/CU");
              auto select = profile.prices.find("arith.select|tensor:i1,tensor:i32,tensor:i32->tensor:i32");
              if (select == profile.prices.end())
                return fail("missing vector I32 selection service for grouped buffer predicate");
              for (const auto &price : endpoint->second)
                concurrentBufferPrices.push_back(&price);
              groupedSelect = &select->second;
              groupedFill = grouped->getBoolean("fills_nonzero").value_or(true);
              groupedLoads += occurrences;
              if (auto proved = grouped->getInteger("proved_active_groups")) {
                provedGroupedLoads += occurrences;
                if (proved == grouped->getInteger("active_groups"))
                  matchingGroupedLoads += occurrences;
              }
            } else if (!profile.bufferConcurrencyPrices.empty()) {
              auto proof = bufferLookupGeometry(profile, *row, store, width,
                                                    warps, activeBufferCTAs, measuredIndirectData);
              Object physicalGeometry;
              if (useBufferRegisterAliases(registerAliasLoads.contains(opId), *row, store,
                                                width, warps, activeBufferCTAs, profile,
                                                proof, physicalGeometry))
                logicalGroupsPerPacket = 4;
              bufferPricing.tryUnpricedOrdinaryStore(*row, proof, store, width, warps, activeBufferCTAs, total, measuredIndirectData);
              const auto &order = proof.order;
              const auto &lanes = proof.lanes;
              const auto &count = proof.count;
              const auto &addressBasis = proof.addressBasis;
              const auto originPhase = proof.originPhase;
              const auto prefixColumns = proof.prefixColumns;
              const bool canUseIsolatedWave = proof.canUseIsolatedWave;
              if (prefixColumns)
                rowPrefixLoads += occurrences;
              auto matchedCompact = proof.compact ? profile.compactBufferPrices.find(*proof.compact)
                                                  : profile.compactBufferPrices.end();
              auto matchedStatic = proof.exact ? profile.staticBufferPrices.find(*proof.exact)
                                               : profile.staticBufferPrices.end();
              auto describeFailure = [&]() {
                rememberAccess();
                auto detail = describeBufferProof(proof, cta, opId, name, width, warps, activeBufferCTAs);
                // Include the footprint proof on a lookup failure even when
                // a full trace would exceed the task budget for a large grid.
                if (includeTrace) {
                  if (auto *batches = row->getArray("batches")) {
                    Array examples;
                    for (const auto &entry : llvm::ArrayRef(batches->data(), batches->size()).take_front(16)) {
                      auto &batch = *entry.getAsObject();
                      Object packet;
                      for (auto field : {"warp", "register_group", "active_lane_mask_hex",
                                         "unique_bytes", "covered_segments", "lane_address_stride_bytes"})
                        if (auto *value = batch.get(field))
                          packet[field] = *value;
                      if (auto *segments = batch.getArray("relative_segments"); segments && !segments->empty()) {
                        packet["first_relative_segment"] = segments->front();
                        packet["last_relative_segment"] = segments->back();
                      }
                      examples.push_back(std::move(packet));
                    }
                    detail["packet_examples"] = std::move(examples);
                  }
                }
                result["buffer_concurrency_failure"] = std::move(detail);
              };
              if (matchedCompact != profile.compactBufferPrices.end()) {
                if (measuredIndirectData)
                  return fail("measured indirect read requires a matching full-wave endpoint");
                for (const auto &endpoint : matchedCompact->second)
                  concurrentBufferPrices.push_back(&endpoint);
                compactBufferBatches[matchedCompact->first] += occurrences;
                usedBufferAddressBasis |= !std::get<4>(matchedCompact->first).empty();
              } else if (matchedStatic != profile.staticBufferPrices.end()) {
                for (const auto &endpoint : matchedStatic->second)
                  concurrentBufferPrices.push_back(&endpoint);
                staticBufferBatches[matchedStatic->first] += occurrences;
              } else if (const auto *quotes = bufferPricing.linearMasked(proof)) {
                linearWavePrices.resize(warps);
                for (int64_t wave = 0; wave < warps; ++wave) {
                  const auto &quote = (*quotes)[wave];
                  linearWavePrices[wave] = {quote.price.issue, quote.price.completion};
                  concurrentBufferPrices.push_back(&linearWavePrices[wave]);
                  bufferPricing.recordLinear(quote, "explicit-packet-offsets", store, width, *count,
                               warps, activeBufferCTAs, wave, occurrences);
                }
              } else if (!proof.provedOrdinary()) {
                if (!canUseIsolatedWave) {
                  describeFailure();
                  if (proof.exact)
                    return fail("missing buffer concurrency endpoint for an exact static masked packet plan");
                  return fail("buffer concurrency requires a proved lane predicate and adjacent packet geometry");
                }
                concurrentBufferPrices.assign(warps, nullptr);
                isolatedBufferFallback = true;
              } else {
                const int64_t stripe = proof.stripe();
                const bool eitherOrder = proof.eitherOrder();
                // The shared service was measured with full, adjacent
                // register slices at a fixed lane stride. Irregular bases
                // and masked references do not have that contract.
                if (!store && *lanes == "full" && stripe > 1 && !rowMasked &&
                    !row->get("symbolic_anchors") && addressBasis.empty()) {
                  auto shared = profile.sharedBufferRead.find({width, stripe});
                  if (shared != profile.sharedBufferRead.end()) {
                    stripedBufferRead = &shared->second;
                    stripedReadStride = width * stripe;
                  }
                }
                for (int64_t wave = 0; wave < warps; ++wave) {
                  auto key = proof.key(store, width, warps, activeBufferCTAs, wave);
                  const auto role = std::get<8>(key);
                  auto entry = profile.bufferConcurrencyPrices.find(key);
                  if (entry == profile.bufferConcurrencyPrices.end() && eitherOrder) {
                    std::get<6>(key) = "packet-major";
                    entry = profile.bufferConcurrencyPrices.find(key);
                  }
                  if (entry == profile.bufferConcurrencyPrices.end()) {
                    if (!measuredIndirectData) {
                      auto quote = bufferPricing.linearRegular(*row, key, proof, wave);
                      const auto *supplement = bufferPricing.findBufferPhaseSupplement(*row, proof, key, total);
                      if (supplement && (!quote || quote->workload)) {
                        concurrentBufferPrices.push_back(&supplement->second);
                        bufferPricing.supplementalBufferBatches[supplement->first] += occurrences;
                        continue;
                      }
                      if (!quote || quote->workload)
                        if (const auto *rowQuote = bufferPricing.findCalibratedRow(*row, proof, key)) {
                          concurrentBufferPrices.push_back(&rowQuote->price);
                          bufferPricing.calibratedRowBatches[key] += occurrences;
                          continue;
                        }
                      if (quote) {
                        if (linearWavePrices.empty())
                          linearWavePrices.resize(warps);
                        linearWavePrices[wave] = {quote->price.issue, quote->price.completion};
                        concurrentBufferPrices.push_back(&linearWavePrices[wave]);
                        bufferPricing.recordLinear(*quote, "regular", store, width, *count,
                                     warps, activeBufferCTAs, wave, occurrences);
                        continue;
                      }
                    }
                    if (profile.interpolateResidentBufferCTAs && !measuredIndirectData &&
                        *lanes == "full" && *order == "address-basis") {
                      auto found = bufferPricing.residencyInterpolations.try_emplace(key);
                      auto &estimate = found.first->second;
                      if (found.second) {
                        const auto maxResident = std::min({int64_t{32},
                            profile.hardware.resources.at("max_ctas_per_cu"),
                            profile.hardware.resources.at("max_waves_per_cu") / warps});
                        estimate = interpolateBufferResidency(profile.bufferConcurrencyPrices, key, maxResident);
                      }
                      if (estimate) {
                        concurrentBufferPrices.push_back(&estimate->price);
                        estimate->waveBatches += occurrences;
                        continue;
                      }
                    }
                    if (canUseIsolatedWave) {
                      concurrentBufferPrices.push_back(nullptr);
                      isolatedBufferFallback = true;
                      continue;
                    }
                    describeFailure();
                    return fail("missing buffer concurrency endpoint for " + name.str() +
                                " (" + std::to_string(width) + " bytes/lane, " +
                                std::to_string(*count) + " packets, " +
                                std::to_string(warps) + " waves/CTA, " +
                                std::to_string(activeBufferCTAs) + " active CTAs/CU, " +
                                lanes->str() + ", " + order->str() + ", stripe " +
                                std::to_string(stripe) + ", wave role " + role +
                                (originPhase ? ", origin " + std::to_string(originPhase) + " B" : "") +
                                (prefixColumns ? ", column prefix " + std::to_string(prefixColumns) : "") + ")");
                  }
                  const auto *price = &entry->second;
                  if (measuredIndirectData) {
                    auto measured = profile.indirectBufferPrices.find(key);
                    if (measured == profile.indirectBufferPrices.end()) {
                      describeFailure();
                      return fail("no measured indirect read endpoint for this geometry");
                    }
                    price = &measured->second;
                  } else if (role == "owner") {
                    auto adjusted = profile.canonicalStoreOwnerPrices.find(entry->first);
                    if (adjusted != profile.canonicalStoreOwnerPrices.end())
                      price = &adjusted->second;
                  }
                  concurrentBufferPrices.push_back(price);
                  bufferConcurrentBatches[entry->first] += occurrences;
                }
                usedBufferAddressBasis |= !addressBasis.empty();
                // The same per-register readiness construction can include
                // statically masked-off lanes. They still occupy VMEM issue
                // slots and produce a register group containing the fill value.
                const bool stripedPacketOrder = *order == "packet-major" ||
                    (*order == "either" && *count == stripe);
                prefixBufferProgress = *lanes == "prefix32" && width == 4 &&
                    stripedPacketOrder && stripe == 4 && (*count == 4 || *count == 8);
                packetizeBuffer = (profile.bufferBatchProgress || logicalGroupsPerPacket > 1) &&
                    !store && *count > 1 &&
                    !isolatedBufferFallback &&
                    (prefixBufferProgress || (!addressBasis.empty() && !proof.recoveredRegularPhaseBasis &&
                                              (*lanes == "full" || rowMasked)));
              }
            } else if (total != 1 || warps != 1 ||
                !row->getBoolean("buffer_reference_instructions").value_or(false) ||
                *row->getInteger("access_batches") > 32 ||
                *row->getInteger("active_element_slots") !=
                    *row->getInteger("access_batches") * vectorElements * h.waveSize)
              return fail("buffer memory price requires the dense, unmasked single-wave reference scenario");
          }
          const bool sharedBufferPackets = buffer && !store && !groupedSelect &&
              (stripedBufferRead || profile.sharedBufferRead.count({width, 1}));
          auto [it, inserted] = memoryBatches.try_emplace({row, logicalGroupsPerPacket});
          if (inserted)
            it->second = summarizeWaveMemory(*row, warps,
                !store && profile.replicaReadBandwidth > 0, waveCacheLoads.contains(opId),
                packetizeBuffer || sharedBufferPackets || (!buffer && profile.requestsPerWave),
                sharedBufferPackets || (!buffer && profile.sharedGlobalMemory.count({store, width})),
                profile.symbolicSameTranslation, logicalGroupsPerPacket);
          byWave = &it->second;
          if (packedSelect && (!rowMasked || !packetizeBuffer || vectorElements != 1))
            return fail("packed predicate prices require proved row-mask buffer packets");
          symbolicAccess = row->getInteger("symbolic_anchors").has_value();
          uniformGuarded = row->getString("uniform_guard_scenario").has_value();
          signedPrefixGuarded = row->getString("signed_prefix_scenario").has_value();
          if (uniformGuarded)
            uniformGuardedLoads += occurrences;
          if (signedPrefixGuarded)
            signedPrefixLoads += occurrences;
        }
      }
      auto *adjustedDeviceBytes = omitIndirectDeviceService ? &omittedIndirectDeviceBytes
          : invariantGridReads.contains(opId) ? &invariantDeviceBytes : nullptr;
      std::optional<double> revisitDiscount;
      if (auto found = privateRevisitDiscounts.find(instanceIndex); found != privateRevisitDiscounts.end())
        revisitDiscount = found->second;
      for (int64_t wave=0; wave<warps; ++wave) {
        std::string label = includeTrace ? "cta"+std::to_string(cta)+":w"+std::to_string(wave)+
            ":"+std::to_string(opId)+":"+name.str() : std::string();
        llvm::SmallVector<int64_t, 8> deps{begin};
        for (auto dependency : instance.dependencies) {
          auto &prior = mapped.at(dependency);
          if (barrier)
            deps.append(prior.begin(), prior.end());
          else
            deps.push_back(prior[wave]);
        }
        if (profile.bufferStoreDrain && buffer && !store && lastBufferStore >= 0 &&
            !llvm::is_contained(instance.dependencies, lastBufferStore)) {
          // Model a same-wave VMEM drain before later tensor buffer loads.
          // It is independent of SSA aliasing and retains the calibrated
          // store completion endpoint without serializing scalar loads.
          deps.push_back(mapped[lastBufferStore][wave]);
          bufferStoreDrainEdges += occurrences;
        }
        if (!std::is_sorted(deps.begin(), deps.end()))
          std::sort(deps.begin(), deps.end());
        deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
        if (auto view = viewRegisters.find(opId); view != viewRegisters.end()) {
          int64_t predecessor = -1;
          for (auto index : instance.dependencies) {
            if (instances[index].operation != view->second.producer)
              continue;
            if (predecessor >= 0) {
              predecessor = -1;
              break;
            }
            predecessor = index;
          }
          auto source = registerReady.find({predecessor, wave});
          if (source != registerReady.end() &&
              llvm::all_of(view->second.registers, [&](int32_t reg) {
                return size_t(reg) < source->second.groups.size();
              })) {
            auto &ready = registerReady[{instanceIndex, wave}];
            ready.groups.reserve(view->second.registers.size());
            for (auto reg : view->second.registers) {
              auto producer = source->second.groups[reg];
              ready.groups.push_back(producer < 0 ? mapped[predecessor][wave] : producer);
            }
            ready.common = source->second.common;
            for (auto index : instance.dependencies) {
              if (index != predecessor)
                ready.common.insert(mapped[index][wave]);
            }
            forwardedViews += occurrences;
          }
        }
        // Every producer in this CTA is already ordered after admission.
        // A representation-only node with zero or one distinct producer
        // carries the same readiness as that task. Multi-producer joins and
        // physical operations retain their own scheduling nodes.
        if (profile.compactForwardingTasks && representationOnly &&
            !memory && !barrier && !control && deps.size() <= 2 && deps.front() == begin) {
          output.push_back(deps.back());
          aliasedForwardingTasks += occurrences;
          continue;
        }
        double latency=0.; Services services; Holds holds;
        double issueRelease = 0.;
        bool orderedCompute = false;
        bool orderedBuffer = false;
        bool denseRegisters = registerInputs != registerPlan.end() &&
                              registerInputs->second.count == work[wave];
        IDs sharedDeps;
        llvm::SmallVector<std::pair<int64_t, const std::vector<int64_t> *>> operands;
        if (denseRegisters && (packetizeBuffer || instance.memoryEffectNone) &&
            !registerInputs->second.producers.empty()) {
          sharedDeps.insert(begin);
          for (auto index : instance.dependencies) {
            auto producer = instances[index].operation;
            auto whole = mapped[index][wave];
            auto ready = registerReady.find({index, wave});
            if (registerInputs->second.producers.count(producer) && ready != registerReady.end() &&
                ready->second.groups.size() == size_t(work[wave])) {
              operands.emplace_back(whole, &ready->second.groups);
              sharedDeps.insert(ready->second.common.begin(), ready->second.common.end());
            } else
              sharedDeps.insert(whole);
          }
        }
        auto localDependencies = [&](int64_t first, int64_t count) {
          auto inputs = sharedDeps;
          for (auto [whole, ready] : operands)
            for (int64_t reg = first; reg < first + count; ++reg) {
              auto part = (*ready)[reg];
              inputs.insert(part < 0 ? whole : part);
            }
          return inputs;
        };
        if (scalarSignature) {
          // Scalar stores use the canonical thread. Scalar load results are
          // available in each physical wave, even for a uniform address.
          if (scalarMaskPrice) {
            auto dispatch = scalarMaskPrice->dispatch;
            std::string resource = "cu" + std::to_string(cu) + ":scalar_alu";
            auto control = builder.task(includeTrace ? label + ":masked_scalar_dispatch" : std::string(),
                                deps, dispatch, Services{builder.service(resource, dispatch)});
            deps.assign(1, control);
            scalarMaskDispatches += occurrences;
            if (provedScalarActive)
              provedActiveScalarDispatches += occurrences;
          }
          if (scalarActive && (!store || wave == 0)) {
            scalarRequestCounts[scalarSignature->str()] += occurrences;
            latency = scalarCompletion;
            if (scalarVectorPrice || scalarMaskPrice) {
              auto waveName = "cu" + std::to_string(cu) + ":slot" +
                  std::to_string(slot) + ":wave" + std::to_string(wave);
              const auto issue = scalarMaskPrice ? scalarMaskPrice->load.issue
                                                : scalarVectorPrice->issueInterval;
              if (scalarMaskPrice)
                scalarMaskRequests += occurrences;
              memoryDemand(services, 1, int64_t(scalarMaskPrice && wave > 0 &&
                                                profile.replicaReadBandwidth > 0.));
              services.push_back(builder.service(waveName + ":memory_issue", issue));
              if (profile.requestsPerWave)
                holds.push_back(builder.resource(waveName + ":global_inflight", profile.requestsPerWave));
            }
          }
        } else if (memory) {
          const auto &[batches, segments, replicas, packets, exactAnchors] = (*byWave)[wave];
          if (batches) {
            if (uniformGuarded)
              uniformGuardedRequests += occurrences * batches;
            if (signedPrefixGuarded)
              signedPrefixRequests += occurrences * batches;
            if (rowMasked) {
              rowActivityRequests += occurrences * batches;
              rowActivitySegments += occurrences * segments;
            }
            if (groupedSelect) {
              groupedRequests += occurrences * batches;
              groupedSegments += occurrences * segments;
            }
            if (symbolicAccess) {
              symbolicRequests += occurrences * batches;
              symbolicSegments += occurrences * segments;
              exactAnchorRequests += occurrences * exactAnchors;
            }
            std::string waveName = "cu" + std::to_string(cu) + ":slot" +
                  std::to_string(slot) + ":wave" + std::to_string(wave);
            const auto sharedBufferPrice = buffer && !store && !groupedSelect
                ? profile.sharedBufferRead.find({width, 1}) : profile.sharedBufferRead.end();
            auto chargeSharedBufferRead = [&](Services &requests, llvm::ArrayRef<MemoryPacket> group) {
              if (!stripedBufferRead && sharedBufferPrice == profile.sharedBufferRead.end())
                return;
              const auto count = llvm::count_if(group, [&](const auto &packet) {
                if (packet.activeSlots != vectorElements * h.waveSize)
                  return false;
                if (stripedBufferRead)
                  return packet.nonOverlappingLaneStride == stripedReadStride;
                return packet.denselyCoveredSegments && packet.segments * segmentBytes == width * h.waveSize;
              });
              if (count) {
                auto interval = stripedBufferRead ? *stripedBufferRead : sharedBufferPrice->second;
                requests.push_back(builder.service(sharedBufferReadResource, count * interval));
                sharedBufferReadPackets += occurrences * count;
                if (logicalGroupsPerPacket > 1)
                  broadcastSharedPackets += occurrences * count;
                if (stripedBufferRead)
                  sharedStripedBufferReadPackets += occurrences * count;
              }
            };
            double interval=h.parameters.at("global_batch_interval")*batches;
            latency=h.parameters.at("global_latency")+(batches-1)*h.parameters.at("global_batch_interval");
            if (buffer) {
              const auto *endpoint = concurrentBufferPrices.empty() ? nullptr : concurrentBufferPrices[wave];
              std::optional<ExchangePrice> isolatedPrice;
              if (!endpoint && isolatedBufferFallback) {
                isolatedPrice = composeIsolatedBufferBatches(profile.bufferMemoryPrices,
                                                             store, width, batches);
                if (!isolatedPrice)
                  return fail("isolated wave buffer fallback missing a compatible batch endpoint");
                endpoint = &*isolatedPrice;
                isolatedBufferBatches[{store, width, batches}] += occurrences;
              } else if (!endpoint) {
                auto entry = profile.bufferMemoryPrices.find({store, width, batches});
                if (entry == profile.bufferMemoryPrices.end())
                  return fail("missing buffer memory service for " + name.str() +
                              " (" + std::to_string(width) + " bytes/lane, " +
                              std::to_string(batches) + " packets)");
                endpoint = &entry->second;
              }
              interval = endpoint->issue;
              // Ideal data reuse removes the downstream transfer and
              // completion delay. The physical request still occupies the
              // measured wave issue resource and depends on its index.
              latency = idealIndirectData ? interval : endpoint->completion;
              if (idealIndirectData)
                idealIndirectRequests += occurrences * batches;
              if (measuredIndirectData) {
                if (concurrentBufferPrices.empty())
                  return fail("measured indirect read requires a resident buffer endpoint");
                measuredIndirectRequests += occurrences * batches;
              }
              orderedBuffer = ordered && !concurrentBufferPrices.empty();
              if (orderedBuffer)
                issueRelease = interval;
              bufferRequestCounts[{store, width}] += occurrences * batches;
              // The tabulated endpoint is for the whole batch. Uniform issue
              // spacing is an explicit scenario, with the same first-to-last
              // endpoint when all operands are ready and resources uncontended.
              const int64_t logicalResults = vectorElements * logicalGroupsPerPacket;
              const bool packetReady = packetizeBuffer && denseRegisters &&
                  batches * logicalResults == work[wave] &&
                  int64_t(packets.size()) == batches && llvm::all_of(llvm::enumerate(packets), [&](auto item) {
                    const auto &packet = item.value();
                    const auto activeLanes = prefixBufferProgress ? 32 : h.waveSize;
                    return packet.registerGroup == int64_t(item.index()) &&
                           (rowMasked || packet.activeSlots == vectorElements * activeLanes);
                  });
              if (logicalGroupsPerPacket > 1 && !packetReady)
                return fail("physical buffer packet aliases require complete logical register ownership");
              // Count the existing paid reference geometry only. No measured
              // endpoint or packet scheduling decision depends on this report.
              if (diagnoseBufferServiceDomain)
                bufferServiceDomains[opId].record(store, width, batches, activeBufferCTAs,
                    segments, replicas, segmentBytes, occurrences, packetReady);
              if (packetReady) {
                if (exceedsTaskBudget(tasks.size() + packets.size() * (packedSelect ? 2 : 1) + 1))
                  return fail("whole-kernel buffer progress task budget exceeded");
                const auto spacing = interval / batches;
                const auto completion = latency - (batches - 1) * spacing;
                IDs completed, issueDeps;
                std::vector<int64_t> ready;
                ready.reserve(work[wave]);
                for (const auto &packet : packets) {
                  Services packetServices;
                  if (!idealIndirectData)
                    memoryDemand(packetServices, packet.segments, packet.replicas,
                                 adjustedDeviceBytes, revisitDiscount);
                  chargeSharedBufferRead(packetServices, packet);
                  packetServices.push_back(builder.service(waveName + ":memory_issue", spacing));
                  auto first = packet.registerGroup * logicalResults;
                  auto inputs = operands.empty() ? IDs(deps.begin(), deps.end())
                                                 : localDependencies(first, logicalResults);
                  if (packedSelect) {
                    auto occupancy = computeService(*packedSelect, wave, 1).second;
                    auto selectName = includeTrace ? label + ":packed_offset" + std::to_string(first)
                                                   : std::string();
                    auto select = builder.task(selectName, inputs,
                                       packedSelect->latency, Services{std::move(occupancy)});
                    inputs = IDs{select};
                  }
                  auto name = includeTrace ? label + ":buffer_packet" + std::to_string(packet.registerGroup)
                                           : std::string();
                  auto id = builder.task(name, inputs, completion, std::move(packetServices), issueDeps);
                  if (orderedBuffer)
                    appendWaveIssue(wave, id, 0.);
                  ready.insert(ready.end(), logicalResults, id);
                  completed.insert(id);
                  issueDeps = {id};
                }
                auto end = builder.task(label, completed, 0., {});
                registerReady[{instanceIndex, wave}].groups = std::move(ready);
                bufferProgressPackets += occurrences * batches;
                if (logicalGroupsPerPacket > 1) {
                  broadcastPackets += occurrences * batches;
                  broadcastRegisters += occurrences * work[wave];
                  broadcastSegments += occurrences * segments;
                }
                if (packedSelect)
                  packedOffsetSelections += occurrences * batches;
                if (!operands.empty())
                  bufferLocalInputs += occurrences * batches;
                output.push_back(end);
                terminal.push_back(end);
                continue;
              }
              if (packedSelect)
                return fail("packed predicate prices require complete register packet ownership");
            } else if (profile.version3) {
              requestCounts[{store, width}] += occurrences * batches;
              if (!profile.memoryPrices.empty()) {
                auto entry = profile.memoryPrices.find({store, width});
                if (entry == profile.memoryPrices.end())
                  return fail("missing global memory width service for " + name.str() +
                              " (" + std::to_string(width) + " bytes/lane)");
                const auto &price = entry->second;
                if (profile.requestsPerWave) {
                  if (exceedsTaskBudget(tasks.size() + packets.size() + 1))
                    return fail("whole-kernel global request task budget exceeded");
                  std::string queue = waveName + ":global_inflight";
                  auto queueID = builder.resource(queue, profile.requestsPerWave);
                  IDs completed, issueDeps;
                  std::vector<int64_t> ready;
                  if (denseRegisters && !store)
                    ready.assign(work[wave], -1);
                  bool anyReleased = false;
                  auto sharedMemory = profile.sharedGlobalMemory.find({store, width});
                  for (size_t i = 0; i < packets.size(); ++i) {
                    Services packetServices;
                    const auto &packet = packets[i];
                    memoryDemand(packetServices, packet.segments, packet.replicas);
                    double spacing = i + 1 < packets.size()
                        ? price.lastIssue(i + 2) - price.lastIssue(i + 1)
                        : price.issueInterval;
                    packetServices.push_back(builder.service(waveName + ":memory_issue", spacing));
                    if (sharedMemory != profile.sharedGlobalMemory.end() &&
                        packet.denselyCoveredSegments &&
                        packet.activeSlots == vectorElements * h.waveSize &&
                        packet.segments * segmentBytes == width * h.waveSize) {
                      packetServices.push_back(builder.service(sharedMemoryResource, sharedMemory->second));
                      sharedGlobalPackets[store] += occurrences;
                    }
                    auto packetLabel = includeTrace ? label + ":request" + std::to_string(i) : std::string();
                    auto dataDeps = i == 0 ? llvm::ArrayRef<int64_t>(deps) : llvm::ArrayRef<int64_t>();
                    int64_t id = builder.task(packetLabel, dataDeps, price.completionAnchor,
                        std::move(packetServices), issueDeps, Holds{queueID});
                    if (ordered)
                      appendWaveIssue(wave, id, 0.);
                    completed.insert(id);
                    issueDeps = {id};
                    // Only expose packets whose entire register interval is
                    // present for every lane. Masked or absent groups keep
                    // the whole-wave producer dependency for those registers.
                    auto first = packet.registerGroup * vectorElements;
                    auto last = first + vectorElements;
                    if (!ready.empty() && last <= work[wave] &&
                        packet.activeSlots == vectorElements * h.waveSize) {
                      std::fill(ready.begin() + first, ready.begin() + last, id);
                      anyReleased = true;
                      releasedLoadPackets += occurrences;
                    }
                  }
                  if (anyReleased)
                    registerReady[{instanceIndex, wave}].groups = std::move(ready);
                  packetCount += occurrences * int64_t(packets.size());
                  int64_t end = builder.task(label, completed, 0., {});
                  output.push_back(end);
                  terminal.push_back(end);
                  continue;
                }
                double lastIssue = price.lastIssue(batches);
                interval = lastIssue + price.issueInterval;
                latency = lastIssue + price.completionAnchor;
              }
            }
            if (!idealIndirectData)
              memoryDemand(services, segments, replicas, adjustedDeviceBytes, revisitDiscount);
            chargeSharedBufferRead(services, packets);
            services.push_back(builder.service(waveName + ":memory_issue", interval));
          }
        } else if (barrier) latency=h.parameters.at("barrier_latency");
        else if (!representationOnly && (control || work[wave])) {
          int64_t count = control ? 1 : work[wave];
          if (consumers != consumerMasks.end() && !(consumers->second & (uint64_t{1} << wave))) {
            omittedGroups[opId] += occurrences * count;
          } else {
            const auto &p = *price;
            orderedCompute = ordered && p.pipeline == "valu";
            if (!operands.empty() && count == work[wave]) {
              struct Fragment { int64_t count; IDs dependencies; };
              std::vector<Fragment> fragments;
              for (int64_t reg = 0; reg < count; ++reg) {
                auto inputs = localDependencies(reg, 1);
                if (!fragments.empty() && inputs == fragments.back().dependencies)
                  ++fragments.back().count;
                else
                  fragments.push_back({1, std::move(inputs)});
              }
              if (fragments.size() > 1) {
                if (exceedsTaskBudget(tasks.size() + fragments.size() + 1))
                  return fail("whole-kernel register dependency task budget exceeded");
                std::vector<int64_t> ready;
                ready.reserve(count);
                IDs completed, issueDeps;
                for (const auto &fragment : fragments) {
                  auto [interval, occupancy] = computeService(p, wave, fragment.count);
                  auto name = includeTrace ? label + ":register" + std::to_string(ready.size()) : std::string();
                  auto finish = builder.task(name, fragment.dependencies,
                      p.latency + (fragment.count - 1) * interval,
                      Services{std::move(occupancy)}, issueDeps);
                  if (orderedCompute)
                    appendWaveIssue(wave, finish, (fragment.count - 1) * interval);
                  ready.insert(ready.end(), fragment.count, finish);
                  completed.insert(finish);
                  issueDeps = {finish};
                }
                auto end = builder.task(label, completed, 0., {});
                registerReady[{instanceIndex, wave}].groups = std::move(ready);
                output.push_back(end);
                terminal.push_back(end);
                fragmentedWaveOps += occurrences;
                computeFragments += occurrences * int64_t(fragments.size());
                if (waveIssueEnabled && !orderedCompute)
                  waveIssueTail[wave] = -1;
                continue;
              }
            }
            auto issue = computeService(p, wave, count);
            latency = p.latency + (count - 1) * issue.first;
            issueRelease = (count - 1) * issue.first;
            services.push_back(std::move(issue.second));
          }
        }
        auto groupedSelection = [&](llvm::StringRef suffix, llvm::ArrayRef<int64_t> inputs) {
          auto issue = computeService(*groupedSelect, wave, 1);
          auto selection = builder.task(includeTrace ? label + suffix.str() : std::string(), inputs,
                                groupedSelect->latency, Services{std::move(issue.second)});
          if (ordered && groupedSelect->pipeline == "valu")
            appendWaveIssue(wave, selection, 0.);
          return selection;
        };
        if (groupedSelect) {
          auto offset = groupedSelection(":masked_offset", deps);
          deps.assign(1, offset);
        }
        int64_t id=builder.task(label,deps,latency,std::move(services),{},std::move(holds));
        if (profile.loopBufferIssueLookahead && buffer && !store) {
          if (bufferIssueCandidate && byWave && (*byWave)[wave].count == 1 &&
              !concurrentBufferPrices.empty()) {
            appendBufferIssue(wave, id, concurrentBufferPrices[wave]->issue);
          } else {
            bufferIssuePrefixes[wave].clear();
          }
        }
        if (orderedCompute || orderedBuffer)
          appendWaveIssue(wave, id, issueRelease);
        else if (waveIssueEnabled && !representationOnly &&
                 !(memory && ordered && !scalarSignature))
          waveIssueTail[wave] = -1;
        if (groupedFill) {
          id = groupedSelection(":masked_fill", {id});
          groupedFills += occurrences;
        }
        output.push_back(id);terminal.push_back(id);
        if (exceedsTaskBudget(tasks.size())) return fail("whole-kernel semantic service task budget exceeded");
      }
      if (opId == matrixLoopId && name == "scf.for.exit" && matrixReturnNs > 0.) {
        IDs ready(output.begin(), output.end());
        auto converted = builder.task("mmac_result_conversion", ready, matrixReturnNs, {});
        std::fill(output.begin(), output.end(), converted);
        terminal.push_back(converted);
        if (matrixResultExchange->write)
          priorScratchUsers = IDs{converted};
        coverage["ttg.convert_layout|projected_mmac_result"] += occurrences;
      }
      if (profile.bufferStoreDrain && buffer && store)
        lastBufferStore = instanceIndex;
      mapped.push_back(std::move(output)); coverage[key] += occurrences;
    }
    if (terminal.empty())
      terminal.push_back(begin);
    if (!std::is_sorted(terminal.begin(), terminal.end()))
      llvm::sort(terminal);
    terminal.erase(std::unique(terminal.begin(), terminal.end()), terminal.end());
    int64_t end=builder.task("cta"+std::to_string(cta)+":complete",terminal,0.,{});
    if (exceedsTaskBudget(tasks.size()))
      return fail("whole-kernel CTA completion task budget exceeded");
    virtualTaskCount += occurrences * (end - begin + 1);
    if (internCTATasks) {
      std::vector<unsigned> invocationResources;
      auto key = ctaTaskKey(graph, begin, invocationResources);
      if (!key)
        return fail("shared exact CTA graph has a non-local task dependency");
      auto [entry, added] = ctaTemplates.try_emplace(
          std::move(*key), CTATaskTemplate{unsigned(begin), unsigned(end + 1), invocationResources});
      const auto &model = entry->second;
      EarlyRepeatedSlot invocation;
      invocation.begin = model.begin;
      invocation.end = model.end;
      if (!added) {
        for (auto [from, to] : llvm::zip_equal(model.resources, invocationResources))
          if (from != to)
            invocation.resources.try_emplace(from, to);
        tasks.resize(begin);
      } else if (tasks.size() > taskBudget) {
        return fail("distinct CTA graphs exceed whole-kernel semantic service task budget");
      }
      exactCTAs.push_back(std::move(invocation));
      continue;
    }
    if (shareResidentTemplates) {
      sharedSlots[cta].begin = begin;
      sharedSlots[cta].end = tasks.size();
      auto prefix = "cu" + std::to_string(cu) + ":";
      llvm::DenseSet<unsigned> referenced;
      auto recordResource = [&](unsigned id) {
        auto name = llvm::StringRef(graph.resources[id].name);
        if (name.starts_with(prefix)) {
          referenced.insert(id);
          return true;
        }
        return name == "global_device" || name == "replicated_read_cache";
      };
      for (auto &row : llvm::ArrayRef(tasks).slice(begin, tasks.size() - begin))
        if (!llvm::all_of(row.requests, [&](const auto &request) { return recordResource(request.resource); }) ||
            !llvm::all_of(row.holds, recordResource))
          return fail("shared CTA template has an unsupported resource scope");
      auto &local = localTemplateResources[slot];
      local.append(referenced.begin(), referenced.end());
      llvm::sort(local);
    } else if (repeatGrid) {
      ctaEnds.push_back(tasks.size());
    }
    slotFinish[{cu,slot}]=end;
    if (includeTrace) {
      Object row{{"cta",cta},{"cu",cu},{"resident_slot",slot},{"begin_task",begin},{"end_task",end}};
      if (mixture)
        row["load_sign"] = nonnegative ? "nonnegative" : "negative";
      ctaRows.push_back(std::move(row));
    }
    const size_t tasksPerCTA = tasks.size();
    if (cta != 0 || !singleRoundTemplate ||
        tasksPerCTA * (total - 1) + taskHighWatermark > taskBudget)
      continue;
    if (!llvm::all_of(graph.resources, [](const auto &entry) {
          return llvm::StringRef(entry.name).starts_with("cu0:") ||
                 entry.name == "global_device" || entry.name == "replicated_read_cache";
        }))
      continue;

    // Clone the local topology in launch order. Only CU-local resource
    // identities move. All CTAs still contend on the same global calendars.
    tasks.reserve(tasksPerCTA * total);
    const unsigned resourcesPerCTA = graph.resources.size();
    llvm::SmallVector<unsigned, 32> resourceRemap(resourcesPerCTA);
    for (unsigned nextCTA = 1; nextCTA < total; ++nextCTA) {
      const auto cuPrefix = "cu" + std::to_string(nextCTA);
      for (unsigned id = 0; id < resourcesPerCTA; ++id) {
        const auto &spec = graph.resources[id];
        llvm::StringRef name(spec.name);
        resourceRemap[id] = name.starts_with("cu0:")
            ? builder.resource(cuPrefix + name.drop_front(3).str(), spec.channels)
            : id;
      }
      const unsigned firstTask = tasks.size();
      for (unsigned id = 0; id < tasksPerCTA; ++id) {
        auto &copy = tasks.emplace_back(tasks[id]);
        for (auto &edge : copy.dependencies)
          edge += firstTask;
        for (auto &edge : copy.issueDependencies)
          edge += firstTask;
        for (auto &request : copy.requests)
          request.resource = resourceRemap[request.resource];
        for (auto &hold : copy.holds)
          hold = resourceRemap[hold];
      }
    }

    // Counts from the first CTA describe every peer with this geometry.
    auto scale = [total](auto &counts) {
      for (auto &[key, count] : counts)
        count *= total;
    };
    scale(coverage);
    modeledLaunchArgumentPackets *= total;
    forwardedLaunchArgumentReads *= total;
    scale(requestCounts);
    scale(bufferRequestCounts);
    for (auto &[id, domain] : bufferServiceDomains)
      domain.scale(total);
    scale(bufferConcurrentBatches);
    scale(bufferPricing.supplementalBufferBatches);
    scale(bufferPricing.calibratedRowBatches);
    scale(compactBufferBatches);
    scale(staticBufferBatches);
    scale(bufferPricing.linearBufferBatches);
    scale(isolatedBufferBatches);
    for (auto &[key, estimate] : bufferPricing.residencyInterpolations)
      if (estimate)
        estimate->waveBatches *= total;
    scale(scalarRequestCounts);
    scale(omittedGroups);
    for (auto *count :
         {&virtualTaskCount, &aliasedForwardingTasks, &cacheReplicaBytes, &packetCount, &omittedIndirectDeviceBytes,
          &bufferStoreDrainEdges, &invariantDeviceBytes,
          &sharedGlobalPackets[0], &sharedGlobalPackets[1], &sharedBufferReadPackets,
          &sharedStripedBufferReadPackets, &symbolicRequests,
          &symbolicSegments, &exactAnchorRequests, &uniformGuardedLoads, &uniformGuardedRequests,
          &signedPrefixLoads, &signedPrefixRequests, &rowActivityLoads, &rowActivitySegments,
          &rowActivityRequests, &groupedLoads, &groupedSegments, &groupedRequests, &groupedFills,
          &provedGroupedLoads, &matchingGroupedLoads,
          &scalarMaskDispatches, &scalarMaskRequests, &provedActiveScalarDispatches,
          &rowPrefixLoads, &releasedLoadPackets, &fragmentedWaveOps,
          &computeFragments, &bufferProgressPackets, &bufferLocalInputs, &forwardedViews,
          &packedOffsetSelections, &releasedRowPackets, &addedWaveIssueEdges,
          &broadcastPackets, &broadcastRegisters, &broadcastSegments, &broadcastSharedPackets})
      *count *= total;
    break;
  }
  result["fresh_ownership_analyses"] = int64_t(loopGroups ? loopGroups->groupSizes.size() : mixture ? 2 : 1);
  result["dynamic_access_scenes"] = dynamicScenes;
  if (collectPriceKeys) {
    result["inspected_cta_templates"] = inspectedCTATemplates;
    result["inventory_fresh_access_analyses"] = freshMemoryAnalyses;
    result["price_key_inventory"] = inventory.finish(true);
    return result;
  }
  ServiceSchedule plan{graph, exactCTAs, sharedSlots, ctaEnds,
                       unsigned(slotCount), taskBudget, unsigned(total),
                       internCTATasks, repeatGrid, profile.readyResourceOrder};
  auto rememberBudget = [&](llvm::StringRef stage, int64_t limit) {
    if (!profile.unifiedPolicy)
      return;
    Object gap{{"domain", "budget"}, {"stage", stage.str()}, {"limit", limit},
        {"stored_tasks", int64_t(graph.tasks.size())}, {"virtual_task_visits", virtualTaskCount},
        {"duration_available", false}, {"limit_relaxed", false}};
    // Omitted/ideal diagnostic service graphs cannot establish whole-graph
    // resource evidence. Assumption-bearing prices remain conditional.
    if (virtualTaskCount > 0 && !profile.idealIndirectBufferData &&
        !profile.omitIndirectBufferDeviceService && !omittedIndirectDeviceBytes &&
        profile.invariantGridDeviceAccounting == Profile::InvariantGridDeviceAccounting::Regular &&
        profile.exchangeCapacityAccounting == Profile::ExchangeCapacityAccounting::Legacy) {
      auto evidence = plan.budgetDemandEvidence(uint64_t(virtualTaskCount));
      if (!evidence.empty())
        gap["conditional_resource_demand"] = std::move(evidence);
    }
    result["service_gap"] = std::move(gap);
  };
  if ((repeatGrid || internCTATasks) && virtualTaskCount > repeatedGridSearchBudget) {
    rememberBudget("repeated-task-visits", repeatedGridSearchBudget);
    return fail("repeated CTA task visits exceed resource interval search budget");
  }
  Object traceGraph;
  if (includeTrace) traceGraph = serializeEarlyServiceGraph(graph);
  // A resource/calendar bound priced with unvalidated workload estimates
  // cannot safely be used for early elimination. Keep ordinary scheduling
  // and all existing task/search budgets; only disable the time cut-off.
  if (profile.unifiedPolicy && calendarLimit > 0 && llvm::any_of(bufferPricing.linearBufferBatches, [](const auto &entry) {
        return std::get<7>(entry.first) && entry.second > 0;
      })) {
    result["calendar_pruning_disabled"] = Object{
        {"reason", "unvalidated-buffer-workload-price"}, {"requested_limit_ns", calendarLimit}};
    calendarLimit = 0.;
  }
  auto schedule = plan.run(calendarLimit, includeTrace ? &traceGraph : nullptr);
  if (auto bound = schedule.getNumber("calendar_demand_pruned"))
    result["calendar_demand_pruned"] = *bound;
  if (!schedule.getBoolean("available").value_or(false)) {
    auto error = schedule.getString("failure").value_or("service schedule failed");
    if (error == "resource interval search budget exceeded") {
      rememberBudget("calendar-interval-search", repeatGrid && !internCTATasks
                                                    ? repeatedGridSearchBudget : intervalSearchBudget);
      // This deterministic limit was reached after building the entire graph.
      // A different price for an unused phase cannot change the traversal.
      // Keep the gap and its original budget. Never produce a schedule here.
      if (profile.unifiedPolicy && !includeTrace && !collectPriceKeys &&
          !matrixOptions && !profile.bufferPhaseSupplementPrices.empty() &&
          !bufferPricing.touchedPhaseDomain && !result.get("calendar_demand_pruned"))
        result["buffer_phase_domain_unused"] = true;
    }
    return fail(error);
  }
  Object covered; for (auto &[key,count] : coverage) covered[key]=count;
  recordBufferRegisterAliases(false);
  result["available"]=true;result["score_available"]=true;
  if (priceLaunchArgument && launchArgumentScope.applicable()) {
    auto *receipt = result.getObject("launch_argument_pricing");
    (*receipt)["modeled_implicit_wave_packets"] = modeledLaunchArgumentPackets;
    (*receipt)["same_axis_forwarded_instances"] = forwardedLaunchArgumentReads;
    (*receipt)["separate_issue_service_charged"] = false;
  }
  result["fresh_memory_access_analyses"]=freshMemoryAnalyses;
  result["semantic_coverage"] = std::move(covered);
  auto ctaCluster = module->getAttrOfType<mlir::IntegerAttr>("ttg.num-ctas");
  reportSchedule(result, schedule, profile, plan, total, warps,
                 virtualTaskCount, aliasedForwardingTasks, ctaTemplates.size(),
                 grid[1] == 1 && grid[2] == 1 && ctaCluster &&
                     ctaCluster.getInt() == 1);
  result["loop_policy"] = useControl
      ? "exact per-CTA branch and loop path classes; memory geometry evaluated at the actual CTA"
      : loopGroups
      ? "exact per-CTA loop bounds grouped by identical bounds and steps; memory geometry evaluated at the actual CTA"
      : "uniform known bounds; explicit enter/iteration/exit services; SSA and memory dependencies preserved across iterations; no implicit LLVM unroll discount";
  result["resource_estimate_policy"]="unpacked SSA pressure with current-attribute shared capacity; conditional estimate, not final register allocation";
  if (matrixDot)
    result["resource_estimate_policy"] =
        "one CTA per CU; phased scratch on supported accumulator loop; register spills outside scenario";
  result["memory_service_policy"] = profile.replicaReadBandwidth > 0
      ? "identical load batches within one operation/CTA: first to global device, repeats to a conditional shared cache service"
      : "sum per-wave batch segments at profile segment size; effective service demand, not a DRAM traffic claim";
  if (profile.retainWaveReadSegments)
    result["memory_service_policy"] = "identical batch reuse plus prior exact segments in the same wave and default-cache load instance; ideal retention scenario";
  if (profile.version3) {
    Array counts, omitted;
    for (auto &[key, count] : requestCounts)
      counts.push_back(Object{{"direction", key.first ? "store" : "load"},
                              {"lane_bytes", key.second}, {"wave_requests", count}});
    for (auto &[operation, count] : omittedGroups)
      omitted.push_back(Object{{"operation", operation}, {"register_groups", count},
                               {"semantic", nodes.at(operation)->getString("operation")->str()}});
    result["global_wave_requests"] = std::move(counts);
    const bool hasGlobalRead = !requestCounts.empty() && !requestCounts.begin()->first.first;
    const bool hasGlobalWrite = !requestCounts.empty() && requestCounts.rbegin()->first.first;
    // The queued global-memory scenario has standalone request anchors.
    // Mixed streams across multiple admission windows still need validation.
    if (profile.requestsPerWave && total > slotCount && hasGlobalRead && hasGlobalWrite)
      restrictDeployment("global-read-write-multiple-resident-rounds");
    if (!bufferRequestCounts.empty()) {
      Array bufferCounts;
      for (auto &[key, count] : bufferRequestCounts)
        bufferCounts.push_back(Object{{"direction", key.first ? "store" : "load"},
                                      {"lane_bytes", key.second}, {"wave_requests", count}});
      result["buffer_wave_requests"] = std::move(bufferCounts);
    }
    if (!bufferConcurrentBatches.empty() || !compactBufferBatches.empty() ||
        !staticBufferBatches.empty()) {
      Array batches;
      for (const auto &[key, count] : bufferConcurrentBatches) {
        const auto &[store, width, packets, waves, ctas, lanes, order, stripe, role,
                      basis, origin, prefixColumns] = key;
        Object batch{{"direction", store ? "store" : "load"},
                                 {"lane_bytes", width}, {"packets", packets},
                                 {"waves_per_cta", waves}, {"active_ctas_per_cu", ctas},
                                 {"lane_pattern", lanes}, {"packet_order", order},
                                 {"packets_per_stripe", stripe}, {"wave_role", role},
                                 {"wave_batches", count}};
        if (!basis.empty()) {
          batch["address_basis_bytes"] = Array(basis);
          batch["origin_phase_bytes"] = origin;
        }
        if (prefixColumns)
          batch["row_prefix_columns"] = prefixColumns;
        if (role == "owner") {
          auto adjusted = profile.canonicalStoreOwnerPrices.find(key);
          if (adjusted != profile.canonicalStoreOwnerPrices.end()) {
            const auto &nominal = profile.bufferConcurrencyPrices.at(key);
            batch["canonical_owner_completion_floor"] = Object{
                {"policy", "same-geometry-single-wave-full-store"},
                {"issue_ns", nominal.issue},
                {"nominal_completion_ns", nominal.completion},
                {"effective_completion_ns", adjusted->second.completion},
                {"reference_key", bufferPriceKey(*canonicalStoreOwnerReference(key))}};
          }
        }
        batches.push_back(std::move(batch));
      }
      for (const auto &[key, count] : compactBufferBatches) {
        const auto &[store, width, ctas, masks, basis, origin] = key;
        Array waveMasks;
        for (auto mask : masks)
          waveMasks.push_back(llvm::utohexstr(mask, true));
        Object batch{{"direction", store ? "store" : "load"}, {"lane_bytes", width},
                     {"packets", 1}, {"waves_per_cta", int64_t(masks.size())},
                     {"active_ctas_per_cu", ctas},
                     {"packet_order", basis.empty() ? "compact-mask" : "single-wave-address-basis"},
                     {"wave_masks", std::move(waveMasks)},
                     {"wave_batches", count * int64_t(masks.size())}};
        if (!basis.empty()) {
          batch["address_basis_bytes"] = Array(basis);
          batch["origin_phase_bytes"] = origin;
        }
        batches.push_back(std::move(batch));
      }
      for (const auto &[key, count] : staticBufferBatches) {
        const auto &[store, width, waves, packets, ctas, offsets] = key;
        batches.push_back(Object{{"direction", store ? "store" : "load"},
            {"lane_bytes", width}, {"packets", packets}, {"waves_per_cta", waves},
            {"active_ctas_per_cu", ctas}, {"packet_order", "static-packet-offsets"},
            {"wave_batches", count * waves}, {"active_packet_lanes",
              int64_t(llvm::count_if(offsets, [](int64_t offset) { return offset >= 0; }))}});
      }
      if (!staticBufferBatches.empty())
        restrictDeployment("buffer-static-masked-packet-composition");
      result["buffer_concurrency"] = Object{
          {"source", profile.bufferConcurrencySource}, {"batches", std::move(batches)},
          {"placement_scenario", "round-robin grid and estimated resident CTA window"},
          {"completion_granularity", "whole wave batch result"}};
      if (profile.bufferWindowPolicy != "round-robin")
        (*result.getObject("buffer_concurrency"))["window_policy"] = profile.bufferWindowPolicy;
      // Synchronous batch probes anchor uniform resident windows. Retain the
      // round-robin extrapolation for ranking diagnostics on uneven windows.
      const bool mixedResidency = total > cus && total % cus && total / cus < resident;
      if (mixedResidency)
        restrictDeployment("buffer-mixed-resident-cta-windows");
      if (usedBufferAddressBasis)
        restrictDeployment("buffer-address-basis-composition", !mixedResidency);
      if (llvm::any_of(compactBufferBatches, [](const auto &batch) {
            return std::get<4>(batch.first).empty();
          }))
        restrictDeployment("buffer-compact-mask-composition", !mixedResidency && !usedBufferAddressBasis);
    }
    if (!isolatedBufferBatches.empty()) {
      Array batches;
      for (const auto &[key, occurrences] : isolatedBufferBatches) {
        auto [store, width, packets] = key;
        batches.push_back(Object{{"direction", store ? "store" : "load"},
                                 {"lane_bytes", width}, {"packets", packets},
                                 {"wave_batches", occurrences}});
      }
      result["isolated_wave_buffer_fallback"] = Object{
          {"scope", "proved packet and segment geometry, default-cache buffer accesses"},
          {"source", "profile buffer_memory isolated Wave64 issue and return endpoints"},
          {"issue_policy", "sum measured batch issue windows with overlapping return tails"},
          {"calibrated_resident_endpoint", false}, {"batches", std::move(batches)}};
    }
    result["width_specific_memory_services"] = !profile.memoryPrices.empty();
    result["memory_width_policy"] = "HCU plain load/store AxisInfo contiguity and mask cap, with per-scene address geometry";
    result["replica_cache_effective_bytes"] = cacheReplicaBytes;
    result["store_consumer_wave_policy"] =
        profile.storeConsumerWaves && straightLineBody ? "same-encoding-pointwise-store-consumers" : "all-owners";
    result["omitted_pure_work"] = std::move(omitted);
    if (profile.requestsPerWave)
      result["global_request_queue"] = Object{{"requests_per_wave", int64_t(profile.requestsPerWave)},
          {"source", profile.queueSource}, {"modeled_packets", packetCount},
          {"completion_granularity", useRegisterDependencies ? "register groups for eligible consumers" : "whole TTGIR result per wave"},
          {"hardware_capacity_claimed", false}};
    if (profile.sharedReadWrite)
      result["shared_global_memory"] = Object{{"source", profile.sharedGlobalMemorySource},
          {"modeled_load_packets", sharedGlobalPackets[0]},
          {"modeled_store_packets", sharedGlobalPackets[1]},
          {"scope", "full-wave dense segment loads and stores sharing one effective CU resource"}};
    else if (!profile.sharedGlobalMemory.empty())
      result["shared_global_load"] = Object{{"source", profile.sharedGlobalMemorySource},
          {"modeled_packets", sharedGlobalPackets[0]},
          {"scope", "full wave dense segment loads at measured widths; concurrent bound"}};
    if (useScalarMemory) {
      Object counts;
      for (auto &[signature, count] : scalarRequestCounts)
        counts[signature] = count;
      result["scalar_memory"] = Object{{"source", profile.scalarMemorySource},
          {"active_wave_requests", std::move(counts)},
          {"scalar_cache_policy", "per-wave dependency completion scenario"},
          {"global_vector_policy", "one active segment with existing wave issue and queue services"}};
    }
    if (useSymbolicLoads)
      result["symbolic_tensor_loads"] = Object{{"source", profile.symbolicLoadSource},
          {"overlap", profile.symbolicSameTranslation ? "same_translation" : "disjoint"},
          {"wave_requests", symbolicRequests}, {"covered_segments", symbolicSegments},
          {"requests_with_proven_segment_count", exactAnchorRequests}};
    if (profile.uniformLoadGuard != UniformLoadGuard::Unknown)
      result["uniform_load_guards"] = Object{
          {"scenario", isActiveLoadGuard(profile.uniformLoadGuard) ? "active" : "inactive"},
          {"guarded_load_instances", uniformGuardedLoads},
          {"guarded_wave_requests", uniformGuardedRequests},
          {"measured_guard_frequency_used", false}};
    if (includesSignedPrefix(profile.uniformLoadGuard))
      result["signed_prefix_loads"] = Object{
          {"threshold_endpoint", isActiveLoadGuard(profile.uniformLoadGuard) ? "maximum" : "minimum"},
          {"guarded_load_instances", signedPrefixLoads},
          {"guarded_wave_requests", signedPrefixRequests},
          {"measured_threshold_distribution_used", false}};
    if (useRegisterDependencies)
      result["register_dependencies"] = Object{{"source", profile.registerDependencySource},
          {"scope", profile.bufferBatchProgress
              ? "physical-register SSA edges and local views in the expanded execution"
              : profile.registerReductionInputs
              ? "direct same-encoding tensor SSA and proved row reduction inputs in one dependence scope"
              : "direct same-encoding tensor SSA in a straight-line block"},
          {"straight_line_block", registerBody != nullptr},
          {"released_full_load_packets", releasedLoadPackets},
          {"fragmented_wave_operations", fragmentedWaveOps}, {"compute_fragments", computeFragments},
          {"released_row_packets", releasedRowPackets}};
    if (!profile.waveIssueOrderSource.empty())
      result["wave_issue_order"] = Object{{"source", profile.waveIssueOrderSource},
          {"enabled_in_body", waveIssueEnabled}, {"added_edges", addedWaveIssueEdges},
          {"scope", profile.loopBufferIssueLookahead
              ? "bounded bypass of full single-packet buffer reads in expanded loop iterations"
              : profile.loopLocalWaveIssueOrder
              ? "local VALU and priced global tensor requests within expanded loop iterations"
              : "local VALU and priced global tensor requests in TTGIR order"},
          {"completion_edges_preserved", true}, {"backend_order_claimed", false}};
    if (profile.loopBufferIssueLookahead)
      (*result.getObject("wave_issue_order"))["buffer_read_lookahead"] =
          int64_t(*profile.loopBufferIssueLookahead);
  }
  if (profile.loopLocalWaveIssueOrder)
    restrictDeployment("loop-local-wave-issue-order-unvalidated");
  if (profile.validUniformBufferTranslation)
    restrictDeployment("uniform-buffer-translation-range-unvalidated");
  else if (hasIndirectBufferLoad)
    restrictDeployment("indirect-buffer-load-reuse-unvalidated");
  else if (result.get("buffer_uniform_translation"))
    restrictDeployment("indirect-buffer-store-placement-unvalidated");
  if (idealIndirectRequests)
    result["indirect_buffer_read_reuse"] = Object{
        {"scenario", "ideal-data"}, {"wave_requests_retaining_issue", idealIndirectRequests},
        {"data_service_removed", true}, {"runtime_index_values_used", false},
        {"hardware_latency_bound_claimed", false}};
  if (measuredIndirectRequests)
    result["indirect_buffer_read_reuse"] = Object{
        {"scenario", "measured-endpoints"}, {"source", profile.indirectBufferSource},
        {"wave_requests_retaining_issue", measuredIndirectRequests},
        {"data_service_removed", false}, {"runtime_index_values_used", false},
        {"hardware_latency_bound_claimed", false}};
  if (omittedIndirectDeviceBytes)
    result["indirect_buffer_device_service_counterfactual"] = Object{
        {"device_bytes_removed", omittedIndirectDeviceBytes}, {"issue_and_wait_preserved", true},
        {"replica_service_preserved", true}, {"runtime_index_values_used", false}};
  if (matrixDot)
    restrictDeployment("matrix-kernel-occupancy-and-suffix-unvalidated");
  if (mixture)
    restrictDeployment("scalar-load-branch-mixture-unvalidated");
  else if (scalarBranchScenario)
    restrictDeployment("scalar-load-branch-mixed-grid-unvalidated");
  if (profile.bufferBatchProgress) {
    restrictDeployment("buffer-batch-progress-scenario-unvalidated");
    result["buffer_batch_progress"] = Object{
        {"issued_packets", bufferProgressPackets}, {"packets_with_local_inputs", bufferLocalInputs},
        {"forwarded_view_wave_instances", forwardedViews},
        {"cadence", "uniform within measured batch endpoints"},
        {"packet_timing_measured", false}, {"additional_buffer_queue_charged", false}};
  }
  if (rowActivity) {
    restrictDeployment("buffer-row-activity-scenario-unvalidated");
    result["buffer_row_activity"] = Object{
        {"active_rows_per_64", int64_t(rowActivity->activeRowsPer64)},
        {"pattern", rowActivity->spread ? "spread" : "cluster"},
        {"load_instances", rowActivityLoads}, {"wave_requests", rowActivityRequests},
        {"covered_segments", rowActivitySegments}, {"target_data_values_used", false},
        {"masked_offset_preparation_priced", packedOffsetSelections > 0}};
    if (packedOffsetSelections)
      result["packed_buffer_predicate"] = Object{
          {"offset_selections", packedOffsetSelections},
          {"comparison_and_intersection_prices_replaced", true},
          {"exact_lowering_claimed", false}};
    if (rowPrefixLoads)
      (*result.getObject("buffer_row_activity"))["prefix_load_instances"] = rowPrefixLoads;
  }
  if (useControl) {
    auto &proof = *result.getObject("control_flow_scenarios");
    proof["score_used"] = true;
    proof["actual_cta_memory_geometry"] = true;
    proof["scratch_synchronization"] = "conservative actual-path sequential scratch-use barriers";
  }
  auto restriction = result.getString("deployment_ineligible_reason");
  if (readWindow)
    restrictDeployment("buffer-read-window-scenario-unvalidated",
                       !restriction || *restriction == "buffer-address-basis-composition");
  if (profile.refineGlobalMemoryOrder)
    restrictDeployment("refined-global-memory-order-unvalidated");
  if (!profile.sharedBufferRead.empty()) {
    restrictDeployment("shared-buffer-read-composition-unvalidated");
    result["shared_buffer_read"] = Object{{"source", profile.sharedBufferReadSource},
        {"modeled_packets", sharedBufferReadPackets},
        {"striped_packets", sharedStripedBufferReadPackets},
        {"scope", "measured full-wave buffer geometries sharing one effective CU resource"}};
  }
  if (profile.exchangeCapacityDiagnostic) {
    const auto accounting = profile.exchangeCapacityAccounting;
    const char *policy = accounting == Profile::ExchangeCapacityAccounting::Legacy ? "legacy" :
        accounting == Profile::ExchangeCapacityAccounting::WaveOnly ? "wave-only" :
        "width4-no-conflict-legacy-proxy";
    Array geometries;
    for (const auto &[key, totals] : exchangeCapacityGeometries) {
      const auto &[read, width, groups, rounds, charged] = key;
      geometries.push_back(Object{{"direction", read ? "read" : "write"},
          {"lane_bytes", width}, {"groups_per_wave", groups}, {"bank_rounds", rounds},
          {"charged_cu_capacity", charged}, {"wave_phases", totals[0]},
          {"projected_issued_lane_bytes", totals[1]},
          {"legacy_charge_bytes_equivalent", totals[1] * rounds}});
    }
    if (!geometries.empty())
      restrictDeployment("layout-exchange-cu-capacity-sensitivity-unvalidated", false);
    result["layout_exchange_capacity_accounting"] = Object{{"policy", policy},
        {"scope", "ordinary layout conversion LDS phases; issue, return and ordering preserved"},
        {"hardware_capacity_bound_claimed", false}, {"unpriced_capacity_is_unknown", true},
        {"hardware_owner_or_bank_phase_distribution_claimed", false},
        {"geometries", std::move(geometries)}};
    if (!rowLdsCapacityGeometries.empty()) {
      Array rows;
      for (const auto &[key, count] : rowLdsCapacityGeometries) {
        const auto &[phase, active, words, phases, rounds, sumRounds, charged] = key;
        rows.push_back(Object{{"phase", phase},
            {"direction", phase == "partial_read" || phase == "result_read" ? "read" : "write"},
            {"lane_bytes", 4}, {"active_lanes_per_wave_batch", active},
            {"distinct_half_wave_words_per_wave_batch", words},
            {"nonempty_half_wave_phases_per_batch", phases},
            {"max_logical_bank_rounds", rounds}, {"sum_logical_bank_rounds", sumRounds},
            {"charged_cu_capacity", charged}, {"wave_batches", count},
            {"issued_lane_bytes", 4 * active * count},
            {"distinct_half_wave_word_bytes", 4 * words * count},
            {"legacy_charge_bytes_equivalent", 4 * words * rounds * count}});
      }
      if (accounting != Profile::ExchangeCapacityAccounting::Legacy)
        restrictDeployment("layout-exchange-cu-capacity-sensitivity-unvalidated", false);
      result["row_reduction_capacity_accounting"] = Object{{"policy", policy},
          {"scope", "row reduction partial stores, merge reads/stores, result reads"},
          {"wave_issue_return_and_order_preserved", true}, {"barriers_and_merge_preserved", true},
          {"hardware_capacity_bound_claimed", false}, {"unpriced_capacity_is_unknown", true},
          {"hardware_owner_or_bank_phase_distribution_claimed", false},
          {"shared_configuration", "layout_exchange_capacity_accounting"},
          {"geometries", std::move(rows)}};
    }
  }
  if (accountInvariant) {
    restrictDeployment("grid-invariant-buffer-cache-unvalidated");
    result["grid_invariant_buffer_counterfactual"] = Object{
        {"static_buffer_reads", int64_t(invariantGridReads.size())},
        {"device_bytes_removed", invariantDeviceBytes - (accountInvariantOnce ? invariantDeviceBytes / total : 0)},
        {"issue_wait_and_replica_service_preserved", true}, {"hardware_cache_hits_claimed", false}};
    if (accountInvariantOnce)
      (*result.getObject("grid_invariant_buffer_counterfactual"))["device_bytes_amortized"] = invariantDeviceBytes / total;
  }
  if (profile.privateBufferRevisit) {
    restrictDeployment("private-buffer-revisit-device-service-unvalidated");
    result["private_buffer_revisit_counterfactual"] = Object{
        {"source", profile.privateBufferRevisit->source},
        {"matched_read_instances_per_cta", int64_t(privateRevisitDiscounts.size())},
        {"eligible_device_bytes", privateRevisitConsideredBytes},
        {"removed_device_bytes", privateRevisitSavedBytes},
        {"issue_wait_and_replica_service_preserved", true}};
  }
  if (profile.bufferStoreDrain)
    (*result.getObject("refined_global_memory_order"))["same_wave_store_drain_edges"] = bufferStoreDrainEdges;
  if (groupedLoads) {
    restrictDeployment("buffer-grouped-predicate-scenario-unvalidated");
    result["buffer_grouped_predicate"] = Object{
        {"source", profile.groupedPredicateReads->source},
        {"group_lanes", int64_t(predicateActivity->groupLanes)},
        {"active_groups", int64_t(predicateActivity->activeGroups)},
        {"load_instances", groupedLoads}, {"wave_requests", groupedRequests},
        {"proved_load_instances", provedGroupedLoads},
        {"proved_matching_load_instances", matchingGroupedLoads},
        {"wave_segment_occurrences", groupedSegments},
        {"masked_offset_selections", groupedRequests}, {"masked_fill_selections", groupedFills},
        {"target_data_values_used", false}};
  }
  if (scalarMaskDispatches) {
    restrictDeployment("runtime-scalar-bf16-mask-scenario-unvalidated");
    result["runtime_scalar_bf16_mask"] = Object{
        {"source", profile.scalarBF16Mask->source},
        {"scenario", profile.scalarBF16Mask->assumeActive ? "active" : "inactive"},
        {"wave_dispatches", scalarMaskDispatches}, {"wave_requests", scalarMaskRequests},
        {"proved_always_active_dispatches", provedActiveScalarDispatches},
        {"proved_matching_dispatches",
         profile.scalarBF16Mask->assumeActive ? provedActiveScalarDispatches : 0},
        {"active_address_range_proved", true}, {"target_data_values_used", false}};
  }
  if (groupedLoads && scalarMaskDispatches) {
    result["masked_vmem_read_write_scope"] = Object{
        {"max_header_buffer_reads_per_cta", maskedReadWriteScope.headerReads},
        {"max_scalar_reads_per_cta", maskedReadWriteScope.scalarReads},
        {"max_output_buffer_writes_per_cta", maskedReadWriteScope.outputWrites},
        {"ordered_header_scalar_and_terminal_writes", maskedReadWriteScope.terminalWrites},
        {"read_write_storage_disjoint", maskedReadWriteScope.storageDisjoint},
        {"memory_argument_roots_known", maskedReadWriteScope.knownRoots}};
  }
  // The standalone buffer prices do not bound read/write overlap when
  // multiple CTA windows of straight-line work share the device. Keep the
  // score for diagnosis, but require an independently calibrated admission
  // scenario before deploying a replacement in this domain.
  if (total > slotCount && !bufferRequestCounts.empty() &&
      !bufferRequestCounts.begin()->first.first &&
      bufferRequestCounts.rbegin()->first.first) {
    auto functions = module.getOps<mlir::triton::FuncOp>();
    if (std::distance(functions.begin(), functions.end()) == 1) {
      auto &body = (*functions.begin()).getBody();
      if (body.hasOneBlock() && llvm::none_of(body.front(), [](mlir::Operation &op) {
            return op.getNumRegions() != 0;
          })) {
        result["buffer_read_write_admission"] =
            Object{{"ctas", int64_t(total)}, {"resident_slots", slotCount},
                   {"composition_validated", false}};
        restrictDeployment("buffer-read-write-admission-overlap-unvalidated",
                           !result.get("deployment_ineligible_reason"));
      }
    }
  }
  result["store_owner_policy"]="current HCU canonical free-variable masks; ordinary loads retain ownership replicas";
  // Deployment paths that accept particular primary restrictions must still
  // require calibrated resident endpoints for all buffer operations.
  if (!isolatedBufferBatches.empty())
    restrictDeployment("buffer-isolated-wave-concurrency-unvalidated");
  if (scalarRequestCounts.count("load_bf16"))
    restrictDeployment("plain-bf16-scalar-load-composition-unvalidated", isolatedBufferBatches.empty());
  if (bufferPricing.reportResidencyInterpolation())
    restrictDeployment("buffer-residency-interpolation-unvalidated");
  if (bufferPricing.reportLinearPricing(false))
    restrictDeployment("global-buffer-linear-pricing-unvalidated");
  if (profile.unifiedPolicy && !profile.bufferPhaseSupplementPrices.empty())
    result["buffer_phase_domain_unused"] = !bufferPricing.touchedPhaseDomain;
  if (bufferPricing.reportBufferPhaseSupplement(false))
    restrictDeployment("buffer-phase-supplement-unvalidated",
                       !result.get("deployment_ineligible_reason"));
  if (diagnoseBufferServiceDomain && !bufferServiceDomains.empty())
    reportBufferDomain(result, gridMemoryReusable, total, warps, bufferServiceDomains, bufferReuseDomains);
  if (!localSemanticReceipts.empty())
    restrictDeployment("semantic-local-pricing-unvalidated",
                       !result.get("deployment_ineligible_reason"));
  result["scope"]="blocked/slice elementwise/load/store/barrier, cheap reshape, bounded uniform for and rank-one f32/i32 reduction; explicit typed control/collective services required";
  if (includeTrace) { result["service_graph"]=std::move(traceGraph);result["schedule"]=std::move(schedule);result["cta_assignments"]=std::move(ctaRows); }
  return result;
}
} // namespace layoutdp
