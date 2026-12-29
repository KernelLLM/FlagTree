#include "Analysis/HCUGPUAllocation.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticProfile.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticScore.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#ifdef __TLE__
#include "tle/dialect/include/IR/Dialect.h"
#endif
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Membar.h"
#include "triton/Conversion/TritonGPUToLLVM/AllocateSharedMemoryUtility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

namespace {
llvm::json::Object auditEncodedLds(mlir::ModuleOp source,
                                   const llvm::json::Object *expanded) {
  using llvm::json::Array;
  using llvm::json::Object;
  namespace tt = mlir::triton;
  namespace ttg = mlir::triton::gpu;
  auto fail = [](llvm::StringRef reason) {
    return Object{{"available", false}, {"failure", reason.str()}};
  };
  if (!llvm::hasSingleElement(source.getOps<tt::FuncOp>()))
    return fail("requires a single synchronous encoded function");
  auto unsupported = source.walk([](mlir::Operation *op) {
    auto name = op->getName().getStringRef();
    return name.contains("async") || name.contains("mbarrier") ||
                   name.contains("atomic") || mlir::isa<tt::CallOp>(op)
               ? mlir::WalkResult::interrupt()
               : mlir::WalkResult::advance();
  });
  if (unsupported.wasInterrupted())
    return fail("requires synchronous LDS without atomic or call effects");

  // Offline reference only. Keep the archived input and the semantic
  // execution trace unchanged, and map inserted barriers to original ops.
  mlir::OwningOpRef<mlir::ModuleOp> clone(source.clone());
  mlir::Builder builder(clone->getContext());
  auto idKey = builder.getStringAttr("early_analytic.audit_id");
  int64_t index = 0;
  clone->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    op->setAttr(idKey, builder.getI64IntegerAttr(index++));
  });
  mlir::PassManager passes(clone->getContext());
  passes.addPass(mlir::createSCFToControlFlowPass());
  if (mlir::failed(passes.run(*clone)))
    return fail("SCF-to-CFG conversion failed in the offline reference");

  mlir::ModuleAllocation hcuAllocation(
      *clone, tt::HCU::HCUAllocationAnalysisScratchSizeFn);
  ttg::attachAllocationSizeAndOffsetAttr(*clone, hcuAllocation);
  mlir::ModuleAllocation allocation(*clone);
  mlir::ModuleMembarAnalysis membar(&allocation);
  membar.run();
  auto function = *clone->getOps<tt::FuncOp>().begin();
  auto *alloc = allocation.getFuncData(function);
  Array barriers, buffers, scratch;
  llvm::DenseSet<int64_t> barrierOperations;
  bool complete = true;
  function.walk([&](ttg::LocalBarrierOp barrier) {
    auto *successor = barrier->getNextNode();
    auto id = successor ? successor->getAttrOfType<mlir::IntegerAttr>(idKey)
                        : mlir::IntegerAttr();
    if (barrier->hasAttr(idKey) || !id ||
        !barrierOperations.insert(id.getInt()).second) {
      complete = false;
      return;
    }
    barriers.push_back(
        Object{{"before_operation", id.getInt()},
               {"operation_name", successor->getName().getStringRef().str()}});
  });
  function.walk([&](ttg::LocalAllocOp local) {
    auto buffer = alloc->getBufferId(mlir::Value(local));
    auto id = local->getAttrOfType<mlir::IntegerAttr>(idKey);
    if (buffer == mlir::Allocation::InvalidBufferId || !id) {
      complete = false;
      return;
    }
    buffers.push_back(
        Object{{"operation", id.getInt()},
               {"offset", int64_t(alloc->getOffset(buffer))},
               {"bytes", int64_t(alloc->getAllocatedSize(buffer))},
               {"initialized", bool(local.getSrc())},
               {"mutable", local.getType().getMutableMemory()}});
  });
  function.walk([&](mlir::Operation *op) {
    auto buffer = alloc->getBufferId(op);
    auto id = op->getAttrOfType<mlir::IntegerAttr>(idKey);
    if (id && buffer != mlir::Allocation::InvalidBufferId)
      scratch.push_back(
          Object{{"operation", id.getInt()},
                 {"operation_name", op->getName().getStringRef().str()},
                 {"offset", int64_t(alloc->getOffset(buffer))},
                 {"bytes", int64_t(alloc->getAllocatedSize(buffer))}});
  });
  if (!complete)
    return fail("allocation or barrier could not be mapped to original TTGIR");
  Object result{
      {"available", true},
      {"allocated_lds_bytes", int64_t(allocation.getSharedMemorySize())},
      {"hcu_abi_lds_bytes", int64_t(hcuAllocation.getSharedMemorySize())},
      {"static_barriers", std::move(barriers)},
      {"explicit_allocations", std::move(buffers)},
      {"scratch_allocations", std::move(scratch)},
      {"clone_conversion_passes", 1}};
  if (expanded && expanded->getBoolean("available").value_or(false)) {
    llvm::StringMap<int64_t> counts;
    int64_t executed = 0;
    for (const auto &entry : *expanded->getArray("tasks")) {
      const auto &task = *entry.getAsObject();
      if (barrierOperations.contains(*task.getInteger("operation"))) {
        ++executed;
        ++counts[*task.getString("semantic")];
      }
    }
    result["executed_barriers"] = executed;
    Object byOperation;
    for (const auto &count : counts)
      byOperation[count.getKey().str()] = count.getValue();
    result["executed_barriers_by_successor"] = std::move(byOperation);
  }
  return result;
}
} // namespace

int main(int argc, char **argv) {
  llvm::cl::opt<std::string> input(llvm::cl::Positional, llvm::cl::Required);
  llvm::cl::opt<std::string> contextPath("execution-context",
      llvm::cl::desc("Bound execution-context JSON file; empty for structural analysis"));
  llvm::cl::opt<std::string> stage("stage", llvm::cl::init(layoutdp::layoutTuningStage));
  llvm::cl::opt<std::string> scenarioPath("scenario",
      llvm::cl::desc("Explicit program-id and loop-iteration scenario JSON"));
  llvm::cl::opt<unsigned> budget("ownership-budget", llvm::cl::init(1048576));
  llvm::cl::opt<bool> compactOwnership("compact-ownership", llvm::cl::init(false),
      llvm::cl::desc("Export register-group counts for structural analysis instead of owner slots"));
  llvm::cl::opt<bool> expandExecution("expand-execution", llvm::cl::init(false));
  llvm::cl::opt<unsigned> instanceBudget("instance-budget", llvm::cl::init(100000));
  llvm::cl::list<int64_t> programId("program-id", llvm::cl::CommaSeparated,
      llvm::cl::desc("Explicit program id for bounded execution expansion"));
  llvm::cl::opt<std::string> profilePath("hardware-profile", llvm::cl::desc("Strict hardware profile JSON for conditional capacity scenarios"));
  llvm::cl::list<int64_t> residencyGrid("residency-grid", llvm::cl::CommaSeparated,
      llvm::cl::desc("Explicit three-dimensional grid for capacity estimation only"));
  llvm::cl::opt<bool> allowAssumptions("allow-profile-assumptions", llvm::cl::init(false));
  llvm::cl::opt<std::string> serviceProfile("service-profile", llvm::cl::desc("Typed semantic-service profile for whole-kernel scoring"));
  llvm::cl::list<int64_t> scoreGrid("score-grid", llvm::cl::CommaSeparated,
      llvm::cl::desc("Explicit three-dimensional grid for whole-kernel scoring"));
  llvm::cl::opt<bool> structuralDemand("score-service-demand",
      llvm::cl::desc("Score early TTGIR with the profile's common structural service scenario"));
  llvm::cl::opt<bool> scoreTrace("score-trace", llvm::cl::init(false));
  llvm::cl::opt<bool> loopBufferAddresses("inspect-loop-buffer-addresses", llvm::cl::init(false),
      llvm::cl::desc("Report retained loop buffer address scenarios from early TTGIR"));
  llvm::cl::opt<bool> affineBufferReads("inspect-affine-buffer-reads", llvm::cl::init(false),
      llvm::cl::desc("Report segment-aligned CTA translations of read-only buffer allocations"));
  llvm::cl::opt<bool> mmacGeometry("inspect-mmac", llvm::cl::init(false),
      llvm::cl::desc("Read geometry of already encoded gfx936 MMAC dots"));
  llvm::cl::opt<bool> mmacPlan("plan-mmac", llvm::cl::init(false),
      llvm::cl::desc("Project gfx936 MMAC geometry from early blocked dots"));
  llvm::cl::opt<bool> operandPlacement("plan-mmac-operand-placement",
      llvm::cl::desc("Select retained MMAC operand placement from early TTGIR"));
  llvm::cl::opt<std::string> applyPlacement("apply-mmac-operand-placement",
      llvm::cl::desc("Validate an early placement JSON against encoded TTGIR"));
  llvm::cl::opt<std::string> placementOutput("mmac-placement-output",
      llvm::cl::desc("Write encoded TTGIR after successful placement"));
  llvm::cl::opt<bool> mmacKernel("score-mmac-kernel", llvm::cl::init(false),
      llvm::cl::desc("Enable experimental whole-grid scheduling of one unpipelined I8 matrix loop"));
  llvm::cl::opt<bool> mmacIfPresent("score-mmac-if-present", llvm::cl::init(false),
      llvm::cl::desc("Use experimental MMAC scoring only when the parsed module contains a dot"));
  llvm::cl::opt<bool> mmacMembarAudit("audit-mmac-membar", llvm::cl::init(false),
      llvm::cl::desc("Offline allocation/membar reference on a clone of encoded synchronous TTGIR"));
  llvm::cl::opt<bool> mmacRegisterPressure("mmac-register-pressure", llvm::cl::init(false),
      llvm::cl::desc("Report live register footprints around early projected MMAC dots"));
  llvm::cl::opt<std::string> mmacOperandProfile("mmac-operand-profile",
      llvm::cl::desc("Price the synchronous MMAC operand LDS fragment with this service profile"));
  llvm::cl::opt<std::string> mmacSupplyProfile("mmac-supply-profile",
      llvm::cl::desc("Price the late LDS service in cross-dot register pressure scenarios"));
  llvm::cl::opt<int> mmacKPack("mmac-kpack", llvm::cl::init(1));
  llvm::cl::opt<int> mmacNonKDim("mmac-nonkdim", llvm::cl::init(0));
  llvm::cl::opt<int> mmacLayoutForce("mmac-layout-force", llvm::cl::init(-1));
  llvm::cl::opt<int> mmacPipelineStages("mmac-pipeline-stages", llvm::cl::init(0),
      llvm::cl::desc("Global pipeline stage count for the MMAC execution scenario"));
  llvm::cl::opt<bool> mmacSyncStream("mmac-sync-stream", llvm::cl::init(false),
      llvm::cl::desc("Project the HCU synchronous stream pipeline if applicable"));
  llvm::cl::opt<unsigned> segment("segment-bytes", llvm::cl::init(0),
      llvm::cl::desc("Explicit geometry segment size; zero leaves memory geometry unavailable"));
  llvm::cl::opt<unsigned> laneBytes("max-lane-access-bytes", llvm::cl::init(0),
      llvm::cl::desc("Explicit per-lane access width cap; zero means scalar element batches"));
  llvm::cl::opt<bool> symbolicLoads("symbolic-load-geometry", llvm::cl::init(false),
      llvm::cl::desc("Export segment-relative geometry for aligned loaded indices"));
  llvm::cl::ParseCommandLineOptions(argc, argv, "Early TTGIR analysis\n");
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::math::MathDialect,
                  mlir::scf::SCFDialect, mlir::cf::ControlFlowDialect,
                  mlir::triton::TritonDialect, mlir::triton::gpu::TritonGPUDialect,
                  mlir::triton::hcugpu::TritonHCUGPUDialect>();
  registry.insert<mlir::gpu::GPUDialect, mlir::LLVM::LLVMDialect>();
#ifdef __TLE__
  registry.insert<mlir::triton::tle::TleDialect>();
#endif
  mlir::MLIRContext ctx(registry);
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(input, &ctx);
  if (!module) return 2;
  if (operandPlacement || !applyPlacement.empty() || !placementOutput.empty()) {
    if ((operandPlacement && !applyPlacement.empty()) ||
        (!placementOutput.empty() && applyPlacement.empty()) ||
        mmacPlan || mmacGeometry || mmacKernel || mmacIfPresent ||
        !serviceProfile.empty() || expandExecution || loopBufferAddresses) {
      llvm::errs() << "Select one MMAC operand placement mode\n";
      return 2;
    }
    llvm::json::Object result;
    if (operandPlacement) {
      result = layoutdp::selectEarlyMmacOperandPlacement(
          *module, stage, {mmacKPack, mmacNonKDim, mmacLayoutForce});
    } else {
      auto bytes = llvm::MemoryBuffer::getFile(applyPlacement);
      if (!bytes) {
        llvm::errs() << "Cannot read the early MMAC operand placement contract\n";
        return 2;
      }
      auto parsed = llvm::json::parse((*bytes)->getBuffer());
      if (!parsed) {
        llvm::logAllUnhandledErrors(parsed.takeError(), llvm::errs());
        return 2;
      }
      if (!parsed->getAsObject()) {
        llvm::errs() << "Early MMAC operand placement must be a JSON object\n";
        return 2;
      }
      result = layoutdp::applyEarlyMmacOperandPlacement(*module, *parsed->getAsObject());
      if (result.getBoolean("available").value_or(false) && !placementOutput.empty()) {
        std::error_code ec;
        llvm::raw_fd_ostream out(placementOutput, ec);
        if (ec) {
          llvm::errs() << ec.message() << "\n";
          return 2;
        }
        module->print(out, mlir::OpPrintingFlags().enableDebugInfo());
      }
    }
    llvm::outs() << llvm::json::Value(std::move(result)) << "\n";
    return 0;
  }
  std::string before;
  llvm::raw_string_ostream beforeStream(before);
  module->print(beforeStream);
  beforeStream.flush();
  if (loopBufferAddresses) {
    if (stage != layoutdp::layoutTuningStage || mlir::failed(mlir::verify(*module))) {
      llvm::errs() << "Loop buffer address inspection requires verified TTGIR at the early layout stage\n";
      return 2;
    }
    auto caps = layoutdp::getEarlyMemoryVectorCaps(*module);
    auto loops = layoutdp::inspectEarlyLoopBufferAddresses(*module, caps);
    std::string after;
    llvm::raw_string_ostream afterStream(after);
    module->print(afterStream);
    afterStream.flush();
    llvm::outs() << llvm::json::Value(llvm::json::Object{
        {"available", true}, {"input_unchanged", before == after}, {"passes_executed", 0},
        {"loop_buffer_address_scenarios", std::move(loops)}}) << "\n";
    return before == after ? 0 : 3;
  }
  std::string payload;
  if (!contextPath.empty()) {
    auto buffer = llvm::MemoryBuffer::getFile(contextPath);
    if (!buffer) { llvm::errs() << "cannot read execution context\n"; return 2; }
    payload = (*buffer)->getBuffer().str();
  }
  if (affineBufferReads) {
    layoutdp::LayoutExecutionContext context(*module, payload);
    if (stage != layoutdp::layoutTuningStage || mlir::failed(mlir::verify(*module)) ||
        context.launchGrid().size() != 3 || !segment) {
      llvm::errs() << "Affine buffer read inspection requires verified early TTGIR, a bound grid and a segment size\n";
      return 2;
    }
    auto spans = layoutdp::proveEarlyAffineBufferReads(*module, context, segment);
    llvm::json::Array rows;
    unsigned ordinal = 0;
    module->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
      unsigned operation = ordinal++;
      auto found = spans.find(op);
      if (found == spans.end())
        return;
      const auto &span = found->second;
      rows.push_back(llvm::json::Object{
          {"operation", int64_t(operation)}, {"pointer_argument", int64_t(span.argument)},
          {"cta_byte_stride", llvm::json::Array{span.byteStride[0], span.byteStride[1], span.byteStride[2]}},
          {"pid_zero_byte_span", llvm::json::Array{span.firstByte, span.endByte}}});
    });
    std::string after;
    llvm::raw_string_ostream afterStream(after);
    module->print(afterStream);
    afterStream.flush();
    llvm::outs() << llvm::json::Value(llvm::json::Object{
        {"schema", "early-affine-buffer-reads-v1"}, {"input_unchanged", before == after},
        {"passes_executed", 0}, {"reads", std::move(rows)}}) << '\n';
    return before == after ? 0 : 3;
  }
  std::string scenario;
  if (!scenarioPath.empty()) {
    auto buffer = llvm::MemoryBuffer::getFile(scenarioPath);
    if (!buffer) { llvm::errs() << "cannot read scenario\n"; return 2; }
    scenario = (*buffer)->getBuffer().str();
  }
  if (expandExecution && (!scenario.empty() || !profilePath.empty())) {
    llvm::errs() << "execution expansion requires its own program-id and no single-scene/profile options\n";
    return 2;
  }
  if (!serviceProfile.empty() &&
      (expandExecution || !scenario.empty() || !profilePath.empty() || symbolicLoads)) {
    llvm::errs() << "scoring requires its own service profile/grid and no expansion/single-scene/capacity options\n";
    return 2;
  }
  std::string servicePayload;
  bool structuralMatrixOptions = structuralDemand && mmacPipelineStages.getNumOccurrences();
  if ((mmacMembarAudit && !mmacGeometry) ||
      (!mmacOperandProfile.empty() && !(mmacPlan && expandExecution)) ||
      (!mmacSupplyProfile.empty() && !(mmacPlan && mmacRegisterPressure)) ||
      (mmacGeometry && mmacPlan) ||
      (mmacKernel && (mmacPlan || mmacGeometry || serviceProfile.empty() ||
                      mmacPipelineStages != 1 || mmacSyncStream)) ||
      (mmacIfPresent && (mmacKernel || mmacPlan || mmacGeometry || serviceProfile.empty())) ||
      (mmacRegisterPressure && !mmacPlan) ||
      ((mmacGeometry || mmacPlan) &&
       (!scenario.empty() || !profilePath.empty() || !serviceProfile.empty())) ||
      (!mmacPlan && !mmacKernel && !mmacIfPresent && !structuralMatrixOptions &&
       (mmacKPack.getNumOccurrences() || mmacNonKDim.getNumOccurrences() ||
        mmacLayoutForce.getNumOccurrences() || mmacPipelineStages.getNumOccurrences() ||
        mmacSyncStream.getNumOccurrences()))) {
    llvm::errs() << "Use one MMAC mode and specify MMAC build options only with "
                    "--plan-mmac, --score-mmac-kernel, --score-mmac-if-present, or "
                    "--score-service-demand with --mmac-pipeline-stages\n";
    return 2;
  }
  std::string operandProfile;
  if (!mmacOperandProfile.empty()) {
    auto bytes = llvm::MemoryBuffer::getFile(mmacOperandProfile);
    if (!bytes) { llvm::errs() << "cannot read MMAC operand service profile\n"; return 2; }
    operandProfile = (*bytes)->getBuffer().str();
  }
  std::unique_ptr<llvm::MemoryBuffer> supplyProfile;
  if (!mmacSupplyProfile.empty()) {
    auto bytes = llvm::MemoryBuffer::getFile(mmacSupplyProfile);
    if (!bytes) { llvm::errs() << "cannot read MMAC supply service profile\n"; return 2; }
    supplyProfile = std::move(*bytes);
  }
  if (!serviceProfile.empty()) {
    auto bytes = llvm::MemoryBuffer::getFile(serviceProfile);
    if (!bytes) { llvm::errs() << "cannot read service profile\n"; return 2; }
    servicePayload = (*bytes)->getBuffer().str();
  }
  layoutdp::EarlyMmacOptions matrixOptions{
      mmacKPack, mmacNonKDim, mmacLayoutForce, mmacPipelineStages, mmacSyncStream};
  bool scoreMatrix = mmacKernel || (mmacIfPresent && module->walk([](mlir::triton::DotOp) {
    return mlir::WalkResult::interrupt();
  }).wasInterrupted());
  if (structuralDemand) {
    auto report = layoutdp::EarlyLayoutScorer(servicePayload, allowAssumptions)
        .serviceDemand(*module, payload, stage, scoreGrid,
                       structuralMatrixOptions ? &matrixOptions : nullptr);
    bool ok = report.getBoolean("available").value_or(false);
    llvm::outs() << llvm::json::Value(std::move(report)) << "\n";
    return ok ? 0 : 1;
  }
  auto report = mmacPlan
      ? layoutdp::planEarlyMmac(*module, stage, {mmacKPack, mmacNonKDim, mmacLayoutForce,
                                                mmacPipelineStages, mmacSyncStream,
                                                mmacRegisterPressure})
      : mmacGeometry ? layoutdp::inspectEncodedMmac(*module) : !serviceProfile.empty() ?
      layoutdp::scoreEarlyLayout(*module,payload,stage,servicePayload,scoreGrid,allowAssumptions,scoreTrace,instanceBudget,budget,
                                 scoreMatrix ? &matrixOptions : nullptr) : expandExecution ?
      layoutdp::expandEarlyLayoutExecution(*module,payload,stage,programId,instanceBudget,budget,
          segment,laneBytes,false,true,nullptr,false,symbolicLoads) :
      layoutdp::analyzeEarlyLayout(*module, payload, stage, budget, segment, laneBytes,
          scenario,!compactOwnership,nullptr,false,symbolicLoads);
  bool executionAvailable = true;
  auto attachAudit = [&](const llvm::json::Object *expanded) {
    if (!mmacMembarAudit)
      return;
    auto audit = report.getBoolean("complete").value_or(false)
                     ? auditEncodedLds(*module, expanded)
                     : llvm::json::Object{{"available", false}, {"failure", "requires a complete encoded MMAC report"}};
    executionAvailable &= audit.getBoolean("available").value_or(false);
    report["offline_membar_audit"] = std::move(audit);
  };
  if (expandExecution && (mmacGeometry || mmacPlan) &&
      report.getBoolean("available").value_or(false)) {
    auto expanded = layoutdp::expandEarlyLayoutExecution(
        *module, payload, stage, programId, instanceBudget, budget, 0, 0,
        /*includeControlEvents=*/false, /*exportOwnershipSlots=*/false);
    auto execution = layoutdp::summarizeMmacExecution(*module, report, expanded,
                                                      mmacGeometry);
    executionAvailable = execution.getBoolean("available").value_or(false);
    if (!operandProfile.empty()) {
      auto staging = layoutdp::scoreMmacOperandStaging(report, execution,
                                                       operandProfile, allowAssumptions);
      executionAvailable &= staging.getBoolean("available").value_or(false);
      execution["operand_staging_timing"] = std::move(staging);
    }
    report["execution"] = std::move(execution);
    attachAudit(&expanded);
  } else {
    attachAudit(nullptr);
  }
  if (supplyProfile) {
    auto timing = layoutdp::scoreCrossDotOperandSupply(
        report, supplyProfile->getBuffer(), allowAssumptions);
    executionAvailable &= timing.getBoolean("available").value_or(false);
    report["cross_dot_operand_timing"] = std::move(timing);
  }
  bool capacityAvailable = true;
  if (!profilePath.empty()) {
    auto profile = llvm::MemoryBuffer::getFile(profilePath);
    if (!profile) { llvm::errs() << "cannot read hardware profile\n"; return 2; }
    auto capacity = layoutdp::estimateEarlyCapacity(report, (*profile)->getBuffer(), residencyGrid, allowAssumptions);
    capacityAvailable = capacity.getBoolean("available").value_or(false);
    report["resource_scenarios"] = std::move(capacity);
  }
  std::string after;
  llvm::raw_string_ostream afterStream(after);
  module->print(afterStream);
  afterStream.flush();
  report["input_unchanged"] = before == after;
  bool available = report.getBoolean("available").value_or(false);
  llvm::outs() << llvm::json::Value(std::move(report)) << "\n";
  return before != after ? 3 : available && capacityAvailable && executionAvailable ? 0 : 1;
}
