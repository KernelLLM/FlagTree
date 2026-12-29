#include "TritonHCUGPUTransforms/LayoutTuningProjection.h"
#include "TritonHCUGPUTransforms/LayoutTuningSSA.h"
#include "TritonHCUGPUTransforms/LayoutTuningCollective.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutTuningResources.h"
#include "TritonHCUGPUTransforms/LayoutTuningTransport.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/Passes.h"
#include "TritonHCUGPUToLLVM/Passes.h"
#include "tle/dialect/include/Transforms/Passes.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Analysis/Utility.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Dialect/Gluon/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/TypeUtilities.h"
#include <limits>
#include "mlir/IR/Verifier.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseSet.h"
#include <algorithm>
#include <vector>
#include <map>
#include <cmath>

#ifdef __FLAGTREE_RLC_ENHANCE__
namespace mlir::triton::gpu {
std::unique_ptr<mlir::Pass>
createTritonGPURemoveLayoutConversionsEnhanced(bool enhance);
}
#endif

namespace layoutdp {
namespace {
// The normal TTGIR inliner leaves some helpers until LLVM alwaysinline.
// Expand direct, nonrecursive,
// noinline=false bodies only on the analysis clone, preserving CFG/effects.
bool expandAnalysisCalls(mlir::ModuleOp module) {
  using namespace mlir;
  namespace tt = mlir::triton;
  llvm::DenseSet<Operation *> visiting, visited;
  std::function<bool(tt::FuncOp)> acyclic = [&](tt::FuncOp f) {
    if (visited.contains(f)) return true;
    if (!visiting.insert(f).second) return false;
    bool valid = true;
    f.walk([&](tt::CallOp call) {
      auto callee = dyn_cast_or_null<tt::FuncOp>(cast<CallOpInterface>(call.getOperation()).resolveCallable());
      if (!callee || callee.isExternal()) return;
      if (auto attr = callee->getAttrOfType<BoolAttr>("noinline"); attr && attr.getValue()) return;
      valid &= acyclic(callee);
    });
    visiting.erase(f); visited.insert(f); return valid;
  };
  for (auto f : module.getOps<tt::FuncOp>()) if (!f.isPrivate() && !acyclic(f)) return false;
  bool progress = true;
  while (progress) {
    progress = false;
    SmallVector<tt::CallOp> calls;
    module.walk([&](tt::CallOp call) {
      if (!call->getParentOfType<tt::FuncOp>().isPrivate()) calls.push_back(call);
    });
    for (auto call : calls) {
      auto f = dyn_cast_or_null<tt::FuncOp>(cast<CallOpInterface>(call.getOperation()).resolveCallable());
      if (!f || f.isExternal()) continue;
      if (auto attr = f->getAttrOfType<BoolAttr>("noinline"); attr && attr.getValue()) continue;
      uint64_t count = 0; module.walk([&](Operation *) { ++count; });
      if (count > 200000) return false;
      auto &body = f.getBody();
      if (body.empty() || body.front().getNumArguments() != call.getNumOperands()) return false;
      IRMapping mapping;
      for (auto [arg, operand] : llvm::zip(body.front().getArguments(), call.getOperands())) mapping.map(arg, operand);
      OpBuilder builder(call);
      if (body.hasOneBlock()) {
        auto ret = dyn_cast<tt::ReturnOp>(body.front().getTerminator());
        if (!ret) return false;
        for (auto &op : body.front().without_terminator()) builder.clone(op, mapping);
        SmallVector<Value> results;
        for (Value v : ret.getOperands()) results.push_back(mapping.lookupOrDefault(v));
        call.replaceAllUsesWith(results); call.erase();
      } else {
        auto exec = scf::ExecuteRegionOp::create(builder, call.getLoc(), call.getResultTypes());
        auto &region = exec.getRegion();
        for (Block &old : body) {
          auto *fresh = new Block(); region.push_back(fresh); mapping.map(&old, fresh);
          if (&old == &body.front()) continue;
          for (BlockArgument arg : old.getArguments()) mapping.map(arg, fresh->addArgument(arg.getType(), arg.getLoc()));
        }
        for (Block &old : body) {
          builder.setInsertionPointToEnd(mapping.lookup(&old));
          for (Operation &op : old) {
            if (auto ret = dyn_cast<tt::ReturnOp>(op)) {
              SmallVector<Value> values;
              for (Value v : ret.getOperands()) values.push_back(mapping.lookupOrDefault(v));
              scf::YieldOp::create(builder, ret.getLoc(), values);
            } else builder.clone(op, mapping);
          }
        }
        call.replaceAllUsesWith(exec.getResults()); call.erase();
      }
      progress = true;
    }
  }
  return succeeded(verify(module));
}

// Match the ordinary local shared lowering's layout composition, broadcast
// removal and vector grouping. These are physical transfer primitives, NOT
// emitted ISA counts: target transpose patterns and LLVM may change lowering.
llvm::json::Object sharedTransport(mlir::ModuleOp module,
                                  llvm::StringRef executionContext,
                                  bool descriptorControlFlow = false) {
  using namespace mlir;
  namespace tt = mlir::triton;
  namespace ttg = mlir::triton::gpu;
  LayoutExecutionContext context(module, executionContext);
  llvm::json::Array rows, issues;
  std::map<std::string, double> totals;
  bool aggregateFrequencyAvailable = true;
  for (const char *side : {"read", "write"})
    for (const char *unit : {"vector_groups", "word_work"})
      totals[std::string("transport_shared_") + side + "_" + unit] = 0;
  auto printed = [](Type type) {
    std::string text; llvm::raw_string_ostream os(text); os << type; return text;
  };
  if (!context.valid()) issues.push_back(context.failure());
  unsigned ordinal = 0;
  llvm::DenseMap<Operation *, unsigned> allocationIds;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    unsigned id = ordinal++;
    Value value; ttg::MemDescType desc; bool read = false;
    ttg::LocalAllocOp allocation;
    ttg::LocalLoadOp consumer;
    if (auto load = dyn_cast<ttg::LocalLoadOp>(op)) {
      value = load.getResult(); desc = load.getSrc().getType(); read = true;
      allocation = load.getSrc().getDefiningOp<ttg::LocalAllocOp>();
      consumer = load;
    } else if (auto store = dyn_cast<ttg::LocalStoreOp>(op)) {
      value = store.getSrc(); desc = store.getDst().getType();
    } else if (auto alloc = dyn_cast<ttg::LocalAllocOp>(op)) {
      if (!alloc.getSrc()) return;
      value = alloc.getSrc(); desc = alloc.getType();
      allocationIds[op] = id;
      allocation = alloc;
      for (auto *user : alloc.getResult().getUsers())
        if (auto load = dyn_cast<ttg::LocalLoadOp>(user)) consumer = load;
    } else {
      // SCF carries descriptor references through block arguments/results;
      // the container/terminator itself does not transfer tensor payload.
      // Walk still visits every local access inside each region. Keep this
      // opt-in for the current-module audit so the v204 API stays identical.
      if (descriptorControlFlow && isa<scf::ForOp, scf::WhileOp, scf::IfOp,
          scf::ExecuteRegionOp, scf::YieldOp, scf::ConditionOp>(op)) return;
      // Unknown operations with shared descriptors must not silently report
      // zero. Descriptor views, deallocation and barriers do not move payload.
      auto name = op->getName().getStringRef();
      if (name.starts_with("ttg.memdesc_") || name == "ttg.local_dealloc" ||
          name == "ttg.local_barrier" || name == "ttg.local_alloc") return;
      bool shared = false;
      for (Type type : op->getOperandTypes())
        if (auto d = dyn_cast<ttg::MemDescType>(type))
          shared |= isa<ttg::SharedMemorySpaceAttr>(d.getMemorySpace());
      for (Type type : op->getResultTypes())
        if (auto d = dyn_cast<ttg::MemDescType>(type))
          shared |= isa<ttg::SharedMemorySpaceAttr>(d.getMemorySpace());
      if (shared) issues.push_back(name.str() + ": shared payload path not modeled");
      return;
    }
    auto weight = layoutExecutionWeight(op, context);
    aggregateFrequencyAvailable &= weight.has_value();
    llvm::json::Object row{{"operation", int64_t(id)},
        {"operation_name", op->getName().getStringRef().str()},
        {"read", read}, {"available", false},
        {"data_type", printed(value.getType())}, {"descriptor_type", printed(desc)},
        {"execution_weight", weight ? llvm::json::Value(*weight) : llvm::json::Value(nullptr)}, {"exact_instruction_count", false}};
    auto fail = [&](const char *why) {
      row["reason"] = why;
      issues.push_back(op->getName().getStringRef().str() + ": " + why);
      rows.push_back(std::move(row));
    };
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || !isa<ttg::DistributedEncodingTrait>(type.getEncoding()) ||
        !isa<ttg::SharedMemorySpaceAttr>(desc.getMemorySpace())) {
      fail("requires distributed tensor and local shared descriptor"); return;
    }
    auto element = desc.getElementType();
    if (element != type.getElementType() || !element.isIntOrFloat()) {
      fail("unsupported payload conversion or non-numeric storage"); return;
    }
    unsigned bits = element.getIntOrFloatBitWidth();
    if (bits != 8 && bits != 16 && bits != 32 && bits != 64) {
      fail("storage width outside explicit 8/16/32/64 bit contract"); return;
    }
    auto enc = desc.getEncoding();
    auto padded = dyn_cast<ttg::PaddedSharedEncodingAttr>(enc);
    if (!padded && !isa<ttg::SwizzledSharedEncodingAttr,
        ttg::SharedLinearEncodingAttr, ttg::AMDRotatingSharedEncodingAttr>(enc)) {
      fail("shared encoding not supported by bounded local view"); return;
    }
    auto regLayout = ttg::toLinearLayout(type);
    auto sharedLayout = padded ? padded.getLinearComponent() : ttg::toLinearLayout(desc);
    auto cvt = regLayout.invertAndCompose(sharedLayout);
    auto *ctx = module.getContext();
    auto reg = StringAttr::get(ctx, "register"), lane = StringAttr::get(ctx, "lane"),
         warp = StringAttr::get(ctx, "warp"), offset = StringAttr::get(ctx, "offset"),
         block = StringAttr::get(ctx, "block");
    if (!cvt.isTrivialOver({block})) {
      fail("cross-CTA shared transport not supported"); return;
    }
    cvt = cvt.sublayout({reg, lane, warp}, {offset});
    unsigned originalElements = cvt.getInDimSize(reg);
    cvt = tt::actionRemoveBroadcastedRegs(cvt).apply(cvt);
    std::optional<int> cap;
    if (padded) cap = padded.getMinInterval();
    auto [vector, permutation] = tt::largestVectorisation(ctx, cvt, bits, cap);
    unsigned elements = cvt.getInDimSize(reg);
    if (!vector || elements % vector) {
      fail("invalid native vector grouping"); return;
    }
    llvm::json::Array inputs;
    for (const auto &[name, bases] : cvt.getBases()) {
      llvm::json::Array vectors;
      for (const auto &basis : bases) {
        llvm::json::Array coordinates;
        for (int32_t x : basis) coordinates.push_back(int64_t(x));
        vectors.push_back(std::move(coordinates));
      }
      inputs.push_back(llvm::json::Object{{"dimension", name.getValue().str()},
          {"size", int64_t(cvt.getInDimSize(name))}, {"bases", std::move(vectors)}});
    }
    double groups = double(elements) / vector, words = double(elements) * bits / 32;
    row["available"] = true; row["storage_bits"] = int64_t(bits);
    row["original_register_elements"] = int64_t(originalElements);
    row["unique_register_elements"] = int64_t(elements);
    row["vector_elements"] = int64_t(vector);
    row["vector_bits"] = int64_t(vector * bits);
    row["vector_groups"] = groups; row["word_work"] = words;
    row["relative_mapping"] = std::move(inputs);
    row["frequency"] = layoutTransportFrequency(op, context);
    row["physical_waves"] = int64_t(cvt.getInDimSize(warp));
    if (allocation && allocation.getSrc() && consumer &&
        allocation->getBlock() == consumer->getBlock() &&
        allocationIds.contains(allocation.getOperation())) {
      unsigned loads = 0;
      bool exclusive = true;
      for (auto *user : allocation.getResult().getUsers()) {
        if (isa<ttg::LocalLoadOp>(user)) ++loads;
        else if (!isa<ttg::LocalDeallocOp>(user)) exclusive = false;
      }
      auto source = dyn_cast<RankedTensorType>(allocation.getSrc().getType());
      auto destination = dyn_cast<RankedTensorType>(consumer.getType());
      if (exclusive && loads == 1 && source && destination &&
          source.getShape() == destination.getShape() &&
          source.getElementType() == destination.getElementType() &&
          isa<ttg::DistributedEncodingTrait>(source.getEncoding()) &&
          isa<ttg::DistributedEncodingTrait>(destination.getEncoding())) {
        auto boundary = mlir::minimalCvtLayout(source, destination);
        if (!llvm::is_contained(boundary.getInDimNames(), block)) {
          row["dependency_group"] = int64_t(allocationIds.lookup(allocation.getOperation()));
          row["dependency_mode"] = llvm::is_contained(boundary.getInDimNames(), warp)
                                       ? "cta-write-before-read" : "wave-write-before-read";
        }
      }
    }
    if (isa<ttg::SwizzledSharedEncodingAttr>(enc) &&
        type.getShape() == desc.getShape() &&
        desc.getShape() == desc.getAllocShape().take_back(desc.getRank()))
      row["logical_bank_rounds"] =
          int64_t(1 + ttg::bankConflictsMemDesc(regLayout, sharedLayout, bits));
    std::string prefix = read ? "transport_shared_read_" : "transport_shared_write_";
    if (weight) {
      totals[prefix + "vector_groups"] += *weight * groups;
      totals[prefix + "word_work"] += *weight * words;
    }
    rows.push_back(std::move(row));
  });
  llvm::json::Object values;
  // Partial sums are diagnostic only. Missing facts are never zero imputed.
  bool aggregateAvailable = issues.empty() && aggregateFrequencyAvailable;
  if (aggregateAvailable)
    for (const auto &[name, value] : totals) values[name] = value;
  return llvm::json::Object{{"schema", "bounded-shared-transport-v204"},
      {"available", issues.empty()}, {"issues", std::move(issues)},
      {"values", std::move(values)}, {"operations", std::move(rows)},
      {"exact_instruction_count", false}, {"analysis_clone_only", true},
      {"aggregate_frequency_available", aggregateAvailable},
      {"frequency_policy", "aggregate visits require proved loop and branch multiplicities; operation geometry is per invocation"},
      {"pipeline", "shared-prefix+cleanup+opt-dot+RLC+reduce-data-duplication+optimize-LDS"}};
}
} // namespace
llvm::json::Object analyzeCurrentLayoutCollectiveFacts(
    mlir::ModuleOp candidate, llvm::StringRef executionContext) {
  mlir::OwningOpRef<mlir::ModuleOp> clone =
      mlir::cast<mlir::ModuleOp>(candidate->clone());
  if (mlir::failed(mlir::verify(*clone)) || !expandAnalysisCalls(*clone))
    return llvm::json::Object{{"schema", "hcu-collective-shared-plan-v217"},
        {"available", false}, {"issues", llvm::json::Array{"invalid module or analysis call expansion"}},
        {"values", llvm::json::Object{}}, {"analysis_clone_only", true}};
  mlir::PassManager cleanup(candidate.getContext());
  cleanup.addPass(mlir::createSymbolDCEPass());
  if (mlir::failed(cleanup.run(*clone)))
    return llvm::json::Object{{"available", false}, {"issues", llvm::json::Array{"symbol cleanup failed"}},
        {"values", llvm::json::Object{}}, {"analysis_clone_only", true}};
  return analyzeLayoutCollectiveSharedPlan(*clone, executionContext);
}

llvm::json::Object analyzeCurrentLayoutSharedTransportFacts(
    mlir::ModuleOp candidate, llvm::StringRef executionContext) {
  mlir::OwningOpRef<mlir::ModuleOp> clone =
      mlir::cast<mlir::ModuleOp>(candidate->clone());
  auto fail = [](const char *why) {
    return llvm::json::Object{{"schema", "native-current-shared-transport-v207"},
        {"available", false}, {"issues", llvm::json::Array{why}},
        {"values", llvm::json::Object{}}, {"analysis_clone_only", true}};
  };
  if (mlir::failed(mlir::verify(*clone)) || !expandAnalysisCalls(*clone))
    return fail("current-module verification or bounded call expansion failed");
  mlir::PassManager cleanup(candidate.getContext());
  cleanup.addPass(mlir::createSymbolDCEPass());
  if (mlir::failed(cleanup.run(*clone)))
    return fail("current-module symbol cleanup failed");
  auto result = sharedTransport(*clone, executionContext, true);
  result["schema"] = "native-current-shared-transport-v207";
  result["pipeline"] = "current-module-clone+bounded-call-expansion+symbol-dce; no early projection";
  return result;
}

llvm::json::Object analyzeCurrentLayoutTransportClosureFacts(
    mlir::ModuleOp candidate, llvm::StringRef executionContext) {
  mlir::OwningOpRef<mlir::ModuleOp> clone = mlir::cast<mlir::ModuleOp>(candidate->clone());
  if (mlir::failed(mlir::verify(*clone)) || !expandAnalysisCalls(*clone))
    return llvm::json::Object{{"schema", "bounded-shared-transport-closure"},
        {"available", false}, {"issues", llvm::json::Array{"invalid module or analysis call expansion"}},
        {"values", llvm::json::Object{}}, {"analysis_clone_only", true}};
  mlir::PassManager cleanup(candidate.getContext());
  cleanup.addPass(mlir::createSymbolDCEPass());
  if (mlir::failed(cleanup.run(*clone)))
    return llvm::json::Object{{"schema", "bounded-shared-transport-closure"},
        {"available", false}, {"issues", llvm::json::Array{"current-module cleanup failed"}},
        {"values", llvm::json::Object{}}, {"analysis_clone_only", true}};
  auto result = addLayoutConversionTransport(*clone, sharedTransport(*clone, executionContext, true), executionContext);
  result["pipeline"] = "current-module-clone+bounded-call-expansion+symbol-dce; no early projection";
  return result;
}
void addLayoutThreadLocalityAndTLE(mlir::OpPassManager &pm) {
  pm.addPass(mlir::triton::gpu::createTritonGPUOptimizeThreadLocality());
  pm.addPass(mlir::triton::tle::createTritonTleSelectEncodings());
  pm.addPass(mlir::triton::tle::createTritonTleInsertLocalPointerBarriers());
  pm.addPass(mlir::triton::tle::createTritonTleOptimizeLocalPointerLoads());
  pm.addPass(mlir::triton::tle::createTritonTleOptimizeLocalPointerStores());
}

static void addRemoveLayoutConversions(mlir::OpPassManager &pm) {
#ifdef __FLAGTREE_RLC_ENHANCE__
  pm.addPass(mlir::triton::gpu::createTritonGPURemoveLayoutConversionsEnhanced(false));
#else
  pm.addPass(mlir::triton::gpu::createTritonGPURemoveLayoutConversions());
#endif
}

void addLayoutAddressPasses(mlir::OpPassManager &pm,
                            const LayoutAddressOptions &options) {
  if (options.useBufferOps) {
    pm.addNestedPass<mlir::triton::FuncOp>(
        mlir::createTritonHCUGPUCanonicalizePointers());
    pm.addPass(mlir::createCanonicalizerPass());
    mlir::TritonHCUGPUConvertToBufferOpsOptions bufferOptions;
    bufferOptions.archGenerationName = options.arch;
    bufferOptions.allowBufferAtomics = options.useBufferAtomics;
    bufferOptions.analyzeSmallTensorOfst = options.smallTensorRange;
    pm.addPass(mlir::createTritonHCUGPUConvertToBufferOps(bufferOptions));
  }
  pm.addPass(mlir::createTritonHCUFoldTrueCmpI());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createSymbolDCEPass());
}

void addEarlyLayoutScoreProjection(mlir::OpPassManager &pm,
                                   const LayoutAddressOptions &options,
                                   bool normalizeTleEncodings) {
  if (options.projectThreadLocality)
    addLayoutThreadLocalityAndTLE(pm);
  else if (normalizeTleEncodings)
    pm.addPass(mlir::triton::tle::createTritonTleSelectEncodings());
  addRemoveLayoutConversions(pm);
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  addLayoutAddressPasses(pm, options);
  // The optional post-conversion motion can expose a cheaper address graph
  // than the ordinary HCU suffix. Keep the choice in the JIT specialization.
  if (options.hoistLoopOffsets) {
    pm.addPass(mlir::triton::createTritonLoopInvariantCodeMotion());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
  }
}

bool sameScoredLayout(mlir::ModuleOp scored, mlir::ModuleOp normal) {
  using namespace mlir;
  if (scored.getContext() != normal.getContext())
    return false;
  auto normalize = [](ModuleOp module) {
    OwningOpRef<ModuleOp> copy(cast<ModuleOp>(module->clone()));
    copy->walk([](Operation *owner) {
      for (Region &region : owner->getRegions()) {
        for (Block &block : region) {
          // Leading constants are free in the service graph and have no
          // operands. Keep their block and all other operation order intact.
          SmallVector<std::pair<std::string, Operation *>> constants;
          auto first = block.begin();
          while (first != block.end() && isa<arith::ConstantOp>(*first)) {
            std::string key;
            llvm::raw_string_ostream os(key);
            os << cast<arith::ConstantOp>(*first).getValue() << ' '
               << first->getResult(0).getType();
            constants.emplace_back(std::move(key), &*first);
            ++first;
          }
          llvm::stable_sort(constants, [](const auto &a, const auto &b) {
            return a.first < b.first;
          });
          for (auto &entry : constants)
            entry.second->moveBefore(&block, first);
        }
      }
    });
    return copy;
  };
  auto lhs = normalize(scored);
  auto rhs = normalize(normal);
  return OperationEquivalence::isEquivalentTo(
      lhs->getOperation(), rhs->getOperation(),
      OperationEquivalence::IgnoreLocations);
}

void addLayoutMatmulPrefix(mlir::OpPassManager &pm,
                          const LayoutProjectionConfig &config) {
  mlir::TritonHCUGPUAccelerateMatmulOptions options;
  options.archGenerationName = config.arch;
  options.matrixInstructionSize = config.matrixInstructionSize;
  options.kPack = config.kPack;
  options.mmacLayoutForce = config.mmacLayoutForce;
  pm.addPass(mlir::createTritonHCUGPUAccelerateMatmul(options));
  addRemoveLayoutConversions(pm);
}

void addLayoutEvaluationPrefix(mlir::OpPassManager &pm,
                               const LayoutProjectionConfig &config) {
  addLayoutThreadLocalityAndTLE(pm);
  addLayoutMatmulPrefix(pm, config);
}

// Inspect the exact clone used for shared transport. This is a fact exporter,
// not a service scorer. Operation IDs match the transport preorder walk.
namespace {
using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
using JsonObject = llvm::json::Object;
using JsonArray = llvm::json::Array;

std::string shaText(llvm::StringRef text) {
  llvm::SHA256 hash;
  hash.update(text);
  return llvm::toHex(hash.final(), true);
}

std::string irText(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module->print(stream);
  stream.flush();
  return text;
}

std::string irDigest(ModuleOp module) { return shaText(irText(module)); }

std::string lateServiceType(Type type) {
  std::string key = isa<RankedTensorType>(type) ? "tensor:" : "scalar:";
  llvm::raw_string_ostream stream(key);
  getElementTypeOrSelf(type).print(stream);
  stream.flush();
  return key;
}

template <typename Types> JsonArray lateServiceTypes(Types types) {
  JsonArray rows;
  for (auto type : types)
    rows.push_back(lateServiceType(type));
  return rows;
}

std::string lateServiceKey(Operation *op) {
  std::string key = op->getName().getStringRef().str() + "|";
  for (auto [index, type] : llvm::enumerate(op->getOperandTypes()))
    key += (index ? "," : "") + lateServiceType(type);
  key += "->";
  for (auto [index, type] : llvm::enumerate(op->getResultTypes()))
    key += (index ? "," : "") + lateServiceType(type);
  return key;
}

bool isLatePointwiseSite(Operation *op) {
  auto name = op->getName().getStringRef();
  // Match the structural service's arithmetic scope. Collective combiner
  // regions are handled by the enclosing reduction/scan, not billed twice.
  return name != "arith.constant" && !op->getParentOfType<tt::ReduceOp>() &&
         !op->getParentOfType<tt::ScanOp>() &&
         (name.starts_with("arith.") || name.starts_with("math.") ||
          name == "tt.addptr" || name == "tt.clampf" ||
          name == "tt.fp_to_fp" || name == "tt.extern_elementwise" ||
          name == "tle.local_pointers");
}

std::optional<int64_t> exactLateVisits(Operation *op,
                                       const LayoutExecutionContext &context,
                                       Operation *entry) {
  auto func = op->getParentOfType<tt::FuncOp>();
  if (!func || func.getOperation() != entry)
    return std::nullopt;
  int64_t count = 1;
  auto *child = op;
  for (auto *parent = child->getParentOp(); parent;
       child = parent, parent = child->getParentOp()) {
    if (!child->getParentRegion()->hasOneBlock())
      return std::nullopt;
    if (isa<tt::FuncOp>(parent))
      return parent == entry ? std::optional<int64_t>(count) : std::nullopt;
    if (auto cond = dyn_cast<scf::IfOp>(parent)) {
      auto known = context.integer(cond.getCondition());
      if (!known)
        return std::nullopt;
      bool thenRegion = child->getParentRegion() == &cond.getThenRegion();
      if (thenRegion != !known->isZero())
        return 0;
      continue;
    }
    auto loop = dyn_cast<scf::ForOp>(parent);
    if (!loop)
      return std::nullopt;
    auto trips = context.trips(loop);
    auto first = context.integer(loop.getLowerBound());
    auto step = context.integer(loop.getStep());
    if (!trips || !first || !step || first->getBitWidth() > 64 || step->getBitWidth() > 64)
      return std::nullopt;
    auto n = static_cast<int64_t>(*trips);
    const __int128 exit = __int128(first->getSExtValue()) +
                          __int128(n) * step->getSExtValue();
    const auto max = llvm::APInt::getSignedMaxValue(first->getBitWidth()).getSExtValue();
    if (exit > max || (n && count > std::numeric_limits<int64_t>::max() / n))
      return std::nullopt;
    count *= n;
  }
  return std::nullopt;
}

std::optional<std::pair<int64_t, int64_t>> latePointwiseGroups(
    RankedTensorType type, int64_t waves, int64_t lanes) {
  if (!type || !type.hasStaticShape() || !type.getEncoding() ||
      !isa<ttg::DistributedEncodingTrait>(type.getEncoding()))
    return std::nullopt;
  auto layout = ttg::toLinearLayout(type);
  auto dim = [&](llvm::StringRef name) { return StringAttr::get(type.getContext(), name); };
  auto reg = dim("register"), lane = dim("lane"), warp = dim("warp"), block = dim("block");
  const auto &bases = layout.getBases();
  if (bases.size() != 4 || !bases.count(reg) || !bases.count(lane) ||
      !bases.count(warp) || !bases.count(block) || layout.getInDimSize(lane) != lanes ||
      layout.getInDimSize(warp) != waves || layout.getInDimSize(block) != 1)
    return std::nullopt;
  unsigned index = 0;
  for (auto name : layout.getOutDimNames()) {
    if (index >= type.getRank() || name.getValue() != ("dim" + llvm::Twine(index)).str() ||
        layout.getOutDimSize(name) != type.getDimSize(index))
      return std::nullopt;
    ++index;
  }
  if (index != type.getRank())
    return std::nullopt;
  int64_t groups = tt::actionRemoveBroadcastedRegs(layout).apply(layout).getInDimSize(reg);
  auto free = layout.getFreeVariableMasks();
  int64_t unique = waves >> llvm::popcount(unsigned(free.lookup(warp)));
  return std::pair(groups, unique);
}

JsonObject latePointwiseFacts(ModuleOp ordinary, ModuleOp parent, ModuleOp late,
                              llvm::StringRef executionContext) {
  LayoutExecutionContext context(late, executionContext);
  JsonObject report{{"schema", "late-pointwise-facts-v1"}, {"available", false},
                    {"ordinary_sha256", irDigest(ordinary)}, {"transport_source_sha256", irDigest(parent)},
                    {"late_sha256", irDigest(late)}, {"execution_context_sha256", shaText(executionContext)},
                    {"operation_id_origin", "late-transport-clone-preorder-v1"}};
  auto fail = [&](llvm::StringRef why) { report["failure"] = why.str(); return std::move(report); };
  if (!context.valid())
    return fail(context.failure());
  JsonArray grid;
  for (auto extent : context.launchGrid())
    grid.push_back(extent);
  report["grid"] = std::move(grid);
  auto lanes = late->getAttrOfType<IntegerAttr>("ttg.threads-per-warp");
  auto waves = late->getAttrOfType<IntegerAttr>("ttg.num-warps");
  auto ctas = late->getAttrOfType<IntegerAttr>("ttg.num-ctas");
  // Omitted num-ctas has the standard TTGIR default of one.
  if (!lanes || lanes.getInt() != 64 || !waves || waves.getInt() < 1 ||
      (ctas && ctas.getInt() != 1))
    return fail("late pointwise evidence requires a single-CTA Wave64 layout");
  report["wave_size"] = lanes.getInt();
  report["waves"] = waves.getInt();
  llvm::DenseMap<Operation *, int64_t> positions;
  llvm::DenseMap<Block *, int64_t> blockPositions;
  llvm::DenseMap<Value, int64_t> values;
  llvm::SmallVector<Operation *> ordered;
  llvm::SmallVector<Block *> orderedBlocks;
  late.walk<WalkOrder::PreOrder>([&](Operation *op) {
    positions[op] = ordered.size();
    ordered.push_back(op);
    for (auto result : op->getResults())
      values[result] = values.size();
    for (Region &region : op->getRegions())
      for (Block &block : region) {
        blockPositions[&block] = orderedBlocks.size();
        orderedBlocks.push_back(&block);
        for (auto argument : block.getArguments())
          values[argument] = values.size();
      }
  });
  auto valueIds = [&](auto range) {
    JsonArray ids;
    for (auto value : range)
      ids.push_back(values.find(value)->second);
    return ids;
  };
  // Private helpers can remain after analysis inlining. Their local trips
  // describe an invocation and cannot be used as launches per CTA.
  Operation *entry = nullptr;
  for (auto func : late.getOps<tt::FuncOp>()) {
    if (SymbolTable::getSymbolVisibility(func) != SymbolTable::Visibility::Public)
      continue;
    if (entry) {
      entry = nullptr;
      break;
    }
    entry = func;
  }
  JsonArray operations, blocks, pointwise, matrixControl;
  for (Operation *op : ordered) {
    JsonArray regions, successors;
    for (auto [number, region] : llvm::enumerate(op->getRegions())) {
      JsonArray ids;
      for (auto &block : region)
        ids.push_back(blockPositions.find(&block)->second);
      regions.push_back(JsonObject{{"region", int64_t(number)}, {"blocks", std::move(ids)}});
    }
    for (Block *next : op->getSuccessors())
      successors.push_back(blockPositions.find(next)->second);
    auto name = op->getName().getStringRef();
    auto id = positions.find(op)->second;
    operations.push_back(JsonObject{{"operation", id}, {"name", name.str()},
        {"block", op->getBlock() ? llvm::json::Value(blockPositions.find(op->getBlock())->second) : llvm::json::Value(nullptr)},
        {"operands", valueIds(op->getOperands())}, {"results", valueIds(op->getResults())},
        {"regions", std::move(regions)}, {"successors", std::move(successors)}});
    if (isa<tt::DotOpInterface>(op)) {
      auto visits = exactLateVisits(op, context, entry);
      matrixControl.push_back(JsonObject{{"operation", id},
          {"exact_visits_per_cta", visits ? llvm::json::Value(*visits) : llvm::json::Value(nullptr)}});
    }
    if (!isLatePointwiseSite(op))
      continue;
    auto exact = exactLateVisits(op, context, entry);
    JsonObject row{{"operation", id}, {"operand_types", lateServiceTypes(op->getOperandTypes())},
        {"result_types", lateServiceTypes(op->getResultTypes())}, {"semantic_service_key", lateServiceKey(op)},
        {"frequency", layoutTransportFrequency(op, context)},
        {"exact_visits_per_cta", exact ? llvm::json::Value(*exact) : llvm::json::Value(nullptr)},
        {"register_groups_per_wave", nullptr}, {"physical_wave_groups", nullptr},
        {"unique_wave_groups", nullptr}, {"scalar_wave_groups_proxy", nullptr}};
    if ((!op->hasTrait<OpTrait::Elementwise>() && !isa<tt::AddPtrOp>(op)) ||
        op->getNumResults() != 1 || name == "tt.extern_elementwise") {
      row["state"] = "unproved";
      row["reason"] = "pointwise operation/type or external effect unsupported";
    } else if (auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType())) {
      if (auto groups = latePointwiseGroups(type, waves.getInt(), lanes.getInt())) {
        auto [registers, unique] = *groups;
        row["register_groups_per_wave"] = registers;
        row["physical_wave_groups"] = registers * waves.getInt();
        row["unique_wave_groups"] = registers * unique;
        row["state"] = exact ? "tensor-groups-and-control" : "tensor-groups-only";
        if (!exact)
          row["reason"] = "dynamic or unsupported control; visits unknown";
      } else {
        row["state"] = "unproved";
        row["reason"] = "pointwise result lacks a verified static distributed layout";
      }
    } else {
      row["scalar_wave_groups_proxy"] = waves.getInt();
      row["state"] = "scalar-proxy";
      row["reason"] = "scalar ownership and physical issue count are unproved";
    }
    pointwise.push_back(std::move(row));
  }
  for (Block *block : orderedBlocks) {
    JsonArray ids;
    for (auto &op : *block)
      ids.push_back(positions.find(&op)->second);
    blocks.push_back(JsonObject{{"block", blockPositions.find(block)->second},
        {"parent_operation", positions.find(block->getParentOp())->second},
        {"parent_region", int64_t(block->getParent()->getRegionNumber())},
        {"arguments", valueIds(block->getArguments())}, {"operations", std::move(ids)}});
  }
  report["operations"] = std::move(operations);
  report["blocks"] = std::move(blocks);
  report["pointwise"] = std::move(pointwise);
  report["matrix_control"] = std::move(matrixControl);
  report["available"] = true;
  return report;
}
} // namespace

std::optional<int64_t> exactLayoutUniformVisits(
    mlir::Operation *op, const LayoutExecutionContext &context, mlir::Operation *entry) {
  return exactLateVisits(op, context, entry);
}

static llvm::json::Object projectLayoutFactsImpl(mlir::ModuleOp candidate,
    const LayoutProjectionConfig &config, bool diagnostics, bool includeSSA,
    bool includeTransport = false, bool includeCollective = false,
    bool includeResourceContract = false, bool includeTransportClosure = false,
    bool includeLatePointwise = false, bool includeTransportModule = false) {
  llvm::json::Object configuration{{"arch", config.arch},
      {"matrix_instr_nonkdim", config.matrixInstructionSize},
      {"kpack", config.kPack}, {"mmac_layout_force", config.mmacLayoutForce},
      {"num_stages", int64_t(config.numStages)}};
  configuration["execution_context"] = config.executionContext;
  std::string binding;
  llvm::raw_string_ostream out(binding);
  out << layoutProjectionVersion << '\n' << layoutProjectionAnalysisStage << '\n'
      << llvm::json::Value(llvm::json::Object(configuration));
  out.flush();
  llvm::SHA256 sha;
  sha.update(binding);
  auto fingerprint = llvm::toHex(sha.final(), true);
  auto target = candidate->getAttrOfType<mlir::StringAttr>("ttg.target");
  auto bind = [&](llvm::json::Object facts) {
    facts["schema"] = layoutProjectionVersion;
    facts["feature_version"] = layoutProjectedFactsVersion;
    facts["pipeline_stage"] = layoutTuningStage;
    facts["analysis_stage"] = layoutProjectionAnalysisStage;
    facts["producer_fingerprint"] = fingerprint;
    facts["producer_configuration"] = llvm::json::Object(configuration);
    facts["backend_feasibility"] = "unknown";
    facts["numerical_validity"] = "unknown";
    facts["analysis_clone_only"] = true;
    return facts;
  };
  auto fail = [&](const char *why) {
    auto result = bind(llvm::json::Object{{"complete", false},
        {"target", target ? target.getValue().str() : ""},
        {"issues", llvm::json::Array{why}}, {"values", llvm::json::Object{}},
        {"feature_names", llvm::json::Array{}}, {"projection_succeeded", false},
        {"seed_reference_input", false}, {"prices_used", false},
        {"timing_inputs_used", false}});
    if (includeLatePointwise)
      result["late_pointwise"] = llvm::json::Object{{"schema", "late-pointwise-facts-v1"},
          {"available", false}, {"failure", why}};
    return result;
  };
  if (config.arch.empty() || config.kPack < 1 || config.matrixInstructionSize < 0 ||
      !target || target.getValue() != "hip:" + config.arch)
    return fail("missing or inconsistent explicit projection configuration/target");
  mlir::OwningOpRef<mlir::ModuleOp> clone =
      mlir::cast<mlir::ModuleOp>(candidate->clone());
  if (mlir::failed(mlir::verify(*clone)))
    return fail("current candidate failed verification");
  mlir::PassManager pm(candidate.getContext());
  addLayoutEvaluationPrefix(pm, config);
  if (mlir::failed(pm.run(*clone))) return fail("analysis prefix failed; no fallback");
  if (!expandAnalysisCalls(*clone)) return fail("analysis call expansion rejected recursion, budget or invalid CFG");
  mlir::PassManager cleanup(candidate.getContext());
  cleanup.addPass(mlir::createSymbolDCEPass());
  cleanup.addPass(mlir::createCSEPass());
  cleanup.addPass(mlir::triton::createTritonLoopInvariantCodeMotion());
  cleanup.addPass(mlir::createCSEPass());
  if (mlir::failed(cleanup.run(*clone)))
    return fail("analysis prefix/cleanup failed; no fallback");
  auto facts = includeResourceContract ? analyzeCurrentLayoutResourceContractFacts(*clone, config.numStages, config.executionContext, includeSSA)
                         : includeSSA ? analyzeCurrentLayoutSSAFacts(*clone, config.numStages, config.executionContext)
                         : analyzeCurrentLayoutFacts(*clone, config.numStages, diagnostics, config.executionContext);
  // Dot-operand optimization may turn an apparently harmless early layout
  // change into narrow shared-memory transfers. Keep the original facts and
  // add a second, explicitly bounded current-candidate view of this native
  // transform. The selection pass remains at its original early slot.
  auto lookahead = mlir::cast<mlir::ModuleOp>(clone->clone());
  mlir::OwningOpRef<mlir::ModuleOp> lookaheadOwner = lookahead;
  mlir::PassManager dotPrefix(candidate.getContext());
  mlir::triton::hcugpu::TritonHCUGPUOptimizeDotOperandsOptions dotOptions;
  dotOptions.archGenerationName = config.arch;
  dotPrefix.addPass(mlir::triton::hcugpu::createTritonHCUGPUOptimizeDotOperands(dotOptions));
#ifdef __FLAGTREE_RLC_ENHANCE__
  dotPrefix.addPass(mlir::triton::gpu::createTritonGPURemoveLayoutConversionsEnhanced(false));
#else
  dotPrefix.addPass(mlir::triton::gpu::createTritonGPURemoveLayoutConversions());
#endif
  dotPrefix.addPass(mlir::triton::HCU::createOptimizeLDSUsagePass(config.arch, 0));
  if (mlir::failed(dotPrefix.run(lookahead)))
    return fail("dot-operand analysis lookahead failed; no fallback");
  auto later = includeResourceContract ? analyzeCurrentLayoutResourceContractFacts(lookahead, config.numStages, config.executionContext, false)
      : analyzeCurrentLayoutFacts(lookahead, config.numStages, true, config.executionContext);
  if (includeResourceContract) {
    if (!facts.getObject("resource_contract") || !later.getObject("resource_contract"))
      return fail("missing normalized diagnostic resource facts; no fallback");
    auto pre = std::move(*facts.getObject("resource_contract"));
    auto post = std::move(*later.getObject("resource_contract"));
    later.erase("resource_contract");
    facts["resource_contract"] = llvm::json::Object{
        {"pre_dot", std::move(pre)}, {"post_dot", std::move(post)}};
  }
  auto *values = facts.getObject("values");
  const auto *lateValues = later.getObject("values");
  if (!values || !lateValues) return fail("missing dot-operand lookahead facts");
  // An unknown visit count leaves the aggregate facts empty. The
  // independently computed transfer geometry on the late clone is still usable.
  if (facts.getBoolean("aggregate_frequency_available").value_or(false) &&
      later.getBoolean("aggregate_frequency_available").value_or(false))
    for (const char *key : {"lds_vector_ops", "lds_allocated_bytes", "packed_live_words",
         "conversion_temporary_words", "lds_load_word_sites", "lds_store_word_sites",
         "lds_block_sync_sites", "lds_warp_sync_sites", "shuffle_word_ops"}) {
      auto value = lateValues->getNumber(key);
      if (!value) return fail("missing dot-operand lookahead work");
      (*values)[std::string("post_dot_") + key] = *value;
    }
  if (auto *names = facts.getArray("feature_names")) {
    names->clear();
    std::vector<std::string> sorted;
    for (const auto &item : *values) sorted.push_back(item.first.str());
    std::sort(sorted.begin(), sorted.end());
    for (const auto &name : sorted) names->push_back(name);
  }
  if (diagnostics) facts["dot_operand_lookahead"] = std::move(later);
  if (includeTransport) {
    mlir::OwningOpRef<mlir::ModuleOp> transport =
        mlir::cast<mlir::ModuleOp>(clone->clone());
    mlir::PassManager transportPrefix(candidate.getContext());
    transportPrefix.addPass(mlir::triton::hcugpu::createTritonHCUGPUOptimizeDotOperands(dotOptions));
#ifdef __FLAGTREE_RLC_ENHANCE__
    transportPrefix.addPass(mlir::triton::gpu::createTritonGPURemoveLayoutConversionsEnhanced(false));
#else
    transportPrefix.addPass(mlir::triton::gpu::createTritonGPURemoveLayoutConversions());
#endif
    transportPrefix.addPass(mlir::triton::gpu::createTritonGPUReduceDataDuplication());
    transportPrefix.addPass(mlir::triton::HCU::createOptimizeLDSUsagePass(config.arch, 0));
    if (mlir::failed(transportPrefix.run(*transport)))
      return fail("bounded shared transport prefix failed; no fallback");
    auto transfers = sharedTransport(*transport, config.executionContext, includeTransportClosure);
    facts["shared_transport"] = includeTransportClosure ?
        addLayoutConversionTransport(*transport, std::move(transfers), config.executionContext) : std::move(transfers);
    if (includeTransportModule) {
      LayoutExecutionContext context(*transport, config.executionContext);
      if (!context.valid())
        return fail("invalid bound execution context for the transport module");
      auto text = irText(*transport);
      auto sha = shaText(text);
      facts["transport_module"] = llvm::json::Object{
          {"schema", "hcu-layout-transport-module-v1"}, {"ttgir", std::move(text)},
          {"sha256", std::move(sha)}, {"input_sha256", irDigest(candidate)},
          {"execution_context_sha256", shaText(config.executionContext)}};
    }
    if (includeCollective)
      facts["collective_shared_plan"] = analyzeLayoutCollectiveSharedPlan(*transport, config.executionContext);
    if (includeLatePointwise)
      facts["late_pointwise"] = latePointwiseFacts(candidate, *clone, *transport, config.executionContext);
  }
  facts["projection_succeeded"] = true;
  return bind(std::move(facts));
}

llvm::json::Object projectLayoutFacts(mlir::ModuleOp candidate,
    const LayoutProjectionConfig &config, bool diagnostics) {
  return projectLayoutFactsImpl(candidate, config, diagnostics, false);
}

llvm::json::Object projectLayoutSSAFacts(mlir::ModuleOp candidate,
    const LayoutProjectionConfig &config) {
  return projectLayoutFactsImpl(candidate, config, true, true);
}

llvm::json::Object projectLayoutTransportFacts(mlir::ModuleOp candidate,
    const LayoutProjectionConfig &config) {
  return projectLayoutFactsImpl(candidate, config, true, true, true);
}

llvm::json::Object projectLayoutCollectiveFacts(mlir::ModuleOp candidate,
    const LayoutProjectionConfig &config) {
  return projectLayoutFactsImpl(candidate, config, true, true, true, true);
}
llvm::json::Object projectLayoutResourceFacts(mlir::ModuleOp candidate,
    const LayoutProjectionConfig &config) {
  return projectLayoutFactsImpl(candidate, config, true, true, true, true, true);
}
llvm::json::Object projectLayoutTransportClosureFacts(mlir::ModuleOp candidate,
    const LayoutProjectionConfig &config) {
  return projectLayoutFactsImpl(candidate, config, true, true, true, true, false, true);
}
llvm::json::Object projectLayoutTransportClosureWithLatePointwiseFacts(
    mlir::ModuleOp candidate, const LayoutProjectionConfig &config) {
  return projectLayoutFactsImpl(candidate, config, true, true, true, true, false, true, true);
}
llvm::json::Object projectLayoutTransportClosureWithModuleFacts(
    mlir::ModuleOp candidate, const LayoutProjectionConfig &config,
    bool includeLatePointwise) {
  return projectLayoutFactsImpl(candidate, config, true, true, true, true, false, true,
                                includeLatePointwise, true);
}
} // namespace layoutdp
