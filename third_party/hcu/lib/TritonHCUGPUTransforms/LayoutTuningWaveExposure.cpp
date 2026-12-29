#include "TritonHCUGPUTransforms/LayoutTuningWaveExposure.h"
#include "Analysis/MemoryAccess.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include <cmath>

namespace layoutdp {
namespace {
using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

// Only charge an inner operation if early scalar bindings prove its region is
// executed. Other control flow remains in the general structural score.
double guaranteedVisits(Operation *op, const LayoutExecutionContext &context) {
  double visits = 1;
  for (Operation *child = op, *parent = child->getParentOp(); parent;
       child = parent, parent = child->getParentOp()) {
    if (auto fn = dyn_cast<tt::FuncOp>(parent))
      return child->getBlock() == &fn.getBody().front() ? visits : 0;
    if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      auto trips = context.trips(loop);
      if (!trips || *trips <= 0) return 0;
      visits *= *trips;
    } else if (auto cond = dyn_cast<scf::IfOp>(parent)) {
      auto value = context.integer(cond.getCondition());
      if (!value || bool(cond.getThenRegion().findAncestorOpInRegion(*child)) == value->isZero())
        return 0;
    } else {
      return 0;
    }
  }
  return 0;
}

// Physical copies introduced by broadcast register bases consume no
// additional per-thread arithmetic result.
double registerGroups(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor) return 1;
  if (!hasEarlyDistributedOwnership(tensor)) return 0;
  auto layout = ttg::toLinearLayout(tensor);
  auto reg = StringAttr::get(type.getContext(), "register");
  return layout.getInDimSize(reg) >> llvm::popcount(unsigned(layout.getFreeVariableMasks().lookup(reg)));
}
}

void applyEarlyWaveExposure(
    llvm::json::Object &score, mlir::ModuleOp module, llvm::StringRef contextJSON,
    llvm::ArrayRef<int64_t> grid, const EarlyHardwareProfile &h,
    int64_t partitions, double gridTurnoverNs,
    llvm::function_ref<std::optional<EarlyWaveService>(mlir::Operation *)> service,
    llvm::function_ref<std::optional<double>(int64_t)> firstBufferLoadNs) {
  if (!score.getBoolean("available").value_or(false) ||
      !score.getBoolean("aggregate_execution_available").value_or(false))
    return;
  LayoutExecutionContext context(module, contextJSON);
  const int64_t warps = module->getAttrOfType<IntegerAttr>("ttg.num-warps").getInt();
  const double ctas = double(grid[0]) * grid[1] * grid[2];
  const double activeCUs = std::min(ctas, double(h.resources.at("compute_units")));
  const double ctasPerCU = ctas / activeCUs;
  const double slots = std::min(h.resources.at("max_ctas_per_cu"), h.resources.at("max_waves_per_cu") / warps);
  const double resident = std::max(1., std::min(std::ceil(ctasPerCU), slots));
  const double issueScale = double(partitions) / std::min(double(partitions), resident * warps);
  const double latencyRounds = std::max(1., ctasPerCU / resident);

  llvm::DenseMap<Value, double> ready;
  auto vectorCaps = getEarlyMemoryVectorCaps(module);
  double critical = 0, partitionWork = 0;
  int64_t typedOps = 0, bufferLoads = 0, genericLoads = 0, excluded = 0;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<ModuleOp, tt::FuncOp>(op)) return;
    double visits = guaranteedVisits(op, context);
    if (visits <= 0) { ++excluded; return; }
    double arrival = 0, latency = 0;
    for (auto value : op->getOperands())
      arrival = std::max(arrival, ready.lookup(value));
    if (auto memory = tt::HCU::describeMemoryAccess(op)) {
      if (!memory->store && !memory->mask) {
        auto ptr = dyn_cast<tt::PointerType>(getElementTypeOrSelf(memory->pointer.getType()));
        auto element = getElementTypeOrSelf(memory->payload.getType());
        if (ptr && ptr.getAddressSpace() == 3) {
          latency = h.parameters.at("shared_latency");
        } else {
          std::optional<double> measured;
          if (memory->offsets && element.isIntOrFloat()) {
            int64_t bytes = (element.getIntOrFloatBitWidth() + 7) / 8;
            measured = firstBufferLoadNs(bytes * std::max(1u, vectorCaps.lookup(op)));
          }
          if (measured) { latency = *measured; ++bufferLoads; }
          else { latency = h.parameters.at("global_latency"); ++genericLoads; }
        }
      }
    } else if (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(op)) {
      auto src = cvt.getSrc().getType(), dst = cvt.getType();
      if (hasEarlyDistributedOwnership(src) && hasEarlyDistributedOwnership(dst) &&
          !cvtReordersRegisters(src, dst)) {
        latency = cvtNeedsWarpShuffle(src, dst) ? h.parameters.at("wave_exchange_latency")
            : 2 * h.parameters.at("shared_latency") + h.parameters.at("barrier_latency");
      }
    } else if (auto priced = service(op)) {
      latency = priced->latencyNs;
      ++typedOps;
      if (priced->partitioned && op->getNumResults() == 1) {
        double groups = registerGroups(op->getResult(0).getType());
        partitionWork += visits * warps * groups * h.waveSize / priced->ratePerCU;
      }
    }
    double completion = arrival + latency;
    for (auto result : op->getResults()) ready[result] = completion;
    critical = std::max(critical, completion);
  });
  const double issueNs = partitionWork * ctasPerCU * issueScale;
  const double dependencyNs = critical * latencyRounds;
  const double floor = std::max({issueNs, dependencyNs, gridTurnoverNs});
  const double nominal = *score.getNumber("service_demand_ns");
  const double alternative = *score.getNumber("eight_trip_demand_ns");
  std::string original = score.getString("method")->str();
  score["method"] = original + "+wave-exposure-v1";
  score["service_demand_ns"] = std::max(nominal, floor);
  score["eight_trip_demand_ns"] = std::max(alternative, floor);
  if (auto *matrix = score.getObject("mmac_window_scenarios")) {
    for (auto key : {"primary_ns", "lower_ns", "upper_ns", "shared_issue_upper_ns",
                     "eight_trip_primary_ns", "eight_trip_shared_issue_upper_ns"})
      if (auto ns = matrix->getNumber(key))
        (*matrix)[key] = std::max(*ns, floor);
  }
  score["wave_exposure"] = llvm::json::Object{
      {"base_method", original}, {"base_service_demand_ns", nominal},
      {"base_eight_trip_demand_ns", alternative}, {"active_cus", activeCUs},
      {"optimistic_resident_ctas_per_cu", resident}, {"effective_partitions", partitions},
      {"partition_service_ns", issueNs}, {"first_result_chain_ns_per_cta", critical},
      {"dependency_window_ns", dependencyNs}, {"cta_turnover_ns", gridTurnoverNs},
      {"typed_operations", typedOps}, {"matched_first_buffer_groups", bufferLoads},
      {"warm_global_access_scenarios", genericLoads}, {"conditional_or_unresolved_ops", excluded},
      {"register_or_lds_allocation_limits_applied", false},
      {"scope", "first ready SSA group in guaranteed regions, no inter-iteration chain, optimistic residency"}};
}
}
