#ifndef TRITON_HCU_LAYOUT_TUNING_LAUNCH_ARGUMENT_H
#define TRITON_HCU_LAYOUT_TUNING_LAUNCH_ARGUMENT_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/JSON.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include <cmath>
#include <cstdint>
#include <iterator>
#include <utility>
#include <optional>
#include <set>
#include <string>

namespace layoutdp::launch_argument {

// This explicit development scenario describes marginal *warm* completion of
// an implicit launch argument sharing an explicit SMEM wait. It does not
// establish cold entry latency, a shared issue capacity, or compiler packing.
struct Calibration {
  std::string scenario;
  std::string source;
  double completion;
};

inline std::optional<Calibration>
readCalibration(const llvm::json::Object *row) {
  if (!row || row->size() != 4 ||
      row->getString("status") != "assumption")
    return std::nullopt;
  auto scenario = row->getString("scenario");
  auto source = row->getString("source");
  auto completion = row->getNumber("completion_ns");
  if (!scenario ||
      (*scenario != "warm-joint-low-v1" && *scenario != "warm-joint-high-v1") ||
      !source || source->empty() || !completion ||
      !std::isfinite(*completion) || *completion <= 0.)
    return std::nullopt;
  return Calibration{scenario->str(), source->str(), *completion};
}

struct Scope {
  llvm::SmallVector<mlir::Operation *, 4> reads;
  std::set<unsigned> axes;
  mlir::Operation *primary = nullptr;
  std::string reason;
  bool applicable() const { return primary && reason.empty(); }
};

inline Scope classify(mlir::ModuleOp module, bool ordinaryPipeline,
                      int64_t totalCTAs, int64_t computeUnits, int64_t waves) {
  using namespace mlir;
  namespace tt = mlir::triton;
  Scope scope;
  module.walk([&](tt::GetNumProgramsOp op) {
    scope.reads.push_back(op);
    scope.axes.insert(unsigned(op.getAxis()));
  });
  if (scope.reads.empty())
    return scope;
  auto fail = [&](const char *reason) {
    scope.reason = reason;
    return scope;
  };
  if (!ordinaryPipeline)
    return fail("ordinary LLVM lowering is not established");
  if (totalCTAs > computeUnits)
    return fail("launch argument warm endpoint requires at most one CTA per CU");
  if (waves < 1 || waves > 16 || (waves & (waves - 1)))
    return fail("launch argument requires a measured Wave64 block size");
  auto functions = module.getOps<tt::FuncOp>();
  if (std::distance(functions.begin(), functions.end()) != 1)
    return fail("requires one ordinary entry function");
  auto function = *functions.begin();
  auto &body = function.getBody();
  if (!body.hasOneBlock())
    return fail("launch argument across control flow is unproved");
  auto &entry = body.front();
  if (llvm::any_of(entry, [](Operation &op) { return op.getNumRegions(); }))
    return fail("launch argument in structured control flow is unproved");
  if (llvm::none_of(entry.getArguments(), [](BlockArgument arg) {
        return !arg.use_empty();
      }))
    return fail("no live explicit ABI argument for joint-wait scenario");
  if (scope.axes.size() != 1)
    return fail("multi-axis packing and joint waits are unproved");
  for (auto *read : scope.reads)
    if (read->getBlock() != &entry || read->getNumResults() != 1 ||
        !read->getResult(0).getType().isInteger(32) ||
        read->getResult(0).use_empty())
      return fail("requires live i32 reads in the entry block");
  auto *first = scope.reads.front();
  for (auto *op = first; op != scope.reads.back(); op = op->getNextNode())
    if (!isMemoryEffectFree(op))
      return fail("intervening effect prevents a same-axis reuse proof");
  scope.primary = first;
  return scope;
}

inline llvm::json::Object evidence(const Scope &scope,
                                  const Calibration &calibration,
                                  int64_t waves) {
  llvm::json::Array axes;
  for (auto axis : scope.axes)
    axes.push_back(int64_t(axis));
  llvm::json::Object result{
      {"source", calibration.source}, {"scenario", calibration.scenario},
      {"applicable", scope.applicable()}, {"axis_ids", std::move(axes)},
      {"static_read_ops", int64_t(scope.reads.size())},
      {"scope", "straight-line single-axis entry SSA"},
      {"price_basis", "conditional marginal warm joint SMEM completion"},
      {"ordinary_joint_wait_proved", false},
      {"cold_entry_cache_proved", false},
      {"shared_issue_capacity_proved", false},
      {"deployment_eligible", false},
      {"hard_physical_rejection", false},
      {"target_candidate_timings_used", false}};
  if (scope.applicable()) {
    result["source_packets_per_potential_consumer_wave"] = 1;
    result["separate_lgkm_wait_charged"] = false;
    result["conditional_completion_ns"] = calibration.completion;
    result["waves_per_cta"] = waves;
    result["width_independent_marginal_scenario"] = true;
  } else {
    result["reason"] = scope.reason;
  }
  return result;
}

} // namespace layoutdp::launch_argument

#endif
