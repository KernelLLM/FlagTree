#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"

namespace layoutdp {
namespace {
using namespace mlir;
using llvm::json::Array;
using llvm::json::Object;
namespace tt = mlir::triton;
using Operations = llvm::DenseMap<Operation *, int64_t>;

struct OperandTrace {
  llvm::DenseSet<int64_t> currentLoads, priorLoads, currentDots, priorDots;
  bool opaque = false, loadedAddress = false;
};

OperandTrace traceOperand(Value operand, scf::ForOp loop,
                          const Operations &operations) {
  struct Origin {
    Value value;
    bool previousIteration = false;
    bool address = false;
  };
  OperandTrace result;
  llvm::SmallVector<Origin, 32> pending{{operand, false}};
  llvm::DenseSet<std::pair<Value, unsigned>> seen;
  auto *body = loop.getBody();
  auto yield = cast<scf::YieldOp>(body->getTerminator());
  while (!pending.empty()) {
    auto [value, previous, address] = pending.pop_back_val();
    if (!seen.insert({value, 2 * unsigned(previous) + unsigned(address)}).second)
      continue;
    if (seen.size() > 512) {
      result.opaque = true;
      break;
    }
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      unsigned index = argument.getArgNumber();
      if (argument.getOwner() == body && index && !previous)
        pending.push_back({yield.getOperand(index - 1), true, address});
      continue;
    }
    auto *definition = value.getDefiningOp();
    if (!definition || definition->getBlock() != body)
      continue;
    if (isa<tt::DotOpInterface>(definition)) {
      (previous ? result.priorDots : result.currentDots).insert(operations.lookup(definition));
      continue;
    }
    if (auto load = dyn_cast<tt::LoadOp>(definition)) {
      (previous ? result.priorLoads : result.currentLoads).insert(operations.lookup(definition));
      result.opaque |= load.getIsVolatile();
      result.loadedAddress |= address;
      address = true;
    } else if (definition->getNumRegions() || !isMemoryEffectFree(definition)) {
      result.opaque = true;
      continue;
    }
    for (auto input : definition->getOperands())
      pending.push_back({input, previous, address});
  }
  return result;
}

Array orderedIDs(const llvm::DenseSet<int64_t> &set) {
  llvm::SmallVector<int64_t, 8> values(set.begin(), set.end());
  llvm::sort(values);
  return Array(values);
}

std::optional<Object> describePacketReuse(const Object &geometry,
                                          llvm::StringRef side) {
  const auto *group = geometry.getObject("operand_register_groups");
  const auto *supply = geometry.getObject("conditional_operand_transport");
  const auto *route = supply ? supply->getObject(side) : nullptr;
  const auto *read = route ? route->getObject("read") : nullptr;
  const auto *assigned = read ? read->getArray("operand_slot_to_logical_packet") : nullptr;
  if (!group || !read || !assigned || group->getInteger("batch_repetitions") != 1 ||
      group->getInteger("elements_per_group") != 4 || read->getInteger("lane_bytes") != 8 ||
      read->getInteger("logical_bank_rounds") != 2)
    return std::nullopt;
  int64_t k = group->getInteger("k_groups").value_or(0);
  int64_t nonK = group->getInteger(side == "lhs" ? "m_repetitions" : "n_repetitions").value_or(0);
  if (k <= 0 || nonK <= 0 || k > 64 || nonK > 64 ||
      read->getInteger("packets_per_wave") != k * nonK || assigned->size() != size_t(4 * k * nonK))
    return std::nullopt;
  llvm::DenseSet<int64_t> packets;
  for (int64_t reg = 0; reg < 4 * k * nonK; reg += 4) {
    auto packet = (*assigned)[reg].getAsInteger();
    if (!packet || !packets.insert(*packet).second)
      return std::nullopt;
    for (unsigned element = 1; element < 4; ++element)
      if ((*assigned)[reg + element].getAsInteger() != packet)
        return std::nullopt;
  }
  Array kMajor;
  for (int64_t step = 0; step < k; ++step)
    for (int64_t coord = 0; coord < nonK; ++coord)
      kMajor.push_back(*(*assigned)[4 * (coord * k + step)].getAsInteger());
  Object result{{"packets_per_k_step_per_wave", nonK},
                {"k_major_packet_order", std::move(kMajor)}};
  if (auto *order = read->get("packet_order_from_layout"))
    result["projected_layout_packet_order"] = *order;
  return result;
}

Object describeOperand(Value value, const Object &geometry, llvm::StringRef side,
                       scf::ForOp loop, const Operations &operations, bool &prefetchable) {
  OperandTrace trace = traceOperand(value, loop, operations);
  prefetchable &= !trace.opaque && !trace.loadedAddress && trace.currentDots.empty() && trace.priorDots.empty() &&
                  trace.priorLoads.empty();
  Object result{{"opaque_or_ordered_source", trace.opaque},
                {"data_dependent_load_address_or_predicate", trace.loadedAddress},
                {"in_iteration_loads", orderedIDs(trace.currentLoads)},
                {"prior_iteration_loads", orderedIDs(trace.priorLoads)},
                {"in_iteration_matrix_predecessors", orderedIDs(trace.currentDots)},
                {"prior_iteration_matrix_predecessors", orderedIDs(trace.priorDots)}};
  if (auto *definition = value.getDefiningOp())
    result["defining_operation"] = operations.lookup(definition);
  const auto *supply = geometry.getObject("conditional_operand_transport");
  const auto *route = supply ? supply->getObject(side) : nullptr;
  if (!route || !route->getBoolean("available").value_or(false)) {
    result["projected_transport"] = "unsupported";
    return result;
  }
  result["projected_transport"] = route->getString("if_conversion_survives").value_or("unknown").str();
  if (const auto *read = route->getObject("read")) {
    result["read_packets_per_wave"] = *read->getInteger("packets_per_wave");
    result["read_lane_bytes"] = *read->getInteger("lane_bytes");
    result["logical_read_bank_rounds"] = *read->getInteger("logical_bank_rounds");
  }
  if (auto crossWave = route->getBoolean("cross_wave_visibility_required"))
    result["cross_wave_visibility_required"] = *crossWave;
  if (auto reuse = describePacketReuse(geometry, side))
    result["cartesian_packet_reuse"] = std::move(*reuse);
  return result;
}

Object describeLoop(scf::ForOp loop, llvm::ArrayRef<tt::DotOp> dots,
                    const Operations &operations,
                    const llvm::DenseMap<int64_t, const Object *> &projection,
                    const LayoutExecutionContext &context, EarlyMmacOptions options,
                    bool foundNestedMatrixOp) {
  auto trip = context.trips(loop);
  auto stageAttr = tt::TritonDialect::getLoaded(loop)->getNumStagesAttrHelper().getAttr(loop);
  auto stages = stageAttr ? stageAttr.getInt() : options.pipelineStages;
  Object result{{"loop", operations.lookup(loop)}, {"configured_pipeline_stages", stages},
                {"top_level_function_loop", isa<tt::FuncOp>(loop->getParentOp())},
                {"nested_or_opaque_matrix_region", foundNestedMatrixOp}};
  if (trip)
    result["bound_trip_count"] = *trip;
  Array rows;
  bool completeGeometry = !dots.empty(), independentCarry = !dots.empty();
  bool prefetchable = !dots.empty(), matchedLocalSupply = !dots.empty();
  llvm::DenseSet<Value> sources;
  bool sharedOperandValue = false;
  bool flatReadOnly = llvm::all_of(loop.getBody()->without_terminator(), [](mlir::Operation &op) {
    if (auto load = dyn_cast<tt::LoadOp>(op))
      return !load.getIsVolatile();
    return !op.getNumRegions() && isMemoryEffectFree(&op);
  });
  int64_t peakMatrixWords = 0, servicesPerCTA = 0;
  for (auto dot : dots) {
    int64_t id = operations.lookup(dot);
    const auto *geometry = projection.lookup(id);
    Object row{{"operation", id}};
    if (!geometry || !geometry->getBoolean("available").value_or(false)) {
      completeGeometry = false;
      if (geometry)
        row["failure"] = geometry->getString("failure").value_or("matrix geometry unavailable").str();
      rows.push_back(std::move(row));
      continue;
    }
    if (const auto *carry = geometry->getObject("direct_accumulator_carry"))
      row["accumulator_carry"] = Object(*carry);
    else
      independentCarry = false;
    auto left = describeOperand(dot.getA(), *geometry, "lhs", loop, operations, prefetchable);
    auto right = describeOperand(dot.getB(), *geometry, "rhs", loop, operations, prefetchable);
    sharedOperandValue |= !sources.insert(dot.getA()).second;
    sharedOperandValue |= !sources.insert(dot.getB()).second;
    for (const auto *input : {&left, &right})
      matchedLocalSupply &= input->getString("projected_transport") == "lds_staging" &&
                            input->getObject("cartesian_packet_reuse");
    row["lhs"] = std::move(left);
    row["rhs"] = std::move(right);
    for (auto key : {"service", "warps_per_cta", "services_per_cta", "services_per_wave",
                     "services_per_accumulator", "independent_accumulators_per_wave",
                     "accumulator_elements_per_lane"})
      row[key] = *geometry->get(key);
    int64_t words = *geometry->getInteger("accumulator_elements_per_lane");
    if (const auto *pressure = geometry->getObject("operand_materialization_pressure"))
      words += pressure->getInteger("all_packed_words_per_lane").value_or(0);
    peakMatrixWords = std::max(peakMatrixWords, words);
    servicesPerCTA += *geometry->getInteger("services_per_cta");
    completeGeometry &= !geometry->getObject("replicated_wave_work") &&
                        !geometry->getObject("operand_cast_after_layout_conversion");
    rows.push_back(std::move(row));
  }
  result["matrix_operations"] = std::move(rows);
  result["independent_direct_accumulator_carries"] = independentCarry;
  result["aggregate_matrix_services_per_cta_per_trip"] = servicesPerCTA;
  result["projected_peak_matrix_operand_and_accumulator_words_per_lane"] = peakMatrixWords;
  result["operand_predecessors_allow_lookahead"] = prefetchable;
  result["body_has_no_memory_writes_or_nested_operations"] = flatReadOnly;
  result["same_ssa_operand_shared_by_multiple_matrix_inputs"] = sharedOperandValue;
  result["projected_lds_read_has_cartesian_b64_packet_reuse"] = matchedLocalSupply;
  Array reasons;
  if (foundNestedMatrixOp || !isa<tt::FuncOp>(loop->getParentOp()))
    reasons.push_back("nested matrix control prevents one flat loop schedule");
  if (!trip || *trip < 2)
    reasons.push_back("no bound recurring trip count");
  if (!completeGeometry)
    reasons.push_back("incomplete native matrix geometry");
  if (!independentCarry)
    reasons.push_back("no independent direct accumulator carry for every dot");
  if (!prefetchable)
    reasons.push_back("operand supply has a prior-load dependency, matrix predecessor, or opaque effect");
  if (!flatReadOnly)
    reasons.push_back("matrix loop contains memory writes, a volatile load, or nested control");
  if (!matchedLocalSupply)
    reasons.push_back("projected operand traffic lacks a Cartesian dense ds_read_b64 mapping");
  if (stages <= 1)
    reasons.push_back("configured pipeline has no lookahead stage");
  result["static_lookahead_scenario_available"] = reasons.empty();
  result["unsupported_reasons"] = std::move(reasons);
  return result;
}
} // namespace

Object inspectEarlyMmacRecurrence(mlir::ModuleOp module, llvm::StringRef executionContext,
                                 llvm::StringRef stage, EarlyMmacOptions options) {
  Object result{{"schema", "hcu-early-mmac-recurrence-v1"}, {"available", false},
                {"deployment_eligible", false}, {"passes_executed", 0}};
  LayoutExecutionContext context(module, executionContext);
  if (!context.valid()) {
    result["failure"] = "requires a bound execution context";
    return result;
  }
  auto geometry = planEarlyMmac(module, stage, options);
  const auto *plans = geometry.getArray("dots");
  if (!plans) {
    result["failure"] = geometry.getString("failure").value_or("no early matrix geometry").str();
    return result;
  }
  llvm::DenseMap<int64_t, const Object *> projection;
  for (const auto &value : *plans) {
    const auto *row = value.getAsObject();
    projection.try_emplace(*row->getInteger("operation"), row);
  }
  Operations operations;
  llvm::MapVector<mlir::Operation *, llvm::SmallVector<tt::DotOp, 4>> loops;
  llvm::DenseSet<mlir::Operation *> nested;
  Array outside;
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    auto id = operations.size();
    operations.try_emplace(op, id);
    if (!isa<tt::DotOpInterface>(op))
      return;
    auto loop = op->getParentOfType<scf::ForOp>();
    if (!loop) {
      outside.push_back(int64_t(id));
      return;
    }
    auto &dots = loops[loop.getOperation()];
    auto dot = dyn_cast<tt::DotOp>(op);
    if (dot && op->getParentOp() == loop.getOperation())
      dots.push_back(dot);
    else
      nested.insert(loop.getOperation());
  });
  Array loopRows;
  for (const auto &[loop, dots] : loops)
    loopRows.push_back(describeLoop(cast<scf::ForOp>(loop), dots, operations, projection,
                                    context, options, nested.contains(loop)));
  result["available"] = true;
  result["grid"] = Array(context.launchGrid());
  result["loops"] = std::move(loopRows);
  result["matrix_operations_without_for_parent"] = std::move(outside);
  return result;
}
} // namespace layoutdp
