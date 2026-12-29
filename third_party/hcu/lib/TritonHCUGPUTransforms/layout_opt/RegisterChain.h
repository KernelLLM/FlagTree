// A quoted sequence owns one logical operation in the task graph.
#pragma once

#include "InstructionFacts.h"

namespace layoutdp::scoring {

// A serial lowering is a single modelled operation, with issue demand
// and dependent latency summed in their own units. All components must
// share the same pipeline and partition scope. No partial plan can charge.
struct SerialRegisterWork {
  const char *family;
  const char *description;
  llvm::SmallVector<semantic_local::Rule, 2> components;
};

inline std::optional<SerialRegisterWork>
serialRegisterWork(mlir::Operation *op, const semantic_local::Context &ctx) {
  using namespace mlir;
  auto cmp = dyn_cast<arith::CmpFOp>(op);
  if (!cmp || !ctx.localTensor || cmp.getLhs() != cmp.getRhs() ||
      cmp.getFastmath() != arith::FastMathFlags::none ||
      cmp.getPredicate() != arith::CmpFPredicate::OEQ ||
      !getElementTypeOrSelf(cmp.getLhs().getType()).isBF16() ||
      !semantic_local::supportedWaves(ctx.waves))
    return std::nullopt;
  // A self comparison uses one shift to place the 16 source bits in the
  // high half of an FP32 register, followed by one ordered comparison.
  // A second consumer of the widened value would require shared ownership.
  auto source = cmp.getLhs();
  unsigned budget = 128;
  if (!instruction_pricing::laneSource(source, 16, budget) ||
      !llvm::all_of(source.getUsers(), [op](Operation *user) {
        return user == op || user->getName().getStringRef() == "tt.bitcast";
      }))
    return std::nullopt;
  return SerialRegisterWork{
      "bf16-ordered-self-compare", "one high-half alignment then one FP32 ordered comparison",
      {{"arith.shli|tensor:i32,tensor:i32->tensor:i32", "valu", "align BF16 bits", 1, 1},
       {"arith.cmpf|tensor:f32,tensor:f32->tensor:i1|predicate=oeq", "valu",
        "ordered comparison of identical operands", 1, 1, true}}};
}

inline std::optional<std::pair<Price, Object>>
resolveSerialRegisters(const Profile &profile, const SerialRegisterWork &work,
                       llvm::StringRef key, int64_t warps) {
  if (work.components.size() < 2)
    return std::nullopt;
  const auto &pipeline = work.components.front().pipeline;
  const bool partitioned = profile.partitionedPipelines.count(pipeline);
  const auto partitions = partitioned ? profile.partitionsPerCU : 1;
  Array anchors, sources, statuses, steps;
  double latency = 0, interval = 0;
  for (const auto &rule : work.components) {
    auto anchor = profile.prices.find(rule.anchor);
    auto provenance = profile.semanticPriceProvenance.find(rule.anchor);
    if (anchor == profile.prices.end() ||
        provenance == profile.semanticPriceProvenance.end() ||
        rule.pipeline != pipeline || rule.issueFactor != 1 || rule.latencyFactor != 1)
      return std::nullopt;
    const auto &[status, source] = provenance->second;
    const auto &calibrated = anchor->second;
    auto term = semantic_local::evaluate(rule, calibrated.latency, calibrated.rate,
                                         calibrated.pipeline, status, source, partitions);
    if (!term)
      return std::nullopt;
    anchors.emplace_back(rule.anchor);
    statuses.emplace_back(status);
    sources.emplace_back(source);
    steps.push_back(Object{{"anchor", rule.anchor}, {"latency_ns", term->latency},
                           {"interval_ns", term->interval}});
    interval += term->interval;
    latency += term->latency;
  }
  double rate = 64. * partitions / interval;
  if (!std::isfinite(latency) || !std::isfinite(rate) || rate <= 0.)
    return std::nullopt;
  Object proof{{"schema", "gfx936-register-chain-v1"}, {"family", work.family},
               {"scope", "one-physical-wave-register-group"},
               {"multiplicity_owner", "native-task-builder"},
               {"steps", std::move(steps)}, {"isa_equivalence_claimed", false}};
  Object quote{{"key", key.str()}, {"evidence", "assumption"},
               {"source", std::string(semantic_local::mode) + ": " + work.description},
               {"rule", work.description}, {"pipeline", pipeline}, {"latency_ns", latency},
               {"rate_elements_per_ns_cu", rate}, {"interval_ns", interval},
               {"scope", partitioned ? "partition" : "cu"}, {"unit", "wave_group"},
               {"anchor_keys", std::move(anchors)}, {"anchor_status", std::move(statuses)},
               {"anchor_sources", std::move(sources)}, {"waves_per_cta", warps},
               {"register_chain", std::move(proof)}};
  return std::make_pair(Price{latency, rate, pipeline}, std::move(quote));
}

} // namespace layoutdp::scoring
