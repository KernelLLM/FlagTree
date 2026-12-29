// Typed reduction components for the native service graph.
// A matched single-value composite takes precedence over its components.
#pragma once

#include "layout_opt/ServiceProfile.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/Support/MathExtras.h"

namespace layoutdp::scoring {

namespace reduction_local {

struct CombineComponent {
  std::string key;
  Price price;
  llvm::SmallVector<unsigned, 2> dependencies;
};

struct ShuffleComponent {
  std::string mechanism;
  ExchangePrice price;
};

struct XorStep {
  int64_t mask;
  std::vector<ShuffleComponent> components;
};

struct Plan {
  bool tuple;
  std::vector<CombineComponent> combine;
  std::vector<XorStep> xorSteps;
  llvm::SmallVector<unsigned, 2> results;
};

inline bool matchesArgmax(mlir::triton::ReduceOp op) {
  using namespace mlir;
  if (op.getNumOperands() != 2 || op.getNumResults() != 2 ||
      !op.getCombineOp().hasOneBlock())
    return false;
  auto &block = op.getCombineOp().front();
  if (block.getNumArguments() != 4 || block.getOperations().size() != 8)
    return false;
  auto value = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
  auto index = dyn_cast<RankedTensorType>(op.getOperand(1).getType());
  if (!value || !index || !value.getElementType().isF32() ||
      !index.getElementType().isInteger(32) || value.getShape() != index.getShape() ||
      value.getEncoding() != index.getEncoding())
    return false;
  auto returned = dyn_cast<triton::ReduceReturnOp>(block.getTerminator());
  if (!returned || returned->getNumOperands() != 2)
    return false;
  auto valueSelect = returned->getOperand(0).getDefiningOp<arith::SelectOp>();
  auto indexSelect = returned->getOperand(1).getDefiningOp<arith::SelectOp>();
  auto v0 = block.getArgument(0), i0 = block.getArgument(1);
  auto v1 = block.getArgument(2), i1 = block.getArgument(3);
  if (!valueSelect || !indexSelect || valueSelect.getCondition() != indexSelect.getCondition() ||
      valueSelect.getTrueValue() != v0 || valueSelect.getFalseValue() != v1 ||
      indexSelect.getTrueValue() != i0 || indexSelect.getFalseValue() != i1)
    return false;
  auto better = valueSelect.getCondition().getDefiningOp<arith::OrIOp>();
  if (!better) return false;
  auto greater = better.getLhs().getDefiningOp<arith::CmpFOp>();
  auto tie = better.getRhs().getDefiningOp<arith::AndIOp>();
  if (!greater || !tie || greater.getPredicate() != arith::CmpFPredicate::OGT ||
      greater.getLhs() != v0 || greater.getRhs() != v1)
    return false;
  auto equal = tie.getLhs().getDefiningOp<arith::CmpFOp>();
  auto lessIndex = tie.getRhs().getDefiningOp<arith::CmpIOp>();
  return equal && equal.getPredicate() == arith::CmpFPredicate::OEQ &&
      equal.getLhs() == v0 && equal.getRhs() == v1 &&
      lessIndex && lessIndex.getPredicate() == arith::CmpIPredicate::slt &&
      lessIndex.getLhs() == i0 && lessIndex.getRhs() == i1;
}

inline bool hasXorLaneGeometry(const mlir::triton::LinearLayout &layout, mlir::MLIRContext *ctx,
                        unsigned axis, int64_t lanes, int64_t stride) {
  auto lane = mlir::StringAttr::get(ctx, "lane");
  auto block = mlir::StringAttr::get(ctx, "block");
  if (layout.getInDimSize(lane) != 64 || layout.getInDimSize(block) != 1 ||
      !llvm::isPowerOf2_64(lanes) || !llvm::isPowerOf2_64(stride) || lanes * stride > 64)
    return false;
  unsigned mask = 0;
  const auto &bases = layout.getBases().find(lane)->second;
  for (auto [bit, basis] : llvm::enumerate(bases)) {
    if (!basis[axis]) continue;
    for (auto [dimension, value] : llvm::enumerate(basis))
      if (dimension != axis && value) return false;
    mask |= unsigned(1) << bit;
  }
  return mask == unsigned((lanes - 1) * stride);
}

inline std::optional<Plan> plan(const Profile &profile, bool tuple, int64_t lanes, int64_t stride,
                         std::string &error) {
  Plan result{tuple};
  auto add = [&](llvm::StringRef key, std::initializer_list<unsigned> dependencies) {
    auto price = profile.prices.find(key.str());
    if (price == profile.prices.end() || price->second.pipeline != "valu") {
      error = "missing typed reduction component: " + key.str();
      return false;
    }
    result.combine.push_back({key.str(), price->second,
                              llvm::SmallVector<unsigned, 2>(dependencies)});
    return true;
  };
  if (tuple) {
    if (!add("arith.cmpf|tensor:f32,tensor:f32->tensor:i1|predicate=oeq", {}) ||
        !add("arith.cmpi|tensor:i32,tensor:i32->tensor:i1", {}) ||
        !add("arith.andi|tensor:i1,tensor:i1->tensor:i1", {0, 1}) ||
        !add("arith.cmpf|tensor:f32,tensor:f32->tensor:i1|predicate=ogt", {}) ||
        !add("arith.ori|tensor:i1,tensor:i1->tensor:i1", {2, 3}) ||
        !add("arith.select|tensor:i1,tensor:f32,tensor:f32->tensor:f32", {4}) ||
        !add("arith.select|tensor:i1,tensor:i32,tensor:i32->tensor:i32", {4}))
      return std::nullopt;
    result.results = {5, 6};
  } else {
    if (!add("arith.addf|tensor:f32,tensor:f32->tensor:f32", {}))
      return std::nullopt;
    result.results = {0};
  }
  for (int64_t n = lanes / 2; n > 0; n >>= 1) {
    XorStep step{n * stride};
    auto append = [&](llvm::StringRef mechanism) {
      auto found = profile.waveExchange.find(mechanism.str());
      if (found == profile.waveExchange.end()) {
        error = "missing wave reduction exchange component: " + mechanism.str();
        return false;
      }
      step.components.push_back({mechanism.str(), found->second});
      return true;
    };
    switch (step.mask) {
    case 1:
    case 2:
      if (!append("dpp")) return std::nullopt;
      break;
    case 4:
    case 8:
      if (!append("dpp") || !append("dpp")) return std::nullopt;
      break;
    case 16:
      if (!append("ds_swizzle")) return std::nullopt;
      break;
    case 32:
      // Utility::shuffleXor forms XOR lane address and byte shift.
      // Repeated tuple fields retain their independent source operations.
      if (!append("lane_alu") || !append("lane_alu") || !append("ds_bpermute"))
        return std::nullopt;
      break;
    default:
      error = "unproved xor lane reduction step";
      return std::nullopt;
    }
    result.xorSteps.push_back(std::move(step));
  }
  return result;
}

inline Object receipt(const Plan &plan, const Profile &profile, int64_t localSteps,
               int64_t rowPackets, int64_t lanes, int64_t stride) {
  Array operations, exchanges;
  for (const auto &component : plan.combine) {
    Array dependencies;
    for (auto dependency : component.dependencies)
      dependencies.push_back(int64_t(dependency));
    Object row{{"key", component.key}, {"pipeline", component.price.pipeline},
        {"latency_ns", component.price.latency}, {"rate_elements_per_ns_cu", component.price.rate},
        {"dependencies", std::move(dependencies)}};
    if (auto it = profile.semanticPriceProvenance.find(component.key);
        it != profile.semanticPriceProvenance.end()) {
      row["anchor_status"] = it->second.first;
      row["anchor_source"] = it->second.second;
    }
    operations.push_back(std::move(row));
  }
  for (const auto &step : plan.xorSteps) {
    Array stages;
    for (const auto &component : step.components) {
      Object row{{"mechanism", component.mechanism}, {"issue_ns", component.price.issue},
                 {"completion_ns", component.price.completion}};
      if (auto provenance = profile.waveExchangeProvenance.find(component.mechanism);
          provenance != profile.waveExchangeProvenance.end())
        row["anchor_source"] = provenance->second;
      stages.push_back(std::move(row));
    }
    exchanges.push_back(Object{{"xor", step.mask}, {"components_per_word", std::move(stages)}});
  }
  return Object{{"route", plan.tuple ? "argmax-f32-i32-warp-tuple" : "missing-f32-add-wave-service-components"},
      {"fields_per_group", plan.tuple ? 2 : 1}, {"lanes", lanes}, {"lane_stride", stride},
      {"fold_combines_per_packet", localSteps}, {"row_packets_per_physical_wave", rowPackets},
      {"combine_dag", std::move(operations)}, {"xor_steps", std::move(exchanges)},
      {"wave_exchange_profile_source", profile.exchangeSource},
      {"evidence", "assumption"}, {"lowering_source", "HCU ReduceOpToLLVM and shuffleXor"},
      {"component_transfer", "typed full-wave VALU prices and existing wave exchange prices"},
      {"fused_dpp_combiner_discount_used", false}, {"common_address_CSE_discount_used", false},
      {"target_candidate_timings_used", false}, {"deployment_eligible", false}};
}

} // namespace reduction_local

} // namespace layoutdp::scoring
