#ifndef TRITON_HCU_LAYOUT_TUNING_SEMANTIC_LOCAL_PRICING_H
#define TRITON_HCU_LAYOUT_TUNING_SEMANTIC_LOCAL_PRICING_H

#include <cmath>
#include <optional>
#include <string>
#include <string_view>

namespace layoutdp::semantic_local {

inline constexpr char mode[] = "gfx936-wave64-v1";

struct Rule {
  std::string anchor;
  std::string pipeline;
  std::string description;
  int latencyFactor;
  int issueFactor;
  bool allowAssumedAnchor = false;
  bool independentWords = false;
};

struct Context {
  bool localTensor = false;
  bool scalarALUOperands = false;
  bool scalarVectorIntegerOperands = false;
  bool predicateOperands = false;
  bool scalarVectorSource = false;
  bool scalarPointerSelect = false;
  bool scalarPointerAdd = false;
  int waves = 0;
};

inline bool supportedWaves(int waves) {
  return waves == 1 || waves == 2 || waves == 4 || waves == 8;
}

// The operation, result and input types are part of the key. A decorated
// native key (a compound operation, region, or an immediate-specific
// lowering) must never borrow the ordinary pointwise tariff.
inline std::optional<Rule> ruleFor(std::string_view key, const Context &ctx) {
  if (!supportedWaves(ctx.waves))
    return std::nullopt;

  if (key == "arith.subi|scalar:i64,scalar:i64->scalar:i64" &&
      ctx.scalarALUOperands)
    return Rule{"arith.addi|scalar:i64,scalar:i64->scalar:i64", "scalar_alu",
                "two-word scalar add/sub carry chain", 1, 1};

  if (key == "arith.subi|scalar:i64,scalar:i64->scalar:i64" &&
      ctx.scalarVectorIntegerOperands)
    return Rule{"arith.subi|tensor:i32,tensor:i32->tensor:i32", "valu",
                "two-word vector subtraction of a uniform VGPR value", 2, 2};

  if (key == "arith.andi|scalar:i1,scalar:i1->scalar:i1" &&
      ctx.predicateOperands)
    return Rule{"arith.andi|scalar:i1,scalar:i1->scalar:i1|operands=wave64_sgpr_masks|consumer=masked_i64_row_index|waves=" +
                    std::to_string(ctx.waves),
                "scalar_alu", "one scalar predicate-mask AND per physical wave", 1, 1};

  if (key == "arith.extf|scalar:bf16->scalar:f32" && ctx.scalarVectorSource)
    return Rule{"arith.extf|scalar:bf16->scalar:f32|plain_load", "valu",
                "scalar BF16 widening of a value already in a vector register", 1, 1};

  if (key == "math.fma|scalar:f32,scalar:f32,scalar:f32->scalar:f32")
    return Rule{"math.fma|tensor:f32,tensor:f32,tensor:f32->tensor:f32", "valu",
                "one vector F32 FMA for the uniform value in each physical wave", 1, 1};

  if (ctx.scalarPointerSelect && key.find("arith.select|scalar:i1,scalar:!") == 0)
    return Rule{"arith.select|scalar:i1,scalar:i32,scalar:i32->scalar:i32", "scalar_alu",
                "two scalar word choices for a 64-bit pointer with shared predicate", 1, 2, false, true};

  if (ctx.scalarPointerAdd &&
      (key == "tt.addptr|scalar:!tt.ptr<i32>,scalar:i64->scalar:!tt.ptr<i32>" ||
       key == "tt.addptr|scalar:!tt.ptr<i64>,scalar:i64->scalar:!tt.ptr<i64>"))
    return Rule{"tt.addptr|scalar:!tt.ptr<bf16>,scalar:i64->scalar:!tt.ptr<bf16>",
                "scalar_alu", "global pointer GEP, scalar I64 index and power-of-two byte scaling",
                1, 1};

  if (!ctx.localTensor)
    return std::nullopt;
  if (key == "arith.minui|tensor:i32,tensor:i32->tensor:i32")
    return Rule{"arith.minsi|tensor:i32,tensor:i32->tensor:i32",
                "valu", "one native dword unsigned min in the same issue class as signed min",
                1, 1};

  if (key == "arith.subi|tensor:i64,tensor:i64->tensor:i64")
    return Rule{"arith.subi|tensor:i32,tensor:i32->tensor:i32", "valu",
                "two-word vector subtraction including borrow dependency", 2, 2};
  if (key == "arith.andi|tensor:i16,tensor:i16->tensor:i16")
    return Rule{"arith.andi|tensor:i32,tensor:i32->tensor:i32", "valu",
                "one dword bitwise operation for an unpacked I16 value", 1, 1};
  if (key == "arith.xori|tensor:i1,tensor:i1->tensor:i1" && ctx.predicateOperands)
    return Rule{"arith.andi|scalar:i1,scalar:i1->scalar:i1|operands=wave64_sgpr_masks|consumer=masked_i64_row_index|waves=" +
                    std::to_string(ctx.waves),
                "scalar_alu", "one scalar XOR of a pair of Wave64 lane-predicate masks", 1, 1};
  if (key == "arith.select|tensor:i1,tensor:i64,tensor:i64->tensor:i64")
    return Rule{"arith.select|tensor:i1,tensor:i32,tensor:i32->tensor:i32", "valu",
                "two dword lane selects with the same precomputed predicate", 1, 2, false, true};
  if (key == "math.rsqrt|tensor:f32->tensor:f32")
    return Rule{"math.rsqrt|scalar:f32->scalar:f32", "sfu",
                "same FP32 rsqrt lowering for uniform and lane-varying VGPR values", 1, 1, true};
  if (key == "arith.truncf|tensor:f32->tensor:f16")
    return Rule{"arith.extf|tensor:f16->tensor:f32", "valu",
                "unpacked FP16 conversion-class issue estimate", 1, 1, true};
  if (key == "arith.fptoui|tensor:f32->tensor:i32")
    return Rule{"arith.fptosi|tensor:f32->tensor:i8", "valu",
                "native F32 to integer conversion-class issue estimate", 1, 1};
  if (key == "tt.addptr|tensor:!tt.ptr<i16>,tensor:i64->tensor:!tt.ptr<i16>")
    return Rule{"tt.addptr|tensor:!tt.ptr<bf16>,tensor:i64->tensor:!tt.ptr<bf16>", "valu",
                "same 16-bit element byte scaling and 64-bit pointer addition", 1, 1, true};
  return std::nullopt;
}

struct Terms {
  double latency;
  double rate;
  double interval;
};

inline std::optional<Terms> evaluate(const Rule &rule, double anchorLatency,
    double anchorRate, std::string_view anchorPipeline, std::string_view anchorStatus,
    std::string_view anchorSource, int partitions) {
  if (anchorPipeline != rule.pipeline ||
      (anchorStatus != "measured" &&
       !(anchorStatus == "assumption" && rule.allowAssumedAnchor)) ||
      anchorSource.empty() || !std::isfinite(anchorLatency) || anchorLatency <= 0 ||
      !std::isfinite(anchorRate) || anchorRate <= 0 ||
      rule.latencyFactor <= 0 || rule.issueFactor <= 0 ||
      partitions < 1 || partitions > 16 || (partitions & (partitions - 1)))
    return std::nullopt;
  const double anchorInterval = 64. * partitions / anchorRate;
  const double latency = anchorLatency * rule.latencyFactor +
      (rule.independentWords ? (rule.issueFactor - 1) * anchorInterval : 0.);
  const double rate = anchorRate / rule.issueFactor;
  const double interval = 64. * partitions / rate;
  if (!std::isfinite(latency) || latency <= 0 || !std::isfinite(rate) || rate <= 0 ||
      !std::isfinite(interval) || interval <= 0)
    return std::nullopt;
  return Terms{latency, rate, interval};
}

} // namespace layoutdp::semantic_local

#endif
