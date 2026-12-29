#ifndef TRITON_HCU_LAYOUT_TUNING_MMAC_REPLICA_FACTS_H
#define TRITON_HCU_LAYOUT_TUNING_MMAC_REPLICA_FACTS_H

#include "Analysis/MemoryAccess.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningTransport.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SHA256.h"
#include <set>

namespace layoutdp::mmac_replica {
using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = tt::gpu;
namespace json = llvm::json;

inline bool descriptor(Attribute encoding) {
  if (!encoding)
    return false;
  if (auto sliced = dyn_cast<ttg::SliceEncodingAttr>(encoding))
    return descriptor(sliced.getParent());
  if (auto operand = dyn_cast<ttg::DotOperandEncodingAttr>(encoding))
    return isa<ttg::AMDMfmaEncodingAttr>(operand.getParent());
  return isa<ttg::BlockedEncodingAttr, ttg::LinearEncodingAttr,
             ttg::AMDMfmaEncodingAttr>(encoding);
}

inline bool known(RankedTensorType tensor) {
  return tensor && tensor.hasStaticShape() && descriptor(tensor.getEncoding());
}

inline unsigned zeroWaveBits(const tt::LinearLayout &layout, StringAttr wave) {
  unsigned mask = 0;
  for (const auto &[bit, basis] :
       llvm::enumerate(layout.getBases().lookup(wave)))
    if (llvm::all_of(basis, [](int32_t coordinate) { return coordinate == 0; }))
      mask |= 1u << bit;
  return mask;
}

struct WaveSlots {
  unsigned waves, sameWaveMask, elementsPerLane;
};

inline std::optional<WaveSlots> slots(RankedTensorType tensor) {
  if (!known(tensor))
    return {};
  auto layout = ttg::toLinearLayout(tensor);
  auto *ctx = tensor.getContext();
  auto warp = StringAttr::get(ctx, "warp");
  auto reg = StringAttr::get(ctx, "register");
  if (!layout.hasInDim(warp) || !layout.hasInDim(reg))
    return {};
  return WaveSlots{
      unsigned(layout.getInDimSize(warp)), zeroWaveBits(layout, warp),
      unsigned(
          tt::actionRemoveBroadcastedRegs(layout).apply(layout).getInDimSize(
              reg))};
}

inline bool scalarReplicated(Value v, unsigned limit = 0) {
  if (limit > 12)
    return false;
  if (auto a = dyn_cast<BlockArgument>(v)) {
    auto *block = a.getOwner();
    auto function = dyn_cast_or_null<tt::FuncOp>(block->getParentOp());
    return function && !function.isPrivate() &&
           block == &function.getBody().front();
  }
  auto *op = v.getDefiningOp();
  if (!op)
    return false;
  auto name = op->getName().getStringRef();
  if (name == "tt.get_program_id" || name == "tt.get_num_programs" ||
      isa<arith::ConstantOp>(op))
    return true;
  return (name.starts_with("arith.") || name == "tt.addptr") &&
         llvm::all_of(op->getOperands(), [&](Value input) {
           return !isa<RankedTensorType>(input.getType()) &&
                  scalarReplicated(input, limit + 1);
         });
}

inline std::optional<json::Object> valuGeometry(Operation *op) {
  auto name = op->getName().getStringRef();
  if ((!name.starts_with("arith.") && !name.starts_with("math.") &&
       name != "tt.addptr") ||
      isa<arith::ConstantOp>(op) || op->getNumResults() != 1 ||
      !isMemoryEffectFree(op))
    return {};
  auto tensor = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!tensor)
    return {};
  auto result = slots(tensor);
  if (!result)
    return json::Object{{"operation", name}, {"available", false}};
  unsigned common = result->sameWaveMask;
  for (Value v : op->getOperands()) {
    auto input = dyn_cast<RankedTensorType>(v.getType());
    if (!input) {
      if (!scalarReplicated(v))
        common = 0;
      continue;
    }
    auto layout = slots(input);
    if (!layout || layout->waves != result->waves)
      common = 0;
    else
      common &= layout->sameWaveMask;
  }
  unsigned representative = result->waves >> llvm::popcount(common);
  return json::Object{{"available", true},
                      {"operation", name},
                      {"shape", json::Array(tensor.getShape())},
                      {"physical_waves", result->waves},
                      {"representative_waves", representative},
                      {"same_lane_register_wave_bits", common},
                      {"elements_per_lane", result->elementsPerLane},
                      {"physical_wave_register_service_groups",
                       uint64_t(result->waves) * result->elementsPerLane},
                      {"representative_wave_register_service_groups",
                       uint64_t(representative) * result->elementsPerLane}};
}

inline std::optional<json::Object> localTransport(RankedTensorType tensor,
                                                  ttg::MemDescType desc) {
  auto source = slots(tensor);
  if (!source || !isa<ttg::SharedMemorySpaceAttr>(desc.getMemorySpace()) ||
      !desc.getElementType().isIntOrFloat() ||
      desc.getElementType() != tensor.getElementType())
    return {};
  unsigned bits = desc.getElementType().getIntOrFloatBitWidth();
  if (!llvm::is_contained({8u, 16u, 32u, 64u}, bits))
    return {};
  auto encoding = desc.getEncoding();
  auto padded = dyn_cast<ttg::PaddedSharedEncodingAttr>(encoding);
  if (!padded &&
      !isa<ttg::SwizzledSharedEncodingAttr, ttg::SharedLinearEncodingAttr,
           ttg::AMDRotatingSharedEncodingAttr>(encoding))
    return {};
  auto *ctx = tensor.getContext();
  auto reg = StringAttr::get(ctx, "register");
  auto lane = StringAttr::get(ctx, "lane");
  auto warp = StringAttr::get(ctx, "warp");
  auto block = StringAttr::get(ctx, "block");
  auto offset = StringAttr::get(ctx, "offset");
  auto storage =
      padded ? padded.getLinearComponent() : ttg::toLinearLayout(desc);
  auto map = ttg::toLinearLayout(tensor).invertAndCompose(storage);
  if (!map.isTrivialOver({block}))
    return {};
  map = map.sublayout({reg, lane, warp}, {offset});
  map = tt::actionRemoveBroadcastedRegs(map).apply(map);
  std::optional<int> widthCap;
  if (padded)
    widthCap = padded.getMinInterval();
  auto [vector, ignored] = tt::largestVectorisation(ctx, map, bits, widthCap);
  unsigned registers = map.getInDimSize(reg), waves = map.getInDimSize(warp);
  if (!vector || registers % vector)
    return {};
  return json::Object{
      {"vector_elements_upper", vector},
      {"register_groups_per_wave", registers / vector},
      {"issued_wave_groups", uint64_t(waves) * (registers / vector)},
      {"issued_lane_bytes_before_merging",
       uint64_t(waves) * registers * map.getInDimSize(lane) * bits / 8},
      {"wave_free_address_bits", zeroWaveBits(map, warp)},
      {"descriptor_shape", json::Array(desc.getShape())}};
}

inline json::Object sourceChain(Value value) {
  json::Array chain;
  for (unsigned depth = 0; depth < 12; ++depth) {
    Operation *producer = value.getDefiningOp();
    if (!producer)
      return json::Object{{"chain", std::move(chain)},
                          {"terminal_kind", "block-argument-or-loop-carried"}};
    auto name = producer->getName().getStringRef();
    json::Object entry{{"operation", name}};
    if (auto load = dyn_cast<ttg::LocalLoadOp>(producer)) {
      if (auto storage =
              localTransport(load.getType(), load.getSrc().getType()))
        entry["explicit_local_read"] = std::move(*storage);
      chain.emplace_back(std::move(entry));
      return json::Object{{"chain", std::move(chain)},
                          {"terminal_kind", "explicit-local-load"}};
    }
    if (auto convert = dyn_cast<ttg::ConvertLayoutOp>(producer)) {
      auto from = convert.getSrc().getType(), to = convert.getType();
      if (known(from) && known(to)) {
        if (auto target = slots(to))
          entry["destination_waves"] = target->waves;
        auto exchange = layoutdp::describeOptimizedLayoutExchange(from, to);
        entry["route"] = mlir::cvtReordersRegisters(from, to)  ? "register"
                         : mlir::cvtNeedsWarpShuffle(from, to) ? "warp-shuffle"
                         : exchange.getBoolean("cross_wave_visibility_required")
                                 .value_or(false)
                             ? "cross-wave-lds"
                             : "unknown";
        entry["conditional_layout_exchange"] = std::move(exchange);
      }
    }
    chain.emplace_back(std::move(entry));
    if (!isa<ttg::ConvertLayoutOp, arith::TruncFOp, arith::ExtFOp, tt::FpToFpOp,
             tt::BitcastOp, tt::TransOp, tt::ReshapeOp>(producer) ||
        producer->getNumOperands() != 1)
      return json::Object{{"chain", std::move(chain)}, {"terminal_kind", name}};
    value = producer->getOperand(0);
  }
  return json::Object{{"chain", std::move(chain)},
                      {"terminal_kind", "bounded-SSA-depth"}};
}

inline Operation *enclosingLoop(Operation *op) {
  for (auto *ancestor = op->getParentOp(); ancestor;
       ancestor = ancestor->getParentOp())
    if (isa<scf::ForOp, scf::WhileOp>(ancestor))
      return ancestor;
  return nullptr;
}

inline unsigned loopDepth(Operation *op) {
  unsigned depth = 0;
  for (auto *ancestor = op->getParentOp(); ancestor;
       ancestor = ancestor->getParentOp())
    depth += isa<scf::ForOp, scf::WhileOp>(ancestor);
  return depth;
}

inline std::string normalized(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream out(text);
  module.print(out, OpPrintingFlags().assumeVerified());
  return text;
}
inline json::Object consumerPaths(tt::DotOp dot) {
  using Flow = std::pair<Value, unsigned>;
  SmallVector<Flow, 16> pending{{dot.getResult(), 0}};
  llvm::DenseSet<Flow> visited;
  std::set<std::string> terminals;
  bool complete = true;
  while (!pending.empty() && visited.size() < 256) {
    auto [value, state] = pending.pop_back_val();
    if (!visited.insert({value, state}).second)
      continue;
    for (Operation *user : value.getUsers()) {
      if (user->getBlock() != dot->getBlock()) {
        complete = false;
        continue;
      }
      if (auto mem = tt::HCU::describeMemoryAccess(user)) {
        if (mem->store && mem->payload == value) {
          StringRef path = state & 4   ? "convert-then-reduce"
                           : state & 8 ? "reduce-then-convert"
                           : state & 2 ? "reduce"
                           : state & 1 ? "convert"
                                       : "direct";
          terminals.insert(path.str());
        } else {
          complete = false;
        }
        continue;
      }
      unsigned next = state;
      if (isa<ttg::ConvertLayoutOp>(user)) {
        next |= 1;
        if (state & 2)
          next |= 8;
      } else if (auto reduce = dyn_cast<tt::ReduceOp>(user)) {
        next |= 2;
        if (state & 1)
          next |= 4;
        reduce->getRegion(0).walk([&](Operation *op) {
          complete &= isa<tt::ReduceReturnOp>(op) ||
                      (op->getName().getDialectNamespace() == "arith" &&
                       isMemoryEffectFree(op));
        });
      } else if (user->getNumRegions() || !isMemoryEffectFree(user) ||
                 (!isa<tt::TransOp, tt::ReshapeOp, tt::BitcastOp, tt::FpToFpOp>(
                      user) &&
                  user->getName().getDialectNamespace() != "arith" &&
                  user->getName().getDialectNamespace() != "math")) {
        complete = false;
        continue;
      }
      for (Value result : user->getResults())
        pending.push_back({result, next});
    }
  }
  json::Array paths;
  for (const auto &path : terminals)
    paths.emplace_back(path);
  return json::Object{
      {"complete", complete && pending.empty() && !terminals.empty()},
      {"store_payload_paths", std::move(paths)}};
}

inline json::Object inspect(ModuleOp module, bool registerPressure = true, bool liveSites = false,
                            llvm::StringRef executionContext = {}) {
  auto before = normalized(module);
  auto result = layoutdp::inspectEncodedMmac(module);
  json::Array operands, valu;
  llvm::DenseMap<Operation *, unsigned> siteIds;
  unsigned ordinal = 0;
  auto *dots = result.getArray("dots");
  if (dots && !dots->empty())
    module.walk<WalkOrder::PreOrder>([&](Operation *op) {
      unsigned site = ordinal++;
      siteIds.try_emplace(op, site);
      auto *loop = enclosingLoop(op);
      json::Value scope =
          loop ? json::Value(siteIds.lookup(loop)) : json::Value(nullptr);
      if (auto dot = dyn_cast<tt::DotOp>(op))
        operands.push_back(json::Object{{"operation", site},
                                        {"loop_depth", loopDepth(op)},
                                        {"loop_scope", scope},
                                        {"lhs", sourceChain(dot.getA())},
                                        {"rhs", sourceChain(dot.getB())},
                                        {"consumer", consumerPaths(dot)}});
      if (auto value = valuGeometry(op)) {
        (*value)["site"] = site;
        (*value)["loop_depth"] = loopDepth(op);
        (*value)["loop_scope"] = scope;
        valu.emplace_back(std::move(*value));
      }
    });
  result["operand_paths"] = std::move(operands);
  result["valu_replica_sites"] = std::move(valu);
  if (registerPressure && result.getBoolean("complete").value_or(false))
    result["encoded_register_pressure"] =
        layoutdp::analyzeEncodedRegisterResources(module, known, liveSites);
  if (!executionContext.empty() && dots && !dots->empty()) {
    LayoutExecutionContext context(module, executionContext);
    result["typed_dot_visits"] = layoutdp::typedDotVisitInventory(module, context, executionContext, result);
  }
  result["analytic_valu_only"] = true;
  result["backend_lowering_calls"] = 0;
  result["input_unchanged"] = before == normalized(module);
  result["input_sha256"] = llvm::toHex(
      llvm::SHA256::hash(llvm::arrayRefFromStringRef(before)), true);
  return result;
}
} // namespace layoutdp::mmac_replica

#endif
