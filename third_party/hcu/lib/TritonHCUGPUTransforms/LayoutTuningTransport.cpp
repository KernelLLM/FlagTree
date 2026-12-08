#include "TritonHCUGPUTransforms/LayoutTuningTransport.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "Analysis/HCUGPUAllocation.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include <array>
#include <cmath>
#include <map>

namespace layoutdp {
namespace {
using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

llvm::json::Array mapping(const tt::LinearLayout &layout) {
  llvm::json::Array result;
  for (const auto &[name, bases] : layout.getBases()) {
    llvm::json::Array columns;
    for (const auto &basis : bases) {
      llvm::json::Array vector;
      for (int32_t v : basis) vector.push_back(int64_t(v));
      columns.push_back(std::move(vector));
    }
    result.push_back(llvm::json::Object{{"dimension", name.getValue().str()},
        {"size", int64_t(layout.getInDimSize(name))}, {"bases", std::move(columns)}});
  }
  return result;
}
// Use the same logical bank phases as the event scorer. Enumerate all
// physical waves and register-vector starts because padding is non-linear.
std::optional<int64_t> paddedBankRounds(const tt::LinearLayout &relative,
                                        unsigned vector, unsigned bytes,
                                        unsigned stride, unsigned padding) {
  auto *ctx = relative.getInDimNames().begin()->getContext();
  auto reg = StringAttr::get(ctx, "register");
  auto lane = StringAttr::get(ctx, "lane");
  auto warp = StringAttr::get(ctx, "warp");
  auto offset = StringAttr::get(ctx, "offset");
  auto offsets = relative.sublayout({reg, lane, warp}, {offset});
  int64_t regs = offsets.getInDimSize(reg);
  int64_t lanes = offsets.getInDimSize(lane);
  int64_t waves = offsets.getInDimSize(warp);
  constexpr int64_t banks = 32, wordBytes = 4;
  auto lanesPerPhase = banks / std::max<int64_t>(1, vector * bytes / wordBytes);
  if (!stride || !lanesPerPhase || regs % vector || regs * lanes * waves > (1 << 20))
    return std::nullopt;
  int64_t rounds = 1;
  for (int64_t w = 0; w < waves; ++w) {
    for (int64_t r = 0; r < regs; r += vector) {
      for (int64_t first = 0; first < lanes; first += lanesPerPhase) {
        std::array<llvm::SmallVector<int64_t, 4>, banks> words;
        for (int64_t l = first; l < std::min(lanes, first + lanesPerPhase); ++l) {
          auto i = offsets.apply({{reg, int32_t(r)}, {lane, int32_t(l)},
                                  {warp, int32_t(w)}}).front().second;
          auto start = (i + (i / stride) * padding) * bytes;
          for (int64_t word = start / wordBytes;
               word <= (start + vector * bytes - 1) / wordBytes; ++word) {
            auto &bank = words[word % banks];
            if (!llvm::is_contained(bank, word)) {
              bank.push_back(word);
              rounds = std::max<int64_t>(rounds, bank.size());
            }
          }
        }
      }
    }
  }
  return rounds;
}

std::string printed(Type type) {
  std::string result; llvm::raw_string_ostream os(result); os << type; return result;
}

// Identify blocks and structured regions independently of layout-only ops.
std::string controlRegion(Operation *op) {
  auto *block = op->getBlock();
  auto *region = block->getParent();
  auto *parent = region->getParentOp();
  unsigned blockNumber = std::distance(region->begin(), block->getIterator());
  auto local = std::to_string(region->getRegionNumber()) + "." +
               std::to_string(blockNumber);
  if (auto fn = dyn_cast<tt::FuncOp>(parent))
    return fn.getSymName().str() + "/" + local;
  unsigned regionOps = 0;
  for (auto &sibling : *parent->getBlock()) {
    if (&sibling == parent) break;
    if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(sibling)) ++regionOps;
  }
  return controlRegion(parent) + "/" + parent->getName().getStringRef().str() +
         "." + std::to_string(regionOps) + "/" + local;
}

// Compare unknown scalar bounds symbolically, without reading tensor data.
// Keep expressions bounded; merging block arguments or unsupported effects
// are left unresolved and cannot certify a common execution count.
std::optional<llvm::json::Value> scalarControl(Value root, unsigned depth,
                                                unsigned &budget) {
  if (!root || depth > 20 || !budget) return std::nullopt;
  --budget;
  auto kind = root.getType();
  if (!kind.isIntOrIndex() && !isa<tt::PointerType>(kind))
    return std::nullopt;
  if (auto arg = dyn_cast<BlockArgument>(root)) {
    auto *block = arg.getOwner();
    auto fn = dyn_cast<tt::FuncOp>(block->getParentOp());
    if (fn && &fn.getBody().front() == block)
      return llvm::json::Array{"argument", arg.getArgNumber(), printed(kind)};
    if (auto loop = dyn_cast<scf::ForOp>(block->getParentOp()))
      if (arg == loop.getInductionVar())
        return llvm::json::Array{"induction", controlRegion(block->getTerminator()),
                                printed(kind)};
    return std::nullopt;
  }
  auto *def = root.getDefiningOp();
  auto name = def->getName().getStringRef();
  if (auto load = dyn_cast<tt::LoadOp>(def)) {
    if (load.getIsVolatile() || load.getMask() || !kind.isIntOrIndex())
      return std::nullopt;
  } else if (!name.starts_with("arith.") && name != "tt.get_program_id" &&
             name != "tt.get_num_programs" && name != "tt.addptr") {
    return std::nullopt;
  }
  llvm::json::Array attributes, args;
  for (const auto &attr : def->getAttrs()) {
    std::string value;
    llvm::raw_string_ostream os(value);
    os << attr.getValue();
    os.flush();
    attributes.push_back(llvm::json::Array{attr.getName().strref(), value});
  }
  for (auto arg : def->getOperands()) {
    auto value = scalarControl(arg, depth + 1, budget);
    if (!value) return std::nullopt;
    args.push_back(std::move(*value));
  }
  return llvm::json::Array{name, printed(kind), std::move(attributes), std::move(args)};
}

llvm::json::Object scopedMatrixAndControl(ModuleOp module,
                                             const LayoutExecutionContext &context) {
  auto matrix = inspectEncodedMmac(module);
  auto *dots = matrix.getArray("dots");
  llvm::DenseMap<unsigned, llvm::json::Object *> byOperation;
  if (dots)
    for (auto &dot : *dots) {
      auto *row = dot.getAsObject();
      byOperation[*row->getInteger("operation")] = row;
    }
  llvm::json::Array controls, cfg;
  unsigned id = 0;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    auto *dot = byOperation.lookup(id++);
    if (dot) {
      (*dot)["control_region"] = controlRegion(op);
      (*dot)["frequency"] = layoutTransportFrequency(op, context);
    }
    auto forLoop = dyn_cast<scf::ForOp>(op);
    auto regionIf = dyn_cast<scf::IfOp>(op);
    auto cfgIf = dyn_cast<cf::CondBranchOp>(op);
    if (!forLoop && !regionIf && !cfgIf && !isa<scf::WhileOp, cf::BranchOp>(op))
      return;
    llvm::SmallVector<Value, 3> inputs;
    if (forLoop)
      inputs = {forLoop.getLowerBound(), forLoop.getUpperBound(), forLoop.getStep()};
    if (regionIf) inputs.push_back(regionIf.getCondition());
    if (cfgIf) inputs.push_back(cfgIf.getCondition());
    unsigned budget = 2048;
    llvm::json::Array expressions, successors;
    bool complete = !isa<scf::WhileOp>(op);
    for (auto value : inputs) {
      auto expression = scalarControl(value, 0, budget);
      complete &= bool(expression);
      expressions.push_back(expression ? std::move(*expression) : llvm::json::Value(nullptr));
    }
    for (auto *succ : op->getSuccessors())
      successors.push_back(std::distance(succ->getParent()->begin(), succ->getIterator()));
    llvm::json::Object entry{
        {"kind", op->getName().getStringRef()}, {"region", controlRegion(op)},
        {"scalar_expression_available", complete}, {"expressions", std::move(expressions)},
        {"successors", std::move(successors)}};
    if (forLoop)
      if (auto trips = context.trips(forLoop)) entry["exact_trips"] = *trips;
    if (regionIf || cfgIf)
      if (auto condition = context.integer(inputs.front()))
        entry["exact_condition"] = !condition->isZero();
    (cfgIf || isa<cf::BranchOp>(op) ? cfg : controls).push_back(std::move(entry));
  });
  return llvm::json::Object{{"matrix", std::move(matrix)},
      {"structured_control", std::move(controls)}, {"cfg", std::move(cfg)}};
}

} // namespace

llvm::json::Object layoutTransportFrequency(
    mlir::Operation *op, const LayoutExecutionContext &context) {
  llvm::json::Array knownTrips;
  int64_t unresolvedLoops = 0, unresolvedBranches = 0;
  for (auto *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
      if (auto trips = context.trips(loop))
        knownTrips.push_back(*trips);
      else
        ++unresolvedLoops;
    } else if (mlir::isa<mlir::scf::WhileOp>(parent)) {
      ++unresolvedLoops;
    } else if (auto cond = mlir::dyn_cast<mlir::scf::IfOp>(parent)) {
      if (!context.integer(cond.getCondition()))
        ++unresolvedBranches;
    }
  }
  return llvm::json::Object{{"control_region", controlRegion(op)},
      {"known_loop_trips", std::move(knownTrips)},
      {"unknown_loop_depth", unresolvedLoops},
      {"unknown_branch_depth", unresolvedBranches}};
}

llvm::json::Object addLayoutConversionTransport(
    mlir::ModuleOp module, llvm::json::Object explicitTransport,
    llvm::StringRef executionContext) {
  LayoutExecutionContext context(module, executionContext);
  llvm::json::Array operations, issues, routes;
  std::map<std::string, double> totals;
  for (const char *side : {"read", "write"})
    for (const char *unit : {"vector_groups", "word_work"})
      totals[std::string("transport_shared_") + side + "_" + unit] = 0;
  if (auto *rows = explicitTransport.getArray("operations"))
    for (auto &row : *rows) {
      if (auto *object = row.getAsObject()) (*object)["transport_kind"] = "explicit-local";
      operations.push_back(std::move(row));
    }
  if (auto *errors = explicitTransport.getArray("issues"))
    for (auto &error : *errors) issues.push_back(std::move(error));
  if (!explicitTransport.getBoolean("available").value_or(false) && issues.empty())
    issues.push_back("explicit local transfer facts unavailable");
  if (auto *values = explicitTransport.getObject("values")) {
    for (auto &[name, total] : totals) {
      auto v = values->getNumber(name);
      if (!v || !std::isfinite(*v) || *v < 0) {
        if (issues.empty()) issues.push_back("invalid explicit local transfer total");
      } else total = *v;
    }
  } else issues.push_back("missing explicit local transfer totals");
  llvm::json::Object explicitValues;
  if (auto *values = explicitTransport.getObject("values"))
    explicitValues = std::move(*values);
  if (!context.valid() && issues.empty()) issues.push_back(context.failure());
  unsigned ordinal = 0, ldsConversions = 0, zeroLdsConversions = 0;
  module.walk<WalkOrder::PreOrder>([&](Operation *operation) {
    unsigned id = ordinal++;
    auto op = dyn_cast<ttg::ConvertLayoutOp>(operation);
    if (!op) return;
    auto src = op.getSrc().getType(), dst = op.getType();
    auto *ctx = op.getContext();
    auto reg = StringAttr::get(ctx, "register"), lane = StringAttr::get(ctx, "lane"),
         warp = StringAttr::get(ctx, "warp"), block = StringAttr::get(ctx, "block"),
         reps = StringAttr::get(ctx, "reps"), offset = StringAttr::get(ctx, "offset"),
         iteration = StringAttr::get(ctx, "iteration");
    llvm::json::Object route{{"operation", int64_t(id)}, {"source_type", printed(src)},
        {"destination_type", printed(dst)}, {"available", false}};
    auto reject = [&](const char *reason) {
      route["reason"] = reason; issues.push_back(reason); routes.push_back(std::move(route));
    };
    auto conversion = mlir::minimalCvtLayout(src, dst);
    if (llvm::is_contained(conversion.getInDimNames(), block)) {
      reject("cross-CTA implicit shared conversion unsupported"); return;
    }
    route["frequency"] = layoutTransportFrequency(operation, context);
    Type element = src.getElementType();
    bool pointer = isa<tt::PointerType>(element);
    unsigned payloadBits = pointer ? 64 : element.isIntOrFloat()
                                                ? element.getIntOrFloatBitWidth() : 0;
    if (!mlir::cvtNeedsSharedMemory(src, dst)) {
      ++zeroLdsConversions;
      route["available"] = true;
      route["requires_lds"] = false;
      route["route"] = "register-only-or-identity";
      if (!mlir::cvtReordersRegisters(src, dst)) {
        route["route"] = "warp-shuffle";
        if (llvm::is_contained({1u, 8u, 16u, 32u, 64u}, payloadBits)) {
          auto factors = mlir::getWarpLayoutConvertDecomposition(src, dst, payloadBits);
          auto words = (factors.pReg.getInDimSize(reg) >> factors.nPack) *
                       std::max(1u, payloadBits / 32);
          llvm::json::Array mixed;
          for (const auto &entry : factors.mixedTranspositions) {
            mixed.push_back(llvm::json::Object{
                {"register_bit", entry.transposition.first},
                {"lane_bit", entry.transposition.second},
                {"plain", entry.topPreSel == 0x3210 && entry.topPostSel == 0x3210 &&
                              entry.botPreSel == 0x7654 && entry.botPostSel == 0x7654}});
          }
          route["wave_geometry"] = llvm::json::Object{
              {"packed_words_per_wave", int64_t(words)},
              {"physical_waves", int64_t(ttg::toLinearLayout(src).getInDimSize(warp))},
              {"packed", factors.nPack != 0}, {"payload_bits", int64_t(payloadBits)},
              {"lane_permutation", !tt::squareSublayoutIsIdentity(factors.pLane, lane)},
              {"mixed_transpositions", std::move(mixed)}};
        }
      }
      routes.push_back(std::move(route)); return;
    }
    ++ldsConversions;
    if (!payloadBits) {
      reject("unsupported implicit shared payload type"); return;
    }
    unsigned storageBits = std::max(8u, payloadBits);
    if (storageBits != 8 && storageBits != 16 && storageBits != 32 && storageBits != 64) {
      reject("implicit shared storage outside 8/16/32/64-bit contract"); return;
    }
    auto srcLayout = ttg::toLinearLayout(src), dstLayout = ttg::toLinearLayout(dst);
    auto within = [&](const tt::LinearLayout &ll) {
      return ll.sublayout({reg, lane, warp}, llvm::to_vector(ll.getOutDimNames()));
    };
    bool padded = op->hasAttr(tt::HCU::AttrSharedMemPadded);
    auto s = padded ? ttg::getLayoutWithinBlock(srcLayout) :
                     tt::actionRemoveBroadcastedRegs(within(srcLayout)).apply(within(srcLayout));
    auto d = padded ? ttg::getLayoutWithinBlock(dstLayout) :
                     tt::actionRemoveBroadcastedRegs(within(dstLayout)).apply(within(dstLayout));
    double weight = layoutExecutionWeight(op, &context);
    if (!std::isfinite(weight) || weight < 0) {
      reject("invalid implicit shared execution multiplicity"); return;
    }
    bool sidesAvailable = true;
    bool ctaRelease = padded || !mlir::isCvtWarpSync(s, d);
    auto geometry = padded ? llvm::json::Object{} : describeOptimizedLayoutExchange(src, dst);
    auto record = [&](bool read, const tt::LinearLayout &relative, unsigned vector,
                      unsigned repetitions, unsigned elementsPerRepetition,
                      unsigned originalElements, unsigned stride = 0,
                      unsigned padding = 0, int64_t bankRounds = 0) {
      if (!vector || !repetitions || !elementsPerRepetition || elementsPerRepetition % vector) {
        sidesAvailable = false; issues.push_back("invalid implicit shared vector/repetition grouping"); return;
      }
      uint64_t elements = uint64_t(elementsPerRepetition) * repetitions;
      double groups = double(elements) / vector;
      double words = double(elements) * storageBits / 32;
      llvm::json::Array outputs;
      for (auto name : relative.getOutDimNames()) outputs.push_back(name.getValue().str());
      llvm::json::Object row{{"operation", int64_t(id)}, {"operation_name", "ttg.convert_layout"},
          {"transport_kind", "implicit-layout-conversion"}, {"available", true}, {"read", read},
          {"strategy", padded ? "padded" : "swizzled"}, {"payload_bits", int64_t(payloadBits)},
          {"storage_bits", int64_t(storageBits)}, {"pointer_payload", pointer},
          {"original_register_elements", int64_t(originalElements)},
          {"broadcast_registers_removed", !padded}, {"register_elements_per_repetition", int64_t(elementsPerRepetition)},
          {"repetitions", int64_t(repetitions)}, {"transferred_register_elements", int64_t(elements)},
          {"vector_elements", int64_t(vector)}, {"vector_bits", int64_t(vector * storageBits)},
          {"vector_groups", groups}, {"word_work", words}, {"execution_weight", weight},
          {"relative_mapping", mapping(relative)}, {"relative_outputs", std::move(outputs)},
          {"exact_instruction_count", false}};
      row["frequency"] = layoutTransportFrequency(operation, context);
      row["physical_waves"] = int64_t(relative.getInDimSize(warp));
      row["physical_dependency_group"] = int64_t(id);
      row["physical_dependency_mode"] = ctaRelease ? "cta-write-before-read" : "wave-write-before-read";
      if (auto crossWave = geometry.getBoolean("cross_wave_visibility_required")) {
        row["dependency_group"] = int64_t(id);
        row["dependency_mode"] = *crossWave ? "cta-write-before-read" : "wave-write-before-read";
      }
      if (padded) {
        if (auto rounds = paddedBankRounds(relative, vector, storageBits / 8, stride, padding))
          row["physical_logical_bank_rounds"] = *rounds;
        auto dynamicOffsets = relative.sublayout({lane, warp}, {offset});
        row["dynamic_padding_address"] = padding && llvm::any_of(
            dynamicOffsets.getBases(), [&](const auto &entry) {
              return llvm::any_of(entry.second, [&](const auto &basis) {
                return basis.front() >= stride;
              });
            });
      }
      if (bankRounds > 0)
        row["physical_logical_bank_rounds"] = bankRounds;
      if (geometry.getBoolean("available").value_or(false) &&
          geometry.getInteger("repetitions") == repetitions) {
        if (const auto *side = geometry.getObject(read ? "read" : "write")) {
          if (side->getInteger("lane_bytes") == vector * storageBits / 8 &&
              side->getInteger("packets_per_wave") == elementsPerRepetition / vector) {
            if (auto rounds = side->getInteger("logical_bank_rounds"); rounds && *rounds > 0)
              row["logical_bank_rounds"] = *rounds;
          }
        }
      }
      std::string prefix = read ? "transport_shared_read_" : "transport_shared_write_";
      totals[prefix + "vector_groups"] += weight * groups;
      totals[prefix + "word_work"] += weight * words;
      operations.push_back(std::move(row));
    };
    unsigned repetitions = 0;
    if (padded) {
      auto config = tt::HCU::getScratchConfigForCvt(src, dst);
      if (config.repShape.empty() || !config.inVec || !config.outVec) {
        reject("missing padded implicit scratch configuration"); return;
      }
      auto shape = ttg::getShapePerCTA(src.getEncoding(), dst.getShape());
      SmallVector<unsigned> ctaShape(shape.begin(), shape.end());
      auto shared = ttg::chooseShemLayoutForRegToRegConversion(ctx, ctaShape, config.repShape, config.order);
      unsigned count = shared.getInDimSize(iteration);
      repetitions = count;
      unsigned stride = config.repShape[config.order[0]];
      unsigned padding = config.paddedRepShape[config.order[0]] - stride;
      auto side = [&](bool read, const tt::LinearLayout &ll, unsigned vector) {
        auto relative = ll.invertAndCompose(shared);
        if (!relative.sublayoutIsZero({lane, warp, block}, {iteration}) ||
            !count || relative.getInDimSize(reg) % count) {
          sidesAvailable = false; issues.push_back("padded implicit iteration is not register-owned"); return;
        }
        record(read, relative, vector, count, relative.getInDimSize(reg) / count,
               read ? dstLayout.getInDimSize(reg) : srcLayout.getInDimSize(reg), stride, padding);
      };
      side(false, s, config.inVec); side(true, d, config.outVec);
    } else {
      auto shared = ttg::optimalSwizzlingLdSt(s, d, storageBits);
      auto [readConflicts, writeConflicts] = ttg::bankConflictsLdSt(s, d, shared, storageBits);
      unsigned count = shared.getInDimSize(reps);
      repetitions = count;
      auto repetition = tt::LinearLayout::identity1D(count, reg, reps);
      auto side = [&](bool read, const tt::LinearLayout &ll) {
        auto total = ll.invertAndCompose(shared);
        auto permutation = tt::regPermForDivide(total, repetition, false);
        if (!permutation) {
          sidesAvailable = false; issues.push_back("implicit repetition permutation unavailable"); return;
        }
        auto divided = divideRight(permutation->apply(total), repetition);
        if (!divided) {
          sidesAvailable = false; issues.push_back("implicit repetition division unavailable"); return;
        }
        auto relative = divided->reshapeOuts({{offset, divided->getTotalOutDimSize()}});
        auto [vector, vectorPermutation] = tt::largestVectorisation(ctx, relative, storageBits, std::nullopt);
        record(read, relative, vector, count, relative.getInDimSize(reg),
               read ? dstLayout.getInDimSize(reg) : srcLayout.getInDimSize(reg),
               0, 0, 1 + (read ? readConflicts : writeConflicts));
      };
      side(false, s); side(true, d);
    }
    route["available"] = sidesAvailable; route["requires_lds"] = true;
    route["scratch_bytes"] = int64_t(tt::HCU::getConvertLayoutScratchInBytes(src, dst, padded));
    route["repetitions"] = int64_t(repetitions);
    route["cta_barriers"] = ctaRelease ? int64_t(2) * repetitions - 1 : 0;
    route["route"] = "lds"; route["strategy"] = padded ? "padded" : "swizzled";
    routes.push_back(std::move(route));
  });
  llvm::json::Object values;
  if (issues.empty()) for (const auto &[name, value] : totals) values[name] = value;
  return llvm::json::Object{{"schema", "bounded-shared-transport-closure"},
      {"scoped_work", scopedMatrixAndControl(module, context)},
      {"coverage", "explicit-local-and-layout-conversion"}, {"available", issues.empty()},
      {"issues", std::move(issues)}, {"values", std::move(values)},
      {"operations", std::move(operations)}, {"conversion_routes", std::move(routes)},
      {"explicit_values", std::move(explicitValues)}, {"lds_conversions", int64_t(ldsConversions)},
      {"zero_lds_conversions", int64_t(zeroLdsConversions)}, {"analysis_clone_only", true},
      {"exact_instruction_count", false},
      {"units", "per-lane native transfer-template vector groups and 32-bit word equivalents, weighted by context/static loop multiplicity; no CTA/lane multiplier"},
      {"scope_exclusions", "reduce/scan/gather/atomic internal LDS remain in their existing feature families; not included a second time"},
      {"lowering_boundary", "after selected OptimizeLDSUsage; before LLVM target splitting, folding or instruction selection; not issued ISA counts"},
      {"pipeline", "shared-prefix+cleanup+opt-dot+RLC+reduce-data-duplication+optimize-LDS"}};
}
} // namespace layoutdp
