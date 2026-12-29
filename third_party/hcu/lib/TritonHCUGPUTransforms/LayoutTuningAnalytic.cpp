#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include <map>
#include <set>
#include <vector>

namespace layoutdp {
namespace {
template <typename T> std::string printed(T value) {
  std::string text;
  llvm::raw_string_ostream os(text);
  value.print(os);
  return text;
}
}

bool hasEarlyDistributedOwnership(mlir::RankedTensorType type) {
  namespace ttg = mlir::triton::gpu;
  if (!type || !type.hasStaticShape())
    return false;
  auto root = type.getEncoding();
  while (auto slice = mlir::dyn_cast_or_null<ttg::SliceEncodingAttr>(root))
    root = slice.getParent();
  return mlir::isa_and_nonnull<ttg::BlockedEncodingAttr, ttg::LinearEncodingAttr>(root);
}

llvm::json::Object analyzeEarlyLayout(mlir::ModuleOp module,
                                     llvm::StringRef executionContext,
                                     llvm::StringRef declaredStage,
                                     uint64_t ownershipPointBudget,
                                     unsigned segmentBytes, unsigned maxLaneAccessBytes,
                                     llvm::StringRef scenarioJSON, bool exportOwnershipSlots,
                                     const EarlyMemoryVectorCaps *vectorCaps,
                                     bool scalarMemory, bool symbolicLoads,
                                     UniformLoadGuard guard,
                                     bool inputAlreadyVerified,
                                     bool validUniformBufferTranslation,
                                     const BufferRowActivity *rowActivity,
                                     const BufferPredicateActivity *predicateActivity) {
  return analyzeEarlyLayoutWithOptions(module, executionContext, declaredStage,
      ownershipPointBudget, segmentBytes, maxLaneAccessBytes, scenarioJSON,
      exportOwnershipSlots, vectorCaps, scalarMemory, symbolicLoads, guard,
      inputAlreadyVerified, validUniformBufferTranslation, rowActivity,
      predicateActivity, false);
}

llvm::json::Object analyzeEarlyLayoutWithOptions(mlir::ModuleOp module,
                                     llvm::StringRef executionContext,
                                     llvm::StringRef declaredStage,
                                     uint64_t ownershipPointBudget,
                                     unsigned segmentBytes, unsigned maxLaneAccessBytes,
                                     llvm::StringRef scenarioJSON, bool exportOwnershipSlots,
                                     const EarlyMemoryVectorCaps *vectorCaps,
                                     bool scalarMemory, bool symbolicLoads,
                                     UniformLoadGuard guard,
                                     bool inputAlreadyVerified,
                                     bool validUniformBufferTranslation,
                                     const BufferRowActivity *rowActivity,
                                     const BufferPredicateActivity *predicateActivity, bool literalTrueScalarMask) {
  namespace ttg = mlir::triton::gpu;
  llvm::json::Object report{
      {"schema", "early-layout-plan-v1"}, {"pipeline_stage", declaredStage},
      {"read_only", true}, {"passes_executed", 0}, {"score_available", false},
      {"available", false}, {"ownership_complete", true},
      {"ownership_point_budget", int64_t(ownershipPointBudget)}};
  auto fail = [&](llvm::StringRef reason) {
    report["failure"] = reason.str();
    return std::move(report);
  };
  if (declaredStage != layoutTuningStage)
    return fail("early analysis stage contract mismatch");
  if (!ownershipPointBudget || ownershipPointBudget > 1048576)
    return fail("ownership budget must be in [1,1048576]");
  if (!inputAlreadyVerified && mlir::failed(mlir::verify(module)))
    return fail("invalid input module");
  LayoutExecutionContext context(module, executionContext);
  if (!context.valid()) return fail(context.failure());
  std::string input;
  llvm::raw_string_ostream inputStream(input);
  module.print(inputStream, mlir::OpPrintingFlags().assumeVerified());
  llvm::SHA256 hash;
  hash.update(input);
  report["input_sha256"] = llvm::toHex(hash.final(), true);
  report["execution_context"] = context.scaleFacts(module);
  llvm::SHA256 contextHash;
  contextHash.update(executionContext);
  report["execution_context_sha256"] = llvm::toHex(contextHash.final(), true);
  if (auto warps = module->getAttrOfType<mlir::IntegerAttr>("ttg.num-warps"))
    report["num_warps"] = warps.getInt();
  if (auto wave = module->getAttrOfType<mlir::IntegerAttr>("ttg.threads-per-warp"))
    report["wave_size"] = wave.getInt();
  if (auto target = module->getAttrOfType<mlir::StringAttr>("ttg.target"))
    report["target"] = target.getValue().str();

  llvm::DenseMap<mlir::Value, unsigned> valueIds;
  llvm::DenseMap<mlir::Operation *, unsigned> operationIds;
  llvm::DenseMap<mlir::Block *, unsigned> blockIds;
  llvm::SmallVector<mlir::Value> values;
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    operationIds[op] = operationIds.size();
    auto add = [&](mlir::Value value) {
      if (!valueIds.count(value)) {
        valueIds[value] = values.size();
        values.push_back(value);
      }
    };
    for (mlir::Value value : op->getResults()) add(value);
    for (auto &region : op->getRegions())
      for (auto &block : region) {
        blockIds[&block] = blockIds.size();
        for (auto argument : block.getArguments()) add(argument);
      }
  });
  EarlyLayoutScenario scenario;
  std::string scenarioFailure;
  if (!readEarlyLayoutScenario(module, context, operationIds, executionContext,
                               scenarioJSON, scenario, scenarioFailure))
    return fail(scenarioFailure);
  report["scenario_supplied"] = !scenarioJSON.empty();
  if (!scenarioJSON.empty()) {
    // readEarlyLayoutScenario already validated this document. Preserve exact
    // loop-iteration provenance even when different scenes have equal geometry.
    auto document = llvm::json::parse(scenarioJSON);
    if (document) report["scenario"] = std::move(*document);
    else llvm::consumeError(document.takeError());
  }
  if (scenario.programId) {
    llvm::json::Array program;
    for (auto n : *scenario.programId) program.push_back(n);
    report["program_id"] = std::move(program);
  }
  report["bound_loop_iterations"] = int64_t(scenario.loopInductions.size());
  llvm::json::Array nodes, valueRows;
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    llvm::json::Array inputs, outputs;
    llvm::json::Object integerAttributes;
    for (auto attribute : op->getAttrs())
      if (auto integer = mlir::dyn_cast<mlir::IntegerAttr>(attribute.getValue()))
        if (integer.getValue().getBitWidth() <= 64)
          integerAttributes[attribute.getName().str()] = integer.getInt();
    for (auto value : op->getOperands()) inputs.push_back(int64_t(valueIds.lookup(value)));
    for (auto value : op->getResults()) outputs.push_back(int64_t(valueIds.lookup(value)));
    llvm::json::Object row{
        {"id", int64_t(operationIds.lookup(op))},
        {"operation", op->getName().getStringRef().str()},
        {"inputs", std::move(inputs)}, {"outputs", std::move(outputs)},
        {"integer_attributes", std::move(integerAttributes)},
        {"region_count", int64_t(op->getNumRegions())}};
    // A one-element integer tensor supplies the same signed value as a
    // scalar constant. A splat of multiple elements is still a tensor.
    if (op->getName().getStringRef() == "arith.constant") {
      auto dense = op->getAttrOfType<mlir::DenseIntElementsAttr>("value");
      if (dense && mlir::isa<mlir::RankedTensorType>(dense.getType()) &&
          dense.getNumElements() == 1) {
        auto type = mlir::dyn_cast<mlir::IntegerType>(dense.getElementType());
        if (type && type.getWidth() <= 64)
          row["singleton_integer_constant"] =
              (*dense.getValues<llvm::APInt>().begin()).getSExtValue();
      }
    }
    llvm::StringRef effect = "none";
    if (op->getName().getStringRef() == "ttg.local_barrier") effect = "synchronize";
    else if (auto load = mlir::dyn_cast<mlir::triton::LoadOp>(op))
      effect = load.getIsVolatile() ? "opaque" : "read";
    else if (mlir::isa<mlir::triton::hcugpu::BufferLoadOp>(op)) effect = "read";
    else if (mlir::isa<mlir::triton::StoreOp, mlir::triton::hcugpu::BufferStoreOp>(op)) effect = "write";
    else if (!mlir::isMemoryEffectFree(op) && !op->getNumRegions() &&
             !op->hasTrait<mlir::OpTrait::IsTerminator>()) effect = "opaque";
    row["memory_effect"] = effect.str();
    if (auto *parent = op->getParentOp(); parent && operationIds.count(parent))
      row["parent"] = int64_t(operationIds.lookup(parent));
    if (auto *block = op->getBlock()) row["block"] = int64_t(blockIds.lookup(block));
    nodes.push_back(std::move(row));
  });
  llvm::json::Array blocks;
  std::vector<mlir::Block *> orderedBlocks(blockIds.size());
  for (auto entry : blockIds) orderedBlocks[entry.second] = entry.first;
  for (auto *block : orderedBlocks) {
    llvm::json::Array arguments, operations;
    for (auto v : block->getArguments()) arguments.push_back(int64_t(valueIds.lookup(v)));
    for (auto &op : *block) operations.push_back(int64_t(operationIds.lookup(&op)));
    blocks.push_back(llvm::json::Object{
        {"id", int64_t(blockIds.lookup(block))},
        {"parent_operation", int64_t(operationIds.lookup(block->getParentOp()))},
        {"region_index", int64_t(block->getParent()->getRegionNumber())},
        {"arguments", std::move(arguments)}, {"operations", std::move(operations)}});
  }
  uint64_t remaining = ownershipPointBudget;
  struct Owner { unsigned reg, lane, warp; };
  using Coordinate = std::vector<int64_t>;
  using Ownership = std::map<Coordinate, std::vector<Owner>>;
  llvm::DenseMap<mlir::Value, Ownership> ownership;
  // The internal scorer obtains implementation geometry from pure layout
  // helpers. Full canonical communication exports remain the public default.
  bool compact=!exportOwnershipSlots;
  report["ownership_coordinates_exported"]=!compact;
  // Register groups are pure facts of this immutable shaped encoding. Values
  // remain distinct SSA definitions: only the physical mapping is shared.
  llvm::DenseMap<mlir::Type,std::vector<int64_t>> registerGroups;
  auto emitRegisterGroups = [&](auto &row, const std::vector<int64_t> &groups) {
    llvm::json::Array counts;
    for (auto count : groups)
      counts.push_back(count);
    row["register_groups_per_wave"] = std::move(counts);
    row["ownership_available"] = true;
    row["runtime_mask_known"] = false;
  };
  auto *ctx = module.getContext();
  auto reg = mlir::StringAttr::get(ctx, "register");
  auto lane = mlir::StringAttr::get(ctx, "lane");
  auto warp = mlir::StringAttr::get(ctx, "warp");
  auto block = mlir::StringAttr::get(ctx, "block");
  for (auto value : values) {
    llvm::json::Object row{{"id", int64_t(valueIds.lookup(value))},
                           {"type", printed(value.getType())}};
    if (auto result = mlir::dyn_cast<mlir::OpResult>(value))
      row["producer"] = int64_t(operationIds.lookup(result.getOwner()));
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      row["block_argument"] = int64_t(argument.getArgNumber());
      row["owner_operation"] = int64_t(operationIds.lookup(argument.getOwner()->getParentOp()));
    }
    if (auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType())) {
      llvm::json::Array shape;
      for (auto n : type.getShape()) shape.push_back(n);
      row["shape"] = std::move(shape);
      row["element_type"] = printed(type.getElementType());
      if (type.getElementType().isIntOrFloat())
        row["element_bits"] = int64_t(type.getElementType().getIntOrFloatBitWidth());
      if (!hasEarlyDistributedOwnership(type)) {
        row["ownership_available"] = false;
        row["reason"] = "requires static blocked, linear or sliced ownership";
        report["ownership_complete"] = false;
      } else {
        if (compact) {
          auto known = registerGroups.find(type);
          if (known != registerGroups.end()) {
            emitRegisterGroups(row, known->second);
            valueRows.push_back(std::move(row));
            continue;
          }
        }
        auto layout = ttg::toLinearLayout(type);
        uint64_t registers = layout.getInDimSize(reg);
        uint64_t lanes = layout.getInDimSize(lane);
        uint64_t warps = layout.getInDimSize(warp);
        // The LinearLayout codomain bounds every physical coordinate. When
        // it fits the logical shape, every register group in every wave has
        // an in-bounds lane, including replicated coordinates.
        auto extents = layout.getOutDimSizes();
        bool allInBounds = compact && llvm::equal(extents, type.getShape(),
            [](int64_t extent, int64_t shape) { return extent <= shape; });
        if (layout.getInDimSize(block) != 1 ||
            (allInBounds ? warps > ownershipPointBudget : registers > remaining / lanes / warps)) {
          row["ownership_available"] = false;
          row["reason"] = "multi-CTA ownership or total enumeration budget exceeded";
          report["ownership_complete"] = false;
        } else {
          if (!allInBounds)
            remaining -= registers * lanes * warps;
          if (compact) {
            std::vector<int64_t> counts(warps, allInBounds ? registers : 0);
            if (!allInBounds)
              for (unsigned w = 0; w < warps; ++w)
                for (unsigned r = 0; r < registers; ++r)
                  for (unsigned l = 0; l < lanes; ++l) {
                    auto coordinates = layout.apply({{reg, int32_t(r)}, {lane, int32_t(l)},
                                                     {warp, int32_t(w)}, {block, 0}});
                    bool valid = true;
                    unsigned dim = 0;
                    for (auto [_, coordinate] : coordinates)
                      valid &= coordinate >= 0 && coordinate < type.getDimSize(dim++);
                    if (valid) {
                      ++counts[w];
                      break;
                    }
                  }
            emitRegisterGroups(row, registerGroups.try_emplace(type, std::move(counts)).first->second);
            valueRows.push_back(std::move(row));
            continue;
          }
          llvm::json::Array slots;
          for (unsigned w = 0; w < warps; ++w)
            for (unsigned l = 0; l < lanes; ++l)
              for (unsigned r = 0; r < registers; ++r) {
                auto coordinates = layout.apply({{reg, int32_t(r)}, {lane, int32_t(l)},
                                                  {warp, int32_t(w)}, {block, 0}});
                llvm::json::Array coordinate;
                Coordinate point;
                bool inBounds = true;
                unsigned dim = 0;
                for (auto entry : coordinates) {
                  coordinate.push_back(int64_t(entry.second));
                  point.push_back(entry.second);
                  inBounds &= entry.second >= 0 && entry.second < type.getDimSize(dim++);
                }
                if (inBounds) ownership[value][point].push_back({r, l, w});
                slots.push_back(llvm::json::Object{
                    {"register", int64_t(r)}, {"lane", int64_t(l)}, {"warp", int64_t(w)},
                    {"coordinate", std::move(coordinate)}, {"in_bounds", inBounds}});
              }
          row["ownership_available"] = true;
          row["runtime_mask_known"] = false;
          row["slots"] = std::move(slots);
        }
      }
    }
    valueRows.push_back(std::move(row));
  }
  // Semantic communication requirements. These describe where data must move;
  // they deliberately do not promise a particular backend exchange algorithm.
  llvm::json::Array communications;
  module.walk([&](ttg::ConvertLayoutOp convert) {
    llvm::json::Object row{{"operation", int64_t(operationIds.lookup(convert))},
                           {"kind", "layout_conversion"},
                           {"implementation_committed", false}};
    auto src = ownership.find(convert.getSrc());
    auto dst = ownership.find(convert.getResult());
    if (src == ownership.end() || dst == ownership.end()) {
      row["available"] = false;
      row["reason"] = "incomplete source or destination ownership";
    } else {
      uint64_t local = 0, wave = 0, cta = 0, missing = 0;
      uint64_t sameRegister = 0, movedRegister = 0, extraRegisters = 0;
      using Endpoint = std::array<unsigned, 4>;
      std::map<Endpoint, uint64_t> endpoints;
      for (const auto &entry : dst->second) {
        auto source = src->second.find(entry.first);
        if (source == src->second.end()) { missing += entry.second.size(); continue; }
        // Destination duplicate registers in the same thread need no extra
        // inter-thread transport. Preserve local reorder costs separately.
        std::map<std::pair<unsigned, unsigned>, std::vector<unsigned>> destinations;
        for (auto owner : entry.second) destinations[{owner.warp, owner.lane}].push_back(owner.reg);
        for (const auto &entry : destinations) {
          auto destination = entry.first;
          unsigned scope = 3;
          Owner selected = source->second.front();
          for (auto producer : source->second) {
            unsigned distance = producer.warp == destination.first ?
                (producer.lane == destination.second ? 0 : 1) : 2;
            if (distance < scope) {
              scope = distance; selected = producer;
            }
          }
          if (scope == 0) ++local;
          else if (scope == 1) ++wave;
          else ++cta;
          ++endpoints[{selected.warp, selected.lane, destination.first, destination.second}];
          extraRegisters += entry.second.size() - 1;
          if (scope == 0) {
            bool same = llvm::any_of(source->second, [&](auto producer) {
              return producer.warp == destination.first && producer.lane == destination.second &&
                     llvm::is_contained(entry.second, producer.reg);
            });
            if (same) ++sameRegister; else ++movedRegister;
          }
        }
      }
      auto element = convert.getType().getElementType();
      unsigned bits = element.isIntOrFloat() ? element.getIntOrFloatBitWidth() :
                      mlir::isa<mlir::triton::PointerType>(element) ? 64 : 0;
      llvm::json::Array topology;
      for (const auto &edge : endpoints)
        topology.push_back(llvm::json::Object{
            {"source_warp", int64_t(edge.first[0])}, {"source_lane", int64_t(edge.first[1])},
            {"destination_warp", int64_t(edge.first[2])}, {"destination_lane", int64_t(edge.first[3])},
            {"elements", int64_t(edge.second)}, {"payload_bits", int64_t(edge.second * bits)}});
      row["available"] = missing == 0 && bits != 0;
      row["same_thread_elements"] = int64_t(local);
      row["same_wave_elements"] = int64_t(wave);
      row["cross_wave_elements"] = int64_t(cta);
      row["missing_source_elements"] = int64_t(missing);
      row["element_bits"] = int64_t(bits);
      row["same_register_elements"] = int64_t(sameRegister);
      row["local_register_reorder_elements"] = int64_t(movedRegister);
      row["extra_destination_register_copies"] = int64_t(extraRegisters);
      row["same_wave_payload_bits"] = int64_t(wave * bits);
      row["cross_wave_payload_bits"] = int64_t(cta * bits);
      row["canonical_demand_edges"] = std::move(topology);
      row["source_policy"] = "nearest-thread-wave-CTA-then-first-owner";
      row["serial_rounds_resolved"] = false;
      row["units"] = "unique-coordinate-per-destination-thread";
      row["runtime_mask_known"] = false;
    }
    communications.push_back(std::move(row));
  });
  llvm::json::Array reductions;
  module.walk([&](mlir::triton::ReduceOp reduce) {
    llvm::json::Object row{{"operation", int64_t(operationIds.lookup(reduce))},
                           {"available", false}, {"axis", int64_t(reduce.getAxis())},
                           {"implementation_committed", false},
                           {"owner_policy", "first-warp-lane-register-copy-per-coordinate"}};
    if (reduce.getNumOperands() != 1 || reduce.getNumResults() != 1) {
      row["reason"] = "variadic combiner requires a separate semantic contract";
      reductions.push_back(std::move(row)); return;
    }
    auto source = ownership.find(reduce.getOperand(0));
    if (source == ownership.end()) {
      row["reason"] = "source ownership unavailable";
      reductions.push_back(std::move(row)); return;
    }
    // A deterministic legal ownership partition, not a claim about the
    // backend's preferred reduction topology. Broadcast is reported separately.
    using Thread = std::pair<unsigned, unsigned>;
    std::map<Coordinate, std::map<Thread, uint64_t>> groups;
    for (const auto &entry : source->second) {
      Coordinate group = entry.first;
      if (reduce.getAxis() >= group.size()) continue;
      group.erase(group.begin() + reduce.getAxis());
      auto selected = entry.second.front();
      ++groups[group][{selected.warp, selected.lane}];
    }
    uint64_t local = 0, wave = 0, cross = 0, localDepth = 0, waveDepth = 0, crossDepth = 0;
    uint64_t broadcastLocal = 0, broadcastWave = 0, broadcastCross = 0;
    bool broadcastKnown = true;
    auto outputOwners = ownership.find(reduce->getResult(0));
    auto scalarType = reduce->getResult(0).getType();
    bool scalarResult = scalarType.isIntOrFloat();
    if (!scalarResult && outputOwners == ownership.end()) broadcastKnown = false;
    auto rounds = [](uint64_t n) {
      unsigned result = 0;
      for (uint64_t covered = 1; covered < n; covered *= 2) ++result;
      return result;
    };
    llvm::json::Array groupRows;
    for (const auto &group : groups) {
      std::map<unsigned, unsigned> waves;
      llvm::json::Array threadRows;
      uint64_t count = 0;
      for (const auto &thread : group.second) {
        local += thread.second - 1;
        // Local fold is conservative serial work; reassociation is not assumed.
        localDepth = std::max(localDepth, thread.second - 1);
        ++waves[thread.first.first];
        count += thread.second;
        threadRows.push_back(llvm::json::Object{
            {"warp", int64_t(thread.first.first)}, {"lane", int64_t(thread.first.second)},
            {"logical_inputs", int64_t(thread.second)}});
      }
      for (const auto &entry : waves) {
        wave += entry.second - 1;
        waveDepth = std::max<uint64_t>(waveDepth, rounds(entry.second));
      }
      if (!waves.empty()) {
        cross += waves.size() - 1;
        crossDepth = std::max<uint64_t>(crossDepth, rounds(waves.size()));
      }
      llvm::json::Array coordinate;
      for (auto x : group.first) coordinate.push_back(x);
      // A separate rooted distribution plan. Aggregation above selects a
      // single canonical root; this is not a claim that the backend leaves
      // only that lane holding the result (e.g. an all-reduce may do more).
      Thread root = group.second.begin()->first;
      std::map<unsigned, std::set<unsigned>> destinations;
      if (scalarResult) {
        auto numWarps = module->getAttrOfType<mlir::IntegerAttr>("ttg.num-warps");
        auto waveSize = module->getAttrOfType<mlir::IntegerAttr>("ttg.threads-per-warp");
        if (!numWarps || !waveSize) broadcastKnown = false;
        else for (unsigned w = 0; w < numWarps.getInt(); ++w)
          for (unsigned l = 0; l < waveSize.getInt(); ++l) destinations[w].insert(l);
      } else if (outputOwners != ownership.end()) {
        auto found = outputOwners->second.find(group.first);
        if (found == outputOwners->second.end()) broadcastKnown = false;
        else for (auto owner : found->second) destinations[owner.warp].insert(owner.lane);
      }
      uint64_t localCopies = 0, waveCopies = 0, crossCopies = 0;
      for (const auto &destination : destinations) {
        if (destination.first == root.first) {
          localCopies += destination.second.count(root.second);
          waveCopies += destination.second.size() - destination.second.count(root.second);
        } else {
          // One transfer to the first consumer in this wave, followed by
          // a wave-local rooted broadcast to its remaining consumers.
          ++crossCopies;
          waveCopies += destination.second.size() - 1;
        }
      }
      broadcastLocal += localCopies;
      broadcastWave += waveCopies;
      broadcastCross += crossCopies;
      groupRows.push_back(llvm::json::Object{
          {"coordinate", std::move(coordinate)}, {"logical_inputs", int64_t(count)},
          {"participating_threads", int64_t(group.second.size())},
          {"participating_waves", int64_t(waves.size())},
          {"threads", std::move(threadRows)}, {"root_warp", int64_t(root.first)},
          {"root_lane", int64_t(root.second)},
          {"result_same_thread_copies", int64_t(localCopies)},
          {"result_wave_transfers", int64_t(waveCopies)},
          {"result_cross_wave_transfers", int64_t(crossCopies)}});
    }
    // Export the pure scalar expression used by one semantic combine. Values
    // and node IDs refer to the same graph as the rest of the early report.
    // This is an arithmetic DAG, not a lowered instruction count or price.
    llvm::json::Array combinerNodes;
    bool combinerKnown = reduce.getCombineOp().hasOneBlock();
    if (combinerKnown) {
      for (auto &op : reduce.getCombineOp().front()) {
        auto name = op.getName().getStringRef();
        if (name == "tt.reduce.return") continue;
        bool allowed = name.starts_with("arith.") && mlir::isMemoryEffectFree(&op) &&
                       op.getNumRegions() == 0;
        for (auto type : op.getResultTypes()) allowed &= type.isIntOrFloat();
        combinerKnown &= allowed;
        combinerNodes.push_back(int64_t(operationIds.lookup(&op)));
      }
    }
    row["available"] = true;
    row["groups"] = std::move(groupRows);
    row["local_combine_steps"] = int64_t(local);
    row["wave_combine_steps"] = int64_t(wave);
    row["cross_wave_combine_steps"] = int64_t(cross);
    row["max_local_serial_steps"] = int64_t(localDepth);
    row["max_wave_tree_rounds"] = int64_t(waveDepth);
    row["max_cross_wave_tree_rounds"] = int64_t(crossDepth);
    row["result_broadcast_resolved"] = broadcastKnown;
    row["result_distribution_policy"] = "root-to-destination-wave-then-local-broadcast";
    row["result_same_thread_copies"] = int64_t(broadcastLocal);
    row["result_wave_transfers"] = int64_t(broadcastWave);
    row["result_cross_wave_transfers"] = int64_t(broadcastCross);
    row["combiner_semantics_resolved"] = combinerKnown;
    row["combiner_nodes"] = std::move(combinerNodes);
    row["combiner_cost_resolved"] = false;
    row["scope"] = "canonical semantic aggregation and rooted distribution; no backend strategy commitment";
    reductions.push_back(std::move(row));
  });
  report["resources"] = analyzeEarlyResources(
      module, operationIds, valueIds, communications, reductions, !compact);
  report["nodes"] = std::move(nodes);
  report["blocks"] = std::move(blocks);
  report["values"] = std::move(valueRows);
  report["communication_requirements"] = std::move(communications);
  report["reduction_requirements"] = std::move(reductions);
  report["execution_graph"] = analyzeEarlyExecutionGraph(
      module, context, operationIds, valueIds, scenario, !compact);
  report["memory_accesses"] = analyzeEarlyAccessWithOptions(
      module, context, operationIds, segmentBytes, ownershipPointBudget,
      maxLaneAccessBytes, scenario, !exportOwnershipSlots, vectorCaps,
      scalarMemory, symbolicLoads, guard, !compact,
      validUniformBufferTranslation, rowActivity, predicateActivity, nullptr,
      literalTrueScalarMask);
  report["ownership_points"] = int64_t(ownershipPointBudget - remaining);
  report["available"] = true;
  // available denotes graph export, not full semantic cost-model support.
  report["semantic_cost_coverage"] = "not-yet-implemented";
  return report;
}
}
