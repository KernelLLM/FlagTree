#include "TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "Analysis/MemoryAccess.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <iterator>
#include <map>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace layoutdp {
namespace {
using Dependencies = llvm::SmallVector<int64_t, 8>;
using Producers = llvm::SmallVector<int64_t, 1>;
void sortDependencies(Dependencies &ids) {
  if (!llvm::is_sorted(ids))
    llvm::sort(ids);
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
}
struct Scope {
  explicit Scope(const Scope *parent = nullptr) : parent(parent) {}

  const Scope *parent;
  llvm::DenseMap<int64_t, Producers> definitions;
};
using Path = std::vector<std::pair<int64_t,int64_t>>;
using Rows = std::map<int64_t,const llvm::json::Object *>;
bool memoryIndependentOfLoopScene(mlir::ModuleOp module) {
  llvm::DenseMap<mlir::Value,bool> known;
  std::function<bool(mlir::Value,unsigned)> stable=[&](mlir::Value value,unsigned depth) {
    if (depth>64) return false;
    if (auto found=known.find(value);found!=known.end()) return found->second;
    if (auto arg=mlir::dyn_cast<mlir::BlockArgument>(value))
      return known[value]=arg.getOwner()->getParentOp()->getName().getStringRef()=="tt.func";
    auto *op=value.getDefiningOp();if (!op || op->getNumRegions()) return false;
    auto name=op->getName().getStringRef();
    bool allowed=name.starts_with("arith.") || name=="tt.addptr" || name=="tt.splat" ||
        name=="tt.broadcast" || name=="tt.expand_dims" || name=="tt.trans" || name=="tt.reshape" ||
        name=="tt.make_range" || name=="tt.get_program_id" || name=="tt.get_num_programs";
    if (!allowed) return known[value]=false;
    for (auto operand : op->getOperands()) if (!stable(operand,depth+1)) return known[value]=false;
    return known[value]=true;
  };
  bool result=true;
  module.walk([&](mlir::Operation *op) {
    if (mlir::isa<mlir::triton::AtomicRMWOp>(op)) {
      result = false;
      return;
    }
    auto memory = mlir::triton::HCU::describeMemoryAccess(op);
    if (!memory) return;
    // Execution presence must also be invariant. Do not infer it from address
    // operands: a constant address inside a loop still needs an active IV.
    for (auto *parent=op->getParentOp();parent;parent=parent->getParentOp()) {
      auto name=parent->getName().getStringRef();
      if (name!="builtin.module" && name!="tt.func") result=false;
    }
    result &= stable(memory->pointer, 0) &&
              (!memory->offsets || stable(memory->offsets, 0)) &&
              (!memory->mask || stable(memory->mask, 0));
  });
  return result;
}
template <typename Range> llvm::json::Array idsJSON(const Range &ids) {
  llvm::json::Array result;
  result.reserve(ids.size());
  for (auto id : ids) result.push_back(id);
  return result;
}
struct Scene {
  llvm::json::Object report;
  Rows loops, branches;
  llvm::DenseMap<int64_t, int64_t> cfgSuccessors;
  int64_t index = 0;
};
struct MemoryEffect {
  int64_t task;
  int64_t operation;
  bool writes;
  std::optional<int64_t> pointer;
  std::optional<std::pair<int64_t, int64_t>> storeSegments;
};
struct Expander {
  mlir::ModuleOp module;
  llvm::StringRef context, stage;
  llvm::ArrayRef<int64_t> program;
  unsigned budget, segmentBytes, laneBytes;
  uint64_t pointBudget;
  bool includeControlEvents;
  bool exportOwnershipSlots;
  const EarlyMemoryVectorCaps *vectorCaps;
  bool scalarMemory;
  bool symbolicLoads;
  UniformLoadGuard uniformLoadGuard;
  bool inputAlreadyVerified;
  std::optional<bool> scalarLoadNonnegative;
  bool validUniformBufferTranslation;
  const BufferRowActivity *rowActivity;
  const BufferPredicateActivity *predicateActivity;
  bool invariantMemory;
  uint64_t freshMemoryAnalyses=0;
  uint64_t exportedPoints = 0;
  std::unique_ptr<LayoutExecutionContext> scalarContext;
  llvm::DenseMap<mlir::Operation *,unsigned> operationIds;
  llvm::DenseMap<mlir::Value,unsigned> valueIds;
  std::string failure, sourceSHA;
  std::map<Path,std::unique_ptr<Scene>> cache;
  Rows nodes, blocks;
  llvm::DenseMap<int64_t, int64_t> fixedSuccessors;
  unsigned cfgEdgesTraversed = 0;
  std::optional<int64_t> scalarLoadBranch;
  int64_t scalarLoadComparison = -1;
  bool scalarLoadBranchTaken = false;
  llvm::json::Array tasks;
  std::vector<EarlyExecutionInstance> *nativeTasks;
  std::optional<int64_t> lastWrite, lastFence;
  Dependencies pendingReads;
  llvm::DenseSet<int64_t> frontier;
  bool refineGlobalMemoryOrder;
  bool programControlFlow;
  bool literalTrueScalarMask;
  llvm::DenseSet<int64_t> affineStores;
  std::vector<MemoryEffect> memoryHistory;
  int64_t separatedStoragePairs = 0, separatedStorePairs = 0, memoryHistoryFences = 0;

  Expander(mlir::ModuleOp module, llvm::StringRef context, llvm::StringRef stage,
           llvm::ArrayRef<int64_t> program, unsigned budget, unsigned segmentBytes,
           unsigned laneBytes, uint64_t pointBudget, bool includeControlEvents,
           bool exportOwnershipSlots, const EarlyMemoryVectorCaps *vectorCaps,
           bool scalarMemory, bool symbolicLoads, UniformLoadGuard guard,
           bool inputAlreadyVerified, std::optional<bool> scalarLoadNonnegative,
           bool validUniformBufferTranslation, const BufferRowActivity *rowActivity,
           const BufferPredicateActivity *predicateActivity,
           std::vector<EarlyExecutionInstance> *nativeTasks, bool refineGlobalMemoryOrder,
           bool programControlFlow, bool literalTrueScalarMask)
      : module(module), context(context), stage(stage), program(program),
        budget(budget), segmentBytes(segmentBytes), laneBytes(laneBytes),
        pointBudget(pointBudget), includeControlEvents(includeControlEvents),
        exportOwnershipSlots(exportOwnershipSlots), vectorCaps(vectorCaps),
        scalarMemory(scalarMemory), symbolicLoads(symbolicLoads),
        uniformLoadGuard(guard), inputAlreadyVerified(inputAlreadyVerified),
        scalarLoadNonnegative(scalarLoadNonnegative),
        validUniformBufferTranslation(validUniformBufferTranslation),
        rowActivity(rowActivity),
        predicateActivity(predicateActivity),
        invariantMemory(!exportOwnershipSlots && memoryIndependentOfLoopScene(module)),
        nativeTasks(nativeTasks), refineGlobalMemoryOrder(refineGlobalMemoryOrder),
        programControlFlow(programControlFlow), literalTrueScalarMask(literalTrueScalarMask) {}

  size_t taskCount() const { return nativeTasks ? nativeTasks->size() : tasks.size(); }

  void emitTask(int64_t id, int64_t operation, llvm::StringRef semantic,
                llvm::StringRef effect, llvm::ArrayRef<int64_t> deps, const Path &path,
                int64_t sceneIndex) {
    if (nativeTasks) {
      nativeTasks->push_back({operation, semantic, sceneIndex, effect == "none",
                              !path.empty(), llvm::SmallVector<int64_t, 4>(deps)});
      return;
    }
    llvm::json::Array iterations;
    for (auto [op, iteration] : path)
      iterations.push_back(llvm::json::Array{op, iteration});
    llvm::json::Object row{{"id", id}, {"operation", operation},
                           {"semantic", semantic.str()}, {"memory_effect", effect.str()},
                           {"scene_index", sceneIndex}};
    row["iteration_path"] = std::move(iterations);
    row["dependencies"] = idsJSON(deps);
    tasks.push_back(std::move(row));
  }

  int64_t control(int64_t operation, llvm::StringRef semantic, llvm::ArrayRef<int64_t> deps,
                  const Path &path, int64_t sceneIndex) {
    if (taskCount() >= budget) { failure = "semantic control instance budget exceeded"; return -1; }
    int64_t id = taskCount();
    emitTask(id, operation, semantic, "none", deps, path, sceneIndex);
    for (auto dep : deps) frontier.erase(dep);frontier.insert(id);return id;
  }

  Scene *scene(const Path &path) {
    if (auto found = cache.find(path); found != cache.end()) return found->second.get();
    if (cache.size() >= 4096) { failure = "execution scene budget exceeded"; return nullptr; }
    llvm::json::Array iterations;
    for (auto [operation,iteration] : path)
      iterations.push_back(llvm::json::Object{{"operation",operation},{"iteration",iteration}});
    llvm::json::Object scene{{"schema","early-layout-scenario-v1"},
        {"program_id",nullptr},{"loop_iterations",std::move(iterations)}};
    if (programControlFlow) scene["program_control_flow"] = true;
    if (!program.empty()) {
      llvm::json::Array pid;
      for (auto id : program) pid.push_back(id);
      scene["program_id"] = std::move(pid);
    }
    std::string payload;
    llvm::raw_string_ostream out(payload); out << llvm::json::Value(std::move(scene)); out.flush();
    auto current = std::make_unique<Scene>();
    Scene *base = cache.empty() ? nullptr : cache.begin()->second.get();
    if (!base) {
      current->report = analyzeEarlyLayoutWithOptions(module, context, stage, pointBudget,
          segmentBytes, laneBytes, payload, exportOwnershipSlots, vectorCaps,
          scalarMemory, symbolicLoads, uniformLoadGuard, inputAlreadyVerified,
          validUniformBufferTranslation, rowActivity, predicateActivity, literalTrueScalarMask);
      scalarContext = std::make_unique<LayoutExecutionContext>(module,context);
      // Match the original stable Value/Operation IDs. All cached facts belong
      // to this exact, immutable ModuleOp; no text-similarity reuse is allowed.
      module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
        operationIds[op] = operationIds.size();
        if (refineGlobalMemoryOrder && proveEarlyAffineBufferStore(op, *scalarContext))
          affineStores.insert(operationIds.lookup(op));
        auto add = [&](mlir::Value value) {
          if (!valueIds.count(value)) valueIds[value] = valueIds.size();
        };
        for (auto value : op->getResults()) add(value);
        for (auto &region : op->getRegions()) for (auto &block : region)
          for (auto value : block.getArguments()) add(value);
      });
      exportedPoints = current->report.getInteger("ownership_points").value_or(0);
      ++freshMemoryAnalyses;
    } else {
      // Ownership, type, SSA identity, communication demand and static live
      // sets do not depend on PID/IV bindings. Export them once, by reference.
      // Runtime addresses/masks, branches and dependent loop bounds MUST be
      // re-evaluated; none of those dynamic facts are borrowed from the base.
      for (auto &entry : base->report) {
        auto key = entry.first.str();
        if (key == "nodes" || key == "blocks" || key == "values" || key == "resources" ||
            key == "communication_requirements" || key == "reduction_requirements" ||
            key == "memory_accesses" || key == "scenario" || key == "execution_graph" ||
            key == "bound_loop_iterations") continue;
        current->report[key] = entry.second;
      }
      EarlyLayoutScenario bindings; std::string reason;
      if (!readEarlyLayoutScenario(module,*scalarContext,operationIds,context,payload,bindings,reason)) {
        failure = "early analyzer rejected execution scene: " + reason; return nullptr;
      }
      auto parsed = llvm::json::parse(payload);
      if (!parsed) {
        llvm::consumeError(parsed.takeError()); failure = "invalid internally generated scenario"; return nullptr;
      }
      current->report["scenario"] = std::move(*parsed);
      current->report["bound_loop_iterations"] = int64_t(bindings.loopInductions.size());
      current->report["execution_graph"] = analyzeEarlyExecutionGraph(
          module, *scalarContext, operationIds, valueIds, bindings, exportOwnershipSlots);
      if (!invariantMemory) {
        current->report["memory_accesses"] = analyzeEarlyAccessWithOptions(module, *scalarContext,
            operationIds, segmentBytes, pointBudget, laneBytes, bindings,
            !exportOwnershipSlots, vectorCaps, scalarMemory, symbolicLoads,
            uniformLoadGuard, exportOwnershipSlots,
            validUniformBufferTranslation, rowActivity, predicateActivity, nullptr, literalTrueScalarMask);
        ++freshMemoryAnalyses;
      }
    }
    if (!current->report.getBoolean("available").value_or(false)) {
      failure = "early analyzer rejected execution scene: " + current->report.getString("failure").value_or("unknown reason").str();
      return nullptr;
    }
    if (exportedPoints > 4194304) {
      failure = "total scene ownership export budget exceeded"; return nullptr;
    }
    auto hash = current->report.getString("input_sha256");
    if (!hash || (!sourceSHA.empty() && *hash != sourceSHA)) {
      failure = "execution scene changed the input module"; return nullptr;
    }
    sourceSHA = hash->str();
    auto *graph = current->report.getObject("execution_graph");
    auto *unsupported = graph ? graph->getArray("unsupported_control_operations") : nullptr;
    if (!unsupported) {
      failure = "missing execution control graph"; return nullptr;
    }
    auto collect = [](llvm::json::Array &array, Rows &rows, llvm::StringRef key) {
      for (auto &value : array) { auto *row = value.getAsObject(); rows[*row->getInteger(key)] = row; }
    };
    if (!base) {
      collect(*current->report.getArray("nodes"),nodes,"id");
      collect(*current->report.getArray("blocks"),blocks,"id");
      if (!programControlFlow && !unsupported->empty()) {
        auto proof = proveEarlyUniformCFGEdges(module, *scalarContext, scalarLoadNonnegative);
        if (proof.scalarLoadBranch) {
          scalarLoadBranch = operationIds.lookup(proof.scalarLoadBranch);
          scalarLoadComparison = operationIds.lookup(
              proof.scalarLoadBranch->getOperand(0).getDefiningOp());
        }
        for (auto [branch, target] : proof.successors) {
          unsigned first = operationIds.lookup(&target->front());
          fixedSuccessors.try_emplace(operationIds.lookup(branch),
                                      *nodes.at(first)->getInteger("block"));
        }
      }
    }
    if (programControlFlow) {
      if (auto *paths = graph->getArray("proved_cfg_successors"))
        for (const auto &entry : *paths) {
          const auto &row = *entry.getAsObject();
          auto first = *row.getInteger("target_first_operation");
          current->cfgSuccessors.try_emplace(*row.getInteger("operation"),
                                              *nodes.at(first)->getInteger("block"));
        }
    }
    if (!programControlFlow && llvm::any_of(*unsupported, [&](const auto &row) {
          return !fixedSuccessors.contains(*row.getAsInteger());
        })) {
      failure = "unsupported control flow without a uniform grid proof"; return nullptr;
    }
    collect(*graph->getArray("loops"),current->loops,"operation");
    collect(*graph->getArray("branches"),current->branches,"operation");
    current->index = cache.size();
    auto *result = current.get(); cache.emplace(path,std::move(current)); return result;
  }
  const llvm::json::Object *block(int64_t parent, unsigned region = 0, bool first = false) {
    const llvm::json::Object *result = nullptr;
    for (auto &[id,row] : blocks)
      if (row->getInteger("parent_operation") == parent && row->getInteger("region_index") == region) {
        if (first) return row;
        if (result) { failure = "exactly one block required per supported region"; return nullptr; }
        result = row;
      }
    if (!result) failure = "supported region lacks a block";
    return result;
  }
  llvm::ArrayRef<int64_t> ready(const Scope &scope, int64_t value) {
    for (auto *current = &scope; current; current = current->parent)
      if (auto found = current->definitions.find(value);
          found != current->definitions.end())
        return found->second;
    failure = "unbound SSA value in execution expansion";
    return {};
  }
  void addRefinedMemoryDependencies(Dependencies &deps, llvm::StringRef effect,
                                    int64_t opId, const Scene &current) {
    if (effect == "none")
      return;
    const bool ordinary = effect == "read" || effect == "write";
    // Bound the exact history. The current effect joins older effects and
    // subsequent effects treat it as an opaque dependency.
    if (!ordinary || memoryHistory.size() == 256) {
      for (const auto &previous : memoryHistory)
        deps.push_back(previous.task);
      memoryHistory.assign(1, MemoryEffect{int64_t(taskCount()), opId, true, {}, {}});
      ++memoryHistoryFences;
      return;
    }
    MemoryEffect next{int64_t(taskCount()), opId, effect == "write", {}, {}};
    const auto &analysis = invariantMemory ? cache.begin()->second->report : current.report;
    for (const auto &value : *analysis.getArray("memory_accesses")) {
      const auto &row = *value.getAsObject();
      if (row.getInteger("operation") != opId || !row.getBoolean("available").value_or(false))
        continue;
      next.pointer = row.getInteger("pointer_argument");
      if (next.pointer && affineStores.contains(opId) && row.getBoolean("mask_known") == true &&
          !row.get("buffer_uniform_translation") && !row.get("symbolic_anchors")) {
        int64_t lo = INT64_MAX, hi = INT64_MIN;
        for (const auto &batch : *row.getArray("batches"))
          if (const auto *segments = batch.getAsObject()->getArray("relative_segments");
              segments && !segments->empty()) {
            lo = std::min(lo, *segments->front().getAsInteger());
            hi = std::max(hi, *segments->back().getAsInteger());
          }
        if (lo <= hi)
          next.storeSegments = std::pair{lo, hi};
      }
      break;
    }
    for (const auto &previous : memoryHistory) {
      if (!next.writes && !previous.writes)
        continue;
      if (next.pointer && previous.pointer &&
          scalarContext->disjointStorage(*next.pointer, *previous.pointer)) {
        ++separatedStoragePairs;
        continue;
      }
      // Compare only instances of one static store. Other operations may
      // have different CTA strides even when they use the same base.
      if (next.operation == previous.operation && next.pointer && next.pointer == previous.pointer &&
          next.storeSegments && previous.storeSegments &&
          (next.storeSegments->second < previous.storeSegments->first ||
           previous.storeSegments->second < next.storeSegments->first)) {
        ++separatedStorePairs;
        continue;
      }
      deps.push_back(previous.task);
    }
    memoryHistory.push_back(next);
  }
  bool visit(int64_t blockId, Scope &scope, const Path &path, llvm::ArrayRef<int64_t> guards,
             std::vector<Producers> &yielded) {
    auto *current = scene(path); if (!current) return false;
    Dependencies continuationGuards(guards);
    for (auto &opValue : *blocks.at(blockId)->getArray("operations")) {
      int64_t opId = *opValue.getAsInteger(); auto &node = *nodes.at(opId);
      auto name = *node.getString("operation");
      Dependencies deps(continuationGuards);
      if (lastFence) deps.push_back(*lastFence);
      for (auto &value : *node.getArray("inputs")) {
        auto input = ready(scope, *value.getAsInteger());
        deps.append(input.begin(), input.end());
      }
      if (!failure.empty()) return false;
      if (name == "scf.yield" || name == "tt.return") {
        for (auto &value : *node.getArray("inputs")) {
          auto input = ready(scope, *value.getAsInteger());
          yielded.emplace_back(input.begin(), input.end());
        }
        return failure.empty();
      }
      const auto &successors = programControlFlow ? current->cfgSuccessors : fixedSuccessors;
      if (auto successor = successors.find(opId); successor != successors.end()) {
        scalarLoadBranchTaken |= scalarLoadBranch == opId;
        if (++cfgEdgesTraversed > 64) {
          failure = "uniform CFG edge budget exceeded";
          return false;
        }
        sortDependencies(deps);
        if (includeControlEvents) {
          auto edge = control(opId, name, deps, path, current->index);
          if (edge < 0) return false;
          deps.push_back(edge);
        }
        return visit(successor->second, scope, path, deps, yielded);
      }
      if (programControlFlow && (name == "cf.cond_br" || name == "cf.br")) {
        failure = "reached CFG successor has no bound program path proof";
        return false;
      }
      if (name == "scf.for") {
        auto &loop = *current->loops.at(opId); auto count = loop.getInteger("trip_count");
        if (!loop.getBoolean("trip_count_known").value_or(false) || !count) {
          failure = "unknown loop count"; return false;
        }
        if (*count < 0 || *count > budget) { failure = "loop expansion exceeds instance budget"; return false; }
        auto *body = block(opId); if (!body) return false;
        sortDependencies(deps);
        std::optional<int64_t> previousControl;
        if (includeControlEvents) {
          auto entered=control(opId,"scf.for.enter",deps,path,current->index);
          if (entered<0) return false;deps.push_back(entered);previousControl=entered;
        }
        std::vector<Producers> carried;
        auto &rows = *loop.getArray("carried_values");
        for (auto &value : rows) {
          auto initial = ready(scope, *value.getAsObject()->getInteger("initial"));
          carried.emplace_back(initial.begin(), initial.end());
        }
        for (int64_t iteration = 0; iteration < *count; ++iteration) {
          Path childPath = path; childPath.emplace_back(opId,iteration);
          auto *childScene=scene(childPath);if (!childScene) return false;
          Dependencies bodyGuards = deps;
          if (includeControlEvents) {
            Dependencies controlDeps = deps;
            if (previousControl && (deps.empty() || *previousControl > deps.back()))
              controlDeps.push_back(*previousControl);
            auto next=control(opId,"scf.for.iteration",controlDeps,childPath,childScene->index);
            if (next<0) return false;previousControl=next;bodyGuards.push_back(next);
          }
          // Invariant SSA values remain in the parent. Each iteration owns its
          // induction and carried definitions and discards its body results.
          Scope child(&scope);
          child.definitions[*loop.getInteger("induction")].assign(bodyGuards.begin(), bodyGuards.end());
          for (unsigned i = 0; i < rows.size(); ++i)
            child.definitions[*rows[i].getAsObject()->getInteger("body_argument")] = std::move(carried[i]);
          carried.clear();
          if (!visit(*body->getInteger("id"),child,childPath,bodyGuards,carried)) return false;
          if (carried.size() != rows.size()) { failure = "loop yield arity mismatch"; return false; }
        }
        if (includeControlEvents) {
          Dependencies exitDeps(frontier.begin(), frontier.end());
          exitDeps.append(deps);
          sortDependencies(exitDeps);
          auto exited=control(opId,"scf.for.exit",exitDeps,path,current->index);
          if (exited<0) return false;deps.push_back(exited);
        }
        for (unsigned i = 0; i < rows.size(); ++i) {
          auto &result = scope.definitions[*rows[i].getAsObject()->getInteger("result")];
          result.clear();
          std::set_union(carried[i].begin(), carried[i].end(), deps.begin(), deps.end(),
                         std::back_inserter(result));
        }
        continue;
      }
      if (name == "scf.if") {
        auto &branch = *current->branches.at(opId);
        auto taken = branch.getBoolean("taken_then");
        if (!branch.getBoolean("condition_known").value_or(false) || !taken) {
          failure = "unknown branch condition"; return false;
        }
        unsigned region = *taken ? 0 : 1;
        bool hasBlock = false;
        for (auto &[id,row] : blocks)
          hasBlock |= row->getInteger("parent_operation") == opId && row->getInteger("region_index") == region;
        sortDependencies(deps);
        if (programControlFlow && includeControlEvents) {
          auto entered = control(opId, "scf.if.enter", deps, path, current->index);
          if (entered < 0) return false;
          deps.push_back(entered);
          continuationGuards.push_back(entered);
        }
        if (!hasBlock && region == 1 && node.getArray("outputs")->empty()) continue;
        auto *body = block(opId,region); if (!body) return false;
        const auto armStart = taskCount();
        Scope child(&scope);
        std::vector<Producers> results;
        if (!visit(*body->getInteger("id"),child,path,deps,results)) return false;
        if (programControlFlow) {
          Dependencies join = deps;
          for (auto terminal : frontier)
            if (terminal >= int64_t(armStart)) join.push_back(terminal);
          sortDependencies(join);
          if (includeControlEvents) {
            auto exited = control(opId, "scf.if.exit", join, path, current->index);
            if (exited < 0) return false;
            continuationGuards.push_back(exited);
          } else continuationGuards.append(join);
        }
        auto &outputs = *node.getArray("outputs");
        if (outputs.size() != results.size()) { failure = "branch yield arity mismatch"; return false; }
        for (unsigned i = 0; i < outputs.size(); ++i) {
          auto &result = scope.definitions[*outputs[i].getAsInteger()];
          result.clear();
          std::set_union(results[i].begin(), results[i].end(), deps.begin(), deps.end(),
                         std::back_inserter(result));
        }
        continue;
      }
      if (node.getInteger("region_count").value_or(0) && name != "tt.reduce" && name != "tt.scan") {
        failure = "unsupported region operation in execution expansion"; return false;
      }
      auto effect = *node.getString("memory_effect");
      if (refineGlobalMemoryOrder) {
        addRefinedMemoryDependencies(deps, effect, opId, *current);
      } else {
        if (effect != "none" && lastWrite) deps.push_back(*lastWrite);
        if (effect == "write" || effect == "opaque" || effect == "synchronize")
          deps.append(pendingReads);
      }
      if (effect == "synchronize") deps.append(frontier.begin(),frontier.end());
      sortDependencies(deps);
      if (taskCount() >= budget) { failure = "semantic instance budget exceeded"; return false; }
      int64_t task = taskCount();
      emitTask(task, opId, name, effect, deps, path, current->index);
      for (auto dep : deps) frontier.erase(dep);
      frontier.insert(task);
      for (auto &value : *node.getArray("outputs")) scope.definitions[*value.getAsInteger()] = {task};
      if (!refineGlobalMemoryOrder) {
        if (effect == "write" || effect == "opaque" || effect == "synchronize") {
          lastWrite = task; pendingReads.clear();
        } else if (effect == "read") pendingReads.push_back(task);
      }
      if (effect == "synchronize") lastFence = task;
    }
    failure = "supported block lacks a terminator"; return false;
  }
};
} // namespace

static llvm::json::Object expandEarlyLayoutExecutionImpl(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> programId, unsigned instanceBudget,
    uint64_t ownershipPointBudget, unsigned segmentBytes, unsigned maxLaneAccessBytes,
    bool includeControlEvents, bool exportOwnershipSlots,
    const EarlyMemoryVectorCaps *vectorCaps, bool scalarMemory,
    bool symbolicLoads, UniformLoadGuard guard, bool inputAlreadyVerified,
    std::optional<bool> scalarLoadNonnegative, bool validUniformBufferTranslation,
    const BufferRowActivity *rowActivity,
    std::vector<EarlyExecutionInstance> *nativeTasks, bool refineGlobalMemoryOrder,
    const BufferPredicateActivity *predicateActivity, bool programControlFlow,
    bool literalTrueScalarMask = false) {
  llvm::json::Object result{{"schema","early-expanded-execution-v1"},
      {"available",false},{"bounded_exact_expansion",true},
      {"instance_budget",int64_t(instanceBudget)},{"scheduler_implemented",false},
      {"loop_control_overhead_priced",false},{"score_available",false},
      {"control_events_exported",includeControlEvents},
      {"memory_policy","unknown-alias reads commute; writes/opaque effects ordered across regions and iterations; local_barrier is a conservative CTA scheduling fence"}};
  auto fail = [&](llvm::StringRef reason) {
    if (nativeTasks)
      nativeTasks->clear();
    result["failure"] = reason.str();
    return std::move(result);
  };
  if (nativeTasks)
    nativeTasks->clear();
  if (!instanceBudget || instanceBudget > 1000000) return fail("instance budget must be in [1,1000000]");
  if ((!programId.empty() && programId.size() != 3) || llvm::any_of(programId,[](int64_t n) { return n < 0; }))
    return fail("program id must be empty or three nonnegative integers");
  Expander expander{module,executionContext,declaredStage,programId,instanceBudget,
                    segmentBytes,maxLaneAccessBytes,ownershipPointBudget,includeControlEvents,
                    exportOwnershipSlots,vectorCaps,scalarMemory,symbolicLoads,
                    guard,inputAlreadyVerified,scalarLoadNonnegative,validUniformBufferTranslation,
                    rowActivity,predicateActivity,nativeTasks,refineGlobalMemoryOrder,programControlFlow,
                    literalTrueScalarMask};
  auto *initial = expander.scene({}); if (!initial) return fail(expander.failure);
  const llvm::json::Object *function = nullptr;
  for (auto &[id,row] : expander.nodes) if (row->getString("operation") == "tt.func") {
    if (function) return fail("one fully inlined function required"); function = row;
  }
  if (!function) return fail("one fully inlined function required");
  auto *entry = expander.block(*function->getInteger("id"), 0,
                               programControlFlow || !expander.fixedSuccessors.empty());
  if (!entry) return fail(expander.failure);
  Scope scope;
  for (auto &value : *entry->getArray("arguments")) scope.definitions.try_emplace(*value.getAsInteger());
  std::vector<Producers> returned;
  if (!expander.visit(*entry->getInteger("id"),scope,{}, {},returned)) return fail(expander.failure);
  llvm::json::Array scenes, dependencies;
  scenes.reserve(expander.cache.size());
  std::vector<Scene *> ordered(expander.cache.size());
  for (auto &[path,scene] : expander.cache) ordered[scene->index] = scene.get();
  for (auto *scene : ordered) {
    llvm::json::Object row{{"index",scene->index}};
    row["analysis"] = std::move(scene->report);
    if (scene->index) row["static_scene_index"] = int64_t(0);
    if (scene->index && expander.invariantMemory) row["memory_scene_index"]=int64_t(0);
    scenes.push_back(std::move(row));
  }
  for (const auto &ids : returned) dependencies.push_back(idsJSON(ids));
  result["available"] = true; result["input_sha256"] = expander.sourceSHA;
  result["total_scene_ownership_points"] = int64_t(expander.exportedPoints);
  result["total_scene_ownership_point_budget"] = int64_t(4194304);
  result["fresh_ownership_analyses"] = int64_t(1);
  result["fresh_memory_access_analyses"]=int64_t(expander.freshMemoryAnalyses);
  result["loop_scene_memory_reuse_proved"]=expander.invariantMemory;
  if (refineGlobalMemoryOrder) {
    result["memory_policy"] = "SSA and synchronization preserved; compare global storage and fixed-affine store ranges for ordinary memory effects";
    result["refined_global_memory_order"] = llvm::json::Object{
        {"proved_disjoint_storage_pairs_per_cta", expander.separatedStoragePairs},
        {"proved_disjoint_same_store_pairs_per_cta", expander.separatedStorePairs},
        {"bounded_history_fences_per_cta", expander.memoryHistoryFences},
        {"runtime_tensor_contents_used", false}};
  }
  result["uniform_cfg_edges_traversed"] = programControlFlow ? 0 :
      int64_t(expander.cfgEdgesTraversed) - expander.scalarLoadBranchTaken;
  if (programControlFlow)
    result["program_cfg_edges_traversed"] = int64_t(expander.cfgEdgesTraversed);
  if (expander.scalarLoadBranchTaken)
    result["scalar_load_branch_scenario"] = llvm::json::Object{
        {"operation", *expander.scalarLoadBranch},
        {"comparison_operation", expander.scalarLoadComparison},
        {"load_sign", *scalarLoadNonnegative ? "nonnegative" : "negative"},
        {"target_load_values_used", false}};
  result["static_fact_reuse_count"] = int64_t(ordered.size()-1);
  result["program_id"] = nullptr;
  if (!programId.empty()) {
    llvm::json::Array pid; for (auto n : programId) pid.push_back(n); result["program_id"] = std::move(pid);
  }
  if (!nativeTasks)
    result["tasks"] = std::move(expander.tasks);
  result["return_dependencies"] = std::move(dependencies);
  result["scene_reports"] = std::move(scenes);
  return result;
}
llvm::json::Object expandEarlyLayoutExecution(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> programId, unsigned instanceBudget,
    uint64_t ownershipPointBudget, unsigned segmentBytes, unsigned maxLaneAccessBytes,
    bool includeControlEvents, bool exportOwnershipSlots,
    const EarlyMemoryVectorCaps *vectorCaps, bool scalarMemory,
    bool symbolicLoads, UniformLoadGuard guard, bool inputAlreadyVerified,
    std::optional<bool> scalarLoadNonnegative, bool validUniformBufferTranslation,
    const BufferRowActivity *rowActivity,
    std::vector<EarlyExecutionInstance> *nativeTasks, bool refineGlobalMemoryOrder,
    const BufferPredicateActivity *predicateActivity) {
  return expandEarlyLayoutExecutionImpl(module, executionContext, declaredStage, programId, instanceBudget,
      ownershipPointBudget, segmentBytes, maxLaneAccessBytes, includeControlEvents,
      exportOwnershipSlots, vectorCaps, scalarMemory, symbolicLoads, guard,
      inputAlreadyVerified, scalarLoadNonnegative, validUniformBufferTranslation,
      rowActivity, nativeTasks, refineGlobalMemoryOrder, predicateActivity, false);
}
llvm::json::Object expandEarlyLayoutExecutionWithControl(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> programId, unsigned instanceBudget,
    uint64_t ownershipPointBudget, unsigned segmentBytes, unsigned maxLaneAccessBytes,
    bool includeControlEvents, bool exportOwnershipSlots,
    const EarlyMemoryVectorCaps *vectorCaps, bool scalarMemory,
    bool symbolicLoads, UniformLoadGuard guard, bool inputAlreadyVerified,
    std::optional<bool> scalarLoadNonnegative, bool validUniformBufferTranslation,
    const BufferRowActivity *rowActivity,
    std::vector<EarlyExecutionInstance> *nativeTasks, bool refineGlobalMemoryOrder,
    const BufferPredicateActivity *predicateActivity) {
  return expandEarlyLayoutExecutionImpl(module, executionContext, declaredStage, programId, instanceBudget,
      ownershipPointBudget, segmentBytes, maxLaneAccessBytes, includeControlEvents,
      exportOwnershipSlots, vectorCaps, scalarMemory, symbolicLoads, guard,
      inputAlreadyVerified, scalarLoadNonnegative, validUniformBufferTranslation,
      rowActivity, nativeTasks, refineGlobalMemoryOrder, predicateActivity, true);
}
llvm::json::Object expandEarlyLayoutExecutionWithOptions(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> programId, unsigned instanceBudget,
    uint64_t ownershipPointBudget, unsigned segmentBytes, unsigned maxLaneAccessBytes,
    bool includeControlEvents, bool exportOwnershipSlots,
    const EarlyMemoryVectorCaps *vectorCaps, bool scalarMemory,
    bool symbolicLoads, UniformLoadGuard guard, bool inputAlreadyVerified,
    std::optional<bool> scalarLoadNonnegative, bool validUniformBufferTranslation,
    const BufferRowActivity *rowActivity,
    std::vector<EarlyExecutionInstance> *nativeTasks, bool refineGlobalMemoryOrder,
    const BufferPredicateActivity *predicateActivity, bool programControlFlow,
    bool literalTrueScalarMask) {
  return expandEarlyLayoutExecutionImpl(module, executionContext, declaredStage, programId, instanceBudget,
      ownershipPointBudget, segmentBytes, maxLaneAccessBytes, includeControlEvents,
      exportOwnershipSlots, vectorCaps, scalarMemory, symbolicLoads, guard,
      inputAlreadyVerified, scalarLoadNonnegative, validUniformBufferTranslation,
      rowActivity, nativeTasks, refineGlobalMemoryOrder, predicateActivity, programControlFlow, literalTrueScalarMask);
}
} // namespace layoutdp
