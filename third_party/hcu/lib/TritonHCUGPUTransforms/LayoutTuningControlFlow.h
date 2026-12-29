// Implementation is included inside LayoutTuningAnalyticAccess.cpp. It shares
// the exact integer evaluator used by address and loop scenario analysis.
namespace {
struct VisitRange {
  int64_t lower = 0;
  std::optional<int64_t> upper = 0;
};

VisitRange addVisits(VisitRange a, VisitRange b) {
  return {a.lower + b.lower, a.upper && b.upper
      ? std::optional<int64_t>(*a.upper + *b.upper) : std::nullopt};
}

VisitRange chooseVisits(VisitRange a, VisitRange b) {
  return {std::min(a.lower, b.lower), a.upper && b.upper
      ? std::optional<int64_t>(std::max(*a.upper, *b.upper)) : std::nullopt};
}

using VisitKey = std::pair<unsigned, int>; // -1: operation; 0/1: branch arm.
using Decision = std::array<int64_t, 5>; // op, kind, outcome or lo, hi, step.

struct ControlWork {
  std::map<VisitKey, VisitRange> visits;
  VisitRange total;
  std::vector<Decision> trace;
  bool deterministic = true;

  void count(unsigned operation) {
    visits[{operation, -1}] = addVisits(visits[{operation, -1}], {1, 1});
    total = addVisits(total, {1, 1});
  }
  void branch(unsigned operation, bool taken, int kind) {
    auto &range = visits[{operation, int(taken)}];
    range = addVisits(range, {1, 1});
    if (deterministic) trace.push_back({operation, kind, taken, 0, 0});
  }
  void sequence(ControlWork next) {
    for (auto [key, value] : next.visits)
      visits[key] = addVisits(visits[key], value);
    total = addVisits(total, next.total);
    deterministic &= next.deterministic;
    if (deterministic)
      trace.insert(trace.end(), next.trace.begin(), next.trace.end());
    else
      trace.clear();
  }
  static ControlWork alternative(ControlWork a, ControlWork b) {
    ControlWork result;
    result.deterministic = false;
    result.total = chooseVisits(a.total, b.total);
    for (auto [key, range] : a.visits)
      result.visits[key] = chooseVisits(range, b.visits[key]);
    for (auto [key, range] : b.visits)
      if (!result.visits.count(key)) result.visits[key] = chooseVisits({}, range);
    return result;
  }
};

struct NativeControlAnalysis {
  const LayoutExecutionContext &context;
  const llvm::DenseMap<Operation *, unsigned> &ids;
  uint64_t remainingVisits = 4000000;
  llvm::DenseSet<Block *> activeBlocks;
  std::map<unsigned, std::string> unresolved;
  std::string failure;
  bool scoreSupported = true;

  ControlWork walk(Block &block, const EarlyLayoutScenario &scenario, unsigned depth = 0) {
    ControlWork work;
    if (depth > 64 || !activeBlocks.insert(&block).second) {
      failure = "cyclic or deeply nested control requires a separate proof";
      return work;
    }
    auto leave = llvm::make_scope_exit([&] { activeBlocks.erase(&block); });
    IndexEvaluator evaluator(context, scenario);
    for (Operation &op : block) {
      if (!remainingVisits || !failure.empty()) {
        if (failure.empty()) failure = "control flow analysis visit budget exceeded";
        return work;
      }
      --remainingVisits;
      if (work.trace.size() > 16384) {
        failure = "per-CTA control trace budget exceeded";
        return work;
      }
      if (isa<scf::YieldOp, tt::ReturnOp>(&op)) break;
      const auto id = ids.lookup(&op);
      work.count(id);
      if (auto branch = dyn_cast<scf::IfOp>(&op)) {
        auto chosen = evaluator.integer(branch.getCondition(), {});
        auto arm = [&](bool taken) {
          ControlWork result;
          result.branch(id, taken, 0);
          Region &region = taken ? branch.getThenRegion() : branch.getElseRegion();
          if (!region.empty()) {
            if (!region.hasOneBlock()) failure = "if arm has multiple blocks";
            else result.sequence(walk(region.front(), scenario, depth + 1));
          }
          return result;
        };
        if (chosen) work.sequence(arm(!chosen->isZero()));
        else {
          unresolved[id] = "condition not proved from bound integer SSA";
          work.sequence(ControlWork::alternative(arm(true), arm(false)));
        }
      } else if (auto branch = dyn_cast<cf::CondBranchOp>(&op)) {
        auto chosen = evaluator.integer(branch.getCondition(), {});
        auto arm = [&](bool taken) {
          ControlWork result;
          result.branch(id, taken, 1);
          auto *target = taken ? branch.getTrueDest() : branch.getFalseDest();
          if (target->getNumArguments()) {
            scoreSupported = false;
            unresolved[id] = "CFG block argument value binding unsupported";
          }
          result.sequence(walk(*target, scenario, depth + 1));
          return result;
        };
        if (chosen) work.sequence(arm(!chosen->isZero()));
        else {
          unresolved[id] = "condition not proved from bound integer SSA";
          work.sequence(ControlWork::alternative(arm(true), arm(false)));
        }
        break;
      } else if (auto branch = dyn_cast<cf::BranchOp>(&op)) {
        auto *target = branch.getDest();
        if (target->getNumArguments()) {
          scoreSupported = false;
          unresolved[id] = "CFG block argument value binding unsupported";
        }
        work.sequence(walk(*target, scenario, depth + 1));
        break;
      } else if (auto loop = dyn_cast<scf::ForOp>(&op)) {
        auto lower = evaluator.integer(loop.getLowerBound(), {});
        auto upper = evaluator.integer(loop.getUpperBound(), {});
        auto step = evaluator.integer(loop.getStep(), {});
        if (loop->hasAttr("unsignedCmp") || !lower || !upper || !step || step->getSExtValue() <= 0) {
          unresolved[id] = "loop count or positive signed step unresolved";
          work.sequence(unknownLoopBody(&op));
          continue;
        }
        int64_t lo = lower->getSExtValue(), hi = upper->getSExtValue(), stride = step->getSExtValue();
        auto distance = __int128(hi) - lo;
        auto trips = distance <= 0 ? 0 : (distance + stride - 1) / stride;
        if (trips > 4096 || __int128(lo) + trips * stride >
              llvm::APInt::getSignedMaxValue(lower->getBitWidth()).getSExtValue()) {
          unresolved[id] = "loop expansion budget or final signed IV bound unproved";
          work.sequence(unknownLoopBody(&op));
          continue;
        }
        if (work.deterministic) work.trace.push_back({id, 2, lo, hi, stride});
        for (int64_t i = 0; i < trips; ++i) {
          int64_t delta, iv;
          if (llvm::MulOverflow(i, stride, delta) || llvm::AddOverflow(lo, delta, iv)) {
            failure = "loop IV expansion exceeds supported signed arithmetic";
            return work;
          }
          EarlyLayoutScenario child = scenario;
          child.loopInductions.try_emplace(loop.getInductionVar(),
                                          llvm::APInt(lower->getBitWidth(), iv, true));
          child.loopIterations.try_emplace(loop, i);
          work.sequence(walk(*loop.getBody(), child, depth + 1));
          if (!failure.empty()) return work;
          if (work.trace.size() > 16384) {
            failure = "per-CTA control trace budget exceeded";
            return work;
          }
        }
      } else if (isa<scf::WhileOp>(&op)) {
        unresolved[id] = "while termination and iteration count unresolved";
        work.sequence(unknownLoopBody(&op));
      } else if (op.getNumSuccessors() || op.getName().getDialectNamespace() == "cf" ||
                 (op.getNumRegions() && !isa<tt::ReduceOp, tt::ScanOp>(&op))) {
        failure = "unrecognized control or region operation";
        return work;
      }
    }
    return work;
  }

  ControlWork unknownLoopBody(Operation *loop) {
    ControlWork work;
    work.deterministic = false;
    work.total.upper = std::nullopt;
    loop->walk([&](Operation *op) {
      if (!remainingVisits) {
        failure = "unknown loop body analysis visit budget exceeded";
        return;
      }
      --remainingVisits;
      if (op == loop || isa<scf::YieldOp, scf::ConditionOp, tt::ReturnOp>(op)) return;
      if (op->getParentOfType<tt::ReduceOp>() || op->getParentOfType<tt::ScanOp>()) return;
      auto id = ids.lookup(op);
      work.visits[{id, -1}] = {0, std::nullopt};
      if (isa<scf::IfOp, cf::CondBranchOp>(op)) {
        work.visits[{id, 0}] = {0, std::nullopt};
        work.visits[{id, 1}] = {0, std::nullopt};
      }
    });
    return work;
  }
};

llvm::json::Object exportVisitRange(VisitRange range) {
  return llvm::json::Object{{"lower", range.lower},
      {"upper", range.upper ? llvm::json::Value(*range.upper) : llvm::json::Value(nullptr)}};
}
}

static EarlyControlFlowAnalysis analyzeEarlyControlFlowImpl(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid, int64_t total, bool diagnoseLoopOnly) {
  EarlyControlFlowAnalysis result;
  llvm::DenseMap<Operation *, unsigned> ids;
  llvm::SmallVector<Operation *> operations;
  tt::FuncOp function;
  unsigned functions = 0;
  bool structuredBranch = false, hasLoops = false;
  llvm::SmallVector<Operation *> cfgOperations;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    ids[op] = operations.size(); operations.push_back(op);
    if (auto func = dyn_cast<tt::FuncOp>(op)) { function = func; ++functions; }
    structuredBranch |= isa<scf::IfOp, scf::WhileOp>(op);
    hasLoops |= isa<scf::ForOp>(op);
    if (op->getName().getDialectNamespace() == "cf" || op->getNumSuccessors())
      cfgOperations.push_back(op);
  });
  // Keep successful ordinary loop expansions and uniform CFG proofs on
  // their existing scheduling path. They can use repeated grid templates
  // and do not require a per-CTA trace or independent memory sweep.
  result.applicable = structuredBranch || (diagnoseLoopOnly && hasLoops);
  if (!result.applicable && !cfgOperations.empty()) {
    auto existing = proveEarlyUniformCFGEdges(module, context);
    result.applicable = llvm::any_of(cfgOperations, [&](Operation *op) {
      return !existing.successors.contains(op);
    });
  }
  if (!result.applicable) return result;
  auto &evidence = result.evidence;
  evidence = llvm::json::Object{{"schema", "hcu-cta-control-flow-v1"},
      {"status", "unavailable"}, {"grid_ctas", total},
      {"operation_identity", "early-module-preorder"},
      {"cta_order", "x-fast"}, {"runtime_tensor_contents_used", false},
      {"branch_probabilities_used", false}, {"candidate_timings_used", false},
      {"visit_unit", "per-CTA IR operation occurrences, excluding yields/returns and collective combiner internals"},
      {"bounds_policy", "conditional on completing execution; sequence adds, mutually exclusive alternatives take min/max; unknown correlation retained conservatively"}};
  auto fail = [&](llvm::StringRef reason) { evidence["failure"] = reason.str(); };
  if (!context.valid() || context.launchGrid() != grid || grid.size() != 3 ||
      total <= 0 || total > 65536 || functions != 1 || function.getBody().empty() || operations.size() > 4096) {
    fail("control proof needs a bound exact grid of at most 65536 CTAs and one function within operation budget");
    return result;
  }
  int64_t checkedTotal = 1;
  for (auto extent : grid) {
    if (extent <= 0 || checkedTotal > total / extent) {
      fail("invalid control proof grid product"); return result;
    }
    checkedTotal *= extent;
  }
  if (checkedTotal != total) { fail("control proof grid product mismatch"); return result; }
  NativeControlAnalysis analysis{context, ids};
  EarlyStaticLoopGroups groups;
  std::map<std::vector<Decision>, unsigned> groupIndices;
  llvm::json::Array classRows;
  size_t classDecisionCount = 0;
  ControlWork whole;
  for (int64_t cta = 0; cta < total; ++cta) {
    EarlyLayoutScenario scenario;
    scenario.programControlFlow = true;
    scenario.programId = std::array<int64_t, 3>{cta % grid[0], (cta / grid[0]) % grid[1],
                                                cta / (grid[0] * grid[1])};
    auto work = analysis.walk(function.getBody().front(), scenario);
    if (!analysis.failure.empty()) {
      evidence["analyzed_ctas"] = cta;
      fail(analysis.failure); return result;
    }
    // The whole-grid interval is accumulated over CTAs. Program IDs are
    // exact, but unconstrained dynamic input may couple choices across CTAs.
    for (auto [key, range] : work.visits) whole.visits[key] = addVisits(whole.visits[key], range);
    whole.total = addVisits(whole.total, work.total);
    whole.deterministic &= work.deterministic;
    if (!whole.deterministic || !analysis.scoreSupported) continue;
    auto [group, inserted] = groupIndices.try_emplace(work.trace, groupIndices.size());
    if (inserted) {
      classDecisionCount += work.trace.size();
      if (groupIndices.size() > 1024 || classDecisionCount > 16384) {
        fail("control scenario class or trace export budget exceeded"); return result;
      }
      groups.groupSizes.push_back(0);
      llvm::json::Array trace;
      for (auto decision : work.trace) {
        auto [id, kind, value, upper, step] = decision;
        llvm::json::Object row{{"operation", id}, {"kind", kind == 0 ? "scf.if" : kind == 1 ? "cf.cond_br" : "scf.for"}};
        if (kind == 2) {
          row["lower"] = value; row["upper"] = upper; row["step"] = step;
        } else row["then_or_true"] = bool(value);
        trace.push_back(std::move(row));
      }
      classRows.push_back(llvm::json::Object{{"id", int64_t(group->second)},
          {"representative_cta", cta}, {"control_trace", std::move(trace)},
          {"operation_visits_per_cta", work.total.lower}});
    }
    groups.groupOfCTA.push_back(group->second);
    ++groups.groupSizes[group->second];
  }
  evidence["analyzed_ctas"] = total;
  evidence["operation_visit_bounds"] = exportVisitRange(whole.total);
  llvm::json::Array operationRows, branchRows, serviceEvents, openRows;
  for (unsigned id = 0; id < operations.size(); ++id) {
    Operation *op = operations[id];
    if (!isa<ModuleOp, tt::FuncOp, scf::YieldOp, scf::ConditionOp, tt::ReturnOp>(op) &&
        !op->getParentOfType<tt::ReduceOp>() && !op->getParentOfType<tt::ScanOp>()) {
      auto row = exportVisitRange(whole.visits[{id, -1}]);
      row["operation"] = int64_t(id); row["name"] = op->getName().getStringRef().str();
      operationRows.push_back(std::move(row));
    }
    if (isa<scf::IfOp, cf::CondBranchOp>(op)) {
      auto condition = op->getOperand(0);
      auto row = llvm::json::Object{{"operation", int64_t(id)},
          {"true_visits", exportVisitRange(whole.visits[{id, 1}])},
          {"false_visits", exportVisitRange(whole.visits[{id, 0}])},
          {"direct_read_dependency", hasEarlyDataDependency(condition)}};
      if (auto *producer = condition.getDefiningOp())
        row["condition_producer"] = int64_t(ids.lookup(producer));
      else if (auto argument = dyn_cast<BlockArgument>(condition))
        row["condition_block_argument"] = int64_t(argument.getArgNumber());
      branchRows.push_back(std::move(row));
      if (auto branch = dyn_cast<scf::IfOp>(op)) {
        auto enter = exportVisitRange(whole.visits[{id, -1}]);
        enter["operation"] = int64_t(id); enter["semantic"] = "scf.if.enter";
        serviceEvents.push_back(std::move(enter));
        auto exits = branch.getElseRegion().empty() ? whole.visits[{id, 1}]
                                                    : whole.visits[{id, -1}];
        auto exit = exportVisitRange(exits);
        exit["operation"] = int64_t(id); exit["semantic"] = "scf.if.exit";
        serviceEvents.push_back(std::move(exit));
      }
    }
  }
  for (auto [id, reason] : analysis.unresolved)
    openRows.push_back(llvm::json::Object{{"operation", int64_t(id)}, {"reason", std::move(reason)}});
  evidence["operations"] = std::move(operationRows);
  evidence["branches"] = std::move(branchRows);
  evidence["structured_branch_service_visit_bounds"] = std::move(serviceEvents);
  evidence["unresolved_controls"] = std::move(openRows);
  if (!whole.deterministic || !analysis.scoreSupported) {
    evidence["status"] = "bounded_incomparable";
    evidence["failure"] = "control path or supported value binding could not be proved for every CTA";
    return result;
  }
  llvm::json::Array runs;
  for (int64_t start = 0; start < total;) {
    auto group = groups.groupOfCTA[start];
    auto end = start + 1;
    while (end < total && groups.groupOfCTA[end] == group) ++end;
    runs.push_back(llvm::json::Array{start, end - start, int64_t(group)});
    start = end;
  }
  for (auto [id, row] : llvm::enumerate(classRows))
    (*row.getAsObject())["cta_count"] = int64_t(groups.groupSizes[id]);
  evidence["status"] = "exact_cta_paths";
  evidence["classes"] = std::move(classRows);
  evidence["cta_class_runs_start_count_class"] = std::move(runs);
  result.groups = std::move(groups);
  return result;
}

EarlyControlFlowAnalysis analyzeEarlyControlFlow(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid, int64_t total) {
  return analyzeEarlyControlFlowImpl(module, context, grid, total, false);
}

EarlyControlFlowAnalysis diagnoseEarlyLoopControl(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid, int64_t total) {
  return analyzeEarlyControlFlowImpl(module, context, grid, total, true);
}
