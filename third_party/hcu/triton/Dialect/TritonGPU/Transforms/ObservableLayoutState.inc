// Eliminate only unobservable pure computations and structured SSA fields.
// All memory effects, control predicates/bounds, ABI arguments and live numeric
// operations retain their original order, types and attributes.
namespace {
struct ObservableStateFacts {
  llvm::DenseSet<Value> values;
  llvm::DenseSet<Operation *> operations;
  SmallVector<Value> pending;

  void require(Value value) {
    if (value && values.insert(value).second) pending.push_back(value);
  }

  void retain(Operation *op) {
    if (!operations.insert(op).second) return;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      require(loop.getLowerBound()); require(loop.getUpperBound()); require(loop.getStep());
    } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
      require(branch.getCondition());
    } else if (auto condition = dyn_cast<scf::ConditionOp>(op)) {
      require(condition.getCondition());
    } else if (!isa<scf::WhileOp, scf::YieldOp>(op)) {
      for (Value value : op->getOperands()) require(value);
      // Non-SCF regions are copied intact. Include implicit captures as well
      // as explicit operands; no region ABI is guessed from matching ranks.
      for (Region &region : op->getRegions())
        region.walk([&](Operation *nested) {
          operations.insert(nested);
          for (Value value : nested->getOperands()) require(value);
        });
    }
    for (Operation *parent = op->getParentOp(); parent; parent = parent->getParentOp()) {
      if (isa<ModuleOp, triton::FuncOp>(parent)) break;
      retain(parent);
    }
  }

  explicit ObservableStateFacts(ArrayRef<Operation *> source) {
    for (Operation *op : source) {
      if (isa<ModuleOp, triton::FuncOp, scf::YieldOp>(op)) continue;
      if (isa<scf::ForOp, scf::IfOp, scf::WhileOp, scf::ConditionOp,
              triton::ReturnOp>(op) || !isMemoryEffectFree(op))
        retain(op);
    }
    for (size_t cursor = 0; cursor < pending.size(); ++cursor) {
      Value value = pending[cursor];
      SmallVector<Value> inputs;
      SmallVector<unsigned> abiRoots;
      // This is the same exact per-field SCF dependence used by provenance,
      // traversed backwards. Cycles terminate by the complete Value identity.
      sourceRootInputs(value, inputs, abiRoots);
      for (Value input : inputs) require(input);
      if (Operation *producer = value.getDefiningOp()) retain(producer);
    }
  }
};

struct ObservableStateCloner {
  ObservableStateFacts &facts;
  llvm::DenseMap<Operation *, std::string> &ids;
  IRMapping mapping;
  Array groups, removed;
  bool complete = true;

  Value mapped(Value value) {
    if (!mapping.contains(value)) {
      complete = false;
      return value;
    }
    return mapping.lookup(value);
  }

  SmallVector<unsigned> resultFields(Operation *op) {
    SmallVector<unsigned> keep;
    for (auto result : llvm::enumerate(op->getResults()))
      if (facts.values.contains(result.value())) keep.push_back(result.index());
    return keep;
  }

  void record(Operation *op, StringRef channel, unsigned count,
              ArrayRef<unsigned> keep) {
    if (keep.size() == count) return;
    Array retained;
    for (unsigned index : keep) retained.push_back(static_cast<int64_t>(index));
    groups.push_back(Object{{"operation", ids.lookup(op)},
        {"name", op->getName().getStringRef().str()}, {"channel", channel.str()},
        {"original_fields", static_cast<int64_t>(count)},
        {"retained_fields", std::move(retained)},
        {"backwards_effect_and_control_liveness", true}});
  }

  void body(Block &source, Block &destination) {
    OpBuilder builder(destination.getParentOp()->getContext());
    while (!destination.empty()) destination.back().erase();
    builder.setInsertionPointToEnd(&destination);
    for (Operation &op : source.without_terminator()) clone(&op, builder);
  }

  void yield(Block &source, Block &destination, ArrayRef<unsigned> keep) {
    OpBuilder builder(destination.getParentOp()->getContext());
    builder.setInsertionPointToEnd(&destination);
    SmallVector<Value> operands;
    for (unsigned index : keep) operands.push_back(mapped(source.getTerminator()->getOperand(index)));
    scf::YieldOp::create(builder, source.getTerminator()->getLoc(), operands);
  }

  void clone(Operation *op, OpBuilder &builder) {
    if (!facts.operations.contains(op)) {
      // A discarded operation must be pure, with no demanded result. Keep
      // this check at the rewrite boundary rather than trusting diagnostics.
      if (!isMemoryEffectFree(op) || llvm::any_of(op->getResults(),
              [&](Value value) { return facts.values.contains(value); })) {
        complete = false;
        return;
      }
      removed.push_back(Object{{"operation", ids.lookup(op)},
          {"name", op->getName().getStringRef().str()}, {"effect_free", true}});
      return;
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      SmallVector<unsigned> keep;
      SmallVector<Value> initial;
      for (unsigned i = 0; i < loop.getNumResults(); ++i)
        if (facts.values.contains(loop.getResult(i)) ||
            facts.values.contains(loop.getRegionIterArg(i))) {
          keep.push_back(i); initial.push_back(mapped(loop.getInitArgs()[i]));
        }
      auto next = scf::ForOp::create(builder, loop.getLoc(), mapped(loop.getLowerBound()),
                                    mapped(loop.getUpperBound()), mapped(loop.getStep()), initial);
      next->setAttrs(loop->getAttrs());
      mapping.map(loop.getInductionVar(), next.getInductionVar());
      for (auto field : llvm::enumerate(keep)) {
        mapping.map(loop.getRegionIterArg(field.value()), next.getRegionIterArg(field.index()));
        mapping.map(loop.getResult(field.value()), next.getResult(field.index()));
      }
      body(*loop.getBody(), *next.getBody());
      yield(*loop.getBody(), *next.getBody(), keep);
      record(op, "for.iter_args", loop.getNumResults(), keep);
      return;
    }
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      auto keep = resultFields(op);
      SmallVector<Type> types;
      for (unsigned index : keep) types.push_back(branch.getResult(index).getType());
      bool hasElse = !branch.getElseRegion().empty();
      auto next = scf::IfOp::create(builder, branch.getLoc(), types,
                                   mapped(branch.getCondition()), hasElse);
      next->setAttrs(branch->getAttrs());
      for (auto field : llvm::enumerate(keep))
        mapping.map(branch.getResult(field.value()), next.getResult(field.index()));
      body(branch.getThenRegion().front(), next.getThenRegion().front());
      yield(branch.getThenRegion().front(), next.getThenRegion().front(), keep);
      if (hasElse) {
        body(branch.getElseRegion().front(), next.getElseRegion().front());
        yield(branch.getElseRegion().front(), next.getElseRegion().front(), keep);
      }
      record(op, "if.results", branch.getNumResults(), keep);
      return;
    }
    if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      // Before/init/yield and condition/after/result are distinct ABIs. They
      // can have different arities and types, and are never zipped together.
      SmallVector<unsigned> before, after;
      SmallVector<Value> initial;
      SmallVector<Type> beforeTypes, afterTypes;
      SmallVector<Location> beforeLocations, afterLocations;
      for (auto argument : llvm::enumerate(loop.getBeforeArguments()))
        if (facts.values.contains(argument.value())) {
          before.push_back(argument.index());
          initial.push_back(mapped(loop.getOperand(argument.index())));
          beforeTypes.push_back(argument.value().getType());
          beforeLocations.push_back(argument.value().getLoc());
        }
      for (unsigned i = 0; i < loop.getNumResults(); ++i)
        if (facts.values.contains(loop.getResult(i)) ||
            facts.values.contains(loop.getAfterArguments()[i])) {
          after.push_back(i); afterTypes.push_back(loop.getResult(i).getType());
          afterLocations.push_back(loop.getAfterArguments()[i].getLoc());
        }
      auto next = scf::WhileOp::create(builder, loop.getLoc(), afterTypes, initial);
      next->setAttrs(loop->getAttrs());
      OpBuilder regionBuilder(op->getContext());
      regionBuilder.createBlock(&next.getBefore(), {}, beforeTypes, beforeLocations);
      regionBuilder.createBlock(&next.getAfter(), {}, afterTypes, afterLocations);
      for (auto field : llvm::enumerate(before))
        mapping.map(loop.getBeforeArguments()[field.value()], next.getBeforeArguments()[field.index()]);
      for (auto field : llvm::enumerate(after)) {
        mapping.map(loop.getAfterArguments()[field.value()], next.getAfterArguments()[field.index()]);
        mapping.map(loop.getResult(field.value()), next.getResult(field.index()));
      }
      body(loop.getBefore().front(), next.getBefore().front());
      auto condition = cast<scf::ConditionOp>(loop.getBefore().front().getTerminator());
      SmallVector<Value> forwarded;
      for (unsigned index : after) forwarded.push_back(mapped(condition.getArgs()[index]));
      regionBuilder.setInsertionPointToEnd(&next.getBefore().front());
      scf::ConditionOp::create(regionBuilder, condition.getLoc(), mapped(condition.getCondition()), forwarded);
      body(loop.getAfter().front(), next.getAfter().front());
      yield(loop.getAfter().front(), next.getAfter().front(), before);
      record(op, "while.before", loop.getNumOperands(), before);
      record(op, "while.after", loop.getNumResults(), after);
      return;
    }
    // Other regions are retained intact. Their captures were conservatively
    // included by ObservableStateFacts::retain.
    builder.clone(*op, mapping);
  }
};
} // namespace

llvm::Expected<HcuStaticPackingResult> canonicalizeHcuObservableState(ModuleOp module) {
  if (failed(verify(module)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Observable-state input failed verification");
  OwningOpRef<ModuleOp> storage(cast<ModuleOp>(module->clone()));
  ModuleOp clone = *storage;
  SmallVector<Operation *> source;
  std::function<void(Operation *)> collect = [&](Operation *op) {
    source.push_back(op);
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Operation &nested : block) collect(&nested);
  };
  collect(clone);
  SmallVector<triton::FuncOp> functions;
  bool supported = true;
  for (Operation *op : source) {
    if (auto function = dyn_cast<triton::FuncOp>(op)) functions.push_back(function);
    if (isa<cf::BranchOp, cf::CondBranchOp>(op)) supported = false;
  }
  supported &= functions.size() == 1 && !functions.front().getBody().empty() &&
               llvm::hasSingleElement(functions.front().getBody());
  Object proof{{"schema", "hcu-observable-layout-state.v1"},
      {"source_fingerprint", hcuLayoutModuleFingerprint(module)},
      {"supported", supported}, {"memory_effects_preserved", true},
      {"control_bounds_predicates_and_order_preserved", true},
      {"live_types_and_numeric_operations_preserved", true},
      {"layout_resource_bits_normalized", false}, {"gpu_correctness_checked", false}};
  if (!supported) {
    proof["reason"] = "requires one single-block Triton kernel and structured control flow";
    proof["groups"] = Array{}; proof["removed_pure_operations"] = Array{};
    proof["transformed_fingerprint"] = hcuLayoutModuleFingerprint(clone);
    return HcuStaticPackingResult{storage.release(), llvm::formatv("{0}", llvm::json::Value(std::move(proof))).str()};
  }
  llvm::DenseMap<Operation *, std::string> ids;
  for (auto op : llvm::enumerate(source)) ids[op.value()] = "op" + std::to_string(op.index());
  ObservableStateFacts facts(source);
  bool changes = false;
  for (Operation *op : source) {
    if (!isa<ModuleOp, triton::FuncOp, scf::YieldOp, scf::ConditionOp>(op) &&
        !facts.operations.contains(op)) changes = true;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      for (unsigned i = 0; i < loop.getNumResults(); ++i)
        if (!facts.values.contains(loop.getResult(i)) &&
            !facts.values.contains(loop.getRegionIterArg(i))) changes = true;
    } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
      for (Value result : branch.getResults())
        if (!facts.values.contains(result)) changes = true;
    } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      for (Value argument : loop.getBeforeArguments())
        if (!facts.values.contains(argument)) changes = true;
      for (unsigned i = 0; i < loop.getNumResults(); ++i)
        if (!facts.values.contains(loop.getResult(i)) &&
            !facts.values.contains(loop.getAfterArguments()[i])) changes = true;
    }
  }
  proof["changed"] = changes;
  if (!changes) {
    proof["groups"] = Array{}; proof["removed_pure_operations"] = Array{};
    proof["transformed_fingerprint"] = hcuLayoutModuleFingerprint(clone);
    return HcuStaticPackingResult{storage.release(), llvm::formatv("{0}", llvm::json::Value(std::move(proof))).str()};
  }
  ObservableStateCloner rewriter{facts, ids};
  auto function = functions.front();
  Block &original = function.getBody().front();
  auto *replacement = new Block();
  function.getBody().push_back(replacement);
  for (BlockArgument argument : original.getArguments())
    rewriter.mapping.map(argument, replacement->addArgument(argument.getType(), argument.getLoc()));
  OpBuilder builder(module.getContext());
  builder.setInsertionPointToEnd(replacement);
  for (Operation &op : original) rewriter.clone(&op, builder);
  if (!rewriter.complete)
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Incomplete observable-state dependency mapping");
  // Prove there are no accidental captures of the old body before erasing it.
  bool foreign = false;
  for (Operation &op : *replacement)
    op.walk([&](Operation *nested) {
      for (Value value : nested->getOperands()) {
        Operation *definition = value.getDefiningOp();
        if (definition && original.findAncestorOpInBlock(*definition)) foreign = true;
        if (auto argument = dyn_cast<BlockArgument>(value)) {
          if (argument.getOwner() == &original) foreign = true;
          Operation *owner = argument.getOwner()->getParentOp();
          if (owner && original.findAncestorOpInBlock(*owner)) foreign = true;
        }
      }
    });
  if (foreign)
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Observable-state rewrite retained an old SSA capture");
  original.erase();
  if (failed(verify(clone)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Observable-state output failed verification");
  proof["groups"] = std::move(rewriter.groups);
  proof["removed_pure_operations"] = std::move(rewriter.removed);
  proof["transformed_fingerprint"] = hcuLayoutModuleFingerprint(clone);
  return HcuStaticPackingResult{storage.release(), llvm::formatv("{0}", llvm::json::Value(std::move(proof))).str()};
}
