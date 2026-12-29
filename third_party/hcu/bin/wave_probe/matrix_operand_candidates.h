// Matrix input and write-out layout alternatives for the Wave probe.
//
// Retype a connected SSA component, including corresponding scf.for ports,
// around a real dot operand. The dot's conversion destination is a boundary.
// Neither its operation nor any operation's attributes, other than a constant's
// typed value, are modified. The normal compiler still verifies and prices it.

namespace {

constexpr unsigned maxMatrixOperandProposals = 3;
constexpr unsigned maxMatrixInputProposals = 2;
constexpr unsigned maxMatrixOperandAttempts = 8;
constexpr unsigned maxMatrixResultTraceValues = 128;

using ValueComponent = llvm::SetVector<Value>;

static bool isMatrixComponentType(Type type, ttg::BlockedEncodingAttr layout) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.hasStaticShape() && blocked(type) == layout &&
         (tensor.getRank() == 2 || tensor.getRank() == 1);
}

static bool appendMatrixLoopPort(scf::ForOp loop, Value touched,
                                 ttg::BlockedEncodingAttr layout,
                                 ValueComponent &component) {
  auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
  if (!yield)
    return false;
  bool found = false;
  for (auto [init, arg, carried, result] :
       llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(),
                 yield.getOperands(), loop.getResults())) {
    SmallVector<Value, 4> ports{init, arg, carried, result};
    if (!llvm::is_contained(ports, touched))
      continue;
    if (!isMatrixComponentType(init.getType(), layout) ||
        !llvm::all_of(ports, [&](Value value) {
          return value.getType() == init.getType();
        }))
      return false;
    component.insert(ports.begin(), ports.end());
    found = true;
  }
  return found;
}

static bool appendMatrixOperation(Operation *op, Value touched,
                                 ttg::BlockedEncodingAttr layout,
                                 ValueComponent &component,
                                 Operation *targetStore) {
  // An explicit layout conversion relates values with independently specified
  // layouts. Changing its source does not require changing its consumer.
  if (isa<ttg::ConvertLayoutOp>(op))
    return true;
  if (auto loop = dyn_cast<scf::ForOp>(op))
    return appendMatrixLoopPort(loop, touched, layout, component);
  if (auto yield = dyn_cast<scf::YieldOp>(op)) {
    auto loop = dyn_cast<scf::ForOp>(yield->getParentOp());
    return loop && appendMatrixLoopPort(loop, touched, layout, component);
  }
  if (op->getNumRegions() || op->getNumSuccessors())
    return false;

  if (auto load = dyn_cast<tt::LoadOp>(op)) {
    auto ptr = dyn_cast<RankedTensorType>(load.getPtr().getType());
    auto element = ptr ? dyn_cast<tt::PointerType>(ptr.getElementType())
                       : tt::PointerType();
    if (!element || element.getAddressSpace() != 1 || load.getIsVolatile())
      return false;
  } else if (auto store = dyn_cast<tt::StoreOp>(op)) {
    auto ptr = dyn_cast<RankedTensorType>(store.getPtr().getType());
    auto element = ptr ? dyn_cast<tt::PointerType>(ptr.getElementType())
                       : tt::PointerType();
    if (op != targetStore || !element || element.getAddressSpace() != 1 ||
        ptr.getRank() != 2)
      return false;
  } else if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
    if (!isa<DenseElementsAttr>(constant.getValue()))
      return false;
  } else if (!isa<tt::MakeRangeOp, tt::SplatOp, tt::AddPtrOp, tt::BitcastOp,
                  tt::BroadcastOp, tt::ExpandDimsOp>(op) &&
             !(op->hasTrait<OpTrait::Elementwise>() &&
               (op->getName().getDialectNamespace() == "arith" ||
                op->getName().getDialectNamespace() == "math"))) {
    return false;
  }

  SmallVector<Value> ports(op->getOperands());
  ports.append(op->result_begin(), op->result_end());
  for (Value value : ports) {
    if (!isa<RankedTensorType>(value.getType()))
      continue;
    if (!isMatrixComponentType(value.getType(), layout))
      return false;
    component.insert(value);
  }
  return true;
}

static bool collectMatrixOperandComponent(Value source,
                                         ttg::BlockedEncodingAttr layout,
                                         ValueComponent &component,
                                         Operation *targetStore) {
  component.insert(source);
  for (size_t i = 0; i < component.size(); ++i) {
    Value value = component[i];
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      auto loop = dyn_cast<scf::ForOp>(argument.getOwner()->getParentOp());
      if (!loop || !appendMatrixLoopPort(loop, value, layout, component))
        return false;
    } else if (!appendMatrixOperation(value.getDefiningOp(), value, layout,
                                      component, targetStore)) {
      return false;
    }
    for (Operation *user : value.getUsers())
      if (!appendMatrixOperation(user, value, layout, component, targetStore))
        return false;
  }
  return true;
}

static Value matrixOperandSource(Operation *dot, unsigned index) {
  Value operand = dot->getOperand(index);
  auto type = dyn_cast<RankedTensorType>(operand.getType());
  auto encoding = type ? dyn_cast_or_null<ttg::DotOperandEncodingAttr>(type.getEncoding())
                       : ttg::DotOperandEncodingAttr();
  if (!encoding || encoding.getOpIdx() != index)
    return {};
  auto conversion = operand.getDefiningOp<ttg::ConvertLayoutOp>();
  if (!conversion)
    return {};
  Value source = conversion.getSrc();
  auto from = dyn_cast<RankedTensorType>(source.getType());
  if (!from || from.getRank() != 2 || !from.hasStaticShape() ||
      !isa_and_nonnull<ttg::BlockedEncodingAttr>(from.getEncoding()) ||
      from.getShape() != type.getShape() || from.getElementType() != type.getElementType())
    return {};
  return source;
}

static Operation *uniqueMatrixProducer(Value sink) {
  ValueComponent upstream;
  upstream.insert(sink);
  Operation *producer = nullptr;
  for (size_t i = 0; i < upstream.size(); ++i) {
    if (i >= maxMatrixResultTraceValues)
      return nullptr;
    auto result = dyn_cast<OpResult>(upstream[i]);
    if (!result)
      continue;
    Operation *definition = result.getOwner();
    if (isa<tt::DotOp>(definition)) {
      if (producer && producer != definition)
        return nullptr;
      producer = definition;
      continue;
    }
    if (auto loop = dyn_cast<scf::ForOp>(definition)) {
      auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
      if (!yield)
        return nullptr;
      upstream.insert(yield.getOperand(result.getResultNumber()));
      upstream.insert(loop.getInitArgs()[result.getResultNumber()]);
      continue;
    }
    if (isa<ttg::ConvertLayoutOp, tt::BroadcastOp, tt::ExpandDimsOp>(definition) ||
        (definition->hasTrait<OpTrait::Elementwise>() &&
         (definition->getName().getDialectNamespace() == "arith" ||
          definition->getName().getDialectNamespace() == "math")))
      for (Value input : definition->getOperands())
        if (isa<RankedTensorType>(input.getType()))
          upstream.insert(input);
  }
  return producer;
}

static bool writeMatrixOperandEdits(
    ModuleOp module, const llvm::DenseMap<Value, ttg::BlockedEncodingAttr> &edits, StringRef path) {
  IRMapping mapping;
  OwningOpRef<ModuleOp> clone(cast<ModuleOp>(module->clone(mapping)));
  for (const auto &[before, replacement] : edits) {
    Value after = mapping.lookup(before);
    auto type = relayout(cast<RankedTensorType>(before.getType()), replacement);
    if (auto constant = after.getDefiningOp<arith::ConstantOp>()) {
      auto data = cast<DenseElementsAttr>(constant.getValue());
      constant.setValueAttr(data.reshape(type));
    }
    after.setType(type);
  }
  if (failed(verify(*clone)))
    return false;
  std::error_code error;
  llvm::raw_fd_ostream stream(path, error);
  if (error)
    return false;
  clone->print(stream, OpPrintingFlags().enableDebugInfo());
  stream << '\n';
  return !stream.has_error();
}

static bool writeMatrixOperandAlternative(ModuleOp module,
                                          const ValueComponent &component,
                                          ttg::BlockedEncodingAttr replacement,
                                          StringRef path) {
  llvm::DenseMap<Value, ttg::BlockedEncodingAttr> edits;
  for (Value value : component)
    edits.try_emplace(value, replacement);
  return writeMatrixOperandEdits(module, edits, path);
}

static json::Object matrixOperandCandidates(ModuleOp module, StringRef output) {
  json::Array candidates, skipped;
  // A candidate cannot change group-level CTA ownership. The first version
  // leaves multi-CTA layouts to the current ordinary pipeline.
  auto ctas = module->getAttrOfType<IntegerAttr>("ttg.num-ctas");
  if (!ctas || ctas.getInt() != 1)
    return json::Object{{"candidates", std::move(candidates)}, {"skipped", std::move(skipped)}};

  struct Anchor {
    std::optional<unsigned> operand;
    unsigned ordinal;
    Value source;
    Operation *store = nullptr;
  };
  SmallVector<Anchor> anchors;
  llvm::DenseMap<Operation *, unsigned> ordinalByOperation;
  SmallVector<Operation *, 2> writes;
  unsigned ordinal = 0;
  module->walk<WalkOrder::PreOrder>([&](Operation *op) {
    unsigned id = ordinal++;
    ordinalByOperation[op] = id;
    if (isa<tt::StoreOp, hcu::BufferStoreOp, tt::AtomicRMWOp, tt::AtomicCASOp>(op))
      writes.push_back(op);
    if (!isa<tt::DotOp>(op))
      return;
    for (unsigned operand : {0u, 1u})
      if (Value source = matrixOperandSource(op, operand))
        anchors.push_back({operand, id, source});
  });
  // Prefer actual memory producers over epilogue-algebra sources. Do not use
  // rank, names, timings or any data from a compiled executable.
  llvm::stable_sort(anchors, [](const Anchor &a, const Anchor &b) {
    return bool(a.source.getDefiningOp<tt::LoadOp>()) >
           bool(b.source.getDefiningOp<tt::LoadOp>());
  });
  // Keep this lane narrow for kernels with an unambiguous final write-out.
  // Multiple store sites may be related by masks, pointer aliases or ordering.
  // Leave their relative geometry to the ordinary pool.
  if (writes.size() == 1)
    if (auto store = dyn_cast<tt::StoreOp>(writes.front()))
      if (auto conversion = store.getValue().getDefiningOp<ttg::ConvertLayoutOp>())
        if (auto tensor = dyn_cast<RankedTensorType>(store.getValue().getType());
            tensor && tensor.getRank() == 2 && tensor.hasStaticShape() &&
            isa_and_nonnull<ttg::BlockedEncodingAttr>(tensor.getEncoding()))
          if (Operation *producer = uniqueMatrixProducer(conversion.getSrc()))
            anchors.insert(anchors.begin(),
                           {std::nullopt, ordinalByOperation.lookup(producer),
                            store.getValue(), store.getOperation()});
  llvm::DenseSet<Value> covered;
  unsigned attempts = 0, inputs = 0;
  for (const Anchor &anchor : anchors) {
    if (candidates.size() >= maxMatrixOperandProposals ||
        attempts >= maxMatrixOperandAttempts)
      break;
    if ((anchor.operand && inputs >= maxMatrixInputProposals) ||
        covered.contains(anchor.source))
      continue;
    auto original = blocked(anchor.source.getType());
    SmallVector<unsigned> perThread(original.getSizePerThread());
    unsigned axis = anchor.operand ? 1 - *anchor.operand : original.getOrder().front();
    const unsigned previous = perThread[axis];
    if (previous == 1)
      continue;
    // A one-element packet is the narrow endpoint. Wave geometry, traversal
    // axis, CTA arrangement and all tensor shapes are fixed.
    perThread[axis] = 1;
    auto replacement = ttg::BlockedEncodingAttr::get(
        module.getContext(), perThread, original.getThreadsPerWarp(),
        original.getWarpsPerCTA(), original.getOrder(), original.getCTALayout());
    ValueComponent component;
    json::Object proof{{"dot", anchor.ordinal},
                       {"kind", anchor.store ? "matrix-epilogue" : "matrix-operand"}};
    if (anchor.operand)
      proof["operand"] = *anchor.operand;
    if (anchor.store)
      proof["store"] = ordinalByOperation.lookup(anchor.store);
    ++attempts;
    if (!collectMatrixOperandComponent(anchor.source, original, component, anchor.store)) {
      proof["reason"] = "unsupported-connected-ssa-port";
      skipped.push_back(std::move(proof));
      continue;
    }
    // Reject changes that would cause a dot output or another externally
    // visible type to change. writeMatrixOperandAlternative verifies the
    // entire clone before making a candidate visible.
    std::string name = "operand-" + std::to_string(candidates.size()) + ".ttgir";
    llvm::SmallString<256> path(output);
    llvm::sys::path::append(path, name);
    if (!writeMatrixOperandAlternative(module, component, replacement, path)) {
      proof["reason"] = "candidate-verification-or-write-failed";
      skipped.push_back(std::move(proof));
      continue;
    }
    covered.insert(component.begin(), component.end());
    proof["file"] = name;
    proof["from_elements_per_thread"] = previous;
    proof["to_elements_per_thread"] = 1;
    proof["affected_values"] = int64_t(component.size());
    candidates.push_back(std::move(proof));
    inputs += bool(anchor.operand);
  }
  return json::Object{{"candidates", std::move(candidates)}, {"skipped", std::move(skipped)}};
}

} // namespace
