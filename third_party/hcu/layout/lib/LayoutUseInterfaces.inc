// Private encoded graph variants for complete reductions and shared read uses.
namespace {
unsigned layoutUseKinds(Operation *root, Value operand, Block *block) {
  constexpr unsigned store = 1, reduction = 2, unknown = 4;
  unsigned kinds = 0;
  SmallVector<std::pair<Operation *, Value>> pending{{root, operand}};
  llvm::SmallSetVector<Operation *, 32> seen;
  while (!pending.empty()) {
    auto [op, value] = pending.pop_back_val();
    if (!seen.insert(op)) continue;
    if (op->getBlock() != block) { kinds |= unknown; continue; }
    if (auto sink = dyn_cast<StoreOp>(op)) {
      kinds |= sink.getValue() == value ? store : unknown;
    } else if (isa<ReduceOp>(op)) {
      kinds |= reduction;
    } else if (isMemoryEffectFree(op) && !op->getNumRegions() &&
               (op->hasTrait<OpTrait::Elementwise>() ||
                isa<ConvertLayoutOp, ExpandDimsOp, BroadcastOp, ReshapeOp, TransOp, JoinOp, SplitOp,
                    triton::BitcastOp, triton::FpToFpOp>(op))) {
      for (Value result : op->getResults())
        for (Operation *user : result.getUsers()) pending.emplace_back(user, result);
    } else {
      kinds |= unknown;
    }
  }
  return kinds;
}

llvm::Expected<HcuStaticPackingResult> refineHcuUseInterfaces(ModuleOp module, StringRef mode) {
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  auto waves = module->getAttrOfType<IntegerAttr>("ttg.num-warps");
  auto lanes = module->getAttrOfType<IntegerAttr>("ttg.threads-per-warp");
  if (!target || target.getValue() != "hip:gfx936" || !waves || !lanes || lanes.getInt() != 64 ||
      failed(verify(module)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Use interfaces require verified gfx936/Wave64 TTGIR");
  OwningOpRef<ModuleOp> storage(cast<ModuleOp>(module->clone()));
  ModuleOp clone = *storage;
  bool opaque = false;
  clone.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    opaque |= isa<ElementwiseInlineAsmOp>(op) || name == "gpu.thread_id" ||
              name == "gpu.lane_id" || name == "gpu.subgroup_id";
  });
  Array groups;
  if (!opaque && mode == "use-ownership") {
    SmallVector<LoadOp> loads;
    clone.walk([&](LoadOp load) {
      auto type = dyn_cast<RankedTensorType>(load.getType());
      if (!type || type.getRank() != 1 || type.getDimSize(0) <= 1 || !type.getElementType().isFloat() ||
          load.getIsVolatile()) return;
      auto pointer = dyn_cast<triton::PointerType>(getElementTypeOrSelf(load.getPtr().getType()));
      if (pointer && pointer.getAddressSpace() == 1) loads.push_back(load);
    });
    for (LoadOp load : loads) {
      struct Path { Value value; SmallVector<Operation *> prefix; };
      SmallVector<Path> pending{{load.getResult(), {}}};
      llvm::SmallSetVector<Value, 16> seen;
      bool split = false;
      while (!pending.empty() && !split) {
        auto path = pending.pop_back_val();
        if (!seen.insert(path.value)) continue;
        SmallVector<Operation *> terminal;
        unsigned kinds = 0;
        for (Operation *user : path.value.getUsers()) {
          unsigned uses = layoutUseKinds(user, path.value, load->getBlock());
          kinds |= uses;
          if (uses == 1) terminal.push_back(user);
        }
        if ((kinds & 2) && !terminal.empty()) {
          llvm::sort(terminal, [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
          terminal.erase(std::unique(terminal.begin(), terminal.end()), terminal.end());
          Operation *first = terminal.front();
          bool safe = load->getBlock() == first->getBlock() && load->isBeforeInBlock(first);
          for (Operation *op = load->getNextNode(); safe && op && op != first; op = op->getNextNode()) {
            if (isa<ElementwiseInlineAsmOp>(op)) { safe = false; break; }
            if (auto read = dyn_cast<LoadOp>(op); read && !read.getIsVolatile()) continue;
            if (!isMemoryEffectFree(op)) safe = false;
          }
          if (safe) {
            OpBuilder builder(first);
            IRMapping map;
            auto copy = cast<LoadOp>(builder.clone(*load, map));
            map.map(load.getResult(), copy.getResult());
            for (Operation *op : path.prefix) {
              Operation *cloned = builder.clone(*op, map);
              for (auto pair : llvm::zip(op->getResults(), cloned->getResults()))
                map.map(std::get<0>(pair), std::get<1>(pair));
            }
            Value replacement = map.lookup(path.value);
            for (Operation *user : terminal)
              for (OpOperand &use : user->getOpOperands())
                if (use.get() == path.value) use.set(replacement);
            groups.push_back(Object{{"tag", "hcu.layout.use.group" + std::to_string(groups.size())},
                {"kind", "readonly-use-split"}, {"same_pointer_mask_other", true},
                {"same_block_dominance", true}, {"no_intervening_potential_write", true},
                {"argument_noalias_assumed", false}, {"terminal_users", int64_t(terminal.size())}});
            split = true;
          }
        }
        if (split) break;
        for (Operation *user : path.value.getUsers()) {
          if (user->getBlock() != load->getBlock() || user->getNumOperands() != 1 || user->getNumResults() != 1 ||
              !isa<ConvertLayoutOp, arith::ExtFOp, arith::TruncFOp, arith::BitcastOp,
                   triton::BitcastOp, triton::FpToFpOp>(user)) continue;
          auto type = dyn_cast<RankedTensorType>(user->getResult(0).getType());
          if (!type || type.getShape() != cast<RankedTensorType>(load.getType()).getShape()) continue;
          auto prefix = path.prefix; prefix.push_back(user);
          pending.push_back({user->getResult(0), std::move(prefix)});
        }
      }
    }
  }
  if (!opaque && mode == "scalar-view-potential") {
    clone.walk([&](ReduceOp reduce) {
      if (!isSingleFloatSum(reduce) || isa<RankedTensorType>(reduce->getResult(0).getType())) return;
      auto input = dyn_cast<RankedTensorType>(reduce->getOperand(0).getType());
      if (!input || input.getRank() != 1 || input.getNumElements() < 128 * waves.getInt()) return;
      groups.push_back(Object{{"tag", "hcu.layout.view.potential" + std::to_string(groups.size())},
          {"kind", "complete-sum-view-potential"}, {"elements", input.getNumElements()},
          {"requires_selected_plan", true}});
    });
  }
  if (!opaque && mode == "scalar-views") {
    SmallVector<ReduceOp> reductions;
    clone.walk([&](ReduceOp reduce) { if (isSingleFloatSum(reduce)) reductions.push_back(reduce); });
    for (ReduceOp reduce : reductions) {
      if (isa<RankedTensorType>(reduce->getResult(0).getType())) continue;
      auto convert = reduce->getOperand(0).getDefiningOp<ConvertLayoutOp>();
      if (!convert) continue;
      auto src = cast<RankedTensorType>(convert.getSrc().getType());
      auto dst = cast<RankedTensorType>(convert.getType());
      auto blocked = dyn_cast<BlockedEncodingAttr>(src.getEncoding());
      if (!blocked || src.getRank() != 1 || dst.getShape() != src.getShape()) continue;
      int64_t count = src.getNumElements(), grain = blocked.getSizePerThread()[0];
      int64_t threads = 64 * waves.getInt(), period = threads * grain;
      if (grain < 2 || !llvm::isPowerOf2_64(count) || count < period || count % period) continue;
      auto canonical = BlockedEncodingAttr::get(module.getContext(), {1}, {64},
          {unsigned(waves.getInt())}, {0}, blocked.getCTALayout());
      if (toLinearLayout(dst.getShape(), dst.getEncoding()) != toLinearLayout(dst.getShape(), canonical)) continue;
      OpBuilder builder(reduce); auto loc = reduce.getLoc();
      auto shaped = ReshapeOp::create(builder, loc, ArrayRef<int64_t>{count / period, threads, grain},
                                     convert.getSrc(), false);
      auto transposed = TransOp::create(builder, loc, shaped.getResult(), ArrayRef<int32_t>{0, 2, 1});
      auto flattened = ReshapeOp::create(builder, loc, ArrayRef<int64_t>{count}, transposed.getResult(), false);
      auto actual = cast<RankedTensorType>(flattened.getType());
      if (toLinearLayout(actual.getShape(), actual.getEncoding()) != toLinearLayout(dst.getShape(), dst.getEncoding()))
        return llvm::createStringError(llvm::inconvertibleErrorCode(), "Scalar digit view did not preserve physical ownership");
      auto trivial = ConvertLayoutOp::create(builder, loc, dst, flattened.getResult());
      reduce->setOperand(0, trivial.getResult());
      groups.push_back(Object{{"tag", "hcu.layout.view.group" + std::to_string(groups.size())},
          {"kind", "complete-sum-register-view"}, {"elements", count}, {"grain", grain},
          {"threads", threads}, {"period", period}, {"precision_unchanged", true},
          {"coordinate_map", "x=period*p+grain*t+r; u=period*p+threads*r+t"},
          {"bijection_verified", true}, {"zero_movement_physical_equality", true},
          {"only_full_scalar_sum_consumer", true}});
      if (convert->use_empty()) convert->erase();
    }
  }
  if (failed(verify(clone)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Use interface graph failed native verification");
  Object proof{{"schema", "hcu-use-interface.v1"}, {"mode", mode.str()}, {"ir_stage", "ttgir"},
      {"source_fingerprint", hcuLayoutModuleFingerprint(module)},
      {"transformed_fingerprint", hcuLayoutModuleFingerprint(clone)},
      {"groups", std::move(groups)}, {"gpu_correctness_checked", false}};
  return HcuStaticPackingResult{storage.release(), llvm::formatv("{0:2}", llvm::json::Value(std::move(proof))).str()};
}
} // namespace
