// Included inside mlir::triton::gpu. Batch independent, contiguous record
// chains on a private TTIR clone. No argument noalias assumptions are used.
namespace {
std::optional<int64_t> chainConstant(Value v) {
  auto c = v.getDefiningOp<arith::ConstantOp>();
  if (!c) return std::nullopt;
  if (auto a = dyn_cast<IntegerAttr>(c.getValue()); a && a.getValue().getBitWidth() <= 64)
    return a.getValue().getSExtValue();
  if (auto a = dyn_cast<DenseIntElementsAttr>(c.getValue()); a && a.isSplat() &&
      a.getElementType().getIntOrFloatBitWidth() <= 64)
    return a.getSplatValue<APInt>().getSExtValue();
  return std::nullopt;
}

struct ChainTilePointer {
  Value base;
  int64_t offset = 0;
  bool valid = false;
};
ChainTilePointer chainTilePointer(Value ptr, int64_t extent) {
  if (extent > 1) {
    auto add = ptr.getDefiningOp<AddPtrOp>();
    if (!add) return {};
    auto range = add.getOffset().getDefiningOp<MakeRangeOp>();
    if (!range || range.getStart() != 0 || range.getEnd() != extent) return {};
    auto splat = add.getPtr().getDefiningOp<SplatOp>();
    if (!splat) return {};
    ptr = splat.getSrc();
  }
  int64_t offset = 0;
  while (auto add = ptr.getDefiningOp<AddPtrOp>()) {
    auto c = chainConstant(add.getOffset());
    if (!c) break;
    if (*c < 0 || *c > (int64_t(1) << 30) || offset > (int64_t(1) << 30) - *c) return {};
    offset += *c; ptr = add.getPtr();
  }
  if (!isa<triton::PointerType>(ptr.getType())) return {};
  return {ptr, offset, true};
}

std::optional<std::pair<int64_t, int64_t>> chainBounds(Value value) {
  if (auto c = chainConstant(value)) return std::make_pair(*c, *c);
  if (auto range = value.getDefiningOp<MakeRangeOp>())
    return std::make_pair(range.getStartAttr().getInt(), range.getEndAttr().getInt() - 1);
  if (auto rem = value.getDefiningOp<arith::RemSIOp>()) {
    auto c = chainConstant(rem.getRhs());
    if (c && *c > 0) return std::make_pair(1 - *c, *c - 1);
  }
  if (auto ext = value.getDefiningOp<arith::ExtSIOp>()) return chainBounds(ext.getIn());
  if (auto splat = value.getDefiningOp<SplatOp>()) return chainBounds(splat.getSrc());
  return std::nullopt;
}

struct ChainAffine {
  ChainAffine() : terms() {}
  llvm::DenseMap<Value, int64_t> terms;
  int64_t constant = 0;
  bool valid = true;
  void add(const ChainAffine &other, int64_t factor = 1) {
    valid &= other.valid;
    auto assign = [&](int64_t &dst, int64_t value) {
      __int128 n = __int128(dst) + __int128(value) * factor;
      if (n < INT64_MIN || n > INT64_MAX) { valid = false; return; }
      dst = int64_t(n);
    };
    assign(constant, other.constant);
    for (auto [value, coefficient] : other.terms) assign(terms[value], coefficient);
  }
  std::optional<std::pair<int64_t, int64_t>> bounds() const {
    if (!valid) return std::nullopt;
    __int128 lo = constant, hi = constant;
    for (auto [value, coefficient] : terms) {
      if (!coefficient) continue;
      auto range = chainBounds(value);
      if (!range) return std::nullopt;
      __int128 a = __int128(range->first) * coefficient;
      __int128 b = __int128(range->second) * coefficient;
      lo += std::min(a, b); hi += std::max(a, b);
    }
    if (lo < INT64_MIN || hi > INT64_MAX) return std::nullopt;
    return std::make_pair(int64_t(lo), int64_t(hi));
  }
};

ChainAffine chainExpression(Value value) {
  ChainAffine result;
  if (auto c = chainConstant(value)) { result.constant = *c; return result; }
  if (auto splat = value.getDefiningOp<SplatOp>()) return chainExpression(splat.getSrc());
  if (auto ext = value.getDefiningOp<arith::ExtSIOp>()) {
    // Expanding a bounded integer expression preserves sign-extension. An
    // unknown narrow expression remains an opaque common SSA term.
    auto input = chainExpression(ext.getIn());
    if (input.bounds()) return input;
  }
  Operation *op = value.getDefiningOp();
  if (op && isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op)) {
    auto left = chainExpression(op->getOperand(0));
    auto right = chainExpression(op->getOperand(1));
    bool combined = false;
    if (isa<arith::AddIOp, arith::SubIOp>(op)) {
      result = left; result.add(right, isa<arith::SubIOp>(op) ? -1 : 1); combined = true;
    } else if (auto c = chainConstant(op->getOperand(1))) {
      result.add(left, *c); combined = true;
    } else if (auto c = chainConstant(op->getOperand(0))) {
      result.add(right, *c); combined = true;
    }
    if (combined) {
      unsigned bits = getElementTypeOrSelf(value.getType()).getIntOrFloatBitWidth();
      auto range = result.bounds();
      if (bits == 64 || (range && bits > 1 && bits < 64 &&
          range->first >= -(int64_t(1) << (bits - 1)) && range->second < (int64_t(1) << (bits - 1))))
        return result;
    }
  }
  result = {}; result.terms[value] = 1; return result;
}

struct ChainByteAddress { Value base; ChainAffine offset; bool valid = false; };
ChainByteAddress chainByteAddress(Value value) {
  if (auto splat = value.getDefiningOp<SplatOp>()) return chainByteAddress(splat.getSrc());
  if (auto bitcast = value.getDefiningOp<triton::BitcastOp>()) {
    if (isa<triton::PointerType>(bitcast.getSrc().getType())) return chainByteAddress(bitcast.getSrc());
  }
  if (auto add = value.getDefiningOp<AddPtrOp>()) {
    auto address = chainByteAddress(add.getPtr());
    auto pointer = dyn_cast<triton::PointerType>(getElementTypeOrSelf(add.getPtr().getType()));
    if (!address.valid || !pointer || !pointer.getPointeeType().isIntOrFloat()) return {};
    address.offset.add(chainExpression(add.getOffset()), pointer.getPointeeType().getIntOrFloatBitWidth() / 8);
    address.valid &= address.offset.valid; return address;
  }
  if (isa<triton::PointerType>(value.getType())) return {value, {}, true};
  return {};
}

bool chainDisjoint(ChainTilePointer a, int64_t aBytes, ChainTilePointer b, int64_t bBytes) {
  auto lhs = chainByteAddress(a.base), rhs = chainByteAddress(b.base);
  if (!lhs.valid || !rhs.valid || lhs.base != rhs.base) return false;
  auto aType = cast<triton::PointerType>(a.base.getType()).getPointeeType();
  auto bType = cast<triton::PointerType>(b.base.getType()).getPointeeType();
  lhs.offset.constant += a.offset * (aType.getIntOrFloatBitWidth() / 8);
  rhs.offset.constant += b.offset * (bType.getIntOrFloatBitWidth() / 8);
  rhs.offset.add(lhs.offset, -1);
  auto difference = rhs.offset.bounds();
  return difference && (difference->first >= aBytes || difference->second <= -bBytes);
}

struct ParallelChainGroup {
  Block *block;
  Value base;
  int64_t extent;
  Type element;
  DictionaryAttr attributes;
  SmallVector<std::pair<LoadOp, int64_t>> loads;
};

class ChainZipper {
public:
  ChainZipper(OpBuilder &builder, Location loc, ArrayRef<LoadOp> loads, unsigned padded,
              int64_t extent, Value packed)
      : builder(builder), loc(loc), loads(loads.begin(), loads.end()), padded(padded),
        extent(extent), packed(packed) {}

  bool accepts(ArrayRef<Value> values) {
    if (seed(values) || equal(values)) return true;
    auto ops = definitions(values);
    if (ops.empty()) return false;
    Operation *first = ops.front();
    if (auto reduction = dyn_cast<ReduceOp>(first)) {
      if (reduction.getAxis() != 0 || first->getNumOperands() != 1 || first->getNumResults() != 1) return false;
      Operation *combiner = reduction.getSingleCombiner();
      if (!combiner || !isa<arith::AddFOp, arith::MaxNumFOp, arith::MaximumFOp>(combiner)) return false;
      for (Operation *op : ops) {
        auto other = cast<ReduceOp>(op).getSingleCombiner();
        if (!other || other->getName() != combiner->getName() ||
            other->getAttrDictionary() != combiner->getAttrDictionary() ||
            other->getPropertiesAsAttribute() != combiner->getPropertiesAsAttribute()) return false;
      }
    } else if (!isa<SplatOp>(first) && (!first->hasTrait<OpTrait::Elementwise>() || !isMemoryEffectFree(first))) {
      return false;
    }
    for (unsigned i = 0; i < first->getNumOperands(); ++i) {
      SmallVector<Value> inputs;
      for (Operation *op : ops) inputs.push_back(op->getOperand(i));
      if (!accepts(inputs)) return false;
    }
    return true;
  }

  Value zip(ArrayRef<Value> values) {
    if (seed(values)) return packed;
    auto key = values.front();
    if (auto it = memo.find(key); it != memo.end()) return it->second;
    Value result;
    if (equal(values)) {
      auto value = values.front();
      if (auto tensor = dyn_cast<RankedTensorType>(value.getType())) {
        auto expanded = ExpandDimsOp::create(builder, loc, value, 0);
        result = BroadcastOp::create(builder, loc, lifted(value.getType()), expanded).getResult();
      } else {
        result = SplatOp::create(builder, loc, lifted(value.getType()), value).getResult();
      }
    } else {
      auto ops = definitions(values);
      Operation *first = ops.front();
      SmallVector<Value> inputs;
      IRMapping mapping;
      for (unsigned i = 0; i < first->getNumOperands(); ++i) {
        SmallVector<Value> group;
        for (Operation *op : ops) group.push_back(op->getOperand(i));
        inputs.push_back(zip(group)); mapping.map(first->getOperand(i), inputs.back());
      }
      if (isa<SplatOp>(first)) {
        auto expanded = ExpandDimsOp::create(builder, loc, inputs[0], 1);
        result = BroadcastOp::create(builder, loc, lifted(values.front().getType()), expanded).getResult();
      } else if (auto reduction = dyn_cast<ReduceOp>(first)) {
        auto combined = ReduceOp::create(builder, loc, inputs, reduction.getAxis() + 1);
        IRMapping regionMap;
        reduction.getCombineOp().cloneInto(&combined.getCombineOp(), regionMap);
        result = combined->getResult(0);
      } else {
        Operation *copy = builder.clone(*first, mapping);
        for (auto pair : llvm::zip(first->getResults(), copy->getResults()))
          std::get<1>(pair).setType(lifted(std::get<0>(pair).getType()));
        result = copy->getResult(cast<OpResult>(values.front()).getResultNumber());
      }
    }
    memo[key] = result; return result;
  }
private:
  bool seed(ArrayRef<Value> values) const {
    if (values.size() != loads.size()) return false;
    for (unsigned i = 0; i < values.size(); ++i)
      if (values[i] != loads[i]->getResult(0)) return false;
    return true;
  }
  bool equal(ArrayRef<Value> values) const {
    if (llvm::all_of(values, [&](Value value) { return value == values.front(); })) return true;
    auto first = values.front().getDefiningOp<arith::ConstantOp>();
    return first && llvm::all_of(values, [&](Value value) {
      auto other = value.getDefiningOp<arith::ConstantOp>();
      return other && other.getType() == first.getType() && other.getValue() == first.getValue();
    });
  }
  SmallVector<Operation *> definitions(ArrayRef<Value> values) const {
    SmallVector<Operation *> result;
    auto first = values.front().getDefiningOp();
    if (!first || first->getNumResults() != 1) return {};
    for (Value value : values) {
      auto op = value.getDefiningOp();
      if (!op || op->getName() != first->getName() || value.getType() != values.front().getType() ||
          op->getNumOperands() != first->getNumOperands() ||
          op->getAttrDictionary() != first->getAttrDictionary() ||
          op->getPropertiesAsAttribute() != first->getPropertiesAsAttribute()) return {};
      result.push_back(op);
    }
    return result;
  }
  RankedTensorType lifted(Type type) const {
    if (auto tensor = dyn_cast<RankedTensorType>(type))
      return RankedTensorType::get({int64_t(padded), extent}, tensor.getElementType());
    return RankedTensorType::get({int64_t(padded)}, type);
  }
  OpBuilder &builder;
  Location loc;
  SmallVector<LoadOp> loads;
  unsigned padded;
  int64_t extent;
  Value packed;
  llvm::DenseMap<Value, Value> memo;
};

llvm::Expected<HcuStaticPackingResult> batchHcuParallelReductionChains(ModuleOp module) {
  if (failed(verify(module)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Chain batching requires verified TTIR");
  OwningOpRef<ModuleOp> storage(cast<ModuleOp>(module->clone()));
  ModuleOp clone = *storage;
  SmallVector<ParallelChainGroup> groups;
  bool opaque = false;
  clone.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    opaque |= isa<ElementwiseInlineAsmOp>(op) || name == "gpu.thread_id" ||
              name == "gpu.lane_id" || name == "gpu.subgroup_id";
  });
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  if (target && target.getValue() != "hip:gfx936")
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Chain batching requires HCU");
  clone.walk([&](LoadOp load) {
    if (opaque) return;
    auto type = dyn_cast<RankedTensorType>(load.getType());
    if (!type || type.getEncoding() || type.getRank() != 1 || !type.getElementType().isFloat() ||
        type.getDimSize(0) <= 1 || load.getMask() || load.getOther() || load.getIsVolatile() ||
        !load.getBoundaryCheck().empty() || load.getPadding() || !load.getFlagtreeHints().empty()) return;
    auto pointer = chainTilePointer(load.getPtr(), type.getDimSize(0));
    if (!pointer.valid || cast<triton::PointerType>(pointer.base.getType()).getAddressSpace() != 1) return;
    auto found = llvm::find_if(groups, [&](const auto &g) {
      return g.block == load->getBlock() && g.base == pointer.base && g.extent == type.getDimSize(0) &&
             g.element == type.getElementType() && g.attributes == load->getAttrDictionary();
    });
    if (found == groups.end()) {
      groups.push_back({load->getBlock(), pointer.base, type.getDimSize(0), type.getElementType(),
                        load->getAttrDictionary(), {}});
      found = std::prev(groups.end());
    }
    found->loads.emplace_back(load, pointer.offset);
  });
  Array certificates, rejected;
  for (auto &group : groups) {
    unsigned count = group.loads.size(), padded = 1;
    if (count < 2 || count > 64) continue;
    while (padded < count) padded *= 2;
    if (!llvm::isPowerOf2_64(group.extent) || group.extent > (int64_t(1) << 24) / padded) continue;
    llvm::sort(group.loads, [](auto a, auto b) { return a.second < b.second; });
    bool valid = true;
    for (unsigned i = 0; i < count; ++i)
      valid &= group.loads[i].second == group.loads[0].second + int64_t(i) * group.extent;
    if (!valid) continue;
    SmallVector<LoadOp> loads;
    llvm::DenseMap<Operation *, unsigned> owners;
    SmallVector<llvm::StringMap<StoreOp>> outputs(count);
    llvm::SmallSetVector<Operation *, 32> members;
    unsigned reductions = 0;
    for (unsigned field = 0; field < count && valid; ++field) {
      auto load = group.loads[field].first; loads.push_back(load); members.insert(load);
      SmallVector<Value> pending{load.getResult()}; llvm::SmallSetVector<Value, 32> seen;
      while (!pending.empty() && valid) {
        Value value = pending.pop_back_val();
        if (!seen.insert(value)) continue;
        for (Operation *user : value.getUsers()) {
          if (user->getBlock() != group.block) { valid = false; break; }
          if (auto it = owners.find(user); it != owners.end() && it->second != field) { valid = false; break; }
          owners[user] = field; members.insert(user);
          if (auto store = dyn_cast<StoreOp>(user)) {
            if (store.getValue() != value || store.getMask() || !store.getBoundaryCheck().empty() ||
                (store->getAttrOfType<StringAttr>("flagtree_hints") && !store->getAttrOfType<StringAttr>("flagtree_hints").getValue().empty())) { valid = false; break; }
            auto type = dyn_cast<RankedTensorType>(value.getType());
            if (type && (type.getRank() != 1 || type.getDimSize(0) != group.extent)) { valid = false; break; }
            std::string key = printType(value.getType());
            if (!outputs[field].try_emplace(key, store).second) { valid = false; break; }
          } else if (isMemoryEffectFree(user) &&
                     (user->hasTrait<OpTrait::Elementwise>() || isa<SplatOp, ReduceOp>(user))) {
            if (isa<ReduceOp>(user)) ++reductions;
            for (Value result : user->getResults()) pending.push_back(result);
          } else { valid = false; break; }
        }
      }
    }
    if (!valid || reductions != count || outputs.front().empty()) {
      rejected.push_back(Object{{"field_count", int64_t(count)}, {"record_extent", group.extent},
          {"reason", "chains are not independent single-reduction same-block store DAGs"}});
      continue;
    }
    SmallVector<SmallVector<StoreOp>> stores;
    SmallVector<ChainTilePointer> destinations;
    SmallVector<int64_t> spans;
    for (auto &entry : outputs.front()) {
      SmallVector<StoreOp> fieldStores;
      int64_t extent = isa<RankedTensorType>(entry.second.getValue().getType()) ? group.extent : 1;
      ChainTilePointer first;
      for (unsigned field = 0; field < count; ++field) {
        auto found = outputs[field].find(entry.first());
        if (found == outputs[field].end() || outputs[field].size() != outputs.front().size()) { valid = false; break; }
        auto store = found->second;
        auto ptr = chainTilePointer(store.getPtr(), extent);
        if (!ptr.valid || (field && (ptr.base != first.base || ptr.offset != first.offset + int64_t(field) * extent)) ||
            store->getAttrDictionary() != entry.second->getAttrDictionary() ||
            store->getPropertiesAsAttribute() != entry.second->getPropertiesAsAttribute()) { valid = false; break; }
        if (!field) first = ptr;
        fieldStores.push_back(store);
      }
      if (!valid) break;
      stores.push_back(fieldStores); destinations.push_back(first);
      auto element = getElementTypeOrSelf(entry.second.getValue().getType());
      spans.push_back(int64_t(count) * extent * (element.getIntOrFloatBitWidth() / 8));
    }
    for (unsigned i = 0; valid && i < stores.size(); ++i)
      for (unsigned j = i + 1; j < stores.size(); ++j)
        if (!chainDisjoint(destinations[i], spans[i], destinations[j], spans[j])) valid = false;
    if (!valid) {
      rejected.push_back(Object{{"field_count", int64_t(count)}, {"record_extent", group.extent},
          {"reason", "output fields or cross-output disjoint spans are not proved"}});
      continue;
    }
    Operation *first = loads[0], *lastLoad = first, *firstStore = stores[0][0], *last = firstStore;
    for (auto load : loads) {
      if (load->isBeforeInBlock(first)) first = load;
      if (lastLoad->isBeforeInBlock(load)) lastLoad = load;
    }
    for (auto &row : stores) for (auto store : row) {
      if (store->isBeforeInBlock(firstStore)) firstStore = store;
      if (last->isBeforeInBlock(store)) last = store;
    }
    if (!lastLoad->isBeforeInBlock(firstStore)) continue;
    for (Operation *op = first; op; op = op->getNextNode()) {
      if (!members.contains(op) && !isMemoryEffectFree(op)) valid = false;
      if (op == last) break;
    }
    for (auto dest : destinations)
      if (auto def = dest.base.getDefiningOp(); def && def->getBlock() == group.block && !def->isBeforeInBlock(firstStore)) valid = false;
    if (!valid) continue;
    OpBuilder builder(firstStore); Location loc = firstStore->getLoc();
    ChainZipper validator(builder, loc, loads, padded, group.extent, Value{});
    for (auto &row : stores) {
      SmallVector<Value> values;
      for (auto store : row) values.push_back(store.getValue());
      if (!validator.accepts(values)) valid = false;
    }
    if (!valid) {
      rejected.push_back(Object{{"field_count", int64_t(count)}, {"record_extent", group.extent},
          {"reason", "field arithmetic DAGs are not isomorphic"}});
      continue;
    }
    auto constant = [&](int64_t n) -> Value {
      return arith::ConstantOp::create(builder, loc, builder.getI32Type(), builder.getI32IntegerAttr(n));
    };
    auto address = [&](ChainTilePointer pointer, int64_t extent) {
      int64_t slots = int64_t(padded) * extent;
      auto indexType = RankedTensorType::get({slots}, builder.getI32Type());
      Value index = MakeRangeOp::create(builder, loc, indexType, 0, slots);
      Value bound = SplatOp::create(builder, loc, indexType, constant(int64_t(count) * extent));
      Value mask = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::slt, index, bound);
      if (pointer.offset) {
        Value start = SplatOp::create(builder, loc, indexType, constant(pointer.offset));
        index = arith::AddIOp::create(builder, loc, index, start);
      }
      auto pointerType = RankedTensorType::get({slots}, pointer.base.getType());
      Value base = SplatOp::create(builder, loc, pointerType, pointer.base);
      Value ptr = AddPtrOp::create(builder, loc, pointerType, base, index);
      return std::make_pair(ptr, mask);
    };
    auto [loadPointer, loadMask] = address({group.base, group.loads[0].second, true}, group.extent);
    auto loadType = RankedTensorType::get({int64_t(padded) * group.extent}, group.element);
    Value zero = arith::ConstantOp::create(builder, loc, loadType, DenseElementsAttr::get(loadType, builder.getZeroAttr(group.element)));
    auto packedLoad = LoadOp::create(builder, loc, loadPointer, loadMask, zero,
                                    loads[0].getCache(), loads[0].getEvict(), false);
    Value tile = ReshapeOp::create(builder, loc, ArrayRef<int64_t>{int64_t(padded), group.extent}, packedLoad.getResult(), false);
    ChainZipper zipper(builder, loc, loads, padded, group.extent, tile);
    for (unsigned i = 0; i < stores.size(); ++i) {
      SmallVector<Value> values;
      for (auto store : stores[i]) values.push_back(store.getValue());
      Value result = zipper.zip(values);
      int64_t extent = isa<RankedTensorType>(values[0].getType()) ? group.extent : 1;
      if (extent > 1)
        result = ReshapeOp::create(builder, loc, ArrayRef<int64_t>{int64_t(padded) * extent}, result, false);
      auto [pointer, mask] = address(destinations[i], extent);
      StoreOp::create(builder, loc, pointer, result, mask, stores[i][0].getCache(), stores[i][0].getEvict());
    }
    std::string tag = "hcu.layout.chain.group" + std::to_string(certificates.size());
    certificates.push_back(Object{{"tag", tag}, {"kind", "parallel-reduction-chain"},
        {"field_count", int64_t(count)}, {"padded_fields", int64_t(padded)}, {"record_extent", group.extent},
        {"coordinate_map", "z=field*record_extent+column"}, {"field_math_and_precision_preserved", true},
        {"all_reads_precede_writes", true}, {"store_spans_proven_disjoint", true},
        {"padding_load_other_zero", true}, {"padding_stores_masked", true}, {"argument_noalias_assumed", false}});
    for (auto &row : stores) for (auto store : row) { members.remove(store); store->erase(); }
    bool erased = true;
    while (erased) {
      erased = false;
      for (Operation *op : llvm::to_vector(members))
        if (op->use_empty()) { members.remove(op); op->erase(); erased = true; }
    }
  }
  if (failed(verify(clone)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Parallel reduction chains failed native verification");
  Object proof{{"schema", "hcu-parallel-reduction-chains.v1"}, {"mode", "chains"},
      {"source_fingerprint", hcuLayoutModuleFingerprint(module)},
      {"transformed_fingerprint", hcuLayoutModuleFingerprint(clone)},
      {"groups", std::move(certificates)}, {"rejected", std::move(rejected)}, {"gpu_correctness_checked", false}};
  return HcuStaticPackingResult{storage.release(), llvm::formatv("{0:2}", llvm::json::Value(std::move(proof))).str()};
}
} // namespace
