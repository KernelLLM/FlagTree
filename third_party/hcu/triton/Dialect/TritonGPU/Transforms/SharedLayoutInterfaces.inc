// Typed private-LDS interfaces. No raw-pointer escape or cross-kernel storage
// is rewritten. Padding explicitly accounts for additional allocation bytes.
namespace {
// Single-address DS service groups measured on gfx936 in
// cost_model/data/microbench/gfx936/global_cache_lds/current/lds_phase_model.csv.
// This models the generic lowering's vector request, before ISA selection.
static unsigned serviceGroup(unsigned lane, unsigned bytes, bool read) {
  if (bytes == 16 && read)
    return (lane / 32) * 4 + (((lane % 16) / 4) ^ ((lane % 32) / 16));
  return lane / (128 / bytes);
}

struct BankProfile {
  unsigned bytes;
  std::array<int64_t, 65> degrees{};
  bool operator==(const BankProfile &other) const {
    return bytes == other.bytes && degrees == other.degrees;
  }
  Object json() const {
    Object histogram;
    for (unsigned degree = 1; degree < degrees.size(); ++degree)
      if (degrees[degree]) histogram[std::to_string(degree)] = degrees[degree];
    return Object{{"vector_bytes", bytes}, {"service_groups_by_degree", std::move(histogram)}};
  }
};

static std::optional<BankProfile> bankProfile(RankedTensorType tensor, Attribute shared, bool read) {
  auto *ctx = tensor.getContext();
  auto bits = tensor.getElementType().getIntOrFloatBitWidth();
  if (bits < 8 || bits > 64) return std::nullopt;
  auto reg = StringAttr::get(ctx, "register"), lane = StringAttr::get(ctx, "lane");
  auto warp = StringAttr::get(ctx, "warp"), block = StringAttr::get(ctx, "block");
  auto offset = StringAttr::get(ctx, "offset");
  auto padded = dyn_cast<PaddedSharedEncodingAttr>(shared);
  auto storage = padded ? padded.getLinearComponent() : toLinearLayout(tensor.getShape(), shared);
  auto cvt = toLinearLayout(tensor).invertAndCompose(storage);
  if (!cvt.isTrivialOver({block})) return std::nullopt;
  cvt = cvt.sublayout({reg, lane, warp}, {offset});
  cvt = actionRemoveBroadcastedRegs(cvt).apply(cvt);
  std::optional<int> limit;
  if (padded) limit = padded.getMinInterval();
  auto [width, perm] = largestVectorisation(ctx, cvt, bits, limit);
  unsigned bytes = width * bits / 8;
  if ((bytes != 4 && bytes != 8 && bytes != 16) || cvt.getInDimSize(lane) != 64)
    return std::nullopt;
  cvt = perm.apply(cvt);
  BankProfile profile{bytes};
  for (int w = 0; w < cvt.getInDimSize(warp); ++w) {
    for (int regBase = 0; regBase < cvt.getInDimSize(reg); regBase += width) {
      // A phase has at most 32 distinct bank-word requests. Equal word
      // addresses broadcast on reads. Writes count all participating lanes.
      std::array<SmallVector<int64_t, 32>, 8> phases;
      for (unsigned l = 0; l < 64; ++l) {
        int64_t off = cvt.apply({{reg, regBase}, {lane, l}, {warp, w}}).front().second;
        int64_t physical = off;
        if (padded)
          for (auto [interval, pad] : llvm::zip(padded.getIntervals(), padded.getPaddings()))
            physical += (off / interval) * pad;
        int64_t start = physical * bits / 8;
        if (start % bytes) return std::nullopt;
        auto &words = phases[serviceGroup(l, bytes, read)];
        for (unsigned b = 0; b < bytes; b += 4) {
          int64_t word = (start + b) / 4;
          if (!read || !llvm::is_contained(words, word)) words.push_back(word);
        }
      }
      for (const auto &words : phases) {
        if (words.empty()) continue;
        std::array<unsigned, 32> banks{};
        for (int64_t word : words) ++banks[word % 32];
        ++profile.degrees[*std::max_element(banks.begin(), banks.end())];
      }
    }
  }
  return profile;
}

llvm::Expected<HcuStaticPackingResult> refineHcuSharedInterfaces(ModuleOp module, StringRef mode, StringRef origin) {
  bool preview = mode == "shared-interface-potential";
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  if (!target || target.getValue() != "hip:gfx936" || failed(verify(module)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Shared interfaces require verified gfx936 TTGIR");
  OwningOpRef<ModuleOp> storage(cast<ModuleOp>(module->clone()));
  ModuleOp clone = *storage;
  Array groups, rejected;
  SmallVector<LocalAllocOp> allocations;
  llvm::DenseMap<Operation *, unsigned> ordinals;
  unsigned ordinal = 0;
  clone.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto alloc = dyn_cast<LocalAllocOp>(op)) {
      ordinals[op] = ordinal;
      allocations.push_back(alloc);
    }
    ++ordinal;
  });
  llvm::DenseMap<Value, SmallVector<Value>> channels;
  auto link = [&](Value a, Value b) {
    if (!isa<MemDescType>(a.getType()) || !isa<MemDescType>(b.getType())) return;
    channels[a].push_back(b); channels[b].push_back(a);
  };
  clone.walk([&](Operation *op) {
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      for (auto init : llvm::enumerate(loop.getInitArgs())) {
        unsigned i = init.index();
        link(init.value(), loop.getRegionIterArg(i));
        link(init.value(), loop.getResult(i));
        link(loop.getBody()->getTerminator()->getOperand(i), loop.getRegionIterArg(i));
      }
    } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
      for (Region &region : branch->getRegions())
        for (auto result : llvm::enumerate(branch->getResults()))
          link(region.front().getTerminator()->getOperand(result.index()), result.value());
    } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      for (auto init : llvm::enumerate(loop->getOperands())) {
        link(init.value(), loop.getBeforeArguments()[init.index()]);
        link(loop.getAfter().front().getTerminator()->getOperand(init.index()), loop.getBeforeArguments()[init.index()]);
      }
      for (auto result : llvm::enumerate(loop->getResults())) {
        Value forwarded = loop.getBefore().front().getTerminator()->getOperand(result.index() + 1);
        link(forwarded, result.value()); link(forwarded, loop.getAfterArguments()[result.index()]);
      }
    } else if (op->getName().getStringRef() == "ttg.memdesc_index" ||
               op->getName().getStringRef() == "ttg.memdesc_subslice") {
      for (Value result : op->getResults()) link(op->getOperand(0), result);
    }
  });
  for (LocalAllocOp allocation : allocations) {
    Array origins = originJSON(allocation.getLoc());
    if (!origin.empty() && !llvm::any_of(origins, [&](const llvm::json::Value &value) {
          return value.getAsString() == origin;
        })) continue;
    const std::string root = "op" + std::to_string(ordinals.lookup(allocation.getOperation()));
    auto original = allocation.getType();
    auto shared = dyn_cast<SwizzledSharedEncodingAttr>(original.getEncoding());
    if (!shared || shared.getOrder().size() != 2 || original.getShape().size() < 2) {
      if (preview && isa<HCUMlsSharedEncodingAttr>(original.getEncoding()))
        rejected.push_back(Object{{"allocation_root", root}, {"reason", "MLS instruction family owns the descriptor"}});
      continue;
    }
    auto shape = original.getShape().take_back(2);
    llvm::SmallSetVector<Value, 32> descriptors;
    SmallVector<Value> pending{allocation.getResult()};
    SmallVector<RankedTensorType> producers;
    SmallVector<DotOperandEncodingAttr> consumers;
    Array dotOrigins;
    bool supported = true;
    if (allocation.getSrc()) {
      auto source = dyn_cast<RankedTensorType>(allocation.getSrc().getType());
      if (!source || source.getShape() != shape) continue;
      producers.push_back(source);
    }
    while (!pending.empty() && supported) {
      Value value = pending.pop_back_val();
      if (!descriptors.insert(value)) continue;
      if (auto other = value.getDefiningOp<LocalAllocOp>(); other && other != allocation) {
        supported = false; break; // Never conflate distinct allocations through a phi.
      }
      if (auto edges = channels.find(value); edges != channels.end())
        pending.append(edges->second.begin(), edges->second.end());
      auto type = dyn_cast<MemDescType>(value.getType());
      if (!type || type.getShape().size() < 2 || type.getShape().take_back(2) != shape ||
          type.getElementType() != original.getElementType() || type.getEncoding() != shared) {
        supported = false; break;
      }
      for (Operation *user : value.getUsers()) {
        if (auto load = dyn_cast<LocalLoadOp>(user)) {
          auto result = cast<RankedTensorType>(load.getType());
          auto operand = dyn_cast<DotOperandEncodingAttr>(result.getEncoding());
          if (load.getSrc() != value || result.getShape() != shape || !operand) { supported = false; break; }
          consumers.push_back(operand);
          if (preview && load->hasOneUse()) {
            Operation *dot = *load->getUsers().begin();
            if (isa<DotOp>(dot))
              dotOrigins = originJSON(dot->getLoc());
          }
        } else if (auto store = dyn_cast<LocalStoreOp>(user)) {
          auto source = cast<RankedTensorType>(store.getSrc().getType());
          if (store.getDst() != value || source.getShape() != shape) { supported = false; break; }
          producers.push_back(source);
        } else if (user->getName().getStringRef() == "ttg.memdesc_index" ||
                   user->getName().getStringRef() == "ttg.memdesc_subslice") {
          for (Value result : user->getResults()) {
            if (!isa<MemDescType>(result.getType())) { supported = false; break; }
            pending.push_back(result);
          }
        } else if (isa<scf::ForOp, scf::IfOp, scf::WhileOp, scf::YieldOp, scf::ConditionOp>(user)) {
          if (!channels.count(value)) { supported = false; break; }
        } else if (user->getName().getStringRef() == "ttg.local_dealloc") {
          continue;
        } else {
          // Includes raw tle.local_pointers, descriptor casts/transposes,
          // unknown async protocols, calls and unproved loop descriptor ABIs.
          supported = false; break;
        }
      }
    }
    if (!supported || producers.empty() || consumers.empty()) {
      if (preview)
        rejected.push_back(Object{{"reason", "private allocation has an unsupported alias, writer or consumer"}});
      continue;
    }
    auto consumer = consumers.front();
    if (!llvm::all_of(consumers, [&](auto value) { return value == consumer; })) continue;
    SmallVector<unsigned> order;
    for (auto producer : producers) {
      auto blocked = dyn_cast<BlockedEncodingAttr>(producer.getEncoding());
      if (!blocked || producer.getRank() != 2) { supported = false; break; }
      if (order.empty()) order = llvm::to_vector(blocked.getOrder());
      else if (ArrayRef<unsigned>(order) != blocked.getOrder()) { supported = false; break; }
    }
    if (!supported) continue;
    auto factory = SwizzledSharedEncodingAttr::get(module.getContext(), consumer, shape,
        order, shared.getCTALayout(), original.getElementType(), false);
    Attribute desired = factory;
    unsigned bits = original.getElementType().getIntOrFloatBitWidth();
    int64_t row = shape[order.front()];
    // Repeating 32 four-byte bank words is a candidate boundary. Actual
    // conflicts depend on the emitted instruction's active service group.
    unsigned pad = std::max<unsigned>(factory.getVec(), 32 / std::max(1u, bits));
    bool repeatsBanks = bits >= 8 && row * bits % 1024 == 0;
    bool rotate = factory.getMaxPhase() > 1 &&
        shape[order.back()] > factory.getMaxPhase() * factory.getPerPhase();
    const bool staticTile = descriptors.size() == 1 && original.getShape() == shape &&
                            original.getShape() == original.getAllocShape();
    auto reader = RankedTensorType::get(shape, original.getElementType(), consumer);
    auto profiles = [&](Attribute layout) {
      SmallVector<std::optional<BankProfile>, 2> result;
      if (staticTile) {
        result.push_back(bankProfile(reader, layout, true));
        for (auto producer : producers)
          result.push_back(bankProfile(producer, layout, false));
      }
      return result;
    };
    auto before = profiles(shared);
    // Solve a single binary phase: perturb the first column group with a
    // row bit. Stop at the first phase changing a known reader/writer group.
    Attribute bankPhase;
    if ((preview || mode == "shared-bank-phase") && staticTile && row >= 2 * factory.getVec() &&
        llvm::any_of(before, [](const auto &p) { return p.has_value(); })) {
      for (int64_t perPhase = 1; perPhase < shape[order.back()]; perPhase *= 2) {
        auto proposed = SwizzledSharedEncodingAttr::get(module.getContext(), factory.getVec(),
            perPhase, 2, order, shared.getCTALayout());
        if (proposed == shared || proposed == factory) continue;
        auto after = profiles(proposed);
        if (llvm::any_of(llvm::zip(before, after), [](auto pair) {
              auto [a, b] = pair;
              return a && b && !(*a == *b);
            })) {
          bankPhase = proposed;
          break;
        }
      }
    }
    if (mode == "shared-bank-phase") {
      if (!bankPhase) continue;
      desired = bankPhase;
    }
    if (mode == "shared-no-phase")
      desired = SwizzledSharedEncodingAttr::get(module.getContext(), factory.getVec(), 1, 1,
                                                order, shared.getCTALayout());
    if (mode == "shared-rotating") {
      if (!rotate) continue;
      desired = AMDRotatingSharedEncodingAttr::get(module.getContext(), factory.getVec(),
          factory.getPerPhase(), factory.getMaxPhase(), order, shared.getCTALayout());
    }
    // A rank-two private tile with no subviews has one allocation origin.
    // Staged/subsliced padded layouts need an independent offset proof.
    bool canPad = repeatsBanks && descriptors.size() == 1 && original.getShape().size() == 2 &&
                  original.getShape() == original.getAllocShape() && pad < row && pad * bits % 1024 != 0;
    bool canShear = canPad && ArrayRef<unsigned>(order) == shared.getOrder() &&
                    shape[order.back()] > 1 && llvm::isPowerOf2_64(row);
    if (mode == "shared-linear") {
      if (!canShear) continue;
      // Change the first row's bank phase while retaining low vector bits.
      auto linear = toLinearLayout(shape, shared);
      auto bases = linear.getBases();
      auto &offset = bases[StringAttr::get(module.getContext(), "offset")];
      unsigned rowBit = llvm::Log2_64(row), columnBit = llvm::Log2_64(pad);
      if (rowBit >= offset.size() || columnBit >= rowBit) continue;
      for (unsigned dim = 0; dim < shape.size(); ++dim)
        offset[rowBit][dim] ^= offset[columnBit][dim];
      desired = SharedLinearEncodingAttr::get(module.getContext(),
          LinearLayout(std::move(bases), linear.getOutDims(), true), shared.getAlignment());
    }
    if (mode == "shared-padded") {
      if (!canPad) continue;
      desired = PaddedSharedEncodingAttr::get(module.getContext(), {{static_cast<unsigned>(row), pad}},
                                              order, shape, shared.getCTALayout());
    }
    if (!preview && desired == shared) continue;
    auto changed = MemDescType::get(original.getShape(), original.getElementType(), desired,
        original.getMemorySpace(), original.getMutableMemory(), original.getAllocShape());
    auto elements = [](MemDescType type) {
      if (auto padded = dyn_cast<PaddedSharedEncodingAttr>(type.getEncoding()))
        return padded.getPaddedSize(getShapePerCTA(type));
      auto dims = getAllocationShapePerCTA(type);
      return std::accumulate(dims.begin(), dims.end(), int64_t(1), std::multiplies<int64_t>());
    };
    int64_t beforeElements = elements(original), afterElements = elements(changed);
    if (mode != "shared-padded" && beforeElements != afterElements) {
      rejected.push_back(Object{{"reason", "shared interface changes allocation footprint"}}); continue;
    }
    if (!preview)
      for (Value value : descriptors) {
        auto type = cast<MemDescType>(value.getType());
        value.setType(MemDescType::get(type.getShape(), type.getElementType(), desired,
            type.getMemorySpace(), type.getMutableMemory(), type.getAllocShape()));
      }
    Array conflictEvidence;
    auto after = profiles(desired);
    for (unsigned i = 0; i < before.size(); ++i) {
      Object side{{"access", i ? "write" : "read"}, {"user_index", i ? i - 1 : 0}};
      if (before[i]) side["before"] = before[i]->json();
      if (after[i]) side["after"] = after[i]->json();
      conflictEvidence.push_back(std::move(side));
    }
    groups.push_back(Object{{"tag", "hcu.layout.shared.group" + std::to_string(groups.size())},
        {"kind", preview ? "typed-shared-interface-potential" : "typed-shared-interface"},
        {"old_encoding", printAttribute(shared)}, {"new_encoding", printAttribute(desired)},
        {"origins", std::move(origins)}, {"dot_origins", std::move(dotOrigins)},
        {"allocation_root", root}, {"rotating_supported", rotate},
        {"padding_supported", canPad}, {"linear_supported", canShear}, {"old_bytes", beforeElements * bits / 8},
        {"new_bytes", afterElements * bits / 8}, {"bank_width_bytes", 4}, {"bank_count", 32},
        {"bank_phase_supported", static_cast<bool>(bankPhase)},
        {"bank_conflict_model", "generic fully active single-address DS service groups"},
        {"bank_conflicts", std::move(conflictEvidence)},
        {"allocation_elements", afterElements}, {"allocation_bytes", afterElements * original.getElementType().getIntOrFloatBitWidth() / 8},
        {"descriptor_values", int64_t(descriptors.size())}, {"all_typed_users_rewritten", !preview}, {"per_field_scf_layout_channels", true},
        {"no_raw_pointer_escape", true}, {"shape_dtype_lifetime_sync_preserved", true},
        {"native_dot_operand_factory", desired == factory}});
  }
  if (failed(verify(clone)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Typed shared-interface graph failed verification");
  Object proof{{"schema", "hcu-shared-interface.v1"}, {"mode", mode.str()},
      {"ir_stage", "ttgir"}, {"source_fingerprint", hcuLayoutModuleFingerprint(module)},
      {"transformed_fingerprint", hcuLayoutModuleFingerprint(clone)}, {"groups", std::move(groups)},
      {"rejected", std::move(rejected)}, {"gpu_correctness_checked", false}};
  return HcuStaticPackingResult{storage.release(), llvm::formatv("{0:2}", llvm::json::Value(std::move(proof))).str()};
}
} // namespace
