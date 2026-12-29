#include "rank_two_order.h"
// Included by the frozen native-panel TU after node and conversion helpers.

static constexpr llvm::StringLiteral ordinaryPort = "ordinary";

struct PortOperation {
  std::string id;
  std::string status;
  std::string original;
  Layouts layouts;
  std::map<std::string, double> prices;
  std::map<std::string, json::Object> unaryFacts;

  bool variable() const { return status == "priced" || status == "structural" || status == "priced-rank-two"; }
};

using PortInventory = llvm::MapVector<Operation *, PortOperation>;

PortInventory portInventory(ModuleOp module, ArrayRef<Node> nodes,
                            const llvm::DenseMap<Operation *, unsigned> &ordinals, bool admitPricedSubset) {
  llvm::DenseMap<Operation *, const Node *> priced;
  for (const Node &node : nodes) priced[node.op] = &node;
  tt::ModuleAxisInfoAnalysis axes(module);
  PortInventory inventory;
  module->walk<WalkOrder::PreOrder>([&](Operation *op) {
    auto id = nodeId(ordinals.lookup(op));
    if (isa<ttg::ConvertLayoutOp>(op)) return;
    SmallVector<RankedTensorType> types;
    for (auto type : llvm::concat<Type>(op->getOperandTypes(), op->getResultTypes()))
      if (auto tensor = dyn_cast<RankedTensorType>(type); tensor && tensor.getEncoding())
        types.push_back(tensor);
    if (types.empty()) return;
    auto layout = blocked(types.front());
    bool admitsRankOne = layout && layout.getOrder().size() == 1 && !op->getNumRegions() &&
      llvm::all_of(types, [&](RankedTensorType type) {
        return type.hasStaticShape() && type.getRank() == 1 && type.getEncoding() == layout;
      });
    auto node = priced.lookup(op);
    PortOperation entry{id, "fixed-unsupported", {}, {}, {}, {}};
    if (node) {
      auto geometry = blocked(node->anchor);
      entry.original = printed(Attribute(geometry));
      bool order = admitsRankTwoOrder(*node);
      // Search the same fixed-width geometry as elementwise nodes for plain
      // static global loads/stores. Keep the compact order-only inventory
      // for normalized readback, which never proposes new assignments.
      bool mixed = admitsRankTwo(*node) ||
                   (admitPricedSubset && order && node->access.data);
      bool rankTwo = mixed || order;
      auto choices = mixed ? mixedRankTwoLayouts(geometry)
                     : order ? rankTwoOrderLayouts(geometry) : layouts(geometry);
      for (auto candidate : choices) {
        auto key = printed(Attribute(candidate));
        if (auto price = nodePrice(*node, candidate, axes)) {
          entry.prices.emplace(key, std::round(*price * 1e9) / 1e9);
          auto facts = unaryFacts(*node, candidate, axes);
          if (sameWaveAddressPackets(*node, candidate))
            facts["wave_address_packet_equivalence"] = "native-lane-bit-permutation";
          entry.unaryFacts.emplace(key, std::move(facts));
        }
      }
      if (rankTwo && admitPricedSubset &&
          entry.prices.count(entry.original)) {
        entry.status = "priced-rank-two";
        for (auto candidate : choices)
          if (entry.prices.count(printed(Attribute(candidate))))
            entry.layouts.push_back(candidate);
      } else if (entry.prices.size() != choices.size()) {
        entry.status = "fixed-incomplete-unary";
      } else if (rankTwo) {
        entry.status = "priced-rank-two";
        entry.layouts = std::move(choices);
      } else if (!admitsRankOne) {
        entry.status = "fixed-outside-rank-one";
      } else {
        entry.status = "priced";
        entry.layouts = layouts(layout);
      }
    } else if (admitsRankOne && isa<arith::ConstantOp, tt::MakeRangeOp, tt::SplatOp,
                                        tt::AddPtrOp, tt::BitcastOp>(op)) {
      entry.status = "structural";
      entry.original = printed(Attribute(layout));
      entry.layouts = layouts(layout);
    } else if (auto packs = rankTwoOrderPackedCast(op, layout)) {
      entry.status = "priced-rank-two";
      entry.original = printed(Attribute(layout));
      entry.layouts = rankTwoOrderLayouts(layout);
      for (auto candidate : entry.layouts) {
        auto key = printed(Attribute(candidate));
        entry.prices.emplace(key, 0);
        entry.unaryFacts.emplace(key, json::Object{
          {"method", "fixed-w-common-packed-cast"},
          {"packs_per_active_lane", *packs}, {"layout_delta_only", true}});
      }
    } else if (admitsRankTwoOrderStructural(op, types, layout)) {
      entry.status = "structural";
      entry.original = printed(Attribute(layout));
      entry.layouts = rankTwoOrderLayouts(layout);
    }
    inventory.insert({op, std::move(entry)});
  });
  return inventory;
}

struct PortUse {
  OpOperand *operand;
  RankedTensorType expected;
  SmallVector<Operation *> oldConversions;
};

using PortGroup = std::pair<Value, SmallVector<PortUse>>;

SmallVector<PortGroup> portGroups(ModuleOp module) {
  llvm::DenseMap<std::pair<Value, Block *>, unsigned> index;
  SmallVector<PortGroup> groups;
  module->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<ttg::ConvertLayoutOp>(op)) return;
    for (OpOperand &operand : op->getOpOperands()) {
      Value source = operand.get();
      auto expected = dyn_cast<RankedTensorType>(source.getType());
      if (!expected || !expected.getEncoding()) continue;
      SmallVector<Operation *> conversions;
      while (auto convert = source.getDefiningOp<ttg::ConvertLayoutOp>()) {
        conversions.push_back(convert.getOperation());
        source = convert.getOperand();
      }
      std::reverse(conversions.begin(), conversions.end());
      auto [it, inserted] = index.try_emplace({source, op->getBlock()}, groups.size());
      if (inserted) groups.emplace_back(source, SmallVector<PortUse>{});
      groups[it->second].second.push_back({&operand, expected, std::move(conversions)});
    }
  });
  return groups;
}

// A common two-axis parent must produce the same full tensor on both
// ports, including slice axes. The catalogue is still compact: this proof
// permits a demand to cross an edge, it does not enumerate structural labels.
static bool demandEdge(const PortInventory &inventory, Value source,
                       const PortUse &use) {
  auto from = inventory.find(source.getDefiningOp());
  auto to = inventory.find(use.operand->getOwner());
  auto eligible = [&](auto it) {
    return it != inventory.end() && !it->second.layouts.empty() &&
           (it->second.status == "structural" ||
            it->second.status == "priced-rank-two") &&
           it->second.layouts.front().getOrder().size() == 2;
  };
  if (!eligible(from) || !eligible(to) || from == to) return false;
  auto a = from->second.layouts.front();
  auto b = to->second.layouts.front();
  auto count = [](ArrayRef<unsigned> dims) { return dims[0] * dims[1]; };
  return a.getCTALayout() == b.getCTALayout() &&
         count(a.getThreadsPerWarp()) == count(b.getThreadsPerWarp()) &&
         count(a.getWarpsPerCTA()) == count(b.getWarpsPerCTA()) &&
         relayout(cast<RankedTensorType>(source.getType()), a) ==
             relayout(use.expected, a);
}

// Only reuse native, priced attributes retained in this same narrowed graph.
// Re-prove reachability on each writeback. A label in an unrelated component,
// an unsupported port or a disconnected cycle cannot authorize a new layout.
static bool bindStructuralDemands(ModuleOp module, PortInventory &inventory,
                                  const json::Object &domains) {
  using LabelSet = llvm::StringSet<>;
  llvm::DenseMap<Operation *, LabelSet> requested;
  bool needsBinding = false;
  for (auto &[op, entry] : inventory) {
    if (!entry.variable()) continue;
    auto *allowed = domains.getArray(entry.id);
    if (!allowed || allowed->empty()) return false;
    auto &labels = requested[op];
    for (auto &value : *allowed) {
      auto label = value.getAsString();
      if (!label || !labels.insert(*label).second) return false;
    }
    if (entry.status == "structural" &&
        entry.layouts.front().getOrder().size() == 2) {
      unsigned known = 0;
      for (auto layout : entry.layouts)
        known += labels.count(printed(Attribute(layout)));
      needsBinding |= known < labels.size();
    }
  }
  if (!needsBinding) return true;

  llvm::DenseMap<Operation *, SmallVector<Operation *>> links;
  for (auto &[source, uses] : portGroups(module)) {
    auto *producer = source.getDefiningOp();
    for (auto &use : uses) {
      if (!demandEdge(inventory, source, use)) continue;
      auto *consumer = use.operand->getOwner();
      if (inventory.find(consumer)->second.status == "structural")
        links[producer].push_back(consumer);
      if (inventory.find(producer)->second.status == "structural")
        links[consumer].push_back(producer);
    }
  }

  using Layout = ttg::BlockedEncodingAttr;
  SmallVector<std::pair<Operation *, Layout>> pending;
  for (auto &[op, entry] : inventory) {
    if (entry.status != "priced-rank-two" || !links.count(op)) continue;
    for (auto layout : entry.layouts) {
      auto label = printed(Attribute(layout));
      if (requested[op].count(label) && entry.prices.count(label))
        pending.emplace_back(op, layout);
    }
  }
  while (!pending.empty()) {
    auto [op, layout] = pending.pop_back_val();
    auto label = printed(Attribute(layout));
    auto it = links.find(op);
    if (it == links.end()) continue;
    for (auto *peer : it->second) {
      if (!requested[peer].erase(label)) continue;
      auto &layouts = inventory.find(peer)->second.layouts;
      if (!llvm::is_contained(layouts, layout)) layouts.push_back(layout);
      pending.emplace_back(peer, layout);
    }
  }
  return true;
}

json::Object extractPorts(ModuleOp module, const PortInventory &inventory,
                         const llvm::DenseMap<Operation *, unsigned> &ordinals, bool catalogue, bool dotFacts) {
  auto opId = [&](Operation *op) { return nodeId(ordinals.lookup(op)); };
  llvm::DenseMap<Block *, unsigned> blockIds;
  llvm::DenseMap<Operation *, unsigned> loopIds;
  json::Array blocks, explicitConversions;
  module->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<scf::ForOp>(op)) loopIds[op] = loopIds.size();
    for (Region &region : op->getRegions())
      for (Block &block : region) blockIds[&block] = blockIds.size();
    if (auto convert = dyn_cast<ttg::ConvertLayoutOp>(op))
      explicitConversions.push_back(json::Object{{"op", opId(op)},
          {"before", printed(convert.getOperand().getType())},
          {"after", printed(convert.getResult().getType())}});
  });
  module->walk<WalkOrder::PreOrder>([&](Operation *op) {
    for (Region &region : op->getRegions()) {
      for (Block &block : region) {
        json::Array loops, branches, predecessors;
        for (Block *pred : block.getPredecessors()) predecessors.push_back(blockIds.lookup(pred));
        for (Block *site = &block; site && site->getParentOp();
             site = site->getParentOp()->getBlock()) {
          Operation *parent = site->getParentOp();
          if (auto loop = loopIds.find(parent); loop != loopIds.end()) loops.push_back(loop->second);
          if (isa<scf::IfOp, scf::WhileOp, scf::IndexSwitchOp>(parent) ||
              site != &site->getParent()->front()) branches.push_back(blockIds.lookup(site));
        }
        blocks.push_back(json::Object{{"id", blockIds.lookup(&block)}, {"owner", opId(op)},
            {"owner_op", op->getName().getStringRef()}, {"loops", std::move(loops)},
            {"branches", std::move(branches)}, {"predecessors", std::move(predecessors)}});
      }
    }
  });
  json::Object ops;
  for (const auto &[op, entry] : inventory) {
    json::Object prices, unaryFacts;
    for (const auto &[key, value] : entry.unaryFacts) unaryFacts[key] = json::Object(value);
    json::Array legal;
    for (const auto &[key, value] : entry.prices) prices[key] = value;
    for (auto layout : entry.layouts) legal.push_back(printed(Attribute(layout)));
    ops[entry.id] = json::Object{{"status", entry.status}, {"op", op->getName().getStringRef()},
        {"block", blockIds.lookup(op->getBlock())}, {"location", printed(op->getLoc())},
        {"original", entry.original}, {"unary", std::move(prices)}, {"unary_facts", std::move(unaryFacts)}, {"legal", std::move(legal)}};
  }
  llvm::DenseMap<Type, unsigned> typeIds;
  json::Array types, facts, rows;
  auto typeId = [&](RankedTensorType type) {
    auto [it, inserted] = typeIds.try_emplace(type, typeIds.size());
    if (inserted) types.push_back(printed(Type(type)));
    return it->second;
  };
  auto options = [&](Operation *op, RankedTensorType type) {
    std::map<std::string, RankedTensorType> result;
    auto it = inventory.find(op);
    if (it == inventory.end() || !it->second.variable()) {
      result[ordinaryPort.str()] = type;
    } else {
      for (auto layout : it->second.layouts)
        result[printed(Attribute(layout))] = relayout(type, layout);
    }
    return result;
  };
  auto table = [&](const auto &options) {
    json::Object result;
    for (auto &[key, type] : options) result[key] = typeId(type);
    return result;
  };
  llvm::DenseSet<std::pair<Type, Type>> emitted;
  ConversionTable conversionTable{module->getContext()};
  auto supported = [dotFacts](RankedTensorType type) {
    if (dotFacts && type.hasStaticShape() &&
        (type.getRank() == 2 || type.getRank() == 3)) {
      if (auto dot = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(type.getEncoding()))
        return isa<ttg::BlockedEncodingAttr>(dot.getParent());
    }
    return type.hasStaticShape() && isa_and_nonnull<ttg::BlockedEncodingAttr,
        ttg::SliceEncodingAttr, ttg::LinearEncodingAttr>(type.getEncoding());
  };
  for (auto &[source, uses] : portGroups(module)) {
    Operation *producer = source.getDefiningOp();
    auto name = producer ? opId(producer) :
        "b" + std::to_string(blockIds.lookup(cast<BlockArgument>(source).getOwner()));
    auto resultNumber = producer ? cast<OpResult>(source).getResultNumber() :
                                   cast<BlockArgument>(source).getArgNumber();
    auto from = options(producer, cast<RankedTensorType>(source.getType()));
    json::Array demands;
    for (auto &use : uses) {
      Operation *consumer = use.operand->getOwner();
      auto to = options(consumer, use.expected);
      json::Array through;
      for (Operation *convert : use.oldConversions) through.push_back(opId(convert));
      demands.push_back(json::Object{{"op", opId(consumer)},
          {"ordinal", use.operand->getOperandNumber()}, {"port", table(to)},
          {"demand_edge", demandEdge(inventory, source, use)},
          {"through", std::move(through)}});
      if (catalogue) continue;
      for (const auto &[left, src] : from)
        for (const auto &[right, dst] : to) {
          if (src == dst || !supported(src) || !supported(dst) ||
              !emitted.insert({src, dst}).second) continue;
          facts.push_back(json::Object{{"from", typeId(src)}, {"to", typeId(dst)},
              {"fact", json::Object(conversionTable.facts(src, dst))}});
        }
    }
    rows.push_back(json::Object{{"value", name + ":" + std::to_string(resultNumber)},
        {"producer", name}, {"block", blockIds.lookup(uses.front().operand->getOwner()->getBlock())},
        {"result", table(from)}, {"uses", std::move(demands)}});
  }
  return json::Object{{"ops", std::move(ops)}, {"blocks", std::move(blocks)},
      {"for_count", loopIds.size()}, {"types", std::move(types)}, {"facts", std::move(facts)},
      {"groups", std::move(rows)}, {"explicit", std::move(explicitConversions)}};
}

bool applyPorts(ModuleOp module, const PortInventory &inventory, const json::Object &plan) {
  llvm::DenseMap<Operation *, ttg::BlockedEncodingAttr> selected;
  for (const auto &[op, entry] : inventory) {
    auto requested = plan.getString(entry.id);
    if (!requested) continue;
    auto it = llvm::find_if(entry.layouts, [&](auto layout) {
      return printed(Attribute(layout)) == *requested;
    });
    if (it == entry.layouts.end() || *requested == entry.original) return false;
    selected[op] = *it;
  }
  if (selected.size() != plan.size()) return false;
  auto groups = portGroups(module);
  for (const auto &[op, layout] : selected) {
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      auto elements = dyn_cast<DenseElementsAttr>(constant.getValue());
      if (!elements) return false;
      auto type = relayout(cast<RankedTensorType>(elements.getType()), layout);
      constant.setValueAttr(elements.reshape(type));
    }
    for (Value result : op->getResults())
      if (auto type = dyn_cast<RankedTensorType>(result.getType()))
        result.setType(relayout(type, layout));
  }
  OpBuilder builder(module);
  for (auto &[source, uses] : groups) {
    if (!selected.count(source.getDefiningOp()) && llvm::none_of(uses, [&](auto &use) {
          return selected.count(use.operand->getOwner());
        })) continue;
    llvm::DenseMap<Type, Value> materialized;
    for (auto &use : uses) {
      Operation *consumer = use.operand->getOwner();
      auto expected = use.expected;
      if (auto layout = selected.lookup(consumer)) expected = relayout(expected, layout);
      if (expected == source.getType()) {
        use.operand->set(source);
        continue;
      }
      auto [it, inserted] = materialized.try_emplace(expected, Value());
      if (inserted) {
        builder.setInsertionPoint(consumer);
        it->second = builder.create<ttg::ConvertLayoutOp>(consumer->getLoc(), expected, source);
      }
      use.operand->set(it->second);
    }
  }
  SmallVector<Operation *> oldConversions;
  module->walk([&](ttg::ConvertLayoutOp convert) { oldConversions.push_back(convert); });
  for (Operation *convert : llvm::reverse(oldConversions))
    if (convert->use_empty()) convert->erase();
  return succeeded(verify(module));
}
