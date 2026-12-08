// Included after the unchanged historical node-pricing helpers.
static json::Object unaryFacts(const Node &node, ttg::BlockedEncodingAttr layout,
                               tt::ModuleAxisInfoAnalysis &axes) {
  auto type = relayout(node.anchor, layout);
  auto linear = ttg::toLinearLayout(type);
  auto masks = linear.getFreeVariableMasks();
  auto dim = [&](StringRef name) { return StringAttr::get(type.getContext(), name); };
  auto size = [&](StringRef name) { return int64_t(linear.getInDimSize(dim(name))); };
  auto unique = [&](StringRef name) {
    return size(name) >> llvm::popcount(unsigned(masks.lookup(dim(name))));
  };
  json::Array operands;
  for (auto operand : node.op->getOperandTypes()) {
    auto tensor = dyn_cast<RankedTensorType>(operand);
    operands.emplace_back(printed(tensor ? tensor.getElementType() : operand));
  }
  json::Object facts{
      {"kind", "vector"}, {"shape_elements", type.getNumElements()},
      {"rank", type.getRank()}, {"element_type", printed(type.getElementType())},
      {"element_bits", int64_t(type.getElementTypeBitWidth())},
      {"operand_types", std::move(operands)},
      {"register_slots", size("register")}, {"distinct_register_slots", unique("register")},
      {"wave_slots", size("warp")}, {"distinct_wave_slots", unique("warp")},
      {"distinct_lane_slots", unique("lane")}};
  if (node.access.data) {
    const auto work = memoryWork(node, layout, axes);
    if (!work) return {};
    bool store = isa<tt::StoreOp, hcu::BufferStoreOp>(node.op);
    bool buffer = isa<hcu::BufferLoadOp, hcu::BufferStoreOp>(node.op);
    auto pointerType = cast<RankedTensorType>(node.access.address.getType());
    auto pointerLinear = ttg::toLinearLayout(relayout(pointerType, layout));
    auto pointerMasks = pointerLinear.getFreeVariableMasks();
    auto pointerUnique = [&](StringRef name) {
      return int64_t(pointerLinear.getInDimSize(dim(name))) >>
             llvm::popcount(unsigned(pointerMasks.lookup(dim(name))));
    };
    facts["kind"] = store ? "store" : "load";
    facts["buffer"] = buffer;
    facts["masked"] = bool(node.access.mask);
    facts["memory_geometry_work"] = work->work;
    facts["wave_packets_at_full_mask"] = int64_t(work->instructions);
    facts["vector_elements_per_lane"] = int64_t(work->vectorElements);
    facts["contiguous_lanes_per_group"] = int64_t(work->uniqueLanes);
    facts["segments_per_group_upper"] = int64_t(work->segments);
    facts["lane_stride_bytes"] = int64_t(work->laneStrideBytes);
    facts["address_distinct_waves"] = pointerUnique("warp");
    facts["address_distinct_lanes"] = pointerUnique("lane");
  } else if (auto reduce = dyn_cast<tt::ReduceOp>(node.op)) {
    unsigned axis = reduce.getAxis(), rootAxis = axis;
    for (Attribute encoding = type.getEncoding();
         auto slice = dyn_cast<ttg::SliceEncodingAttr>(encoding);
         encoding = slice.getParent())
      if (slice.getDim() <= rootAxis) ++rootAxis;
    auto local = ttg::getElemsPerThread(type)[axis];
    facts["kind"] = "reduction";
    facts["reduction_axis_elements"] = type.getDimSize(axis);
    facts["reduction_local_slots"] = int64_t(local);
    facts["reduction_lane_slots"] = int64_t(layout.getThreadsPerWarp()[rootAxis]);
    facts["reduction_wave_slots"] = int64_t(layout.getWarpsPerCTA()[rootAxis]);
  }
  return facts;
}
