// Included by the port probe after the archived rank-two candidate helpers.
static bool admitsRankTwoOrder(const Node &node) {
  Operation *op = node.op;
  auto anchor = node.anchor;
  auto geometry = blocked(anchor);
  if (!geometry || geometry.getOrder().size() != 2 || !anchor.hasStaticShape() ||
      op->getNumRegions())
    return false;

  auto equalTensorDomain = [&](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && tensor.hasStaticShape() &&
           tensor.getShape() == anchor.getShape() &&
           tensor.getEncoding() == anchor.getEncoding();
  };
  auto ports = llvm::concat<Type>(op->getOperandTypes(), op->getResultTypes());
  if (node.access.data) {
    if (!isa<tt::LoadOp, tt::StoreOp>(op) || anchor.getRank() != 2 ||
        anchor.getEncoding() != geometry)
      return false;
    auto address = dyn_cast<RankedTensorType>(node.access.address.getType());
    auto pointer = address ? dyn_cast<tt::PointerType>(address.getElementType())
                           : tt::PointerType();
    return pointer && pointer.getAddressSpace() == 1 &&
           llvm::all_of(ports, equalTensorDomain);
  }

  auto slice = dyn_cast<ttg::SliceEncodingAttr>(anchor.getEncoding());
  return slice && anchor.getRank() == 1 && slice.getParent() == geometry &&
      op->hasTrait<OpTrait::Elementwise>() &&
      llvm::all_of(ports, equalTensorDomain);
}

static Layouts rankTwoOrderLayouts(ttg::BlockedEncodingAttr ordinary) {
  auto order = ordinary.getOrder();
  return {ordinary, ttg::BlockedEncodingAttr::get(
      ordinary.getContext(), ordinary.getSizePerThread(),
      ordinary.getThreadsPerWarp(), ordinary.getWarpsPerCTA(),
      {order[1], order[0]}, ordinary.getCTALayout())};
}

// Prove that a plain global access supplies the same vector packet address
// multiset to each wave. A permutation of lane bits leaves wave-wide sectors
// unchanged even when the first non-redundant lane axis changes.
static bool sameWaveAddressPackets(const Node &node,
                                   ttg::BlockedEncodingAttr candidate) {
  if (!node.access.data || !admitsRankTwoOrder(node))
    return false;
  auto ordinary = blocked(node.anchor);
  auto choices = rankTwoOrderLayouts(ordinary);
  if (candidate != choices[1])
    return false;
  auto address = cast<RankedTensorType>(node.access.address.getType());
  auto base = ttg::toLinearLayout(address);
  auto changed = ttg::toLinearLayout(relayout(address, candidate));
  if (!llvm::equal(base.getOutDimNames(), changed.getOutDimNames()) ||
      !llvm::equal(base.getOutDimSizes(), changed.getOutDimSizes()))
    return false;
  auto left = base.getBases();
  auto right = changed.getBases();
  auto lane = StringAttr::get(address.getContext(), "lane");
  llvm::sort(left[lane]);
  llvm::sort(right[lane]);
  return llvm::equal(left, right);
}

// This registered packed cast has the same number of in-lane conversions when
// only the linear traversal order changes. Keep its fixed-W cost as a common
// term. The projected native scorer still charges the full typed endpoint.
static std::optional<unsigned> rankTwoOrderPackedCast(
    Operation *op, ttg::BlockedEncodingAttr geometry) {
  auto castOp = dyn_cast<tt::FpToFpOp>(op);
  if (!castOp || !geometry || geometry.getOrder().size() != 2 ||
      castOp.getRounding() != tt::RoundingMode::RTNE)
    return std::nullopt;
  auto input = dyn_cast<RankedTensorType>(castOp.getSrc().getType());
  auto output = dyn_cast<RankedTensorType>(castOp.getResult().getType());
  if (!input || !output || input.getRank() != 2 || !input.hasStaticShape() ||
      input.getEncoding() != geometry || output.getEncoding() != geometry ||
      input.getShape() != output.getShape() || !input.getElementType().isF32() ||
      !isa<Float8E4M3FNType>(output.getElementType()))
    return std::nullopt;
  auto size = geometry.getSizePerThread();
  auto lanes = geometry.getThreadsPerWarp();
  auto warps = geometry.getWarpsPerCTA();
  if (size[0] != 1 || size[1] % 2 || input.getDimSize(1) < size[1])
    return std::nullopt;
  for (unsigned axis = 0; axis < 2; ++axis)
    if (input.getDimSize(axis) != int64_t(size[axis]) * lanes[axis] * warps[axis])
      return std::nullopt;
  return size[1] / 2;
}

static bool admitsRankTwoOrderStructural(Operation *op,
                                         ArrayRef<RankedTensorType> ports,
                                         ttg::BlockedEncodingAttr geometry) {
  if (!geometry || geometry.getOrder().size() != 2 || op->getNumRegions() ||
      !isa<arith::ConstantOp, tt::MakeRangeOp, tt::SplatOp, tt::AddPtrOp,
           tt::BitcastOp, tt::BroadcastOp, tt::ExpandDimsOp>(op))
    return false;
  if (auto expand = dyn_cast<tt::ExpandDimsOp>(op)) {
    auto input = dyn_cast<RankedTensorType>(expand->getOperand(0).getType());
    auto slice = input ? dyn_cast<ttg::SliceEncodingAttr>(input.getEncoding())
                       : ttg::SliceEncodingAttr();
    if (!slice || slice.getDim() != expand.getAxis())
      return false;
  }
  return llvm::all_of(ports, [&](RankedTensorType type) {
    if (!type.hasStaticShape())
      return false;
    if (type.getRank() == 2)
      return type.getEncoding() == geometry;
    auto slice = dyn_cast<ttg::SliceEncodingAttr>(type.getEncoding());
    return type.getRank() == 1 && slice && slice.getParent() == geometry;
  });
}
