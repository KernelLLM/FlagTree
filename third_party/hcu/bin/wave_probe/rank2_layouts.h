// Included by the native port probe after the ordinary blocked-layout helpers.
static Layouts rankTwoLayouts(ttg::BlockedEncodingAttr original) {
  Layouts choices{original};
  auto threads = original.getThreadsPerWarp();
  if (threads.size() != 2) return choices;
  unsigned width = threads[0] * threads[1];
  for (unsigned major = 1; major <= width; major *= 2) {
    auto choice = ttg::BlockedEncodingAttr::get(
        original.getContext(), original.getSizePerThread(), {major, width / major},
        original.getWarpsPerCTA(), original.getOrder(), original.getCTALayout());
    if (choice != original) choices.push_back(choice);
  }
  return choices;
}

static bool admitsRankTwo(const Node &node) {
  auto anchor = node.anchor;
  auto layout = dyn_cast<ttg::BlockedEncodingAttr>(anchor.getEncoding());
  if (anchor.getRank() != 2 || !layout || node.access.data) return false;
  auto full = [&](Type t) {
    auto tensor = dyn_cast<RankedTensorType>(t);
    return tensor && tensor.getShape() == anchor.getShape() &&
           tensor.getEncoding() == layout;
  };
  auto op = node.op;
  if (auto reduce = dyn_cast<tt::ReduceOp>(op)) {
    return llvm::all_of(op->getOperandTypes(), full) &&
        llvm::all_of(op->getResultTypes(), [&](Type t) {
          auto tensor = dyn_cast<RankedTensorType>(t);
          if (!tensor || tensor.getRank() != 1 || !tensor.hasStaticShape()) return false;
          auto slice = dyn_cast<ttg::SliceEncodingAttr>(tensor.getEncoding());
          return slice && slice.getDim() == reduce.getAxis() && slice.getParent() == layout;
        });
  }
  return !op->getNumRegions() && op->hasTrait<OpTrait::Elementwise>() &&
      llvm::all_of(llvm::concat<Type>(op->getOperandTypes(), op->getResultTypes()), full);
}
