#include "Analysis/MatrixLayout.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include <algorithm>
#include <cstdint>
#include <optional>
#include "llvm/Support/MathExtras.h"

namespace mlir::LLVM::HCU {
namespace tt = mlir::triton;

namespace {
bool hasReduceInChainDots(Operation *dotOp) {
  if (!isa<mlir::triton::DotOpInterface>(dotOp))
    return false;

  auto filter = [dotOp](Operation *op) {
    return op->getParentRegion() == dotOp->getParentRegion();
  };

  // step 1. collect chain dots
  SmallVector<Operation *, 4> chainDots{dotOp};

  ForwardSliceOptions fwdOpt;
  fwdOpt.filter = filter;
  BackwardSliceOptions bwdOpt;
  bwdOpt.omitBlockArguments = true;
  bwdOpt.filter = filter;
  auto slices = getSlice(dotOp, bwdOpt, fwdOpt);
  for (Operation *op : slices) {
    if (isa<mlir::triton::DotOpInterface>(op) && (op != dotOp))
      chainDots.push_back(op);
  }

  // step 2. check reduce exist in chain dots.
  for (auto dot : chainDots) {
    SetVector<mlir::Operation *> fwdSlices;
    getForwardSlice(dot, &fwdSlices);
    for (Operation *op : fwdSlices) {
      if (isa<tt::ReduceOp>(op))
        return true;
    }
  }

  return false;
}

} // namespace

bool isChainDotHead(tt::DotOpInterface dotOp, unsigned opIdx) {
  auto isInSameRegion = [&dotOp](Operation *op) {
    return op->getParentRegion() == dotOp->getParentRegion();
  };
  ForwardSliceOptions fwdOpt;
  fwdOpt.filter = isInSameRegion;
  SetVector<mlir::Operation *> fwdSlices;
  getForwardSlice(dotOp, &fwdSlices, fwdOpt);
  for (Operation *op : fwdSlices) {
    if (auto dOp = dyn_cast<tt::DotOpInterface>(op)) {
      assert(dOp != dotOp);
      Operation *dotOperand = (opIdx == 0) ? dOp.getA().getDefiningOp()
                                           : dOp.getB().getDefiningOp();
      if (dotOperand && fwdSlices.contains(dotOperand)) {
        return true;
      }
    }
  }
  return false;
}

bool isChainDotTail(tt::DotOpInterface dotOp) {
  auto isInSameRegion = [&dotOp](Operation *op) {
    return op->getParentRegion() == dotOp->getParentRegion();
  };
  BackwardSliceOptions bwdOpt;
  bwdOpt.omitBlockArguments = true;
  bwdOpt.filter = isInSameRegion;
  SetVector<Operation *> bwdSlices;
  Operation *opA = dotOp.getA().getDefiningOp();
  if (!opA)
    return false;
  (void)getBackwardSlice(opA, &bwdSlices, bwdOpt);
  if (llvm::find_if(bwdSlices, [](Operation *op) {
        return isa<tt::DotOpInterface>(op);
      }) != bwdSlices.end())
    return true;
  return false;
}

static SmallVector<unsigned, 3>
chooseOrdinaryMatrixWarpsPerTile(Operation *dotOp, ArrayRef<int64_t> shape,
                         int numWarps,
                         std::pair<int64_t, int64_t> shapePerWarp) {
  auto rank = shape.size();
  // Case 1: Early exit for batched matmul
  if (rank == 3)
    return {static_cast<unsigned>(numWarps), 1, 1};

  // ZTODO: Need check to remove ?
  // Case for HCUs
  // FIXME: This is primarily an optimization for HCUs(gfx926/928/936), as more
  // mmac
  //        layouts are supported on new-generation HCUs, here we need to return
  //        the appropriate warps based on different layouts currently in use.
  if (hasReduceInChainDots(dotOp))
    return {static_cast<unsigned>(numWarps), 1};

  // Case 2: For FA-like pattern, i.e. result of 1st tl.dot is used as the opA
  // of the 2nd dot, we will set warpsPerCTA differently for 1st and 2nd dot
  auto ttDotOp = cast<tt::DotOpInterface>(dotOp);
  bool isHeadDot = isChainDotHead(ttDotOp);
  bool isTailDot = isChainDotTail(ttDotOp);
  // For the 1st dot in chain-dot, we always set warpsPerCTA={numWarps, 1}
  // because this eliminates
  // 1) inter-warp reduction in the softmax step.
  // 2) layout conversion from #mma to #dot_op of the second dot.
  if (isHeadDot)
    return {static_cast<unsigned>(numWarps), 1};
  // For the 2nd dot in chain-dot, we always distribute warp along dim0 first,
  // then dim1. Because
  // 1) This is how we distribute the warps for the 1st dot. Now the
  //    warpsPerCTA for the 1st dot become the warp layout of the dotOperand
  //    layout of the 2nd dot, which must match the warpsPerCTA of the 2nd dot.
  // 2) When shape[0] is small, as in decode kernels, we don't want to
  //    distribute more warps than shape[0] // mDim. If we do so, each warp
  //    needs to hold more elements in the final output, which increases
  //    register pressure, especially for large head dim (e.g. 512) attention
  //    kernels.
  if (isTailDot) {
    SmallVector<unsigned, 3> ret = {1, 1};
    ret[0] = static_cast<unsigned>(std::min(
        static_cast<int64_t>(numWarps),
        static_cast<int64_t>(llvm::divideCeil(shape[0], shapePerWarp.first))));
    ret[1] = numWarps / ret[0];
    return ret;
  }

  // Case 3: Regular cases
  SmallVector<int64_t, 2> tensorShape = {shape[0], shape[1]};
  SmallVector<unsigned, 3> ret = {1, 1};
  do {
    if (ret[0] * ret[1] >= numWarps)
      break;
    if (tensorShape[0] / (shapePerWarp.first * 2) / ret[0] >=
        tensorShape[1] / shapePerWarp.second / ret[1]) {
      if (ret[0] < tensorShape[0] / shapePerWarp.first) {
        ret[0] *= 2;
      } else {
        ret[1] *= 2;
      }
    } else {
      ret[1] *= 2;
    }
  } while (true);

  if (ret[1] * shapePerWarp.second > tensorShape[1]) {
    return {ret[1], ret[0]};
  }

  return ret;
}


namespace {

constexpr llvm::StringLiteral splitAttr = "hcu.layout.mfma_warp_split";
constexpr int64_t legacyMfmaTile = 16;

enum class OperandSource { Unknown, Invariant, DynamicLoad };

OperandSource classifyOperand(Value value, scf::ForOp loop) {
  // Stop at a value dominated by a definition outside the loop. Transparent
  // data-layout operations inside it do not make an invariant value dynamic.
  for (unsigned depth = 0; depth < 16; ++depth) {
    auto *def = value.getDefiningOp();
    if (!def)
      return OperandSource::Unknown;
    if (!loop->isProperAncestor(def))
      return OperandSource::Invariant;
    if (isa<tt::LoadOp>(def))
      return OperandSource::DynamicLoad;
    auto name = def->getName().getStringRef();
    if (def->getNumOperands() != 1 ||
        (name != "tt.trans" && name != "tt.bitcast" &&
         name != "arith.bitcast" && name != "ttg.convert_layout"))
      return OperandSource::Unknown;
    auto input = dyn_cast<RankedTensorType>(def->getOperand(0).getType());
    auto output = dyn_cast<RankedTensorType>(value.getType());
    if (!input || !output || !input.hasStaticShape() ||
        !output.hasStaticShape() || input.getNumElements() != output.getNumElements())
      return OperandSource::Unknown;
    value = def->getOperand(0);
  }
  return OperandSource::Unknown;
}

// Only follow element-preserving changes of layout. The cast itself must
// be loop invariant and must produce exactly the elements used by the dot.
bool hasInvariantSoftwareCast(Value v, scf::ForOp loop) {
  while (auto *op = v.getDefiningOp()) {
    if (!v.hasOneUse() || op->getNumOperands() != 1)
      return false;
    auto name = op->getName().getStringRef();
    if (name == "tt.fp_to_fp") {
      auto in = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      auto out = dyn_cast<RankedTensorType>(v.getType());
      return !loop->isProperAncestor(op) && in && out &&
             in.getShape() == out.getShape() && in.hasStaticShape() &&
             isa<Float8E4M3FNType>(in.getElementType()) &&
             out.getElementType().isF16();
    }
    if (name != "tt.trans" && name != "ttg.convert_layout")
      return false;
    v = op->getOperand(0);
  }
  return false;
}

tt::DotOp getSingleAxisDot(ModuleOp module) {
  if (!module)
    return {};
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  if (!target || target.getValue() != "hip:gfx936")
    return {};
  tt::DotOp dot;
  unsigned count = 0;
  module.walk([&](Operation *op) {
    if (!isa<tt::DotOpInterface>(op))
      return;
    ++count;
    dot = dyn_cast<tt::DotOp>(op);
  });
  if (count != 1 || !dot || dot.getType().getRank() != 2 ||
      dot.getA().getType().getRank() != 2 || dot.getB().getType().getRank() != 2 ||
      !dot.getA().getType().hasStaticShape() || !dot.getB().getType().hasStaticShape() ||
      !dot.getType().hasStaticShape() || !dot.getType().getElementType().isF32())
    return {};
  auto a = dot.getA().getType().getElementType();
  auto b = dot.getB().getType().getElementType();
  if (a.isF16() && b.isF16())
    return dot;
  if (!isa<Float8E4M3FNType, Float8E5M2Type>(a) ||
      !isa<Float8E4M3FNType, Float8E5M2Type>(b))
    return {};
  return dot;
}

struct AxisCandidate {
  int32_t m;
  int32_t n;
  int64_t repeatedOperandElements;
};

SmallVector<AxisCandidate, 3> matrixAxisCandidates(tt::DotOp dot, int numWarps) {
  if (!dot || numWarps < 2 || numWarps > 16 || !llvm::isPowerOf2_64(numWarps))
    return {};
  auto loop = dot->getParentOfType<scf::ForOp>();
  if (!loop)
    return {};
  if (dot.getA().getType().getElementType().isF16()) {
    bool castA = hasInvariantSoftwareCast(dot.getA(), loop);
    bool castB = hasInvariantSoftwareCast(dot.getB(), loop);
    if (castA == castB)
      return {};
    auto shape = dot.getType().getShape();
    auto ordinary = chooseOrdinaryMatrixWarpsPerTile(
        dot, shape, numWarps, {legacyMfmaTile, legacyMfmaTile});
    auto elements = castA ? dot.getA().getType().getNumElements()
                          : dot.getB().getType().getNumElements();
    if (elements <= 0 || elements > INT32_MAX)
      return {};
    // A is private to one M tile, B to one N tile. Repeated conversions
    // only order proposals. The normal layout pays for both operands.
    SmallVector<AxisCandidate, 3> alternatives;
    for (int m = 1; m <= numWarps; m *= 2) {
      int n = numWarps / m;
      int copies = castA ? n : m;
      if (shape[0] % (m * legacyMfmaTile) ||
          shape[1] % (n * legacyMfmaTile) ||
          static_cast<unsigned>(copies) >= ordinary[castA ? 1 : 0])
        continue;
      alternatives.push_back({m, n, elements * copies});
    }
    if (castA)
      std::reverse(alternatives.begin(), alternatives.end());
    return alternatives;
  }
  auto a = classifyOperand(dot.getA(), loop);
  auto b = classifyOperand(dot.getB(), loop);
  bool dynamicA = a == OperandSource::DynamicLoad && b == OperandSource::Invariant;
  bool dynamicB = b == OperandSource::DynamicLoad && a == OperandSource::Invariant;
  if (!dynamicA && !dynamicB)
    return {};
  auto shape = dot.getType().getShape();
  auto ordinary = chooseOrdinaryMatrixWarpsPerTile(
      dot, shape, numWarps, {legacyMfmaTile, legacyMfmaTile});
  auto aElements = dot.getA().getType().getNumElements();
  auto bElements = dot.getB().getType().getNumElements();
  if (aElements <= 0 || bElements <= 0 ||
      aElements > INT32_MAX || bElements > INT32_MAX)
    return {};
  // A is shared across N waves while B is shared across M waves. Count the
  // in-loop logical incidences of one load on the dynamic side and software
  // conversion on both sides. This is a proposal order, not a kernel price.
  auto incidences = [&](int64_t m, int64_t n) {
    return n * aElements * (1 + dynamicA) + m * bElements * (1 + dynamicB);
  };
  auto baseline = incidences(ordinary[0], ordinary[1]);
  SmallVector<AxisCandidate, 3> result;
  for (int m = 1; m <= numWarps; m *= 2) {
    int n = numWarps / m;
    if (m > shape[0] / legacyMfmaTile || n > shape[1] / legacyMfmaTile ||
        (dynamicA && static_cast<unsigned>(n) >= ordinary[1]) ||
        (dynamicB && static_cast<unsigned>(m) >= ordinary[0]))
      continue;
    auto repeated = incidences(m, n);
    if (repeated < baseline)
      result.push_back({m, n, repeated});
  }
  llvm::stable_sort(result, [](const AxisCandidate &lhs, const AxisCandidate &rhs) {
    return lhs.repeatedOperandElements < rhs.repeatedOperandElements;
  });
  return result;
}

std::optional<AxisCandidate> provenAxisHint(Operation *op, int numWarps) {
  auto split = op->getAttrOfType<DenseI32ArrayAttr>(splitAttr);
  if (!split || split.size() != 2)
    return std::nullopt;
  auto dot = getSingleAxisDot(op->getParentOfType<ModuleOp>());
  if (!dot || dot.getOperation() != op)
    return std::nullopt;
  auto factors = split.asArrayRef();
  for (auto candidate : matrixAxisCandidates(dot, numWarps)) {
    if (candidate.m == factors[0] && candidate.n == factors[1])
      return candidate;
  }
  return std::nullopt;
}
} // namespace

llvm::SmallVector<std::pair<int32_t, int32_t>, 3>
matrixWarpSplitCandidates(ModuleOp module) {
  auto width = module->getAttrOfType<IntegerAttr>("ttg.num-warps");
  if (!width)
    return {};
  llvm::SmallVector<std::pair<int32_t, int32_t>, 3> splits;
  auto dot = getSingleAxisDot(module);
  if (dot && !dot.getA().getType().getElementType().isF16())
    for (auto candidate : matrixAxisCandidates(dot, width.getInt()))
      splits.emplace_back(candidate.m, candidate.n);
  return splits;
}

llvm::SmallVector<std::pair<int32_t, int32_t>, 3>
matrixConversionWarpSplits(ModuleOp module) {
  auto width = module->getAttrOfType<IntegerAttr>("ttg.num-warps");
  auto dot = getSingleAxisDot(module);
  if (!width || !dot || !dot.getA().getType().getElementType().isF16())
    return {};
  llvm::SmallVector<std::pair<int32_t, int32_t>, 3> splits;
  for (auto candidate : matrixAxisCandidates(dot, width.getInt()))
    splits.emplace_back(candidate.m, candidate.n);
  return splits;
}

bool setMatrixWarpSplit(ModuleOp module, int32_t m, int32_t n) {
  auto candidates = matrixWarpSplitCandidates(module);
  if (candidates.empty())
    candidates = matrixConversionWarpSplits(module);
  if (!llvm::is_contained(candidates, std::make_pair(m, n)))
    return false;
  auto dot = getSingleAxisDot(module);
  dot->setAttr(splitAttr, DenseI32ArrayAttr::get(dot.getContext(), {m, n}));
  return true;
}

bool isProvenMatrixWarpSplit(Operation *op, NamedAttribute attr) {
  if (attr.getName().getValue() != splitAttr)
    return false;
  auto module = op->getParentOfType<ModuleOp>();
  auto width = module ? module->getAttrOfType<IntegerAttr>("ttg.num-warps") : IntegerAttr{};
  return width && provenAxisHint(op, width.getInt()).has_value();
}

SmallVector<unsigned, 3>
chooseMatrixWarpsPerTile(Operation *dot, ArrayRef<int64_t> shape, int numWarps,
                         std::pair<int64_t, int64_t> shapePerWarp) {
  if (shape.size() == 2 &&
      shapePerWarp == std::make_pair(legacyMfmaTile, legacyMfmaTile))
    if (auto candidate = provenAxisHint(dot, numWarps))
      return {static_cast<unsigned>(candidate->m), static_cast<unsigned>(candidate->n)};
  return chooseOrdinaryMatrixWarpsPerTile(dot, shape, numWarps, shapePerWarp);
}

unsigned chooseMatrixOperandKWidth(tt::DotOpInterface dot, unsigned kBase,
                                   int kPack, bool operandIs16Bit) {
  // A dot fed by a preceding dot uses the producer's native distribution.
  if (isChainDotTail(dot))
    return operandIs16Bit ? 4 : kBase;
  return kBase * kPack;
}

} // namespace mlir::LLVM::HCU
