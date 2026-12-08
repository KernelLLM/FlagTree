#include "Analysis/MatrixLayout.h"

#include "mlir/Analysis/SliceAnalysis.h"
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

SmallVector<unsigned, 3>
chooseMatrixWarpsPerTile(Operation *dotOp, ArrayRef<int64_t> shape,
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

unsigned chooseMatrixOperandKWidth(tt::DotOpInterface dot, unsigned kBase,
                                   int kPack, bool operandIs16Bit) {
  // A dot fed by a preceding dot uses the producer's native distribution.
  if (isChainDotTail(dot))
    return operandIs16Bit ? 4 : kBase;
  return kBase * kPack;
}

} // namespace mlir::LLVM::HCU
