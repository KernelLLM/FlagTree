// Group adjacent read-only iterations at TTIR, before the backend chooses
// vector packets and stages. The original recurrence is deliberately ordered.
#include "HCULayout/LayoutPlanning.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
namespace tt = mlir::triton;

namespace {
struct ReadStream {
  int64_t inputBytes = 0;
  int64_t carriedBytes = 0;
  int64_t trips = 0;
  SmallVector<unsigned> advancing;
  bool complete = true;

  // An additive pointer recurrence with the same increment as the loop
  // induction variable is exactly base + iv. Materialize that form so the
  // independent packets can issue without waiting for an address backedge.
  void findAddresses(scf::ForOp loop, const APInt &step) {
    if (!loop.getInductionVar().getType().isInteger(32))
      return;
    auto *end = loop.getBody()->getTerminator();
    for (auto [index, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
      auto type = dyn_cast<RankedTensorType>(arg.getType());
      if (!type || !isa<tt::PointerType>(type.getElementType()) ||
          !loop.getResult(index).use_empty())
        continue;
      auto next = end->getOperand(index).getDefiningOp<tt::AddPtrOp>();
      if (!next || next.getPtr() != arg)
        continue;
      APInt increment;
      if (matchPattern(next.getOffset(), m_ConstantInt(&increment)) &&
          increment.getBitWidth() == step.getBitWidth() && increment == step)
        advancing.push_back(index);
    }
  }

  void materializeAddresses(scf::ForOp loop) const {
    OpBuilder b(loop.getContext());
    b.setInsertionPointToStart(loop.getBody());
    for (unsigned index : advancing) {
      auto init = loop.getInitArgs()[index];
      auto type = cast<RankedTensorType>(init.getType());
      auto offsets = RankedTensorType::get(type.getShape(), b.getI32Type());
      auto loc = loop.getLoc();
      Value iv = tt::SplatOp::create(b, loc, offsets, loop.getInductionVar());
      Value address = tt::AddPtrOp::create(b, loc, type, init, iv);
      auto arg = loop.getRegionIterArg(index);
      arg.replaceAllUsesWith(address);
      // Only an unobserved result may have its backedge removed.
      loop.getBody()->getTerminator()->setOperand(index, arg);
    }
  }

  static int64_t bytes(RankedTensorType type) {
    if (!type || !type.getElementType().isIntOrFloat() ||
        !type.hasStaticShape() || type.getNumElements() > UINT32_MAX)
      return 0;
    return type.getNumElements() *
           llvm::divideCeil(type.getElementTypeBitWidth(), 8u);
  }

  bool analyze(scf::ForOp loop) {
    APInt step, upper;
    if (!isa<tt::FuncOp>(loop->getParentOp()) || loop.getUnsignedCmp() ||
        loop->hasAttr("tt.loop_unroll_factor") ||
        loop->hasAttr(tt::kNumStagesAttrName) ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getUpperBound(), m_ConstantInt(&upper)) ||
        !matchPattern(loop.getStep(), m_ConstantInt(&step)) ||
        !upper.isStrictlyPositive() || !step.isStrictlyPositive() ||
        !upper.isSignedIntN(32) || !step.isSignedIntN(32) ||
        upper.getSExtValue() % step.getSExtValue())
      return false;
    trips = upper.getSExtValue() / step.getSExtValue();
    for (auto init : loop.getInitArgs()) {
      auto tensor = dyn_cast<RankedTensorType>(init.getType());
      if (tensor && tensor.getRank() == 2)
        carriedBytes += bytes(tensor);
    }
    if (!carriedBytes || trips < 2)
      return false;
    unsigned streams = 0;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto load = dyn_cast<tt::LoadOp>(op)) {
        auto size = bytes(dyn_cast<RankedTensorType>(load.getType()));
        if (!size || load.getIsVolatile())
          return false;
        complete &= !load.getMask();
        inputBytes += size;
        ++streams;
      } else if (op.getNumRegions() || isa<tt::ElementwiseInlineAsmOp>(&op) ||
                 !isMemoryEffectFree(&op)) {
        return false;
      }
    }
    findAddresses(loop, step);
    return streams >= 2;
  }
};
} // namespace

std::vector<unsigned>
mlir::triton::gpu::groupReadIterations(ModuleOp module, unsigned waves,
                                       unsigned applyFactor) {
  if (!waves || waves > 16)
    return {};
  // Keep the live load window and accumulator within half of the 256-word
  // per-lane VGPR file. The other half must cover addressing and temporaries.
  int64_t budget = int64_t(waves) * 64 * 128 * 4;
  std::vector<unsigned> choices;
  scf::ForOp target;
  ReadStream stream;
  auto search = module.walk([&](scf::ForOp loop) {
    ReadStream candidate;
    if (candidate.analyze(loop)) {
      if (target)
        return WalkResult::interrupt();
      target = loop;
      stream = candidate;
    }
    return WalkResult::advance();
  });
  if (search.wasInterrupted() || !target)
    return {};
  if (!stream.advancing.empty())
    choices.push_back(1);
  // Include a short scheduling window and, when small, the complete loop.
  // A three-way window covers odd-trip contractions without a remainder.
  for (unsigned group = 2; group <= 16; ++group) {
    // For a long, fully aligned stream, a wider issue window can overlap
    // the next transaction with the current FMA chain. Only probe these
    // powers of two if the pointer recurrence is also eliminated.
    bool linear = stream.complete && !stream.advancing.empty();
    bool window = group <= 4 || (linear && group == 8);
    if (stream.trips % group || (!window && stream.trips != group) ||
        (stream.trips > 16 && !linear && group > 2) ||
        stream.carriedBytes + group * stream.inputBytes > budget)
      continue;
    choices.push_back(group);
  }
  if (applyFactor) {
    if (!llvm::is_contained(choices, applyFactor))
      return {};
    stream.materializeAddresses(target);
    if (applyFactor > 1 && failed(loopUnrollByFactor(target, applyFactor)))
      return {};
  }
  return choices;
}
