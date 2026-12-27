// Carry an indexed value along an existing selection reduction. A subsequent
// one-hot sum no longer needs a second CTA collective. Neither the comparison
// nor the tie policy of the original reduction is changed.
#include "HCULayout/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;
namespace tt = mlir::triton;

namespace {
// Coordinates need only be unique along the reduced dimension. For example,
// a column range broadcast across rows still names exactly one item per row.
bool uniqueAlong(Value index, unsigned axis) {
  while (auto *op = index.getDefiningOp()) {
    if (auto range = dyn_cast<tt::MakeRangeOp>(op))
      return axis == 0 && range.getEnd() > range.getStart();
    if (auto expand = dyn_cast<tt::ExpandDimsOp>(op)) {
      if (axis == expand.getAxis())
        return false;
      axis -= axis > expand.getAxis();
    } else if (auto broadcast = dyn_cast<tt::BroadcastOp>(op)) {
      if (cast<RankedTensorType>(broadcast.getSrc().getType()).getDimSize(axis) == 1)
        return false;
    } else if (auto trans = dyn_cast<tt::TransOp>(op)) {
      axis = trans.getOrder()[axis];
    } else {
      return false;
    }
    index = op->getOperand(0);
  }
  return false;
}

Value rowResult(Value value, unsigned axis) {
  if (auto splat = value.getDefiningOp<tt::SplatOp>())
    return splat.getSrc();
  if (auto broadcast = value.getDefiningOp<tt::BroadcastOp>()) {
    auto expand = broadcast.getSrc().getDefiningOp<tt::ExpandDimsOp>();
    if (expand && expand.getAxis() == axis)
      return expand.getSrc();
  }
  return {};
}

bool simpleSum(tt::ReduceOp reduction) {
  if (reduction->getNumOperands() != 1)
    return false;
  auto &block = reduction.getCombineOp().front();
  auto value = block.getTerminator()->getOperand(0);
  auto *add = value.getDefiningOp();
  if (!isa_and_nonnull<arith::AddFOp, arith::AddIOp>(add) ||
      add->getBlock() != &block || add != &block.front() ||
      add->getNextNode() != block.getTerminator())
    return false;
  auto x = dyn_cast<BlockArgument>(add->getOperand(0));
  auto y = dyn_cast<BlockArgument>(add->getOperand(1));
  return x && y && x != y && x.getOwner() == &block && y.getOwner() == &block;
}

bool attachPayload(tt::ReduceOp sum, const DominanceInfo &dom) {
  if (!simpleSum(sum))
    return false;
  auto select = sum->getOperand(0).getDefiningOp<arith::SelectOp>();
  if (!select)
    return false;
  auto equal = select.getCondition().getDefiningOp<arith::CmpIOp>();
  auto zero = select.getFalseValue().getDefiningOp<arith::ConstantOp>();
  if (!equal || equal.getPredicate() != arith::CmpIPredicate::eq || !zero)
    return false;
  auto payload = select.getTrueValue();
  auto type = dyn_cast<RankedTensorType>(payload.getType());
  unsigned axis = sum.getAxis();
  if (!type || type.getEncoding() || type.getDimSize(axis) < 2 ||
      !(type.getElementType().isF32() || type.getElementType().isInteger(32)) ||
      zero.getValue() != Builder(sum.getContext()).getZeroAttr(type))
    return false;
  Value index = equal.getLhs();
  Value winner = rowResult(equal.getRhs(), axis);
  if (!winner) {
    winner = rowResult(index, axis);
    index = equal.getRhs();
  }
  auto source = dyn_cast_or_null<OpResult>(winner);
  if (!source || !uniqueAlong(index, axis))
    return false;
  auto reduce = dyn_cast<tt::ReduceOp>(source.getOwner());
  unsigned field = source.getResultNumber();
  if (!reduce || reduce.getAxis() != axis || reduce->getBlock() != sum->getBlock() ||
      reduce->getOperand(field) != index || !dom.properlyDominates(payload, reduce))
    return false;

  // The selected coordinate must be exactly the left or the right record.
  // This suffices even for a custom comparison or nontrivial tie breaking.
  auto &body = reduce.getCombineOp().front();
  unsigned count = reduce->getNumOperands();
  auto choice = body.getTerminator()->getOperand(field).getDefiningOp<arith::SelectOp>();
  if (!choice || choice->getBlock() != &body)
    return false;
  bool forward = choice.getTrueValue() == body.getArgument(field) &&
                 choice.getFalseValue() == body.getArgument(count + field);
  bool reversed = choice.getTrueValue() == body.getArgument(count + field) &&
                  choice.getFalseValue() == body.getArgument(field);
  if (!forward && !reversed)
    return false;

  IRRewriter b(sum.getContext());
  b.setInsertionPoint(reduce);
  SmallVector<Value> inputs(reduce->getOperands());
  inputs.push_back(payload);
  auto fused = tt::ReduceOp::create(b, reduce.getLoc(), inputs, axis);
  IRMapping mapping;
  reduce.getCombineOp().cloneInto(&fused.getCombineOp(), mapping);
  auto &block = fused.getCombineOp().front();
  auto elem = type.getElementType();
  Value left = block.insertArgument(count, elem, select.getLoc());
  Value right = block.addArgument(elem, select.getLoc());
  if (reversed)
    std::swap(left, right);
  auto *ret = block.getTerminator();
  b.setInsertionPoint(ret);
  auto picked = arith::SelectOp::create(b, select.getLoc(),
                                        mapping.lookupOrDefault(choice.getCondition()), left, right);
  ret->insertOperands(count, picked.getResult());
  b.replaceOp(reduce, fused->getResults().take_front(count));
  Value result = fused->getResult(count);
  if (elem.isF32()) {
    // At least one positive zero was added. Keep its effect on signed
    // zero and signaling NaNs rather than returning the raw payload.
    b.setInsertionPoint(sum);
    auto zero = arith::ConstantOp::create(b, sum.getLoc(), b.getZeroAttr(result.getType()));
    result = arith::AddFOp::create(b, sum.getLoc(), result, zero);
  }
  b.replaceOp(sum, result);
  return true;
}

struct ReductionPayload : PassWrapper<ReductionPayload, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReductionPayload)
  StringRef getArgument() const override { return "hcu-layout-reduction-payload"; }

  void runOnOperation() override {
    DominanceInfo dominance(getOperation());
    SmallVector<tt::ReduceOp> sums;
    getOperation().walk([&](tt::ReduceOp reduction) {
      if (simpleSum(reduction))
        sums.push_back(reduction);
    });
    for (auto sum : sums)
      attachPayload(sum, dominance);
  }
};
} // namespace

std::unique_ptr<Pass> mlir::createHCULayoutReductionPayloadPass() {
  return std::make_unique<ReductionPayload>();
}
