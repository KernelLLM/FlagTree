// Only the candidate's private TTIR receives these launch-domain facts.
// All argument slots, including folded integers, remain part of the JIT ABI.
#include "HCULayout/Passes.h"
#include "HCULayout/LayoutPlanning.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/Utils/InferIntRangeCommon.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"

using namespace mlir;
namespace tt = mlir::triton;

namespace {
// Keep only integer ranges derived from the launch, constants and ranges
// of logical tensor coordinates. No information flows from tensor contents
// or from an unproved loop backedge. The arithmetic dialect owns wrapping
// and signed/unsigned transfer semantics.
class LaunchRanges {
  DenseMap<Value, ConstantIntRanges> facts;
  DenseMap<Value, Value> offsets;
  SmallVector<std::pair<arith::CmpIOp, bool>> masks;
  SmallVector<Operation *> quotients;
  SmallVector<std::pair<Value, APInt>> folded;

  std::optional<APInt> literal(Value v) const {
    auto it = facts.find(v);
    if (it == facts.end())
      return std::nullopt;
    return it->second.getConstantValue();
  }

  void visitLoop(scf::ForOp loop) {
    auto start = literal(loop.getLowerBound());
    auto end = literal(loop.getUpperBound());
    auto step = literal(loop.getStep());
    if (!start || !end || !step || start->isNegative() ||
        !start->slt(*end) || !step->isStrictlyPositive())
      return;
    // Nonnegative endpoints agree for signed and unsigned loop tests.
    // A tile uses [iv, iv + width), so end - 1 is too loose to prove
    // that its final load is fully in bounds. Compute the last reachable
    // iv by rounding down relative to start, also for nonzero origins.
    APInt limit = *end - 1;
    APInt last = limit - (limit - *start).urem(*step);
    bool overflow;
    (void)last.sadd_ov(*step, overflow);
    if (!overflow)
      facts.try_emplace(loop.getInductionVar(),
                        ConstantIntRanges::fromSigned(*start, last));
  }

  // tt.addptr sign-extends its index to the pointer width. Rebuild only
  // address subexpressions proved to fit i32, leaving any independent wide
  // user and every kernel parameter intact. A smaller per-lane offset can
  // avoid a register pair and a carry chain for every vector address.
  Value narrow(IRRewriter &b, Value value) {
    auto [it, inserted] = offsets.try_emplace(value, Value());
    if (inserted) {
      Value result = narrowImpl(b, value);
      // Recursion may have grown the map.
      offsets[value] = result;
      return result;
    }
    return it->second;
  }

  Value narrowImpl(IRRewriter &b, Value value) {
    auto *op = value.getDefiningOp();
    auto found = facts.find(value);
    if (!op || !getElementTypeOrSelf(value.getType()).isInteger(64) ||
        found == facts.end() || !found->second.smin().isSignedIntN(32) ||
        !found->second.smax().isSignedIntN(32))
      return {};
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(op);
    auto loc = op->getLoc();
    Type type = tt::getI32SameShape(value.getType());
    if (auto constant = literal(value)) {
      TypedAttr attr = b.getI32IntegerAttr(constant->getSExtValue());
      if (auto tensor = dyn_cast<RankedTensorType>(type))
        attr = SplatElementsAttr::get(tensor, attr);
      return arith::ConstantOp::create(b, loc, attr);
    }
    if (isa<arith::ExtSIOp, arith::ExtUIOp>(op) &&
        op->getOperand(0).getType() == type)
      return op->getOperand(0);
    if (isa<tt::SplatOp, tt::ExpandDimsOp, tt::BroadcastOp, tt::TransOp>(op)) {
      Value src = narrow(b, op->getOperand(0));
      if (!src)
        return {};
      auto *copy = b.clone(*op);
      copy->setOperand(0, src);
      copy->getResult(0).setType(type);
      return copy->getResult(0);
    }
    if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::DivUIOp, arith::RemSIOp, arith::RemUIOp>(op))
      return {};
    Value x = narrow(b, op->getOperand(0));
    Value y = narrow(b, op->getOperand(1));
    if (!x || !y)
      return {};
    if (isa<arith::AddIOp>(op))
      return arith::AddIOp::create(b, loc, x, y);
    if (isa<arith::SubIOp>(op))
      return arith::SubIOp::create(b, loc, x, y);
    if (isa<arith::MulIOp>(op))
      return arith::MulIOp::create(b, loc, x, y);
    if (facts.find(op->getOperand(0))->second.smin().isNegative() ||
        !facts.find(op->getOperand(1))->second.smin().isStrictlyPositive())
      return {};
    if (isa<arith::DivSIOp, arith::DivUIOp>(op))
      return arith::DivUIOp::create(b, loc, x, y);
    return arith::RemUIOp::create(b, loc, x, y);
  }

  // A vector index base + lane lies in a single quotient interval if
  // the base and divisor are multiples of a tile wider than every lane.
  // Compute the common dividend once. The low-bit proof remains valid
  // even if the original multiplication wrapped before the addition.
  Value tileDivision(IRRewriter &b, Value lhs, const APInt &divisor, bool rem) {
    auto sum = lhs.getDefiningOp<arith::AddIOp>();
    if (!sum || !divisor.isStrictlyPositive())
      return {};
    for (unsigned i : {0u, 1u}) {
      auto splat = sum->getOperand(i).getDefiningOp<tt::SplatOp>();
      if (!splat)
        continue;
      Value base = splat.getSrc(), lane = sum->getOperand(1 - i);
      auto product = base.getDefiningOp<arith::MulIOp>();
      auto x = facts.find(base), y = facts.find(lane);
      if (!product || x == facts.end() || y == facts.end() ||
          x->second.smin().isNegative() || y->second.smin().isNegative())
        continue;
      bool overflow;
      (void)x->second.smax().sadd_ov(y->second.smax(), overflow);
      if (overflow)
        continue;
      auto scale = literal(product.getRhs());
      if (!scale)
        scale = literal(product.getLhs());
      if (!scale)
        continue;
      unsigned bits = y->second.smax().getActiveBits();
      auto mask = APInt::getLowBitsSet(divisor.getBitWidth(), bits);
      if (!((*scale | divisor) & mask).isZero())
        continue;
      if (rem && divisor.isPowerOf2() && (*scale & (divisor - 1)).isZero())
        return lane;
      auto loc = sum.getLoc();
      Value d = arith::ConstantOp::create(b, loc, b.getIntegerAttr(base.getType(), divisor));
      Value q;
      if (rem)
        q = arith::RemUIOp::create(b, loc, base, d);
      else
        q = arith::DivUIOp::create(b, loc, base, d);
      Value common = tt::SplatOp::create(b, loc, lhs.getType(), q);
      if (rem)
        return arith::AddIOp::create(b, loc, common, lane);
      return common;
    }
    return {};
  }

  void analyze(tt::FuncOp kernel, const std::array<unsigned, 3> &grid,
               std::array<unsigned, 3> lower = {}) {
    kernel.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (auto loop = dyn_cast<scf::ForOp>(op))
        return visitLoop(loop);
      if (op->getNumResults() != 1)
        return;
      Value out = op->getResult(0);
      if (!isa<IntegerType>(getElementTypeOrSelf(out.getType())))
        return;
      if (auto id = dyn_cast<tt::GetProgramIdOp>(op)) {
        if (unsigned size = grid[id.getAxisAsInt()])
          facts.try_emplace(out, ConstantIntRanges::fromUnsigned(
                                     APInt(32, lower[id.getAxisAsInt()]), APInt(32, size - 1)));
        return;
      }
      if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
        const APInt &start = range.getStartAttr().getValue();
        const APInt &end = range.getEndAttr().getValue();
        if (start.slt(end))
          facts.try_emplace(out, ConstantIntRanges::fromSigned(start, end - 1));
        return;
      }
      if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        if (auto v = dyn_cast<IntegerAttr>(constant.getValue()))
          facts.try_emplace(out, ConstantIntRanges::constant(v.getValue()));
        if (auto v = dyn_cast<SplatElementsAttr>(constant.getValue()))
          facts.try_emplace(out, ConstantIntRanges::constant(v.getSplatValue<APInt>()));
        return;
      }
      SmallVector<ConstantIntRanges, 2> inputs;
      for (Value v : op->getOperands()) {
        auto it = facts.find(v);
        if (it == facts.end())
          return;
        inputs.push_back(it->second);
      }
      if (isa<tt::SplatOp, tt::ExpandDimsOp, tt::BroadcastOp, tt::TransOp,
              tt::ReshapeOp>(op)) {
        facts.try_emplace(out, inputs.front());
        return;
      }
      if (isa<arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp>(op))
        quotients.push_back(op);
      if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
        auto pred = static_cast<intrange::CmpPredicate>(cmp.getPredicate());
        if (auto truth = intrange::evaluatePred(pred, inputs[0], inputs[1])) {
          facts.try_emplace(out, ConstantIntRanges::constant(APInt(1, *truth)));
          masks.emplace_back(cmp, *truth);
        }
        return;
      }
      if (op->getName().getDialectNamespace() == "arith")
        if (auto infer = dyn_cast<InferIntRangeInterface>(op))
          infer.inferResultRanges(inputs, [&](Value v, const ConstantIntRanges &r) {
            if (v != out || !r.umin().getBitWidth())
              return;
            facts.try_emplace(v, r);
            if (!isa<arith::DivSIOp, arith::RemSIOp, arith::DivUIOp, arith::RemUIOp>(op))
              if (auto number = r.getConstantValue())
                folded.emplace_back(v, *number);
          });
    });
  }

  bool disabled(Value mask) const {
    if (!mask)
      return false;
    if (auto value = literal(mask))
      return value->isZero();
    auto *op = mask.getDefiningOp();
    if (!op)
      return false;
    if (isa<tt::SplatOp, tt::BroadcastOp, tt::ExpandDimsOp, tt::TransOp, tt::ReshapeOp>(op))
      return disabled(op->getOperand(0));
    if (auto both = dyn_cast<arith::AndIOp>(op))
      return disabled(both.getLhs()) || disabled(both.getRhs());
    if (auto either = dyn_cast<arith::OrIOp>(op))
      return disabled(either.getLhs()) && disabled(either.getRhs());
    return false;
  }

public:
  bool deadSuffix(tt::FuncOp fn, const std::array<unsigned, 3> &grid,
                  unsigned axis, unsigned first, ArrayRef<Value> masks) {
    std::array<unsigned, 3> lower{};
    lower[axis] = first;
    analyze(fn, grid, lower);
    return llvm::all_of(masks, [&](Value mask) { return disabled(mask); });
  }

  void simplify(tt::FuncOp kernel, const std::array<unsigned, 3> &grid) {
    analyze(kernel, grid);
    IRRewriter b(kernel.getContext());
    // Walk uses before definitions so all original range proofs stay valid.
    // Keep division/rem in the IR for AxisInfo. For nonnegative offsets an
    // unsigned power-of-two divisor lowers to a plain shift or mask.
    for (auto *op : llvm::reverse(quotients)) {
      auto lhs = op->getOperand(0), rhs = op->getOperand(1);
      const auto &range = facts.find(lhs)->second;
      auto divisor = literal(rhs);
      bool isSigned = isa<arith::DivSIOp, arith::RemSIOp>(op);
      if (!divisor || divisor->isZero() ||
          (isSigned && (range.smin().isNegative() || divisor->isNegative())))
        continue;
      bool rem = isa<arith::RemSIOp, arith::RemUIOp>(op);
      b.setInsertionPoint(op);
      if (range.umax().ult(*divisor)) {
        if (rem)
          b.replaceOp(op, lhs);
        else
          b.replaceOpWithNewOp<arith::ConstantOp>(op, b.getZeroAttr(lhs.getType()));
      } else if (Value uniform = tileDivision(b, lhs, *divisor, rem)) {
        b.replaceOp(op, uniform);
      } else if (isSigned && divisor->isPowerOf2()) {
        if (rem)
          b.replaceOpWithNewOp<arith::RemUIOp>(op, lhs, rhs);
        else
          b.replaceOpWithNewOp<arith::DivUIOp>(op, lhs, rhs);
      }
    }
    for (auto [cmp, truth] : masks) {
      b.setInsertionPoint(cmp);
      TypedAttr constant = b.getBoolAttr(truth);
      if (auto shape = dyn_cast<RankedTensorType>(cmp.getType()))
        constant = SplatElementsAttr::get(shape, constant);
      b.replaceOpWithNewOp<arith::ConstantOp>(cmp, constant);
    }
    for (auto &[value, number] : llvm::reverse(folded)) {
      auto type = value.getType();
      TypedAttr literal = b.getIntegerAttr(getElementTypeOrSelf(type), number);
      if (auto tile = dyn_cast<RankedTensorType>(type))
        literal = SplatElementsAttr::get(tile, literal);
      b.setInsertionPoint(value.getDefiningOp());
      b.replaceOpWithNewOp<arith::ConstantOp>(value.getDefiningOp(), literal);
    }
    // Narrow the simplified addresses. Rebuilding the old expression first
    // would reintroduce a folded modulo and its spurious PID period.
    SmallVector<tt::AddPtrOp> wide;
    kernel.walk([&](tt::AddPtrOp add) {
      if (getElementTypeOrSelf(add.getOffset().getType()).isInteger(64))
        wide.push_back(add);
    });
    if (wide.empty())
      return;
    if (!masks.empty() || !quotients.empty() || !folded.empty()) {
      folded.clear();
      facts.clear();
      masks.clear();
      quotients.clear();
      analyze(kernel, grid);
    }
    for (auto add : wide)
      if (auto index = narrow(b, add.getOffset()))
        add->setOperand(1, index);
  }
};

struct SpecializeLaunch
    : PassWrapper<SpecializeLaunch, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SpecializeLaunch)
  std::array<unsigned, 3> grid;
  std::vector<std::pair<unsigned, int64_t>> integers;

  SpecializeLaunch(std::array<unsigned, 3> grid,
                   const std::vector<std::pair<unsigned, int64_t>> &integers)
      : grid(grid), integers(integers) {}

  StringRef getArgument() const override { return "hcu-layout-specialize-launch"; }

  void runOnOperation() override {
    // A captured call describes exactly one kernel. A device helper has
    // different formal positions and may have several callers.
    tt::FuncOp kernel;
    for (auto fn : getOperation().getOps<tt::FuncOp>()) {
      if (!tt::isKernel(fn) || fn.getBody().empty())
        continue;
      if (kernel)
        return;
      kernel = fn;
    }
    if (!kernel)
      return;
    IRRewriter b(&getContext());
    Block &entry = kernel.getBody().front();
    b.setInsertionPointToStart(&entry);
    for (auto [index, value] : integers) {
      if (index >= entry.getNumArguments()) {
        kernel.emitOpError("launch integer is outside the native ABI");
        return signalPassFailure();
      }
      auto argument = entry.getArgument(index);
      auto type = dyn_cast<IntegerType>(argument.getType());
      if (!type || !type.isSignless() || argument.use_empty() ||
          (type.getWidth() != 64 &&
           (type.getWidth() != 32 || !llvm::isInt<32>(value))))
        continue;
      auto constant = arith::ConstantOp::create(b, argument.getLoc(),
                                               b.getIntegerAttr(type, value));
      b.replaceAllUsesWith(argument, constant);
    }
    kernel.walk([&](Operation *op) {
      if (auto count = dyn_cast<tt::GetNumProgramsOp>(op)) {
        if (unsigned size = grid[count.getAxisAsInt()]) {
          b.setInsertionPoint(op);
          b.replaceOpWithNewOp<arith::ConstantOp>(op, b.getI32IntegerAttr(size));
        }
      } else if (auto id = dyn_cast<tt::GetProgramIdOp>(op)) {
        if (grid[id.getAxisAsInt()] == 1) {
          b.setInsertionPoint(op);
          b.replaceOpWithNewOp<arith::ConstantOp>(op, b.getI32IntegerAttr(0));
        }
      }
    });
    LaunchRanges().simplify(kernel, grid);
  }
};
} // namespace

std::unique_ptr<Pass> mlir::createHCULayoutSpecializeLaunchPass(
    std::array<unsigned, 3> grid,
    const std::vector<std::pair<unsigned, int64_t>> &integers) {
  return std::make_unique<SpecializeLaunch>(grid, integers);
}

// Prove a suffix of logical programs has no observable effects. The query
// covers the whole Cartesian suffix, including every lane and every other
// launch coordinate. A candidate bound may only come from a successful
// proof, independent of whether range inference is tight or monotone.
std::vector<unsigned> mlir::triton::gpu::activeProgramPrefix(
    ModuleOp module, std::array<unsigned, 3> grid, bool apply) {
  auto kernels = module.getOps<tt::FuncOp>();
  if (!llvm::hasSingleElement(kernels) ||
      llvm::any_of(grid, [](unsigned n) { return !n || n > INT32_MAX; }))
    return {};
  auto kernel = *kernels.begin();
  if (!tt::isKernel(kernel) || !llvm::hasSingleElement(kernel.getBody()))
    return {};
  SmallVector<Value> masks;
  std::array<bool, 3> used{};
  auto check = kernel.walk([&](Operation *op) {
    if (auto id = dyn_cast<tt::GetProgramIdOp>(op)) {
      used[id.getAxisAsInt()] = true;
    } else if (auto store = dyn_cast<tt::StoreOp>(op)) {
      if (!store.getMask() || !store.getBoundaryCheck().empty())
        return WalkResult::interrupt();
      masks.push_back(store.getMask());
    } else if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (load.getIsVolatile())
        return WalkResult::interrupt();
    } else if (!isa<tt::FuncOp, tt::ReturnOp, scf::YieldOp, scf::ForOp, scf::IfOp>(op) &&
               (!isMemoryEffectFree(op) ||
                isa<tt::GetNumProgramsOp, tt::ElementwiseInlineAsmOp, scf::WhileOp>(op))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (check.wasInterrupted() || masks.empty())
    return {};
  unsigned chosen = 0, keep = 0;
  for (unsigned axis = 0; axis < grid.size(); ++axis) {
    unsigned n = grid[axis];
    auto dead = [&](unsigned first) {
      return LaunchRanges().deadSuffix(kernel, grid, axis, first, masks);
    };
    if (!used[axis] || n <= 1 || !dead(n - 1))
      continue;
    unsigned lo = 1, hi = n - 1;
    while (lo < hi) {
      unsigned mid = lo + (hi - lo) / 2;
      if (dead(mid))
        hi = mid;
      else
        lo = mid + 1;
    }
    if (!keep || uint64_t(hi) * grid[chosen] < uint64_t(keep) * n) {
      chosen = axis;
      keep = hi;
    }
  }
  if (!keep)
    return {};
  if (apply) {
    grid[chosen] = keep;
    LaunchRanges().simplify(kernel, grid);
  }
  return {chosen, keep};
}
