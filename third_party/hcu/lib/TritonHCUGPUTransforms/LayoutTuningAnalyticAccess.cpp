#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "Analysis/AxisInfoExt.h"
#include "Analysis/MemoryAccess.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <vector>

namespace layoutdp {
namespace {
using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
using Point = llvm::SmallVector<int64_t>;

bool translatedRangeFitsDescriptor(std::optional<std::pair<int64_t, int64_t>> origin,
                                   __int128 first, __int128 last, unsigned bytes) {
  return origin && __int128(origin->first) + first >= 0 &&
         __int128(origin->second) + last <= (INT32_MAX - int64_t(bytes)) / bytes;
}

bool sourceAllocationFitsDescriptor(Operation *op, Value pointer,
                                    const LayoutExecutionContext &context) {
  if (!isa<tt::hcugpu::BufferLoadOp>(op) ||
      !op->getAttrOfType<UnitAttr>(tt::HCU::kBufferLoadFromSmallTensor) ||
      !tt::HCU::hasBufferArgumentRange(pointer))
    return false;
  auto target = op->getParentOfType<ModuleOp>()->getAttrOfType<StringAttr>("ttg.target");
  // The conversion has already specialized the original tt.load to accesses
  // within this small tensor. The allocation begins at the descriptor base.
  // Every active source byte then fits the descriptor's forward range.
  return target && target.getValue() == "hip:gfx936" &&
         context.baseAllocationBytes(pointer).has_value();
}

// The dynamic term and the signed cut are multiples of step. Equal
// floor quotients by step mean the external addend cannot change the
// carry at that cut for any dynamic term. Clearing the low bits compares
// these quotients for both positive and negative signed offsets.
std::optional<int64_t> foldModularPointerAddend(int64_t residue, int64_t external,
                                               uint64_t step) {
  int64_t combined;
  if (llvm::AddOverflow(residue, external, combined) ||
      ((uint64_t(residue) ^ uint64_t(combined)) & ~(step - 1)))
    return std::nullopt;
  return combined;
}

Value projectTensorView(Operation *op, Point &point) {
  if (isa<tt::SplatOp>(op)) {
    point.clear();
    return op->getOperand(0);
  }
  if (auto expand = dyn_cast<tt::ExpandDimsOp>(op)) {
    if (expand.getAxis() >= point.size()) return {};
    point.erase(point.begin() + expand.getAxis());
    return expand.getSrc();
  }
  if (auto broadcast = dyn_cast<tt::BroadcastOp>(op)) {
    auto shape = cast<RankedTensorType>(broadcast.getSrc().getType()).getShape();
    if (shape.size() != point.size()) return {};
    for (unsigned i = 0; i < point.size(); ++i)
      if (shape[i] == 1) point[i] = 0;
    return broadcast.getSrc();
  }
  if (auto convert = dyn_cast<ttg::ConvertLayoutOp>(op))
    return convert.getSrc();
  return {};
}

// Evaluate coordinates in the address/mask DAG. This evaluates IR semantics,
// not strings or a prospective instruction sequence. The integer evaluator
// never substitutes values for loaded indices, masks, or unknown bindings.
class IndexEvaluator {
public:
  using Extent = std::pair<int64_t, int64_t>;
  struct Address {
    Value root;
    int64_t elements;
    unsigned anchor = 0;
    std::optional<int64_t> modularResidue = std::nullopt;
  };
  struct ScalarAddressRange {
    Value root;
    Extent elements;
  };
  struct Anchor {
    Value source;
    unsigned bits;
    uint64_t scale;
    std::optional<Extent> extent = std::nullopt;
    bool usesFullWidthTranslation() const { return bits == 64 && !extent; }
    bool operator==(const Anchor &other) const {
      return source == other.source && bits == other.bits && scale == other.scale &&
             extent == other.extent;
    }
  };
  struct IndexTerm {
    Anchor anchor;
    std::optional<llvm::APInt> residue = std::nullopt;
  };
  struct BufferTranslation {
    Value origin;
    llvm::APInt displacement;
  };
  struct Mask {
    bool staticActive;
    Value guard;
    bool signedPrefix = false;
  };
  struct PredicateSlot {
    bool possible;
    Value source;
    Point coordinate;
  };
private:
  const LayoutExecutionContext &context;
  const EarlyLayoutScenario &scenario;
  struct ConstantStep {
    Value initial;
    Value increment;
    int64_t iteration;
  };

  // Recognize the carried value at the start of a bound iteration. The step
  // may be lane-dependent, but its SSA value must be invariant in this loop.
  std::optional<ConstantStep> carriedStep(BlockArgument argument) const {
    auto loop = dyn_cast<scf::ForOp>(argument.getOwner()->getParentOp());
    if (!loop || argument.getOwner() != loop.getBody() || !argument.getArgNumber())
      return std::nullopt;
    auto iteration = scenario.loopIterations.find(loop);
    if (iteration == scenario.loopIterations.end())
      return std::nullopt;
    unsigned index = argument.getArgNumber() - 1;
    Value initial = loop.getInitArgs()[index];
    Value yielded = loop.getBody()->getTerminator()->getOperand(index);
    if (iteration->second == 0 || yielded == argument)
      return ConstantStep{initial, {}, iteration->second};

    Value step;
    if (auto add = yielded.getDefiningOp<arith::AddIOp>()) {
      if (add.getOverflowFlags() != arith::IntegerOverflowFlags::none)
        return std::nullopt;
      if (add.getLhs() == argument)
        step = add.getRhs();
      else if (add.getRhs() == argument)
        step = add.getLhs();
    } else if (auto add = yielded.getDefiningOp<tt::AddPtrOp>()) {
      if (add.getPtr() == argument)
        step = add.getOffset();
    }
    if (!step)
      return std::nullopt;
    auto *scope = step.getParentRegion()->getParentOp();
    if (scope == loop || loop->isProperAncestor(scope))
      return std::nullopt;
    return ConstantStep{initial, step, iteration->second};
  }

  using Coordinates = llvm::SmallVector<int64_t, 4>;
  llvm::DenseMap<Value, llvm::DenseMap<Coordinates, llvm::APInt>> knownIntegers;
  llvm::DenseMap<Value, llvm::DenseMap<Coordinates, Address>> knownPointers;
  llvm::DenseMap<Value, unsigned> knownScalarZeroBits;
  llvm::DenseMap<Value, Extent> guardExtents;
  llvm::DenseMap<Value, Extent> knownSignedExtents;
  Operation *rangeUse = nullptr;
  bool guardExtentsCollected = false;
  llvm::SmallVector<Anchor, 4> anchors;
  bool allowAnchors;
  bool allowBoundedAnchors;
  bool sceneIndependent = true;
  uint64_t memoEntries = 0;
  static constexpr uint64_t memoBudget = 65536;

  // A value has immutable shape and coordinates within this evaluator.
  // Only the storage of the memo changes. Count successful entries against
  // the same shared integer and pointer budget, including recursive queries.
  using IntegerCell = std::optional<llvm::APInt>;
  struct Rectangle {
    unsigned rank, rows, cols;
    std::unique_ptr<IntegerCell[]> values;

    IntegerCell *at(llvm::ArrayRef<int64_t> point) {
      if (point.size() != rank || uint64_t(point[0]) >= rows ||
          (rank == 2 && uint64_t(point[1]) >= cols))
        return nullptr;
      return &values[point[0] * cols + (rank == 2 ? point[1] : 0)];
    }
  };
  llvm::DenseMap<Value, Rectangle> rectangles;
  size_t reservedCells = 0;
  IntegerCell *integerCell(Value value, llvm::ArrayRef<int64_t> point) {
    if (point.empty() || point.size() > 2)
      return nullptr;
    if (auto found = rectangles.find(value); found != rectangles.end())
      return found->second.at(point);
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || type.getRank() != int64_t(point.size()))
      return nullptr;
    uint64_t rows = type.getDimSize(0);
    uint64_t cols = point.size() == 2 ? type.getDimSize(1) : 1;
    if (!rows || !cols || rows > 4096 / cols ||
        rows * cols > memoBudget - reservedCells ||
        uint64_t(point[0]) >= rows || (point.size() == 2 && uint64_t(point[1]) >= cols))
      return nullptr;
    // The owning array stays put even if recursive calls grow the map.
    reservedCells += rows * cols;
    auto emplaced = rectangles.try_emplace(value, Rectangle{
        unsigned(point.size()), unsigned(rows), unsigned(cols),
        std::make_unique<IntegerCell[]>(rows * cols)});
    return emplaced.first->second.at(point);
  }
public:
  IndexEvaluator(const LayoutExecutionContext &context, const EarlyLayoutScenario &scenario,
                 bool allowAnchors = false, bool allowBoundedAnchors = false)
      : context(context), scenario(scenario), allowAnchors(allowAnchors),
        allowBoundedAnchors(allowBoundedAnchors) {}
  // Start with an empty memo when using this as a projection proof. A depth
  // cutoff can depend on which expressions the caller already evaluated.
  bool provedSceneIndependent() const { return sceneIndependent; }
  const Anchor &anchor(unsigned index) const { return anchors[index - 1]; }
  void setRangeUse(Operation *op) {
    rangeUse = op;
    guardExtentsCollected = false;
    guardExtents.clear();
    knownSignedExtents.clear();
  }
  std::optional<llvm::APInt> integer(Value value, Point point, unsigned depth = 0) {
    if (depth > 64) {
      sceneIndependent = false;
      return {};
    }
    if (auto *cell = integerCell(value, point)) {
      if (*cell)
        return *cell;
      auto result = integerImpl(value, point, depth);
      if (result && memoEntries < memoBudget && !*cell) {
        *cell = *result;
        ++memoEntries;
      }
      return result;
    }
    Coordinates key(point.begin(),point.end());
    if (auto found = knownIntegers.find(value); found != knownIntegers.end()) {
      auto result = found->second.find(key);
      if (result != found->second.end()) return result->second;
    }
    auto result = integerImpl(value,point,depth);
    // Cache only proven values. A failed/depth-limited query must not poison a
    // later use of the same SSA value. This object belongs to one fixed scene.
    if (result && memoEntries < memoBudget && knownIntegers[value].try_emplace(std::move(key),*result).second)
      ++memoEntries;
    return result;
  }
  Value selectedIfResult(Value value, unsigned depth) {
    if (!scenario.programControlFlow || depth > 64)
      return {};
    auto result = dyn_cast<OpResult>(value);
    auto branch = result ? dyn_cast<scf::IfOp>(result.getOwner()) : scf::IfOp();
    if (!branch)
      return {};
    auto condition = integer(branch.getCondition(), {}, depth + 1);
    if (!condition)
      return {};
    Region &region = condition->isZero() ? branch.getElseRegion() : branch.getThenRegion();
    if (!region.hasOneBlock())
      return {};
    auto yield = dyn_cast<scf::YieldOp>(region.front().getTerminator());
    return yield ? yield.getOperand(result.getResultNumber()) : Value();
  }
  std::optional<llvm::APInt> integerImpl(Value value, Point point, unsigned depth) {
    auto type = dyn_cast<IntegerType>(getElementTypeOrSelf(value.getType()));
    unsigned width = type ? type.getWidth() : value.getType().isIndex() ? 64 : 0;
    if (!width || width > 64) return {};
    if (auto it = scenario.loopInductions.find(value);
        it != scenario.loopInductions.end()) {
      sceneIndependent = false;
      return it->second;
    }
    if (!isa<RankedTensorType>(value.getType())) {
      // In control proof mode evaluate integer expressions locally so that
      // no-wrap operations cannot be accepted via the context's modular fold.
      auto *definition = value.getDefiningOp();
      if (!scenario.programControlFlow || !definition ||
          isa<arith::ConstantOp, tt::GetNumProgramsOp>(definition))
        if (auto known = context.integer(value)) return known;
    }
    if (auto selected = selectedIfResult(value, depth))
      return integer(selected, point, depth + 1);
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      if (isa_and_nonnull<scf::ForOp>(argument.getOwner()->getParentOp()))
        sceneIndependent = false;
      auto step = carriedStep(argument);
      if (!step)
        return {};
      auto initial = integer(step->initial, point, depth + 1);
      if (!initial || !step->increment)
        return initial;
      auto increment = integer(step->increment, point, depth + 1);
      if (!increment || increment->getBitWidth() != width)
        return {};
      return *initial + *increment * llvm::APInt(width, step->iteration);
    }
    auto *op = value.getDefiningOp();
    if (!op) return {};
    auto name = op->getName().getStringRef();
    if (auto pid = dyn_cast<tt::GetProgramIdOp>(op)) {
      sceneIndependent = false;
      if (!scenario.programId) return {};
      return llvm::APInt(width, (*scenario.programId)[pid.getAxisAsInt()]);
    }
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      auto dense = dyn_cast<DenseIntElementsAttr>(constant.getValue());
      if (!dense) return {};
      if (dense.isSplat()) return dense.getSplatValue<llvm::APInt>();
      auto shape = cast<RankedTensorType>(value.getType()).getShape();
      if (point.size() != shape.size()) return {};
      uint64_t index = 0;
      for (unsigned i = 0; i < point.size(); ++i) {
        if (point[i] < 0 || point[i] >= shape[i]) return {};
        index = index * shape[i] + point[i];
      }
      return *(dense.getValues<llvm::APInt>().begin() + index);
    }
    if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
      if (point.size() != 1) return {};
      return llvm::APInt(width, range.getStart() + point[0]);
    }
    if (auto projected = projectTensorView(op, point))
      return integer(projected, point, depth + 1);
    if (op->getNumOperands() == 1) {
      auto v = integer(op->getOperand(0), point, depth + 1);
      if (!v) return {};
      if (name == "arith.extsi") return v->sext(width);
      if (name == "arith.extui") return v->zext(width);
      if (name == "arith.trunci") {
        if (scenario.programControlFlow) {
          auto flags = cast<arith::TruncIOp>(op).getOverflowFlags();
          if (((unsigned(flags) & unsigned(arith::IntegerOverflowFlags::nsw)) && !v->isSignedIntN(width)) ||
              ((unsigned(flags) & unsigned(arith::IntegerOverflowFlags::nuw)) && !v->isIntN(width)))
            return {};
        }
        return v->trunc(width);
      }
      if (name == "arith.index_cast") return v->sextOrTrunc(width);
      if (name == "arith.index_castui") return v->zextOrTrunc(width);
      return {};
    }
    if (name == "arith.select") {
      auto cond = integer(op->getOperand(0), point, depth + 1);
      if (!cond) return {};
      return integer(op->getOperand(cond->isZero() ? 2 : 1), point, depth + 1);
    }
    if (op->getNumOperands() != 2) return {};
    auto a = integer(op->getOperand(0), point, depth + 1);
    auto b = integer(op->getOperand(1), point, depth + 1);
    if (!a || !b || a->getBitWidth() != b->getBitWidth()) return {};
    if (scenario.programControlFlow) {
      auto flags = arith::IntegerOverflowFlags::none;
      if (auto add = dyn_cast<arith::AddIOp>(op)) flags = add.getOverflowFlags();
      if (auto sub = dyn_cast<arith::SubIOp>(op)) flags = sub.getOverflowFlags();
      if (auto mul = dyn_cast<arith::MulIOp>(op)) flags = mul.getOverflowFlags();
      if (auto shift = dyn_cast<arith::ShLIOp>(op)) flags = shift.getOverflowFlags();
      if (flags != arith::IntegerOverflowFlags::none) {
        bool signedOverflow = false, unsignedOverflow = false;
        if (name == "arith.addi") {
          (void)a->sadd_ov(*b, signedOverflow); (void)a->uadd_ov(*b, unsignedOverflow);
        } else if (name == "arith.subi") {
          (void)a->ssub_ov(*b, signedOverflow); (void)a->usub_ov(*b, unsignedOverflow);
        } else if (name == "arith.muli") {
          (void)a->smul_ov(*b, signedOverflow); (void)a->umul_ov(*b, unsignedOverflow);
        } else {
          if (!b->ult(a->getBitWidth())) return {};
          (void)a->sshl_ov(*b, signedOverflow); (void)a->ushl_ov(*b, unsignedOverflow);
        }
        if ((signedOverflow && (unsigned(flags) & unsigned(arith::IntegerOverflowFlags::nsw))) ||
            (unsignedOverflow && (unsigned(flags) & unsigned(arith::IntegerOverflowFlags::nuw))))
          return {};
      }
    }
    if (name == "arith.addi") return *a + *b;
    if (name == "arith.subi") return *a - *b;
    if (name == "arith.muli") return *a * *b;
    if (name == "arith.minsi") return a->slt(*b) ? *a : *b;
    if (name == "arith.maxsi") return a->sgt(*b) ? *a : *b;
    if (scenario.programControlFlow && name == "arith.minui") return a->ult(*b) ? *a : *b;
    if (scenario.programControlFlow && name == "arith.maxui") return a->ugt(*b) ? *a : *b;
    if (name == "arith.andi") return *a & *b;
    if (name == "arith.ori") return *a | *b;
    if (name == "arith.xori") return *a ^ *b;
    if (name == "arith.divui" && !b->isZero()) return a->udiv(*b);
    if (name == "arith.remui" && !b->isZero()) return a->urem(*b);
    if (name == "arith.divsi" && !b->isZero() && !(a->isMinSignedValue() && b->isAllOnes()))
      return a->sdiv(*b);
    if (name == "arith.remsi" && !b->isZero() && !(a->isMinSignedValue() && b->isAllOnes()))
      return a->srem(*b);
    if (name == "arith.shli" && b->ult(a->getBitWidth())) return a->shl(*b);
    if (name == "arith.shrui" && b->ult(a->getBitWidth())) return a->lshr(*b);
    if (name == "arith.shrsi" && b->ult(a->getBitWidth())) return a->ashr(*b);
    if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      bool result = false;
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::eq: result = *a == *b; break;
      case arith::CmpIPredicate::ne: result = *a != *b; break;
      case arith::CmpIPredicate::slt: result = a->slt(*b); break;
      case arith::CmpIPredicate::sle: result = a->sle(*b); break;
      case arith::CmpIPredicate::sgt: result = a->sgt(*b); break;
      case arith::CmpIPredicate::sge: result = a->sge(*b); break;
      case arith::CmpIPredicate::ult: result = a->ult(*b); break;
      case arith::CmpIPredicate::ule: result = a->ule(*b); break;
      case arith::CmpIPredicate::ugt: result = a->ugt(*b); break;
      case arith::CmpIPredicate::uge: result = a->uge(*b); break;
      }
      return llvm::APInt(1, result);
    }
    return {};
  }

  // The comparison at each logical coordinate shares one scalar threshold.
  // Its activity is monotone in that threshold, even if the known indices
  // map to physical lanes in a different order.
  std::optional<Mask> signedPrefixMask(arith::CmpIOp cmp, Point point) {
    auto lhs = cmp.getLhs(), rhs = cmp.getRhs();
    const auto predicate = cmp.getPredicate();
    if (predicate == arith::CmpIPredicate::sgt ||
        predicate == arith::CmpIPredicate::sge)
      std::swap(lhs, rhs);
    else if (predicate != arith::CmpIPredicate::slt &&
             predicate != arith::CmpIPredicate::sle)
      return std::nullopt;
    auto index = integer(lhs, point);
    if (!index)
      return std::nullopt;
    for (unsigned depth = 0; isa<RankedTensorType>(rhs.getType()); ++depth) {
      auto *def = rhs.getDefiningOp();
      if (!def || depth == 64)
        return std::nullopt;
      rhs = projectTensorView(def, point);
      if (!rhs)
        return std::nullopt;
    }
    auto extent = scalarSignedExtent(rhs);
    if (!extent)
      return std::nullopt;
    bool inclusive = predicate == arith::CmpIPredicate::sle ||
                     predicate == arith::CmpIPredicate::sge;
    auto activeAt = [&](int64_t threshold) {
      int64_t coordinate = index->getSExtValue();
      return inclusive ? coordinate <= threshold : coordinate < threshold;
    };
    if (activeAt(extent->first))
      return Mask{true, {}};
    if (!activeAt(extent->second))
      return Mask{false, {}};
    return Mask{true, rhs, true};
  }

  std::optional<Mask> conditionalLoadMask(Value value, Point point,
                                         UniformLoadGuard scenario,
                                         unsigned depth = 0) {
    if (depth > 64)
      return std::nullopt;
    if (auto known = integer(value, point))
      return Mask{!known->isZero(), {}};
    auto *op = value.getDefiningOp();
    if (!op)
      return std::nullopt;
    if (auto projected = projectTensorView(op, point))
      return conditionalLoadMask(projected, point, scenario, depth + 1);
    if (value.getType().isInteger(1) &&
        isa<arith::CmpIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op))
      return Mask{true, value};
    if (auto conjunction = dyn_cast<arith::AndIOp>(op)) {
      auto a = conditionalLoadMask(conjunction.getLhs(), point, scenario, depth + 1);
      auto b = conditionalLoadMask(conjunction.getRhs(), point, scenario, depth + 1);
      if ((a && !a->staticActive) || (b && !b->staticActive))
        return Mask{false, {}};
      if (a && b) {
        if (!a->guard)
          return b;
        if (!b->guard || (a->guard == b->guard && a->signedPrefix == b->signedPrefix))
          return a;
      }
    }
    if (includesSignedPrefix(scenario))
      if (auto cmp = dyn_cast<arith::CmpIOp>(op))
        return signedPrefixMask(cmp, point);
    return std::nullopt;
  }

  // A projected SSA predicate at one logical coordinate is shared by all
  // physical owners of that coordinate. Distinct coordinates may still be
  // correlated at runtime. This reports sharing without assigning any values.
  PredicateSlot predicateSlot(Value value, Point point, unsigned &remaining) {
    if (!remaining)
      return {true, value, std::move(point)};
    --remaining;
    if (auto known = integer(value, point))
      return {!known->isZero(), {}, {}};
    if (auto *def = value.getDefiningOp()) {
      Point inputPoint = point;
      if (auto view = projectTensorView(def, inputPoint))
        return predicateSlot(view, std::move(inputPoint), remaining);
      if (auto andOp = dyn_cast<arith::AndIOp>(def)) {
        // A static false term can exclude an otherwise expensive predicate.
        auto rightValue = integer(andOp.getRhs(), point);
        if (rightValue && rightValue->isZero())
          return {false, {}, {}};
        auto left = predicateSlot(andOp.getLhs(), point, remaining);
        if (!left.possible || rightValue)
          return left;
        auto right = predicateSlot(andOp.getRhs(), point, remaining);
        if (!right.possible)
          return {false, {}, {}};
        if (!left.source)
          return right;
        if (!right.source || (left.source == right.source &&
                              left.coordinate == right.coordinate))
          return left;
      }
      if (auto compare = dyn_cast<arith::CmpIOp>(def))
        if (auto selected = singlePredicateReduction(compare, point, remaining))
          return std::move(*selected);
    }
    return {true, value, std::move(point)};
  }

  // Testing a sum of zero-extended bits against zero preserves the bit when
  // the index expressions prove that at most one term can be active.
  std::optional<PredicateSlot> singlePredicateReduction(arith::CmpIOp compare,
                                                         Point point,
                                                         unsigned &remaining) {
    const auto kind = compare.getPredicate();
    if (kind != arith::CmpIPredicate::ne && kind != arith::CmpIPredicate::sgt &&
        kind != arith::CmpIPredicate::ugt)
      return std::nullopt;
    auto zero = integer(compare.getRhs(), point);
    if (!zero || !zero->isZero())
      return std::nullopt;

    Value sum = compare.getLhs();
    while (auto *op = sum.getDefiningOp()) {
      if (!remaining)
        return std::nullopt;
      --remaining;
      auto projected = projectTensorView(op, point);
      if (!projected)
        break;
      sum = projected;
    }
    auto reduce = sum.getDefiningOp<tt::ReduceOp>();
    if (!reduce || reduce.getNumOperands() != 1 || reduce.getNumResults() != 1 ||
        !reduce.getCombineOp().hasOneBlock() ||
        reduce.getCombineOp().front().getOperations().size() != 2 ||
        !isa_and_nonnull<arith::AddIOp>(reduce.getSingleCombiner()))
      return std::nullopt;
    auto &combineBlock = reduce.getCombineOp().front();
    auto *combiner = reduce.getSingleCombiner();
    if (combineBlock.getNumArguments() != 2 ||
        !llvm::is_contained(combiner->getOperands(), combineBlock.getArgument(0)) ||
        !llvm::is_contained(combiner->getOperands(), combineBlock.getArgument(1)) ||
        combineBlock.getTerminator()->getNumOperands() != 1 ||
        combineBlock.getTerminator()->getOperand(0) != combiner->getResult(0))
      return std::nullopt;
    auto extend = reduce.getOperand(0).getDefiningOp<arith::ExtUIOp>();
    auto type = extend ? dyn_cast<RankedTensorType>(extend.getIn().getType())
                       : RankedTensorType{};
    if (!type || !type.getElementType().isInteger(1) ||
        !getElementTypeOrSelf(sum.getType()).isInteger(32) ||
        point.size() + 1 != size_t(type.getRank()))
      return std::nullopt;
    const auto axis = reduce.getAxis();
    const auto extent = type.getDimSize(axis);
    if (extent <= 0 || extent > remaining)
      return std::nullopt;
    point.insert(point.begin() + axis, 0);
    std::optional<PredicateSlot> selected;
    for (int64_t term = 0; term < extent; ++term) {
      point[axis] = term;
      auto bit = predicateSlot(extend.getIn(), point, remaining);
      if (!bit.possible)
        continue;
      if (selected)
        return std::nullopt;
      selected = std::move(bit);
    }
    return selected.value_or(PredicateSlot{false, {}, {}});
  }

  void collectSignedGuard(Value condition, bool taken, unsigned depth = 0) {
    if (depth > 8 || !condition.getType().isInteger(1))
      return;
    auto *def = condition.getDefiningOp();
    if (!def)
      return;
    if ((taken && isa<arith::AndIOp>(def)) || (!taken && isa<arith::OrIOp>(def))) {
      for (auto operand : def->getOperands())
        collectSignedGuard(operand, taken, depth + 1);
      return;
    }
    auto cmp = dyn_cast<arith::CmpIOp>(def);
    if (!cmp)
      return;
    Value variable = cmp.getLhs();
    auto constant = integer(cmp.getRhs(), {});
    bool swapped = false;
    if (!constant) {
      variable = cmp.getRhs();
      constant = integer(cmp.getLhs(), {});
      swapped = true;
    }
    auto type = dyn_cast<IntegerType>(variable.getType());
    if (!constant || !type || type.getWidth() <= 1 || type.getWidth() > 64)
      return;
    auto predicate = cmp.getPredicate();
    using P = arith::CmpIPredicate;
    if (predicate == P::eq || predicate == P::ne) {
      if (taken != (predicate == P::eq))
        return;
    } else if (predicate != P::slt && predicate != P::sle && predicate != P::sgt && predicate != P::sge) {
      return;
    }
    using Wide = __int128;
    const Wide bound = constant->getSExtValue();
    const Wide min = -(Wide(1) << (type.getWidth() - 1));
    const Wide max = -min - 1;
    Wide lo = min, hi = max;
    if (predicate == P::eq || predicate == P::ne) {
      lo = hi = bound;
    } else {
      bool upper = (predicate == P::slt || predicate == P::sle) != swapped;
      bool inclusive = predicate == P::sle || predicate == P::sge;
      if (!taken) {
        upper = !upper;
        inclusive = !inclusive;
      }
      if (upper)
        hi = bound - !inclusive;
      else
        lo = bound + !inclusive;
    }
    lo = std::max(lo, min);
    hi = std::min(hi, max);
    Extent extent = lo <= hi ? Extent{int64_t(lo), int64_t(hi)} : Extent{1, 0};
    auto [entry, inserted] = guardExtents.try_emplace(variable, extent);
    if (!inserted) {
      entry->second.first = std::max(entry->second.first, extent.first);
      entry->second.second = std::min(entry->second.second, extent.second);
    }
  }

  void collectEnclosingGuards() {
    guardExtentsCollected = true;
    auto *block = rangeUse ? rangeUse->getBlock() : nullptr;
    llvm::SmallDenseSet<Block *, 8> seen;
    while (block && seen.size() < 64 && seen.insert(block).second) {
      if (auto *previous = block->getSinglePredecessor()) {
        if (auto edge = dyn_cast<cf::CondBranchOp>(previous->getTerminator());
            edge && edge.getTrueDest() != edge.getFalseDest())
          collectSignedGuard(edge.getCondition(), block == edge.getTrueDest());
        block = previous;
        continue;
      }
      auto *parent = block->getParentOp();
      if (auto branch = dyn_cast_or_null<scf::IfOp>(parent))
        collectSignedGuard(branch.getCondition(), block->getParent() == &branch.getThenRegion());
      block = parent ? parent->getBlock() : nullptr;
    }
  }

  std::optional<Extent> scalarSignedExtent(Value value, unsigned depth = 0) {
    if (depth > 64)
      return std::nullopt;
    if (auto known = knownSignedExtents.find(value); known != knownSignedExtents.end())
      return known->second;
    if (!guardExtentsCollected)
      collectEnclosingGuards();
    auto extent = scalarSignedExtentImpl(value, depth);
    if (auto guard = guardExtents.find(value); guard != guardExtents.end()) {
      if (extent)
        extent = Extent{std::max(extent->first, guard->second.first),
                        std::min(extent->second, guard->second.second)};
      else
        extent = guard->second;
    }
    if (!extent || extent->first > extent->second)
      return std::nullopt;
    if (knownSignedExtents.size() < memoBudget)
      knownSignedExtents.try_emplace(value, *extent);
    return extent;
  }

  std::optional<Extent> signedExtentAt(Value value, Point point, unsigned depth,
                                       unsigned &remaining) {
    if (!remaining || depth > 64)
      return {};
    --remaining;
    if (!isa<RankedTensorType>(value.getType()))
      return scalarSignedExtent(value, depth + 1);
    if (auto known = integer(value, point))
      return Extent{known->getSExtValue(), known->getSExtValue()};
    auto *op = value.getDefiningOp();
    if (!op)
      return {};
    if (auto projected = projectTensorView(op, point))
      return signedExtentAt(projected, point, depth + 1, remaining);
    auto select = dyn_cast<arith::SelectOp>(op);
    if (!select)
      return {};
    Point maskPoint = isa<RankedTensorType>(select.getCondition().getType()) ? point : Point{};
    if (auto condition = integer(select.getCondition(), maskPoint))
      return signedExtentAt(condition->isZero() ? select.getFalseValue() : select.getTrueValue(),
                            point, depth + 1, remaining);
    auto a = signedExtentAt(select.getTrueValue(), point, depth + 1, remaining);
    auto b = signedExtentAt(select.getFalseValue(), point, depth + 1, remaining);
    if (!a || !b)
      return {};
    return Extent{std::min(a->first, b->first), std::max(a->second, b->second)};
  }

  std::optional<Extent> signedReductionExtent(tt::ReduceOp reduce, unsigned depth) {
    if (reduce.getNumOperands() != 1 || reduce.getNumResults() != 1 ||
        reduce.getAxis() != 0 || !reduce.getCombineOp().hasOneBlock())
      return {};
    auto input = reduce->getOperand(0);
    auto type = dyn_cast<RankedTensorType>(input.getType());
    if (!type || type.getRank() != 1 || !type.hasStaticShape() ||
        type.getDimSize(0) <= 0 || type.getDimSize(0) > 256 ||
        type.getElementType() != reduce->getResult(0).getType())
      return {};
    auto &body = reduce.getCombineOp().front();
    if (body.getOperations().size() != 2 || body.getNumArguments() != 2)
      return {};
    auto &combiner = body.front();
    const bool minimum = isa<arith::MinSIOp>(combiner);
    if ((!minimum && !isa<arith::MaxSIOp>(combiner)) ||
        !llvm::is_contained(combiner.getOperands(), body.getArgument(0)) ||
        !llvm::is_contained(combiner.getOperands(), body.getArgument(1)) ||
        body.getTerminator()->getNumOperands() != 1 ||
        body.getTerminator()->getOperand(0) != combiner.getResult(0))
      return {};
    auto combine = [minimum](int64_t a, int64_t b) {
      return minimum ? std::min(a, b) : std::max(a, b);
    };
    // Bound the proof work even when every coordinate requires a select tree.
    unsigned remaining = 2048;
    auto result = signedExtentAt(input, {0}, depth + 1, remaining);
    for (int64_t i = 1; result && i < type.getDimSize(0); ++i) {
      auto next = signedExtentAt(input, {i}, depth + 1, remaining);
      if (!next)
        return {};
      result = Extent{combine(result->first, next->first), combine(result->second, next->second)};
    }
    return result;
  }

  std::optional<Extent> scalarSignedExtentImpl(Value value, unsigned depth) {
    auto type = dyn_cast<IntegerType>(value.getType());
    if (!type || type.getWidth() <= 1 || type.getWidth() > 64 || depth > 64)
      return std::nullopt;
    if (auto known = integer(value, {}))
      return Extent{known->getSExtValue(), known->getSExtValue()};
    if (auto reduction = value.getDefiningOp<tt::ReduceOp>())
      return signedReductionExtent(reduction, depth + 1);
    if (auto load = value.getDefiningOp<tt::LoadOp>()) {
      if (!load.getMask() && !load.getIsVolatile())
        return Extent{llvm::APInt::getSignedMinValue(type.getWidth()).getSExtValue(),
                      llvm::APInt::getSignedMaxValue(type.getWidth()).getSExtValue()};
      return std::nullopt;
    }
    if (auto ext = value.getDefiningOp<arith::ExtSIOp>())
      return scalarSignedExtent(ext.getIn(), depth + 1);
    if (auto trunc = value.getDefiningOp<arith::TruncIOp>()) {
      auto input = scalarSignedExtent(trunc.getIn(), depth + 1);
      auto min = llvm::APInt::getSignedMinValue(type.getWidth()).getSExtValue();
      auto max = llvm::APInt::getSignedMaxValue(type.getWidth()).getSExtValue();
      if (input && input->first >= min && input->second <= max)
        return input;
      return std::nullopt;
    }
    if (auto mask = value.getDefiningOp<arith::AndIOp>()) {
      for (auto operand : mask->getOperands())
        if (auto limit = integer(operand, {}); limit && !limit->isNegative())
          return Extent{0, limit->getSExtValue()};
      return std::nullopt;
    }
    auto *op = value.getDefiningOp();
    if (!op || !isa<arith::MinSIOp, arith::MaxSIOp, arith::AddIOp,
                    arith::SubIOp, arith::MulIOp, arith::DivSIOp, arith::RemSIOp>(op))
      return std::nullopt;
    auto a = scalarSignedExtent(op->getOperand(0), depth + 1);
    auto b = scalarSignedExtent(op->getOperand(1), depth + 1);
    if (!a || !b)
      return std::nullopt;
    if (isa<arith::MinSIOp>(op))
      return Extent{std::min(a->first, b->first), std::min(a->second, b->second)};
    if (isa<arith::MaxSIOp>(op))
      return Extent{std::max(a->first, b->first), std::max(a->second, b->second)};
    if (isa<arith::DivSIOp, arith::RemSIOp>(op)) {
      const int64_t divisor = b->first;
      if (divisor <= 0 || divisor != b->second)
        return std::nullopt;
      const int64_t lo = a->first / divisor, hi = a->second / divisor;
      if (isa<arith::DivSIOp>(op))
        return Extent{lo, hi};
      if (lo == hi)
        return Extent{a->first % divisor, a->second % divisor};
      return Extent{a->first < 0 ? std::max(a->first, 1 - divisor) : 0,
                    a->second > 0 ? std::min(a->second, divisor - 1) : 0};
    }
    using Wide = __int128;
    Wide lower, upper;
    if (isa<arith::AddIOp>(op)) {
      lower = Wide(a->first) + b->first;
      upper = Wide(a->second) + b->second;
    } else if (isa<arith::SubIOp>(op)) {
      lower = Wide(a->first) - b->second;
      upper = Wide(a->second) - b->first;
    } else {
      auto limits = std::minmax({Wide(a->first) * b->first, Wide(a->first) * b->second,
                                 Wide(a->second) * b->first, Wide(a->second) * b->second});
      lower = limits.first;
      upper = limits.second;
    }
    Wide limit = Wide(1) << (type.getWidth() - 1);
    if (lower < -limit || upper >= limit)
      return std::nullopt;
    return Extent{int64_t(lower), int64_t(upper)};
  }

  std::optional<ScalarAddressRange> scalarPointerRange(Value value, unsigned depth = 0) {
    if (depth > 64)
      return {};
    if (auto known = pointer(value, {}); known && !known->anchor)
      return ScalarAddressRange{known->root, {known->elements, known->elements}};
    auto add = value.getDefiningOp<tt::AddPtrOp>();
    if (!add)
      return {};
    auto base = scalarPointerRange(add.getPtr(), depth + 1);
    auto offset = scalarSignedExtent(add.getOffset());
    if (!base || !offset ||
        llvm::AddOverflow(base->elements.first, offset->first, base->elements.first) ||
        llvm::AddOverflow(base->elements.second, offset->second, base->elements.second))
      return {};
    return base;
  }

  std::optional<ScalarAddressRange> activeScalarPointerRange(Value ptr, Value mask) {
    if (!guardExtentsCollected)
      collectEnclosingGuards();
    collectSignedGuard(mask, true);
    knownSignedExtents.clear();
    return scalarPointerRange(ptr);
  }

  std::optional<Anchor> boundedAlignedIndex(Value value, Point point, unsigned depth) {
    auto *op = value.getDefiningOp();
    auto type = dyn_cast<IntegerType>(getElementTypeOrSelf(value.getType()));
    if (!op || !type || type.getWidth() != 64 || depth > 64)
      return std::nullopt;
    if (auto projected = projectTensorView(op, point))
      return boundedAlignedIndex(projected, point, depth + 1);
    if (auto mul = dyn_cast<arith::MulIOp>(op)) {
      auto input = mul.getLhs();
      auto factor = integer(mul.getRhs(), point);
      if (!factor) {
        input = mul.getRhs();
        factor = integer(mul.getLhs(), point);
      }
      if (!factor)
        return std::nullopt;
      auto anchor = boundedAlignedIndex(input, point, depth + 1);
      if (!anchor)
        return std::nullopt;
      int64_t n = factor->getSExtValue(), lo, hi;
      if (llvm::MulOverflow(anchor->extent->first, n, lo) ||
          llvm::MulOverflow(anchor->extent->second, n, hi))
        return std::nullopt;
      anchor->extent = Extent{std::min(lo, hi), std::max(lo, hi)};
      anchor->scale *= factor->getZExtValue(); // 64-bit ring, exact for alignment.
      return anchor;
    }
    if (auto extent = scalarSignedExtent(value))
      if (extent->first > INT64_MIN && extent->second < INT64_MAX)
        return Anchor{value, 64, 1, extent};
    return std::nullopt;
  }

  // Retain the loaded SSA value and the unsigned scale in its modular
  // integer ring. Truncation and constant multiplication preserve this
  // form, including when the product wraps. Selects need a known condition
  // for the logical point, so they never merge independently loaded values.
  std::optional<IndexTerm> alignedIndex(Value value, Point point, unsigned depth) {
    auto type = dyn_cast<IntegerType>(getElementTypeOrSelf(value.getType()));
    auto *op = value.getDefiningOp();
    if (depth > 64 || !op || !type || type.getWidth() > 64) return {};
    unsigned bits = type.getWidth();
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (isa<IntegerType>(load.getType()) && !load.getMask() && !load.getIsVolatile())
        return IndexTerm{Anchor{value, bits, 1}};
      return {};
    }
    if (isa<tt::ReduceOp>(op) && isa<IntegerType>(value.getType()))
      return IndexTerm{Anchor{value, bits, 1}};
    if (auto projected = projectTensorView(op, point))
      return alignedIndex(projected, point, depth + 1);
    if (auto select = dyn_cast<arith::SelectOp>(op)) {
      auto condition = integer(select.getCondition(), point, depth + 1);
      if (!condition) return {};
      return alignedIndex(condition->isZero() ? select.getFalseValue() : select.getTrueValue(),
                          point, depth + 1);
    }
    if (auto trunc = dyn_cast<arith::TruncIOp>(op)) {
      auto input = alignedIndex(trunc.getIn(), point, depth + 1);
      if (!input) return {};
      input->anchor.bits = bits;
      input->anchor.scale = llvm::APInt(bits, input->anchor.scale).getZExtValue();
      if (input->residue)
        input->residue = input->residue->trunc(bits);
      return input;
    }
    if (isa<arith::MulIOp, arith::AddIOp>(op)) {
      Value dynamic = op->getOperand(0);
      auto constant = integer(op->getOperand(1), point, depth + 1);
      if (!constant) {
        dynamic = op->getOperand(1);
        constant = integer(op->getOperand(0), point, depth + 1);
      }
      if (!constant || constant->getBitWidth() != bits) return {};
      auto input = alignedIndex(dynamic, point, depth + 1);
      if (!input || input->anchor.bits != bits) return {};
      if (isa<arith::MulIOp>(op)) {
        input->anchor.scale =
            (llvm::APInt(bits, input->anchor.scale) * *constant).getZExtValue();
        if (input->residue)
          *input->residue *= *constant;
      } else {
        input->residue = input->residue.value_or(llvm::APInt(bits, 0)) + *constant;
      }
      return input;
    }
    return {};
  }

  std::optional<Address> pointer(Value value, Point point, unsigned depth = 0) {
    if (depth > 64) return {};
    Coordinates key(point.begin(),point.end());
    if (auto found = knownPointers.find(value); found != knownPointers.end()) {
      auto result = found->second.find(key);
      if (result != found->second.end()) return result->second;
    }
    auto result = pointerImpl(value,point,depth);
    if (result && memoEntries < memoBudget && knownPointers[value].try_emplace(std::move(key),*result).second)
      ++memoEntries;
    return result;
  }
  unsigned scalarZeroBits(Value value, unsigned depth = 0) {
    auto type = dyn_cast<IntegerType>(value.getType());
    if (!type || type.getWidth() > 64 || depth > 64)
      return 0;
    if (auto found = knownScalarZeroBits.find(value); found != knownScalarZeroBits.end())
      return found->second;
    unsigned zeros = 0;
    auto *def = value.getDefiningOp();
    if (auto known = integer(value, {}))
      zeros = llvm::countr_zero(known->getZExtValue());
    else if (isa_and_nonnull<arith::TruncIOp, arith::ExtSIOp, arith::ExtUIOp>(def))
      zeros = scalarZeroBits(def->getOperand(0), depth + 1);
    else if (isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def)) {
      unsigned lhs = scalarZeroBits(def->getOperand(0), depth + 1);
      unsigned rhs = scalarZeroBits(def->getOperand(1), depth + 1);
      zeros = isa<arith::MulIOp>(def) ? lhs + rhs : std::min(lhs, rhs);
    }
    return knownScalarZeroBits[value] = std::min(zeros, type.getWidth());
  }

  // Decompose the offset in its integer ring. All lane/register variation
  // must be reducible to known constants; only one scalar SSA origin survives.
  std::optional<BufferTranslation> bufferTranslation(Value value, Point point,
                                                     unsigned depth = 0) {
    auto type = dyn_cast<IntegerType>(getElementTypeOrSelf(value.getType()));
    if (!type || (type.getWidth() != 32 && type.getWidth() != 64) || depth > 64)
      return std::nullopt;
    if (auto known = integer(value, point))
      return BufferTranslation{{}, *known};
    auto *def = value.getDefiningOp();
    if (def) {
      if (auto projected = projectTensorView(def, point))
        return bufferTranslation(projected, point, depth + 1);
      if (auto truncate = dyn_cast<arith::TruncIOp>(def)) {
        auto input = bufferTranslation(truncate.getIn(), point, depth + 1);
        if (input) {
          input->displacement = input->displacement.trunc(type.getWidth());
          return input;
        }
      }
      if (auto add = dyn_cast<arith::AddIOp>(def)) {
        auto left = bufferTranslation(add.getLhs(), point, depth + 1);
        auto right = bufferTranslation(add.getRhs(), point, depth + 1);
        if (left && right && !(left->origin && right->origin))
          return BufferTranslation{left->origin ? left->origin : right->origin,
                                   left->displacement + right->displacement};
      }
    }
    if (isa<IntegerType>(value.getType()))
      return BufferTranslation{value, llvm::APInt(type.getWidth(), 0)};
    return std::nullopt;
  }

  std::optional<Address> bufferAddress(Value pointerValue,
                                       const llvm::APInt &offset, unsigned bytes) {
    auto base = pointer(pointerValue, {});
    if (!base || base->anchor || offset.getBitWidth() != 32)
      return {};
    int64_t elements = offset.getSExtValue();
    // The raw descriptor uses a signed-31-bit byte range and 32-bit scale.
    // Only an active offset proved inside that range counts as data traffic.
    if (elements < 0 || elements * bytes > INT32_MAX - int64_t(bytes) ||
        llvm::AddOverflow(base->elements, elements, base->elements))
      return {};
    return base;
  }
  std::optional<Address> bufferPointer(Value pointerValue, Value offsets,
                                       Point point, unsigned bytes) {
    auto offset = integer(offsets, point);
    return offset ? bufferAddress(pointerValue, *offset, bytes) : std::nullopt;
  }

  bool withinBufferDescriptor(const BufferTranslation &translation, unsigned bytes) {
    if (translation.displacement.getBitWidth() != 32)
      return false;
    const int64_t relative = translation.displacement.getSExtValue();
    // The offset arithmetic may truncate to i32. If the untruncated sum
    // fits the descriptor, truncation and addition in the ring preserve it.
    return translatedRangeFitsDescriptor(scalarSignedExtent(translation.origin),
                                         relative, relative, bytes);
  }
  std::optional<Address> pointerImpl(Value value, Point point, unsigned depth) {
    if (auto selected = selectedIfResult(value, depth))
      return pointer(selected, point, depth + 1);
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      if (isa<tt::PointerType>(value.getType()) &&
          isa<tt::FuncOp>(argument.getOwner()->getParentOp()))
        return Address{value, 0};
      auto step = carriedStep(argument);
      if (!step)
        return {};
      auto base = pointer(step->initial, point, depth + 1);
      if (!base || !step->increment)
        return base;
      auto increment = integer(step->increment, point, depth + 1);
      int64_t offset;
      if (!increment || llvm::MulOverflow(increment->getSExtValue(), step->iteration, offset) ||
          llvm::AddOverflow(base->elements, offset, base->elements))
        return {};
      return base;
    }
    auto *op = value.getDefiningOp();
    if (!op) return {};
    auto name = op->getName().getStringRef();
    if (auto projected = projectTensorView(op, point))
      return pointer(projected, point, depth + 1);
    if (name != "tt.addptr") return {};
    auto base = pointer(op->getOperand(0), point, depth + 1);
    if (!base) return {};
    auto offset = integer(op->getOperand(1), point, depth + 1);
    if (offset) {
      int64_t sum;
      if (llvm::AddOverflow(base->elements, offset->getSExtValue(), sum)) return {};
      base->elements = sum;
      return base;
    }
    if (!allowAnchors || base->anchor) return {};
    auto term = alignedIndex(op->getOperand(1), point, depth + 1);
    if ((!term || term->anchor.bits > 32) && allowBoundedAnchors)
      if (auto bounded = boundedAlignedIndex(op->getOperand(1), point, depth + 1))
        term = IndexTerm{*bounded};
    if (!term) return {};
    if (term->anchor.usesFullWidthTranslation()) {
      auto pointerType = cast<tt::PointerType>(getElementTypeOrSelf(value.getType()));
      // The global addptr lowering uses a full-width, non-inbounds GEP.
      // Relative offsets may share a translation in the byte address ring.
      if (pointerType.getAddressSpace() != 1 || term->residue) return {};
    }
    if (!term->anchor.scale) {
      if (term->residue &&
          llvm::AddOverflow(base->elements, term->residue->getSExtValue(), base->elements))
        return {};
      return base;
    }
    if (term->residue)
      base->modularResidue = term->residue->getSExtValue();
    auto match = llvm::find(anchors, term->anchor);
    base->anchor = unsigned(std::distance(anchors.begin(), match)) + 1;
    if (match == anchors.end()) anchors.push_back(term->anchor);
    return base;
  }
};

// The cardinality lemma applies to a rank-one threshold and prefix tie break.
// Each iteration consumes a whole score class using max and records the count
// before it. The final scan takes exactly the remaining quota from that class.
namespace predicate_proof {
Value unsplat(Value value) {
  auto splat = value ? value.getDefiningOp<tt::SplatOp>() : tt::SplatOp();
  return splat ? splat.getSrc() : Value();
}

bool negativeInfinity(Value value) {
  if (auto scalar = unsplat(value))
    value = scalar;
  Attribute attr;
  if (!value || !matchPattern(value, m_Constant(&attr)))
    return false;
  auto isSentinel = [](const APFloat &number) {
    return number.isInfinity() && number.isNegative();
  };
  if (auto scalar = dyn_cast<FloatAttr>(attr))
    return isSentinel(scalar.getValue());
  auto dense = dyn_cast<DenseFPElementsAttr>(attr);
  return dense && dense.isSplat() && isSentinel(dense.getSplatValue<APFloat>());
}

arith::CmpFOp orderedCompare(Value value, arith::CmpFPredicate predicate) {
  auto cmp = value ? value.getDefiningOp<arith::CmpFOp>() : arith::CmpFOp();
  return cmp && cmp.getPredicate() == predicate &&
                 cmp.getFastmath() == arith::FastMathFlags::none
             ? cmp : arith::CmpFOp();
}

// A conjunction containing an ordered self comparison excludes NaN anywhere
// the true arm can be selected.
bool requiresOrderedValue(Value mask, Value input, unsigned depth = 0) {
  if (depth == 6)
    return false;
  if (auto cmp = orderedCompare(mask, arith::CmpFPredicate::OEQ))
    return cmp.getLhs() == input && cmp.getRhs() == input;
  auto both = mask.getDefiningOp<arith::AndIOp>();
  return both && (requiresOrderedValue(both.getLhs(), input, depth + 1) ||
                  requiresOrderedValue(both.getRhs(), input, depth + 1));
}

template <typename Combiner, typename Collective>
Combiner binaryCollective(Collective collective) {
  if (!collective || collective.getNumOperands() != 1 ||
      collective.getNumResults() != 1 || collective.getAxis() != 0 ||
      !collective.getCombineOp().hasOneBlock())
    return {};
  auto &body = collective.getCombineOp().front();
  if (body.getNumArguments() != 2 || body.getOperations().size() != 2)
    return {};
  auto combine = dyn_cast<Combiner>(body.front());
  if (!combine || body.getTerminator()->getNumOperands() != 1 ||
      body.getTerminator()->getOperand(0) != combine.getResult() ||
      !llvm::is_contained(combine->getOperands(), body.getArgument(0)) ||
      !llvm::is_contained(combine->getOperands(), body.getArgument(1)))
    return {};
  return combine;
}

bool selectArms(Value value, Value condition, Value yes, Value no) {
  auto select = value.getDefiningOp<arith::SelectOp>();
  return select && select.getCondition() == condition &&
         select.getTrueValue() == yes && select.getFalseValue() == no;
}

std::optional<int64_t> integer(IndexEvaluator &evaluator, Value value) {
  if (auto number = evaluator.integer(value, {}); number && number->getBitWidth() <= 64)
    return number->getSExtValue();
  return {};
}

std::optional<unsigned> proveRankSelection(Value mask, unsigned extent,
                                           IndexEvaluator &evaluator) {
  // The original tensor must participate in full. Remove conjunctions only
  // when one side is true at every logical coordinate for the bound input.
  auto everywhere = [&](Value value) {
    for (unsigned i = 0; i < extent; ++i) {
      auto bit = evaluator.integer(value, {i});
      if (!bit || !bit->isOne())
        return false;
    }
    return true;
  };
  while (auto both = mask.getDefiningOp<arith::AndIOp>()) {
    if (everywhere(both.getRhs()))
      mask = both.getLhs();
    else if (everywhere(both.getLhs()))
      mask = both.getRhs();
    else
      break;
  }
  auto joined = mask.getDefiningOp<arith::OrIOp>();
  if (!joined)
    return {};
  auto above = orderedCompare(joined.getLhs(), arith::CmpFPredicate::OGT);
  auto ties = joined.getRhs().getDefiningOp<arith::AndIOp>();
  if (!above || !ties)
    return {};
  auto equal = orderedCompare(ties.getLhs(), arith::CmpFPredicate::OEQ);
  auto within = ties.getRhs().getDefiningOp<arith::CmpIOp>();
  if (!equal || !within || within.getPredicate() != arith::CmpIPredicate::slt ||
      above.getLhs() != equal.getLhs() || above.getRhs() != equal.getRhs())
    return {};
  Value scores = above.getLhs();
  auto sanitized = scores.getDefiningOp<arith::SelectOp>();
  if (!sanitized || !negativeInfinity(sanitized.getFalseValue()) ||
      !requiresOrderedValue(sanitized.getCondition(), sanitized.getTrueValue()))
    return {};
  auto prefix = within.getLhs().getDefiningOp<arith::SubIOp>();
  auto quotaValue = unsplat(within.getRhs());
  auto quota = quotaValue ? quotaValue.getDefiningOp<arith::SubIOp>() : arith::SubIOp();
  if (!prefix || !quota || !quota.getType().isInteger(32) ||
      !getElementTypeOrSelf(prefix.getType()).isInteger(32))
    return {};
  auto bits = prefix.getRhs().getDefiningOp<arith::ExtUIOp>();
  auto scan = prefix.getLhs().getDefiningOp<tt::ScanOp>();
  if (!bits || bits.getIn() != equal.getResult() ||
      !binaryCollective<arith::AddIOp>(scan) || scan.getReverse() ||
      scan.getOperand(0) != bits.getResult())
    return {};
  auto threshold = unsplat(above.getRhs());
  auto thresholdResult = threshold ? dyn_cast<OpResult>(threshold) : OpResult();
  auto beforeResult = dyn_cast<OpResult>(quota.getRhs());
  auto loop = threshold ? threshold.getDefiningOp<scf::ForOp>() : scf::ForOp();
  if (!loop || !beforeResult || beforeResult.getOwner() != loop.getOperation() ||
      loop.getNumResults() != 4 || thresholdResult.getResultNumber() != 3 ||
      beforeResult.getResultNumber() != 2 || loop.getInitArgs()[0] != scores ||
      integer(evaluator, loop.getInitArgs()[1]) != 0 ||
      integer(evaluator, loop.getLowerBound()) != 0 ||
      integer(evaluator, loop.getStep()) != 1)
    return {};
  auto target = integer(evaluator, quota.getLhs());
  auto tripCount = integer(evaluator, loop.getUpperBound());
  if (!target || *target <= 0 || *target > extent || !tripCount ||
      *tripCount < *target || *tripCount > 256)
    return {};

  auto args = loop.getRegionIterArgs();
  auto yields = loop.getBody()->getTerminator()->getOperands();
  auto next = yields[1].getDefiningOp<arith::SelectOp>();
  if (!next || next.getFalseValue() != args[1])
    return {};
  auto compare = next.getCondition().getDefiningOp<arith::CmpIOp>();
  auto add = next.getTrueValue().getDefiningOp<arith::AddIOp>();
  if (!compare || compare.getPredicate() != arith::CmpIPredicate::slt ||
      compare.getLhs() != args[1] || compare.getRhs() != quota.getLhs() ||
      !add || add.getLhs() != args[1] ||
      !selectArms(yields[2], compare, args[1], args[2]))
    return {};
  auto population = add.getRhs().getDefiningOp<tt::ReduceOp>();
  auto pending = yields[0].getDefiningOp<arith::SelectOp>();
  if (!binaryCollective<arith::AddIOp>(population) || !pending ||
      pending.getFalseValue() != args[0] || !negativeInfinity(pending.getTrueValue()))
    return {};
  auto selected = pending.getCondition().getDefiningOp<arith::AndIOp>();
  auto asInteger = population.getOperand(0).getDefiningOp<arith::ExtUIOp>();
  if (!selected || unsplat(selected.getLhs()) != compare.getResult() ||
      !asInteger || asInteger.getIn() != selected.getResult())
    return {};
  auto match = orderedCompare(selected.getRhs(), arith::CmpFPredicate::OEQ);
  if (!match || match.getLhs() != args[0])
    return {};
  auto maxValue = unsplat(match.getRhs());
  auto reduce = maxValue ? maxValue.getDefiningOp<tt::ReduceOp>() : tt::ReduceOp();
  auto maximum = binaryCollective<arith::MaxNumFOp>(reduce);
  if (!maximum || maximum.getFastmath() != arith::FastMathFlags::none ||
      reduce.getOperand(0) != args[0] ||
      !selectArms(yields[3], compare, maxValue, args[3]))
    return {};

  // Every productive iteration before the cutoff removes at least one new
  // coordinate. A final -infinity cutoff can count removed coordinates again
  // and still stops the loop. Its quota uses only the saved count BEFORE it.
  return unsigned(*target);
}

bool hasInactiveCoordinate(Value mask, unsigned extent, IndexEvaluator &evaluator) {
  Value source;
  llvm::DenseSet<int64_t> seen;
  bool hasCommonSource = true;
  for (unsigned coordinate = 0; coordinate < extent; ++coordinate) {
    unsigned remaining = 64;
    auto slot = evaluator.predicateSlot(mask, {coordinate}, remaining);
    if (!slot.possible)
      return true;
    if (!slot.source || slot.coordinate.size() != 1 ||
        (source && source != slot.source)) {
      hasCommonSource = false;
      continue;
    }
    source = slot.source;
    seen.insert(slot.coordinate.front());
  }
  if (!hasCommonSource || !source)
    return false;
  auto type = dyn_cast<RankedTensorType>(source.getType());
  if (!type || type.getRank() != 1 || !type.hasStaticShape() ||
      type.getDimSize(0) > 64 || seen.size() != size_t(type.getDimSize(0)))
    return false;
  for (int64_t i = 0; i < type.getDimSize(0); ++i)
    if (!seen.contains(i))
      return false;
  auto active = proveRankSelection(source, seen.size(), evaluator);
  return active && *active < seen.size();
}

bool alwaysFindsIndex(Value mask, IndexEvaluator &evaluator) {
  auto bound = mask.getDefiningOp<arith::CmpIOp>();
  if (!bound || bound.getPredicate() != arith::CmpIPredicate::slt)
    return false;
  auto minimum = bound.getLhs().getDefiningOp<tt::ReduceOp>();
  if (!binaryCollective<arith::MinSIOp>(minimum))
    return false;
  auto candidates = minimum.getOperand(0).getDefiningOp<arith::SelectOp>();
  if (!candidates)
    return false;
  auto match = orderedCompare(candidates.getCondition(), arith::CmpFPredicate::OEQ);
  if (!match)
    return false;
  Value scores = match.getLhs();
  auto type = dyn_cast<RankedTensorType>(scores.getType());
  if (!type || type.getRank() != 1 || !type.hasStaticShape() ||
      type.getDimSize(0) <= 0 || type.getDimSize(0) > 256)
    return false;
  auto maxValue = unsplat(match.getRhs());
  auto reduce = maxValue ? maxValue.getDefiningOp<tt::ReduceOp>() : tt::ReduceOp();
  auto maximum = binaryCollective<arith::MaxNumFOp>(reduce);
  if (!maximum || maximum.getFastmath() != arith::FastMathFlags::none ||
      reduce.getOperand(0) != scores)
    return false;
  auto limit = integer(evaluator, bound.getRhs());
  if (!limit)
    return false;
  unsigned extent = type.getDimSize(0);
  for (unsigned i = 0; i < extent; ++i) {
    auto index = evaluator.integer(candidates.getTrueValue(), {i});
    if (!index || index->getBitWidth() > 64 || index->getSExtValue() >= *limit)
      return false;
  }

  // A masked -infinity fill supplies an ordered coordinate. Replacing any
  // coordinates with the same sentinel preserves that witness across a loop.
  if (auto argument = dyn_cast<BlockArgument>(scores)) {
    auto loop = dyn_cast<scf::ForOp>(argument.getOwner()->getParentOp());
    if (!loop || argument.getOwner() != loop.getBody() || !argument.getArgNumber())
      return false;
    unsigned carry = argument.getArgNumber() - 1;
    auto update = loop.getBody()->getTerminator()->getOperand(carry)
                      .getDefiningOp<arith::SelectOp>();
    if (!update || update.getFalseValue() != scores ||
        !negativeInfinity(update.getTrueValue()))
      return false;
    scores = loop.getInitArgs()[carry];
  }
  auto initial = scores.getDefiningOp<arith::SelectOp>();
  return initial && negativeInfinity(initial.getFalseValue()) &&
         hasInactiveCoordinate(initial.getCondition(), extent, evaluator);
}
} // namespace predicate_proof

// Track a coefficient per PID, an interval for the remaining terms, and the
// alignment of any non-affine term that is common to all lanes in one CTA.
// Bounds still have to exclude overflow for the full expression.
class GridGeometryProof {
public:
  enum class Mode { Translation, PeriodicTranslation, IntegerBounds };

private:
  static constexpr unsigned noUniformShift = 64;
  struct Form {
    std::array<int64_t,3> pid{0,0,0};
    int64_t lo=0, hi=0;
    bool symbolicTranslation = false;
    unsigned uniformShiftZeroBits = noUniformShift;
    bool independent() const {
      return uniformShiftZeroBits == noUniformShift && pid == std::array<int64_t, 3>{0, 0, 0};
    }
    bool constant() const { return independent() && lo==hi; }
  };
  const LayoutExecutionContext &context;
  llvm::ArrayRef<int64_t> grid;
  unsigned xPeriod, xPhase;
  Mode mode;
  llvm::DenseMap<Value,std::optional<Form>> memo;
  using Wide=__int128;
  std::pair<Wide,Wide> bounds(const Form &f) const {
    Wide lo=f.lo,hi=f.hi;
    for (unsigned i=0;i<3;++i) {
      Wide extent=Wide(f.pid[i])*(grid[i]-1);
      lo+=std::min(Wide(0),extent);hi+=std::max(Wide(0),extent);
    }
    return {lo,hi};
  }
  std::optional<Form> checked(Value value,Form f) {
    auto t=getElementTypeOrSelf(value.getType());
    unsigned width=t.isIndex()?64:isa<IntegerType>(t)?cast<IntegerType>(t).getWidth():0;
    if (!width || width>64) return {};
    auto [lo,hi]=bounds(f);
    Wide limit=Wide(1)<<(width-1);
    // i1 is used for booleans, rather than a signed arithmetic domain.
    if (width==1 ? (lo<0 || hi>1) : (lo < -limit || hi>=limit)) return {};
    return f;
  }
  std::optional<Form> combine(Value value,const Form &a,const Form &b,int sign) {
    Form f;
    for (unsigned i=0;i<3;++i) {
      Wide coefficient=Wide(a.pid[i])+sign*Wide(b.pid[i]);
      if (coefficient<INT64_MIN || coefficient>INT64_MAX) return {};
      f.pid[i]=int64_t(coefficient);
    }
    Wide lo=Wide(a.lo)+(sign>0?Wide(b.lo):-Wide(b.hi));
    Wide hi=Wide(a.hi)+(sign>0?Wide(b.hi):-Wide(b.lo));
    if (lo<INT64_MIN || hi>INT64_MAX) return {};
    f.lo=int64_t(lo);f.hi=int64_t(hi);
    f.uniformShiftZeroBits = std::min(a.uniformShiftZeroBits, b.uniformShiftZeroBits);
    return checked(value,f);
  }
  std::optional<Form> multiply(Value value,Form f,int64_t c) {
    if (!c)
      return checked(value, Form{});
    for (auto &coefficient:f.pid) {
      Wide product=Wide(coefficient)*c;
      if (product<INT64_MIN || product>INT64_MAX) return {};
      coefficient=int64_t(product);
    }
    Wide a=Wide(f.lo)*c,b=Wide(f.hi)*c;
    if (std::min(a,b)<INT64_MIN || std::max(a,b)>INT64_MAX) return {};
    f.lo=int64_t(std::min(a,b));f.hi=int64_t(std::max(a,b));
    if (f.uniformShiftZeroBits != noUniformShift)
      f.uniformShiftZeroBits = std::min(63u, f.uniformShiftZeroBits +
          unsigned(llvm::countr_zero(uint64_t(c))));
    return checked(value,f);
  }
  std::optional<Form> divide(Value value, Form f, int64_t divisor, bool remainder) {
    auto [lower, upper] = bounds(f);
    if (!remainder && lower / divisor == upper / divisor) {
      // Signed truncating division by a positive number is monotonic. An
      // interval inside one quotient bucket is constant even when a PID
      // coefficient is not divisible by the divisor.
      int64_t quotient = int64_t(lower / divisor);
      return checked(value, Form{{0, 0, 0}, quotient, quotient});
    }
    if (mode == Mode::Translation)
      return {};
    if (mode == Mode::IntegerBounds) {
      if (!remainder)
        return checked(value, Form{{0, 0, 0}, int64_t(lower / divisor),
                                   int64_t(upper / divisor)});
      // Each signed remainder has the numerator's sign, unless it is zero.
      return checked(value, Form{{0, 0, 0}, lower < 0 ? 1 - divisor : 0,
                                 upper > 0 ? divisor - 1 : 0});
    }
    bool affine = f.uniformShiftZeroBits == noUniformShift && !(lower < 0 && upper > 0) &&
                  llvm::all_of(llvm::enumerate(f.pid), [&](auto entry) {
                    return grid[entry.index()] == 1 || entry.value() % divisor == 0;
                  });
    if (!affine) {
      if (!isa<IntegerType>(value.getType()))
        return {};
      // The scalar quotient or remainder may change at each CTA. It changes
      // all coordinates by the same amount when used as an address term.
      auto lo = remainder ? (lower < 0 ? 1 - divisor : 0) : int64_t(lower / divisor);
      auto hi = remainder ? (upper > 0 ? divisor - 1 : 0) : int64_t(upper / divisor);
      return checked(value, Form{{0, 0, 0}, lo, hi, false, 0});
    }
    for (auto [axis, coefficient] : llvm::enumerate(f.pid)) {
      coefficient = grid[axis] == 1 || remainder ? 0 : coefficient / divisor;
    }
    // Translate truncating division as floor on the nonnegative domain
    // or ceil on the nonpositive domain. The residual alone may have
    // the opposite sign, so using truncation on it would be unsound.
    auto rounded = [&](int64_t residual) {
      auto modulus = residual % divisor;
      auto quotient = residual / divisor;
      return lower >= 0 ? quotient - (modulus < 0) : quotient + (modulus > 0);
    };
    auto qlo = rounded(f.lo), qhi = rounded(f.hi);
    if (!remainder) {
      f.lo = qlo;
      f.hi = qhi;
    } else if (qlo == qhi) {
      f.lo = Wide(f.lo) - Wide(qlo) * divisor;
      f.hi = Wide(f.hi) - Wide(qhi) * divisor;
    } else {
      f.lo = lower >= 0 ? 0 : 1 - divisor;
      f.hi = lower >= 0 ? divisor - 1 : 0;
    }
    return checked(value, f);
  }
  std::optional<Form> inductionRange(scf::ForOp loop, unsigned depth) {
    if (depth > 64 || loop.getUnsignedCmp())
      return std::nullopt;
    auto lower = integer(loop.getLowerBound(), depth + 1);
    auto upper = integer(loop.getUpperBound(), depth + 1);
    auto step = integer(loop.getStep(), depth + 1);
    if (!lower || !upper || !step || !lower->constant() || !upper->constant() ||
        !step->constant() || step->lo <= 0 || lower->lo >= upper->lo)
      return std::nullopt;
    Wide last = Wide(lower->lo) +
        (Wide(upper->lo) - lower->lo - 1) / step->lo * step->lo;
    Wide next = last + step->lo;
    if (next > INT64_MAX ||
        !checked(loop.getInductionVar(), Form{{0, 0, 0}, int64_t(next), int64_t(next)}))
      return std::nullopt;
    return Form{{0, 0, 0}, lower->lo, int64_t(last)};
  }
  std::optional<Form> integerImpl(Value value,unsigned depth) {
    if (depth>64) return {};
    if (!isa<RankedTensorType>(value.getType()))
      if (auto known=context.integer(value)) {
        int64_t number = mode != Mode::Translation && known->getBitWidth() == 1
            ? known->getZExtValue() : known->getSExtValue();
        return checked(value, Form{{0,0,0}, number, number});
      }
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      auto loop = dyn_cast<scf::ForOp>(argument.getOwner()->getParentOp());
      return loop && loop.getInductionVar() == value
          ? inductionRange(loop, depth + 1) : std::nullopt;
    }
    auto *op=value.getDefiningOp();if (!op) return {};
    auto name=op->getName().getStringRef();
    if (auto pid=dyn_cast<tt::GetProgramIdOp>(op)) {
      unsigned axis = pid.getAxisAsInt();
      if (mode == Mode::IntegerBounds)
        return checked(value, Form{{0,0,0}, 0, grid[axis] - 1});
      Form f;
      f.pid[axis] = axis == 0 ? xPeriod : 1;
      if (axis == 0) f.lo = f.hi = xPhase;
      return checked(value,f);
    }
    if (auto constant=dyn_cast<arith::ConstantOp>(op)) {
      auto dense=dyn_cast<DenseIntElementsAttr>(constant.getValue());
      if (!dense || !dense.isSplat() || dense.getElementType().getIntOrFloatBitWidth()>64) return {};
      auto n=dense.getSplatValue<llvm::APInt>();
      int64_t number=n.getBitWidth()==1?n.getZExtValue():n.getSExtValue();
      return checked(value,Form{{0,0,0},number,number});
    }
    if (auto range=dyn_cast<tt::MakeRangeOp>(op))
      return checked(value,Form{{0,0,0},range.getStart(),range.getEnd()-1});
    if (name=="tt.splat" || name=="tt.broadcast" || name=="tt.expand_dims" || name=="tt.trans" || name=="ttg.convert_layout")
      return integer(op->getOperand(0),depth+1);
    if (mode != Mode::Translation) {
      if (auto select = dyn_cast<arith::SelectOp>(op)) {
        auto predicate = integer(select.getCondition(), depth+1);
        if (!predicate || !predicate->independent()) return {};
        if (predicate->constant())
          return integer(predicate->lo ? select.getTrueValue() : select.getFalseValue(), depth+1);
        auto a = integer(select.getTrueValue(), depth+1);
        auto b = integer(select.getFalseValue(), depth+1);
        if (!a || !b || a->pid != b->pid || a->uniformShiftZeroBits != noUniformShift ||
            b->uniformShiftZeroBits != noUniformShift) return {};
        a->lo = std::min(a->lo, b->lo);
        a->hi = std::max(a->hi, b->hi);
        return checked(value, *a);
      }
    }
    if (op->getNumOperands()==1) {
      auto a=integer(op->getOperand(0),depth+1);if (!a) return {};
      if (name=="arith.extui" || name=="arith.index_castui") {
        if (bounds(*a).first<0) return {};
        return checked(value,*a);
      }
      if (name=="arith.extsi" || name=="arith.index_cast" || name=="arith.trunci") return checked(value,*a);
      return {};
    }
    if (op->getNumOperands()!=2) return {};
    auto a=integer(op->getOperand(0),depth+1),b=integer(op->getOperand(1),depth+1);
    if (!a || !b) return {};
    if (name=="arith.addi" || name=="arith.subi") return combine(value,*a,*b,name=="arith.addi"?1:-1);
    if (name=="arith.muli") {
      if (a->constant()) return multiply(value,*b,a->lo);
      if (b->constant()) return multiply(value,*a,b->lo);
      return {};
    }
    if (name == "arith.remsi" && b->constant() && b->lo > 0) {
      auto [lower, upper] = bounds(*a);
      if (lower > -Wide(b->lo) && upper < b->lo)
        return checked(value, *a);
      return mode != Mode::Translation ? divide(value, *a, b->lo, true) : std::nullopt;
    }
    if (name == "arith.divsi" && b->constant() && b->lo > 0)
      return divide(value, *a, b->lo, false);
    if (auto cmp=dyn_cast<arith::CmpIOp>(op)) {
      // Matching coefficients cancel exactly, regardless of coordinate
      // correlation within the conservative residual intervals.
      bool independent=a->pid==b->pid && a->uniformShiftZeroBits==noUniformShift &&
                       b->uniformShiftZeroBits==noUniformShift;
      auto [al,ah]=bounds(*a);auto [bl,bh]=bounds(*b);
      std::optional<bool> answer;
      auto less=[&](bool equal) -> std::optional<bool> {
        if (equal?ah<=bl:ah<bl) return true;
        if (equal?al>bh:al>=bh) return false;
        return {};
      };
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::eq:
      case arith::CmpIPredicate::ne:
        if (ah<bl || bh<al) answer=cmp.getPredicate()==arith::CmpIPredicate::ne;
        else if (al==ah && bl==bh) answer=(al==bl)==(cmp.getPredicate()==arith::CmpIPredicate::eq);
        break;
      case arith::CmpIPredicate::ult: case arith::CmpIPredicate::ule:
      case arith::CmpIPredicate::ugt: case arith::CmpIPredicate::uge:
        if (al<0 || bl<0) return {};
        [[fallthrough]];
      default:
        switch (cmp.getPredicate()) {
        case arith::CmpIPredicate::slt:case arith::CmpIPredicate::ult:answer=less(false);break;
        case arith::CmpIPredicate::sle:case arith::CmpIPredicate::ule:answer=less(true);break;
        case arith::CmpIPredicate::sgt:case arith::CmpIPredicate::ugt:{auto v=less(true);if(v)answer=!*v;break;}
        case arith::CmpIPredicate::sge:case arith::CmpIPredicate::uge:{auto v=less(false);if(v)answer=!*v;break;}
        default:break;
        }
      }
      if (answer) return Form{{0,0,0},int64_t(*answer),int64_t(*answer)};
      if (independent) return Form{{0,0,0},0,1};
      return {};
    }
    if (a->independent() && b->independent()) {
      if (auto type = dyn_cast<IntegerType>(getElementTypeOrSelf(value.getType()));
          type && type.getWidth() <= 64) {
        auto width = type.getWidth();
        if (isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op))
          return Form{{0,0,0},width == 1 ? 0 : llvm::APInt::getSignedMinValue(width).getSExtValue(),
                              width == 1 ? 1 : llvm::APInt::getSignedMaxValue(width).getSExtValue()};
        if (width == 1)
          return {};
        if (isa<arith::MaxSIOp>(op))
          return checked(value, Form{{0,0,0},std::max(a->lo,b->lo),std::max(a->hi,b->hi)});
        if (isa<arith::MinSIOp>(op))
          return checked(value, Form{{0,0,0},std::min(a->lo,b->lo),std::min(a->hi,b->hi)});
        if (isa<arith::ShRSIOp>(op) && b->constant() && b->lo >= 0 && b->lo < width) {
          // Interval endpoints are signed, including negative values narrower
          // than 64 bits. Use signed construction before arithmetic shifting.
          auto lo = llvm::APInt(width, uint64_t(a->lo), true).ashr(b->lo).getSExtValue();
          auto hi = llvm::APInt(width, uint64_t(a->hi), true).ashr(b->lo).getSExtValue();
          return checked(value, Form{{0, 0, 0}, lo, hi});
        }
      }
    }
    return {};
  }
public:
  GridGeometryProof(const LayoutExecutionContext &c, llvm::ArrayRef<int64_t> g,
                    unsigned period, unsigned phase, Mode mode)
      : context(c), grid(g), xPeriod(period), xPhase(phase), mode(mode) {}
  std::optional<Form> integer(Value v,unsigned depth=0) {
    if (auto it=memo.find(v);it!=memo.end()) return it->second;
    auto result=integerImpl(v,depth);memo[v]=result;return result;
  }
  bool hasUniformInduction(scf::ForOp loop) {
    return inductionRange(loop, 0).has_value();
  }
  std::optional<std::pair<int64_t, int64_t>> signedBounds(Value value) {
    auto form = integer(value);
    if (!form)
      return std::nullopt;
    auto [lo, hi] = bounds(*form);
    return std::make_pair(int64_t(lo), int64_t(hi));
  }
  std::optional<Form> pointer(Value value, IndexEvaluator *anchored, unsigned bytes,
                              unsigned quantum, unsigned depth=0) {
    if (depth>64) return {};
    if (auto arg=dyn_cast<BlockArgument>(value)) {
      if (isa<tt::PointerType>(arg.getType()) && isa<tt::FuncOp>(arg.getOwner()->getParentOp())) return Form{};
      return {};
    }
    auto *op=value.getDefiningOp();if (!op) return {};
    auto name=op->getName().getStringRef();
    if (name=="tt.splat" || name=="tt.broadcast" || name=="tt.expand_dims" || name=="tt.trans" || name=="ttg.convert_layout")
      return pointer(op->getOperand(0),anchored,bytes,quantum,depth+1);
    if (name!="tt.addptr") return {};
    auto base=pointer(op->getOperand(0),anchored,bytes,quantum,depth+1);
    auto offset=integer(op->getOperand(1));
    if (base && !offset && anchored && !base->symbolicTranslation) {
      auto term = anchored->boundedAlignedIndex(op->getOperand(1), {}, 0);
      if (term && (__uint128_t(term->scale) * bytes) % quantum == 0)
        offset = Form{{0, 0, 0}, term->extent->first, term->extent->second, true};
    }
    return addPointerOffset(base, offset);
  }
  std::optional<Form> addPointerOffset(const std::optional<Form> &base,
                                      const std::optional<Form> &offset) {
    if (!base || !offset) return {};
    // Pointer offsets are accumulated in signed 64-bit element units.
    Form f;
    for (unsigned i=0;i<3;++i) {
      Wide n=Wide(base->pid[i])+offset->pid[i];if(n<INT64_MIN || n>INT64_MAX)return {};f.pid[i]=int64_t(n);
    }
    Wide lo=Wide(base->lo)+offset->lo,hi=Wide(base->hi)+offset->hi;
    if(lo<INT64_MIN || hi>INT64_MAX)return {};f.lo=int64_t(lo);f.hi=int64_t(hi);
    f.symbolicTranslation = base->symbolicTranslation || offset->symbolicTranslation;
    f.uniformShiftZeroBits = std::min(base->uniformShiftZeroBits, offset->uniformShiftZeroBits);
    auto extent=bounds(f);if(extent.first<INT64_MIN || extent.second>INT64_MAX)return {};
    return f;
  }
  bool dependsOnScalarLoad(Value value, unsigned depth = 0) {
    if (depth > 64 || !isa<IntegerType>(value.getType()))
      return false;
    if (auto load = value.getDefiningOp<tt::LoadOp>())
      return !load.getMask() && !load.getIsVolatile();
    auto *op = value.getDefiningOp();
    return op && isa<arith::CmpIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp,
                     arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::MinSIOp,
                     arith::MaxSIOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op) &&
           llvm::any_of(op->getOperands(), [&](Value operand) {
             return dependsOnScalarLoad(operand, depth + 1);
           });
  }
  std::optional<Value> invariantGuard(Value mask, unsigned depth = 0) {
    if (depth > 64)
      return std::nullopt;
    if (auto known = integer(mask); known && known->independent())
      return Value{};
    auto *op = mask.getDefiningOp();
    if (!op)
      return std::nullopt;
    if (mask.getType().isInteger(1) &&
        isa<arith::CmpIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op) &&
        dependsOnScalarLoad(mask))
      return mask;
    if (isa<tt::SplatOp, tt::BroadcastOp, tt::ExpandDimsOp, ttg::ConvertLayoutOp>(op))
      return invariantGuard(op->getOperand(0), depth + 1);
    if (auto andOp = dyn_cast<arith::AndIOp>(op)) {
      auto a = invariantGuard(andOp.getLhs(), depth + 1);
      auto b = invariantGuard(andOp.getRhs(), depth + 1);
      if (a && b && (!*a || !*b || *a == *b))
        return *a ? *a : *b;
    }
    return std::nullopt;
  }
private:
  struct BufferOffsetForm {
    Value origin;
    Form displacement;
  };
  std::optional<BufferOffsetForm> uniformBufferOffset(Value value, unsigned depth = 0) {
    auto type = dyn_cast<IntegerType>(getElementTypeOrSelf(value.getType()));
    if (!type || (type.getWidth() != 32 && type.getWidth() != 64) || depth > 64)
      return std::nullopt;
    if (auto form = integer(value))
      return BufferOffsetForm{{}, *form};
    auto *op = value.getDefiningOp();
    if (isa_and_nonnull<tt::SplatOp, tt::BroadcastOp, tt::ExpandDimsOp, ttg::ConvertLayoutOp>(op))
      return uniformBufferOffset(op->getOperand(0), depth + 1);
    if (auto trunc = dyn_cast_or_null<arith::TruncIOp>(op)) {
      auto input = uniformBufferOffset(trunc.getIn(), depth + 1);
      if (input && checked(value, input->displacement))
        return input;
    }
    if (auto add = dyn_cast_or_null<arith::AddIOp>(op)) {
      auto a = uniformBufferOffset(add.getLhs(), depth + 1);
      auto b = uniformBufferOffset(add.getRhs(), depth + 1);
      if (a && b && !(a->origin && b->origin))
        if (auto displacement = combine(value, a->displacement, b->displacement, 1))
          return BufferOffsetForm{a->origin ? a->origin : b->origin, *displacement};
    }
    if (isa<IntegerType>(value.getType()))
      return BufferOffsetForm{value, Form{}};
    return std::nullopt;
  }
public:
  bool access(Value ptr,Value mask,unsigned bytes,unsigned quantum,
              IndexEvaluator *anchored = nullptr, Value bufferOffsets = {},
              IndexEvaluator *indirectBuffer = nullptr, bool assumeValidRange = false,
              bool requireInvariantAddress = false, EarlyAffineBufferRead *affine = nullptr,
              std::optional<int64_t> allocationBytes = {}) {
    auto address = pointer(ptr, anchored, bytes, quantum);
    if (bufferOffsets) {
      auto offset = integer(bufferOffsets);
      if (!offset && indirectBuffer) {
        if (auto relative = uniformBufferOffset(bufferOffsets); relative && relative->origin) {
          auto zeros = std::min(31u, indirectBuffer->scalarZeroBits(relative->origin));
          auto [first, last] = bounds(relative->displacement);
          const bool inRange = assumeValidRange || translatedRangeFitsDescriptor(
              indirectBuffer->scalarSignedExtent(relative->origin), first, last, bytes);
          if (((uint64_t{1} << zeros) * bytes) % quantum == 0 && inRange) {
            offset = relative->displacement;
            offset->symbolicTranslation = true;
          }
        }
      }
      if (!offset)
        return false;
      auto [first, last] = bounds(*offset);
      if (first < 0 || last * bytes > INT32_MAX - int64_t(bytes))
        return false;
      address = addPointerOffset(address, offset);
    }
    if (!address) return false;
    if (requireInvariantAddress && (!address->independent() || address->symbolicTranslation))
      return false;
    auto [lo,hi]=bounds(*address);
    if (lo*bytes<INT64_MIN || hi*bytes>INT64_MAX-int64_t(bytes)) return false;
    for (unsigned i=0;i<3;++i)
      if (grid[i]>1 && (Wide(address->pid[i])*bytes)%quantum) return false;
    if (address->uniformShiftZeroBits != noUniformShift &&
        ((Wide(1) << address->uniformShiftZeroBits) * bytes) % quantum)
      return false;
    if (mask) {
      if (anchored)
        return invariantGuard(mask).has_value();
      auto known=integer(mask);if(!known || !known->independent())return false;
    }
    if (affine) {
      if (address->symbolicTranslation || address->uniformShiftZeroBits != noUniformShift ||
          !allocationBytes || lo < 0 || (hi + 1) * bytes > *allocationBytes)
        return false;
      for (unsigned i = 0; i < 3; ++i) {
        Wide stride = grid[i] > 1 ? Wide(address->pid[i]) * bytes : 0;
        if (stride < INT64_MIN || stride > INT64_MAX)
          return false;
        affine->byteStride[i] = int64_t(stride);
      }
      affine->firstByte = address->lo * bytes;
      affine->endByte = (address->hi + 1) * bytes;
    }
    return true;
  }
};

// A literal scalar i1 true lowers to the same LLVM predicate as an
// absent mask. The masked store's redundant-thread predicate is preserved:
// its additional AND with true folds away before the final LLVM store.
// Restrict this compatibility rule to the calibrated gfx936 scalar path.
bool literalTrueScalarMemoryMask(Operation *op, tt::PointerType pointer,
                                 Value mask, Type type) {
  if (!mask || !mask.getType().isInteger(1) || pointer.getPointeeType() != type)
    return false;
  if (auto load = dyn_cast<tt::LoadOp>(op)) {
    if (!load.getBoundaryCheck().empty() || load.getPadding())
      return false;
  } else if (auto store = dyn_cast<tt::StoreOp>(op)) {
    if (!store.getBoundaryCheck().empty())
      return false;
  } else {
    return false;
  }
  auto constant = mask.getDefiningOp<arith::ConstantOp>();
  auto value = constant ? dyn_cast<IntegerAttr>(constant.getValue()) : IntegerAttr();
  if (!value || !value.getValue().isOne())
    return false;
  auto module = op->getParentOfType<ModuleOp>();
  if (!module)
    return false;
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  auto ctas = module->getAttrOfType<IntegerAttr>("ttg.num-ctas");
  auto lanes = module->getAttrOfType<IntegerAttr>("ttg.threads-per-warp");
  return target && target.getValue() == "hip:gfx936" &&
         ctas && ctas.getInt() == 1 && lanes && lanes.getInt() == 64;
}

StringRef scalarMemorySignature(Operation *op, Value ptr, Value mask,
                                Type type, bool literalTrueScalarMask = false) {
  auto pointer = dyn_cast<tt::PointerType>(ptr.getType());
  if (!pointer || pointer.getAddressSpace() != 1)
    return {};
  if (auto load = dyn_cast<tt::LoadOp>(op)) {
    if (load.getIsVolatile() || load.getCache() != tt::CacheModifier::NONE ||
        load.getEvict() != tt::EvictionPolicy::NORMAL)
      return {};
    if (type.isBF16()) {
      if (!mask)
        return "load_bf16";
      if (!load.getOther() || load.getOther().getDefiningOp<arith::ConstantOp>())
        return "load_bf16_masked";
    }
    // Keep the old masked I32/BF16 keys and prices. Only formerly
    // unsupported literal-true I64/F32 loads reuse their unmasked keys.
    if (literalTrueScalarMask && literalTrueScalarMemoryMask(op, pointer, mask, type)) {
      auto other = load.getOther();
      if (type.isInteger(64) && (!other || matchPattern(other, m_Zero())))
        return "load_i64";
      if (type.isF32() && (!other || matchPattern(other, m_AnyZeroFloat())))
        return "load_f32";
    }
    if (load.getOther() && !matchPattern(load.getOther(), m_Zero()))
      return {};
    if (type.isInteger(32))
      return mask ? "load_i32_masked" : "load_i32";
    if (type.isInteger(64) && !mask)
      return "load_i64";
    if (type.isF32() && !mask)
      return "load_f32";
  } else if (auto store = dyn_cast<tt::StoreOp>(op)) {
    if ((!mask || (literalTrueScalarMask && literalTrueScalarMemoryMask(op, pointer, mask, type))) &&
        store.getCache() == tt::CacheModifier::NONE &&
        store.getEvict() == tt::EvictionPolicy::NORMAL) {
      if (type.isF32())
        return "store_f32";
      if (type.isBF16())
        return "store_bf16";
      if (type.isInteger(32))
        return "store_i32";
    }
  }
  return {};
}

bool canAnalyzeSymbolicLoad(tt::LoadOp load) {
  return load && !load.getIsVolatile() &&
         load.getCache() == tt::CacheModifier::NONE &&
         load.getEvict() == tt::EvictionPolicy::NORMAL;
}

// Per-coordinate analysis represents these scalar values by their entire
// integer domain. PID dependence upstream of the abstracted SSA value cannot
// alter the resulting geometry. Read/threshold relations are not assumed.
bool independentOfProgramId(Value value, llvm::DenseMap<Value, bool> &memo,
                            unsigned depth = 0) {
  if (!value)
    return true;
  if (depth > 64)
    return false;
  if (auto found = memo.find(value); found != memo.end())
    return found->second;
  if (auto arg = dyn_cast<BlockArgument>(value))
    return isa<tt::FuncOp>(arg.getOwner()->getParentOp());
  auto *op = value.getDefiningOp();
  if (isa<IntegerType>(value.getType())) {
    if (auto load = dyn_cast<tt::LoadOp>(op))
      return !load.getMask() && !load.getIsVolatile();
    if (isa<tt::ReduceOp>(op))
      return true;
  }
  bool independent = !isa<tt::GetProgramIdOp>(op) && op->getNumRegions() == 0 &&
                     isMemoryEffectFree(op) &&
                     llvm::all_of(op->getOperands(), [&](Value operand) {
                       return independentOfProgramId(operand, memo, depth + 1);
                     });
  memo.try_emplace(value, independent);
  return independent;
}
}

static bool proveGridMemoryClass(mlir::ModuleOp module,
    const LayoutExecutionContext &context,llvm::ArrayRef<int64_t> grid,
    unsigned segmentBytes,unsigned maxLaneAccessBytes,bool scalarMemory,
    unsigned period,unsigned phase,bool proveDivision, UniformLoadGuard guard,
    const llvm::DenseSet<Operation *> *executed, bool validUniformBufferTranslation) {
  if(grid.size()!=3 || !segmentBytes || !maxLaneAccessBytes)return false;
  std::array<int64_t,3> classGrid{(grid[0] - 1 - phase) / period + 1, grid[1], grid[2]};
  auto mode = proveDivision ? GridGeometryProof::Mode::PeriodicTranslation
                            : GridGeometryProof::Mode::Translation;
  GridGeometryProof proof(context,classGrid,period,phase,mode);bool valid=true;
  EarlyLayoutScenario noPid;
  IndexEvaluator bounded(context, noPid, true, true);
  module.walk([&](Operation *op) {
    if (!valid || (executed && !executed->contains(op))) return;
    auto memory = tt::HCU::describeMemoryAccess(op);
    if (!memory) return;
    if (memory->offsets)
      bounded.setRangeUse(op);
    Value ptr = memory->pointer, mask = memory->mask, payload = memory->payload;
    for (auto *parent = op->getParentOp(); parent && !isa<tt::FuncOp>(parent);
         parent = parent->getParentOp()) {
      if (auto loop = dyn_cast<scf::ForOp>(parent))
        valid &= proof.hasUniformInduction(loop);
      else
        valid &= isa<ModuleOp>(parent);
    }
    if (!valid)
      return;
    auto type=dyn_cast<RankedTensorType>(payload.getType());
    if (!type && scalarMemory &&
        !scalarMemorySignature(op, ptr, mask, payload.getType()).empty()) {
      unsigned bytes = payload.getType().getIntOrFloatBitWidth() / 8;
      // A naturally aligned scalar fits into one segment regardless of the
      // segment's base. Prove natural alignment is invariant across CTA IDs.
      valid &= bytes <= segmentBytes && proof.access(ptr, mask, bytes, bytes);
      return;
    }
    if(!type || !type.getElementType().isIntOrFloat()){valid=false;return;}
    unsigned bytes=(type.getElementType().getIntOrFloatBitWidth()+7)/8;
    auto *anchored = guard != UniformLoadGuard::Unknown &&
                     canAnalyzeSymbolicLoad(dyn_cast<tt::LoadOp>(op)) ? &bounded : nullptr;
    auto *indirectBuffer = memory->offsets ? &bounded : nullptr;
    if (proof.access(ptr, mask, bytes, std::lcm(segmentBytes, maxLaneAccessBytes),
                     anchored, memory->offsets, indirectBuffer, validUniformBufferTranslation ||
                         sourceAllocationFitsDescriptor(op, ptr, context)))
      return;
    // Only reuse an unresolved symbolic load when its entire geometric
    // expression is CTA-invariant after abstracting scalar inputs. The
    // representative CTA still has to pass the exact per-coordinate checks.
    llvm::DenseMap<Value, bool> independent;
    valid &= anchored && includesSignedPrefix(guard) &&
             independentOfProgramId(ptr, independent) &&
             independentOfProgramId(mask, independent);
  });
  return valid;
}

bool proveEarlyGridMemoryGeometry(mlir::ModuleOp module,
    const LayoutExecutionContext &context,llvm::ArrayRef<int64_t> grid,
    unsigned segmentBytes,unsigned maxLaneAccessBytes,bool scalarMemory,
    const llvm::DenseSet<Operation *> *executed, bool validUniformBufferTranslation) {
  return proveGridMemoryClass(module,context,grid,segmentBytes,maxLaneAccessBytes,
                              scalarMemory,1,0,false,UniformLoadGuard::Unknown,executed,
                              validUniformBufferTranslation);
}

bool proveEarlyAffineBufferStore(mlir::Operation *op, const LayoutExecutionContext &context) {
  auto store = dyn_cast<tt::hcugpu::BufferStoreOp>(op);
  auto memory = store ? tt::HCU::describeMemoryAccess(op) : std::nullopt;
  auto grid = context.launchGrid();
  if (!memory || memory->mask || grid.size() != 3 ||
      llvm::any_of(grid, [](int64_t extent) { return extent <= 0; }))
    return false;
  auto type = dyn_cast<RankedTensorType>(memory->payload.getType());
  if (!type || !type.getElementType().isIntOrFloat())
    return false;
  unsigned bytes = (type.getElementType().getIntOrFloatBitWidth() + 7) / 8;
  GridGeometryProof proof(context, grid, 1, 0, GridGeometryProof::Mode::Translation);
  // No indirect or periodic fallback is allowed. Every PID-dependent term
  // must have coefficients independent of the bounded induction variables.
  return proof.access(memory->pointer, {}, bytes, bytes, nullptr, memory->offsets);
}

namespace {
BlockArgument memoryAllocationRoot(Value base) {
  // Scalar and ordinary tensor stores may keep pointer arithmetic in TTGIR.
  while (auto *op = base.getDefiningOp()) {
    if (!isa<tt::AddPtrOp, tt::SplatOp, tt::BroadcastOp, tt::ExpandDimsOp,
             tt::TransOp, ttg::ConvertLayoutOp>(op))
      return {};
    base = op->getOperand(0);
  }
  auto arg = dyn_cast<BlockArgument>(base);
  auto function = arg ? dyn_cast_or_null<tt::FuncOp>(arg.getOwner()->getParentOp()) : tt::FuncOp{};
  if (function && arg.getOwner() == &function.getBody().front() && isa<tt::PointerType>(arg.getType()))
    return arg;
  return {};
}

std::optional<llvm::SmallDenseSet<unsigned, 4>> findWrittenAllocations(
    mlir::ModuleOp module, const llvm::DenseSet<mlir::Operation *> *executed) {
  llvm::SmallDenseSet<unsigned, 4> outputs;
  auto result = module.walk([&](Operation *op) -> WalkResult {
    if (executed && !executed->contains(op))
      return WalkResult::advance();
    auto memory = tt::HCU::describeMemoryAccess(op);
    if (memory && memory->store) {
      auto root = memoryAllocationRoot(memory->pointer);
      if (!root)
        return WalkResult::interrupt();
      outputs.insert(root.getArgNumber());
    } else if (!memory && !op->getNumRegions() && !op->hasTrait<OpTrait::IsTerminator>() &&
               !isMemoryEffectFree(op)) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return std::nullopt;
  return outputs;
}
} // namespace

llvm::DenseMap<mlir::Operation *, EarlyAffineBufferRead> proveEarlyAffineBufferReads(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    unsigned segmentBytes, const llvm::DenseSet<mlir::Operation *> *executed,
    EarlyAffineReadScope scope) {
  llvm::DenseMap<Operation *, EarlyAffineBufferRead> reads;
  auto grid = context.launchGrid();
  if (grid.size() != 3 || !segmentBytes)
    return reads;
  auto outputs = findWrittenAllocations(module, executed);
  if (!outputs && scope == EarlyAffineReadScope::IsolatedService)
    return reads;
  GridGeometryProof proof(context, grid, 1, 0, GridGeometryProof::Mode::Translation);
  module.walk([&](tt::hcugpu::BufferLoadOp load) {
    if ((executed && !executed->contains(load)) || load.getCache() != tt::CacheModifier::NONE)
      return;
    auto memory = tt::HCU::describeMemoryAccess(load);
    auto root = memoryAllocationRoot(memory->pointer);
    auto type = dyn_cast<RankedTensorType>(memory->payload.getType());
    if (!root || !type || !type.getElementType().isIntOrFloat())
      return;
    unsigned argument = root.getArgNumber();
    const bool writeIsolation = outputs && llvm::all_of(*outputs, [&](unsigned out) {
      return context.disjointStorage(argument, out);
    });
    if (!writeIsolation && scope == EarlyAffineReadScope::IsolatedService)
      return;
    EarlyAffineBufferRead span{argument, {}, 0, 0, writeIsolation};
    unsigned bytes = (type.getElementType().getIntOrFloatBitWidth() + 7) / 8;
    if (proof.access(memory->pointer, memory->mask, bytes, segmentBytes, nullptr,
                     memory->offsets, nullptr, false, false, &span, context.baseAllocationBytes(root)))
      reads.try_emplace(load, span);
  });
  return reads;
}

llvm::DenseSet<mlir::Operation *> proveEarlyInvariantGridBufferReads(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid, unsigned segmentBytes,
    const llvm::DenseSet<mlir::Operation *> &executed) {
  llvm::DenseSet<Operation *> invariant;
  if (context.launchGrid() != grid || grid.size() != 3 || !segmentBytes)
    return invariant;
  auto outputs = findWrittenAllocations(module, &executed);
  if (!outputs)
    return invariant;
  GridGeometryProof proof(context, grid, 1, 0, GridGeometryProof::Mode::Translation);
  module.walk([&](tt::hcugpu::BufferLoadOp load) {
    if (!executed.contains(load) || load.getCache() != tt::CacheModifier::NONE)
      return;
    auto memory = tt::HCU::describeMemoryAccess(load);
    auto base = memoryAllocationRoot(memory->pointer);
    auto type = dyn_cast<RankedTensorType>(memory->payload.getType());
    if (!base || !type || !type.getElementType().isIntOrFloat() ||
        llvm::any_of(*outputs, [&](unsigned out) { return !context.disjointStorage(base.getArgNumber(), out); }))
      return;
    unsigned bytes = (type.getElementType().getIntOrFloatBitWidth() + 7) / 8;
    if (proof.access(memory->pointer, memory->mask, bytes, segmentBytes,
                     nullptr, memory->offsets, nullptr, false, true))
      invariant.insert(load);
  });
  return invariant;
}

EarlyCFGProof proveEarlyUniformCFGEdges(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    std::optional<bool> scalarLoadNonnegative) {
  EarlyCFGProof result;
  auto grid = context.launchGrid();
  if (grid.empty() || llvm::any_of(grid, [](int64_t extent) { return extent <= 0; }))
    return result;
  GridGeometryProof proof(context, grid, 1, 0, GridGeometryProof::Mode::IntegerBounds);
  Operation *assumedBranch = nullptr;
  Block *assumedTarget = nullptr;
  bool multipleAssumedBranches = false;
  for (auto function : module.getOps<tt::FuncOp>()) {
    llvm::DenseMap<Block *, unsigned> order;
    for (Block &block : function.getBody())
      order[&block] = order.size();
    for (Block &block : function.getBody()) {
      auto supportedSuccessor = [&](Block *target) {
        return target && target->getNumArguments() == 0 &&
               order.contains(target) && order.lookup(target) > order.lookup(&block);
      };
      auto *edge = block.getTerminator();
      if (!edge)
        continue;
      Block *target = nullptr;
      if (auto branch = dyn_cast<cf::BranchOp>(edge)) {
        if (edge->getNumOperands() == 0)
          target = branch.getDest();
      } else if (auto branch = dyn_cast<cf::CondBranchOp>(edge)) {
        if (edge->getNumOperands() != 1)
          continue;
        auto interval = proof.signedBounds(branch.getCondition());
        if (interval && interval->first == interval->second) {
          target = interval->first ? branch.getTrueDest() : branch.getFalseDest();
        } else if (scalarLoadNonnegative.has_value() &&
                   supportedSuccessor(branch.getTrueDest()) &&
                   supportedSuccessor(branch.getFalseDest())) {
          auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
          if (!cmp)
            continue;
          auto lhs = cmp.getLhs(), rhs = cmp.getRhs();
          auto predicate = cmp.getPredicate();
          if (predicate == arith::CmpIPredicate::sgt ||
              predicate == arith::CmpIPredicate::sle)
            std::swap(lhs, rhs);
          else if (predicate != arith::CmpIPredicate::slt &&
                   predicate != arith::CmpIPredicate::sge)
            continue;
          auto load = lhs.getDefiningOp<tt::LoadOp>();
          auto type = dyn_cast<IntegerType>(lhs.getType());
          auto zero = rhs.getDefiningOp<arith::ConstantOp>();
          auto attr = zero ? dyn_cast<IntegerAttr>(zero.getValue()) : IntegerAttr{};
          if (!load || !type || type.getWidth() < 2 || load.getMask() ||
              load.getIsVolatile() || !attr || !attr.getValue().isZero())
            continue;
          bool trueMeansNonnegative = predicate == arith::CmpIPredicate::sge ||
                                      predicate == arith::CmpIPredicate::sle;
          multipleAssumedBranches |= assumedBranch != nullptr;
          assumedBranch = edge;
          assumedTarget = trueMeansNonnegative == *scalarLoadNonnegative
                              ? branch.getTrueDest() : branch.getFalseDest();
        }
      }
      if (supportedSuccessor(target))
        result.successors.try_emplace(edge, target);
    }
  }
  if (assumedBranch && !multipleAssumedBranches) {
    result.successors.try_emplace(assumedBranch, assumedTarget);
    result.scalarLoadBranch = assumedBranch;
  }
  return result;
}

llvm::DenseMap<mlir::Operation *, EarlyDivRemBounds> inferEarlyDivRemBounds(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid) {
  llvm::DenseMap<Operation *, EarlyDivRemBounds> result;
  if (grid.size() != 3 || llvm::any_of(grid, [](int64_t extent) { return extent <= 0; }))
    return result;
  GridGeometryProof proof(context, grid, 1, 0, GridGeometryProof::Mode::IntegerBounds);
  module.walk([&](Operation *op) {
    if (!isa<arith::DivSIOp, arith::RemSIOp>(op))
      return;
    auto numerator = proof.signedBounds(op->getOperand(0));
    auto divisor = proof.signedBounds(op->getOperand(1));
    if (numerator && divisor)
      result.try_emplace(op, EarlyDivRemBounds{*numerator, *divisor});
  });
  return result;
}

unsigned proveEarlyPeriodicGridMemoryGeometry(mlir::ModuleOp module,
    const LayoutExecutionContext &context,llvm::ArrayRef<int64_t> grid,
    unsigned segmentBytes,unsigned maxLaneAccessBytes,bool scalarMemory,
    UniformLoadGuard guard, const llvm::DenseSet<Operation *> *executed,
    bool validUniformBufferTranslation) {
  if (grid.size() != 3 || grid[0] <= 0)
    return 0;
  // Bound proof work and require reuse within the x dimension for any
  // multi-class plan. Every residue is checked over its complete extent.
  auto maxPeriod = std::max<int64_t>(1, std::min<int64_t>(64, grid[0] / 2));
  for (unsigned period = 1; period <= maxPeriod; ++period) {
    unsigned phase = 0;
    while (phase < period &&
           proveGridMemoryClass(module,context,grid,segmentBytes,maxLaneAccessBytes,
                                scalarMemory,period,phase,true,guard,executed,
                                validUniformBufferTranslation))
      ++phase;
    if (phase == period)
      return period;
  }
  return 0;
}

bool readEarlyLayoutScenario(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    llvm::StringRef executionContext, llvm::StringRef scenarioJSON,
    EarlyLayoutScenario &scenario, std::string &reason) {
  if (scenarioJSON.empty()) return true;
  auto reject = [&](const char *message) { reason = message; return false; };
  auto parsed = llvm::json::parse(scenarioJSON);
  if (!parsed) { llvm::consumeError(parsed.takeError()); return reject("invalid scenario JSON"); }
  auto *doc = parsed->getAsObject();
  if (!doc || doc->size() != 3 + unsigned(doc->get("report_wave_stride") != nullptr) +
          unsigned(doc->get("program_control_flow") != nullptr) ||
      doc->getString("schema") != "early-layout-scenario-v1" ||
      !doc->getArray("loop_iterations") || !doc->get("program_id"))
    return reject("invalid early scenario schema");
  if (doc->get("report_wave_stride")) {
    auto requested = doc->getBoolean("report_wave_stride");
    if (!requested)
      return reject("report_wave_stride must be boolean");
    scenario.reportWaveStride = *requested;
  }
  if (doc->get("program_control_flow")) {
    auto requested = doc->getBoolean("program_control_flow");
    if (!requested) return reject("program_control_flow must be boolean");
    scenario.programControlFlow = *requested;
  }
  if (auto *pid = doc->getArray("program_id")) {
    auto bound = llvm::json::parse(executionContext);
    if (!bound) { llvm::consumeError(bound.takeError()); return reject("scenario requires bound execution grid"); }
    auto *object = bound->getAsObject();
    auto *grid = object ? object->getArray("grid") : nullptr;
    if (pid->size() != 3 || !grid || grid->size() != 3)
      return reject("scenario requires three-dimensional bound grid");
    std::array<int64_t, 3> coordinates;
    for (unsigned i = 0; i < 3; ++i) {
      auto value = (*pid)[i].getAsInteger(), extent = (*grid)[i].getAsInteger();
      if (!value || !extent || *value < 0 || *value >= *extent)
        return reject("program-id scenario outside bound grid");
      coordinates[i] = *value;
    }
    scenario.programId = coordinates;
  } else if (!doc->get("program_id")->getAsNull())
    return reject("program_id must be array or explicit null");
  std::map<unsigned, int64_t> iterations;
  for (const auto &item : *doc->getArray("loop_iterations")) {
    auto *row = item.getAsObject();
    auto op = row ? row->getInteger("operation") : std::nullopt;
    auto iteration = row ? row->getInteger("iteration") : std::nullopt;
    if (!row || row->size() != 2 || !op || !iteration || *op < 0 || *op > UINT32_MAX ||
        *iteration < 0 || !iterations.emplace(*op, *iteration).second)
      return reject("invalid/duplicate loop iteration scenario");
  }
  std::map<unsigned, mlir::scf::ForOp> loops;
  module.walk([&](mlir::scf::ForOp loop) { loops[operationIds.lookup(loop)] = loop; });
  // Preorder operation IDs place enclosing loops before their nested loops.
  for (const auto &[id, iteration] : iterations) {
    auto found = loops.find(id);
    if (found == loops.end()) return reject("scenario operation is not an scf.for");
    auto loop = found->second;
    if (loop->hasAttr("unsignedCmp"))
      return reject("unsigned scf.for scenario requires a separate bounds contract");
    IndexEvaluator evaluator(context, scenario);
    auto lower = evaluator.integer(loop.getLowerBound(), {});
    auto upper = evaluator.integer(loop.getUpperBound(), {});
    auto step = evaluator.integer(loop.getStep(), {});
    if (!lower || !upper || !step || step->getSExtValue() <= 0)
      return reject("loop bounds or positive step unresolved in scenario");
    int64_t delta, value;
    if (llvm::MulOverflow(iteration, step->getSExtValue(), delta) ||
        llvm::AddOverflow(lower->getSExtValue(), delta, value) ||
        value >= upper->getSExtValue())
      return reject("loop iteration scenario outside loop bounds");
    auto ivType = loop.getInductionVar().getType();
    unsigned bits = ivType.isIndex() ? 64 : mlir::cast<mlir::IntegerType>(ivType).getWidth();
    if (!llvm::APInt(64, uint64_t(value), true).isSignedIntN(bits))
      return reject("loop induction exceeds integer type");
    scenario.loopInductions.insert({loop.getInductionVar(), llvm::APInt(bits, uint64_t(value), true)});
    scenario.loopIterations.try_emplace(loop, iteration);
  }
  return true;
}

EarlyMemoryVectorCaps getEarlyMemoryVectorCaps(mlir::ModuleOp module) {
  tt::HCU::ModuleAxisInfoAnalysis axes(module);
  EarlyMemoryVectorCaps caps;
  module.walk([&](mlir::Operation *op) {
    auto memory = tt::HCU::describeMemoryAccess(op);
    if (!memory || !mlir::isa<mlir::RankedTensorType>(memory->payload.getType()))
      return;
    if (!memory->offsets) {
      auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(memory->pointer.getType());
      if (!tensor || !mlir::isa<tt::PointerType>(tensor.getElementType()))
        return;
    }
    unsigned width = memory->offsets
        ? tt::HCU::getBufferMemoryVectorSize(memory->pointer, memory->offsets, axes)
        : tt::HCU::getPlainMemoryVectorSize(memory->pointer, axes);
    if (memory->mask)
      width = std::min(width, axes.getMaskAlignment(memory->mask));
    caps[op] = width;
  });
  return caps;
}

namespace {
struct BufferPacketGeometry {
  uint64_t lanes;
  std::optional<int64_t> firstByte;
  std::optional<int64_t> laneStride;
  int64_t registerGroup;
};

llvm::json::Object describeBufferBatchGeometry(
    llvm::ArrayRef<llvm::SmallVector<BufferPacketGeometry>> waves,
    int64_t laneBytes) {
  const int64_t packets = waves.front().size();
  llvm::json::Object result;
  if (!packets || llvm::any_of(waves, [&](const auto &wave) {
        return int64_t(wave.size()) != packets;
      }))
    return result;
  result["packets_per_wave"] = packets;
  const uint64_t lanes = waves.front().front().lanes;
  constexpr uint64_t prefix32 = 0xffffffffu;
  bool uniform = true, alternateWaves = true, alternatePackets = true;
  bool lastPacketTail = true, alternateHalfWaves = true;
  bool waveMajor = true, packetMajor = true;
  std::optional<int64_t> waveMajorBase, packetMajorBase;
  int64_t stripe = 0;
  for (auto [waveIndex, wave] : llvm::enumerate(waves))
    for (auto [packetIndex, packet] : llvm::enumerate(wave)) {
      uniform &= packet.lanes == lanes;
      alternateWaves &= packet.lanes == (waveIndex % 2 ? 0 : UINT64_MAX);
      alternatePackets &= packet.lanes == (packetIndex % 2 ? 0 : UINT64_MAX);
      bool last = waveIndex + 1 == waves.size() && int64_t(packetIndex + 1) == packets;
      lastPacketTail &= packet.lanes == (last ? prefix32 : UINT64_MAX);
      alternateHalfWaves &= packet.lanes == (waveIndex % 2 ? prefix32 : UINT64_MAX);
      // Inactive lanes supply no address evidence. The other packets must
      // fit one common stripe, with adjacent register slices within it.
      if (!packet.lanes)
        continue;
      if (!packet.firstByte || !packet.laneStride || *packet.laneStride <= 0 ||
          *packet.laneStride % laneBytes) {
        waveMajor = packetMajor = false;
        continue;
      }
      const auto ratio = *packet.laneStride / laneBytes;
      if (!llvm::is_contained({1, 2, 4}, ratio) || packets % ratio ||
          (stripe && stripe != ratio)) {
        waveMajor = packetMajor = false;
        continue;
      }
      stripe = ratio;
      const int64_t group = packetIndex / stripe;
      const int64_t intra = (packetIndex % stripe) * laneBytes;
      const int64_t stripeBytes = 64 * *packet.laneStride;
      const int64_t waveCell = waveIndex * (packets / stripe) + group;
      const int64_t packetCell = group * waves.size() + waveIndex;
      const int64_t waveOrigin = *packet.firstByte - waveCell * stripeBytes - intra;
      const int64_t packetOrigin = *packet.firstByte - packetCell * stripeBytes - intra;
      waveMajor &= !waveMajorBase || waveOrigin == *waveMajorBase;
      packetMajor &= !packetMajorBase || packetOrigin == *packetMajorBase;
      waveMajorBase = waveOrigin;
      packetMajorBase = packetOrigin;
    }
  if (uniform) {
    if (lanes == UINT64_MAX)
      result["lane_pattern"] = "full";
    else if (lanes == prefix32)
      result["lane_pattern"] = "prefix32";
    else if (lanes == 0x5555555555555555ULL)
      result["lane_pattern"] = "alternating32";
    else if (!lanes)
      result["lane_pattern"] = "zero";
    else
      result["lane_pattern"] = "other";
  } else if (alternateWaves)
    result["lane_pattern"] = "alternate-waves";
  else if (alternatePackets)
    result["lane_pattern"] = "alternate-packets";
  else if (lastPacketTail)
    result["lane_pattern"] = "last-packet-tail";
  else if (alternateHalfWaves)
    result["lane_pattern"] = "alternate-half-waves";
  else
    result["lane_pattern"] = "mixed";
  if (uniform && !lanes)
    result["packet_order"] = "all-masked";
  else if ((waveMajor || packetMajor) &&
           (!waveMajor || !packetMajor || waveMajorBase == packetMajorBase)) {
    result["packet_order"] = waveMajor && packetMajor ? "either"
                            : waveMajor               ? "wave-major"
                                                      : "packet-major";
    result["first_relative_byte"] = *(waveMajor ? waveMajorBase : packetMajorBase);
    if (stripe != 1)
      result["packets_per_stripe"] = stripe;
  }
  return result;
}

// Test a separable byte displacement for the physical lane, wave and
// register-packet bits. This is an exact address relation, including zero
// bases for replicas. Any absent lane, anchor or cross-term is out of scope.
template <typename PacketAddress>
std::optional<llvm::json::Object>
describeFullBufferBasis(unsigned warps, unsigned packets, PacketAddress address) {
  if (!llvm::isPowerOf2_64(warps) || !llvm::isPowerOf2_64(packets))
    return std::nullopt;
  auto origin = address(0, 0, 0);
  if (!origin || origin->first)
    return std::nullopt;
  auto axis = [&](unsigned extent, auto coordinate) {
    llvm::SmallVector<int64_t> basis;
    for (unsigned bit = 1; bit < extent; bit <<= 1) {
      auto value = coordinate(bit);
      if (!value || value->first)
        return llvm::SmallVector<int64_t>{};
      basis.push_back(value->second - origin->second);
    }
    return basis;
  };
  auto lane = axis(64, [&](unsigned i) { return address(0, 0, i); });
  auto wave = axis(warps, [&](unsigned i) { return address(i, 0, 0); });
  auto packet = axis(packets, [&](unsigned i) { return address(0, i, 0); });
  if (lane.size() != 6 || wave.size() != llvm::Log2_64(warps) ||
      packet.size() != llvm::Log2_64(packets))
    return std::nullopt;
  auto expand = [](llvm::ArrayRef<int64_t> basis) {
    llvm::SmallVector<int64_t> deltas{0};
    for (auto stride : basis)
      for (unsigned i = 0, count = deltas.size(); i < count; ++i)
        deltas.push_back(deltas[i] + stride);
    return deltas;
  };
  auto laneDeltas = expand(lane), waveDeltas = expand(wave), packetDeltas = expand(packet);
  for (unsigned w = 0; w < warps; ++w)
    for (unsigned p = 0; p < packets; ++p)
      for (unsigned l = 0; l < 64; ++l) {
        auto actual = address(w, p, l);
        if (!actual || actual->first ||
            actual->second != origin->second + waveDeltas[w] + packetDeltas[p] + laneDeltas[l])
          return std::nullopt;
      }
  return llvm::json::Object{{"first_relative_byte", origin->second},
                            {"lane_basis_bytes", llvm::json::Array(lane)},
                            {"wave_basis_bytes", llvm::json::Array(wave)},
                            {"packet_basis_bytes", llvm::json::Array(packet)}};
}

// Preserve physical packet order and byte offsets of every active lane.
// Translating by whole segments preserves alignment and request overlap.
template <typename PacketAddress>
std::optional<llvm::json::Array> describeStaticPacketOffsets(
    llvm::ArrayRef<llvm::SmallVector<BufferPacketGeometry>> waves,
    unsigned packets, int64_t width, bool store, PacketAddress address) {
  if (!llvm::is_contained({1u, 2u, 4u, 8u}, unsigned(waves.size())) ||
      !llvm::is_contained({1u, 2u, 4u, 8u, 16u, 32u, 64u}, packets) ||
      waves.size() * packets > 64)
    return std::nullopt;
  llvm::SmallVector<int64_t> active;
  for (auto [wave, groups] : llvm::enumerate(waves)) {
    if (groups.size() != packets)
      return std::nullopt;
    for (auto [packet, group] : llvm::enumerate(groups)) {
      for (uint64_t mask = group.lanes; mask; mask &= mask - 1) {
        unsigned lane = llvm::countr_zero(mask);
        auto offset = address(wave, packet, lane);
        if (!offset || offset->first || offset->second < 0 ||
            offset->second % width)
          return std::nullopt;
        active.push_back(offset->second);
      }
    }
  }
  const size_t laneCount = waves.size() * packets * 64;
  if (active.empty() || active.size() == laneCount)
    return std::nullopt;
  int64_t origin = *llvm::min_element(active);
  origin -= origin % 16;
  if (*llvm::max_element(active) - origin >= (int64_t{1} << 25))
    return std::nullopt;
  if (store) {
    auto sorted = active;
    llvm::sort(sorted);
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
      return std::nullopt;
  }
  llvm::json::Array offsets;
  offsets.reserve(laneCount);
  auto next = active.begin();
  for (const auto &groups : waves)
    for (const auto &group : groups)
      for (unsigned lane = 0; lane < 64; ++lane)
        offsets.push_back(group.lanes & (uint64_t{1} << lane) ? *next++ - origin : -1);
  return offsets;
}

// A single packet per wave can pack a sparse set of owners into one contiguous
// range. Prove it in physical wave/lane order, including fully masked waves.
template <typename LaneAddress>
std::optional<llvm::json::Object> describeCompactBufferMask(
    llvm::ArrayRef<llvm::SmallVector<BufferPacketGeometry>> waves,
    int64_t bytes, LaneAddress address) {
  llvm::json::Array masks;
  std::optional<int64_t> start;
  int64_t expected = 0;
  for (auto [wave, packets] : llvm::enumerate(waves)) {
    if (packets.size() != 1)
      return std::nullopt;
    auto mask = packets.front().lanes;
    masks.push_back(llvm::utohexstr(mask, true));
    while (mask) {
      auto lane = llvm::countr_zero(mask);
      auto byte = address(wave, lane);
      if (!byte || byte->first)
        return std::nullopt;
      if (!start) {
        start = byte->second;
        expected = *start;
      }
      if (byte->second != expected)
        return std::nullopt;
      expected += bytes;
      mask &= mask - 1;
    }
  }
  if (!start)
    return std::nullopt;
  return llvm::json::Object{{"first_relative_byte", *start}, {"wave_masks", std::move(masks)}};
}
// Preserve the physical mask of every wave. Masked-off waves still issue a
// buffer request. Partial active waves require affine addresses on their
// active lanes before we extrapolate a basis for the lookup key.
template <typename LaneAddress>
std::optional<llvm::json::Object> describeSingleWaveBufferBasis(
    llvm::ArrayRef<llvm::SmallVector<BufferPacketGeometry>> waves,
    LaneAddress address) {
  llvm::json::Array masks;
  std::optional<unsigned> owner;
  for (auto [wave, packets] : llvm::enumerate(waves)) {
    if (packets.size() != 1)
      return std::nullopt;
    const auto mask = packets.front().lanes;
    if (mask) {
      if (owner)
        return std::nullopt;
      owner = wave;
    }
    masks.push_back(llvm::utohexstr(mask, true));
  }
  if (!owner)
    return std::nullopt;
  const auto &active = waves[*owner].front();
  if (active.lanes != UINT64_MAX) {
    if (!active.firstByte || !active.laneStride || *active.laneStride <= 0 ||
        *active.laneStride >= (int64_t{1} << 25))
      return std::nullopt;
    llvm::json::Array lanes;
    for (unsigned bit = 0; bit < 6; ++bit)
      lanes.push_back(*active.laneStride << bit);
    return llvm::json::Object{{"first_relative_byte", *active.firstByte},
                              {"lane_basis_bytes", std::move(lanes)},
                              {"wave_basis_bytes", llvm::json::Array{}},
                              {"packet_basis_bytes", llvm::json::Array{}},
                              {"wave_masks", std::move(masks)}};
  }
  auto basis = describeFullBufferBasis(1, 1, [&](unsigned, unsigned, unsigned lane) {
    return address(*owner, lane);
  });
  if (basis)
    (*basis)["wave_masks"] = std::move(masks);
  return basis;
}

// A top-level direct address can share its access row between loop iteration
// scenarios of one CTA. Reject region results, loop-carried values and block
// arguments with unexamined incoming edges, including in the guards.
bool hasLoopIndependentOperands(Operation *memory, Value pointer, Value offsets,
                                Value mask) {
  auto function = dyn_cast<tt::FuncOp>(memory->getParentOp());
  if (!function || !offsets)
    return false;
  llvm::DenseMap<Value, bool> memo;
  auto independent = [&](auto &&self, Value value, unsigned depth) -> bool {
    if (!value)
      return true;
    if (depth == 64)
      return false;
    if (auto found = memo.find(value); found != memo.end())
      return found->second;
    if (auto argument = dyn_cast<BlockArgument>(value))
      return argument.getOwner() == &function.getBody().front();
    auto *def = value.getDefiningOp();
    bool proved = def && def->getParentOp() == function.getOperation() &&
                  !def->getNumRegions() && isMemoryEffectFree(def) &&
                  llvm::all_of(def->getOperands(), [&](Value input) {
                    return self(self, input, depth + 1);
                  });
    memo.try_emplace(value, proved);
    return proved;
  };
  if (!independent(independent, pointer, 0) || !independent(independent, offsets, 0) ||
      !independent(independent, mask, 0))
    return false;
  llvm::SmallDenseSet<Block *, 8> seen;
  for (Block *block = memory->getBlock(); block != &function.getBody().front();) {
    if (!seen.insert(block).second || seen.size() == 64)
      return false;
    block = block->getSinglePredecessor();
    if (!block || !llvm::all_of(block->getTerminator()->getOperands(), [&](Value value) {
          return independent(independent, value, 0);
        }))
      return false;
  }
  return true;
}
} // namespace

// Equal unknown address translations cancel between active lanes. Different
// anchors cannot establish a relative lane stride.
struct RelativeWaveStride {
  unsigned firstLane = 0, firstAnchor = 0;
  int64_t firstByte = 0;
  bool initialized = false, regular = true;
  std::optional<int64_t> stride;

  void observe(unsigned lane, unsigned anchor, int64_t byte) {
    if (!initialized) {
      firstLane = lane;
      firstAnchor = anchor;
      firstByte = byte;
      initialized = true;
      return;
    }
    if (!regular || anchor != firstAnchor) {
      regular = false;
      return;
    }
    unsigned lanes = lane - firstLane;
    __int128 delta = __int128(byte) - firstByte;
    __int128 step = delta / lanes;
    if (delta % lanes || step < INT64_MIN || step > INT64_MAX ||
        (stride && *stride != step)) {
      regular = false;
      return;
    }
    stride = int64_t(step);
  }
};

bool isEarlyLdsAllocation(mlir::Operation *op) {
  using namespace mlir;
  auto alloc = dyn_cast_or_null<ttg::LocalAllocOp>(op);
  if (!alloc || alloc->getNumOperands())
    return false;
  auto desc = alloc.getType();
  auto enc = dyn_cast<ttg::SwizzledSharedEncodingAttr>(desc.getEncoding());
  return desc.getRank() == 1 && desc.getElementType().isInteger(32) &&
         isa<ttg::SharedMemorySpaceAttr>(desc.getMemorySpace()) && enc &&
         enc.getVec() == 1 && enc.getPerPhase() == 1 && enc.getMaxPhase() == 1 &&
         enc.getOrder().size() == 1 && enc.getOrder().front() == 0 &&
         llvm::isPowerOf2_64(desc.getShape().front());
}

std::optional<EarlyLdsPointer> describeEarlyLdsPointer(mlir::Value pointer) {
  using namespace mlir;
  auto *op = pointer.getDefiningOp();
  if (!op || op->getName().getStringRef() != "tle.local_pointers" ||
      op->getNumOperands() != 2 || op->getNumResults() != 1)
    return std::nullopt;
  auto root = op->getOperand(0);
  if (!isEarlyLdsAllocation(root.getDefiningOp()))
    return std::nullopt;
  auto ptr = dyn_cast<tt::PointerType>(getElementTypeOrSelf(pointer.getType()));
  auto indices = op->getOperand(1);
  if (!ptr || ptr.getAddressSpace() != 3 || !ptr.getPointeeType().isInteger(32) ||
      !getElementTypeOrSelf(indices.getType()).isInteger(32))
    return std::nullopt;
  if (auto tensor = dyn_cast<RankedTensorType>(pointer.getType())) {
    auto indexType = dyn_cast<RankedTensorType>(indices.getType());
    if (!indexType || tensor.getRank() != 1 || !tensor.hasStaticShape() ||
        !hasEarlyDistributedOwnership(tensor) ||
        tensor.getShape() != indexType.getShape() ||
        tensor.getEncoding() != indexType.getEncoding())
      return std::nullopt;
  } else if (!indices.getType().isInteger(32)) {
    return std::nullopt;
  }
  return EarlyLdsPointer{root, indices, cast<ttg::MemDescType>(root.getType()).getShape().front()};
}

bool hasEarlyLdsStoreContract(mlir::Operation *op) {
  auto store = mlir::dyn_cast<tt::StoreOp>(op);
  if (!store)
    return false;
  auto target = op->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::StringAttr>("ttg.target");
  return target && target.getValue() == "hip:gfx936" &&
         describeEarlyLdsPointer(store.getPtr()).has_value();
}

namespace {
// Match the single-register ds_write_b32 route. Canonical owners are the
// same ones used by StoreOpConversion when forming the EXEC predicate.
void analyzeLdsStore(tt::StoreOp store, llvm::json::Object &row,
                     IndexEvaluator &evaluator, uint64_t &budget) {
  auto fail = [&](llvm::StringRef reason) { row["reason"] = reason.str(); };
  auto view = *describeEarlyLdsPointer(store.getPtr());
  auto type = dyn_cast<RankedTensorType>(store.getValue().getType());
  if (!type || !type.getElementType().isInteger(32) ||
      store.getCache() != tt::CacheModifier::NONE ||
      store.getEvict() != tt::EvictionPolicy::NORMAL) {
    fail("ordinary LDS store requires plain tensor I32 semantics");
    return;
  }
  if (store.getMask()) {
    fail("ordinary LDS store with an explicit mask requires a separate lowering contract");
    return;
  }
  auto layout = ttg::toLinearLayout(type);
  auto *ctx = store.getContext();
  auto reg = StringAttr::get(ctx, "register"), lane = StringAttr::get(ctx, "lane"),
       wave = StringAttr::get(ctx, "warp"), block = StringAttr::get(ctx, "block");
  const auto waves = layout.getInDimSize(wave);
  if (layout.getInDimSize(reg) != 1 || layout.getInDimSize(lane) != 64 ||
      layout.getInDimSize(block) != 1 || !llvm::is_contained({1, 2, 4, 8}, waves) ||
      64 * unsigned(waves) > budget) {
    fail("ordinary LDS store requires a bounded single-register Wave64 packet");
    return;
  }
  budget -= 64 * waves;
  const auto free = layout.getFreeVariableMasks();
  const unsigned freeLanes = free.lookup(lane), freeWaves = free.lookup(wave);
  uint64_t firstWaveMask = 0;
  unsigned activeWaves = 0;
  std::set<int64_t> destinations;
  for (int32_t w = 0; w < waves; ++w) {
    if (unsigned(w) & freeWaves)
      continue;
    uint64_t laneMask = 0;
    std::optional<int64_t> origin;
    for (int32_t l = 0; l < 64; ++l) {
      if (unsigned(l) & freeLanes)
        continue;
      auto coords = layout.apply({{reg, 0}, {lane, l}, {wave, w}, {block, 0}});
      Point point{coords.front().second};
      auto index = evaluator.integer(view.indices, point);
      if (!index || index->isNegative() || index->getZExtValue() >= uint64_t(view.words)) {
        fail("ordinary LDS store requires a proved word inside its allocation");
        return;
      }
      const auto word = index->getSExtValue();
      if (!origin)
        origin = word - l;
      if (word != *origin + l || !destinations.insert(word).second) {
        fail("ordinary LDS store requires consecutive lanes and unique words");
        return;
      }
      laneMask |= uint64_t{1} << l;
    }
    if (!laneMask)
      continue;
    if (unsigned(w) != activeWaves || (activeWaves && laneMask != firstWaveMask) ||
        (laneMask & (laneMask + 1))) {
      fail("ordinary LDS store requires equal prefix lanes in consecutive active waves");
      return;
    }
    firstWaveMask = laneMask;
    ++activeWaves;
  }
  if (!activeWaves) {
    fail("ordinary LDS store has no canonical packet");
    return;
  }
  row["lds_store_waves"] = int64_t(waves);
  row["lds_store_active_waves"] = int64_t(activeWaves);
  row["lds_store_active_lanes"] = int64_t(llvm::popcount(firstWaveMask));
  row["available"] = true;
}
} // namespace

bool hasEarlyLdsAtomicContract(mlir::Operation *op) {
  using namespace mlir;
  auto atomic = dyn_cast<tt::AtomicRMWOp>(op);
  if (!atomic || atomic.getAtomicRmwOp() != tt::RMWOp::ADD ||
      atomic.getSem() != tt::MemSemantic::RELAXED ||
      atomic.getScope() != tt::MemSyncScope::CTA ||
      !describeEarlyLdsPointer(atomic.getPtr()))
    return false;
  auto type = dyn_cast<RankedTensorType>(atomic.getType());
  if (!type || !type.getElementType().isInteger(32))
    return false;
  if (!atomic.getResult().use_empty()) {
    const auto free = ttg::toLinearLayout(type).getFreeVariableMasks();
    // A live result with replicated owners uses additional scratch.
    if (llvm::any_of(free, [](auto &entry) { return entry.second != 0; }))
      return false;
  }
  return true;
}

namespace {
llvm::json::Object analyzeLdsAtomic(tt::AtomicRMWOp atomic, unsigned opId,
                                    IndexEvaluator &evaluator, uint64_t &budget) {
  llvm::json::Object row{{"operation", int64_t(opId)}, {"available", false}};
  auto fail = [&](llvm::StringRef reason) {
    row["reason"] = reason.str();
    return std::move(row);
  };
  if (!hasEarlyLdsAtomicContract(atomic))
    return fail("requires a direct LDS I32 relaxed CTA atomic add");
  auto view = *describeEarlyLdsPointer(atomic.getPtr());
  row["allocation_words"] = view.words;
  row["return_value_used"] = !atomic.getResult().use_empty();
  auto type = cast<RankedTensorType>(atomic.getType());
  auto layout = ttg::toLinearLayout(type);
  auto *ctx = atomic.getContext();
  const auto reg = StringAttr::get(ctx, "register"), lane = StringAttr::get(ctx, "lane"),
             wave = StringAttr::get(ctx, "warp"), block = StringAttr::get(ctx, "block");
  const auto warps = layout.getInDimSize(wave);
  const auto registers = layout.getInDimSize(reg);
  row["waves"] = int64_t(warps);
  row["register_packets"] = int64_t(registers);
  if (layout.getInDimSize(lane) != 64 || layout.getInDimSize(block) != 1 ||
      !llvm::is_contained({1, 2, 4, 8}, warps) ||
      registers > budget / (64 * warps))
    return fail("LDS atomic ownership or enumeration budget unsupported");
  const auto free = layout.getFreeVariableMasks();
  if (llvm::any_of(free, [](auto &entry) { return entry.second != 0; }))
    return fail("LDS atomic requires one owner per active element");
  budget -= registers * 64 * warps;
  llvm::json::Array packets;
  for (unsigned r = 0; r < registers; ++r) {
    SmallVector<int64_t, 64> pattern;
    for (unsigned w = 0; w < warps; ++w) {
      SmallVector<int64_t, 64> words;
      for (unsigned l = 0; l < 64; ++l) {
        auto coord = layout.apply({{reg, int32_t(r)}, {lane, int32_t(l)},
                                   {wave, int32_t(w)}, {block, 0}});
        if (coord.size() != 1 || coord.front().second < 0 ||
            coord.front().second >= type.getDimSize(0))
          return fail("LDS atomic owner coordinates are outside the payload");
        Point point{coord.front().second};
        if (auto mask = atomic.getMask()) {
          auto active = evaluator.integer(mask, point);
          if (!active)
            return fail("LDS atomic active lanes depend on runtime data");
          if (active->isZero())
            return fail("LDS atomic partial EXEC requires a separate control service");
        }
        auto index = evaluator.integer(view.indices, point);
        if (!index)
          return fail("LDS atomic bucket addresses depend on runtime data");
        const int64_t word = index->getSExtValue();
        if (word < 0 || word >= view.words)
          return fail("LDS atomic bucket outside the proved allocation");
        words.push_back(word);
      }
      if (w == 0)
        pattern = std::move(words);
      else if (pattern != words)
        return fail("LDS atomic waves have different bucket geometry");
    }
    // The hardware witnesses use prefixes of one allocation with exact
    // lane-to-word maps, including word contention and same-bank strides.
    if (pattern.front() != 0)
      return fail("LDS atomic bucket origin differs from the measured geometry");
    unsigned stride = pattern[1] == 32 ? 32 : 1;
    unsigned buckets = 1;
    while (buckets < pattern.size() && pattern[buckets] != 0)
      ++buckets;
    if (!llvm::isPowerOf2_32(buckets) ||
        (stride == 32 && !llvm::is_contained({2, 4, 8, 16}, buckets)))
      return fail("LDS atomic bucket geometry has no matched price family");
    for (unsigned l = 0; l < pattern.size(); ++l)
      if (pattern[l] != int64_t((l % buckets) * stride))
        return fail("LDS atomic bucket geometry has no matched price family");
    packets.push_back(llvm::json::Object{{"buckets", int64_t(buckets)}, {"stride_words", int64_t(stride)},
                                        {"active_lanes", int64_t(64)},
                                        {"same_word_lanes_per_wave", int64_t(64 / buckets)}});
  }
  row["lds_atomic_packets"] = std::move(packets);
  row["available"] = true;
  return row;
}
} // namespace

bool hasEarlyDataDependency(Value origin) {
  llvm::DenseSet<Value> seen;
  llvm::SmallVector<Value> work{origin};
  bool dependsOnData = false;
  unsigned visited = 0;
  while (!work.empty() && visited++ < 4096) {
    Value value = work.pop_back_val();
    if (!value || !seen.insert(value).second)
      continue;
    auto *op = value.getDefiningOp();
    if (!op || op->getNumRegions())
      continue;
    if (auto access = tt::HCU::describeMemoryAccess(op); access && !access->store)
      dependsOnData = true;
    if (isa<tt::AtomicRMWOp, tt::AtomicCASOp>(op))
      dependsOnData = true;
    if (dependsOnData)
      break;
    work.append(op->operand_begin(), op->operand_end());
  }
  return dependsOnData;
}

std::optional<EarlyMaskActivity> estimateEarlyMaskActivity(
    RankedTensorType type, Value mask, const LayoutExecutionContext &context,
    unsigned vectorCap, bool canonicalReplicas, bool compactLoadRegisters) {
  if (!mask || !hasEarlyDataDependency(mask) || !hasEarlyDistributedOwnership(type))
    return std::nullopt;
  auto layout = ttg::toLinearLayout(type);
  // Use the same register groups as the unmasked service projection.
  // Store/atomic replica suppression also changes wave and lane ownership.
  if (compactLoadRegisters)
    layout = tt::actionRemoveBroadcastedRegs(layout).apply(layout);
  auto dim = [&](StringRef name) { return StringAttr::get(type.getContext(), name); };
  auto reg = dim("register"), lane = dim("lane"), warp = dim("warp"), block = dim("block");
  const unsigned regs = layout.getInDimSize(reg), lanes = layout.getInDimSize(lane),
                 waves = layout.getInDimSize(warp);
  if (layout.getInDimSize(block) != 1 || uint64_t(regs) * lanes * waves > 65536)
    return std::nullopt;
  const unsigned vector = std::max(1u, vectorCap);
  if (regs % vector)
    return std::nullopt;
  const auto free = layout.getFreeVariableMasks();
  const EarlyLayoutScenario invariant;
  IndexEvaluator index(context, invariant);
  EarlyMaskActivity activity;
  for (unsigned w = 0; w < waves; ++w)
    for (unsigned r = 0; r < regs; r += vector) {
      if (canonicalReplicas && (r & free.lookup(reg)))
        continue;
      ++activity.unmaskedWavePackets;
      if (canonicalReplicas && (w & free.lookup(warp)))
        continue;
      std::array<bool, EarlyMaskActivity::scenarioCount> nonempty{};
      for (unsigned l = 0; l < lanes; ++l) {
        if (canonicalReplicas && (l & free.lookup(lane)))
          continue;
        for (unsigned i = 0; i < vector; ++i) {
          Point point;
          for (auto [dimension, coordinate] :
               layout.apply({{reg, r + i}, {lane, l}, {warp, w}, {block, 0}}))
            point.push_back(coordinate);
          unsigned budget = 64;
          auto predicate = index.predicateSlot(mask, point, budget);
          if (!predicate.possible)
            continue;
          ++activity.possibleElements;
          if (!predicate.source)
            ++activity.knownActiveElements;
          const auto predicateType = predicate.source
              ? dyn_cast<RankedTensorType>(predicate.source.getType()) : RankedTensorType{};
          uint64_t ordinal = 0;
          if (predicateType && predicate.coordinate.size() == unsigned(predicateType.getRank()))
            for (auto [coordinate, extent] : llvm::zip(predicate.coordinate, predicateType.getShape()))
              ordinal = ordinal * extent + coordinate;
          // Hypothetical population on logical slots, before layout mapping.
          // Repeated physical owners share the same predicate coordinate.
          const std::array active{!predicate.source, !predicate.source || ordinal % 4 == 0,
                                  !predicate.source || ordinal % 2 == 0, true, true};
          for (unsigned scenario = 0; scenario < active.size(); ++scenario)
            if (active[scenario]) {
              auto &work = activity.scenarios[scenario];
              ++work.elements;
              // Duplicate lane coordinates in a packet have the same address
              // and mask. Count physical activity and address demand separately.
              if (!(l & free.lookup(lane)))
                ++work.requestElements;
              nonempty[scenario] = true;
            }
        }
      }
      for (unsigned scenario = 0; scenario < nonempty.size(); ++scenario)
        activity.scenarios[scenario].nonemptyWavePackets += nonempty[scenario];
    }
  return activity;
}

namespace {
struct EarlyMemoryObligationMode {
  mlir::Operation *operation;
  bool directEntryByte;
};
}

static llvm::json::Array analyzeEarlyAccessImpl(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    unsigned segmentBytes, uint64_t pointBudget, unsigned maxLaneAccessBytes,
    const EarlyLayoutScenario &scenario, bool canonicalStores,
    const EarlyMemoryVectorCaps *vectorCaps, bool scalarMemory,
    bool symbolicLoads, UniformLoadGuard guard, bool exportThreadWork,
    bool validUniformBufferTranslation, const BufferRowActivity *rowActivity,
    const BufferPredicateActivity *predicateActivity,
    EarlyAccessCache *accessCache, const EarlyMemoryObligationMode *diagnostic,
    bool literalTrueScalarMask = false) {
  using namespace mlir;
  llvm::json::Array accesses;
  const bool priceKeysOnly = accessCache && accessCache->priceKeysOnly;
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  bool fullWidthGlobalPointers = target && target.getValue() == "hip:gfx936";
  IndexEvaluator evaluator(context, scenario);
  const EarlyLayoutScenario invariantScenario;
  IndexEvaluator invariantEvaluator(context, invariantScenario);
  IndexEvaluator anchoredEvaluator(context, scenario, true,
                                   guard != UniformLoadGuard::Unknown);
  if (accessCache && accessCache->currentProgramId != scenario.programId) {
    accessCache->loopIndependentRows.clear();
    accessCache->currentProgramId = scenario.programId;
  }
  module.walk([&](Operation *op) {
    if (diagnostic && op != diagnostic->operation)
      return;
    if (accessCache && accessCache->ownershipBudgetExhausted)
      return;
    if (auto atomic = dyn_cast<tt::AtomicRMWOp>(op);
        atomic && describeEarlyLdsPointer(atomic.getPtr())) {
      evaluator.setRangeUse(op);
      accesses.push_back(analyzeLdsAtomic(atomic, operationIds.lookup(op), evaluator, pointBudget));
      return;
    }
    auto memory = tt::HCU::describeMemoryAccess(op);
    if (!memory)
      return;
    auto [ptr, bufferOffsets, mask, payload, isStore] = *memory;
    bool cacheRow = false;
    if (accessCache && bufferOffsets) {
      auto [entry, inserted] = accessCache->loopIndependentAccesses.try_emplace(op, false);
      if (inserted)
        entry->second = hasLoopIndependentOperands(op, ptr, bufferOffsets, mask);
      cacheRow = entry->second;
      if (cacheRow)
        if (auto cached = accessCache->loopIndependentRows.find(op);
            cached != accessCache->loopIndependentRows.end()) {
          accesses.emplace_back(llvm::json::Object(cached->second));
          return;
        }
    }
    evaluator.setRangeUse(op);
    llvm::json::Object row{{"operation", int64_t(operationIds.lookup(op))},
                           {"available", false}, {"segment_bytes", int64_t(segmentBytes)},
                           {"geometry_only", true}, {"hardware_transactions_claimed", false}};
    auto appendRow = [&] {
      if (cacheRow && row.getBoolean("available").value_or(false) &&
          !row.get("symbolic_anchors") && !row.get("buffer_uniform_translation"))
        accessCache->loopIndependentRows.try_emplace(op, row);
      accesses.push_back(std::move(row));
    };
    auto fail = [&](const char *reason) { row["reason"] = reason; appendRow(); };
    if (bufferOffsets) {
      row["memory_path"] = "buffer";
      // The reference batch has all lanes active, no masked-offset
      // preparation, and the cache controls used by the matched HIP probe.
      bool referenceCache;
      if (auto load = dyn_cast<tt::hcugpu::BufferLoadOp>(op))
        referenceCache = load.getCache() == tt::CacheModifier::NONE;
      else
        referenceCache = cast<tt::hcugpu::BufferStoreOp>(op).getCache() == tt::CacheModifier::NONE;
      row["buffer_reference_cache"] = referenceCache;
      row["buffer_reference_instructions"] = referenceCache && !mask;
    }
    Operation *child = op;
    for (Operation *parent = op->getParentOp(); parent; child = parent, parent = parent->getParentOp()) {
      if (isa<scf::WhileOp>(parent)) {
        fail("while execution unresolved; no implicit iteration count"); return;
      }
      if (auto loop = dyn_cast<scf::ForOp>(parent)) {
        auto lower = evaluator.integer(loop.getLowerBound(), {});
        auto upper = evaluator.integer(loop.getUpperBound(), {});
        auto step = evaluator.integer(loop.getStep(), {});
        if (!loop->hasAttr("unsignedCmp") && lower && upper && step &&
            step->getSExtValue() > 0 && lower->sge(*upper)) {
          row["available"] = true; row["executed_in_scenario"] = false;
          appendRow(); return;
        }
        if (!scenario.loopInductions.count(loop.getInductionVar())) {
          fail("enclosing loop iteration not bound in scenario"); return;
        }
      }
      if (auto condition = dyn_cast<scf::IfOp>(parent)) {
        auto value = evaluator.integer(condition.getCondition(), {});
        if (!value) { fail("enclosing branch condition unresolved"); return; }
        bool thenBranch = child->getParentRegion() == &condition.getThenRegion();
        if (thenBranch == value->isZero()) {
          row["available"] = true;
          row["executed_in_scenario"] = false;
          appendRow(); return;
        }
      }
    }
    row["executed_in_scenario"] = true;
    if (auto store = dyn_cast<tt::StoreOp>(op); store && hasEarlyLdsStoreContract(op)) {
      analyzeLdsStore(store, row, evaluator, pointBudget);
      appendRow();
      return;
    }
    if (!segmentBytes || segmentBytes > 4096 || (segmentBytes & (segmentBytes - 1))) {
      fail("explicit power-of-two segment size in [1,4096] required"); return;
    }
    auto type = dyn_cast<RankedTensorType>(payload.getType());
    if (!type && scalarMemory) {
      auto signature = scalarMemorySignature(op, ptr, mask, payload.getType(), literalTrueScalarMask);
      if (signature.empty()) {
        fail("scalar memory signature, mask or cache policy unsupported"); return;
      }
      const bool literalTrueReuse = mask && (isStore || signature == "load_i64" ||
                                              signature == "load_f32");
      unsigned bytes = payload.getType().getIntOrFloatBitWidth() / 8;
      if (bytes > segmentBytes) {
        fail("scalar memory element exceeds the profile segment"); return;
      }
      std::optional<IndexEvaluator::ScalarAddressRange> runtimeRange;
      if (mask) {
        auto known = evaluator.integer(mask, {});
        if (known) {
          row["scalar_active"] = !known->isZero();
        } else if (signature == "load_bf16_masked") {
          runtimeRange = evaluator.activeScalarPointerRange(ptr, mask);
          if (!runtimeRange) {
            fail("runtime scalar BF16 mask lacks a proved active address range"); return;
          }
        } else {
          fail("runtime/data-dependent scalar mask is unknown"); return;
        }
      } else {
        row["scalar_active"] = true;
      }
      if (literalTrueReuse && !row.getBoolean("scalar_active").value_or(false)) {
        fail("scalar literal-true mask was not proved active"); return;
      }
      if (runtimeRange || row.getBoolean("scalar_active").value_or(false)) {
        auto address = runtimeRange;
        if (!address)
          if (auto known = evaluator.pointer(ptr, {}))
            address = IndexEvaluator::ScalarAddressRange{
                known->root, {known->elements, known->elements}};
        int64_t first, last;
        if (!address || llvm::MulOverflow(address->elements.first, int64_t(bytes), first) ||
            llvm::MulOverflow(address->elements.second, int64_t(bytes), last) ||
            last > INT64_MAX - int64_t(bytes)) {
          fail("scalar memory address is unknown or overflows"); return;
        }
        auto argument = dyn_cast<BlockArgument>(address->root);
        auto function = argument
            ? dyn_cast<tt::FuncOp>(argument.getOwner()->getParentOp()) : tt::FuncOp();
        auto alignment = function ? function.getArgAttrOfType<IntegerAttr>(
            argument.getArgNumber(), "tt.divisibility") : IntegerAttr();
        if (!alignment || alignment.getInt() < bytes || alignment.getInt() % bytes) {
          fail("scalar memory lacks natural base alignment"); return;
        }
        row["base_alignment_bytes"] = alignment.getInt();
        if (literalTrueReuse) {
          auto allocation = context.baseAllocationBytes(address->root);
          // Use a signed width and subtract it only after the allocation
          // extent is known large enough. The overflow guard above already
          // bounded both relative offsets.
          const int64_t width = bytes;
          if (!allocation || *allocation < width || first < 0 ||
              last < first || last > *allocation - width) {
            fail("scalar literal-true mask lacks a proved active base allocation range"); return;
          }
          row["scalar_literal_true_mask_reuse"] = llvm::json::Object{
              {"signature", signature}, {"mask", "arith.constant i1 true"},
              {"cache_modifier", "none"}, {"eviction_policy", "normal"},
              {"lowering", "literal-true-equivalent-to-unmasked"},
              {"relative_byte_offset", first}, {"allocation_bytes", *allocation}};
        }
        if (runtimeRange) {
          auto allocation = context.baseAllocationBytes(address->root);
          if (!allocation || first < 0 || last + bytes > *allocation) {
            fail("runtime scalar BF16 active addresses exceed a proved base allocation"); return;
          }
          auto other = cast<tt::LoadOp>(op).getOther();
          row["scalar_bf16_runtime_mask"] = llvm::json::Object{
              {"first_relative_byte", first}, {"last_relative_byte", last},
              {"allocation_bytes", *allocation},
              {"nonzero_fill", bool(other && !matchPattern(other, m_AnyZeroFloat()))}};
          auto proveActive = [&] {
            if (!accessCache)
              return predicate_proof::alwaysFindsIndex(mask, invariantEvaluator);
            auto [entry, newMask] = accessCache->scalarAlwaysActive.try_emplace(mask, false);
            if (newMask)
              entry->second = predicate_proof::alwaysFindsIndex(mask, invariantEvaluator);
            return entry->second;
          };
          if (proveActive())
            (*row.getObject("scalar_bf16_runtime_mask"))["proved_always_active"] = true;
        } else {
          row["relative_byte_offset"] = first;
        }
        row["pointer_argument"] = int64_t(argument.getArgNumber());
      }
      row["available"] = true;
      row["scalar_memory"] = signature;
      row["element_bytes"] = int64_t(bytes);
      appendRow(); return;
    }
    if (!type || !type.hasStaticShape() || !type.getElementType().isIntOrFloat()) {
      fail("requires static tensor numeric payload"); return;
    }
    if (!hasEarlyDistributedOwnership(type)) {
      fail("requires blocked, linear or sliced ownership"); return;
    }
    auto layout = ttg::toLinearLayout(type);
    auto *ctx = module.getContext();
    auto reg = StringAttr::get(ctx, "register"), lane = StringAttr::get(ctx, "lane");
    auto warp = StringAttr::get(ctx, "warp"), block = StringAttr::get(ctx, "block");
    auto freeMasks=layout.getFreeVariableMasks();
    unsigned freeRegs = freeMasks.lookup(reg), freeLanes = freeMasks.lookup(lane);
    unsigned freeWarps = freeMasks.lookup(warp);
    bool uniqueStore = (canonicalStores || bufferOffsets) && isStore;
    row["owner_slot_policy"]=uniqueStore?"canonical-store-free-variable-masks":"all-owner-slots";
    uint64_t registers = layout.getInDimSize(reg), lanes = layout.getInDimSize(lane);
    uint64_t warps = layout.getInDimSize(warp);
    if (layout.getInDimSize(block) != 1 || registers > pointBudget / lanes / warps) {
      fail("access enumeration budget or multi-CTA ownership"); return;
    }
    const uint64_t points = registers * lanes * warps;
    pointBudget -= points;
    if (accessCache && accessCache->remainingOwnershipPoints) {
      auto &remaining = *accessCache->remainingOwnershipPoints;
      if (points > remaining) {
        accessCache->ownershipBudgetExhausted = true;
        return;
      }
      remaining -= points;
    }
    unsigned bytes = (type.getElementType().getIntOrFloatBitWidth() + 7) / 8;
    if (maxLaneAccessBytes && (maxLaneAccessBytes < bytes || maxLaneAccessBytes > 128 ||
                              (maxLaneAccessBytes & (maxLaneAccessBytes - 1)))) {
      fail("max lane access bytes must be a power of two covering one element, at most 128"); return;
    }
    struct ThreadWork {
      uint64_t active = 0, current = 0, longest = 0;
      unsigned lastRegister = 0;
      unsigned lastAnchor = 0;
      int64_t lastAddress = 0;
    };
    // Anchor zero is a proved constant offset. Other entries refer to a
    // scene-local scalar SSA expression and give offsets relative to it.
    using Offset = std::pair<unsigned, int64_t>;
    auto load = dyn_cast<tt::LoadOp>(op);
    bool symbolicLoad = symbolicLoads && canAnalyzeSymbolicLoad(load);
    auto &addressEvaluator = symbolicLoad ? anchoredEvaluator : evaluator;
    bool useUniformGuard = symbolicLoad && guard != UniformLoadGuard::Unknown;
    std::optional<IndexEvaluator::Mask> assumedGuard;
    std::vector<ThreadWork> threads(exportThreadWork ? warps * lanes : 0);
    // Physical (wave, lane, register) extents are already budget checked.
    // A null slot is masked out, outside the shape, or a duplicate store.
    std::vector<std::optional<Offset>> addresses(warps * lanes * registers);
    auto at = [&](unsigned w, unsigned l, unsigned r) -> std::optional<Offset> & {
      return addresses[(w * lanes + l) * registers + r];
    };
    std::vector<Offset> uniqueOffsets;
    std::set<unsigned> usedAnchors;
    uint64_t translationGcdBytes = 0;
    uint64_t active = 0;
    uint64_t activeCanonical = 0;
    uint64_t rotationCompatibleSlots = 0;
    bool modularRotation = false;
    uint64_t fullWidthSlots = 0;
    uint64_t baseAlignment = 0;
    Value pointerRoot;
    Value uniformBufferOrigin;
    uint64_t translatedSlots = 0;
    bool translationRequiresValidRange = false;
    const bool allocationFitsDescriptor = sourceAllocationFitsDescriptor(op, ptr, context);
    bool usedAllocationRange = false;
    unsigned provedTranslationAlignment = 0;
    auto record = [&](unsigned w, unsigned l, unsigned r, Offset value) {
      at(w, l, r) = value;
      ++active;
      if (!exportThreadWork)
        return;
      auto &work = threads[w * lanes + l];
      ++work.active;
      work.current = work.current && r == work.lastRegister + 1 &&
                                  work.lastAnchor == value.first &&
                                  value.second == work.lastAddress + bytes ? work.current + 1 : 1;
      work.longest = std::max(work.longest, work.current);
      work.lastRegister = r;
      work.lastAnchor = value.first;
      work.lastAddress = value.second;
    };
    // A LinearLayout combines the three in-CTA axes by XOR. Compute each
    // one-dimensional contribution once and only evaluate canonical owners.
    auto axisPoints = [&](StringAttr axis, unsigned size, unsigned freeBits) {
      std::vector<Point> points(size);
      points.front().resize(type.getRank(), 0);
      for (unsigned i = 1; i < size; ++i) {
        if (i & freeBits) continue;
        points[i] = points[i & (i - 1)];
        auto basis = layout.getBasis(axis, llvm::countr_zero(i));
        for (auto [coordinate, bit] : llvm::zip_equal(points[i], basis))
          coordinate ^= bit;
      }
      return points;
    };
    const auto registerPoints = axisPoints(reg, registers, freeRegs);
    const auto lanePoints = axisPoints(lane, lanes, freeLanes);
    const auto warpPoints = axisPoints(warp, warps, freeWarps);
    struct RowAddress {
      Value predicate;
      int64_t origin;
      int64_t pitch;
    };
    std::optional<RowAddress> rowAddress;
    auto bufferLoad = dyn_cast<tt::hcugpu::BufferLoadOp>(op);
    Value other = bufferLoad ? bufferLoad.getOther() : Value();
    const bool canUseRowActivity = rowActivity && bufferLoad &&
        (!other || matchPattern(other, m_Zero()) || matchPattern(other, m_AnyZeroFloat())) &&
        row.getBoolean("buffer_reference_cache").value_or(false) && lanes == 64 &&
        bytes == 2 && type.getRank() == 2 && type.getDimSize(0) % 64 == 0 &&
        type.getDimSize(1) == 16 &&
        !freeRegs && !freeLanes && !freeWarps;
    auto proveRowPredicate = [&](const Point &point, const IndexEvaluator::PredicateSlot &predicate) {
      if (!predicate.source || predicate.coordinate != Point{point[0]})
        return false;
      auto predicateType = dyn_cast<RankedTensorType>(predicate.source.getType());
      if (!predicateType || predicateType.getRank() != 1 ||
          predicateType.getDimSize(0) != type.getDimSize(0))
        return false;
      if (rowAddress)
        return rowAddress->predicate == predicate.source;
      auto first = evaluator.bufferPointer(ptr, bufferOffsets, {0, 0}, bytes);
      auto next = evaluator.bufferPointer(ptr, bufferOffsets, {1, 0}, bytes);
      int64_t origin, pitch;
      if (!first || !next || first->root != next->root ||
          next->elements - first->elements < type.getDimSize(1) ||
          llvm::MulOverflow(first->elements, int64_t(bytes), origin) ||
          llvm::MulOverflow(next->elements - first->elements, int64_t(bytes), pitch))
        return false;
      rowAddress = RowAddress{predicate.source, origin, pitch};
      return true;
    };
    if (canUseRowActivity && mask) {
      unsigned remaining = 64;
      Point first{0, 0};
      proveRowPredicate(first, evaluator.predicateSlot(mask, first, remaining));
    }
    enum class ColumnMask { Unseen, RowPredicate, Disabled };
    std::vector<ColumnMask> columnMasks(rowAddress ? type.getDimSize(1) : 0, ColumnMask::Unseen);
    auto logicalPoint = [&](unsigned w, unsigned l, unsigned r) {
      Point point;
      for (unsigned dim = 0; dim < registerPoints[r].size(); ++dim) {
        auto coordinate = registerPoints[r][dim] ^ lanePoints[l][dim] ^ warpPoints[w][dim];
        if (coordinate < 0 || coordinate >= type.getDimSize(dim))
          return Point();
        point.push_back(coordinate);
      }
      return point;
    };
    const unsigned groupLanes = predicateActivity ? predicateActivity->groupLanes : 0;
    // The probe prices one dense replicated packet with a contiguous mask
    // group. Prove the mask in physical lane order and the byte geometry below.
    bool groupedPredicate = predicateActivity && bufferLoad && mask &&
        lanes == 64 && groupLanes && lanes % groupLanes == 0 &&
        predicateActivity->activeGroups <= lanes / groupLanes &&
        (bytes == 2 || bytes == 4) && type.getRank() == 1 &&
        type.getDimSize(0) == lanes && registers == 1 &&
        !freeLanes && !freeRegs && freeWarps + 1 == warps &&
        row.getBoolean("buffer_reference_cache").value_or(false);
    auto projectGroupedPredicate = [&](IndexEvaluator &index) -> Value {
      Value source;
      for (unsigned l = 0; l < lanes; ++l) {
        auto point = logicalPoint(0, l, 0);
        if (point.size() != 1)
          return {};
        unsigned remaining = 64;
        auto predicate = index.predicateSlot(mask, point, remaining);
        if (!predicate.source || !predicate.possible ||
            predicate.coordinate != Point{l / groupLanes} ||
            (source && source != predicate.source))
          return {};
        source = predicate.source;
      }
      auto sourceType = dyn_cast<RankedTensorType>(source.getType());
      if (!sourceType || sourceType.getRank() != 1 ||
          sourceType.getDimSize(0) != lanes / groupLanes)
        return {};
      return source;
    };
    Value predicateSource;
    if (groupedPredicate) {
      if (accessCache) {
        auto [entry, inserted] = accessCache->groupProjections.try_emplace(op);
        if (inserted) {
          IndexEvaluator proof(context, invariantScenario);
          auto source = projectGroupedPredicate(proof);
          entry->second = {source, proof.provedSceneIndependent()};
        }
        predicateSource = entry->second.sceneIndependent
                              ? entry->second.source
                              : projectGroupedPredicate(evaluator);
      } else {
        predicateSource = projectGroupedPredicate(evaluator);
      }
      groupedPredicate = bool(predicateSource);
    }
    auto groupedLaneActive = [&](unsigned l) {
      return !groupedPredicate || l / groupLanes < predicateActivity->activeGroups;
    };
    auto describeRuntimeMask = [&]() {
      constexpr int64_t alwaysInactive = -2, alwaysActive = -1;
      struct Uses {
        int64_t slots = 0;
        int64_t waves = 0;
        unsigned lastWave = std::numeric_limits<unsigned>::max();
        int64_t group = -1;
      };
      llvm::DenseMap<Value, std::map<Point, Uses>> shared;
      int64_t never = 0, always = 0, groups = 0, duplicateOwners = 0;
      llvm::json::Array registerRows, groupRows;
      for (unsigned w = 0; w < warps; ++w)
        for (unsigned r = 0; r < registers; ++r) {
          llvm::json::Array laneGroups, byteOffsets;
          Value root;
          bool hasOffsets = bool(bufferLoad) || (uniqueStore && bufferOffsets);
          for (unsigned l = 0; l < lanes; ++l) {
            // A canonical store writes each free-variable equivalence class
            // once. A load still accounts for the full set of physical replicas.
            if (uniqueStore && ((r & freeRegs) || (l & freeLanes) || (w & freeWarps))) {
              ++never;
              ++duplicateOwners;
              laneGroups.push_back(alwaysInactive);
              byteOffsets.push_back(nullptr);
              continue;
            }
            auto point = logicalPoint(w & ~freeWarps, l & ~freeLanes, r & ~freeRegs);
            if (point.size() != unsigned(type.getRank())) {
              if (uniqueStore)
                ++never;
              laneGroups.push_back(alwaysInactive);
              byteOffsets.push_back(nullptr);
              continue;
            }
            unsigned remaining = 64;
            auto predicate = evaluator.predicateSlot(mask, point, remaining);
            if (!predicate.possible) {
              ++never;
              laneGroups.push_back(alwaysInactive);
              byteOffsets.push_back(nullptr);
              continue;
            }
            if (!predicate.source) {
              ++always;
              laneGroups.push_back(alwaysActive);
            } else {
              auto &uses = shared[predicate.source][predicate.coordinate];
              if (uses.group == -1) {
                uses.group = groups++;
                llvm::json::Array coordinate;
                for (auto dimension : predicate.coordinate)
                  coordinate.push_back(dimension);
                llvm::json::Object group{{"id", uses.group}, {"coordinate", std::move(coordinate)}};
                if (auto result = dyn_cast<OpResult>(predicate.source)) {
                  group["source_operation"] = int64_t(operationIds.lookup(result.getOwner()));
                  group["source_result"] = int64_t(result.getResultNumber());
                }
                groupRows.push_back(std::move(group));
              }
              laneGroups.push_back(uses.group);
              ++uses.slots;
              if (uses.lastWave != w) {
                ++uses.waves;
                uses.lastWave = w;
              }
            }
            if (hasOffsets) {
              auto address = evaluator.bufferPointer(ptr, bufferOffsets, point, bytes);
              int64_t offset;
              hasOffsets = address && address->elements >= 0 && !address->anchor &&
                           (!root || address->root == root) &&
                           !llvm::MulOverflow(address->elements, int64_t(bytes), offset);
              if (hasOffsets) {
                root = address->root;
                byteOffsets.push_back(offset);
              }
            }
          }
          llvm::json::Object registerRow{{"wave", int64_t(w)}, {"register", int64_t(r)},
                                         {"predicate_group_by_lane", std::move(laneGroups)}};
          if (hasOffsets)
            registerRow["byte_offset_by_lane"] = std::move(byteOffsets);
          registerRows.push_back(std::move(registerRow));
        }
      std::map<std::pair<int64_t, int64_t>, int64_t> histogram;
      int64_t dynamic = 0;
      for (const auto &source : shared)
        for (const auto &slot : source.second) {
          const auto &uses = slot.second;
          ++histogram[{uses.slots, uses.waves}];
          dynamic += uses.slots;
        }
      llvm::json::Array multiplicity;
      for (auto [geometry, count] : histogram)
        multiplicity.push_back(llvm::json::Object{{"physical_slots_per_predicate", geometry.first},
                                                {"waves_per_predicate", geometry.second},
                                                {"predicate_coordinates", count}});
      row["runtime_mask_sharing"] = llvm::json::Object{
          {"statically_inactive_slots", never}, {"statically_active_slots", always},
          {"data_dependent_slots", dynamic}, {"distinct_predicate_coordinates", groups},
          {"multiplicity", std::move(multiplicity)}, {"data_values_used", false}};
      if (uniqueStore) {
        row["element_bytes"] = int64_t(bytes);
        row["runtime_store_ownership"] = llvm::json::Object{
            {"scope", "canonical-buffer-store-physical-slots-v1"},
            {"skipped_replica_slots", duplicateOwners},
            {"free_register_bits", int64_t(freeRegs)},
            {"free_lane_bits", int64_t(freeLanes)},
            {"free_wave_bits", int64_t(freeWarps)},
            {"wave_count", int64_t(warps)}, {"register_count", int64_t(registers)},
            {"lane_count", int64_t(lanes)}, {"absolute_price", false}};
      }
      row["runtime_predicate_lanes"] = std::move(registerRows);
      row["runtime_predicate_groups"] = std::move(groupRows);
    };
    for (unsigned w = 0; w < warps; ++w)
      for (unsigned r = 0; r < registers; ++r)
        for (unsigned l = 0; l < lanes; ++l) {
          // The current HCU store implementation predicates duplicate threads
          // and skips duplicate register vectors. Match that pure ownership
          // contract, without running lowering. Ordinary loads retain replicas.
          if ((r & freeRegs) || (l & freeLanes) || (w & freeWarps)) {
            // Free input bits map to identical logical coordinates. Loop
            // order guarantees the canonical slot was already evaluated.
            if (!uniqueStore)
              if (auto owner = at(w & ~freeWarps, l & ~freeLanes, r & ~freeRegs))
                record(w, l, r, *owner);
            continue;
          }
          auto point = logicalPoint(w, l, r);
          if (point.size() != unsigned(type.getRank())) continue;
          bool columnEnabled = true;
          if (rowAddress) {
            unsigned remaining = 64;
            auto predicate = evaluator.predicateSlot(mask, point, remaining);
            if (predicate.possible && !proveRowPredicate(point, predicate)) {
              fail("column mask must use the same runtime row predicate"); return;
            }
            columnEnabled = predicate.possible;
            auto mode = columnEnabled ? ColumnMask::RowPredicate : ColumnMask::Disabled;
            auto &known = columnMasks[point[1]];
            if (known != ColumnMask::Unseen && known != mode) {
              fail("runtime row predicate requires a row-invariant static column prefix"); return;
            }
            known = mode;
          } else if (mask && !groupedPredicate) {
            if (useUniformGuard) {
              auto masked = evaluator.conditionalLoadMask(mask, point, guard);
              if (!masked) {
                fail(includesSignedPrefix(guard)
                    ? "runtime mask has no proved uniform predicate or signed prefix"
                    : "runtime mask is not a known mask with one CTA-uniform guard"); return;
              }
              if (!masked->staticActive) continue;
              if (masked->guard) {
                if (assumedGuard && (assumedGuard->guard != masked->guard ||
                    assumedGuard->signedPrefix != masked->signedPrefix)) {
                  fail("load coordinates use different runtime guards"); return;
                }
                assumedGuard = masked;
                if (!isActiveLoadGuard(guard)) continue;
              }
            } else {
              auto known = evaluator.integer(mask, point);
              if (!known) {
                // Bound the optional store inventory like the consumer.
                // A missing mask remains a failed access for the calendar.
                if (exportThreadWork && (!isStore ||
                    (bufferOffsets && uniqueStore && lanes == 64 && points <= 65536)))
                  describeRuntimeMask();
                fail("runtime/data-dependent mask is unknown"); return;
              }
              if (known->isZero()) continue;
            }
          }
          auto address = bufferOffsets ? evaluator.bufferPointer(ptr, bufferOffsets, point, bytes)
                                       : addressEvaluator.pointer(ptr, point);
          if (!address && bufferOffsets) {
            auto translation = evaluator.bufferTranslation(bufferOffsets, point);
            if (translation && translation->origin &&
                (!uniformBufferOrigin || uniformBufferOrigin == translation->origin)) {
              const unsigned alignment = std::lcm(segmentBytes, std::max(1u, maxLaneAccessBytes));
              const unsigned zeros = std::min(31u, evaluator.scalarZeroBits(translation->origin));
              if (((uint64_t{1} << zeros) * bytes) % alignment == 0) {
                // The translated lanes contribute only when their actual raw
                // offsets fit the descriptor. Diagnostic replays can supply
                // that condition explicitly when the SSA cannot prove it.
                bool inRange = evaluator.withinBufferDescriptor(*translation, bytes);
                if (inRange || allocationFitsDescriptor || validUniformBufferTranslation) {
                  address = evaluator.bufferAddress(ptr, translation->displacement, bytes);
                  if (address) {
                    uniformBufferOrigin = translation->origin;
                    provedTranslationAlignment = alignment;
                    usedAllocationRange |= !inRange && allocationFitsDescriptor;
                    translationRequiresValidRange |= !inRange && !allocationFitsDescriptor;
                    ++translatedSlots;
                  }
                }
              }
            }
          }
          if (address && address->anchor) {
            const auto &anchor = addressEvaluator.anchor(address->anchor);
            if (anchor.bits < 64) {
              const uint64_t step = anchor.scale & -anchor.scale;
              auto combined = foldModularPointerAddend(
                  address->modularResidue.value_or(0), address->elements, step);
              if (combined) {
                address->elements = *combined;
                ++rotationCompatibleSlots;
              } else if (address->modularResidue) {
                fail("modular address addend crosses an aligned block"); return;
              }
              modularRotation |= address->modularResidue.has_value();
            }
          }
          int64_t offset;
          if (!address || llvm::MulOverflow(address->elements, int64_t(bytes), offset)) {
            fail(bufferOffsets ? "active buffer offset or resource range is unresolved" :
                 "address/stride/program-id/loop-index is unknown or overflows");
            return;
          }
          if (rowAddress) {
            auto expected = __int128(rowAddress->origin) + __int128(point[0]) * rowAddress->pitch +
                            __int128(point[1]) * bytes;
            if (address->anchor || offset != expected) {
              fail("runtime row predicate lacks a matching row-strided buffer address"); return;
            }
          }
          // Segment boundaries require a proved base alignment. Never pretend
          // the allocation starts at zero when only a pointer is known.
          if (!pointerRoot || pointerRoot != address->root) {
            auto argument = dyn_cast<BlockArgument>(address->root);
            auto function = argument ? dyn_cast<tt::FuncOp>(argument.getOwner()->getParentOp()) : tt::FuncOp();
            auto alignment = function ? function.getArgAttrOfType<IntegerAttr>(
                argument.getArgNumber(), "tt.divisibility") : IntegerAttr();
            // Every byte address is aligned to one byte. Expose relative byte
            // geometry only for this explicitly selected direct source load.
            // This does not establish a vector width or actual base phase.
            const bool tautologicalByte = diagnostic && diagnostic->directEntryByte &&
                !alignment && segmentBytes == 1 && function &&
                !function.getArgAttr(argument.getArgNumber(), "tt.divisibility") &&
                argument.getOwner() == &function.getBody().front() &&
                isa<tt::PointerType>(argument.getType()) && ptr == address->root &&
                isa<tt::hcugpu::BufferLoadOp>(op);
            if (!tautologicalByte && (!alignment || alignment.getInt() < segmentBytes ||
                alignment.getInt() % segmentBytes != 0)) {
              fail("base alignment insufficient to determine segment boundaries"); return;
            }
            if (pointerRoot) { fail("multiple pointer roots in one access"); return; }
            pointerRoot = address->root;
            baseAlignment = tautologicalByte ? 1 : alignment.getInt();
            if (tautologicalByte)
              row["diagnostic_tautological_base_alignment"] = true;
          }
          if (offset > INT64_MAX - int64_t(bytes)) { fail("address extent overflow"); return; }
          if (address->anchor) {
            const auto &anchor = addressEvaluator.anchor(address->anchor);
            bool fullWidth = anchor.usesFullWidthTranslation();
            if (fullWidth && !fullWidthGlobalPointers) {
              fail("full-width symbolic translation requires gfx936 global pointers"); return;
            }
            if (fullWidth && (!llvm::isPowerOf2_32(bytes) || baseAlignment % bytes)) {
              fail("full-width symbolic translation requires naturally aligned elements"); return;
            }
            if (usedAnchors.insert(address->anchor).second) {
              uint64_t elementStep = anchor.extent || fullWidth
                  ? (anchor.scale & -anchor.scale)
                  : std::gcd(anchor.scale, uint64_t{1} << anchor.bits);
              if (elementStep > (fullWidth ? uint64_t(INT64_MAX) : UINT64_MAX) / bytes) {
                fail("symbolic address translation alignment may overflow"); return;
              }
              uint64_t step = elementStep * bytes;
              unsigned alignment = std::lcm(segmentBytes, std::max(1u, maxLaneAccessBytes));
              if (step % alignment) {
                fail("symbolic address translation lacks segment and lane-width alignment");
                return;
              }
              translationGcdBytes = std::gcd(translationGcdBytes, step);
            }
            if (anchor.extent) {
              auto [lo, hi] = *anchor.extent;
              if (__int128(lo) * bytes + offset < INT64_MIN ||
                  __int128(hi) * bytes + offset + bytes - 1 > INT64_MAX) {
                fail("bounded symbolic address extent may overflow"); return;
              }
            } else if (!fullWidth) {
              const auto span = (__int128{1} << (anchor.bits - 1)) * bytes;
              if (offset < INT64_MIN + span || offset > INT64_MAX - span) {
                fail("symbolic address extent may overflow"); return;
              }
            }
            fullWidthSlots += fullWidth;
          }
          ++activeCanonical;
          record(w, l, r, Offset{address->anchor, offset});
          if (exportThreadWork && groupedLaneActive(l) &&
              (!rowAddress || (columnEnabled && rowActivity->enabled(point[0]))))
            uniqueOffsets.emplace_back(address->anchor, offset);
        }
    if (groupedPredicate) {
      const auto first = at(0, 0, 0);
      if (!first || first->first || first->second < 0 || first->second % 16 ||
          first->second > INT64_MAX - int64_t(bytes) * lanes ||
          baseAlignment % 16 || translatedSlots || modularRotation ||
          (bytes * groupLanes) % 16) {
        fail("grouped buffer predicate requires a naturally aligned packet with known offsets");
        return;
      }
      for (unsigned l = 0; l < lanes; ++l) {
        if (at(0, l, 0) != Offset{0, first->second + int64_t(bytes) * l}) {
          fail("grouped buffer predicate requires contiguous physical lane addresses");
          return;
        }
      }
      row["buffer_grouped_predicate"] = llvm::json::Object{
          {"group_lanes", int64_t(groupLanes)},
          {"active_groups", int64_t(predicateActivity->activeGroups)},
          {"fills_nonzero", bool(other && !matchPattern(other, m_Zero()) &&
                                  !matchPattern(other, m_AnyZeroFloat()))}};
      auto proveGroupSelection = [&]() -> std::optional<unsigned> {
        auto proved = predicate_proof::proveRankSelection(
            predicateSource, lanes / groupLanes, invariantEvaluator);
        if (!proved)
          return std::nullopt;
        for (unsigned l = 0; l < lanes; ++l) {
          unsigned remaining = 64;
          auto slot = invariantEvaluator.predicateSlot(mask, logicalPoint(0, l, 0), remaining);
          if (!slot.possible || slot.source != predicateSource ||
              slot.coordinate != Point{l / groupLanes})
            return std::nullopt;
        }
        return proved;
      };
      std::optional<unsigned> proved;
      if (accessCache) {
        auto &entry = accessCache->groupSelections[op];
        if (entry.source != predicateSource)
          entry = {predicateSource, proveGroupSelection()};
        proved = entry.activeGroups;
      } else
        proved = proveGroupSelection();
      if (proved)
        (*row.getObject("buffer_grouped_predicate"))["proved_active_groups"] = int64_t(*proved);
    }
    int64_t activeColumns = 0;
    if (rowAddress) {
      auto firstInactive = llvm::find(columnMasks, ColumnMask::Disabled);
      activeColumns = std::distance(columnMasks.begin(), firstInactive);
      if (!activeColumns ||
          !llvm::all_of(llvm::make_range(columnMasks.begin(), firstInactive),
                        [](ColumnMask mode) { return mode == ColumnMask::RowPredicate; }) ||
          !llvm::all_of(llvm::make_range(firstInactive, columnMasks.end()),
                        [](ColumnMask mode) { return mode == ColumnMask::Disabled; })) {
        fail("runtime row predicate requires a row-invariant static column prefix"); return;
      }
    }
    // The relative offsets describe a bijective rotation in one ring.
    // Cross-anchor and static-vs-rotated aliasing need a separate proof.
    if (modularRotation && (rotationCompatibleSlots != activeCanonical || usedAnchors.size() != 1)) {
      fail("modular address rotation requires one common anchor"); return;
    }
    // A shift by whole segments is a bijection on the segment ring. Use this
    // only for a common shift, without treating relative offsets as addresses
    // that can be compared with offsets from other accesses.
    if (fullWidthSlots && (fullWidthSlots != activeCanonical || usedAnchors.size() != 1)) {
      fail("full-width symbolic translation requires one common anchor"); return;
    }
    if (translatedSlots && translatedSlots != activeCanonical) {
      fail("uniform buffer translation requires one origin for all active accesses"); return;
    }
    unsigned laneElements = maxLaneAccessBytes / bytes;
    if (vectorCaps) {
      auto cap = vectorCaps->lookup(op);
      if (!cap) {
        fail("HCU AxisInfo did not establish a memory vector width"); return;
      }
      row["hcu_axis_vector_cap_elements"] = int64_t(cap);
      laneElements = std::min(laneElements, cap);
    }
    unsigned vector = 1;
    for (unsigned candidate = 2; candidate <= laneElements &&
                                  candidate <= registers; candidate *= 2) {
      if (registers % candidate) break;
      if ((!active && !bufferOffsets) || baseAlignment % (candidate * bytes)) break;
      bool valid = true;
      for (unsigned w = 0; w < warps && valid; ++w)
        for (unsigned l = 0; l < lanes && valid; ++l)
          for (unsigned r = 0; r < registers && valid; r += candidate) {
            const auto &first = at(w, l, r);
            for (unsigned n = 0; n < candidate; ++n) {
              const auto &part = at(w, l, r + n);
              if (bool(first) != bool(part) ||
                  (first && (first->second % int64_t(candidate * bytes) != 0 ||
                             first->second > INT64_MAX - int64_t(n * bytes) ||
                             part->first != first->first ||
                             part->second != first->second + int64_t(n * bytes)))) {
                valid = false;
                break;
              }
            }
          }
      if (!valid) break;
      vector = candidate;
    }
    if (bufferOffsets && vectorCaps && vector != vectorCaps->lookup(op)) {
      fail("buffer address or mask geometry does not match the static vector width"); return;
    }
    if (rowAddress && vector != 1) {
      fail("row activity scenario requires scalar 2-byte lane requests"); return;
    }
    // Because offsets are generated in elements, their equal-width byte
    // ranges either coincide or are disjoint. Deduplicate starts to count
    // bytes, and enumerate only segments touched by each byte range.
    auto deduplicate = [](auto &values) {
      llvm::sort(values);
      values.erase(std::unique(values.begin(), values.end()), values.end());
    };
    auto segmentOf = [segmentBytes](int64_t byte) {
      auto segment = byte / int64_t(segmentBytes);
      return segment - (byte < 0 && byte % segmentBytes != 0);
    };
    uint64_t segments = 0, repeatedBytes = 0;
    int64_t accessBatchCount = 0;
    llvm::json::Array batches;
    std::vector<llvm::SmallVector<BufferPacketGeometry>> bufferPackets(
        bufferOffsets && lanes == 64 ? warps : 0);
    for (unsigned w = 0; w < warps; ++w)
      for (unsigned r = 0; r < registers; r += vector) {
        llvm::SmallVector<Offset, 64> offsets, touchedSegments;
        uint64_t activeLanes = 0, laneMask = 0;
        int64_t slots = 0;
        std::optional<std::pair<unsigned, int64_t>> firstLaneAddress;
        std::optional<int64_t> laneStride;
        bool constantLaneStride = true;
        RelativeWaveStride activeStride;
        for (unsigned l = 0; l < lanes; ++l) {
          std::optional<Offset> firstActive;
          for (unsigned n = 0; n < vector; ++n)
            if (auto address = at(w, l, r+n)) {
              if (!groupedLaneActive(l))
                continue;
              if (rowAddress) {
                auto relative = address->second - rowAddress->origin;
                if (!rowActivity->enabled(relative / rowAddress->pitch) ||
                    relative % rowAddress->pitch >= activeColumns * bytes)
                  continue;
              }
              if (!firstActive)
                firstActive = address;
              ++slots;
              if (!priceKeysOnly) {
                offsets.push_back(*address);
                auto last = segmentOf(address->second + bytes - 1);
                for (int64_t segment = segmentOf(address->second); segment <= last; ++segment)
                  touchedSegments.emplace_back(address->first, segment);
              }
            }
          activeLanes += firstActive.has_value();
          if (scenario.reportWaveStride && firstActive)
            activeStride.observe(l, firstActive->first, firstActive->second);
          auto issued = rowAddress || groupedPredicate ? at(w, l, r) : firstActive;
          if (!bufferPackets.empty() && issued) {
            laneMask |= uint64_t{1} << l;
            const auto [anchor, byte] = *issued;
            constantLaneStride &= !anchor;
            if (!firstLaneAddress) {
              firstLaneAddress.emplace(l, byte);
            } else {
              const auto [firstLane, firstAddress] = *firstLaneAddress;
              const int64_t laneDelta = l - firstLane;
              const int64_t byteDelta = byte - firstAddress;
              if (!laneStride)
                laneStride = byteDelta / laneDelta;
              constantLaneStride &= byteDelta == *laneStride * laneDelta;
            }
          }
        }
        if (!slots && (!bufferOffsets || (uniqueStore && (r & freeRegs))))
          continue;
        ++accessBatchCount;
        std::optional<int64_t> origin;
        if (!bufferPackets.empty()) {
          if (constantLaneStride && laneStride) {
            const auto [firstLane, firstAddress] = *firstLaneAddress;
            origin = firstAddress - firstLane * *laneStride;
          }
          bufferPackets[w].push_back({laneMask, origin, laneStride, int64_t(r / vector)});
        }
        if (priceKeysOnly)
          continue;
        deduplicate(offsets);
        deduplicate(touchedSegments);
        auto uniqueBytes = offsets.size() * bytes;
        repeatedBytes += uniqueBytes;
        segments += touchedSegments.size();
        llvm::json::Object batch{{"warp",int64_t(w)},{"register_group",int64_t(r/vector)},
            {"active_lanes",int64_t(activeLanes)},{"active_element_slots",slots},
            {"unique_bytes",int64_t(uniqueBytes)},{"covered_segments",int64_t(touchedSegments.size())}};
        if (scenario.reportWaveStride && activeStride.regular && activeStride.stride)
          batch["relative_active_lane_stride_bytes"] = *activeStride.stride;
        if (!bufferPackets.empty()) {
          batch["active_lane_mask_hex"] = llvm::utohexstr(laneMask, true);
          if (origin)
            batch["lane_address_stride_bytes"] = *laneStride;
        }
        if (usedAnchors.empty()) {
          llvm::json::Array relativeSegments;
          relativeSegments.reserve(touchedSegments.size());
          for (auto [anchor, segment] : touchedSegments) relativeSegments.push_back(segment);
          batch["relative_segments"] = std::move(relativeSegments);
        } else {
          llvm::json::Array pairs;
          pairs.reserve(touchedSegments.size());
          // Distinct residues cannot alias under translations that are all
          // multiples of the same number of segments.
          int64_t period = translationGcdBytes / segmentBytes;
          llvm::SmallDenseMap<int64_t, unsigned, 32> residueAnchors;
          bool disjoint = true;
          for (auto [anchor, segment] : touchedSegments) {
            pairs.push_back(llvm::json::Array{int64_t(anchor), segment});
            auto residue = segment % period;
            auto [found, inserted] = residueAnchors.try_emplace(
                residue < 0 ? residue + period : residue, anchor);
            disjoint &= inserted || found->second == anchor;
          }
          batch["relative_anchor_segments"] = std::move(pairs);
          batch["segment_count_independent_of_anchor_overlap"] = disjoint;
        }
        batches.push_back(std::move(batch));
      }
    if (!bufferPackets.empty()) {
      auto geometry = describeBufferBatchGeometry(bufferPackets, vector * bytes);
      auto pattern = geometry.getString("lane_pattern");
      if (rowAddress) {
        auto addresses = [&](unsigned w, unsigned p, unsigned l) { return at(w, l, p); };
        auto basis = describeFullBufferBasis(warps, registers, addresses);
        if (pattern != "full" || !basis ||
            basis->getInteger("first_relative_byte").value_or(-1) != rowAddress->origin) {
          fail("row activity scenario requires a complete separable buffer batch"); return;
        }
        geometry["lane_pattern"] = "row-predicate";
        geometry["packet_order"] = "address-basis";
        geometry["packets_per_stripe"] = 1;
        geometry["address_basis"] = std::move(*basis);
        if (activeColumns != type.getDimSize(1))
          geometry["row_prefix_columns"] = activeColumns;
        row["buffer_row_activity"] = llvm::json::Object{
            {"pitch_bytes", rowAddress->pitch}, {"rows", type.getDimSize(0)},
            {"active_columns", activeColumns},
            {"active_rows_per_64", int64_t(rowActivity->activeRowsPer64)},
            {"pattern", rowActivity->spread ? "spread" : "cluster"},
            {"target_data_values_used", false}};
      } else if (pattern == "full" && (!geometry.get("packet_order") || diagnostic)) {
        auto addresses = [&](unsigned w, unsigned p, unsigned l) { return at(w, l, p * vector); };
        if (auto basis = describeFullBufferBasis(warps, registers / vector, addresses))
          geometry["address_basis"] = std::move(*basis);
      } else if (pattern && pattern != "full" && pattern != "zero" &&
                 geometry.getInteger("packets_per_wave") == 1) {
        auto addresses = [&](unsigned w, unsigned l) { return at(w, l, 0); };
        if (auto compact = describeCompactBufferMask(bufferPackets, vector * bytes, addresses))
          geometry["compact_mask"] = std::move(*compact);
        if (auto basis = describeSingleWaveBufferBasis(bufferPackets, addresses))
          geometry["single_wave_address_basis"] = std::move(*basis);
      }
      if (uniqueStore && !freeRegs) {
        const unsigned packetCount = registers / vector;
        const bool laneReplicaStore = bytes == 4 && vector == 1 && !mask &&
                                      freeLanes && !freeWarps && registers > 1;
        const bool waveReplicaStore = freeWarps && !freeLanes &&
            llvm::all_of(llvm::enumerate(bufferPackets), [&](auto indexed) {
              const auto [wave, packets] = indexed;
              const uint64_t ownerMask = wave & freeWarps ? 0 : UINT64_MAX;
              return packets.size() == packetCount &&
                     llvm::all_of(packets, [&](const auto &packet) {
                       return packet.lanes == ownerMask;
                     });
            });
        if (laneReplicaStore || waveReplicaStore) {
          // All physical waves issue. The backend redirects replicas to the
          // masked offset, so only canonical slots can supply address evidence.
          auto addresses = [&](unsigned w, unsigned p, unsigned l) {
            return at(w & ~freeWarps, l & ~freeLanes, p * vector);
          };
          if (auto basis = describeFullBufferBasis(warps, packetCount, addresses))
            geometry["canonical_store_address_basis"] = std::move(*basis);
        }
      }
      if (!rowAddress && !groupedPredicate &&
          (pattern == "other" || pattern == "mixed" || diagnostic)) {
        auto addresses = [&](unsigned w, unsigned p, unsigned l) { return at(w, l, p * vector); };
        if (auto offsets = describeStaticPacketOffsets(bufferPackets, registers / vector,
                                                        vector * bytes, uniqueStore, addresses))
          geometry["static_packet_offsets"] = std::move(*offsets);
      }
      if (!rowAddress && !groupedPredicate && usedAnchors.empty() && !translatedSlots &&
          baseAlignment >= 16 && baseAlignment % 16 == 0) {
        auto origin = geometry.getInteger("first_relative_byte");
        auto order = geometry.getString("packet_order");
        auto addresses = [&](unsigned w, unsigned p, unsigned l) { return at(w, l, p * vector); };
        if (pattern == "full" && origin && *origin >= 0 && *origin % 16 &&
            *origin % (vector * bytes) == 0 &&
            (order == "wave-major" || order == "packet-major" || order == "either")) {
          if (auto basis = describeFullBufferBasis(warps, registers / vector, addresses);
              basis && basis->getInteger("first_relative_byte") == origin)
            geometry["regular_phase_basis"] = std::move(*basis);
        } else if (pattern && pattern != "full" && pattern != "zero" &&
                   (!order || (origin && *origin >= 0 && *origin % 16)) &&
                   !geometry.get("static_packet_offsets")) {
          // A named partial mask does not ensure adjacent packet order.
          // Keep exact owner/packet offsets for the fallback, including every
          // masked slot, with canonical-store collision checks unchanged.
          if (auto offsets = describeStaticPacketOffsets(bufferPackets, registers / vector,
                                                          vector * bytes, uniqueStore, addresses))
            geometry["nonordinary_static_packet_offsets"] = std::move(*offsets);
        }
      }
      // Preserve the original physical owner mask and register packet order
      // independently of the named regular mask pattern. A later price
      // fallback can reconstruct exact offsets from the already proved
      // adjacent packet order or full separable basis. This bounded roster
      // includes completely masked waves, without duplicating byte arrays.
      auto packetCount = geometry.getInteger("packets_per_wave");
      auto order = geometry.getString("packet_order");
      if (priceKeysOnly && uniqueStore && !rowAddress && !groupedPredicate && usedAnchors.empty() && !translatedSlots &&
          baseAlignment >= 16 && baseAlignment % 16 == 0 && packetCount && *packetCount > 0 &&
          warps * *packetCount <= 64 && pattern != "zero" && !geometry.get("static_packet_offsets") &&
          (order == "wave-major" || order == "packet-major" || order == "either" || geometry.get("address_basis"))) {
        llvm::json::Array physical;
        for (auto [wave, groups] : llvm::enumerate(bufferPackets))
          for (auto [packet, group] : llvm::enumerate(groups)) {
            llvm::json::Object item{{"wave", int64_t(wave)}, {"packet", int64_t(packet)},
                {"register_group", group.registerGroup}, {"lane_mask_hex", llvm::utohexstr(group.lanes, true)}};
            if (group.firstByte && group.laneStride) {
              item["first_relative_byte"] = *group.firstByte;
              item["lane_stride_bytes"] = *group.laneStride;
            }
            physical.push_back(std::move(item));
          }
        geometry["ordinary_store_physical_packets"] = std::move(physical);
      }
      row["buffer_batch_geometry"] = std::move(geometry);
    }
    deduplicate(uniqueOffsets);
    uint64_t activeThreads = 0, minWork = 0, maxThread = 0, minRun = 0, maxRun = 0;
    llvm::json::Array workRows;
    for (auto [index, work] : llvm::enumerate(threads)) {
      if (!work.active || !groupedLaneActive(index % lanes)) continue;
      ++activeThreads;
      minWork = minWork ? std::min(minWork, work.active) : work.active;
      maxThread = std::max(maxThread, work.active);
      minRun = minRun ? std::min(minRun, work.longest) : work.longest;
      maxRun = std::max(maxRun, work.longest);
      workRows.push_back(llvm::json::Object{{"warp",int64_t(index/lanes)},{"lane",int64_t(index%lanes)},
          {"active_element_slots",int64_t(work.active)},
          {"longest_forward_contiguous_register_run",int64_t(work.longest)}});
    }
    row["available"] = true;
    row["mask_known"] = !assumedGuard && !rowAddress && !groupedPredicate;
    if (assumedGuard)
      row[assumedGuard->signedPrefix ? "signed_prefix_scenario" : "uniform_guard_scenario"] =
          isActiveLoadGuard(guard) ? "active" : "inactive";
    row["element_bytes"] = int64_t(bytes);
    if (groupedPredicate)
      active = uint64_t(predicateActivity->activeGroups) * groupLanes * warps;
    row["active_element_slots"] = rowAddress
        ? type.getDimSize(0) / 64 * rowActivity->activeRowsPer64 * activeColumns
        : int64_t(active);
    if (exportThreadWork)
      row["unique_logical_bytes"] = int64_t(uniqueOffsets.size() * bytes);
    if (!priceKeysOnly) {
      row["batch_bytes"] = int64_t(repeatedBytes);
      row["batch_segment_count"] = int64_t(segments);
    }
    row["access_batches"] = accessBatchCount;
    if (exportThreadWork) {
      row["max_elements_per_thread"] = int64_t(maxThread);
      row["active_threads"] = int64_t(activeThreads);
      row["inactive_threads"] = int64_t(warps*lanes-activeThreads);
      row["min_elements_per_active_thread"] = int64_t(minWork);
      row["mean_elements_per_active_thread"] = activeThreads ? double(active)/activeThreads : 0.;
      row["mean_elements_per_thread"] = double(active)/(warps*lanes);
      row["min_longest_forward_contiguous_run_active_thread"] = int64_t(minRun);
      row["max_longest_forward_contiguous_run_active_thread"] = int64_t(maxRun);
      row["thread_work"] = std::move(workRows);
    }
    if (!priceKeysOnly)
      row["batches"] = std::move(batches);
    row["pointer_argument"] = nullptr;
    if (auto argument = dyn_cast_or_null<BlockArgument>(pointerRoot))
      row["pointer_argument"] = int64_t(argument.getArgNumber());
    row["base_alignment_bytes"] = int64_t(baseAlignment);
    row["vector_elements"] = int64_t(vector);
    row["max_lane_access_bytes"] = int64_t(maxLaneAccessBytes);
    row["batch_policy"] = "contiguous-aligned-register-groups-per-wave; geometry-not-ISA";
    if (translatedSlots)
      row["buffer_uniform_translation"] = llvm::json::Object{
          {"alignment_bytes", int64_t(provedTranslationAlignment)},
          {"descriptor_range_conditioned", translationRequiresValidRange},
          {"absolute_offsets_known", false},
          {"cross_cta_aliasing_proved", false}};
    if (usedAllocationRange)
      (*row.getObject("buffer_uniform_translation"))["descriptor_range_from_source_allocation"] = true;
    if (!usedAnchors.empty()) {
      row["symbolic_anchors"] = int64_t(usedAnchors.size());
      row["symbolic_translation_gcd_bytes"] = int64_t(translationGcdBytes);
      row["symbolic_byte_and_segment_policy"] = "count offsets within each anchor; all anchors disjoint";
      if (modularRotation)
        row["modular_segment_rotation"] = true;
      if (fullWidthSlots)
        row["full_width_modular_translation"] = true;
    }
    row["loop_multiplicity_applied"] = false;
    appendRow();
  });
  return accesses;
}

llvm::json::Array analyzeEarlyAccess(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    unsigned segmentBytes, uint64_t pointBudget, unsigned maxLaneAccessBytes,
    const EarlyLayoutScenario &scenario, bool canonicalStores,
    const EarlyMemoryVectorCaps *vectorCaps, bool scalarMemory,
    bool symbolicLoads, UniformLoadGuard guard, bool exportThreadWork,
    bool validUniformBufferTranslation, const BufferRowActivity *rowActivity,
    const BufferPredicateActivity *predicateActivity,
    EarlyAccessCache *accessCache) {
  return analyzeEarlyAccessImpl(module, context, operationIds, segmentBytes,
      pointBudget, maxLaneAccessBytes, scenario, canonicalStores, vectorCaps,
      scalarMemory, symbolicLoads, guard, exportThreadWork,
      validUniformBufferTranslation, rowActivity, predicateActivity, accessCache, nullptr);
}

llvm::json::Array analyzeEarlyAccessWithOptions(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    unsigned segmentBytes, uint64_t pointBudget, unsigned maxLaneAccessBytes,
    const EarlyLayoutScenario &scenario, bool canonicalStores,
    const EarlyMemoryVectorCaps *vectorCaps, bool scalarMemory,
    bool symbolicLoads, UniformLoadGuard guard, bool exportThreadWork,
    bool validUniformBufferTranslation, const BufferRowActivity *rowActivity,
    const BufferPredicateActivity *predicateActivity,
    EarlyAccessCache *accessCache, bool literalTrueScalarMask) {
  return analyzeEarlyAccessImpl(module, context, operationIds, segmentBytes,
      pointBudget, maxLaneAccessBytes, scenario, canonicalStores, vectorCaps,
      scalarMemory, symbolicLoads, guard, exportThreadWork,
      validUniformBufferTranslation, rowActivity, predicateActivity, accessCache, nullptr, literalTrueScalarMask);
}

llvm::json::Object analyzeEarlyMemoryObligation(
    mlir::ModuleOp module, llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::StringRef scenarioJSON, unsigned operationID, unsigned segmentBytes,
    unsigned maxLaneAccessBytes, llvm::StringRef relativeAlignmentMode,
    bool enforceAxisVectorCaps, bool exportThreadWork, uint64_t pointBudget) {
  using namespace mlir;
  llvm::json::Object report{{"schema", "early-memory-obligation-v1"},
      {"available", false}, {"read_only", true}, {"passes_executed", 0},
      {"score_available", false}, {"hardware_transactions_claimed", false},
      {"operation_visits_claimed", false}, {"runtime_tensor_contents_used", false},
      {"operation", int64_t(operationID)}, {"pipeline_stage", declaredStage},
      {"canonical_stores", true}, {"enforce_axis_vector_caps", enforceAxisVectorCaps},
      {"point_budget", int64_t(pointBudget)}, {"segment_bytes", int64_t(segmentBytes)},
      {"max_lane_access_bytes", int64_t(maxLaneAccessBytes)},
      {"relative_alignment_mode", relativeAlignmentMode}};
  auto fail = [&](llvm::StringRef reason) {
    report["failure"] = reason.str();
    return std::move(report);
  };
  if (declaredStage != layoutTuningStage || mlir::failed(mlir::verify(module)))
    return fail("invalid early memory-obligation input or stage");
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  auto lanes = module->getAttrOfType<IntegerAttr>("ttg.threads-per-warp");
  if (!target || target.getValue() != "hip:gfx936" || !lanes || lanes.getInt() != 64)
    return fail("memory obligation requires gfx936 wave64 ownership");
  const bool directByte = relativeAlignmentMode == "direct-entry-byte";
  if ((relativeAlignmentMode != "proved" && !directByte) ||
      (directByte && (segmentBytes != 1 || enforceAxisVectorCaps)) ||
      !segmentBytes || segmentBytes > 4096 || !llvm::isPowerOf2_32(segmentBytes) ||
      !maxLaneAccessBytes || maxLaneAccessBytes > 16 || !llvm::isPowerOf2_32(maxLaneAccessBytes) ||
      !pointBudget || pointBudget > 65536)
    return fail("invalid diagnostic alignment, vector cap or ownership budget");
  LayoutExecutionContext context(module, executionContext);
  if (!context.valid())
    return fail(context.failure());
  std::string input;
  llvm::raw_string_ostream inputStream(input);
  module.print(inputStream, mlir::OpPrintingFlags().assumeVerified());
  llvm::SHA256 inputHash, contextHash;
  inputHash.update(input);
  contextHash.update(executionContext);
  report["input_sha256"] = llvm::toHex(inputHash.final(), true);
  report["execution_context_sha256"] = llvm::toHex(contextHash.final(), true);
  llvm::DenseMap<Operation *, unsigned> operationIDs;
  Operation *operation = nullptr;
  module.walk<mlir::WalkOrder::PreOrder>([&](Operation *op) {
    unsigned id = operationIDs.size();
    operationIDs[op] = id;
    if (id == operationID)
      operation = op;
  });
  if (!operation || !isa<tt::LoadOp, tt::StoreOp, tt::hcugpu::BufferLoadOp,
                          tt::hcugpu::BufferStoreOp>(operation))
    return fail("operation is not a supported ordinary load/store");
  if (directByte) {
    auto buffer = dyn_cast<tt::hcugpu::BufferLoadOp>(operation);
    auto memory = tt::HCU::describeMemoryAccess(operation);
    auto pointer = buffer && memory ? dyn_cast<BlockArgument>(memory->pointer) : BlockArgument();
    auto function = pointer ? dyn_cast<tt::FuncOp>(pointer.getOwner()->getParentOp()) : tt::FuncOp();
    if (!pointer || !function || pointer.getOwner() != &function.getBody().front() ||
        !isa<tt::PointerType>(pointer.getType()))
      return fail("direct-entry-byte mode requires a direct buffer load argument root");
  }
  EarlyLayoutScenario scenario;
  std::string scenarioFailure;
  if (!readEarlyLayoutScenario(module, context, operationIDs, executionContext,
                               scenarioJSON, scenario, scenarioFailure))
    return fail(scenarioFailure);
  if (!scenario.programId)
    return fail("a bound CTA scene is required");
  auto scene = llvm::json::parse(scenarioJSON);
  if (!scene) {
    llvm::consumeError(scene.takeError());
    return fail("invalid diagnostic scenario document");
  }
  report["scenario"] = std::move(*scene);
  auto caps = enforceAxisVectorCaps ? getEarlyMemoryVectorCaps(module) : EarlyMemoryVectorCaps{};
  const EarlyMemoryObligationMode diagnostic{operation, directByte};
  auto rows = analyzeEarlyAccessImpl(module, context, operationIDs, segmentBytes, pointBudget,
      maxLaneAccessBytes, scenario, true, enforceAxisVectorCaps ? &caps : nullptr,
      false, false, UniformLoadGuard::Unknown, exportThreadWork, false, nullptr, nullptr,
      nullptr, &diagnostic);
  if (rows.size() != 1 || !rows.front().getAsObject())
    return fail("single-operation memory diagnostic did not return its exact roster");
  const auto &row = *rows.front().getAsObject();
  if (row.getInteger("operation") != int64_t(operationID))
    return fail("memory diagnostic returned a mismatched operation identity");
  report["available"] = true;
  report["geometry_available"] = row.getBoolean("available").value_or(false);
  report["runtime_predicate_groups_available"] = row.getArray("runtime_predicate_groups") != nullptr;
  report["access"] = std::move(rows.front());
  return report;
}

#include "LayoutTuningControlFlow.h"

std::optional<EarlyStaticLoopGroups> groupEarlyStaticLoops(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    llvm::ArrayRef<int64_t> grid, int64_t total) {
  using namespace mlir;
  if (context.launchGrid() != grid)
    return std::nullopt;
  llvm::SmallVector<scf::ForOp> loops;
  bool hasCFG = false;
  module.walk([&](Operation *op) {
    hasCFG |= op->getNumSuccessors() != 0;
    if (auto loop = dyn_cast<scf::ForOp>(op))
      loops.push_back(loop);
  });
  if (hasCFG || loops.empty())
    return std::nullopt;

  EarlyStaticLoopGroups result;
  result.groupOfCTA.reserve(total);
  std::map<std::vector<int64_t>, unsigned> groups;
  for (int64_t cta = 0; cta < total; ++cta) {
    EarlyLayoutScenario scene;
    scene.programId = std::array<int64_t, 3>{
        cta % grid[0], (cta / grid[0]) % grid[1], cta / (grid[0] * grid[1])};
    IndexEvaluator evaluator(context, scene);
    std::vector<int64_t> bounds;
    bounds.reserve(3 * loops.size());
    for (auto loop : loops) {
      // A load or an unresolved enclosing IV produces no constant in this
      // scene. The repeated graph must also retain the final signed IV test.
      auto lower = evaluator.integer(loop.getLowerBound(), {});
      auto upper = evaluator.integer(loop.getUpperBound(), {});
      auto step = evaluator.integer(loop.getStep(), {});
      if (loop->hasAttr("unsignedCmp") || !lower || !upper || !step ||
          step->getSExtValue() <= 0)
        return std::nullopt;
      const auto lo = lower->getSExtValue();
      const auto hi = upper->getSExtValue();
      const auto stride = step->getSExtValue();
      const auto distance = __int128(hi) - lo;
      const auto trips = distance <= 0 ? 0 : (distance + stride - 1) / stride;
      if (trips > INT64_MAX ||
          __int128(lo) + trips * stride >
              llvm::APInt::getSignedMaxValue(lower->getBitWidth()).getSExtValue())
        return std::nullopt;
      bounds.insert(bounds.end(), {lo, hi, stride});
    }
    auto [group, added] = groups.try_emplace(std::move(bounds), groups.size());
    if (added)
      result.groupSizes.push_back(0);
    result.groupOfCTA.push_back(group->second);
    ++result.groupSizes[group->second];
  }
  return result;
}

llvm::json::Object analyzeEarlyExecutionGraph(
    mlir::ModuleOp module, const LayoutExecutionContext &context,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    const llvm::DenseMap<mlir::Value, unsigned> &valueIds,
    const EarlyLayoutScenario &scenario, bool exportDiagnosticEdges) {
  using namespace mlir;
  IndexEvaluator evaluator(context, scenario);
  llvm::json::Array loops, branches, edges, memoryOrder, unsupported, cfgPaths;
  llvm::DenseMap<Block *, unsigned> previousEffect;
  llvm::DenseMap<Block *, llvm::SmallVector<unsigned>> pendingReads;
  auto valueId = [&](Value v) { return int64_t(valueIds.lookup(v)); };
  auto opId = [&](Operation *op) { return int64_t(operationIds.lookup(op)); };
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (exportDiagnosticEdges)
      for (Value operand : op->getOperands())
        edges.push_back(llvm::json::Object{
            {"kind", "operand"}, {"value", valueId(operand)}, {"consumer", opId(op)}});
    // Parent regions and their loop/branch rows supply cross-block sequencing.
    // No alias-based independence is assumed between effects in the same block.
    if (exportDiagnosticEdges && !isMemoryEffectFree(op) && !op->hasTrait<OpTrait::IsTerminator>() &&
        !isa<ModuleOp, tt::FuncOp>(op)) {
      auto previous = previousEffect.find(op->getBlock());
      if (previous != previousEffect.end())
        memoryOrder.push_back(llvm::json::Object{
            {"before", int64_t(previous->second)}, {"after", opId(op)},
            {"alias_disambiguated", false}});
      auto load = dyn_cast<tt::LoadOp>(op);
      if ((load && !load.getIsVolatile()) || isa<tt::hcugpu::BufferLoadOp>(op)) {
        // Reads commute, even when aliasing is unknown. Do not invent a
        // dependency between independent loads that would erase latency hiding.
        pendingReads[op->getBlock()].push_back(operationIds.lookup(op));
      } else {
        for (unsigned read : pendingReads[op->getBlock()])
          memoryOrder.push_back(llvm::json::Object{
              {"before", int64_t(read)}, {"after", opId(op)},
              {"alias_disambiguated", false}});
        pendingReads[op->getBlock()].clear();
        previousEffect[op->getBlock()] = operationIds.lookup(op);
      }
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      llvm::json::Object row{{"operation", opId(op)}, {"induction", valueId(loop.getInductionVar())},
                             {"trip_count_known", false}, {"trip_count", nullptr}};
      auto a = evaluator.integer(loop.getLowerBound(), {});
      auto b = evaluator.integer(loop.getUpperBound(), {});
      auto s = evaluator.integer(loop.getStep(), {});
      if (!loop->hasAttr("unsignedCmp") && a && b && s && s->getSExtValue() > 0) {
        __int128 distance = __int128(b->getSExtValue()) - a->getSExtValue();
        __int128 step = s->getSExtValue();
        __int128 n = distance <= 0 ? 0 : (distance + step - 1) / step;
        if (n <= INT64_MAX && (!scenario.programControlFlow ||
            __int128(a->getSExtValue()) + n * step <=
                llvm::APInt::getSignedMaxValue(a->getBitWidth()).getSExtValue())) {
          row["trip_count_known"] = true;
          row["trip_count"] = int64_t(n);
        }
      }
      if (!row.getBoolean("trip_count_known").value_or(false))
        row["reason"] = "bounds/step unresolved or unsupported; no implicit one-iteration assumption";
      row["lower_bound"] = valueId(loop.getLowerBound());
      row["upper_bound"] = valueId(loop.getUpperBound());
      row["step"] = valueId(loop.getStep());
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      llvm::json::Array carried;
      auto arguments = loop.getRegionIterArgs();
      for (unsigned i = 0; i < arguments.size(); ++i) {
        Value initial = loop->getOperand(3 + i);
        Value returned = yield.getOperand(i);
        carried.push_back(llvm::json::Object{
            {"initial", valueId(initial)}, {"body_argument", valueId(arguments[i])},
            {"yielded", valueId(returned)}, {"result", valueId(loop.getResult(i))},
            {"recurrence_distance", 1}});
      }
      row["carried_values"] = std::move(carried);
      loops.push_back(std::move(row));
    } else if (auto condition = dyn_cast<scf::IfOp>(op)) {
      auto known = evaluator.integer(condition.getCondition(), {});
      llvm::json::Object row{{"operation", opId(op)}, {"condition", valueId(condition.getCondition())},
                             {"condition_known", bool(known)}, {"taken_then", nullptr}};
      if (known) row["taken_then"] = !known->isZero();
      llvm::json::Array yields;
      for (auto &region : condition->getRegions()) {
        if (region.empty()) continue;
        auto yield = cast<scf::YieldOp>(region.front().getTerminator());
        llvm::json::Array bindings;
        for (unsigned i = 0; i < yield.getNumOperands(); ++i)
          bindings.push_back(llvm::json::Object{
              {"yielded", valueId(yield.getOperand(i))}, {"result", valueId(condition.getResult(i))}});
        yields.push_back(llvm::json::Object{
            {"then_region", &region == &condition.getThenRegion()}, {"bindings", std::move(bindings)}});
      }
      row["yields"] = std::move(yields);
      branches.push_back(std::move(row));
    } else if (isa<scf::WhileOp>(op) || op->getName().getDialectNamespace() == "cf") {
      unsupported.push_back(opId(op));
      if (scenario.programControlFlow) {
        Block *target = nullptr;
        if (auto branch = dyn_cast<cf::CondBranchOp>(op)) {
          auto condition = evaluator.integer(branch.getCondition(), {});
          if (condition && op->getNumOperands() == 1)
            target = condition->isZero() ? branch.getFalseDest() : branch.getTrueDest();
        } else if (auto jump = dyn_cast<cf::BranchOp>(op)) {
          if (!op->getNumOperands()) target = jump.getDest();
        }
        if (target && !target->empty() && !target->getNumArguments() &&
            target->getParent() == op->getBlock()->getParent())
          cfgPaths.push_back(llvm::json::Object{{"operation", opId(op)},
              {"target_first_operation", opId(&target->front())}});
      }
    }
  });
  llvm::json::Object graph{{"schema", "early-execution-graph-v1"},
      {"operand_edges", std::move(edges)}, {"memory_order_edges", std::move(memoryOrder)},
      {"loops", std::move(loops)}, {"branches", std::move(branches)},
      {"unsupported_control_operations", std::move(unsupported)},
      {"scheduler_implemented", false}, {"memory_order_policy", "read-read-independent; conservative-writes-per-block-plus-region-structure"}};
  if (scenario.programControlFlow)
    graph["proved_cfg_successors"] = std::move(cfgPaths);
  return graph;
}
}
