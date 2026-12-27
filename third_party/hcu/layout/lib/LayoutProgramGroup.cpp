// Map consecutive logical programs to one physical CTA. A program keeps its
// own SSA values, control and tensor coordinates. Only the program ID changes.
#include "HCULayout/LayoutPlanning.h"
#include "LayoutDenseTail.h"
#include "LayoutProgramRows.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {
// Coarsening, unlike splitting an output, never distributes operations
// from one logical program between CTAs. We may execute complete programs
// in any serial order for a race-free launch. Still exclude synchronization,
// volatile traffic, indirect pointer bases and aliasing between ABI ports.
// The captured storage proof is checked again against the live allocations.
struct IndependentPrograms {
  llvm::SetVector<unsigned> reads, writes;
  SmallVector<tt::GetProgramIdOp> ids;
  unsigned largestTile = 0;
  int64_t bytes = 0;
  bool branched = false;
  unsigned scalarReads = 0;

  bool control(tt::FuncOp fn) {
    auto &body = fn.getBody();
    if (body.empty())
      return false;
    branched = !llvm::hasSingleElement(body);
    DenseSet<Block *> visited;
    bool hasExit = false;
    for (auto &block : body) {
      if (&block != &body.front() && block.getNumArguments())
        return false;
      Operation *end = block.getTerminator();
      if (isa<tt::ReturnOp>(end)) {
        hasExit = true;
        if (end->getNumOperands())
          return false;
      } else if (!isa<cf::BranchOp, cf::CondBranchOp>(end)) {
        return false;
      }
      visited.insert(&block);
      for (auto *next : block.getSuccessors()) {
        // A shared early return is often printed before its predecessors.
        if (visited.contains(next) &&
            !(llvm::hasSingleElement(*next) &&
              isa<tt::ReturnOp>(next->getTerminator())))
          return false;
      }
    }
    return hasExit;
  }

  // Small fixed streams retain their internal order. Account for all
  // iterations when deciding whether the launch is dispatch-bound.
  static unsigned trips(scf::ForOp loop) {
    APInt end, step;
    if (loop.getUnsignedCmp() || !isa<tt::FuncOp>(loop->getParentOp()) ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getUpperBound(), m_ConstantInt(&end)) ||
        !matchPattern(loop.getStep(), m_ConstantInt(&step)) ||
        !end.isSignedIntN(32) || !step.isSignedIntN(32) ||
        !end.isStrictlyPositive() || !step.isStrictlyPositive() ||
        end.getSExtValue() % step.getSExtValue())
      return 0;
    auto n = end.getSExtValue() / step.getSExtValue();
    return n <= 4 ? n : 0;
  }

  bool transfer(Operation *op, Type type) {
    auto element = getElementTypeOrSelf(type);
    if (!element.isIntOrFloat())
      return false;
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (tensor &&
        (!tensor.hasStaticShape() || tensor.getNumElements() > UINT32_MAX))
      return false;
    int64_t count = tensor ? tensor.getNumElements() : 1;
    if (auto loop = dyn_cast<scf::ForOp>(op->getParentOp()))
      count *= trips(loop);
    bytes += count * llvm::divideCeil(element.getIntOrFloatBitWidth(), 8u);
    return true;
  }

  bool collect(tt::FuncOp fn, unsigned axis, ArrayRef<unsigned> disjoint) {
    if (!control(fn))
      return false;
    auto validParent = [&](Operation *op) {
      return op->getParentOp() == fn.getOperation() ||
             (!branched && isa<scf::ForOp>(op->getParentOp())) ||
             (branched && isa<scf::IfOp>(op->getParentOp()));
    };
    auto inspect = fn.walk([&](Operation *op) {
      if (auto id = dyn_cast<tt::GetProgramIdOp>(op)) {
        if (id.getAxisAsInt() == axis) {
          if (op->getBlock() != &fn.getBody().front())
            return WalkResult::interrupt();
          ids.push_back(id);
        }
      } else if (auto load = dyn_cast<tt::LoadOp>(op)) {
        auto base = ttg::globalPointerArgument(load.getPtr());
        if (!base || !transfer(op, load.getType()) || load.getIsVolatile() ||
            !load.getBoundaryCheck().empty() || !validParent(op))
          return WalkResult::interrupt();
        reads.insert(*base);
        if (!isa<ShapedType>(load.getType()))
          ++scalarReads;
      } else if (auto store = dyn_cast<tt::StoreOp>(op)) {
        auto base = ttg::globalPointerArgument(store.getPtr());
        if (!base || !transfer(op, store.getValue().getType()) ||
            !llvm::is_contained(disjoint, *base) ||
            !store.getBoundaryCheck().empty() || !validParent(op))
          return WalkResult::interrupt();
        writes.insert(*base);
      } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (branched || !trips(loop))
          return WalkResult::interrupt();
      } else if (isa<scf::YieldOp>(op)) {
        return WalkResult::advance();
      } else if (isa<cf::BranchOp, cf::CondBranchOp, scf::IfOp>(op)) {
        if (!branched)
          return WalkResult::interrupt();
      } else if (!isa<tt::FuncOp, tt::ReturnOp, tt::ReduceOp,
                      tt::ReduceReturnOp>(op)) {
        // Reject other regions and implicit synchronization.
        if (op->getNumRegions() || !isMemoryEffectFree(op) ||
            isa<tt::GetNumProgramsOp, tt::ElementwiseInlineAsmOp, tt::DotOp>(
                op))
          return WalkResult::interrupt();
        auto dialect = op->getName().getDialectNamespace();
        if (dialect != "tt" && dialect != "arith" && dialect != "math")
          return WalkResult::interrupt();
      }
      for (auto type : op->getResultTypes())
        if (auto tensor = dyn_cast<RankedTensorType>(type)) {
          if (!tensor.hasStaticShape() || tensor.getNumElements() > UINT32_MAX)
            return WalkResult::interrupt();
          largestTile =
              std::max(largestTile, unsigned(tensor.getNumElements()));
        }
      return WalkResult::advance();
    });
    return !inspect.wasInterrupted() && !ids.empty() && largestTile &&
           !writes.empty() &&
           llvm::any_of(reads,
                        [&](unsigned arg) { return !writes.contains(arg); }) &&
           (branched || llvm::none_of(writes, [&](unsigned arg) {
              return reads.contains(arg);
            }));
  }

  // A single scalar induction argument suffices for a multi-block
  // program. All exits, even early returns, join the same latch. This
  // retains one copy of a large CFG and introduces no tensor backedge.
  void loopControl(tt::FuncOp fn, unsigned axis, unsigned count) {
    auto &body = fn.getBody();
    auto &entry = body.front();
    SmallVector<Operation *> exits;
    for (auto &block : body)
      if (isa<tt::ReturnOp>(block.getTerminator()))
        exits.push_back(block.getTerminator());

    auto *header = entry.splitBlock(entry.begin());
    auto *latch = new Block;
    auto *done = new Block;
    body.push_back(latch);
    body.push_back(done);
    auto loc = ids.front().getLoc();
    OpBuilder b(fn.getContext());
    b.setInsertionPointToEnd(&entry);
    auto constant = [&](unsigned n) {
      return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(n));
    };
    Value pid = tt::GetProgramIdOp::create(b, loc, int(axis));
    Value bound = constant(count), one = constant(1);
    Value base = arith::MulIOp::create(b, loc, pid, bound);
    Value end = arith::AddIOp::create(b, loc, base, bound);
    Value logical = header->addArgument(b.getI32Type(), loc);
    cf::BranchOp::create(b, loc, header, ValueRange{base});
    b.setInsertionPointToEnd(latch);
    Value next = arith::AddIOp::create(b, loc, logical, one);
    Value more =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, next, end);
    cf::CondBranchOp::create(b, loc, more, header, ValueRange{next}, done,
                             ValueRange{});
    b.setInsertionPointToEnd(done);
    b.clone(*exits.front());
    for (auto *exit : exits) {
      b.setInsertionPoint(exit);
      cf::BranchOp::create(b, exit->getLoc(), latch, ValueRange{});
      exit->erase();
    }
    for (auto id : ids) {
      id.getResult().replaceAllUsesWith(logical);
      id.erase();
    }
  }

  // A return from one logical program must continue at the next program,
  // including every early exit. Keep the complete original CFG, internal
  // effects and per-argument read/modify/write order. No writes are replicated.
  void pairControl(tt::FuncOp fn, unsigned axis) {
    auto &body = fn.getBody();
    SmallVector<Block *> original;
    IRMapping map;
    for (auto &block : body)
      original.push_back(&block);
    for (auto *block : original) {
      auto *copy = new Block;
      body.push_back(copy);
      map.map(block, copy);
    }
    auto *first = &body.front().front();
    auto loc = ids.front().getLoc();
    OpBuilder b(first);
    Value pid = tt::GetProgramIdOp::create(b, loc, int(axis));
    Value two = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(2));
    Value one = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(1));
    Value left = arith::MulIOp::create(b, loc, pid, two);
    Value right = arith::AddIOp::create(b, loc, left, one);
    for (auto id : ids)
      map.map(id.getResult(), right);
    for (auto *block : original) {
      b.setInsertionPointToEnd(map.lookup(block));
      auto start =
          block == &body.front() ? first->getIterator() : block->begin();
      for (auto &op : llvm::make_range(start, block->end()))
        if (!isa<tt::GetProgramIdOp>(&op) || !map.contains(op.getResult(0)))
          b.clone(op, map);
    }
    for (auto *block : original) {
      auto *end = block->getTerminator();
      if (!isa<tt::ReturnOp>(end))
        continue;
      b.setInsertionPoint(end);
      cf::BranchOp::create(b, end->getLoc(), map.lookup(&body.front()),
                           ValueRange{});
      end->erase();
    }
    for (auto id : ids) {
      id.getResult().replaceAllUsesWith(left);
      id.erase();
    }
  }

  scf::ForOp group(tt::FuncOp fn, unsigned axis, unsigned count) {
    auto &block = fn.getBody().front();
    Operation *first = &block.front();
    auto loc = ids.front().getLoc();
    OpBuilder b(first);
    auto constant = [&](unsigned n) {
      return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(n));
    };
    Value zero = constant(0), bound = constant(count), one = constant(1);
    Value physical = tt::GetProgramIdOp::create(b, loc, int(axis));
    Value start = arith::MulIOp::create(b, loc, physical, bound);
    auto loop = scf::ForOp::create(b, loc, zero, bound, one);
    b.setInsertionPointToStart(loop.getBody());
    Value logical =
        arith::AddIOp::create(b, loc, start, loop.getInductionVar());
    // Move the original body exactly once, leaving the return outside.
    while (first != block.getTerminator()) {
      Operation *next = first->getNextNode();
      first->moveBefore(loop.getBody()->getTerminator());
      first = next;
    }
    for (auto id : ids) {
      id.getResult().replaceAllUsesWith(logical);
      id.erase();
    }
    return loop;
  }
};
} // namespace

llvm::Expected<std::string>
ttg::groupHcuPrograms(ModuleOp module, unsigned axis, unsigned extent,
                      unsigned count, ArrayRef<unsigned> disjoint,
                      StringRef mapping, bool apply) {
  bool fold = mapping == "segments" || mapping == "dense";
  if (axis > 2 || !extent || extent > INT32_MAX || count < 2 ||
      (fold ? (extent != count || count > 8) : !llvm::isPowerOf2_32(count)) ||
      extent % count || disjoint.empty())
    return std::string("{}");
  auto functions = module.getOps<tt::FuncOp>();
  if (!llvm::hasSingleElement(functions))
    return std::string("{}");
  auto kernel = *functions.begin();
  IndependentPrograms programs;
  if (!tt::isKernel(kernel) || !programs.collect(kernel, axis, disjoint))
    return std::string("{}");
  // DenseTail requires every use of the grouped ID to be part of the
  // same vector coordinate. Scalar loads are consequently invariant.
  ttg::DenseTail dense;
  if (fold &&
      (programs.branched || !programs.scalarReads || programs.ids.size() != 1 ||
       !dense.analyze(kernel, programs.ids.front(), count, mapping == "dense")))
    return std::string("{}");
  ttg::ProgramRows rows;
  bool canLift = !programs.branched && rows.analyze(kernel, axis);
  if (programs.branched && mapping != "serial" &&
      (mapping != "paired" || count != 2))
    return std::string("{}");
  if ((mapping == "rows" && !canLift) ||
      (!fold && mapping != "rows" && mapping != "serial" &&
       mapping != "paired"))
    return std::string("{}");
  llvm::json::Array reads, writes, updated;
  for (auto arg : programs.reads)
    (programs.writes.contains(arg) ? updated : reads).push_back(arg);
  for (auto arg : programs.writes)
    writes.push_back(arg);
  llvm::json::Object proof{{"grid_axis", axis},
                           {"programs_per_cta", count},
                           {"largest_tile", programs.largestTile},
                           {"transfer_bytes", programs.bytes},
                           {"can_lift", canLift},
                           {"mapping", mapping},
                           {"branched", programs.branched},
                           {"shared_reads", programs.scalarReads},
                           {"updated_arguments", std::move(updated)},
                           {"read_arguments", std::move(reads)},
                           {"write_arguments", std::move(writes)}};
  if (apply) {
    if (fold) {
      dense.apply(kernel);
    } else if (programs.branched) {
      if (mapping == "serial")
        programs.loopControl(kernel, axis, count);
      else
        programs.pairControl(kernel, axis);
    } else if (mapping == "rows") {
      rows.materialize(kernel, axis, count);
    } else {
      auto loop = programs.group(kernel, axis, count);
      if (mapping == "paired" && failed(loopUnrollByFactor(loop, 2)))
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "Could not pair independent programs");
    }
    if (failed(verify(module)))
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "Invalid grouped CTA program");
  }
  return llvm::formatv("{0}", llvm::json::Value(std::move(proof))).str();
}
