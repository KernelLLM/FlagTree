// Scalarize two adjacent passes over a CTA-owned strip. The first loop's
// carried results can be consumed by the second, so keep their phase order.
#include "HCULayout/LayoutPlanning.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {
unsigned stripSize(scf::ForOp loop) {
  APInt count, step;
  if (!loop || !loop.getInductionVar().getType().isInteger(32) ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_ConstantInt(&step)) || !step.isOne() ||
      !matchPattern(loop.getUpperBound(), m_ConstantInt(&count)) ||
      count.ult(2) || count.ugt(16))
    return 0;
  return count.getZExtValue();
}

// Accept the exact sum pid.x * count + iv in either integer or pointer
// arithmetic. A singleton x grid has already folded the first term away.
BlockArgument stripBase(Value addr, scf::ForOp loop, unsigned count, unsigned programs) {
  if (auto splat = addr.getDefiningOp<tt::SplatOp>()) {
    if (cast<RankedTensorType>(addr.getType()).getNumElements() != 1)
      return {};
    addr = splat.getSrc();
  }
  SmallVector<Value> terms;
  while (auto add = addr.getDefiningOp<tt::AddPtrOp>()) {
    terms.push_back(add.getOffset());
    addr = add.getPtr();
  }
  auto base = dyn_cast<BlockArgument>(addr);
  if (!base || base.getOwner() != loop->getBlock() || !ttg::globalPointerArgument(base))
    return {};
  bool hasIndex = false, hasBlock = programs == 1;
  while (!terms.empty()) {
    Value term = terms.pop_back_val();
    if (auto sum = term.getDefiningOp<arith::AddIOp>()) {
      terms.push_back(sum.getLhs());
      terms.push_back(sum.getRhs());
    } else if (term == loop.getInductionVar() && !hasIndex) {
      hasIndex = true;
    } else {
      auto mul = term.getDefiningOp<arith::MulIOp>();
      if (!mul || hasBlock)
        return {};
      for (unsigned i : {0u, 1u}) {
        auto pid = mul->getOperand(i).getDefiningOp<tt::GetProgramIdOp>();
        APInt pitch;
        if (pid && pid.getAxisAsInt() == 0 &&
            matchPattern(mul->getOperand(1 - i), m_ConstantInt(&pitch)) && pitch == count)
          hasBlock = true;
      }
      if (!hasBlock)
        return {};
    }
  }
  return hasIndex && hasBlock ? base : BlockArgument();
}

struct Transfer {
  scf::ForOp producer, consumer;
  tt::StoreOp saved;
  tt::LoadOp restored;
  ttg::StoreExtents extents;

  bool analyze(scf::ForOp loop, unsigned n, unsigned programs) {
    if (!n || loop.getNumResults() || programs > INT32_MAX / n)
      return false;
    consumer = loop;
    Operation *prev = loop->getPrevNode();
    while (prev && !isa<scf::ForOp>(prev)) {
      if (prev->getNumRegions() || !isMemoryEffectFree(prev))
        return false;
      prev = prev->getPrevNode();
    }
    producer = dyn_cast_or_null<scf::ForOp>(prev);
    if (stripSize(producer) != n)
      return false;
    BlockArgument output;
    tt::StoreOp finalWrite;
    unsigned work = 0;
    for (auto &op : consumer.getBody()->without_terminator()) {
      ++work;
      if (auto load = dyn_cast<tt::LoadOp>(op)) {
        if (restored || load.getMask() || load.getIsVolatile() || !load.getBoundaryCheck().empty())
          return false;
        output = stripBase(load.getPtr(), consumer, n, programs);
        restored = load;
      } else if (auto store = dyn_cast<tt::StoreOp>(op)) {
        if (!output || finalWrite || store.getMask() ||
            stripBase(store.getPtr(), consumer, n, programs) != output)
          return false;
        finalWrite = store;
      } else if (op.getNumRegions() || !isMemoryEffectFree(&op)) {
        return false;
      }
    }
    if (!finalWrite)
      return false;

    DenseSet<Value> writes;
    for (auto &op : producer.getBody()->without_terminator()) {
      if (++work * n > 512)
        return false;
      auto store = dyn_cast<tt::StoreOp>(op);
      if (!store) {
        if (!isMemoryEffectFree(&op) || (op.getNumRegions() && !isa<tt::ReduceOp>(op)))
          return false;
        continue;
      }
      auto arg = stripBase(store.getPtr(), producer, n, programs);
      if (!arg || store.getMask() || !writes.insert(arg).second)
        return false;
      auto scalar = cast<tt::PointerType>(arg.getType()).getPointeeType();
      if (!scalar.isIntOrFloat() || scalar.getIntOrFloatBitWidth() % 8)
        return false;
      int64_t bytes = int64_t(programs) * n * (scalar.getIntOrFloatBitWidth() / 8);
      extents.emplace_back(arg.getArgNumber(), bytes);
      if (arg == output)
        saved = store;
    }
    return saved && saved.getValue().getType() == restored.getType();
  }

  void expand(unsigned n) {
    SmallVector<Value> retained;
    for (auto loop : {producer, consumer}) {
      OpBuilder b(loop);
      SmallVector<Value> state(loop.getInitArgs());
      SmallVector<SmallVector<Operation *>> stores(extents.size());
      for (unsigned i = 0; i < n; ++i) {
        IRMapping map;
        Value iv = arith::ConstantIntOp::create(b, loop.getLoc(), i, 32);
        map.map(loop.getInductionVar(), iv);
        map.map(loop.getRegionIterArgs(), state);
        unsigned dest = 0;
        for (auto &op : loop.getBody()->without_terminator()) {
          if (loop == producer && &op == saved.getOperation())
            retained.push_back(map.lookupOrDefault(saved.getValue()));
          else if (loop == consumer && &op == restored.getOperation())
            map.map(restored.getResult(), retained[i]);
          else {
            auto *clone = b.clone(op, map);
            if (isa<tt::StoreOp>(clone))
              stores[dest++].push_back(clone);
          }
        }
        state.clear();
        for (Value v : loop.getBody()->getTerminator()->getOperands())
          state.push_back(map.lookupOrDefault(v));
      }
      // All destinations are independent. Keep each contiguous strip
      // adjacent so the backend can combine stores.
      for (auto &stream : stores)
        for (auto *op : stream)
          op->moveBefore(loop);
      loop->replaceAllUsesWith(state);
      loop.erase();
    }
  }
};
} // namespace

ttg::StoreExtents ttg::forwardPrivateStores(ModuleOp module, unsigned programs, bool apply) {
  if (!programs)
    return {};
  for (auto fn : module.getOps<tt::FuncOp>()) {
    if (!tt::isKernel(fn) || !llvm::hasSingleElement(fn.getBody()))
      continue;
    for (auto loop : fn.getBody().front().getOps<scf::ForOp>()) {
      Transfer plan;
      unsigned n = stripSize(loop);
      if (plan.analyze(loop, n, programs)) {
        if (apply)
          plan.expand(n);
        return plan.extents;
      }
    }
  }
  return {};
}
