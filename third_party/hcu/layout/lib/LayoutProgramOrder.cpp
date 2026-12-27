// Change the traversal of an independent CTA grid without changing any
// per-program tensor or the physical launch shape. All uses of a logical
// program ID, including scalar addresses and predicates, must move together.
#include "HCULayout/LayoutPlanning.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"

using namespace mlir;
namespace tt = mlir::triton;

bool mlir::triton::gpu::remapHcuPrograms(ModuleOp module,
                                         std::array<unsigned, 3> grid,
                                         unsigned fast, unsigned slow,
                                         bool rotate, bool apply) {
  if (fast >= slow || slow >= 3 || grid[fast] < 2 || grid[slow] < 2 ||
      uint64_t(grid[fast]) * grid[slow] > INT32_MAX)
    return false;
  auto kernels = module.getOps<tt::FuncOp>();
  if (!llvm::hasSingleElement(kernels))
    return false;
  auto fn = *kernels.begin();
  if (!tt::isKernel(fn) || fn.getBody().empty())
    return false;
  SmallVector<tt::GetProgramIdOp> xs, ys;
  bool store = false;
  auto check = fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<tt::GetProgramIdOp>(op)) {
      if (pid.getAxisAsInt() == fast)
        xs.push_back(pid);
      if (pid.getAxisAsInt() == slow)
        ys.push_back(pid);
    } else if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (load.getIsVolatile() || !globalPointerArgument(load.getPtr()))
        return WalkResult::interrupt();
    } else if (auto write = dyn_cast<tt::StoreOp>(op)) {
      if (!globalPointerArgument(write.getPtr()))
        return WalkResult::interrupt();
      store = true;
    } else if (!isa<tt::FuncOp, tt::ReturnOp, scf::ForOp, scf::YieldOp,
                    scf::IfOp, cf::BranchOp, cf::CondBranchOp>(op) &&
               (!isMemoryEffectFree(op) ||
                isa<tt::ElementwiseInlineAsmOp>(op))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (check.wasInterrupted() || !store || xs.empty() || ys.empty())
    return false;
  if (!apply)
    return true;

  OpBuilder b(&fn.getBody().front().front());
  auto loc = fn.getLoc();
  auto constant = [&](unsigned n) {
    return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(n));
  };
  Value x = tt::GetProgramIdOp::create(b, loc, int(fast));
  Value y = tt::GetProgramIdOp::create(b, loc, int(slow));
  Value height = constant(grid[slow]);
  if (rotate) {
    // For fixed x this permutes y. Distribute a partially masked last
    // strip over the entire grid while retaining x adjacency.
    Value sum = arith::AddIOp::create(b, loc, x, y);
    y = arith::RemUIOp::create(b, loc, sum, height);
  } else {
    // Exchange the fast and slow coordinates by re-linearizing their
    // rectangle. The quotient and remainder span the original bounds.
    Value base = arith::MulIOp::create(b, loc, y, constant(grid[fast]));
    Value linear = arith::AddIOp::create(b, loc, base, x);
    x = arith::DivUIOp::create(b, loc, linear, height);
    y = arith::RemUIOp::create(b, loc, linear, height);
  }
  for (auto op : xs) {
    op.getResult().replaceAllUsesWith(x);
    op.erase();
  }
  for (auto op : ys) {
    op.getResult().replaceAllUsesWith(y);
    op.erase();
  }
  return true;
}
