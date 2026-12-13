#pragma once

#include "mlir/IR/BuiltinOps.h"

namespace mlir::triton::HCU {
// Final preflight also applies to already encoded inputs that do not run
// CoalesceAsyncCopy. Never attach lowering diagnostics to the scored IR.
bool checkFrozenAsyncCopies(ModuleOp module);
} // namespace mlir::triton::HCU
