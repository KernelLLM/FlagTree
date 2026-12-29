#pragma once

#include "mlir/IR/BuiltinOps.h"

namespace layoutdp {
// Rewrite a private copy only. On success return the number of reads whose
// distribution was changed, otherwise leave the supplied module intact.
unsigned localizeReplicatedReads(mlir::ModuleOp module);
} // namespace layoutdp
