#pragma once

#include "mlir/IR/BuiltinOps.h"

namespace layoutdp {
// Rewrite a private copy only. On success return the number of reads whose
// lane assignment was changed, otherwise leave the supplied module intact.
unsigned distributeBeforeBroadcast(mlir::ModuleOp module);

// Zero means no cast. A negative result means that the proposed cost
// adjustment is unavailable. A positive result counts physical lane groups.
int broadcastSoftwareCastGroups(mlir::ModuleOp module);
} // namespace layoutdp
