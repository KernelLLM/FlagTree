#pragma once

#include "mlir/IR/BuiltinOps.h"
#include <vector>

namespace layoutdp {
// A successful change on a private normal module reports the former and
// current per-thread conversion counts. An empty result leaves it intact.
std::vector<unsigned> moveCastBeforeReplica(mlir::ModuleOp module);
} // namespace layoutdp
