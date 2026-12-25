#pragma once

#include "mlir/Pass/Pass.h"
#include <string>

namespace mlir {
std::unique_ptr<Pass> createHCULayoutAccelerateMatmulPass(
    const std::string &arch, int instructionSize, int kpack, int mmacLayout);
} // namespace mlir
