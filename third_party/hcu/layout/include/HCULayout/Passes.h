#pragma once

#include "mlir/Pass/Pass.h"
#include <array>
#include <string>
#include <vector>

namespace mlir {
std::unique_ptr<Pass> createHCULayoutAccelerateMatmulPass(
    const std::string &arch, int instructionSize, int kpack, int mmacLayout);
std::unique_ptr<Pass> createHCULayoutFp8ConversionsPass();
std::unique_ptr<Pass> createHCULayoutSpecializeLaunchPass(
    std::array<unsigned, 3> grid,
    const std::vector<std::pair<unsigned, int64_t>> &integers);
std::unique_ptr<Pass> createHCULayoutRepeatedReadsPass(unsigned waves);
std::unique_ptr<Pass> createHCULayoutReductionPayloadPass();
std::unique_ptr<Pass> createHCULayoutActiveTilePass(int instructionSize);
} // namespace mlir
