// Interfaces for staged matrix operands and their consumer schedule.
#pragma once

#include "ExchangePlans.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticScore.h"
#include "TritonHCUGPUTransforms/LayoutTuningMmacWindow.h"

namespace layoutdp::scoring {

struct MmacStagingPhase {
  int64_t operation;
  std::string direction;
  SharedSide service;
  double batchNs;
};

enum class MmacReadScenario {
  WholeBatch,
  PacketPrefix,
  SharedNarrowIssue,
  BoundedIssue,
  BoundedLayoutOrder
};

using MmacWaveOperands = std::array<std::optional<LayoutExchange>, 2>;

std::optional<llvm::SmallVector<MmacStagingPhase, 4>>
planMmacStagingPhases(const Profile &profile, const Object &dot,
                      const Object &placement, std::string &error);

Object scheduleMmacConsumers(const Profile &profile, const Object &dot,
                             llvm::ArrayRef<MmacStagingPhase> phases,
                             size_t iterations, MmacReadScenario scenario,
                             const MmacWaveOperands *waveOperands = nullptr);

} // namespace layoutdp::scoring
