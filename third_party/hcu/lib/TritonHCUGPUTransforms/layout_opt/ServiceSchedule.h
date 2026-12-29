// Choose the scheduler from an explicit graph and its pinned grid mapping.
#pragma once

#include "ScoreRecords.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.h"

namespace layoutdp::scoring {

struct ServiceSchedule {
  const EarlyServiceGraph &graph;
  llvm::ArrayRef<EarlyRepeatedSlot> exact;
  llvm::ArrayRef<EarlyRepeatedSlot> shared;
  llvm::ArrayRef<unsigned> ends;
  unsigned residentSlots;
  unsigned taskLimit;
  unsigned ctas;
  bool reuseExact;
  bool repeated;
  bool readyOrder;

  Object budgetDemandEvidence(uint64_t expectedTaskVisits) const {
    if (reuseExact)
      return repeatedGridDemandEvidence(graph, {}, exact, ctas, residentSlots,
                                        taskLimit, expectedTaskVisits);
    if (!shared.empty())
      return repeatedGridDemandEvidence(graph, {}, shared, ctas, 0,
                                        taskLimit, expectedTaskVisits);
    if (repeated)
      return repeatedGridDemandEvidence(graph, ends, {}, ctas, 0,
                                        taskLimit, expectedTaskVisits);
    return {};
  }

  Object run(double limit, Object *trace) const {
    if (reuseExact)
      return scheduleSharedExactGridServices(graph, exact, residentSlots,
                                             taskLimit, ctas, limit);
    if (!shared.empty())
      return scheduleSharedRepeatedGridServices(graph, shared, ctas, limit);
    if (repeated)
      return scheduleRepeatedGridServices(graph, ends, ctas, readyOrder, limit);
    if (trace)
      return scheduleEarlyServices(*trace, true, readyOrder);
    return scheduleEarlyServices(graph, readyOrder, taskLimit);
  }
};

} // namespace layoutdp::scoring
