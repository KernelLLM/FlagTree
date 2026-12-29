#ifndef TRITON_HCU_LAYOUT_TUNING_ANALYTIC_TIMING_H
#define TRITON_HCU_LAYOUT_TUNING_ANALYTIC_TIMING_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/JSON.h"
#include <cstdint>
#include <string>
#include <vector>

namespace layoutdp {

struct EarlyServiceRequest {
  unsigned resource;
  double duration;
};

struct EarlyServiceTask {
  std::string label;
  llvm::SmallVector<unsigned, 4> dependencies;
  llvm::SmallVector<unsigned, 2> issueDependencies;
  llvm::SmallVector<EarlyServiceRequest, 2> requests;
  llvm::SmallVector<unsigned, 1> holds;
  double latency = 0.;
  double issueReleaseDelay = 0.;
};

struct EarlyServiceGraph {
  struct Resource {
    std::string name;
    unsigned channels;
  };
  bool issueEdges = false;
  std::vector<Resource> resources;
  std::vector<EarlyServiceTask> tasks;
};

// Deterministic max-plus/resource schedule in ns. The typed graph is the
// scorer's native representation; external callers can use the JSON contract.
llvm::json::Object scheduleEarlyServices(const EarlyServiceGraph &graph,
                                         bool readyResourceOrder = false,
                                         unsigned taskLimit = 1000000);
inline constexpr unsigned intervalSearchBudget = 10000000;
inline constexpr unsigned repeatedGridSearchBudget = 80000000;
// Every CTA visits at least its admission and completion tasks.
inline constexpr unsigned maxRepeatedGridCTAs = repeatedGridSearchBudget / 2;
// Repeat one immutable ring of resident CTA slots. Each template contains
// only local dependencies, and its first/last tasks mark admit/completion.
llvm::json::Object scheduleRepeatedGridServices(const EarlyServiceGraph &graph,
                                               llvm::ArrayRef<unsigned> ctaEnds,
                                               unsigned ctaCount,
                                               bool readyResourceOrder = false,
                                               double calendarLimit = 0.);

struct EarlyRepeatedSlot {
  unsigned begin = 0, end = 0;
  // Absent resources keep their template IDs, including device-wide services.
  llvm::DenseMap<unsigned, unsigned> resources;
};
// Visit the original resident ring in order. Different slots can refer to the
// same task range, with independent completion and CU-local resource state.
llvm::json::Object scheduleSharedRepeatedGridServices(
    const EarlyServiceGraph &graph, llvm::ArrayRef<EarlyRepeatedSlot> slots,
    unsigned ctaCount, double calendarLimit = 0.);
// Replay one mapped graph per CTA in x-fast order. Admission belongs to the
// physical resident slot, independent of which graph a CTA uses.
llvm::json::Object scheduleSharedExactGridServices(
    const EarlyServiceGraph &graph, llvm::ArrayRef<EarlyRepeatedSlot> ctas,
    unsigned residentSlots, unsigned taskLimit, unsigned ctaCount,
    double calendarLimit = 0.);
// Conditional resource-demand evidence for a fully represented repeated graph.
// Empty if the structure, coverage, or independent analysis budget cannot be
// proved. This evidence is not used by the scheduler or its admission limit.
llvm::json::Object repeatedGridDemandEvidence(
    const EarlyServiceGraph &graph, llvm::ArrayRef<unsigned> ctaEnds,
    llvm::ArrayRef<EarlyRepeatedSlot> sharedSlots, unsigned ctaCount,
    unsigned exactResidentSlots, unsigned taskLimit, uint64_t expectedTaskVisits);

llvm::json::Object scheduleEarlyServices(const llvm::json::Object &graph,
                                        bool includeTrace = true,
                                        bool readyResourceOrder = false);
llvm::json::Object serializeEarlyServiceGraph(const EarlyServiceGraph &graph);

} // namespace layoutdp
#endif
