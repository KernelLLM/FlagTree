#ifndef TRITON_HCU_LAYOUT_TUNING_DP_H
#define TRITON_HCU_LAYOUT_TUNING_DP_H
#include <string>
#include <vector>
namespace layoutdp {
// Independent of MLIR/price labels. Arbitrary finite-domain factor scopes;
// last scoped variable is the fastest-changing table index. +inf is a hole.
// Negative *interaction* factors are allowed; these are not physical charges.
struct LayoutFactor {
  std::vector<unsigned> variables;
  std::vector<double> costs;
};
struct LayoutFactorProblem {
  std::vector<unsigned> domains;
  std::vector<LayoutFactor> factors;
};
struct LayoutDPCandidate {
  std::vector<unsigned> labels;
  double cost = 0;
};
struct LayoutDPResult {
  bool complete = false;
  std::string reason;
  unsigned transitions = 0, holes = 0, maxFrontier = 0, peakStates = 0;
  std::vector<LayoutDPCandidate> candidates;
};
// Exact top-K for this factor problem, NOT for omitted global factors or for
// an unsearched program domain. Exhaustion returns no partial optimum.
LayoutDPResult solveLayoutFactors(const LayoutFactorProblem &problem,
                                 unsigned topK, unsigned stateBudget);

// Price-independent scheduling over native SSA boundaries. Each window uses
// seed + one rotating alternative per variable; complete unary/pair probes
// and top-K reranks are reserved BEFORE evaluating any part of the window.
struct LayoutWindowVariable {
  unsigned domainSize = 0; // includes original seed at rank zero
  std::vector<unsigned> neighbors; // variable indices, not MLIR operation IDs
};
struct LayoutWindow {
  std::vector<unsigned> variables, candidateRanks;
  unsigned reservedTrials = 0;
};
struct LayoutWindowSchedule {
  bool valid = false;
  std::string reason;
  unsigned reservedTrials = 0;
  std::vector<LayoutWindow> windows;
};
LayoutWindowSchedule scheduleLayoutWindows(
    const std::vector<LayoutWindowVariable> &variables, unsigned maxWidth,
    unsigned topK, unsigned proposalBudget);
}
#endif
