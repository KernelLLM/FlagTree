// Cost estimates are independent of candidate legality. No MLIR dependency.
#ifndef TRITON_HCU_LAYOUT_TUNING_COST_H
#define TRITON_HCU_LAYOUT_TUNING_COST_H

#include "TritonHCUGPUTransforms/LayoutDPCore.h"

namespace layoutdp {

enum class CostSource { Measured, Scaled, Structural, Unknown };
struct CostEstimate {
  std::optional<double> ns;
  CostSource source = CostSource::Unknown;
  std::string reason;
};
const char *costSourceName(CostSource source);

// A complete materialized-program score, shared by native beam and DP rerank.
// Ranking priors are NOT calibrated whole-kernel nanoseconds. A charge has
// one semantic owner/key; a reused conversion is charged at its SSA definition.
struct ProgramCharge {
  std::string key, component, source, idScope;
  unsigned operation = 0;
  double estimate = 0, multiplicity = 1;
};
struct ProgramCostContext {
  std::string target;
  unsigned numWarps = 0, threadsPerWarp = 0, numCTAs = 0;
  // The compiler cannot infer the measurement harness/cache state. Calibration
  // must join actual device timing context, not invent it from this field.
  std::string runtimeCachePolicy = "not-known-at-compile-time";
  std::string model = "legacy-structural-priors-v1+program-cost-v1";
};
struct ProgramCost {
  ProgramCostContext context;
  double total = 0;
  std::map<std::string, unsigned> sources;
  std::map<std::string, double> components;
  std::vector<ProgramCharge> charges;
  std::set<std::string> chargedKeys;
  std::string failure;
  bool charge(const ProgramCharge &charge);
};

// Compatibility adapter: the existing price table remains unchanged. Absence
// of a price is Unknown, never a statement about verifier/backend legality.
CostEstimate estimateAxisCost(const PriceTable &price, const std::string &op,
                             const std::string &family, const Label &label,
                             const std::vector<int64_t> &shape,
                             const std::string &reg = "");

struct MemoryPattern {
  std::vector<int64_t> shape, sizePerThread, threadsPerWarp, warpsPerCTA, order;
  std::vector<int64_t> contiguity, alignment;
  unsigned elementBytes = 2;
  // Proven runs of identical mask bits, in elements; empty means unmasked.
  std::vector<int64_t> maskAlignment;
};

// Empty reason means eligible for the legacy unmasked, aligned row-major f16
// GM experiment. This is a cost-domain check, never a legality constraint.
std::string legacyMemoryMismatch(const MemoryPattern &pattern, bool isF16,
                                 bool directBlocked, bool unconditional);

// Dimensionless relative score, not a claim of calibrated nanoseconds. Works
// for unseen labels/ranks/dtypes. Historical v1 proxy, retained for replay.
std::optional<double> memoryPatternScore(const MemoryPattern &pattern);

// Geometry/vectorisation work only: remove the legacy register-inflation
// prior. No price-table anchor or nanosecond scale; diagnostic calibration.
std::optional<double> memoryTransactionWork(const MemoryPattern &pattern);

// Candidate-only v3 geometry proxy. Enumerates byte segments for a contiguous
// lane group at the actual scalar/vector width; lane stride remains SPT even
// when a mask forces scalar instructions. Unknown outer strides are separated
// into independent contiguous groups. This is NOT a measured GPU transaction
// count: 32 bytes is a versioned modeling granularity, not a hardware claim.
struct MemoryAccessWork {
  double work = 0, instructions = 0, segmentUtilization = 0;
  unsigned vectorElements = 0, uniqueLanes = 0, segments = 0;
  uint64_t laneStrideBytes = 0;
};
std::optional<MemoryAccessWork> candidateMemoryWork(const MemoryPattern &pattern);

} // namespace layoutdp
#endif
