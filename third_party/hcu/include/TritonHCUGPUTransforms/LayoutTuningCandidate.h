// Candidate-only scoring. No seed, search history or measured runtime input.
#ifndef TRITON_HCU_LAYOUT_TUNING_CANDIDATE_H
#define TRITON_HCU_LAYOUT_TUNING_CANDIDATE_H
#include <array>
#include <istream>
#include <limits>
#include <string>
#include <vector>

namespace layoutdp {
inline constexpr const char *candidateFeatureVersion = "native-candidate-lane-memory-v3";
inline constexpr const char *candidatePolicy = "cold-candidate-v3";
inline constexpr std::array<const char *, 20> candidateFeatureNames = {{
    "memory_load_work", "memory_store_work", "payload_arith_work", "payload_divrem_work",
    "index_regular_work", "index_dynamic_divrem_work", "index_coordinate_work",
    "shuffle_word_ops", "lds_vector_ops", "lds_block_sync_sites", "lds_warp_sync_sites",
    "conversion_address_work", "packed_live_words", "lds_allocated_bytes", "conversion_temporary_words",
    "reduce_local_combine_work", "reduce_lane_combine_work", "reduce_lds_store_words",
    "reduce_lds_load_words", "reduce_block_sync_sites"}};
using CandidateFeatures = std::array<double, 20>;
struct CandidateModel {
  std::string modelSHA, calibrationSHA, validationSHA, holdoutSHA, target;
  unsigned numWarps = 0, threadsPerWarp = 0, numCTAs = 0;
  CandidateFeatures center{}, scales{}, coefficients{}, lower{}, upper{};
  double intercept = 0, radiusSquared = 0, residualToleranceSquared = 0;
  // All points are normalized absolute candidate features. Basis spans their
  // centered affine hull; off-hull inputs are rejected, including zero-beta axes.
  std::vector<CandidateFeatures> points, basis;
};
struct CandidateSupport {
  bool accepted = false;
  std::string reason = "unknown-features";
  double distanceSquared = std::numeric_limits<double>::quiet_NaN();
  double residualSquared = std::numeric_limits<double>::quiet_NaN();
};
bool readCandidateModel(std::istream &, CandidateModel &, std::string &reason);
bool validCandidateModel(const CandidateModel &);
double predictCandidate(const CandidateModel &, const CandidateFeatures &);
CandidateSupport assessCandidate(const CandidateModel &, const CandidateFeatures &);
} // namespace layoutdp
#endif
