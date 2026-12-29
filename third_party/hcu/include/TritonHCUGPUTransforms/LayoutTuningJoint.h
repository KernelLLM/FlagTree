// Experimental frozen-model deployment and predictor. No LLVM/MLIR dependency.
#ifndef TRITON_HCU_LAYOUT_TUNING_JOINT_H
#define TRITON_HCU_LAYOUT_TUNING_JOINT_H
#include <array>
#include <istream>
#include <string>
#include <vector>
#include <limits>

namespace layoutdp {
inline constexpr const char *jointFeatureVersion = "native-joint-replacement-v1";
inline constexpr const char *jointDeploymentPolicy = "cold-experimental-v1";
inline constexpr const char *jointSupportedPolicy = "cold-support-v2";
inline constexpr const char *jointSupportVersion = "train-box-loco95-v1";
inline constexpr std::array<const char *, 16> jointFeatureNames = {{
    "memory_load_work", "memory_store_work", "payload_arith_work", "payload_divrem_work",
    "reduce_prior", "index_regular_work", "index_dynamic_divrem_work", "index_coordinate_work",
    "shuffle_word_ops", "lds_vector_ops", "lds_block_sync_sites", "lds_warp_sync_sites",
    "conversion_address_work", "packed_live_words", "lds_allocated_bytes", "conversion_temporary_words"}};
using JointFeatures = std::array<double, 16>;
struct JointModel {
  unsigned deploymentVersion = 1;
  std::string modelSHA, validationSHA, holdoutSHA, trainingEngineSHA;
  std::string target, cachePolicy;
  unsigned numWarps = 0, threadsPerWarp = 0, numCTAs = 0;
  JointFeatures scales{}, coefficients{};
  std::string supportSHA, calibrationSHA;
  JointFeatures lower{}, upper{}, seedLower{}, seedUpper{};
  double deltaRadiusSquared = 0, seedRadiusSquared = 0;
  std::vector<JointFeatures> deltaPoints, seedPoints;
};
struct JointSupportDecision {
  bool accepted = false;
  std::string reason = "unknown-features";
  int feature = -1;
  double distanceSquared = std::numeric_limits<double>::quiet_NaN();
};
JointSupportDecision assessJointSupport(const JointModel &model,
                                       const JointFeatures &candidate,
                                       const JointFeatures &seed,
                                       bool seedOnly = false);
// Strict ordered deployment-v2 support format; v1 is read for historical pure
// prediction only and refused by the native bridge. Byte SHA is pinned there.
bool readJointModel(std::istream &input, JointModel &model, std::string &reason);
bool jointContextMatches(const JointModel &model, const std::string &target,
                         unsigned warps, unsigned threads, unsigned ctas,
                         const std::string &policy);
bool validJointFeatures(const JointFeatures &features);
// Same seed for every full-program probe, including DP unary/pair/rerank.
// Signed log ratio, NOT physical nanoseconds or an additive legacy charge.
double predictJoint(const JointModel &model, const JointFeatures &candidate,
                    const JointFeatures &seed);
} // namespace layoutdp
#endif
