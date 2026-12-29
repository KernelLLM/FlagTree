#include "TritonHCUGPUTransforms/LayoutTuningJoint.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <locale>

namespace layoutdp {
namespace {
bool sha(const std::string &s) {
  return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}
}
bool readJointModel(std::istream &input, JointModel &model, std::string &reason) {
  input.imbue(std::locale::classic());
  JointModel parsed;
  auto fail = [&]() { reason = "invalid joint deployment-v1 artifact"; return false; };
  auto token = [&](const char *expected) {
    std::string s;
    return bool(input >> s) && s == expected;
  };
  std::string version;
  std::string format;
  if (!(input >> format) || (format != "layout-joint-deployment-v1" && format != "layout-joint-deployment-v2")) return fail();
  parsed.deploymentVersion = format == "layout-joint-deployment-v2" ? 2 : 1;
  if (!token("feature_version") ||
      !(input >> version) || version != jointFeatureVersion) return fail();
  for (auto field : {std::make_pair("model_sha256", &parsed.modelSHA),
                     std::make_pair("validation_sha256", &parsed.validationSHA),
                     std::make_pair("holdout_sha256", &parsed.holdoutSHA),
                     std::make_pair("training_engine_sha256", &parsed.trainingEngineSHA)})
    if (!token(field.first) || !(input >> *field.second) || !sha(*field.second)) return fail();
  // v1 deployment supports only the measured architecture/configuration. A new
  // target/cache policy needs a reviewed deployment version, not a name heuristic.
  if (!token("context") || !token("hip:gfx936") || !token("4") || !token("64") ||
      !token("1") || !token("cold")) return fail();
  parsed.target = "hip:gfx936"; parsed.numWarps = 4; parsed.threadsPerWarp = 64;
  parsed.numCTAs = 1; parsed.cachePolicy = "cold";
  for (size_t i = 0; i < jointFeatureNames.size(); ++i) {
    if (!token(jointFeatureNames[i]) || !(input >> parsed.scales[i] >> parsed.coefficients[i]) ||
        !std::isfinite(parsed.scales[i]) || parsed.scales[i] <= 0 ||
        !std::isfinite(parsed.coefficients[i]) || parsed.coefficients[i] < 0) return fail();
  }
  if (parsed.deploymentVersion == 2) {
    auto vector = [&](JointFeatures &values) {
      for (double &v : values) if (!(input >> v) || !std::isfinite(v)) return false;
      return true;
    };
    if (!token("support") || !token(jointSupportVersion) || !(input >> parsed.supportSHA >> parsed.calibrationSHA) ||
        !sha(parsed.supportSHA) || !sha(parsed.calibrationSHA) || !token("radii") ||
        !(input >> parsed.deltaRadiusSquared >> parsed.seedRadiusSquared) ||
        !std::isfinite(parsed.deltaRadiusSquared) || parsed.deltaRadiusSquared < 0 ||
        !std::isfinite(parsed.seedRadiusSquared) || parsed.seedRadiusSquared < 0) return fail();
    if (!token("lower") || !vector(parsed.lower) || !token("upper") || !vector(parsed.upper) ||
        !token("seed_lower") || !vector(parsed.seedLower) || !token("seed_upper") || !vector(parsed.seedUpper)) return fail();
    auto points = [&](const char *name, std::vector<JointFeatures> &values) {
      unsigned count = 0;
      std::string text;
      if (!token(name) || !(input >> text) || text.empty() || text.size() > 4) return false;
      for (char c : text) {
        if (c < '0' || c > '9') return false;
        count = count * 10 + unsigned(c - '0');
      }
      if (!count || count > 4096 || text != std::to_string(count)) return false;
      values.resize(count);
      for (auto &p : values) if (!token("point") || !vector(p)) return false;
      return true;
    };
    if (!points("delta_points", parsed.deltaPoints) || !points("seed_points", parsed.seedPoints)) return fail();
    // Verify bounds against the serialized points; no hand-edited enlarged box.
    for (size_t j = 0; j < jointFeatureNames.size(); ++j) {
      double lo = 0, hi = 0;
      for (const auto &p : parsed.deltaPoints) { lo = std::min(lo, p[j]); hi = std::max(hi, p[j]); }
      if (lo != parsed.lower[j] || hi != parsed.upper[j]) return fail();
      lo = hi = parsed.seedPoints.front()[j];
      for (const auto &p : parsed.seedPoints) { lo = std::min(lo, p[j]); hi = std::max(hi, p[j]); }
      if (lo < 0 || lo != parsed.seedLower[j] || hi != parsed.seedUpper[j]) return fail();
    }
  }
  if (!token("end")) return fail();
  input >> std::ws;
  if (!input.eof()) return fail();
  model = parsed; // Invalid input never partially installs a model.
  reason.clear();
  return true;
}
bool jointContextMatches(const JointModel &model, const std::string &target,
                         unsigned warps, unsigned threads, unsigned ctas,
                         const std::string &policy) {
  return target == model.target && warps == model.numWarps &&
         threads == model.threadsPerWarp && ctas == model.numCTAs &&
         policy == (model.deploymentVersion == 2 ? jointSupportedPolicy : jointDeploymentPolicy) && model.cachePolicy == "cold";
}
bool validJointFeatures(const JointFeatures &features) {
  return std::all_of(features.begin(), features.end(), [](double v) {
    return std::isfinite(v) && v >= 0;
  });
}
JointSupportDecision assessJointSupport(const JointModel &model,
                                       const JointFeatures &candidate,
                                       const JointFeatures &seed, bool seedOnly) {
  JointSupportDecision result;
  if (model.deploymentVersion != 2 || model.seedPoints.empty() || model.deltaPoints.empty()) {
    result.reason = "unguarded-model"; return result;
  }
  if (!validJointFeatures(seed) || !validJointFeatures(candidate)) return result;
  JointFeatures seedLog{}, delta{};
  for (size_t j = 0; j < seed.size(); ++j) {
    seedLog[j] = std::log1p(seed[j]);
    delta[j] = std::log1p(candidate[j]) - seedLog[j];
    if (seedLog[j] < model.seedLower[j] - 1.e-12 || seedLog[j] > model.seedUpper[j] + 1.e-12) {
      result.reason = "seed-outside-box"; result.feature = j; return result;
    }
  }
  auto nearest = [&](const JointFeatures &query, const std::vector<JointFeatures> &points, bool isSeed) {
    double best = std::numeric_limits<double>::infinity();
    for (const auto &p : points) {
      double d = 0;
      for (size_t j = 0; j < p.size(); ++j) {
        double scale = isSeed ? std::max(1.0, model.scales[j]) : model.scales[j];
        double v = (query[j] - p[j]) / scale;
        d += v * v;
      }
      best = std::min(best, d);
    }
    return best;
  };
  result.distanceSquared = nearest(seedLog, model.seedPoints, true);
  if (result.distanceSquared > model.seedRadiusSquared + 1.e-12) {
    result.reason = "seed-outside-neighborhood"; return result;
  }
  if (seedOnly || std::all_of(delta.begin(), delta.end(), [](double d) { return d == 0; })) {
    result.accepted = true; result.reason = "seed-control"; result.distanceSquared = 0; return result;
  }
  result.distanceSquared = std::numeric_limits<double>::quiet_NaN();
  for (size_t j = 0; j < delta.size(); ++j) {
    if (delta[j] < model.lower[j] - 1.e-12 || delta[j] > model.upper[j] + 1.e-12) {
      result.reason = "delta-outside-box"; result.feature = j; return result;
    }
  }
  result.distanceSquared = nearest(delta, model.deltaPoints, false);
  result.accepted = result.distanceSquared <= model.deltaRadiusSquared + 1.e-12;
  result.reason = result.accepted ? "supported" : "delta-outside-neighborhood";
  return result;
}
double predictJoint(const JointModel &model, const JointFeatures &candidate,
                    const JointFeatures &seed) {
  if (!validJointFeatures(candidate) || !validJointFeatures(seed))
    return std::numeric_limits<double>::infinity();
  double result = 0;
  for (size_t i = 0; i < candidate.size(); ++i) {
    if (!std::isfinite(model.scales[i]) || model.scales[i] <= 0 ||
        !std::isfinite(model.coefficients[i]) || model.coefficients[i] < 0)
      return std::numeric_limits<double>::infinity();
    result += (std::log1p(candidate[i]) - std::log1p(seed[i])) / model.scales[i] * model.coefficients[i];
  }
  return std::isfinite(result) ? result : std::numeric_limits<double>::infinity();
}
} // namespace layoutdp
