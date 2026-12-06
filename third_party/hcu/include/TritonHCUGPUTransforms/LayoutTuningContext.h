// Experimental current-candidate/context feature and scoring core.
// Pure C++ shared by native diagnostics and CPU parity tests. No deployment reader.
#ifndef TRITON_HCU_LAYOUT_TUNING_CONTEXT_H
#define TRITON_HCU_LAYOUT_TUNING_CONTEXT_H
#include "TritonHCUGPUTransforms/LayoutTuningCandidate.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <locale>
#include <string>
#include <vector>

namespace layoutdp {
inline constexpr const char *contextFeatureVersion = "candidate-scoped-memory-context-v2";
inline constexpr unsigned contextDimensions = 44;
using ScopedMemory = std::array<double, 8>;
using ContextFeatures = std::array<double, contextDimensions>;
inline const std::array<const char *, 8> scopedMemoryNames = {{
    "outside_plain_load", "outside_plain_store", "outside_if_load", "outside_if_store",
    "dynamic_plain_load", "dynamic_plain_store", "dynamic_if_load", "dynamic_if_store"}};
struct CandidateWorkload {
  std::string family;
  // loop_tiles, output_tiles, bias_enabled; absence must never become zero.
  std::array<double, 3> values;
};
inline std::vector<std::string> contextFeatureNames() {
  std::vector<std::string> names;
  for (unsigned i = 2; i < 20; ++i) names.push_back(std::string("candidate/") + candidateFeatureNames[i]);
  for (auto name : scopedMemoryNames) names.push_back(std::string("memory/") + name);
  for (unsigned i = 4; i < 8; ++i) names.push_back(std::string("loop_tiles*") + scopedMemoryNames[i]);
  for (auto name : scopedMemoryNames) names.push_back(std::string("output_tiles*") + name);
  for (auto name : {"packed_live_words", "lds_allocated_bytes"}) names.push_back(std::string("output_tiles*") + name);
  for (unsigned i : {2u, 3u, 6u, 7u}) names.push_back(std::string("bias_enabled*") + scopedMemoryNames[i]);
  return names;
}
inline unsigned workloadFamilyBit(const std::string &family) {
  static const std::array<const char *, 8> names = {{"mm", "addmm", "gemma_rms_norm", "moe_sum",
      "apply_rotary_pos_emb", "skip_layer_norm", "swiglu", "dswiglu"}};
  for (unsigned i = 0; i < names.size(); ++i) if (family == names[i]) return 1u << i;
  return 0;
}
inline bool validWorkload(const CandidateWorkload &c) {
  if (!workloadFamilyBit(c.family)) return false;
  if (c.family != "mm" && c.family != "addmm" && c.values[0] != 1) return false;
  for (double v : c.values) if (!std::isfinite(v) || std::floor(v) != v) return false;
  return c.values[0] >= 1 && c.values[0] <= 2147483647.0 &&
         c.values[1] >= 1 && c.values[1] <= 9007199254740991.0 &&
         (c.values[2] == 0 || (c.family == "addmm" && c.values[2] == 1));
}
inline bool buildContextFeatures(const CandidateFeatures &candidate, const ScopedMemory &scoped,
                                 const CandidateWorkload &context, ContextFeatures &out, std::string &reason) {
  auto fail = [&](const char *s) { reason = s; return false; };
  if (!validWorkload(context)) return fail("unknown-or-invalid-context");
  for (double x : candidate) if (!std::isfinite(x) || x < 0) return fail("unknown-candidate-features");
  for (double x : scoped) if (!std::isfinite(x) || x < 0) return fail("unknown-memory-scope");
  for (unsigned side = 0; side < 2; ++side) {
    double sum = scoped[side] + scoped[side+2] + scoped[side+4] + scoped[side+6];
    if (!std::isfinite(sum) || std::abs(sum-candidate[side]) > 1.e-9*std::max(1.0, candidate[side]))
      return fail("memory-partition-mismatch");
  }
  unsigned n = 0;
  for (unsigned i = 2; i < 20; ++i) out[n++] = std::log1p(candidate[i]);
  for (double x : scoped) out[n++] = std::log1p(x);
  double loops = std::log1p(context.values[0]), tiles = std::log1p(context.values[1]);
  for (unsigned i = 4; i < 8; ++i) out[n++] = loops*std::log1p(scoped[i]);
  for (double x : scoped) out[n++] = tiles*std::log1p(x);
  for (unsigned i : {12u, 13u}) out[n++] = tiles*std::log1p(candidate[i]);
  for (unsigned i : {2u, 3u, 6u, 7u}) out[n++] = context.values[2]*std::log1p(scoped[i]);
  for (double x : out) if (!std::isfinite(x)) return fail("nonfinite-context-feature");
  reason.clear(); return n == contextDimensions;
}
struct ContextScoreModel {
  ContextFeatures center{}, scales{}, coefficients{}, lower{}, upper{};
  std::array<double, 3> contextLower{}, contextUpper{};
  unsigned families = 0; // Stable bits in workloadFamilyBit; all eight declared families.
  double intercept = 0, radiusSquared = 0, residualToleranceSquared = 0;
  std::vector<ContextFeatures> points, basis;
};
inline double contextDot(const ContextFeatures &a, const ContextFeatures &b) {
  double result = 0; for (unsigned i = 0; i < contextDimensions; ++i) result += a[i]*b[i]; return result;
}
inline bool validContextScoreModel(const ContextScoreModel &m) {
  if (!m.families || m.families > 255 || !std::isfinite(m.intercept) ||
      !std::isfinite(m.radiusSquared) || m.radiusSquared < 0 ||
      !std::isfinite(m.residualToleranceSquared) || m.residualToleranceSquared < 0 ||
      m.points.empty() || m.points.size() > 4096 || m.basis.size() > contextDimensions) return false;
  for (unsigned i = 0; i < contextDimensions; ++i)
    if (!std::isfinite(m.center[i]) || !std::isfinite(m.scales[i]) || m.scales[i] <= 0 ||
        !std::isfinite(m.coefficients[i]) || !std::isfinite(m.lower[i]) ||
        !std::isfinite(m.upper[i]) || m.lower[i] > m.upper[i]) return false;
  for (unsigned i = 0; i < 3; ++i)
    if (!std::isfinite(m.contextLower[i]) || !std::isfinite(m.contextUpper[i]) ||
        m.contextLower[i] > m.contextUpper[i] || m.contextLower[i] < (i == 2 ? 0 : 1) ||
        m.contextUpper[i] > (i == 2 ? 1 : i == 0 ? 2147483647.0 : 9007199254740991.0)) return false;
  for (unsigned i = 0; i < m.basis.size(); ++i) {
    for (double v : m.basis[i]) if (!std::isfinite(v)) return false;
    for (unsigned j = 0; j <= i; ++j)
      if (std::abs(contextDot(m.basis[i], m.basis[j]) - (i == j ? 1.0 : 0.0)) > 1.e-8) return false;
  }
  for (const auto &p : m.points) {
    ContextFeatures residual = p;
    for (unsigned i = 0; i < contextDimensions; ++i)
      if (!std::isfinite(p[i]) || p[i] < m.lower[i] || p[i] > m.upper[i]) return false;
    for (const auto &b : m.basis) {
      double amount = contextDot(residual, b);
      for (unsigned i = 0; i < contextDimensions; ++i) residual[i] -= amount*b[i];
    }
    if (contextDot(residual, residual) > m.residualToleranceSquared + 1.e-10) return false;
  }
  return true;
}
inline CandidateSupport assessContext(const ContextScoreModel &m, const ContextFeatures &features,
                                      const CandidateWorkload &context, double &prediction) {
  CandidateSupport decision; prediction = std::numeric_limits<double>::infinity();
  auto fail = [&](const char *reason) { decision.reason = reason; return decision; };
  if (!validContextScoreModel(m)) return fail("invalid-context-model");
  if (!validWorkload(context)) return fail("unknown-or-invalid-context");
  if (!(m.families & workloadFamilyBit(context.family))) return fail("unsupported-family");
  for (unsigned i = 0; i < 3; ++i)
    if (context.values[i] < m.contextLower[i] || context.values[i] > m.contextUpper[i])
      return fail("context-outside-bounds");
  ContextFeatures z;
  for (unsigned i = 0; i < contextDimensions; ++i) {
    if (!std::isfinite(features[i]) || features[i] < 0) return fail("unknown-context-features");
    z[i] = (features[i]-m.center[i])/m.scales[i];
    if (!std::isfinite(z[i])) return fail("unknown-context-features");
    if (z[i] < m.lower[i]-1.e-10 || z[i] > m.upper[i]+1.e-10) return fail("candidate-context-outside-box");
  }
  ContextFeatures residual = z;
  for (const auto &b : m.basis) {
    double amount = contextDot(residual, b);
    for (unsigned i = 0; i < contextDimensions; ++i) residual[i] -= amount*b[i];
  }
  decision.residualSquared = contextDot(residual, residual);
  if (decision.residualSquared > m.residualToleranceSquared+1.e-10)
    return fail("candidate-context-outside-affine-support");
  double nearest = std::numeric_limits<double>::infinity();
  for (const auto &p : m.points) {
    double distance = 0;
    for (unsigned i = 0; i < contextDimensions; ++i) distance += (z[i]-p[i])*(z[i]-p[i]);
    nearest = std::min(nearest, distance);
  }
  decision.distanceSquared = nearest;
  if (nearest > m.radiusSquared+1.e-10) return fail("candidate-context-outside-neighborhood");
  prediction = m.intercept + contextDot(z, m.coefficients);
  if (!std::isfinite(prediction)) { prediction = std::numeric_limits<double>::infinity(); return fail("nonfinite-score"); }
  decision.accepted = true; decision.reason = "supported"; return decision;
}
inline bool readOfflineContextModel(std::istream &in, ContextScoreModel &m) {
  // Deliberately separate from readCandidateModel's deployable format.
  in.imbue(std::locale::classic());
  std::string header;
  if (!(in >> header) || header != "offline-candidate-context-v2") return false;
  for (auto *v : {&m.center, &m.scales, &m.coefficients, &m.lower, &m.upper})
    for (double &x : *v) if (!(in >> x)) return false;
  for (auto *v : {&m.contextLower, &m.contextUpper}) for (double &x : *v) if (!(in >> x)) return false;
  if (!(in >> m.families >> m.intercept >> m.radiusSquared >> m.residualToleranceSquared)) return false;
  for (auto *vectors : {&m.points, &m.basis}) {
    unsigned count;
    if (!(in >> count) || count > (vectors == &m.points ? 4096u : contextDimensions)) return false;
    vectors->resize(count);
    for (auto &v : *vectors) for (double &x : v) if (!(in >> x)) return false;
  }
  in >> std::ws;
  return in.eof() && validContextScoreModel(m);
}
} // namespace layoutdp
#endif
