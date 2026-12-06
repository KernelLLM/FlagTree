#include "TritonHCUGPUTransforms/LayoutTuningCandidate.h"
#include <algorithm>
#include <cmath>
#include <locale>

namespace layoutdp {
namespace {
double dot(const CandidateFeatures &a, const CandidateFeatures &b) {
  double sum = 0;
  for (size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
  return sum;
}
bool finite(const CandidateFeatures &v) {
  return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}
bool normalize(const CandidateModel &m, const CandidateFeatures &v, CandidateFeatures &z) {
  for (size_t i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i]) || v[i] < 0 || !std::isfinite(m.center[i]) ||
        !std::isfinite(m.scales[i]) || m.scales[i] <= 0) return false;
    z[i] = (std::log1p(v[i]) - m.center[i]) / m.scales[i];
  }
  return finite(z);
}
double residual(const CandidateModel &m, CandidateFeatures z) {
  for (const auto &b : m.basis) {
    double amount = dot(z, b);
    for (size_t i = 0; i < z.size(); ++i) z[i] -= amount * b[i];
  }
  return dot(z, z);
}
}
bool validCandidateModel(const CandidateModel &m) {
  if (!finite(m.center) || !finite(m.scales) || !finite(m.coefficients) ||
      !finite(m.lower) || !finite(m.upper) || !std::isfinite(m.intercept) ||
      !std::isfinite(m.radiusSquared) || m.radiusSquared < 0 ||
      !std::isfinite(m.residualToleranceSquared) || m.residualToleranceSquared < 0 ||
      m.points.empty() || m.points.size() > 4096 || m.basis.size() > 20) return false;
  for (size_t j = 0; j < m.scales.size(); ++j)
    if (m.scales[j] <= 0 || m.lower[j] > m.upper[j]) return false;
  for (size_t i = 0; i < m.basis.size(); ++i) {
    if (!finite(m.basis[i])) return false;
    for (size_t j = 0; j <= i; ++j)
      if (std::abs(dot(m.basis[i], m.basis[j]) - (i == j ? 1.0 : 0.0)) > 1.e-8) return false;
  }
  for (const auto &p : m.points)
    if (!finite(p) || residual(m, p) > m.residualToleranceSquared + 1.e-10) return false;
  for (size_t j = 0; j < m.scales.size(); ++j) {
    double lo = m.points.front()[j], hi = lo;
    for (const auto &p : m.points) { lo = std::min(lo, p[j]); hi = std::max(hi, p[j]); }
    if (lo != m.lower[j] || hi != m.upper[j]) return false;
  }
  return true;
}
double predictCandidate(const CandidateModel &m, const CandidateFeatures &v) {
  CandidateFeatures z{};
  if (!normalize(m, v, z) || !finite(m.coefficients)) return std::numeric_limits<double>::infinity();
  double value = m.intercept + dot(z, m.coefficients);
  return std::isfinite(value) ? value : std::numeric_limits<double>::infinity();
}
CandidateSupport assessCandidate(const CandidateModel &m, const CandidateFeatures &v) {
  CandidateSupport result;
  CandidateFeatures z{};
  if (!normalize(m, v, z) || m.points.empty()) return result;
  for (size_t j = 0; j < z.size(); ++j)
    if (z[j] < m.lower[j] - 1.e-10 || z[j] > m.upper[j] + 1.e-10) {
      result.reason = "candidate-outside-box"; return result;
    }
  result.residualSquared = residual(m, z);
  if (result.residualSquared > m.residualToleranceSquared + 1.e-10) {
    result.reason = "candidate-outside-affine-support"; return result;
  }
  double best = std::numeric_limits<double>::infinity();
  for (const auto &p : m.points) {
    double distance = 0;
    for (size_t j = 0; j < z.size(); ++j) distance += (z[j] - p[j]) * (z[j] - p[j]);
    best = std::min(best, distance);
  }
  result.distanceSquared = best;
  result.accepted = best <= m.radiusSquared + 1.e-10;
  result.reason = result.accepted ? "supported" : "candidate-outside-neighborhood";
  return result;
}
bool readCandidateModel(std::istream &in, CandidateModel &model, std::string &reason) {
  in.imbue(std::locale::classic());
  CandidateModel m;
  auto fail = [&]() { reason = "invalid candidate-v3 deployment artifact"; return false; };
  auto token = [&](const char *expected) { std::string s; return bool(in >> s) && s == expected; };
  auto sha = [&](std::string &s) {
    return bool(in >> s) && s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
      return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
  };
  auto vector = [&](CandidateFeatures &v) { for (double &x : v) if (!(in >> x) || !std::isfinite(x)) return false; return true; };
  if (!token("layout-candidate-deployment-v3") || !token("feature_version") ||
      !token(candidateFeatureVersion) || !token("model_sha256") || !sha(m.modelSHA) ||
      !token("calibration_sha256") || !sha(m.calibrationSHA) ||
      !token("validation_sha256") || !sha(m.validationSHA) ||
      !token("holdout_sha256") || !sha(m.holdoutSHA) ||
      !token("context") || !(in >> m.target >> m.numWarps >> m.threadsPerWarp >> m.numCTAs) ||
      m.target != "hip:gfx936" || m.numWarps != 4 || m.threadsPerWarp != 64 || m.numCTAs != 1 ||
      !token("cold") || !token("intercept") || !(in >> m.intercept)) return fail();
  for (size_t j = 0; j < candidateFeatureNames.size(); ++j)
    if (!token(candidateFeatureNames[j]) || !(in >> m.center[j] >> m.scales[j] >> m.coefficients[j])) return fail();
  if (!token("support") || !token("candidate-box-affine-loco95-v3") ||
      !(in >> m.radiusSquared >> m.residualToleranceSquared) ||
      !token("lower") || !vector(m.lower) || !token("upper") || !vector(m.upper)) return fail();
  for (const char *kind : {"points", "basis"}) {
    unsigned n = 0;
    if (!token(kind) || !(in >> n) || n > (std::string(kind) == "basis" ? 20u : 4096u)) return fail();
    auto &vs = std::string(kind) == "basis" ? m.basis : m.points;
    vs.resize(n);
    for (auto &v : vs) if (!token("vector") || !vector(v)) return fail();
  }
  if (!token("end") || !validCandidateModel(m)) return fail();
  in >> std::ws;
  if (!in.eof()) return fail();
  model = std::move(m); reason.clear(); return true;
}
} // namespace layoutdp
