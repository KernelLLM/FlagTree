// Explicitly enabled current-layout ordinal scoring. No seed/reference input.
#ifndef TRITON_HCU_LAYOUT_TUNING_ORDINAL_H
#define TRITON_HCU_LAYOUT_TUNING_ORDINAL_H
#include "TritonHCUGPUTransforms/LayoutTuningContext.h"
#include <cctype>
#include <istream>

namespace layoutdp {
inline constexpr const char *ordinalPolicy = "current-layout-ordinal-v19";
inline constexpr const char *ordinalDeploymentVersion = "layout-current-ordinal-deployment-v1";
inline std::vector<std::string> accessOrdinalFeatureNames() {
  std::vector<std::string> names;
  for (const char *kind : {"load", "store"})
    for (const char *metric : {"work", "instructions"})
      for (const char *tag : {"all", "pid_present", "pid_absent", "masked", "address_divrem",
           "address_boundary", "data_math", "data_multiply", "data_add", "data_reduce", "data_dot"})
        names.push_back(std::string("access/")+kind+"_"+metric+"_"+tag);
  return names;
}
struct OrdinalAccessRow {
  bool load = false, pid = false, masked = false;
  double weight = 0, work = 0, instructions = 0;
  // address div/rem, boundary, data math/multiply/add/reduce/dot.
  std::array<double, 7> associations{};
};
inline bool buildAccessOrdinalFeatures(const std::vector<OrdinalAccessRow> &rows, std::vector<double> &out) {
  out.assign(44, 0.);
  for (const auto &row : rows) {
    std::array<double, 11> tags{{1., double(row.pid), double(!row.pid), double(row.masked),
        row.associations[0], row.associations[1], row.associations[2], row.associations[3],
        row.associations[4], row.associations[5], row.associations[6]}};
    for (double x : tags) if (!std::isfinite(x) || x < 0) return false;
    for (double x : {row.weight, row.work, row.instructions}) if (!std::isfinite(x) || x < 0) return false;
    unsigned offset = row.load ? 0 : 22;
    for (unsigned metric = 0; metric < 2; ++metric) {
      double amount = row.weight*(metric ? row.instructions : row.work);
      for (unsigned tag = 0; tag < tags.size(); ++tag) out[offset+metric*11+tag] += amount*tags[tag];
    }
  }
  for (double &x : out) { x = std::log1p(x); if (!std::isfinite(x)) return false; }
  return true;
}
struct OrdinalModel {
  std::string id, sha;
  unsigned dimensions = 0, routeFamilies = 0, families = 0;
  std::vector<double> center, scales, coefficients, lower, upper;
  std::array<double, 3> contextLower{}, contextUpper{};
  double intercept = 0, radiusSquared = 0, residualToleranceSquared = 0;
  std::vector<std::vector<double>> points, basis;
};
struct OrdinalDeployment {
  std::string provenanceSHA, target;
  unsigned threadsPerWarp = 0, numCTAs = 0;
  std::vector<OrdinalModel> models;
  const OrdinalModel *forFamily(const std::string &family) const {
    unsigned bit = workloadFamilyBit(family);
    for (const auto &model : models) if (model.routeFamilies & bit) return &model;
    return nullptr;
  }
};
inline double ordinalDot(const std::vector<double> &a, const std::vector<double> &b) {
  double result = 0;
  for (unsigned i = 0; i < a.size(); ++i) result += a[i]*b[i];
  return result;
}
inline bool validOrdinalModel(const OrdinalModel &m) {
  if ((m.dimensions != 44 && m.dimensions != 88) || !m.routeFamilies || m.families > 255 ||
      (m.routeFamilies & ~m.families) || !std::isfinite(m.intercept) ||
      !std::isfinite(m.radiusSquared) || m.radiusSquared < 0 ||
      !std::isfinite(m.residualToleranceSquared) || m.residualToleranceSquared < 0 ||
      m.points.empty() || m.points.size() > 4096 || m.basis.size() > m.dimensions) return false;
  auto finiteVector = [&](const std::vector<double> &v) {
    return v.size() == m.dimensions && std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
  };
  for (auto *v : {&m.center, &m.scales, &m.coefficients, &m.lower, &m.upper}) if (!finiteVector(*v)) return false;
  for (unsigned i = 0; i < m.dimensions; ++i)
    if (m.scales[i] <= 0 || m.lower[i] > m.upper[i]) return false;
  for (unsigned i = 0; i < 3; ++i)
    if (!std::isfinite(m.contextLower[i]) || !std::isfinite(m.contextUpper[i]) ||
        m.contextLower[i] < (i == 2 ? 0 : 1) || m.contextUpper[i] < m.contextLower[i] ||
        m.contextUpper[i] > (i == 2 ? 1 : i == 0 ? 2147483647.0 : 9007199254740991.0)) return false;
  for (unsigned i = 0; i < m.basis.size(); ++i) {
    if (!finiteVector(m.basis[i])) return false;
    for (unsigned j = 0; j <= i; ++j)
      if (std::abs(ordinalDot(m.basis[i], m.basis[j])-(i == j ? 1. : 0.)) > 1.e-8) return false;
  }
  for (const auto &point : m.points) {
    if (!finiteVector(point)) return false;
    auto residual = point;
    for (unsigned i = 0; i < m.dimensions; ++i) if (point[i] < m.lower[i] || point[i] > m.upper[i]) return false;
    for (const auto &b : m.basis) {
      double amount = ordinalDot(residual, b);
      for (unsigned i = 0; i < m.dimensions; ++i) residual[i] -= amount*b[i];
    }
    if (ordinalDot(residual, residual) > m.residualToleranceSquared+1.e-10) return false;
  }
  return true;
}
inline bool readOrdinalDeployment(std::istream &in, OrdinalDeployment &out) {
  in.imbue(std::locale::classic());
  auto token = [&](const std::string &expected) { std::string value; return bool(in >> value) && value == expected; };
  auto sha = [](const std::string &s) { return s.size() == 64 && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) || (c >= 'a' && c <= 'f'); }); };
  OrdinalDeployment parsed;
  unsigned count;
  if (!token(ordinalDeploymentVersion) || !(in >> parsed.provenanceSHA >> parsed.target >> parsed.threadsPerWarp >> parsed.numCTAs >> count) ||
      !sha(parsed.provenanceSHA) || parsed.target != "hip:gfx936" || parsed.threadsPerWarp != 64 || parsed.numCTAs != 1 || count < 1 || count > 2) return false;
  unsigned routes = 0;
  for (unsigned index = 0; index < count; ++index) {
    OrdinalModel model;
    unsigned points, rank;
    if (!token("model") || !(in >> model.id >> model.sha >> model.dimensions >> model.routeFamilies >> model.families) ||
        !sha(model.sha) || (model.dimensions != 44 && model.dimensions != 88) ||
        (model.id != "joint88__slower_candidate_mean" && model.id != "full44__pair_mean") ||
        (model.id == "joint88__slower_candidate_mean") != (model.dimensions == 88) ||
        (routes & model.routeFamilies)) return false;
    routes |= model.routeFamilies;
    auto names = contextFeatureNames();
    if (model.dimensions == 88) { auto extra = accessOrdinalFeatureNames(); names.insert(names.end(), extra.begin(), extra.end()); }
    if (!token("features")) return false;
    for (const auto &name : names) if (!token(name)) return false;
    for (auto *v : {&model.center, &model.scales, &model.coefficients, &model.lower, &model.upper}) {
      v->resize(model.dimensions);
      for (double &x : *v) if (!(in >> x)) return false;
    }
    for (auto *v : {&model.contextLower, &model.contextUpper}) for (double &x : *v) if (!(in >> x)) return false;
    if (!(in >> model.intercept >> model.radiusSquared >> model.residualToleranceSquared >> points >> rank) ||
        !points || points > 4096 || rank > model.dimensions) return false;
    for (auto *v : {&model.points, &model.basis}) {
      v->resize(v == &model.points ? points : rank, std::vector<double>(model.dimensions));
      for (auto &row : *v) for (double &x : row) if (!(in >> x)) return false;
    }
    if (!validOrdinalModel(model) || !token("end_model")) return false;
    parsed.models.push_back(std::move(model));
  }
  if (!token("end_deployment")) return false;
  std::string trailing;
  if (in >> trailing) return false;
  out = std::move(parsed);
  return true;
}
inline CandidateSupport assessOrdinal(const OrdinalModel &m, const std::vector<double> &features,
                                      const CandidateWorkload &context, double &prediction) {
  CandidateSupport result;
  prediction = std::numeric_limits<double>::infinity();
  auto fail = [&](const char *reason) { result.reason = reason; return result; };
  // The immutable deployment has been validated once by its reader.
  if (!validWorkload(context)) return fail("unknown-or-invalid-context");
  if (!(m.families & workloadFamilyBit(context.family))) return fail("unsupported-family");
  if (features.size() != m.dimensions) return fail("unknown-current-layout-features");
  for (unsigned i = 0; i < 3; ++i) if (context.values[i] < m.contextLower[i] || context.values[i] > m.contextUpper[i]) return fail("context-outside-bounds");
  std::vector<double> z(m.dimensions);
  for (unsigned i = 0; i < m.dimensions; ++i) {
    if (!std::isfinite(features[i]) || features[i] < 0) return fail("unknown-current-layout-features");
    z[i] = (features[i]-m.center[i])/m.scales[i];
    if (!std::isfinite(z[i]) || z[i] < m.lower[i]-1.e-10 || z[i] > m.upper[i]+1.e-10) return fail("candidate-context-outside-box");
  }
  auto residual = z;
  for (const auto &b : m.basis) {
    double amount = ordinalDot(residual, b);
    for (unsigned i = 0; i < m.dimensions; ++i) residual[i] -= amount*b[i];
  }
  result.residualSquared = ordinalDot(residual, residual);
  if (result.residualSquared > m.residualToleranceSquared+1.e-10) return fail("candidate-context-outside-affine-support");
  double nearest = std::numeric_limits<double>::infinity();
  for (const auto &point : m.points) {
    double distance = 0;
    for (unsigned i = 0; i < m.dimensions; ++i) distance += (z[i]-point[i])*(z[i]-point[i]);
    nearest = std::min(nearest, distance);
  }
  result.distanceSquared = nearest;
  if (nearest > m.radiusSquared+1.e-10) return fail("candidate-context-outside-neighborhood");
  prediction = m.intercept+ordinalDot(z, m.coefficients);
  if (!std::isfinite(prediction)) return fail("nonfinite-score");
  result.accepted = true; result.reason = "supported";
  return result;
}
} // namespace layoutdp
#endif
