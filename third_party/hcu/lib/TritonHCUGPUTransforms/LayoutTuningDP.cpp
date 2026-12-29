#include "TritonHCUGPUTransforms/LayoutTuningDP.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <cstdint>
#include <tuple>

namespace layoutdp {
LayoutWindowSchedule scheduleLayoutWindows(
    const std::vector<LayoutWindowVariable> &variables, unsigned maxWidth,
    unsigned topK, unsigned proposalBudget) {
  LayoutWindowSchedule out;
  if (!maxWidth || maxWidth > 8 || !topK) {
    out.reason = "invalid window width/top-K"; return out;
  }
  for (unsigned i = 0; i < variables.size(); ++i) {
    if (variables[i].domainSize < 2) {
      out.reason = "window variable needs seed and alternative"; return out;
    }
    std::set<unsigned> seen;
    for (unsigned j : variables[i].neighbors)
      if (j >= variables.size() || i == j || !seen.insert(j).second ||
          std::find(variables[j].neighbors.begin(), variables[j].neighbors.end(), i) == variables[j].neighbors.end()) {
        out.reason = "invalid/asymmetric window adjacency"; return out;
      }
  }
  out.valid = true;
  std::vector<unsigned> visits(variables.size(), 0);
  std::vector<std::set<unsigned>> covered(variables.size());
  std::set<std::vector<std::pair<unsigned, unsigned>>> seenWindows;
  while (!variables.empty()) {
    unsigned width = std::min<size_t>(maxWidth, variables.size());
    auto required = [&](unsigned n) -> uint64_t { return uint64_t(n) * (n + 1) / 2 + topK; };
    while (width && required(width) > proposalBudget - out.reservedTrials) --width;
    if (!width) break;
    LayoutWindow window;
    for (unsigned slot = 0; slot < width; ++slot) {
      unsigned best = variables.size();
      std::tuple<unsigned, int, unsigned> bestKey;
      for (unsigned i = 0; i < variables.size(); ++i) {
        if (std::find(window.variables.begin(), window.variables.end(), i) != window.variables.end()) continue;
        int links = 0;
        for (unsigned selected : window.variables)
          links += std::find(variables[i].neighbors.begin(), variables[i].neighbors.end(), selected) != variables[i].neighbors.end();
        // Breadth first, then actual SSA adjacency, finally stable model order.
        auto key = std::make_tuple(visits[i], -links, i);
        if (best == variables.size() || key < bestKey) { best = i; bestKey = key; }
      }
      window.variables.push_back(best);
      // Different starting ranks avoid a prefix-only layout family. Every
      // revisit advances one rank (no modulo stride that skips alternatives).
      window.candidateRanks.push_back(1 + (uint64_t(visits[best]) + best) % (variables[best].domainSize - 1));
    }
    std::vector<std::pair<unsigned, unsigned>> key;
    for (unsigned slot = 0; slot < window.variables.size(); ++slot) {
      unsigned i = window.variables[slot], rank = window.candidateRanks[slot];
      ++visits[i]; covered[i].insert(rank); key.push_back({i, rank});
    }
    std::sort(key.begin(), key.end());
    if (!seenWindows.insert(key).second) continue;
    window.reservedTrials = required(width);
    out.reservedTrials += window.reservedTrials;
    out.windows.push_back(std::move(window));
    bool complete = true;
    for (unsigned i = 0; i < variables.size(); ++i)
      complete &= covered[i].size() == variables[i].domainSize - 1;
    if (complete) break;
  }
  return out;
}

LayoutDPResult solveLayoutFactors(const LayoutFactorProblem &p, unsigned topK,
                                 unsigned budget) {
  LayoutDPResult out;
  auto fail = [&](const std::string &reason) {
    out.reason = reason; out.candidates.clear(); return out;
  };
  if (!topK || !budget) return fail("DP top-K/state budget must be positive");
  for (unsigned domain : p.domains) if (!domain) return fail("empty variable domain");
  std::vector<std::vector<unsigned>> at(p.domains.size());
  double constant = 0;
  for (unsigned fi = 0; fi < p.factors.size(); ++fi) {
    const auto &f = p.factors[fi];
    size_t size = 1;
    std::set<unsigned> seen;
    for (unsigned vi : f.variables) {
      if (vi >= p.domains.size() || !seen.insert(vi).second)
        return fail("invalid/duplicate factor variable");
      if (size > std::numeric_limits<size_t>::max() / p.domains[vi]) return fail("factor size overflow");
      size *= p.domains[vi];
    }
    if (size != f.costs.size()) return fail("factor table/domain size mismatch");
    for (double cost : f.costs)
      if (std::isnan(cost) || cost == -std::numeric_limits<double>::infinity())
        return fail("NaN/negative-infinite factor");
    if (f.variables.empty()) constant += f.costs[0];
    else at[*std::max_element(f.variables.begin(), f.variables.end())].push_back(fi);
  }
  if (!std::isfinite(constant)) return fail("unknown constant factor");
  using Paths = std::vector<LayoutDPCandidate>;
  std::map<std::vector<unsigned>, Paths> frontier;
  frontier[{}].push_back({{}, constant});
  auto less = [](const LayoutDPCandidate &a, const LayoutDPCandidate &b) {
    return a.cost < b.cost || (a.cost == b.cost && a.labels < b.labels);
  };
  for (unsigned vi = 0; vi < p.domains.size(); ++vi) {
    std::set<unsigned> retained;
    for (const auto &factor : p.factors)
      if (!factor.variables.empty() && *std::max_element(factor.variables.begin(), factor.variables.end()) > vi)
        for (unsigned var : factor.variables) if (var <= vi) retained.insert(var);
    out.maxFrontier = std::max<unsigned>(out.maxFrontier, retained.size());
    std::map<std::vector<unsigned>, Paths> next;
    for (const auto &[key, paths] : frontier) for (const auto &path : paths)
      for (unsigned label = 0; label < p.domains[vi]; ++label) {
        if (out.transitions >= budget) return fail("DP transition budget exhausted");
        ++out.transitions;
        auto candidate = path; candidate.labels.push_back(label);
        for (unsigned fi : at[vi]) {
          const auto &factor = p.factors[fi];
          size_t index = 0;
          for (unsigned var : factor.variables) index = index * p.domains[var] + candidate.labels[var];
          candidate.cost += factor.costs[index];
        }
        if (!std::isfinite(candidate.cost)) { ++out.holes; continue; }
        std::vector<unsigned> live;
        for (unsigned var : retained) live.push_back(candidate.labels[var]);
        auto &bucket = next[live];
        bucket.push_back(std::move(candidate));
        std::sort(bucket.begin(), bucket.end(), less);
        if (bucket.size() > topK) bucket.resize(topK);
      }
    unsigned count = 0;
    for (const auto &[key, paths] : next) {
      if (paths.size() > budget - count) return fail("DP retained-state budget exhausted");
      count += paths.size();
    }
    out.peakStates = std::max(out.peakStates, count);
    frontier = std::move(next);
    if (frontier.empty()) return fail("no finite projected assignment");
  }
  out.complete = true;
  for (const auto &[key, paths] : frontier)
    out.candidates.insert(out.candidates.end(), paths.begin(), paths.end());
  std::sort(out.candidates.begin(), out.candidates.end(), less);
  if (out.candidates.size() > topK) out.candidates.resize(topK);
  return out;
}
}
