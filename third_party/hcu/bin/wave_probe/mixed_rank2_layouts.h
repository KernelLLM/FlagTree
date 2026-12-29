// Extend the sealed lane-only candidates with fixed-W blocked geometry.
#include <cstdlib>

#include "rank2_layouts.h"

static Layouts mixedRankTwoLayouts(ttg::BlockedEncodingAttr original) {
  Layouts choices = rankTwoLayouts(original);
  const char *limitText = std::getenv("LAYOUT_MIXED_RANK_TWO_CAP");
  if (!limitText) return choices;
  unsigned limit;
  if (llvm::StringRef(limitText).getAsInteger(10, limit) ||
      (limit && limit < choices.size())) {
    llvm::errs() << "LAYOUT_MIXED_RANK_TWO_CAP must be 0 or at least "
                 << choices.size() << "\n";
    std::exit(6);
  }
  if (limit == choices.size()) return choices;

  auto t = original.getThreadsPerWarp();
  auto w = original.getWarpsPerCTA();
  auto s = original.getSizePerThread();
  auto o = original.getOrder();
  SmallVector<unsigned> size0{1, 2, 4, 8}, size1{1, 2, 4, 8};
  if (!llvm::is_contained(size0, s[0])) size0.push_back(s[0]);
  if (!llvm::is_contained(size1, s[1])) size1.push_back(s[1]);
  llvm::sort(size0);
  llvm::sort(size1);

  const unsigned laneCount = t[0] * t[1], warpCount = w[0] * w[1];
  using Geometry = std::array<unsigned, 5>;
  std::map<unsigned, std::vector<Geometry>> proposals;
  for (unsigned lanes = 1; lanes <= laneCount; lanes *= 2)
    for (unsigned warps = 1; warps <= warpCount; warps *= 2)
      for (unsigned order = 0; order < 2; ++order)
        for (unsigned major : size0)
          for (unsigned minor : size1) {
            const unsigned changed = unsigned(lanes != t[0]) |
                (unsigned(warps != w[0]) << 1) | (unsigned(order != o[0]) << 2) |
                (unsigned(major != s[0]) << 3) | (unsigned(minor != s[1]) << 4);
            if (changed > 1)
              proposals[changed].push_back({lanes, warps, order, major, minor});
          }

  auto distance = [](unsigned left, unsigned right) {
    return std::max(left, right) / std::min(left, right);
  };
  for (auto &[_, bucket] : proposals)
    llvm::stable_sort(bucket, [&](const auto &a, const auto &b) {
      auto priority = [&](const Geometry &g) {
        return std::make_pair(distance(g[0], t[0]) * distance(g[1], w[0]) *
            distance(g[3], s[0]) * distance(g[4], s[1]), g);
      };
      return priority(a) < priority(b);
    });

  // Emit single-axis and joint proposals from each geometry class each round.
  // The bounded domains are nested and keep all seven sealed lane-only labels.
  for (size_t round = 0;; ++round) {
    bool emitted = false;
    for (const auto &[_, bucket] : proposals) {
      if (round >= bucket.size()) continue;
      auto [lanes, warps, order, major, minor] = bucket[round];
      choices.push_back(ttg::BlockedEncodingAttr::get(
          original.getContext(), {major, minor}, {lanes, laneCount / lanes},
          {warps, warpCount / warps}, {order, 1 - order}, original.getCTALayout()));
      emitted = true;
      if (limit && choices.size() == limit) return choices;
    }
    if (!emitted) return choices;
  }
}
