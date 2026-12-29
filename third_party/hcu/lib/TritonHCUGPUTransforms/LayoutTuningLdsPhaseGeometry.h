#ifndef TRITON_HCU_LAYOUT_TUNING_LDS_PHASE_GEOMETRY_H
#define TRITON_HCU_LAYOUT_TUNING_LDS_PHASE_GEOMETRY_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/JSON.h"
#include "triton/Tools/LinearLayout.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <set>

namespace layoutdp::lds_phase_geometry {

// Counts relative LDS address geometry, never physical transfers or timing.
// A repeated scratch region reuses this geometry per repetition. Distinct
// words in one phase can eliminate duplicate-address bank visits, but do not
// imply that duplicate lanes cease issuing the DS instruction.
struct PhaseStats {
  int64_t phases = 0;
  int64_t distinctWordVisits = 0;
  int64_t bankPhaseWork = 0;
  int64_t maxBankRounds = 0;
  std::array<int64_t, 33> histogram{};

  void add(const std::array<int64_t, 64> &starts, int64_t bytesPerLane,
           bool noncontiguousB128) {
    const int64_t lanesPerPhase = 32 / (bytesPerLane / 4);
    // Public AMD MI 32-bank B128 read grouping. Independent gfx936
    // permutations discriminate it from contiguous eight-lane phases;
    // that evidence does not establish every other physical LDS phase.
    static constexpr std::array<std::array<int, 2>, 4> readStarts{{
        {{0, 20}}, {{4, 16}}, {{8, 28}}, {{12, 24}}}};
    for (int64_t phase = 0; phase < 64 / lanesPerPhase; ++phase) {
      std::array<llvm::SmallVector<int64_t, 4>, 32> words;
      for (int64_t i = 0; i < lanesPerPhase; ++i) {
        int64_t lane = phase * lanesPerPhase + i;
        if (noncontiguousB128)
          lane = (phase / 4) * 32 + readStarts[phase % 4][i / 4] + i % 4;
        const int64_t begin = starts[lane] / 4;
        const int64_t end = (starts[lane] + bytesPerLane - 1) / 4;
        for (int64_t word = begin; word <= end; ++word) {
          auto &bank = words[word % words.size()];
          if (!llvm::is_contained(bank, word)) bank.push_back(word);
        }
      }
      int64_t rounds = 0;
      for (const auto &bank : words) {
        distinctWordVisits += bank.size();
        rounds = std::max<int64_t>(rounds, bank.size());
      }
      ++phases;
      bankPhaseWork += rounds;
      maxBankRounds = std::max(maxBankRounds, rounds);
      ++histogram[rounds];
    }
  }

  llvm::json::Object json(llvm::StringRef model) const {
    llvm::json::Object counts;
    for (unsigned rounds = 0; rounds < histogram.size(); ++rounds)
      if (histogram[rounds]) counts[std::to_string(rounds)] = histogram[rounds];
    return llvm::json::Object{{"phase_model", model.str()},
        {"nonempty_phases", phases}, {"sum_distinct_word_visits", distinctWordVisits},
        {"sum_max_distinct_words_per_bank_per_phase", bankPhaseWork},
        {"max_distinct_words_per_bank_per_phase", maxBankRounds},
        {"rounds_histogram", std::move(counts)}};
  }
};

inline llvm::json::Object describe(const mlir::triton::LinearLayout &layout,
                                   int64_t vector, int64_t storageBits,
                                   bool read, uint64_t budget) {
  using llvm::json::Object;
  auto unavailable = [](llvm::StringRef reason) {
    return Object{{"available", false}, {"reason", reason.str()}};
  };
  if (storageBits % 8 || vector < 1)
    return unavailable("requires byte-sized vector element ownership");
  const int64_t elementBytes = storageBits / 8;
  const int64_t laneBytes = vector * elementBytes;
  if (!llvm::is_contained({4, 8, 16}, laneBytes))
    return unavailable("bank-phase model covers only B32/B64/B128 full-lane packets");
  auto *ctx = (*layout.getOutDimNames().begin()).getContext();
  auto reg = mlir::StringAttr::get(ctx, "register");
  auto lane = mlir::StringAttr::get(ctx, "lane");
  auto warp = mlir::StringAttr::get(ctx, "warp");
  auto offset = mlir::StringAttr::get(ctx, "offset");
  // Trivial omitted input dimensions have no addressing contribution.
  for (auto dim : layout.getInDimNames())
    if (dim != reg && dim != lane && dim != warp && layout.getInDimSize(dim) != 1)
      return unavailable("relative LDS addressing has additional nontrivial dimensions");
  for (auto dim : {reg, lane, warp})
    if (!llvm::is_contained(layout.getInDimNames(), dim))
      return unavailable("relative LDS addressing misses a physical dimension");
  auto mapped = layout.sublayout({reg, lane, warp}, {offset});
  const int64_t registers = mapped.getInDimSize(reg);
  const int64_t lanes = mapped.getInDimSize(lane);
  const int64_t waves = mapped.getInDimSize(warp);
  if (lanes != 64 || waves < 1 || registers < vector || registers % vector)
    return unavailable("unsupported physical Wave64 vector geometry");
  // A packet-safe diagnostic is optional. Bound work independently of the
  // score's larger execution ownership budget, with no change to price paths.
  constexpr uint64_t maxPoints = 65536;
  if (uint64_t(registers) * lanes * waves > std::min(budget, maxPoints))
    return unavailable("bounded LDS geometry diagnostic exceeds ownership budget");
  const auto registersPerPacket = mlir::triton::LinearLayout::identity1D(vector, reg, offset);
  if (!divideLeft(mapped, registersPerPacket))
    return unavailable("vector permutation does not prove contiguous elements");

  PhaseStats contiguous, noncontiguous;
  std::set<int64_t> allWords, allPackets;
  int64_t wavePacketUniqueAddresses = 0;
  const int64_t groups = registers / vector;
  for (int64_t w = 0; w < waves; ++w) {
    for (int64_t group = 0; group < groups; ++group) {
      std::array<int64_t, 64> starts;
      std::set<int64_t> wavePacketAddresses;
      for (int32_t l = 0; l < lanes; ++l) {
        auto elementOffset = mapped.apply({{reg, int32_t(group * vector)},
            {lane, l}, {warp, int32_t(w)}}).front().second;
        const int64_t start = int64_t(elementOffset) * elementBytes;
        if (start < 0 || start % laneBytes ||
            start + laneBytes > int64_t(mapped.getTotalOutDimSize()) * elementBytes)
          return unavailable("relative vector packet is unaligned or outside scratch");
        starts[l] = start;
        wavePacketAddresses.insert(start);
        allPackets.insert(start);
        for (int64_t word = start / 4; word < (start + laneBytes) / 4; ++word)
          allWords.insert(word);
      }
      wavePacketUniqueAddresses += wavePacketAddresses.size();
      contiguous.add(starts, laneBytes, false);
      if (laneBytes == 16) noncontiguous.add(starts, laneBytes, true);
    }
  }

  const int64_t issuedLanePackets = waves * groups * lanes;
  llvm::json::Array models;
  models.push_back(contiguous.json("contiguous_lane_groups"));
  if (laneBytes == 16)
    models.push_back(noncontiguous.json("amd_mi_b128_read_noncontiguous"));
  return Object{{"available", true}, {"scope", "relative CTA scratch addresses per repetition"},
      {"direction", read ? "read" : "write"}, {"lane_bytes", laneBytes},
      {"physical_waves", waves}, {"packets_per_wave", groups},
      {"issued_lane_packets", issuedLanePackets}, {"issued_lane_bytes", issuedLanePackets * laneBytes},
      {"unique_packet_starts_cta", int64_t(allPackets.size())},
      {"unique_word_addresses_cta", int64_t(allWords.size())},
      {"sum_unique_packet_starts_across_wave_packets", wavePacketUniqueAddresses},
      {"duplicate_lane_packet_addresses", issuedLanePackets - wavePacketUniqueAddresses},
      {"candidate_phase_models", std::move(models)},
      {"preferred_diagnostic_model", read && laneBytes == 16 ?
          "amd_mi_b128_read_noncontiguous" : "contiguous_lane_groups"},
      {"phase_evidence", read && laneBytes == 16 ?
          "independent gfx936 B128 read permutation contrast; wave64 80CU" :
          "logical geometry hypothesis, physical phase unverified"},
      {"scratch_base_alignment_assumed", true}, {"lane_owner_reduction_claimed", false},
      {"physical_phase_proved", false}, {"hardware_time_or_rate_claimed", false},
      {"already_weighted_by_phase_rounds", true}};
}
} // namespace layoutdp::lds_phase_geometry
#endif
