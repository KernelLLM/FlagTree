// Static Buffer service applicability facts. No pricing or scheduling effects.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace layoutdp::buffer_service_domain {

using Int = int64_t;
constexpr Int Maximum = std::numeric_limits<Int>::max();

struct AffineReuse {
  Int equalAddressGroupCTAs;
  Int translationGroups;
  bool disjointTranslationIntervals;
};
struct ReadAddressReuse {
  AffineReuse addressing;
  bool writeIsolationProved;
};

// Input is an existing proved affine read with PID-independent mask and
// valid range. Equal address sets within a zero-stride
// axis group are proved; overlap among distinct translated groups is
// generally unknown. Only bounding-span disjointness is established here.
inline std::optional<AffineReuse> describeAffineReuse(
    const std::array<Int, 3> &grid, const std::array<Int, 3> &byteStride,
    Int firstByte, Int endByte) {
  if (firstByte < 0 || endByte <= firstByte)
    return std::nullopt;
  Int total = 1, equal = 1;
  std::vector<std::pair<Int, Int>> translated;
  for (unsigned axis = 0; axis < grid.size(); ++axis) {
    auto extent = grid[axis];
    if (extent < 1 || total > Maximum / extent)
      return std::nullopt;
    total *= extent;
    if (extent == 1)
      continue;
    auto stride = byteStride[axis];
    if (!stride)
      equal *= extent; // equal is bounded by checked total
    else {
      // An INT64_MIN stride cannot have a safely represented span proof.
      if (stride == std::numeric_limits<Int>::min())
        return std::nullopt;
      translated.emplace_back(stride < 0 ? -stride : stride, extent);
    }
  }
  std::sort(translated.begin(), translated.end());
  Int span = endByte - firstByte;
  for (auto [step, extent] : translated) {
    // By induction, disjoint earlier translated intervals fit into span.
    // A larger axis is disjoint if its translation separates that entire
    // range; interval overlap is not itself evidence of address overlap.
    if (step < span || extent - 1 > (Maximum - span) / step)
      return AffineReuse{equal, total / equal, false};
    span += (extent - 1) * step;
  }
  return AffineReuse{equal, total / equal, true};
}

inline bool accumulate(Int &total, Int count, Int multiplicity) {
  if (count < 0 || multiplicity < 0 ||
      (count && multiplicity > (Maximum - total) / count))
    return false;
  total += count * multiplicity;
  return true;
}

struct PaidBatches {
  bool valid = true;
  bool store = false;
  Int waveBatches = 0, wavePackets = 0, multiPacketBatches = 0;
  Int uniformProgressBatches = 0, uniformProgressPackets = 0;
  Int primaryReferenceBytes = 0, replicaReferenceBytes = 0;
  Int minWidth = Maximum, maxWidth = 0;
  Int minPackets = Maximum, maxPackets = 0;
  Int minResidents = Maximum, maxResidents = 0;

  void record(bool isStore, Int width, Int packets, Int residentCTAs,
      Int segments, Int replicas, Int segmentBytes, Int occurrences,
      bool uniformPacketProgress) {
    if (!valid)
      return;
    if (occurrences < 0 || packets < 1 || width < 1 || residentCTAs < 1 ||
        segments < 0 || replicas < 0 || replicas > segments || segmentBytes < 1 ||
        (waveBatches && store != isStore) ||
        (segments - replicas > Maximum / segmentBytes) ||
        (replicas > Maximum / segmentBytes)) {
      valid = false;
      return;
    }
    if (!occurrences)
      return;
    store = isStore;
    valid = accumulate(waveBatches, 1, occurrences) &&
            accumulate(wavePackets, packets, occurrences) &&
            accumulate(multiPacketBatches, packets > 1, occurrences) &&
            accumulate(uniformProgressBatches, uniformPacketProgress, occurrences) &&
            accumulate(uniformProgressPackets, uniformPacketProgress ? packets : 0, occurrences) &&
            accumulate(primaryReferenceBytes, (segments - replicas) * segmentBytes, occurrences) &&
            accumulate(replicaReferenceBytes, replicas * segmentBytes, occurrences);
    minWidth = std::min(minWidth, width);
    maxWidth = std::max(maxWidth, width);
    minPackets = std::min(minPackets, packets);
    maxPackets = std::max(maxPackets, packets);
    minResidents = std::min(minResidents, residentCTAs);
    maxResidents = std::max(maxResidents, residentCTAs);
  }

  void scale(Int multiple) {
    if (!valid)
      return;
    if (multiple < 1) {
      valid = false;
      return;
    }
    for (auto *count : {&waveBatches, &wavePackets, &multiPacketBatches,
                        &uniformProgressBatches, &uniformProgressPackets,
                        &primaryReferenceBytes, &replicaReferenceBytes}) {
      if (*count > Maximum / multiple) {
        valid = false;
        return;
      }
      *count *= multiple;
    }
  }

  // Arithmetic of reference requests for proven equal address groups;
  // never a claimed hardware cache hit, timing, unique byte count, or bound.
  std::optional<Int> repeatedPrimaryReferenceBytes(const AffineReuse &reuse) const {
    if (!valid || reuse.equalAddressGroupCTAs < 1 ||
        primaryReferenceBytes % reuse.equalAddressGroupCTAs)
      return std::nullopt;
    return primaryReferenceBytes - primaryReferenceBytes / reuse.equalAddressGroupCTAs;
  }
};

} // namespace layoutdp::buffer_service_domain
