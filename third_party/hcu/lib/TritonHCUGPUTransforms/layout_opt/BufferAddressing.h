// Common key validation for measured cases and statically proved accesses.
#pragma once

#include "ServiceProfile.h"
#include "llvm/Support/MathExtras.h"

namespace layoutdp::scoring {

inline std::optional<std::vector<int64_t>> readBufferAddressBasis(
    const Object *basis, int64_t width, int64_t waves, int64_t packets,
    bool allowSigned = false) {
  if (!basis || width <= 0 || waves <= 0 || packets <= 0)
    return std::nullopt;
  std::vector<int64_t> result;
  int64_t span = width;
  constexpr int64_t limit = int64_t{1} << 31;
  for (auto [name, count] : {std::pair<llvm::StringRef, unsigned>{"lane_basis_bytes", 6},
                             {"wave_basis_bytes", llvm::Log2_64(waves)},
                             {"packet_basis_bytes", llvm::Log2_64(packets)}}) {
    auto *axis = basis->getArray(name);
    if (!axis || axis->size() != count)
      return std::nullopt;
    for (const auto &value : *axis) {
      auto delta = value.getAsInteger();
      if (!delta || *delta <= -limit || *delta >= limit || *delta % width ||
          (*delta < 0 && !allowSigned))
        return std::nullopt;
      span += std::abs(*delta);
      result.push_back(*delta);
    }
  }
  if (span >= limit)
    return std::nullopt;
  return result;
}

inline std::optional<int64_t> readBasisOrigin(const Object &basis, int64_t width) {
  if (!basis.get("origin_phase_bytes"))
    return 0;
  auto phase = basis.getInteger("origin_phase_bytes");
  if (!phase || *phase < 0 || *phase >= 16 || *phase % width)
    return std::nullopt;
  return phase;
}

inline bool distinctBasisAddresses(std::vector<int64_t> basis) {
  llvm::sort(basis);
  int64_t covered = 0;
  for (auto delta : basis) {
    if (delta <= covered)
      return false;
    covered += delta;
  }
  return true;
}

inline bool distinctCanonicalStoreAddresses(llvm::ArrayRef<int64_t> basis) {
  auto lane = basis.take_front(6);
  const auto replicas = llvm::count(lane, int64_t{0});
  if (!replicas || replicas == 6)
    return false;
  std::vector<int64_t> owners;
  for (auto delta : lane)
    if (delta)
      owners.push_back(delta);
  auto remaining = basis.drop_front(6);
  owners.insert(owners.end(), remaining.begin(), remaining.end());
  return distinctBasisAddresses(std::move(owners));
}

inline bool basisFields(const Object *basis) {
  return fields(basis, {"lane_basis_bytes", "wave_basis_bytes", "packet_basis_bytes"},
                {"origin_phase_bytes"});
}

inline std::optional<std::vector<uint64_t>> readCompactWaveMasks(const Array *array) {
  if (!array || !llvm::is_contained({1, 2, 4, 8}, int(array->size())))
    return std::nullopt;
  std::vector<uint64_t> masks;
  unsigned active = 0;
  for (const auto &entry : *array) {
    auto hex = entry.getAsString();
    uint64_t mask = 0;
    if (!hex || hex->empty() || hex->size() > 16 || hex->getAsInteger(16, mask))
      return std::nullopt;
    masks.push_back(mask);
    active += llvm::popcount(mask);
  }
  if (!active || active == masks.size() * 64)
    return std::nullopt;
  return masks;
}

inline std::optional<std::vector<int64_t>> readStaticBufferOffsets(
    const Array *array, int64_t width, int64_t waves, int64_t packets, bool store,
    bool allowFullDerivedQuery = false) {
  if (!llvm::is_contained({1, 2, 4, 8}, waves) ||
      !llvm::is_contained({1, 2, 4, 8, 16, 32, 64}, packets) ||
      waves * packets > 64 ||
      !llvm::is_contained({1, 2, 4, 8, 16}, width) ||
      !array || array->size() != size_t(waves * packets * 64))
    return std::nullopt;
  std::vector<int64_t> offsets;
  offsets.reserve(array->size());
  llvm::SmallDenseSet<int64_t, 64> owners;
  bool masked = false;
  int64_t first = 16;
  for (const auto &value : *array) {
    auto offset = value.getAsInteger();
    if (!offset || *offset < -1 || *offset >= (int64_t{1} << 25))
      return std::nullopt;
    if (*offset == -1) {
      masked = true;
    } else {
      if (*offset % width || (store && !owners.insert(*offset).second))
        return std::nullopt;
      first = std::min(first, *offset);
    }
    offsets.push_back(*offset);
  }
  // The static profile format remains partial-mask-only. A native proved
  // fully active ordered store may use this validator for a formula query.
  if ((!masked && !allowFullDerivedQuery) || first == 16)
    return std::nullopt;
  return offsets;
}

} // namespace layoutdp::scoring
