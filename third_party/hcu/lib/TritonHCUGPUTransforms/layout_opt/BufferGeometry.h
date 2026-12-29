// Resolve a physical buffer description without scheduling or charging it.
#pragma once

#include "BufferAddressing.h"
#include "../LayoutTuningBufferServiceDomain.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.h"
#include "Analysis/MemoryAccess.h"
#include "Dialect/TritonHCUGPU/IR/BufferLoadRegisterAlias.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"

namespace layoutdp::scoring {

struct PrivateRevisitRead {
  EarlyAffineBufferRead address;
  mlir::Block *block;
  unsigned phase;
};

inline bool disjointCTATranslations(const std::array<int64_t, 3> &byteStride,
                             llvm::ArrayRef<int64_t> grid, int64_t footprint) {
  using Wide = __int128;
  llvm::SmallVector<std::pair<Wide, int64_t>, 3> axes;
  for (unsigned axis = 0; axis < 3; ++axis)
    if (grid[axis] > 1) {
      Wide stride = byteStride[axis];
      axes.emplace_back(stride < 0 ? -stride : stride, grid[axis]);
    }
  llvm::sort(axes);
  Wide span = footprint;
  // On each axis, a step separates even the enclosing span of all faster axes.
  for (auto [stride, extent] : axes) {
    if (stride < span)
      return false;
    span += stride * (extent - 1);
  }
  return true;
}

inline llvm::DenseMap<unsigned, double> provePrivateBufferRevisits(
    const PrivateBufferRevisitPrices &prices, llvm::ArrayRef<EarlyExecutionInstance> instances,
    llvm::ArrayRef<Rows> accesses, const llvm::DenseMap<int64_t, PrivateRevisitRead> &reads,
    llvm::ArrayRef<int64_t> grid, int64_t total, int64_t warps, int64_t lanes, int64_t segmentBytes) {
  struct Phase {
    std::set<int64_t> segments;
    llvm::SmallVector<unsigned> reads;
    bool dense = true;
  };
  struct Group {
    std::map<unsigned, Phase> phases;
    std::optional<std::array<int64_t, 3>> stride;
    int64_t laneBytes = 0;
    bool compatible = true;
  };
  std::map<std::pair<mlir::Block *, unsigned>, Group> groups;
  for (auto [index, instance] : llvm::enumerate(instances)) {
    auto site = reads.find(instance.operation);
    if (site == reads.end())
      continue;
    const auto &read = site->second;
    auto &group = groups[{read.block, read.address.argument}];
    auto &phase = group.phases[read.phase];
    if (group.stride && *group.stride != read.address.byteStride)
      group.compatible = false;
    group.stride = read.address.byteStride;
    auto found = accesses[instance.scene].find(instance.operation);
    const auto *row = found == accesses[instance.scene].end() ? nullptr : found->second;
    if (!row || !row->getBoolean("available").value_or(false) ||
        !row->getBoolean("mask_known").value_or(false) ||
        row->getInteger("pointer_argument") != int64_t(read.address.argument) ||
        row->getInteger("base_alignment_bytes").value_or(0) < segmentBytes ||
        row->getInteger("base_alignment_bytes").value_or(0) % segmentBytes ||
        row->getInteger("segment_bytes") != segmentBytes || !row->getArray("batches")) {
      phase.dense = false;
      continue;
    }
    int64_t width = row->getInteger("vector_elements").value_or(0) *
                    row->getInteger("element_bytes").value_or(0);
    if (!width || (group.laneBytes && group.laneBytes != width))
      group.compatible = false;
    group.laneBytes = width;
    for (const auto &value : *row->getArray("batches")) {
      auto *batch = value.getAsObject();
      auto *segments = batch ? batch->getArray("relative_segments") : nullptr;
      if (!segments || batch->getInteger("active_lanes") != lanes ||
          batch->getInteger("unique_bytes") != int64_t(segments->size()) * segmentBytes ||
          batch->getInteger("unique_bytes") != lanes * width) {
        phase.dense = false;
        break;
      }
      for (const auto &segment : *segments) {
        int64_t id = segment.getAsInteger().value_or(-1);
        if (id < 0 || id < read.address.firstByte / segmentBytes ||
            id > (read.address.endByte - 1) / segmentBytes) {
          phase.dense = false;
          break;
        }
        if (!phase.segments.insert(id).second)
          phase.dense = false;
      }
    }
    phase.reads.push_back(index);
  }

  llvm::DenseMap<unsigned, double> discounts;
  for (const auto &[key, group] : groups) {
    if (!group.compatible || group.phases.size() != 2)
      continue;
    const auto &first = group.phases.begin()->second;
    const auto &second = group.phases.rbegin()->second;
    // The counter experiment covers one dense private span read in each of
    // two ordered phases. The normal dependence graph still prices both reads.
    if (!first.dense || !second.dense || first.segments.empty() ||
        first.segments != second.segments || first.reads.back() >= second.reads.front() ||
        *first.segments.rbegin() - *first.segments.begin() + 1 != int64_t(first.segments.size()))
      continue;
    const int64_t bytes = int64_t(first.segments.size()) * segmentBytes;
    auto price = prices.savedDeviceFraction.find({total, warps, group.laneBytes, bytes});
    if (price == prices.savedDeviceFraction.end() || !disjointCTATranslations(*group.stride, grid, bytes))
      continue;
    for (auto index : second.reads)
      discounts.try_emplace(index, price->second);
  }
  return discounts;
}

// Native describeCompactBufferMask proves that every active lane in one
// physical packet per wave addresses the next adjacent lane-width word in
// global wave/lane order. This is an alternate serialization of that same
// canonical store, with no implicit owner, lane, or segment assumptions.
inline std::optional<std::vector<int64_t>> compactStoreStaticOffsets(const Object &row,
    const Object *compact, int64_t width, int64_t warps) {
  if (!compact || !llvm::is_contained({1, 2, 4, 8}, warps) ||
      !llvm::is_contained({1, 2, 4, 8, 16}, width) ||
      row.getBoolean("available") != true || row.getBoolean("mask_known") != true ||
      row.getString("owner_slot_policy") != "canonical-store-free-variable-masks" ||
      row.getInteger("segment_bytes") != 16 || row.getInteger("access_batches") != warps)
    return std::nullopt;
  auto element = row.getInteger("element_bytes"), vector = row.getInteger("vector_elements");
  auto masks = readCompactWaveMasks(compact->getArray("wave_masks"));
  auto origin = compact->getInteger("first_relative_byte");
  if (!element || !vector || *element <= 0 || *element > width || *vector <= 0 ||
      *vector > width || width != *element * *vector || !masks || masks->size() != size_t(warps) ||
      !origin || *origin < 0 || *origin % width || *origin > INT64_MAX - warps * 64 * width)
    return std::nullopt;
  auto *batches = row.getArray("batches");
  if (batches && batches->size() != size_t(warps))
    return std::nullopt;
  Array offsets;
  offsets.reserve(warps * 64);
  int64_t phase = *origin % 16, next = phase;
  int64_t active = 0, touchedSegments = 0;
  for (int64_t wave = 0; wave < warps; ++wave) {
    uint64_t mask = (*masks)[wave];
    int64_t slots = llvm::popcount(mask), waveStart = next;
    for (unsigned lane = 0; lane < 64; ++lane) {
      if (mask & (uint64_t{1} << lane)) {
        offsets.push_back(next);
        next += width;
      } else
        offsets.push_back(int64_t{-1});
    }
    active += slots;
    int64_t segments = slots ? (next - 1) / 16 - waveStart / 16 + 1 : 0;
    touchedSegments += segments;
    // A score has full batch geometry. The inventory-only walk omits those
    // redundant counts, retaining the same native compact proof and active
    // element and physical packet counts. Validate everything present.
    if (batches) {
      const auto *batch = (*batches)[wave].getAsObject();
      uint64_t actualMask = 0;
      auto hex = batch ? batch->getString("active_lane_mask_hex") : std::nullopt;
      if (!batch || !hex || hex->getAsInteger(16, actualMask) || actualMask != mask ||
          batch->getInteger("warp") != wave || batch->getInteger("register_group") != 0 ||
          batch->getInteger("active_lanes") != slots || batch->getInteger("active_element_slots") != slots * *vector ||
          batch->getInteger("unique_bytes") != slots * width || batch->getInteger("covered_segments") != segments)
        return std::nullopt;
      const auto *relative = batch->getArray("relative_segments");
      int64_t firstSegment = *origin / 16 + waveStart / 16;
      if (!relative || relative->size() != size_t(segments))
        return std::nullopt;
      for (auto [index, entry] : llvm::enumerate(*relative))
        if (entry.getAsInteger() != firstSegment + int64_t(index))
          return std::nullopt;
    }
  }
  if (row.getInteger("active_element_slots") != active * *vector ||
      (row.get("batch_bytes") && row.getInteger("batch_bytes") != active * width) ||
      (row.get("batch_segment_count") && row.getInteger("batch_segment_count") != touchedSegments))
    return std::nullopt;
  return readStaticBufferOffsets(&offsets, width, warps, 1, /*store=*/true);
}

struct BufferLookupGeometry {
  const Object *geometry = nullptr;
  std::optional<llvm::StringRef> order, lanes;
  std::optional<int64_t> count;
  int64_t prefixColumns = 0, alignment = 0, originPhase = 0;
  bool referenceCache = false, maskKnown = false, aligned = false;
  bool canUseIsolatedWave = false;
  bool recoveredRegularPhaseBasis = false;
  bool recoveredCompactStoreOffsets = false;
  bool recoveredOrdinaryStoreOffsets = false;
  std::optional<CompactBufferKey> compact;
  std::optional<StaticBufferKey> exact;
  std::vector<int64_t> addressBasis;
  unsigned canonicalWaveMask = 0;

  int64_t stripe() const {
    return lanes == "canonical-store" || recoveredRegularPhaseBasis ? 1 :
        geometry->getInteger("packets_per_stripe").value_or(1);
  }
  bool provedOrdinary() const {
    return count && lanes && order && referenceCache && maskKnown &&
        (*lanes == "zero" || aligned);
  }
  BufferConcurrencyKey key(bool store, int64_t width, int64_t warps,
      int64_t residents, int64_t wave) const {
    return {store, width, *count, warps, residents, lanes->str(),
            eitherOrder() ? "wave-major" : order->str(), stripe(),
            bufferWaveRole(*lanes, wave, warps, canonicalWaveMask).str(),
            addressBasis, originPhase, prefixColumns};
  }
  bool eitherOrder() const { return *order == "either" || *order == "all-masked"; }
};

// Generate a static query only from the exact native physical store roster
// and existing address relation, not from the name of a mask class. Keep the
// original register packet order and every masked wave/packet/lane.
inline std::optional<std::vector<int64_t>> ordinaryStoreStaticOffsets(const Object &row,
    const BufferLookupGeometry &proof, int64_t width, int64_t warps) {
  if (!proof.provedOrdinary() || proof.compact || proof.exact || proof.canUseIsolatedWave ||
      !proof.geometry || !proof.count || !llvm::is_contained({1, 2, 4, 8}, warps) ||
      !llvm::is_contained({1, 2, 4, 8, 16}, width) || *proof.count <= 0 || !llvm::isPowerOf2_64(*proof.count) ||
      *proof.count > 64 || warps * *proof.count > 64 || proof.alignment < 16 || proof.alignment % 16 ||
      row.getBoolean("available") != true || row.getBoolean("mask_known") != true ||
      row.getString("owner_slot_policy") != "canonical-store-free-variable-masks" ||
      row.getInteger("segment_bytes") != 16 || row.getInteger("access_batches") != warps * *proof.count ||
      row.get("symbolic_anchors") || row.getObject("buffer_uniform_translation") ||
      row.getObject("buffer_row_activity") || row.getObject("buffer_grouped_predicate"))
    return std::nullopt;
  const int64_t packets = *proof.count;
  const auto *geometry = proof.geometry;
  const auto *inventoryPackets = geometry->getArray("ordinary_store_physical_packets");
  const auto *batches = row.getArray("batches");
  const auto *physical = inventoryPackets ? inventoryPackets : batches;
  auto element = row.getInteger("element_bytes"), vector = row.getInteger("vector_elements");
  if (!physical || physical->size() != size_t(warps * packets) || !element || !vector ||
      *element <= 0 || *element > width || *vector <= 0 || *vector > width || *element * *vector != width)
    return std::nullopt;
  const bool based = proof.order == "address-basis";
  const int64_t stripe = proof.stripe();
  std::optional<int64_t> origin;
  if (based) {
    // The separable address proof covers a complete full-lane relation.
    // Canonical replica-specific endpoints are already handled above.
    auto *basis = geometry->getObject(proof.recoveredRegularPhaseBasis ? "regular_phase_basis" : "address_basis");
    if (!basis || proof.lanes != "full" || stripe != 1 ||
        proof.addressBasis.size() != 6 + llvm::Log2_64(warps) + llvm::Log2_64(packets) ||
        llvm::any_of(proof.addressBasis, [](int64_t delta) { return delta < 0; }))
      return std::nullopt;
    origin = basis->getInteger("first_relative_byte");
  } else {
    if ((proof.order != "wave-major" && proof.order != "packet-major" && proof.order != "either") ||
        !llvm::is_contained({1, 2, 4}, stripe) || packets % stripe)
      return std::nullopt;
    origin = geometry->getInteger("first_relative_byte");
  }
  if (!origin || *origin < 0 || *origin % width || *origin % 16 != proof.originPhase ||
      *origin > INT64_MAX - (int64_t{1} << 32))
    return std::nullopt;
  auto displacement = [&](int64_t coordinate, unsigned offset) {
    int64_t bytes = 0;
    for (; coordinate; coordinate >>= 1, ++offset)
      if (coordinate & 1)
        bytes += proof.addressBasis[offset];
    return bytes;
  };
  if (batches && batches->size() != physical->size())
    return std::nullopt;
  std::vector<int64_t> offsets;
  offsets.reserve(warps * packets * 64);
  int64_t active = 0, touches = 0, minimum = INT64_MAX;
  for (int64_t wave = 0; wave < warps; ++wave) {
    int64_t previousRegister = -1;
    for (int64_t packet = 0; packet < packets; ++packet) {
      const int64_t index = wave * packets + packet;
      auto *physicalPacket = (*physical)[index].getAsObject();
      uint64_t mask = 0;
      auto hex = physicalPacket ? physicalPacket->getString(inventoryPackets ? "lane_mask_hex" : "active_lane_mask_hex") : std::nullopt;
      auto reg = physicalPacket ? physicalPacket->getInteger("register_group") : std::nullopt;
      if (!physicalPacket || physicalPacket->getInteger(inventoryPackets ? "wave" : "warp") != wave ||
          (inventoryPackets && physicalPacket->getInteger("packet") != packet) ||
          !reg || *reg <= previousRegister || !hex || hex->getAsInteger(16, mask) ||
          (based && mask != UINT64_MAX))
        return std::nullopt;
      previousRegister = *reg;
      int64_t packetOrigin;
      if (based)
        packetOrigin = *origin + displacement(wave, 6) + displacement(packet, 6 + llvm::Log2_64(warps));
      else {
        int64_t group = packet / stripe;
        int64_t cell = proof.order == "packet-major" ? group * warps + wave : wave * (packets / stripe) + group;
        packetOrigin = *origin + (cell * 64 * stripe + packet % stripe) * width;
        if (mask && (inventoryPackets ?
            (physicalPacket->getInteger("first_relative_byte") != packetOrigin ||
             physicalPacket->getInteger("lane_stride_bytes") != stripe * width) :
            physicalPacket->getInteger("lane_address_stride_bytes") != stripe * width))
          return std::nullopt;
      }
      std::set<int64_t> segments;
      for (unsigned lane = 0; lane < 64; ++lane) {
        if (!(mask & (uint64_t{1} << lane))) {
          offsets.push_back(-1);
          continue;
        }
        int64_t byte = packetOrigin + (based ? displacement(lane, 0) : lane * stripe * width);
        if (byte < 0 || byte % width || byte > INT64_MAX - width)
          return std::nullopt;
        offsets.push_back(byte);
        minimum = std::min(minimum, byte);
        // Natural lane widths divide the 16-byte reference segment.
        segments.insert(byte / 16);
        ++active;
      }
      touches += segments.size();
      if (batches) {
        const auto *batch = (*batches)[index].getAsObject();
        uint64_t actualMask = 0;
        auto batchHex = batch ? batch->getString("active_lane_mask_hex") : std::nullopt;
        int64_t slots = llvm::popcount(mask);
        if (!batch || !batchHex || batchHex->getAsInteger(16, actualMask) || actualMask != mask ||
            batch->getInteger("warp") != wave || batch->getInteger("register_group") != reg ||
            batch->getInteger("active_lanes") != slots || batch->getInteger("active_element_slots") != slots * *vector ||
            batch->getInteger("unique_bytes") != slots * width || batch->getInteger("covered_segments") != int64_t(segments.size()))
          return std::nullopt;
        const auto *relative = batch->getArray("relative_segments");
        if (!relative || relative->size() != segments.size())
          return std::nullopt;
        auto expected = segments.begin();
        for (const auto &entry : *relative)
          if (entry.getAsInteger() != *expected++)
            return std::nullopt;
      }
    }
  }
  if (!active || row.getInteger("active_element_slots") != active * *vector ||
      (row.get("batch_bytes") && row.getInteger("batch_bytes") != active * width) ||
      (row.get("batch_segment_count") && row.getInteger("batch_segment_count") != touches))
    return std::nullopt;
  // Match the existing explicit-offset geometry's aligned reference origin.
  minimum -= minimum % 16;
  Array normalized;
  normalized.reserve(offsets.size());
  for (auto offset : offsets)
    normalized.push_back(offset < 0 ? -1 : offset - minimum);
  return readStaticBufferOffsets(&normalized, width, warps, packets, /*store=*/true, /*allowFullDerivedQuery=*/true);
}

inline BufferLookupGeometry bufferLookupGeometry(const Profile &profile, const Object &row,
    bool store, int64_t width, int64_t warps, int64_t residents,
    bool measuredIndirect, bool inventory = false) {
  BufferLookupGeometry proof;
  const auto *geometry = proof.geometry = row.getObject("buffer_batch_geometry");
  const bool rowMasked = row.getObject("buffer_row_activity");
  const bool translation = row.getObject("buffer_uniform_translation");
  if (geometry) {
    proof.order = geometry->getString("packet_order");
    proof.lanes = geometry->getString("lane_pattern");
    proof.count = geometry->getInteger("packets_per_wave");
    proof.prefixColumns = geometry->getInteger("row_prefix_columns").value_or(0);
  }
  proof.referenceCache = row.getBoolean("buffer_reference_cache").value_or(false);
  proof.maskKnown = row.getBoolean("mask_known").value_or(false) || rowMasked;
  proof.canUseIsolatedWave = profile.fallbackToIsolatedBufferWave &&
      proof.referenceCache && proof.maskKnown && !rowMasked && !translation &&
      !row.get("symbolic_anchors") && !measuredIndirect;
  proof.alignment = row.getInteger("base_alignment_bytes").value_or(0);
  auto relative = geometry ? geometry->getInteger("first_relative_byte").value_or(-1) : -1;
  const bool alignedBase = proof.alignment >= 16 && proof.alignment % 16 == 0;
  if (!profile.compactBufferPrices.empty() && proof.count == 1 &&
      proof.referenceCache && proof.maskKnown && alignedBase) {
    if (auto *compact = geometry->getObject("compact_mask")) {
      auto origin = compact->getInteger("first_relative_byte").value_or(-1);
      auto masks = readCompactWaveMasks(compact->getArray("wave_masks"));
      if (origin >= 0 && origin % 16 == 0 && masks && masks->size() == size_t(warps)) {
        CompactBufferKey key{store, width, residents, std::move(*masks), {}, 0};
        if (profile.compactBufferPrices.count(key))
          proof.compact = std::move(key);
      }
    }
    if (auto *basis = geometry->getObject("single_wave_address_basis"); !proof.compact && basis) {
      auto origin = basis->getInteger("first_relative_byte").value_or(-1);
      auto masks = readCompactWaveMasks(basis->getArray("wave_masks"));
      auto deltas = readBufferAddressBasis(basis, width, 1, 1);
      if (deltas && masks && masks->size() == size_t(warps) && origin >= 0 && origin % width == 0) {
        CompactBufferKey key{store, width, residents, std::move(*masks), std::move(*deltas), origin % 16};
        if (profile.compactBufferPrices.count(key))
          proof.compact = std::move(key);
      }
    }
  }
  if ((inventory || profile.linearBuffer || !profile.staticBufferPrices.empty()) && !proof.compact &&
      proof.count && profile.hardware.waveSize == 64 && proof.referenceCache &&
      proof.maskKnown && alignedBase && !rowMasked && !translation && !measuredIndirect &&
      !row.get("symbolic_anchors") && (proof.lanes == "other" || proof.lanes == "mixed")) {
    if (auto offsets = readStaticBufferOffsets(geometry->getArray("static_packet_offsets"),
                                              width, warps, *proof.count, store))
      proof.exact = StaticBufferKey{store, width, warps, *proof.count, residents, std::move(*offsets)};
  }
  if ((inventory || profile.linearBuffer || profile.hasBufferAddressBasis) && proof.count &&
      ((!proof.order && proof.lanes == "full") || (rowMasked && proof.lanes == "row-predicate"))) {
    auto *basis = geometry->getObject("address_basis");
    const bool signedLoad = !store && proof.lanes == "full";
    if (auto proved = readBufferAddressBasis(basis, width, warps, *proof.count, signedLoad)) {
      proof.order = "address-basis";
      relative = basis->getInteger("first_relative_byte").value_or(-1);
      proof.addressBasis = std::move(*proved);
    }
  }
  if (profile.hasCanonicalStorePrices && store && proof.count &&
      proof.maskKnown && proof.referenceCache && alignedBase) {
    auto *basis = geometry->getObject("canonical_store_address_basis");
    if (auto proved = readBufferAddressBasis(basis, width, warps, *proof.count)) {
      auto origin = basis->getInteger("first_relative_byte").value_or(-1);
      auto waveMask = canonicalStoreWaveMask(*proved, warps);
      auto firstRole = bufferWaveRole("canonical-store", 0, warps, waveMask);
      if (origin >= 0 && origin % width == 0 &&
          profile.bufferConcurrencyPrices.count(
              {true, width, *proof.count, warps, residents, "canonical-store",
               "address-basis", 1, firstRole.str(), *proved, origin % 16, 0})) {
        proof.lanes = "canonical-store";
        proof.order = "address-basis";
        relative = origin;
        proof.addressBasis = std::move(*proved);
        proof.canonicalWaveMask = waveMask;
      }
    }
  }
  // Recover only an otherwise unpriceable regular nonzero-phase geometry.
  // The original stripe stays in the physical address increments, and the
  // explicit linear-price policy must already have been selected by the caller.
  if (profile.linearBuffer && !proof.compact && !proof.exact && !proof.canUseIsolatedWave &&
      proof.count && proof.lanes == "full" &&
      (proof.order == "wave-major" || proof.order == "packet-major" || proof.order == "either") &&
      proof.referenceCache && proof.maskKnown && alignedBase && relative >= 0 && relative % 16 &&
      relative % width == 0 && !rowMasked && !translation && !measuredIndirect &&
      !row.get("symbolic_anchors") && !row.get("buffer_grouped_predicate")) {
    const auto *basis = geometry->getObject("regular_phase_basis");
    if (auto proved = readBufferAddressBasis(basis, width, warps, *proof.count);
        proved && basis->getInteger("first_relative_byte") == relative && distinctBasisAddresses(*proved)) {
      proof.order = "address-basis";
      proof.addressBasis = std::move(*proved);
      proof.recoveredRegularPhaseBasis = true;
    }
  }
  // Only a separable basis has price keys at nonzero segment phases.
  proof.originPhase = proof.addressBasis.empty() || relative < 0 ? 0 : relative % 16;
  const int64_t alignmentUnit = proof.addressBasis.empty() ? 16 : width;
  proof.aligned = alignedBase && relative >= 0 && relative % alignmentUnit == 0;
  // Keep all previously comparable ordinary and isolated-wave paths. This
  // fallback is an explicit masked geometry only when ordinary order cannot
  // be proved. The exact-offset reader rechecks store destination uniqueness.
  if (profile.linearBuffer && !proof.provedOrdinary() && !proof.canUseIsolatedWave &&
      !proof.compact && !proof.exact && proof.count && profile.hardware.waveSize == 64 &&
      proof.referenceCache && proof.maskKnown && alignedBase && !rowMasked && !translation &&
      !measuredIndirect && !row.get("symbolic_anchors") && !row.get("buffer_grouped_predicate")) {
    if (auto offsets = readStaticBufferOffsets(geometry->getArray("nonordinary_static_packet_offsets"),
                                               width, warps, *proof.count, store))
      proof.exact = StaticBufferKey{store, width, warps, *proof.count, residents, std::move(*offsets)};
    // A compact mask with an existing matched compact price is handled above.
    // Only the otherwise unpriced one-packet canonical store may be converted.
    if (!proof.exact && store && proof.count == 1)
      if (auto offsets = compactStoreStaticOffsets(row, geometry->getObject("compact_mask"), width, warps)) {
        proof.exact = StaticBufferKey{true, width, warps, 1, residents, std::move(*offsets)};
        proof.recoveredCompactStoreOffsets = true;
      }
  }
  return proof;
}

inline bool useBufferRegisterAliases(bool hasRegisterProof, const Object &row,
    bool store, int64_t width, int64_t warps, int64_t residents, const Profile &profile,
    BufferLookupGeometry &proof, Object &physicalGeometry) {
  if (!hasRegisterProof || store || width != 2 ||
      row.getInteger("vector_elements") != 1 || !proof.provedOrdinary() ||
      proof.count.value_or(0) < 8 || *proof.count % 4 || proof.lanes != "full" ||
      proof.order != "address-basis" || !proof.aligned ||
      proof.stripe() != 1 || proof.prefixColumns || proof.compact || proof.exact ||
      row.get("buffer_row_activity") || row.get("buffer_uniform_translation") ||
      row.get("symbolic_anchors") || row.get("buffer_grouped_predicate"))
    return false;
  const size_t packetBase = 6 + llvm::Log2_64(warps);
  if (proof.addressBasis.size() < packetBase + 2 ||
      proof.addressBasis[packetBase] || proof.addressBasis[packetBase + 1])
    return false;
  auto physical = proof;
  physical.count = *proof.count / 4;
  physical.addressBasis.erase(physical.addressBasis.begin() + packetBase,
                              physical.addressBasis.begin() + packetBase + 2);
  // The surviving packet bases must enumerate distinct addresses within each
  // lane. Retain the original segment phase, wave bases and CTA residency.
  std::vector<int64_t> packetOffsets{0};
  auto packetBasis = llvm::ArrayRef(physical.addressBasis).drop_front(packetBase);
  for (auto step : packetBasis) {
    size_t previous = packetOffsets.size();
    for (size_t index = 0; index < previous; ++index) {
      int64_t offset;
      if (llvm::AddOverflow(packetOffsets[index], step, offset))
        return false;
      packetOffsets.push_back(offset);
    }
  }
  llvm::sort(packetOffsets);
  if (std::adjacent_find(packetOffsets.begin(), packetOffsets.end()) != packetOffsets.end())
    return false;
  if (!profile.bufferConcurrencyPrices.count(physical.key(false, width, warps, residents, 0)))
    return false;
  physicalGeometry = *proof.geometry;
  physicalGeometry["packets_per_wave"] = *physical.count;
  (*physicalGeometry.getObject("address_basis"))["packet_basis_bytes"] = Array(packetBasis);
  physicalGeometry["logical_registers_per_wave"] = *proof.count;
  physicalGeometry["logical_registers_per_physical_packet"] = 4;
  physical.geometry = &physicalGeometry;
  proof = std::move(physical);
  return true;
}

inline Object describeBufferProof(const BufferLookupGeometry &proof, int64_t cta,
    int64_t operation, llvm::StringRef semantic, int64_t width,
    int64_t warps, int64_t residents) {
  Object detail{{"cta", cta}, {"operation", operation}, {"semantic", semantic.str()},
                {"lane_bytes", width}, {"base_alignment_bytes", proof.alignment},
                {"waves_per_cta", warps}, {"active_ctas_per_cu", residents},
                {"mask_known", proof.maskKnown}, {"reference_cache", proof.referenceCache}};
  if (proof.geometry)
    detail["batch_geometry"] = Object(*proof.geometry);
  if (proof.recoveredRegularPhaseBasis)
    detail["regular_nonzero_phase_basis_recovered"] = true;
  if (proof.recoveredCompactStoreOffsets)
    detail["compact_store_static_offsets_recovered"] = true;
  if (proof.recoveredOrdinaryStoreOffsets)
    detail["ordinary_store_static_offsets_recovered"] = true;
  return detail;
}

inline Object bufferPriceKey(const BufferConcurrencyKey &key) {
  const auto &[store, width, packets, waves, ctas, lanes, order, stripe, role,
               basis, origin, prefixColumns] = key;
  Object row{{"direction", store ? "store" : "load"}, {"lane_bytes", width},
             {"packets", packets}, {"waves_per_cta", waves}, {"active_ctas_per_cu", ctas},
             {"lane_pattern", lanes}, {"packet_order", order},
             {"packets_per_stripe", stripe}, {"wave_role", role}};
  if (!basis.empty()) {
    auto all = llvm::ArrayRef(basis);
    auto wave = all.drop_front(6).take_front(llvm::Log2_64(waves));
    Object axes{{"lane_basis_bytes", Array(all.take_front(6))},
                {"wave_basis_bytes", Array(wave)},
                {"packet_basis_bytes", Array(all.drop_front(6 + wave.size()))}};
    if (origin)
      axes["origin_phase_bytes"] = origin;
    row["address_basis"] = std::move(axes);
  }
  if (prefixColumns)
    row["row_prefix_columns"] = prefixColumns;
  return row;
}

// Reject geometries the calibrated profile format cannot represent. The
// basis and phase have already been validated by the same proof as scoring.
inline bool supportsBufferPriceKey(const Profile &profile, const BufferConcurrencyKey &key) {
  const auto &[store, width, packets, waves, ctas, lanes, order, stripe, role,
               basis, origin, prefixColumns] = key;
  if (!llvm::is_contained({1, 2, 4, 8, 16}, width) ||
      !llvm::is_contained({1, 2, 4, 8, 16, 32, 64, 128}, packets) ||
      !llvm::is_contained({1, 2, 4, 8}, waves) || ctas < 1 || ctas > 32 ||
      !llvm::is_contained({1, 2, 4}, stripe) || packets % stripe ||
      !llvm::is_contained({"full", "prefix32", "alternating32", "zero",
                           "alternate-waves", "alternate-packets", "last-packet-tail",
                           "alternate-half-waves", "row-predicate", "canonical-store"}, lanes))
    return false;
  if (packets >= 64 && lanes != "full" &&
      (store || packets != 64 || lanes != "row-predicate"))
    return false;
  const bool rowPredicate = lanes == "row-predicate";
  if (rowPredicate && (!profile.bufferRowActivity || store || width != 2 ||
                       order != "address-basis" || ctas != 1 || packets < 8))
    return false;
  if (prefixColumns && (!rowPredicate || prefixColumns < 1 || prefixColumns > 64))
    return false;
  // Canonical-store geometry is selected only after the profile contains a
  // valid first-role key with the identical basis and launch dimensions.
  if (lanes == "canonical-store")
    return true;
  if (order == "address-basis")
    return stripe == 1 && !basis.empty() && (lanes == "full" || rowPredicate) &&
        (!(store || rowPredicate) || distinctBasisAddresses(basis));
  return basis.empty() && (order == "wave-major" || order == "packet-major");
}

} // namespace layoutdp::scoring
