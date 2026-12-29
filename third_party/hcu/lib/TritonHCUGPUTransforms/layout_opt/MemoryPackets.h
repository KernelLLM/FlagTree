// Build and verify packet, register and producer readiness facts.
#pragma once

#include "BufferGeometry.h"
#include "InstructionFacts.h"
#include "TritonHCUGPUTransforms/LayoutTuningTransport.h"
#include "Analysis/HCUGPUAllocation.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"

namespace layoutdp::scoring {

struct MemoryPacket {
  int64_t segments, replicas, registerGroup, activeSlots;
  bool denselyCoveredSegments;
  int64_t nonOverlappingLaneStride;
};
struct WaveMemoryBatches {
  int64_t count = 0;
  int64_t segments = 0;
  int64_t replicaSegments = 0;
  std::vector<MemoryPacket> packets;
  int64_t exactAnchorBatches = 0;
};

inline std::vector<WaveMemoryBatches> summarizeWaveMemory(const Object &access, int64_t warps,
                                                 bool countReplicas, bool retainWaveSegments,
                                                 bool packetize,
                                                 bool checkDenseSegments,
                                                 bool symbolicSameTranslation,
                                                 int64_t logicalGroupsPerPacket) {
  std::vector<WaveMemoryBatches> summary(warps);
  auto *batches = access.getArray("batches");
  if (!batches)
    return summary;
  std::set<std::pair<int64_t, std::vector<int64_t>>> signatures;
  std::vector<std::set<int64_t>> waveSegments(retainWaveSegments ? warps : 0);
  for (const auto &entry : *batches) {
    const auto &batch = *entry.getAsObject();
    const auto logicalGroup = *batch.getInteger("register_group");
    if (logicalGroup % logicalGroupsPerPacket)
      continue;
    const auto physicalGroup = logicalGroup / logicalGroupsPerPacket;
    const auto waveIndex = *batch.getInteger("warp");
    auto &wave = summary[waveIndex];
    const auto *segments = batch.getArray("relative_segments");
    int64_t segmentCount = *batch.getInteger("covered_segments");
    auto exactAnchors = batch.getBoolean("segment_count_independent_of_anchor_overlap").value_or(false);
    if (exactAnchors)
      ++wave.exactAnchorBatches;
    if (!segments && symbolicSameTranslation && !exactAnchors) {
      llvm::SmallVector<int64_t, 32> unionOffsets;
      for (const auto &pair : *batch.getArray("relative_anchor_segments"))
        unionOffsets.push_back(*(*pair.getAsArray())[1].getAsInteger());
      llvm::sort(unionOffsets);
      segmentCount = std::distance(unionOffsets.begin(),
                                   std::unique(unionOffsets.begin(), unionOffsets.end()));
    }
    ++wave.count;
    wave.segments += segmentCount;
    int64_t replicas = 0;
    if (countReplicas && segments) {
      std::vector<int64_t> footprint;
      footprint.reserve(segmentCount);
      for (const auto &offset : *segments)
        footprint.push_back(*offset.getAsInteger());
      // Access rows are per operation instance and have one pointer root.
      // Equal geometry in the same register step on another wave can hit.
      if (!signatures.emplace(physicalGroup, std::move(footprint)).second)
        replicas = segmentCount;
      if (retainWaveSegments) {
        auto &seen = waveSegments[waveIndex];
        int64_t reused = 0;
        for (const auto &offset : *segments)
          reused += !seen.insert(*offset.getAsInteger()).second;
        replicas = std::max(replicas, reused);
      }
    }
    wave.replicaSegments += replicas;
    if (packetize) {
      const auto activeSlots = *batch.getInteger("active_element_slots");
      const auto uniqueBytes = *batch.getInteger("unique_bytes");
      bool dense = checkDenseSegments && segments && !segments->empty() &&
                   __int128(*segments->back().getAsInteger()) - *segments->front().getAsInteger() + 1 ==
                       segmentCount &&
                   uniqueBytes == segmentCount * *access.getInteger("segment_bytes");
      const auto laneStride = checkDenseSegments && segments && !segments->empty() &&
          uniqueBytes == activeSlots * *access.getInteger("element_bytes")
          ? batch.getInteger("lane_address_stride_bytes").value_or(0) : 0;
      wave.packets.push_back({segmentCount, replicas,
                              physicalGroup,
                              activeSlots, dense, laneStride});
    }
  }
  return summary;
}

struct RegisterInputs {
  int64_t count = 0;
  IDs producers;
};

struct RegisterView {
  int64_t producer;
  std::vector<int32_t> registers;
};

struct RegisterReadiness {
  std::vector<int64_t> groups;
  IDs common;
};

struct BufferReadWindow {
  std::map<int64_t, int64_t> packetAt;
  ExchangePrice endpoint;
  int64_t wordsPerSegment;
  int64_t uniqueWaves;
  int64_t pointerRoots;
  bool perRequestMaskOffset;
  bool storageDisjoint;
};

struct MaskedReadWriteScope {
  int64_t headerReads = 0, scalarReads = 0, outputWrites = 0;
  bool terminalWrites = true, storageDisjoint = true, knownRoots = true;

  void include(const MaskedReadWriteScope &other) {
    headerReads = std::max(headerReads, other.headerReads);
    scalarReads = std::max(scalarReads, other.scalarReads);
    outputWrites = std::max(outputWrites, other.outputWrites);
    terminalWrites &= other.terminalWrites;
    storageDisjoint &= other.storageDisjoint;
    knownRoots &= other.knownRoots;
  }
};

inline MaskedReadWriteScope inspectMaskedReadWrite(
    llvm::ArrayRef<EarlyExecutionInstance> instances, llvm::ArrayRef<Rows> accesses,
    const LayoutExecutionContext &context) {
  MaskedReadWriteScope scope;
  IDs readRoots, writtenRoots;
  for (const auto &instance : instances) {
    auto name = instance.name;
    const bool bufferRead = name == "hcug.buffer_load";
    const bool scalarRead = name == "tt.load";
    const bool store = name == "hcug.buffer_store" || name == "tt.store";
    if (!bufferRead && !scalarRead && !store)
      continue;
    const auto &scene = accesses[instance.scene];
    auto access = scene.find(instance.operation);
    auto argument = access == scene.end() ? std::nullopt :
        access->second->getInteger("pointer_argument");
    scope.knownRoots &= argument.has_value();
    if (store) {
      scope.terminalWrites &= !instance.inLoop && name == "hcug.buffer_store";
      ++scope.outputWrites;
      if (argument)
        scope.storageDisjoint &= writtenRoots.insert(*argument).second;
    } else {
      scope.terminalWrites &= scope.outputWrites == 0 && (!bufferRead || scope.scalarReads == 0);
      if (bufferRead)
        ++scope.headerReads;
      else
        ++scope.scalarReads;
      if (argument)
        readRoots.insert(*argument);
    }
  }
  scope.storageDisjoint &= scope.knownRoots && !readRoots.empty() && !writtenRoots.empty();
  for (auto write = writtenRoots.begin(); write != writtenRoots.end(); ++write) {
    for (auto read : readRoots)
      scope.storageDisjoint &= context.disjointStorage(read, *write);
    for (auto other = std::next(write); other != writtenRoots.end(); ++other)
      scope.storageDisjoint &= context.disjointStorage(*write, *other);
  }
  return scope;
}

inline std::optional<BufferReadWindow> proveBufferReadWindow(
    const BufferReadWindowPrices &prices, llvm::ArrayRef<EarlyExecutionInstance> instances,
    llvm::ArrayRef<Rows> accesses, int64_t grid, int64_t waves,
    const LayoutExecutionContext &context) {
  using Footprint = std::pair<int64_t, int64_t>; // pointer argument, first segment.
  struct Packet {
    int64_t instance, phase;
    llvm::SmallVector<Footprint, 8> waveFootprints;
  };
  llvm::SmallVector<Packet, 32> packets;
  IDs pointerRoots;
  bool perRequestMaskOffset = true;
  for (auto [index, instance] : llvm::enumerate(instances)) {
    auto name = instance.name;
    if (instance.inLoop ||
        name.starts_with("scf.") || name.starts_with("cf.") || name == "ttg.local_barrier")
      break;
    const bool usesPriorPacket = llvm::any_of(instance.dependencies, [&](int64_t dependency) {
      return llvm::any_of(packets, [&](const auto &packet) {
        return packet.instance == dependency;
      });
    });
    if (name != "hcug.buffer_load") {
      if (!instance.memoryEffectNone ||
          (!packets.empty() && !name.starts_with("arith.")) || usesPriorPacket)
        break;
      continue;
    }
    if (packets.size() == 32 || usesPriorPacket)
      return std::nullopt;
    const auto &scene = accesses[instance.scene];
    auto access = scene.find(instance.operation);
    if (access == scene.end())
      return std::nullopt;
    const auto &row = *access->second;
    auto *geometry = row.getObject("buffer_batch_geometry");
    const auto *basis = geometry ? geometry->getObject("address_basis") : nullptr;
    auto origin = basis ? basis->getInteger("first_relative_byte") : std::nullopt;
    auto pointer = row.getInteger("pointer_argument");
    auto *batches = row.getArray("batches");
    if (!row.getBoolean("available").value_or(false) ||
        !row.getBoolean("buffer_reference_cache").value_or(false) ||
        !row.getBoolean("mask_known").value_or(false) ||
        row.getInteger("element_bytes") != 4 || row.getInteger("vector_elements") != 1 ||
        row.getInteger("segment_bytes") != 16 || row.getInteger("base_alignment_bytes").value_or(0) < 16 ||
        !geometry || geometry->getString("lane_pattern") != "full" || !origin || *origin < 0 ||
        *origin % 4 || !pointer || !batches || batches->size() != size_t(waves))
      return std::nullopt;
    Packet packet{int64_t(index), *origin % 16, {}};
    for (auto [wave, value] : llvm::enumerate(*batches)) {
      const auto &batch = *value.getAsObject();
      auto *segments = batch.getArray("relative_segments");
      if (batch.getInteger("warp") != int64_t(wave) ||
          batch.getInteger("register_group") != 0 ||
          batch.getInteger("active_element_slots") != 64 ||
          batch.getInteger("lane_address_stride_bytes") != 64 ||
          !segments || segments->size() != 64)
        return std::nullopt;
      auto first = *segments->front().getAsInteger();
      for (auto [lane, segment] : llvm::enumerate(*segments))
        if (segment.getAsInteger() != first + 4 * int64_t(lane))
          return std::nullopt;
      packet.waveFootprints.emplace_back(*pointer, first);
    }
    pointerRoots.insert(*pointer);
    perRequestMaskOffset &= row.getBoolean("buffer_reference_instructions") == false;
    packets.push_back(std::move(packet));
  }
  if (!llvm::is_contained({8, 16, 32}, int64_t(packets.size())))
    return std::nullopt;
  const int64_t uniqueWaves = std::set<Footprint>(packets.front().waveFootprints.begin(),
                                                packets.front().waveFootprints.end()).size();
  if (!llvm::is_contained({1, 2, 4, 8}, uniqueWaves))
    return std::nullopt;
  for (const auto &packet : packets)
    for (int64_t wave = 0; wave < waves; ++wave)
      if (packet.waveFootprints[wave] != packet.waveFootprints[wave % uniqueWaves])
        return std::nullopt;
  const auto wordsPerSegment = packets[0].waveFootprints == packets[1].waveFootprints ? 4 : 1;
  std::map<std::pair<int64_t, int64_t>, std::set<int64_t>> segmentStarts;
  for (auto [index, packet] : llvm::enumerate(packets)) {
    if (index % wordsPerSegment) {
      if (packet.phase != int64_t(4 * (index % wordsPerSegment)) ||
          packet.waveFootprints != packets[index - index % wordsPerSegment].waveFootprints)
        return std::nullopt;
      continue;
    }
    if (packet.phase != 0)
      return std::nullopt;
    for (const auto &[pointer, start] : llvm::ArrayRef(packet.waveFootprints).take_front(uniqueWaves)) {
      // The 64 lane segments are every fourth segment. Equal residue
      // intervals must be disjoint between different physical packets.
      auto &starts = segmentStarts[{pointer, start % 4}];
      auto next = starts.lower_bound(start);
      if ((next != starts.end() && *next - start <= 252) ||
          (next != starts.begin() && start - *std::prev(next) <= 252))
        return std::nullopt;
      starts.insert(next, start);
    }
  }
  bool storageDisjoint = true;
  for (auto a = pointerRoots.begin(); a != pointerRoots.end(); ++a)
    for (auto b = std::next(a); b != pointerRoots.end(); ++b)
      storageDisjoint &= context.disjointStorage(*a, *b);
  // Adjacent unmasked offsets can be combined into vector VMEM by the
  // downstream machine optimizer. An explicit mask emits a separately
  // selected offset for each load. Actual widths are checked after ranking.
  if (prices.requireScalarContract &&
      (!storageDisjoint || (wordsPerSegment > 1 && !perRequestMaskOffset)))
    return std::nullopt;
  auto priceAt = [&](int64_t ctas) {
    return prices.endpoints.find({ctas, waves, int64_t(packets.size()), wordsPerSegment, uniqueWaves});
  };
  auto low = priceAt(32), high = priceAt(80);
  if (grid < 32 || grid > 80 || low == prices.endpoints.end() || high == prices.endpoints.end())
    return std::nullopt;
  const double weight = (grid - 32) / 48.;
  const auto &a = low->second, &b = high->second;
  BufferReadWindow window{{}, {a.issue + weight * (b.issue - a.issue),
                                a.completion + weight * (b.completion - a.completion)},
                          wordsPerSegment, uniqueWaves, int64_t(pointerRoots.size()),
                          perRequestMaskOffset, storageDisjoint};
  for (auto [index, packet] : llvm::enumerate(packets))
    window.packetAt.emplace(packet.instance, int64_t(index));
  return window;
}

constexpr llvm::StringLiteral packedCompareKey =
    "arith.cmpf|tensor:f32,tensor:f32->tensor:i1|predicate=une|packed_mask";
constexpr llvm::StringLiteral packedAndKey =
    "arith.andi|tensor:i1,tensor:i1->tensor:i1|packed_mask";
constexpr llvm::StringLiteral packedSelectKey = "buffer.mask_select|wave64_i1_to_i32";
constexpr llvm::StringLiteral packedSelectAfterAndKey =
    "buffer.mask_select|wave64_i1_to_i32|after_packed_and";

// A broadcast or expansion can carry readiness through a view only if the
// projected lane, wave and CTA coordinates stay fixed. Invert just the
// register coordinates, where broadcast may reuse one source register.
inline std::vector<int32_t> localViewRegisters(mlir::Operation &op) {
  namespace tt = mlir::triton;
  auto expansion = mlir::dyn_cast<tt::ExpandDimsOp>(op);
  if (!expansion && !mlir::isa<tt::BroadcastOp>(op))
    return {};
  auto src = mlir::cast<mlir::RankedTensorType>(op.getOperand(0).getType());
  auto dst = mlir::cast<mlir::RankedTensorType>(op.getResult(0).getType());
  auto srcLayout = tt::gpu::toLinearLayout(src), dstLayout = tt::gpu::toLinearLayout(dst);
  auto reg = mlir::StringAttr::get(op.getContext(), "register");
  auto project = [&](llvm::ArrayRef<int32_t> coordinate) {
    llvm::SmallVector<int32_t> result;
    for (int64_t axis = 0; axis < dst.getRank(); ++axis) {
      if (expansion && axis == expansion.getAxis())
        continue;
      auto srcAxis = result.size();
      result.push_back(src.getDimSize(srcAxis) == 1 ? 0 : coordinate[axis]);
    }
    return result;
  };
  for (auto dim : {"lane", "warp", "block"}) {
    auto name = mlir::StringAttr::get(op.getContext(), dim);
    auto srcDim = srcLayout.getBases().find(name), dstDim = dstLayout.getBases().find(name);
    if (srcDim == srcLayout.getBases().end() || dstDim == dstLayout.getBases().end())
      return {};
    const auto &srcBases = srcDim->second;
    const auto &dstBases = dstDim->second;
    if (srcBases.size() != dstBases.size())
      return {};
    for (auto [a, b] : llvm::zip(srcBases, dstBases))
      if (!llvm::equal(a, project(b)))
        return {};
  }
  auto coordinates = [&](const tt::LinearLayout &layout, int32_t index) {
    llvm::SmallVector<std::pair<mlir::StringAttr, int32_t>> point;
    for (auto dim : layout.getInDimNames())
      point.emplace_back(dim, dim == reg ? index : 0);
    llvm::SmallVector<int32_t> result;
    for (auto [_, value] : layout.apply(point))
      result.push_back(value);
    return result;
  };
  std::map<llvm::SmallVector<int32_t>, int32_t> registers;
  for (int32_t i = 0; i < srcLayout.getInDimSize(reg); ++i)
    if (!registers.emplace(coordinates(srcLayout, i), i).second)
      return {};
  std::vector<int32_t> mapping;
  for (int32_t i = 0; i < dstLayout.getInDimSize(reg); ++i) {
    auto found = registers.find(project(coordinates(dstLayout, i)));
    if (found == registers.end())
      return {};
    mapping.push_back(found->second);
  }
  return mapping;
}

struct PackedMaskPlan {
  llvm::SmallVector<mlir::Operation *> comparisons, intersections;
};

// Follow an exclusive tensor predicate back through local physical views.
// Shared compares and general tensor booleans can have materialized i1 users.
inline void collectPackedMask(mlir::Value value, PackedMaskPlan &plan, unsigned &budget) {
  if (!budget || !value || !value.hasOneUse())
    return;
  --budget;
  auto *op = value.getDefiningOp();
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  if (!op || !type || !type.getElementType().isInteger(1))
    return;
  namespace arith = mlir::arith;
  if (auto compare = mlir::dyn_cast<arith::CmpFOp>(op)) {
    auto constant = compare.getRhs().getDefiningOp<arith::ConstantOp>();
    auto splat = constant ? mlir::dyn_cast<mlir::DenseFPElementsAttr>(constant.getValue())
                          : mlir::DenseFPElementsAttr{};
    auto input = mlir::dyn_cast<mlir::RankedTensorType>(compare.getLhs().getType());
    if (input && input.getElementType().isF32() && compare.getPredicate() == arith::CmpFPredicate::UNE &&
        splat && splat.isSplat() && splat.getSplatValue<llvm::APFloat>().isZero())
      plan.comparisons.push_back(op);
    return;
  }
  if (mlir::isa<arith::AndIOp>(op) && llvm::all_of(op->getOperandTypes(), [&](auto t) { return t == type; })) {
    plan.intersections.push_back(op);
    for (auto operand : op->getOperands())
      collectPackedMask(operand, plan, budget);
  } else if (!localViewRegisters(*op).empty()) {
    collectPackedMask(op->getOperand(0), plan, budget);
  }
}

// Identical shapes and encodings preserve the physical coordinate across
// pointwise SSA edges. The execution graph binds these edges to instances.
inline std::map<int64_t, RegisterInputs> registerInputs(
    llvm::ArrayRef<mlir::Operation *> operations,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIDs,
    const std::map<int64_t, RegisterView> &viewRegisters, bool bufferProgress) {
  std::map<int64_t, RegisterInputs> result;
  for (auto *op : operations) {
    auto type = localPointwiseTensor(*op);
    if (bufferProgress && mlir::isa<mlir::triton::hcugpu::BufferLoadOp>(op))
      type = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!type || op->getNumOperands() == 0)
      continue;
    IDs producers;
    for (auto value : op->getOperands()) {
      auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
      if (!tensor || tensor.getShape() != type.getShape() || tensor.getEncoding() != type.getEncoding())
        continue;
      auto *producer = value.getDefiningOp();
      if (!producer)
        continue;
      auto producerId = operationIDs.lookup(producer);
      if (mlir::isa<mlir::triton::LoadOp>(producer) || localPointwiseTensor(*producer) ||
          (bufferProgress && (mlir::isa<mlir::triton::hcugpu::BufferLoadOp>(producer) ||
                             viewRegisters.count(producerId))))
        producers.insert(producerId);
    }
    if (producers.empty())
      continue;
    auto reg = mlir::StringAttr::get(op->getContext(), "register");
    auto count = mlir::triton::gpu::toLinearLayout(type).getInDimSize(reg);
    if (count <= 1)
      continue;
    for (auto producer : producers)
      result[producer].count = count;
    result[operationIDs.lookup(op)] = {count, std::move(producers)};
  }
  return result;
}

} // namespace layoutdp::scoring
