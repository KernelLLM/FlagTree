#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutTuningMmacWindow.h"

#include "Analysis/AxisInfoExt.h"
#include "Analysis/HCUGPUAllocation.h"
#include "Analysis/MatrixLayout.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/MfmaGroup.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/Membar.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <vector>

namespace layoutdp {
namespace {
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
using llvm::json::Array;
using llvm::json::Object;

Object fail(llvm::StringRef reason) {
  return Object{{"available", false}, {"failure", reason.str()}};
}

unsigned nativeInstructionK(mlir::Type a, mlir::Type b,
                            mlir::Type accumulator) {
  if (a == b && (a.isF16() || a.isBF16()) && accumulator.isF32())
    return 16;
  if (a.isSignlessInteger(8) && b.isSignlessInteger(8) &&
      accumulator.isSignlessInteger(32))
    return 32;
  return 0;
}

mlir::RankedTensorType withEncoding(mlir::RankedTensorType type,
                                    mlir::Attribute encoding) {
  return mlir::RankedTensorType::get(type.getShape(), type.getElementType(),
                                     encoding);
}

Object collectMmacGeometry(tt::DotOp dot, int64_t launchWaves,
                           mlir::RankedTensorType a, mlir::RankedTensorType b,
                           mlir::RankedTensorType result) {
  auto encoding =
      mlir::dyn_cast_or_null<ttg::AMDMfmaEncodingAttr>(result.getEncoding());
  if (!encoding || !encoding.isHCUMmac() || encoding.getVersion() != 3 ||
      encoding.getMmacLayout() != ttg::MmacLayout::LEGACY ||
      encoding.getIsTransposed())
    return fail("requires an encoded gfx936 legacy MMAC dot");
  auto aEncoding =
      mlir::dyn_cast_or_null<ttg::DotOperandEncodingAttr>(a.getEncoding());
  auto bEncoding =
      mlir::dyn_cast_or_null<ttg::DotOperandEncodingAttr>(b.getEncoding());
  if (!aEncoding || !bEncoding || aEncoding.getParent() != encoding ||
      bEncoding.getParent() != encoding || aEncoding.getOpIdx() != 0 ||
      bEncoding.getOpIdx() != 1 ||
      aEncoding.getKWidth() != bEncoding.getKWidth())
    return fail("matched MMAC operand encodings required");
  int rank = result.getRank();
  if ((rank != 2 && rank != 3) || a.getRank() != rank || b.getRank() != rank ||
      !a.hasStaticShape() || !b.hasStaticShape() || !result.hasStaticShape())
    return fail("requires static rank-two or batched rank-three dot");
  auto shape = encoding.getInstrShape();
  const bool nativeF32 = a.getElementType().isF32() && b.getElementType().isF32() &&
                         result.getElementType().isF32() &&
                         dot.getInputPrecision() != tt::InputPrecision::TF32;
  unsigned instructionK = nativeF32 ? 8 : nativeInstructionK(
      a.getElementType(), b.getElementType(), result.getElementType());
  if (!instructionK || shape.size() != 3 || shape[0] != 16 || shape[1] != 16 ||
      shape[2] != instructionK)
    return fail("no calibrated native MMAC type and tile");
  int64_t kBase = shape[2] / 4;
  int64_t kWidth = aEncoding.getKWidth();
  int64_t k = a.getDimSize(rank - 1);
  if (kWidth < kBase || kWidth > 1024 || kWidth % kBase || k <= 0 ||
      k % (4 * kWidth) || k != b.getDimSize(rank - 2))
    return fail("partial K or incompatible operand packing");
  auto warps = encoding.getWarpsPerCTA();
  auto tiles = encoding.getTilesPerWarp();
  // The textual rank-two encoding may carry a trailing implicit unit tile.
  if (warps.size() != size_t(rank) || tiles.size() < size_t(rank) ||
      !llvm::all_of(tiles.drop_front(rank),
                    [](unsigned tile) { return tile == 1; }))
    return fail("invalid MMAC tile rank");
  int64_t assignedWaves = 1, logicalWaves = 1;
  for (unsigned axis = 0; axis < unsigned(rank); ++axis) {
    int64_t instructionExtent = rank == 3 && axis == 0 ? 1 : 16;
    if (!warps[axis] || warps[axis] > launchWaves || !tiles[axis] ||
        tiles[axis] > 65536)
      return fail("invalid MMAC wave or tile extent");
    int64_t tileExtent = instructionExtent * tiles[axis];
    int64_t group = tileExtent * warps[axis];
    int64_t dimension = result.getDimSize(axis);
    if (dimension <= 0 || dimension % tileExtent ||
        (dimension >= group ? dimension % group : group % dimension) ||
        (rank == 3 && axis == 0 && tiles[axis] != 1))
      return fail("requires whole MMAC tiles with uniform output wave replication");
    assignedWaves *= warps[axis];
    logicalWaves *= std::min<int64_t>(warps[axis], dimension / tileExtent);
  }
  if (assignedWaves != launchWaves)
    return fail("MMAC layout wave count disagrees with launch");
  auto repA = encoding.getRepForOperand(a.getShape(), kWidth, 0);
  auto repB = encoding.getRepForOperand(b.getShape(), kWidth, 1);
  if (repA[0] != repB[0] || repA[2] != repB[1])
    return fail("MMAC operand repetition mismatch");
  __int128 chains = __int128(repA[0]) * repA[1] * repB[2];
  __int128 depth = __int128(repA[2]) * kWidth / kBase;
  if (chains <= 0 || depth <= 0 ||
      chains * depth > std::numeric_limits<int64_t>::max() / launchWaves)
    return fail("MMAC work exceeds report range");

  auto reg = mlir::StringAttr::get(dot.getContext(), "register");
  auto slots = [&](mlir::RankedTensorType type) {
    return ttg::toLinearLayout(type).getInDimSize(reg);
  };
  Object replicaWork;
  if (logicalWaves != assignedWaves) {
    auto warp = mlir::StringAttr::get(dot.getContext(), "warp");
    auto resultLayout = ttg::toLinearLayout(result);
    auto masks = resultLayout.getFreeVariableMasks();
    unsigned replicaMask = masks.lookup(warp);
    // A redundant output wave is a true replica only if the same wave
    // bits are invisible to both operands and the result. Refuse coupled
    // bases that would require changing the lane or register as well.
    auto zeroWarpBits = [&](mlir::RankedTensorType type) {
      auto layout = ttg::toLinearLayout(type);
      unsigned mask = 0;
      for (auto [index, basis] : llvm::enumerate(layout.getBases().lookup(warp)))
        if (llvm::all_of(basis, [](int32_t coordinate) { return coordinate == 0; }))
          mask |= 1u << index;
      return mask;
    };
    if (resultLayout.getInDimSize(warp) != assignedWaves ||
        logicalWaves * (1u << llvm::popcount(replicaMask)) != assignedWaves ||
        replicaMask != zeroWarpBits(result) || (replicaMask & ~zeroWarpBits(a)) ||
        (replicaMask & ~zeroWarpBits(b)) ||
        llvm::any_of(masks, [&](const auto &entry) {
          return entry.first != warp && entry.second != 0;
        }))
      return fail("MMAC output replicas lack a whole-wave operand ownership proof");
    Array owners;
    for (unsigned wave = 0; wave < assignedWaves; ++wave)
      if ((wave & replicaMask) == 0)
        owners.push_back(wave);
    replicaWork = Object{{"output_wave_free_bit_mask", replicaMask},
                         {"canonical_output_waves", std::move(owners)},
                         {"logical_waves", logicalWaves},
                         {"logical_services_per_cta", int64_t(chains * depth * logicalWaves)},
                         {"unpredicated_services_per_cta", int64_t(chains * depth * assignedWaves)},
                         {"replica_execution_proved", false}};
  }
  auto producer = [](mlir::Value value) -> std::string {
    if (auto *op = value.getDefiningOp())
      return op->getName().getStringRef().str();
    return "block_argument";
  };
  Object geometry{
      {"available", true},
      {"service", instructionK == 32 ? "i8_i32_16x16x32" :
                  nativeF32 ? "f32_f32_16x16x8" :
                  a.getElementType().isF16() ? "f16_f32_16x16x16" : "bf16_f32_16x16x16"},
      {"instruction_tile", Array{shape[0], shape[1], shape[2]}},
      {"lhs_shape", Array(a.getShape())},
      {"rhs_shape", Array(b.getShape())},
      {"result_shape", Array(result.getShape())},
      {"warps_per_cta", int64_t(assignedWaves)},
      {"matrix_warps_per_cta", Array(warps)},
      {"operand_k_width", kWidth},
      {"independent_accumulators_per_wave", int64_t(chains)},
      {"services_per_accumulator", int64_t(depth)},
      {"services_per_wave", int64_t(chains * depth)},
      {"services_per_cta", int64_t(chains * depth * assignedWaves)},
      {"lhs_elements_per_lane", slots(a)},
      {"rhs_elements_per_lane", slots(b)},
      {"accumulator_elements_per_lane", slots(result)},
      {"lhs_producer", producer(dot.getA())},
      {"rhs_producer", producer(dot.getB())},
      {"accumulator_producer", producer(dot.getC())}};
  if (!replicaWork.empty())
    geometry["replicated_wave_work"] = std::move(replicaWork);
  // A and B use [batch, non-K repetition, K group, element] register
  // order. Every (batch, m, n, k) service uses (batch, m, k) from A and
  // (batch, n, k) from B. Preserve that dependency even if a suffix
  // schedules multiple chains or LDS readers in a different order.
  if (__int128(repA[0]) * repA[1] * depth * kBase == slots(a) &&
      __int128(repA[0]) * repB[2] * depth * kBase == slots(b)) {
    geometry["operand_register_groups"] =
        Object{{"batch_repetitions", repA[0]}, {"m_repetitions", repA[1]},
               {"n_repetitions", repB[2]}, {"k_groups", int64_t(depth)},
               {"elements_per_group", kBase}};
  }
  return geometry;
}

bool hasBlockedOwnership(mlir::Attribute encoding) {
  while (auto slice = mlir::dyn_cast_or_null<ttg::SliceEncodingAttr>(encoding))
    encoding = slice.getParent();
  return mlir::isa_and_nonnull<ttg::BlockedEncodingAttr>(encoding);
}

Object conversionBoundary(mlir::RankedTensorType source,
                          mlir::RankedTensorType destination) {
  if (!source || !destination)
    return fail("no explicit source of the early dot operand layout");
  auto conversion = mlir::minimalCvtLayout(source, destination);
  Array axes, sourceAxes;
  auto dimensions = conversion.getInDimNames();
  Object bases;
  for (auto dimension : dimensions)
    axes.push_back(dimension.getValue().str());
  for (auto dimension : conversion.getOutDimNames())
    sourceAxes.push_back(dimension.getValue().str());
  for (const auto &[dimension, vectors] : conversion.getBases()) {
    Array coefficients;
    for (const auto &vector : vectors)
      coefficients.push_back(Array(vector));
    bases[dimension.getValue().str()] = std::move(coefficients);
  }
  auto hasAxis = [&](llvm::StringRef axis) {
    return llvm::is_contained(dimensions,
                              mlir::StringAttr::get(source.getContext(), axis));
  };
  const char *scope = "identity";
  bool crossCTA = hasAxis("block");
  if (crossCTA)
    scope = "cross_cta";
  else if (hasAxis("warp"))
    scope = "cross_wave";
  else if (hasAxis("lane"))
    scope = "intra_wave";
  else if (hasAxis("register"))
    scope = "register";
  return Object{
      {"available", !crossCTA},
      {"scope", scope},
      {"destination_to_source", Object{{"destination_axes", std::move(axes)},
                                       {"source_axes", std::move(sourceAxes)},
                                       {"bases", std::move(bases)}}}};
}

mlir::Value operandSource(mlir::Value value) {
  auto conversion = value.getDefiningOp<ttg::ConvertLayoutOp>();
  if (!conversion ||
      !hasBlockedOwnership(conversion.getSrc().getType().getEncoding()))
    return {};
  return conversion.getSrc();
}

Object sharedLayout(ttg::SwizzledSharedEncodingAttr encoding) {
  return Object{{"order", Array(encoding.getOrder())},
                {"vec", encoding.getVec()},
                {"per_phase", encoding.getPerPhase()},
                {"max_phase", encoding.getMaxPhase()}};
}

// The generic local load/store lowering removes register broadcasts and
// chooses a contiguous vector on this same register-to-LDS map. Report
// logical bank rounds as geometry. HCU timing is calibrated separately.
Object ldsPackets(mlir::RankedTensorType tensor, ttg::MemDescType memory,
                  bool trackOperandSlots = false) {
  auto bits = tensor.getElementType().getIntOrFloatBitWidth();
  if ((bits != 8 && bits != 16) || tensor.getShape() != memory.getShape() ||
      memory.getShape() != memory.getAllocShape().take_back(memory.getRank()) ||
      !mlir::isa<ttg::SwizzledSharedEncodingAttr>(memory.getEncoding()))
    return fail("requires a full swizzled LDS tile with 8- or 16-bit elements");
  auto regLayout = ttg::toLinearLayout(tensor);
  auto shared = ttg::toLinearLayout(memory);
  auto *ctx = tensor.getContext();
  auto reg = mlir::StringAttr::get(ctx, "register");
  auto lane = mlir::StringAttr::get(ctx, "lane");
  auto warp = mlir::StringAttr::get(ctx, "warp");
  auto offset = mlir::StringAttr::get(ctx, "offset");
  auto block = mlir::StringAttr::get(ctx, "block");
  auto addresses = regLayout.invertAndCompose(shared);
  if (addresses.getInDimSize(block) != 1 || !addresses.isTrivialOver({block}))
    return fail("cross-CTA LDS operand placement");
  addresses = addresses.sublayout({reg, lane, warp}, {offset});
  auto removeBroadcast = tt::actionRemoveBroadcastedRegs(addresses);
  auto registerSlots = addresses.getInDimSize(reg);
  addresses = removeBroadcast.apply(addresses);
  auto [vector, permutation] = tt::largestVectorisation(ctx, addresses, bits);
  Object geometry{{"available", true},
                  {"lane_bytes", vector * bits / 8},
                  {"packets_per_wave", addresses.getInDimSize(reg) / vector},
                  {"logical_bank_rounds",
                   1 + ttg::bankConflictsMemDesc(regLayout, shared, bits)}};
  if (trackOperandSlots && registerSlots <= 4096) {
    // Apply the layout's register permutations to their slot numbers.
    // Broadcasts map to the same representative. These identifiers
    // establish packet membership only. Issue order may change.
    auto slot = mlir::StringAttr::get(ctx, "slot");
    auto numbered = tt::LinearLayout::identity1D(registerSlots, reg, slot);
    numbered = permutation.apply(removeBroadcast.apply(numbered));
    llvm::SmallVector<int64_t> element(registerSlots, -1);
    int32_t mask = 0;
    for (int32_t i = 0; i < numbered.getInDimSize(reg); ++i) {
      auto original = numbered.apply({{reg, i}}).front().second;
      element[original] = i;
      mask |= original;
    }
    Array membership, slotWithinPacket;
    for (int32_t i = 0; i < registerSlots; ++i) {
      membership.push_back(element[i & mask] / vector);
      slotWithinPacket.push_back(element[i & mask] % vector);
    }
    geometry["operand_slot_to_logical_packet"] = std::move(membership);
    geometry["operand_slot_within_logical_packet"] = std::move(slotWithinPacket);
    // For a full tile, the local load emitter moves the register bases
    // contributing additive offsets before the other bases. Project that
    // order separately from packet IDs. The machine scheduler may reorder it.
    auto tile = tt::LinearLayout::identity1D(vector, reg, offset);
    auto vectorized = permutation.apply(addresses);
    Array offsets;
    for (int32_t i = 0; i < vectorized.getInDimSize(reg); i += vector)
      offsets.push_back(int64_t(vectorized.apply({{reg, i}, {lane, 0}, {warp, 0}})
                                   .front().second) * (bits / 8));
    geometry["packet_byte_offsets_at_lane0_wave0"] = std::move(offsets);
    if (auto quotient = divideLeft(vectorized, tile)) {
      auto repeats = tt::zerosLike(tile) * *quotient;
      auto waveAddresses = repeats.sublayout({lane, warp}, {offset});
      auto strideOrder = tt::actionAdditiveStrides(repeats, waveAddresses, 0).second;
      auto logical = tt::LinearLayout::identity1D(addresses.getInDimSize(reg), reg, slot);
      auto emitted = strideOrder.apply(logical);
      Array order;
      for (int32_t i = 0; i < emitted.getInDimSize(reg); i += vector)
        order.push_back(emitted.apply({{reg, i}}).front().second / vector);
      geometry["packet_order_from_layout"] = std::move(order);
    }
  }
  return geometry;
}

// For a fixed wave, the writer covers a translated span of its register
// and lane bases. Compare that span with the read coordinates, including
// the difference between writer and reader translations for each wave bit.
std::optional<bool> needsOtherWaveWriter(mlir::RankedTensorType source,
                                         mlir::RankedTensorType target) {
  auto from = ttg::toLinearLayout(source);
  auto to = ttg::toLinearLayout(target).transposeOuts(
      llvm::to_vector(from.getOutDimNames()));
  auto *context = source.getContext();
  auto reg = mlir::StringAttr::get(context, "register");
  auto lane = mlir::StringAttr::get(context, "lane");
  auto warp = mlir::StringAttr::get(context, "warp");
  auto block = mlir::StringAttr::get(context, "block");
  if (from.getTotalOutDimSizeLog2() >= 31 ||
      from.getInDimSize(warp) != to.getInDimSize(warp) ||
      from.getInDimSize(block) != 1 || to.getInDimSize(block) != 1)
    return std::nullopt;
  from = from.flattenOuts();
  to = to.flattenOuts();
  std::array<uint32_t, 32> pivots{};
  auto reduce = [&](uint32_t column) {
    while (column) {
      auto pivot = pivots[llvm::Log2_32(column)];
      if (!pivot)
        break;
      column ^= pivot;
    }
    return column;
  };
  for (auto axis : {reg, lane})
    for (const auto &basis : from.getBases().lookup(axis))
      if (auto remaining = reduce(basis.front()))
        pivots[llvm::Log2_32(remaining)] = remaining;
  for (auto axis : {reg, lane})
    for (const auto &basis : to.getBases().lookup(axis))
      if (reduce(basis.front()))
        return true;
  auto writerWaves = from.getBases().lookup(warp);
  auto readerWaves = to.getBases().lookup(warp);
  for (auto [write, read] : llvm::zip_equal(writerWaves, readerWaves))
    if (reduce(write.front() ^ read.front()))
      return true;
  return false;
}

Object operandTransport(tt::DotOp dot, mlir::Value source,
                        mlir::RankedTensorType src,
                        mlir::RankedTensorType dst,
                        bool unswizzled = false) {
  if (!mlir::cvtNeedsSharedMemory(src, dst))
    return Object{
        {"available", true},
        {"if_conversion_survives",
         mlir::cvtReordersRegisters(src, dst) ? "register" : "wave_shuffle"}};
  auto encoding = ttg::SwizzledSharedEncodingAttr::get(
      dot.getContext(),
      mlir::cast<ttg::DotOperandEncodingAttr>(dst.getEncoding()),
      src.getShape(), ttg::getOrderForMemory(src),
      ttg::getCTALayout(src.getEncoding()), src.getElementType());
  if (unswizzled)
    encoding = ttg::SwizzledSharedEncodingAttr::get(
        dot.getContext(), 1, 1, 1, encoding.getOrder(),
        ttg::getCTALayout(src.getEncoding()));
  auto memory =
      ttg::MemDescType::get(src.getShape(), src.getElementType(), encoding,
                            ttg::SharedMemorySpaceAttr::get(dot.getContext()));
  auto write = ldsPackets(src, memory);
  auto read = ldsPackets(dst, memory, !unswizzled);
  bool available = write.getBoolean("available").value_or(false) &&
                   read.getBoolean("available").value_or(false);
  auto producer = source.getDefiningOp();
  bool directLoadInDotLoop = producer && mlir::isa<tt::LoadOp>(producer) &&
                             producer->getBlock() == dot->getBlock() &&
                             mlir::isa<mlir::scf::ForOp>(dot->getParentOp());
  auto bytes = ttg::toLinearLayout(memory).getTotalInDimSize() *
               int64_t(src.getElementType().getIntOrFloatBitWidth() / 8);
  Object transport{{"available", available},
                   {"if_conversion_survives", "lds_staging"},
                   {"source_op", producer
                                     ? producer->getName().getStringRef().str()
                                     : "block_argument"},
                   {"same_loop_direct_global_load", directLoadInDotLoop},
                   {"shared_layout", sharedLayout(encoding)},
                   {"single_buffer_bytes", bytes},
                   {"write", std::move(write)},
                   {"read", std::move(read)}};
  if (available)
    if (auto crossWave = needsOtherWaveWriter(src, dst))
      transport["cross_wave_visibility_required"] = *crossWave;
  return transport;
}

using MatrixEncodings = llvm::DenseMap<mlir::Value, ttg::AMDMfmaEncodingAttr>;
using OperationIDs = llvm::DenseMap<mlir::Operation *, unsigned>;
using MaterializationIDs =
    llvm::DenseMap<std::pair<mlir::Value, mlir::Type>, unsigned>;

struct MatrixProjection {
  OperationIDs operations;
  MatrixEncodings matrices;
  MaterializationIDs materializations;
  llvm::DenseMap<mlir::Value, mlir::RankedTensorType> operandTypes;
  llvm::DenseMap<unsigned, std::array<mlir::RankedTensorType, 2>> operandStorage;
};

OperationIDs indexOperations(mlir::ModuleOp module) {
  OperationIDs ids;
  module.walk<mlir::WalkOrder::PreOrder>(
      [&](mlir::Operation *op) { ids.try_emplace(op, ids.size()); });
  return ids;
}

std::optional<Object> directAccumulatorCarry(tt::DotOp dot,
                                             const OperationIDs &operations) {
  auto argument = mlir::dyn_cast<mlir::BlockArgument>(dot.getC());
  auto loop = mlir::dyn_cast<mlir::scf::ForOp>(dot->getParentOp());
  if (!argument || !loop || argument.getOwner() != loop.getBody() ||
      argument.getArgNumber() == 0 || !argument.hasOneUse() ||
      !dot.getResult().hasOneUse())
    return std::nullopt;
  unsigned slot = argument.getArgNumber() - 1;
  if (loop.getBody()->getTerminator()->getOperand(slot) != dot.getResult())
    return std::nullopt;
  auto *initializer = loop.getInitArgs()[slot].getDefiningOp();
  return Object{{"loop", operations.lookup(loop)},
                {"iter_arg", slot},
                {"initializer_op",
                 initializer ? initializer->getName().getStringRef().str()
                             : "block_argument"}};
}

// Find an alternative source layout when a matrix encoding reaches this
// operand across a same-block, shape-preserving data path. The complete layout
// propagation pass can also cross regions or resolve competing anchors.
ttg::AMDMfmaEncodingAttr
findMatrixSourceEncoding(mlir::Value source, const MatrixEncodings &matrices) {
  auto *block = source.getParentBlock();
  auto shape = mlir::cast<mlir::RankedTensorType>(source.getType()).getShape();
  llvm::SmallVector<mlir::Value> worklist{source};
  llvm::DenseSet<mlir::Value> seen;
  ttg::AMDMfmaEncodingAttr found;
  while (!worklist.empty()) {
    auto value = worklist.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    if (seen.size() > 512)
      return {};
    auto *op = value.getDefiningOp();
    if (!op || op->getBlock() != block || op->hasAttr("pin_layout"))
      continue;
    if (auto encoding = matrices.lookup(value)) {
      if (found && found != encoding)
        return {};
      found = encoding;
      continue;
    }
    if (!mlir::isa<ttg::ConvertLayoutOp>(op) &&
        !op->hasTrait<mlir::OpTrait::SameOperandsAndResultEncoding>() &&
        !op->hasTrait<mlir::OpTrait::Elementwise>())
      continue;
    for (auto input : op->getOperands())
      if (auto type = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
          type && type.getShape() == shape)
        worklist.push_back(input);
  }
  return found;
}

Object conditionalTransport(tt::DotOp dot, mlir::Value operand,
                            mlir::Value source,
                            mlir::RankedTensorType destination,
                            MatrixProjection &projection) {
  if (!source)
    return fail("no explicit source of the early dot operand layout");
  auto type = mlir::cast<mlir::RankedTensorType>(source.getType());
  auto transport = operandTransport(dot, source, type, destination);
  if (auto matrix = findMatrixSourceEncoding(source, projection.matrices))
    transport["matrix_source_alternative"] =
        operandTransport(dot, source, withEncoding(type, matrix), destination);
  auto group = projection.materializations.try_emplace(
      {source, destination}, projection.materializations.size());
  transport["materialization"] = group.first->second;
  transport["conversion_operation"] =
      projection.operations.lookup(operand.getDefiningOp());
  llvm::SmallVector<unsigned> loops;
  for (auto *op = source.getParentBlock()->getParentOp(); op;
       op = op->getParentOp()) {
    if (mlir::isa<mlir::scf::ForOp>(op))
      loops.push_back(projection.operations.lookup(op));
  }
  Array nest;
  for (auto loop : llvm::reverse(loops))
    nest.push_back(loop);
  transport["source_loop_nest"] = std::move(nest);
  return transport;
}

Object observedLocalLoad(ttg::LocalLoadOp load) {
  auto source = load.getSrc();
  auto memory = source.getType();
  auto encoding =
      mlir::dyn_cast<ttg::SwizzledSharedEncodingAttr>(memory.getEncoding());
  Object observation{{"source_op", "ttg.local_load"},
                     {"mutable_memory", memory.getMutableMemory()},
                     {"async_token", bool(load.getToken())}};
  if (!encoding)
    return observation;
  observation["shared_layout"] = sharedLayout(encoding);
  observation["read"] = ldsPackets(
      load.getType(), memory,
      mlir::isa<ttg::DotOperandEncodingAttr>(load.getType().getEncoding()));
  if (auto allocation = source.getDefiningOp<ttg::LocalAllocOp>()) {
    if (auto initializer = allocation.getSrc()) {
      auto type = mlir::cast<mlir::RankedTensorType>(initializer.getType());
      auto write = ldsPackets(type, memory);
      if (write.getBoolean("available").value_or(false))
        if (auto visibility = needsOtherWaveWriter(type, load.getType()))
          observation["cross_wave_visibility_required"] = *visibility;
      observation["write"] = std::move(write);
    }
  }
  return observation;
}

// Audit loop-carried or conditionally forwarded operands in the archived
// suffix. This is used only for checking early scenarios.
Object observedSupply(mlir::Value operand) {
  if (auto load = operand.getDefiningOp<ttg::LocalLoadOp>())
    return observedLocalLoad(load);
  auto *producer = operand.getDefiningOp();
  Object observation{
      {"source_op",
       producer ? producer->getName().getStringRef().str() : "block_argument"}};
  if (auto transpose = operand.getDefiningOp<tt::TransOp>())
    if (auto convert = transpose.getSrc().getDefiningOp<ttg::ConvertLayoutOp>();
        convert && mlir::isa<ttg::LinearEncodingAttr>(convert.getType().getEncoding()) &&
        !convert->hasAttr(tt::HCU::AttrSharedMemPadded)) {
      observation["retained_conversion"] =
          describeOptimizedLayoutExchange(convert.getSrc().getType(), convert.getType());
      observation["retained_conversion_axes"] = Array(transpose.getOrder());
    }
  auto *parent = operand.getParentBlock()->getParentOp();
  if (!operand.getDefiningOp<mlir::scf::ForOp>() &&
      !operand.getDefiningOp<mlir::scf::IfOp>() &&
      !(mlir::isa<mlir::BlockArgument>(operand) &&
        mlir::isa<mlir::scf::ForOp>(parent)))
    return observation;
  llvm::SmallVector<mlir::Value> worklist{operand};
  llvm::DenseSet<mlir::Value> visited;
  Array sources;
  bool complete = true;
  auto expandLoop = [&](mlir::scf::ForOp loop, unsigned index) {
    worklist.push_back(loop.getInitArgs()[index]);
    worklist.push_back(loop.getBody()->getTerminator()->getOperand(index));
  };
  while (!worklist.empty()) {
    auto value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    if (visited.size() > 256) {
      complete = false;
      break;
    }
    if (auto load = value.getDefiningOp<ttg::LocalLoadOp>()) {
      sources.push_back(observedLocalLoad(load));
    } else if (auto loop = value.getDefiningOp<mlir::scf::ForOp>()) {
      expandLoop(loop, mlir::cast<mlir::OpResult>(value).getResultNumber());
    } else if (auto branch = value.getDefiningOp<mlir::scf::IfOp>()) {
      auto index = mlir::cast<mlir::OpResult>(value).getResultNumber();
      worklist.push_back(branch.thenYield().getOperand(index));
      worklist.push_back(branch.elseYield().getOperand(index));
    } else if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      auto loop =
          mlir::dyn_cast<mlir::scf::ForOp>(arg.getOwner()->getParentOp());
      if (loop && arg.getOwner() == loop.getBody() && arg.getArgNumber() != 0)
        expandLoop(loop, arg.getArgNumber() - 1);
      else
        complete = false;
    } else {
      complete = false;
    }
  }
  observation["resolved_all_paths_to_local_load"] =
      complete && !sources.empty();
  observation["local_load_sources"] = std::move(sources);
  return observation;
}

Object planDot(tt::DotOp dot, int64_t launchWaves, EarlyMmacOptions options,
               MatrixProjection &projection) {
  if (ttg::maybeLookupNumWarps(dot) != launchWaves)
    return fail("dot region uses a different wave count from the launch");
  auto a = dot.getA().getType();
  auto b = dot.getB().getType();
  auto c = dot.getC().getType();
  auto result = dot.getType();
  auto blocked =
      mlir::dyn_cast_or_null<ttg::BlockedEncodingAttr>(result.getEncoding());
  auto validShape = [](mlir::RankedTensorType type) {
    return llvm::all_of(type.getShape(), [](int64_t extent) {
      return extent > 0 && llvm::isPowerOf2_64(extent);
    });
  };
  unsigned rank = result.getRank();
  if (!blocked || c.getEncoding() != blocked || (rank != 2 && rank != 3) ||
      a.getRank() != rank || b.getRank() != rank || !validShape(a) ||
      !validShape(b) || !validShape(result))
    return fail("requires power-of-two blocked dot shapes");
  auto isBlockedOperand = [&](mlir::RankedTensorType type, unsigned index) {
    auto encoding =
        mlir::dyn_cast_or_null<ttg::DotOperandEncodingAttr>(type.getEncoding());
    return encoding && encoding.getParent() == blocked &&
           encoding.getOpIdx() == index;
  };
  if (!isBlockedOperand(a, 0) || !isBlockedOperand(b, 1))
    return fail("requires matching early dot operand encodings");
  auto inputA = a.getElementType(), inputB = b.getElementType();
  // inspectMmac has proved gfx936, which does not have native FP8 MMAC.
  if (mlir::usesMfmaFp16ForOcpFp8(3, inputA, inputB,
                                 mlir::HCUISAFeature::NONE))
    inputA = inputB = mlir::Float16Type::get(dot.getContext());
  unsigned kDim = nativeInstructionK(inputA, inputB, result.getElementType());
  if (!kDim || result.getDimSize(rank - 2) < 16 ||
      result.getDimSize(rank - 1) < 16)
    return fail("no calibrated native MMAC type and tile");

  // Only project the gfx936 legacy encodings backed by the native MMAC table
  // in MmacGroup.cpp. The boundaries are those of the initial placement;
  // later propagation can merge them or source values directly from LDS.
  auto warps = mlir::LLVM::HCU::chooseMatrixWarpsPerTile(dot, result.getShape(),
                                                         launchWaves, {16, 16});
  auto kWidth = mlir::LLVM::HCU::chooseMatrixOperandKWidth(
      dot, kDim / 4, options.kPack, inputA.isF16() || inputA.isBF16());
  auto *ctx = dot.getContext();
  auto encoding = ttg::AMDMfmaEncodingAttr::get(
      ctx, 3, warps, {16, 16, kDim}, false, blocked.getCTALayout(),
      llvm::SmallVector<unsigned>(rank, 1), 32, ttg::MmacLayout::LEGACY);
  auto mappedA = withEncoding(
      a, ttg::DotOperandEncodingAttr::get(ctx, 0, encoding, kWidth));
  auto mappedB = withEncoding(
      b, ttg::DotOperandEncodingAttr::get(ctx, 1, encoding, kWidth));
  auto projectedA = mlir::cast<mlir::RankedTensorType>(
      mappedA.cloneWith(std::nullopt, inputA));
  auto projectedB = mlir::cast<mlir::RankedTensorType>(
      mappedB.cloneWith(std::nullopt, inputB));
  auto projectedResult = withEncoding(result, encoding);
  auto row = collectMmacGeometry(dot, launchWaves, projectedA, projectedB,
                                 projectedResult);
  if (!row.getBoolean("available").value_or(false))
    return row;
  if (options.registerPressure) {
    auto remember = [&](mlir::Value operand, mlir::RankedTensorType type) {
      auto [entry, inserted] = projection.operandTypes.try_emplace(operand, type);
      if (!inserted && entry->second != type)
        entry->second = {};
    };
    remember(dot.getA(), projectedA);
    remember(dot.getB(), projectedB);
    projection.operandStorage.try_emplace(projection.operations.lookup(dot),
                                          std::array{mappedA, mappedB});
  }
  auto aSource = operandSource(dot.getA());
  auto bSource = operandSource(dot.getB());
  auto sourceType = [](mlir::Value value) {
    return value ? mlir::cast<mlir::RankedTensorType>(value.getType())
                 : mlir::RankedTensorType();
  };
  auto lhs = conversionBoundary(sourceType(aSource), mappedA);
  auto rhs = conversionBoundary(sourceType(bSource), mappedB);
  auto acc = conversionBoundary(c, projectedResult);
  auto out = conversionBoundary(projectedResult, result);
  row["boundary_geometry_complete"] =
      lhs.getBoolean("available").value_or(false) &&
      rhs.getBoolean("available").value_or(false) &&
      acc.getBoolean("available").value_or(false) &&
      out.getBoolean("available").value_or(false);
  row["provisional_layout_boundaries"] = Object{{"lhs", std::move(lhs)},
                                                {"rhs", std::move(rhs)},
                                                {"accumulator", std::move(acc)},
                                                {"result", std::move(out)}};
  // A direct SSA accumulator can remain in the producer's matrix layout.
  // Keep the blocked boundaries as an alternative until suffix validation
  // establishes which route survives.
  if (auto producer = dot.getC().getDefiningOp<tt::DotOp>();
      producer && producer->getBlock() == dot->getBlock()) {
    if (auto sourceEncoding = projection.matrices.lookup(dot.getC())) {
      auto boundary = conversionBoundary(withEncoding(c, sourceEncoding), projectedResult);
      boundary["producer_operation"] = projection.operations.lookup(producer);
      boundary["producer_other_uses"] = !dot.getC().hasOneUse();
      row["direct_matrix_accumulator_transport"] = std::move(boundary);
    }
  }
  row["conditional_operand_transport"] = Object{
      {"lhs",
       conditionalTransport(dot, dot.getA(), aSource, mappedA, projection)},
      {"rhs",
       conditionalTransport(dot, dot.getB(), bSource, mappedB, projection)}};
  Object casts;
  auto recordCast = [&](llvm::StringRef side, mlir::Type raw, mlir::Type native) {
    if (raw == native)
      return;
    std::string from, to;
    llvm::raw_string_ostream fromStream(from), toStream(to);
    raw.print(fromStream);
    native.print(toStream);
    casts[side] = Object{{"from", from}, {"to", to},
                         {"elements_per_lane", *row.getInteger(
                             (side + "_elements_per_lane").str())}};
  };
  recordCast("lhs", mappedA.getElementType(), projectedA.getElementType());
  recordCast("rhs", mappedB.getElementType(), projectedB.getElementType());
  if (!casts.empty())
    row["operand_cast_after_layout_conversion"] = std::move(casts);
  if (const auto *groups = row.getObject("operand_register_groups")) {
    auto bits = projectedA.getElementType().getIntOrFloatBitWidth();
    int64_t elements = *groups->getInteger("elements_per_group");
    int64_t acc = *row.getInteger("accumulator_elements_per_lane");
    const auto &transport = *row.getObject("conditional_operand_transport");
    Object pressure{{"accumulator_words_per_lane", acc}};
    int64_t packedTotal = acc, materializedTotal = acc;
    bool hasLdsRead = false;
    for (auto name : {llvm::StringRef("lhs"), llvm::StringRef("rhs")}) {
      std::string slotsField = name.str() + "_elements_per_lane";
      int64_t slots = *row.getInteger(slotsField);
      int64_t packed = slots / elements * llvm::divideCeil(elements * bits, 32);
      Object side{{"packed_words_per_lane", packed}};
      packedTotal += packed;
      auto *read = transport.getObject(name)->getObject("read");
      if (read && read->getArray("operand_slot_to_logical_packet")) {
        int64_t packetWords = llvm::divideCeil(*read->getInteger("lane_bytes"), 4);
        int64_t materialized = *read->getInteger("packets_per_wave") * packetWords;
        side["unpacked_lds_result_words_per_lane"] = materialized;
        materializedTotal += materialized;
        hasLdsRead = true;
      } else {
        materializedTotal += packed;
      }
      pressure[name] = std::move(side);
    }
    pressure["all_packed_words_per_lane"] = packedTotal;
    if (hasLdsRead)
      pressure["all_lds_results_live_before_packing_words_per_lane"] =
          materializedTotal;
    row["operand_materialization_pressure"] = std::move(pressure);
  }
  projection.matrices[dot.getResult()] = encoding;
  return row;
}

// ConvertLayout preserves logical indices, and Trans permutes them. Use the
// composed map to distinguish physical fragments even for square operands.
mlir::Value matrixOperandOrigin(mlir::Value value, mlir::Block *block,
                                llvm::SmallVectorImpl<int32_t> &axes) {
  while (value.getParentBlock() == block) {
    auto *op = value.getDefiningOp();
    if (!op)
      return value;
    if (auto convert = mlir::dyn_cast<ttg::ConvertLayoutOp>(op)) {
      if (op->hasAttr("pin_layout"))
        return {};
      value = convert.getSrc();
    } else if (auto trans = mlir::dyn_cast<tt::TransOp>(op)) {
      for (auto &axis : axes)
        axis = trans.getOrder()[axis];
      value = trans.getSrc();
    } else {
      return value;
    }
  }
  return {};
}

struct RetainedOperandWords {
  int64_t fromFirstConsumer = 0;
  int64_t fromOriginAvailable = 0;
};

Array projectSharedOperandSupply(
    const MatrixProjection &projection, const Array &dots,
    const llvm::DenseMap<unsigned, tt::DotOp> &dotOperations,
    const llvm::DenseMap<mlir::Value, unsigned> &valueIds,
    llvm::DenseMap<unsigned, RetainedOperandWords> &extraWords) {
  struct Use {
    unsigned operation, side;
    llvm::SmallVector<int32_t, 3> axes;
    mlir::RankedTensorType storage;
    const Object *transport;
  };
  llvm::MapVector<mlir::Value, llvm::SmallVector<Use, 4>> byOrigin;
  for (const auto &value : dots) {
    const auto &row = *value.getAsObject();
    unsigned id = *row.getInteger("operation");
    auto types = projection.operandStorage.find(id);
    const auto *transport = row.getObject("conditional_operand_transport");
    if (types == projection.operandStorage.end() || !transport)
      continue;
    auto dot = dotOperations.lookup(id);
    for (unsigned side : {0, 1}) {
      auto storage = types->second[side];
      llvm::SmallVector<int32_t, 3> axes;
      for (int32_t i = 0; i < storage.getRank(); ++i)
        axes.push_back(i);
      if (auto origin =
              matrixOperandOrigin(dot->getOperand(side), dot->getBlock(), axes))
        byOrigin[origin].push_back(
            {id, side, std::move(axes), storage,
             transport->getObject(side == 0 ? "lhs" : "rhs")});
    }
  }
  Array fragments;
  for (const auto &[source, uses] : byOrigin) {
    mlir::Value origin = source;
    auto *block = origin.getParentBlock();
    auto *def = origin.getDefiningOp();
    auto sourceReady = def ? projection.operations.lookup(def) : 0;
    unsigned first = uses.front().operation;
    if (first == uses.back().operation)
      continue;
    for (auto entry = uses.begin(); entry != uses.end(); ++entry) {
      auto sameFragment = [&](const Use &use) {
        return use.storage == entry->storage && use.axes == entry->axes;
      };
      if (std::any_of(uses.begin(), entry, sameFragment) ||
          !entry->transport->getBoolean("available").value_or(false) ||
          entry->transport->getString("if_conversion_survives") != "lds_staging")
        continue;
      Array consumers;
      llvm::DenseSet<unsigned> consumerIds;
      unsigned last = first;
      for (const auto &use : llvm::make_range(entry, uses.end())) {
        if (!sameFragment(use))
          continue;
        last = use.operation;
        consumerIds.insert(last);
        consumers.push_back(Object{{"operation", last},
                                   {"operand", use.side == 0 ? "lhs" : "rhs"}});
      }
      if (first == last)
        continue;
      // Count a separate converted fragment while it is pending or between
      // uses. Its consuming dot already accounts for it in its own operands.
      auto reg = mlir::StringAttr::get(origin.getContext(), "register");
      auto layout = ttg::toLinearLayout(entry->storage);
      auto elementBits = entry->storage.getElementType().getIntOrFloatBitWidth();
      auto words = llvm::divideCeil(int64_t(layout.getInDimSize(reg)) * elementBits, 32);
      Array heldAt, heldAtFromDefinition;
      for (const auto &dotValue : dots) {
        const auto &dotRow = *dotValue.getAsObject();
        unsigned phase = *dotRow.getInteger("operation");
        if ((def && phase <= sourceReady) || phase >= last || consumerIds.contains(phase) ||
            !projection.operandStorage.contains(phase) ||
            dotOperations.lookup(phase)->getBlock() != block)
          continue;
        auto &extra = extraWords[phase];
        extra.fromOriginAvailable += words;
        heldAtFromDefinition.push_back(phase);
        if (phase >= first) {
          extra.fromFirstConsumer += words;
          heldAt.push_back(phase);
        }
      }
      if (heldAtFromDefinition.empty())
        continue;
      auto supplyGeometry = [](const Object &route) -> Object {
        if (!route.getBoolean("available").value_or(false) ||
            route.getString("if_conversion_survives") != "lds_staging")
          return fail("no supported local LDS path");
        Object result{{"available", true},
                      {"shared_layout", *route.get("shared_layout")}};
        if (auto crossWave = route.getBoolean("cross_wave_visibility_required"))
          result["cross_wave_visibility_required"] = *crossWave;
        for (auto direction : {"write", "read"}) {
          const auto &packet = *route.getObject(direction);
          result[direction] = Object{
              {"lane_bytes", *packet.getInteger("lane_bytes")},
              {"packets_per_wave", *packet.getInteger("packets_per_wave")},
              {"logical_bank_rounds", *packet.getInteger("logical_bank_rounds")}};
        }
        return result;
      };
      Array supply;
      for (const auto &use : llvm::make_range(entry, uses.end())) {
        if (!sameFragment(use))
          continue;
        auto dot = dotOperations.lookup(use.operation);
        auto sourceValue = operandSource(dot->getOperand(use.side));
        auto sourceType = mlir::dyn_cast_if_present<mlir::RankedTensorType>(
            sourceValue ? sourceValue.getType() : mlir::Type());
        auto plain = sourceType
                         ? operandTransport(dot, sourceValue, sourceType,
                                            use.storage, /*unswizzled=*/true)
                         : fail("missing blocked source");
        supply.push_back(Object{
            {"operation", use.operation},
            {"operand", use.side == 0 ? "lhs" : "rhs"},
            {"swizzled", supplyGeometry(*use.transport)},
            {"unswizzled", supplyGeometry(plain)}});
      }
      Object fragment{
          {"origin_value", valueIds.lookup(origin)},
          {"operand_to_origin_axes", Array(entry->axes)},
          {"packed_fragment_words", int64_t(words)},
          {"consumers", std::move(consumers)},
          {"just_in_time_lds_supply", std::move(supply)},
          {"first_matrix_use_of_origin", first},
          {"retained_from_first_matrix_use", std::move(heldAt)},
          {"retained_from_origin_available", std::move(heldAtFromDefinition)}};
      auto originType = mlir::cast<mlir::RankedTensorType>(origin.getType());
      auto retainedLayout = tt::transposeLinearLayout(
          layout, tt::inversePermutation(entry->axes));
      auto retainedType = mlir::RankedTensorType::get(
          originType.getShape(), entry->storage.getElementType(),
          ttg::LinearEncodingAttr::get(origin.getContext(), retainedLayout));
      fragment["retained_conversion"] =
          describeOptimizedLayoutExchange(originType, retainedType);
      if (def)
        fragment["origin_definition"] = sourceReady;
      fragments.push_back(std::move(fragment));
    }
  }
  return fragments;
}

Object projectLiveMatrixRegisters(mlir::ModuleOp module,
                                  const MatrixProjection &projection,
                                  const Array &dots) {
  llvm::DenseMap<mlir::Value, unsigned> valueIds;
  std::vector<mlir::Value> values;
  auto add = [&](mlir::Value value) {
    if (valueIds.try_emplace(value, values.size()).second)
      values.push_back(value);
  };
  llvm::DenseMap<unsigned, tt::DotOp> dotOperations;
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    for (auto result : op->getResults())
      add(result);
    for (auto &region : op->getRegions())
      for (auto &block : region)
        for (auto argument : block.getArguments())
          add(argument);
    if (auto dot = mlir::dyn_cast<tt::DotOp>(op))
      dotOperations.try_emplace(projection.operations.lookup(op), dot);
  });
  auto ssa = analyzeEarlyResources(module, projection.operations, valueIds, {}, {},
                                   /*exportLiveSets=*/true,
                                   /*includeSharedAndAddressDetails=*/false);
  const auto &footprints = *ssa.getArray("footprints");
  const auto &points = *ssa.getArray("live_points");
  auto reg = mlir::StringAttr::get(module.getContext(), "register");
  llvm::DenseMap<unsigned, RetainedOperandWords> earlyRetainedWords;
  auto retainedFragments =
      projectSharedOperandSupply(projection, dots, dotOperations, valueIds,
                                 earlyRetainedWords);
  Array phases;
  bool complete = true;
  for (const auto &value : dots) {
    const auto &row = *value.getAsObject();
    auto operation = *row.getInteger("operation");
    auto *matrix = row.getObject("operand_materialization_pressure");
    if (!matrix) {
      complete = false;
      continue;
    }
    auto dot = dotOperations.lookup(operation);
    llvm::DenseSet<int64_t> excluded;
    auto group = [&](unsigned id) { return *footprints[id].getAsObject()->getInteger("alias_group"); };
    for (auto operand : dot->getOperands())
      excluded.insert(group(valueIds.lookup(operand)));
    excluded.insert(group(valueIds.lookup(dot.getResult())));
    llvm::DenseMap<int64_t, int64_t> original, projected;
    Array unknown;
    for (const auto &entry : *points[operation].getAsObject()->getArray("live_values")) {
      unsigned id = *entry.getAsInteger();
      const auto &size = *footprints[id].getAsObject();
      if (excluded.contains(group(id)) || size.getBoolean("uniform").value_or(false) ||
          !mlir::isa<mlir::RankedTensorType>(values[id].getType()))
        continue; // scalar and uniform values are outside this vector estimate.
      const auto known = size.getBoolean("known").value_or(false);
      int64_t originalWords = known ? *size.getInteger("packed_words") : 0;
      original[group(id)] = std::max(original.lookup(group(id)), originalWords);
      auto newType = projection.operandTypes.lookup(values[id]);
      if (auto encoding = projection.matrices.lookup(values[id]))
        newType = withEncoding(mlir::cast<mlir::RankedTensorType>(values[id].getType()), encoding);
      if (!known && !newType) {
        unknown.push_back(id);
        continue;
      }
      int64_t newWords = originalWords;
      if (newType) {
        auto registers = ttg::toLinearLayout(newType).getInDimSize(reg);
        auto bits = newType.getElementType().getIntOrFloatBitWidth();
        newWords = llvm::divideCeil(int64_t(registers) * bits, 32);
      }
      projected[group(id)] = std::max(projected.lookup(group(id)), newWords);
    }
    auto sum = [](const auto &groups) {
      int64_t words = 0;
      for (auto [id, size] : groups)
        words += size;
      return words;
    };
    int64_t live = sum(projected);
    auto packed = *matrix->getInteger("all_packed_words_per_lane");
    auto unpacked = matrix->getInteger("all_lds_results_live_before_packing_words_per_lane").value_or(packed);
    auto carried = earlyRetainedWords.lookup(operation);
    complete &= unknown.empty();
    phases.push_back(Object{{"operation", operation},
        {"retained_original_layout_packed_words", sum(original)},
        {"retained_projected_packed_words", live},
        {"matrix_packed_words", packed},
        {"matrix_staged_words", unpacked},
        {"total_packed_words", live + packed},
        {"total_staged_words", live + unpacked},
        {"operand_words_retained_from_first_matrix_use", carried.fromFirstConsumer},
        {"operand_words_retained_from_origin_available", carried.fromOriginAvailable},
        {"total_packed_retaining_operands_from_first_matrix_use",
         live + packed + carried.fromFirstConsumer},
        {"total_packed_retaining_operands_from_origin_available",
         live + packed + carried.fromOriginAvailable},
        {"unresolved_vector_values", std::move(unknown)}});
  }
  return Object{{"scope", "SSA-live nonuniform tensors at each dot plus its operand and accumulator window"},
                {"complete", complete}, {"is_hardware_register_count", false},
                {"retained_operand_fragments", std::move(retainedFragments)},
                {"phases", std::move(phases)}};
}

Object inspectMmac(mlir::ModuleOp module, llvm::StringRef declaredStage,
                   const EarlyMmacOptions *options,
                   mlir::RankedTensorType *singleResultType = nullptr) {
  Object output{{"schema", options ? "early-mmac-projection-v1"
                                   : "early-encoded-mmac-geometry-v1"},
                {"passes_executed", 0},
                {"ranking_performed", false},
                {"available", false}};
  auto architecture = module->getAttrOfType<mlir::StringAttr>("ttg.target");
  auto getInteger = [&](llvm::StringRef key) {
    auto value = module->getAttrOfType<mlir::IntegerAttr>(key);
    return value ? value.getInt() : 0;
  };
  int64_t warps = getInteger("ttg.num-warps");
  if (!architecture || architecture.getValue() != "hip:gfx936" ||
      getInteger("ttg.threads-per-warp") != 64 ||
      getInteger("ttg.num-ctas") != 1 || warps <= 0 || warps > 32 ||
      mlir::failed(mlir::verify(module))) {
    output["failure"] =
        "requires a verified gfx936 Wave64 single-CTA-cluster module";
    return output;
  }
  if (options &&
      (declaredStage != layoutTuningStage || !llvm::isPowerOf2_64(warps) ||
       (options->kPack != 1 && options->kPack != 2) ||
       (options->nonKDim != 0 && options->nonKDim != 16) ||
       options->pipelineStages < 0 || options->pipelineStages > 64 ||
       (options->synchronousStream && !options->pipelineStages) ||
       (options->layoutForce != -1 &&
        options->layoutForce != int(ttg::MmacLayout::LEGACY)))) {
    output["failure"] =
        "unsupported early stage or gfx936 MMAC compile options";
    return output;
  }
  if (options) {
    auto matrixLoad = module.walk(
        [](tt::MatrixLoadOp) { return mlir::WalkResult::interrupt(); });
    if (matrixLoad.wasInterrupted()) {
      output["failure"] =
          "matrix-load MMAC layouts require a separate projection";
      return output;
    }
    output["build_options"] =
        Object{{"kpack", options->kPack},
               {"matrix_instr_nonkdim", options->nonKDim},
               {"mmac_layout_force", options->layoutForce},
               {"pipeline_stages", options->pipelineStages},
               {"synchronous_stream", options->synchronousStream}};
  }
  Array dots;
  MatrixProjection projection;
  projection.operations = indexOperations(module);
  bool complete = true;
  unsigned index = 0;
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    unsigned id = index++;
    if (auto dot = mlir::dyn_cast<tt::DotOp>(op)) {
      auto row = options
                     ? planDot(dot, warps, *options, projection)
                     : collectMmacGeometry(dot, warps, dot.getA().getType(),
                                           dot.getB().getType(), dot.getType());
      if (!options && row.getBoolean("available").value_or(false))
        row["observed_operand_supply"] =
            Object{{"lhs", observedSupply(dot.getA())},
                   {"rhs", observedSupply(dot.getB())}};
      if (row.getBoolean("available").value_or(false))
        if (auto carry = directAccumulatorCarry(dot, projection.operations))
          row["direct_accumulator_carry"] = std::move(*carry);
      complete &= row.getBoolean("available").value_or(false);
      row["operation"] = int64_t(id);
      dots.push_back(std::move(row));
    } else if (mlir::isa<tt::DotOpInterface>(op)) {
      complete = false;
      dots.push_back(Object{{"operation", int64_t(id)},
                            {"available", false},
                            {"failure", "unsupported dot operation"}});
    }
  });
  output["available"] = true;
  output["complete"] = complete && !dots.empty();
  if (options && options->registerPressure && !dots.empty())
    output["projected_register_pressure"] = projectLiveMatrixRegisters(module, projection, dots);
  if (singleResultType && complete && dots.size() == 1 &&
      projection.matrices.size() == 1) {
    const auto &[value, encoding] = *projection.matrices.begin();
    *singleResultType = withEncoding(
        mlir::cast<mlir::RankedTensorType>(value.getType()), encoding);
  }
  output["dots"] = std::move(dots);
  return output;
}

// A synchronous stream leaves LDS loads/stores unpredicated, while the dot
// is guarded. A pure bridge conversion can be cloned before it is expanded
// into LDS traffic later in the suffix. The peeled schedule executes M-s
// prologue copies and s epilogue copies of an event at stage s, plus
// max(N-M, 0) steady-state copies. M is the final dot stage.
Object projectSynchronousChainedDotStream(
    mlir::scf::ForOp loop, const OperationIDs &operations,
    const llvm::DenseMap<int64_t, const Object *> &dots,
    tt::HCU::ModuleAxisInfoAnalysis &axes, int64_t trips) {
  namespace hcu = mlir::LLVM::HCU;
  auto *body = loop.getBody();
  auto chain = llvm::to_vector(body->getOps<tt::DotOp>());
  if (chain.size() != 2 || !mlir::isa<tt::FuncOp>(loop->getParentOp()) ||
      llvm::any_of(loop.getYieldedValues(),
                   [](mlir::Value value) { return !value.getDefiningOp(); }))
    return fail("requires a top-level two-dot loop with direct yields");
  llvm::DenseSet<mlir::Operation *> loads;
  for (auto &op : body->without_terminator()) {
    if (mlir::isa<tt::LoadOp>(op)) {
      loads.insert(&op);
    } else if ((op.getNumRegions() && !mlir::isa<tt::ReduceOp>(op)) ||
               !mlir::isMemoryEffectFree(&op) || op.hasAttr("pin_layout")) {
      return fail(
          "unsupported effects, pinned layouts or nested pipeline control");
    }
  }

  int64_t streamBytes = 0, bridgeBytes = 0, crossWaveGroups = 0;
  llvm::DenseSet<int64_t> streamGroups, bridgeGroups;
  for (auto [dotIndex, dot] : llvm::enumerate(chain)) {
    const auto *row = dots.lookup(operations.lookup(dot));
    if (!row)
      return fail("missing dot layout in synchronous pipeline");
    const auto *transports = row->getObject("conditional_operand_transport");
    bool streamed = false;
    for (auto [value, side] :
         {std::pair<mlir::Value, const char *>{dot.getA(), "lhs"},
          {dot.getB(), "rhs"}}) {
      auto source = operandSource(value);
      if (!source)
        return fail("unknown pipeline operand source");
      if (source.getParentBlock() != body)
        continue;
      const auto *transport = transports->getObject(side);
      auto group = *transport->getInteger("materialization");
      if (auto load = source.getDefiningOp<tt::LoadOp>()) {
        auto visibility =
            transport->getBoolean("cross_wave_visibility_required");
        auto ptr =
            mlir::dyn_cast<mlir::RankedTensorType>(load.getPtr().getType());
        auto elem = ptr ? mlir::dyn_cast<tt::PointerType>(ptr.getElementType())
                        : tt::PointerType();
        if (!elem || elem.getAddressSpace() != 1 || load.getIsVolatile() ||
            !source.hasOneUse() || !value.hasOneUse() ||
            transport->getString("if_conversion_survives") != "lds_staging" ||
            !transport->getBoolean("available").value_or(false) || !visibility)
          return fail("requires an exclusive global load-to-dot staging path");
        unsigned vector = axes.getContiguity(load.getPtr());
        if (auto mask = load.getMask())
          vector = std::min(vector, axes.getMaskAlignment(mask));
        if (uint64_t(vector) * elem.getPointeeType().getIntOrFloatBitWidth() <
            32)
          return fail("global load vector is too narrow for stream pipelining");
        mlir::SetVector<mlir::Operation *> dependencies;
        mlir::BackwardSliceOptions slice;
        slice.omitBlockArguments = true;
        slice.filter = [body](mlir::Operation *op) {
          return op->getBlock() == body;
        };
        if (mlir::failed(mlir::getBackwardSlice(load.getOperation(),
                                                &dependencies, slice)) ||
            llvm::any_of(dependencies, [](mlir::Operation *op) {
              return mlir::isa<tt::LoadOp, tt::DotOpInterface>(op);
            }))
          return fail("pipeline load depends on an in-loop load or dot");
        loads.erase(load);
        streamed = true;
        if (streamGroups.insert(group).second) {
          streamBytes += *transport->getInteger("single_buffer_bytes");
          crossWaveGroups += *visibility;
        }
      } else {
        auto *bridge = transport->getObject("matrix_source_alternative");
        auto visibility =
            bridge ? bridge->getBoolean("cross_wave_visibility_required")
                   : std::nullopt;
        if (!dotIndex || !bridge ||
            bridge->getString("if_conversion_survives") != "lds_staging" ||
            !bridge->getBoolean("available").value_or(false) ||
            !value.hasOneUse() || !visibility)
          return fail("unsupported computed pipeline operand");
        if (bridgeGroups.insert(group).second) {
          bridgeBytes += *bridge->getInteger("single_buffer_bytes");
          crossWaveGroups += *visibility;
        }
      }
    }
    if (!streamed)
      return fail("both scheduled dots need a direct stream input");
  }
  if (bridgeGroups.empty() || !loads.empty())
    return fail(
        "requires a direct dot bridge and no extra in-loop global loads");

  int64_t groups = streamGroups.size() + bridgeGroups.size();
  int64_t extra =
      std::max<int64_t>(0, hcu::chainedDotPipelineStages - 1 - trips);
  return Object{
      {"available", true},
      {"trip_count", trips},
      {"unconditional_lds_iterations", trips + extra},
      {"extra_stream_lds_pairs", extra * int64_t(streamGroups.size())},
      {"extra_bridge_lds_pairs", extra * int64_t(bridgeGroups.size())},
      {"extra_lds_pairs", extra * groups},
      {"groups_requiring_cross_wave_visibility", crossWaveGroups},
      {"buffers_per_stream", hcu::chainedDotSyncBuffersPerLoad},
      {"stream_buffer_bytes", streamBytes * hcu::chainedDotSyncBuffersPerLoad},
      {"bridge_bytes_per_iteration", bridgeBytes}};
}

Object
projectStreamExecution(mlir::ModuleOp module, const Object &expanded,
                       int64_t stages, int64_t baselinePairs,
                       const llvm::DenseMap<int64_t, const Object *> &dots) {
  namespace hcu = mlir::LLVM::HCU;
  auto ids = indexOperations(module);
  const auto &base = *expanded.getArray("scene_reports")
                          ->front()
                          .getAsObject()
                          ->getObject("analysis")
                          ->getObject("execution_graph");
  llvm::DenseMap<int64_t, int64_t> trips;
  for (const auto &entry : *base.getArray("loops")) {
    const auto &loop = *entry.getAsObject();
    if (auto count = loop.getInteger("trip_count"))
      trips[*loop.getInteger("operation")] = *count;
  }
  tt::HCU::ModuleAxisInfoAnalysis axes(module);
  Array loops;
  int64_t extra = 0, streamBufferPeak = 0;
  bool complete = true;
  module.walk([&](mlir::scf::ForOp loop) {
    if (loop.getBody()->getOps<tt::DotOp>().empty())
      return;
    auto id = ids.lookup(loop);
    auto attr =
        tt::TritonDialect::getLoaded(loop)->getNumStagesAttrHelper().getAttr(
            loop);
    auto numStages = attr ? attr.getInt() : stages;
    if (numStages <= 1)
      return;
    Object plan =
        fail("requires a bound four-stage synchronous chained-dot loop");
    if (numStages == hcu::chainedDotPipelineStages && trips.count(id))
      plan = projectSynchronousChainedDotStream(loop, ids, dots, axes,
                                                trips.lookup(id));
    complete &= plan.getBoolean("available").value_or(false);
    extra += plan.getInteger("extra_lds_pairs").value_or(0);
    streamBufferPeak = std::max(
        streamBufferPeak, plan.getInteger("stream_buffer_bytes").value_or(0));
    plan["loop"] = id;
    loops.push_back(std::move(plan));
  });
  Object result{{"available", complete}, {"loops", std::move(loops)}};
  if (complete) {
    result["extra_lds_pairs"] = extra;
    result["conditional_lds_pairs"] = baselinePairs + extra;
    result["synchronous_mutable_buffer_peak_bytes"] = streamBufferPeak;
  }
  return result;
}

// Model the synchronous, unpipelined loop case with inline store/load
// pairs. The lifetime of each operand slot ends at its register load.
// The template uses one interval reused across copies, including across
// the backedge. Scratch from the epilogue has its own separate lifetime.
Object projectUnpipelinedOperandMembar(
    mlir::ModuleOp module, const llvm::DenseMap<int64_t, const Object *> &dots,
    int64_t dotCount) {
  if (dots.size() != 1)
    return fail("requires one unpipelined contraction site");
  auto id = dots.begin()->first;
  const auto &geometry = *dots.begin()->second;
  if (!geometry.getObject("direct_accumulator_carry"))
    return fail("requires a direct loop-carried matrix accumulator");
  auto ids = indexOperations(module);
  tt::DotOp dot;
  for (auto [op, number] : ids)
    if (number == id) {
      dot = mlir::cast<tt::DotOp>(op);
      break;
    }
  auto loop = mlir::cast<mlir::scf::ForOp>(dot->getParentOp());
  auto attr =
      tt::TritonDialect::getLoaded(loop)->getNumStagesAttrHelper().getAttr(
          loop);
  if ((attr && attr.getInt() > 1) ||
      !mlir::isa<tt::FuncOp>(loop->getParentOp()))
    return fail("requires an unpipelined loop in the function entry");

  struct Copy {
    mlir::Operation *conversion;
    int64_t operation;
    size_t bytes;
  };
  llvm::SmallVector<Copy, 2> copies;
  llvm::DenseSet<mlir::Operation *> inputs;
  const auto &transports = *geometry.getObject("conditional_operand_transport");
  for (auto [value, side] :
       {std::pair<mlir::Value, const char *>{dot.getA(), "lhs"},
        {dot.getB(), "rhs"}}) {
    auto source = operandSource(value);
    auto load = source ? source.getDefiningOp<tt::LoadOp>() : tt::LoadOp();
    auto *conversion = value.getDefiningOp();
    if (!load || load.getIsVolatile() || load->getBlock() != dot->getBlock() ||
        conversion->getBlock() != dot->getBlock() || !source.hasOneUse() ||
        !value.hasOneUse())
      return fail("requires exclusive in-loop load-to-dot conversions");
    inputs.insert(load);
    inputs.insert(conversion);
    const auto &transport = *transports.getObject(side);
    if (!transport.getBoolean("available").value_or(false))
      return fail("matrix operand transport is unresolved");
    if (transport.getString("if_conversion_survives") == "lds_staging")
      copies.push_back({conversion,
                        *transport.getInteger("conversion_operation"),
                        size_t(*transport.getInteger("single_buffer_bytes"))});
  }
  for (auto &operation : loop.getBody()->without_terminator())
    if (!inputs.contains(&operation) &&
        (operation.getNumRegions() || !mlir::isMemoryEffectFree(&operation) ||
         mlir::isa<ttg::ConvertLayoutOp, tt::GatherOp>(&operation)))
      return fail("other loop effects or scratch lifetimes are unresolved");
  llvm::sort(copies, [](const Copy &lhs, const Copy &rhs) {
    return lhs.operation < rhs.operation;
  });

  // One predecessor iteration supplies the read set at the backedge.
  // As in the backend, a barrier clears all pending intervals, not just
  // the interval that triggered it.
  mlir::BlockInfo pending;
  Array barriers;
  int64_t bytes = 0;
  for (bool record : {false, true}) {
    for (const auto &copy : copies) {
      mlir::Interval<size_t> interval(0, copy.bytes);
      bytes = std::max(bytes, int64_t(copy.bytes));
      for (bool write : {true, false}) {
        mlir::BlockInfo current;
        auto &set =
            write ? current.syncWriteIntervals : current.syncReadIntervals;
        set[interval].insert(copy.conversion);
        if (pending.isIntersected(current, nullptr)) {
          if (record)
            barriers.push_back(Object{{"conversion_operation", copy.operation},
                                      {"before", write ? "write" : "read"}});
          pending.sync();
        }
        pending.join(current);
      }
    }
  }
  int64_t perIteration = barriers.size();
  return Object{{"available", true},
                {"operand_staging_peak_bytes", bytes},
                {"barriers_per_iteration", perIteration},
                {"operand_barriers_per_cta", perIteration * dotCount},
                {"barriers", std::move(barriers)}};
}
} // namespace

llvm::json::Object inspectEncodedMmac(mlir::ModuleOp module) {
  return inspectMmac(module, "", nullptr);
}

llvm::json::Object planEarlyMmac(mlir::ModuleOp module,
                                 llvm::StringRef declaredStage,
                                 EarlyMmacOptions options,
                                 mlir::RankedTensorType *singleResultType) {
  return inspectMmac(module, declaredStage, &options, singleResultType);
}

bool readEarlyMmacWindowProfile(const Object *data, const EarlyHardwareProfile &hardware,
                                EarlyMmacWindowProfile &profile, std::string &error) {
  auto reject = [&](llvm::StringRef reason) {
    error = reason.str();
    return false;
  };
  if (!data || data->size() != 10 ||
      data->getString("schema") != "hcu-early-mmac-exact-windows-v1" ||
      data->getString("status") != "measured" ||
      data->getBoolean("target_candidate_samples_used") != false)
    return reject("MMAC windows require a measured exact-window profile");
  auto source = data->getString("source");
  auto maximumGrid = data->getInteger("maximum_grid_ctas");
  if (hardware.target != "gfx936" || hardware.waveSize != 64 ||
      hardware.resources.at("compute_units") != 80 ||
      data->getString("arch") != hardware.target || data->getInteger("wave_size") != 64 ||
      data->getInteger("compute_units") != 80 || !maximumGrid ||
      *maximumGrid <= 0 || *maximumGrid > 80 || !source || source->empty())
    return reject("invalid measured BW1000 MMAC window scope");
  const auto *modes = data->getObject("sources");
  if (!modes || modes->size() != 2)
    return reject("MMAC windows require warmed and interleaved evidence");
  std::optional<llvm::StringRef> assembly;
  for (auto kind : {"interleaved", "warmed"}) {
    const auto *row = modes->getObject(kind);
    if (!row || row->size() != 3)
      return reject("invalid MMAC window source receipt");
    for (auto key : {"audit_sha256", "medians_sha256", "assembly_sha256"}) {
      auto sha = row->getString(key);
      if (!sha || sha->size() != 64 || sha->find_first_not_of("0123456789abcdef") != llvm::StringRef::npos)
        return reject("invalid MMAC window source digest");
    }
    auto current = row->getString("assembly_sha256");
    if (assembly && *assembly != *current)
      return reject("MMAC window modes use different device code");
    assembly = *current;
  }
  const auto *anchors = data->getArray("anchors");
  if (!anchors || anchors->empty() || anchors->size() > 512)
    return reject("invalid measured MMAC window table size");
  for (const auto &entry : *anchors) {
    const auto *row = entry.getAsObject();
    if (!row || row->size() != 7)
      return reject("invalid MMAC window row");
    auto service = row->getString("service");
    auto waves = row->getInteger("waves_per_cta");
    auto chains = row->getInteger("accumulator_chains");
    auto length = row->getInteger("services_per_wave");
    auto warm = row->getNumber("calibrated_ns");
    auto low = row->getNumber("lower_ns"), high = row->getNumber("upper_ns");
    if ((service != "bf16_f32_16x16x16" && service != "f16_f32_16x16x16") ||
        !waves || *waves <= 0 || *waves > 8 || !llvm::isPowerOf2_64(*waves) ||
        !chains || *chains <= 0 || *chains > 16 || !llvm::isPowerOf2_64(*chains) ||
        !length || *length < *chains || *length > 1024 || !llvm::isPowerOf2_64(*length) ||
        !warm || !low || !high || !std::isfinite(*high) ||
        !(*low > 0. && *low <= *warm && *warm <= *high))
      return reject("invalid MMAC window geometry or duration");
    if (!profile.anchors.emplace(EarlyMmacWindowProfile::Key{
            service->str(), *waves, *chains, *length},
            StructuralMmacWindow{*warm, *low, *high}).second)
      return reject("duplicate measured MMAC window geometry");
  }
  profile.maximumGrid = *maximumGrid;
  profile.source = source->str();
  return true;
}

EarlyMmacWindowMatches matchEarlyMmacWindows(
    mlir::ModuleOp module, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> grid, const EarlyMmacOptions *options,
    const EarlyMmacWindowProfile &profile) {
  EarlyMmacWindowMatches result;
  auto operations = indexOperations(module);
  llvm::DenseMap<int64_t, mlir::Operation *> dots;
  module.walk([&](mlir::Operation *op) {
    if (mlir::isa<tt::DotOpInterface>(op))
      dots.try_emplace(operations.lookup(op), op);
  });
  Array rows;
  auto report = [&](bool complete, llvm::StringRef reason = {}) {
    result.report = Object{{"method", "hcu-early-mmac-exact-windows-v1"},
        {"complete", complete}, {"source", profile.source},
        {"static_dot_count", int64_t(dots.size())},
        {"matched_dot_count", int64_t(result.prices.size())},
        {"operations", std::move(rows)}};
    if (!reason.empty())
      result.report["failure"] = reason.str();
    return std::move(result);
  };
  if (dots.empty())
    return report(false, "no matrix operations");
  int64_t ctas = 1;
  for (auto extent : grid) {
    if (extent <= 0 || ctas > profile.maximumGrid / extent)
      return report(false, "grid exceeds measured one-round MMAC window");
    ctas *= extent;
  }
  if (!options)
    return report(false, "fixed production MMAC compile options missing");
  auto geometry = planEarlyMmac(module, declaredStage, *options);
  const auto *plans = geometry.getArray("dots");
  if (!plans || plans->size() != dots.size())
    return report(false, geometry.getString("failure").value_or("missing early matrix geometry"));
  for (auto [ordinal, value] : llvm::enumerate(*plans)) {
    const auto &plan = *value.getAsObject();
    auto operation = *plan.getInteger("operation");
    Object row{{"dot_ordinal", int64_t(ordinal)}, {"operation", operation},
               {"matched", false}};
    if (!plan.getBoolean("available").value_or(false)) {
      row["failure"] = plan.getString("failure").value_or("unsupported early matrix geometry").str();
    } else {
      auto service = *plan.getString("service");
      auto waves = *plan.getInteger("warps_per_cta");
      auto chains = *plan.getInteger("independent_accumulators_per_wave");
      auto length = *plan.getInteger("services_per_wave");
      row["service"] = service.str();
      row["waves_per_cta"] = waves;
      row["accumulator_chains"] = chains;
      row["services_per_wave"] = length;
      auto price = profile.anchors.find({service.str(), waves, chains, length});
      if (plan.getObject("operand_cast_after_layout_conversion"))
        row["failure"] = "matrix operand requires an implicit cast";
      else if (plan.getObject("replicated_wave_work"))
        row["failure"] = "matrix wave replication requires separate accounting";
      else if (price == profile.anchors.end())
        row["failure"] = "missing exact measured MMAC window";
      else {
        const auto &window = price->second;
        result.prices.try_emplace(dots.lookup(operation), window);
        row["matched"] = true;
        row["calibrated_ns"] = window.calibratedNs;
        row["lower_ns"] = window.lowerNs;
        row["upper_ns"] = window.upperNs;
      }
    }
    rows.push_back(std::move(row));
  }
  return report(result.prices.size() == dots.size());
}

namespace {
constexpr llvm::StringLiteral operandPlacementSchema =
    "early-mmac-operand-placement-v1";
constexpr llvm::StringLiteral singleWavePlacementLimit =
    "single-wave LDS overlap is unvalidated";

llvm::SmallVector<tt::DotOp> collectDots(mlir::ModuleOp module) {
  llvm::SmallVector<tt::DotOp> dots;
  module.walk<mlir::WalkOrder::PreOrder>(
      [&](tt::DotOp dot) { dots.push_back(dot); });
  return dots;
}

bool isStraightLine(mlir::Block *block) {
  return mlir::isa<tt::FuncOp>(block->getParentOp()) &&
         block->getParent()->hasOneBlock();
}

Array dotSignatures(const Array &dots) {
  Array signatures;
  for (const auto &value : dots) {
    const auto &dot = *value.getAsObject();
    Object signature;
    for (auto key : {"service", "instruction_tile", "lhs_shape", "rhs_shape",
                     "result_shape", "matrix_warps_per_cta", "warps_per_cta",
                     "operand_k_width", "services_per_cta"})
      signature[key] = *dot.get(key);
    signatures.push_back(std::move(signature));
  }
  return signatures;
}

mlir::Value earlierOperandOrigin(tt::DotOp dot, unsigned side, size_t rank,
                                 bool encoded) {
  auto value = dot->getOperand(side);
  if (size_t(mlir::cast<mlir::RankedTensorType>(value.getType()).getRank()) != rank)
    return {};
  if (encoded) {
    if (auto load = value.getDefiningOp<ttg::LocalLoadOp>()) {
      auto alloc = load.getSrc().getDefiningOp<ttg::LocalAllocOp>();
      if (!alloc || !alloc.getSrc() || alloc.getType().getMutableMemory() ||
          load.getToken() || load->getBlock() != dot->getBlock() ||
          alloc->getBlock() != dot->getBlock())
        return {};
      value = alloc.getSrc();
    }
  }
  llvm::SmallVector<int32_t, 3> axes;
  for (int32_t i = 0; i < int32_t(rank); ++i)
    axes.push_back(i);
  auto root = matrixOperandOrigin(value, dot->getBlock(), axes);
  for (int32_t i = 0; i < int32_t(axes.size()); ++i)
    if (axes[i] != i)
      return {};
  return root;
}

bool canCrossWhileSinking(mlir::Operation *op) {
  if (auto load = mlir::dyn_cast<tt::LoadOp>(op))
    return !load.getIsVolatile();
  if (auto load = mlir::dyn_cast<ttg::LocalLoadOp>(op))
    return !load.getToken();
  if (mlir::isa<tt::hcugpu::BufferLoadOp, ttg::LocalAllocOp>(op))
    return true;
  if (!mlir::isMemoryEffectFree(op))
    return false;
  if (!op->getNumRegions())
    return true;
  if (!mlir::isa<tt::ReduceOp>(op))
    return false;
  return !op->walk([&](mlir::Operation *nested) {
    return mlir::isMemoryEffectFree(nested) ||
                   mlir::isa<tt::ReduceReturnOp>(nested)
               ? mlir::WalkResult::advance()
               : mlir::WalkResult::interrupt();
  }).wasInterrupted();
}
} // namespace

llvm::json::Object selectEarlyMmacOperandPlacement(
    mlir::ModuleOp module, llvm::StringRef declaredStage,
    EarlyMmacOptions options) {
  options.registerPressure = true;
  auto report = planEarlyMmac(module, declaredStage, options);
  if (!report.getBoolean("complete").value_or(false))
    return fail("requires a complete early MMAC projection");
  const auto &pressure = *report.getObject("projected_register_pressure");
  if (!pressure.getBoolean("complete").value_or(false))
    return fail("requires complete cross-dot register footprints");
  auto dots = collectDots(module);
  if (dots.size() < 2)
    return fail("requires more than one matrix consumer");
  const auto &dotReports = *report.getArray("dots");
  llvm::DenseMap<int64_t, unsigned> ordinals;
  for (auto [index, dot] : llvm::enumerate(dotReports))
    ordinals[*dot.getAsObject()->getInteger("operation")] = index;
  llvm::SmallVector<int64_t> removed(dots.size());
  Array copies;
  for (const auto &entry : *pressure.getArray("retained_operand_fragments")) {
    const auto &fragment = *entry.getAsObject();
    const auto &uses = *fragment.getArray("consumers");
    const auto &axes = *fragment.getArray("operand_to_origin_axes");
    const auto &phases = *fragment.getArray("retained_from_first_matrix_use");
    const auto &geometry = *fragment.getObject("retained_conversion");
    int64_t words = *fragment.getInteger("packed_fragment_words");
    if (uses.size() != 1 || phases.empty() || words <= 0 ||
        geometry.getString("route") != "generic_swizzled_lds" ||
        !geometry.getBoolean("available").value_or(false))
      continue;
    const auto &use = *uses.front().getAsObject();
    unsigned side = use.getString("operand") == "lhs" ? 0 : 1;
    unsigned consumer = ordinals.lookup(*use.getInteger("operation"));
    unsigned earlier =
        ordinals.lookup(*fragment.getInteger("first_matrix_use_of_origin"));
    auto dot = dots[consumer];
    auto *block = dot->getBlock();
    if (!isStraightLine(block) || dots[earlier]->getBlock() != block ||
        earlier >= consumer)
      continue;
    auto operand = dot->getOperand(side);
    llvm::SmallVector<int32_t, 3> actualAxes;
    for (int32_t i = 0; i < int32_t(axes.size()); ++i)
      actualAxes.push_back(i);
    auto origin = matrixOperandOrigin(operand, block, actualAxes);
    if (!origin || !operand.hasOneUse() || Array(actualAxes) != axes)
      continue;
    if (llvm::all_of(llvm::enumerate(actualAxes), [](const auto &axis) {
          return axis.index() == unsigned(axis.value());
        }))
      continue;
    std::optional<unsigned> witnessSide;
    for (unsigned i : {0, 1})
      if (earlierOperandOrigin(dots[earlier], i, axes.size(), false) == origin) {
        witnessSide = i;
        break;
      }
    if (!witnessSide)
      continue;
    Array heldAt, independentMatrixPhases;
    for (const auto &phase : phases) {
      unsigned index = ordinals.lookup(*phase.getAsInteger());
      heldAt.push_back(index);
      removed[index] += words;
      // The projected fragment has one consumer. These earlier dots can issue
      // without it if the backend has left its LDS result in flight.
      const auto &independent = *dotReports[index].getAsObject();
      independentMatrixPhases.push_back(Object{
          {"dot", index},
          {"service", *independent.get("service")},
          {"services_per_wave", *independent.get("services_per_wave")},
          {"independent_accumulators_per_wave",
           *independent.get("independent_accumulators_per_wave")},
      });
    }
    copies.push_back(Object{{"dot", consumer},
                            {"side", side},
                            {"witness_dot", earlier},
                            {"witness_side", *witnessSide},
                            {"axes", *fragment.get("operand_to_origin_axes")},
                            {"retained_geometry", *fragment.get("retained_conversion")},
                            {"held_at_dots", std::move(heldAt)},
                            {"matrix_phases_independent_of_copy",
                             std::move(independentMatrixPhases)},
                            {"packed_words", words}});
  }
  if (copies.empty())
    return fail("no single-use retained transposed fragment");
  int64_t baselinePeak = 0, candidatePeak = 0;
  for (const auto &entry : *pressure.getArray("phases")) {
    const auto &phase = *entry.getAsObject();
    auto ordinal = ordinals.lookup(*phase.getInteger("operation"));
    int64_t retained =
        *phase.getInteger("total_packed_retaining_operands_from_first_matrix_use");
    baselinePeak = std::max(baselinePeak, retained);
    candidatePeak = std::max(candidatePeak, retained - removed[ordinal]);
  }
  if (candidatePeak >= baselinePeak)
    return fail("placement does not reduce the projected cross-dot peak");
  Object selection{{"available", true},
                   {"schema", operandPlacementSchema.str()},
                   {"retained_projected_peak_words", baselinePeak},
                   {"at_consumer_projected_peak_words", candidatePeak},
                   {"generic_lds_work_delta", 0},
                   {"dot_signatures", dotSignatures(dotReports)},
                   {"copies", std::move(copies)}};
  // A one-wave CTA can overlap an early LDS result with independent MMAC
  // issue from the same wave. A lower footprint at the consumer alone
  // does not bound the exposed LDS latency of moving that result.
  if (module->getAttrOfType<mlir::IntegerAttr>("ttg.num-warps").getInt() == 1)
    selection["deployment_ineligible_reason"] = singleWavePlacementLimit.str();
  return selection;
}

llvm::json::Object applyEarlyMmacOperandPlacement(
    mlir::ModuleOp module, const llvm::json::Object &selection) {
  if (!selection.getBoolean("available").value_or(false))
    return fail("early selection did not propose operand placement");
  const auto *signatures = selection.getArray("dot_signatures");
  const auto *copies = selection.getArray("copies");
  if (selection.getString("schema") != operandPlacementSchema ||
      !signatures || !copies || copies->empty())
    return fail("invalid early operand placement contract");
  auto encoded = inspectEncodedMmac(module);
  if (!encoded.getBoolean("complete").value_or(false) ||
      dotSignatures(*encoded.getArray("dots")) != *signatures)
    return fail("encoded dot signatures differ from the early projection");
  if (module->getAttrOfType<mlir::IntegerAttr>("ttg.num-warps").getInt() == 1)
    return fail(singleWavePlacementLimit);
  auto dots = collectDots(module);
  struct Move {
    ttg::ConvertLayoutOp convert;
    tt::TransOp trans;
    tt::DotOp consumer;
    mlir::Operation *originalSuccessor = nullptr;
  };
  llvm::SmallVector<Move> moves;
  llvm::DenseSet<mlir::Operation *> selected;
  for (const auto &entry : *copies) {
    const auto *copy = entry.getAsObject();
    if (!copy)
      return fail("invalid projected copy");
    auto index = copy->getInteger("dot").value_or(-1);
    auto earlier = copy->getInteger("witness_dot").value_or(-1);
    auto side = copy->getInteger("side").value_or(-1);
    auto witnessSide = copy->getInteger("witness_side").value_or(-1);
    const auto *geometry = copy->getObject("retained_geometry");
    const auto *axes = copy->getArray("axes");
    const auto *heldAt = copy->getArray("held_at_dots");
    if (earlier < 0 || index <= earlier || uint64_t(index) >= dots.size() ||
        side < 0 || side > 1 || witnessSide < 0 || witnessSide > 1 ||
        !geometry || !axes || !heldAt || heldAt->empty())
      return fail("invalid projected copy");
    auto consumer = dots[index];
    auto *block = consumer->getBlock();
    auto trans = consumer->getOperand(side).getDefiningOp<tt::TransOp>();
    if (!trans || trans->getBlock() != block || !trans->hasOneUse() ||
        Array(trans.getOrder()) != *axes || trans->hasAttr("pin_layout"))
      return fail("encoded operand lacks the projected single-use transpose");
    auto convert = trans.getSrc().getDefiningOp<ttg::ConvertLayoutOp>();
    if (!convert || convert->getBlock() != block || !convert->hasOneUse() ||
        convert->getNextNode() != trans.getOperation() ||
        convert->hasAttr("pin_layout") ||
        convert->hasAttr(tt::HCU::AttrSharedMemPadded) ||
        !mlir::isa<ttg::LinearEncodingAttr>(convert.getType().getEncoding()) ||
        !selected.insert(convert.getOperation()).second)
      return fail("encoded operand lacks the projected plain layout conversion");
    if (!isStraightLine(block) || dots[earlier]->getBlock() != block ||
        earlierOperandOrigin(dots[earlier], witnessSide, axes->size(), true) !=
            convert.getSrc())
      return fail("encoded source does not have the projected earlier matrix use");
    for (const auto &phase : *heldAt) {
      auto held = phase.getAsInteger().value_or(-1);
      if (held < earlier || held >= index || dots[held]->getBlock() != block ||
          !trans->isBeforeInBlock(dots[held]))
        return fail("encoded operand does not span the projected matrix phases");
    }
    if (describeOptimizedLayoutExchange(convert.getSrc().getType(),
                                        convert.getType()) != *geometry)
      return fail("encoded LDS exchange differs from the early projection");
    for (auto *op = trans->getNextNode(); op != consumer.getOperation();
         op = op->getNextNode())
      if (!canCrossWhileSinking(op))
        return fail("moving an encoded copy crosses control or ordered memory");
    moves.push_back({convert, trans, consumer});
  }
  // All matches must succeed before the first edit. The original order is
  // restored in reverse if the verifier rejects the resulting module.
  for (auto &move : moves) {
    move.originalSuccessor = move.trans->getNextNode();
    move.convert->moveBefore(move.consumer);
    move.trans->moveBefore(move.consumer);
  }
  if (mlir::failed(mlir::verify(module))) {
    for (const auto &move : llvm::reverse(moves)) {
      move.convert->moveBefore(move.originalSuccessor);
      move.trans->moveBefore(move.originalSuccessor);
    }
    return fail("the rewritten module failed verification");
  }
  return Object{{"available", true}, {"moved_copies", moves.size()}};
}

llvm::json::Object summarizeMmacExecution(mlir::ModuleOp module,
                                          const Object &matrixReport,
                                          const Object &expanded,
                                          bool encoded) {
  if (!matrixReport.getBoolean("complete").value_or(false))
    return fail("requires a complete matrix projection");
  if (!expanded.getBoolean("available").value_or(false))
    return fail(expanded.getString("failure").value_or(
        "execution expansion unavailable"));

  const auto &tasks = *expanded.getArray("tasks");
  Object result{{"available", true},
                {"program_id", *expanded.get("program_id")},
                {"input_sha256", *expanded.get("input_sha256")}};
  llvm::DenseMap<int64_t, const Object *> dots;
  for (const auto &entry : *matrixReport.getArray("dots")) {
    const auto *dot = entry.getAsObject();
    dots[*dot->getInteger("operation")] = dot;
  }
  const auto operations = encoded ? indexOperations(module) : OperationIDs{};
  llvm::SmallVector<mlir::Operation *> byID(operations.size());
  for (auto [op, id] : operations)
    byID[id] = op;

  // A source belongs to the iteration(s) containing its SSA definition.
  // Grouping repeated uses across inner loops is valid only in the explicit
  // scenario that keeps the projected operand live through those uses.
  using DynamicIdentity = std::pair<int64_t, std::vector<int64_t>>;
  std::map<DynamicIdentity, size_t> materializations;
  std::set<DynamicIdentity> accumulatorLoopInvocations;
  llvm::DenseSet<int64_t> ldsConversions;
  Array allocationGroups, dotInstances;
  int64_t perUseLds = 0, reusedLds = 0;
  int64_t matrixServices = 0, uniqueMatrixServices = 0, carriedAccumulators = 0;
  int64_t executedDots = 0;
  int64_t actualLdsReads = 0, actualStores = 0, initializedAllocs = 0;
  int64_t actualBarriers = 0;
  int64_t explicitMutableBytes = 0, explicitMutablePeak = 0;
  bool explicitMutableLifetimes = true;
  llvm::DenseMap<mlir::Value, int64_t> mutableBuffers;
  for (const auto &entry : tasks) {
    const auto &task = *entry.getAsObject();
    auto operation = *task.getInteger("operation");
    const auto *dot = dots.lookup(operation);
    if (dot) {
      ++executedDots;
      auto services = *dot->getInteger("services_per_cta");
      if (services > std::numeric_limits<int64_t>::max() - matrixServices)
        return fail("expanded matrix work exceeds report range");
      matrixServices += services;
      if (const auto *replicas = dot->getObject("replicated_wave_work"))
        uniqueMatrixServices += *replicas->getInteger("logical_services_per_cta");
      else
        uniqueMatrixServices += services;
      if (const auto *carry = dot->getObject("direct_accumulator_carry")) {
        const auto &path = *task.getArray("iteration_path");
        if (path.empty() ||
            path.back().getAsArray()->front() != *carry->get("loop"))
          return fail("direct matrix accumulator is outside its loop scope");
        std::vector<int64_t> outerIterations;
        for (unsigned i = 0; i + 1 < path.size(); ++i)
          outerIterations.push_back(*(*path[i].getAsArray())[1].getAsInteger());
        accumulatorLoopInvocations.emplace(operation,
                                           std::move(outerIterations));
        ++carriedAccumulators;
      }
      dotInstances.push_back(
          Object{{"instance", *task.getInteger("id")},
                 {"operation", operation},
                 {"iteration_path", *task.get("iteration_path")}});
    }
    if (encoded) {
      auto *op = byID[operation];
      actualLdsReads += mlir::isa<ttg::LocalLoadOp>(op);
      actualStores += mlir::isa<ttg::LocalStoreOp>(op);
      if (auto allocation = mlir::dyn_cast<ttg::LocalAllocOp>(op)) {
        initializedAllocs += bool(allocation.getSrc());
        auto type = allocation.getType();
        if (type.getMutableMemory() && allocation.isSharedMemoryAlloc()) {
          auto element = type.getElementType();
          int64_t bytes =
              element.isIntOrFloat() ? element.getIntOrFloatBitWidth() / 8 : 0;
          bool fullBytes =
              element.isIntOrFloat() &&
              element.getIntOrFloatBitWidth() % 8 == 0 &&
              mlir::isa<ttg::SwizzledSharedEncodingAttr>(type.getEncoding());
          for (auto dim : type.getAllocShape())
            if (llvm::MulOverflow(bytes, dim, bytes)) {
              fullBytes = false;
              break;
            }
          if (!fullBytes || bytes <= 0 ||
              bytes >
                  std::numeric_limits<int64_t>::max() - explicitMutableBytes ||
              !mutableBuffers.try_emplace(allocation, bytes).second) {
            explicitMutableLifetimes = false;
          } else {
            explicitMutableBytes += bytes;
            explicitMutablePeak =
                std::max(explicitMutablePeak, explicitMutableBytes);
          }
        }
      } else if (auto dealloc = mlir::dyn_cast<ttg::LocalDeallocOp>(op)) {
        auto entry = mutableBuffers.find(dealloc.getSrc());
        if (entry != mutableBuffers.end()) {
          explicitMutableBytes -= entry->second;
          mutableBuffers.erase(entry);
        }
      }
      actualBarriers += mlir::isa<ttg::LocalBarrierOp>(op);
      continue;
    }
    if (!dot)
      continue;
    const auto *sides = dot->getObject("conditional_operand_transport");
    const auto &path = *task.getArray("iteration_path");
    Array inputs;
    for (auto side : {"lhs", "rhs"}) {
      const auto *transport = sides->getObject(side);
      const auto *chosen = transport->getObject("matrix_source_alternative");
      if (!chosen)
        chosen = transport;
      if (!chosen->getBoolean("available").value_or(false))
        return fail("an executed matrix operand lacks a projected transport");
      auto conversion = *transport->getInteger("conversion_operation");
      std::optional<int64_t> conversionInstance;
      for (const auto &dep : *task.getArray("dependencies")) {
        auto index = *dep.getAsInteger();
        const auto &candidate = *tasks[index].getAsObject();
        if (candidate.getInteger("operation") != conversion)
          continue;
        const auto &candidatePath = *candidate.getArray("iteration_path");
        if (candidatePath.size() <= path.size() &&
            std::equal(candidatePath.begin(), candidatePath.end(),
                       path.begin())) {
          if (conversionInstance)
            return fail("ambiguous executed matrix conversion dependency");
          conversionInstance = index;
        }
      }
      if (!conversionInstance)
        return fail("matrix operand has no expanded conversion dependency");

      std::vector<int64_t> sourceIterations;
      const auto &sourceNest = *transport->getArray("source_loop_nest");
      for (const auto &loop : path) {
        auto item = loop.getAsArray();
        if (sourceIterations.size() < sourceNest.size() &&
            (*item)[0] == sourceNest[sourceIterations.size()])
          sourceIterations.push_back(*(*item)[1].getAsInteger());
      }
      if (sourceIterations.size() != sourceNest.size())
        return fail(
            "executed matrix operand is outside its defining loop scope");
      auto group = *transport->getInteger("materialization");
      auto [it, inserted] = materializations.try_emplace(
          std::make_pair(group, sourceIterations), allocationGroups.size());
      bool lds = chosen->getString("if_conversion_survives") == "lds_staging";
      perUseLds += lds;
      if (lds)
        ldsConversions.insert(*conversionInstance);
      if (inserted) {
        reusedLds += lds;
        Object instanceTransport(*chosen);
        // Slot membership is available in the static dot projection.
        if (auto *read = instanceTransport.getObject("read")) {
          read->erase("operand_slot_to_logical_packet");
          read->erase("operand_slot_within_logical_packet");
          read->erase("packet_order_from_layout");
          read->erase("packet_byte_offsets_at_lane0_wave0");
        }
        allocationGroups.push_back(Object{
            {"id", int64_t(it->second)},
            {"materialization", group},
            {"source_iterations", Array(sourceIterations)},
            {"first_conversion_instance", *conversionInstance},
            {"first_conversion_dependencies",
             *tasks[*conversionInstance].getAsObject()->get("dependencies")},
            {"transport", std::move(instanceTransport)}});
      }
      inputs.push_back(
          Object{{"operand", side},
                 {"conversion_instance", *conversionInstance},
                 {"materialization_instance", int64_t(it->second)}});
    }
    (*dotInstances.back().getAsObject())["operand_instances"] =
        std::move(inputs);
  }
  result["dot_instances"] = std::move(dotInstances);
  result["matrix_services_per_cta"] = matrixServices;
  if (uniqueMatrixServices != matrixServices)
    result["replica_execution_scenarios"] = Object{
        {"canonical_wave_services", uniqueMatrixServices},
        {"unpredicated_wave_services", matrixServices},
        {"replica_execution_proved", false}};
  result["direct_accumulator_carry"] =
      Object{{"dot_instances", carriedAccumulators},
             {"loop_invocations", int64_t(accumulatorLoopInvocations.size())}};
  if (encoded) {
    result["observed_explicit_lds"] =
        Object{{"reads", actualLdsReads},
               {"writes", actualStores + initializedAllocs},
               {"stores", actualStores},
               {"initialized_allocations", initializedAllocs},
               {"explicit_barriers", actualBarriers}};
    if (explicitMutableLifetimes && mutableBuffers.empty())
      result["explicit_mutable_buffer_peak_bytes"] = explicitMutablePeak;
  } else {
    result["operand_materialization_instances"] = std::move(allocationGroups);
    result["conditional_lds_stagings"] =
        Object{{"per_dot_use", perUseLds},
               {"per_expanded_conversion", int64_t(ldsConversions.size())},
               {"per_source_iteration_with_reuse", reusedLds}};
    const auto &options = *matrixReport.getObject("build_options");
    if (options.getBoolean("synchronous_stream").value_or(false))
      result["synchronous_stream_pipeline"] = projectStreamExecution(
          module, expanded, *options.getInteger("pipeline_stages"), reusedLds,
          dots);
    if (options.getInteger("pipeline_stages") == 1)
      result["unpipelined_operand_membar"] =
          projectUnpipelinedOperandMembar(module, dots, executedDots);
  }
  return result;
}
} // namespace layoutdp
