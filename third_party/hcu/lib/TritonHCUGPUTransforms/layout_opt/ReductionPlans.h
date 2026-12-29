// Bind reduction routes to proof of the physical lane and LDS implementation.
#pragma once

#include "ExchangePlans.h"
#include "../LayoutTuningReductionLocal.h"
#include "../LayoutTuningRegionPricing.h"
#include "Analysis/HCUGPUAllocation.h"

namespace layoutdp::scoring {

struct RowLdsBatch {
  // Distinct word visits are counted within each logical half wave,
  // separately from active lane requests and the worst bank-round class.
  int64_t transferredWords = 0;
  int64_t bankRounds = 0;
  int64_t activeLanes = 0;
  int64_t nonemptyHalfWaves = 0;
  int64_t sumBankRounds = 0;
  ExchangePrice price{};
};
struct RowLdsWave {
  std::vector<RowLdsBatch> partialStores, partialLoads, mergedStores, resultLoads;
};

struct Reduction {
  int64_t localSteps=0,lanes=0,waves=0,scratchBytes=0;
  int64_t laneStride = 1;
  int64_t rowPackets = 0, rowsPerPacket = 0;
  std::string combiner,element,localKey;
  std::vector<RowLdsWave> rowLds;
  std::optional<reduction_local::Plan> localPlan;
  bool sliceScalarCrossWave = false;
  bool sliceScalarWarpLocal = false;
};

using RowPacketRegisters =
    std::map<llvm::SmallVector<int32_t>, llvm::SmallVector<int32_t>>;

inline RowPacketRegisters getRowPacketRegisters(const mlir::triton::LinearLayout &layout,
                                         mlir::MLIRContext *ctx, unsigned axis) {
  auto reg = mlir::StringAttr::get(ctx, "register");
  auto lane = mlir::StringAttr::get(ctx, "lane");
  auto warp = mlir::StringAttr::get(ctx, "warp");
  auto block = mlir::StringAttr::get(ctx, "block");
  auto replicaBits = layout.getFreeVariableMasks().lookup(reg);
  RowPacketRegisters packets;
  for (int32_t r = 0; r < layout.getInDimSize(reg); ++r) {
    if (r & replicaBits)
      continue;
    llvm::SmallVector<int32_t> row;
    for (auto coordinate : layout.apply({{reg, r}, {lane, 0}, {warp, 0}, {block, 0}}))
      row.push_back(coordinate.second);
    row[axis] = 0;
    packets[std::move(row)].push_back(r);
  }
  return packets;
}

inline std::string waveKey(const Reduction &r,int64_t lanes,bool masked) {
  return "wave.reduce."+r.combiner+"|"+r.element+"|lanes="+std::to_string(lanes)+
      "|stride="+std::to_string(masked ? 1 : r.laneStride)+"|masked="+(masked?"1":"0");
}
inline bool planRowLds(mlir::RankedTensorType result, const mlir::triton::LinearLayout &layout,
                mlir::ReduceOpHelper &helper, unsigned axis, const Profile &profile,
                uint64_t pointBudget, Reduction &reduction, std::string &error) {
  namespace ttg = mlir::triton::gpu;
  auto *ctx = result.getContext();
  auto reg = mlir::StringAttr::get(ctx, "register");
  auto lane = mlir::StringAttr::get(ctx, "lane");
  auto warp = mlir::StringAttr::get(ctx, "warp");
  auto block = mlir::StringAttr::get(ctx, "block");
  auto resultLayout = ttg::toLinearLayout(result);
  int32_t lanes = layout.getInDimSize(lane), waves = layout.getInDimSize(warp);
  if (lanes != 64 || layout.getInDimSize(block) != 1 ||
      resultLayout.getInDimSize(warp) != waves ||
      uint64_t(waves) * lanes * (layout.getInDimSize(reg) + resultLayout.getInDimSize(reg)) > pointBudget) {
    error = "cross-wave row LDS ownership exceeds the supported CTA scope or point budget";
    return false;
  }
  auto shape = helper.getScratchRepShape();
  auto order = helper.getOrderWithAxisAtBeginning();
  int64_t words = reduction.scratchBytes / 4;
  if (words <= 0 || (words > waves*lanes && words % (waves*lanes))) {
    error = "cross-wave row LDS merge requires evenly tiled scratch rounds";
    return false;
  }
  auto positions = [&](const mlir::triton::LinearLayout &ll, int32_t r, int32_t l, int32_t w) {
    llvm::SmallVector<int32_t> values;
    for (auto coordinate : ll.apply({{reg, r}, {lane, l}, {warp, w}, {block, 0}}))
      values.push_back(coordinate.second);
    return values;
  };
  auto offset = [&](llvm::ArrayRef<int32_t> coordinate) {
    int64_t word = 0, scale = 1;
    for (auto dimension : order) {
      word += scale * (coordinate[dimension] % shape[dimension]);
      scale *= shape[dimension];
    }
    return word;
  };
  const auto free = layout.getFreeVariableMasks();
  auto rowRegs = getRowPacketRegisters(layout, ctx, axis);
  if (int64_t(rowRegs.size()) != reduction.rowPackets) {
    error = "cross-wave row packets disagree with register ownership";
    return false;
  }
  int32_t warpAxisMask = 0;
  for (auto [bit, basis] : llvm::enumerate(layout.getBases().find(warp)->second))
    if (basis[axis]) warpAxisMask |= int32_t(1) << bit;
  auto add = [&](std::vector<RowLdsBatch> &batches, bool read, auto address) {
    RowLdsBatch batch;
    for (int32_t first = 0; first < lanes; first += 32) {
      std::array<llvm::SmallVector<int64_t, 4>, 32> banks;
      int64_t phaseRounds = 0;
      for (int32_t l = first; l < first + 32; ++l) {
        auto word = address(l);
        if (word < 0) continue;
        assert(word < words);
        ++batch.activeLanes;
        auto &bank = banks[word % banks.size()];
        if (!llvm::is_contained(bank, word)) {
          bank.push_back(word);
          ++batch.transferredWords;
          batch.bankRounds = std::max<int64_t>(batch.bankRounds, bank.size());
          phaseRounds = std::max<int64_t>(phaseRounds, bank.size());
        }
      }
      batch.nonemptyHalfWaves += phaseRounds > 0;
      batch.sumBankRounds += phaseRounds;
    }
    if (batch.transferredWords) {
      auto price = priceSharedSide(profile, read, 4, 1,
                                  llvm::PowerOf2Ceil(batch.bankRounds), error);
      if (!price) return false;
      batch.price = price->price;
    }
    batches.push_back(batch);
    return true;
  };
  reduction.rowLds.resize(waves);
  for (int32_t w = 0; w < waves; ++w) {
    auto &wave = reduction.rowLds[w];
    int32_t warpAxis = 0, place = 1;
    for (int32_t bit = 1; bit < waves; bit <<= 1)
      if (warpAxisMask & bit) {
        if (w & bit) warpAxis |= place;
        place <<= 1;
      }
    for (const auto &[_, registers] : rowRegs)
      if (!add(wave.partialStores, false, [&](int32_t l) -> int64_t {
            if ((l & free.lookup(lane)) || (w & free.lookup(warp)))
              return -1;
            auto row = positions(layout, registers.front(), l, w);
            if (positions(layout, 0, l, 0)[axis] != 0) return -1;
            row[axis] = warpAxis;
            return offset(row);
          }))
        return false;
    for (int64_t round = 0; round < std::max<int64_t>(1, words / (waves*lanes)); ++round) {
      auto start = round * waves * lanes + w * lanes;
      if (!add(wave.partialLoads, true, [&](int32_t l) {
            auto word = start + l;
            return word < words ? word : -1;
          }) ||
          !add(wave.mergedStores, false, [&](int32_t l) {
            auto word = start + l;
            return word < words && l % reduction.waves == 0 ? word : -1;
          }))
        return false;
    }
    auto redundant = resultLayout.getFreeVariableMasks().lookup(reg);
    for (int32_t r = 0; r < resultLayout.getInDimSize(reg); ++r) {
      if (r & redundant) continue;
      if (!add(wave.resultLoads, true, [&](int32_t l) {
            auto row = positions(resultLayout, r, l, w);
            row.insert(row.begin() + axis, 0);
            return offset(row);
          }))
        return false;
    }
  }
  return true;
}

// A LinearEncoding produced by reshape need not carry a BlockedEncoding
// attribute even when its physical row packets have exactly the same
// separable, uniquely owned geometry. Only a fully covered, CTA-local,
// warp-synchronous f32 sum can use the existing row packet price here.
// The proof excludes zero/replica bases and mixed-axis or repeated output
// bits. It never infers a cross-wave scratch/transport implementation.
inline bool provesLinearWarpLocalF32Rows(mlir::triton::ReduceOp op,
                                       mlir::RankedTensorType type) {
  namespace ttg = mlir::triton::gpu;
  if (!mlir::isa<ttg::LinearEncodingAttr>(type.getEncoding()) ||
      type.getRank() <= 1 || !type.getElementType().isF32() ||
      op.getNumOperands() != 1 || op.getNumResults() != 1 ||
      !op.getCombineOp().hasOneBlock() ||
      op.getCombineOp().front().getOperations().size() != 2 ||
      !mlir::isa_and_nonnull<mlir::arith::AddFOp>(op.getSingleCombiner()))
    return false;

  unsigned axis = op.getAxis();
  if (axis >= unsigned(type.getRank()))
    return false;
  auto result = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  auto slice = result ? mlir::dyn_cast<ttg::SliceEncodingAttr>(result.getEncoding())
                      : ttg::SliceEncodingAttr{};
  llvm::SmallVector<int64_t> expectedShape(type.getShape());
  expectedShape.erase(expectedShape.begin() + axis);
  if (!slice || slice.getParent() != type.getEncoding() ||
      slice.getDim() != axis || result.getShape() != llvm::ArrayRef<int64_t>(expectedShape) ||
      result.getElementType() != type.getElementType())
    return false;

  auto layout = ttg::toLinearLayout(type);
  auto *ctx = op.getContext();
  auto reg = mlir::StringAttr::get(ctx, "register");
  auto lane = mlir::StringAttr::get(ctx, "lane");
  auto warp = mlir::StringAttr::get(ctx, "warp");
  auto block = mlir::StringAttr::get(ctx, "block");
  const auto &bases = layout.getBases();
  if (bases.size() != 4 || !bases.count(reg) || !bases.count(lane) ||
      !bases.count(warp) || !bases.count(block) ||
      layout.getInDimSize(lane) != 64 || layout.getInDimSize(block) != 1)
    return false;
  auto module = op->getParentOfType<mlir::ModuleOp>();
  auto declaredWarps = module ? module->getAttrOfType<mlir::IntegerAttr>("ttg.num-warps")
                              : mlir::IntegerAttr{};
  if (!declaredWarps || declaredWarps.getInt() != layout.getInDimSize(warp))
    return false;

  llvm::SmallVector<uint64_t> covered(type.getRank(), 0);
  for (auto [dimension, name] : llvm::enumerate(layout.getOutDimNames())) {
    if (dimension >= unsigned(type.getRank()) ||
        name.getValue() != ("dim" + std::to_string(dimension)) ||
        type.getDimSize(dimension) <= 0 ||
        type.getDimSize(dimension) > (int64_t(1) << 30) ||
        !llvm::isPowerOf2_64(type.getDimSize(dimension)) ||
        layout.getOutDimSize(name) != type.getDimSize(dimension))
      return false;
  }
  if (layout.getNumOutDims() != unsigned(type.getRank()))
    return false;
  for (const auto &[input, vectors] : bases) {
    for (const auto &basis : vectors) {
      if (basis.size() != unsigned(type.getRank()))
        return false;
      bool nonzero = false;
      for (auto [dimension, value] : llvm::enumerate(basis)) {
        if (!value)
          continue;
        if (nonzero || value < 0 || !llvm::isPowerOf2_64(value) ||
            value >= type.getDimSize(dimension) ||
            (covered[dimension] & uint64_t(value)) ||
            (input == warp && dimension == axis))
          return false;
        covered[dimension] |= uint64_t(value);
        nonzero = true;
      }
      if (!nonzero)
        return false;
    }
  }
  for (auto [dimension, bits] : llvm::enumerate(covered))
    if (bits != uint64_t(type.getDimSize(dimension) - 1))
      return false;

  mlir::ReduceOpHelper helper(op);
  int64_t lanes = helper.getIntraWarpSizeWithUniqueData();
  int64_t stride = lanes > 1 ? helper.getThreadOffsetOnReductionAxis() : 1;
  return helper.isReduceWithinCTA() && helper.isWarpSynchronous() &&
         helper.getInterWarpSizeWithUniqueData() == 1 &&
         helper.getScratchSizeInBytes() == 0 &&
         reduction_local::hasXorLaneGeometry(layout, ctx, axis, lanes, stride);
}

inline bool reductionContract(mlir::triton::ReduceOp op, const Profile &profile,
                       uint64_t pointBudget, Reduction &r, std::string &error) {
  namespace ttg = mlir::triton::gpu;
  auto reject=[&](const char *s){error=s;return false;};
  const bool tuple = profile.reductionLocalPricing && reduction_local::matchesArgmax(op);
  if (!tuple && (op.getNumOperands()!=1 || op.getNumResults()!=1 || !op.getCombineOp().hasOneBlock()))
    return reject("reduction requires a single input/result and combiner block");
  auto type=mlir::dyn_cast<mlir::RankedTensorType>(op.getOperand(0).getType());
  bool rowReduction = type && type.getRank() > 1 && !profile.rowReductionSource.empty();
  if (!rowReduction && (!type || type.getRank()!=1 || op.getAxis()!=0 ||
                        !op->getResult(0).getType().isIntOrFloat()))
    return reject("reduction contract currently requires rank-one input and scalar output");
  auto element=type.getElementType();
  if (!element.isF32() && !element.isInteger(32)) return reject("reduction packet dtype must be f32 or i32");
  auto sliceInput = mlir::dyn_cast<ttg::SliceEncodingAttr>(type.getEncoding());
  const bool trySlice = profile.reductionLocalPricing && !rowReduction && !tuple &&
      sliceInput && mlir::isa<ttg::BlockedEncodingAttr>(sliceInput.getParent());
  const bool tryLinearRows = profile.unifiedPolicyV2 && profile.reductionLocalPricing && rowReduction &&
      !tuple && provesLinearWarpLocalF32Rows(op, type);
  if (!mlir::isa<ttg::BlockedEncodingAttr>(type.getEncoding()) &&
      !trySlice && !tryLinearRows)
    return reject("reduction packet requires blocked encoding");
  auto *combiner=op.getSingleCombiner();
  if (!tuple && (!combiner || op.getCombineOp().front().getOperations().size()!=2))
    return reject("reduction combiner must contain exactly one binary operation");
  r.combiner=tuple ? "argmax.f32.i32" : combiner->getName().getStringRef().str();
  r.element=element.isF32()?"f32":"i32";
  if (!tuple && !(r.combiner=="arith.addf" || r.combiner=="arith.maximumf" || r.combiner=="arith.maxnumf" ||
        r.combiner=="arith.addi" || r.combiner=="arith.minsi" ||
        r.combiner=="arith.maxsi" || r.combiner=="arith.xori"))
    return reject("reduction combiner lacks a packet implementation contract");
  mlir::ReduceOpHelper helper(op);
  r.lanes=helper.getIntraWarpSizeWithUniqueData();r.waves=helper.getInterWarpSizeWithUniqueData();
  // A rank-one blocked-parent slice may retain a strided lane axis after
  // slicing out the other dimension. The generic HCU warpReduce uses the
  // proved interleave as the XOR stride. Cross-wave slices retain the old
  // one-canonical-word proof and the original unit-lane restriction.
  const bool localSlice = trySlice && helper.isWarpSynchronous() &&
      r.combiner == "arith.addf" && r.element == "f32";
  // LinearLayout has no nonzero lane basis when the entire axis is
  // register-local. The helper then returns the wave size as the offset.
  if (!rowReduction &&
      (!helper.isReduceWithinCTA() ||
       (r.lanes > 1 && helper.getThreadOffsetOnReductionAxis() != 1 && !localSlice)))
    return reject("reduction requires a CTA-local unit lane stride");
  if (localSlice && r.lanes > 1)
    r.laneStride = helper.getThreadOffsetOnReductionAxis();
  if (rowReduction && !helper.isReduceWithinCTA())
    return reject("row reduction requires CTA-local ownership");
  if (!r.lanes || r.lanes>64 || !r.waves || r.waves>64)
    return reject("reduction participant extent exceeds one wave per merge packet");
  if (tuple && !helper.isWarpSynchronous())
    return reject("tuple reduction requires a separate priced cross-wave partial-result implementation");
  r.scratchBytes=helper.getScratchSizeInBytes();
  r.localKey=r.combiner+"|tensor:"+r.element+",tensor:"+r.element+"->tensor:"+r.element;
  auto layout=ttg::toLinearLayout(type);auto *ctx=op.getContext();
  auto reg=mlir::StringAttr::get(ctx,"register"),lane=mlir::StringAttr::get(ctx,"lane");
  auto componentPlan = [&]() {
    // Full-wave single-value reductions may select the target DPP fast path.
    // Tuple lowering has no single combiner, so the exact generic XOR route
    // also applies to a full Wave64 tuple. For a single field, only a missing
    // composite f32-add service in a partial wave has this fallback.
    const bool missingWave = profile.reductionLocalPricing &&
        r.combiner == "arith.addf" && r.element == "f32" &&
        r.lanes > 1 && r.lanes < 64 && r.waves == 1 &&
        !profile.prices.count(waveKey(r, r.lanes, false));
    if (!tuple && !missingWave) return true;
    if (!reduction_local::hasXorLaneGeometry(layout, ctx, op.getAxis(), r.lanes, r.laneStride))
      return reject("reduction component XOR lane geometry unproved");
    r.localPlan = reduction_local::plan(profile, tuple, r.lanes, r.laneStride, error);
    return r.localPlan.has_value();
  };
  if (rowReduction) {
    if (!helper.isWarpSynchronous() && !profile.crossWaveRows)
      return reject("cross-wave row reduction requires a priced partial-result exchange");
    auto result = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    auto slice = result ? mlir::dyn_cast_or_null<ttg::SliceEncodingAttr>(result.getEncoding())
                        : ttg::SliceEncodingAttr{};
    if (!slice || slice.getParent() != type.getEncoding() || slice.getDim() != op.getAxis())
      return reject("row reduction requires the input layout's axis slice as result");
    if (tuple) {
      auto other = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(1).getType());
      if (!other || !other.getElementType().isInteger(32) ||
          other.getShape() != result.getShape() || other.getEncoding() != result.getEncoding())
        return reject("tuple reduction needs both result fields in the same proved axis slice");
    }
    if (r.lanes > 1)
      r.laneStride = helper.getThreadOffsetOnReductionAxis();
    unsigned axis = op.getAxis();
    // Blocked layout bases are separable along tensor axes. Each nonzero
    // register basis along the reduction axis doubles the per-lane fold.
    // A basis along an output axis instead doubles the number of distinct
    // packets. Zero register bases are physical replicas, not new work.
    int64_t foldElements = 1;
    r.rowPackets = 1;
    for (const auto &basis : layout.getBases().find(reg)->second) {
      if (basis[axis])
        foldElements *= 2;
      else if (llvm::any_of(basis, [](int32_t bit) { return bit != 0; }))
        r.rowPackets *= 2;
    }
    r.localSteps = foldElements - 1;
    r.rowsPerPacket = 1;
    for (const auto &basis : layout.getBases().find(lane)->second)
      if (!basis[axis] && llvm::any_of(basis, [](int32_t bit) { return bit != 0; }))
        r.rowsPerPacket *= 2;
    return componentPlan() && (helper.isWarpSynchronous() ||
           planRowLds(result, layout, helper, axis, profile, pointBudget, r, error));
  }
  auto warp=mlir::StringAttr::get(ctx,"warp"),block=mlir::StringAttr::get(ctx,"block");
  std::set<int64_t> offsets;
  for (unsigned i=0;i<layout.getInDimSize(reg);++i) {
    auto coordinate=layout.apply({{reg,int32_t(i)},{lane,0},{warp,0},{block,0}}).front().second;
    if (coordinate>=0 && coordinate<type.getDimSize(0)) offsets.insert(coordinate);
  }
  if (offsets.empty())return reject("reduction local register coverage unresolved");
  r.localSteps=offsets.size()-1;
  if (tuple && !op->getResult(1).getType().isInteger(32))
    return reject("rank-one argmax result must be a scalar i32 index");
  if (localSlice) {
    // The scalar result must come entirely from each physical warp's
    // replica of the same logical reduction axis. Verify the Cartesian
    // register/lane coverage explicitly and never introduce LDS here.
    const auto free = layout.getFreeVariableMasks();
    if (r.waves != 1 || r.scratchBytes != 0 ||
        layout.getInDimSize(block) != 1 || layout.getInDimSize(lane) != 64 ||
        free.lookup(warp) != layout.getInDimSize(warp) - 1 ||
        uint64_t(layout.getInDimSize(reg)) > pointBudget / 64 ||
        !reduction_local::hasXorLaneGeometry(layout, ctx, op.getAxis(),
                                             r.lanes, r.laneStride))
      return reject("slice scalar warp-local ownership or XOR geometry unproved");
    std::set<int64_t> covered;
    int64_t participants = 0;
    for (int32_t l = 0; l < 64; ++l) {
      if (l & free.lookup(lane)) continue;
      ++participants;
      std::set<int64_t> perLane;
      for (int32_t index = 0; index < layout.getInDimSize(reg); ++index) {
        auto coordinate = layout.apply({{reg,index},{lane,l},{warp,0},{block,0}}).front().second;
        if (coordinate >= 0 && coordinate < type.getDimSize(0))
          perLane.insert(coordinate);
      }
      if (int64_t(perLane.size()) != r.localSteps + 1 ||
          llvm::any_of(perLane, [&](int64_t value) { return covered.count(value); }))
        return reject("slice scalar warp-local register/lane coverage overlaps or differs");
      covered.insert(perLane.begin(), perLane.end());
    }
    if (participants != r.lanes || int64_t(covered.size()) != type.getDimSize(0))
      return reject("slice scalar warp-local reduction does not cover the logical axis");
    r.sliceScalarWarpLocal = true;
  } else if (trySlice) {
    // A single physical partial word from each uniquely participating warp,
    // no distinct lane or register values, and exactly the scalar scratch
    // span match the existing rank-one cross-wave merge contract.
    if (r.lanes != 1 || r.waves <= 1 || r.localSteps != 0 ||
        r.waves != layout.getInDimSize(warp) || layout.getInDimSize(lane) != 64 ||
        layout.getInDimSize(block) != 1 || type.getDimSize(0) != r.waves ||
        r.scratchBytes != 4 * r.waves ||
        layout.getFreeVariableMasks().lookup(lane) != 63 ||
        layout.getFreeVariableMasks().lookup(warp) != 0)
      return reject("slice scalar reduction requires one canonical partial word per physical warp");
    r.sliceScalarCrossWave = true;
  }
  return componentPlan();
}

} // namespace layoutdp::scoring
