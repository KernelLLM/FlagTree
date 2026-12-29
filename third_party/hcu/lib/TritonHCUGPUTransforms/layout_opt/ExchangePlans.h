// Local transfers, scans and shared exchanges consume explicit profiles.
#pragma once

#include "InstructionFacts.h"
#include "../LayoutTuningLdsPhaseGeometry.h"
#include "TritonHCUGPUTransforms/LayoutTuningTransport.h"
#include "Analysis/HCUGPUAllocation.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"

namespace layoutdp::scoring {

struct ExchangeStage {
  std::string mechanism;
  int64_t groups;
  ExchangePrice price;
};
struct SharedSide {
  int64_t laneBytes, groupsPerWave, bankRounds;
  ExchangePrice price;
  int64_t rawBankRounds = 0;
  std::optional<ExchangePrice> paddingAddress;
  std::optional<Object> phaseGeometry;
};
struct LayoutExchange {
  int64_t repetitions = 0, scratchBytes = 0;
  bool waveSync = false;
  bool padded = false;
  int64_t rowStride = 0, paddingElements = 0;
  std::optional<SharedSide> write, read;
  std::vector<ExchangeStage> waveStages;

  const char *route() const {
    if (!write) return "wave_shuffle";
    return padded ? "padded_lds" : "swizzled_lds";
  }
};

struct LdsTransferGeometry {
  int64_t laneBytes, packetsPerWave, bankRounds;
  std::optional<Object> phaseGeometry;
};

struct OptimizedLdsExchange {
  int64_t repetitions, scratchBytes;
  bool waveSync;
  LdsTransferGeometry write, read;
};

inline std::optional<OptimizedLdsExchange> optimizedLdsExchange(
    mlir::RankedTensorType src, mlir::RankedTensorType dst, int64_t storageBits,
    bool phaseDiagnostic = false, uint64_t ownershipPointBudget = 0) {
  namespace tt = mlir::triton;
  namespace ttg = mlir::triton::gpu;
  auto *ctx = src.getContext();
  auto reg = mlir::StringAttr::get(ctx, "register");
  auto reps = mlir::StringAttr::get(ctx, "reps");
  auto offset = mlir::StringAttr::get(ctx, "offset");
  auto withoutBroadcast = [](const tt::LinearLayout &layout) {
    return tt::actionRemoveBroadcastedRegs(layout).apply(layout);
  };
  auto s = withoutBroadcast(ttg::toLinearLayout(src));
  auto d = withoutBroadcast(ttg::toLinearLayout(dst));
  auto shared = ttg::optimalSwizzlingLdSt(s, d, storageBits);
  int64_t repetitions = shared.getInDimSize(reps);
  auto [readConflicts, writeConflicts] =
      ttg::bankConflictsLdSt(s, d, shared, storageBits);
  auto repetition = tt::LinearLayout::identity1D(repetitions, reg, reps);
  auto side = [&](const tt::LinearLayout &layout, int64_t bankRounds, bool read)
      -> std::optional<LdsTransferGeometry> {
    auto total = layout.invertAndCompose(shared);
    auto perm = tt::regPermForDivide(total, repetition, false);
    auto divided = perm ? divideRight(perm->apply(total), repetition) : std::nullopt;
    if (!divided)
      return std::nullopt;
    auto relative = divided->reshapeOuts({{offset, divided->getTotalOutDimSize()}});
    auto [vector, permutation] = tt::largestVectorisation(ctx, relative, storageBits);
    LdsTransferGeometry result{vector * storageBits / 8,
                               relative.getInDimSize(reg) / vector, bankRounds};
    if (phaseDiagnostic)
      result.phaseGeometry = lds_phase_geometry::describe(permutation.apply(relative),
          vector, storageBits, read, ownershipPointBudget);
    return result;
  };
  auto write = side(s, 1 + writeConflicts, false);
  auto read = side(d, 1 + readConflicts, true);
  if (!write || !read)
    return std::nullopt;
  return OptimizedLdsExchange{repetitions,
                              int64_t(shared.getTotalOutDimSize()) / repetitions *
                                  (storageBits / 8),
                              mlir::isCvtWarpSync(s, d), *write, *read};
}

// The BW1000 LDS probes arrange equal-width requests over 32 four-byte banks.
// Use the busiest logical phase across the wave here as a service class;
// physical phase partitioning and completion are hardware-dependent.
inline int64_t paddedBankRounds(const mlir::triton::LinearLayout &layout,
                        mlir::StringAttr offset, int64_t vector,
                        int64_t elementBytes, int64_t stride, int64_t padding) {
  auto *ctx = offset.getContext();
  auto reg = mlir::StringAttr::get(ctx, "register");
  auto lane = mlir::StringAttr::get(ctx, "lane");
  auto warp = mlir::StringAttr::get(ctx, "warp");
  auto offsets = layout.sublayout({reg, lane, warp}, {offset});
  auto groups = offsets.getInDimSize(reg) / vector;
  auto lanes = offsets.getInDimSize(lane);
  auto waves = offsets.getInDimSize(warp);
  const int64_t banks = 32, wordBytes = 4;
  auto lanesPerPhase = banks / std::max<int64_t>(1, vector * elementBytes / wordBytes);
  int64_t rounds = 1;
  for (int32_t w = 0; w < waves; ++w) {
    for (int32_t g = 0; g < groups; ++g) {
      for (int32_t first = 0; first < lanes; first += lanesPerPhase) {
        std::array<llvm::SmallVector<int64_t, 4>, banks> words;
        for (int32_t l = first; l < std::min<int64_t>(lanes, first + lanesPerPhase); ++l) {
          int64_t i = offsets.apply({{reg, int32_t(g * vector)}, {lane, l}, {warp, w}}).front().second;
          auto firstByte = (i + (i / stride) * padding) * elementBytes;
          auto lastByte = firstByte + vector * elementBytes - 1;
          for (auto word = firstByte / wordBytes; word <= lastByte / wordBytes; ++word) {
            auto &bank = words[word % banks];
            if (!llvm::is_contained(bank, word)) {
              bank.push_back(word);
              rounds = std::max<int64_t>(rounds, bank.size());
            }
          }
        }
      }
    }
  }
  return rounds;
}

inline std::optional<SharedSide> priceSharedSide(const Profile &profile, bool read,
                                         int64_t width, int64_t groups,
                                         int64_t bankRounds, std::string &error) {
  auto found = profile.sharedExchange.find({read, width, bankRounds});
  if (found == profile.sharedExchange.end()) {
    error = "missing layout LDS service (" + std::string(read ? "read" : "write") +
        ", " + std::to_string(width) + " bytes/lane, " + std::to_string(bankRounds) + " bank rounds)";
    return std::nullopt;
  }
  return SharedSide{width, groups, bankRounds, found->second};
}

struct ScanDecomposition {
  int64_t elementsPerChunk, chunks, lanes, laneStride, axisBlocks, axisWaves;
  int64_t rowsPerWave, scratchBytes;
  Price add, select, compare;
  ExchangePrice permute, laneALU;
  std::optional<Price> measuredPrefix;
  std::optional<ExchangePrice> ldsRead, ldsWrite;
};

inline std::optional<ScanDecomposition>
decomposeForwardScan(mlir::triton::ScanOp scan, const Profile &profile,
                     std::string &error) {
  using namespace mlir;
  namespace ttg = triton::gpu;
  auto fail = [&](llvm::StringRef reason) -> std::optional<ScanDecomposition> {
    error = reason.str();
    return std::nullopt;
  };
  if (scan.getNumOperands() != 1 || scan.getNumResults() != 1 ||
      scan.getReverse() || !scan.getCombineOp().hasOneBlock())
    return fail("scan requires a priced forward single-value implementation");
  const auto type = dyn_cast<RankedTensorType>(scan.getOperand(0).getType());
  if (!type || !type.hasStaticShape() ||
      !isa<ttg::BlockedEncodingAttr>(type.getEncoding()) ||
      ttg::getNumCTAs(type.getEncoding()) != 1)
    return fail("scan decomposition requires static blocked single-CTA ownership");
  const auto element = type.getElementType();
  auto &body = scan.getCombineOp().front();
  auto *combine = &body.front();
  auto add = dyn_cast<arith::AddIOp>(combine);
  const bool i32 = element.isInteger(32) && add &&
                   add.getOverflowFlags() == arith::IntegerOverflowFlags::none;
  const bool f32 = element.isF32() && isa<arith::AddFOp>(combine);
  if ((!i32 && !f32) || body.getNumArguments() != 2 || body.getOperations().size() != 2 ||
      combine->getOperand(0) != body.getArgument(0) ||
      combine->getOperand(1) != body.getArgument(1) ||
      body.getTerminator()->getNumOperands() != 1 ||
      body.getTerminator()->getOperand(0) != combine->getResult(0))
    return fail("scan decomposition requires a single I32 or FP32 addition combiner");
  ScanLoweringHelper helper(scan);
  if (!helper.isSupported())
    return fail("scan layout is unsupported by the HCU scan implementation");
  const int64_t elements = helper.getAxisNumElementsPerThread();
  const int64_t lanes = helper.getAxisNumThreadsPerWarpWithUniqueData();
  const int64_t axisWaves = helper.getAxisNumWarpsWithUniqueData();
  const int64_t laneStride = helper.getAxisThreadStride();
  const int64_t axisBlocks = helper.getAxisNumBlocks();
  const int64_t chunks = axisBlocks * int64_t(helper.getNonAxisNumBlocks()) *
                         helper.getNonAxisNumElementsPerThread();
  if (!elements || lanes <= 0 || lanes > 64 || !llvm::isPowerOf2_64(lanes) ||
      axisWaves <= 0 || axisWaves > 16 || chunks <= 0 ||
      chunks * elements > 4096 ||
      chunks * elements != ttg::getTotalElemsPerThread(type))
    return fail("scan decomposition requires complete, bounded scan chunks");
  const auto dtype = i32 ? std::string("i32") : std::string("f32");
  const auto value = "tensor:" + dtype;
  auto find = [&](const std::string &key) -> const Price * {
    const auto found = profile.prices.find(key);
    return found == profile.prices.end() ? nullptr : &found->second;
  };
  const auto *addPrice = find(combine->getName().getStringRef().str() + "|" + value +
                              "," + value + "->" + value);
  const auto *select = find("arith.select|tensor:i1," + value + "," + value + "->" + value);
  const auto *compare = find("arith.cmpi|tensor:i32,tensor:i32->tensor:i1");
  const auto permute = profile.waveExchange.find("ds_bpermute");
  const auto laneALU = profile.waveExchange.find("lane_alu");
  if (!addPrice || !select || !compare || permute == profile.waveExchange.end() ||
      laneALU == profile.waveExchange.end())
    return fail("scan decomposition requires measured wave exchange and typed VALU constituents");
  if (addPrice->pipeline != "valu" || select->pipeline != "valu" || compare->pipeline != "valu")
    return fail("scan decomposition requires vector pipeline constituent prices");
  ScanDecomposition plan{elements, chunks, lanes, laneStride, axisBlocks, axisWaves,
                         helper.getNonAxisNumThreadsPerWarp(), helper.getScratchSizeInBytes(),
                         *addPrice, *select, *compare, permute->second, laneALU->second};
  if (i32 && laneStride == 1 && lanes > 1)
    if (auto *price = find("wave.scan.arith.addi|i32|lanes=" + std::to_string(lanes) + "|stride=1");
        price && price->pipeline == "valu")
      plan.measuredPrefix = *price;
  if (axisWaves > 1) {
    // The scan scratch stores one 32-bit word per distinct parallel row. A
    // half-wave reads dense row numbers or broadcasts the same row word.
    auto load = priceSharedSide(profile, true, 4, 1, 1, error);
    if (!load) return std::nullopt;
    auto store = priceSharedSide(profile, false, 4, 1, 1, error);
    if (!store) return std::nullopt;
    plan.ldsRead = load->price;
    plan.ldsWrite = store->price;
  }
  return plan;
}

inline std::optional<double> priceSynchronousSharedBatch(const Profile &profile,
                                                  const SharedSide &side,
                                                  bool read, int64_t waves) {
  auto found = profile.synchronousBatchAnchors.find(
      {read, side.laneBytes, side.bankRounds, waves});
  auto packets = side.groupsPerWave;
  if (found == profile.synchronousBatchAnchors.end() || packets < 1 ||
      packets > found->second.maxPackets)
    return std::nullopt;
  const auto &anchor = found->second;
  if (packets <= 4)
    return anchor.onePacketNs +
           (anchor.fourPacketsNs - anchor.onePacketNs) * (packets - 1) / 3.;
  // The effective phase work uses a 128-byte bank row. Subword
  // requests occupy whole bank words. The write floor in phase units
  // is inferred from the independent synchronous batch probe.
  double phases = profile.hardware.waveSize * std::max<int64_t>(4, side.laneBytes) /
                  128.;
  double work = phases * side.bankRounds;
  if (!read)
    work = std::max(work, phases + 2.);
  const auto &slope = profile.synchronousBatchSlopes[read];
  return anchor.fourPacketsNs + (packets - 4) *
         std::max(slope.issueFloorNs, waves * work * slope.bankWorkNs);
}

inline std::optional<LayoutExchange> planLayoutExchange(
    mlir::RankedTensorType src, mlir::RankedTensorType dst, bool padded,
    const Profile &profile,
    uint64_t ownershipPointBudget, std::string &error) {
  namespace tt = mlir::triton;
  namespace ttg = mlir::triton::gpu;
  auto fail = [&](llvm::StringRef why) -> std::optional<LayoutExchange> {
    error = why.str();
    return std::nullopt;
  };
  auto *ctx = src.getContext();
  auto reg = mlir::StringAttr::get(ctx, "register");
  auto lane = mlir::StringAttr::get(ctx, "lane");
  auto block = mlir::StringAttr::get(ctx, "block");
  auto conversion = mlir::minimalCvtLayout(src, dst);
  if (llvm::is_contained(conversion.getInDimNames(), block))
    return fail("layout exchange crosses CTAs");
  auto element = src.getElementType();
  unsigned bits = mlir::isa<tt::PointerType>(element) ? 64 :
      element.isIntOrFloat() ? element.getIntOrFloatBitWidth() : 0;
  if (!llvm::is_contained({1u, 8u, 16u, 32u, 64u}, bits))
    return fail("layout exchange payload width outside the priced contract");
  LayoutExchange plan;
  if (mlir::cvtNeedsWarpShuffle(src, dst)) {
    auto factors = mlir::getWarpLayoutConvertDecomposition(src, dst, bits);
    const auto &[pReg, pLane, transpositions, nPack] = factors;
    bool laneIdentity = tt::squareSublayoutIsIdentity(pLane, lane);
    if (transpositions.size() > 1)
      return fail("layout exchange requires a multi-transposition shuffle plan");
    int64_t words = (pReg.getInDimSize(reg) >> nPack) * std::max(1u, bits / 32);
    bool priced = true;
    auto stage = [&](llvm::StringRef mechanism, int64_t groups) {
      if (!groups) return;
      auto found = profile.waveExchange.find(mechanism.str());
      if (found == profile.waveExchange.end()) {
        error = "missing layout wave service: " + mechanism.str();
        priced = false;
      } else {
        plan.waveStages.push_back({mechanism.str(), groups, found->second});
      }
    };
    // Packed words feed the register/lane decomposition. Selects, byte
    // permutes, and address-index formation share the VALU resource.
    if (nPack) stage("lane_alu", words);
    if (bits < 32 && nPack == 0) stage("lane_alu", words);
    if (transpositions.empty()) {
      stage("lane_alu", laneIdentity ? 0 : 1);
      stage("ds_bpermute", laneIdentity ? 0 : words);
    } else {
      const auto &t = transpositions.front();
      auto [rBit, lBit] = t.transposition;
      if (rBit < nPack || lBit < 0 || lBit > 5 || words < 2 || words % 2)
        return fail("invalid packed lane-register exchange geometry");
      bool ship = laneIdentity &&
          (t.topPreSel == t.topPostSel ||
           (t.topPreSel == 0x5140 && t.topPostSel == 0x6240) ||
           (t.topPreSel == 0x6420 && t.topPostSel == 0x5410) ||
           (t.topPreSel == 0x3210 && t.topPostSel == 0x3120));
      bool plain = t.topPreSel == 0x3210 && t.topPostSel == 0x3210 &&
                   t.botPreSel == 0x7654 && t.botPostSel == 0x7654;
      stage("lane_alu", 1 + (ship ? words / 2 : words) * (plain ? 1 : 2));
      if (!laneIdentity) {
        stage("lane_alu", 2); // shared base permutation and register-group XOR
        stage("ds_bpermute", words);
      } else if (lBit < 4) {
        // gfx936 uses two dependent DPP updates for XOR4 and XOR8.
        stage("dpp", words / 2);
        if (lBit >= 2) stage("dpp", words / 2);
      } else {
        if (lBit == 5) stage("lane_alu", 1);
        stage(lBit == 4 ? "ds_swizzle" : "ds_bpermute", words / 2);
      }
      stage("lane_alu", words * (plain ? 1 : 2));
    }
    if (nPack || bits < 32) stage("lane_alu", words);
    if (!priced) return std::nullopt;
    return plan;
  }

  int64_t storageBits = std::max(8u, bits);
  if (padded) {
    auto warp = mlir::StringAttr::get(ctx, "warp");
    auto offset = mlir::StringAttr::get(ctx, "offset");
    auto iteration = mlir::StringAttr::get(ctx, "iteration");
    auto s = ttg::toLinearLayout(src), d = ttg::toLinearLayout(dst);
    if (s.getInDimSize(block) != 1 || d.getInDimSize(block) != 1)
      return fail("padded layout exchange requires a single CTA");
    auto config = tt::HCU::getScratchConfigForCvt(src, dst);
    auto shape = ttg::getShapePerCTA(src);
    if (config.repShape.empty() || !config.inVec || !config.outVec ||
        !llvm::all_of(shape, [](int64_t n) { return n > 0 && llvm::isPowerOf2_64(n); }) ||
        !llvm::all_of(config.repShape, [](unsigned n) { return llvm::isPowerOf2_32(n); }))
      return fail("unsupported padded layout exchange scratch geometry");
    mlir::SmallVector<unsigned> ctaShape(shape.begin(), shape.end());
    auto shared = ttg::chooseShemLayoutForRegToRegConversion(
        ctx, ctaShape, config.repShape, config.order);
    plan.padded = true;
    plan.repetitions = shared.getInDimSize(iteration);
    plan.scratchBytes = tt::HCU::getConvertLayoutScratchInBytes(src, dst, true);
    // The forced-padded lowering uses a CTA barrier even for wave-local data.
    plan.rowStride = config.repShape[config.order[0]];
    plan.paddingElements = config.paddedRepShape[config.order[0]] - plan.rowStride;
    auto side = [&](bool read, const tt::LinearLayout &layout, int64_t vector)
        -> std::optional<SharedSide> {
      auto relative = layout.invertAndCompose(shared);
      auto registers = relative.getInDimSize(reg);
      auto iterationLayout = relative.sublayout({reg}, {iteration});
      auto vectorBases = iterationLayout.getBases().lookup(reg);
      auto logVector = llvm::Log2_64(vector);
      if (registers % (vector * plan.repetitions) ||
          !relative.sublayoutIsZero({lane, warp, block}, {iteration}) ||
          llvm::any_of(llvm::ArrayRef(vectorBases).take_front(logVector),
                       [](const auto &basis) { return basis.front() != 0; })) {
        error = "padded layout exchange iteration is not owned by complete register vectors";
        return std::nullopt;
      }
      uint64_t points = uint64_t(registers) * relative.getInDimSize(lane) * relative.getInDimSize(warp);
      if (points > ownershipPointBudget) {
        error = "padded layout exchange ownership point budget exceeded";
        return std::nullopt;
      }
      auto elementBytes = storageBits / 8;
      auto rounds = paddedBankRounds(relative, offset, vector, elementBytes,
                                    plan.rowStride, plan.paddingElements);
      auto side = priceSharedSide(profile, read, vector * elementBytes,
                                  registers / (vector * plan.repetitions),
                                  llvm::PowerOf2Ceil(rounds), error);
      if (!side) return std::nullopt;
      side->rawBankRounds = rounds;
      // Padding depends on the dynamic row only if a lane or wave bit
      // contributes above the within-row bits of the flattened offset.
      auto dynamicOffset = relative.sublayout({lane, warp}, {offset});
      if (plan.paddingElements && llvm::any_of(dynamicOffset.getBases(), [&](const auto &entry) {
            return llvm::any_of(entry.second, [&](const auto &basis) {
              return basis.front() >= plan.rowStride;
            });
          })) {
        auto price = profile.waveExchange.find("lane_alu");
        if (price == profile.waveExchange.end()) {
          error = "missing layout padding address VALU service";
          return std::nullopt;
        }
        side->paddingAddress = price->second;
      }
      return side;
    };
    plan.write = side(false, s, config.inVec);
    if (!plan.write) return std::nullopt;
    plan.read = side(true, d, config.outVec);
    if (!plan.read) return std::nullopt;
    return plan;
  }
  auto geometry = optimizedLdsExchange(src, dst, storageBits,
      profile.exchangeCapacityDiagnostic, ownershipPointBudget);
  if (!geometry)
    return fail("layout exchange repetition is not register-owned");
  plan.repetitions = geometry->repetitions;
  plan.scratchBytes = geometry->scratchBytes;
  plan.waveSync = geometry->waveSync;
  auto side = [&](bool read, const LdsTransferGeometry &transfer) {
    auto priced = priceSharedSide(profile, read, transfer.laneBytes,
                                  transfer.packetsPerWave, transfer.bankRounds, error);
    if (priced && transfer.phaseGeometry)
      priced->phaseGeometry = *transfer.phaseGeometry;
    return priced;
  };
  plan.write = side(false, geometry->write);
  if (!plan.write) return std::nullopt;
  plan.read = side(true, geometry->read);
  if (!plan.read) return std::nullopt;
  return plan;
}

} // namespace layoutdp::scoring
