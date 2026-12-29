// Prove the lowering and register class of each operation before lookup.
#pragma once

#include "ServiceProfile.h"
#include "../LayoutTuningRegionPricing.h"
#include "../LayoutTuningServiceEvidence.h"
#include "../LayoutTuningInstructionPricing.h"
#include "../LayoutTuningSemanticLocalPricing.h"
#include "TritonHCUGPUTransforms/LayoutTuningTransport.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "../LayoutTuningControlFlowAPI.h"
#include "Analysis/AxisInfoExt.h"
#include "Analysis/MemoryAccess.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "Dialect/TritonHCUGPU/IR/BufferLoadRegisterAlias.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"

namespace layoutdp::scoring {

// A lane-varying loaded i64 and an extended uniform i32 operand keep
// distinct lowering and calibration contracts.
inline bool splatSignedI32Argument(mlir::Value value) {
  auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  auto splat = value.getDefiningOp<mlir::triton::SplatOp>();
  if (!tensor || !tensor.getElementType().isInteger(64) || !splat)
    return false;
  auto extension = splat.getSrc().getDefiningOp<mlir::arith::ExtSIOp>();
  if (!extension || !extension.getIn().getType().isInteger(32))
    return false;
  auto argument = mlir::dyn_cast<mlir::BlockArgument>(extension.getIn());
  return argument && mlir::isa<mlir::triton::FuncOp>(argument.getOwner()->getParentOp());
}

inline std::optional<int64_t> integerSplatValue(mlir::Value value, unsigned bitWidth) {
  auto constant = value.getDefiningOp<mlir::arith::ConstantOp>();
  auto dense = constant ? mlir::dyn_cast<mlir::DenseIntElementsAttr>(constant.getValue())
                        : mlir::DenseIntElementsAttr{};
  if (!dense || !dense.isSplat() || !dense.getElementType().isInteger(bitWidth))
    return std::nullopt;
  return dense.getSplatValue<llvm::APInt>().getSExtValue();
}

inline std::optional<int64_t> integerSplatPowerOfTwo(mlir::Value value, unsigned bitWidth) {
  auto integer = integerSplatValue(value, bitWidth);
  if (integer && *integer > 1 && llvm::isPowerOf2_64(*integer))
    return integer;
  return std::nullopt;
}

inline std::optional<int64_t> scalarPowerOfTwo(mlir::Value value) {
  if (!value.getType().isInteger(32) && !value.getType().isInteger(64))
    return std::nullopt;
  auto constant = value.getDefiningOp<mlir::arith::ConstantOp>();
  auto integer = constant ? mlir::dyn_cast<mlir::IntegerAttr>(constant.getValue())
                          : mlir::IntegerAttr{};
  if (integer && integer.getInt() > 1 && llvm::isPowerOf2_64(integer.getInt()))
    return integer.getInt();
  return std::nullopt;
}

// Keep the exact and range-proved tariffs first. A family tariff applies
// only to an ordinary positive literal (or a dense splat) of matching width.
// Never price an unknown, per-lane divisor as a compile-time constant.
inline std::string literalDivisorClass(mlir::Value rhs) {
  auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(rhs.getType());
  auto type = tensor ? tensor.getElementType() : rhs.getType();
  if (!type.isInteger(32) && !type.isInteger(64))
    return {};
  std::optional<int64_t> literal;
  if (tensor) {
    literal = integerSplatValue(rhs, type.getIntOrFloatBitWidth());
  } else if (auto op = rhs.getDefiningOp<mlir::arith::ConstantOp>()) {
    if (auto attr = mlir::dyn_cast<mlir::IntegerAttr>(op.getValue()))
      literal = attr.getInt();
  }
  if (!literal || *literal <= 1)
    return {};
  return llvm::isPowerOf2_64(*literal) ? "|divisor=positive_pow2" : "|divisor=positive_constant";
}

// Signed division and remainder lowering depend on the divisor.
inline std::string signedArithmeticDivisor(mlir::Value rhs) {
  if (auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(rhs.getType())) {
    if (tensor.getElementType().isInteger(32)) {
      if (auto power = integerSplatPowerOfTwo(rhs, 32))
        return "splat_pow2_" + std::to_string(*power);
      if (auto splat = rhs.getDefiningOp<mlir::triton::SplatOp>()) {
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(splat.getSrc());
        if (argument && mlir::isa<mlir::triton::FuncOp>(argument.getOwner()->getParentOp()))
          return "splat_scalar_i32_arg";
      }
      return "";
    }
    if (!tensor.getElementType().isInteger(64))
      return "";
    if (rhs.getDefiningOp<mlir::triton::LoadOp>())
      return "lane_i64_load";
    return splatSignedI32Argument(rhs) ? "splat_scalar_i32_arg_sext" : "";
  }
  if (auto power = scalarPowerOfTwo(rhs))
    return "scalar_pow2_" + std::to_string(*power);
  if (rhs.getType().isInteger(64)) {
    auto extension = rhs.getDefiningOp<mlir::arith::ExtSIOp>();
    if (extension && extension.getIn().getType().isInteger(32) &&
        !extension.getIn().getDefiningOp<mlir::arith::ConstantOp>())
      return "scalar_i32_sext";
  }
  if (rhs.getType().isInteger(32)) {
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(rhs);
    if (argument && mlir::isa<mlir::triton::FuncOp>(argument.getOwner()->getParentOp()))
      return "scalar_i32_arg";
    if (rhs.getDefiningOp() && !rhs.getDefiningOp<mlir::arith::ConstantOp>())
      return "scalar_i32_runtime";
  }
  return "";
}

constexpr llvm::StringLiteral narrowDivisorSuffix =
    "|divisor=splat_scalar_i32_arg_sext|range=numerator_u32_divisor_positive_i32";
constexpr llvm::StringLiteral narrowQuotientKey =
    "arith.divsi|tensor:i64,tensor:i64->tensor:i64"
    "|divisor=splat_scalar_i32_arg_sext|range=numerator_u32_divisor_positive_i32";
constexpr llvm::StringLiteral narrowRemainderKey =
    "arith.remsi|tensor:i64,tensor:i64->tensor:i64"
    "|divisor=splat_scalar_i32_arg_sext|range=numerator_u32_divisor_positive_i32";
constexpr llvm::StringLiteral narrowDivRemKey =
    "arith.divrem|tensor:i64,tensor:i64->tensor:i64,tensor:i64"
    "|divisor=splat_scalar_i32_arg_sext|range=numerator_u32_divisor_positive_i32";

inline bool usesNarrowSignedDivision(mlir::Operation *op,
                             const llvm::DenseMap<mlir::Operation *, EarlyDivRemBounds> &bounds) {
  auto it = bounds.find(op);
  if (it == bounds.end() || !splatSignedI32Argument(op->getOperand(1)))
    return false;
  const auto &range = it->second;
  return range.numerator.first >= 0 && range.numerator.second <= UINT32_MAX &&
         range.divisor.first > 0 && range.divisor.second <= INT32_MAX;
}

constexpr llvm::StringLiteral scalarGuardKey =
    "scalar.guard.sge_zero_slt_and|scalar:i64,scalar:i64->scalar:i1";
constexpr llvm::StringLiteral scalarSignExtendedSgeKey =
    "arith.cmpi|scalar:i64,scalar:i64->scalar:i1|predicate=sge|operands=scalar_i32_sext";

inline bool isSignExtendedUniformI32(mlir::Value value) {
  auto extension = value.getDefiningOp<mlir::arith::ExtSIOp>();
  if (!value.getType().isInteger(64) || !extension || !extension.getIn().getType().isInteger(32))
    return false;
  auto original = extension.getIn();
  if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(original))
    return argument.getOwner()->isEntryBlock() &&
           mlir::isa<mlir::triton::FuncOp>(argument.getOwner()->getParentOp());
  auto *producer = original.getDefiningOp();
  return mlir::isa<mlir::triton::GetProgramIdOp, mlir::arith::ConstantOp>(producer);
}

inline std::optional<std::array<mlir::Operation *, 2>>
scalarGuardComparisons(mlir::arith::AndIOp op) {
  namespace arith = mlir::arith;
  auto output = op.getResult();
  // A uniform predicate can feed masks in multiple layouts. The two
  // comparisons and their conjunction still execute once before the splats.
  if (!output.getType().isInteger(1) || output.use_empty() ||
      !llvm::all_of(output.getUsers(), [&](mlir::Operation *user) {
        return mlir::isa<mlir::triton::SplatOp>(user) &&
               user->getBlock() == op->getBlock();
      }))
    return std::nullopt;
  auto lower = op.getLhs().getDefiningOp<arith::CmpIOp>();
  auto upper = op.getRhs().getDefiningOp<arith::CmpIOp>();
  if (!lower || !upper || !lower.getResult().hasOneUse() || !upper.getResult().hasOneUse())
    return std::nullopt;
  if (lower.getPredicate() == arith::CmpIPredicate::slt)
    std::swap(lower, upper);
  if (lower.getPredicate() != arith::CmpIPredicate::sge ||
      upper.getPredicate() != arith::CmpIPredicate::slt ||
      lower.getLhs() != upper.getLhs() || !lower.getLhs().getType().isInteger(64))
    return std::nullopt;
  auto constant = lower.getRhs().getDefiningOp<arith::ConstantOp>();
  if (!constant || upper.getRhs().getDefiningOp<arith::ConstantOp>())
    return std::nullopt;
  auto integer = mlir::dyn_cast<mlir::IntegerAttr>(constant.getValue());
  if (!integer || integer.getInt() != 0)
    return std::nullopt;
  return std::array<mlir::Operation *, 2>{lower, upper};
}

inline bool isEntryArgument(mlir::Value value, mlir::Block *block) {
  auto arg = mlir::dyn_cast<mlir::BlockArgument>(value);
  return arg && arg.getOwner() == block && block->isEntryBlock() &&
         mlir::isa<mlir::triton::FuncOp>(block->getParentOp());
}

inline bool isIntegerZero(mlir::Value operand) {
  llvm::APInt value;
  return mlir::matchPattern(operand, mlir::m_ConstantInt(&value)) && value.isZero();
}

// In the witnessed gfx936 suffix these comparisons write SGPR pairs using
// v_cmp_{gt,lt}_i64_e64. Both conjuncts consume two SGPR pairs via s_and_b64.
// Retain the gate's inputs and uses so uniform, folded and branch predicates
// cannot consume these rows merely because their TTGIR types agree.
inline std::optional<std::array<mlir::Operation *, 4>>
maskedIndexRangePredicate(mlir::arith::AndIOp final) {
  using namespace mlir;
  namespace tt = mlir::triton;
  auto *block = final->getBlock();
  if (!final.getType().isInteger(1) || !final.getResult().hasOneUse())
    return std::nullopt;
  auto splat = dyn_cast<tt::SplatOp>(*final.getResult().user_begin());
  if (!splat || !splat.getResult().hasOneUse())
    return std::nullopt;
  auto mask = dyn_cast<arith::AndIOp>(*splat.getResult().user_begin());
  auto maskType = mask ? dyn_cast<RankedTensorType>(mask.getType()) : RankedTensorType{};
  if (!maskType || maskType.getRank() != 1 || maskType.getDimSize(0) != 256)
    return std::nullopt;
  auto laneCheckValue = mask.getLhs() == splat.getResult() ? mask.getRhs() : mask.getLhs();
  auto laneCheck = laneCheckValue.getDefiningOp<arith::CmpIOp>();
  auto laneType = laneCheck ? dyn_cast<RankedTensorType>(laneCheck.getLhs().getType()) : RankedTensorType{};
  if (!laneCheck || laneCheck.getPredicate() != arith::CmpIPredicate::slt ||
      !laneType || !laneType.getElementType().isInteger(32))
    return std::nullopt;
  unsigned loads = 0, stores = 0;
  tt::hcugpu::BufferLoadOp bufferLoad;
  tt::hcugpu::BufferStoreOp bufferStore;
  for (auto *user : mask.getResult().getUsers()) {
    if (auto load = dyn_cast<tt::LoadOp>(user); load && load.getMask() == mask.getResult())
      ++loads;
    else if (auto store = dyn_cast<tt::StoreOp>(user); store && store.getMask() == mask.getResult())
      ++stores;
    else if (auto projected = dyn_cast<tt::hcugpu::BufferLoadOp>(user);
             projected && projected.getMask() == mask.getResult()) {
      ++loads;
      bufferLoad = projected;
    } else if (auto projectedStore = dyn_cast<tt::hcugpu::BufferStoreOp>(user);
               projectedStore && projectedStore.getMask() == mask.getResult()) {
      ++stores;
      bufferStore = projectedStore;
    } else {
      return std::nullopt;
    }
  }
  if (loads != 1 || stores != 1)
    return std::nullopt;
  // The scoring projection can turn the witnessed masked BF16 copy into a
  // buffer pair while preserving the scalar predicates and their consumers.
  if (bufferLoad || bufferStore) {
    if (!bufferLoad || !bufferStore || bufferLoad->getBlock() != block ||
        bufferStore->getBlock() != block || bufferLoad.getOther() ||
        bufferLoad.getStride() || bufferStore.getStride() ||
        bufferLoad.getCache() != tt::CacheModifier::NONE ||
        bufferStore.getCache() != tt::CacheModifier::NONE)
      return std::nullopt;
    auto value = bufferLoad.getResult();
    auto type = dyn_cast<RankedTensorType>(value.getType());
    auto src = bufferLoad.getPtr(), dst = bufferStore.getPtr();
    if (!type || !type.getElementType().isBF16() || !value.hasOneUse() ||
        bufferStore.getValue() != value || src == dst || !isEntryArgument(src, block) ||
        !isEntryArgument(dst, block) || !tt::HCU::hasBufferArgumentRange(src) ||
        !tt::HCU::hasBufferArgumentRange(dst))
      return std::nullopt;
  }

  auto prefix = final.getLhs().getDefiningOp<arith::AndIOp>();
  auto upper = final.getRhs().getDefiningOp<arith::CmpIOp>();
  if (!prefix || !upper || upper.getPredicate() != arith::CmpIPredicate::slt)
    return std::nullopt;
  auto lower = prefix.getRhs().getDefiningOp<arith::CmpIOp>();
  auto hasFlag = prefix.getLhs().getDefiningOp<arith::CmpIOp>();
  if (!lower || !hasFlag || lower.getPredicate() != arith::CmpIPredicate::sge ||
      hasFlag.getPredicate() != arith::CmpIPredicate::ne ||
      lower.getLhs() != upper.getLhs() || !lower.getLhs().getType().isInteger(64) ||
      !hasFlag.getLhs().getType().isInteger(8) || !isIntegerZero(lower.getRhs()) ||
      !isIntegerZero(hasFlag.getRhs()))
    return std::nullopt;
  auto bound = upper.getRhs().getDefiningOp<arith::ExtSIOp>();
  auto index = lower.getLhs().getDefiningOp<tt::LoadOp>();
  auto flag = hasFlag.getLhs().getDefiningOp<tt::LoadOp>();
  if (!bound || !bound.getIn().getType().isInteger(32) ||
      !isEntryArgument(bound.getIn(), block) || !index || index.getMask() ||
      index.getIsVolatile() || !flag || flag.getMask() || flag.getIsVolatile())
    return std::nullopt;
  auto indexPtr = index.getPtr().getDefiningOp<tt::AddPtrOp>();
  auto flagCast = flag.getPtr().getDefiningOp<tt::BitcastOp>();
  auto flagPtr = flagCast ? flagCast.getSrc().getDefiningOp<tt::AddPtrOp>() : tt::AddPtrOp{};
  auto flagType = flagPtr ? dyn_cast<tt::PointerType>(flagPtr.getResult().getType()) : tt::PointerType{};
  if (!indexPtr || !flagPtr || !isEntryArgument(indexPtr.getPtr(), block) ||
      !isEntryArgument(flagPtr.getPtr(), block) || indexPtr.getOffset() != flagPtr.getOffset() ||
      !indexPtr.getOffset().getDefiningOp<tt::GetProgramIdOp>() ||
      !flagType || !flagType.getPointeeType().isInteger(1))
    return std::nullopt;
  std::array<Operation *, 4> members = {lower, upper, prefix, final};
  if (llvm::any_of(members, [&](Operation *op) {
        return op->getBlock() != block || !op->getResult(0).hasOneUse();
      }) || !hasFlag.getResult().hasOneUse())
    return std::nullopt;
  return members;
}

struct CompareSelectBundle {
  mlir::arith::CmpFOp compare;
  mlir::arith::ExtFOp widening;
  llvm::StringRef suffix;
};

inline std::optional<CompareSelectBundle> compareSelectBundle(mlir::arith::SelectOp select) {
  using namespace mlir;
  auto compare = select.getCondition().getDefiningOp<arith::CmpFOp>();
  auto result = dyn_cast<RankedTensorType>(select.getType());
  if (!compare || !result || !compare.getResult().hasOneUse() ||
      select->getBlock() != compare->getBlock())
    return std::nullopt;
  auto compared = dyn_cast<RankedTensorType>(compare.getLhs().getType());
  if (!compared || !compared.getElementType().isF32() ||
      compared.getShape() != result.getShape() ||
      compared.getEncoding() != result.getEncoding())
    return std::nullopt;
  if (result.getElementType().isF32()) {
    switch (compare.getPredicate()) {
    case arith::CmpFPredicate::OGT: return CompareSelectBundle{compare, {}, "|cmpf=ogt"};
    case arith::CmpFPredicate::UNE: return CompareSelectBundle{compare, {}, "|cmpf=une"};
    default: return std::nullopt;
    }
  }
  auto widening = compare.getLhs().getDefiningOp<arith::ExtFOp>();
  if (result.getElementType().isBF16() && compare.getPredicate() == arith::CmpFPredicate::OGT &&
      widening && widening.getResult().hasOneUse() && widening->getBlock() == compare->getBlock() &&
      widening.getIn() == select.getTrueValue())
    return CompareSelectBundle{compare, widening, "|cmpf=ogt+widen_bf16_lhs"};
  return std::nullopt;
}

// These are representation aliases in the supported blocked/slice contract.
// Nontrivial convert_layout and scalar/tensor bit packing are not on this list.
inline bool view(llvm::StringRef op) {
  return op == "arith.constant" || op == "tt.splat" || op == "tt.broadcast" ||
         op == "tt.expand_dims" || op == "tt.trans" || op == "tt.reshape" ||
         op == "tt.bitcast" || op == "ttg.convert_layout";
}
inline bool elementwise(llvm::StringRef op) {
  static const std::set<std::string> names = {
    "arith.addf","arith.subf","arith.mulf","arith.divf","arith.maximumf","arith.minimumf",
    "arith.maxnumf","arith.minnumf","arith.negf","arith.cmpf","arith.select",
    "arith.addi","arith.subi","arith.muli","arith.divsi","arith.divui","arith.remsi","arith.remui",
    "arith.minsi","arith.maxsi",
    "arith.andi","arith.ori","arith.xori","arith.shli","arith.shrsi","arith.shrui","arith.cmpi",
    "arith.extf","arith.truncf","arith.extsi","arith.extui","arith.trunci","arith.sitofp",
    "arith.uitofp","arith.fptosi","arith.fptoui","arith.bitcast","arith.index_cast",
    "math.exp","math.exp2","math.log","math.log2","math.sqrt","math.rsqrt","math.absf","math.fma",
    "math.ceil",
    "tt.addptr","tt.make_range","tt.get_program_id","tt.get_num_programs","tt.fp_to_fp"};
  return names.count(op.str());
}

inline std::optional<unsigned> contiguousI32WaveScan(mlir::triton::ScanOp scan) {
  using namespace mlir;
  if (scan.getNumOperands() != 1 || scan.getNumResults() != 1 ||
      scan.getAxis() != 0 || !scan.getCombineOp().hasOneBlock())
    return std::nullopt;
  auto type = dyn_cast<RankedTensorType>(scan.getOperand(0).getType());
  if (!type || type.getRank() != 1 || !type.hasStaticShape() ||
      !type.getElementType().isInteger(32))
    return std::nullopt;
  auto &body = scan.getCombineOp().front();
  if (body.getNumArguments() != 2 || std::distance(body.begin(), body.end()) != 2)
    return std::nullopt;
  auto add = dyn_cast<arith::AddIOp>(body.front());
  if (!add || add.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
      add.getLhs() != body.getArgument(0) || add.getRhs() != body.getArgument(1) ||
      body.getTerminator()->getNumOperands() != 1 ||
      body.getTerminator()->getOperand(0) != add.getResult())
    return std::nullopt;
  ScanLoweringHelper helper(scan);
  if (!helper.isSupported() || helper.getAxisNumWarpsWithUniqueData() != 1 ||
      helper.getAxisNumElementsPerThread() != 1 || helper.getAxisThreadStride() != 1)
    return std::nullopt;
  unsigned lanes = helper.getAxisNumThreadsPerWarpWithUniqueData();
  if (lanes < 2 || lanes > 64 || type.getDimSize(0) != lanes)
    return std::nullopt;
  return lanes;
}

// HCU flips the physical wave before and after a reverse scan. The
// calibrated service covers that entire path at the matching CTA wave count.
inline std::optional<std::string> reverseI32WaveScanKey(mlir::triton::ScanOp scan,
                                                 unsigned lanes, int64_t waveSize) {
  using namespace mlir;
  namespace ttg = triton::gpu;
  const auto type = cast<RankedTensorType>(scan.getOperand(0).getType());
  const auto encoding = dyn_cast<ttg::BlockedEncodingAttr>(type.getEncoding());
  if (!encoding || waveSize != 64 || encoding.getThreadsPerWarp()[0] != waveSize ||
      ttg::getTotalElemsPerThread(type) != 1 || !llvm::isPowerOf2_32(lanes))
    return std::nullopt;
  return "wave.scan.reverse.arith.addi|i32|lanes=" + std::to_string(lanes) +
         "|stride=1|waves=" + std::to_string(encoding.getWarpsPerCTA()[0]) +
         "|wave_size=" + std::to_string(waveSize);
}

inline std::string ldsOrdinaryStorePriceKey(const Object &access) {
  return "lds.store|i32|waves=" +
      std::to_string(*access.getInteger("lds_store_waves")) + "|active_waves=" +
      std::to_string(*access.getInteger("lds_store_active_waves")) + "|lanes=" +
      std::to_string(*access.getInteger("lds_store_active_lanes"));
}

inline std::string ldsAtomicPriceKey(const Object &access, const Object &packet) {
  return "lds.atomic.add|i32|cta|relaxed|return=" +
         std::to_string(*access.getBoolean("return_value_used") ? 1 : 0) +
         "|waves=" + std::to_string(*access.getInteger("waves")) +
         "|active=" + std::to_string(*packet.getInteger("active_lanes")) +
         "|bins=" + std::to_string(*packet.getInteger("buckets")) +
         "|stride=" + std::to_string(*packet.getInteger("stride_words"));
}

inline std::vector<int64_t> groups(const Object &node, const Rows &values, int64_t warps) {
  std::vector<int64_t> result(warps,0); bool tensor = false;
  auto collect = [&](const Array &ids) {
    for (auto &id : ids) {
      auto &value = *values.at(*id.getAsInteger());
      if (auto *counts=value.getArray("register_groups_per_wave")) {
        tensor=true;
        for (int64_t w=0;w<warps;++w) result[w]=std::max(result[w],*(*counts)[w].getAsInteger());
        continue;
      }
      if (auto *slots = value.getArray("slots")) {
        tensor = true; std::vector<std::set<int64_t>> registers(warps);
        for (auto &slotValue : *slots) {
          auto &slot = *slotValue.getAsObject();
          if (slot.getBoolean("in_bounds").value_or(false))
            registers[*slot.getInteger("warp")].insert(*slot.getInteger("register"));
        }
        for (int64_t w = 0; w < warps; ++w) result[w] = std::max<int64_t>(result[w],registers[w].size());
      }
    }
  };
  // Output representation determines executed width; inputs only determine it
  // for a store/no-result operation. Cast widths remain typed in the price key.
  collect(*node.getArray("outputs")); if (!tensor) collect(*node.getArray("inputs"));
  if (!tensor) std::fill(result.begin(),result.end(),1);
  return result;
}

constexpr llvm::StringLiteral packedBf16AbsWidenKey =
    "math.absf+arith.extf|tensor:bf16->tensor:f32|load=packed_buffer";

struct PackedBf16AbsWiden {
  mlir::Operation *absolute;
  mlir::Operation *load;
  unsigned vectorElements;
  unsigned maskAlignment;
  int64_t baseAlignment;
  int64_t registers;
};

inline std::optional<PackedBf16AbsWiden>
matchPackedBf16AbsWiden(mlir::arith::ExtFOp extend,
                       mlir::triton::HCU::ModuleAxisInfoAnalysis &axes,
                       int64_t warps) {
  namespace tt = mlir::triton;
  namespace ttg = tt::gpu;
  auto input = extend.getIn();
  auto *absolute = input.getDefiningOp();
  auto from = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
  auto to = mlir::dyn_cast<mlir::RankedTensorType>(extend.getType());
  if (!absolute || absolute->getName().getStringRef() != "math.absf" ||
      !input.hasOneUse() || !from || !to || !from.getElementType().isBF16() ||
      !to.getElementType().isF32() || from.getShape() != to.getShape() ||
      from.getEncoding() != to.getEncoding() ||
      !mlir::isa<ttg::BlockedEncodingAttr>(from.getEncoding()))
    return std::nullopt;
  auto load = absolute->getOperand(0).getDefiningOp<tt::hcugpu::BufferLoadOp>();
  if (!load || load.getType() != from || load.getStride() ||
      load.getCache() != tt::CacheModifier::NONE ||
      !tt::HCU::hasBufferArgumentRange(load.getPtr()))
    return std::nullopt;
  // The ordinary lowering keeps the BF16 load packed for both consumers.
  // Match only this direct abs/extend/reduce chain and its separate signed
  // widening, without assuming other F32 consumers use the same instruction.
  if (!extend.getResult().hasOneUse())
    return std::nullopt;
  auto reduce = mlir::dyn_cast<tt::ReduceOp>(*extend.getResult().getUsers().begin());
  auto *combiner = reduce ? reduce.getSingleCombiner() : nullptr;
  auto func = mlir::dyn_cast<tt::FuncOp>(extend->getParentOp());
  if (!func || !func.getBody().hasOneBlock() || !reduce ||
      reduce->getNumOperands() != 1 || !combiner ||
      combiner->getName().getStringRef() != "arith.maxnumf" ||
      load->getBlock() != extend->getBlock() ||
      absolute->getBlock() != extend->getBlock() ||
      reduce->getBlock() != extend->getBlock())
    return std::nullopt;
  auto users = load.getResult().getUsers();
  if (std::distance(users.begin(), users.end()) != 2 ||
      !llvm::any_of(users, [&](mlir::Operation *user) {
        auto other = mlir::dyn_cast<mlir::arith::ExtFOp>(user);
        return other && other.getType() == to &&
               other->getBlock() == extend->getBlock();
      }))
    return std::nullopt;
  if (mlir::Value fallback = load.getOther()) {
    auto constant = fallback.getDefiningOp<mlir::arith::ConstantOp>();
    auto dense = constant ? mlir::dyn_cast<mlir::DenseFPElementsAttr>(constant.getValue())
                          : mlir::DenseFPElementsAttr{};
    if (!dense || !dense.isSplat() || !dense.getSplatValue<llvm::APFloat>().isPosZero())
      return std::nullopt;
  }

  auto layout = ttg::toLinearLayout(from);
  auto dim = [&](llvm::StringRef name) {
    return mlir::StringAttr::get(extend.getContext(), name);
  };
  auto free = layout.getFreeVariableMasks();
  if (layout.getInDimSize(dim("lane")) != 64 ||
      layout.getInDimSize(dim("warp")) != warps ||
      layout.getInDimSize(dim("block")) != 1 ||
      llvm::any_of(free, [](const auto &entry) { return entry.second != 0; }))
    return std::nullopt;
  auto mask = load.getMask();
  if (mask && mask.getDefiningOp<mlir::arith::ConstantOp>()) {
    auto constant = mask.getDefiningOp<mlir::arith::ConstantOp>();
    auto dense = mlir::dyn_cast<mlir::DenseIntElementsAttr>(constant.getValue());
    if (!dense || !dense.isSplat() || !dense.getSplatValue<llvm::APInt>().isOne())
      return std::nullopt;
  }
  auto *base = axes.getAxisInfo(load.getPtr());
  if (!base || base->getDivisibility().empty() ||
      !axes.getAxisInfo(load.getOffsets()) || (mask && !axes.getAxisInfo(mask)))
    return std::nullopt;
  auto alignment = base->getDivisibility(0);
  if (alignment < 4 || alignment % 4)
    return std::nullopt;
  // This is the same contiguity, base-alignment and mask cap used by
  // BufferLoadOpConversion. An odd element offset or mixed half-word mask
  // cannot use the independently measured pair of DWORD/WORD_1 operations.
  auto vector = tt::HCU::getBufferMemoryVectorSize(load.getPtr(), load.getOffsets(), axes);
  auto maskAlignment = mask ? axes.getMaskAlignment(mask) : vector;
  vector = std::min(vector, maskAlignment);
  auto registers = layout.getInDimSize(dim("register"));
  if (vector < 2 || !llvm::isPowerOf2_32(vector) || registers % vector)
    return std::nullopt;
  return PackedBf16AbsWiden{absolute, load, vector, maskAlignment, alignment, registers};
}

inline mlir::RankedTensorType localPointwiseTensor(mlir::Operation &op, bool localServices = false) {
  auto name = op.getName().getStringRef();
  if (op.getNumResults() != 1 || (!elementwise(name) &&
      !(localServices && (name == "arith.minui" || name == "math.floor" || name == "math.trunc"))))
    return {};
  auto result = mlir::dyn_cast<mlir::RankedTensorType>(op.getResult(0).getType());
  if (!result || !llvm::all_of(op.getOperandTypes(), [&](mlir::Type type) {
        auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(type);
        return tensor && tensor.getShape() == result.getShape() &&
               tensor.getEncoding() == result.getEncoding();
      }))
    return {};
  return result;
}

// Conservative register-class predicates for the local service estimator.
// Uniform source-level scalars obtained by loading memory need not be SALU
// values. Require an ordinary integer/pointer computation rooted in entry ABI
// values before transferring a scalar integer price.
inline bool localScalarALUValue(mlir::Value value, unsigned depth = 0) {
  using namespace mlir;
  if (depth > 12 || (!value.getType().isIntOrIndex() &&
                    !isa<triton::PointerType>(value.getType())))
    return false;
  if (auto argument = dyn_cast<BlockArgument>(value))
    return isa<triton::FuncOp>(argument.getOwner()->getParentOp());
  auto *op = value.getDefiningOp();
  if (!op)
    return false;
  if (isa<arith::ConstantOp, triton::GetProgramIdOp, triton::GetNumProgramsOp>(op))
    return true;
  if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::ExtSIOp,
           arith::ExtUIOp, arith::TruncIOp, arith::AndIOp, arith::OrIOp,
           arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp, arith::ShRSIOp,
           arith::CmpIOp, arith::SelectOp, triton::AddPtrOp>(op))
    return false;
  return llvm::all_of(op->getOperands(), [&](Value input) {
    return localScalarALUValue(input, depth + 1);
  });
}

// The scalar pointer price is transferred only across GEP element widths.
// Runtime loads, block/loop-carried values, arbitrary scalar-producing regions,
// and expensive/unproved arithmetic cannot establish a SALU index.
inline bool localEntryABIValue(mlir::Value value) {
  using namespace mlir;
  if (auto argument = dyn_cast<BlockArgument>(value)) {
    auto function = dyn_cast<triton::FuncOp>(argument.getOwner()->getParentOp());
    return function && argument.getOwner() == &function.getBody().front();
  }
  return false;
}
inline bool localScalarPointerIndex(mlir::Value value, unsigned depth = 0,
                                    bool allowConstantLoopIndex = false) {
  using namespace mlir;
  if (depth > 12 || (!value.getType().isInteger(32) && !value.getType().isInteger(64)))
    return false;
  if (localEntryABIValue(value)) return true;
  if (allowConstantLoopIndex) {
    // Only the induction variable of a statically bounded ascending for is
    // uniform by construction. Iterated values are independent SSA inputs.
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      auto loop = dyn_cast<scf::ForOp>(argument.getOwner()->getParentOp());
      if (!loop || loop.getInductionVar() != value)
        return false;
      llvm::APInt lower, upper, step;
      return matchPattern(loop.getLowerBound(), m_ConstantInt(&lower)) &&
             matchPattern(loop.getUpperBound(), m_ConstantInt(&upper)) &&
             matchPattern(loop.getStep(), m_ConstantInt(&step)) &&
             lower.slt(upper) && step.isStrictlyPositive();
    }
  }
  auto *op = value.getDefiningOp();
  if (!op) return false;
  if (isa<arith::ConstantOp, triton::GetProgramIdOp, triton::GetNumProgramsOp>(op))
    return true;
  if (isa<arith::MulIOp>(op)) {
    if (!llvm::any_of(op->getOperands(), [](Value v) {
          return isa_and_nonnull<arith::ConstantOp>(v.getDefiningOp());
        }))
      return false;
  } else if (!isa<arith::AddIOp, arith::SubIOp, arith::ExtSIOp,
                      arith::ExtUIOp, arith::TruncIOp>(op)) {
    return false;
  }
  return llvm::all_of(op->getOperands(), [&](Value input) {
    return localScalarPointerIndex(input, depth + 1, allowConstantLoopIndex);
  });
}

// In the byte-addressed global ABI the i1 pointer anchor advances by
// one byte. Its signed i32 extension and carry chain also implement a
// byte-sized integer or floating pointee. The reference covers the whole
// pointer addition and must never be multiplied by its two result words.
inline std::optional<semantic_local::Rule>
bytePointerAddition(mlir::Operation *op, int64_t waves) {
  using namespace mlir;
  auto add = dyn_cast<triton::AddPtrOp>(op);
  if (!add || !semantic_local::supportedWaves(waves))
    return std::nullopt;
  auto ptr = dyn_cast<triton::PointerType>(add.getType());
  if (!ptr || ptr.getAddressSpace() != 1 || add.getPtr().getType() != ptr ||
      !ptr.getPointeeType().isIntOrFloat() ||
      ptr.getPointeeType().getIntOrFloatBitWidth() != 8 ||
      !add.getOffset().getType().isInteger(32) || !localEntryABIValue(add.getPtr()) ||
      !localScalarPointerIndex(add.getOffset(), 0, true))
    return std::nullopt;
  return semantic_local::Rule{
      "tt.addptr|scalar:!tt.ptr<i1>,scalar:i32->scalar:!tt.ptr<i1>",
      "scalar_alu", "uniform byte GEP with signed i32 index and scalar carry", 1, 1};
}

inline bool localPredicateMask(mlir::Value value, unsigned depth = 0) {
  using namespace mlir;
  if (depth > 12 || !getElementTypeOrSelf(value.getType()).isInteger(1))
    return false;
  auto *op = value.getDefiningOp();
  if (!op)
    return false;
  if (isa<arith::CmpIOp, arith::CmpFOp>(op))
    return true;
  if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
    if (auto dense = dyn_cast<DenseIntElementsAttr>(constant.getValue()))
      return dense.isSplat();
    return isa<IntegerAttr>(constant.getValue());
  }
  if (!isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op))
    return false;
  return llvm::all_of(op->getOperands(), [&](Value input) {
    return localPredicateMask(input, depth + 1);
  });
}

inline bool localScalarVectorSource(mlir::Value value) {
  auto *op = value.getDefiningOp();
  // A scalar reduction result of an ordinary tensor in this event model is
  // carried in a physical wave register. Direct scalar loads have separate
  // exact tariffs. Unknown ABI/region result register classes are excluded.
  if (!op || mlir::isa<mlir::RankedTensorType>(value.getType()))
    return false;
  if (mlir::isa<mlir::arith::TruncFOp>(op))
    return true;
  if (auto load = mlir::dyn_cast<mlir::triton::LoadOp>(op))
    return !load.getMask() && !load.getIsVolatile();
  auto reduce = mlir::dyn_cast<mlir::triton::ReduceOp>(op);
  return reduce && reduce.getNumResults() == 1;
}

inline semantic_local::Context localSemanticContext(mlir::Operation *op, int64_t warps) {
  using namespace mlir;
  semantic_local::Context ctx;
  if (!op || op->getNumRegions() || op->getNumResults() != 1 ||
      !isMemoryEffectFree(op))
    return ctx;
  ctx.waves = warps;
  auto tensor = localPointwiseTensor(*op, /*localServices=*/true);
  ctx.localTensor = tensor && hasEarlyDistributedOwnership(tensor);
  ctx.scalarALUOperands = llvm::all_of(op->getOperands(), [](Value input) {
    return localScalarALUValue(input);
  });
  ctx.predicateOperands = llvm::all_of(op->getOperands(), [](Value input) {
    return localPredicateMask(input);
  });
  if (op->getNumOperands() == 1)
    ctx.scalarVectorSource = localScalarVectorSource(op->getOperand(0));
  if (auto addptr = dyn_cast<triton::AddPtrOp>(op)) {
    auto pointer = dyn_cast<triton::PointerType>(addptr.getType());
    ctx.scalarPointerAdd = pointer && pointer.getAddressSpace() == 1 &&
        (pointer.getPointeeType().isInteger(32) || pointer.getPointeeType().isInteger(64)) &&
        addptr.getPtr().getType() == pointer && localEntryABIValue(addptr.getPtr()) &&
        addptr.getOffset().getType().isInteger(64) &&
        localScalarPointerIndex(addptr.getOffset());
  }
  if (auto select = dyn_cast<arith::SelectOp>(op)) {
    auto pointer = dyn_cast<triton::PointerType>(select.getType());
    ctx.scalarPointerSelect = pointer && pointer.getAddressSpace() == 1 &&
        select.getCondition().getType().isInteger(1) &&
        localScalarALUValue(select.getCondition()) &&
        localScalarALUValue(select.getTrueValue()) &&
        localScalarALUValue(select.getFalseValue());
  }
  return ctx;
}

// Propagate store demand only through same-shape, same-encoding pointwise SSA.
// Outside this subset the consumer may span wave boundaries or have effects.
// This describes a possible predicated execution of pure work. Physical
// ownership, load replicas, store predicates and barriers are unchanged.
inline llvm::DenseMap<unsigned, uint64_t> storeConsumerMasks(
    mlir::Block &body, const llvm::DenseMap<mlir::Operation *, unsigned> &operationIDs,
    const Rows &accesses, unsigned warps) {
  uint64_t all = llvm::maskTrailingOnes<uint64_t>(warps);
  llvm::DenseMap<mlir::Value, uint64_t> demand;
  llvm::DenseMap<unsigned, uint64_t> masks;
  for (auto &op : llvm::reverse(body)) {
    uint64_t needed = all;
    if (auto store = mlir::dyn_cast<mlir::triton::StoreOp>(op)) {
      auto access = accesses.find(operationIDs.lookup(&op));
      if (access != accesses.end() &&
          access->second->getBoolean("available").value_or(false)) {
        if (auto *batches = access->second->getArray("batches")) {
          needed = 0;
          for (const auto &entry : *batches)
            needed |= uint64_t{1} << *entry.getAsObject()->getInteger("warp");
        }
      }
      demand[store.getValue()] |= needed;
      demand[store.getPtr()] |= all;
      if (auto mask = store.getMask())
        demand[mask] |= all;
      continue;
    }
    if (localPointwiseTensor(op)) {
      needed = demand.lookup(op.getResult(0));
      masks[operationIDs.lookup(&op)] = needed;
    }
    for (auto operand : op.getOperands())
      demand[operand] |= needed;
  }
  return masks;
}

} // namespace layoutdp::scoring
