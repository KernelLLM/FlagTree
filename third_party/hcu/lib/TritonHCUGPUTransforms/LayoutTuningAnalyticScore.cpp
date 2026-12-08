#include "TritonHCUGPUTransforms/LayoutTuningAnalyticScore.h"
#include "TritonHCUGPUTransforms/LayoutTuningServiceDemand.h"
#include "TritonHCUGPUTransforms/LayoutTuningWaveExposure.h"
#include "TritonHCUGPUTransforms/LayoutTuningReadyWindow.h"
#include "TritonHCUGPUTransforms/LayoutTuningMmacWindow.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticProfile.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.h"
#include "Analysis/AxisInfoExt.h"
#include "Analysis/HCUGPUAllocation.h"
#include "Analysis/MemoryAccess.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "Dialect/TritonHCUGPU/IR/BufferLoadRegisterAlias.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Verifier.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/Sys/GetEnv.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <tuple>
#include <vector>

namespace layoutdp {
namespace {
using Object = llvm::json::Object;
using Array = llvm::json::Array;
using IDs = std::set<int64_t>;
using Rows = std::map<int64_t,const Object *>;

struct CTATaskTemplate {
  unsigned begin;
  unsigned end;
  std::vector<unsigned> resources;
};

// Canonicalize just resource labels and the absolute task numbering. The
// ordered key preserves durations, channels, both kinds of dependency, and all
// repeated uses of the same resource. Each invocation retains its real IDs.
std::optional<std::vector<uint64_t>> ctaTaskKey(
    const EarlyServiceGraph &graph, unsigned begin, std::vector<unsigned> &resources) {
  std::vector<uint64_t> key;
  llvm::DenseMap<unsigned, unsigned> localResources;
  auto appendResource = [&](unsigned id) {
    auto [entry, added] = localResources.try_emplace(id, resources.size());
    if (added)
      resources.push_back(id);
    key.push_back(entry->second);
    key.push_back(graph.resources[id].channels);
  };
  auto appendEdges = [&](llvm::ArrayRef<unsigned> edges, unsigned index) {
    key.push_back(edges.size());
    for (auto edge : edges) {
      if (edge < begin || edge >= index)
        return false;
      key.push_back(edge - begin);
    }
    return true;
  };
  for (unsigned index = begin; index < graph.tasks.size(); ++index) {
    const auto &task = graph.tasks[index];
    key.push_back(llvm::bit_cast<uint64_t>(task.latency));
    key.push_back(llvm::bit_cast<uint64_t>(task.issueReleaseDelay));
    if (!appendEdges(task.dependencies, index) || !appendEdges(task.issueDependencies, index))
      return std::nullopt;
    key.push_back(task.requests.size());
    for (const auto &request : task.requests) {
      appendResource(request.resource);
      key.push_back(llvm::bit_cast<uint64_t>(request.duration));
    }
    key.push_back(task.holds.size());
    for (auto hold : task.holds)
      appendResource(hold);
  }
  return key;
}

// The optional matrix diagnostic still consumes the public expansion report.
std::vector<EarlyExecutionInstance> readScoreInstances(const Array &tasks) {
  std::vector<EarlyExecutionInstance> instances;
  instances.reserve(tasks.size());
  for (const auto &value : tasks) {
    const auto &row = *value.getAsObject();
    EarlyExecutionInstance instance{
        *row.getInteger("operation"), *row.getString("semantic"),
        *row.getInteger("scene_index"), row.getString("memory_effect") == "none",
        !row.getArray("iteration_path")->empty(), {}};
    for (const auto &dependency : *row.getArray("dependencies"))
      instance.dependencies.push_back(*dependency.getAsInteger());
    instances.push_back(std::move(instance));
  }
  return instances;
}

std::string encode(const llvm::json::Value &value) {
  std::string result; llvm::raw_string_ostream out(result); out << value; out.flush(); return result;
}
std::string digest(llvm::StringRef value) {
  llvm::SHA256 hash; hash.update(value); return llvm::toHex(hash.final(),true);
}
bool fields(const Object *row, std::initializer_list<llvm::StringRef> keys,
            std::initializer_list<llvm::StringRef> optional = {}) {
  if (!row) return false;
  size_t size = keys.size();
  for (auto key : optional) size += bool(row->get(key));
  if (row->size() != size) return false;
  for (auto key : keys) if (!row->get(key)) return false;
  return true;
}
Array indices(const IDs &values) { Array result; for (auto value : values) result.push_back(value); return result; }
std::string typeKey(const Object &value) {
  return (value.getArray("shape") ? "tensor:" : "scalar:") +
      value.getString("element_type").value_or(value.getString("type").value_or("")).str();
}
std::string serviceKey(const Object &node, const Rows &values) {
  std::string result = node.getString("operation")->str() + "|";
  bool first = true;
  for (auto &v : *node.getArray("inputs")) {
    if (!first) result += ","; first = false; result += typeKey(*values.at(*v.getAsInteger()));
  }
  result += "->"; first = true;
  for (auto &v : *node.getArray("outputs")) {
    if (!first) result += ","; first = false; result += typeKey(*values.at(*v.getAsInteger()));
  }
  return result;
}

// A lane-varying loaded i64 and an extended uniform i32 operand keep
// distinct lowering and calibration contracts.
bool splatSignedI32Argument(mlir::Value value) {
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

std::optional<int64_t> integerSplatValue(mlir::Value value, unsigned bitWidth) {
  auto constant = value.getDefiningOp<mlir::arith::ConstantOp>();
  auto dense = constant ? mlir::dyn_cast<mlir::DenseIntElementsAttr>(constant.getValue())
                        : mlir::DenseIntElementsAttr{};
  if (!dense || !dense.isSplat() || !dense.getElementType().isInteger(bitWidth))
    return std::nullopt;
  return dense.getSplatValue<llvm::APInt>().getSExtValue();
}

std::optional<int64_t> integerSplatPowerOfTwo(mlir::Value value, unsigned bitWidth) {
  auto integer = integerSplatValue(value, bitWidth);
  if (integer && *integer > 1 && llvm::isPowerOf2_64(*integer))
    return integer;
  return std::nullopt;
}

std::optional<int64_t> scalarPowerOfTwo(mlir::Value value) {
  if (!value.getType().isInteger(32) && !value.getType().isInteger(64))
    return std::nullopt;
  auto constant = value.getDefiningOp<mlir::arith::ConstantOp>();
  auto integer = constant ? mlir::dyn_cast<mlir::IntegerAttr>(constant.getValue())
                          : mlir::IntegerAttr{};
  if (integer && integer.getInt() > 1 && llvm::isPowerOf2_64(integer.getInt()))
    return integer.getInt();
  return std::nullopt;
}

// Signed division and remainder lowering depend on the divisor.
std::string signedArithmeticDivisor(mlir::Value rhs) {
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

bool usesNarrowSignedDivision(mlir::Operation *op,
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

bool isSignExtendedUniformI32(mlir::Value value) {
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

std::optional<std::array<mlir::Operation *, 2>>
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

bool isEntryArgument(mlir::Value value, mlir::Block *block) {
  auto arg = mlir::dyn_cast<mlir::BlockArgument>(value);
  return arg && arg.getOwner() == block && block->isEntryBlock() &&
         mlir::isa<mlir::triton::FuncOp>(block->getParentOp());
}

bool isIntegerZero(mlir::Value operand) {
  llvm::APInt value;
  return mlir::matchPattern(operand, mlir::m_ConstantInt(&value)) && value.isZero();
}

// In the witnessed gfx936 suffix these comparisons write SGPR pairs using
// v_cmp_{gt,lt}_i64_e64. Both conjuncts consume two SGPR pairs via s_and_b64.
// Retain the gate's inputs and uses so uniform, folded and branch predicates
// cannot consume these rows merely because their TTGIR types agree.
std::optional<std::array<mlir::Operation *, 4>>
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

std::optional<CompareSelectBundle> compareSelectBundle(mlir::arith::SelectOp select) {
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

struct Price { double latency, rate; std::string pipeline; };
struct MemoryPrice {
  double issueInterval;
  double completionAnchor;
  std::vector<double> issuePrefix;

  double lastIssue(int64_t count) const {
    auto measuredCount = std::min<int64_t>(count, issuePrefix.size());
    return issuePrefix[measuredCount - 1] +
           (count - measuredCount) * issueInterval;
  }
};
using MemoryPrices = std::map<std::pair<bool, int64_t>, MemoryPrice>;
struct ExchangePrice { double issue, completion; };
using BufferPrices = std::map<std::tuple<bool, int64_t, int64_t>, ExchangePrice>;

std::optional<ExchangePrice> composeIsolatedBufferBatches(
    const BufferPrices &prices, bool store, int64_t width, int64_t batches) {
  if (batches <= 0)
    return std::nullopt;
  ExchangePrice result{0., 0.};
  // The existing isolated Wave64 probe measures powers of two through 32.
  // Cover the actual packet count with these measured pieces. Model their
  // issue windows in sequence and allow their return tails to overlap.
  for (int64_t chunk = 32; chunk; chunk /= 2) {
    if (chunk > batches)
      continue;
    auto found = prices.find({store, width, chunk});
    if (found == prices.end())
      continue;
    const auto &price = found->second;
    auto copies = batches / chunk;
    result.completion = std::max(result.completion,
        result.issue + (copies - 1) * price.issue + price.completion);
    result.issue += copies * price.issue;
    batches %= chunk;
  }
  if (batches)
    return std::nullopt;
  return result;
}

// Store, lane bytes, packets per wave, waves per CTA, active CTAs per CU,
// Lane predicate, placement, stripe width, wave role, byte bases and origin
// within a 16-byte segment for a separable address basis, then a proved static
// column prefix (zero for a full tile or an unconditioned operation).
using BufferConcurrencyKey =
    std::tuple<bool, int64_t, int64_t, int64_t, int64_t, std::string, std::string,
               int64_t, std::string, std::vector<int64_t>, int64_t, int64_t>;
struct ResidentBufferInterpolation {
  ExchangePrice price, lower, upper;
  int64_t lowerCTAs, upperCTAs, waveBatches = 0;
};

std::optional<ResidentBufferInterpolation> interpolateBufferResidency(
    const std::map<BufferConcurrencyKey, ExchangePrice> &prices,
    BufferConcurrencyKey key, int64_t maxResident) {
  const auto target = std::get<4>(key);
  if (target <= 1 || target >= maxResident || std::get<5>(key) != "full" ||
      std::get<6>(key) != "address-basis" || std::get<7>(key) != 1 ||
      std::get<8>(key) != "all" || std::get<9>(key).empty() || std::get<11>(key) != 0)
    return std::nullopt;
  // Vary only the number of resident CTAs. The lane, wave, and packet
  // bases and the origin within a segment stay part of the key.
  auto find = [&](int64_t residents) {
    std::get<4>(key) = residents;
    return prices.find(key);
  };
  auto lower = prices.end(), upper = prices.end();
  for (auto residents = target - 1; residents >= 1 && lower == prices.end(); --residents)
    lower = find(residents);
  for (auto residents = target + 1; residents <= maxResident && upper == prices.end(); ++residents)
    upper = find(residents);
  if (lower == prices.end() || upper == prices.end())
    return std::nullopt;
  auto lowerCTAs = std::get<4>(lower->first), upperCTAs = std::get<4>(upper->first);
  double fraction = double(target - lowerCTAs) / (upperCTAs - lowerCTAs);
  auto low = lower->second, high = upper->second;
  return ResidentBufferInterpolation{
      {low.issue + fraction * (high.issue - low.issue),
       low.completion + fraction * (high.completion - low.completion)},
      low, high, lowerCTAs, upperCTAs};
}
using CompactBufferKey = std::tuple<bool, int64_t, int64_t, std::vector<uint64_t>,
                                    std::vector<int64_t>, int64_t>;

unsigned canonicalStoreWaveMask(llvm::ArrayRef<int64_t> basis, int64_t waves) {
  unsigned mask = 0;
  for (unsigned bit = 0, bits = llvm::Log2_64(waves); bit < bits; ++bit)
    if (basis[6 + bit] == 0)
      mask |= 1u << bit;
  return mask;
}

llvm::StringRef bufferWaveRole(llvm::StringRef pattern, int64_t wave, int64_t waves,
                              unsigned canonicalWaveMask = 0) {
  if (pattern == "canonical-store" && canonicalWaveMask)
    return wave & canonicalWaveMask ? "masked" : "owner";
  if (pattern == "alternate-waves" || pattern == "alternate-half-waves")
    return wave % 2 ? "odd" : "even";
  if (pattern == "last-packet-tail")
    return wave == waves - 1 ? "tail" : "head";
  return "all";
}
using SharedExchangeKey = std::tuple<bool, int64_t, int64_t>; // read, lane bytes, bank rounds
using SharedBatchKey = std::tuple<bool, int64_t, int64_t, int64_t>;
struct SharedBatchAnchor {
  double onePacketNs, fourPacketsNs;
  int64_t maxPackets;
};
struct SharedBatchSlope {
  double bankWorkNs, issueFloorNs;
};
struct MmacConsumerPrice {
  double packWordNs, matrixNs;
};
struct LdsCreditProfile {
  int64_t credits;
  double readIssueNs;
  std::map<int64_t, double> returnTailNs;
};
struct BufferReadWindowPrices {
  std::string source;
  bool drain;
  bool requireScalarContract;
  // Grid CTAs, waves, packets per wave, adjacent words per segment, unique waves.
  std::map<std::array<int64_t, 5>, ExchangePrice> endpoints;
};
struct LoopBufferAddressCapacity {
  std::string source;
  int64_t encodedVaddrValues;
};
struct GroupedPredicateReadPrices {
  BufferPredicateActivity activity;
  std::string source;
  // Lane bytes, waves per CTA, active CTAs per CU.
  std::map<std::array<int64_t, 3>, std::vector<ExchangePrice>> endpoints;
};
struct ScalarBF16MaskPrice {
  double dispatch;
  ExchangePrice load;
};
struct ScalarBF16MaskPrices {
  std::string source;
  bool assumeActive;
  // Waves per CTA and the resident CTA window per CU.
  std::map<std::pair<int64_t, int64_t>, ScalarBF16MaskPrice> endpoints;
};
struct PrivateBufferRevisitPrices {
  // Grid CTAs, waves per CTA, bytes per lane, and private bytes per phase.
  using Key = std::tuple<int64_t, int64_t, int64_t, int64_t>;
  std::map<Key, double> savedDeviceFraction;
  std::string source;
};
struct CTATurnoverPrice {
  double nsPerGridCTA;
  int64_t minimumGridCTAs, maximumGridCTAs;
  std::string source;
};
// Direction, lane width, waves, packets, resident CTAs, physical byte offsets.
using StaticBufferKey = std::tuple<bool, int64_t, int64_t, int64_t, int64_t,
                                   std::vector<int64_t>>;
struct Profile {
  EarlyHardwareProfile hardware;
  std::string sha;
  std::map<std::string,Price> prices;
  bool containsAssumptions = false;
  int64_t partitionsPerCU = 1;
  std::set<std::string> partitionedPipelines;
  std::optional<CTATurnoverPrice> ctaTurnover;
  MemoryPrices memoryPrices;
  BufferPrices bufferMemoryPrices;
  std::map<BufferConcurrencyKey, ExchangePrice> bufferConcurrencyPrices;
  std::string bufferWindowPolicy = "round-robin";
  std::map<CompactBufferKey, std::vector<ExchangePrice>> compactBufferPrices;
  std::map<StaticBufferKey, std::vector<ExchangePrice>> staticBufferPrices;
  bool hasBufferAddressBasis = false;
  bool hasCanonicalStorePrices = false;
  bool serviceDemand = false;
  bool waveExposure = false;
  bool readyWindow = false;
  std::optional<EarlyMmacWindowProfile> structuralMmacWindows;
  bool fallbackToIsolatedBufferWave = false;
  bool interpolateResidentBufferCTAs = false;
  bool foldRegisterAliases = false;
  std::optional<BufferRowActivity> bufferRowActivity;
  std::optional<GroupedPredicateReadPrices> groupedPredicateReads;
  std::optional<BufferReadWindowPrices> bufferReadWindows;
  std::string bufferConcurrencySource;
  std::map<std::pair<bool, int64_t>, double> sharedGlobalMemory;
  std::string sharedGlobalMemorySource;
  // Lane bytes and packets per stripe. A stripe of one is a dense packet.
  std::map<std::pair<int64_t, int64_t>, double> sharedBufferRead;
  std::string sharedBufferReadSource;
  std::optional<LoopBufferAddressCapacity> loopBufferAddressCapacity;
  bool sharedReadWrite = false;
  std::map<std::string, double> scalarMemory;
  std::string scalarMemorySource;
  std::optional<ScalarBF16MaskPrices> scalarBF16Mask;
  std::string symbolicLoadSource;
  bool symbolicSameTranslation = false;
  UniformLoadGuard uniformLoadGuard = UniformLoadGuard::Unknown;
  std::optional<bool> scalarLoadNonnegative;
  struct ScalarBranchMixture {
    int64_t nonnegativeCTAs;
    bool spread;
  };
  std::optional<ScalarBranchMixture> scalarBranchMixture;
  bool validUniformBufferTranslation = false;
  bool idealIndirectBufferData = false;
  bool omitIndirectBufferDeviceService = false;
  enum class InvariantGridDeviceAccounting { Regular, Omit, Once };
  InvariantGridDeviceAccounting invariantGridDeviceAccounting = InvariantGridDeviceAccounting::Regular;
  std::optional<PrivateBufferRevisitPrices> privateBufferRevisit;
  std::map<BufferConcurrencyKey, ExchangePrice> indirectBufferPrices;
  std::string indirectBufferSource;
  double replicaReadBandwidth = 0.;
  bool retainWaveReadSegments = false;
  unsigned requestsPerWave = 0;
  std::string queueSource;
  std::string registerDependencySource;
  bool bufferBatchProgress = false;
  std::string waveIssueOrderSource;
  bool loopLocalWaveIssueOrder = false;
  std::optional<unsigned> loopBufferIssueLookahead;
  bool registerReductionInputs = false;
  std::map<SharedExchangeKey, ExchangePrice> sharedExchange;
  std::map<std::string, ExchangePrice> waveExchange;
  std::string exchangeSource;
  std::array<SharedBatchSlope, 2> synchronousBatchSlopes{};
  std::map<SharedBatchKey, SharedBatchAnchor> synchronousBatchAnchors;
  std::map<int64_t, MmacConsumerPrice> i8MmacConsumers;
  double narrowLdsSharedIssueNs = 0.;
  std::optional<LdsCreditProfile> narrowLdsCredits;
  std::string rowReductionSource;
  bool crossWaveRows = false;
  bool scanDecomposition = false;
  bool scratchReuseBarriers = false;
  bool storeConsumerWaves = false;
  bool repeatedGrid = false;
  bool compactForwardingTasks = false;
  bool periodicMemoryGeometry = false;
  bool readyResourceOrder = false;
  bool refineGlobalMemoryOrder = false;
  bool bufferStoreDrain = false;
  bool version3 = false;
};

bool readPrivateBufferRevisitPrices(const Object *doc, Profile &profile) {
  if (!fields(doc, {"source", "cases"}) || doc->getString("source").value_or("").empty())
    return false;
  auto *cases = doc->getArray("cases");
  if (!cases || cases->empty())
    return false;
  PrivateBufferRevisitPrices prices;
  prices.source = doc->getString("source")->str();
  for (const auto &entry : *cases) {
    auto *row = entry.getAsObject();
    if (!fields(row, {"grid_ctas", "warps", "lane_bytes", "private_bytes", "saved_device_fraction"}))
      return false;
    auto grid = row->getInteger("grid_ctas"), waves = row->getInteger("warps");
    auto width = row->getInteger("lane_bytes"), bytes = row->getInteger("private_bytes");
    auto saved = row->getNumber("saved_device_fraction");
    if (!grid || *grid <= 0 || !waves || *waves <= 0 || !width || *width <= 0 ||
        !bytes || *bytes <= 0 || !saved || !std::isfinite(*saved) || *saved < 0. || *saved > 1.)
      return false;
    if (!prices.savedDeviceFraction.emplace(PrivateBufferRevisitPrices::Key{*grid, *waves, *width, *bytes},
                                            *saved).second)
      return false;
  }
  profile.privateBufferRevisit = std::move(prices);
  profile.containsAssumptions = true;
  return true;
}

struct PrivateRevisitRead {
  EarlyAffineBufferRead address;
  mlir::Block *block;
  unsigned phase;
};

bool disjointCTATranslations(const std::array<int64_t, 3> &byteStride,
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

llvm::DenseMap<unsigned, double> provePrivateBufferRevisits(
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

bool readSharedBatchPrices(const Object *doc, Profile &p) {
  if (!fields(doc, {"source", "model", "parameters", "anchors"}) ||
      doc->getString("source").value_or("").empty() ||
      doc->getString("model") != "bank_work_with_batch_startup")
    return false;
  const auto *parameters = doc->getObject("parameters");
  const auto *anchors = doc->getArray("anchors");
  if (!fields(parameters, {"read", "write"}) || !anchors || anchors->empty() ||
      anchors->size() > 200)
    return false;
  auto positive = [](std::optional<double> value) {
    return value && std::isfinite(*value) && *value > 0.;
  };
  for (bool read : {false, true}) {
    const auto *row = parameters->getObject(read ? "read" : "write");
    if (!fields(row, {"ns_per_bank_work", "issue_floor_ns"}))
      return false;
    auto bank = row->getNumber("ns_per_bank_work");
    auto issue = row->getNumber("issue_floor_ns");
    if (!positive(bank) || !positive(issue))
      return false;
    p.synchronousBatchSlopes[read] = {*bank, *issue};
  }
  for (const auto &entry : *anchors) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"direction", "waves", "lane_bytes", "bank_rounds",
                      "one_packet_ns", "four_packets_ns", "max_packets_per_wave"}))
      return false;
    auto direction = row->getString("direction");
    auto waves = row->getInteger("waves"), width = row->getInteger("lane_bytes");
    auto rounds = row->getInteger("bank_rounds");
    auto maxPackets = row->getInteger("max_packets_per_wave");
    auto one = row->getNumber("one_packet_ns"), four = row->getNumber("four_packets_ns");
    bool longNarrowRead = width == 2 && direction == "read";
    int packetLimit = width == 1 || longNarrowRead ? 256 : 64;
    if (!direction || (*direction != "read" && *direction != "write") ||
        !waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
        !width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
        !rounds || !llvm::is_contained({1, 2, 4, 8, 16}, *rounds) ||
        !maxPackets || *maxPackets < 4 || *maxPackets > packetLimit ||
        !positive(one) || !positive(four) || *four < *one ||
        !p.synchronousBatchAnchors
             .emplace(SharedBatchKey{*direction == "read", *width, *rounds, *waves},
                      SharedBatchAnchor{*one, *four, *maxPackets})
             .second)
      return false;
  }
  return true;
}

bool readExchangePrices(const Object *doc, Profile &p) {
  if (!fields(doc, {"source", "lds", "wave"}) &&
      !fields(doc, {"source", "lds", "wave", "synchronous_cta_batch"}) &&
      !fields(doc, {"source", "lds", "wave", "synchronous_cta_batch",
                    "i8_mmac_consumers"}))
    return false;
  auto source = doc->getString("source");
  auto *lds = doc->getArray("lds"), *wave = doc->getArray("wave");
  if (!source || source->empty() || !lds || !wave || lds->size() > 50 ||
      wave->size() > 4 || (lds->empty() && wave->empty())) return false;
  auto price = [](const Object &row) -> std::optional<ExchangePrice> {
    auto issue = row.getNumber("issue_ns"), completion = row.getNumber("completion_ns");
    auto source = row.getString("source");
    if (!source || source->empty() || !issue || !std::isfinite(*issue) || *issue <= 0 ||
        !completion || !std::isfinite(*completion) || *completion <= 0) return std::nullopt;
    return ExchangePrice{*issue, *completion};
  };
  for (const auto &entry : *lds) {
    auto *row = entry.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "bank_rounds", "issue_ns", "completion_ns", "source"}))
      return false;
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes"), rounds = row->getInteger("bank_rounds");
    auto value = price(*row);
    if (!direction || (*direction != "read" && *direction != "write") ||
        !width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
        !rounds ||
        (!llvm::is_contained({1, 2, 4, 8}, *rounds) &&
         !(*width == 4 && llvm::is_contained({16, 32}, *rounds))) || !value ||
        !p.sharedExchange.emplace(SharedExchangeKey{*direction == "read", *width, *rounds}, *value).second)
      return false;
  }
  for (const auto &entry : *wave) {
    auto *row = entry.getAsObject();
    if (!fields(row, {"mechanism", "issue_ns", "completion_ns", "source"})) return false;
    auto kind = row->getString("mechanism");
    auto value = price(*row);
    if (!kind || !llvm::is_contained({"lane_alu", "dpp", "ds_swizzle", "ds_bpermute"}, *kind) ||
        !value || !p.waveExchange.emplace(kind->str(), *value).second) return false;
  }
  if (doc->get("synchronous_cta_batch") &&
      !readSharedBatchPrices(doc->getObject("synchronous_cta_batch"), p))
    return false;
  if (doc->get("i8_mmac_consumers")) {
    const auto *matrix = doc->getObject("i8_mmac_consumers");
    if ((!fields(matrix, {"source", "waves"}) &&
         !fields(matrix, {"source", "waves", "narrow_lds_shared_issue"})) ||
        matrix->getString("source").value_or("").empty())
      return false;
    const auto *wavePrices = matrix->getArray("waves");
    if (!wavePrices || wavePrices->empty() || wavePrices->size() > 4)
      return false;
    for (const auto &entry : *wavePrices) {
      const auto *row = entry.getAsObject();
      if (!fields(row, {"waves_per_cta", "pack_word_ns", "matrix_ns"}))
        return false;
      auto waves = row->getInteger("waves_per_cta");
      auto pack = row->getNumber("pack_word_ns");
      auto mmac = row->getNumber("matrix_ns");
      if (!waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
          !pack || !std::isfinite(*pack) || *pack <= 0 ||
          !mmac || !std::isfinite(*mmac) || *mmac <= 0 ||
          !p.i8MmacConsumers.emplace(*waves, MmacConsumerPrice{*pack, *mmac}).second)
        return false;
    }
    if (matrix->get("narrow_lds_shared_issue")) {
      const auto *issue = matrix->getObject("narrow_lds_shared_issue");
      if ((!fields(issue, {"source", "ns_per_read"}) &&
           !fields(issue, {"source", "ns_per_read", "wait_window"})) ||
          issue->getString("source").value_or("").empty())
        return false;
      auto ns = issue->getNumber("ns_per_read");
      if (!ns || !std::isfinite(*ns) || *ns <= 0)
        return false;
      p.narrowLdsSharedIssueNs = *ns;
      if (issue->get("wait_window")) {
        const auto *window = issue->getObject("wait_window");
        if (!fields(window, {"source", "credits", "read_issue_ns", "return_tail_ns"}) ||
            window->getString("source").value_or("").empty())
          return false;
        auto cap = window->getInteger("credits");
        auto interval = window->getNumber("read_issue_ns");
        const auto *tails = window->getObject("return_tail_ns");
        if (!cap || *cap < 1 || *cap > 64 || !interval || !std::isfinite(*interval) ||
            *interval <= 0. || !fields(tails, {"1", "2", "4", "8"}))
          return false;
        LdsCreditProfile credit{*cap, *interval, {}};
        for (int64_t rounds : {1, 2, 4, 8}) {
          auto tail = tails->getNumber(std::to_string(rounds));
          if (!tail || !std::isfinite(*tail) || *tail < 0.)
            return false;
          credit.returnTailNs[rounds] = *tail;
        }
        p.narrowLdsCredits = std::move(credit);
      }
    }
  }
  p.exchangeSource = source->str();
  return true;
}

bool readMemoryPrices(const Array &rows, MemoryPrices &prices, llvm::StringRef path,
                      std::string &error) {
  auto fail = [&](llvm::StringRef reason) {
    error = (llvm::Twine(path) + ": " + reason).str();
    return false;
  };
  for (const auto &entry : rows) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "issue_interval_ns",
                      "completion_anchor_ns", "issue_prefix_ns", "source"}))
      return fail("invalid memory service fields");
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes");
    auto interval = row->getNumber("issue_interval_ns");
    auto completion = row->getNumber("completion_anchor_ns");
    auto source = row->getString("source");
    auto *prefix = row->getArray("issue_prefix_ns");
    if (!direction || (*direction != "load" && *direction != "store") ||
        !width || *width < 1 || *width > 16 || (*width & (*width - 1)) ||
        !interval || !std::isfinite(*interval) || *interval <= 0 ||
        !completion || !std::isfinite(*completion) || *completion < 0 ||
        !source || source->empty() || !prefix || prefix->empty() || prefix->size() > 16)
      return fail("invalid memory service value or provenance");
    MemoryPrice price{*interval, *completion, {}};
    for (const auto &point : *prefix) {
      auto time = point.getAsNumber();
      if (!time || !std::isfinite(*time) ||
          (price.issuePrefix.empty() ? *time != 0 : *time < price.issuePrefix.back()))
        return fail("memory issue prefix must start at zero and be nondecreasing");
      price.issuePrefix.push_back(*time);
    }
    if (!prices.emplace(std::make_pair(*direction == "store", *width),
                                std::move(price)).second)
      return fail("duplicate memory direction/width");
  }
  return true;
}

bool readBufferPrices(const Array &rows, BufferPrices &prices) {
  for (const auto &entry : rows) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "batch_endpoints", "source"}))
      return false;
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes");
    auto *batches = row->getArray("batch_endpoints");
    if (!direction || (*direction != "load" && *direction != "store") ||
        !width || *width < 1 || *width > 16 || !llvm::isPowerOf2_64(*width) ||
        !batches || batches->empty() || batches->size() > 6 ||
        row->getString("source").value_or("").empty())
      return false;
    for (const auto &batch : *batches) {
      const auto *endpoint = batch.getAsObject();
      if (!fields(endpoint, {"packets", "issue_ns", "completion_ns"}))
        return false;
      auto packets = endpoint->getInteger("packets");
      auto issue = endpoint->getNumber("issue_ns");
      auto completion = endpoint->getNumber("completion_ns");
      if (!packets || !llvm::is_contained({1, 2, 4, 8, 16, 32}, *packets) ||
          !issue || !completion || !std::isfinite(*issue) || !std::isfinite(*completion) ||
          *issue < 0 || *completion <= 0 || *completion < *issue ||
          !prices.emplace(std::make_tuple(*direction == "store", *width, *packets),
                          ExchangePrice{*issue, *completion}).second)
        return false;
    }
  }
  return true;
}

std::optional<std::vector<int64_t>> readBufferAddressBasis(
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

std::optional<int64_t> readBasisOrigin(const Object &basis, int64_t width) {
  if (!basis.get("origin_phase_bytes"))
    return 0;
  auto phase = basis.getInteger("origin_phase_bytes");
  if (!phase || *phase < 0 || *phase >= 16 || *phase % width)
    return std::nullopt;
  return phase;
}

bool distinctBasisAddresses(std::vector<int64_t> basis) {
  llvm::sort(basis);
  int64_t covered = 0;
  for (auto delta : basis) {
    if (delta <= covered)
      return false;
    covered += delta;
  }
  return true;
}

bool distinctCanonicalStoreAddresses(llvm::ArrayRef<int64_t> basis) {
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

bool basisFields(const Object *basis) {
  return fields(basis, {"lane_basis_bytes", "wave_basis_bytes", "packet_basis_bytes"},
                {"origin_phase_bytes"});
}

std::optional<std::vector<uint64_t>> readCompactWaveMasks(const Array *array) {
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

bool readCompactBufferPrices(const Array &rows, Profile &profile) {
  if (rows.empty() || rows.size() > 1024)
    return false;
  for (const auto &item : rows) {
    const auto *row = item.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "active_ctas_per_cu", "wave_masks", "wave_endpoints"},
                {"address_basis"}))
      return false;
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes");
    auto ctAs = row->getInteger("active_ctas_per_cu");
    auto masks = readCompactWaveMasks(row->getArray("wave_masks"));
    auto *endpoints = row->getArray("wave_endpoints");
    if (!direction || (*direction != "load" && *direction != "store") ||
        !width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
        !ctAs || *ctAs < 1 || *ctAs > 32 || !masks ||
        !endpoints || endpoints->size() != masks->size())
      return false;
    std::vector<ExchangePrice> prices;
    for (const auto &entry : *endpoints) {
      const auto *point = entry.getAsObject();
      if (!fields(point, {"issue_ns", "completion_ns"}))
        return false;
      auto issue = point->getNumber("issue_ns");
      auto completion = point->getNumber("completion_ns");
      if (!issue || !completion || !std::isfinite(*issue) ||
          !std::isfinite(*completion) || *issue < 0 || *completion <= 0 || *completion < *issue)
        return false;
      prices.push_back({*issue, *completion});
    }
    std::vector<int64_t> addressBasis;
    int64_t originPhase = 0;
    if (row->get("address_basis")) {
      const auto *basis = row->getObject("address_basis");
      if (!basisFields(basis) ||
          llvm::count_if(*masks, [](uint64_t mask) { return mask != 0; }) != 1)
        return false;
      auto proved = readBufferAddressBasis(basis, *width, 1, 1);
      auto phase = readBasisOrigin(*basis, *width);
      if (!proved || !phase || !distinctBasisAddresses(*proved))
        return false;
      addressBasis = std::move(*proved);
      originPhase = *phase;
    }
    if (!profile.compactBufferPrices.emplace(
            CompactBufferKey{*direction == "store", *width, *ctAs, std::move(*masks),
                             std::move(addressBasis), originPhase},
            std::move(prices)).second)
      return false;
  }
  return true;
}

bool readBufferReadWindows(const Object *config, Profile &profile) {
  if (!fields(config, {"source", "readiness", "cases"}, {"require_scalar_contract"}))
    return false;
  auto source = config->getString("source");
  auto readiness = config->getString("readiness");
  auto requireScalar = config->getBoolean("require_scalar_contract");
  auto *cases = config->getArray("cases");
  if (!source || source->empty() || !readiness ||
      (*readiness != "batch-drain" && *readiness != "uniform-progress") ||
      (config->get("require_scalar_contract") && !requireScalar.has_value()) ||
      !cases || cases->empty() || cases->size() > 120)
    return false;
  BufferReadWindowPrices prices{source->str(), *readiness == "batch-drain",
                               requireScalar.value_or(false), {}};
  for (const auto &entry : *cases) {
    auto *row = entry.getAsObject();
    if (!fields(row, {"grid_ctas", "waves", "packets", "words_per_segment",
                      "unique_waves", "issue_ns", "completion_ns"}))
      return false;
    auto grid = row->getInteger("grid_ctas");
    auto waves = row->getInteger("waves");
    auto packets = row->getInteger("packets");
    auto words = row->getInteger("words_per_segment");
    auto unique = row->getInteger("unique_waves");
    auto issue = row->getNumber("issue_ns");
    auto completion = row->getNumber("completion_ns");
    if (!grid || !llvm::is_contained({32, 80}, *grid) ||
        !waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
        !packets || !llvm::is_contained({8, 16, 32}, *packets) ||
        !words || !llvm::is_contained({1, 4}, *words) ||
        !unique || !llvm::is_contained({1, 2, 4, 8}, *unique) || *unique > *waves ||
        !issue || !completion || !std::isfinite(*issue) || !std::isfinite(*completion) ||
        *issue <= 0 || *completion < *issue ||
        !prices.endpoints.emplace(std::array{*grid, *waves, *packets, *words, *unique},
                                  ExchangePrice{*issue, *completion}).second)
      return false;
  }
  profile.bufferReadWindows = std::move(prices);
  return true;
}

bool readGroupedPredicateReads(const Object *config, Profile &profile) {
  if (profile.hardware.target != "gfx936" || profile.hardware.waveSize != 64 ||
      profile.hardware.resources.at("memory_segment_bytes") != 16 ||
      !fields(config, {"source", "group_lanes", "active_groups", "cases"}))
    return false;
  auto source = config->getString("source");
  auto lanes = config->getInteger("group_lanes");
  auto active = config->getInteger("active_groups");
  auto cases = config->getArray("cases");
  if (!source || source->empty() || lanes != 8 || !active ||
      *active < 0 || *active > profile.hardware.waveSize / *lanes ||
      !cases || cases->empty() ||
      cases->size() > 64)
    return false;
  GroupedPredicateReadPrices prices{{unsigned(*lanes), unsigned(*active)}, source->str(), {}};
  for (const auto &entry : *cases) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"lane_bytes", "waves_per_cta", "active_ctas_per_cu", "wave_endpoints"}))
      return false;
    auto width = row->getInteger("lane_bytes");
    auto waves = row->getInteger("waves_per_cta");
    auto ctas = row->getInteger("active_ctas_per_cu");
    auto endpoints = row->getArray("wave_endpoints");
    if ((width != 2 && width != 4) || !waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
        !ctas || *ctas < 1 || *ctas > 32 || *ctas * *waves > 40 ||
        !endpoints || endpoints->size() != size_t(*waves))
      return false;
    std::vector<ExchangePrice> perWave;
    for (const auto &value : *endpoints) {
      auto endpoint = value.getAsObject();
      if (!fields(endpoint, {"issue_ns", "completion_ns"}))
        return false;
      auto issue = endpoint->getNumber("issue_ns");
      auto completion = endpoint->getNumber("completion_ns");
      if (!issue || !completion || !std::isfinite(*issue) ||
          !std::isfinite(*completion) || *issue < 0 || *completion <= 0 ||
          *completion < *issue)
        return false;
      perWave.push_back({*issue, *completion});
    }
    if (!prices.endpoints.emplace(std::array{*width, *waves, *ctas}, std::move(perWave)).second)
      return false;
  }
  profile.groupedPredicateReads = std::move(prices);
  return true;
}

bool readScalarBF16Mask(const Object *config, Profile &profile) {
  if (profile.hardware.target != "gfx936" || profile.hardware.waveSize != 64 ||
      !fields(config, {"source", "active", "cases"}))
    return false;
  auto source = config->getString("source");
  auto active = config->getBoolean("active");
  auto *cases = config->getArray("cases");
  if (!source || source->empty() || !active || !cases || cases->empty() || cases->size() > 64)
    return false;
  ScalarBF16MaskPrices prices{source->str(), *active, {}};
  for (const auto &entry : *cases) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"waves_per_cta", "active_ctas_per_cu", "dispatch_ns",
                      "issue_ns", "completion_ns"}))
      return false;
    auto waves = row->getInteger("waves_per_cta");
    auto ctas = row->getInteger("active_ctas_per_cu");
    auto dispatch = row->getNumber("dispatch_ns");
    auto issue = row->getNumber("issue_ns");
    auto completion = row->getNumber("completion_ns");
    if (!waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
        !ctas || *ctas < 1 || *ctas > 32 || *ctas * *waves > 40 ||
        !dispatch || !issue || !completion || !std::isfinite(*dispatch) ||
        !std::isfinite(*issue) || !std::isfinite(*completion) ||
        *dispatch < 0 || *issue < 0 || *completion <= 0 || *completion < *issue ||
        !prices.endpoints.emplace(std::make_pair(*waves, *ctas),
                                  ScalarBF16MaskPrice{*dispatch, {*issue, *completion}}).second)
      return false;
  }
  profile.scalarBF16Mask = std::move(prices);
  return true;
}

std::optional<std::vector<int64_t>> readStaticBufferOffsets(
    const Array *array, int64_t width, int64_t waves, int64_t packets, bool store) {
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
  if (!masked || first == 16)
    return std::nullopt;
  return offsets;
}

struct BufferLookupGeometry {
  const Object *geometry = nullptr;
  std::optional<llvm::StringRef> order, lanes;
  std::optional<int64_t> count;
  int64_t prefixColumns = 0, alignment = 0, originPhase = 0;
  bool referenceCache = false, maskKnown = false, aligned = false;
  bool canUseIsolatedWave = false;
  std::optional<CompactBufferKey> compact;
  std::optional<StaticBufferKey> exact;
  std::vector<int64_t> addressBasis;
  unsigned canonicalWaveMask = 0;

  int64_t stripe() const {
    return lanes == "canonical-store" ? 1 :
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

BufferLookupGeometry bufferLookupGeometry(const Profile &profile, const Object &row,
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
  if ((inventory || !profile.staticBufferPrices.empty()) && !proof.compact &&
      proof.count && profile.hardware.waveSize == 64 && proof.referenceCache &&
      proof.maskKnown && alignedBase && !rowMasked && !translation && !measuredIndirect &&
      !row.get("symbolic_anchors") && (proof.lanes == "other" || proof.lanes == "mixed")) {
    if (auto offsets = readStaticBufferOffsets(geometry->getArray("static_packet_offsets"),
                                              width, warps, *proof.count, store))
      proof.exact = StaticBufferKey{store, width, warps, *proof.count, residents, std::move(*offsets)};
  }
  if ((inventory || profile.hasBufferAddressBasis) && proof.count &&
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
  // Only a separable basis has price keys at nonzero segment phases.
  proof.originPhase = proof.addressBasis.empty() || relative < 0 ? 0 : relative % 16;
  const int64_t alignmentUnit = proof.addressBasis.empty() ? 16 : width;
  proof.aligned = alignedBase && relative >= 0 && relative % alignmentUnit == 0;
  return proof;
}

bool useBufferRegisterAliases(bool hasRegisterProof, const Object &row,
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

Object describeBufferProof(const BufferLookupGeometry &proof, int64_t cta,
    int64_t operation, llvm::StringRef semantic, int64_t width,
    int64_t warps, int64_t residents) {
  Object detail{{"cta", cta}, {"operation", operation}, {"semantic", semantic.str()},
                {"lane_bytes", width}, {"base_alignment_bytes", proof.alignment},
                {"waves_per_cta", warps}, {"active_ctas_per_cu", residents},
                {"mask_known", proof.maskKnown}, {"reference_cache", proof.referenceCache}};
  if (proof.geometry)
    detail["batch_geometry"] = Object(*proof.geometry);
  return detail;
}

Object bufferPriceKey(const BufferConcurrencyKey &key) {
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
bool supportsBufferPriceKey(const Profile &profile, const BufferConcurrencyKey &key) {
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

struct PriceKeyInventory {
  using Entry = std::pair<Object, int64_t>;
  std::map<std::string, Entry> lookups;
  std::map<std::pair<std::string, int64_t>, Entry> proofs;
  std::map<std::pair<BufferConcurrencyKey, bool>, Entry> ordinaryBuffers;
  std::map<BufferConcurrencyKey, Entry> indirectBuffers;
  std::map<CompactBufferKey, Entry> compactBuffers;
  std::map<StaticBufferKey, Entry> staticBuffers;

  static Object lookup(llvm::StringRef table, Array keys, bool missing) {
    return Object{{"table", table.str()}, {"keys", std::move(keys)}, {"missing", missing}};
  }
  template <typename Map, typename Key, typename MakeKeys, typename MakeWitness>
  void buffer(Map &rows, const Key &key, llvm::StringRef table, bool missing,
              MakeKeys makeKeys, MakeWitness makeWitness) {
    auto [entry, inserted] = rows.try_emplace(key);
    auto &[receipt, count] = entry->second;
    if (inserted) {
      receipt = lookup(table, makeKeys(), missing);
      receipt["witness"] = makeWitness();
    }
    ++count;
  }
  void add(llvm::StringRef table, Array keys, bool missing, Object witness) {
    auto entry = lookup(table, std::move(keys), missing);
    auto identity = encode(Object(entry));
    auto [found, inserted] = lookups.try_emplace(std::move(identity));
    if (inserted) {
      entry["witness"] = std::move(witness);
      found->second.first = std::move(entry);
    }
    ++found->second.second;
  }
  template <typename MakeWitness>
  void block(llvm::StringRef reason, int64_t operation, MakeWitness makeWitness) {
    auto [entry, inserted] = proofs.try_emplace({reason.str(), operation});
    auto &[receipt, count] = entry->second;
    if (inserted)
      receipt = Object{{"reason", reason.str()}, {"operation", operation}, {"witness", makeWitness()}};
    ++count;
  }
  Object finish(bool complete) {
    auto take = [](auto &rows, Array &output) {
      for (auto &[_, entry] : rows) {
        entry.first["observations"] = entry.second;
        output.push_back(std::move(entry.first));
      }
    };
    Array entries, failures;
    take(lookups, entries);
    take(ordinaryBuffers, entries);
    take(indirectBuffers, entries);
    take(compactBuffers, entries);
    take(staticBuffers, entries);
    take(proofs, failures);
    return Object{{"schema", "early-layout-price-key-inventory-v1"},
                  {"complete", complete}, {"lookups", std::move(entries)},
                  {"proof_failures", std::move(failures)}};
  }
};

bool readStaticBufferPrices(const Array *rows, Profile &profile) {
  // The profile byte limit bounds calibrated rows. Validate each geometry below.
  if (!rows || rows->empty())
    return false;
  for (const auto &item : *rows) {
    const auto *row = item.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "waves_per_cta", "packets",
                      "active_ctas_per_cu", "offsets", "wave_endpoints"}))
      return false;
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes");
    auto waves = row->getInteger("waves_per_cta");
    auto packets = row->getInteger("packets");
    auto ctas = row->getInteger("active_ctas_per_cu");
    auto *endpoints = row->getArray("wave_endpoints");
    if (!direction || (*direction != "load" && *direction != "store") ||
        !width || !waves || !packets || !ctas || *ctas < 1 || *ctas > 32 ||
        !endpoints || endpoints->size() != size_t(*waves))
      return false;
    const bool store = *direction == "store";
    auto offsets = readStaticBufferOffsets(row->getArray("offsets"), *width,
                                           *waves, *packets, store);
    if (!offsets)
      return false;
    std::vector<ExchangePrice> prices;
    for (const auto &item : *endpoints) {
      const auto *point = item.getAsObject();
      if (!fields(point, {"issue_ns", "completion_ns"}))
        return false;
      auto issue = point->getNumber("issue_ns");
      auto completion = point->getNumber("completion_ns");
      if (!issue || !completion || !std::isfinite(*issue) || !std::isfinite(*completion) ||
          *issue < 0 || *completion <= 0 || *completion < *issue)
        return false;
      prices.push_back({*issue, *completion});
    }
    StaticBufferKey key{store, *width, *waves, *packets, *ctas, std::move(*offsets)};
    if (!profile.staticBufferPrices.emplace(std::move(key), std::move(prices)).second)
      return false;
  }
  return true;
}

bool readBufferConcurrency(const Object &config, Profile &profile) {
  if (!fields(&config, {"source", "cases"},
              {"compact_cases", "static_packet_cases", "row_activity", "window_policy", "read_windows",
               "grouped_predicate_reads", "fallback_to_isolated_wave", "interpolate_resident_ctas",
               "fold_register_aliases"}))
    return false;
  auto source = config.getString("source");
  auto *cases = config.getArray("cases");
  // The profile byte limit bounds calibrated rows. Validate each geometry below.
  if (!source || source->empty() || !cases || cases->empty())
    return false;
  if (config.get("fallback_to_isolated_wave")) {
    auto fallback = config.getBoolean("fallback_to_isolated_wave");
    if (!fallback)
      return false;
    profile.fallbackToIsolatedBufferWave = *fallback;
  }
  if (config.get("interpolate_resident_ctas")) {
    auto interpolate = config.getBoolean("interpolate_resident_ctas");
    if (!interpolate)
      return false;
    profile.interpolateResidentBufferCTAs = *interpolate;
  }
  if (config.get("fold_register_aliases")) {
    auto enabled = config.getBoolean("fold_register_aliases");
    if (!enabled)
      return false;
    profile.foldRegisterAliases = *enabled;
  }
  if (config.get("window_policy")) {
    auto policy = config.getString("window_policy");
    if (!policy || !llvm::is_contained({"round-robin", "all-ctas-floor", "all-ctas-ceiling"}, *policy))
      return false;
    profile.bufferWindowPolicy = policy->str();
  }
  if (config.get("read_windows") &&
      !readBufferReadWindows(config.getObject("read_windows"), profile))
    return false;
  if (config.get("grouped_predicate_reads") &&
      !readGroupedPredicateReads(config.getObject("grouped_predicate_reads"), profile))
    return false;
  if (config.get("row_activity")) {
    const auto *scenario = config.getObject("row_activity");
    if (!fields(scenario, {"active_rows_per_64", "pattern"}))
      return false;
    auto active = scenario->getInteger("active_rows_per_64");
    auto pattern = scenario->getString("pattern");
    if (!active || !llvm::is_contained({0, 4, 16, 32, 64}, *active) ||
        !pattern || (*pattern != "cluster" && *pattern != "spread"))
      return false;
    profile.bufferRowActivity = BufferRowActivity{unsigned(*active), *pattern == "spread"};
  }
  for (const auto &entry : *cases) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "packets", "waves_per_cta",
                      "active_ctas_per_cu", "lane_pattern", "packet_order",
                      "issue_ns", "completion_ns"},
                {"packets_per_stripe", "wave_role", "address_basis", "row_prefix_columns"}))
      return false;
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes");
    auto packets = row->getInteger("packets");
    auto waves = row->getInteger("waves_per_cta");
    auto concurrency = row->getInteger("active_ctas_per_cu");
    auto lanes = row->getString("lane_pattern");
    auto order = row->getString("packet_order");
    auto stripe = row->get("packets_per_stripe") ? row->getInteger("packets_per_stripe")
                                                : std::optional<int64_t>{1};
    auto role = row->get("wave_role") ? row->getString("wave_role")
                                     : std::optional<llvm::StringRef>{"all"};
    auto issue = row->getNumber("issue_ns");
    auto completion = row->getNumber("completion_ns");
    if (!direction || (*direction != "load" && *direction != "store") ||
        !width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
        !packets || !llvm::is_contained({1, 2, 4, 8, 16, 32, 64, 128}, *packets) ||
        !waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
        !concurrency || *concurrency < 1 || *concurrency > 32 ||
        !lanes || !llvm::is_contained({"full", "prefix32", "alternating32", "zero",
                                     "alternate-waves", "alternate-packets", "last-packet-tail",
                                     "alternate-half-waves", "row-predicate", "canonical-store"}, *lanes) ||
        !order || (*order != "wave-major" && *order != "packet-major" && *order != "address-basis") ||
        !stripe || !llvm::is_contained({1, 2, 4}, *stripe) || *packets % *stripe ||
        !role ||
        !issue || !completion || !std::isfinite(*issue) || !std::isfinite(*completion) ||
        *issue < 0 || *completion <= 0 || *completion < *issue)
      return false;
    if (*packets >= 64 && *lanes != "full" &&
        (*direction != "load" || *packets != 64 || *lanes != "row-predicate"))
      return false;
    const bool rowPredicate = *lanes == "row-predicate";
    if (rowPredicate && (!profile.bufferRowActivity || *direction != "load" ||
                         *width != 2 || *order != "address-basis" || *concurrency != 1 ||
                         !llvm::is_contained({8, 16, 32, 64}, *packets)))
      return false;
    int64_t prefixColumns = 0;
    if (row->get("row_prefix_columns")) {
      auto prefix = row->getInteger("row_prefix_columns");
      if (!rowPredicate || !prefix || *prefix <= 0 || *prefix > 64)
        return false;
      prefixColumns = *prefix;
    }
    const bool canonicalStore = *lanes == "canonical-store";
    if (canonicalStore && (*direction != "store" || *order != "address-basis"))
      return false;
    std::vector<int64_t> addressBasis;
    int64_t originPhase = 0;
    unsigned canonicalWaveMask = 0;
    if (row->get("address_basis") || *order == "address-basis") {
      auto *basis = row->getObject("address_basis");
      if (*order != "address-basis" || (*lanes != "full" && !rowPredicate && !canonicalStore) ||
          *stripe != 1 || !basisFields(basis))
        return false;
      // Full loads retain physical lane, wave and packet ordering in the
      // key. A negative increment must match an exact independently measured endpoint.
      const bool signedLoad = *direction == "load" && *lanes == "full";
      auto proved = readBufferAddressBasis(basis, *width, *waves, *packets, signedLoad);
      auto phase = readBasisOrigin(*basis, *width);
      if (!proved || !phase)
        return false;
      if (canonicalStore) {
        canonicalWaveMask = canonicalStoreWaveMask(*proved, *waves);
        if (canonicalWaveMask) {
          auto lane = llvm::ArrayRef<int64_t>(*proved).take_front(6);
          auto wave = llvm::ArrayRef<int64_t>(*proved).slice(6, llvm::Log2_64(*waves));
          auto packet = llvm::ArrayRef<int64_t>(*proved).drop_front(6 + wave.size());
          std::vector<int64_t> owners(lane.begin(), lane.end());
          llvm::copy_if(wave, std::back_inserter(owners), [](int64_t delta) { return delta != 0; });
          owners.insert(owners.end(), packet.begin(), packet.end());
          if (!distinctBasisAddresses(std::move(owners)))
            return false;
        } else if (*width != 4 || *packets < 2 || *concurrency != 1 ||
                   !distinctCanonicalStoreAddresses(*proved)) {
          return false;
        }
      } else if ((*direction == "store" || rowPredicate) && !distinctBasisAddresses(*proved)) {
        return false;
      }
      originPhase = *phase;
      addressBasis = std::move(*proved);
      profile.hasBufferAddressBasis = true;
      profile.hasCanonicalStorePrices |= canonicalStore;
    }
    if (*role != bufferWaveRole(*lanes, 0, *waves, canonicalWaveMask) &&
        *role != bufferWaveRole(*lanes, *waves - 1, *waves, canonicalWaveMask))
      return false;
    BufferConcurrencyKey key{*direction == "store", *width, *packets, *waves,
                             *concurrency, lanes->str(), order->str(), *stripe,
                             role->str(), std::move(addressBasis), originPhase, prefixColumns};
    if (!profile.bufferConcurrencyPrices.emplace(std::move(key),
                                                 ExchangePrice{*issue, *completion}).second)
      return false;
  }
  profile.bufferConcurrencySource = source->str();
  if (config.get("static_packet_cases") &&
      !readStaticBufferPrices(config.getArray("static_packet_cases"), profile))
    return false;
  if (config.get("compact_cases")) {
    auto *compact = config.getArray("compact_cases");
    if (!compact || !readCompactBufferPrices(*compact, profile))
      return false;
  }
  return true;
}

bool readProfile(llvm::StringRef payload, bool assumptions, Profile &p, std::string &error) {
  auto fail = [&](const char *message) { error = message; return false; };
  if (payload.empty() || payload.size() > 8 * 1024 * 1024)
    return fail("service profile size invalid");
  auto parsed = llvm::json::parse(payload);
  if (!parsed) { llvm::consumeError(parsed.takeError()); return fail("invalid service profile JSON"); }
  if (!uniqueEarlyJSONKeys(payload)) return fail("duplicate service profile key or nesting limit exceeded");
  auto *doc = parsed->getAsObject();
  bool version1=doc && doc->getString("schema")=="early-analytic-service-profile-v1";
  bool version2=doc && doc->getString("schema")=="early-analytic-service-profile-v2";
  p.version3 = doc && doc->getString("schema") == "early-analytic-service-profile-v3";
  bool version3Fields = p.version3 &&
      doc->size() == size_t(6 + bool(doc->get("replicated_read_cache")) +
                           bool(doc->get("global_request_queue")) +
                           bool(doc->get("register_dependencies")) +
                           bool(doc->get("wave_issue_order")) +
                           bool(doc->get("layout_exchange")) + bool(doc->get("row_reduction")) +
                           bool(doc->get("scan_decomposition")) +
                           bool(doc->get("scratch_reuse_barriers")) +
                           bool(doc->get("shared_global_load")) +
                           bool(doc->get("shared_global_memory")) +
                           bool(doc->get("shared_buffer_read")) +
                           bool(doc->get("loop_buffer_address_capacity")) +
                           bool(doc->get("scalar_memory")) +
                           bool(doc->get("symbolic_tensor_loads")) +
                           bool(doc->get("scalar_load_branch")) +
                           bool(doc->get("scalar_load_branch_mixture")) +
                           bool(doc->get("valid_uniform_buffer_translation")) +
                           bool(doc->get("indirect_buffer_read_reuse")) +
                           bool(doc->get("omit_indirect_buffer_device_service")) +
                           bool(doc->get("omit_grid_invariant_buffer_device_service")) +
                           bool(doc->get("account_grid_invariant_buffer_device_service_once")) +
                           bool(doc->get("private_buffer_revisit_device_service")) +
                           bool(doc->get("repeated_grid")) +
                           bool(doc->get("compact_forwarding_tasks")) +
                           bool(doc->get("periodic_memory_geometry")) +
                           bool(doc->get("ready_resource_order")) +
                           bool(doc->get("refine_global_memory_order")) +
                           bool(doc->get("cta_turnover_floor")) +
                           bool(doc->get("structural_service_demand")) +
                           bool(doc->get("structural_wave_exposure")) +
                           bool(doc->get("structural_ready_window")) +
                           bool(doc->get("structural_mmac_windows")) +
                           bool(doc->get("buffer_store_drain")) +
                           bool(doc->get("buffer_memory")) +
                           bool(doc->get("buffer_concurrency"))) &&
      doc->get("hardware_profile") && doc->get("semantic_services") &&
      doc->get("compute_partitioning") && doc->get("global_memory") &&
      doc->get("store_consumer_waves");
  if ((!version1 && !version2 && !p.version3) ||
      (version1 && !fields(doc,{"schema","hardware_profile","semantic_services"})) ||
      (version2 && !fields(doc,{"schema","hardware_profile","semantic_services","compute_partitioning"})) ||
      (p.version3 && !version3Fields) ||
      !doc->getObject("hardware_profile"))
    return fail("service profile schema/fields invalid");
  if (!readEarlyHardwareProfile(encode(*doc->get("hardware_profile")), "",
                                assumptions, p.hardware, error))
    return false;
  auto structural = doc->getString("structural_service_demand");
  if (doc->get("structural_service_demand")) {
    if (!assumptions ||
        (structural != "rank-only-v1" && structural != "rank-only-v2-mmac"))
      return fail("structural service demand requires an explicit rank-only scenario");
    p.serviceDemand = true;
  }
  if (doc->get("structural_wave_exposure")) {
    if (!p.serviceDemand || doc->getString("structural_wave_exposure") != "bw1000-issue-dependency-v1" ||
        p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        p.hardware.resources.at("compute_units") != 80)
      return fail("wave exposure requires a structural BW1000 Wave64 profile");
    p.waveExposure = true;
  }
  if (doc->get("structural_ready_window")) {
    if (!p.waveExposure || doc->getString("structural_ready_window") != "scf-ssa-first-result-v1")
      return fail("structured readiness requires the BW1000 wave exposure profile");
    p.readyWindow = true;
  }
  if (structural == "rank-only-v2-mmac") {
    p.structuralMmacWindows.emplace();
    if (!readEarlyMmacWindowProfile(doc->getObject("structural_mmac_windows"),
                                    p.hardware, *p.structuralMmacWindows, error))
      return false;
  } else if (doc->get("structural_mmac_windows")) {
    return fail("structural_mmac_windows requires the rank-only-v2-mmac profile");
  }
  if (doc->get("cta_turnover_floor")) {
    auto *row = doc->getObject("cta_turnover_floor");
    if (!fields(row, {"ns_per_grid_cta", "minimum_grid_ctas", "maximum_grid_ctas",
                      "source", "status"}) ||
        p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        p.hardware.resources.at("compute_units") != 80)
      return fail("invalid CTA turnover profile scope");
    auto price = row->getNumber("ns_per_grid_cta");
    auto first = row->getInteger("minimum_grid_ctas");
    auto last = row->getInteger("maximum_grid_ctas");
    auto source = row->getString("source");
    if (!price || *price <= 0 || !first || !last || *first <= 0 || *last < *first ||
        !std::isfinite(*price * *last) || !source || source->empty() ||
        row->getString("status") != "measured")
      return fail("invalid measured CTA turnover price");
    p.ctaTurnover = CTATurnoverPrice{*price, *first, *last, source->str()};
  }
  auto *prices = doc->getObject("semantic_services");
  if (!prices || prices->size() > 4096) return fail("typed semantic service table required");
  // Reuse the strict hardware provenance validator for capacities. Semantic
  // services retain separate typed keys, resource domains and calibration.
  for (auto &entry : *prices) {
    auto *row = entry.second.getAsObject();
    if (entry.first.str().empty() || !fields(row,{"latency_ns","rate_elements_per_ns_cu","pipeline","status","source"}))
      return fail("invalid typed semantic service fields");
    auto latency = row->getNumber("latency_ns"), rate = row->getNumber("rate_elements_per_ns_cu");
    auto pipeline = row->getString("pipeline"), status = row->getString("status"), source = row->getString("source");
    if (!latency || !rate || !std::isfinite(*latency) || !std::isfinite(*rate) || *latency < 0 || *rate <= 0 ||
        !pipeline || pipeline->empty() || pipeline->size() > 32 ||
        !llvm::all_of(*pipeline,[](char c) { return (c >= 'a' && c <= 'z') || c == '_'; }) ||
        !source || source->empty() || !status ||
        (*status != "measured" && *status != "documented" && *status != "assumption"))
      return fail("semantic service value, pipeline or provenance invalid");
    if (*status == "assumption" && !assumptions) return fail("semantic assumptions require explicit development mode");
    p.containsAssumptions |= *status == "assumption";
    p.prices[entry.first.str()] = {*latency,*rate,pipeline->str()};
  }
  if(version2 || p.version3) {
    auto *partitioning=doc->getObject("compute_partitioning");
    if(!fields(partitioning,{"count","pipelines","status","source"}))return fail("invalid compute partition fields");
    auto count=partitioning->getInteger("count");auto status=partitioning->getString("status");
    auto source=partitioning->getString("source");auto *pipelines=partitioning->getArray("pipelines");
    if(!count || *count<1 || *count>16 || (*count&(*count-1)) || !status ||
        (*status!="measured" && *status!="documented" && *status!="assumption") ||
        !source || source->empty() || !pipelines || pipelines->empty() || pipelines->size()>32)
      return fail("invalid compute partition value/provenance");
    if(*status=="assumption" && !assumptions)return fail("compute partition assumptions require explicit development mode");
    p.containsAssumptions|=*status=="assumption";p.partitionsPerCU=*count;
    for(auto &entry:*pipelines) {
      auto name=entry.getAsString();
      if(!name || !p.partitionedPipelines.insert(name->str()).second ||
          !llvm::any_of(p.prices,[&](const auto &price){return price.second.pipeline==*name;}))
        return fail("compute partition pipeline must be unique and used by a typed service");
    }
  }
  if (p.version3) {
    auto *memory = doc->getArray("global_memory");
    auto consumerWaves = doc->getBoolean("store_consumer_waves");
    if (p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        !memory || memory->size() > 10 || !consumerWaves)
      return fail("invalid gfx936 Wave64 memory or consumer-wave policy");
    p.storeConsumerWaves = *consumerWaves;
    if (doc->get("scan_decomposition")) {
      auto enabled = doc->getBoolean("scan_decomposition");
      if (!enabled || (*enabled && !assumptions))
        return fail("scan decomposition requires a boolean and explicit development mode when enabled");
      p.scanDecomposition = *enabled;
      p.containsAssumptions |= *enabled;
    }
    if (doc->get("scratch_reuse_barriers")) {
      auto enabled = doc->getBoolean("scratch_reuse_barriers");
      if (!enabled || (*enabled && !assumptions))
        return fail("scratch reuse barrier option requires a boolean and explicit development mode when enabled");
      p.scratchReuseBarriers = *enabled;
      p.containsAssumptions |= *enabled;
    }
    if (doc->get("repeated_grid")) {
      auto enabled = doc->getBoolean("repeated_grid");
      if (!enabled)
        return fail("repeated grid option must be a boolean");
      p.repeatedGrid = *enabled;
    }
    if (doc->get("compact_forwarding_tasks")) {
      auto enabled = doc->getBoolean("compact_forwarding_tasks");
      if (!enabled || (*enabled && !assumptions))
        return fail("forwarding task compaction requires an explicit development scenario");
      p.compactForwardingTasks = *enabled;
      p.containsAssumptions |= *enabled;
    }
    if (doc->get("periodic_memory_geometry")) {
      auto enabled = doc->getBoolean("periodic_memory_geometry");
      if (!enabled)
        return fail("periodic memory geometry option must be a boolean");
      p.periodicMemoryGeometry = *enabled;
    }
    if (doc->get("ready_resource_order")) {
      auto enabled = doc->getBoolean("ready_resource_order");
      if (!enabled || (*enabled && !assumptions))
        return fail("ready-resource scheduling requires an explicit development scenario");
      p.readyResourceOrder = *enabled;
      p.containsAssumptions |= *enabled;
    }
    if (p.storeConsumerWaves && !assumptions)
      return fail("store-consumer execution scenario requires explicit development mode");
    if (!memory->empty() && !assumptions)
      return fail("global memory transfer scenario requires explicit development mode");
    p.containsAssumptions |= p.storeConsumerWaves;
    p.containsAssumptions |= !memory->empty();
    if (doc->get("replicated_read_cache")) {
      auto *cache = doc->getObject("replicated_read_cache");
      if (!fields(cache, {"bandwidth_byte_per_ns_device", "source"}) &&
          !fields(cache, {"bandwidth_byte_per_ns_device", "source", "reuse_scope"}))
        return fail("invalid replicated read cache fields");
      auto bandwidth = cache->getNumber("bandwidth_byte_per_ns_device");
      auto source = cache->getString("source");
      if (!assumptions || !bandwidth || !std::isfinite(*bandwidth) || *bandwidth <= 0 ||
          !source || source->empty())
        return fail("replicated read cache requires a development scenario and provenance");
      if (cache->get("reuse_scope")) {
        if (cache->getString("reuse_scope") != "wave_segments")
          return fail("unknown replicated read cache reuse scope");
        p.retainWaveReadSegments = true;
      }
      p.replicaReadBandwidth = *bandwidth;
      p.containsAssumptions = true;
    }
    if (doc->get("global_request_queue")) {
      const auto *queue = doc->getObject("global_request_queue");
      if (!fields(queue, {"requests_per_wave", "source"}))
        return fail("invalid global request queue fields");
      auto requests = queue->getInteger("requests_per_wave");
      auto source = queue->getString("source");
      if (!assumptions || memory->empty() || !requests || *requests < 1 || *requests > 64 ||
          !source || source->empty())
        return fail("global request queue requires width prices and an explicit 1..64 request scenario");
      p.requestsPerWave = *requests;
      p.queueSource = source->str();
      p.containsAssumptions = true;
    }
    if (doc->get("wave_issue_order")) {
      const auto *order = doc->getObject("wave_issue_order");
      if (!assumptions || !p.requestsPerWave || !fields(order, {"source", "policy"}, {"lookahead"}))
        return fail("wave issue order requires a request queue and an explicit scenario");
      auto source = order->getString("source");
      auto policy = order->getString("policy");
      const bool bufferLookahead = policy == "loop_local_buffer_lookahead";
      if (!source || source->empty() ||
          (policy != "ttgir_order" && policy != "loop_local_ttgir_order" && !bufferLookahead))
        return fail("invalid wave issue order policy or source");
      if (bufferLookahead) {
        auto lookahead = order->getInteger("lookahead");
        if (!lookahead || *lookahead < 1 || *lookahead > 64)
          return fail("loop buffer lookahead must be an integer in [1,64]");
        p.loopBufferIssueLookahead = *lookahead;
      } else if (order->get("lookahead"))
        return fail("lookahead requires the loop-local buffer policy");
      p.waveIssueOrderSource = source->str();
      p.loopLocalWaveIssueOrder = policy == "loop_local_ttgir_order" || bufferLookahead;
      p.containsAssumptions = true;
    }
    if (doc->get("register_dependencies")) {
      const auto *dependencies = doc->getObject("register_dependencies");
      if (!fields(dependencies, {"source"}, {"row_reduction_inputs", "buffer_batch_progress"}))
        return fail("invalid register dependency fields");
      auto source = dependencies->getString("source");
      if (!assumptions || !p.requestsPerWave || !source || source->empty())
        return fail("register dependencies require an explicit per-wave request scenario and provenance");
      p.registerDependencySource = source->str();
      if (dependencies->get("row_reduction_inputs")) {
        auto enabled = dependencies->getBoolean("row_reduction_inputs");
        if (!enabled)
          return fail("row reduction register dependency option must be a boolean");
        p.registerReductionInputs = *enabled;
      }
      if (dependencies->get("buffer_batch_progress")) {
        auto enabled = dependencies->getBoolean("buffer_batch_progress");
        if (!enabled)
          return fail("buffer batch progress option must be a boolean");
        p.bufferBatchProgress = *enabled;
      }
      p.containsAssumptions = true;
    }
    p.sharedReadWrite = doc->get("shared_global_memory") != nullptr;
    bool legacySharedLoad = doc->get("shared_global_load") != nullptr;
    if (p.sharedReadWrite || legacySharedLoad) {
      auto *services = doc->getObject(p.sharedReadWrite ? "shared_global_memory" : "shared_global_load");
      if (!assumptions || !p.requestsPerWave || (p.sharedReadWrite && legacySharedLoad) ||
          !(p.sharedReadWrite ? fields(services, {"source", "load", "store"})
                              : fields(services, {"source", "widths"})))
        return fail("shared global memory requires the request queue and one service table");
      auto readWidths = [&](const Array *widths, bool store) {
        if (!widths || widths->empty() || widths->size() > 5) return false;
        for (const auto &value : *widths) {
          const auto *entry = value.getAsObject();
          if (!fields(entry, {"lane_bytes", "ns_per_request"})) return false;
          auto width = entry->getInteger("lane_bytes");
          auto interval = entry->getNumber("ns_per_request");
          if (!width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
              !interval || !std::isfinite(*interval) || *interval <= 0 ||
              !p.sharedGlobalMemory.emplace(std::make_pair(store, *width), *interval).second)
            return false;
        }
        return true;
      };
      auto source = services->getString("source");
      if (!source || source->empty() ||
          !readWidths(services->getArray(p.sharedReadWrite ? "load" : "widths"), false) ||
          (p.sharedReadWrite && !readWidths(services->getArray("store"), true)))
        return fail("invalid shared global memory source, width or interval");
      p.sharedGlobalMemorySource = source->str();
      p.containsAssumptions = true;
    }
    if (doc->get("scalar_memory")) {
      const auto *scalar = doc->getObject("scalar_memory");
      if (!assumptions || !fields(scalar, {"source", "completion_ns"}, {"runtime_bf16_mask"}))
        return fail("scalar memory requires an explicit development service table");
      auto source = scalar->getString("source");
      const auto *prices = scalar->getObject("completion_ns");
      if (!source || source->empty() || !prices || prices->empty())
        return fail("invalid scalar memory source or completion table");
      for (const auto &[key, value] : *prices) {
        auto name = key.str();
        auto completion = value.getAsNumber();
        if (!llvm::is_contained({"load_i32", "load_i32_masked", "load_i64", "load_f32",
                                 "load_bf16", "load_bf16_masked", "store_f32", "store_bf16", "store_i32"},
                                name) ||
            !completion || !std::isfinite(*completion) || *completion <= 0)
          return fail("invalid scalar memory signature or completion scenario");
        p.scalarMemory.emplace(name, *completion);
      }
      p.scalarMemorySource = source->str();
      if (scalar->get("runtime_bf16_mask") &&
          !readScalarBF16Mask(scalar->getObject("runtime_bf16_mask"), p))
        return fail("invalid runtime scalar BF16 mask scenario or resident endpoints");
      p.containsAssumptions = true;
    }
    if (doc->get("symbolic_tensor_loads")) {
      const auto *loads = doc->getObject("symbolic_tensor_loads");
      if (!assumptions || (!fields(loads, {"source", "overlap"}) &&
                           !fields(loads, {"source", "overlap", "uniform_load_guard"})))
        return fail("symbolic tensor loads require an explicit development scenario");
      auto source = loads->getString("source");
      auto overlap = loads->getString("overlap");
      if (!source || source->empty() || !overlap ||
          (*overlap != "disjoint" && *overlap != "same_translation"))
        return fail("invalid symbolic tensor load overlap or provenance");
      p.symbolicLoadSource = source->str();
      p.symbolicSameTranslation = *overlap == "same_translation";
      if (loads->get("uniform_load_guard")) {
        auto guard = loads->getString("uniform_load_guard");
        if (!guard)
          return fail("load guard scenario must be a string");
        if (*guard == "active")
          p.uniformLoadGuard = UniformLoadGuard::Active;
        else if (*guard == "inactive")
          p.uniformLoadGuard = UniformLoadGuard::Inactive;
        else if (*guard == "active_with_signed_prefix")
          p.uniformLoadGuard = UniformLoadGuard::ActiveWithSignedPrefix;
        else if (*guard == "inactive_with_signed_prefix")
          p.uniformLoadGuard = UniformLoadGuard::InactiveWithSignedPrefix;
        else
          return fail("unknown load guard scenario");
      }
      p.containsAssumptions = true;
    }
    if (doc->get("scalar_load_branch")) {
      auto sign = doc->getString("scalar_load_branch");
      if (!assumptions || !sign || (*sign != "negative" && *sign != "nonnegative"))
        return fail("scalar load branch requires an explicit negative or nonnegative development scenario");
      p.scalarLoadNonnegative = *sign == "nonnegative";
      p.containsAssumptions = true;
    }
    if (doc->get("scalar_load_branch_mixture")) {
      const auto *mixture = doc->getObject("scalar_load_branch_mixture");
      if (!assumptions || p.scalarLoadNonnegative.has_value() ||
          !fields(mixture, {"pattern", "nonnegative_ctas"}))
        return fail("scalar branch mixture requires one explicit development scenario");
      auto pattern = mixture->getString("pattern");
      auto active = mixture->getInteger("nonnegative_ctas");
      if (!pattern || (*pattern != "prefix" && *pattern != "spread") ||
          !active || *active <= 0 || *active > 65536)
        return fail("invalid scalar branch mixture pattern or CTA count");
      p.scalarBranchMixture = Profile::ScalarBranchMixture{*active, *pattern == "spread"};
      p.containsAssumptions = true;
    }
    if (doc->get("valid_uniform_buffer_translation")) {
      auto enabled = doc->getBoolean("valid_uniform_buffer_translation");
      if (!enabled || (*enabled && !assumptions))
        return fail("uniform buffer translation requires an explicit valid-range development scenario");
      p.validUniformBufferTranslation = *enabled;
      p.containsAssumptions |= *enabled;
    }
    if (doc->get("refine_global_memory_order")) {
      if (!assumptions || !doc->getBoolean("refine_global_memory_order").value_or(false))
        return fail("refined global memory order requires an explicit diagnostic");
      p.refineGlobalMemoryOrder = true;
      p.containsAssumptions = true;
    }
    if (doc->get("buffer_store_drain")) {
      if (!p.refineGlobalMemoryOrder || !doc->getBoolean("buffer_store_drain").value_or(false))
        return fail("buffer store drain requires the refined global order diagnostic");
      p.bufferStoreDrain = true;
    }
    if (doc->get("indirect_buffer_read_reuse")) {
      if (!assumptions)
        return fail("indirect buffer reuse requires an explicit diagnostic");
      if (doc->getString("indirect_buffer_read_reuse") == "ideal-data") {
        p.idealIndirectBufferData = true;
      } else {
        auto *reuse = doc->getObject("indirect_buffer_read_reuse");
        Profile measured;
        if (!fields(reuse, {"source", "cases"}) || !readBufferConcurrency(*reuse, measured) ||
            llvm::any_of(measured.bufferConcurrencyPrices, [](const auto &entry) {
              const auto &key = entry.first;
              return std::get<0>(key) || std::get<2>(key) != 1 || std::get<5>(key) != "full";
            }))
          return fail("invalid independently measured indirect buffer read endpoints");
        p.indirectBufferPrices = std::move(measured.bufferConcurrencyPrices);
        p.indirectBufferSource = std::move(measured.bufferConcurrencySource);
      }
      p.containsAssumptions = true;
    }
    if (doc->get("omit_indirect_buffer_device_service")) {
      if (!assumptions || !doc->getBoolean("omit_indirect_buffer_device_service").value_or(false) ||
          p.idealIndirectBufferData)
        return fail("omitting indirect buffer device service requires an explicit traffic-only diagnostic");
      p.omitIndirectBufferDeviceService = true;
      p.containsAssumptions = true;
    }
    auto omitInvariant = doc->get("omit_grid_invariant_buffer_device_service");
    auto countInvariantOnce = doc->get("account_grid_invariant_buffer_device_service_once");
    if (omitInvariant || countInvariantOnce) {
      auto *policy = omitInvariant ? omitInvariant : countInvariantOnce;
      if (!assumptions || (omitInvariant && countInvariantOnce) ||
          !policy->getAsBoolean().value_or(false))
        return fail("grid-invariant buffer accounting requires one explicit diagnostic");
      p.invariantGridDeviceAccounting = omitInvariant ? Profile::InvariantGridDeviceAccounting::Omit
                                                      : Profile::InvariantGridDeviceAccounting::Once;
      p.containsAssumptions = true;
    }
    if (auto *revisit = doc->get("private_buffer_revisit_device_service"))
      if (!assumptions || !readPrivateBufferRevisitPrices(revisit->getAsObject(), p))
        return fail("private buffer revisit requires explicit diagnostic device fractions");
    if (doc->get("layout_exchange")) {
      if (!assumptions || !readExchangePrices(doc->getObject("layout_exchange"), p))
        return fail("layout exchange requires an explicit gfx936 engineering service table");
      p.containsAssumptions = true;
    }
    if (doc->get("row_reduction")) {
      const auto *rows = doc->getObject("row_reduction");
      if (!fields(rows, {"source"}) && !fields(rows, {"source", "cross_wave"}))
        return fail("invalid row reduction fields");
      auto source = rows->getString("source");
      if (!assumptions || !source || source->empty() ||
          (rows->get("cross_wave") && !rows->getBoolean("cross_wave").has_value()))
        return fail("row reduction requires an explicit development scenario and provenance");
      p.crossWaveRows = rows->getBoolean("cross_wave").value_or(false);
      if (p.crossWaveRows && p.sharedExchange.empty())
        return fail("cross-wave row reduction requires an LDS service table");
      p.rowReductionSource = source->str();
      p.containsAssumptions = true;
    }
    if (!readMemoryPrices(*memory, p.memoryPrices, "global", error))
      return false;
    if (doc->get("buffer_memory")) {
      auto *buffer = doc->getArray("buffer_memory");
      if (!assumptions || !buffer || buffer->empty() || buffer->size() > 10)
        return fail("buffer memory requires an explicit single-wave warm-cache scenario");
      if (!readBufferPrices(*buffer, p.bufferMemoryPrices))
        return fail("invalid buffer memory batch service fields or values");
      p.containsAssumptions = true;
    }
    if (doc->get("buffer_concurrency")) {
      auto *buffer = doc->getObject("buffer_concurrency");
      if (!assumptions || !buffer || !readBufferConcurrency(*buffer, p))
        return fail("invalid buffer concurrency scenario or batch endpoints");
      p.containsAssumptions = true;
    }
    if (p.fallbackToIsolatedBufferWave &&
        (p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
         p.hardware.resources.at("compute_units") != 80 || p.bufferMemoryPrices.empty()))
      return fail("isolated wave buffer fallback requires gfx936 Wave64 80CU and isolated buffer batch endpoints");
    if (p.interpolateResidentBufferCTAs &&
        (p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
         p.hardware.resources.at("compute_units") != 80 || !p.hasBufferAddressBasis))
      return fail("buffer residency interpolation requires gfx936 Wave64 80CU and measured address-basis endpoints");
    if (p.loopBufferIssueLookahead && p.bufferConcurrencyPrices.empty())
      return fail("loop buffer lookahead requires resident buffer concurrency prices");
    if (p.bufferBatchProgress && p.bufferConcurrencyPrices.empty())
      return fail("buffer batch progress requires concurrency endpoints");
    if (p.foldRegisterAliases && (!p.hasBufferAddressBasis ||
        p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        p.hardware.resources.at("compute_units") != 80))
      return fail("register aliases require gfx936 Wave64 80CU address-basis endpoints");
    if (doc->get("shared_buffer_read")) {
      const auto *services = doc->getObject("shared_buffer_read");
      if (!assumptions || p.bufferConcurrencyPrices.empty() || p.bufferReadWindows ||
          !fields(services, {"source", "widths"}))
        return fail("shared buffer read requires resident endpoints and an explicit unbundled scenario");
      auto source = services->getString("source");
      const auto *widths = services->getArray("widths");
      if (!source || source->empty() || !widths || widths->empty() || widths->size() > 13)
        return fail("shared buffer read requires measured widths and provenance");
      for (const auto &value : *widths) {
        auto *row = value.getAsObject();
        if (!fields(row, {"lane_bytes", "ns_per_request"}, {"packets_per_stripe"}))
          return fail("invalid shared buffer read endpoint fields");
        auto width = row->getInteger("lane_bytes");
        auto interval = row->getNumber("ns_per_request");
        auto stripe = row->get("packets_per_stripe") ?
            row->getInteger("packets_per_stripe") : std::optional<int64_t>(1);
        if (!width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
            !stripe || !llvm::is_contained({1, 2, 4}, *stripe) ||
            (*stripe != 1 && *width < 2) ||
            !interval || !std::isfinite(*interval) || *interval <= 0 ||
            !p.sharedBufferRead.emplace(std::make_pair(*width, *stripe), *interval).second)
          return fail("invalid shared buffer read width, stripe or interval");
      }
      p.sharedBufferReadSource = source->str();
      p.containsAssumptions = true;
    }
    if (doc->get("loop_buffer_address_capacity")) {
      const auto *capacity = doc->getObject("loop_buffer_address_capacity");
      if (!assumptions || p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
          !fields(capacity, {"source", "encoded_vaddr_values"}))
        return fail("loop buffer address capacity requires an explicit gfx936 Wave64 scenario");
      auto source = capacity->getString("source");
      auto values = capacity->getInteger("encoded_vaddr_values");
      if (!source || source->empty() || !values || *values <= 0 || *values > 1024 ||
          !llvm::isPowerOf2_64(*values))
        return fail("invalid direct vector address register range");
      p.loopBufferAddressCapacity = LoopBufferAddressCapacity{source->str(), *values};
      p.containsAssumptions = true;
    }
  }
  for (auto name : {"parameters","resources"})
    for (auto &entry : *doc->getObject("hardware_profile")->getObject(name))
      p.containsAssumptions |= entry.second.getAsObject()->getString("status") == "assumption";
  p.sha = digest(payload); return true;
}
// These are representation aliases in the supported blocked/slice contract.
// Nontrivial convert_layout and scalar/tensor bit packing are not on this list.
bool view(llvm::StringRef op) {
  return op == "arith.constant" || op == "tt.splat" || op == "tt.broadcast" ||
         op == "tt.expand_dims" || op == "tt.trans" || op == "tt.reshape" ||
         op == "tt.bitcast" || op == "ttg.convert_layout";
}
bool elementwise(llvm::StringRef op) {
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

std::optional<unsigned> contiguousI32WaveScan(mlir::triton::ScanOp scan) {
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
std::optional<std::string> reverseI32WaveScanKey(mlir::triton::ScanOp scan,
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

std::string ldsOrdinaryStorePriceKey(const Object &access) {
  return "lds.store|i32|waves=" +
      std::to_string(*access.getInteger("lds_store_waves")) + "|active_waves=" +
      std::to_string(*access.getInteger("lds_store_active_waves")) + "|lanes=" +
      std::to_string(*access.getInteger("lds_store_active_lanes"));
}

std::string ldsAtomicPriceKey(const Object &access, const Object &packet) {
  return "lds.atomic.add|i32|cta|relaxed|return=" +
         std::to_string(*access.getBoolean("return_value_used") ? 1 : 0) +
         "|waves=" + std::to_string(*access.getInteger("waves")) +
         "|active=" + std::to_string(*packet.getInteger("active_lanes")) +
         "|bins=" + std::to_string(*packet.getInteger("buckets")) +
         "|stride=" + std::to_string(*packet.getInteger("stride_words"));
}

std::vector<int64_t> groups(const Object &node, const Rows &values, int64_t warps) {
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

std::optional<PackedBf16AbsWiden>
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

mlir::RankedTensorType localPointwiseTensor(mlir::Operation &op) {
  if (op.getNumResults() != 1 || !elementwise(op.getName().getStringRef()))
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

// Propagate store demand only through same-shape, same-encoding pointwise SSA.
// Outside this subset the consumer may span wave boundaries or have effects.
// This describes a possible predicated execution of pure work. Physical
// ownership, load replicas, store predicates and barriers are unchanged.
llvm::DenseMap<unsigned, uint64_t> storeConsumerMasks(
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

std::vector<WaveMemoryBatches> summarizeWaveMemory(const Object &access, int64_t warps,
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

MaskedReadWriteScope inspectMaskedReadWrite(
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

std::optional<BufferReadWindow> proveBufferReadWindow(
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
std::vector<int32_t> localViewRegisters(mlir::Operation &op) {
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
void collectPackedMask(mlir::Value value, PackedMaskPlan &plan, unsigned &budget) {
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
std::map<int64_t, RegisterInputs> registerInputs(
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
};

struct OptimizedLdsExchange {
  int64_t repetitions, scratchBytes;
  bool waveSync;
  LdsTransferGeometry write, read;
};

std::optional<OptimizedLdsExchange> optimizedLdsExchange(
    mlir::RankedTensorType src, mlir::RankedTensorType dst, int64_t storageBits) {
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
  auto side = [&](const tt::LinearLayout &layout, int64_t bankRounds)
      -> std::optional<LdsTransferGeometry> {
    auto total = layout.invertAndCompose(shared);
    auto perm = tt::regPermForDivide(total, repetition, false);
    auto divided = perm ? divideRight(perm->apply(total), repetition) : std::nullopt;
    if (!divided)
      return std::nullopt;
    auto relative = divided->reshapeOuts({{offset, divided->getTotalOutDimSize()}});
    auto vector = tt::largestVectorisation(ctx, relative, storageBits).first;
    return LdsTransferGeometry{vector * storageBits / 8,
                               relative.getInDimSize(reg) / vector, bankRounds};
  };
  auto write = side(s, 1 + writeConflicts);
  auto read = side(d, 1 + readConflicts);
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
int64_t paddedBankRounds(const mlir::triton::LinearLayout &layout,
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

std::optional<SharedSide> priceSharedSide(const Profile &profile, bool read,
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

std::optional<ScanDecomposition>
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

std::optional<double> priceSynchronousSharedBatch(const Profile &profile,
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

std::optional<LayoutExchange> planLayoutExchange(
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
  auto geometry = optimizedLdsExchange(src, dst, storageBits);
  if (!geometry)
    return fail("layout exchange repetition is not register-owned");
  plan.repetitions = geometry->repetitions;
  plan.scratchBytes = geometry->scratchBytes;
  plan.waveSync = geometry->waveSync;
  auto side = [&](bool read, const LdsTransferGeometry &transfer) {
    return priceSharedSide(profile, read, transfer.laneBytes,
                           transfer.packetsPerWave, transfer.bankRounds, error);
  };
  plan.write = side(false, geometry->write);
  if (!plan.write) return std::nullopt;
  plan.read = side(true, geometry->read);
  if (!plan.read) return std::nullopt;
  return plan;
}

struct RowLdsBatch {
  int64_t transferredWords = 0;
  int64_t bankRounds = 0;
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
};

using RowPacketRegisters =
    std::map<llvm::SmallVector<int32_t>, llvm::SmallVector<int32_t>>;

RowPacketRegisters getRowPacketRegisters(const mlir::triton::LinearLayout &layout,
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

std::string waveKey(const Reduction &r,int64_t lanes,bool masked) {
  return "wave.reduce."+r.combiner+"|"+r.element+"|lanes="+std::to_string(lanes)+
      "|stride="+std::to_string(masked ? 1 : r.laneStride)+"|masked="+(masked?"1":"0");
}
bool planRowLds(mlir::RankedTensorType result, const mlir::triton::LinearLayout &layout,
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
      for (int32_t l = first; l < first + 32; ++l) {
        auto word = address(l);
        if (word < 0) continue;
        assert(word < words);
        auto &bank = banks[word % banks.size()];
        if (!llvm::is_contained(bank, word)) {
          bank.push_back(word);
          ++batch.transferredWords;
          batch.bankRounds = std::max<int64_t>(batch.bankRounds, bank.size());
        }
      }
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

bool reductionContract(mlir::triton::ReduceOp op, const Profile &profile,
                       uint64_t pointBudget, Reduction &r, std::string &error) {
  namespace ttg = mlir::triton::gpu;
  auto reject=[&](const char *s){error=s;return false;};
  if (op.getNumOperands()!=1 || op.getNumResults()!=1 || !op.getCombineOp().hasOneBlock())
    return reject("reduction requires a single input/result and combiner block");
  auto type=mlir::dyn_cast<mlir::RankedTensorType>(op.getOperand(0).getType());
  bool rowReduction = type && type.getRank() > 1 && !profile.rowReductionSource.empty();
  if (!rowReduction && (!type || type.getRank()!=1 || op.getAxis()!=0 ||
                        !op->getResult(0).getType().isIntOrFloat()))
    return reject("reduction contract currently requires rank-one input and scalar output");
  auto element=type.getElementType();
  if (!element.isF32() && !element.isInteger(32)) return reject("reduction packet dtype must be f32 or i32");
  if (!mlir::isa<ttg::BlockedEncodingAttr>(type.getEncoding()))
    return reject("reduction packet requires blocked encoding");
  auto *combiner=op.getSingleCombiner();
  if (!combiner || op.getCombineOp().front().getOperations().size()!=2)
    return reject("reduction combiner must contain exactly one binary operation");
  r.combiner=combiner->getName().getStringRef().str();r.element=element.isF32()?"f32":"i32";
  if (!(r.combiner=="arith.addf" || r.combiner=="arith.maximumf" || r.combiner=="arith.maxnumf" ||
        r.combiner=="arith.addi" || r.combiner=="arith.minsi" ||
        r.combiner=="arith.maxsi" || r.combiner=="arith.xori"))
    return reject("reduction combiner lacks a packet implementation contract");
  mlir::ReduceOpHelper helper(op);
  r.lanes=helper.getIntraWarpSizeWithUniqueData();r.waves=helper.getInterWarpSizeWithUniqueData();
  // LinearLayout has no nonzero lane basis when the entire axis is
  // register-local. The helper then returns the wave size as the offset.
  if (!rowReduction &&
      (!helper.isReduceWithinCTA() ||
       (r.lanes > 1 && helper.getThreadOffsetOnReductionAxis() != 1)))
    return reject("reduction requires a CTA-local unit lane stride");
  if (rowReduction && !helper.isReduceWithinCTA())
    return reject("row reduction requires CTA-local ownership");
  if (!r.lanes || r.lanes>64 || !r.waves || r.waves>64)
    return reject("reduction participant extent exceeds one wave per merge packet");
  r.scratchBytes=helper.getScratchSizeInBytes();
  r.localKey=r.combiner+"|tensor:"+r.element+",tensor:"+r.element+"->tensor:"+r.element;
  auto layout=ttg::toLinearLayout(type);auto *ctx=op.getContext();
  auto reg=mlir::StringAttr::get(ctx,"register"),lane=mlir::StringAttr::get(ctx,"lane");
  if (rowReduction) {
    if (!helper.isWarpSynchronous() && !profile.crossWaveRows)
      return reject("cross-wave row reduction requires a priced partial-result exchange");
    auto result = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    auto slice = result ? mlir::dyn_cast_or_null<ttg::SliceEncodingAttr>(result.getEncoding())
                        : ttg::SliceEncodingAttr{};
    if (!slice || slice.getParent() != type.getEncoding() || slice.getDim() != op.getAxis())
      return reject("row reduction requires the input layout's axis slice as result");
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
    return helper.isWarpSynchronous() ||
           planRowLds(result, layout, helper, axis, profile, pointBudget, r, error);
  }
  auto warp=mlir::StringAttr::get(ctx,"warp"),block=mlir::StringAttr::get(ctx,"block");
  std::set<int64_t> offsets;
  for (unsigned i=0;i<layout.getInDimSize(reg);++i) {
    auto coordinate=layout.apply({{reg,int32_t(i)},{lane,0},{warp,0},{block,0}}).front().second;
    if (coordinate>=0 && coordinate<type.getDimSize(0)) offsets.insert(coordinate);
  }
  if (offsets.empty())return reject("reduction local register coverage unresolved");
  r.localSteps=offsets.size()-1;
  return true;
}
struct MmacStagingPhase {
  int64_t operation;
  std::string direction;
  SharedSide service;
  double batchNs;
};

std::optional<llvm::SmallVector<MmacStagingPhase, 4>>
planMmacStagingPhases(const Profile &profile, const Object &dot,
                      const Object &placement, std::string &error) {
  auto fail = [&](llvm::StringRef why)
      -> std::optional<llvm::SmallVector<MmacStagingPhase, 4>> {
    error = why.str();
    return std::nullopt;
  };
  auto waves = *dot.getInteger("warps_per_cta");
  const auto &transport = *dot.getObject("conditional_operand_transport");
  llvm::SmallVector<MmacStagingPhase, 4> phases;
  for (const auto &entry : *placement.getArray("barriers")) {
    const auto &barrier = *entry.getAsObject();
    auto operation = *barrier.getInteger("conversion_operation");
    auto direction = *barrier.getString("before");
    const auto *operand = transport.getObject("lhs");
    if (operand->getInteger("conversion_operation") != operation)
      operand = transport.getObject("rhs");
    if (operand->getInteger("conversion_operation") != operation)
      return fail("barrier has no projected operand");
    const auto *packet = operand->getObject(direction);
    if (!packet || !packet->getBoolean("available").value_or(false))
      return fail("missing LDS geometry at an operand barrier");
    auto phase = priceSharedSide(
        profile, direction == "read", *packet->getInteger("lane_bytes"),
        *packet->getInteger("packets_per_wave"),
        *packet->getInteger("logical_bank_rounds"), error);
    if (!phase)
      return std::nullopt;
    double batchNs = 0.;
    if (!profile.synchronousBatchAnchors.empty()) {
      auto duration = priceSynchronousSharedBatch(profile, *phase, direction == "read", waves);
      if (!duration)
        return fail("synchronous CTA LDS batch outside calibrated geometry");
      batchNs = *duration;
    }
    phases.push_back({operation, direction.str(), *phase, batchNs});
  }
  return phases;
}

enum class MmacReadScenario {
  WholeBatch,
  PacketPrefix,
  SharedNarrowIssue,
  BoundedIssue,
  BoundedLayoutOrder
};

using MmacWaveOperands = std::array<std::optional<LayoutExchange>, 2>;

// These scenarios schedule one complete, synchronized iteration with its
// operands already in registers on the producer side of the conversions.
// Logical packet order is an explicit scenario for the ready times.
Object scheduleMmacConsumers(const Profile &profile, const Object &dot,
                             llvm::ArrayRef<MmacStagingPhase> phases,
                             size_t iterations, MmacReadScenario scenario,
                             const MmacWaveOperands *waveOperands = nullptr) {
  auto fail = [](llvm::StringRef reason) {
    return Object{{"available", false}, {"failure", reason.str()}};
  };
  auto warps = *dot.getInteger("warps_per_cta");
  auto price = profile.i8MmacConsumers.find(warps);
  const auto *groups = dot.getObject("operand_register_groups");
  const auto *transport = dot.getObject("conditional_operand_transport");
  if (dot.getString("service") != "i8_i32_16x16x32" ||
      price == profile.i8MmacConsumers.end() || !groups || iterations == 0)
    return fail("requires calibrated I8 groups and wave count");
  auto b = *groups->getInteger("batch_repetitions");
  auto m = *groups->getInteger("m_repetitions"), n = *groups->getInteger("n_repetitions");
  auto k = *groups->getInteger("k_groups");
  if (dot.getInteger("services_per_cta").value_or(0) > 16384 ||
      groups->getInteger("elements_per_group") != 8)
    return fail("I8 packet consumer graph exceeds its geometry budget");

  EarlyServiceGraph graph;
  graph.tasks.emplace_back();
  graph.tasks.front().label = "operands_available";
  bool layoutOrder = scenario == MmacReadScenario::BoundedLayoutOrder;
  const auto *limits =
      (scenario == MmacReadScenario::BoundedIssue || layoutOrder) &&
              profile.narrowLdsCredits
          ? &*profile.narrowLdsCredits
          : nullptr;
  bool sharedIssue = scenario == MmacReadScenario::SharedNarrowIssue || limits;
  bool fineGrained = scenario != MmacReadScenario::WholeBatch;
  for (int64_t wave = 0; wave < warps; ++wave)
    graph.resources.push_back(
        {"wave" + std::to_string(wave) + (sharedIssue ? ":issue" : ":pack_matrix"), 1});
  unsigned bank = graph.resources.size();
  if (sharedIssue)
    graph.resources.push_back({"cta:lds_bank", 1});
  auto add = [&](llvm::StringRef name, llvm::ArrayRef<unsigned> deps,
                 double latency, std::optional<unsigned> resource = std::nullopt) {
    EarlyServiceTask task;
    task.label = name.str();
    task.dependencies.assign(deps.begin(), deps.end());
    llvm::sort(task.dependencies);
    task.dependencies.erase(std::unique(task.dependencies.begin(), task.dependencies.end()),
                            task.dependencies.end());
    task.latency = latency;
    if (resource)
      task.requests.push_back({*resource, latency});
    unsigned id = graph.tasks.size();
    graph.tasks.push_back(std::move(task));
    return id;
  };
  auto barrierNs = profile.hardware.parameters.at("barrier_latency");
  struct LiveValue {
    unsigned producer, wave;
    int64_t words;
  };
  struct IssuedRead {
    unsigned issue, result, wave;
  };
  llvm::SmallVector<LiveValue> produced;
  llvm::SmallVector<IssuedRead> issuedReads;
  std::map<int64_t, llvm::SmallVector<llvm::SmallVector<unsigned>, 8>> readiness;
  unsigned previous = 0, packTasks = 0, matrixTasks = 0;
  int64_t waveExchangeBatches = 0, waveExchangeGroups = 0, wavePackedWords = 0;
  for (const auto &phase : phases) {
    auto gate = add("cta_barrier", {previous}, barrierNs);
    if (sharedIssue && phase.direction == "read" && phase.service.laneBytes == 1) {
      if (!limits && phase.service.bankRounds > 4)
        return fail("narrow LDS launch geometry outside shared-issue probes");
      double issue = profile.narrowLdsSharedIssueNs;
      double bankCost = profile.synchronousBatchSlopes[true].bankWorkNs *
                        phase.service.bankRounds * 2.;
      auto first = phase.service;
      first.groupsPerWave = 1;
      auto firstNs = priceSynchronousSharedBatch(profile, first, true, warps);
      if (!firstNs)
        return fail("narrow LDS service lacks first-position completion");
      // The one-position anchor observes all waves. Remove the modeled
      // issue and their complete bank work before assigning a return tail.
      double tail = std::max(0., *firstNs - issue - warps * bankCost);
      if (limits) {
        issue = limits->readIssueNs;
        tail = limits->returnTailNs.at(phase.service.bankRounds);
      }
      int64_t packets = phase.service.groupsPerWave;
      llvm::SmallVector<int64_t> order;
      if (layoutOrder) {
        const auto *side = transport->getObject("lhs");
        if (side->getInteger("conversion_operation") != phase.operation)
          side = transport->getObject("rhs");
        const auto *geometry = side->getObject("read");
        const auto *layout = geometry ? geometry->getArray("packet_order_from_layout") : nullptr;
        if (!layout || layout->size() != size_t(packets))
          return fail("missing full LDS layout packet order");
        llvm::SmallVector<bool> seen(packets, false);
        for (const auto &entry : *layout) {
          auto packet = entry.getAsInteger();
          if (!packet || *packet < 0 || *packet >= packets || seen[*packet])
            return fail("invalid LDS layout packet permutation");
          seen[*packet] = true;
          order.push_back(*packet);
        }
      } else {
        for (int64_t i = 0; i < packets; ++i)
          order.push_back(i);
      }
      auto &waves = readiness[phase.operation];
      waves.resize(warps);
      for (auto &wave : waves)
        wave.resize(packets);
      llvm::SmallVector<unsigned> lastIssue(warps, gate), drain;
      for (int64_t pos = 0; pos < packets; ++pos) {
        for (unsigned wave = 0; wave < unsigned(warps); ++wave) {
          llvm::SmallVector<unsigned, 2> deps{lastIssue[wave]};
          if (limits && pos >= limits->credits)
            deps.push_back(waves[wave][order[pos - limits->credits]]);
          lastIssue[wave] = add("lds_read_issue", deps, issue, wave);
          unsigned node = add("lds_read_bank", {lastIssue[wave]}, bankCost, bank);
          auto ready = add("lds_read_result", {node}, tail);
          waves[wave][order[pos]] = ready;
          produced.push_back({ready, wave, 1});
          issuedReads.push_back({lastIssue[wave], ready, wave});
          drain.push_back(ready);
        }
      }
      previous = add("lds_phase_drain", drain, 0.);
      continue;
    }
    auto end = add("lds_phase_complete", {gate}, phase.batchNs);
    previous = end;
    if (phase.direction != "read")
      continue;
    auto &waves = readiness[phase.operation];
    waves.resize(warps);
    auto prefix = phase.service;
    int64_t words = llvm::divideCeil(phase.service.laneBytes, 4);
    for (int64_t pos = 0; pos < phase.service.groupsPerWave; ++pos) {
      double delay = phase.batchNs;
      if (fineGrained) {
        prefix.groupsPerWave = pos + 1;
        auto time = priceSynchronousSharedBatch(profile, prefix, true, warps);
        if (!time)
          return fail("LDS packet prefix outside calibrated geometry");
        delay = *time;
      }
      for (unsigned wave = 0; wave < unsigned(warps); ++wave) {
        unsigned node = add("lds_read_packet_ready", {gate}, delay);
        waves[wave].push_back(node);
        produced.push_back({node, wave, words});
      }
    }
  }
  for (unsigned wave = 0; wave < unsigned(warps); ++wave) {
    std::array<llvm::SmallVector<std::array<unsigned, 2>>, 2> operands;
    for (unsigned side = 0; side < 2; ++side) {
      const auto &operand = *transport->getObject(side == 0 ? "lhs" : "rhs");
      const auto *read = operand.getObject("read");
      int64_t count = b * (side == 0 ? m : n) * k;
      if (!read) {
        if (!waveOperands || !(*waveOperands)[side])
          return fail("missing projected wave transport in the consumer timing scenario");
        // Charge the wave conversion after draining the LDS phases. Their
        // shared LGKM admission and instruction interleaving are not priced.
        unsigned ready = previous;
        for (const auto &stage : (*waveOperands)[side]->waveStages) {
          auto interval = stage.price.issue;
          ready = add(stage.mechanism, {ready}, stage.price.completion + (stage.groups - 1) * interval,
                      wave);
          graph.tasks[ready].requests.front().duration = interval * stage.groups;
          ++waveExchangeBatches;
          waveExchangeGroups += stage.groups;
        }
        for (int64_t group = 0; group < count; ++group) {
          std::array<unsigned, 2> words;
          for (auto &word : words) {
            word = add("pack_i8_word", {ready}, price->second.packWordNs, wave);
            produced.push_back({word, wave, 1});
            ++packTasks;
            ++wavePackedWords;
          }
          operands[side].push_back(words);
        }
        continue;
      }
      const auto *map = read->getArray("operand_slot_to_logical_packet");
      const auto *positions = read->getArray("operand_slot_within_logical_packet");
      auto ready = readiness.find(*operand.getInteger("conversion_operation"));
      if (!map || !positions || ready == readiness.end() ||
          map->size() != size_t(count * 8) || positions->size() != map->size())
        return fail("operand packet and register group shapes disagree");
      const auto &packetsInWave = ready->second[wave];
      auto width = *read->getInteger("lane_bytes");
      for (int64_t group = 0; group < count; ++group) {
        std::array<unsigned, 2> words;
        for (unsigned word = 0; word < words.size(); ++word) {
          unsigned start = group * 8 + word * 4;
          llvm::SmallVector<unsigned, 4> packets;
          bool direct = width >= 4 && *(*positions)[start].getAsInteger() % 4 == 0;
          for (unsigned byte = 0; byte < 4; ++byte) {
            auto packet = *(*map)[start + byte].getAsInteger();
            if (packet < 0 || size_t(packet) >= packetsInWave.size())
              return fail("operand slot does not name an available packet");
            direct &= (*map)[start] == (*map)[start + byte] &&
                      *(*positions)[start].getAsInteger() + byte ==
                          *(*positions)[start + byte].getAsInteger();
            packets.push_back(packetsInWave[packet]);
          }
          if (direct) {
            words[word] = packets.front();
          } else if (width == 1) {
            words[word] = add("pack_i8_word", packets, price->second.packWordNs, wave);
            produced.push_back({words[word], wave, 1});
            ++packTasks;
          } else {
            return fail("missing price for non-contiguous wider operand packing");
          }
        }
        operands[side].push_back(words);
      }
    }
    for (int64_t batch = 0; batch < b; ++batch)
      for (int64_t row = 0; row < m; ++row)
        for (int64_t col = 0; col < n; ++col) {
          auto chain = 0u;
          for (int64_t step = 0; step < k; ++step) {
            auto a = operands[0][(batch * m + row) * k + step];
            auto bOperand = operands[1][(batch * n + col) * k + step];
            chain = add("mmac", {chain, a[0], a[1], bOperand[0], bOperand[1]},
                        price->second.matrixNs, wave);
            ++matrixTasks;
          }
        }
  }
  auto timeline = scheduleEarlyServices(serializeEarlyServiceGraph(graph), true, true);
  if (!timeline.getBoolean("available").value_or(false))
    return fail(timeline.getString("failure").value_or("consumer schedule failed"));
  std::vector<double> start(graph.tasks.size()), finish(graph.tasks.size());
  for (const auto &entry : *timeline.getArray("tasks")) {
    const auto &row = *entry.getAsObject();
    unsigned id = *row.getInteger("id");
    start[id] = *row.getNumber("start_ns");
    finish[id] = *row.getNumber("finish_ns");
  }
  auto lastUse = finish;
  for (unsigned id = 0; id < graph.tasks.size(); ++id) {
    const auto &task = graph.tasks[id];
    if (task.label != "pack_i8_word" && task.label != "mmac")
      continue;
    for (auto dependency : task.dependencies)
      lastUse[dependency] = std::max(lastUse[dependency], start[id]);
  }
  // Count only values produced in this scenario. A completed packet is
  // counted through the issue of its last consumer. At equal timestamps
  // retain newly ready values before releasing the consumers' inputs.
  int64_t accumulatorWords = *dot.getInteger("accumulator_elements_per_lane");
  auto peakWords = [&](llvm::ArrayRef<double> acquire) {
    std::vector<std::map<double, std::pair<int64_t, int64_t>>> events(warps);
    for (auto value : produced) {
      events[value.wave][acquire[value.producer]].first += value.words;
      events[value.wave][lastUse[value.producer]].second += value.words;
    }
    int64_t peak = accumulatorWords;
    for (const auto &wave : events) {
      int64_t live = accumulatorWords;
      for (const auto &[time, counts] : wave) {
        peak = std::max(peak, live + counts.first);
        live += counts.first - counts.second;
      }
    }
    return peak;
  };
  double iterationNs = *timeline.getNumber("makespan_ns");
  llvm::StringRef description = fineGrained ? "logical_packet_prefix_ready" : "whole_read_batch_ready";
  if (sharedIssue)
    description = "separate_narrow_lds_issue_and_bank_service";
  if (limits)
    description = layoutOrder ? "bounded_layout_packet_order" : "bounded_logical_packet_order";
  Object report{{"available", true},
                {"scenario", description},
                {"iteration_ns", iterationNs},
                {"fragment_ns", iterationNs * iterations},
                {"pack_words_per_cta_iteration", packTasks},
                {"mmac_services_per_cta_iteration", matrixTasks},
                {"peak_ready_operand_and_accumulator_words_per_lane", peakWords(finish)},
                {"graph_tasks_per_iteration", int64_t(graph.tasks.size() - 1)}};
  if (sharedIssue) {
    std::vector<std::map<double, int64_t>> changes(warps);
    for (const auto &read : issuedReads) {
      ++changes[read.wave][start[read.issue]];
      --changes[read.wave][finish[read.result]];
    }
    int64_t queuedPeak = 0;
    for (const auto &wave : changes) {
      int64_t pending = 0;
      for (const auto &[time, delta] : wave) {
        pending += delta;
        queuedPeak = std::max(queuedPeak, pending);
      }
    }
    report["peak_modeled_unreturned_narrow_reads_per_wave"] = queuedPeak;
  }
  if (limits) {
    report["modeled_credits_per_wave"] = limits->credits;
    auto acquire = finish;
    for (const auto &read : issuedReads)
      acquire[read.result] = start[read.issue];
    report["peak_assigned_operand_and_accumulator_words_per_lane"] = peakWords(acquire);
  }
  if (wavePackedWords)
    report["non_lds_operand"] = Object{
        {"wave_exchange_service_batches", waveExchangeBatches},
        {"wave_exchange_groups", waveExchangeGroups}, {"packed_words", wavePackedWords},
        {"policy", "wave conversion after LDS drain, followed by explicit MMAC word packing"}};
  return report;
}
} // namespace

Object describeOptimizedLayoutExchange(mlir::RankedTensorType source,
                                       mlir::RankedTensorType destination) {
  namespace ttg = mlir::triton::gpu;
  auto fail = [](llvm::StringRef reason) {
    return Object{{"available", false}, {"failure", reason.str()}};
  };
  if (!source || !destination || !source.hasStaticShape() ||
      source.getShape() != destination.getShape() ||
      source.getElementType() != destination.getElementType() ||
      !source.getElementType().isIntOrFloat())
    return fail("requires two static layouts of the same scalar tensor");
  unsigned bits = source.getElementType().getIntOrFloatBitWidth();
  if (!llvm::is_contained({8u, 16u, 32u, 64u}, bits) ||
      !mlir::isa_and_nonnull<ttg::DistributedEncodingTrait>(source.getEncoding()) ||
      !mlir::isa_and_nonnull<ttg::DistributedEncodingTrait>(destination.getEncoding()))
    return fail("requires byte-sized distributed tensor layouts");
  auto block = mlir::StringAttr::get(source.getContext(), "block");
  if (ttg::toLinearLayout(source).getInDimSize(block) != 1 ||
      ttg::toLinearLayout(destination).getInDimSize(block) != 1)
    return fail("only single-CTA scratch conversions are projected");
  if (mlir::cvtReordersRegisters(source, destination))
    return Object{{"available", true}, {"route", "register"}};
  if (mlir::cvtNeedsWarpShuffle(source, destination))
    return fail("early retained warp-only shuffle is not priced here");
  auto geometry = optimizedLdsExchange(source, destination, bits);
  if (!geometry)
    return fail("layout exchange repetition is not register-owned");
  auto side = [](const LdsTransferGeometry &transfer) {
    return Object{{"lane_bytes", transfer.laneBytes},
                  {"packets_per_wave", transfer.packetsPerWave},
                  {"logical_bank_rounds", transfer.bankRounds}};
  };
  return Object{{"available", true},
                {"route", "generic_swizzled_lds"},
                {"cross_wave_visibility_required", !geometry->waveSync},
                {"scratch_bytes", geometry->scratchBytes},
                {"repetitions", geometry->repetitions},
                {"write", side(geometry->write)}, {"read", side(geometry->read)}};
}

Object scoreMmacOperandStaging(const Object &matrix, const Object &execution,
                               llvm::StringRef serviceProfile,
                               bool allowAssumptions) {
  auto fail = [](llvm::StringRef message) {
    return Object{{"available", false}, {"failure", message.str()}};
  };
  const auto *placement = execution.getObject("unpipelined_operand_membar");
  if (!placement || !placement->getBoolean("available").value_or(false))
    return fail(
        "requires an available unpipelined operand synchronization plan");
  Profile profile;
  std::string error;
  if (!readProfile(serviceProfile, allowAssumptions, profile, error))
    return fail(error);
  if (profile.hardware.target != "gfx936" || profile.hardware.waveSize != 64 ||
      profile.exchangeSource.empty())
    return fail("requires a calibrated gfx936 Wave64 LDS exchange profile");
  const auto &dot = *matrix.getArray("dots")->front().getAsObject();
  auto warps = *dot.getInteger("warps_per_cta");
  auto iterations = execution.getArray("dot_instances")->size();
  bool priceBatch = !profile.synchronousBatchAnchors.empty();
  auto staged = planMmacStagingPhases(profile, dot, *placement, error);
  if (!staged)
    return fail(error);
  const auto &phases = *staged;
  Array batchPhases;
  if (priceBatch)
    for (const auto &phase : phases)
      batchPhases.push_back(Object{
          {"operation", phase.operation}, {"direction", phase.direction},
          {"waves", warps}, {"lane_bytes", phase.service.laneBytes},
          {"bank_rounds", phase.service.bankRounds},
          {"packets_per_wave", phase.service.groupsPerWave},
          {"net_service_ns", phase.batchNs}});

  EarlyServiceGraph graph;
  if (!priceBatch) {
    graph.resources.push_back({"cu0:shared", 1});
    for (int64_t wave = 0; wave < warps; ++wave)
      graph.resources.push_back(
          {"cu0:wave" + std::to_string(wave) + ":lgkm_issue", 1});
  }
  if (iterations * phases.size() * (warps + 1) >= 1000000)
    return fail("matrix operand fragment exceeds the task budget");
  graph.tasks.emplace_back();
  llvm::SmallVector<unsigned, 16> previous{0};
  auto &h = profile.hardware;
  for (size_t iteration = 0; iteration < iterations; ++iteration) {
    for (const auto &phase : phases) {
      auto prefix = "iteration" + std::to_string(iteration) + ":convert" +
                    std::to_string(phase.operation) + ":" + phase.direction;
      unsigned release = graph.tasks.size();
      EarlyServiceTask barrier;
      barrier.label = prefix + ":barrier";
      barrier.dependencies.assign(previous.begin(), previous.end());
      barrier.latency = h.parameters.at("barrier_latency");
      graph.tasks.push_back(std::move(barrier));
      previous.clear();
      if (priceBatch) {
        EarlyServiceTask batch;
        batch.label = prefix + ":cta_batch";
        batch.dependencies.push_back(release);
        batch.latency = phase.batchNs;
        previous.push_back(graph.tasks.size());
        graph.tasks.push_back(std::move(batch));
        continue;
      }
      const auto &cost = phase.service;
      double issue = cost.groupsPerWave * cost.price.issue;
      double bytes = double(cost.laneBytes) * h.waveSize * cost.groupsPerWave *
                     cost.bankRounds;
      for (unsigned wave = 0; wave < unsigned(warps); ++wave) {
        EarlyServiceTask task;
        task.label = prefix + ":wave" + std::to_string(wave);
        task.dependencies.push_back(release);
        task.latency =
            cost.price.completion + (cost.groupsPerWave - 1) * cost.price.issue;
        task.requests = {{wave + 1, issue},
                         {0, bytes / h.parameters.at("shared_bandwidth")}};
        previous.push_back(graph.tasks.size());
        graph.tasks.push_back(std::move(task));
      }
    }
  }
  auto schedule = scheduleEarlyServices(graph, profile.readyResourceOrder);
  if (!schedule.getBoolean("available").value_or(false))
    return fail(
        schedule.getString("failure").value_or("operand schedule failed"));
  auto barriers = *placement->getInteger("operand_barriers_per_cta");
  Object report{
      {"available", true},
      {"scope", "single-CTA LDS operand staging with input values ready"},
      {"staging_service_time_ns", *schedule.getNumber("makespan_ns")},
      {"cta_barriers", barriers},
      {"bare_barrier_ns", barriers * h.parameters.at("barrier_latency")},
      {"critical_path_ns", *schedule.getNumber("critical_path_lower_bound_ns")},
      {"resource_demands", std::move(*schedule.get("resource_demands"))},
      {"service_tasks", int64_t(graph.tasks.size() - 1)},
      {"profile_sha256", profile.sha}};
  if (priceBatch) {
    report["price_model"] = "synchronous_cta_batch";
    report["synchronous_batch_phases"] = std::move(batchPhases);
  }
  if (!profile.i8MmacConsumers.empty()) {
    Object scenarios{
        {"scope", "one CTA including LDS, packing and MMAC with conversion producer inputs ready"},
        {"whole_batch", scheduleMmacConsumers(profile, dot, phases, iterations,
                                             MmacReadScenario::WholeBatch)},
        {"packet_ready", scheduleMmacConsumers(profile, dot, phases, iterations,
                                              MmacReadScenario::PacketPrefix)}};
    if (profile.narrowLdsSharedIssueNs > 0.)
      scenarios["shared_issue"] = scheduleMmacConsumers(
          profile, dot, phases, iterations, MmacReadScenario::SharedNarrowIssue);
    if (profile.narrowLdsCredits) {
      scenarios["bounded_issue"] = scheduleMmacConsumers(
          profile, dot, phases, iterations, MmacReadScenario::BoundedIssue);
      scenarios["bounded_layout_order"] = scheduleMmacConsumers(
          profile, dot, phases, iterations, MmacReadScenario::BoundedLayoutOrder);
    }
    report["consumer_timing_scenarios"] = std::move(scenarios);
  }
  return report;
}

Object scoreCrossDotOperandSupply(const Object &matrix,
                                  llvm::StringRef serviceProfile,
                                  bool allowAssumptions) {
  auto fail = [](llvm::StringRef reason) {
    return Object{{"available", false}, {"failure", reason.str()}};
  };
  const auto *pressure = matrix.getObject("projected_register_pressure");
  if (!matrix.getBoolean("complete").value_or(false) || !pressure ||
      !pressure->getBoolean("complete").value_or(false))
    return fail("requires a complete same-block matrix pressure projection");
  Profile profile;
  std::string error;
  if (!readProfile(serviceProfile, allowAssumptions, profile, error))
    return fail(error);
  if (profile.hardware.target != "gfx936" || profile.hardware.waveSize != 64 ||
      profile.synchronousBatchAnchors.empty())
    return fail("requires calibrated gfx936 Wave64 synchronous LDS batches");

  const auto &dots = *matrix.getArray("dots");
  llvm::DenseMap<int64_t, int64_t> wavesByDot;
  for (const auto &entry : dots) {
    const auto &dot = *entry.getAsObject();
    wavesByDot[*dot.getInteger("operation")] = *dot.getInteger("warps_per_cta");
  }
  constexpr std::array encodings{"swizzled", "unswizzled", "generic_at_consumer"};
  const double barrier = profile.hardware.parameters.at("barrier_latency");
  auto priceCopy = [&](const Object &geometry, int64_t waves) -> Object {
    if (geometry.getBoolean("available").value_or(false) &&
        geometry.getString("route") == "register")
      return Object{{"available", true}, {"ready_after_ns", 0.}};
    auto visibility = geometry.getBoolean("cross_wave_visibility_required");
    if (!geometry.getBoolean("available").value_or(false) || !visibility)
      return fail("missing LDS geometry or cross-wave visibility proof");
    Object price{{"available", true}};
    int64_t reps = geometry.getInteger("repetitions").value_or(1);
    double barrierTotal = *visibility ? (2 * reps - 1) * barrier : 0.;
    double total = barrierTotal;
    price["cta_barrier_ns"] = barrierTotal;
    price["repetitions"] = reps;
    for (auto direction : {"write", "read"}) {
      const auto &packet = *geometry.getObject(direction);
      auto width = *packet.getInteger("lane_bytes");
      auto count = *packet.getInteger("packets_per_wave");
      auto rounds = *packet.getInteger("logical_bank_rounds");
      SharedSide side{width, count, rounds, {}};
      auto ns = priceSynchronousSharedBatch(profile, side,
                                            llvm::StringRef(direction) == "read", waves);
      if (!ns)
        return fail(std::string("missing synchronous LDS ") + direction +
                    " batch, width=" + std::to_string(width) +
                    ", rounds=" + std::to_string(rounds) +
                    ", waves=" + std::to_string(waves) +
                    ", packets=" + std::to_string(count));
      price[direction] = reps * *ns;
      total += reps * *ns;
    }
    price["ready_after_ns"] = total;
    return price;
  };

  const auto &fragments = *pressure->getArray("retained_operand_fragments");
  const auto &phases = *pressure->getArray("phases");
  using AlternativeCosts = std::array<std::optional<double>, encodings.size()>;
  std::vector<AlternativeCosts> fragmentCosts;
  Array pricedFragments;
  for (const auto &entry : fragments) {
    const auto &fragment = *entry.getAsObject();
    AlternativeCosts costs;
    costs.fill(0.);
    auto originUse = *fragment.getInteger("first_matrix_use_of_origin");
    auto retained = priceCopy(*fragment.getObject("retained_conversion"),
                              wavesByDot.lookup(originUse));
    Array consumers;
    for (const auto &consumer : *fragment.getArray("just_in_time_lds_supply")) {
      const auto &use = *consumer.getAsObject();
      auto dot = *use.getInteger("operation");
      Object priced{{"operation", dot}, {"operand", *use.getString("operand")}};
      for (unsigned option = 0; option < std::size(encodings); ++option) {
        auto label = encodings[option];
        auto route = llvm::StringRef(label) == "generic_at_consumer"
                         ? retained
                         : priceCopy(*use.getObject(label), wavesByDot.lookup(dot));
        if (auto ns = route.getNumber("ready_after_ns"); ns && costs[option])
          *costs[option] += *ns;
        else
          costs[option].reset();
        priced[label] = std::move(route);
      }
      consumers.push_back(std::move(priced));
    }
    fragmentCosts.push_back(costs);
    pricedFragments.push_back(Object{
        {"origin_value", *fragment.getInteger("origin_value")},
        {"retained", std::move(retained)}, {"consumers", std::move(consumers)}});
  }

  auto scenario = [&](llvm::ArrayRef<unsigned> delayed, unsigned option) {
    llvm::DenseMap<int64_t, int64_t> releasedWords;
    std::optional<double> total = 0.;
    for (auto index : delayed) {
      const auto &fragment = *fragments[index].getAsObject();
      auto words = *fragment.getInteger("packed_fragment_words");
      for (const auto &point : *fragment.getArray("retained_from_origin_available"))
        releasedWords[*point.getAsInteger()] += words;
      if (auto ns = fragmentCosts[index][option]; ns && total)
        *total += *ns;
      else
        total.reset();
    }
    Array projected;
    int64_t peak = 0;
    for (const auto &entry : phases) {
      const auto &phase = *entry.getAsObject();
      auto dot = *phase.getInteger("operation");
      auto words = *phase.getInteger("total_packed_retaining_operands_from_origin_available")
                   - releasedWords.lookup(dot);
      peak = std::max(peak, words);
      projected.push_back(Object{{"operation", dot}, {"packed_words", words}});
    }
    Object record{{"delayed_fragments", Array(delayed)},
                  {"storage", delayed.empty() ? "retained" : encodings[option]},
                  {"projected_peak_packed_words", peak},
                  {"phase_pressure", std::move(projected)},
                  {"late_lds_timing_available", total.has_value()}};
    if (total)
      record["serial_late_lds_service_ns"] = *total;

    struct Placement {
      int64_t operation;
      // Late copies feed this dot; early copies follow their source op.
      unsigned order;
      std::string label;
      const Object *copy;
    };
    llvm::SmallVector<Placement, 16> timeline;
    for (const auto &entry : phases) {
      auto dot = *entry.getAsObject()->getInteger("operation");
      timeline.push_back({dot, 1, "dot:" + std::to_string(dot), nullptr});
    }
    for (unsigned index = 0; index < fragments.size(); ++index) {
      auto prefix = "fragment:" + std::to_string(index);
      const auto &priced = *pricedFragments[index].getAsObject();
      if (llvm::is_contained(delayed, index)) {
        for (const auto &row : *priced.getArray("consumers")) {
          const auto &use = *row.getAsObject();
          auto operation = *use.getInteger("operation");
          timeline.push_back({operation, 0, prefix + ":late",
                              use.getObject(encodings[option])});
        }
      } else {
        const auto &fragment = *fragments[index].getAsObject();
        timeline.push_back({fragment.getInteger("origin_definition").value_or(-1),
                            2, prefix + ":retained", priced.getObject("retained")});
      }
    }
    llvm::stable_sort(timeline, [](const Placement &a, const Placement &b) {
      return std::tie(a.operation, a.order) < std::tie(b.operation, b.order);
    });
    EarlyServiceGraph graph;
    auto add = [&](std::string name, double ns) {
      EarlyServiceTask task;
      task.label = std::move(name);
      task.latency = ns;
      if (!graph.tasks.empty())
        task.dependencies.push_back(graph.tasks.size() - 1);
      graph.tasks.push_back(std::move(task));
    };
    for (const auto &event : timeline) {
      if (!event.copy) {
        // Reserved consumer boundary; other kernel work is outside this timing.
        add(event.label, 0.);
        continue;
      }
      auto time = event.copy->getNumber("ready_after_ns");
      if (!time) {
        record["serial_supply_graph"] =
            fail(event.label + ": " +
                 event.copy->getString("failure").value_or("unpriced path").str());
        return record;
      }
      int64_t reps = event.copy->getInteger("repetitions").value_or(0);
      if (!reps)
        continue;
      double write = *event.copy->getNumber("write") / reps;
      double read = *event.copy->getNumber("read") / reps;
      double sync = *event.copy->getNumber("cta_barrier_ns") / (2 * reps - 1);
      for (int64_t rep = 0; rep < reps; ++rep) {
        if (rep && sync > 0.)
          add(event.label + ":reuse_barrier", sync);
        add(event.label + ":write", write);
        if (sync > 0.)
          add(event.label + ":visibility_barrier", sync);
        add(event.label + ":read", read);
      }
    }
    auto scheduled = scheduleEarlyServices(graph);
    if (auto ns = scheduled.getNumber("makespan_ns"))
      record["serial_supply_graph"] = Object{
          {"available", true}, {"service_time_ns", *ns},
          {"graph", serializeEarlyServiceGraph(graph)}};
    else
      record["serial_supply_graph"] =
          fail(scheduled.getString("failure").value_or("supply graph unavailable"));
    return record;
  };
  Array scenarios;
  scenarios.push_back(scenario({}, 0));
  for (unsigned option = 0; option < std::size(encodings); ++option) {
    llvm::SmallVector<unsigned, 8> all;
    for (unsigned index = 0; index < fragments.size(); ++index) {
      scenarios.push_back(scenario({index}, option));
      all.push_back(index);
    }
    if (all.size() > 1)
      scenarios.push_back(scenario(all, option));
  }
  return Object{{"available", true},
                {"scope", "same-block operand scenarios; one CTA, serial copies, zero-time non-copy work"},
                {"price_model", "synchronous_cta_batch"},
                {"profile_sha256", profile.sha},
                {"target_candidate_timings_used", false},
                {"spill_penalty_modeled", false},
                {"produces_kernel_ranking", false},
                {"fragment_copy_prices", std::move(pricedFragments)},
                {"scenarios", std::move(scenarios)}};
}

struct EarlyLayoutScorer::Impl {
  Profile profile;
  std::string profileError;
  bool profileValid;

  Impl(llvm::StringRef payload, bool allowAssumptions)
      : profileValid(readProfile(payload, allowAssumptions, profile, profileError)) {}
};

EarlyLayoutScorer::EarlyLayoutScorer(llvm::StringRef serviceProfile,
                                     bool allowAssumptions)
    : impl(std::make_unique<Impl>(serviceProfile, allowAssumptions)) {}

EarlyLayoutScorer::~EarlyLayoutScorer() = default;

bool EarlyLayoutScorer::serviceDemandEnabled() const {
  return impl->profileValid && impl->profile.serviceDemand;
}

Object EarlyLayoutScorer::serviceDemand(mlir::ModuleOp module, llvm::StringRef executionContext,
    llvm::StringRef stage, llvm::ArrayRef<int64_t> grid,
    const EarlyMmacOptions *matrixOptions) const {
  return serviceDemand(module, executionContext, stage, grid, matrixOptions, false);
}

Object EarlyLayoutScorer::serviceDemand(mlir::ModuleOp module, llvm::StringRef executionContext,
    llvm::StringRef stage, llvm::ArrayRef<int64_t> grid,
    const EarlyMmacOptions *matrixOptions, bool explicitLds) const {
  if (!serviceDemandEnabled() || stage != layoutTuningStage)
    return Object{{"available", false}, {"failure", "structural scoring requires a valid enabled early profile and stage"}};
  auto &profile = impl->profile;
  auto typeKey = [](mlir::Type type) {
    std::string key = mlir::isa<mlir::RankedTensorType>(type) ? "tensor:" : "scalar:";
    llvm::raw_string_ostream stream(key);
    mlir::getElementTypeOrSelf(type).print(stream);
    return key;
  };
  auto priceFor = [&](mlir::Operation *op) -> const Price * {
    std::string key = op->getName().getStringRef().str() + "|";
    for (auto [i, type] : llvm::enumerate(op->getOperandTypes()))
      key += (i ? "," : "") + typeKey(type);
    key += "->";
    for (auto [i, type] : llvm::enumerate(op->getResultTypes()))
      key += (i ? "," : "") + typeKey(type);
    auto found = profile.prices.find(key);
    return found == profile.prices.end() ? nullptr : &found->second;
  };
  auto rate = [&](mlir::Operation *op) -> std::optional<double> {
    auto *price = priceFor(op);
    return price ? std::optional<double>(price->rate) : std::nullopt;
  };
  std::optional<EarlyMmacWindowMatches> matches;
  if (profile.structuralMmacWindows)
    matches = matchEarlyMmacWindows(module, stage, grid, matrixOptions, *profile.structuralMmacWindows);
  auto window = [&](mlir::Operation *op) -> std::optional<StructuralMmacWindow> {
    auto match = matches->prices.find(op);
    return match == matches->prices.end() ? std::nullopt : std::optional(match->second);
  };
  bool complete = matches && matches->report.getBoolean("complete").value_or(false);
  auto result = scoreServiceDemand(module, executionContext, grid, profile.hardware, rate,
                                  complete ? OperationMmacWindow(window) : OperationMmacWindow(),
                                  explicitLds);
  if (matches)
    result["mmac_window_model"] = std::move(matches->report);
  if (profile.waveExposure && result.getBoolean("available").value_or(false)) {
    double floor = 0;
    auto cluster = module->getAttrOfType<mlir::IntegerAttr>("ttg.num-ctas");
    auto warps = module->getAttrOfType<mlir::IntegerAttr>("ttg.num-warps").getInt();
    if (profile.ctaTurnover && grid[1] == 1 && grid[2] == 1 && cluster && cluster.getInt() == 1 &&
        llvm::is_contained({1, 2, 4, 8}, warps) && grid[0] >= profile.ctaTurnover->minimumGridCTAs &&
        grid[0] <= profile.ctaTurnover->maximumGridCTAs)
      floor = grid[0] * profile.ctaTurnover->nsPerGridCTA;
    auto typed = [&](mlir::Operation *op) -> std::optional<EarlyWaveService> {
      if (auto *p = priceFor(op))
        return EarlyWaveService{p->latency, p->rate, profile.partitionedPipelines.count(p->pipeline) != 0};
      return std::nullopt;
    };
    auto buffer = [&](int64_t bytesPerLane) -> std::optional<double> {
      auto it = profile.bufferMemoryPrices.find({false, bytesPerLane, 1});
      return it == profile.bufferMemoryPrices.end() ? std::nullopt : std::optional<double>(it->second.completion);
    };
    applyEarlyWaveExposure(result, module, executionContext, grid, profile.hardware,
                           profile.partitionsPerCU, floor, typed, buffer);
    if (profile.readyWindow)
      result["structured_ready_window"] = describeEarlyReadyWindow(module, executionContext, profile.hardware, typed, buffer);
  }
  result["profile_payload_sha256"] = profile.sha;
  result["execution_context_sha256"] = digest(executionContext);
  return result;
}

Object scoreEarlyLayout(mlir::ModuleOp module, llvm::StringRef executionContext,
    llvm::StringRef declaredStage, llvm::StringRef profilePayload,
    llvm::ArrayRef<int64_t> grid, bool allowAssumptions, bool includeTrace,
    unsigned taskBudget, uint64_t ownershipPointBudget,
    const EarlyMmacOptions *matrixOptions, bool collectPriceKeys, double calendarLimit) {
  return EarlyLayoutScorer(profilePayload, allowAssumptions)
      .score(module, executionContext, declaredStage, grid, includeTrace,
             taskBudget, ownershipPointBudget, matrixOptions, collectPriceKeys, calendarLimit);
}

Object EarlyLayoutScorer::score(mlir::ModuleOp module,
    llvm::StringRef executionContext, llvm::StringRef declaredStage,
    llvm::ArrayRef<int64_t> grid, bool includeTrace, unsigned taskBudget,
    uint64_t ownershipPointBudget, const EarlyMmacOptions *matrixOptions,
    bool collectPriceKeys, double calendarLimit) const {
  Object result{{"schema","early-analytic-score-v1"},{"available",false},{"score_available",false},
      {"time_unit","ns"},{"model_version","per-wave-resource-calendar-v5-cu-partitions"},
      {"passes_executed",0},{"ISA_instructions_counted",false},{"learned_model_used",false},
      {"target_candidate_timings_used",false},{"backend_consistency_validated",false},
      {"hardware_performance_claimed",false}};
  std::map<BufferConcurrencyKey, std::optional<ResidentBufferInterpolation>> residencyInterpolations;
  auto reportResidencyInterpolation = [&]() {
    Array batches;
    for (const auto &[key, estimate] : residencyInterpolations) {
      if (!estimate || !estimate->waveBatches)
        continue;
      const auto &[store, width, packets, waves, ctas, lanes, order, stripe, role,
                    basis, origin, prefixColumns] = key;
      batches.push_back(Object{
          {"direction", store ? "store" : "load"}, {"lane_bytes", width}, {"packets", packets},
          {"waves_per_cta", waves}, {"active_ctas_per_cu", ctas}, {"lane_pattern", lanes},
          {"packet_order", order}, {"packets_per_stripe", stripe}, {"wave_role", role},
          {"address_basis_bytes", Array(basis)}, {"origin_phase_bytes", origin},
          {"lower_measured_ctas", estimate->lowerCTAs}, {"upper_measured_ctas", estimate->upperCTAs},
          {"lower_measured_issue_ns", estimate->lower.issue}, {"upper_measured_issue_ns", estimate->upper.issue},
          {"lower_measured_completion_ns", estimate->lower.completion}, {"upper_measured_completion_ns", estimate->upper.completion},
          {"issue_ns", estimate->price.issue}, {"completion_ns", estimate->price.completion},
          {"wave_batches", estimate->waveBatches}});
    }
    if (batches.empty())
      return false;
    result["buffer_residency_interpolation"] = Object{
        {"source", impl->profile.bufferConcurrencySource}, {"batches", std::move(batches)},
        {"policy", "linear between nearest measured resident CTA counts for an identical address basis"},
        {"target_candidate_timings_used", false}, {"deployment_eligible", false}};
    return true;
  };
  int64_t broadcastPackets = 0, broadcastRegisters = 0, broadcastSegments = 0;
  int64_t broadcastSharedPackets = 0;
  auto recordBufferRegisterAliases = [&](bool partial) {
    if (broadcastPackets)
      result["buffer_register_aliases"] = Object{
          {"physical_packets", broadcastPackets}, {"logical_registers_released", broadcastRegisters},
          {"covered_physical_segments", broadcastSegments}, {"shared_service_packets", broadcastSharedPackets},
          {"partial_schedule", partial}, {"target_candidate_timings_used", false}};
  };
  PriceKeyInventory inventory;
  auto fail = [&](llvm::StringRef message) {
    recordBufferRegisterAliases(true);
    if (collectPriceKeys) {
      inventory.block(message, -1, [] { return Object{}; });
      result["price_key_inventory"] = inventory.finish(false);
    }
    reportResidencyInterpolation();
    result["failure"] = message.str();
    return std::move(result);
  };
  auto restrictDeployment = [&](llvm::StringRef reason, bool primary = true) {
    if (!result.getArray("deployment_ineligible_reasons"))
      result["deployment_ineligible_reasons"] = Array{};
    result.getArray("deployment_ineligible_reasons")->push_back(reason.str());
    if (primary)
      result["deployment_ineligible_reason"] = reason.str();
  };
  result["pipeline_stage"]=declaredStage.str();
  if (!impl->profileValid) return fail(impl->profileError);
  const auto &profile = impl->profile;
  if (collectPriceKeys && (includeTrace || matrixOptions))
    return fail("price key inventory requires a non-matrix, non-trace invocation");
  const auto *rowActivity = profile.bufferRowActivity ? &*profile.bufferRowActivity : nullptr;
  const auto *predicateActivity = profile.groupedPredicateReads
      ? &profile.groupedPredicateReads->activity : nullptr;
  std::string error;
  if (profile.version3)
    result["model_version"] = "hcu-ownership-resource-calendar-v6";
  result["profile_payload_sha256"] = profile.sha;
  result["execution_context_sha256"] = digest(executionContext);
  result["contains_assumed_parameters"] = profile.containsAssumptions;
  constexpr unsigned maxExecutionInstances = 1000000;
  constexpr unsigned maxScheduleTasks = 4000000;
  if (grid.size() != 3 || !taskBudget || taskBudget > maxScheduleTasks)
    return fail("invalid grid/task budget");
  if (mlir::failed(mlir::verify(module)))return fail("invalid input module");
  constexpr int64_t exactSceneLimit = 65536;
  const bool canRepeatGrid = profile.repeatedGrid && !includeTrace && !profile.scalarBranchMixture;
  const int64_t gridLimit = canRepeatGrid ? maxRepeatedGridCTAs : exactSceneLimit;
  int64_t total = 1;
  for (int64_t extent : grid) {
    if (extent <= 0)
      return fail("version 1 requires positive grid extents");
    if (total > gridLimit / extent)
      return fail(canRepeatGrid ? "grid exceeds repeated scheduling event budget"
                                : "grid exceeds exact-scene budget of 65536 CTAs");
    total *= extent;
  }
  namespace tt = mlir::triton;
  auto &h = profile.hardware;
  int64_t cus = h.resources.at("compute_units");
  if (cus > 1024) return fail("CU count exceeds scheduling budget");
  Object matrixProjection;
  tt::DotOp matrixDot;
  mlir::scf::ForOp matrixLoop;
  mlir::RankedTensorType matrixResultType;
  llvm::DenseSet<mlir::Operation *> matrixOperands;
  if (matrixOptions) {
    if (matrixOptions->pipelineStages != 1 || matrixOptions->synchronousStream)
      return fail("matrix kernel scenario requires the fixed program to use one pipeline stage");
    if (total > cus)
      return fail("matrix kernel scenario requires a single CTA round");
    if (profile.synchronousBatchAnchors.empty() || profile.i8MmacConsumers.empty())
      return fail("matrix kernel scenario requires independent I8 operand staging and MMAC services");
    matrixProjection = planEarlyMmac(module, declaredStage, *matrixOptions, &matrixResultType);
    if (!matrixResultType || !matrixProjection.getBoolean("complete").value_or(false))
      return fail("matrix kernel scenario requires one projected contraction");
    module.walk([&](tt::DotOp dot) { matrixDot = dot; });
    const auto &projection = *matrixProjection.getArray("dots")->front().getAsObject();
    if (projection.getObject("replicated_wave_work"))
      return fail("matrix kernel scenario requires priced replicated wave operand supply");
    const auto *carry = projection.getObject("direct_accumulator_carry");
    matrixLoop = mlir::dyn_cast<mlir::scf::ForOp>(matrixDot->getParentOp());
    if (!matrixLoop || !carry || projection.getString("service") != "i8_i32_16x16x32")
      return fail("matrix kernel scenario requires a directly carried I8 accumulator");
    auto slot = *carry->getInteger("iter_arg");
    auto init = matrixLoop.getInitArgs()[slot].getDefiningOp<mlir::arith::ConstantOp>();
    auto data = init ? mlir::dyn_cast<mlir::DenseIntElementsAttr>(init.getValue())
                     : mlir::DenseIntElementsAttr();
    if (!data || !data.isSplat() || !data.getSplatValue<llvm::APInt>().isZero())
      return fail("matrix kernel scenario requires a zero-initialized accumulator");
    for (auto [index, value] : llvm::enumerate(matrixLoop.getResults()))
      if (int64_t(index) != slot && !value.use_empty())
        return fail("matrix kernel scenario requires a single externally used loop result");
    for (auto operand : {matrixDot.getA(), matrixDot.getB()}) {
      auto conversion = operand.getDefiningOp<tt::gpu::ConvertLayoutOp>();
      if (!conversion || !operand.hasOneUse())
        return fail("matrix kernel scenario requires exclusive operand conversions");
      matrixOperands.insert(conversion);
    }
  }
  // Reuse the execution shape across PIDs only after proving that loop bounds
  // cannot depend on PID. Bound scalar arguments and enclosing uniform IVs
  // are invariant across CTAs; data-dependent counts still fail expansion.
  bool unsupportedRegion = false, unsupportedConstant = false, nonuniformLoop = false,expensiveView=false,nonlocalConversion=false;
  llvm::DenseMap<mlir::Operation *,Reduction> reductionPlans;
  llvm::DenseMap<mlir::Operation *, LayoutExchange> exchangePlans;
  llvm::DenseMap<mlir::Operation *, std::string> waveScans;
  llvm::DenseMap<mlir::Operation *, ScanDecomposition> scanDecompositions;
  std::function<bool(mlir::Value,unsigned)> dependsOnPID = [&](mlir::Value value,unsigned depth) {
    if (depth>64) return true;
    if (auto *op=value.getDefiningOp()) {
      if (op->getName().getStringRef()=="tt.get_program_id" || op->getNumRegions()) return true;
      for (auto input : op->getOperands()) if (dependsOnPID(input,depth+1)) return true;
      return false;
    }
    auto arg=mlir::dyn_cast<mlir::BlockArgument>(value);if (!arg) return true;
    auto *owner=arg.getOwner()->getParentOp();
    if (owner->getName().getStringRef()=="tt.func") return false;
    if (auto loop=mlir::dyn_cast<mlir::scf::ForOp>(owner)) {
      if (arg.getArgNumber()!=0) return true;
      return dependsOnPID(loop.getLowerBound(),depth+1) || dependsOnPID(loop.getUpperBound(),depth+1) || dependsOnPID(loop.getStep(),depth+1);
    }
    return true;
  };
  module.walk([&](mlir::Operation *op) {
    auto name = op->getName().getStringRef();
    unsupportedRegion |= op->getNumRegions() && name != "builtin.module" && name != "tt.func" &&
                         name != "scf.for" && name != "tt.reduce" && name != "tt.scan";
    if (auto reshape=mlir::dyn_cast<mlir::triton::ReshapeOp>(op))
      expensiveView |= mlir::triton::gpu::isExpensiveView(reshape.getSrc().getType(),reshape.getType());
    if (auto convert=mlir::dyn_cast<mlir::triton::gpu::ConvertLayoutOp>(op);
        convert && !matrixOperands.contains(op)) {
      auto src = convert.getSrc().getType(), dst = convert.getType();
      if (!hasEarlyDistributedOwnership(src) || !hasEarlyDistributedOwnership(dst)) {
        nonlocalConversion = true;
      } else if (!mlir::cvtReordersRegisters(src, dst)) {
        if (profile.exchangeSource.empty()) {
          nonlocalConversion = true;
        } else if (error.empty()) {
          auto plan = planLayoutExchange(
              src, dst, convert->hasAttr(mlir::triton::HCU::AttrSharedMemPadded),
              profile, ownershipPointBudget, error);
          if (plan) exchangePlans.try_emplace(op, std::move(*plan));
        }
      }
    }
    if (auto reduce=mlir::dyn_cast<mlir::triton::ReduceOp>(op)) {
      Reduction plan;
      if (reductionContract(reduce, profile, ownershipPointBudget, plan, error))
        reductionPlans[op] = std::move(plan);
    }
    if (auto scan = mlir::dyn_cast<tt::ScanOp>(op)) {
      auto lanes = contiguousI32WaveScan(scan);
      std::optional<std::string> key;
      if (lanes && h.target == "gfx936") {
        key = scan.getReverse()
            ? reverseI32WaveScanKey(scan, *lanes, h.waveSize)
            : std::optional<std::string>("wave.scan.arith.addi|i32|lanes=" +
                                         std::to_string(*lanes) + "|stride=1");
      }
      if (key) {
        auto price = profile.prices.find(*key);
        if (scan.getReverse() && price != profile.prices.end() &&
            price->second.pipeline != "valu" && error.empty())
          error = "reverse scan service requires the vector issue pipeline";
        waveScans.try_emplace(op, std::move(*key));
      } else if (error.empty()) {
        if (profile.scanDecomposition) {
          if (auto plan = decomposeForwardScan(scan, profile, error))
            scanDecompositions.try_emplace(op, std::move(*plan));
        } else {
          error = "scan requires a priced I32 single-register wave implementation";
        }
      }
    }
    if (auto loop=mlir::dyn_cast<mlir::scf::ForOp>(op))
      nonuniformLoop |= dependsOnPID(loop.getLowerBound(),0) || dependsOnPID(loop.getUpperBound(),0) || dependsOnPID(loop.getStep(),0);
    if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(op))
      if (auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(constant.getValue())) unsupportedConstant |= !dense.isSplat();
  });
  if (unsupportedRegion) return fail("reduction or control beyond uniform for requires a priced implementation contract");
  if (!error.empty())return fail(error);
  if (expensiveView)return fail("reshape requires data movement beyond the supported view contract");
  if (nonlocalConversion)return fail("nonlocal layout conversion requires a priced backend implementation contract");
  if (unsupportedConstant) return fail("non-splat dense constant needs a constant-materialization service");
  if (matrixDot && !reductionPlans.empty())
    return fail("matrix kernel scenario requires separately scheduled reduction scratch");
  std::optional<EarlyMemoryVectorCaps> vectorCaps;
  if (profile.version3)
    vectorCaps = getEarlyMemoryVectorCaps(module);
  const auto *memoryCaps = vectorCaps ? &*vectorCaps : nullptr;
  if (const auto &addressCapacity = profile.loopBufferAddressCapacity; addressCapacity && !matrixDot) {
    auto loops = inspectEarlyLoopBufferAddresses(module, *memoryCaps);
    const bool fits = llvm::all_of(loops, [&](const auto &row) {
      return row.getAsObject()->getInteger("distinct_base_words_if_one_base_per_packet")
                 .value_or(0) <= addressCapacity->encodedVaddrValues;
    });
    result["loop_buffer_address_capacity"] = Object{
        {"source", addressCapacity->source},
        {"encoded_vaddr_values", addressCapacity->encodedVaddrValues},
        {"if_packet_bases_retained_without_folding", fits ? "fits_address_range" : "exceeds_address_range"},
        {"allocator_behavior_claimed", false},
        {"loops", std::move(loops)}};
    if (!fits)
      return fail("loop buffer addresses exceed direct VGPR range under the distinct retained packet scenario");
  }
  const bool useScalarMemory = !profile.scalarMemory.empty();
  const bool useSymbolicLoads = !profile.symbolicLoadSource.empty();
  std::array<int64_t,3> firstPID{0,0,0};
  const auto &mixture = profile.scalarBranchMixture;
  if (mixture && (matrixDot || uint64_t(mixture->nonnegativeCTAs) >= total))
    return fail("scalar branch mixture needs both CTA paths and non-matrix execution");
  std::vector<EarlyExecutionInstance> positiveInstances, negativeInstances;
  LayoutExecutionContext scalarContext(module,executionContext);
  std::optional<EarlyStaticLoopGroups> loopGroups;
  if (nonuniformLoop) {
    if (!matrixDot && !mixture && !profile.refineGlobalMemoryOrder &&
        total <= exactSceneLimit)
      loopGroups = groupEarlyStaticLoops(module, scalarContext, grid, total);
    if (!loopGroups)
      return fail("loop bounds lack a proof of independence from program ID");
  }
  if (profile.refineGlobalMemoryOrder && (scalarContext.launchGrid() != grid || mixture || matrixDot))
    return fail("refined global memory order requires the bound grid and ordinary uniform execution");
  auto expandPath = [&](std::optional<bool> nonnegative,
                        std::vector<EarlyExecutionInstance> &instances,
                        llvm::ArrayRef<int64_t> pid) {
    return expandEarlyLayoutExecution(module,executionContext,declaredStage,pid,
        std::min(taskBudget, maxExecutionInstances),ownershipPointBudget,
        h.resources.at("memory_segment_bytes"),16,true,false,
        memoryCaps,useScalarMemory,useSymbolicLoads,profile.uniformLoadGuard,
        /*inputAlreadyVerified=*/true, nonnegative, profile.validUniformBufferTranslation,
        rowActivity, matrixDot ? nullptr : &instances, profile.refineGlobalMemoryOrder,
        predicateActivity);
  };
  auto expanded = expandPath(mixture ? std::optional<bool>(true) : profile.scalarLoadNonnegative,
                             positiveInstances, firstPID);
  if (!expanded.getBoolean("available").value_or(false)) return fail(expanded.getString("failure").value_or("execution expansion failed"));
  if (profile.refineGlobalMemoryOrder)
    result["refined_global_memory_order"] = Object(*expanded.getObject("refined_global_memory_order"));
  auto cfgEdges = expanded.getInteger("uniform_cfg_edges_traversed").value_or(0);
  auto *scalarBranchScenario = expanded.getObject("scalar_load_branch_scenario");
  int64_t scalarBranchId = -1, scalarBranchCompareId = -1;
  if ((cfgEdges || scalarBranchScenario) && scalarContext.launchGrid() != grid)
    return fail("uniform CFG proof requires the scored grid to match the JIT binding");
  result["uniform_cfg_edges_traversed"] = cfgEdges;
  if (scalarBranchScenario) {
    result["scalar_load_branch_scenario"] = Object(*scalarBranchScenario);
    scalarBranchId = *scalarBranchScenario->getInteger("operation");
    scalarBranchCompareId = *scalarBranchScenario->getInteger("comparison_operation");
  }
  Object negativeExpansion;
  if (mixture) {
    if (!scalarBranchScenario)
      return fail("scalar branch mixture requires a supported data-driven branch");
    negativeExpansion = expandPath(false, negativeInstances, firstPID);
    if (!negativeExpansion.getBoolean("available").value_or(false))
      return fail(negativeExpansion.getString("failure").value_or("negative execution expansion failed"));
    auto *negative = negativeExpansion.getObject("scalar_load_branch_scenario");
    if (!negative || negative->getInteger("operation") != scalarBranchId)
      return fail("scalar branch mixture paths disagree on branch identity");
    result.erase("scalar_load_branch_scenario");
    result["scalar_load_branch_mixture"] = Object{
        {"operation", scalarBranchId}, {"pattern", mixture->spread ? "spread" : "prefix"},
        {"nonnegative_ctas", mixture->nonnegativeCTAs},
        {"negative_ctas", int64_t(total) - mixture->nonnegativeCTAs},
        {"target_load_values_used", false}};
  }
  auto &report = *expanded.getArray("scene_reports")->front().getAsObject()->getObject("analysis");
  if (report.getString("target") != "hip:"+h.target || report.getInteger("wave_size") != h.waveSize)
    return fail("module/profile target or wave mismatch");
  int64_t warps = *report.getInteger("num_warps"), resident = 0, sharedCapacity = 0;
  std::optional<LayoutExchange> matrixResultExchange;
  double matrixIterationNs = 0., matrixReturnNs = 0.;
  IDs matrixOperandIds;
  int64_t matrixDotId = -1, matrixLoopId = -1;
  if (matrixDot) {
    const auto &staticDot = *matrixProjection.getArray("dots")->front().getAsObject();
    matrixDotId = *staticDot.getInteger("operation");
    matrixLoopId = *staticDot.getObject("direct_accumulator_carry")->getInteger("loop");
    const auto &operands = *staticDot.getObject("conditional_operand_transport");
    for (auto side : {"lhs", "rhs"})
      matrixOperandIds.insert(*operands.getObject(side)->getInteger("conversion_operation"));
    auto execution = summarizeMmacExecution(module, matrixProjection, expanded, false);
    if (!execution.getBoolean("available").value_or(false))
      return fail(execution.getString("failure").value_or("matrix execution unavailable"));
    const auto *placement = execution.getObject("unpipelined_operand_membar");
    if (!placement || !placement->getBoolean("available").value_or(false))
      return fail(placement ? placement->getString("failure").value_or("matrix synchronization unavailable")
                            : "matrix synchronization unavailable");
    auto phases = planMmacStagingPhases(profile, staticDot, *placement, error);
    if (!phases)
      return fail(error);
    auto scenario = profile.narrowLdsCredits ? MmacReadScenario::BoundedLayoutOrder
                                            : MmacReadScenario::WholeBatch;
    MmacWaveOperands waveOperands;
    std::array inputs{matrixDot.getA(), matrixDot.getB()};
    for (auto [index, value] : llvm::enumerate(inputs)) {
      const auto &operand = *operands.getObject(index == 0 ? "lhs" : "rhs");
      auto route = operand.getString("if_conversion_survives");
      if (route == "lds_staging")
        continue;
      if (operand.getObject("matrix_source_alternative"))
        return fail("non-LDS matrix operand requires an unambiguous early source layout");
      auto convert = value.getDefiningOp<tt::gpu::ConvertLayoutOp>();
      auto src = mlir::cast<mlir::RankedTensorType>(convert.getSrc().getType());
      auto encoding = tt::gpu::DotOperandEncodingAttr::get(module.getContext(), index,
          matrixResultType.getEncoding(), *staticDot.getInteger("operand_k_width"));
      auto dst = mlir::RankedTensorType::get(src.getShape(), src.getElementType(), encoding);
      if (route == "register" && mlir::cvtReordersRegisters(src, dst)) {
        waveOperands[index] = LayoutExchange{};
      } else if (route == "wave_shuffle" && mlir::cvtNeedsWarpShuffle(src, dst)) {
        auto exchange = planLayoutExchange(src, dst, false, profile, ownershipPointBudget, error);
        if (!exchange || exchange->write || exchange->waveStages.empty())
          return fail("matrix wave operand: " + (error.empty() ? "unpriced wave route" : error));
        waveOperands[index] = std::move(exchange);
      } else {
        return fail("matrix operand transport differs from its early layout proof");
      }
    }
    auto core = scheduleMmacConsumers(profile, staticDot, *phases,
                                     execution.getArray("dot_instances")->size(), scenario, &waveOperands);
    if (!core.getBoolean("available").value_or(false))
      return fail(core.getString("failure").value_or("matrix core schedule unavailable"));
    matrixIterationNs = *core.getNumber("iteration_ns");
    if (!mlir::cvtReordersRegisters(matrixResultType, matrixDot.getType())) {
      matrixResultExchange = planLayoutExchange(matrixResultType, matrixDot.getType(),
                                                false, profile, ownershipPointBudget, error);
      if (!matrixResultExchange)
        return fail("matrix return conversion: " + error);
      if (matrixResultExchange->write) {
        auto write = priceSynchronousSharedBatch(profile, *matrixResultExchange->write, false, warps);
        auto read = priceSynchronousSharedBatch(profile, *matrixResultExchange->read, true, warps);
        if (!write || !read)
          return fail("matrix return conversion LDS geometry is outside the calibrated batch profile");
        auto repetitions = matrixResultExchange->repetitions;
        matrixReturnNs = repetitions * (*write + *read);
        if (!matrixResultExchange->waveSync)
          matrixReturnNs += (2 * repetitions - 1) * h.parameters.at("barrier_latency");
      } else {
        for (const auto &stage : matrixResultExchange->waveStages)
          matrixReturnNs += stage.price.completion + (stage.groups - 1) * stage.price.issue;
      }
    }
    sharedCapacity = *placement->getInteger("operand_staging_peak_bytes");
    if (matrixResultExchange)
      sharedCapacity = std::max(sharedCapacity, matrixResultExchange->scratchBytes);
    for (const auto &[op, exchange] : exchangePlans)
      sharedCapacity = std::max(sharedCapacity, exchange.scratchBytes);
    if (warps * h.waveSize > h.resources.at("max_threads_per_cta") ||
        warps > h.resources.at("max_waves_per_cu") ||
        sharedCapacity > h.resources.at("shared_bytes_per_cu"))
      return fail("matrix kernel exceeds one CTA's wave or shared-memory bounds");
    resident = 1;
    result["capacity"] = Object{{"available", true}, {"resident_ctas_per_cu", resident},
        {"shared_bytes_per_cta", sharedCapacity}, {"policy", "single-round one CTA per CU scenario"}};
    result["matrix_kernel"] = Object{{"core", std::move(core)},
        {"iterations", int64_t(execution.getArray("dot_instances")->size())},
        {"result_conversion", matrixResultExchange ? matrixResultExchange->route() : "register"},
        {"result_conversion_ns", matrixReturnNs},
        {"result_conversion_scratch_bytes", matrixResultExchange ? matrixResultExchange->scratchBytes : 0}};
  } else {
    if (!report.getBoolean("ownership_complete").value_or(false))
      return fail("complete distributed ownership required");
    auto capacity = estimateEarlyCapacity(report, profile.hardware, grid);
    if (!capacity.getBoolean("available").value_or(false)) return fail(capacity.getString("failure").value_or("capacity unavailable"));
    auto *scenarios = capacity.getObject("scenarios");
    auto *selected = scenarios ? scenarios->getObject("unpacked:current_attributes") : nullptr;
    if (!selected || !selected->getBoolean("available").value_or(false)) return fail("conservative current-attribute capacity unavailable");
    resident = *selected->getInteger("resident_ctas_per_cu");
    sharedCapacity = selected->getInteger("shared_bytes_per_cta").value_or(0);
    result["capacity"] = std::move(capacity);
  }
  result["input_sha256"] = report.getString("input_sha256")->str();
  Rows nodes,values; std::map<int64_t,std::vector<int64_t>> staticWork;
  for (auto &v : *report.getArray("nodes")) { auto *row=v.getAsObject(); nodes[*row->getInteger("id")]=row; }
  for (auto &v : *report.getArray("values")) {
    auto *row=v.getAsObject();values[*row->getInteger("id")]=row;
    if (matrixDot && row->getBoolean("ownership_available") == false &&
        !matrixOperandIds.count(row->getInteger("producer").value_or(-1)))
      return fail("matrix scenario only replaces the proved dot operand ownership");
    if (auto *counts=row->getArray("register_groups_per_wave"))
      if (counts->size()!=size_t(warps)) return fail("value encoding has a different warp extent from the launch");
  }
  for (auto &[id,node] : nodes) staticWork[id]=groups(*node,values,warps);
  llvm::DenseSet<unsigned> executedIDs;
  llvm::DenseSet<mlir::Operation *> executed;
  bool accountInvariant = profile.invariantGridDeviceAccounting != Profile::InvariantGridDeviceAccounting::Regular;
  bool accountInvariantOnce = profile.invariantGridDeviceAccounting == Profile::InvariantGridDeviceAccounting::Once;
  if (matrixDot)
    positiveInstances = readScoreInstances(*expanded.getArray("tasks"));
  if (scalarBranchScenario || accountInvariant)
    for (const auto *instances : {&positiveInstances, &negativeInstances})
      for (const auto &task : *instances)
        executedIDs.insert(task.operation);
  llvm::DenseMap<mlir::Operation *,unsigned> operationIDs;
  llvm::SmallDenseSet<unsigned, 4> registerAliasLoads;
  const auto llvmOpt = mlir::triton::tools::getStrEnv("DISABLE_LLVM_OPT");
  const bool ordinaryLLVMPipeline = (llvmOpt.empty() || llvmOpt == "0") &&
      mlir::triton::tools::getStrEnv("LLVM_PASS_PLUGIN_PATH").empty() &&
      !mlir::triton::tools::getBoolEnv("TRITON_ENABLE_ASAN");
  IDs lowRegisterWordTruncations;
  llvm::DenseSet<unsigned> ldsAliases, ldsAtomics, ldsStores;
  llvm::DenseSet<unsigned> waveCacheLoads;
  std::map<int64_t, std::string> specializedKeys;
  const bool priceDivRemPair = profile.prices.count(narrowDivRemKey.str());
  const bool priceNarrowDivision = priceDivRemPair || profile.prices.count(narrowQuotientKey.str()) ||
                                   profile.prices.count(narrowRemainderKey.str());
  const bool priceScalarSignExtendedSge = profile.prices.count(scalarSignExtendedSgeKey.str());
  auto divisionBounds = priceNarrowDivision
      ? inferEarlyDivRemBounds(module, scalarContext, grid)
      : llvm::DenseMap<mlir::Operation *, EarlyDivRemBounds>{};
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    auto id = operationIDs.size();
    operationIDs[op] = id;

    if (profile.foldRegisterAliases && ordinaryLLVMPipeline &&
        mlir::triton::hcugpu::hasFourBufferLoadRegisterReplicas(
            mlir::dyn_cast<mlir::triton::hcugpu::BufferLoadOp>(op)))
      registerAliasLoads.insert(id);
    if (executedIDs.contains(id))
      executed.insert(op);
    if (h.target == "gfx936" && mlir::isa<mlir::arith::TruncIOp>(op)) {
      auto dst = localPointwiseTensor(*op);
      if (dst && dst.getElementType().isInteger(32) &&
          mlir::getElementTypeOrSelf(op->getOperand(0)).isInteger(64))
        lowRegisterWordTruncations.insert(id);
    }
    if (auto load = mlir::dyn_cast<mlir::triton::LoadOp>(op);
        profile.retainWaveReadSegments && load && !load.getIsVolatile() &&
        load.getCache() == mlir::triton::CacheModifier::NONE &&
        load.getEvict() == mlir::triton::EvictionPolicy::NORMAL) {
      auto pointer = mlir::dyn_cast<mlir::triton::PointerType>(
          mlir::getElementTypeOrSelf(load.getPtr().getType()));
      if (pointer && pointer.getAddressSpace() == 1)
        waveCacheLoads.insert(id);
    }
    if (auto variant = earlyPointwiseServiceVariant(op); !variant.empty())
      specializedKeys.emplace(id, serviceKey(*nodes.at(id), values) + variant.str());
    if (op->getName().getStringRef() == "tle.local_pointers" && op->getNumResults() == 1) {
      auto pointer = describeEarlyLdsPointer(op->getResult(0));
      if (pointer) {
        ldsAliases.insert(operationIDs.lookup(pointer->allocation.getDefiningOp()));
        llvm::APInt constant;
        if (mlir::matchPattern(pointer->indices, mlir::m_ConstantInt(&constant)))
          ldsAliases.insert(id);
        else if (mlir::isa<mlir::RankedTensorType>(pointer->indices.getType()))
          specializedKeys.emplace(id, "lds.local_pointer|i32|word_shift");
      }
    }
    if (hasEarlyLdsAtomicContract(op))
      ldsAtomics.insert(id);
    if (hasEarlyLdsStoreContract(op))
      ldsStores.insert(id);
    if (auto found = waveScans.find(op); found != waveScans.end())
      specializedKeys.emplace(id, found->second);
    if (auto compare = mlir::dyn_cast<mlir::arith::CmpFOp>(op)) {
      auto key = serviceKey(*nodes.at(id), values) + "|predicate=" +
                 mlir::arith::stringifyCmpFPredicate(compare.getPredicate()).str();
      if (profile.prices.count(key))
        specializedKeys.emplace(id, std::move(key));
    }
    if (auto conversion = mlir::dyn_cast<tt::FpToFpOp>(op)) {
      if (auto rounding = conversion.getRounding()) {
        auto key = serviceKey(*nodes.at(id), values) + "|rounding=" +
                   tt::stringifyRoundingMode(*rounding).str();
        if (profile.prices.count(key))
          specializedKeys.emplace(id, std::move(key));
      }
    }
    if (priceScalarSignExtendedSge) {
      auto compare = mlir::dyn_cast<mlir::arith::CmpIOp>(op);
      if (compare && compare.getPredicate() == mlir::arith::CmpIPredicate::sge &&
          isSignExtendedUniformI32(compare.getLhs()) && isSignExtendedUniformI32(compare.getRhs()))
        specializedKeys.emplace(id, scalarSignExtendedSgeKey.str());
    }
    if (mlir::isa<mlir::arith::RemSIOp, mlir::arith::DivSIOp>(op)) {
      auto divisor = signedArithmeticDivisor(op->getOperand(1));
      if (!divisor.empty()) {
        auto signature = serviceKey(*nodes.at(id), values);
        if (usesNarrowSignedDivision(op, divisionBounds)) {
          auto key = signature + narrowDivisorSuffix.str();
          if (profile.prices.count(key)) {
            specializedKeys.emplace(id, std::move(key));
            return;
          }
        }
        auto key = signature + "|divisor=" + divisor;
        // A scalar i64 calculation with an explicitly sign-extended i32 input
        // and a positive i32 power-of-two divisor has a separate SALU path.
        auto numerator = op->getOperand(0).getDefiningOp<mlir::arith::ExtSIOp>();
        if (numerator && op->getOperand(0).getType().isInteger(64) &&
            numerator.getIn().getType().isInteger(32)) {
          auto power = scalarPowerOfTwo(op->getOperand(1));
          if (power && *power <= INT32_MAX) {
            auto narrow = key + "|numerator=scalar_i32_sext";
            if (profile.prices.count(narrow)) {
              specializedKeys.emplace(id, std::move(narrow));
              return;
            }
          }
        }
        if (profile.prices.count(key))
          specializedKeys.emplace(id, std::move(key));
      }
    }
    if (auto multiply = mlir::dyn_cast<mlir::arith::MulIOp>(op)) {
      std::string operand;
      if (splatSignedI32Argument(multiply.getLhs()) ||
          splatSignedI32Argument(multiply.getRhs())) {
        operand = "splat_scalar_i32_arg_sext";
      } else {
        auto constant = integerSplatPowerOfTwo(multiply.getRhs(), 64);
        if (!constant) constant = integerSplatPowerOfTwo(multiply.getLhs(), 64);
        if (constant) {
          operand = "splat_pow2_" + std::to_string(*constant);
        } else {
          constant = integerSplatValue(multiply.getRhs(), 64);
          if (!constant) constant = integerSplatValue(multiply.getLhs(), 64);
          if (constant && (*constant > 1 || *constant < -1))
            operand = "splat_i64_" + std::to_string(*constant);
        }
      }
      if (!operand.empty()) {
        auto key = serviceKey(*nodes.at(id), values) + "|operand=" + operand;
        if (profile.prices.count(key))
          specializedKeys.emplace(id, std::move(key));
      }
    }
    if (useScalarMemory) {
      if (auto extension = mlir::dyn_cast<mlir::arith::ExtFOp>(op)) {
        auto load = extension.getIn().getDefiningOp<mlir::triton::LoadOp>();
        if (load && extension.getIn().getType().isBF16() &&
            extension.getType().isF32()) {
          auto key = serviceKey(*nodes.at(id), values) +
                     (load.getMask() ? "|masked_load" : "|plain_load");
          if (profile.prices.count(key))
            specializedKeys.emplace(id, std::move(key));
        }
      }
    }
  });
  if (h.target == "gfx936" && h.waveSize == 64 &&
      (warps == 1 || warps == 2 || warps == 4 || warps == 8)) {
    auto suffix = "|consumer=masked_i64_row_index|waves=" + std::to_string(warps);
    const std::array keys = {
        "arith.cmpi|scalar:i64,scalar:i64->scalar:i1|predicate=sge_zero" + suffix,
        "arith.cmpi|scalar:i64,scalar:i64->scalar:i1|predicate=slt_entry_i32_sext" + suffix,
        "arith.andi|scalar:i1,scalar:i1->scalar:i1|operands=wave64_sgpr_masks" + suffix};
    if (llvm::all_of(keys, [&](const std::string &key) { return profile.prices.count(key); })) {
      module.walk([&](mlir::arith::AndIOp op) {
        if (auto guard = maskedIndexRangePredicate(op)) {
          for (size_t i = 0; i < guard->size(); ++i)
            specializedKeys.emplace(operationIDs.lookup((*guard)[i]), keys[std::min(i, keys.size() - 1)]);
        }
      });
    }
  }
  const bool useRegisterDependencies = !profile.registerDependencySource.empty();
  IDs scalarGuards, bundledComparisons, compareSelectMembers;
  bool pricesSharedGuard = false;
  if (profile.prices.count(scalarGuardKey.str())) {
    module.walk([&](mlir::arith::AndIOp op) {
      if (auto comparisons = scalarGuardComparisons(op)) {
        pricesSharedGuard |= !op.getResult().hasOneUse();
        scalarGuards.insert(operationIDs.lookup(op));
        for (auto *comparison : *comparisons)
          bundledComparisons.insert(operationIDs.lookup(comparison));
      }
    });
  }
  module.walk([&](mlir::arith::SelectOp op) {
    if (auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(op.getResult().getType())) {
      if (auto splat = op.getCondition().getDefiningOp<mlir::triton::SplatOp>();
          tensor.getElementType().isInteger(64) && splat && splat.getSrc().getType().isInteger(1)) {
        auto id = operationIDs.lookup(op);
        auto key = serviceKey(*nodes.at(id), values) + "|predicate=scalar_splat";
        if (profile.prices.count(key))
          specializedKeys.emplace(id, std::move(key));
      }
    }
    auto bundle = compareSelectBundle(op);
    if (!bundle)
      return;
    auto id = operationIDs.lookup(op);
    auto key = serviceKey(*nodes.at(id), values) + bundle->suffix.str();
    if (!profile.prices.count(key))
      return;
    specializedKeys.emplace(id, std::move(key));
    compareSelectMembers.insert(operationIDs.lookup(bundle->compare));
    if (bundle->widening)
      compareSelectMembers.insert(operationIDs.lookup(bundle->widening));
  });
  mlir::Block *straightLineBody = nullptr;
  mlir::Block *registerBody = nullptr;
  mlir::Block *issueOrderBody = nullptr;
  if ((profile.storeConsumerWaves || useRegisterDependencies || priceDivRemPair ||
       !profile.waveIssueOrderSource.empty()) &&
      warps > 0 && warps <= 64) {
    auto functions = module.getOps<mlir::triton::FuncOp>();
    if (std::distance(functions.begin(), functions.end()) == 1) {
      auto &body = (*functions.begin()).getBody();
      if (body.hasOneBlock()) {
        if (llvm::none_of(body.front(), [](mlir::Operation &op) {
              return op.getNumRegions() != 0;
            }))
          straightLineBody = &body.front();
        if ((profile.registerReductionInputs || !profile.waveIssueOrderSource.empty()) &&
            llvm::all_of(body.front(), [&](mlir::Operation &op) {
              return !op.getNumRegions() || reductionPlans.count(&op);
            })) {
          if (profile.registerReductionInputs)
            registerBody = &body.front();
          if (!profile.waveIssueOrderSource.empty() && !profile.loopLocalWaveIssueOrder)
            issueOrderBody = &body.front();
        }
      }
    }
  }
  if (!registerBody)
    registerBody = straightLineBody;
  std::map<int64_t, RegisterView> viewRegisters;
  llvm::SmallVector<mlir::Operation *> registerOperations;
  const bool usePacketRegisterPlan = profile.bufferBatchProgress || !registerAliasLoads.empty();
  if (usePacketRegisterPlan) {
    module.walk([&](mlir::Operation *op) {
      registerOperations.push_back(op);
      if (auto mapping = localViewRegisters(*op); !mapping.empty())
        if (auto *producer = op->getOperand(0).getDefiningOp())
          viewRegisters.emplace(operationIDs.lookup(op),
                                RegisterView{operationIDs.lookup(producer), std::move(mapping)});
    });
  } else if (useRegisterDependencies && registerBody) {
    for (auto &op : *registerBody)
      registerOperations.push_back(&op);
  }
  auto registerPlan = registerInputs(registerOperations, operationIDs, viewRegisters,
                                     usePacketRegisterPlan);
  llvm::DenseMap<int64_t, const Price *> packedBufferLoads;
  if (profile.bufferBatchProgress && rowActivity &&
      profile.prices.count(packedCompareKey.str()) && profile.prices.count(packedAndKey.str()) &&
      profile.prices.count(packedSelectKey.str()) && profile.prices.count(packedSelectAfterAndKey.str())) {
    module.walk([&](tt::hcugpu::BufferLoadOp op) {
      if (op.getOther())
        return;
      PackedMaskPlan plan;
      unsigned budget = 64;
      collectPackedMask(op.getMask(), plan, budget);
      if (plan.comparisons.empty() || !budget)
        return;
      auto selectKey = mlir::isa_and_nonnull<mlir::arith::AndIOp>(op.getMask().getDefiningOp())
          ? packedSelectAfterAndKey : packedSelectKey;
      packedBufferLoads[operationIDs.lookup(op)] = &profile.prices.at(selectKey.str());
      for (auto *compare : plan.comparisons)
        specializedKeys[operationIDs.lookup(compare)] = packedCompareKey.str();
      for (auto *intersection : plan.intersections)
        specializedKeys[operationIDs.lookup(intersection)] = packedAndKey.str();
    });
  }
  IDs bundledBf16Widenings;
  auto packedBf16AbsWiden = profile.prices.find(packedBf16AbsWidenKey.str());
  if (declaredStage == layoutTuningStage && h.target == "gfx936" && h.waveSize == 64 &&
      packedBf16AbsWiden != profile.prices.end() &&
      packedBf16AbsWiden->second.pipeline == "valu") {
    tt::HCU::ModuleAxisInfoAnalysis axes(module);
    Array bundles;
    module.walk([&](mlir::arith::ExtFOp op) {
      auto bundle = matchPackedBf16AbsWiden(op, axes, warps);
      if (!bundle)
        return;
      auto absolute = operationIDs.lookup(bundle->absolute);
      auto extension = operationIDs.lookup(op);
      if (!llvm::all_of(staticWork.at(absolute), [&](int64_t count) { return count == bundle->registers; }) ||
          staticWork.at(absolute) != staticWork.at(extension))
        return;
      specializedKeys[absolute] = packedBf16AbsWidenKey.str();
      bundledBf16Widenings.insert(extension);
      bundles.push_back(Object{{"absolute", int64_t(absolute)},
          {"included_widening", int64_t(extension)},
          {"source_load", int64_t(operationIDs.lookup(bundle->load))},
          {"base_alignment_bytes", bundle->baseAlignment},
          {"vector_elements", int64_t(bundle->vectorElements)},
          {"mask_alignment_elements", int64_t(bundle->maskAlignment)},
          {"registers_per_lane", bundle->registers}});
    });
    if (!bundles.empty())
      result["packed_bf16_abs_widen"] = std::move(bundles);
  }
  llvm::DenseSet<int64_t> orderedWaveOperations;
  auto collectOrderedWaveOperation = [&](mlir::Operation &op) {
    if (!profile.bufferConcurrencyPrices.empty() &&
        mlir::isa<tt::hcugpu::BufferLoadOp, tt::hcugpu::BufferStoreOp>(op)) {
      orderedWaveOperations.insert(operationIDs.lookup(&op));
      return;
    }
    mlir::Type address;
    if (auto load = mlir::dyn_cast<mlir::triton::LoadOp>(op))
      address = load.getPtr().getType();
    else if (auto store = mlir::dyn_cast<mlir::triton::StoreOp>(op))
      address = store.getPtr().getType();
    if (auto tensor = mlir::dyn_cast_if_present<mlir::RankedTensorType>(address)) {
      auto pointer = mlir::dyn_cast<mlir::triton::PointerType>(tensor.getElementType());
      if (pointer && pointer.getAddressSpace() == 1)
        orderedWaveOperations.insert(operationIDs.lookup(&op));
    } else if (localPointwiseTensor(op))
      orderedWaveOperations.insert(operationIDs.lookup(&op));
  };
  if (issueOrderBody)
    for (auto &op : *issueOrderBody)
      collectOrderedWaveOperation(op);
  llvm::DenseMap<int64_t, mlir::Block *> loopIssueBlocks;
  if (profile.loopLocalWaveIssueOrder)
    module.walk([&](mlir::Operation *op) {
      auto *owner = op->getParentOp();
      if (!mlir::isa_and_nonnull<mlir::scf::ForOp>(owner))
        return;
      do {
        owner = owner->getParentOp();
      } while (mlir::isa_and_nonnull<mlir::scf::ForOp>(owner));
      if (mlir::isa_and_nonnull<mlir::triton::FuncOp>(owner)) {
        loopIssueBlocks[operationIDs.lookup(op)] = op->getBlock();
        collectOrderedWaveOperation(*op);
      }
    });
  const bool waveIssueEnabled = issueOrderBody ||
      (profile.loopLocalWaveIssueOrder && !orderedWaveOperations.empty());
  struct RowInputPlan {
    int64_t producer;
    int64_t registersPerLane;
    std::vector<llvm::SmallVector<int32_t>> packets;
  };
  std::map<int64_t, RowInputPlan> rowInputPlans;
  if (profile.registerReductionInputs && registerBody) {
    for (const auto &[op, reduction] : reductionPlans) {
      if (reduction.rowPackets <= 1)
        continue;
      auto value = op->getOperand(0);
      auto *producer = value.getDefiningOp();
      if (!producer || producer->getBlock() != registerBody ||
          !(mlir::isa<mlir::triton::LoadOp>(producer) || localPointwiseTensor(*producer)))
        continue;
      auto layout = mlir::triton::gpu::toLinearLayout(mlir::cast<mlir::RankedTensorType>(value.getType()));
      auto reg = mlir::StringAttr::get(op->getContext(), "register");
      auto count = layout.getInDimSize(reg);
      auto axis = mlir::cast<mlir::triton::ReduceOp>(op).getAxis();
      auto packets = getRowPacketRegisters(layout, op->getContext(), axis);
      if (int64_t(packets.size()) != reduction.rowPackets ||
          llvm::any_of(packets, [&](const auto &entry) {
            return int64_t(entry.second.size()) != reduction.localSteps + 1;
          }))
        continue;
      auto producerId = operationIDs.lookup(producer);
      registerPlan[producerId].count = count;
      RowInputPlan plan{producerId, count, {}};
      for (auto &[_, registers] : packets)
        plan.packets.push_back(std::move(registers));
      rowInputPlans.emplace(operationIDs.lookup(op), std::move(plan));
    }
  }
  std::map<int64_t, int64_t> pairedDivRem;
  if (straightLineBody && priceDivRemPair) {
    for (auto it = straightLineBody->begin(); it != straightLineBody->end(); ++it) {
      auto *first = &*it;
      bool quotient = mlir::isa<mlir::arith::DivSIOp>(first);
      if ((!quotient && !mlir::isa<mlir::arith::RemSIOp>(first)) ||
          !usesNarrowSignedDivision(first, divisionBounds) || first->getResult(0).use_empty())
        continue;
      auto next = std::next(it);
      if (next == straightLineBody->end() ||
          !(quotient ? mlir::isa<mlir::arith::RemSIOp>(*next) : mlir::isa<mlir::arith::DivSIOp>(*next)) ||
          next->getResult(0).use_empty() ||
          first->getResult(0).getType() != next->getResult(0).getType() ||
          !llvm::equal(first->getOperands(), next->getOperands()))
        continue;
      int64_t primary = operationIDs.lookup(first), secondary = operationIDs.lookup(&*next);
      specializedKeys[primary] = narrowDivRemKey.str();
      pairedDivRem.emplace(secondary, primary);
      it = next;
    }
  }
  std::map<int64_t, LayoutExchange> exchanges;
  for (auto &[op, plan] : exchangePlans)
    exchanges.emplace(operationIDs.lookup(op), std::move(plan));
  Array exchangeRows;
  bool hasLdsExchange = false;
  for (const auto &[id, plan] : exchanges) {
    Object row{{"operation", id}, {"route", plan.route()}};
    if (plan.write) {
      hasLdsExchange = true;
      if (plan.scratchBytes > sharedCapacity)
        return fail("layout exchange allocation disagrees with shared capacity");
      auto side = [](const SharedSide &phase) {
        Object result{{"lane_bytes", phase.laneBytes}, {"groups_per_wave", phase.groupsPerWave},
                      {"bank_rounds", phase.bankRounds}};
        if (phase.rawBankRounds) {
          result["peak_logical_bank_rounds"] = phase.rawBankRounds;
          result["dynamic_padding_address"] = phase.paddingAddress.has_value();
        }
        return result;
      };
      row["write"] = side(*plan.write);
      row["read"] = side(*plan.read);
      row["repetitions"] = plan.repetitions;
      row["scratch_bytes"] = plan.scratchBytes;
      row["scope"] = plan.waveSync ? "wave" : "cta";
      row["synchronization_points"] = 2 * plan.repetitions - 1;
      row["cta_barriers"] = plan.waveSync ? 0 : 2 * plan.repetitions - 1;
      if (plan.padded) {
        row["unpadded_row_stride_elements"] = plan.rowStride;
        row["padding_per_row_elements"] = plan.paddingElements;
      }
    } else {
      Array stages;
      for (const auto &stage : plan.waveStages)
        stages.push_back(Object{{"mechanism", stage.mechanism}, {"word_groups_per_wave", stage.groups}});
      row["stages"] = std::move(stages);
    }
    exchangeRows.push_back(std::move(row));
  }
  if (!profile.exchangeSource.empty())
    result["layout_exchange"] = Object{{"source", profile.exchangeSource},
        {"geometry_source", "LinearLayout, native shuffle decomposition and HCU LDS scratch geometry"},
        {"exact_instruction_count", false}, {"operations", std::move(exchangeRows)}};
  // For the sign scenario the expansion identifies the executed operations
  // for every CTA. Prove translation only for those accesses, while keeping
  // residency based on the entire statically compiled kernel.
  const auto *memoryScope = scalarBranchScenario ? &executed : nullptr;
  bool gridMemoryReusable = !loopGroups && ldsAtomics.empty() && ldsStores.empty() &&
      proveEarlyGridMemoryGeometry(module, scalarContext, grid,
      h.resources.at("memory_segment_bytes"), 16, useScalarMemory, memoryScope,
      profile.validUniformBufferTranslation);
  unsigned memoryPeriod = gridMemoryReusable ? 1 : 0;
  if (!loopGroups && ldsAtomics.empty() && ldsStores.empty() &&
      !memoryPeriod && profile.periodicMemoryGeometry) {
    memoryPeriod = proveEarlyPeriodicGridMemoryGeometry(module, scalarContext, grid,
        h.resources.at("memory_segment_bytes"), 16, useScalarMemory,
        profile.uniformLoadGuard, memoryScope, profile.validUniformBufferTranslation);
    gridMemoryReusable = memoryPeriod == 1;
  }
  result["grid_memory_geometry_reuse_proved"] = gridMemoryReusable;
  if (profile.periodicMemoryGeometry && memoryPeriod)
    result["grid_memory_period_x"] = int64_t(memoryPeriod);
  llvm::DenseSet<int64_t> invariantGridReads;
  if (accountInvariant && gridMemoryReusable && !mixture && !scalarBranchScenario) {
    for (auto *op : proveEarlyInvariantGridBufferReads(module, scalarContext, grid,
             h.resources.at("memory_segment_bytes"), executed))
      invariantGridReads.insert(operationIDs.lookup(op));
  }
  llvm::DenseMap<int64_t, PrivateRevisitRead> privateRevisitReads;
  if (profile.privateBufferRevisit && gridMemoryReusable && !mixture && !scalarBranchScenario &&
      !matrixDot && !profile.bufferReadWindows) {
    for (const auto &[op, address] : proveEarlyAffineBufferReads(module, scalarContext,
             h.resources.at("memory_segment_bytes"))) {
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(op->getParentOp());
      if (loop && !invariantGridReads.contains(operationIDs.lookup(op)))
        privateRevisitReads.try_emplace(operationIDs.lookup(op), PrivateRevisitRead{
            address, loop->getBlock(), operationIDs.lookup(loop)});
    }
  }
  std::map<int64_t,Reduction> reductions;Array reductionRows;
  bool hasCrossWaveRows = false;
  for (auto &[op,r]:reductionPlans) {
    if (scalarBranchScenario && !executed.contains(op))
      continue;
    int64_t id=operationIDs.lookup(op);reductions[id]=r;
  }
  for (auto &[id,r]:reductions) {
    Array keys;
    if (r.localSteps)keys.push_back(r.localKey);
    if (r.lanes>1)keys.push_back(waveKey(r,r.lanes,false));
    if (r.waves>1)keys.push_back(waveKey(r,r.waves,true));
    for (const auto &key : keys) {
      const bool missing = !profile.prices.count(key.getAsString()->str());
      if (collectPriceKeys)
        inventory.add("semantic_services", Array{key}, missing,
                      Object{{"operation", id}, {"semantic", "tt.reduce"}});
      else if (missing)
        return fail("missing typed reduction service: " + key.getAsString()->str());
    }
    Object row{{"operation",id},{"strategy","hcu-rank-one-local-wave-shared-v1"},
        {"local_serial_combines",r.localSteps},{"lanes_per_wave_group",r.lanes},
        {"unique_waves",r.waves},{"lane_stride",r.laneStride},{"scratch_bytes",r.scratchBytes},
        {"services",std::move(keys)},{"barriers",int64_t(r.waves>1?2:0)},
        {"geometry_source","pure ReduceOpHelper and LinearLayout; no lowering"},
        {"implementation_committed",false}};
    if (r.rowPackets) {
      row["strategy"] = r.rowLds.empty() ? "hcu-wave-local-row-packets-v1"
                                        : "hcu-cta-row-packets-lds-v1";
      row["register_packets_per_wave"] = r.rowPackets;
      row["simultaneous_rows_per_packet"] = r.rowsPerPacket;
      row["physical_waves"] = warps;
      row["profile_source"] = profile.rowReductionSource;
    }
    if (!r.rowLds.empty()) {
      hasCrossWaveRows = true;
      if (r.rowLds.size() != size_t(warps) || r.scratchBytes > sharedCapacity)
        return fail("row reduction LDS plan disagrees with launch ownership or shared capacity");
      auto counts = [](const std::vector<RowLdsBatch> &batches) {
        Array result;
        for (const auto &batch : batches)
          result.push_back(Object{{"transferred_words", batch.transferredWords},
                                  {"bank_rounds", batch.bankRounds}});
        return result;
      };
      Array waves;
      for (const auto &wave : r.rowLds)
        waves.push_back(Object{{"partial_store", counts(wave.partialStores)},
                               {"partial_read", counts(wave.partialLoads)},
                               {"merged_store", counts(wave.mergedStores)},
                               {"result_read", counts(wave.resultLoads)}});
      row["wave_lds_batches"] = std::move(waves);
    }
    reductionRows.push_back(std::move(row));
  }
  result["reduction_implementations"]=std::move(reductionRows);
  std::map<int64_t, ScanDecomposition> scans;
  Array scanRows;
  bool hasScanScratch = false;
  for (const auto &[op, scan] : scanDecompositions) {
    if (scalarBranchScenario && !executed.contains(op))
      continue;
    auto id = int64_t(operationIDs.lookup(op));
    if (scan.scratchBytes > sharedCapacity)
      return fail("scan scratch disagrees with the current shared capacity");
    hasScanScratch |= scan.ldsRead.has_value();
    scans.emplace(id, scan);
  }
  for (const auto &[id, scan] : scans)
    scanRows.push_back(Object{{"operation", id},
        {"strategy", scan.ldsRead ? "hcu-wave-prefix-with-lds-carry"
                                 : "hcu-wave-prefix-with-register-carry"},
        {"elements_per_thread_chunk", scan.elementsPerChunk}, {"chunks_per_thread", scan.chunks},
        {"lanes_along_axis", scan.lanes}, {"lane_stride", scan.laneStride},
        {"waves_along_axis", scan.axisWaves}, {"parallel_rows_per_wave", scan.rowsPerWave},
        {"scratch_bytes", scan.scratchBytes}, {"scan_axis_blocks", scan.axisBlocks},
        {"measured_wave_prefix_endpoint", scan.measuredPrefix.has_value()},
        {"cta_barriers_inside_scan", scan.ldsRead ? 1 : 0}});
  if (!scanRows.empty()) {
    result["scan_decomposition"] = Object{
        {"implementation", "HCU blocked scan geometry from ScanLoweringHelper"},
        {"pricing", "BW1000 prefix, wave exchange, LDS and typed VALU profiles"},
        {"operations", std::move(scanRows)}};
    restrictDeployment("decomposed-scan-services-unvalidated");
  }
  std::map<int64_t, IDs> scratchReuseBefore;
  if (profile.scratchReuseBarriers && warps > 1 &&
      llvm::none_of(nodes, [](const auto &entry) {
        return entry.second->getString("operation") == "scf.for";
      })) {
    // Capacity analysis already computed scratch offsets from immutable early
    // types. A scratch operation starts with a write and ends with a read.
    // Follow the HCU Membar scratch rule for overlapping intervals in a
    // straight-line body. An internal CTA barrier clears earlier intervals.
    auto *shared = report.getObject("resources")->getObject("shared_plan");
    std::map<int64_t, std::pair<int64_t, int64_t>> intervals;
    for (const auto &value : *shared->getArray("scenarios")) {
      const auto &scenario = *value.getAsObject();
      if (scenario.getString("name") != "current_attributes")
        continue;
      for (const auto &request : *scenario.getArray("scratch_requests")) {
        const auto &row = *request.getAsObject();
        auto start = *row.getInteger("offset");
        intervals.emplace(*row.getInteger("operation"),
                          std::make_pair(start, start + *row.getInteger("bytes")));
      }
      break;
    }
    IDs pending;
    for (auto &[id, node] : nodes) {
      if (node->getString("operation") == "ttg.local_barrier")
        pending.clear();
      auto interval = intervals.find(id);
      if (interval == intervals.end())
        continue;
      auto exchange = exchanges.find(id);
      auto reduction = reductions.find(id);
      auto scan = scans.find(id);
      bool ldsExchange = exchange != exchanges.end() && exchange->second.write.has_value();
      bool ldsReduction = reduction != reductions.end() && reduction->second.waves > 1;
      bool ldsScan = scan != scans.end() && scan->second.ldsRead.has_value();
      if (!ldsExchange && !ldsReduction && !ldsScan) {
        scratchReuseBefore.clear();
        break;
      }
      auto [start, end] = interval->second;
      bool overlap = llvm::any_of(pending, [&](int64_t prior) {
        auto [priorStart, priorEnd] = intervals.at(prior);
        return start < priorEnd && priorStart < end;
      });
      if (overlap)
        scratchReuseBefore.emplace(id, pending);
      if (overlap || ldsReduction || ldsScan || (ldsExchange && !exchange->second.waveSync))
        pending.clear();
      pending.insert(id);
    }
  }
  if (profile.scratchReuseBarriers) {
    Array rows;
    for (const auto &[id, pending] : scratchReuseBefore) {
      Array dependencies;
      for (auto prior : pending)
        dependencies.push_back(prior);
      rows.push_back(Object{{"before_operation", id},
                            {"prior_scratch_operations", std::move(dependencies)}});
    }
    result["scratch_reuse_barriers"] = std::move(rows);
  }
  const auto &primaryScenes = *expanded.getArray("scene_reports");
  int64_t freshMemoryAnalyses=*expanded.getInteger("fresh_memory_access_analyses");
  int64_t dynamicScenes = int64_t(total) * int64_t(primaryScenes.size());
  if (mixture) {
    freshMemoryAnalyses += *negativeExpansion.getInteger("fresh_memory_access_analyses");
    dynamicScenes = mixture->nonnegativeCTAs * int64_t(primaryScenes.size()) +
                    (int64_t(total) - mixture->nonnegativeCTAs) *
                        int64_t(negativeExpansion.getArray("scene_reports")->size());
  }
  if (loopGroups) {
    dynamicScenes = int64_t(primaryScenes.size()) * loopGroups->groupSizes.front();
    result["static_loop_groups"] = Object{
        {"classes", int64_t(loopGroups->groupSizes.size())}, {"grid_ctas", total},
        {"shared_loop_bounds_and_steps", true}, {"runtime_tensor_contents_used", false}};
  }
  result["uniform_loop_control_priced"] = !loopGroups;
  const int64_t slotCount = cus * resident;
  // In the current memory scenarios, all cache discounts are operation-local
  // within one CTA. A proved x-phase class preserves a slot's service graph
  // if advancing one resident ring preserves x or its residue. At x wrap a
  // ring may remain aligned only when the width also divides into phases.
  const bool residentPhasesRepeat = memoryPeriod > 1 &&
      (slotCount % grid[0] == 0 ||
       (slotCount % memoryPeriod == 0 &&
        (grid[0] % memoryPeriod == 0 || (grid[1] == 1 && grid[2] == 1))));
  const bool repeatGrid = canRepeatGrid && total > slotCount &&
                          (gridMemoryReusable || residentPhasesRepeat);
  if (total > exactSceneLimit && !repeatGrid)
    return fail("grid exceeds exact-scene budget of 65536 CTAs without a reusable CTA template");
  int64_t generatedCTAs = repeatGrid ? slotCount : int64_t(total);
  if (canRepeatGrid && !repeatGrid && memoryPeriod > 1 &&
      !profile.readyResourceOrder && !matrixDot && !loopGroups) {
    // A longer cycle can preserve both the resident slot and the proved
    // memory class when a single resident ring changes the address phase.
    // If x wraps out of phase, preserve x itself across the cycle.
    const int64_t phaseCycle =
        (grid[1] == 1 && grid[2] == 1) || grid[0] % memoryPeriod == 0
            ? int64_t(memoryPeriod)
            : grid[0];
    const int64_t cycle = std::lcm(slotCount, phaseCycle);
    if (cycle < generatedCTAs)
      generatedCTAs = cycle;
  }
  result["scheduled_cta_templates"] = generatedCTAs;
  const int64_t rings = int64_t(total) / generatedCTAs;
  const int64_t tail = int64_t(total) % generatedCTAs;
  // A repeated ring covers every resident slot on every CU. Since the grid
  // exceeds this ring, all CUs also have the same resident buffer window.
  // With invariant geometry, resident slot number is the only template key.
  const bool shareResidentTemplates = repeatGrid && cus > 1 && gridMemoryReusable &&
                                      !profile.readyResourceOrder && !matrixDot;
  // Some masks and indirect addresses need a proof at each CTA. Reuse
  // completed graphs for those CTAs only after exact structural comparison.
  const bool internCTATasks = canRepeatGrid && !repeatGrid && !gridMemoryReusable &&
                              total > slotCount && !profile.readyResourceOrder && !matrixDot;
  auto bufferResidents = [&](int64_t cu) {
    int64_t offset = cus - 1 - cu;
    if (profile.bufferWindowPolicy == "all-ctas-floor")
      offset = 0;
    if (profile.bufferWindowPolicy == "all-ctas-ceiling")
      offset = cus - 1;
    return std::clamp((int64_t(total) + offset) / cus, int64_t{1}, resident);
  };
  auto isMemoryService = [](llvm::StringRef name) {
    return name == "tt.load" || name == "tt.store" ||
           name == "hcug.buffer_load" || name == "hcug.buffer_store";
  };
  auto isRepresentationOnly = [&](llvm::StringRef name, int64_t operation) {
    return view(name) || ldsAliases.count(operation) || bundledComparisons.count(operation) ||
           compareSelectMembers.count(operation) || lowRegisterWordTruncations.count(operation) ||
           bundledBf16Widenings.count(operation);
  };
  if (!collectPriceKeys && !mixture && !matrixDot && !internCTATasks && !loopGroups) {
    // Each materialized CTA has an admission and completion. Ordinary
    // non-forwarding elementwise operations and memory operations retain a
    // result node per wave, including waves that do no physical work.
    int64_t waveInstances = llvm::count_if(positiveInstances, [&](const auto &instance) {
      auto name = instance.name;
      auto operation = instance.operation;
      return isMemoryService(name) || (elementwise(name) && !pairedDivRem.count(operation) &&
                                      !isRepresentationOnly(name, operation));
    });
    int64_t templates = shareResidentTemplates ? resident : generatedCTAs;
    int64_t minimumTasks = templates * (2 + warps * waveInstances);
    if (minimumTasks > taskBudget) {
      result["minimum_scheduled_tasks"] = minimumTasks;
      return fail("whole-kernel semantic service task budget exceeded");
    }
  }
  // A fixed execution shape and invariant address geometry give the same
  // service graph for the first resident CTA on each CU. Slot, partition
  // selection and the number of active CTAs per visited CU are also equal.
  const bool singleRoundTemplate = !includeTrace && !mixture && !matrixDot &&
                                   gridMemoryReusable && total > 1 && total <= cus;
  llvm::SmallVector<unsigned> ctaEnds;
  std::vector<EarlyRepeatedSlot> sharedSlots(shareResidentTemplates ? generatedCTAs : 0);
  std::vector<EarlyRepeatedSlot> exactCTAs;
  std::map<std::vector<uint64_t>, CTATaskTemplate> ctaTemplates;
  if (internCTATasks)
    exactCTAs.reserve(generatedCTAs);
  std::vector<llvm::SmallVector<unsigned, 16>> localTemplateResources(shareResidentTemplates ? resident : 0);
  int64_t virtualTaskCount = 0;
  int64_t aliasedForwardingTasks = 0;
  llvm::DenseSet<int64_t> translatedBufferOps;
  bool hasIndirectBufferLoad = false;
  int64_t idealIndirectRequests = 0;
  int64_t measuredIndirectRequests = 0;
  int64_t omittedIndirectDeviceBytes = 0;
  int64_t invariantDeviceBytes = 0;
  int64_t bufferStoreDrainEdges = 0;
  EarlyServiceGraph graph;
  graph.issueEdges = profile.requestsPerWave != 0 || profile.bufferReadWindows.has_value();
  auto &tasks = graph.tasks;
  llvm::StringMap<unsigned> resourceIDs;
  auto resource = [&](llvm::StringRef name, unsigned channels = 1) {
    auto [it, inserted] = resourceIDs.try_emplace(name, graph.resources.size());
    if (inserted) graph.resources.push_back({name.str(), channels});
    return it->second;
  };
  using Services = llvm::SmallVector<EarlyServiceRequest, 2>;
  using Holds = llvm::SmallVector<unsigned, 1>;
  auto task = [&](llvm::StringRef label, const auto &deps, double latency, Services services,
                  const IDs &issueDeps = {}, Holds holds = {}) {
    int64_t id = tasks.size();
    EarlyServiceTask row;
    if (includeTrace) row.label = label.str();
    row.latency = latency;
    row.dependencies.assign(deps.begin(), deps.end());
    if (graph.issueEdges) row.issueDependencies.assign(issueDeps.begin(), issueDeps.end());
    row.requests = std::move(services);
    row.holds = std::move(holds);
    tasks.push_back(std::move(row));
    return id;
  };
  auto service = [&](llvm::StringRef name, double duration) {
    return EarlyServiceRequest{resource(name), duration};
  };
  std::map<std::pair<int64_t,int64_t>,int64_t> slotFinish;
  std::map<std::string,int64_t> coverage; Array ctaRows;
  std::map<std::pair<bool, int64_t>, int64_t> requestCounts, bufferRequestCounts;
  std::map<BufferConcurrencyKey, int64_t> bufferConcurrentBatches;
  std::map<CompactBufferKey, int64_t> compactBufferBatches;
  std::map<StaticBufferKey, int64_t> staticBufferBatches;
  std::map<std::tuple<bool, int64_t, int64_t>, int64_t> isolatedBufferBatches;
  std::map<std::string, int64_t> scalarRequestCounts;
  int64_t scalarMaskDispatches = 0, scalarMaskRequests = 0;
  int64_t provedActiveScalarDispatches = 0;
  std::map<int64_t, int64_t> omittedGroups;
  llvm::DenseMap<unsigned, uint64_t> consumerMasks;
  std::map<std::pair<const Object *, int64_t>, std::vector<WaveMemoryBatches>> reusableMemoryBatches;
  const bool periodicGeometry = memoryPeriod > 1;
  std::array<std::vector<std::vector<Array>>, 2> phaseMemory;
  if (periodicGeometry) {
    phaseMemory[1].resize(memoryPeriod);
    if (mixture)
      phaseMemory[0].resize(memoryPeriod);
  }
  int64_t cacheReplicaBytes = 0;
  int64_t packetCount = 0;
  std::array<int64_t, 2> sharedGlobalPackets{};
  int64_t sharedBufferReadPackets = 0;
  int64_t sharedStripedBufferReadPackets = 0;
  int64_t symbolicRequests = 0, symbolicSegments = 0, exactAnchorRequests = 0;
  int64_t uniformGuardedLoads = 0, uniformGuardedRequests = 0;
  int64_t signedPrefixLoads = 0, signedPrefixRequests = 0;
  int64_t rowActivityLoads = 0, rowActivitySegments = 0, rowActivityRequests = 0;
  int64_t groupedLoads = 0, groupedSegments = 0, groupedRequests = 0, groupedFills = 0;
  int64_t provedGroupedLoads = 0, matchingGroupedLoads = 0;
  int64_t rowPrefixLoads = 0;
  int64_t releasedLoadPackets = 0, fragmentedWaveOps = 0, computeFragments = 0;
  int64_t bufferProgressPackets = 0, bufferLocalInputs = 0, forwardedViews = 0;
  int64_t packedOffsetSelections = 0;
  int64_t releasedRowPackets = 0;
  int64_t addedWaveIssueEdges = 0;
  bool usedBufferAddressBasis = false;
  MaskedReadWriteScope maskedReadWriteScope;
  EarlyAccessCache memoryAccessCache;
  memoryAccessCache.priceKeysOnly = collectPriceKeys;
  // Shared scalar guards can make previously unavailable event scoring reach
  // an expensive per-CTA geometry sweep. Bound the new work independently of
  // how many of the resulting service graphs can be interned later.
  if (pricesSharedGuard && !collectPriceKeys) {
    memoryAccessCache.remainingOwnershipPoints = ownershipPointBudget;
    // In a straight-line nonperiodic grid, each unconditional tensor access
    // must enumerate its physical ownership again for every fresh CTA scene.
    // Refuse provably oversized sweeps before spending the full budget.
    if (!gridMemoryReusable && !periodicGeometry && !mixture && !loopGroups &&
        !cfgEdges && !matrixDot && primaryScenes.size() == 1 && generatedCTAs > 1) {
      const uint64_t freshCTAs = generatedCTAs - 1;
      const uint64_t pointsPerCTA = ownershipPointBudget / freshCTAs;
      uint64_t points = 0;
      for (auto func : module.getOps<tt::FuncOp>()) {
        if (func.getBody().empty())
          continue;
        for (auto &op : func.getBody().front()) {
          auto access = tt::HCU::describeMemoryAccess(&op);
          if (!access)
            continue;
          auto type = mlir::dyn_cast<mlir::RankedTensorType>(access->payload.getType());
          if (!type || !type.hasStaticShape() || !type.getElementType().isIntOrFloat() ||
              !hasEarlyDistributedOwnership(type))
            continue;
          auto layout = tt::gpu::toLinearLayout(type);
          auto dim = [&](llvm::StringRef name) {
            return uint64_t(layout.getInDimSize(mlir::StringAttr::get(module.getContext(), name)));
          };
          if (dim("block") != 1)
            continue;
          const uint64_t capacity = pointsPerCTA - points;
          const uint64_t lanes = dim("lane"), waves = dim("warp"), registers = dim("register");
          if (registers > capacity / lanes / waves) {
            result["fresh_memory_geometry_ctas"] = int64_t(freshCTAs);
            return fail("whole-kernel memory geometry ownership budget exceeded");
          }
          points += registers * lanes * waves;
        }
      }
    }
  }
  std::optional<BufferReadWindow> readWindow;
  const int64_t segmentBytes = h.resources.at("memory_segment_bytes");
  using PriceIt = std::map<std::string, Price>::const_iterator;
  llvm::DenseMap<std::pair<int64_t, llvm::StringRef>, std::pair<std::string, PriceIt>> semanticPrices;
  auto lookupSemanticPrice = [&](int64_t opId, llvm::StringRef name) -> const auto & {
    const auto &node = *nodes.at(opId);
    auto specialized = specializedKeys.find(opId);
    const bool loopControl = name == "scf.for.enter" || name == "scf.for.iteration" || name == "scf.for.exit";
    auto [cached, added] = semanticPrices.try_emplace({opId, name});
    auto &[key, price] = cached->second;
    if (added) {
      if (scalarGuards.count(opId))
        key = scalarGuardKey.str();
      else if (specialized != specializedKeys.end())
        key = specialized->second;
      else if (loopControl)
        key = name.str()+"|"+typeKey(*values.at(*node.getArray("inputs")->front().getAsInteger()));
      else
        key = serviceKey(node,values);
      if (bundledComparisons.count(opId))
        key += "|scalar_guard_member";
      if (compareSelectMembers.count(opId))
        key += "|compare_select_member";
      if (bundledBf16Widenings.count(opId))
        key += "|packed_bf16_abs_widen_member";
      if (lowRegisterWordTruncations.count(opId))
        key += "|low_register_word";
      if (opId == scalarBranchId || opId == scalarBranchCompareId)
        key += "|scalar_load_sign";
      price = profile.prices.find(key);
    }
    return cached->second;
  };
  // Some request builders reserve a conservative task count before emitting
  // nodes. Check the largest such count at the last replicated CTA as well.
  size_t taskHighWatermark = 0;
  size_t currentCTAStart = 0;
  auto exceedsTaskBudget = [&](size_t size) {
    taskHighWatermark = std::max(taskHighWatermark, size);
    if (internCTATasks)
      return size - currentCTAStart > taskBudget;
    return size > taskBudget;
  };
  llvm::DenseMap<unsigned, double> privateRevisitDiscounts;
  llvm::DenseSet<std::pair<int64_t, llvm::StringRef>> inspectedSemantic;
  std::set<const Object *> inspectedMemory;
  std::set<std::tuple<bool, unsigned, int64_t>> inspectedAccessClasses;
  std::array<std::vector<std::optional<EarlyLayoutScenario>>, 2> inventorySceneTemplates;
  const bool reuseInventoryScenarios =
      collectPriceKeys && !loopGroups && scalarContext.launchGrid() == grid;
  struct GroupExpansion {
    std::vector<EarlyExecutionInstance> instances;
    Object analysis;
  };
  std::vector<std::unique_ptr<GroupExpansion>> groupedExpansions(
      loopGroups ? loopGroups->groupSizes.size() : 0);
  auto groupRemaining = loopGroups ? loopGroups->groupSizes : std::vector<unsigned>{};
  int64_t inspectedCTATemplates = 0;
  double privateRevisitSavedBytes = 0.;
  int64_t privateRevisitConsideredBytes = 0;
  for (int64_t cta = 0; cta < generatedCTAs; ++cta) {
    const int64_t cu = cta % cus, slot = (cta / cus) % resident;
    if (shareResidentTemplates && cu != 0) {
      if (collectPriceKeys)
        continue;
      int64_t first = cta - cu;
      auto &entry = sharedSlots[cta];
      entry.begin = sharedSlots[first].begin;
      entry.end = sharedSlots[first].end;
      auto destination = "cu" + std::to_string(cu) + ":";
      for (unsigned id : localTemplateResources[slot]) {
        const auto &spec = graph.resources[id];
        // resource() can reallocate the vector holding spec.
        auto name = destination + llvm::StringRef(spec.name).drop_front(llvm::StringRef("cu0:").size()).str();
        entry.resources[id] = resource(name, spec.channels);
      }
      continue;
    }
    // A spread mixture has exactly the same endpoint counts as a prefix
    // mixture, with nonnegative CTAs distributed in x-fast launch order.
    bool nonnegative = !mixture ||
        (mixture->spread
             ? (cta + 1) * mixture->nonnegativeCTAs / int64_t(total) !=
                  cta * mixture->nonnegativeCTAs / int64_t(total)
             : cta < mixture->nonnegativeCTAs);
    std::array<int64_t,3> pid{cta % grid[0],(cta/grid[0]) % grid[1],cta/(grid[0]*grid[1])};
    const Object *ctaAnalysis = nonnegative ? &expanded : &negativeExpansion;
    const auto *ctaInstances = nonnegative ? &positiveInstances : &negativeInstances;
    std::unique_ptr<GroupExpansion> lastUse;
    bool ownsMemoryScene = !cta;
    if (loopGroups) {
      const unsigned group = loopGroups->groupOfCTA[cta];
      if (group) {
        auto &cached = groupedExpansions[group];
        if (!cached) {
          cached = std::make_unique<GroupExpansion>();
          cached->analysis = expandPath(profile.scalarLoadNonnegative, cached->instances, pid);
          if (!cached->analysis.getBoolean("available").value_or(false))
            return fail(cached->analysis.getString("failure").value_or(
                "static loop group expansion failed"));
          freshMemoryAnalyses += *cached->analysis.getInteger("fresh_memory_access_analyses");
          const auto *groupScenes = cached->analysis.getArray("scene_reports");
          dynamicScenes += int64_t(groupScenes->size()) * loopGroups->groupSizes[group];
          ownsMemoryScene = true;
        }
        ctaAnalysis = &cached->analysis;
        ctaInstances = &cached->instances;
        // The operation names in the instances belong to the analysis.
        // Keep that analysis alive through the group's last CTA.
        if (!--groupRemaining[group])
          lastUse = std::move(cached);
      }
    }
    const auto &path = *ctaAnalysis;
    const auto &instances = *ctaInstances;
    const auto &sceneReports = *path.getArray("scene_reports");
    const auto &pathReport = *sceneReports.front().getAsObject()->getObject("analysis");
    const int64_t occurrences = shareResidentTemplates
        ? rings * cus + std::clamp(tail - cta, int64_t{0}, cus)
        : rings + (cta < tail);
    auto memoryDemand = [&](Services &services, int64_t segments, int64_t replicas,
                            int64_t *adjustedDeviceBytes = nullptr,
                            std::optional<double> revisitDiscount = std::nullopt) {
      auto primaryBytes = (segments - replicas) * segmentBytes;
      double chargedBytes = primaryBytes;
      if (adjustedDeviceBytes) {
        *adjustedDeviceBytes += occurrences * primaryBytes;
        // Amortize the first CTA's data across equal task templates without
        // assuming a physical issue order or modeling the first miss latency.
        chargedBytes = adjustedDeviceBytes == &invariantDeviceBytes && accountInvariantOnce
            ? chargedBytes / total : 0.;
      }
      if (revisitDiscount && !adjustedDeviceBytes) {
        privateRevisitConsideredBytes += occurrences * primaryBytes;
        double saved = chargedBytes * *revisitDiscount;
        privateRevisitSavedBytes += occurrences * saved;
        chargedBytes -= saved;
      }
      if (chargedBytes)
        services.push_back(service("global_device", chargedBytes / h.parameters.at("global_bandwidth")));
      if (replicas) {
        cacheReplicaBytes += occurrences * replicas * segmentBytes;
        services.push_back(service("replicated_read_cache", replicas * segmentBytes / profile.replicaReadBandwidth));
      }
    };
    unsigned phase = periodicGeometry ? pid[0] % memoryPeriod : 0;
    // The normal grid proof preserves geometry within each phase. Search
    // only one representative per phase, scalar path and resident count.
    const int64_t activeBufferCTAs = bufferResidents(cu);
    if (collectPriceKeys && (gridMemoryReusable || periodicGeometry) &&
        !inspectedAccessClasses.emplace(nonnegative, phase, activeBufferCTAs).second)
      continue;
    bool useInitialMemory = ownsMemoryScene || gridMemoryReusable || (periodicGeometry && !phase);
    std::vector<Array> transientMemory;
    auto &dynamicAccesses = periodicGeometry ? phaseMemory[nonnegative][phase] : transientMemory;
    bool computeGeometry = !useInitialMemory && dynamicAccesses.empty();
    if (computeGeometry)
      dynamicAccesses.resize(sceneReports.size());
    std::vector<Rows> accesses(sceneReports.size());
    for (unsigned sceneIndex=0;sceneIndex<sceneReports.size();++sceneIndex) {
      auto &sceneRow=*sceneReports[sceneIndex].getAsObject();
      auto &analysis=*sceneRow.getObject("analysis");
      auto *accessRows=analysis.getArray("memory_accesses");
      auto reference=sceneRow.getInteger("memory_scene_index");
      if (reference)
        accessRows = useInitialMemory ? pathReport.getArray("memory_accesses") : &dynamicAccesses[*reference];
      else if (!useInitialMemory) {
        if (computeGeometry) {
          EarlyLayoutScenario scene;
          auto decodeScenario = [&] {
            auto scenario = Object(*analysis.getObject("scenario"));
            scenario["program_id"] = Array{pid[0], pid[1], pid[2]};
            return readEarlyLayoutScenario(module, scalarContext, operationIDs, executionContext,
                                           encode(std::move(scenario)), scene, error);
          };
          if (reuseInventoryScenarios) {
            auto &templates = inventorySceneTemplates[nonnegative];
            templates.resize(sceneReports.size());
            auto &cached = templates[sceneIndex];
            if (!cached) {
              if (!decodeScenario())
                return fail(error);
              cached = scene;
            } else {
              // The entry guard rejected PID-dependent loop bounds and
              // steps. The scored grid matches the validated bound grid.
              scene = *cached;
              scene.programId = pid;
            }
          } else if (!decodeScenario()) {
            return fail(error);
          }
          auto &rows = dynamicAccesses[sceneIndex];
          rows = analyzeEarlyAccess(module, scalarContext, operationIDs,
              h.resources.at("memory_segment_bytes"), ownershipPointBudget, 16, scene, true,
              memoryCaps, useScalarMemory, useSymbolicLoads, profile.uniformLoadGuard, false,
              profile.validUniformBufferTranslation, rowActivity, predicateActivity,
              &memoryAccessCache);
          if (memoryAccessCache.ownershipBudgetExhausted) {
            result["fresh_memory_ownership_points"] = int64_t(
                ownershipPointBudget - *memoryAccessCache.remainingOwnershipPoints);
            return fail("whole-kernel memory geometry ownership budget exceeded");
          }
          ++freshMemoryAnalyses;
        }
        accessRows=&dynamicAccesses[sceneIndex];
      }
      for (auto &v : *accessRows) { auto *row=v.getAsObject(); accesses[sceneIndex][*row->getInteger("operation")]=row; }
    }
    auto sceneAccess = [&](const EarlyExecutionInstance &instance) -> const Object * {
      auto &scene = accesses.at(instance.scene);
      auto found = scene.find(instance.operation);
      return found == scene.end() ? nullptr : found->second;
    };
    if (!collectPriceKeys && cta == 0 && !privateRevisitReads.empty())
      privateRevisitDiscounts = provePrivateBufferRevisits(*profile.privateBufferRevisit, instances,
          accesses, privateRevisitReads, grid, total, warps, h.waveSize, segmentBytes);
    if (!collectPriceKeys && predicateActivity && profile.scalarBF16Mask)
      maskedReadWriteScope.include(inspectMaskedReadWrite(instances, accesses, scalarContext));
    if (cta == 0 && profile.bufferReadWindows && !mixture && !matrixDot &&
        gridMemoryReusable && total <= unsigned(cus)) {
      readWindow = proveBufferReadWindow(*profile.bufferReadWindows, instances, accesses, total,
                                         warps, scalarContext);
      if (readWindow)
        result["buffer_read_window"] = Object{
            {"source", profile.bufferReadWindows->source},
            {"packets_per_wave", int64_t(readWindow->packetAt.size())},
            {"words_per_segment", readWindow->wordsPerSegment},
            {"unique_waves", readWindow->uniqueWaves},
            {"pointer_roots", readWindow->pointerRoots},
            {"argument_roots_assumed_disjoint", !readWindow->storageDisjoint},
            {"scalar_contract_checked", profile.bufferReadWindows->requireScalarContract},
            {"per_request_mask_offset", readWindow->perRequestMaskOffset},
            {"storage_disjoint_proved", readWindow->storageDisjoint},
            {"issue_ns", readWindow->endpoint.issue},
            {"completion_ns", readWindow->endpoint.completion},
            {"result_readiness", profile.bufferReadWindows->drain ? "batch-drain" : "uniform-progress"},
            {"separate_memory_service_charged", false},
            {"packet_timing_measured", false}};
    }
    if (!collectPriceKeys && profile.storeConsumerWaves && straightLineBody &&
        (cta == 0 || !gridMemoryReusable)) {
      consumerMasks = storeConsumerMasks(*straightLineBody, operationIDs, accesses.front(), warps);
      for (auto [secondary, primary] : pairedDivRem)
        consumerMasks[primary] |= consumerMasks.lookup(secondary);
    }
    std::map<std::pair<const Object *, int64_t>, std::vector<WaveMemoryBatches>> dynamicMemoryBatches;
    auto &memoryBatches = (gridMemoryReusable || periodicGeometry) ?
        reusableMemoryBatches : dynamicMemoryBatches;
    if (collectPriceKeys) {
      inspectedMemory.clear();
      for (auto [instanceIndex, instance] : llvm::enumerate(instances)) {
        const int64_t opId = instance.operation;
        auto name = instance.name;
        auto witness = [&] {
          return Object{{"cta", cta}, {"operation", opId}, {"semantic", name.str()},
                        {"scene", int64_t(instance.scene)}, {"waves_per_cta", warps},
                        {"active_ctas_per_cu", activeBufferCTAs}};
        };
        if (ldsStores.count(opId)) {
          const auto *access = sceneAccess(instance);
          if (!access || !access->getBoolean("available").value_or(false)) {
            inventory.block(access ? access->getString("reason").value_or("no ordinary LDS store geometry").str()
                                   : "no ordinary LDS store geometry", opId, witness);
            continue;
          }
          auto key = ldsOrdinaryStorePriceKey(*access);
          inventory.add("semantic_services", Array{key}, !profile.prices.count(key), witness());
          continue;
        }
        if (ldsAtomics.count(opId)) {
          auto *access = sceneAccess(instance);
          if (!access || !access->getBoolean("available").value_or(false)) {
            auto reason = access ? access->getString("reason").value_or("no LDS atomic geometry")
                                 : "no LDS atomic geometry";
            inventory.block(reason.str(), opId, witness);
            continue;
          }
          for (const auto &packet : *access->getArray("lds_atomic_packets")) {
            auto key = ldsAtomicPriceKey(*access, *packet.getAsObject());
            inventory.add("semantic_services", Array{key}, !profile.prices.count(key), witness());
          }
          continue;
        }
        if (!isMemoryService(name)) {
          if (isRepresentationOnly(name, opId) || name == "ttg.local_barrier" ||
              pairedDivRem.count(opId) || exchanges.count(opId) || reductions.count(opId) ||
              scans.count(opId) || !inspectedSemantic.insert({opId, name}).second)
            continue;
          if (!elementwise(name) && !specializedKeys.count(opId) &&
              !name.starts_with("scf.for.") && name != "cf.cond_br" && name != "cf.br") {
            inventory.block("unpriced semantic operation: " + name.str(), opId, witness);
            continue;
          }
          const auto &[key, price] = lookupSemanticPrice(opId, name);
          inventory.add("semantic_services", Array{key}, price == profile.prices.end(), witness());
          continue;
        }
        if (readWindow && readWindow->packetAt.count(instanceIndex))
          continue;
        const auto &scene = accesses.at(instance.scene);
        auto access = scene.find(opId);
        if (access == scene.end() || !access->second->getBoolean("available").value_or(false)) {
          inventory.block("unresolved memory access", opId, [&] {
            auto detail = witness();
            if (access != scene.end())
              detail["access_reason"] = access->second->getString("reason").value_or("unknown").str();
            return detail;
          });
          continue;
        }
        const auto &row = *access->second;
        if (!inspectedMemory.insert(&row).second)
          continue;
        const bool store = name == "tt.store" || name == "hcug.buffer_store";
        const bool buffer = name == "hcug.buffer_load" || name == "hcug.buffer_store";
        const auto elements = row.getInteger("vector_elements").value_or(0);
        const auto width = elements * row.getInteger("element_bytes").value_or(0);
        auto globalKey = [&](int64_t bytes) {
          inventory.add("global_memory", Array{Object{{"direction", store ? "store" : "load"},
                                                       {"lane_bytes", bytes}}},
                        !profile.memoryPrices.count({store, bytes}), witness());
        };
        if (auto signature = row.getString("scalar_memory")) {
          if (const auto *mask = row.getObject("scalar_bf16_runtime_mask")) {
            if (!profile.scalarBF16Mask || !mask->getBoolean("nonzero_fill").value_or(false)) {
              inventory.block("runtime scalar BF16 mask has no matching service contract", opId, witness);
              continue;
            }
            inventory.add("scalar_bf16_mask", Array{Object{{"waves_per_cta", warps},
                                                           {"active_ctas_per_cu", activeBufferCTAs}}},
                          !profile.scalarBF16Mask->endpoints.count({warps, activeBufferCTAs}), witness());
          } else {
            inventory.add("scalar_memory", Array{signature->str()},
                          !profile.scalarMemory.count(signature->str()), witness());
            if (store || *signature == "load_bf16" || *signature == "load_bf16_masked")
              globalKey(*row.getInteger("element_bytes"));
          }
          continue;
        }
        if (!buffer) {
          if (profile.version3 && !profile.memoryPrices.empty() &&
              row.getInteger("active_element_slots").value_or(0) > 0)
            globalKey(width);
          continue;
        }
        if (row.getObject("buffer_grouped_predicate")) {
          const auto &endpoints = profile.groupedPredicateReads->endpoints;
          inventory.add("buffer_concurrency.grouped_predicate_reads", Array{Object{
              {"lane_bytes", width}, {"waves_per_cta", warps}, {"active_ctas_per_cu", activeBufferCTAs}}},
              !endpoints.count({width, warps, activeBufferCTAs}), witness());
          const std::string key = "arith.select|tensor:i1,tensor:i32,tensor:i32->tensor:i32";
          inventory.add("semantic_services", Array{key}, !profile.prices.count(key), witness());
          continue;
        }
        if (profile.bufferConcurrencyPrices.empty()) {
          const auto batches = row.getInteger("access_batches").value_or(0);
          if (total != 1 || warps != 1 ||
              !row.getBoolean("buffer_reference_instructions").value_or(false) || batches > 32 ||
              row.getInteger("active_element_slots") != batches * elements * h.waveSize) {
            inventory.block("isolated buffer service needs the dense unmasked single-wave reference", opId, witness);
            continue;
          }
          if (batches)
            inventory.add("buffer_memory", Array{Object{{"direction", store ? "store" : "load"},
                      {"lane_bytes", width}, {"packets", batches}}},
                      !profile.bufferMemoryPrices.count({store, width, batches}), witness());
          continue;
        }
        const auto *translation = row.getObject("buffer_uniform_translation");
        const bool measuredIndirect = translation && !store && !profile.indirectBufferPrices.empty();
        if (translation && !store && (measuredIndirect || profile.idealIndirectBufferData ||
            profile.omitIndirectBufferDeviceService) &&
            translation->getBoolean("descriptor_range_conditioned").value_or(true)) {
          inventory.block("indirect data pricing requires a proved descriptor range", opId, witness);
          continue;
        }
        auto proof = bufferLookupGeometry(profile, row, store, width, warps, activeBufferCTAs,
                                          measuredIndirect, /*inventory=*/true);
        Object physicalGeometry;
        useBufferRegisterAliases(registerAliasLoads.contains(opId), row, store, width,
                                      warps, activeBufferCTAs, profile, proof, physicalGeometry);
        auto bufferWitness = [&] {
          auto detail = describeBufferProof(proof, cta, opId, name, width, warps, activeBufferCTAs);
          detail["scene"] = int64_t(instance.scene);
          return detail;
        };
        if (proof.compact) {
          if (measuredIndirect) {
            inventory.block("measured indirect read requires a matching full-wave endpoint", opId, bufferWitness);
            continue;
          }
          inventory.buffer(inventory.compactBuffers, *proof.compact, "buffer_concurrency.compact_cases", false, [&] {
            const auto &[isStore, laneBytes, residents, masks, basis, origin] = *proof.compact;
            Array waveMasks;
            for (auto mask : masks)
              waveMasks.push_back(llvm::utohexstr(mask, true));
            Object key{{"direction", isStore ? "store" : "load"}, {"lane_bytes", laneBytes},
                       {"active_ctas_per_cu", residents}, {"wave_masks", std::move(waveMasks)}};
            if (!basis.empty())
              key["address_basis"] = Object{{"lane_basis_bytes", Array(basis)},
                  {"wave_basis_bytes", Array{}}, {"packet_basis_bytes", Array{}}, {"origin_phase_bytes", origin}};
            return Array{std::move(key)};
          }, bufferWitness);
          continue;
        }
        if (proof.exact) {
          const bool haveStatic = profile.staticBufferPrices.count(*proof.exact);
          if (haveStatic || !proof.provedOrdinary()) {
            inventory.buffer(inventory.staticBuffers, *proof.exact, "buffer_concurrency.static_packet_cases", !haveStatic, [&] {
              const auto &[isStore, laneBytes, waves, packets, residents, offsets] = *proof.exact;
              return Array{Object{{"direction", isStore ? "store" : "load"}, {"lane_bytes", laneBytes},
                  {"waves_per_cta", waves}, {"packets", packets}, {"active_ctas_per_cu", residents},
                  {"offsets", Array(offsets)}}};
            }, bufferWitness);
            continue;
          }
        }
        if (!proof.provedOrdinary()) {
          inventory.block("buffer concurrency requires a proved lane predicate and adjacent packet geometry", opId, bufferWitness);
          continue;
        }
        llvm::SmallDenseSet<llvm::StringRef, 4> roles;
        for (int64_t wave = 0; wave < warps; ++wave) {
          if (!roles.insert(bufferWaveRole(*proof.lanes, wave, warps, proof.canonicalWaveMask)).second)
            continue;
          auto key = proof.key(store, width, warps, activeBufferCTAs, wave);
          if (!supportsBufferPriceKey(profile, key)) {
            inventory.block("buffer geometry lies outside the supported price key format", opId, bufferWitness);
            continue;
          }
          bool haveOrdinary = profile.bufferConcurrencyPrices.count(key);
          const bool eitherOrder = proof.eitherOrder();
          std::optional<BufferConcurrencyKey> alternate;
          if (eitherOrder) {
            alternate = key;
            std::get<6>(*alternate) = "packet-major";
          }
          const bool missing = !haveOrdinary && (!alternate || !profile.bufferConcurrencyPrices.count(*alternate));
          inventory.buffer(inventory.ordinaryBuffers, std::make_pair(key, eitherOrder), "buffer_concurrency.cases", missing, [&] {
            Array keys{bufferPriceKey(key)};
            if (alternate)
              keys.push_back(bufferPriceKey(*alternate));
            return keys;
          }, bufferWitness);
          if (measuredIndirect) {
            const auto &selected = (!haveOrdinary && alternate) ? *alternate : key;
            inventory.buffer(inventory.indirectBuffers, selected, "buffer_concurrency.indirect_cases",
                !profile.indirectBufferPrices.count(selected), [&] { return Array{bufferPriceKey(selected)}; }, bufferWitness);
          }
        }
      }
      ++inspectedCTATemplates;
      if (singleRoundTemplate)
        break;
      continue;
    }
    std::string sharedMemoryResource;
    if (!profile.sharedGlobalMemory.empty())
      sharedMemoryResource = "cu" + std::to_string(cu) +
          (profile.sharedReadWrite ? ":global_memory_shared" : ":global_load_shared");
    const auto sharedBufferReadResource = profile.sharedBufferRead.empty() ? std::string()
        : "cu" + std::to_string(cu) + ":buffer_load_shared";
    struct PipelineResources {
      bool partitioned = false;
      int64_t partitions = 1;
      std::array<std::optional<unsigned>, 16> ids;
    };
    llvm::StringMap<PipelineResources> computeResources;
    auto computeService=[&](const Price &price,int64_t wave,int64_t count) {
      if (price.pipeline == "wave_predicate_issue") {
        std::string name = "cu" + std::to_string(cu) + ":slot" + std::to_string(slot) +
            ":wave" + std::to_string(wave) + ":predicate_issue";
        double interval = double(h.waveSize) / price.rate;
        return std::make_pair(interval, EarlyServiceRequest{resource(name), count * interval});
      }
      auto [entry, added] = computeResources.try_emplace(price.pipeline);
      auto &pipeline = entry->second;
      if (added && profile.partitionedPipelines.count(price.pipeline)) {
        pipeline.partitioned = true;
        pipeline.partitions = profile.partitionsPerCU;
      }
      auto partition = (slot * warps + wave) % pipeline.partitions;
      auto &id = pipeline.ids[partition];
      if (!id) {
        std::string name = "cu" + std::to_string(cu) + ":";
        if (pipeline.partitioned)
          name += "partition" + std::to_string(partition) + ":";
        id = resource(name + price.pipeline);
      }
      double interval=double(h.waveSize)*pipeline.partitions/price.rate;
      return std::make_pair(interval,EarlyServiceRequest{*id,count*interval});
    };
    currentCTAStart = tasks.size();
    IDs beginDeps;
    if (!internCTATasks)
      if (auto found = slotFinish.find({cu,slot}); found != slotFinish.end())
        beginDeps.insert(found->second);
    int64_t begin = task("cta"+std::to_string(cta)+":admit",beginDeps,0.,{});
    using WaveResults = llvm::SmallVector<int64_t, 4>;
    std::vector<WaveResults> mapped;
    mapped.reserve(instances.size());
    std::vector<int64_t> terminal;
    terminal.reserve(std::min<size_t>(instances.size() * warps, taskBudget));
    IDs priorScratchUsers;
    std::map<int64_t, IDs> scratchResults;
    std::map<std::pair<int64_t, int64_t>, RegisterReadiness> registerReady;
    llvm::SmallVector<int64_t, 16> waveIssueTail;
    std::vector<llvm::SmallVector<int64_t, 16>> bufferIssuePrefixes(
        profile.loopBufferIssueLookahead ? warps : 0);
    mlir::Block *waveIssueBlock = nullptr;
    llvm::SmallVector<int64_t, 8> readWindowTail(readWindow ? warps : 0, -1);
    int64_t lastBufferStore = -1;
    if (waveIssueEnabled)
      waveIssueTail.assign(warps, -1);
    auto appendWaveIssue = [&](int64_t wave, int64_t id, double releaseDelay) {
      auto &tail = waveIssueTail[wave];
      auto &node = tasks[id];
      if (tail >= 0 && !llvm::is_contained(node.dependencies, unsigned(tail)) &&
          !llvm::is_contained(node.issueDependencies, unsigned(tail))) {
        node.issueDependencies.push_back(tail);
        addedWaveIssueEdges += occurrences;
      }
      node.issueReleaseDelay = releaseDelay;
      tail = id;
    };
    auto appendBufferIssue = [&](int64_t wave, int64_t id, double releaseDelay) {
      auto &prefixes = bufferIssuePrefixes[wave];
      auto &node = tasks[id];
      const auto window = *profile.loopBufferIssueLookahead;
      if (prefixes.size() >= window) {
        node.issueDependencies.push_back(prefixes[prefixes.size() - window]);
        addedWaveIssueEdges += occurrences;
      }
      node.issueReleaseDelay = releaseDelay;
      // Prefix completion is the maximum issue release of every older
      // enrolled read. Thus the candidate may bypass at most window-1 reads.
      IDs issueDeps{id};
      if (!prefixes.empty())
        issueDeps.insert(prefixes.back());
      prefixes.push_back(task("buffer_read_issue_prefix", IDs{}, 0., {}, issueDeps));
    };
    for (const auto &instance : instances) {
      const int64_t instanceIndex = mapped.size();
      const int64_t opId = instance.operation;
      const auto name = instance.name;
      const auto &node = *nodes.at(opId);
      const bool ordered = waveIssueEnabled && orderedWaveOperations.contains(opId) &&
                           !profile.loopBufferIssueLookahead;
      // Ordered runs must stay within a single expanded iteration. Loop
      // control events and unmodeled operations delimit runs in the body.
      if (profile.loopLocalWaveIssueOrder) {
        auto *block = instance.inLoop ? loopIssueBlocks.lookup(opId) : nullptr;
        if (block != waveIssueBlock) {
          std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
          for (auto &prefix : bufferIssuePrefixes)
            prefix.clear();
        }
        waveIssueBlock = block;
      }
      if (profile.loopBufferIssueLookahead &&
          ((!instance.memoryEffectNone && name != "hcug.buffer_load") ||
           name == "tt.reduce" || scans.count(opId) || name == "ttg.convert_layout" ||
           name.starts_with("scf.for.")))
        for (auto &prefix : bufferIssuePrefixes)
          prefix.clear();
      if (readWindow && readWindow->packetAt.count(instanceIndex)) {
        if (exceedsTaskBudget(tasks.size() + warps))
          return fail("whole-kernel buffer read window task budget exceeded");
        const auto packet = readWindow->packetAt.at(instanceIndex);
        const auto packets = int64_t(readWindow->packetAt.size());
        const auto spacing = readWindow->endpoint.issue / packets;
        const auto waitedPackets = profile.bufferReadWindows->drain ? packet : packets - 1;
        const auto latency = readWindow->endpoint.completion - waitedPackets * spacing;
        WaveResults output;
        for (int64_t wave = 0; wave < warps; ++wave) {
          IDs deps{begin}, issueDeps;
          for (auto dependency : instance.dependencies)
            deps.insert(mapped.at(dependency)[wave]);
          if (readWindowTail[wave] >= 0)
            issueDeps.insert(readWindowTail[wave]);
          const auto waveName = "cu" + std::to_string(cu) + ":slot" +
              std::to_string(slot) + ":wave" + std::to_string(wave);
          const auto label = includeTrace ? "cta" + std::to_string(cta) + ":w" + std::to_string(wave) +
              ":" + std::to_string(opId) + ":hcug.buffer_load:window_packet" + std::to_string(packet) : "";
          const auto id = task(label, deps, latency,
                               Services{service(waveName + ":memory_issue", spacing)}, issueDeps);
          // The measured window already includes the memory service of these
          // loads. Retain SSA completion per packet and reserve issue once.
          if (issueOrderBody || ordered)
            appendWaveIssue(wave, id, spacing);
          else
            tasks[id].issueReleaseDelay = spacing;
          readWindowTail[wave] = id;
          output.push_back(id);
          terminal.push_back(id);
        }
        bufferRequestCounts[{false, 4}] += occurrences * warps;
        coverage["hcug.buffer_load|independent-read-window"] += occurrences;
        mapped.push_back(std::move(output));
        continue;
      }
      auto syncScratch = [&](const std::string &prefix, llvm::MutableArrayRef<int64_t> ready) {
        auto found = scratchReuseBefore.find(opId);
        if (found == scratchReuseBefore.end())
          return;
        IDs deps(ready.begin(), ready.end());
        for (auto before : found->second) {
          const auto &users = scratchResults.at(before);
          deps.insert(users.begin(), users.end());
        }
        auto release = task(prefix + ":scratch_reuse_barrier", deps,
                            h.parameters.at("barrier_latency"), {});
        std::fill(ready.begin(), ready.end(), release);
      };
      if (matrixOperandIds.count(opId)) {
        // The matrix service accounts for the conversion. Its inputs still
        // depend on the complete producer result in this wave.
        WaveResults output;
        for (int64_t wave = 0; wave < warps; ++wave) {
          IDs dependencies{begin};
          for (auto producer : instance.dependencies)
            dependencies.insert(mapped.at(producer)[wave]);
          output.push_back(task("mmac_operand_input", dependencies, 0., {}));
        }
        mapped.push_back(std::move(output));
        coverage["ttg.convert_layout|integrated_mmac_operand"] += occurrences;
        continue;
      }
      if (opId == matrixDotId) {
        IDs ready{begin};
        for (auto producer : instance.dependencies) {
          const auto &outputs = mapped.at(producer);
          ready.insert(outputs.begin(), outputs.end());
        }
        ready.insert(priorScratchUsers.begin(), priorScratchUsers.end());
        auto complete = task("mmac_core_iteration", ready, matrixIterationNs, {});
        mapped.emplace_back(warps, complete);
        terminal.push_back(complete);
        priorScratchUsers = IDs{complete};
        coverage["tt.dot|projected_gfx936_mmac"] += occurrences;
        continue;
      }
      if (auto pair = pairedDivRem.find(opId); pair != pairedDivRem.end()) {
        // Paired operations are adjacent in a region-free block. Both SSA
        // results wait on the preceding priced instance and any fragments.
        if (mapped.empty() || instances[mapped.size() - 1].operation != pair->second)
          return fail("div/rem packet is not consecutive in the execution plan");
        if (useRegisterDependencies)
          for (int64_t wave = 0; wave < warps; ++wave)
            if (auto ready = registerReady.find({instanceIndex - 1, wave}); ready != registerReady.end())
              registerReady[{instanceIndex, wave}] = ready->second;
        auto output = mapped.back();
        mapped.push_back(std::move(output));
        coverage["arith.divrem_shared_result"] += occurrences;
        continue;
      }
      auto exchange = exchanges.find(opId);
      if (exchange != exchanges.end()) {
        std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
        const auto &plan = exchange->second;
        std::string prefix = "cta" + std::to_string(cta) + ":convert" + std::to_string(opId);
        auto wavePath = [&](int64_t wave) { return prefix + ":w" + std::to_string(wave); };
        auto valuService = [&](const ExchangePrice &price, int64_t wave, int64_t groups) {
          auto partitions = profile.partitionedPipelines.count("valu") ? profile.partitionsPerCU : 1;
          Price priced{price.completion, double(h.waveSize) * partitions / price.issue, "valu"};
          return computeService(priced, wave, groups).second;
        };
        WaveResults output;
        for (int64_t wave = 0; wave < warps; ++wave) {
          IDs deps{begin};
          for (auto source : instance.dependencies)
            deps.insert(mapped.at(source)[wave]);
          if (plan.write) deps.insert(priorScratchUsers.begin(), priorScratchUsers.end());
          auto id = task(wavePath(wave) + ":ready", deps, 0., {});
          for (const auto &stage : plan.waveStages) {
            auto interval = stage.price.issue;
            Services services;
            if (stage.mechanism == "lane_alu" || stage.mechanism == "dpp") {
              services.push_back(valuService(stage.price, wave, stage.groups));
            } else {
              auto issue = "cu" + std::to_string(cu) + ":slot" + std::to_string(slot) +
                  ":wave" + std::to_string(wave) + ":lgkm_issue";
              services.push_back(service(issue, stage.groups * interval));
            }
            id = task(wavePath(wave) + ":" + stage.mechanism, IDs{id},
                      stage.price.completion + (stage.groups - 1) * interval, std::move(services));
          }
          output.push_back(id);
        }
        if (plan.write) {
          syncScratch(prefix, output);
          auto exchangePhase = [&](const SharedSide &phase, int64_t wave, int64_t dep,
                                   const std::string &label) {
            auto cuName = "cu" + std::to_string(cu);
            auto issue = cuName + ":slot" + std::to_string(slot) + ":wave" + std::to_string(wave) + ":lgkm_issue";
            auto bytes = phase.laneBytes * h.waveSize * phase.groupsPerWave;
            if (phase.paddingAddress) {
              const auto &price = *phase.paddingAddress;
              // Dependent shift, shift and add use measured VALU as a proxy.
              // The addresses for distinct groups can be pipelined.
              auto groups = 3 * phase.groupsPerWave;
              dep = task(label + ":padding_address", IDs{dep},
                         3 * price.completion + (groups - 3) * price.issue,
                         Services{valuService(price, wave, groups)});
            }
            return task(label, IDs{dep}, phase.price.completion + (phase.groupsPerWave - 1) * phase.price.issue,
                Services{service(issue, phase.groupsPerWave * phase.price.issue),
                      service(cuName + ":shared", bytes * phase.bankRounds / h.parameters.at("shared_bandwidth"))});
          };
          auto sync = [&](const std::string &label) {
            if (plan.waveSync) return; // Same-wave release already follows its own LDS completion.
            auto release = task(label, IDs(output.begin(), output.end()), h.parameters.at("barrier_latency"), {});
            std::fill(output.begin(), output.end(), release);
          };
          for (int64_t repetition = 0; repetition < plan.repetitions; ++repetition) {
            auto suffix = ":round" + std::to_string(repetition);
            if (repetition) sync(prefix + suffix + ":reuse");
            for (int64_t wave = 0; wave < warps; ++wave)
              output[wave] = exchangePhase(*plan.write, wave, output[wave], wavePath(wave) + suffix + ":lds_write");
            sync(prefix + suffix + ":release");
            for (int64_t wave = 0; wave < warps; ++wave)
              output[wave] = exchangePhase(*plan.read, wave, output[wave], wavePath(wave) + suffix + ":lds_read");
          }
          priorScratchUsers = IDs(output.begin(), output.end());
          if (!scratchReuseBefore.empty())
            scratchResults[opId] = priorScratchUsers;
        }
        if (exceedsTaskBudget(tasks.size())) return fail("whole-kernel layout exchange task budget exceeded");
        terminal.insert(terminal.end(), output.begin(), output.end());
        mapped.push_back(std::move(output));
        coverage["ttg.convert_layout|" + std::string(plan.route())] += occurrences;
        continue;
      }
      if (name=="tt.reduce") {
        std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
        auto found=reductions.find(opId);if(found==reductions.end())return fail("reduction implementation unavailable");
        auto &r=found->second;std::string prefix="cta"+std::to_string(cta)+":reduce"+std::to_string(opId);
        auto priced=[&](const std::string &key,const IDs &deps,const std::string &label,int64_t wave) {
          auto &p=profile.prices.at(key);auto issue=computeService(p,wave,1);
          return task(label,deps,p.latency,Services{std::move(issue.second)});
        };
        auto shared=[&](const IDs &deps,int64_t bytes,const std::string &label) {
          return task(label,deps,bytes?h.parameters.at("shared_latency"):0.,
              bytes?Services{service("cu"+std::to_string(cu)+":shared",bytes/h.parameters.at("shared_bandwidth"))}:Services{});
        };
        auto rowLdsTask = [&](const RowLdsBatch &batch, const IDs &deps, int64_t wave,
                              const std::string &label) {
          auto cuName = "cu" + std::to_string(cu);
          auto issue = cuName + ":slot" + std::to_string(slot) + ":wave" +
                       std::to_string(wave) + ":lgkm_issue";
          return task(label, deps, batch.price.completion,
                      Services{service(issue, batch.price.issue),
                               service(cuName + ":shared", 4 * batch.transferredWords *
                                   batch.bankRounds / h.parameters.at("shared_bandwidth"))});
        };
        auto waveDependencies = [&](int64_t wave) {
          IDs deps{begin};
          for (auto dependency : instance.dependencies)
            deps.insert(mapped.at(dependency)[wave]);
          return deps;
        };
        auto waveInput = [&](int64_t wave) {
          return task(prefix + ":w" + std::to_string(wave) + ":ready",
                      waveDependencies(wave), 0., {});
        };
        auto packetInputs = [&](int64_t wave) -> std::vector<IDs> {
          auto plan = rowInputPlans.find(opId);
          if (plan == rowInputPlans.end())
            return {};
          auto whole = llvm::find_if(instance.dependencies, [&](auto dependency) {
            return instances[dependency].operation == plan->second.producer;
          });
          if (whole == instance.dependencies.end())
            return {};
          auto registerTimes = registerReady.find({*whole, wave});
          if (registerTimes == registerReady.end() ||
              int64_t(registerTimes->second.groups.size()) != plan->second.registersPerLane)
            return {};
          auto wholeWave = mapped.at(*whole)[wave];
          auto other = waveDependencies(wave);
          other.erase(wholeWave);
          other.insert(registerTimes->second.common.begin(), registerTimes->second.common.end());
          std::vector<IDs> ready;
          for (const auto &registers : plan->second.packets) {
            IDs deps = other;
            for (auto reg : registers) {
              auto result = registerTimes->second.groups[reg];
              deps.insert(result < 0 ? wholeWave : result);
            }
            // With any uncovered operand the original producer join already
            // covers all inputs of this row packet.
            if (deps.count(wholeWave))
              ready.emplace_back();
            else
              ready.push_back(std::move(deps));
          }
          return ready;
        };
        WaveResults inputs, output;
        IDs stores;
        if (scratchReuseBefore.count(opId)) {
          for (int64_t wave = 0; wave < warps; ++wave)
            inputs.push_back(waveInput(wave));
          syncScratch(prefix, inputs);
        }
        for (int64_t wave=0;wave<warps;++wave) {
          int64_t id = inputs.empty() ? waveInput(wave) : inputs[wave];
          if (r.rowPackets) {
            auto wavePrefix = prefix + ":w" + std::to_string(wave);
            auto ready = inputs.empty() ? packetInputs(wave) : std::vector<IDs>{};
            IDs completed;
            for (int64_t packet = 0; packet < r.rowPackets; ++packet) {
              bool released = !ready.empty() && !ready[packet].empty();
              if (exceedsTaskBudget(tasks.size() + r.localSteps + 2 + released))
                return fail("whole-kernel row reduction packet task budget exceeded");
              auto packetPrefix = wavePrefix + ":row" + std::to_string(packet);
              auto part = id;
              if (released) {
                part = task(packetPrefix + ":input_registers", ready[packet], 0., {});
                releasedRowPackets += occurrences;
              }
              for (int64_t step = 0; step < r.localSteps; ++step)
                part = priced(r.localKey, IDs{part}, packetPrefix + ":local" + std::to_string(step), wave);
              if (r.lanes > 1)
                part = priced(waveKey(r, r.lanes, false), IDs{part}, packetPrefix + ":wave", wave);
              completed.insert(part);
              if (!r.rowLds.empty()) {
                const auto &batch = r.rowLds[wave].partialStores[packet];
                if (batch.transferredWords) {
                  IDs ready = priorScratchUsers;
                  ready.insert(part);
                  stores.insert(rowLdsTask(batch, ready, wave, packetPrefix + ":partial_store"));
                }
              }
            }
            auto complete = task(wavePrefix + ":rows_complete", completed, 0., {});
            output.push_back(complete);
            if (!r.rowLds.empty())
              stores.insert(complete); // Whole CTA arrives, including predicate-off waves.
            continue;
          }
          for(int64_t step=0;step<r.localSteps;++step)
            id=priced(r.localKey,IDs{id},prefix+":local"+std::to_string(step),wave);
          if(r.lanes>1)id=priced(waveKey(r,r.lanes,false),IDs{id},prefix+":wave",wave);
          output.push_back(id);
          if(r.waves>1) {
            IDs ready = priorScratchUsers;
            ready.insert(id);
            stores.insert(shared(ready,wave<r.waves?4:0,prefix+":partial-store"));
          }
        }
        if (!r.rowLds.empty()) {
          auto release = task(prefix + ":barrier1", stores, h.parameters.at("barrier_latency"), {});
          IDs committed{release};
          for (int64_t wave = 0; wave < warps; ++wave) {
            const auto &path = r.rowLds[wave];
            auto stem = prefix + ":w" + std::to_string(wave);
            for (size_t round = 0; round < path.partialLoads.size(); ++round) {
              if (!path.partialLoads[round].transferredWords) continue;
              auto stage = stem + ":merge" + std::to_string(round);
              auto read = rowLdsTask(path.partialLoads[round], IDs{release}, wave, stage + ":read");
              auto merged = priced(waveKey(r, r.waves, true), IDs{read}, stage + ":wave", wave);
              committed.insert(rowLdsTask(path.mergedStores[round], IDs{merged}, wave, stage + ":write"));
            }
          }
          auto finished = task(prefix + ":barrier2", committed, h.parameters.at("barrier_latency"), {});
          for (int64_t wave = 0; wave < warps; ++wave) {
            IDs ready{finished};
            auto stem = prefix + ":w" + std::to_string(wave);
            for (auto [packet, batch] : llvm::enumerate(r.rowLds[wave].resultLoads))
              ready.insert(rowLdsTask(batch, IDs{finished}, wave,
                                      stem + ":result_read" + std::to_string(packet)));
            output[wave] = task(stem + ":result_complete", ready, 0., {});
          }
          priorScratchUsers = IDs(output.begin(), output.end());
        } else if(r.waves>1) {
          auto sync=task(prefix+":barrier1",stores,h.parameters.at("barrier_latency"),{});IDs commits;
          for(int64_t wave=0;wave<warps;++wave) {
            int64_t read=shared(IDs{sync},wave==0?r.waves*4:0,prefix+":partial-load");
            auto merged=priced(waveKey(r,r.waves,true),IDs{read},prefix+":partial-wave",wave);
            commits.insert(shared(IDs{merged},wave==0?4:0,prefix+":result-store"));
          }
          auto sync2=task(prefix+":barrier2",commits,h.parameters.at("barrier_latency"),{});
          for(int64_t wave=0;wave<warps;++wave)output[wave]=shared(IDs{sync2},4,prefix+":result-load");
          if (hasLdsExchange || hasCrossWaveRows || hasScanScratch || !scratchReuseBefore.empty())
            priorScratchUsers = IDs(output.begin(), output.end());
        }
        if (r.waves > 1 && !scratchReuseBefore.empty())
          scratchResults[opId] = priorScratchUsers;
        if (exceedsTaskBudget(tasks.size())) return fail("whole-kernel semantic service task budget exceeded");
        terminal.insert(terminal.end(), output.begin(), output.end());
        mapped.push_back(std::move(output));
        coverage["tt.reduce|"+r.element] += occurrences;
        continue;
      }
      if (ldsStores.count(opId)) {
        std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
        const auto *access = sceneAccess(instance);
        if (!access || !access->getBoolean("available").value_or(false))
          return fail(access ? access->getString("reason").value_or("no ordinary LDS store geometry").str()
                             : "no ordinary LDS store geometry");
        const auto activeWaves = access->getInteger("lds_store_active_waves").value_or(0);
        IDs deps{begin};
        for (auto dependency : instance.dependencies)
          deps.insert(mapped.at(dependency).begin(), mapped.at(dependency).end());
        auto tag = includeTrace ? "cta" + std::to_string(cta) + ":" +
                       std::to_string(opId) + ":lds_store" : "";
        if (exceedsTaskBudget(tasks.size() + 1))
          return fail("whole-kernel LDS store task budget exceeded");
        auto key = ldsOrdinaryStorePriceKey(*access);
        auto found = profile.prices.find(key);
        if (found == profile.prices.end() || found->second.pipeline != "lds_store")
          return fail("missing ordinary LDS store service: " + key);
        const auto &price = found->second;
        // The measured completion covers the canonical EXEC controls.
        // Count the wave packets that contend for the shared LDS pipeline.
        const auto completed = task(tag, deps, price.latency, Services{service(
            "cu" + std::to_string(cu) + ":shared", 64. * activeWaves / price.rate)});
        mapped.emplace_back(warps, completed);
        terminal.push_back(completed);
        coverage[key] += occurrences;
        continue;
      }
      if (ldsAtomics.count(opId)) {
        std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
        auto *access = sceneAccess(instance);
        if (!access || !access->getBoolean("available").value_or(false)) {
          auto reason = access ? access->getString("reason").value_or("no LDS atomic geometry")
                               : "no LDS atomic geometry";
          if (access)
            result["failed_lds_atomic"] = Object(*access);
          return fail(reason.str());
        }
        const auto &packets = *access->getArray("lds_atomic_packets");
        if (exceedsTaskBudget(tasks.size() + packets.size()))
          return fail("whole-kernel LDS atomic task budget exceeded");
        IDs deps{begin};
        for (auto dependency : instance.dependencies)
          deps.insert(mapped.at(dependency).begin(), mapped.at(dependency).end());
        int64_t completed = -1;
        for (const auto &packet : packets) {
          auto key = ldsAtomicPriceKey(*access, *packet.getAsObject());
          auto found = profile.prices.find(key);
          if (found == profile.prices.end() || found->second.pipeline != "lds_atomic")
            return fail("missing LDS atomic service: " + key);
          const auto &price = found->second;
          // One measured packet is a CTA-wide submission to the same LDS
          // bins. Use its drain completion and share the CU LDS service.
          // Preserve packet order for repeated aliases in one instruction.
          auto label = includeTrace ? "cta" + std::to_string(cta) + ":" +
                         std::to_string(opId) + ":lds_atomic" : "";
          completed = task(label, deps, price.latency, Services{service(
              "cu" + std::to_string(cu) + ":shared", 64. * warps / price.rate)});
          deps = IDs{completed};
          coverage[key] += occurrences;
        }
        mapped.emplace_back(warps, completed);
        terminal.push_back(completed);
        continue;
      }
      if (auto found = scans.find(opId); found != scans.end()) {
        std::fill(waveIssueTail.begin(), waveIssueTail.end(), -1);
        const auto &scan = found->second;
        const auto directionWords = scan.rowsPerWave * 4;
        const int64_t prefixSteps = llvm::Log2_64(scan.lanes);
        const auto prefix = "cta" + std::to_string(cta) + ":scan" + std::to_string(opId);
        WaveResults ready, output;
        IDs stores;
        // Fuse equivalent row packets into a stage. Completion for independent
        // chunks is one dependent prefix plus their additional issue windows.
        auto compute = [&](int64_t wave, const IDs &deps, const std::string &label,
                           double latency, double valuNs, double lgkmNs = 0.) {
          Services services;
          if (valuNs > 0.) {
            auto valu = computeService(scan.add, wave, 1).second;
            valu.duration = valuNs;
            services.push_back(valu);
          }
          if (lgkmNs > 0.) {
            auto lgkm = "cu" + std::to_string(cu) + ":slot" + std::to_string(slot) +
                        ":wave" + std::to_string(wave) + ":lgkm_issue";
            services.push_back(service(lgkm, lgkmNs));
          }
          return task(label, deps, latency, std::move(services));
        };
        auto shared = [&](int64_t wave, const IDs &deps, const std::string &label,
                          ExchangePrice price, int64_t groups) {
          const auto cuName = "cu" + std::to_string(cu);
          const auto lgkm = cuName + ":slot" + std::to_string(slot) + ":wave" +
                            std::to_string(wave) + ":lgkm_issue";
          return task(label, deps, price.completion + (groups - 1) * price.issue,
                      Services{service(lgkm, groups * price.issue),
                               service(cuName + ":shared", groups * directionWords /
                                   h.parameters.at("shared_bandwidth"))});
        };
        for (int64_t wave = 0; wave < warps; ++wave) {
          IDs deps{begin};
          for (auto dependency : instance.dependencies)
            deps.insert(mapped.at(dependency)[wave]);
          const auto addIssue = computeService(scan.add, wave, 1).first;
          const auto selectIssue = computeService(scan.select, wave, 1).first;
          const auto compareIssue = computeService(scan.compare, wave, 1).first;
          // The HCU up-shuffle forms an offset, clamps a lane ID and
          // byte-scales it in VALU, then uses the Wave64 LDS permute route.
          const auto shiftLatency = 4 * scan.laneALU.completion + scan.permute.completion;
          const auto shiftIssue = 4 * scan.laneALU.issue;
          double prefixLatency = prefixSteps * (shiftLatency + scan.compare.latency +
                                                scan.add.latency + scan.select.latency);
          double prefixVALU = prefixSteps * (shiftIssue + compareIssue + addIssue + selectIssue);
          double prefixLGKM = prefixSteps * scan.permute.issue;
          if (scan.measuredPrefix) {
            prefixLatency = scan.measuredPrefix->latency;
            prefixVALU = computeService(*scan.measuredPrefix, wave, 1).first;
            prefixLGKM = 0.; // Already included in the composite wave service.
          }
          const auto local = scan.elementsPerChunk - 1;
          const auto chunkVALU = local * addIssue + prefixVALU;
          auto latency = local * scan.add.latency + prefixLatency +
                         (scan.chunks - 1) * std::max(chunkVALU, prefixLGKM);
          auto stage = compute(wave, deps, prefix + ":prefix", latency,
                               scan.chunks * chunkVALU, scan.chunks * prefixLGKM);
          ready.push_back(stage);
        }
        int64_t release = -1;
        if (scan.ldsWrite) {
          syncScratch(prefix, ready);
          for (int64_t wave = 0; wave < warps; ++wave) {
            IDs deps = priorScratchUsers;
            deps.insert(ready[wave]);
            stores.insert(shared(wave, deps, prefix + ":partial_store", *scan.ldsWrite,
                                 scan.chunks));
          }
          release = task(prefix + ":cta_barrier", stores, h.parameters.at("barrier_latency"), {});
        }
        for (int64_t wave = 0; wave < warps; ++wave) {
          auto input = ready[wave];
          if (scan.ldsRead)
            input = shared(wave, IDs{release}, prefix + ":partial_reads", *scan.ldsRead,
                           scan.chunks * scan.axisWaves);
          const auto continuationChunks = scan.chunks - scan.chunks / scan.axisBlocks;
          const auto addIssue = computeService(scan.add, wave, 1).first;
          const auto selectIssue = computeService(scan.select, wave, 1).first;
          auto adds = scan.ldsRead
              ? scan.chunks * (scan.axisWaves - 1 + scan.elementsPerChunk) + continuationChunks
              : continuationChunks + ((scan.axisBlocks > 1 || scan.lanes > 1)
                  ? scan.chunks * (scan.elementsPerChunk - 1) : 0);
          auto shifts = scan.lanes > 1 && scan.elementsPerChunk > 1 ? scan.chunks : 0;
          auto broadcasts = !scan.ldsRead && scan.lanes > 1 && scan.axisBlocks > 1
              ? continuationChunks : 0;
          auto selects = shifts + (scan.ldsRead
              ? scan.chunks * (scan.axisWaves - 1) +
                    (scan.chunks / scan.axisBlocks) * scan.elementsPerChunk
              : adds - continuationChunks);
          auto valuNs = adds * addIssue + selects * selectIssue +
                        (4 * shifts + broadcasts) * scan.laneALU.issue;
          auto lgkmNs = (shifts + broadcasts) * scan.permute.issue;
          // Carry levels serialize along the logical scan axis. Parallel
          // register rows add issue demand even when their carries overlap.
          auto chainDepth = scan.axisBlocks * (scan.axisWaves + scan.elementsPerChunk - 1);
          auto latency = std::max({valuNs, lgkmNs,
              std::min(adds, chainDepth) * scan.add.latency +
              std::min(selects, chainDepth) * scan.select.latency +
              std::min(shifts + broadcasts, chainDepth) * scan.permute.completion});
          output.push_back(compute(wave, IDs{input}, prefix + ":carry", latency, valuNs, lgkmNs));
        }
        if (scan.ldsRead) {
          priorScratchUsers = IDs(output.begin(), output.end());
          if (!scratchReuseBefore.empty())
            scratchResults[opId] = priorScratchUsers;
        }
        if (exceedsTaskBudget(tasks.size())) return fail("whole-kernel scan task budget exceeded");
        terminal.insert(terminal.end(), output.begin(), output.end());
        mapped.push_back(std::move(output));
        coverage["tt.scan|decomposed-forward-prefix"] += occurrences;
        continue;
      }
      bool loopControl = name=="scf.for.enter" || name=="scf.for.iteration" || name=="scf.for.exit";
      bool control = loopControl || name=="cf.cond_br" || name=="cf.br";
      bool buffer = name == "hcug.buffer_load" || name == "hcug.buffer_store";
      bool memory = isMemoryService(name), barrier = name == "ttg.local_barrier";
      bool bundled = bundledComparisons.count(opId);
      bool bundledCompareSelect = compareSelectMembers.count(opId);
      // Gfx936 truncation from a lane's i64 pair reads its low 32-bit VGPR.
      // With identical element ownership the cast needs no execution service.
      bool lowRegisterWord = lowRegisterWordTruncations.count(opId);
      bool representationOnly = isRepresentationOnly(name, opId);
      auto specialized = specializedKeys.find(opId);
      if (!memory && !barrier && !control && !representationOnly && !elementwise(name) &&
          specialized == specializedKeys.end())
        return fail("unpriced semantic operation: "+name.str());
      auto &[key, price] = lookupSemanticPrice(opId, name);
      if (!memory && !barrier && !representationOnly && price == profile.prices.end()) return fail("missing typed semantic service: "+key);
      const auto &work=staticWork.at(opId); WaveResults output;
      auto consumers = consumerMasks.find(opId);
      auto registerInputs = registerPlan.find(opId);
      bool store = name == "tt.store" || name == "hcug.buffer_store";
      const std::vector<WaveMemoryBatches> *byWave = nullptr;
      const MemoryPrice *scalarVectorPrice = nullptr;
      llvm::SmallVector<const ExchangePrice *, 8> concurrentBufferPrices;
      std::optional<llvm::StringRef> scalarSignature;
      const ScalarBF16MaskPrice *scalarMaskPrice = nullptr;
      double scalarCompletion = 0.;
      bool scalarActive = false;
      bool provedScalarActive = false;
      bool symbolicAccess = false;
      bool uniformGuarded = false;
      bool signedPrefixGuarded = false;
      bool rowMasked = false;
      const Price *groupedSelect = nullptr;
      bool groupedFill = false;
      bool packetizeBuffer = false;
      int64_t logicalGroupsPerPacket = 1;
      bool isolatedBufferFallback = false;
      bool bufferIssueCandidate = false;
      bool prefixBufferProgress = false;
      bool idealIndirectData = false;
      bool measuredIndirectData = false;
      bool omitIndirectDeviceService = false;
      const Price *packedSelect = packedBufferLoads.lookup(opId);
      const double *stripedBufferRead = nullptr;
      int64_t stripedReadStride = 0;
      int64_t width = 0, vectorElements = 0;
      if (memory) {
        const auto &sceneAccesses = accesses.at(instance.scene);
        auto access = sceneAccesses.find(opId);
        if (access == sceneAccesses.end() ||
            !access->second->getBoolean("available").value_or(false)) {
          auto reason = "unresolved memory access: " + std::to_string(opId);
          if ((useScalarMemory || useSymbolicLoads || rowActivity || predicateActivity) &&
              access != sceneAccesses.end())
            reason += " (" + access->second->getString("reason").value_or("unknown").str() + ")";
          return fail(reason);
        }
        const auto *row = access->second;
        rowMasked = row->getObject("buffer_row_activity");
        if (rowMasked)
          rowActivityLoads += occurrences;
        const auto *translation = row->getObject("buffer_uniform_translation");
        if (translation && !store &&
            (profile.idealIndirectBufferData || !profile.indirectBufferPrices.empty() ||
             profile.omitIndirectBufferDeviceService)) {
          if (translation->getBoolean("descriptor_range_conditioned").value_or(true))
            return fail("indirect data pricing requires a proved descriptor range");
          idealIndirectData = profile.idealIndirectBufferData;
          measuredIndirectData = !profile.indirectBufferPrices.empty();
          omitIndirectDeviceService = profile.omitIndirectBufferDeviceService;
        }
        if (translation && translatedBufferOps.insert(opId).second) {
          hasIndirectBufferLoad |= !store;
          if (!result.get("buffer_uniform_translation"))
            result["buffer_uniform_translation"] = Array{};
          Object summary{{"operation", opId}, {"conditions", Object(*translation)}};
          if (const auto *geometry = row->getObject("buffer_batch_geometry"))
            summary["first_relative_geometry"] = Object(*geometry);
          result.getArray("buffer_uniform_translation")->push_back(std::move(summary));
        }
        scalarSignature = row->getString("scalar_memory");
        if (scalarSignature) {
          if (const auto *runtimeMask = row->getObject("scalar_bf16_runtime_mask")) {
            auto describe = [&] {
              result["unpriced_scalar_bf16_mask"] = Object{
                  {"operation", opId}, {"cta", cta}, {"waves_per_cta", warps},
                  {"active_ctas_per_cu", activeBufferCTAs},
                  {"proved_access", Object(*runtimeMask)}};
            };
            if (!profile.scalarBF16Mask || !runtimeMask->getBoolean("nonzero_fill").value_or(false)) {
              describe();
              return fail("missing runtime scalar BF16 mask service");
            }
            const auto &scenario = *profile.scalarBF16Mask;
            auto endpoint = scenario.endpoints.find({warps, activeBufferCTAs});
            if (endpoint == scenario.endpoints.end()) {
              describe();
              return fail("missing resident endpoint for runtime scalar BF16 mask");
            }
            scalarMaskPrice = &endpoint->second;
            scalarActive = scenario.assumeActive;
            provedScalarActive = runtimeMask->getBoolean("proved_always_active").value_or(false);
            scalarCompletion = scalarMaskPrice->load.completion;
          } else {
            auto completion = profile.scalarMemory.find(scalarSignature->str());
            if (completion == profile.scalarMemory.end())
              return fail("missing scalar memory service: " + scalarSignature->str());
            scalarCompletion = completion->second;
            scalarActive = row->getBoolean("scalar_active").value_or(false);
            // gfx936 uses VMEM for a BF16 load even with a uniform address.
            if (store || *scalarSignature == "load_bf16" || *scalarSignature == "load_bf16_masked") {
              auto price = profile.memoryPrices.find({store, *row->getInteger("element_bytes")});
              if (price == profile.memoryPrices.end())
                return fail("missing vector issue service for scalar memory: " + scalarSignature->str());
              scalarVectorPrice = &price->second;
            }
          }
        } else {
          vectorElements = row->getInteger("vector_elements").value_or(0);
          width = vectorElements * row->getInteger("element_bytes").value_or(0);
          if (profile.loopBufferIssueLookahead && waveIssueBlock && buffer && !store) {
            auto *geometry = row->getObject("buffer_batch_geometry");
            bufferIssueCandidate = geometry && geometry->getInteger("packets_per_wave") == 1 &&
                geometry->getString("lane_pattern") == "full" &&
                row->getBoolean("mask_known").value_or(false) &&
                row->getBoolean("buffer_reference_cache").value_or(false) &&
                !translation && !rowMasked && !row->get("symbolic_anchors");
          }
          if (buffer) {
            if (profile.bufferMemoryPrices.empty() && profile.bufferConcurrencyPrices.empty())
              return fail("missing buffer memory service table");
            if (const auto *grouped = row->getObject("buffer_grouped_predicate")) {
              auto &prices = profile.groupedPredicateReads->endpoints;
              auto endpoint = prices.find({width, warps, activeBufferCTAs});
              if (endpoint == prices.end())
                return fail("missing grouped predicate read endpoint for " +
                            std::to_string(width) + " bytes/lane, " +
                            std::to_string(warps) + " waves/CTA, " +
                            std::to_string(activeBufferCTAs) + " active CTAs/CU");
              auto select = profile.prices.find("arith.select|tensor:i1,tensor:i32,tensor:i32->tensor:i32");
              if (select == profile.prices.end())
                return fail("missing vector I32 selection service for grouped buffer predicate");
              for (const auto &price : endpoint->second)
                concurrentBufferPrices.push_back(&price);
              groupedSelect = &select->second;
              groupedFill = grouped->getBoolean("fills_nonzero").value_or(true);
              groupedLoads += occurrences;
              if (auto proved = grouped->getInteger("proved_active_groups")) {
                provedGroupedLoads += occurrences;
                if (proved == grouped->getInteger("active_groups"))
                  matchingGroupedLoads += occurrences;
              }
            } else if (!profile.bufferConcurrencyPrices.empty()) {
              auto proof = bufferLookupGeometry(profile, *row, store, width,
                                                    warps, activeBufferCTAs, measuredIndirectData);
              Object physicalGeometry;
              if (useBufferRegisterAliases(registerAliasLoads.contains(opId), *row, store,
                                                width, warps, activeBufferCTAs, profile,
                                                proof, physicalGeometry))
                logicalGroupsPerPacket = 4;
              const auto &order = proof.order;
              const auto &lanes = proof.lanes;
              const auto &count = proof.count;
              const auto &addressBasis = proof.addressBasis;
              const auto originPhase = proof.originPhase;
              const auto prefixColumns = proof.prefixColumns;
              const bool canUseIsolatedWave = proof.canUseIsolatedWave;
              if (prefixColumns)
                rowPrefixLoads += occurrences;
              auto matchedCompact = proof.compact ? profile.compactBufferPrices.find(*proof.compact)
                                                  : profile.compactBufferPrices.end();
              auto matchedStatic = proof.exact ? profile.staticBufferPrices.find(*proof.exact)
                                               : profile.staticBufferPrices.end();
              auto describeFailure = [&]() {
                auto detail = describeBufferProof(proof, cta, opId, name, width, warps, activeBufferCTAs);
                // Include the footprint proof on a lookup failure even when
                // a full trace would exceed the task budget for a large grid.
                if (includeTrace) {
                  if (auto *batches = row->getArray("batches")) {
                    Array examples;
                    for (const auto &entry : llvm::ArrayRef(batches->data(), batches->size()).take_front(16)) {
                      auto &batch = *entry.getAsObject();
                      Object packet;
                      for (auto field : {"warp", "register_group", "active_lane_mask_hex",
                                         "unique_bytes", "covered_segments", "lane_address_stride_bytes"})
                        if (auto *value = batch.get(field))
                          packet[field] = *value;
                      if (auto *segments = batch.getArray("relative_segments"); segments && !segments->empty()) {
                        packet["first_relative_segment"] = segments->front();
                        packet["last_relative_segment"] = segments->back();
                      }
                      examples.push_back(std::move(packet));
                    }
                    detail["packet_examples"] = std::move(examples);
                  }
                }
                result["buffer_concurrency_failure"] = std::move(detail);
              };
              if (matchedCompact != profile.compactBufferPrices.end()) {
                if (measuredIndirectData)
                  return fail("measured indirect read requires a matching full-wave endpoint");
                for (const auto &endpoint : matchedCompact->second)
                  concurrentBufferPrices.push_back(&endpoint);
                compactBufferBatches[matchedCompact->first] += occurrences;
                usedBufferAddressBasis |= !std::get<4>(matchedCompact->first).empty();
              } else if (matchedStatic != profile.staticBufferPrices.end()) {
                for (const auto &endpoint : matchedStatic->second)
                  concurrentBufferPrices.push_back(&endpoint);
                staticBufferBatches[matchedStatic->first] += occurrences;
              } else if (!proof.provedOrdinary()) {
                if (!canUseIsolatedWave) {
                  describeFailure();
                  if (proof.exact)
                    return fail("missing buffer concurrency endpoint for an exact static masked packet plan");
                  return fail("buffer concurrency requires a proved lane predicate and adjacent packet geometry");
                }
                concurrentBufferPrices.assign(warps, nullptr);
                isolatedBufferFallback = true;
              } else {
                const int64_t stripe = proof.stripe();
                const bool eitherOrder = proof.eitherOrder();
                // The shared service was measured with full, adjacent
                // register slices at a fixed lane stride. Irregular bases
                // and masked references do not have that contract.
                if (!store && *lanes == "full" && stripe > 1 && !rowMasked &&
                    !row->get("symbolic_anchors") && addressBasis.empty()) {
                  auto shared = profile.sharedBufferRead.find({width, stripe});
                  if (shared != profile.sharedBufferRead.end()) {
                    stripedBufferRead = &shared->second;
                    stripedReadStride = width * stripe;
                  }
                }
                for (int64_t wave = 0; wave < warps; ++wave) {
                  auto key = proof.key(store, width, warps, activeBufferCTAs, wave);
                  const auto role = std::get<8>(key);
                  auto entry = profile.bufferConcurrencyPrices.find(key);
                  if (entry == profile.bufferConcurrencyPrices.end() && eitherOrder) {
                    std::get<6>(key) = "packet-major";
                    entry = profile.bufferConcurrencyPrices.find(key);
                  }
                  if (entry == profile.bufferConcurrencyPrices.end()) {
                    if (profile.interpolateResidentBufferCTAs && !measuredIndirectData &&
                        *lanes == "full" && *order == "address-basis") {
                      auto found = residencyInterpolations.try_emplace(key);
                      auto &estimate = found.first->second;
                      if (found.second) {
                        const auto maxResident = std::min({int64_t{32},
                            profile.hardware.resources.at("max_ctas_per_cu"),
                            profile.hardware.resources.at("max_waves_per_cu") / warps});
                        estimate = interpolateBufferResidency(profile.bufferConcurrencyPrices, key, maxResident);
                      }
                      if (estimate) {
                        concurrentBufferPrices.push_back(&estimate->price);
                        estimate->waveBatches += occurrences;
                        continue;
                      }
                    }
                    if (canUseIsolatedWave) {
                      concurrentBufferPrices.push_back(nullptr);
                      isolatedBufferFallback = true;
                      continue;
                    }
                    describeFailure();
                    return fail("missing buffer concurrency endpoint for " + name.str() +
                                " (" + std::to_string(width) + " bytes/lane, " +
                                std::to_string(*count) + " packets, " +
                                std::to_string(warps) + " waves/CTA, " +
                                std::to_string(activeBufferCTAs) + " active CTAs/CU, " +
                                lanes->str() + ", " + order->str() + ", stripe " +
                                std::to_string(stripe) + ", wave role " + role +
                                (originPhase ? ", origin " + std::to_string(originPhase) + " B" : "") +
                                (prefixColumns ? ", column prefix " + std::to_string(prefixColumns) : "") + ")");
                  }
                  const auto *price = &entry->second;
                  if (measuredIndirectData) {
                    auto measured = profile.indirectBufferPrices.find(key);
                    if (measured == profile.indirectBufferPrices.end()) {
                      describeFailure();
                      return fail("no measured indirect read endpoint for this geometry");
                    }
                    price = &measured->second;
                  }
                  concurrentBufferPrices.push_back(price);
                  bufferConcurrentBatches[entry->first] += occurrences;
                }
                usedBufferAddressBasis |= !addressBasis.empty();
                // The same per-register readiness construction can include
                // statically masked-off lanes. They still occupy VMEM issue
                // slots and produce a register group containing the fill value.
                const bool stripedPacketOrder = *order == "packet-major" ||
                    (*order == "either" && *count == stripe);
                prefixBufferProgress = *lanes == "prefix32" && width == 4 &&
                    stripedPacketOrder && stripe == 4 && (*count == 4 || *count == 8);
                packetizeBuffer = (profile.bufferBatchProgress || logicalGroupsPerPacket > 1) &&
                    !store && *count > 1 &&
                    !isolatedBufferFallback &&
                    (prefixBufferProgress || (!addressBasis.empty() && (*lanes == "full" || rowMasked)));
              }
            } else if (total != 1 || warps != 1 ||
                !row->getBoolean("buffer_reference_instructions").value_or(false) ||
                *row->getInteger("access_batches") > 32 ||
                *row->getInteger("active_element_slots") !=
                    *row->getInteger("access_batches") * vectorElements * h.waveSize)
              return fail("buffer memory price requires the dense, unmasked single-wave reference scenario");
          }
          const bool sharedBufferPackets = buffer && !store && !groupedSelect &&
              (stripedBufferRead || profile.sharedBufferRead.count({width, 1}));
          auto [it, inserted] = memoryBatches.try_emplace({row, logicalGroupsPerPacket});
          if (inserted)
            it->second = summarizeWaveMemory(*row, warps,
                !store && profile.replicaReadBandwidth > 0, waveCacheLoads.contains(opId),
                packetizeBuffer || sharedBufferPackets || (!buffer && profile.requestsPerWave),
                sharedBufferPackets || (!buffer && profile.sharedGlobalMemory.count({store, width})),
                profile.symbolicSameTranslation, logicalGroupsPerPacket);
          byWave = &it->second;
          if (packedSelect && (!rowMasked || !packetizeBuffer || vectorElements != 1))
            return fail("packed predicate prices require proved row-mask buffer packets");
          symbolicAccess = row->getInteger("symbolic_anchors").has_value();
          uniformGuarded = row->getString("uniform_guard_scenario").has_value();
          signedPrefixGuarded = row->getString("signed_prefix_scenario").has_value();
          if (uniformGuarded)
            uniformGuardedLoads += occurrences;
          if (signedPrefixGuarded)
            signedPrefixLoads += occurrences;
        }
      }
      auto *adjustedDeviceBytes = omitIndirectDeviceService ? &omittedIndirectDeviceBytes
          : invariantGridReads.contains(opId) ? &invariantDeviceBytes : nullptr;
      std::optional<double> revisitDiscount;
      if (auto found = privateRevisitDiscounts.find(instanceIndex); found != privateRevisitDiscounts.end())
        revisitDiscount = found->second;
      for (int64_t wave=0; wave<warps; ++wave) {
        std::string label = includeTrace ? "cta"+std::to_string(cta)+":w"+std::to_string(wave)+
            ":"+std::to_string(opId)+":"+name.str() : std::string();
        llvm::SmallVector<int64_t, 8> deps{begin};
        for (auto dependency : instance.dependencies) {
          auto &prior = mapped.at(dependency);
          if (barrier)
            deps.append(prior.begin(), prior.end());
          else
            deps.push_back(prior[wave]);
        }
        if (profile.bufferStoreDrain && buffer && !store && lastBufferStore >= 0 &&
            !llvm::is_contained(instance.dependencies, lastBufferStore)) {
          // Model a same-wave VMEM drain before later tensor buffer loads.
          // It is independent of SSA aliasing and retains the calibrated
          // store completion endpoint without serializing scalar loads.
          deps.push_back(mapped[lastBufferStore][wave]);
          bufferStoreDrainEdges += occurrences;
        }
        if (!std::is_sorted(deps.begin(), deps.end()))
          std::sort(deps.begin(), deps.end());
        deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
        if (auto view = viewRegisters.find(opId); view != viewRegisters.end()) {
          int64_t predecessor = -1;
          for (auto index : instance.dependencies) {
            if (instances[index].operation != view->second.producer)
              continue;
            if (predecessor >= 0) {
              predecessor = -1;
              break;
            }
            predecessor = index;
          }
          auto source = registerReady.find({predecessor, wave});
          if (source != registerReady.end() &&
              llvm::all_of(view->second.registers, [&](int32_t reg) {
                return size_t(reg) < source->second.groups.size();
              })) {
            auto &ready = registerReady[{instanceIndex, wave}];
            ready.groups.reserve(view->second.registers.size());
            for (auto reg : view->second.registers) {
              auto producer = source->second.groups[reg];
              ready.groups.push_back(producer < 0 ? mapped[predecessor][wave] : producer);
            }
            ready.common = source->second.common;
            for (auto index : instance.dependencies) {
              if (index != predecessor)
                ready.common.insert(mapped[index][wave]);
            }
            forwardedViews += occurrences;
          }
        }
        // Every producer in this CTA is already ordered after admission.
        // A representation-only node with zero or one distinct producer
        // carries the same readiness as that task. Multi-producer joins and
        // physical operations retain their own scheduling nodes.
        if (profile.compactForwardingTasks && representationOnly &&
            !memory && !barrier && !control && deps.size() <= 2 && deps.front() == begin) {
          output.push_back(deps.back());
          aliasedForwardingTasks += occurrences;
          continue;
        }
        double latency=0.; Services services; Holds holds;
        double issueRelease = 0.;
        bool orderedCompute = false;
        bool orderedBuffer = false;
        bool denseRegisters = registerInputs != registerPlan.end() &&
                              registerInputs->second.count == work[wave];
        IDs sharedDeps;
        llvm::SmallVector<std::pair<int64_t, const std::vector<int64_t> *>> operands;
        if (denseRegisters && (packetizeBuffer || instance.memoryEffectNone) &&
            !registerInputs->second.producers.empty()) {
          sharedDeps.insert(begin);
          for (auto index : instance.dependencies) {
            auto producer = instances[index].operation;
            auto whole = mapped[index][wave];
            auto ready = registerReady.find({index, wave});
            if (registerInputs->second.producers.count(producer) && ready != registerReady.end() &&
                ready->second.groups.size() == size_t(work[wave])) {
              operands.emplace_back(whole, &ready->second.groups);
              sharedDeps.insert(ready->second.common.begin(), ready->second.common.end());
            } else
              sharedDeps.insert(whole);
          }
        }
        auto localDependencies = [&](int64_t first, int64_t count) {
          auto inputs = sharedDeps;
          for (auto [whole, ready] : operands)
            for (int64_t reg = first; reg < first + count; ++reg) {
              auto part = (*ready)[reg];
              inputs.insert(part < 0 ? whole : part);
            }
          return inputs;
        };
        if (scalarSignature) {
          // Scalar stores use the canonical thread. Scalar load results are
          // available in each physical wave, even for a uniform address.
          if (scalarMaskPrice) {
            auto dispatch = scalarMaskPrice->dispatch;
            std::string resource = "cu" + std::to_string(cu) + ":scalar_alu";
            auto control = task(includeTrace ? label + ":masked_scalar_dispatch" : std::string(),
                                deps, dispatch, Services{service(resource, dispatch)});
            deps.assign(1, control);
            scalarMaskDispatches += occurrences;
            if (provedScalarActive)
              provedActiveScalarDispatches += occurrences;
          }
          if (scalarActive && (!store || wave == 0)) {
            scalarRequestCounts[scalarSignature->str()] += occurrences;
            latency = scalarCompletion;
            if (scalarVectorPrice || scalarMaskPrice) {
              auto waveName = "cu" + std::to_string(cu) + ":slot" +
                  std::to_string(slot) + ":wave" + std::to_string(wave);
              const auto issue = scalarMaskPrice ? scalarMaskPrice->load.issue
                                                : scalarVectorPrice->issueInterval;
              if (scalarMaskPrice)
                scalarMaskRequests += occurrences;
              memoryDemand(services, 1, int64_t(scalarMaskPrice && wave > 0 &&
                                                profile.replicaReadBandwidth > 0.));
              services.push_back(service(waveName + ":memory_issue", issue));
              if (profile.requestsPerWave)
                holds.push_back(resource(waveName + ":global_inflight", profile.requestsPerWave));
            }
          }
        } else if (memory) {
          const auto &[batches, segments, replicas, packets, exactAnchors] = (*byWave)[wave];
          if (batches) {
            if (uniformGuarded)
              uniformGuardedRequests += occurrences * batches;
            if (signedPrefixGuarded)
              signedPrefixRequests += occurrences * batches;
            if (rowMasked) {
              rowActivityRequests += occurrences * batches;
              rowActivitySegments += occurrences * segments;
            }
            if (groupedSelect) {
              groupedRequests += occurrences * batches;
              groupedSegments += occurrences * segments;
            }
            if (symbolicAccess) {
              symbolicRequests += occurrences * batches;
              symbolicSegments += occurrences * segments;
              exactAnchorRequests += occurrences * exactAnchors;
            }
            std::string waveName = "cu" + std::to_string(cu) + ":slot" +
                  std::to_string(slot) + ":wave" + std::to_string(wave);
            const auto sharedBufferPrice = buffer && !store && !groupedSelect
                ? profile.sharedBufferRead.find({width, 1}) : profile.sharedBufferRead.end();
            auto chargeSharedBufferRead = [&](Services &requests, llvm::ArrayRef<MemoryPacket> group) {
              if (!stripedBufferRead && sharedBufferPrice == profile.sharedBufferRead.end())
                return;
              const auto count = llvm::count_if(group, [&](const auto &packet) {
                if (packet.activeSlots != vectorElements * h.waveSize)
                  return false;
                if (stripedBufferRead)
                  return packet.nonOverlappingLaneStride == stripedReadStride;
                return packet.denselyCoveredSegments && packet.segments * segmentBytes == width * h.waveSize;
              });
              if (count) {
                auto interval = stripedBufferRead ? *stripedBufferRead : sharedBufferPrice->second;
                requests.push_back(service(sharedBufferReadResource, count * interval));
                sharedBufferReadPackets += occurrences * count;
                if (logicalGroupsPerPacket > 1)
                  broadcastSharedPackets += occurrences * count;
                if (stripedBufferRead)
                  sharedStripedBufferReadPackets += occurrences * count;
              }
            };
            double interval=h.parameters.at("global_batch_interval")*batches;
            latency=h.parameters.at("global_latency")+(batches-1)*h.parameters.at("global_batch_interval");
            if (buffer) {
              const auto *endpoint = concurrentBufferPrices.empty() ? nullptr : concurrentBufferPrices[wave];
              std::optional<ExchangePrice> isolatedPrice;
              if (!endpoint && isolatedBufferFallback) {
                isolatedPrice = composeIsolatedBufferBatches(profile.bufferMemoryPrices,
                                                             store, width, batches);
                if (!isolatedPrice)
                  return fail("isolated wave buffer fallback missing a compatible batch endpoint");
                endpoint = &*isolatedPrice;
                isolatedBufferBatches[{store, width, batches}] += occurrences;
              } else if (!endpoint) {
                auto entry = profile.bufferMemoryPrices.find({store, width, batches});
                if (entry == profile.bufferMemoryPrices.end())
                  return fail("missing buffer memory service for " + name.str() +
                              " (" + std::to_string(width) + " bytes/lane, " +
                              std::to_string(batches) + " packets)");
                endpoint = &entry->second;
              }
              interval = endpoint->issue;
              // Ideal data reuse removes the downstream transfer and
              // completion delay. The physical request still occupies the
              // measured wave issue resource and depends on its index.
              latency = idealIndirectData ? interval : endpoint->completion;
              if (idealIndirectData)
                idealIndirectRequests += occurrences * batches;
              if (measuredIndirectData) {
                if (concurrentBufferPrices.empty())
                  return fail("measured indirect read requires a resident buffer endpoint");
                measuredIndirectRequests += occurrences * batches;
              }
              orderedBuffer = ordered && !concurrentBufferPrices.empty();
              if (orderedBuffer)
                issueRelease = interval;
              bufferRequestCounts[{store, width}] += occurrences * batches;
              // The tabulated endpoint is for the whole batch. Uniform issue
              // spacing is an explicit scenario, with the same first-to-last
              // endpoint when all operands are ready and resources uncontended.
              const int64_t logicalResults = vectorElements * logicalGroupsPerPacket;
              const bool packetReady = packetizeBuffer && denseRegisters &&
                  batches * logicalResults == work[wave] &&
                  int64_t(packets.size()) == batches && llvm::all_of(llvm::enumerate(packets), [&](auto item) {
                    const auto &packet = item.value();
                    const auto activeLanes = prefixBufferProgress ? 32 : h.waveSize;
                    return packet.registerGroup == int64_t(item.index()) &&
                           (rowMasked || packet.activeSlots == vectorElements * activeLanes);
                  });
              if (logicalGroupsPerPacket > 1 && !packetReady)
                return fail("physical buffer packet aliases require complete logical register ownership");
              if (packetReady) {
                if (exceedsTaskBudget(tasks.size() + packets.size() * (packedSelect ? 2 : 1) + 1))
                  return fail("whole-kernel buffer progress task budget exceeded");
                const auto spacing = interval / batches;
                const auto completion = latency - (batches - 1) * spacing;
                IDs completed, issueDeps;
                std::vector<int64_t> ready;
                ready.reserve(work[wave]);
                for (const auto &packet : packets) {
                  Services packetServices;
                  if (!idealIndirectData)
                    memoryDemand(packetServices, packet.segments, packet.replicas,
                                 adjustedDeviceBytes, revisitDiscount);
                  chargeSharedBufferRead(packetServices, packet);
                  packetServices.push_back(service(waveName + ":memory_issue", spacing));
                  auto first = packet.registerGroup * logicalResults;
                  auto inputs = operands.empty() ? IDs(deps.begin(), deps.end())
                                                 : localDependencies(first, logicalResults);
                  if (packedSelect) {
                    auto occupancy = computeService(*packedSelect, wave, 1).second;
                    auto selectName = includeTrace ? label + ":packed_offset" + std::to_string(first)
                                                   : std::string();
                    auto select = task(selectName, inputs,
                                       packedSelect->latency, Services{std::move(occupancy)});
                    inputs = IDs{select};
                  }
                  auto name = includeTrace ? label + ":buffer_packet" + std::to_string(packet.registerGroup)
                                           : std::string();
                  auto id = task(name, inputs, completion, std::move(packetServices), issueDeps);
                  if (orderedBuffer)
                    appendWaveIssue(wave, id, 0.);
                  ready.insert(ready.end(), logicalResults, id);
                  completed.insert(id);
                  issueDeps = {id};
                }
                auto end = task(label, completed, 0., {});
                registerReady[{instanceIndex, wave}].groups = std::move(ready);
                bufferProgressPackets += occurrences * batches;
                if (logicalGroupsPerPacket > 1) {
                  broadcastPackets += occurrences * batches;
                  broadcastRegisters += occurrences * work[wave];
                  broadcastSegments += occurrences * segments;
                }
                if (packedSelect)
                  packedOffsetSelections += occurrences * batches;
                if (!operands.empty())
                  bufferLocalInputs += occurrences * batches;
                output.push_back(end);
                terminal.push_back(end);
                continue;
              }
              if (packedSelect)
                return fail("packed predicate prices require complete register packet ownership");
            } else if (profile.version3) {
              requestCounts[{store, width}] += occurrences * batches;
              if (!profile.memoryPrices.empty()) {
                auto entry = profile.memoryPrices.find({store, width});
                if (entry == profile.memoryPrices.end())
                  return fail("missing global memory width service for " + name.str() +
                              " (" + std::to_string(width) + " bytes/lane)");
                const auto &price = entry->second;
                if (profile.requestsPerWave) {
                  if (exceedsTaskBudget(tasks.size() + packets.size() + 1))
                    return fail("whole-kernel global request task budget exceeded");
                  std::string queue = waveName + ":global_inflight";
                  auto queueID = resource(queue, profile.requestsPerWave);
                  IDs completed, issueDeps;
                  std::vector<int64_t> ready;
                  if (denseRegisters && !store)
                    ready.assign(work[wave], -1);
                  bool anyReleased = false;
                  auto sharedMemory = profile.sharedGlobalMemory.find({store, width});
                  for (size_t i = 0; i < packets.size(); ++i) {
                    Services packetServices;
                    const auto &packet = packets[i];
                    memoryDemand(packetServices, packet.segments, packet.replicas);
                    double spacing = i + 1 < packets.size()
                        ? price.lastIssue(i + 2) - price.lastIssue(i + 1)
                        : price.issueInterval;
                    packetServices.push_back(service(waveName + ":memory_issue", spacing));
                    if (sharedMemory != profile.sharedGlobalMemory.end() &&
                        packet.denselyCoveredSegments &&
                        packet.activeSlots == vectorElements * h.waveSize &&
                        packet.segments * segmentBytes == width * h.waveSize) {
                      packetServices.push_back(service(sharedMemoryResource, sharedMemory->second));
                      sharedGlobalPackets[store] += occurrences;
                    }
                    auto packetLabel = includeTrace ? label + ":request" + std::to_string(i) : std::string();
                    auto dataDeps = i == 0 ? llvm::ArrayRef<int64_t>(deps) : llvm::ArrayRef<int64_t>();
                    int64_t id = task(packetLabel, dataDeps, price.completionAnchor,
                        std::move(packetServices), issueDeps, Holds{queueID});
                    if (ordered)
                      appendWaveIssue(wave, id, 0.);
                    completed.insert(id);
                    issueDeps = {id};
                    // Only expose packets whose entire register interval is
                    // present for every lane. Masked or absent groups keep
                    // the whole-wave producer dependency for those registers.
                    auto first = packet.registerGroup * vectorElements;
                    auto last = first + vectorElements;
                    if (!ready.empty() && last <= work[wave] &&
                        packet.activeSlots == vectorElements * h.waveSize) {
                      std::fill(ready.begin() + first, ready.begin() + last, id);
                      anyReleased = true;
                      releasedLoadPackets += occurrences;
                    }
                  }
                  if (anyReleased)
                    registerReady[{instanceIndex, wave}].groups = std::move(ready);
                  packetCount += occurrences * int64_t(packets.size());
                  int64_t end = task(label, completed, 0., {});
                  output.push_back(end);
                  terminal.push_back(end);
                  continue;
                }
                double lastIssue = price.lastIssue(batches);
                interval = lastIssue + price.issueInterval;
                latency = lastIssue + price.completionAnchor;
              }
            }
            if (!idealIndirectData)
              memoryDemand(services, segments, replicas, adjustedDeviceBytes, revisitDiscount);
            chargeSharedBufferRead(services, packets);
            services.push_back(service(waveName + ":memory_issue", interval));
          }
        } else if (barrier) latency=h.parameters.at("barrier_latency");
        else if (!representationOnly && (control || work[wave])) {
          int64_t count = control ? 1 : work[wave];
          if (consumers != consumerMasks.end() && !(consumers->second & (uint64_t{1} << wave))) {
            omittedGroups[opId] += occurrences * count;
          } else {
            auto &p = price->second;
            orderedCompute = ordered && p.pipeline == "valu";
            if (!operands.empty() && count == work[wave]) {
              struct Fragment { int64_t count; IDs dependencies; };
              std::vector<Fragment> fragments;
              for (int64_t reg = 0; reg < count; ++reg) {
                auto inputs = localDependencies(reg, 1);
                if (!fragments.empty() && inputs == fragments.back().dependencies)
                  ++fragments.back().count;
                else
                  fragments.push_back({1, std::move(inputs)});
              }
              if (fragments.size() > 1) {
                if (exceedsTaskBudget(tasks.size() + fragments.size() + 1))
                  return fail("whole-kernel register dependency task budget exceeded");
                std::vector<int64_t> ready;
                ready.reserve(count);
                IDs completed, issueDeps;
                for (const auto &fragment : fragments) {
                  auto [interval, occupancy] = computeService(p, wave, fragment.count);
                  auto name = includeTrace ? label + ":register" + std::to_string(ready.size()) : std::string();
                  auto finish = task(name, fragment.dependencies,
                      p.latency + (fragment.count - 1) * interval,
                      Services{std::move(occupancy)}, issueDeps);
                  if (orderedCompute)
                    appendWaveIssue(wave, finish, (fragment.count - 1) * interval);
                  ready.insert(ready.end(), fragment.count, finish);
                  completed.insert(finish);
                  issueDeps = {finish};
                }
                auto end = task(label, completed, 0., {});
                registerReady[{instanceIndex, wave}].groups = std::move(ready);
                output.push_back(end);
                terminal.push_back(end);
                fragmentedWaveOps += occurrences;
                computeFragments += occurrences * int64_t(fragments.size());
                if (waveIssueEnabled && !orderedCompute)
                  waveIssueTail[wave] = -1;
                continue;
              }
            }
            auto issue = computeService(p, wave, count);
            latency = p.latency + (count - 1) * issue.first;
            issueRelease = (count - 1) * issue.first;
            services.push_back(std::move(issue.second));
          }
        }
        auto groupedSelection = [&](llvm::StringRef suffix, llvm::ArrayRef<int64_t> inputs) {
          auto issue = computeService(*groupedSelect, wave, 1);
          auto selection = task(includeTrace ? label + suffix.str() : std::string(), inputs,
                                groupedSelect->latency, Services{std::move(issue.second)});
          if (ordered && groupedSelect->pipeline == "valu")
            appendWaveIssue(wave, selection, 0.);
          return selection;
        };
        if (groupedSelect) {
          auto offset = groupedSelection(":masked_offset", deps);
          deps.assign(1, offset);
        }
        int64_t id=task(label,deps,latency,std::move(services),{},std::move(holds));
        if (profile.loopBufferIssueLookahead && buffer && !store) {
          if (bufferIssueCandidate && byWave && (*byWave)[wave].count == 1 &&
              !concurrentBufferPrices.empty()) {
            appendBufferIssue(wave, id, concurrentBufferPrices[wave]->issue);
          } else {
            bufferIssuePrefixes[wave].clear();
          }
        }
        if (orderedCompute || orderedBuffer)
          appendWaveIssue(wave, id, issueRelease);
        else if (waveIssueEnabled && !representationOnly &&
                 !(memory && ordered && !scalarSignature))
          waveIssueTail[wave] = -1;
        if (groupedFill) {
          id = groupedSelection(":masked_fill", {id});
          groupedFills += occurrences;
        }
        output.push_back(id);terminal.push_back(id);
        if (exceedsTaskBudget(tasks.size())) return fail("whole-kernel semantic service task budget exceeded");
      }
      if (opId == matrixLoopId && name == "scf.for.exit" && matrixReturnNs > 0.) {
        IDs ready(output.begin(), output.end());
        auto converted = task("mmac_result_conversion", ready, matrixReturnNs, {});
        std::fill(output.begin(), output.end(), converted);
        terminal.push_back(converted);
        if (matrixResultExchange->write)
          priorScratchUsers = IDs{converted};
        coverage["ttg.convert_layout|projected_mmac_result"] += occurrences;
      }
      if (profile.bufferStoreDrain && buffer && store)
        lastBufferStore = instanceIndex;
      mapped.push_back(std::move(output)); coverage[key] += occurrences;
    }
    if (terminal.empty())
      terminal.push_back(begin);
    if (!std::is_sorted(terminal.begin(), terminal.end()))
      llvm::sort(terminal);
    terminal.erase(std::unique(terminal.begin(), terminal.end()), terminal.end());
    int64_t end=task("cta"+std::to_string(cta)+":complete",terminal,0.,{});
    if (exceedsTaskBudget(tasks.size()))
      return fail("whole-kernel CTA completion task budget exceeded");
    virtualTaskCount += occurrences * (end - begin + 1);
    if (internCTATasks) {
      std::vector<unsigned> invocationResources;
      auto key = ctaTaskKey(graph, begin, invocationResources);
      if (!key)
        return fail("shared exact CTA graph has a non-local task dependency");
      auto [entry, added] = ctaTemplates.try_emplace(
          std::move(*key), CTATaskTemplate{unsigned(begin), unsigned(end + 1), invocationResources});
      const auto &model = entry->second;
      EarlyRepeatedSlot invocation;
      invocation.begin = model.begin;
      invocation.end = model.end;
      if (!added) {
        for (auto [from, to] : llvm::zip_equal(model.resources, invocationResources))
          if (from != to)
            invocation.resources.try_emplace(from, to);
        tasks.resize(begin);
      } else if (tasks.size() > taskBudget) {
        return fail("distinct CTA graphs exceed whole-kernel semantic service task budget");
      }
      exactCTAs.push_back(std::move(invocation));
      continue;
    }
    if (shareResidentTemplates) {
      sharedSlots[cta].begin = begin;
      sharedSlots[cta].end = tasks.size();
      auto prefix = "cu" + std::to_string(cu) + ":";
      llvm::DenseSet<unsigned> referenced;
      auto recordResource = [&](unsigned id) {
        auto name = llvm::StringRef(graph.resources[id].name);
        if (name.starts_with(prefix)) {
          referenced.insert(id);
          return true;
        }
        return name == "global_device" || name == "replicated_read_cache";
      };
      for (auto &row : llvm::ArrayRef(tasks).slice(begin, tasks.size() - begin))
        if (!llvm::all_of(row.requests, [&](const auto &request) { return recordResource(request.resource); }) ||
            !llvm::all_of(row.holds, recordResource))
          return fail("shared CTA template has an unsupported resource scope");
      auto &local = localTemplateResources[slot];
      local.append(referenced.begin(), referenced.end());
      llvm::sort(local);
    } else if (repeatGrid) {
      ctaEnds.push_back(tasks.size());
    }
    slotFinish[{cu,slot}]=end;
    if (includeTrace) {
      Object row{{"cta",cta},{"cu",cu},{"resident_slot",slot},{"begin_task",begin},{"end_task",end}};
      if (mixture)
        row["load_sign"] = nonnegative ? "nonnegative" : "negative";
      ctaRows.push_back(std::move(row));
    }
    const size_t tasksPerCTA = tasks.size();
    if (cta != 0 || !singleRoundTemplate ||
        tasksPerCTA * (total - 1) + taskHighWatermark > taskBudget)
      continue;
    if (!llvm::all_of(graph.resources, [](const auto &entry) {
          return llvm::StringRef(entry.name).starts_with("cu0:") ||
                 entry.name == "global_device" || entry.name == "replicated_read_cache";
        }))
      continue;

    // Clone the local topology in launch order. Only CU-local resource
    // identities move. All CTAs still contend on the same global calendars.
    tasks.reserve(tasksPerCTA * total);
    const unsigned resourcesPerCTA = graph.resources.size();
    llvm::SmallVector<unsigned, 32> resourceRemap(resourcesPerCTA);
    for (unsigned nextCTA = 1; nextCTA < total; ++nextCTA) {
      const auto cuPrefix = "cu" + std::to_string(nextCTA);
      for (unsigned id = 0; id < resourcesPerCTA; ++id) {
        const auto &spec = graph.resources[id];
        llvm::StringRef name(spec.name);
        resourceRemap[id] = name.starts_with("cu0:")
            ? resource(cuPrefix + name.drop_front(3).str(), spec.channels)
            : id;
      }
      const unsigned firstTask = tasks.size();
      for (unsigned id = 0; id < tasksPerCTA; ++id) {
        auto &copy = tasks.emplace_back(tasks[id]);
        for (auto &edge : copy.dependencies)
          edge += firstTask;
        for (auto &edge : copy.issueDependencies)
          edge += firstTask;
        for (auto &request : copy.requests)
          request.resource = resourceRemap[request.resource];
        for (auto &hold : copy.holds)
          hold = resourceRemap[hold];
      }
    }

    // Counts from the first CTA describe every peer with this geometry.
    auto scale = [total](auto &counts) {
      for (auto &[key, count] : counts)
        count *= total;
    };
    scale(coverage);
    scale(requestCounts);
    scale(bufferRequestCounts);
    scale(bufferConcurrentBatches);
    scale(compactBufferBatches);
    scale(staticBufferBatches);
    scale(isolatedBufferBatches);
    for (auto &[key, estimate] : residencyInterpolations)
      if (estimate)
        estimate->waveBatches *= total;
    scale(scalarRequestCounts);
    scale(omittedGroups);
    for (auto *count :
         {&virtualTaskCount, &aliasedForwardingTasks, &cacheReplicaBytes, &packetCount, &omittedIndirectDeviceBytes,
          &bufferStoreDrainEdges, &invariantDeviceBytes,
          &sharedGlobalPackets[0], &sharedGlobalPackets[1], &sharedBufferReadPackets,
          &sharedStripedBufferReadPackets, &symbolicRequests,
          &symbolicSegments, &exactAnchorRequests, &uniformGuardedLoads, &uniformGuardedRequests,
          &signedPrefixLoads, &signedPrefixRequests, &rowActivityLoads, &rowActivitySegments,
          &rowActivityRequests, &groupedLoads, &groupedSegments, &groupedRequests, &groupedFills,
          &provedGroupedLoads, &matchingGroupedLoads,
          &scalarMaskDispatches, &scalarMaskRequests, &provedActiveScalarDispatches,
          &rowPrefixLoads, &releasedLoadPackets, &fragmentedWaveOps,
          &computeFragments, &bufferProgressPackets, &bufferLocalInputs, &forwardedViews,
          &packedOffsetSelections, &releasedRowPackets, &addedWaveIssueEdges,
          &broadcastPackets, &broadcastRegisters, &broadcastSegments, &broadcastSharedPackets})
      *count *= total;
    break;
  }
  result["fresh_ownership_analyses"] = int64_t(loopGroups ? loopGroups->groupSizes.size() : mixture ? 2 : 1);
  result["dynamic_access_scenes"] = dynamicScenes;
  if (collectPriceKeys) {
    result["inspected_cta_templates"] = inspectedCTATemplates;
    result["inventory_fresh_access_analyses"] = freshMemoryAnalyses;
    result["price_key_inventory"] = inventory.finish(true);
    return result;
  }
  if ((repeatGrid || internCTATasks) && virtualTaskCount > repeatedGridSearchBudget)
    return fail("repeated CTA task visits exceed resource interval search budget");
  Object traceGraph;
  if (includeTrace) traceGraph = serializeEarlyServiceGraph(graph);
  auto schedule = internCTATasks ? scheduleSharedExactGridServices(graph, exactCTAs,
                                                                 slotCount, taskBudget, total, calendarLimit)
                             : !sharedSlots.empty() ? scheduleSharedRepeatedGridServices(graph, sharedSlots, unsigned(total), calendarLimit)
                             : repeatGrid ? scheduleRepeatedGridServices(graph, ctaEnds, unsigned(total),
                                                                        profile.readyResourceOrder, calendarLimit)
                             : includeTrace ? scheduleEarlyServices(traceGraph, true, profile.readyResourceOrder)
                                            : scheduleEarlyServices(graph, profile.readyResourceOrder,
                                                                    taskBudget);
  if (auto bound = schedule.getNumber("calendar_demand_pruned"))
    result["calendar_demand_pruned"] = *bound;
  if (!schedule.getBoolean("available").value_or(false))
    return fail(schedule.getString("failure").value_or("service schedule failed"));
  Object covered; for (auto &[key,count] : coverage) covered[key]=count;
  recordBufferRegisterAliases(false);
  result["available"]=true;result["score_available"]=true;
  result["fresh_memory_access_analyses"]=freshMemoryAnalyses;
  double serviceTime = *schedule.getNumber("makespan_ns");
  double predictedTime = serviceTime;
  auto ctaCluster = module->getAttrOfType<mlir::IntegerAttr>("ttg.num-ctas");
  if (profile.ctaTurnover && grid[1] == 1 && grid[2] == 1 && ctaCluster &&
      ctaCluster.getInt() == 1 && llvm::is_contained({1, 2, 4, 8}, warps)) {
    const auto &price = *profile.ctaTurnover;
    if (total >= price.minimumGridCTAs && total <= price.maximumGridCTAs) {
      double turnoverTime = price.nsPerGridCTA * total;
      predictedTime = std::max(serviceTime, turnoverTime);
      result["cta_turnover_floor"] = Object{
          {"ns_per_grid_cta", price.nsPerGridCTA}, {"floor_ns", turnoverTime},
          {"service_graph_ns", serviceTime}, {"dominates", turnoverTime > serviceTime},
          {"source", price.source}};
    }
  }
  result["predicted_kernel_time_ns"] = predictedTime;
  result["grid_ctas"]=int64_t(total);result["num_warps"]=warps;
  result["semantic_coverage"]=std::move(covered);result["service_task_count"]=virtualTaskCount;
  if (profile.compactForwardingTasks)
    result["aliased_forwarding_tasks"] = aliasedForwardingTasks;
  if (repeatGrid)
    result["repeated_grid"] = std::move(*schedule.get("repeated_grid"));
  if (internCTATasks) {
    result["exact_cta_graph_reuse"] = Object{
        {"distinct_graphs", int64_t(ctaTemplates.size())},
        {"resident_slots", slotCount}, {"stored_tasks", int64_t(tasks.size())},
        {"scheduled_tasks", virtualTaskCount}, {"scheduled_ctas", int64_t(total)}};
  }
  result["critical_path_lower_bound_ns"]=*schedule.getNumber("critical_path_lower_bound_ns");
  result["resource_demand_lower_bound_ns"]=*schedule.getNumber("resource_demand_lower_bound_ns");
  result["resource_demands"]=std::move(*schedule.get("resource_demands"));
  result["scheduling_policy"]="x-fast CTA enumeration; round-robin CU assignment; cyclic resident slots; per-wave dependency DAG; profile-declared CU pipelines and issue partitions";
  if (profile.readyResourceOrder)
    result["resource_order"] = schedule.getString("scheduler")->str();
  Array partitioned;for(auto &name:profile.partitionedPipelines)partitioned.push_back(name);
  result["compute_partitioning"]=Object{{"count",profile.partitionsPerCU},{"pipelines",std::move(partitioned)},
      {"wave_assignment","(resident_slot*num_warps+wave)%partition_count"},
      {"rate_policy","profile rate is aggregate per CU; each partition receives rate/count"},
      {"hardware_scheduler_claimed",false}};
  result["loop_policy"] = loopGroups
      ? "exact per-CTA loop bounds grouped by identical bounds and steps; memory geometry evaluated at the actual CTA"
      : "uniform known bounds; explicit enter/iteration/exit services; SSA and memory dependencies preserved across iterations; no implicit LLVM unroll discount";
  result["resource_estimate_policy"]="unpacked SSA pressure with current-attribute shared capacity; conditional estimate, not final register allocation";
  if (matrixDot)
    result["resource_estimate_policy"] =
        "one CTA per CU; phased scratch on supported accumulator loop; register spills outside scenario";
  result["memory_service_policy"] = profile.replicaReadBandwidth > 0
      ? "identical load batches within one operation/CTA: first to global device, repeats to a conditional shared cache service"
      : "sum per-wave batch segments at profile segment size; effective service demand, not a DRAM traffic claim";
  if (profile.retainWaveReadSegments)
    result["memory_service_policy"] = "identical batch reuse plus prior exact segments in the same wave and default-cache load instance; ideal retention scenario";
  if (profile.version3) {
    Array counts, omitted;
    for (auto &[key, count] : requestCounts)
      counts.push_back(Object{{"direction", key.first ? "store" : "load"},
                              {"lane_bytes", key.second}, {"wave_requests", count}});
    for (auto &[operation, count] : omittedGroups)
      omitted.push_back(Object{{"operation", operation}, {"register_groups", count},
                               {"semantic", nodes.at(operation)->getString("operation")->str()}});
    result["global_wave_requests"] = std::move(counts);
    const bool hasGlobalRead = !requestCounts.empty() && !requestCounts.begin()->first.first;
    const bool hasGlobalWrite = !requestCounts.empty() && requestCounts.rbegin()->first.first;
    // The queued global-memory scenario has standalone request anchors.
    // Mixed streams across multiple admission windows still need validation.
    if (profile.requestsPerWave && total > slotCount && hasGlobalRead && hasGlobalWrite)
      restrictDeployment("global-read-write-multiple-resident-rounds");
    if (!bufferRequestCounts.empty()) {
      Array bufferCounts;
      for (auto &[key, count] : bufferRequestCounts)
        bufferCounts.push_back(Object{{"direction", key.first ? "store" : "load"},
                                      {"lane_bytes", key.second}, {"wave_requests", count}});
      result["buffer_wave_requests"] = std::move(bufferCounts);
    }
    if (!bufferConcurrentBatches.empty() || !compactBufferBatches.empty() ||
        !staticBufferBatches.empty()) {
      Array batches;
      for (const auto &[key, count] : bufferConcurrentBatches) {
        const auto &[store, width, packets, waves, ctas, lanes, order, stripe, role,
                      basis, origin, prefixColumns] = key;
        Object batch{{"direction", store ? "store" : "load"},
                                 {"lane_bytes", width}, {"packets", packets},
                                 {"waves_per_cta", waves}, {"active_ctas_per_cu", ctas},
                                 {"lane_pattern", lanes}, {"packet_order", order},
                                 {"packets_per_stripe", stripe}, {"wave_role", role},
                                 {"wave_batches", count}};
        if (!basis.empty()) {
          batch["address_basis_bytes"] = Array(basis);
          batch["origin_phase_bytes"] = origin;
        }
        if (prefixColumns)
          batch["row_prefix_columns"] = prefixColumns;
        batches.push_back(std::move(batch));
      }
      for (const auto &[key, count] : compactBufferBatches) {
        const auto &[store, width, ctas, masks, basis, origin] = key;
        Array waveMasks;
        for (auto mask : masks)
          waveMasks.push_back(llvm::utohexstr(mask, true));
        Object batch{{"direction", store ? "store" : "load"}, {"lane_bytes", width},
                     {"packets", 1}, {"waves_per_cta", int64_t(masks.size())},
                     {"active_ctas_per_cu", ctas},
                     {"packet_order", basis.empty() ? "compact-mask" : "single-wave-address-basis"},
                     {"wave_masks", std::move(waveMasks)},
                     {"wave_batches", count * int64_t(masks.size())}};
        if (!basis.empty()) {
          batch["address_basis_bytes"] = Array(basis);
          batch["origin_phase_bytes"] = origin;
        }
        batches.push_back(std::move(batch));
      }
      for (const auto &[key, count] : staticBufferBatches) {
        const auto &[store, width, waves, packets, ctas, offsets] = key;
        batches.push_back(Object{{"direction", store ? "store" : "load"},
            {"lane_bytes", width}, {"packets", packets}, {"waves_per_cta", waves},
            {"active_ctas_per_cu", ctas}, {"packet_order", "static-packet-offsets"},
            {"wave_batches", count * waves}, {"active_packet_lanes",
              int64_t(llvm::count_if(offsets, [](int64_t offset) { return offset >= 0; }))}});
      }
      if (!staticBufferBatches.empty())
        restrictDeployment("buffer-static-masked-packet-composition");
      result["buffer_concurrency"] = Object{
          {"source", profile.bufferConcurrencySource}, {"batches", std::move(batches)},
          {"placement_scenario", "round-robin grid and estimated resident CTA window"},
          {"completion_granularity", "whole wave batch result"}};
      if (profile.bufferWindowPolicy != "round-robin")
        (*result.getObject("buffer_concurrency"))["window_policy"] = profile.bufferWindowPolicy;
      // Synchronous batch probes anchor uniform resident windows. Retain the
      // round-robin extrapolation for ranking diagnostics on uneven windows.
      const bool mixedResidency = total > cus && total % cus && total / cus < resident;
      if (mixedResidency)
        restrictDeployment("buffer-mixed-resident-cta-windows");
      if (usedBufferAddressBasis)
        restrictDeployment("buffer-address-basis-composition", !mixedResidency);
      if (llvm::any_of(compactBufferBatches, [](const auto &batch) {
            return std::get<4>(batch.first).empty();
          }))
        restrictDeployment("buffer-compact-mask-composition", !mixedResidency && !usedBufferAddressBasis);
    }
    if (!isolatedBufferBatches.empty()) {
      Array batches;
      for (const auto &[key, occurrences] : isolatedBufferBatches) {
        auto [store, width, packets] = key;
        batches.push_back(Object{{"direction", store ? "store" : "load"},
                                 {"lane_bytes", width}, {"packets", packets},
                                 {"wave_batches", occurrences}});
      }
      result["isolated_wave_buffer_fallback"] = Object{
          {"scope", "proved packet and segment geometry, default-cache buffer accesses"},
          {"source", "profile buffer_memory isolated Wave64 issue and return endpoints"},
          {"issue_policy", "sum measured batch issue windows with overlapping return tails"},
          {"calibrated_resident_endpoint", false}, {"batches", std::move(batches)}};
    }
    result["width_specific_memory_services"] = !profile.memoryPrices.empty();
    result["memory_width_policy"] = "HCU plain load/store AxisInfo contiguity and mask cap, with per-scene address geometry";
    result["replica_cache_effective_bytes"] = cacheReplicaBytes;
    result["store_consumer_wave_policy"] =
        profile.storeConsumerWaves && straightLineBody ? "same-encoding-pointwise-store-consumers" : "all-owners";
    result["omitted_pure_work"] = std::move(omitted);
    if (profile.requestsPerWave)
      result["global_request_queue"] = Object{{"requests_per_wave", int64_t(profile.requestsPerWave)},
          {"source", profile.queueSource}, {"modeled_packets", packetCount},
          {"completion_granularity", useRegisterDependencies ? "register groups for eligible consumers" : "whole TTGIR result per wave"},
          {"hardware_capacity_claimed", false}};
    if (profile.sharedReadWrite)
      result["shared_global_memory"] = Object{{"source", profile.sharedGlobalMemorySource},
          {"modeled_load_packets", sharedGlobalPackets[0]},
          {"modeled_store_packets", sharedGlobalPackets[1]},
          {"scope", "full-wave dense segment loads and stores sharing one effective CU resource"}};
    else if (!profile.sharedGlobalMemory.empty())
      result["shared_global_load"] = Object{{"source", profile.sharedGlobalMemorySource},
          {"modeled_packets", sharedGlobalPackets[0]},
          {"scope", "full wave dense segment loads at measured widths; concurrent bound"}};
    if (useScalarMemory) {
      Object counts;
      for (auto &[signature, count] : scalarRequestCounts)
        counts[signature] = count;
      result["scalar_memory"] = Object{{"source", profile.scalarMemorySource},
          {"active_wave_requests", std::move(counts)},
          {"scalar_cache_policy", "per-wave dependency completion scenario"},
          {"global_vector_policy", "one active segment with existing wave issue and queue services"}};
    }
    if (useSymbolicLoads)
      result["symbolic_tensor_loads"] = Object{{"source", profile.symbolicLoadSource},
          {"overlap", profile.symbolicSameTranslation ? "same_translation" : "disjoint"},
          {"wave_requests", symbolicRequests}, {"covered_segments", symbolicSegments},
          {"requests_with_proven_segment_count", exactAnchorRequests}};
    if (profile.uniformLoadGuard != UniformLoadGuard::Unknown)
      result["uniform_load_guards"] = Object{
          {"scenario", isActiveLoadGuard(profile.uniformLoadGuard) ? "active" : "inactive"},
          {"guarded_load_instances", uniformGuardedLoads},
          {"guarded_wave_requests", uniformGuardedRequests},
          {"measured_guard_frequency_used", false}};
    if (includesSignedPrefix(profile.uniformLoadGuard))
      result["signed_prefix_loads"] = Object{
          {"threshold_endpoint", isActiveLoadGuard(profile.uniformLoadGuard) ? "maximum" : "minimum"},
          {"guarded_load_instances", signedPrefixLoads},
          {"guarded_wave_requests", signedPrefixRequests},
          {"measured_threshold_distribution_used", false}};
    if (useRegisterDependencies)
      result["register_dependencies"] = Object{{"source", profile.registerDependencySource},
          {"scope", profile.bufferBatchProgress
              ? "physical-register SSA edges and local views in the expanded execution"
              : profile.registerReductionInputs
              ? "direct same-encoding tensor SSA and proved row reduction inputs in one dependence scope"
              : "direct same-encoding tensor SSA in a straight-line block"},
          {"straight_line_block", registerBody != nullptr},
          {"released_full_load_packets", releasedLoadPackets},
          {"fragmented_wave_operations", fragmentedWaveOps}, {"compute_fragments", computeFragments},
          {"released_row_packets", releasedRowPackets}};
    if (!profile.waveIssueOrderSource.empty())
      result["wave_issue_order"] = Object{{"source", profile.waveIssueOrderSource},
          {"enabled_in_body", waveIssueEnabled}, {"added_edges", addedWaveIssueEdges},
          {"scope", profile.loopBufferIssueLookahead
              ? "bounded bypass of full single-packet buffer reads in expanded loop iterations"
              : profile.loopLocalWaveIssueOrder
              ? "local VALU and priced global tensor requests within expanded loop iterations"
              : "local VALU and priced global tensor requests in TTGIR order"},
          {"completion_edges_preserved", true}, {"backend_order_claimed", false}};
    if (profile.loopBufferIssueLookahead)
      (*result.getObject("wave_issue_order"))["buffer_read_lookahead"] =
          int64_t(*profile.loopBufferIssueLookahead);
  }
  if (profile.loopLocalWaveIssueOrder)
    restrictDeployment("loop-local-wave-issue-order-unvalidated");
  if (profile.validUniformBufferTranslation)
    restrictDeployment("uniform-buffer-translation-range-unvalidated");
  else if (hasIndirectBufferLoad)
    restrictDeployment("indirect-buffer-load-reuse-unvalidated");
  else if (result.get("buffer_uniform_translation"))
    restrictDeployment("indirect-buffer-store-placement-unvalidated");
  if (idealIndirectRequests)
    result["indirect_buffer_read_reuse"] = Object{
        {"scenario", "ideal-data"}, {"wave_requests_retaining_issue", idealIndirectRequests},
        {"data_service_removed", true}, {"runtime_index_values_used", false},
        {"hardware_latency_bound_claimed", false}};
  if (measuredIndirectRequests)
    result["indirect_buffer_read_reuse"] = Object{
        {"scenario", "measured-endpoints"}, {"source", profile.indirectBufferSource},
        {"wave_requests_retaining_issue", measuredIndirectRequests},
        {"data_service_removed", false}, {"runtime_index_values_used", false},
        {"hardware_latency_bound_claimed", false}};
  if (omittedIndirectDeviceBytes)
    result["indirect_buffer_device_service_counterfactual"] = Object{
        {"device_bytes_removed", omittedIndirectDeviceBytes}, {"issue_and_wait_preserved", true},
        {"replica_service_preserved", true}, {"runtime_index_values_used", false}};
  if (matrixDot)
    restrictDeployment("matrix-kernel-occupancy-and-suffix-unvalidated");
  if (mixture)
    restrictDeployment("scalar-load-branch-mixture-unvalidated");
  else if (scalarBranchScenario)
    restrictDeployment("scalar-load-branch-mixed-grid-unvalidated");
  if (profile.bufferBatchProgress) {
    restrictDeployment("buffer-batch-progress-scenario-unvalidated");
    result["buffer_batch_progress"] = Object{
        {"issued_packets", bufferProgressPackets}, {"packets_with_local_inputs", bufferLocalInputs},
        {"forwarded_view_wave_instances", forwardedViews},
        {"cadence", "uniform within measured batch endpoints"},
        {"packet_timing_measured", false}, {"additional_buffer_queue_charged", false}};
  }
  if (rowActivity) {
    restrictDeployment("buffer-row-activity-scenario-unvalidated");
    result["buffer_row_activity"] = Object{
        {"active_rows_per_64", int64_t(rowActivity->activeRowsPer64)},
        {"pattern", rowActivity->spread ? "spread" : "cluster"},
        {"load_instances", rowActivityLoads}, {"wave_requests", rowActivityRequests},
        {"covered_segments", rowActivitySegments}, {"target_data_values_used", false},
        {"masked_offset_preparation_priced", packedOffsetSelections > 0}};
    if (packedOffsetSelections)
      result["packed_buffer_predicate"] = Object{
          {"offset_selections", packedOffsetSelections},
          {"comparison_and_intersection_prices_replaced", true},
          {"exact_lowering_claimed", false}};
    if (rowPrefixLoads)
      (*result.getObject("buffer_row_activity"))["prefix_load_instances"] = rowPrefixLoads;
  }
  auto restriction = result.getString("deployment_ineligible_reason");
  if (readWindow)
    restrictDeployment("buffer-read-window-scenario-unvalidated",
                       !restriction || *restriction == "buffer-address-basis-composition");
  if (profile.refineGlobalMemoryOrder)
    restrictDeployment("refined-global-memory-order-unvalidated");
  if (!profile.sharedBufferRead.empty()) {
    restrictDeployment("shared-buffer-read-composition-unvalidated");
    result["shared_buffer_read"] = Object{{"source", profile.sharedBufferReadSource},
        {"modeled_packets", sharedBufferReadPackets},
        {"striped_packets", sharedStripedBufferReadPackets},
        {"scope", "measured full-wave buffer geometries sharing one effective CU resource"}};
  }
  if (accountInvariant) {
    restrictDeployment("grid-invariant-buffer-cache-unvalidated");
    result["grid_invariant_buffer_counterfactual"] = Object{
        {"static_buffer_reads", int64_t(invariantGridReads.size())},
        {"device_bytes_removed", invariantDeviceBytes - (accountInvariantOnce ? invariantDeviceBytes / total : 0)},
        {"issue_wait_and_replica_service_preserved", true}, {"hardware_cache_hits_claimed", false}};
    if (accountInvariantOnce)
      (*result.getObject("grid_invariant_buffer_counterfactual"))["device_bytes_amortized"] = invariantDeviceBytes / total;
  }
  if (profile.privateBufferRevisit) {
    restrictDeployment("private-buffer-revisit-device-service-unvalidated");
    result["private_buffer_revisit_counterfactual"] = Object{
        {"source", profile.privateBufferRevisit->source},
        {"matched_read_instances_per_cta", int64_t(privateRevisitDiscounts.size())},
        {"eligible_device_bytes", privateRevisitConsideredBytes},
        {"removed_device_bytes", privateRevisitSavedBytes},
        {"issue_wait_and_replica_service_preserved", true}};
  }
  if (profile.bufferStoreDrain)
    (*result.getObject("refined_global_memory_order"))["same_wave_store_drain_edges"] = bufferStoreDrainEdges;
  if (groupedLoads) {
    restrictDeployment("buffer-grouped-predicate-scenario-unvalidated");
    result["buffer_grouped_predicate"] = Object{
        {"source", profile.groupedPredicateReads->source},
        {"group_lanes", int64_t(predicateActivity->groupLanes)},
        {"active_groups", int64_t(predicateActivity->activeGroups)},
        {"load_instances", groupedLoads}, {"wave_requests", groupedRequests},
        {"proved_load_instances", provedGroupedLoads},
        {"proved_matching_load_instances", matchingGroupedLoads},
        {"wave_segment_occurrences", groupedSegments},
        {"masked_offset_selections", groupedRequests}, {"masked_fill_selections", groupedFills},
        {"target_data_values_used", false}};
  }
  if (scalarMaskDispatches) {
    restrictDeployment("runtime-scalar-bf16-mask-scenario-unvalidated");
    result["runtime_scalar_bf16_mask"] = Object{
        {"source", profile.scalarBF16Mask->source},
        {"scenario", profile.scalarBF16Mask->assumeActive ? "active" : "inactive"},
        {"wave_dispatches", scalarMaskDispatches}, {"wave_requests", scalarMaskRequests},
        {"proved_always_active_dispatches", provedActiveScalarDispatches},
        {"proved_matching_dispatches",
         profile.scalarBF16Mask->assumeActive ? provedActiveScalarDispatches : 0},
        {"active_address_range_proved", true}, {"target_data_values_used", false}};
  }
  if (groupedLoads && scalarMaskDispatches) {
    result["masked_vmem_read_write_scope"] = Object{
        {"max_header_buffer_reads_per_cta", maskedReadWriteScope.headerReads},
        {"max_scalar_reads_per_cta", maskedReadWriteScope.scalarReads},
        {"max_output_buffer_writes_per_cta", maskedReadWriteScope.outputWrites},
        {"ordered_header_scalar_and_terminal_writes", maskedReadWriteScope.terminalWrites},
        {"read_write_storage_disjoint", maskedReadWriteScope.storageDisjoint},
        {"memory_argument_roots_known", maskedReadWriteScope.knownRoots}};
  }
  // The standalone buffer prices do not bound read/write overlap when
  // multiple CTA windows of straight-line work share the device. Keep the
  // score for diagnosis, but require an independently calibrated admission
  // scenario before deploying a replacement in this domain.
  if (total > slotCount && !bufferRequestCounts.empty() &&
      !bufferRequestCounts.begin()->first.first &&
      bufferRequestCounts.rbegin()->first.first) {
    auto functions = module.getOps<mlir::triton::FuncOp>();
    if (std::distance(functions.begin(), functions.end()) == 1) {
      auto &body = (*functions.begin()).getBody();
      if (body.hasOneBlock() && llvm::none_of(body.front(), [](mlir::Operation &op) {
            return op.getNumRegions() != 0;
          })) {
        result["buffer_read_write_admission"] =
            Object{{"ctas", int64_t(total)}, {"resident_slots", slotCount},
                   {"composition_validated", false}};
        restrictDeployment("buffer-read-write-admission-overlap-unvalidated",
                           !result.get("deployment_ineligible_reason"));
      }
    }
  }
  result["store_owner_policy"]="current HCU canonical free-variable masks; ordinary loads retain ownership replicas";
  // Deployment paths that accept particular primary restrictions must still
  // require calibrated resident endpoints for all buffer operations.
  if (!isolatedBufferBatches.empty())
    restrictDeployment("buffer-isolated-wave-concurrency-unvalidated");
  if (scalarRequestCounts.count("load_bf16"))
    restrictDeployment("plain-bf16-scalar-load-composition-unvalidated", isolatedBufferBatches.empty());
  if (reportResidencyInterpolation())
    restrictDeployment("buffer-residency-interpolation-unvalidated");
  result["scope"]="blocked/slice elementwise/load/store/barrier, cheap reshape, bounded uniform for and rank-one f32/i32 reduction; explicit typed control/collective services required";
  if (includeTrace) { result["service_graph"]=std::move(traceGraph);result["schedule"]=std::move(schedule);result["cta_assignments"]=std::move(ctaRows); }
  return result;
}
} // namespace layoutdp
