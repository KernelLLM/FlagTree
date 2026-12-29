#include "TritonHCUGPUTransforms/LayoutTuningServiceDemand.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutTuningCollective.h"
#include "TritonHCUGPUTransforms/LayoutTuningTransport.h"
#include "Analysis/HCUGPUAllocation.h"
#include "Analysis/MemoryAccess.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SHA256.h"
#include "llvm/ADT/StringExtras.h"
#include <cmath>
#include <map>
#include <set>

namespace layoutdp {
namespace {
namespace tt = mlir::triton;
namespace ttg = tt::gpu;
using namespace mlir;

// Only remove whole repeated vector groups within one ordinary load.
// Equal register coordinates must imply the same address, predicate and
// fallback value. Never merge lanes, waves or separate memory operations.
double loadRegisterGroups(Operation *op, RankedTensorType tensor,
                          unsigned vector, double original) {
  auto isVolatile = op->getAttrOfType<BoolAttr>("isVolatile");
  if ((op->hasAttr("isVolatile") && (!isVolatile || isVolatile.getValue())) ||
      original <= 1 || !llvm::isPowerOf2_32(vector))
    return original;
  for (Value operand : op->getOperands()) {
    if (auto ranked = dyn_cast<RankedTensorType>(operand.getType())) {
      if (ranked.getShape() != tensor.getShape() ||
          ranked.getEncoding() != tensor.getEncoding())
        return original;
    } else if (isa<ShapedType>(operand.getType())) {
      return original;
    }
  }
  auto layout = ttg::toLinearLayout(tensor);
  auto reg = StringAttr::get(op->getContext(), "register");
  // Never compact across a vector boundary or infer wider vectorization.
  if (layout.getFreeVariableMasks().lookup(reg) & (vector - 1))
    return original;
  auto compact = tt::actionRemoveBroadcastedRegs(layout).apply(layout);
  unsigned count = compact.getInDimSize(reg);
  return count % vector == 0 ? count : original;
}

unsigned elementBytes(Type type) {
  auto element = getElementTypeOrSelf(type);
  if (auto pointer = dyn_cast<tt::PointerType>(element))
    return 8;
  return element.isIntOrFloat() ? (element.getIntOrFloatBitWidth() + 7) / 8 : 0;
}

bool signedLoopIncrementFits(scf::ForOp loop, double trips,
                             const LayoutExecutionContext &context) {
  auto lower = context.integer(loop.getLowerBound());
  auto step = context.integer(loop.getStep());
  if (!lower || !step)
    return false;
  const __int128 exit = __int128(lower->getSExtValue()) +
                        __int128(static_cast<int64_t>(trips)) * step->getSExtValue();
  const auto maximum = llvm::APInt::getSignedMaxValue(lower->getBitWidth()).getSExtValue();
  return exit <= maximum;
}

// For a direct store in a counted loop, an equality with the induction
// variable can enable each logical slot in at most one iteration. Inspect
// only positive conjuncts of the actual store mask.
std::optional<double> disjointStoreLoopTrips(
    Operation *store, Value mask, const LayoutExecutionContext &context) {
  auto loop = dyn_cast_or_null<scf::ForOp>(store->getParentOp());
  if (!mask || !loop || store->getBlock() != loop.getBody())
    return std::nullopt;

  auto matches = [&](Value key, Value induction) {
    auto splat = induction.getDefiningOp<tt::SplatOp>();
    return splat && splat.getSrc() == loop.getInductionVar() &&
           loop.isDefinedOutsideOfLoop(key);
  };
  llvm::SmallVector<Value> pending{mask};
  llvm::DenseSet<Value> seen;
  bool proved = false;
  while (!pending.empty()) {
    auto leaf = pending.pop_back_val();
    if (!seen.insert(leaf).second)
      continue;
    if (auto convert = leaf.getDefiningOp<ttg::ConvertLayoutOp>()) {
      pending.push_back(convert.getSrc());
      continue; // The same logical mask values have a different layout.
    }
    if (auto conjunction = leaf.getDefiningOp<arith::AndIOp>()) {
      pending.push_back(conjunction.getLhs());
      pending.push_back(conjunction.getRhs());
      continue;
    }
    auto eq = leaf.getDefiningOp<arith::CmpIOp>();
    if (eq && eq.getPredicate() == arith::CmpIPredicate::eq &&
        (matches(eq.getLhs(), eq.getRhs()) || matches(eq.getRhs(), eq.getLhs()))) {
      proved = true;
      break;
    }
  }
  if (!proved)
    return std::nullopt;

  // context.trips proves an exact signed increasing trip count. Require
  // the final induction increment to fit its type as well.
  auto trips = context.trips(loop);
  if (!trips || *trips <= 1. || !signedLoopIncrementFits(loop, *trips, context))
    return std::nullopt;
  return trips;
}

// Packet classes use the same direction, width and bank-round units as the
// calibrated LDS service. A zero bank-round class means the geometry could
// not establish bank conflicts. That class still carries byte and packet work.
struct LdsPackets {
  double bytes = 0;
  std::map<std::pair<int64_t, int64_t>, double> classes;

  void accumulate(const LdsPackets &other, double count) {
    bytes += other.bytes * count;
    for (auto [key, packets] : other.classes)
      classes[key] += packets * count;
  }

  void add(int64_t laneBytes, int64_t bankRounds, double packets,
           double issuedBytes) {
    classes[{laneBytes, bankRounds}] += packets;
    bytes += issuedBytes;
  }

  llvm::json::Object report() const {
    double issues = 0, knownBankRounds = 0, unknownBankPackets = 0;
    llvm::json::Array rows;
    for (auto [key, packets] : classes) {
      auto [laneBytes, bankRounds] = key;
      issues += packets;
      if (bankRounds == 0)
        unknownBankPackets += packets;
      else
        knownBankRounds += packets * bankRounds;
      rows.push_back(llvm::json::Object{{"lane_bytes", laneBytes},
          {"bank_rounds", bankRounds}, {"wave_packets", packets}});
    }
    return llvm::json::Object{{"issued_lane_bytes", bytes}, {"wave_packets", issues},
        {"known_bank_rounds", knownBankRounds}, {"unknown_bank_wave_packets", unknownBankPackets},
        {"packet_classes", std::move(rows)}};
  }
};

struct PhysicalWork {
  double valuWaveGroups = 0, valuService = 0, uniquePointwiseWaveGroups = 0;
  double scalarGroups = 0, reduceRegisterCombines = 0, reduceWaveCombines = 0;
  double reduceCrossWaveCombines = 0, reductionCrossWaveSites = 0;
  double shuffleWaveWords = 0, barriers = 0, waveSyncSites = 0;
  LdsPackets read, write;

  void accumulate(const PhysicalWork &other, double count) {
    valuWaveGroups += other.valuWaveGroups * count;
    valuService += other.valuService * count;
    uniquePointwiseWaveGroups += other.uniquePointwiseWaveGroups * count;
    scalarGroups += other.scalarGroups * count;
    reduceRegisterCombines += other.reduceRegisterCombines * count;
    reduceWaveCombines += other.reduceWaveCombines * count;
    reduceCrossWaveCombines += other.reduceCrossWaveCombines * count;
    reductionCrossWaveSites += other.reductionCrossWaveSites * count;
    shuffleWaveWords += other.shuffleWaveWords * count;
    barriers += other.barriers * count;
    waveSyncSites += other.waveSyncSites * count;
    read.accumulate(other.read, count);
    write.accumulate(other.write, count);
  }

  llvm::json::Object report() const {
    return llvm::json::Object{{"valu_wave_groups", valuWaveGroups},
        {"unique_pointwise_wave_groups", uniquePointwiseWaveGroups}, {"valu_ns_cu", valuService},
        {"unclassified_scalar_wave_groups", scalarGroups},
        {"reduce_register_combine_wave_groups", reduceRegisterCombines},
        {"reduce_intra_wave_combine_wave_groups", reduceWaveCombines},
        {"reduce_cross_wave_combine_wave_groups", reduceCrossWaveCombines},
        {"cross_wave_reduce_invocations", reductionCrossWaveSites},
        {"shuffle_wave_words", shuffleWaveWords}, {"cta_barriers", barriers},
        {"wave_sync_sites", waveSyncSites}, {"lds_read", read.report()}, {"lds_write", write.report()}};
  }
};

struct Demand {
  double compute = 0, packets = 0, globalBytes = 0, sharedBytes = 0;
  double shuffleBytes = 0, barriers = 0, duplicateReadBytes = 0;
  double matchedMmacProxy = 0;
  double localReads = 0, localWrites = 0, localInit = 0, localIssuedBytes = 0;
  double explicitBarriers = 0;
  StructuralMmacWindow matrix;
  PhysicalWork physical;
  void accumulate(const Demand &op, double n) {
    compute += op.compute * n;
    packets += op.packets * n;
    globalBytes += op.globalBytes * n;
    duplicateReadBytes += op.duplicateReadBytes * n;
    sharedBytes += op.sharedBytes * n;
    shuffleBytes += op.shuffleBytes * n;
    barriers += op.barriers * n;
    matchedMmacProxy += op.matchedMmacProxy * n;
    localReads += op.localReads * n;
    localWrites += op.localWrites * n;
    localInit += op.localInit * n;
    localIssuedBytes += op.localIssuedBytes * n;
    explicitBarriers += op.explicitBarriers * n;
    physical.accumulate(op.physical, n);
    matrix.calibratedNs += op.matrix.calibratedNs * n;
    matrix.lowerNs += op.matrix.lowerNs * n;
    matrix.upperNs += op.matrix.upperNs * n;
  }
};

struct Ownership {
  double registers = 1;
  double uniqueWaves = 1;
  double uniqueLanes = 1;
};

// These rows vary mask population at fixed, proven control multiplicity.
// Loop range proofs are reported separately and never establish a visit count.
constexpr unsigned activityScenarios = EarlyMaskActivity::scenarioCount;
constexpr unsigned nominalScenario = 2;
using ScenarioCounts = std::array<double, activityScenarios>;

llvm::json::Array scenarioNumbers(const ScenarioCounts &counts) {
  llvm::json::Array result;
  for (double count : counts)
    result.push_back(count);
  return result;
}

struct LoopActivity {
  int64_t minTrips;
  int64_t maxTrips;
  llvm::StringRef source;
};

class StructuredActivity {
public:
  explicit StructuredActivity(ModuleOp module, const LayoutExecutionContext &context)
      : context(context) {
    unsigned operation = 0;
    module.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (auto count = context.trips(loop))
          exactLoopReports.push_back(llvm::json::Object{
              {"operation", operation}, {"trips", *count}});
        else if (auto activity = describe(loop)) {
          loopReports.push_back(llvm::json::Object{
              {"operation", operation}, {"source", activity->source},
              {"min_trips", activity->minTrips}, {"max_trips", activity->maxTrips}});
        } else
          unresolvedLoops.push_back(operation);
      } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
        if (context.whileExitsAtFirstTest(loop))
          exactLoopReports.push_back(llvm::json::Object{{"operation", operation}, {"trips", 0}});
        else
          unresolvedLoops.push_back(operation);
      }
      ++operation;
    });
  }

  llvm::json::Array loopReports, exactLoopReports, unresolvedLoops;

private:
  struct Quotient {
    Value origin;
    Value end;
    int64_t tile;
    int64_t maxExtent;
  };

  std::optional<int64_t> constant(Value value) const {
    if (auto exact = context.integer(value))
      return exact->getSExtValue();
    return std::nullopt;
  }

  Value nonnegative(Value value) const {
    if (auto max = value.getDefiningOp<arith::MaxSIOp>()) {
      if (constant(max.getLhs()) == 0)
        return max.getRhs();
      if (constant(max.getRhs()) == 0)
        return max.getLhs();
    }
    return {};
  }

  std::optional<Quotient> quotient(Value value) const {
    auto div = value.getDefiningOp<arith::DivSIOp>();
    if (!div)
      return std::nullopt;
    auto tile = constant(div.getRhs());
    auto raw = nonnegative(div.getLhs());
    auto difference = raw ? raw.getDefiningOp<arith::SubIOp>() : arith::SubIOp{};
    auto type = dyn_cast<IntegerType>(value.getType());
    if (!type || type.getWidth() < 2 || type.getWidth() > 64 || !tile ||
        *tile <= 0 || !difference ||
        !hasEarlyDataDependency(difference.getResult()))
      return std::nullopt;
    const int64_t maximum = llvm::APInt::getSignedMaxValue(type.getWidth()).getSExtValue();
    return Quotient{difference.getRhs(), difference.getLhs(), *tile, maximum};
  }

  std::optional<LoopActivity> describe(scf::ForOp loop) const {
    if (loop->hasAttr("unsignedCmp") || constant(loop.getLowerBound()) != 0 ||
        constant(loop.getStep()) != 1)
      return std::nullopt;
    Value upper = loop.getUpperBound();
    if (auto fullTiles = quotient(upper)) {
      const auto limit = fullTiles->maxExtent / fullTiles->tile;
      return LoopActivity{0, limit, "signed-clamped-extent-full-tiles"};
    }

    auto rounded = upper.getDefiningOp<arith::DivSIOp>();
    if (!rounded)
      return std::nullopt;
    auto tile = constant(rounded.getRhs());
    auto roundUp = rounded.getLhs().getDefiningOp<arith::AddIOp>();
    if (!tile || *tile <= 0 || !roundUp)
      return std::nullopt;
    Value residual;
    if (constant(roundUp.getLhs()) == *tile - 1)
      residual = nonnegative(roundUp.getRhs());
    else if (constant(roundUp.getRhs()) == *tile - 1)
      residual = nonnegative(roundUp.getLhs());
    auto difference = residual ? residual.getDefiningOp<arith::SubIOp>() : arith::SubIOp{};
    if (!difference)
      return std::nullopt;
    auto start = difference.getRhs().getDefiningOp<arith::AddIOp>();
    if (!start)
      return std::nullopt;
    auto checkTail = [&](Value origin, Value stepped) -> std::optional<Quotient> {
      auto mul = stepped.getDefiningOp<arith::MulIOp>();
      if (!mul)
        return std::nullopt;
      auto match = [&](Value count, Value width) -> std::optional<Quotient> {
        auto full = quotient(count);
        if (full && full->origin == origin && full->end == difference.getLhs() &&
            constant(width) == full->tile)
          return full;
        return std::nullopt;
      };
      if (auto full = match(mul.getLhs(), mul.getRhs()))
        return full;
      return match(mul.getRhs(), mul.getLhs());
    };
    auto full = checkTail(start.getLhs(), start.getRhs());
    if (!full)
      full = checkTail(start.getRhs(), start.getLhs());
    if (!full || __int128(full->tile) + *tile - 2 > full->maxExtent)
      return std::nullopt;
    // For a nonnegative (end - origin), subtracting its rounded-down
    // multiple leaves a remainder in [0, full_tile). Integer addition and
    // subtraction preserve this identity modulo the SSA bit width. If the
    // signed difference is negative the full count is zero and the tail is
    // clamped to zero as well.
    const int64_t limit = llvm::divideCeil(full->tile - 1, *tile);
    return LoopActivity{0, limit, "signed-clamped-extent-tail-tiles"};
  }

  const LayoutExecutionContext &context;
};

std::string projectedLogicalProgram(ModuleOp module,
    llvm::DenseMap<Operation *, unsigned> &sites);

class ServiceDemand {
public:
  ServiceDemand(ModuleOp module, const LayoutExecutionContext &context,
                const EarlyHardwareProfile &hardware, OperationRate rate,
                OperationMmacWindow mmacWindow, int64_t warps, bool explicitLds,
                StringRef contextJSON, Block *taken)
      : context(context), h(hardware), rate(rate), mmacWindow(mmacWindow), warps(warps),
        explicitLds(explicitLds), taken(taken),
        normalMatrixProjection(explicitLds && module->hasAttrOfType<UnitAttr>("hcu.normal_matrix_service_projection")),
        vectorCaps(getEarlyMemoryVectorCaps(module)) {
    if (explicitLds) {
      activity.emplace(module, context);
      bool containsDot = false;
      unsigned id = 0;
      module.walk<WalkOrder::PreOrder>([&](Operation *op) {
        activityIds[op] = id++;
        containsDot |= isa<tt::DotOp>(op);
        Value mask;
        if (auto memory = tt::HCU::describeMemoryAccess(op))
          mask = memory->mask;
        if (auto atomic = dyn_cast<tt::AtomicRMWOp>(op))
          mask = atomic.getMask();
        if (mask && hasEarlyDataDependency(mask))
          dynamicMasks.insert(op);
      });
      if (normalMatrixProjection)
        for (const auto &[op, ordinal] : activityIds) {
          if (isa<ModuleOp, tt::FuncOp>(op) || !op->getBlock() ||
              op->getParentOfType<tt::ScanOp>() || op->getParentOfType<tt::ReduceOp>())
            continue;
          const auto frequency = layoutTransportFrequency(op, context);
          if (auto region = frequency.getString("control_region"))
            normalOperationRegions[std::to_string(ordinal)] = region->str();
        }
      if (containsDot)
        projectedLogicalSHA = projectedLogicalProgram(module, logicalSiteIds);
      if (activity->loopReports.empty() && activity->unresolvedLoops.empty() && dynamicMasks.empty())
        activity.reset();
    }
    if (!explicitLds) return;
    if (ttg::TritonGPUDialect::getNumCTAs(module) != 1) {
      physicalIssues.insert("requires single-CTA layout");
      return;
    }
    collectCollectiveTransfers(module, contextJSON);
  }

  void visit(Operation *op);
  llvm::json::Object result(double grid) const;

private:
  bool priceExplicitLds(Operation *op, Demand &work);
  void reportIntegerScan(tt::ScanOp scan, unsigned ordinal, double trips,
                         const Demand &work);
  void collectCollectiveTransfers(ModuleOp module, StringRef contextJSON);
  bool projectNormalScan(tt::ScanOp scan);
  void projectReduction(tt::ReduceOp op, PhysicalWork &work);
  void projectConversion(ttg::ConvertLayoutOp op, PhysicalWork &work);
  void projectPointwise(Operation *op, PhysicalWork &work);
  void issue(Operation *op, double waveGroups, PhysicalWork &work);
  bool hasServiceOwnership(RankedTensorType tensor) const;
  Ownership ownership(Type type);
  const LayoutExecutionContext &context;
  const EarlyHardwareProfile &h;
  OperationRate rate;
  OperationMmacWindow mmacWindow;
  int64_t warps;
  bool explicitLds;
  Block *taken;
  bool normalMatrixProjection;
  EarlyMemoryVectorCaps vectorCaps;
  llvm::DenseMap<Type, Ownership> types;
  llvm::DenseMap<Operation *, PhysicalWork> reductionTransfers;
  std::set<std::string> physicalIssues;
  std::map<std::string, int64_t> assumptions;
  std::optional<StructuredActivity> activity;
  llvm::DenseMap<Operation *, unsigned> activityIds;
  llvm::DenseSet<Operation *> dynamicMasks;
  llvm::json::Array dynamicMemory;
  llvm::json::Array projectedMemoryBounds;
  llvm::DenseMap<Operation *, unsigned> logicalSiteIds;
  std::string projectedLogicalSHA;
  llvm::json::Array integerScanServices, normalScanServices;
  llvm::json::Object normalOperationRegions;
  llvm::DenseMap<Operation *, llvm::json::Object> scanTransfers;
  double disjointStoreBytes = 0.;
  unsigned disjointStores = 0;
  unsigned nextScanIndex = 0;
  std::array<Demand, activityScenarios> sensitivity;
  ScenarioCounts opaqueMaxSegmentRequests{};
  bool hasOpaqueAddress = false;
  bool unpricedDynamicAtomic = false;
  bool unknownControl = false;
  bool unprojectedDynamicMask = false;
  Demand ordinary;
  std::map<std::string, Demand> scoped;
  std::string failure;
};

// Pair a priced site only after comparing its entire layout-transparent SSA
// program. Operation IDs alone are local to their individual costing clone.
std::string projectedLogicalProgram(ModuleOp module,
    llvm::DenseMap<Operation *, unsigned> &sites) {
  llvm::DenseMap<Value, unsigned> values;
  llvm::DenseMap<Block *, unsigned> blocks;
  std::string text;
  llvm::raw_string_ostream stream(text);
  auto bind = [&](Value value) {
    if (!values.count(value))
      values.try_emplace(value, values.size());
    return values.lookup(value);
  };
  auto valueType = [&](Type type) {
    if (auto ranked = dyn_cast<RankedTensorType>(type))
      type = RankedTensorType::get(ranked.getShape(), ranked.getElementType());
    type.print(stream);
  };
  auto valueKey = [&](Value value) {
    while (auto conversion = value.getDefiningOp<ttg::ConvertLayoutOp>())
      value = conversion.getSrc();
    stream << bind(value) << ':';
    valueType(value.getType());
    stream << ';';
  };
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    for (auto &region : op->getRegions())
      for (auto &block : region)
        blocks.try_emplace(&block, blocks.size());
  });
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<ttg::ConvertLayoutOp>(op))
      return;
    sites.try_emplace(op, sites.size());
    stream << op->getName().getStringRef() << '{';
    for (auto attr : op->getAttrs()) {
      auto key = attr.getName().strref();
      if (isa<ModuleOp>(op) && key == "ttg.num-warps")
        continue;
      stream << key << '=';
      Attribute value = attr.getValue();
      if (auto dense = dyn_cast<DenseIntOrFPElementsAttr>(value)) {
        valueType(dense.getType());
        llvm::SHA256 payload;
        auto raw = dense.getRawData();
        payload.update(StringRef(raw.data(), raw.size()));
        stream << '<' << llvm::toHex(payload.final(), true) << '>';
        continue;
      }
      if (auto type = dyn_cast<TypeAttr>(value); type && isa<FunctionType>(type.getValue())) {
        auto signature = cast<FunctionType>(type.getValue());
        stream << '(';
        for (auto arg : signature.getInputs()) { valueType(arg); stream << ';'; }
        stream << ")->(";
        for (auto result : signature.getResults()) { valueType(result); stream << ';'; }
        stream << ')';
      } else {
        value.print(stream);
      }
      stream << ';';
    }
    stream << "} b=";
    if (op->getBlock())
      stream << blocks.lookup(op->getBlock());
    stream << " use=";
    for (auto operand : op->getOperands())
      valueKey(operand);
    stream << " def=";
    for (auto result : op->getResults())
      valueKey(result);
    stream << " next=";
    for (Block *successor : op->getSuccessors())
      stream << blocks.lookup(successor) << ';';
    for (auto &region : op->getRegions()) {
      stream << " region=";
      for (auto &block : region) {
        stream << blocks.lookup(&block) << '(';
        for (auto argument : block.getArguments())
          valueKey(argument);
        stream << ");";
      }
    }
    stream << '\n';
  });
  stream.flush();
  llvm::SHA256 hash;
  hash.update(text);
  return llvm::toHex(hash.final(), true);
}

void ServiceDemand::reportIntegerScan(tt::ScanOp scan, unsigned ordinal,
                                      double trips, const Demand &work) {
  if (!std::isfinite(trips) || trips <= 0 || scan.getReverse() ||
      scan.getAxis() != 0 || scan.getNumOperands() != 1 ||
      scan.getNumResults() != 1 || !scan.getCombineOp().hasOneBlock())
    return;
  auto type = dyn_cast<RankedTensorType>(scan.getOperand(0).getType());
  if (!type || type.getRank() != 1 || !type.hasStaticShape() ||
      type.getNumElements() <= 0 || !type.getElementType().isInteger(32))
    return;
  auto encoding = dyn_cast_or_null<ttg::BlockedEncodingAttr>(type.getEncoding());
  if (!encoding || ttg::getNumCTAs(encoding) != 1)
    return;
  auto &body = scan.getCombineOp().front();
  if (body.getNumArguments() != 2 || body.getOperations().size() != 2)
    return;
  auto add = dyn_cast<arith::AddIOp>(body.front());
  auto *terminator = body.getTerminator();
  if (!add || add.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
      add.getLhs() != body.getArgument(0) ||
      add.getRhs() != body.getArgument(1) ||
      terminator->getNumOperands() != 1 ||
      terminator->getOperand(0) != add.getResult())
    return;
  ScanLoweringHelper helper(scan);
  if (!helper.isSupported())
    return;
  auto contiguous = helper.getAxisNumElementsPerThread();
  auto threads = helper.getAxisNumThreadsPerWarpWithUniqueData();
  auto waves = helper.getAxisNumWarpsWithUniqueData();
  auto groups = helper.getAxisNumBlocks();
  auto registers = ttg::getTotalElemsPerThread(type);
  if (!contiguous || !threads || !waves || !groups ||
      uint64_t(groups) * contiguous != registers)
    return;
  auto original = [&](double count) {
    return llvm::json::Object{{"compute_service_ns_cu", work.compute * count},
        {"barriers", work.barriers * count}, {"lds_bytes", work.sharedBytes * count},
        {"shuffle_bytes", work.shuffleBytes * count}};
  };
  integerScanServices.push_back(llvm::json::Object{
      {"scan_index", int64_t(ordinal)}, {"combiner", "arith.addi"},
      {"dtype", "i32"}, {"axis", 0}, {"reverse", false},
      {"elements", type.getNumElements()},
      {"size_per_thread", int64_t(encoding.getSizePerThread()[0])},
      {"threads_per_warp", int64_t(encoding.getThreadsPerWarp()[0])},
      {"warps_per_cta", int64_t(encoding.getWarpsPerCTA()[0])},
      {"elements_per_thread", int64_t(registers)},
      {"groups_per_wave", int64_t(groups)},
      {"axis_thread_stride", int64_t(helper.getAxisThreadStride())},
      {"trip_count", trips}, {"original_per_invocation", original(1.)},
      {"original_per_cta", original(trips)}});
}

Ownership ServiceDemand::ownership(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor)
    return {};
  if (auto it = types.find(type); it != types.end())
    return it->second;
  Ownership owner;
  if (hasServiceOwnership(tensor)) {
    auto layout = ttg::toLinearLayout(tensor);
    auto dim = [&](StringRef name) { return StringAttr::get(type.getContext(), name); };
    auto masks = layout.getFreeVariableMasks();
    auto unique = [&](StringRef name) {
      return layout.getInDimSize(dim(name)) >> llvm::popcount(unsigned(masks.lookup(dim(name))));
    };
    owner = {double(layout.getInDimSize(dim("register"))),
             double(unique("warp")), double(unique("lane"))};
  } else if (tensor.hasStaticShape()) {
    // Encodings outside the blocked/linear/slice contract get a balanced
    // distribution scenario. It is reported and cannot enable deployment.
    assumptions["balanced-ownership-for-other-encoding"]++;
    owner = {std::ceil(double(tensor.getNumElements()) / (h.waveSize * warps)),
             double(warps), double(h.waveSize)};
  } else {
    failure = "dynamic tensor shape lacks an ownership scenario";
  }
  return types.try_emplace(type, owner).first->second;
}

void ServiceDemand::collectCollectiveTransfers(ModuleOp module, StringRef contextJSON) {
  bool hasCollective = false;
  module.walk([&](Operation *op) {
    hasCollective |= isa<tt::ReduceOp>(op) || (normalMatrixProjection && isa<tt::ScanOp>(op));
  });
  if (!hasCollective) return;
  auto plan = analyzeLayoutCollectiveSharedPlan(module, contextJSON);
  llvm::SmallVector<Operation *> operations;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) { operations.push_back(op); });
  for (auto &item : *plan.getArray("operations")) {
    auto &row = *item.getAsObject();
    auto operation = operations[*row.getInteger("operation")];
    if (!row.getBoolean("geometry_available").value_or(false) ||
        row.getInteger("threads_per_cta") != warps * h.waveSize)
      continue;
    if (normalMatrixProjection && isa<tt::ScanOp>(operation)) {
      scanTransfers.try_emplace(operation, row);
      continue;
    }
    if (!isa<tt::ReduceOp>(operation))
      continue;
    PhysicalWork &work = reductionTransfers[operation];
    if (!*row.getBoolean("cross_warp")) continue;
    work.reductionCrossWaveSites = 1;
    for (auto &stage : *row.getArray("stages")) {
      auto &transfer = *stage.getAsObject();
      auto &side = *transfer.getString("kind") == "read" ? work.read : work.write;
      side.add(*transfer.getInteger("storage_bits") / 8, 0,
               *transfer.getNumber("active_warp_issues"), *transfer.getNumber("active_lane_bytes"));
    }
    work.barriers = *row.getObject("per_invocation")->getNumber("collective_shared_block_sync_sites");
    auto scratch = *row.getInteger("scratch_elements_per_operand");
    auto activeWaves = llvm::divideCeil(std::min<int64_t>(scratch, warps * h.waveSize), h.waveSize);
    auto interWave = ReduceOpHelper(cast<tt::ReduceOp>(operation)).getInterWarpSizeWithUniqueData();
    work.reduceCrossWaveCombines = activeWaves * *row.getInteger("partial_rounds") * llvm::Log2_32(interWave);
  }
}

bool ServiceDemand::projectNormalScan(tt::ScanOp scan) {
  auto transfer = scanTransfers.find(scan);
  if (transfer == scanTransfers.end() || scan.getReverse() || scan->getNumOperands() != 1 ||
      !llvm::hasSingleElement(scan.getCombineOp()))
    return false;
  auto type = dyn_cast<RankedTensorType>(scan->getOperand(0).getType());
  if (!type || !isa<ttg::BlockedEncodingAttr>(type.getEncoding()))
    return false;
  auto &combiner = scan.getCombineOp().front();
  auto *add = &combiner.front();
  auto element = type.getElementType();
  if (!element.isF32() || !isa<arith::AddFOp>(add) || combiner.getNumArguments() != 2 ||
      combiner.getOperations().size() != 2 || add->getOperand(0) != combiner.getArgument(0) ||
      add->getOperand(1) != combiner.getArgument(1) || combiner.getTerminator()->getNumOperands() != 1 ||
      combiner.getTerminator()->getOperand(0) != add->getResult(0))
    return false;
  ScanLoweringHelper helper(scan);
  auto registers = ttg::getTotalElemsPerThread(type);
  int64_t elements = helper.getAxisNumElementsPerThread();
  int64_t lanes = helper.getAxisNumThreadsPerWarpWithUniqueData();
  int64_t axisWaves = helper.getAxisNumWarpsWithUniqueData();
  int64_t axisBlocks = helper.getAxisNumBlocks();
  int64_t rows = helper.getNonAxisNumThreadsPerWarp();
  int64_t parallel = int64_t(helper.getNonAxisNumElementsPerThread()) * helper.getNonAxisNumBlocks();
  if (elements < 1 || registers < 1 || registers > 4096 || !llvm::isPowerOf2_64(lanes) ||
      lanes > h.waveSize || axisWaves < 1 || axisWaves > warps || axisBlocks < 1 ||
      parallel < 1 || rows < 1 || (axisWaves > 1 && rows > 32) ||
      __int128(parallel) * axisBlocks * elements != registers)
    return false;
  auto frequency = layoutTransportFrequency(scan, context);
  auto region = frequency.getString("control_region");
  if (!region)
    return false;

  const int64_t chunks = registers / elements;
  const int64_t prefix = chunks * llvm::Log2_64(lanes);
  const bool shared = axisWaves > 1;
  const bool carry = shared || elements > 1 || axisBlocks > 1;
  const int64_t combines = shared ? chunks * axisWaves - parallel + registers
                                 : registers - parallel;
  const int64_t shifts = carry && (shared || lanes > 1) ? chunks : 0;
  const int64_t broadcasts = !shared && carry && lanes > 1 && axisBlocks > 1 ? chunks : 0;
  const int64_t selections = shared ? chunks * axisWaves - parallel + parallel * elements + shifts
                                    : (carry ? parallel * (elements - 1) + shifts : 0);
  const int64_t compare = shared ? chunks * axisWaves - parallel + 2 : (carry ? 2 : 0);
  const auto &packet = transfer->second;
  normalScanServices.push_back(llvm::json::Object{
      {"operation", int64_t(activityIds.lookup(scan))}, {"control_region", region->str()},
      {"lowering", shared ? "hcu-cross-warp-scan" : "hcu-warp-only-scan-no-shared"},
      {"dtype", "f32"}, {"physical_waves", warps}, {"axis_lanes", lanes},
      {"axis_blocks", axisBlocks}, {"chunks_per_lane", chunks}, {"axis_warps", axisWaves},
      {"parallel_rows_per_wave", rows}, {"scratch_bytes", *packet.getInteger("scratch_bytes")},
      {"local_adds", registers - chunks}, {"prefix_steps", prefix},
      {"carry_adds", combines}, {"carry_selects", selections}, {"carry_compares", compare},
      {"carry_shifts", shifts}, {"carry_broadcasts", broadcasts},
      {"carry_chain", shared ? axisBlocks * (axisWaves + elements - 1) : axisBlocks * elements},
      {"stages", llvm::json::Array(*packet.getArray("stages"))}});
  return true;
}

void ServiceDemand::issue(Operation *op, double waveGroups, PhysicalWork &work) {
  work.valuWaveGroups += waveGroups;
  work.valuService += waveGroups * h.waveSize /
      rate(op).value_or(h.parameters.at("local_compute_rate"));
}

void ServiceDemand::projectReduction(tt::ReduceOp op, PhysicalWork &work) {
  auto transfers = reductionTransfers.find(op);
  if (transfers == reductionTransfers.end()) {
    physicalIssues.insert("reduce lowering geometry unresolved");
    return;
  }
  work = transfers->second;
  auto type = cast<RankedTensorType>(op->getOperand(0).getType());
  auto layout = ttg::toLinearLayout(type);
  auto reg = StringAttr::get(op.getContext(), "register");
  auto registerLayout = layout.sublayout({reg}, llvm::to_vector(layout.getOutDimNames()));
  std::set<SmallVector<int32_t>> elements, groups;
  for (int32_t r = 0; r < registerLayout.getInDimSize(reg); ++r) {
    SmallVector<int32_t> offset;
    for (auto [dim, value] : registerLayout.apply({{reg, r}}))
      offset.push_back(value);
    elements.insert(offset);
    offset[op.getAxis()] = 0;
    groups.insert(offset);
  }
  // Register and first-wave combines execute in all launched waves. A free
  // warp bit repeats the computation even if only one copy writes LDS.
  work.reduceRegisterCombines = double(elements.size() - groups.size()) * warps;
  work.reduceWaveCombines = double(groups.size()) * warps *
      llvm::Log2_32(ReduceOpHelper(op).getIntraWarpSizeWithUniqueData());
  for (auto &combiner : op.getCombineOp().front().without_terminator())
    if (!isa<arith::ConstantOp>(combiner))
      issue(&combiner, work.reduceRegisterCombines + work.reduceWaveCombines +
            work.reduceCrossWaveCombines, work);
  for (Type element : op.getElementTypes())
    work.shuffleWaveWords += (work.reduceWaveCombines + work.reduceCrossWaveCombines) *
        llvm::divideCeil(element.getIntOrFloatBitWidth(), 32u);
}

void ServiceDemand::projectConversion(ttg::ConvertLayoutOp op, PhysicalWork &work) {
  auto src = op.getSrc().getType(), dst = op.getType();
  if (!isa_and_nonnull<ttg::DistributedEncodingTrait>(src.getEncoding()) ||
      !isa_and_nonnull<ttg::DistributedEncodingTrait>(dst.getEncoding())) {
    physicalIssues.insert("conversion layout is not distributed");
    return;
  }
  if (cvtReordersRegisters(src, dst)) return;
  auto block = StringAttr::get(op.getContext(), "block");
  if (ttg::toLinearLayout(src).getInDimSize(block) != 1 ||
      ttg::toLinearLayout(dst).getInDimSize(block) != 1) {
    physicalIssues.insert("cross-CTA conversion unresolved");
    return;
  }
  if (cvtNeedsWarpShuffle(src, dst)) {
    auto bits = tt::getBitwidth(src);
    auto decomposition = getWarpLayoutConvertDecomposition(src, dst, bits);
    auto reg = StringAttr::get(op.getContext(), "register");
    auto laneDim = StringAttr::get(op.getContext(), "lane");
    auto groups = (decomposition.pReg.getInDimSize(reg) >> decomposition.nPack) *
        llvm::divideCeil(bits, 32u);
    auto mixed = decomposition.mixedTranspositions.size();
    bool lane = !tt::squareSublayoutIsIdentity(decomposition.pLane, laneDim);
    // The generic decomposition may merge its lane and mixed stages. Use
    // their separate counts as work before the target's permlane folding.
    work.shuffleWaveWords = double(groups) * warps * (mixed + lane);
    physicalIssues.insert("warp shuffle specialization unresolved");
    return;
  }
  if (op->hasAttr(tt::HCU::AttrSharedMemPadded)) {
    physicalIssues.insert("padded conversion unresolved");
    return;
  }
  auto geometry = describeOptimizedLayoutExchange(src, dst);
  if (!geometry.getBoolean("available").value_or(false)) {
    physicalIssues.insert("swizzled LDS conversion geometry unresolved");
    return;
  }
  auto passes = *geometry.getInteger("repetitions");
  auto add = [&](LdsPackets &demand, StringRef side) {
    auto &transfer = *geometry.getObject(side);
    auto laneBytes = *transfer.getInteger("lane_bytes");
    double packets = double(*transfer.getInteger("packets_per_wave")) * warps * passes;
    demand.add(laneBytes, *transfer.getInteger("logical_bank_rounds"), packets,
               packets * h.waveSize * laneBytes);
  };
  add(work.read, "read");
  add(work.write, "write");
  if (*geometry.getBoolean("cross_wave_visibility_required"))
    work.barriers = 2 * passes - 1;
  else
    work.waveSyncSites = 2 * passes - 1;
}

bool ServiceDemand::hasServiceOwnership(RankedTensorType tensor) const {
  if (hasEarlyDistributedOwnership(tensor))
    return true;
  if (!normalMatrixProjection || !tensor)
    return false;
  auto encoding = tensor.getEncoding();
  while (auto slice = dyn_cast_or_null<ttg::SliceEncodingAttr>(encoding))
    encoding = slice.getParent();
  if (auto operand = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(encoding))
    encoding = operand.getParent();
  return isa_and_nonnull<ttg::AMDMfmaEncodingAttr>(encoding);
}

void ServiceDemand::projectPointwise(Operation *op, PhysicalWork &work) {
  // Only the elementwise result's register broadcast can be removed here.
  // Repeated lane/warp work is counted because every physical wave issues it.
  if ((!op->hasTrait<OpTrait::Elementwise>() && !isa<tt::AddPtrOp>(op)) || op->getNumResults() != 1) {
    physicalIssues.insert(("unprojected operation: " + op->getName().getStringRef()).str());
    return;
  }
  auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!type) {
    work.scalarGroups = warps;
    return;
  }
  if (!hasServiceOwnership(type)) {
    physicalIssues.insert("pointwise ownership unresolved");
    return;
  }
  auto layout = ttg::toLinearLayout(type);
  auto reg = StringAttr::get(op->getContext(), "register");
  auto regs = tt::actionRemoveBroadcastedRegs(layout).apply(layout).getInDimSize(reg);
  work.uniquePointwiseWaveGroups = double(regs) * ownership(type).uniqueWaves;
  issue(op, double(regs) * warps, work);
}

bool ServiceDemand::priceExplicitLds(Operation *op, Demand &work) {
  Value payload;
  ttg::MemDescType desc;
  double Demand::*direction = nullptr;
  if (auto store = dyn_cast<ttg::LocalStoreOp>(op)) {
    payload = store.getSrc();
    desc = store.getDst().getType();
    direction = &Demand::localWrites;
  } else if (auto load = dyn_cast<ttg::LocalLoadOp>(op)) {
    if (load.getToken()) {
      failure = "async local load requires a separate synchronization model";
      return true;
    }
    payload = load.getResult();
    desc = load.getSrc().getType();
    direction = &Demand::localReads;
  } else if (auto alloc = dyn_cast<ttg::LocalAllocOp>(op)) {
    if (!alloc.getSrc())
      return true; // A lifetime boundary alone has no payload.
    payload = alloc.getSrc();
    desc = alloc.getType();
    direction = &Demand::localInit;
  } else {
    // Views change the descriptor; the underlying access is priced once at
    // local_load, local_store, or initialized local_alloc.
    return isa<ttg::LocalDeallocOp, ttg::MemDescIndexOp, ttg::MemDescSubsliceOp,
               ttg::MemDescTransOp, ttg::MemDescReshapeOp, ttg::MemDescReinterpretOp>(op);
  }
  auto tensor = dyn_cast<RankedTensorType>(payload.getType());
  auto encoding = desc.getEncoding();
  auto padded = dyn_cast<ttg::PaddedSharedEncodingAttr>(encoding);
  auto element = desc.getElementType();
  if (!hasServiceOwnership(tensor) || !isa<ttg::SharedMemorySpaceAttr>(desc.getMemorySpace()) ||
      !element.isIntOrFloat() || element != tensor.getElementType() ||
      !llvm::is_contained({8u, 16u, 32u, 64u}, element.getIntOrFloatBitWidth()) ||
      (!padded && !isa<ttg::SwizzledSharedEncodingAttr, ttg::SharedLinearEncodingAttr,
                        ttg::AMDRotatingSharedEncodingAttr>(encoding))) {
    failure = "projected LDS transfer has unsupported storage or ownership";
    return true;
  }
  auto reg = StringAttr::get(op->getContext(), "register");
  auto lane = StringAttr::get(op->getContext(), "lane");
  auto warp = StringAttr::get(op->getContext(), "warp");
  auto block = StringAttr::get(op->getContext(), "block");
  auto offset = StringAttr::get(op->getContext(), "offset");
  auto shared = padded ? padded.getLinearComponent() : ttg::toLinearLayout(desc);
  auto transfer = ttg::toLinearLayout(tensor).invertAndCompose(shared);
  if (!transfer.isTrivialOver({block})) {
    failure = "projected LDS transfer crosses a CTA boundary";
    return true;
  }
  transfer = transfer.sublayout({reg, lane, warp}, {offset});
  transfer = tt::actionRemoveBroadcastedRegs(transfer).apply(transfer);
  unsigned bytes = element.getIntOrFloatBitWidth() / 8;
  work.sharedBytes = double(tensor.getNumElements()) * bytes;
  work.*direction = work.sharedBytes;
  work.localIssuedBytes = double(transfer.getInDimSize(reg)) * transfer.getInDimSize(lane) *
                         transfer.getInDimSize(warp) * bytes;
  std::optional<int> cap;
  if (padded) cap = padded.getMinInterval();
  auto bits = bytes * 8;
  auto vector = tt::largestVectorisation(op->getContext(), transfer, bits, cap).first;
  bool read = direction == &Demand::localReads;
  int64_t bankRounds = 0;
  if (isa<ttg::SwizzledSharedEncodingAttr>(encoding) && tensor.getShape() == desc.getShape() &&
      desc.getShape() == desc.getAllocShape().take_back(desc.getRank()))
    bankRounds = 1 + ttg::bankConflictsMemDesc(ttg::toLinearLayout(tensor), shared, bits);
  (read ? work.physical.read : work.physical.write).add(vector * bytes, bankRounds,
      double(transfer.getInDimSize(reg) / vector) * transfer.getInDimSize(warp), work.localIssuedBytes);
  assumptions["projected-lds-logical-payload-no-bank-conflicts"]++;
  return true;
}

void ServiceDemand::visit(Operation *op) {
  if (!failure.empty() || isa<ModuleOp, tt::FuncOp>(op))
    return;
  if (op->getParentOfType<tt::ReduceOp>() || op->getParentOfType<tt::ScanOp>())
    return; // Combined below at the number of tree/prefix steps.
  StringRef name = op->getName().getStringRef();
  if (name == "arith.constant" || name == "llvm.intr.assume" ||
      name == "tt.bitcast" || name == "tt.splat" || name == "tt.expand_dims" ||
      name == "tt.broadcast" || name == "tt.split" || name == "tt.join" || name == "tt.trans" || name == "tt.return" ||
      name == "scf.yield")
    return;
  Demand work;
  std::optional<double> weight;
  if (taken) {
    // The proof admits no nested control and the reduce/scan combiners
    // were folded into their parent cost above.
    if (op->getBlock() != taken && op->getBlock() != &taken->getParent()->front())
      return;
    weight = 1.;
  } else {
    weight = layoutExecutionWeight(op, context);
    if (weight && *weight == 0.) return;
  }
  auto scan = dyn_cast<tt::ScanOp>(op);
  bool exactScan = explicitLds && scan && weight.has_value();
  if (exactScan) {
    for (auto *parent = op->getParentOp(); parent; parent = parent->getParentOp()) {
      if (auto loop = dyn_cast<scf::ForOp>(parent)) {
        auto trips = context.trips(loop);
        if (!trips || !signedLoopIncrementFits(loop, *trips, context)) {
          exactScan = false;
          break;
        }
      }
    }
  }
  const double scalarIssue = h.waveSize / h.parameters.at("local_compute_rate");
  auto memory = tt::HCU::describeMemoryAccess(op);
  const bool atomic = name == "tt.atomic_rmw" || name == "hcug.buffer_atomic_rmw" || name == "tt.atomic_cas";
  std::optional<EarlyMaskActivity> masked;
  bool opaqueAddress = false;
  unsigned maxSegmentsPerElement = 0;
  unsigned maskedBytes = 0;
  std::optional<double> storeLoopTrips;
  if (explicitLds && priceExplicitLds(op, work)) {
    if (!failure.empty()) return;
  } else if (memory || atomic) {
    Value pointer = memory ? memory->pointer : op->getOperand(0);
    Type payload = memory ? memory->payload.getType() : op->getResult(0).getType();
    auto pointerType = dyn_cast<tt::PointerType>(getElementTypeOrSelf(pointer.getType()));
    bool shared = pointerType && pointerType.getAddressSpace() == 3;
    auto owner = ownership(payload);
    unsigned bytes = elementBytes(payload);
    if (!bytes) { failure = "unpriced memory payload type"; return; }
    bool tensor = isa<RankedTensorType>(payload);
    double waves = (memory && memory->store) || atomic ? owner.uniqueWaves : warps;
    double lanes = tensor ? owner.uniqueLanes : 1;
    unsigned width = std::max(1u, vectorCaps.lookup(op));
    double registers = owner.registers;
    auto ranked = dyn_cast<RankedTensorType>(payload);
    if (explicitLds && !shared && memory && !memory->store && !atomic &&
        ranked && hasServiceOwnership(ranked))
      registers = loadRegisterGroups(op, ranked, width, registers);
    double packets = waves * std::ceil(registers / width);
    double traffic = waves * lanes * registers * bytes;
    if (atomic) {
      traffic *= 2;
      assumptions["atomic-read-modify-write-without-contention"]++;
    }
    if (shared) {
      work.sharedBytes += traffic;
      if (explicitLds) physicalIssues.insert("raw shared pointer access unresolved");
    }
    else {
      work.packets += packets;
      work.globalBytes += traffic;
      if (explicitLds && memory && memory->store)
        storeLoopTrips = disjointStoreLoopTrips(op, memory->mask, context);
      // A scalar program value, or identical logical coordinates from free
      // warp bases, can request the same bytes in more than one wave. Keep
      // every issued wave packet. The optional traffic scenario varies how
      // many repeated reads reach the device link.
      auto isVolatile = op->getAttrOfType<BoolAttr>("isVolatile");
      auto payloadTensor = dyn_cast<RankedTensorType>(payload);
      if (memory && !memory->store && !atomic && (!isVolatile || !isVolatile.getValue()) &&
          (!payloadTensor || hasServiceOwnership(payloadTensor)))
        work.duplicateReadBytes = traffic * (1. - owner.uniqueWaves / waves);
    }
    if (explicitLds && !shared) {
      // Score this allocation in the same early block as the totals below.
      // A request-slot bound does not establish actual packets, bandwidth,
      // cache traffic, mask density, or dynamic visitation of the block.
      auto frequency = layoutTransportFrequency(op, context);
      auto region = frequency.getString("control_region");
      const bool bounded = region && memory && !atomic && bytes <= 16 &&
          (!ranked || hasServiceOwnership(ranked)) &&
          warps > 0 && owner.registers > 0 && std::isfinite(owner.registers);
      const bool indirect = hasEarlyDataDependency(pointer) ||
          (memory && memory->offsets && hasEarlyDataDependency(memory->offsets));
      const double maxWavePackets = double(warps) * registers;
      const double maxSlots = maxWavePackets * (tensor ? h.waveSize : 1);
      const auto segmentBytes = h.resources.at("memory_segment_bytes");
      const double maxSegmentRequests = maxSlots * (1 + llvm::divideCeil(bytes - 1, segmentBytes));
      projectedMemoryBounds.push_back(llvm::json::Object{
          {"operation", int64_t(activityIds.lookup(op))},
          {"control_region", region ? region->str() : ""},
          {"logical_operation", int64_t(logicalSiteIds.lookup(op))},
          {"kind", atomic ? "atomic" : memory->store ? "store" : "load"},
          {"bound_available", bounded},
          {"has_ssa_mask", bool(memory && memory->mask)},
          {"data_dependent_address", indirect},
          {"logical_register_slots", owner.registers},
          {"effective_register_slots", registers},
          {"vector_elements", int64_t(width)},
          {"charged_wave_packets", work.packets},
          {"charged_payload_bytes", work.globalBytes},
          {"maximum_wave_issue_slots", maxWavePackets},
          {"maximum_element_request_slots", maxSlots},
          {"maximum_payload_bytes", maxSlots * bytes},
          {"maximum_aligned_segment_requests", maxSegmentRequests},
          {"segment_bytes", segmentBytes}});
    }
    if (activity && !shared) {
      Value mask = memory ? memory->mask : Value{};
      if (auto rmw = dyn_cast<tt::AtomicRMWOp>(op))
        mask = rmw.getMask();
      opaqueAddress = hasEarlyDataDependency(pointer) ||
          (memory && memory->offsets && hasEarlyDataDependency(memory->offsets));
      hasOpaqueAddress |= opaqueAddress;
      if (opaqueAddress)
        maxSegmentsPerElement = (atomic ? 2 : 1) *
            (1 + llvm::divideCeil(bytes - 1, h.resources.at("memory_segment_bytes")));
      if (dynamicMasks.contains(op)) {
        auto type = dyn_cast<RankedTensorType>(payload);
        if (type)
          masked = estimateEarlyMaskActivity(type, mask, context, width,
                                             atomic || (memory && memory->store),
                                             registers < owner.registers);
        unprojectedDynamicMask |= !masked;
        unpricedDynamicAtomic |= atomic;
        if (masked) {
          maskedBytes = bytes * (atomic ? 2 : 1);
          ScenarioCounts slots{}, requestSlots{}, activePackets{};
          for (unsigned i = 0; i < activityScenarios; ++i) {
            slots[i] = masked->scenarios[i].elements;
            requestSlots[i] = masked->scenarios[i].requestElements;
            activePackets[i] = masked->scenarios[i].nonemptyWavePackets;
          }
          dynamicMemory.push_back(llvm::json::Object{
              {"operation", activityIds.lookup(op)},
              {"kind", atomic ? "atomic" : memory->store ? "store" : "load"},
              {"data_dependent_address", opaqueAddress},
              {"known_active_element_slots", masked->knownActiveElements},
              {"potential_active_element_slots", masked->possibleElements},
              {"possible_issued_wave_packets", masked->unmaskedWavePackets},
              {"active_element_slots_by_scenario", scenarioNumbers(slots)},
              {"request_element_slots_by_scenario", scenarioNumbers(requestSlots)},
              {"nonempty_wave_packets_by_scenario", scenarioNumbers(activePackets)}});
        }
      }
    }
    if (memory && memory->mask)
      assumptions["all-potential-mask-groups-active"]++;
    if (!shared)
      assumptions["logical-payload-before-cache-and-segment-waste"]++;
  } else if (auto convert = dyn_cast<ttg::ConvertLayoutOp>(op)) {
    // The normal-only caller prices its verified conversion closure separately.
    if (explicitLds && !normalMatrixProjection)
      projectConversion(convert, work.physical);
    auto src = convert.getSrc().getType(), dst = convert.getType();
    double bytes = dst.getNumElements() * double(elementBytes(dst));
    if (hasServiceOwnership(src) && hasServiceOwnership(dst)) {
      if (!cvtReordersRegisters(src, dst)) {
        if (cvtNeedsWarpShuffle(src, dst)) work.shuffleBytes = bytes;
        else { work.sharedBytes = bytes * 2; work.barriers = 1; }
      }
    } else {
      assumptions["other-encoding-shared-exchange"]++;
      work.sharedBytes = bytes * 2;
      work.barriers = 1;
    }
  } else if (auto gather = dyn_cast<tt::GatherOp>(op)) {
    if (explicitLds) physicalIssues.insert("gather physical packets unresolved");
    auto geometry = describeLayoutGatherWork(gather);
    using Route = LayoutGatherWork::Route;
    if (geometry.route == Route::Unsupported) {
      failure = geometry.reason;
      return;
    }
    const double issuingThreads = double(warps) * h.waveSize;
    double computeOps = geometry.indexOpsPerThread;
    if (geometry.route == Route::Wave) {
      const double sites =
          double(geometry.indexRegisters) * geometry.sourceRegistersPerColumn;
      work.shuffleBytes = issuingThreads * sites * geometry.elementWords * 4;
      computeOps += 2 * sites;
    } else {
      const unsigned bytes = elementBytes(gather.getSrc().getType());
      work.sharedBytes = issuingThreads *
                         (double(geometry.sourceRegisters) + geometry.indexRegisters) * bytes;
      work.barriers = 1;
      assumptions["gather-lds-before-bank-conflicts"]++;
    }
    work.compute = issuingThreads * computeOps / h.parameters.at("local_compute_rate");
    assumptions["gather-lowering-sites-before-llvm-folding"]++;
  } else if (name == "tt.reduce" || name == "tt.scan") {
    if (explicitLds) {
      if (auto reduce = dyn_cast<tt::ReduceOp>(op))
        projectReduction(reduce, work.physical);
      else if (!normalMatrixProjection || !projectNormalScan(scan))
        physicalIssues.insert("scan physical work unresolved");
    }
    auto t = cast<RankedTensorType>(op->getOperand(0).getType());
    unsigned axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
    double n = t.getDimSize(axis), rows = t.getNumElements() / n;
    double lane = std::min<double>(n, h.waveSize), wave = std::min<double>(warps, std::ceil(n / lane));
    if (hasServiceOwnership(t)) {
      auto linear = ttg::toLinearLayout(t);
      auto extent = [&](StringRef dim) {
        unsigned bits = 0;
        for (auto &basis : linear.getBases().find(StringAttr::get(t.getContext(), dim))->second)
          bits += basis[axis] != 0;
        return std::exp2(bits);
      };
      lane = extent("lane"); wave = extent("warp");
    } else assumptions["balanced-collective-ownership"]++;
    double steps = std::log2(lane);
    double groups = rows * wave;
    double combines = rows * (n - 1);
    if (name == "tt.scan") {
      double registerItems = n / (lane * wave);
      combines = groups * (lane * std::max(0., registerItems - 1.) + lane * steps);
      if (wave > 1) combines += rows * n;
    }
    double payload = 0;
    for (Type operand : op->getOperandTypes()) payload += elementBytes(operand);
    for (auto &combiner : op->getRegion(0).front().without_terminator()) {
      work.compute += combines / rate(&combiner).value_or(h.parameters.at("local_compute_rate"));
    }
    work.shuffleBytes = groups * lane * steps * payload;
    if (wave > 1) { work.sharedBytes = groups * payload * 2; work.barriers = 1; }
    if (explicitLds && scan) {
      const auto ordinal = nextScanIndex++;
      if (exactScan)
        reportIntegerScan(scan, ordinal, *weight, work);
    }
  } else if (name == "tle.exclusive_cumsum") {
    if (explicitLds) physicalIssues.insert("exclusive cumsum physical work unresolved");
    auto t = cast<RankedTensorType>(op->getOperand(0).getType());
    const double n = t.getNumElements(), bytes = elementBytes(t);
    const bool reverse = op->getAttrOfType<BoolAttr>("reverse").getValue();
    const bool oneItem = ownership(t).registers == 1;
    if (oneItem && n <= h.waveSize * warps && warps <= 32) {
      const bool direct = !reverse && n == h.waveSize * warps;
      const double stages = std::log2(h.waveSize);
      work.shuffleBytes = (stages + 1) * n * bytes;
      work.compute = (n * (stages + 2) + warps) / h.parameters.at("local_compute_rate");
      // Each wave sends its total, one lane reads and updates every total,
      // then waves read their prefixes and the CTA result from shared memory.
      work.sharedBytes = (5 * warps + 1) * bytes;
      work.barriers = 2;
      if (!direct) { work.sharedBytes += 4 * n * bytes; work.barriers += 2; }
    } else {
      // The generic HCU implementation gathers to LDS, scans serially in
      // one lane, then each owner reads its prefix and the common total.
      work.sharedBytes = (4 * n + warps + 1) * bytes;
      work.compute = n * h.parameters.at("local_compute_latency");
      work.barriers = 2;
    }
  } else if (auto dot = dyn_cast<tt::DotOp>(op)) {
    if (explicitLds) physicalIssues.insert("matrix issue is outside this projection");
    auto a = cast<RankedTensorType>(dot.getA().getType());
    auto c = cast<RankedTensorType>(dot.getType());
    work.compute = double(c.getNumElements()) * a.getShape().back() /
                   h.parameters.at("local_compute_rate");
    assumptions["scalar-fma-equivalent-dot"]++;
    if (mmacWindow)
      if (auto measured = mmacWindow(op)) {
        work.matchedMmacProxy = work.compute;
        work.matrix = *measured;
      }
  } else if (name == "gpu.barrier" || name == "ttg.local_barrier") {
    work.barriers = 1;
    work.explicitBarriers = 1;
    work.physical.barriers = 1;
  } else if (name == "ttg.local_alloc") {
    if (op->getNumOperands()) {
      auto t = cast<RankedTensorType>(op->getOperand(0).getType());
      work.sharedBytes = double(t.getNumElements()) * elementBytes(t);
    }
  } else if (name == "scf.for" || name == "scf.while" || name == "scf.if" ||
             name == "scf.condition" || name == "cf.br" || name == "cf.cond_br") {
    work.compute = warps * scalarIssue;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (auto trips = context.trips(loop))
        work.compute *= *trips + 1;
      else
        weight.reset();
    } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      if (!context.whileExitsAtFirstTest(loop))
        weight.reset();
    } else if (name == "cf.cond_br" && !taken) {
      weight.reset();
    }
  } else if (name.starts_with("arith.") || name.starts_with("math.") ||
             name == "tt.addptr" || name == "tt.make_range" || name == "tt.get_program_id" ||
             name == "tt.get_num_programs" || name == "tt.clampf" || name == "tt.fp_to_fp" ||
             name == "tt.extern_elementwise" || name == "tle.local_pointers" ||
             name == "tt.reshape") {
    if (explicitLds && name != "tt.make_range" && name != "tt.get_program_id" &&
        name != "tt.get_num_programs" && name != "tt.reshape")
      projectPointwise(op, work.physical);
    double registers = 1;
    for (auto t : op->getResultTypes()) registers = std::max(registers, ownership(t).registers);
    auto measured = rate(op);
    if (!measured) assumptions[("generic-issue:" + name).str()]++;
    work.compute = warps * registers * h.waveSize /
                   measured.value_or(h.parameters.at("local_compute_rate"));
  } else {
    failure = ("missing structural service for " + name).str();
    return;
  }
  if (explicitLds) {
    auto frequency = layoutTransportFrequency(op, context);
    if (auto region = frequency.getString("control_region")) {
      scoped[region->str()].accumulate(work, 1.);
    }
  }
  if (!weight) {
    unknownControl = true;
    return;
  }
  if (activity)
    for (unsigned i = 0; i < activityScenarios; ++i) {
      Demand scenarioWork = work;
      if (masked) {
        const auto &estimated = masked->scenarios[i];
        scenarioWork.globalBytes = estimated.requestElements * double(maskedBytes);
        scenarioWork.packets = masked->unmaskedWavePackets;
        scenarioWork.duplicateReadBytes = 0;
      }
      if (opaqueAddress) {
        const auto slots = masked ? double(masked->scenarios[i].requestElements)
                                  : work.globalBytes / elementBytes(
                                        memory ? memory->payload.getType() : op->getResult(0).getType()) /
                                        (atomic ? 2 : 1);
        opaqueMaxSegmentRequests[i] += *weight * slots * maxSegmentsPerElement;
      }
      sensitivity[i].accumulate(scenarioWork, *weight);
    }
  if (storeLoopTrips) {
    // Keep the original resource score unchanged. A normal scan
    // comparison may use the independently accounted logical bytes.
    disjointStoreBytes += work.globalBytes * *weight * (1. - 1. / *storeLoopTrips);
    ++disjointStores;
  }
  ordinary.accumulate(work, *weight);
}

llvm::json::Object ServiceDemand::result(double grid) const {
  // Keep the historical scenario fields for existing score consumers.
  const auto &repeated = ordinary;
  llvm::json::Object output{{"method", "hcu-early-service-demand-v1"}, {"available", false}};
  if (!failure.empty()) { output["failure"] = failure; return output; }
  const double wavesPerRound = grid / std::min(grid, double(h.resources.at("compute_units")));
  auto compose = [&](const Demand &w, double computePerCTA, double matrix = 0.,
                     bool sharedIssue = false) {
    double compute = (sharedIssue ? computePerCTA + matrix : computePerCTA) * wavesPerRound;
    double memoryIssue = w.packets * h.parameters.at("global_batch_interval") * wavesPerRound;
    double deviceBus = w.globalBytes * grid / h.parameters.at("global_bandwidth");
    double shared = w.sharedBytes * wavesPerRound / h.parameters.at("shared_bandwidth");
    double shuffle = w.shuffleBytes * wavesPerRound / h.parameters.at("wave_exchange_bandwidth");
    double barrier = w.barriers * wavesPerRound * h.parameters.at("barrier_latency");
    return std::max({compute, memoryIssue, deviceBus, shared, shuffle, matrix * wavesPerRound}) + barrier;
  };
  double primary = compose(ordinary, ordinary.compute);
  double alternative = compose(repeated, repeated.compute);
  if (!std::isfinite(primary) || !std::isfinite(alternative)) {
    output["failure"] = "non-finite structural resource demand"; return output;
  }
  output["available"] = true;
  output["aggregate_execution_available"] = !unknownControl;
  if (unknownControl)
    output["aggregate_execution_reason"] = "unresolved loop, branch, or CFG multiplicity";
  else {
    output["service_demand_ns"] = primary;
    output["eight_trip_demand_ns"] = alternative;
  }
  auto physicalWork = [](const Demand &w) {
    return llvm::json::Object{{"compute_service_ns_cu", w.compute},
        {"vmem_wave_packets", w.packets}, {"global_payload_bytes", w.globalBytes},
        {"lds_bytes", w.sharedBytes}, {"shuffle_bytes", w.shuffleBytes},
        {"barriers", w.barriers}};
  };
  if (!unknownControl) {
    output["per_cta"] = physicalWork(ordinary);
    output["eight_trip_per_cta"] = physicalWork(repeated);
    output["repeated_read_bytes_per_cta"] = ordinary.duplicateReadBytes;
    output["eight_trip_repeated_read_bytes_per_cta"] = repeated.duplicateReadBytes;
  }
  if (!unknownControl && !integerScanServices.empty() && disjointStores)
    output["normal_scan_projection"] = llvm::json::Object{
        {"integer_scan_services", llvm::json::Array(integerScanServices)},
        {"disjoint_stores", int64_t(disjointStores)},
        {"disjoint_global_bytes_per_cta", disjointStoreBytes}};
  llvm::json::Object counts;
  for (auto &[key, count] : assumptions) counts[key] = count;
  output["assumptions"] = std::move(counts);
  output["deployment_eligible"] = false;
  if (explicitLds) {
    auto explicitWork = [](const Demand &w) {
      return llvm::json::Object{{"tensor_read_logical_bytes", w.localReads},
          {"tensor_store_logical_bytes", w.localWrites}, {"allocation_logical_init_bytes", w.localInit},
          {"tensor_issued_lane_bytes_before_bank_merging", w.localIssuedBytes},
          {"explicit_ir_barriers", w.explicitBarriers}};
    };
    auto workScenarios = [&](const Demand &w) {
      auto &p = w.physical;
      const double valu = p.valuService * wavesPerRound;
      const double packets = w.packets * h.parameters.at("global_batch_interval") * wavesPerRound;
      const double global = w.globalBytes * grid / h.parameters.at("global_bandwidth");
      const double read = p.read.bytes * wavesPerRound / h.parameters.at("shared_bandwidth");
      const double write = p.write.bytes * wavesPerRound / h.parameters.at("shared_bandwidth");
      const double shuffle = p.shuffleWaveWords * 4 * h.waveSize * wavesPerRound /
          h.parameters.at("wave_exchange_bandwidth");
      const double sync = p.barriers * wavesPerRound * h.parameters.at("barrier_latency");
      auto output = p.report();
      output["projected_services_ns"] = llvm::json::Object{{"valu", valu},
          {"global_wave_issue", packets}, {"global_link_payload", global}, {"lds_read_payload", read},
          {"lds_write_payload", write}, {"shuffle_payload", shuffle}, {"cta_sync", sync},
          {"full_overlap", std::max({valu, packets, global, read + write, shuffle}) + sync},
          {"serial_core_issue", std::max({valu + read + write + shuffle, packets, global}) + sync}};
      return output;
    };
    llvm::json::Array issues;
    for (auto &issue : physicalIssues) issues.push_back(issue);
    llvm::json::Object regions;
    for (const auto &[key, demand] : scoped) {
      auto row = demand.physical.report();
      row["global_wave_packets"] = demand.packets;
      row["global_payload_bytes"] = demand.globalBytes;
      row["duplicate_read_bytes"] = demand.duplicateReadBytes;
      regions[key] = std::move(row);
    }
    output["physical_wave_work"] = llvm::json::Object{
        {"per_control_region_invocation", std::move(regions)},
        {"method", "hcu-early-physical-wave-work-v1"}, {"complete", physicalIssues.empty()},
        {"aggregate_execution_available", !unknownControl},
        {"unresolved", std::move(issues)}, {"deployment_eligible", false},
        {"scope", "generic lowering work before LLVM folding; LDS bank geometry is diagnostic and service uses payload bandwidth"}};
    if (!unknownControl) {
      auto *physical = output.getObject("physical_wave_work");
      (*physical)["per_cta"] = workScenarios(ordinary);
      (*physical)["eight_trip_per_cta"] = workScenarios(repeated);
    }
    output["projected_memory_request_bounds"] = llvm::json::Object{
        {"schema", "hcu-early-region-memory-request-bounds-v1"},
        {"scope", "per-region invocation, same projected TTGIR as physical_wave_work"},
        {"logical_program_sha256", projectedLogicalSHA},
        {"operations", llvm::json::Array(projectedMemoryBounds)}};
    if (normalMatrixProjection) {
      output["normal_matrix_projection"] = true;
      output["normal_scan_services"] = llvm::json::Array(normalScanServices);
      output["normal_operation_regions"] = llvm::json::Object(normalOperationRegions);
    }
    if (!unknownControl) output["projected_explicit_lds"] = llvm::json::Object{
        {"per_cta", explicitWork(ordinary)}, {"eight_trip_per_cta", explicitWork(repeated)},
        {"synchronization_scope", "explicit IR barriers and existing internal operation services"}};
  }
  if (activity && (!activity->loopReports.empty() || !activity->unresolvedLoops.empty() ||
                   !dynamicMemory.empty() || unprojectedDynamicMask)) {
    static constexpr llvm::StringLiteral names[] = {"empty", "sparse", "nominal", "dense", "stress"};
    llvm::json::Object scenarios;
    for (unsigned i = 0; !unknownControl && i < activityScenarios; ++i) {
      auto row = physicalWork(sensitivity[i]);
      row["service_demand_ns"] = compose(sensitivity[i], sensitivity[i].compute);
      row["opaque_segment_request_upper_by_scenario_slots"] = opaqueMaxSegmentRequests[i];
      auto pessimistic = sensitivity[i];
      pessimistic.globalBytes += opaqueMaxSegmentRequests[i] * h.resources.at("memory_segment_bytes");
      row["service_demand_opaque_segment_sensitivity_ns"] = compose(pessimistic, pessimistic.compute);
      scenarios[names[i]] = std::move(row);
    }
    output["dynamic_control"] = llvm::json::Object{
        {"schema", "hcu-early-dynamic-control-v1"},
        {"loops", llvm::json::Array(activity->loopReports)},
        {"exact_loops", llvm::json::Array(activity->exactLoopReports)},
        {"unresolved_loops", llvm::json::Array(activity->unresolvedLoops)},
        {"memory_operations", llvm::json::Array(dynamicMemory)}, {"has_opaque_addresses", hasOpaqueAddress},
        {"scenarios", std::move(scenarios)},
        {"nominal_scenario", unknownControl ? llvm::json::Value(nullptr)
                                            : llvm::json::Value(names[nominalScenario].str())},
        {"unmodeled_control", unknownControl}, {"unprojected_data_mask", unprojectedDynamicMask},
        {"unpriced_dynamic_atomics", unpricedDynamicAtomic},
        {"runtime_tensor_contents_used", false}, {"scenarios_are_exhaustive", false}};
  }
  if (!unknownControl && mmacWindow) {
    auto remaining = [](const Demand &w) { return std::max(0., w.compute - w.matchedMmacProxy); };
    const auto alu = remaining(ordinary);
    const auto matrix = ordinary.matrix;
    const auto repeatedAlu = remaining(repeated);
    auto warmed = compose(ordinary, alu, matrix.calibratedNs);
    auto lower = compose(ordinary, alu, matrix.lowerNs);
    auto upper = compose(ordinary, alu, matrix.upperNs);
    auto shared = compose(ordinary, alu, matrix.upperNs, true);
    auto repeatWarmed = compose(repeated, repeatedAlu, repeated.matrix.calibratedNs);
    auto repeatUpper = compose(repeated, repeatedAlu, repeated.matrix.upperNs, true);
    if (std::isfinite(warmed) && std::isfinite(lower) && std::isfinite(upper) &&
        std::isfinite(shared) && std::isfinite(repeatWarmed) && std::isfinite(repeatUpper))
      output["mmac_window_scenarios"] = llvm::json::Object{
          {"primary_ns", warmed}, {"lower_ns", lower}, {"upper_ns", upper},
          {"shared_issue_upper_ns", shared}, {"eight_trip_primary_ns", repeatWarmed},
          {"eight_trip_shared_issue_upper_ns", repeatUpper},
          {"per_cta_valu_ns", alu}, {"per_cta_matrix_ns", matrix.calibratedNs},
          {"per_cta_removed_scalar_proxy_ns", ordinary.matchedMmacProxy}};
  }
  return output;
}
}

std::optional<EarlyReturnResourceCFG> proveEarlyReturnResourceCFG(ModuleOp module) {
  if (failed(verify(module))) return std::nullopt;
  auto functions = module.getOps<tt::FuncOp>();
  if (!llvm::hasSingleElement(functions)) return std::nullopt;
  auto function = *functions.begin();
  if (function.isPrivate() || function.isExternal() ||
      function.getBody().getBlocks().size() != 3)
    return std::nullopt;
  auto &entry = function.getBody().front();
  auto branch = dyn_cast<cf::CondBranchOp>(entry.getTerminator());
  if (!branch || branch.getTrueDest() == branch.getFalseDest() ||
      branch.getTrueDest() == &entry || branch.getFalseDest() == &entry ||
      !branch.getTrueDestOperands().empty() || !branch.getFalseDestOperands().empty())
    return std::nullopt;
  auto *onTrue = branch.getTrueDest();
  auto *onFalse = branch.getFalseDest();
  auto checkReturn = [](Block *block) {
    auto term = block->getTerminator();
    return isa<tt::ReturnOp>(term) && term->getNumOperands() == 0;
  };
  if (!checkReturn(onTrue) || !checkReturn(onFalse) ||
      onTrue->without_terminator().empty() == onFalse->without_terminator().empty())
    return std::nullopt;
  for (Block *block : {&entry, onTrue, onFalse})
    for (auto &op : block->without_terminator())
      if (op.getNumSuccessors() ||
          (op.getNumRegions() && !isa<tt::ReduceOp, tt::ScanOp>(&op)))
        return std::nullopt;
  return EarlyReturnResourceCFG{branch.getOperation(), onTrue, onFalse,
                                onFalse->without_terminator().empty()};
}

static llvm::json::Object scoreStructuralService(mlir::ModuleOp module,
    llvm::StringRef contextJSON, llvm::ArrayRef<int64_t> grid,
    const EarlyHardwareProfile &h, OperationRate rate,
    OperationMmacWindow mmacWindow, bool explicitLds, mlir::Block *taken) {
  LayoutExecutionContext context(module, contextJSON);
  auto waves = module->getAttrOfType<mlir::IntegerAttr>("ttg.num-warps");
  auto waveSize = module->getAttrOfType<mlir::IntegerAttr>("ttg.threads-per-warp");
  auto target = module->getAttrOfType<mlir::StringAttr>("ttg.target");
  if (!context.valid() || grid.size() != 3 || context.launchGrid() != grid ||
      llvm::any_of(grid, [](int64_t n) { return n <= 0; }) || !waves || waves.getInt() <= 0 ||
      !target || target.getValue() != "hip:gfx936" || h.target != "gfx936" ||
      !waveSize || waveSize.getInt() != h.waveSize || h.waveSize != 64)
    return llvm::json::Object{{"available", false}, {"failure", "invalid BW1000 module or bound launch"}};
  ServiceDemand scorer(module, context, h, rate, mmacWindow, waves.getInt(),
                        explicitLds, contextJSON, taken);
  module.walk([&](mlir::Operation *op) { scorer.visit(op); });
  return scorer.result(double(grid[0]) * grid[1] * grid[2]);
}

llvm::json::Object scoreServiceDemand(mlir::ModuleOp module, llvm::StringRef contextJSON,
    llvm::ArrayRef<int64_t> grid, const EarlyHardwareProfile &h, OperationRate rate,
    OperationMmacWindow mmacWindow, bool explicitLds) {
  return scoreStructuralService(module, contextJSON, grid, h, rate, mmacWindow,
                                explicitLds, nullptr);
}

llvm::json::Object scoreEarlyReturnResourcePath(mlir::ModuleOp module,
    llvm::StringRef contextJSON, llvm::ArrayRef<int64_t> grid,
    const EarlyHardwareProfile &h, OperationRate rate,
    OperationMmacWindow mmacWindow, mlir::Block *taken) {
  return scoreStructuralService(module, contextJSON, grid, h, rate, mmacWindow,
                                false, taken);
}
}
