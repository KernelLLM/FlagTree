#include "TritonHCUGPUTransforms/LayoutTuningServiceDemand.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutTuningCollective.h"
#include "TritonHCUGPUTransforms/LayoutTuningTransport.h"
#include "Analysis/HCUGPUAllocation.h"
#include "Analysis/MemoryAccess.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MathExtras.h"
#include <cmath>
#include <map>
#include <set>

namespace layoutdp {
namespace {
namespace tt = mlir::triton;
namespace ttg = tt::gpu;
using namespace mlir;

unsigned elementBytes(Type type) {
  auto element = getElementTypeOrSelf(type);
  if (auto pointer = dyn_cast<tt::PointerType>(element))
    return 8;
  return element.isIntOrFloat() ? (element.getIntOrFloatBitWidth() + 7) / 8 : 0;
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

// The first two rows are diagnostic endpoints for loop activity. The other
// rows vary the mask population at the same nominal loop length.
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
  ScenarioCounts counts;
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
          loops.try_emplace(op, *activity);
          loopReports.push_back(llvm::json::Object{
              {"operation", operation}, {"source", activity->source},
              {"min_trips", activity->minTrips}, {"max_trips", activity->maxTrips},
              {"trips_by_scenario", scenarioNumbers(activity->counts)}});
        }
      }
      ++operation;
    });
  }

  llvm::DenseMap<Operation *, LoopActivity> loops;
  llvm::json::Array loopReports, exactLoopReports;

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
      const double nominal = std::min<int64_t>(defaultLayoutLoopTrips, limit);
      const double stress = std::min<int64_t>(2 * defaultLayoutLoopTrips, limit);
      return LoopActivity{0, limit, {0, nominal, nominal, nominal, stress},
                          "signed-clamped-extent-full-tiles"};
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
    const auto nominalTrips = std::min<int64_t>(defaultLayoutLoopTrips,
                                               full->maxExtent / full->tile);
    const auto stressTrips = std::min<int64_t>(2 * defaultLayoutLoopTrips,
                                              full->maxExtent / full->tile);
    const auto residualFor = [&](int64_t trips, int64_t desired) -> double {
      return llvm::divideCeil(std::min(desired, full->maxExtent - trips * full->tile), *tile);
    };
    const double nominal = residualFor(nominalTrips, full->tile / 2);
    return LoopActivity{0, limit,
                        {0, nominal, nominal, nominal, residualFor(stressTrips, full->tile - 1)},
                        "signed-clamped-extent-tail-tiles"};
  }

  const LayoutExecutionContext &context;
};

class ServiceDemand {
public:
  ServiceDemand(ModuleOp module, const LayoutExecutionContext &context,
                const EarlyHardwareProfile &hardware, OperationRate rate,
                OperationMmacWindow mmacWindow, int64_t warps, bool explicitLds,
                StringRef contextJSON)
      : context(context), h(hardware), rate(rate), mmacWindow(mmacWindow), warps(warps),
        explicitLds(explicitLds), vectorCaps(getEarlyMemoryVectorCaps(module)) {
    if (explicitLds) {
      activity.emplace(module, context);
      unsigned id = 0;
      module.walk<WalkOrder::PreOrder>([&](Operation *op) {
        activityIds[op] = id++;
        Value mask;
        if (auto memory = tt::HCU::describeMemoryAccess(op))
          mask = memory->mask;
        if (auto atomic = dyn_cast<tt::AtomicRMWOp>(op))
          mask = atomic.getMask();
        if (mask && hasEarlyDataDependency(mask))
          dynamicMasks.insert(op);
      });
      if (activity->loops.empty() && dynamicMasks.empty())
        activity.reset();
    }
    if (!explicitLds) return;
    if (ttg::TritonGPUDialect::getNumCTAs(module) != 1) {
      physicalIssues.insert("requires single-CTA layout");
      return;
    }
    collectReductionTransfers(module, contextJSON);
  }

  void visit(Operation *op);
  llvm::json::Object result(double grid) const;

private:
  bool priceExplicitLds(Operation *op, Demand &work);
  void collectReductionTransfers(ModuleOp module, StringRef contextJSON);
  void projectReduction(tt::ReduceOp op, PhysicalWork &work);
  void projectConversion(ttg::ConvertLayoutOp op, PhysicalWork &work);
  void projectPointwise(Operation *op, PhysicalWork &work);
  void issue(Operation *op, double waveGroups, PhysicalWork &work);
  Ownership ownership(Type type);
  const LayoutExecutionContext &context;
  const EarlyHardwareProfile &h;
  OperationRate rate;
  OperationMmacWindow mmacWindow;
  int64_t warps;
  bool explicitLds;
  EarlyMemoryVectorCaps vectorCaps;
  llvm::DenseMap<Type, Ownership> types;
  llvm::DenseMap<Operation *, PhysicalWork> reductionTransfers;
  std::set<std::string> physicalIssues;
  std::map<std::string, int64_t> assumptions;
  std::optional<StructuredActivity> activity;
  llvm::DenseMap<Operation *, unsigned> activityIds;
  llvm::DenseSet<Operation *> dynamicMasks;
  llvm::json::Array dynamicMemory;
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

Ownership ServiceDemand::ownership(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor)
    return {};
  if (auto it = types.find(type); it != types.end())
    return it->second;
  Ownership owner;
  if (hasEarlyDistributedOwnership(tensor)) {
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

void ServiceDemand::collectReductionTransfers(ModuleOp module, StringRef contextJSON) {
  bool hasReduction = false;
  module.walk([&](tt::ReduceOp) { hasReduction = true; });
  if (!hasReduction) return;
  auto plan = analyzeLayoutCollectiveSharedPlan(module, contextJSON);
  llvm::SmallVector<Operation *> operations;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) { operations.push_back(op); });
  for (auto &item : *plan.getArray("operations")) {
    auto &row = *item.getAsObject();
    auto operation = operations[*row.getInteger("operation")];
    if (!isa<tt::ReduceOp>(operation) || !row.getBoolean("geometry_available").value_or(false) ||
        row.getInteger("threads_per_cta") != warps * h.waveSize)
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
  if (!hasEarlyDistributedOwnership(type)) {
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
  if (!hasEarlyDistributedOwnership(tensor) || !isa<ttg::SharedMemorySpaceAttr>(desc.getMemorySpace()) ||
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
  double weight = 1;
  ScenarioCounts scenarioWeight;
  scenarioWeight.fill(1.);
  auto multiply = [&](double count, Operation *loop = nullptr) {
    weight *= count;
    const auto *modeled = activity && loop ? &activity->loops : nullptr;
    if (modeled)
      if (auto found = modeled->find(loop); found != modeled->end()) {
        for (unsigned i = 0; i < activityScenarios; ++i)
          scenarioWeight[i] *= found->second.counts[i];
        return;
      }
    for (auto &scenario : scenarioWeight)
      scenario *= count;
  };
  for (Operation *child = op, *parent = op->getParentOp(); parent;
       child = parent, parent = parent->getParentOp()) {
    if (explicitLds && child->getParentRegion() && !child->getParentRegion()->hasOneBlock())
      physicalIssues.insert("multi-block control multiplicity unresolved");
    if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      auto exact = context.trips(loop);
      multiply(exact.value_or(defaultLayoutLoopTrips), parent);
      unknownControl |= activity && !exact && !activity->loops.count(parent);
    } else if (isa<scf::WhileOp>(parent)) {
      multiply(defaultLayoutLoopTrips);
      unknownControl |= bool(activity);
    } else if (auto cond = dyn_cast<scf::IfOp>(parent)) {
      auto *thenOp = cond.getThenRegion().findAncestorOpInRegion(*op);
      if (auto known = context.integer(cond.getCondition())) {
        if (bool(thenOp) != !known->isZero()) return;
      } else {
        multiply(0.5);
        unknownControl |= bool(activity);
        if (explicitLds) physicalIssues.insert("unresolved branch multiplicity");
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
  std::optional<LoopActivity> control;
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
    double width = std::max(1u, vectorCaps.lookup(op));
    double packets = waves * std::ceil(owner.registers / width);
    double traffic = waves * lanes * owner.registers * bytes;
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
      // A scalar program value, or identical logical coordinates from free
      // warp bases, can request the same bytes in more than one wave. Keep
      // every issued wave packet. The optional traffic scenario varies how
      // many repeated reads reach the device link.
      auto isVolatile = op->getAttrOfType<BoolAttr>("isVolatile");
      auto payloadTensor = dyn_cast<RankedTensorType>(payload);
      if (memory && !memory->store && !atomic && (!isVolatile || !isVolatile.getValue()) &&
          (!payloadTensor || hasEarlyDistributedOwnership(payloadTensor)))
        work.duplicateReadBytes = traffic * (1. - owner.uniqueWaves / waves);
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
                                             atomic || (memory && memory->store));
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
    if (explicitLds) projectConversion(convert, work.physical);
    auto src = convert.getSrc().getType(), dst = convert.getType();
    double bytes = dst.getNumElements() * double(elementBytes(dst));
    if (hasEarlyDistributedOwnership(src) && hasEarlyDistributedOwnership(dst)) {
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
      else
        physicalIssues.insert("scan physical work unresolved");
    }
    auto t = cast<RankedTensorType>(op->getOperand(0).getType());
    unsigned axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
    double n = t.getDimSize(axis), rows = t.getNumElements() / n;
    double lane = std::min<double>(n, h.waveSize), wave = std::min<double>(warps, std::ceil(n / lane));
    if (hasEarlyDistributedOwnership(t)) {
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
      auto trips = context.trips(loop);
      work.compute *= trips.value_or(defaultLayoutLoopTrips) + 1;
      if (!trips) {
        assumptions["unresolved-loop-trips-ten"]++;
        if (activity)
          if (auto found = activity->loops.find(op); found != activity->loops.end())
            control = found->second;
      }
    }
    if (name == "scf.while") {
      work.compute *= defaultLayoutLoopTrips + 1;
      assumptions["unresolved-loop-trips-ten"]++;
    }
    if (auto cond = dyn_cast<scf::IfOp>(op))
      if (!context.integer(cond.getCondition())) assumptions["equiprobable-region-branches"]++;
    if (name == "cf.cond_br") {
      assumptions["one-visit-per-cfg-block"]++;
      unknownControl |= bool(activity);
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
    if (auto region = frequency.getString("control_region"))
      scoped[region->str()].accumulate(work, 1.);
  }
  if (activity)
    for (unsigned i = 0; i < activityScenarios; ++i) {
      Demand scenarioWork = work;
      if (control)
        scenarioWork.compute = warps * scalarIssue * (control->counts[i] + 1);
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
        opaqueMaxSegmentRequests[i] += scenarioWeight[i] * slots * maxSegmentsPerElement;
      }
      sensitivity[i].accumulate(scenarioWork, scenarioWeight[i]);
    }
  ordinary.accumulate(work, weight);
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
  output["service_demand_ns"] = primary;
  output["eight_trip_demand_ns"] = alternative;
  output["unknown_loop_trips"] = defaultLayoutLoopTrips;
  auto physicalWork = [](const Demand &w) {
    return llvm::json::Object{{"compute_service_ns_cu", w.compute},
        {"vmem_wave_packets", w.packets}, {"global_payload_bytes", w.globalBytes},
        {"lds_bytes", w.sharedBytes}, {"shuffle_bytes", w.shuffleBytes},
        {"barriers", w.barriers}};
  };
  output["per_cta"] = physicalWork(ordinary);
  output["eight_trip_per_cta"] = physicalWork(repeated);
  output["repeated_read_bytes_per_cta"] = ordinary.duplicateReadBytes;
  output["eight_trip_repeated_read_bytes_per_cta"] = repeated.duplicateReadBytes;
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
        {"per_cta", workScenarios(ordinary)}, {"eight_trip_per_cta", workScenarios(repeated)},
        {"unresolved", std::move(issues)}, {"deployment_eligible", false},
        {"scope", "generic lowering work before LLVM folding; LDS bank geometry is diagnostic and service uses payload bandwidth"}};
    output["projected_explicit_lds"] = llvm::json::Object{
        {"per_cta", explicitWork(ordinary)}, {"eight_trip_per_cta", explicitWork(repeated)},
        {"synchronization_scope", "explicit IR barriers and existing internal operation services"}};
  }
  if (activity && (!activity->loopReports.empty() || !dynamicMemory.empty() || unprojectedDynamicMask)) {
    static constexpr llvm::StringLiteral names[] = {"empty", "sparse", "nominal", "dense", "stress"};
    llvm::json::Object scenarios;
    for (unsigned i = 0; i < activityScenarios; ++i) {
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
        {"memory_operations", llvm::json::Array(dynamicMemory)}, {"has_opaque_addresses", hasOpaqueAddress},
        {"scenarios", std::move(scenarios)},
        {"nominal_scenario", names[nominalScenario].str()},
        {"unmodeled_control", unknownControl}, {"unprojected_data_mask", unprojectedDynamicMask},
        {"unpriced_dynamic_atomics", unpricedDynamicAtomic},
        {"runtime_tensor_contents_used", false}, {"scenarios_are_exhaustive", false}};
  }
  if (mmacWindow) {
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

llvm::json::Object scoreServiceDemand(mlir::ModuleOp module, llvm::StringRef contextJSON,
    llvm::ArrayRef<int64_t> grid, const EarlyHardwareProfile &h, OperationRate rate,
    OperationMmacWindow mmacWindow, bool explicitLds) {
  LayoutExecutionContext context(module, contextJSON);
  auto waves = module->getAttrOfType<mlir::IntegerAttr>("ttg.num-warps");
  auto waveSize = module->getAttrOfType<mlir::IntegerAttr>("ttg.threads-per-warp");
  auto target = module->getAttrOfType<mlir::StringAttr>("ttg.target");
  if (!context.valid() || grid.size() != 3 || context.launchGrid() != grid ||
      llvm::any_of(grid, [](int64_t n) { return n <= 0; }) || !waves || waves.getInt() <= 0 ||
      !target || target.getValue() != "hip:gfx936" || h.target != "gfx936" ||
      !waveSize || waveSize.getInt() != h.waveSize || h.waveSize != 64)
    return llvm::json::Object{{"available", false}, {"failure", "invalid BW1000 module or bound launch"}};
  ServiceDemand scorer(module, context, h, rate, mmacWindow, waves.getInt(), explicitLds, contextJSON);
  module.walk([&](mlir::Operation *op) { scorer.visit(op); });
  return scorer.result(double(grid[0]) * grid[1] * grid[2]);
}
}
