// Early SSA pressure analysis. No allocation pass, codegen, model or prices.
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "LayoutTuningRegionPricing.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "Analysis/HCUGPUAllocation.h"
#include "Analysis/MemoryAccess.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include <map>
#include <numeric>
#include <set>

namespace layoutdp {
namespace {
enum class LoopOffsetBase { Unknown, Uniform, LaneRange };

LoopOffsetBase classifyLoopOffsetBase(
    mlir::Value value, mlir::scf::ForOp loop,
    llvm::DenseMap<mlir::Value, LoopOffsetBase> &seen) {
  using namespace mlir;
  namespace tt = mlir::triton;
  if (auto found = seen.find(value); found != seen.end())
    return found->second;
  auto base = LoopOffsetBase::Unknown;
  if (auto range = value.getDefiningOp<tt::MakeRangeOp>()) {
    if (auto type = dyn_cast<RankedTensorType>(range.getType());
        type && isa<tt::gpu::BlockedEncodingAttr>(type.getEncoding())) {
      auto layout = tt::gpu::toLinearLayout(type);
      const auto &bases = layout.getBases();
      auto lane = bases.find(StringAttr::get(value.getContext(), "lane"));
      if (lane != bases.end() && llvm::any_of(lane->second, [](const auto &basis) {
            return llvm::any_of(basis, [](int32_t component) { return component != 0; });
          }))
        base = LoopOffsetBase::LaneRange;
    }
  }
  if (auto splat = value.getDefiningOp<tt::SplatOp>())
    if (loop.isDefinedOutsideOfLoop(splat.getSrc()))
      base = LoopOffsetBase::Uniform;
  if (auto constant = value.getDefiningOp<arith::ConstantOp>())
    if (auto dense = dyn_cast<DenseElementsAttr>(constant.getValue()); dense && dense.isSplat())
      base = LoopOffsetBase::Uniform;
  if (auto add = value.getDefiningOp<arith::AddIOp>()) {
    auto left = classifyLoopOffsetBase(add.getLhs(), loop, seen);
    auto right = classifyLoopOffsetBase(add.getRhs(), loop, seen);
    if (left == LoopOffsetBase::Uniform)
      base = right;
    else if (right == LoopOffsetBase::Uniform)
      base = left;
  }
  seen.try_emplace(value, base);
  return base;
}

// Show sensitivity to retaining one invariant vector address per packet
// instead of sharing a base. The early expression proves neither placement
// by LICM nor folding in the machine instruction selector.
llvm::json::Array inspectLoopBufferAddresses(
    mlir::ModuleOp module,
    llvm::function_ref<unsigned(mlir::triton::hcugpu::BufferLoadOp)> vectorWidth,
    const llvm::DenseMap<mlir::Operation *, unsigned> &ids) {
  using namespace mlir;
  namespace tt = mlir::triton;
  namespace ttg = mlir::triton::gpu;
  llvm::json::Array rows;
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  auto waveSize = module->getAttrOfType<IntegerAttr>("ttg.threads-per-warp");
  if (!target || target.getValue() != "hip:gfx936" || !waveSize || waveSize.getInt() != 64)
    return rows;
  module.walk([&](scf::ForOp loop) {
    llvm::DenseMap<Value, LoopOffsetBase> seen;
    llvm::DenseMap<std::pair<Value, unsigned>, unsigned> uniqueBases;
    std::map<std::pair<unsigned, unsigned>, int64_t> packetCounts;
    int64_t matchedReads = 0, unmatchedReads = 0;
    for (auto &op : *loop.getBody()) {
      auto load = dyn_cast<tt::hcugpu::BufferLoadOp>(op);
      if (!load)
        continue;
      ++unmatchedReads;
      auto offsets = load.getOffsets();
      auto type = dyn_cast<RankedTensorType>(offsets.getType());
      auto add = offsets.getDefiningOp<arith::AddIOp>();
      if (!type || type.getRank() != 1 || !isa<ttg::BlockedEncodingAttr>(type.getEncoding()) ||
          !type.getElementType().isInteger(32) || !add)
        continue;
      auto base = add.getLhs(), translation = add.getRhs();
      auto isInductionSplat = [&](Value value) {
        auto splat = value.getDefiningOp<tt::SplatOp>();
        if (!splat)
          return false;
        auto induction = loop.getInductionVar();
        if (splat.getSrc() == induction)
          return true;
        if (auto mul = splat.getSrc().getDefiningOp<arith::MulIOp>()) {
          auto left = mul.getLhs(), right = mul.getRhs();
          if (right == induction)
            std::swap(left, right);
          auto scale = right.getDefiningOp<arith::ConstantIntOp>();
          return left == induction && scale && scale.value() > 0;
        }
        return false;
      };
      if (isInductionSplat(base))
        std::swap(base, translation);
      if (!isInductionSplat(translation) ||
          classifyLoopOffsetBase(base, loop, seen) != LoopOffsetBase::LaneRange)
        continue;
      auto vec = vectorWidth(load);
      auto elements = ttg::getTotalElemsPerThread(type);
      if (!llvm::isPowerOf2_64(vec) || elements % vec)
        continue;
      auto dataType = cast<RankedTensorType>(load.getType()).getElementType();
      auto elementBytes = std::max(8u, dataType.getIntOrFloatBitWidth()) / 8;
      ++matchedReads;
      --unmatchedReads;
      const unsigned packets = elements / vec;
      packetCounts[{vec * elementBytes, packets}]++;
      // Equal invariant offset values can use the same packet starts when
      // the element size agrees. Power-of-two vector widths give nested starts.
      auto &extent = uniqueBases[{base, elementBytes}];
      extent = std::max(extent, packets);
    }
    if (!matchedReads)
      return;
    int64_t materializedAddresses = 0;
    llvm::json::Array packets;
    for (auto [geometry, reads] : packetCounts) {
      auto [width, count] = geometry;
      materializedAddresses += count * reads;
      packets.push_back(llvm::json::Object{
          {"lane_bytes", int64_t(width)}, {"packets_per_thread", int64_t(count)},
          {"reads", reads}});
    }
    int64_t distinctAddresses = 0;
    for (auto [key, count] : uniqueBases)
      distinctAddresses += count;
    rows.push_back(llvm::json::Object{
        {"loop_operation", int64_t(ids.lookup(loop))},
        {"matched_reads", matchedReads}, {"unmatched_reads", unmatchedReads},
        {"base_words_if_one_base_per_read", matchedReads},
        {"base_words_if_one_base_per_packet", materializedAddresses},
        {"distinct_base_words_if_one_base_per_packet", distinctAddresses},
        {"packet_geometry", std::move(packets)}});
  });
  return rows;
}

mlir::Attribute pointwiseSplatConstant(mlir::Value value) {
  using namespace mlir;
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    value = splat.getSrc();
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return {};
  auto attr = constant.getValue();
  if (auto dense = dyn_cast<DenseElementsAttr>(attr))
    return dense.isSplat() ? dense.getSplatValue<Attribute>() : Attribute();
  return attr;
}
} // namespace

llvm::json::Array inspectEarlyLoopBufferAddresses(mlir::ModuleOp module,
                                                  const EarlyMemoryVectorCaps &vectorCaps) {
  llvm::DenseMap<mlir::Operation *, unsigned> ids;
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    ids.try_emplace(op, ids.size());
  });
  return inspectLoopBufferAddresses(module, [&](mlir::triton::hcugpu::BufferLoadOp load) {
    return vectorCaps.lookup(load);
  }, ids);
}

llvm::StringRef earlyPointwiseServiceVariant(mlir::Operation *op) {
  using namespace mlir;
  namespace tt = mlir::triton;
  if (auto clamp = dyn_cast<tt::ClampFOp>(op)) {
    if (clamp.getPropagateNan() != tt::PropagateNan::NONE ||
        !getElementTypeOrSelf(clamp.getType()).isF32())
      return {};
    auto lower = dyn_cast_or_null<FloatAttr>(pointwiseSplatConstant(op->getOperand(1)));
    auto upper = dyn_cast_or_null<FloatAttr>(pointwiseSplatConstant(op->getOperand(2)));
    if (lower && upper && lower.getValue().isFinite() && upper.getValue().isFinite() &&
        lower.getValue().compare(upper.getValue()) == llvm::APFloat::cmpLessThan)
      return "|nan=none|bounds=ordered_splat";
  }
  if (auto external = dyn_cast<tt::ExternElementwiseOp>(op)) {
    if (!external.getPure() || !external.getLibname().empty() || !external.getLibpath().empty() ||
        op->getNumResults() != 1 || !getElementTypeOrSelf(op->getResult(0).getType()).isF32())
      return {};
    if (external.getSymbol() == "__ocml_tanh_f32" && op->getNumOperands() == 1 &&
        getElementTypeOrSelf(op->getOperand(0).getType()).isF32())
      return "|symbol=__ocml_tanh_f32";
    if (external.getSymbol() == "__ocml_pown_f32" && op->getNumOperands() == 2 &&
        getElementTypeOrSelf(op->getOperand(0).getType()).isF32()) {
      auto exponent = dyn_cast_or_null<IntegerAttr>(pointwiseSplatConstant(op->getOperand(1)));
      if (exponent && exponent.getType().isInteger(32) && exponent.getInt() == 2)
        return "|symbol=__ocml_pown_f32|exponent=2";
    }
  }
  return {};
}

namespace {
bool isUnusedGlobalRMW(mlir::Operation *op) {
  using namespace mlir;
  namespace tt = mlir::triton;
  Value ptr;
  if (auto atomic = dyn_cast<tt::AtomicRMWOp>(op))
    ptr = atomic.getPtr();
  else if (auto atomic = dyn_cast<tt::hcugpu::BufferAtomicRMWOp>(op))
    ptr = atomic.getPtr();
  else
    return false;
  auto type = dyn_cast<tt::PointerType>(getElementTypeOrSelf(ptr.getType()));
  return type && type.getAddressSpace() == 1 && op->getResult(0).use_empty();
}

// These are conditional implementation scenarios for the CURRENT types. The
// helpers only do layout algebra, alias/liveness and storage allocation. No
// lowering pass, LLVM IR, ISA, learned model or target timing is consulted.
llvm::json::Object sharedScenarios(
    mlir::ModuleOp module,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    const std::vector<mlir::Value> &values,
    const std::vector<mlir::Operation *> &operations,
    const std::vector<llvm::SmallVector<unsigned, 16>> &live,
    bool exportLiveSets, bool regionPricing) {
  using namespace mlir;
  namespace tt = mlir::triton;
  namespace ttg = mlir::triton::gpu;
  llvm::json::Object report{{"schema", "early-shared-scenarios-v1"},
      {"available", false}, {"implementation_committed", false},
      {"alternatives_are_additive", false}, {"passes_executed", 0},
      {"contract", "current early types and backend allocation policy; suffix may change either"}};
  llvm::json::Array rejected;
  auto reject = [&](Operation *op, llvm::StringRef reason) {
    rejected.push_back(llvm::json::Object{
        {"operation", int64_t(operationIds.lookup(op))}, {"reason", reason.str()}});
  };
  auto distributed = [&](RankedTensorType type) {
    return hasEarlyDistributedOwnership(type) &&
           ttg::getNumCTAs(type.getEncoding()) == 1;
  };
  unsigned functions = 0;
  bool hasSharedConversion = false;
  for (auto *op : operations) {
    auto name = op->getName().getStringRef();
    if (isa<tt::FuncOp>(op)) ++functions;
    for (auto result : op->getResults()) {
      if (auto tensor = dyn_cast<RankedTensorType>(result.getType()))
        if (!distributed(tensor)) reject(op, "shared scenario needs static single-CTA distributed types");
      if (auto desc = dyn_cast<ttg::MemDescType>(result.getType())) {
        if (!isa_and_nonnull<ttg::SharedMemorySpaceAttr>(desc.getMemorySpace()) ||
            !isa<ttg::SwizzledSharedEncodingAttr, ttg::PaddedSharedEncodingAttr>(desc.getEncoding()) ||
            (!isa<ttg::LocalAllocOp>(op) && !op->hasTrait<OpTrait::MemDescViewTrait>()))
          reject(op, "unsupported shared descriptor or producer");
      }
    }
    for (auto value : op->getOperands())
      if (auto tensor = dyn_cast<RankedTensorType>(value.getType()))
        if (!distributed(tensor)) reject(op, "unsupported shared scenario operand");
    if (isUnusedGlobalRMW(op)) {
      // The native scratch policy recognizes these global atomics. With no
      // observed return there is no LDS result to broadcast.
    } else if (auto reduce = dyn_cast<tt::ReduceOp>(op)) {
      if (distributed(cast<RankedTensorType>(reduce.getOperand(0).getType()))) {
        ReduceOpHelper helper(reduce);
        if (!helper.isReduceWithinCTA()) reject(op, "cross-CTA reduction");
      }
    } else if (auto scan = dyn_cast<tt::ScanOp>(op)) {
      if (distributed(cast<RankedTensorType>(scan.getOperand(0).getType()))) {
        ScanLoweringHelper helper(scan);
        if (!helper.isSupported())
          reject(op, "scan requires a known scratch implementation");
      }
    } else if (auto gather = dyn_cast<tt::GatherOp>(op)) {
      auto work = describeLayoutGatherWork(gather);
      if (work.route == LayoutGatherWork::Route::Unsupported)
        reject(op, work.reason);
    } else if (auto convert = dyn_cast<ttg::ConvertLayoutOp>(op)) {
      auto a = convert.getSrc().getType(), b = convert.getType();
      if (distributed(a) && distributed(b)) hasSharedConversion |= cvtNeedsSharedMemory(a, b);
    } else if (name == "tle.local_pointers") {
      if (op->getNumResults() != 1 || !describeEarlyLdsPointer(op->getResult(0)))
        reject(op, "no supported rank-one LDS pointer view");
    } else if (isa<tt::AtomicRMWOp>(op)) {
      if (!hasEarlyLdsAtomicContract(op))
        reject(op, "no supported LDS atomic scratch contract");
    } else if (regionPricing && (region_pricing::registerJoinSplit(op) ||
                                !region_pricing::externVariant(op).empty())) {
      // Proven register-only join/split or default-library pointwise builtin.
      // Neither allocates new LDS in the matching backend implementation.
    } else if (isa<ttg::LocalAllocOp>(op) || op->hasTrait<OpTrait::MemDescViewTrait>()) {
      // Explicit allocations/views are handled by ModuleAllocation's native
      // alias analysis, rather than a byte sum over memdesc SSA values.
    } else if (op->getName().getDialectNamespace() == "arith" || op->getName().getDialectNamespace() == "math" ||
               name == "builtin.module" || name == "tt.func" || name == "tt.return" ||
               name == "cf.br" || name == "cf.cond_br" ||
               name == "scf.for" || name == "scf.if" || name == "scf.yield" ||
               name == "tt.load" || name == "tt.store" || name == "tt.addptr" ||
               name == "hcug.buffer_load" || name == "hcug.buffer_store" ||
               name == "tt.splat" || name == "tt.broadcast" || name == "tt.expand_dims" ||
               name == "tt.make_range" || name == "tt.get_program_id" || name == "tt.get_num_programs" ||
               name == "tt.reduce.return" || name == "tt.scan.return" ||
               name == "tt.trans" || name == "tt.reshape" ||
               name == "tt.cat" || name == "tt.fp_to_fp" || name == "tt.bitcast" ||
               name == "ttg.local_load" || name == "ttg.local_store" || name == "ttg.local_dealloc" ||
               name == "ttg.local_barrier" || !earlyPointwiseServiceVariant(op).empty()) {
    } else reject(op, "no early shared strategy contract for this operation");
  }
  for (auto value : values)
    if (isa<BlockArgument>(value) && isa<ttg::MemDescType>(value.getType()))
      reject(cast<BlockArgument>(value).getOwner()->getParentOp(), "external shared descriptor lifetime unresolved");
  if (functions != 1) reject(module, "one fully inlined function required");
  if (!rejected.empty()) {
    report["unsupported"] = std::move(rejected);
    return report;
  }
  llvm::json::Array scenarios;
  for (unsigned mode = 0; mode < (hasSharedConversion ? 3u : 1u); ++mode) {
    llvm::json::Array requests;
    auto scratch = [&](Operation *op) -> unsigned {
      if (auto convert = dyn_cast<ttg::ConvertLayoutOp>(op)) {
        bool padded = mode == 2 || (mode == 0 && op->hasAttr(tt::HCU::AttrSharedMemPadded));
        return tt::HCU::getConvertLayoutScratchInBytes(convert.getSrc().getType(), convert.getType(), padded);
      }
      if (auto reduce = dyn_cast<tt::ReduceOp>(op)) return ReduceOpHelper(reduce).getScratchSizeInBytes();
      if (auto scan = dyn_cast<tt::ScanOp>(op)) return ScanLoweringHelper(scan).getScratchSizeInBytes();
      if (auto gather = dyn_cast<tt::GatherOp>(op))
        return describeLayoutGatherWork(gather).scratchBytes;
      if (isUnusedGlobalRMW(op))
        return tt::HCU::HCUAllocationAnalysisScratchSizeFn(op);
      return 0;
    };
    ModuleAllocation allocation(module, scratch);
    llvm::json::Array functionRows;
    uint64_t peakModule = 0;
    module.walk([&](tt::FuncOp function) {
      auto *alloc = allocation.getFuncData(function);
      if (!alloc) return;
      std::map<size_t, std::set<unsigned>> buffers;
      uint64_t peak = 0, sum = 0, scratchMax = 0;
      llvm::json::Array livePoints;
      const bool inspectAllocations = exportLiveSets || alloc->getSharedMemorySize();
      for (unsigned oi = 0; inspectAllocations && oi < operations.size(); ++oi) {
        auto *op = operations[oi];
        if (op != function && !function->isProperAncestor(op)) continue;
        std::set<size_t> active;
        auto scratchId = alloc->getBufferId(op);
        if (scratchId != Allocation::InvalidBufferId) {
          active.insert(scratchId);
          auto bytes = alloc->getAllocatedSize(scratchId);
          sum += bytes; scratchMax = std::max<uint64_t>(scratchMax, bytes);
          requests.push_back(llvm::json::Object{{"operation", int64_t(oi)},
              {"bytes", int64_t(bytes)}, {"offset", int64_t(alloc->getOffset(scratchId))},
              {"exclusive_while_operation_executes", true}});
        }
        for (auto vi : live[oi])
          for (auto buffer : alloc->getBufferIds(values[vi])) active.insert(buffer);
        uint64_t bytes = 0;
        llvm::json::Array atPoint;
        for (auto buffer : active) {
          bytes += alloc->getAllocatedSize(buffer);
          if (exportLiveSets) {
            buffers[buffer].insert(oi);
            atPoint.push_back(int64_t(buffer));
          }
        }
        peak = std::max(peak, bytes);
        if (exportLiveSets && !active.empty()) livePoints.push_back(llvm::json::Object{
            {"operation", int64_t(oi)}, {"live_bytes", int64_t(bytes)}, {"buffers", std::move(atPoint)}});
      }
      llvm::json::Array bufferRows;
      for (auto &[buffer, points] : buffers) {
        llvm::json::Array ids;
        for (auto point : points) ids.push_back(int64_t(point));
        bufferRows.push_back(llvm::json::Object{{"buffer", int64_t(buffer)},
            {"bytes", int64_t(alloc->getAllocatedSize(buffer))}, {"offset", int64_t(alloc->getOffset(buffer))},
            {"live_operations", std::move(ids)}});
      }
      peakModule = std::max(peakModule, peak);
      functionRows.push_back(llvm::json::Object{
          {"function_operation", int64_t(operationIds.lookup(function))},
          {"allocated_bytes", int64_t(alloc->getSharedMemorySize())}, {"peak_live_bytes", int64_t(peak)},
          {"scratch_static_sum_bytes", int64_t(sum)}, {"scratch_max_bytes", int64_t(scratchMax)},
          {"buffers", std::move(bufferRows)}, {"live_points", std::move(livePoints)}});
    });
    scenarios.push_back(llvm::json::Object{{"name", mode == 0 ? "current_attributes" : mode == 1 ? "swizzled" : "padded"},
        {"allocated_bytes", int64_t(allocation.getSharedMemorySize())}, {"peak_live_bytes", int64_t(peakModule)},
        {"functions", std::move(functionRows)}, {"scratch_requests", std::move(requests)},
        {"scratch_reuse_requires_ordering", true}, {"backend_consistency_validated", false}});
  }
  report["available"] = true;
  report["scenarios"] = std::move(scenarios);
  return report;
}
}

static llvm::json::Object analyzeEarlyResourcesImpl(
    mlir::ModuleOp module,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    const llvm::DenseMap<mlir::Value, unsigned> &valueIds,
    const llvm::json::Array &communications, const llvm::json::Array &reductions,
    bool exportLiveSets, bool includeSharedAndAddressDetails,
    llvm::function_ref<bool(mlir::RankedTensorType)> additionalEncoding,
    bool regionPricing = false) {
  using namespace mlir;
  namespace tt = mlir::triton;
  namespace ttg = mlir::triton::gpu;
  struct Footprint {
    uint64_t elements = 1, bits = 0, packed = 0, unpacked = 0;
    bool known = true, uniform = false, descriptorAddressProxy = false;
  };
  tt::ModuleAxisInfoAnalysis axes(module);
  std::vector<Value> values(valueIds.size());
  std::vector<Operation *> operations(operationIds.size());
  for (auto item : valueIds) values[item.second] = item.first;
  for (auto item : operationIds) operations[item.second] = item.first;
  std::vector<Footprint> sizes(values.size());
  llvm::json::Array unknown;
  llvm::DenseMap<RankedTensorType, uint64_t> registerElements;
  auto reg = StringAttr::get(module.getContext(), "register");
  for (unsigned i = 0; i < values.size(); ++i) {
    Value v = values[i];
    Type element = v.getType();
    auto &f = sizes[i];
    if (auto type = dyn_cast<RankedTensorType>(element)) {
      element = type.getElementType();
      if (!hasEarlyDistributedOwnership(type) && !(additionalEncoding && additionalEncoding(type))) {
        f.known = false;
      } else {
        auto [entry, inserted] = registerElements.try_emplace(type);
        if (inserted) {
          auto layout = ttg::toLinearLayout(type);
          const auto &bases = layout.getBases().find(reg)->second;
          // Removing broadcast registers drops exactly the zero columns.
          // Every remaining column doubles the physical register extent.
          auto bits = llvm::count_if(bases, [](const auto &basis) {
            return llvm::any_of(basis, [](int32_t component) { return component != 0; });
          });
          entry->second = uint64_t(1) << bits;
        }
        f.elements = entry->second;
        if (auto *info = axes.getAxisInfo(v)) {
          auto constancy = info->getConstancy();
          f.uniform = constancy.size() == unsigned(type.getRank());
          for (unsigned d = 0; d < constancy.size() && f.uniform; ++d)
            f.uniform &= constancy[d] >= type.getDimSize(d);
        }
      }
    }
    if (isa<ttg::MemDescType>(element)) {
      f.bits = 64; f.uniform = true; f.descriptorAddressProxy = true;
    } else if (isa<tt::PointerType>(element)) f.bits = 64;
    else if (element.isIntOrFloat()) f.bits = std::max(8u, element.getIntOrFloatBitWidth());
    else if (element.isIndex()) f.bits = 64;
    else f.known = false;
    if (auto constant = v.getDefiningOp<arith::ConstantOp>())
      if (auto dense = dyn_cast<DenseElementsAttr>(constant.getValue()))
        f.uniform |= dense.isSplat();
    if (f.uniform) f.elements = 1;
    f.packed = (f.elements * f.bits + 31) / 32;
    f.unpacked = f.elements * ((f.bits + 31) / 32);
    if (!f.known) unknown.push_back(int64_t(i));
  }
  // Only semantic views alias. A convert_layout is not assumed to be free or
  // in-place merely because its input/output tensor sizes happen to match.
  std::vector<unsigned> parent(values.size());
  std::iota(parent.begin(), parent.end(), 0);
  auto root = [&](unsigned i) { while (parent[i] != i) i = parent[i]; return i; };
  module.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    if (op->getNumOperands() != 1 || op->getNumResults() != 1 ||
        (name != "tt.splat" && name != "tt.broadcast" && name != "tt.expand_dims"))
      return;
    auto a = root(valueIds.lookup(op->getOperand(0)));
    auto b = root(valueIds.lookup(op->getResult(0)));
    parent[std::max(a, b)] = std::min(a, b);
  });
  // The capture treatment follows the existing LayoutTuningResources native
  // live-set contract: outer values survive child regions; sibling locals do
  // not get unioned and region results never become live before definition.
  Liveness liveness(module);
  std::vector<llvm::SmallVector<unsigned, 16>> live(operations.size());
  for (unsigned i = 0; i < values.size(); ++i) {
    auto v = values[i];
    if (v.use_empty()) continue;
    auto markLive = [&](unsigned operation) {
      auto &ids = live[operation];
      // Values are visited in increasing ID order; repeated marks for this
      // value are adjacent regardless of the order of liveness queries.
      if (ids.empty() || ids.back() != i)
        ids.push_back(i);
    };
    for (auto *op : liveness.resolveLiveness(v)) {
      auto found = operationIds.find(op);
      if (found == operationIds.end()) continue;
      markLive(found->second);
      Operation *definition = v.getDefiningOp();
      if (definition == op || (definition && op->isProperAncestor(definition))) continue;
      if (auto arg = dyn_cast<BlockArgument>(v))
        if (op == arg.getOwner()->getParentOp() || op->isProperAncestor(arg.getOwner()->getParentOp()))
          continue;
      if (op->getNumRegions())
        op->walk([&](Operation *child) { markLive(operationIds.lookup(child)); });
    }
    for (auto &use : v.getUses()) markLive(operationIds.lookup(use.getOwner()));
    if (auto *definition = v.getDefiningOp()) markLive(operationIds.lookup(definition));
  }
  uint64_t packedPeak = 0, unpackedPeak = 0;
  unsigned peakOperation = 0;
  llvm::json::Array points, footprints;
  if (exportLiveSets)
    for (unsigned i = 0; i < sizes.size(); ++i) {
      llvm::json::Object footprint{
        {"value", int64_t(i)}, {"alias_group", int64_t(root(i))}, {"known", sizes[i].known},
        {"uniform", sizes[i].uniform}, {"unique_register_elements", int64_t(sizes[i].elements)},
        {"element_bits", int64_t(sizes[i].bits)}, {"packed_words", int64_t(sizes[i].packed)},
        {"descriptor_address_proxy", sizes[i].descriptorAddressProxy},
        {"unpacked_words", int64_t(sizes[i].unpacked)}};
      if (additionalEncoding) {
        auto value = values[i];
        auto *definition = value.getDefiningOp();
        std::set<unsigned> users;
        for (auto &use : value.getUses())
          users.insert(operationIds.lookup(use.getOwner()));
        llvm::json::Array uses;
        for (auto id : users)
          uses.push_back(id);
        footprint["use_operations"] = std::move(uses);
        footprint["definition_operation"] = definition ?
            llvm::json::Value(operationIds.lookup(definition)) : llvm::json::Value(nullptr);
        if (auto argument = dyn_cast<BlockArgument>(value)) {
          auto loop = dyn_cast<scf::ForOp>(argument.getOwner()->getParentOp());
          auto slot = argument.getArgNumber();
          if (loop && slot > 0 && argument.getOwner() == loop.getBody() &&
              isa<RankedTensorType>(argument.getType())) {
            auto *yield = loop.getBody()->getTerminator();
            if (slot <= loop.getNumRegionIterArgs() &&
                loop.getInitArgs()[slot - 1].getType() == argument.getType() &&
                yield->getOperand(slot - 1).getType() == argument.getType()) {
              footprint["loop_slice_home"] = llvm::json::Object{
                  {"entry", int64_t(operationIds.lookup(loop.getOperation()))},
                  {"backedge", int64_t(operationIds.lookup(yield))}};
            }
          }
        }
        footprint["materialized_tensor"] = isa<RankedTensorType>(value.getType()) &&
            !sizes[i].uniform && sizes[i].packed > 0 && definition != nullptr &&
            !isa<arith::ConstantOp>(definition) && definition->getNumRegions() == 0 &&
            definition->getParentOfType<tt::ReduceOp>() == nullptr &&
            definition->getParentOfType<tt::ScanOp>() == nullptr;
      }
      footprints.push_back(std::move(footprint));
    }
  std::vector<std::pair<uint64_t, uint64_t>> groups(values.size());
  llvm::SmallVector<unsigned, 32> touched;
  for (unsigned oi = 0; oi < live.size(); ++oi) {
    llvm::json::Array ids;
    for (unsigned vi : live[oi]) {
      if (exportLiveSets)
        ids.push_back(int64_t(vi));
      unsigned alias = root(vi);
      auto &g = groups[alias];
      if (!g.first && !g.second)
        touched.push_back(alias);
      g.first = std::max(g.first, sizes[vi].packed);
      g.second = std::max(g.second, sizes[vi].unpacked);
    }
    uint64_t packed = 0, unpacked = 0;
    for (unsigned id : touched) {
      auto &group = groups[id];
      packed += group.first;
      unpacked += group.second;
      group = {};
    }
    touched.clear();
    if (packed > packedPeak) { packedPeak = packed; peakOperation = oi; }
    unpackedPeak = std::max(unpackedPeak, unpacked);
    if (exportLiveSets) points.push_back(llvm::json::Object{
        {"operation", int64_t(oi)}, {"packed_words", int64_t(packed)},
        {"unpacked_words", int64_t(unpacked)}, {"live_values", std::move(ids)}});
  }
  // A semantic requirement is not an allocated scratch buffer. Until a
  // concrete backend strategy is committed, do not publish zero shared memory
  // for exchanges/reductions merely because their canonical plan is local.
  bool sharedUnresolved = !reductions.empty();
  for (const auto &value : communications)
    if (auto *row = value.getAsObject())
      sharedUnresolved |= !row->getBoolean("available").value_or(false) ||
                          row->getInteger("same_wave_elements").value_or(0) != 0 ||
                          row->getInteger("cross_wave_elements").value_or(0) != 0;
  for (const auto &value : reductions)
    if (auto *row = value.getAsObject())
      sharedUnresolved |= !row->getBoolean("available").value_or(false) ||
                          row->getInteger("cross_wave_combine_steps").value_or(0) != 0;
  module.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    sharedUnresolved |= name == "tt.histogram" || name == "tt.dot";
    if (auto scan = dyn_cast<tt::ScanOp>(op)) {
      ScanLoweringHelper helper(scan);
      sharedUnresolved |= !helper.isSupported() || helper.getScratchSizeInBytes() != 0;
    }
    if (auto gather = dyn_cast<tt::GatherOp>(op))
      sharedUnresolved |= describeLayoutGatherWork(gather).route != LayoutGatherWork::Route::Wave;
    for (auto result : op->getResults())
      sharedUnresolved |= isa<ttg::MemDescType>(result.getType());
  });
  bool available = unknown.empty();
  llvm::json::Object shared;
  if (includeSharedAndAddressDetails)
    shared = sharedScenarios(module, operationIds, values, operations, live, exportLiveSets,
                             regionPricing);
  llvm::json::Object result{{"schema", "early-ssa-pressure-v1"},
      {"available", available}, {"unknown_values", std::move(unknown)},
      {"packed_peak_words_per_thread", int64_t(packedPeak)},
      {"unpacked_peak_words_per_thread", int64_t(unpackedPeak)},
      {"packed_peak_operation", int64_t(peakOperation)},
      {"footprints", std::move(footprints)}, {"live_points", std::move(points)},
      {"shared_footprint_complete", !sharedUnresolved}, {"shared_bytes", sharedUnresolved ?
          llvm::json::Value(nullptr) : llvm::json::Value(0)},
      {"shared_plan", std::move(shared)},
      {"is_hardware_register_count", false}, {"residency_calculated", false},
      {"interpretation", "early SSA pressure scenarios; constants retained; packing hypothetical; no backend temporaries"}};
  if (exportLiveSets && additionalEncoding) {
    llvm::json::Array sites;
    llvm::DenseMap<Block *, unsigned> blockIds;
    module.walk<WalkOrder::PreOrder>([&](Operation *op) {
      unsigned blockId = blockIds.try_emplace(op->getBlock(), blockIds.size()).first->second;
      llvm::json::Array reads, writes;
      for (Value input : op->getOperands())
        reads.push_back(valueIds.lookup(input));
      for (Value output : op->getResults())
        writes.push_back(valueIds.lookup(output));
      // A uniform/scalar ingredient may be reused by all vector packets.
      // Otherwise every ranked operand and result must keep ownership.
      RankedTensorType layout;
      bool sameOwnership = true;
      auto bindLayout = [&](Type type) {
        auto tensor = dyn_cast<RankedTensorType>(type);
        if (!tensor)
          return;
        if (!layout) {
          layout = tensor;
          return;
        }
        sameOwnership &= tensor.getShape() == layout.getShape() &&
                         tensor.getEncoding() == layout.getEncoding();
      };
      for (Type type : op->getOperandTypes())
        bindLayout(type);
      for (Type type : op->getResultTypes())
        bindLayout(type);
      const bool packetPointwise = sameOwnership && layout && op->getNumRegions() == 0 &&
                                   op->getNumResults() == 1 && op->hasTrait<OpTrait::Elementwise>() &&
                                   op->getName().getStringRef().starts_with("arith.");
      sites.push_back(llvm::json::Object{
          {"operation", int64_t(operationIds.lookup(op))}, {"name", op->getName().getStringRef().str()},
          {"block", int64_t(blockId)}, {"reads", std::move(reads)}, {"writes", std::move(writes)},
          {"pointwise_packets", packetPointwise}});
    });
    result["allocation_sites"] = std::move(sites);
    result["allocation_site_schema"] = "normal-ssa-allocation-sites-v1";
  }
  if (exportLiveSets && includeSharedAndAddressDetails)
    result["loop_buffer_address_scenarios"] = inspectLoopBufferAddresses(module, [&](tt::hcugpu::BufferLoadOp load) {
      auto vec = tt::HCU::getBufferMemoryVectorSize(load.getPtr(), load.getOffsets(), axes);
      if (auto mask = load.getMask())
        vec = std::min(vec, axes.getMaskAlignment(mask));
      return vec;
    }, operationIds);
  return result;
}

llvm::json::Object analyzeEarlyResources(
    mlir::ModuleOp module,
    const llvm::DenseMap<mlir::Operation *, unsigned> &operationIds,
    const llvm::DenseMap<mlir::Value, unsigned> &valueIds,
    const llvm::json::Array &communications, const llvm::json::Array &reductions,
    bool exportLiveSets, bool includeSharedAndAddressDetails) {
  return analyzeEarlyResourcesImpl(module, operationIds, valueIds, communications, reductions,
                                  exportLiveSets, includeSharedAndAddressDetails, nullptr);
}

// Canonical traversal agrees with analyzeEarlyLayout's graph IDs: an operation's
// result values precede the arguments from its nested regions. The opt-in
// query reuses the existing SSA liveness and ModuleAllocation implementation.
llvm::json::Object analyzeEarlyRegionResources(
    mlir::ModuleOp module, const llvm::json::Array &communications,
    const llvm::json::Array &reductions, bool exportLiveSets) {
  llvm::DenseMap<mlir::Operation *, unsigned> operationIds;
  llvm::DenseMap<mlir::Value, unsigned> valueIds;
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    operationIds.try_emplace(op, operationIds.size());
    auto add = [&](mlir::Value v) { valueIds.try_emplace(v, valueIds.size()); };
    for (auto value : op->getResults()) add(value);
    for (auto &region : op->getRegions()) for (auto &block : region)
      for (auto value : block.getArguments()) add(value);
  });
  return analyzeEarlyResourcesImpl(module, operationIds, valueIds, communications, reductions,
                                  exportLiveSets, true, nullptr, true);
}

llvm::json::Object analyzeEncodedRegisterResources(
    mlir::ModuleOp module, llvm::function_ref<bool(mlir::RankedTensorType)> additionalEncoding,
    bool exportLiveSets) {
  llvm::DenseMap<mlir::Operation *, unsigned> operations;
  llvm::DenseMap<mlir::Value, unsigned> values;
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    operations.try_emplace(op, operations.size());
    if (auto *block = op->getBlock())
      for (mlir::Value argument : block->getArguments())
        values.try_emplace(argument, values.size());
    for (mlir::Value result : op->getResults())
      values.try_emplace(result, values.size());
  });
  return analyzeEarlyResourcesImpl(module, operations, values, {}, {}, exportLiveSets, false, additionalEncoding);
}
}
