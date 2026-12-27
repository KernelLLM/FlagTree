// A logical program may own more independent output tiles than it can
// efficiently execute. Map those tiles onto an unused launch axis. The
// original program coordinates, contraction order and kernel ABI are fixed.
#include "HCULayout/LayoutPlanning.h"
#include "LayoutTileProjection.h"
#include "LayoutIterationTiles.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {
unsigned tilePower(unsigned n) { return n ? 1u << llvm::Log2_32(n) : 0; }

// Uniform offsets can contain arbitrary scalar arithmetic. Prove the
// coordinate differences modulo 2^32, including signed/unsigned extensions
// and wrapping integer arithmetic, without reasoning about absolute addresses.
using Strides = SmallVector<uint32_t, 2>;

class StoreStrides {
  DenseMap<Value, std::optional<Strides>> cache;
  const uint32_t modulus;

public:
  explicit StoreStrides(uint32_t modulus = 0) : modulus(modulus) {}

  std::optional<Strides> strides(Value v) {
    auto memo = cache.find(v);
    if (memo != cache.end())
      return memo->second;
    auto result = compute(v);
    cache.try_emplace(v, result);
    return result;
  }

private:
  std::optional<Strides> compute(Value v) {
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    Operation *op = v.getDefiningOp();
    if (!ty || !op || ty.getRank() > 2)
      return std::nullopt;
    auto element = ty.getElementType();
    if (!isa<tt::PointerType>(element) &&
        (!isa<IntegerType>(element) || element.getIntOrFloatBitWidth() < 32))
      return std::nullopt;
    if (isa<tt::SplatOp>(op))
      return Strides(ty.getRank(), 0);
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      if (isa<SplatElementsAttr>(c.getValue()))
        return Strides(ty.getRank(), 0);
    }
    if (isa<tt::MakeRangeOp>(op))
      return Strides{1};
    if (isa<tt::BroadcastOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op))
      return strides(op->getOperand(0));
    if (auto ext = dyn_cast<tt::ExpandDimsOp>(op)) {
      auto row = strides(ext.getSrc());
      if (row)
        row->insert(row->begin() + ext.getAxis(), 0);
      return row;
    }
    if (isa<tt::AddPtrOp, arith::AddIOp, arith::SubIOp>(op)) {
      auto left = strides(op->getOperand(0));
      auto right = strides(op->getOperand(1));
      if (left && right && left->size() == right->size()) {
        for (unsigned i = 0; i < left->size(); ++i)
          (*left)[i] += isa<arith::SubIOp>(op) ? -(*right)[i] : (*right)[i];
        return left;
      }
    }
    if (isa<arith::MulIOp>(op)) {
      for (unsigned i : {0u, 1u}) {
        auto c = op->getOperand(i).getDefiningOp<arith::ConstantOp>();
        if (!c || !isa<SplatElementsAttr>(c.getValue()))
          continue;
        uint32_t factor = cast<SplatElementsAttr>(c.getValue())
                              .getSplatValue<APInt>().zextOrTrunc(32).getZExtValue();
        // A row selector need not be affine. Multiplication by a whole
        // number of rows erases its contribution to every column residue.
        if (modulus && factor % modulus == 0)
          return Strides(ty.getRank(), 0);
        auto row = strides(op->getOperand(1 - i));
        if (!row)
          return std::nullopt;
        for (auto &step : *row)
          step *= factor;
        return row;
      }
    }
    return std::nullopt;
  }
};

// Every iteration must preserve the residue selecting a physical tile.
// A loop-dependent row offset multiplied by an entire row is harmless;
// moving that offset by one element can create a cross-workgroup race.
class LoopResidue {
  scf::ForOp loop;
  unsigned modulus;
  DenseMap<Value, bool> invariant;

  bool prove(Value v) {
    auto *op = v.getDefiningOp();
    if (!op)
      return false;
    if (isa<tt::MakeRangeOp, arith::ConstantOp>(op))
      return true;
    auto type = getElementTypeOrSelf(v.getType());
    if (!isa<tt::PointerType>(type) &&
        (!isa<IntegerType>(type) || type.getIntOrFloatBitWidth() < 32))
      return false;
    if (isa<arith::MulIOp>(op)) {
      for (auto arg : op->getOperands()) {
        auto c = arg.getDefiningOp<arith::ConstantOp>();
        if (!c)
          continue;
        APInt factor;
        if (auto a = dyn_cast<IntegerAttr>(c.getValue()))
          factor = a.getValue();
        else if (auto a = dyn_cast<SplatElementsAttr>(c.getValue()))
          factor = a.getSplatValue<APInt>();
        else
          continue;
        if (factor.zextOrTrunc(32).getZExtValue() % modulus == 0)
          return true;
      }
    } else if (!isa<tt::AddPtrOp, tt::SplatOp, tt::BroadcastOp,
                    tt::ExpandDimsOp, tt::TransOp, arith::AddIOp,
                    arith::SubIOp, arith::ExtSIOp, arith::ExtUIOp,
                    arith::TruncIOp>(op)) {
      return false;
    }
    return llvm::all_of(op->getOperands(), [&](Value arg) { return stable(arg); });
  }

public:
  LoopResidue(scf::ForOp loop, unsigned modulus) : loop(loop), modulus(modulus) {}

  bool stable(Value value) {
    if (loop.isDefinedOutsideOfLoop(value))
      return true;
    if (auto it = invariant.find(value); it != invariant.end())
      return it->second;
    bool result = prove(value);
    invariant.try_emplace(value, result);
    return result;
  }
};

// Difference between two addresses in element units modulo 2^32. Peel
// identical coordinate expressions and constant field displacements only.
// An unproved common base or non-constant displacement rejects the group.
static std::optional<uint32_t> fieldOffset(Value a, Value b) {
  if (a == b)
    return 0;
  if (a.getType() != b.getType())
    return std::nullopt;
  auto offset = [](Value v) -> std::optional<uint32_t> {
    auto constant = v.getDefiningOp<arith::ConstantOp>();
    if (!constant)
      return std::nullopt;
    if (auto n = dyn_cast<IntegerAttr>(constant.getValue()))
      return n.getValue().zextOrTrunc(32).getZExtValue();
    if (auto n = dyn_cast<SplatElementsAttr>(constant.getValue()))
      if (isa<IntegerType>(n.getElementType()))
        return n.getSplatValue<APInt>().zextOrTrunc(32).getZExtValue();
    return std::nullopt;
  };
  auto type = getElementTypeOrSelf(a.getType());
  if (auto integer = dyn_cast<IntegerType>(type)) {
    if (integer.getWidth() < 32)
      return std::nullopt;
    if (auto x = offset(a))
      if (auto y = offset(b))
        return *x - *y;
  } else if (!isa<tt::PointerType>(type)) {
    return std::nullopt;
  }
  Operation *x = a.getDefiningOp(), *y = b.getDefiningOp();
  for (unsigned side : {0u, 1u}) {
    Operation *op = side ? y : x;
    if (!isa_and_nonnull<tt::AddPtrOp, arith::AddIOp>(op))
      continue;
    if (auto c = offset(op->getOperand(1))) {
      auto rest = side ? fieldOffset(a, op->getOperand(0))
                       : fieldOffset(op->getOperand(0), b);
      if (!rest)
        return std::nullopt;
      return side ? *rest - *c : *rest + *c;
    }
  }
  if (!x || !y || x->getName() != y->getName())
    return std::nullopt;
  if (isa<tt::ExpandDimsOp>(x) &&
      cast<tt::ExpandDimsOp>(x).getAxis() != cast<tt::ExpandDimsOp>(y).getAxis())
    return std::nullopt;
  if (isa<tt::SplatOp, tt::BroadcastOp, tt::ExpandDimsOp>(x))
    return fieldOffset(x->getOperand(0), y->getOperand(0));
  if (isa<tt::AddPtrOp, arith::AddIOp>(x)) {
    for (unsigned side : {0u, 1u})
      if (x->getOperand(1 - side) == y->getOperand(1 - side))
        return fieldOffset(x->getOperand(side), y->getOperand(side));
  }
  return std::nullopt;
}

// Multiple fields may share one backing allocation. Require every pair
// of fields on it to fit in the same row, with a disjoint column interval.
// Row displacement cannot wrap even when the original index is signed.
static bool separateFields(ArrayRef<tt::StoreOp> stores, unsigned axis) {
  for (auto [i, first] : llvm::enumerate(stores)) {
    tt::StoreOp write = first;
    Value a = write.getPtr();
    auto type = dyn_cast<RankedTensorType>(a.getType());
    if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
        type.getNumElements() < 1 || type.getNumElements() > UINT32_MAX)
      return false;
    StoreStrides proof;
    auto strides = proof.strides(a);
    if (!strides || strides->size() != 2 || !(*strides)[axis])
      return false;
    uint64_t pitch = (*strides)[axis];
    uint64_t span = uint64_t((*strides)[1 - axis]) * (type.getDimSize(1 - axis) - 1);
    if (pitch * type.getDimSize(axis) > (uint64_t(1) << 32) || span >= pitch)
      return false;
    for (auto second : stores.drop_front(i + 1)) {
      Value b = second.getPtr();
      if (ttg::globalPointerArgument(a) != ttg::globalPointerArgument(b))
        continue;
      auto delta = fieldOffset(a, b);
      if (!delta || proof.strides(b) != strides)
        return false;
      uint64_t distance = std::min(*delta, -*delta);
      if (distance <= span || distance + span >= pitch)
        return false;
    }
  }
  return true;
}

bool separatesTiles(tt::StoreOp store, unsigned axis, unsigned extent) {
  auto ty = dyn_cast<RankedTensorType>(store.getPtr().getType());
  if (!ty || ty.getRank() < 1 || ty.getRank() > 2 ||
      axis >= unsigned(ty.getRank()) || ty.getDimSize(axis) != extent)
    return false;
  auto shape = ty.getShape();
  if (ty.getRank() == 1) {
    if (isa<scf::ForOp>(store->getParentOp()))
      return false;
    auto stride = StoreStrides().strides(store.getPtr());
    if (!stride || stride->size() != 1)
      return false;
    uint32_t step = stride->front();
    // A nonzero step repeats after 2^32 / gcd(step, 2^32) elements.
    return step && uint64_t(step & -step) * extent <= (uint64_t(1) << 32);
  }
  auto row = StoreStrides().strides(store.getPtr());
  auto loop = dyn_cast<scf::ForOp>(store->getParentOp());
  if (!row && llvm::isPowerOf2_32(extent)) {
    // Only the split axis crosses CTA boundaries. Preserve the complete
    // set of accesses at each column within the same workgroup. Distinct
    // columns cannot alias if their residues are an odd-stride permutation.
    auto residue = StoreStrides(extent).strides(store.getPtr());
    return residue && residue->size() == 2 && ((*residue)[axis] & 1) &&
           (*residue)[1 - axis] % extent == 0 &&
           (!loop || LoopResidue(loop, extent).stable(store.getPtr()));
  }
  if (!row || row->size() != shape.size())
    return false;
  if (loop) {
    // For a power-of-two extent an odd stride gives each column its own
    // residue. Other coordinates and loop progress must retain it.
    if (!llvm::isPowerOf2_32(extent) || !((*row)[axis] & 1) ||
        (*row)[1 - axis] % extent || !LoopResidue(loop, extent).stable(store.getPtr()))
      return false;
  }
  // A mixed-radix address is injective if each next stride exceeds the
  // entire lower-axis span and the sum cannot span one modulus.
  SmallVector<std::pair<uint64_t, uint64_t>> axes;
  for (unsigned dim : {0u, 1u}) {
    // A padded matrix can be wider than its row stride. Only the proved
    // active prefix contributes to the address span. Keep the real mask
    // on the projected store, even when the prefix ends inside a tile.
    int64_t active = ttg::activeTilePrefix(store.getMask(), dim, shape[dim]);
    uint32_t step = (*row)[dim];
    if (active > 1)
      axes.emplace_back(std::min(step, -step), active - 1);
  }
  llvm::sort(axes);
  uint64_t span = 0;
  for (auto [step, n] : axes) {
    if (step <= span || n > (UINT32_MAX - span) / step)
      return false;
    span += step * n;
  }
  return true;
}

// Early returns are safe when the original control flow is acyclic and
// carries no block arguments. The projected tensor use closure separately
// rejects changes to the predicates. A physical tile offset defined in
// the entry block then dominates all adjusted coordinates.
bool forwardControl(tt::FuncOp fn) {
  if (fn.getBody().empty())
    return false;
  DenseSet<Block *> seen, reachable;
  auto *entry = &fn.getBody().front();
  reachable.insert(entry);
  for (auto &block : fn.getBody()) {
    if (!reachable.contains(&block) || (&block != entry && block.getNumArguments()) ||
        !isa<tt::ReturnOp, cf::BranchOp, cf::CondBranchOp>(block.getTerminator()))
      return false;
    seen.insert(&block);
    for (auto *successor : block.getSuccessors()) {
      if (seen.contains(successor))
        return false;
      reachable.insert(successor);
    }
  }
  return true;
}

// Replication of loads is harmless only for read-only storage. Every
// independent output needs separate storage, or an extra proof that
// shared fields stay in separate tiles. Recheck allocations at launch.
struct Accesses {
  SmallVector<tt::StoreOp> writes;
  llvm::SetVector<unsigned> inputs, outputs;

  bool repeatedOutput = false;

  bool collect(tt::FuncOp fn, unsigned gridAxis, ArrayRef<unsigned> disjoint) {
    auto proof = fn.walk([&](Operation *op) {
      if (auto id = dyn_cast<tt::GetProgramIdOp>(op))
        return id.getAxisAsInt() != gridAxis ? WalkResult::advance()
                                             : WalkResult::interrupt();
      if (auto size = dyn_cast<tt::GetNumProgramsOp>(op))
        return size.getAxisAsInt() != gridAxis ? WalkResult::advance()
                                               : WalkResult::interrupt();
      if (auto store = dyn_cast<tt::StoreOp>(op)) {
        auto base = ttg::globalPointerArgument(store.getPtr());
        Operation *parent = store->getParentOp();
        if (isa<scf::ForOp>(parent))
          parent = parent->getParentOp();
        if (parent != fn.getOperation() || !base || !store.getBoundaryCheck().empty() ||
            !llvm::is_contained(disjoint, *base))
          return WalkResult::interrupt();
        if (!outputs.insert(*base))
          repeatedOutput = true;
        writes.push_back(store);
      } else if (auto load = dyn_cast<tt::LoadOp>(op)) {
        auto base = ttg::globalPointerArgument(load.getPtr());
        if (!base || load.getIsVolatile() || !load.getBoundaryCheck().empty())
          return WalkResult::interrupt();
        inputs.insert(*base);
      } else if (!isa<tt::FuncOp, tt::ReturnOp, scf::ForOp, scf::IfOp, scf::YieldOp>(op) &&
                 (!isMemoryEffectFree(op) || isa<tt::ElementwiseInlineAsmOp>(op))) {
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    return !proof.wasInterrupted() && !writes.empty() && !inputs.empty() &&
           llvm::none_of(outputs, [&](unsigned id) { return inputs.contains(id); });
  }
};
} // namespace

llvm::Expected<std::string> ttg::partitionHcuCta(
    ModuleOp module, unsigned gridAxis, unsigned maxTiles,
    unsigned instructionSize, ArrayRef<unsigned> disjoint, unsigned waves, bool apply) {
  if (gridAxis > 2 || maxTiles < 2 || maxTiles > 8 || disjoint.empty() ||
      !waves || waves > 4 || !llvm::isPowerOf2_32(waves))
    return std::string("{}");
  tt::FuncOp kernel;
  for (auto fn : module.getOps<tt::FuncOp>()) {
    if (kernel || !tt::isKernel(fn) || !forwardControl(fn))
      return std::string("{}");
    kernel = fn;
  }
  Accesses memory;
  if (!kernel || !memory.collect(kernel, gridAxis, disjoint) || memory.repeatedOutput)
    return std::string("{}");
  auto ty = dyn_cast<RankedTensorType>(memory.writes.front().getPtr().getType());
  if (!ty || ty.getRank() != 2 || ty.getNumElements() > UINT32_MAX)
    return std::string("{}");
  unsigned first = ty.getDimSize(0) > ty.getDimSize(1) ? 0 : 1;
  unsigned minimum = std::max(16u, instructionSize);
  for (unsigned axis : {first, 1u - first}) {
    unsigned extent = ty.getDimSize(axis);
    unsigned factor = tilePower(std::min(maxTiles, extent / minimum));
    if (factor < 2 || extent % factor)
      continue;
    ttg::LayoutTileProjection projection(extent);
    if (!llvm::all_of(memory.writes, [&](tt::StoreOp write) {
          return separatesTiles(write, axis, extent) &&
                 projection.addStore(write, axis);
        }) || !projection.closed())
      continue;
    // Couple the number of CTAs and the number of waves. Each wave
    // owns at least one matrix fragment. Doubling the wave count can
    // then keep more of the operand reuse inside a workgroup instead.
    unsigned fragments = projection.matrixArea() / minimum / minimum;
    while (factor > 1 && fragments / factor < waves)
      factor /= 2;
    // If the launch or the axis prevents further splitting, one wave
    // can own a pair of adjacent fragments. Compare that register-only
    // boundary to two waves exchanging the common operand through LDS.
    bool paired = waves == 1 && fragments == 2 * factor;
    if (factor < 2 || (!paired && tilePower(std::min(4u, fragments / factor)) != waves))
      continue;
    llvm::json::Array inputs, outputs;
    for (unsigned n : memory.inputs)
      inputs.push_back(n);
    for (unsigned n : memory.outputs)
      outputs.push_back(n);
    llvm::json::Object plan{{"grid_axis", gridAxis}, {"tiles", factor}, {"waves", waves},
                            {"output_axis", axis}, {"extent", extent},
                            {"read_arguments", std::move(inputs)}, {"write_arguments", std::move(outputs)}};
    if (apply) {
      projection.materialize(kernel, extent / factor, gridAxis);
      if (failed(verify(module)))
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "Invalid projected CTA program");
    }
    return llvm::formatv("{0}", llvm::json::Value(std::move(plan))).str();
  }
  return std::string("{}");
}

// A rank-one reduction result and a rank-two pointwise store can both
// expose independent rows. An uncarried loop can instead expose iterations.
// All three keep each individual contraction and reduction intact.
llvm::Expected<std::string> ttg::partitionHcuWork(
    ModuleOp module, unsigned gridAxis, unsigned factor,
    ArrayRef<unsigned> disjoint, unsigned waves, bool apply) {
  if (gridAxis > 2 || factor < 2 || factor > 8 || !llvm::isPowerOf2_32(factor) ||
      disjoint.empty() || !waves || !llvm::isPowerOf2_32(waves))
    return std::string("{}");
  auto functions = module.getOps<tt::FuncOp>();
  if (!llvm::hasSingleElement(functions))
    return std::string("{}");
  auto fn = *functions.begin();
  Accesses memory;
  if (!tt::isKernel(fn) || !forwardControl(fn) ||
      !memory.collect(fn, gridAxis, disjoint))
    return std::string("{}");
  auto finish = [&](StringRef kind, unsigned axis, unsigned extent)
      -> llvm::Expected<std::string> {
    if (apply && failed(verify(module)))
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "Invalid distributed work tile");
    llvm::json::Array reads, writes;
    for (unsigned arg : memory.inputs)
      reads.push_back(arg);
    for (unsigned arg : memory.outputs)
      writes.push_back(arg);
    llvm::json::Object plan{{"grid_axis", gridAxis}, {"tiles", factor},
                            {"waves", waves}, {"kind", kind},
                            {"output_axis", axis}, {"extent", extent},
                            {"read_arguments", std::move(reads)},
                            {"write_arguments", std::move(writes)}};
    return llvm::formatv("{0}", llvm::json::Value(std::move(plan))).str();
  };

  auto type = dyn_cast<RankedTensorType>(memory.writes.front().getPtr().getType());
  if (!type || type.getRank() < 1 || type.getRank() > 2 ||
      type.getNumElements() > UINT32_MAX)
    return std::string("{}");

  if (auto loop = dyn_cast<scf::ForOp>(memory.writes.front()->getParentOp())) {
    ttg::IterationTiles tiles;
    if (type.getNumElements() >= int64_t(waves) * 64 && tiles.canSplit(memory.writes, factor)) {
      if (apply)
        tiles.split(gridAxis, factor);
      return finish("iterations", 0, 0);
    }
    return std::string("{}");
  }
  // Prefer preserving the contiguous axis. Splitting an output must also
  // split a non-broadcast input and leave useful work for every wave.
  for (unsigned axis = 0; axis < unsigned(type.getRank()); ++axis) {
    unsigned extent = type.getDimSize(axis);
    if (!extent || extent % factor ||
        (memory.repeatedOutput && !separateFields(memory.writes, axis)))
      continue;
    ttg::LayoutTileProjection projection(extent, /*allowExternal=*/true);
    if (!llvm::all_of(memory.writes, [&](tt::StoreOp store) {
          return separatesTiles(store, axis, extent) && projection.addStore(store, axis);
        }) || !projection.closed() || projection.matrixArea())
      continue;
    int64_t payload = 0;
    projection.visitReads([&](tt::LoadOp load, unsigned dim) {
      auto shape = cast<RankedTensorType>(load.getResult().getType());
      payload = std::max(payload, shape.getNumElements());
    });
    if (payload / factor < int64_t(waves) * 64)
      continue;
    if (apply)
      projection.materialize(fn, extent / factor, gridAxis);
    return finish("rows", axis, extent);
  }
  return std::string("{}");
}
