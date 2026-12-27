#include "TritonHCUGPUToLLVM/TargetUtils.h"
#include "TritonHCUGPUTransforms/Passes.h"
#include "hcu/lib/TritonHCUGPUToLLVM/AsyncUtility.h"
#include "hcu/lib/TritonHCUGPUToLLVM/Utility.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "third_party/hcu/include/Analysis/AxisInfoExt.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "HCULayout/LayoutPlanning.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace ttg = mlir::triton::gpu;
namespace mlir::triton::HCU {
static bool checkFrozenAsyncCopies(ModuleOp module) {
  using BufferCopy = triton::hcugpu::BufferLoadToLocalOp;
  using AsyncCopy = triton::gpu::AsyncCopyGlobalToLocalOp;
  SmallVector<Operation *> copies;
  module.walk([&](Operation *op) {
    if (isa<BufferCopy, AsyncCopy>(op))
      copies.push_back(op);
  });
  if (copies.empty())
    return true;

  TargetInfo target("gfx936");
  ModuleAxisInfoAnalysis axis(module);
  IRRewriter rewriter(module.getContext());
  // Use precisely the vectorization inputs consumed by LoadStoreOpToLLVM,
  // including the final mask, explicit hint and padded interval.
  auto legal = [&](RankedTensorType source, ttg::MemDescType dest, Value mask,
                   unsigned vec, unsigned hint) {
    if (mask)
      vec = std::min<unsigned>(vec, axis.getMaskAlignment(mask));
    vec = std::max(vec, hint);
    auto encoding = dest.getEncoding();
    auto padded = dyn_cast<ttg::PaddedSharedEncodingAttr>(encoding);
    if (padded)
      vec = std::min<unsigned>(vec, padded.getMinInterval());
    if (!target.supportsDirectToLdsLoadBitWidth(vec * dest.getElementTypeBitWidth()))
      return false;
    auto shared = padded ? padded.getLinearComponent() : ttg::toLinearLayout(dest);
    auto map = ttg::toLinearLayout(source).invertAndCompose(shared);
    auto swizzle = dyn_cast<ttg::SwizzledSharedEncodingAttr>(encoding);
    if (swizzle && swizzle.getMaxPhase() != 1)
      return LLVM::HCU::doesSwizzleInsideWarp(rewriter, map, 64);
    return LLVM::HCU::canCoalesceWriteIntoSharedMemory(rewriter, map, 64, vec);
  };
  for (Operation *op : copies) {
    if (auto copy = dyn_cast<AsyncCopy>(op)) {
      if (!legal(cast<RankedTensorType>(copy.getSrc().getType()),
                 copy.getResult().getType(), copy.getMask(),
                 LLVM::HCU::getVectorSize(copy.getSrc(), axis), copy.getContiguity()))
        return false;
    } else {
      auto buffer = cast<BufferCopy>(op);
      Value ptr = buffer.getPtr(), offsets = buffer.getOffsets();
      if (!axis.getAxisInfo(ptr))
        return false;
      auto source = cast<RankedTensorType>(LLVM::HCU::getPointerTypeWithShape(ptr, offsets));
      if (!legal(source, buffer.getDest().getType(), buffer.getMask(),
                 LLVM::HCU::getVectorSize(ptr, offsets, axis), buffer.getContiguity()))
        return false;
    }
  }
  return true;
}

} // namespace mlir::triton::HCU

namespace mlir::triton::gpu {
// Keep typed constraints in the private IR so cloning carries them to every
// unrolled instance. The key is structural, never an operation serial number.
// In particular this does not pin SSA names or inhibit CSE of identical plans.
static ArrayAttr frozenSignature(Operation *op, ArrayAttr expected = {}) {
  SmallVector<Attribute> attrs;
  auto *ctx = op->getContext();
  attrs.push_back(StringAttr::get(ctx, op->getName().getStringRef()));
  // Software pipelining can append new state. Freeze the original field
  // count as well as its indexed types. Never match a moved or lost field by
  // searching for the same type elsewhere in the expanded signature.
  bool loop = isa<scf::ForOp>(op);
  bool yield = isa<scf::YieldOp>(op) && isa<scf::ForOp>(op->getParentOp());
  bool load = isa<LoadOp>(op);
  unsigned fields = loop ? op->getNumResults() : op->getNumOperands();
  if (loop || yield || load) {
    if (expected) {
      if (expected.size() < 2)
        return {};
      auto arity = dyn_cast<IntegerAttr>(expected[1]);
      if (!arity || arity.getInt() < 0 || arity.getInt() > fields)
        return {};
      if (load && fields != arity.getInt()) {
        // Predicate insertion may add an i1 mask to an unmasked load.
        auto read = cast<LoadOp>(op);
        auto result = dyn_cast<RankedTensorType>(read.getType());
        auto mask = read.getMask() ? dyn_cast<RankedTensorType>(read.getMask().getType())
                                   : RankedTensorType{};
        if (arity.getInt() != 1 || fields != 2 || !result || !mask ||
            !mask.getElementType().isInteger(1) || mask.getShape() != result.getShape() ||
            mask.getEncoding() != result.getEncoding())
          return {};
      }
      fields = arity.getInt();
    }
    attrs.push_back(IntegerAttr::get(IntegerType::get(ctx, 32), fields));
  }
  auto append = [&](TypeRange types, unsigned limit) {
    for (auto [index, type] : llvm::enumerate(types)) {
      if (index >= limit)
        break;
      if (!isa<RankedTensorType>(type))
        continue;
      attrs.push_back(IntegerAttr::get(IntegerType::get(ctx, 32), index));
      attrs.push_back(TypeAttr::get(type));
    }
    attrs.push_back(UnitAttr::get(ctx));
  };
  append(op->getOperandTypes(), loop ? 3 + fields : fields);
  append(op->getResultTypes(), loop ? fields : op->getNumResults());
  for (Region &region : op->getRegions())
    for (Block &block : region)
      append(block.getArgumentTypes(), loop ? 1 + fields : block.getNumArguments());
  return ArrayAttr::get(ctx, attrs);
}

void freezeHcuLayoutPorts(Operation *op) {
  op->setAttr("hcu.layout.frozen", frozenSignature(op));
}

llvm::Error checkFrozenHcuLayoutPorts(Operation *root) {
  Operation *mismatch = nullptr;
  root->walk([&](Operation *op) -> WalkResult {
    auto signature = op->getAttrOfType<ArrayAttr>("hcu.layout.frozen");
    // A replacement instruction, e.g. buffer_load, uses different operand
    // indices. Its logical roles are checked by the origin-based audit.
    if (signature && !signature.empty() &&
        signature[0] == op->getName().getIdentifier() &&
        signature != frozenSignature(op, signature)) {
      mismatch = op;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (mismatch)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
        "Frozen layout changed at %s", mismatch->getName().getStringRef().str().c_str());
  return llvm::Error::success();
}

llvm::Error checkHcuLayoutConfig(Operation *op, ArrayRef<Attribute> operands,
                               ArrayRef<Attribute> results) {
  // A pure dead operation (including one inside a dead region) never reaches
  // its LLVM pattern. Do not reject a compilable plan for such an interface.
  for (Operation *owner = op; owner && !isa<FuncOp, ModuleOp>(owner);
       owner = owner->getParentOp())
    if (isOpTriviallyDead(owner)) return llvm::Error::success();
  auto unsupported = [&](StringRef reason) {
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
        "HCU layout capability: %s: %s", op->getName().getStringRef().str().c_str(),
        reason.str().c_str());
  };
  // MLS reads dispatch to a dedicated instruction. Keep the already
  // specialized result and allow another encoding on an external use.
  if (auto read = dyn_cast<LocalLoadOp>(op)) {
    if (isa<HCUMlsSharedEncodingAttr>(read.getSrc().getType().getEncoding())) {
      auto encoding = read.getType().getEncoding();
      auto dot = dyn_cast_or_null<DotOperandEncodingAttr>(encoding);
      if (!dot || !isa<AMDMfmaEncodingAttr>(dot.getParent()) ||
          results.size() != 1 || results.front() != encoding)
        return unsupported("MLS local_load requires its specialized MFMA dot operand");
    }
  }
  // Analysis/Utility.cpp: ScanLoweringHelper::isSupported tests the nominal
  // encoding, not its LinearLayout. All Blocked geometries remain admissible.
  if (isa<ScanOp>(op)) {
    for (Attribute encoding : operands)
      if (encoding && !isa<BlockedEncodingAttr>(encoding))
        return unsupported("scan requires Blocked encoding at the operation boundary");
    for (Attribute encoding : results)
      if (encoding && !isa<BlockedEncodingAttr>(encoding))
        return unsupported("scan requires Blocked encoding at the operation boundary");
  }
  if (auto reduce = dyn_cast<ReduceOp>(op)) {
    for (Attribute encoding : operands)
      if (encoding && getCTASplitNum(encoding)[reduce.getAxis()] != 1)
        return unsupported("cross-CTA reduction is not supported");
    // Result Slice/parent/axis are already enforced by ReduceOp type inference
    // and the IR verifier; they are not another backend capability restriction.
  }
  // TritonHCUGPUToLLVM/DotOpToLLVM.cpp dispatches on the result encoding.
  // Instruction geometry, operand identity/kWidth and dtype stay with the
  // existing dot verifier and the fixed instruction family in inference.
  if (isa<DotOp, DotScaledOp>(op) && !results.empty()) {
    Attribute encoding = results.front();
    bool matrix = isa_and_nonnull<AMDMfmaEncodingAttr, AMDWmmaEncodingAttr>(encoding);
    if (!matrix && !(isa<DotOp>(op) && isa_and_nonnull<BlockedEncodingAttr>(encoding)))
      return unsupported("dot result has no HCU instruction lowering");
  }
  // The array-constant LLVM pattern requires all literals per thread, but
  // folding/DCE can remove that operation first. Applying its local packing
  // requirement here would reject valid kernels; leave it to the real pattern.
  return llvm::Error::success();
}

llvm::Error checkHcuLayoutCapabilities(ModuleOp module) {
  llvm::Error result = llvm::Error::success();
  module.walk([&](Operation *op) -> WalkResult {
    SmallVector<Attribute> inputs, outputs;
    auto append = [](TypeRange types, SmallVectorImpl<Attribute> &encodings) {
      for (Type type : types) {
        auto tensor = dyn_cast<RankedTensorType>(type);
        encodings.push_back(tensor ? tensor.getEncoding() : Attribute{});
      }
    };
    append(op->getOperandTypes(), inputs);
    append(op->getResultTypes(), outputs);
    if (auto error = checkHcuLayoutConfig(op, inputs, outputs)) {
      result = llvm::joinErrors(std::move(result), std::move(error));
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return result;
}


// A divergent store can let the backend sink an MMAC past the EXEC
// update. Register-only conversions do not force a cross-lane exchange.
// Inspect the scheduled IR, including zero-trip and loop-carried paths.
static bool mayPredicateMatrix(StoreOp store) {
  auto mask = store.getMask();
  if (!mask || mask.getDefiningOp<SplatOp>())
    return false;
  if (auto literal = mask.getDefiningOp<arith::ConstantOp>())
    if (isa<SplatElementsAttr>(literal.getValue()))
      return false;

  DenseSet<Value> seen;
  SmallVector<Value> work{store.getValue()};
  auto visitCarry = [&](scf::ForOp loop, unsigned field) {
    work.push_back(loop.getInitArgs()[field]);
    work.push_back(loop.getBody()->getTerminator()->getOperand(field));
  };
  while (!work.empty()) {
    Value value = work.pop_back_val();
    auto ty = dyn_cast<RankedTensorType>(value.getType());
    if (!ty || !seen.insert(value).second)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()))
        if (arg.getArgNumber())
          visitCarry(loop, arg.getArgNumber() - 1);
      continue;
    }
    Operation *def = value.getDefiningOp();
    unsigned field = cast<OpResult>(value).getResultNumber();
    if (isa<DotOp, DotScaledOp>(def) && isa_and_nonnull<AMDMfmaEncodingAttr>(ty.getEncoding()))
      return true;
    if (auto loop = dyn_cast<scf::ForOp>(def)) {
      visitCarry(loop, field);
    } else if (auto branch = dyn_cast<scf::IfOp>(def)) {
      work.push_back(branch.thenYield()->getOperand(field));
      work.push_back(branch.elseYield()->getOperand(field));
    } else if (auto cvt = dyn_cast<ConvertLayoutOp>(def)) {
      if (cvtReordersRegisters(cvt.getSrc().getType(), ty))
        work.push_back(cvt.getSrc());
    } else if (def->hasTrait<OpTrait::Elementwise>() ||
               isa<FpToFpOp, BitcastOp, ReshapeOp, TransOp, ExpandDimsOp>(def)) {
      llvm::append_range(work, def->getOperands());
    }
  }
  return false;
}

llvm::Error finishHcuLayoutCandidate(ModuleOp module) {
  auto reject = [](const char *message) {
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "%s", message);
  };
  if (!module->hasAttr("hcu.layout.candidate"))
    return reject("Missing materialized layout contract");
  if (auto error = checkFrozenHcuLayoutPorts(module))
    return error;
  if (auto error = checkHcuLayoutCapabilities(module))
    return error;
  if (!HCU::checkFrozenAsyncCopies(module))
    return reject("Unsupported direct-to-LDS transfer");
  bool waits = false;
  auto status = module.walk([&](Operation *op) {
    waits |= op->getName().getStringRef().contains("async_wait");
    if (auto store = dyn_cast<StoreOp>(op))
      if (mayPredicateMatrix(store))
        return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (status.wasInterrupted())
    return reject("Divergent write-back may predicate a wave-cooperative MMAC");
  if (waits) {
    OwningOpRef<ModuleOp> probe(cast<ModuleOp>(module->clone()));
    auto before = hcuLayoutModuleFingerprint(*probe);
    PassManager pm(module.getContext());
    pm.addPass(createTritonHCUGPUUpdateAsyncWaitCount({std::string("gfx936")}));
    if (failed(pm.run(*probe)) || hcuLayoutModuleFingerprint(*probe) != before)
      return reject("Layout changed the async wait contract");
  }
  module.walk([](Operation *op) {
    for (StringRef name : {"hcu.layout.frozen", "hcu.layout.candidate",
                           "hcu.layout.original_mma", "hcu.layout.hoisted",
                           "hcu.layout.packing_fields", "hcu.layout.packing_half_field"})
      op->removeAttr(name);
  });
  if (failed(verify(module)))
    return reject("Invalid final HCU candidate");
  return llvm::Error::success();
}
} // namespace mlir::triton::gpu
