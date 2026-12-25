// SSA adaptation derived from TritonGPU RemoveLayoutConversions (MIT).
// Every encoding here comes from the complete, snapshot-bound assignment.
#include "LayoutPlanningSnapshot.h"
#include "HCULayout/LayoutPlanning.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/JSON.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/Support/Error.h"
#include <functional>
#include <memory>
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Analysis/Utility.h"
#ifdef __TLE__
#include "triton/Dialect/Triton/IR/Dialect.h"
#endif
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include <deque>

namespace mlir::triton::gpu {

namespace {
class LayoutMaterializer {
public:
  explicit LayoutMaterializer(FuncOp func) : funcOp(func) {}
  void rewrite();
  // Rewrite the IR for a region.
  void rewriteRegion(Region &R);
  // Rewrite an op based on the layout picked by the analysis.
  Operation *rewriteOp(Operation *op);
  // Rewrite a for op based on the layout picked by the analysis.
  Operation *rewriteForOp(scf::ForOp forOp);
  Operation *rewriteWhileOp(scf::WhileOp whileOp);
  Operation *rewriteIfOp(scf::IfOp ifOp);
  void rewriteYieldOp(scf::YieldOp yieldOp);
  void rewriteConditionOp(scf::ConditionOp conditionOp);
  void rewriteReduceToScalar(Operation *reduceOp);
  void rewriteAssertOp(AssertOp assertOp);
  // Map the original value to the rewritten one.
  void map(Value old, Value newV);
  // Return the mapped value in the given encoding. This will insert a convert
  // if the encoding is different than the encoding decided at resolve time.
  Value getValueAs(Value value, Attribute encoding);
  Value rematerializeIndexAs(Value value, Attribute encoding);
  // Return the original value mapped to the new desired encoding.
  Value getRewrittenValue(Value value);
  void useCompletePlan(
      const DenseMap<Value, Attribute> &values,
      const DenseMap<Operation *, SmallVector<Attribute>> &operands) {
    plannedOperands = operands;
    for (const auto &entry : values)
      layouts[entry.first] = entry.second;
  }

  // Check the original port assignment on the actual replacement, before
  // erasing the old operation. Rewriter pointers never escape this clone.
  bool planMatched() const { return matched; }

private:
  bool matched = true;
  void checkReplacement(Operation *old, Operation *actual) {
    auto it = plannedOperands.find(old);
    if (it == plannedOperands.end())
      return;
    if (it->second.size() != actual->getNumOperands() ||
        old->getNumResults() != actual->getNumResults()) {
      matched = false;
      return;
    }
    auto check = [&](Type type, Attribute expected) {
      auto tensor = dyn_cast<RankedTensorType>(type);
      if (expected && (!tensor || tensor.getEncoding() != expected))
        matched = false;
    };
    for (auto [type, requested] : llvm::zip(actual->getOperandTypes(), it->second))
      check(type, requested);
    for (auto [value, type] : llvm::zip(old->getResults(), actual->getResultTypes())) {
      auto layout = layouts.find(value);
      if (layout != layouts.end())
        check(type, layout->second);
    }
    // SCF argument types are tied to init/yield and condition/result by
    // complete-plan validation and the verifier. Record the actual boundary
    // without distinct IDs, so CSE can still merge equal commitments.
    freezeHcuLayoutPorts(actual);
  }
  unsigned indexRematDepth = 0;
  DenseMap<std::pair<Value, Attribute>, Value> indexMaterializations;
  DenseMap<Operation *, SmallVector<Attribute>> plannedOperands;
  // map from value to layout information.
  DenseMap<Value, Attribute> layouts;
  // map of the values rewrite based on their encoding.
  DenseMap<std::pair<Value, Attribute>, Value> rewriteMapping;
  SetVector<Operation *> opToDelete;
  FuncOp funcOp;
};
void LayoutMaterializer::rewrite() { rewriteRegion(funcOp->getRegion(0)); }

bool reduceToScalar(Operation *op) {
  // For reductions returning a scalar we can change the src encoding without
  // affecting the output.
  return isa<ReduceOp>(op) && !isa<RankedTensorType>(op->getResultTypes()[0]);
}

void LayoutMaterializer::rewriteRegion(Region &region) {
  std::deque<Region *> queue = {&region};
  while (!queue.empty()) {
    Region *currentRegion = queue.front();
    queue.pop_front();
    for (Operation &op : currentRegion->getOps()) {
      auto plannedInput = plannedOperands.find(&op);
      // Store has no result, so a result-only rewrite trigger misses it.
      if (plannedInput != plannedOperands.end() &&
          (isa<StoreOp, LocalStoreOp, triton::hcugpu::BufferStoreOp>(&op) ||
           isa<triton::DescriptorStoreLikeOpInterface>(&op))) {
        for (OpOperand &operand : op.getOpOperands()) {
          Attribute desired = plannedInput->second[operand.getOperandNumber()];
          if (desired)
            operand.set(getValueAs(operand.get(), desired));
        }
        checkReplacement(&op, &op);
        continue;
      }
      Operation *actual = &op;
      bool needRewrite = false;
      if (plannedInput != plannedOperands.end() &&
          !reduceToScalar(&op) &&
          !isa<AssertOp, scf::YieldOp, scf::ConditionOp>(&op)) {
        for (OpOperand &operand : op.getOpOperands()) {
          auto type = dyn_cast<RankedTensorType>(operand.get().getType());
          Attribute desired = plannedInput->second[operand.getOperandNumber()];
          needRewrite |= type && desired && type.getEncoding() != desired;
        }
      }
      SmallVector<Value> results = op.getResults();
      for (Value result : results) {
        auto it = layouts.find(result);
        // If we haven't mapped this value skip.
        if (it == layouts.end())
          continue;
        auto encoding = cast<RankedTensorType>(result.getType()).getEncoding();
        // If the encoding is already what we want skip.
        if (encoding == it->second)
          continue;
        needRewrite = true;
      }
      if (needRewrite) {
        Operation *newOp = rewriteOp(&op);
        actual = newOp;
        for (Region &R : newOp->getRegions())
          queue.push_back(&R);
      } else if (auto yieldOp = dyn_cast<scf::YieldOp>(&op)) {
        rewriteYieldOp(yieldOp);
      } else if (auto conditionOp = dyn_cast<scf::ConditionOp>(&op)) {
        rewriteConditionOp(conditionOp);
      } else if (reduceToScalar(&op)) {
        rewriteReduceToScalar(&op);
      } else if (auto assertOp = dyn_cast<AssertOp>(&op)) {
        rewriteAssertOp(assertOp);
      } else {
        // If we don't need to rewrite the op we still need to remap the
        // operands.
        for (OpOperand &operand : op.getOpOperands()) {
          auto it = layouts.find(operand.get());
          if (it == layouts.end())
            continue;
          Attribute encoding =
              cast<RankedTensorType>(operand.get().getType()).getEncoding();
          Value newOperand = getValueAs(operand.get(), encoding);
          op.setOperand(operand.getOperandNumber(), newOperand);
        }
        for (Region &R : op.getRegions())
          queue.push_back(&R);
      }
      checkReplacement(&op, actual);
    }
  }
  for (Operation *op : llvm::reverse(opToDelete))
    op->erase();
}

void LayoutMaterializer::map(Value old, Value newV) {
  rewriteMapping[{old, cast<RankedTensorType>(newV.getType()).getEncoding()}] =
      newV;
}

Value LayoutMaterializer::getRewrittenValue(Value value) {
  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorType)
    return value;
  auto layoutIt = layouts.find(value);
  if (layoutIt == layouts.end()) {
    return value;
  }
  Attribute encodingPicked = layoutIt->second;
  if (encodingPicked == tensorType.getEncoding())
    return value;
  return rewriteMapping.at({value, encodingPicked});
}

// Preserve the original compiler's cheap address reconstruction ability without
// invoking its rematerialization/conflict cost scorer. Tensor data loads, float
// arithmetic, inline asm, regions and effects are never duplicated. Opaque
// integer data leaves are converted once; address/range/mask expressions are
// then reconstructed in the consumer ownership instead of moving 64-bit pointers
// or constant aranges through extra LDS allocations.
Value LayoutMaterializer::rematerializeIndexAs(Value value, Attribute encoding) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type) return Value();
  auto indexLike = [](Type element) {
    return element.isIntOrIndex() || isa<triton::PointerType>(element);
  };
  if (!indexLike(type.getElementType())) return Value();
  Operation *op = value.getDefiningOp();
  if (!op || op->getNumResults() != 1 || op->getNumRegions() ||
      !isMemoryEffectFree(op) || isa<ElementwiseInlineAsmOp>(op)) return Value();
  if (auto convert = dyn_cast<ConvertLayoutOp>(op)) {
    if (op->hasAttr("hcu.layout.frozen"))
      return Value();
    return getValueAs(convert.getSrc(), encoding);
  }
  bool supported = isa<MakeRangeOp, SplatOp, arith::ConstantOp, ExpandDimsOp,
                       BroadcastOp, TransOp, ReshapeOp, AddPtrOp>(op) ||
      (op->getName().getDialectNamespace() == "arith" &&
       op->hasTrait<OpTrait::Elementwise>());
  if (!supported) return Value();
  for (Value input : op->getOperands())
    if (auto tensor = dyn_cast<RankedTensorType>(input.getType());
        tensor && !indexLike(tensor.getElementType())) return Value();
  Attribute source;
  if (llvm::any_of(op->getOperandTypes(), [](Type type) { return isa<RankedTensorType>(type); })) {
    source = inferSrcEncoding(op, encoding);
    if (!source) return Value();
  }
  SmallVector<Value> operands;
  for (Value input : op->getOperands())
    operands.push_back(isa<RankedTensorType>(input.getType()) ? getValueAs(input, source) : input);
  OpBuilder rewriter(value.getContext());
  rewriter.setInsertionPointAfterValue(value);
  Operation *copy = rewriter.clone(*op);
  // This is a new pure address calculation for a different use. Only the
  // original range is bound by its producer's assignment. The consumer checks
  // the new expression against its own requested input encoding.
  copy->removeAttr("hcu.layout.frozen");
  copy->setOperands(operands);
  copy->getResult(0).setType(type.cloneWithEncoding(encoding));
  if (auto constant = dyn_cast<arith::ConstantOp>(copy))
    if (auto dense = dyn_cast<DenseElementsAttr>(constant.getValue()))
      constant.setValueAttr(dense.reshape(cast<RankedTensorType>(copy->getResult(0).getType())));
  return copy->getResult(0);
}

Value LayoutMaterializer::getValueAs(Value value, Attribute encoding) {
  if (auto tensorType = dyn_cast<RankedTensorType>(value.getType())) {
    Value rewrittenValue = getRewrittenValue(value);
    if (cast<RankedTensorType>(rewrittenValue.getType()).getEncoding() ==
        encoding)
      return rewrittenValue;
    auto key = std::make_pair(rewrittenValue, encoding);
    {
      auto found = indexMaterializations.find(key);
      if (found != indexMaterializations.end()) return found->second;
      if (indexRematDepth < 64) {
        ++indexRematDepth;
        Value remat = rematerializeIndexAs(rewrittenValue, encoding);
        --indexRematDepth;
        if (remat) {
          indexMaterializations[key] = remat;
          return remat;
        }
      }
    }
    OpBuilder rewriter(value.getContext());
    rewriter.setInsertionPointAfterValue(rewrittenValue);
    auto tmpType = tensorType.cloneWithEncoding(encoding);
    Value converted = ConvertLayoutOp::create(rewriter, value.getLoc(), tmpType,
                                              rewrittenValue);
    {
      freezeHcuLayoutPorts(converted.getDefiningOp());
      indexMaterializations[key] = converted;
    }
    return converted;
  }
  return value;
}

Operation *LayoutMaterializer::rewriteForOp(scf::ForOp forOp) {
  SmallVector<Value> operands;
  OpBuilder rewriter(forOp);
  for (auto [operand, result] :
       llvm::zip(forOp.getInitArgs(), forOp.getResults())) {
    Value convertedOperand = operand;
    if (layouts.count(result))
      convertedOperand =
          getValueAs(operand, layouts.lookup(result));
    operands.push_back(convertedOperand);
  }
  auto newForOp =
      scf::ForOp::create(rewriter, forOp.getLoc(), forOp.getLowerBound(),
                         forOp.getUpperBound(), forOp.getStep(), operands);
  newForOp->setAttrs(forOp->getAttrs());
  newForOp.getBody()->getOperations().splice(
      newForOp.getBody()->getOperations().begin(),
      forOp.getBody()->getOperations());

  for (auto [oldResult, newResult] :
       llvm::zip(forOp.getResults(), newForOp.getResults())) {
    if (oldResult.getType() == newResult.getType()) {
      oldResult.replaceAllUsesWith(newResult);
      continue;
    }
    map(oldResult, newResult);
  }

  for (auto [oldArg, newArg] : llvm::zip(forOp.getBody()->getArguments(),
                                         newForOp.getBody()->getArguments())) {
    if (oldArg.getType() == newArg.getType()) {
      oldArg.replaceAllUsesWith(newArg);
      continue;
    }
    map(oldArg, newArg);
  }
  return newForOp.getOperation();
}

Operation *LayoutMaterializer::rewriteWhileOp(scf::WhileOp whileOp) {
  SmallVector<Value> operands;
  SmallVector<Type> returnTypes;
  OpBuilder rewriter(whileOp);
  for (auto [operand, arg] :
       llvm::zip(whileOp->getOperands(), whileOp.getBeforeArguments())) {
    Value convertedOperand = operand;
    if (layouts.count(arg))
      convertedOperand = getValueAs(operand, layouts.lookup(arg));
    operands.push_back(convertedOperand);
  }
  for (Value ret : whileOp.getResults()) {
    auto it = layouts.find(ret);
    if (it == layouts.end()) {
      returnTypes.push_back(ret.getType());
      continue;
    }
    auto origType = dyn_cast<RankedTensorType>(ret.getType());
    auto newType = origType.cloneWithEncoding(it->second);
    returnTypes.push_back(newType);
  }

  auto newWhileOp =
      scf::WhileOp::create(rewriter, whileOp.getLoc(), returnTypes, operands);
  SmallVector<Type> argsTypesBefore;
  for (Value operand : operands)
    argsTypesBefore.push_back(operand.getType());
  SmallVector<Location> bbArgLocsBefore(argsTypesBefore.size(),
                                        whileOp.getLoc());
  SmallVector<Location> bbArgLocsAfter(returnTypes.size(), whileOp.getLoc());
  rewriter.createBlock(&newWhileOp.getBefore(), {}, argsTypesBefore,
                       bbArgLocsBefore);
  rewriter.createBlock(&newWhileOp.getAfter(), {}, returnTypes, bbArgLocsAfter);

  for (int i = 0; i < whileOp.getNumRegions(); ++i) {
    newWhileOp->getRegion(i).front().getOperations().splice(
        newWhileOp->getRegion(i).front().getOperations().begin(),
        whileOp->getRegion(i).front().getOperations());
  }

  auto remapArg = [&](Value oldVal, Value newVal) {
    if (oldVal.getType() == newVal.getType())
      oldVal.replaceAllUsesWith(newVal);
    else
      map(oldVal, newVal);
  };
  for (auto [oldResult, newResult] :
       llvm::zip(whileOp.getResults(), newWhileOp.getResults()))
    remapArg(oldResult, newResult);
  for (auto [oldArg, newArg] :
       llvm::zip(whileOp.getBeforeArguments(), newWhileOp.getBeforeArguments()))
    remapArg(oldArg, newArg);
  for (auto [oldArg, newArg] :
       llvm::zip(whileOp.getAfterArguments(), newWhileOp.getAfterArguments()))
    remapArg(oldArg, newArg);
  return newWhileOp.getOperation();
}

Operation *LayoutMaterializer::rewriteIfOp(scf::IfOp ifOp) {
  SmallVector<Value> operands;
  OpBuilder rewriter(ifOp);
  SmallVector<Type> newResultTypes(ifOp->getResultTypes());
  for (unsigned i = 0, e = ifOp->getNumResults(); i < e; ++i) {
    auto it = layouts.find(ifOp->getResult(i));
    if (it == layouts.end())
      continue;
    auto origType = cast<RankedTensorType>(ifOp->getResult(i).getType());
    Attribute encoding = it->second;
    newResultTypes[i] = origType.cloneWithEncoding(encoding);
  }
  auto newIfOp = scf::IfOp::create(rewriter, ifOp.getLoc(), newResultTypes,
                                   ifOp.getCondition(), true, true);
  newIfOp.getThenRegion().takeBody(ifOp.getThenRegion());
  newIfOp.getElseRegion().takeBody(ifOp.getElseRegion());
  for (auto [oldResult, newResult] :
       llvm::zip(ifOp.getResults(), newIfOp.getResults())) {
    if (oldResult.getType() == newResult.getType()) {
      oldResult.replaceAllUsesWith(newResult);
      continue;
    }
    map(oldResult, newResult);
  }
  return newIfOp.getOperation();
}

void LayoutMaterializer::rewriteYieldOp(scf::YieldOp yieldOp) {
  Operation *parentOp = yieldOp->getParentOp();
  for (OpOperand &operand : yieldOp->getOpOperands()) {
    Type yieldType = operand.get().getType();
    if (isa<scf::ForOp, scf::IfOp>(parentOp))
      yieldType = parentOp->getResult(operand.getOperandNumber()).getType();
    if (auto whileOp = dyn_cast<scf::WhileOp>(parentOp))
      yieldType =
          whileOp.getBeforeArguments()[operand.getOperandNumber()].getType();
    auto tensorType = dyn_cast<RankedTensorType>(yieldType);
    if (!tensorType)
      continue;
    Value newOperand = getValueAs(operand.get(), tensorType.getEncoding());
    yieldOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutMaterializer::rewriteConditionOp(scf::ConditionOp conditionOp) {
  scf::WhileOp whileOp = cast<scf::WhileOp>(conditionOp->getParentOp());
  for (unsigned i = 1; i < conditionOp->getNumOperands(); ++i) {
    OpOperand &operand = conditionOp->getOpOperand(i);
    Type argType = whileOp->getResult(operand.getOperandNumber() - 1).getType();
    auto tensorType = dyn_cast<RankedTensorType>(argType);
    if (!tensorType)
      continue;
    Value newOperand = getValueAs(operand.get(), tensorType.getEncoding());
    conditionOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutMaterializer::rewriteReduceToScalar(Operation *reduceOp) {
  OpBuilder rewriter(reduceOp);
  Attribute srcEncoding;
  {
    auto planned = plannedOperands.find(reduceOp);
    if (planned != plannedOperands.end()) {
      for (OpOperand &operand : reduceOp->getOpOperands()) {
        Attribute encoding = planned->second[operand.getOperandNumber()];
        if (encoding)
          operand.set(getValueAs(operand.get(), encoding));
      }
      return;
    }
  }
  // Since all the operands need to have the same encoding pick the first one
  // and use it for all the operands.
  for (Value operand : reduceOp->getOperands()) {
    auto it = layouts.find(operand);
    if (it != layouts.end()) {
      srcEncoding = it->second;
      break;
    }
  }
  if (!srcEncoding)
    return;
  for (OpOperand &operand : reduceOp->getOpOperands()) {
    Value newOperand = getValueAs(operand.get(), srcEncoding);
    reduceOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutMaterializer::rewriteAssertOp(AssertOp assertOp) {
  Attribute srcEncoding;
  // Only need to deal with the first operand which is the condition tensor.
  Value operand = assertOp->getOperand(0);
  {
    auto planned = plannedOperands.find(assertOp);
    if (planned != plannedOperands.end() && !planned->second.empty() && planned->second[0]) {
      assertOp->setOperand(0, getValueAs(operand, planned->second[0]));
      return;
    }
  }
  auto it = layouts.find(operand);
  if (it == layouts.end())
    return;
  srcEncoding = it->second;
  Value newOperand = getValueAs(operand, srcEncoding);
  assertOp->setOperand(0, newOperand);
}

Operation *LayoutMaterializer::rewriteOp(Operation *op) {
  opToDelete.insert(op);
  if (auto forOp = dyn_cast<scf::ForOp>(op))
    return rewriteForOp(forOp);
  if (auto whileOp = dyn_cast<scf::WhileOp>(op))
    return rewriteWhileOp(whileOp);
  if (auto ifOp = dyn_cast<scf::IfOp>(op))
    return rewriteIfOp(ifOp);
  OpBuilder rewriter(op);
  Operation *replacement = rewriter.clone(*op);
  auto desiredOperands = plannedOperands.find(op);
  for (OpOperand &operand : op->getOpOperands()) {
    Value value = operand.get();
    Attribute encoding;
    if (desiredOperands != plannedOperands.end())
      encoding = desiredOperands->second[operand.getOperandNumber()];
    replacement->setOperand(operand.getOperandNumber(),
                           encoding ? getValueAs(value, encoding)
                                    : getRewrittenValue(value));
  }
  for (auto pair : llvm::zip(op->getResults(), replacement->getResults())) {
    Value old = std::get<0>(pair), value = std::get<1>(pair);
    if (auto type = dyn_cast<RankedTensorType>(old.getType())) {
      auto picked = layouts.find(old);
      if (picked != layouts.end())
        value.setType(type.cloneWithEncoding(picked->second));
    }
    if (old.getType() == value.getType())
      old.replaceAllUsesWith(value);
    else
      map(old, value);
  }
  if (auto constant = dyn_cast<arith::ConstantOp>(replacement)) {
    if (auto dense = dyn_cast<DenseElementsAttr>(constant.getValue())) {
      auto type = dyn_cast<RankedTensorType>(constant.getType());
      if (type && dense.getType() != type)
        constant.setValueAttr(dense.reshape(type));
    }
  }
  return replacement;
}
} // namespace

namespace {
llvm::Expected<ModuleOp> materializeHcuLayoutIndexed(HcuPlanningSnapshot &snapshot,
                                                   const std::string &planJSON) {
  ModuleOp module = snapshot.module;
  auto parsed = llvm::json::parse(planJSON);
  if (!parsed)
    return parsed.takeError();
  auto *root = parsed->getAsObject();
  bool resident = root && root->getString("schema") == "hcu-kernel-materialization.resident.v1";
  if (resident && (snapshot.token.empty() || root->getString("session") != snapshot.token))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Foreign resident encoding table");
  bool delta = resident || (root && root->getString("schema") == "hcu-kernel-materialization.delta.v1");
  bool indexed = delta || (root && root->getString("schema") == "hcu-kernel-materialization.indexed.v1");
  if (!root || (!indexed && root->getString("schema") != "hcu-kernel-materialization.v1"))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Unsupported HCU kernel materialization schema");
  const llvm::json::Array *dictionary = nullptr;
  if (indexed && !resident) {
    dictionary = root->getArray("encodings");
    if (!dictionary)
      return llvm::createStringError(llvm::inconvertibleErrorCode(), "Missing materialization encoding dictionary");
    llvm::StringSet<> unique;
    for (const auto &entry : *dictionary) {
      auto spelling = entry.getAsString();
      if (!spelling || spelling->empty() || !unique.insert(*spelling).second)
        return llvm::createStringError(llvm::inconvertibleErrorCode(), "Invalid materialization encoding dictionary");
    }
  }
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  auto waves = module->getAttrOfType<IntegerAttr>("ttg.num-warps");
  auto lanes = module->getAttrOfType<IntegerAttr>("ttg.threads-per-warp");
  if (!target || target.getValue() != "hip:gfx936" || !waves || !lanes ||
      lanes.getInt() != 64 || root->getInteger("num_warps") != waves.getInt())
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Materialize only the corresponding gfx936 topology");
  auto fingerprint = root->getString("module_fingerprint");
  if (snapshot.fingerprint.empty())
    snapshot.fingerprint = hcuLayoutModuleFingerprint(module);
  if (!fingerprint || *fingerprint != snapshot.fingerprint)
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Plan belongs to another planning snapshot");
  auto *assignments = root->getArray("operations");
  if (!assignments)
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "A complete operation assignment is required");
  IRMapping cloneMap;
  OwningOpRef<ModuleOp> clone(cast<ModuleOp>(module->clone(cloneMap)));
  llvm::StringMap<Operation *> byId;
  llvm::StringMap<Value> arguments;
  DenseMap<Value, Attribute> values;
  DenseMap<Operation *, SmallVector<Attribute>> inputs;
  DenseSet<Operation *> needed;
  for (Operation *original : snapshot.operations) {
    Operation *op = original == module.getOperation() ? clone.get().getOperation() : cloneMap.lookup(original);
    const std::string &id = snapshot.ids.find(original)->second;
    byId[id] = op;
    // Locations, unlike semantic attributes, do not inhibit ordinary CSE.
    // Preserve the real source location inside a compiler-owned origin wrapper.
    if (isa<LoadOp, StoreOp, LocalLoadOp, LocalStoreOp, LocalAllocOp, AtomicRMWOp,
            triton::hcugpu::BufferAtomicRMWOp,
            triton::hcugpu::BufferLoadOp, triton::hcugpu::BufferStoreOp,
            ReduceOp, DotOp, GatherOp, ScanOp, AsyncCopyGlobalToLocalOp,
            triton::hcugpu::BufferLoadToLocalOp>(op) ||
        op->getName().getStringRef() == "tle.exclusive_cumsum" ||
        isa<triton::DescriptorOpInterface>(op))
      op->setLoc(NameLoc::get(StringAttr::get(module.getContext(),
                                            "hcu.layout.origin." + id), op->getLoc()));
    for (Value result : op->getResults())
      if (auto type = dyn_cast<RankedTensorType>(result.getType())) {
        values[result] = type.getEncoding();
        needed.insert(op);
      }
    for (Value operand : op->getOperands())
      if (isa<RankedTensorType>(operand.getType()))
        needed.insert(op);
    for (auto region : llvm::enumerate(op->getRegions()))
      for (auto block : llvm::enumerate(region.value()))
        for (auto argument : llvm::enumerate(block.value().getArguments())) {
          if (auto type = dyn_cast<RankedTensorType>(argument.value().getType())) {
            std::string key = id + ".region" + std::to_string(region.index()) +
                ".block" + std::to_string(block.index()) + ".arg" + std::to_string(argument.index());
            arguments[key] = argument.value();
            values[argument.value()] = type.getEncoding();
          }
        }
  }
  auto checkEncoding = [&](Attribute encoding, RankedTensorType tensor) -> llvm::Expected<Attribute> {
    auto layout = dyn_cast_or_null<LayoutEncodingTrait>(encoding);
    if (!layout || !isa<DistributedEncodingTrait>(encoding) ||
        layout.getRank() != static_cast<unsigned>(tensor.getRank()))
      return llvm::createStringError(llvm::inconvertibleErrorCode(), "Invalid distributed encoding for tensor port");
    auto typed = RankedTensorType::get(tensor.getShape(), tensor.getElementType(), encoding);
    if (!snapshot.checkedTopologies.contains(typed)) {
      auto physical = toLinearLayout(tensor.getShape(), encoding);
      if (physical.getInDimSize(StringAttr::get(module.getContext(), "lane")) != 64 ||
          physical.getInDimSize(StringAttr::get(module.getContext(), "warp")) != waves.getInt() ||
          physical.getInDimSize(StringAttr::get(module.getContext(), "block")) != 1)
        return llvm::createStringError(llvm::inconvertibleErrorCode(), "Encoding does not match the complete kernel topology");
      snapshot.checkedTopologies.insert(typed);
    }
    return encoding;
  };
  auto parseEncoding = [&](const llvm::json::Value &text, Type type) -> llvm::Expected<Attribute> {
    auto spelling = text.getAsString();
    bool scalar = bool(text.getAsNull());
    if (indexed) {
      auto index = text.getAsInteger();
      if (!index || *index < 0 || static_cast<uint64_t>(*index) > (resident ? snapshot.spellings.size() : dictionary->size()))
        return llvm::createStringError(llvm::inconvertibleErrorCode(), "Invalid materialization encoding index");
      scalar = *index == 0;
      if (!scalar) {
        if (resident) spelling = StringRef(snapshot.spellings[*index - 1]);
        else spelling = (*dictionary)[*index - 1].getAsString();
      }
    }
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor) {
      if (!scalar)
        return llvm::createStringError(llvm::inconvertibleErrorCode(), "Scalar/memdesc ports must not carry distributed encodings");
      return Attribute{};
    }
    if (scalar || !spelling)
      return llvm::createStringError(llvm::inconvertibleErrorCode(), "Every tensor port needs an explicit encoding");
    Attribute encoding = snapshot.encoding(*spelling);
    return checkEncoding(encoding, tensor);
  };
  DenseSet<Operation *> covered;
  for (auto &entry : *assignments) {
    auto *object = entry.getAsObject();
    auto *row = entry.getAsArray();
    if ((!indexed && !object) || (indexed && (!row || row->size() != 3)))
      return llvm::createStringError(llvm::inconvertibleErrorCode(), "Invalid operation assignment");
    auto id = indexed ? (*row)[0].getAsString() : object->getString("id");
    Operation *op = id ? byId.lookup(*id) : nullptr;
    auto *operands = indexed ? (*row)[1].getAsArray() : object->getArray("operands");
    auto *results = indexed ? (*row)[2].getAsArray() : object->getArray("results");
    if (!op || !needed.contains(op) || !covered.insert(op).second ||
        !operands || !results || operands->size() != op->getNumOperands() ||
        results->size() != op->getNumResults())
      return llvm::createStringError(llvm::inconvertibleErrorCode(), "Foreign, duplicate, or incomplete operation assignment");
    SmallVector<Attribute> inputEncodings;
    for (auto indexed : llvm::enumerate(op->getOperandTypes())) {
      auto encoding = parseEncoding((*operands)[indexed.index()], indexed.value());
      if (!encoding)
        return encoding.takeError();
      inputEncodings.push_back(*encoding);
    }
    inputs[op] = std::move(inputEncodings);
    for (auto indexed : llvm::enumerate(op->getResults())) {
      auto encoding = parseEncoding((*results)[indexed.index()], indexed.value().getType());
      if (!encoding)
        return encoding.takeError();
      if (*encoding)
        values[indexed.value()] = *encoding;
    }
  }
  if (delta) {
    for (Operation *op : needed) {
      if (!covered.insert(op).second)
        continue;
      for (TypeRange types : {TypeRange(op->getOperands()), TypeRange(op->getResults())}) {
        for (Type type : types) {
          if (auto tensor = dyn_cast<RankedTensorType>(type)) {
            auto valid = checkEncoding(tensor.getEncoding(), tensor);
            if (!valid) return valid.takeError();
          }
        }
      }
      auto &operands = inputs[op];
      for (Type type : op->getOperandTypes()) {
        auto tensor = dyn_cast<RankedTensorType>(type);
        operands.push_back(tensor ? tensor.getEncoding() : Attribute{});
      }
    }
  }
  if (covered.size() != needed.size())
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Plan did not cover every tensor operation");
  if (auto *blockArguments = root->getObject("block_arguments"))
    for (auto &entry : *blockArguments) {
      Value value = arguments.lookup(entry.first);
      if (!value)
        return llvm::createStringError(llvm::inconvertibleErrorCode(), "Unknown block argument");
      auto argument = cast<BlockArgument>(value);
      auto encoding = parseEncoding(entry.second, value.getType());
      if (!encoding)
        return encoding.takeError();
      if (isa<FuncOp>(argument.getOwner()->getParentOp()) &&
          *encoding != cast<RankedTensorType>(value.getType()).getEncoding())
        return llvm::createStringError(llvm::inconvertibleErrorCode(), "Cannot change a function's tensor ABI");
      values[value] = *encoding;
    }
  // Unknown/custom/side-effect-sensitive operations remain hard boundaries.
  // A complete assignment does not authorize rewriting their semantics.
  for (Operation *op : covered) {
    SmallVector<Attribute> outputs;
    for (Value value : op->getResults())
      outputs.push_back(isa<RankedTensorType>(value.getType()) ? values.lookup(value) : Attribute{});
    if (auto error = checkHcuLayoutConfig(op, inputs[op], outputs)) return std::move(error);
    bool changed = false;
    for (auto indexed : llvm::enumerate(op->getOperands())) {
      if (auto type = dyn_cast<RankedTensorType>(indexed.value().getType()))
        changed |= inputs[op][indexed.index()] != type.getEncoding();
    }
    for (Value result : op->getResults())
      if (auto type = dyn_cast<RankedTensorType>(result.getType()))
        changed |= values.lookup(result) != type.getEncoding();
    bool supported = op->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
        op->hasTrait<OpTrait::Elementwise>() ||
        isa<ReduceOp, ExpandDimsOp, ReshapeOp, TransOp, JoinOp, SplitOp,
            GatherOp, ScanOp, ConvertLayoutOp, LoadOp, StoreOp, LocalLoadOp, LocalAllocOp, AtomicRMWOp,
            LocalStoreOp, triton::hcugpu::BufferLoadOp, triton::hcugpu::BufferStoreOp,
            DotOp, MakeRangeOp, SplatOp, arith::ConstantOp,
            scf::ForOp, scf::IfOp, scf::WhileOp, scf::YieldOp, scf::ConditionOp, AssertOp>(op) ||
        isa<triton::DescriptorOpInterface>(op);
    bool structured = isa<scf::ForOp, scf::IfOp, scf::WhileOp, scf::YieldOp, scf::ConditionOp>(op);
    bool memory = isa<LoadOp, StoreOp, LocalLoadOp, LocalStoreOp, LocalAllocOp,
                      triton::hcugpu::BufferLoadOp, triton::hcugpu::BufferStoreOp>(op) ||
                  isa<triton::DescriptorOpInterface>(op);
    bool atomic = supportsHcuAtomicLayout(op);
    if (changed && (!supported || (!structured && !memory && !atomic && !isMemoryEffectFree(op)) ||
                    (isa<AtomicRMWOp>(op) && !atomic) ||
                    isa<AtomicCASOp, ElementwiseInlineAsmOp>(op)))
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                    "Plan attempts to change a hard layout boundary (%s)",
                                    op->getName().getStringRef().str().c_str());
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      for (unsigned i = 0; i < loop.getNumResults(); ++i) {
        if (!isa<RankedTensorType>(loop.getResult(i).getType()))
          continue;
        Attribute result = values.lookup(loop.getResult(i));
        unsigned initIndex = loop.getTiedLoopInit(loop.getRegionIterArg(i))->getOperandNumber();
        if (inputs[op][initIndex] != result ||
            values.lookup(loop.getRegionIterArg(i)) != result ||
            inputs[yield][i] != result)
          return llvm::createStringError(llvm::inconvertibleErrorCode(), "Inconsistent for init/iterarg/yield/result layout");
      }
    }
    if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      Operation *yield = loop.getAfter().front().getTerminator();
      Operation *condition = loop.getBefore().front().getTerminator();
      for (unsigned i = 0; i < loop.getNumOperands(); ++i) {
        if (!isa<RankedTensorType>(loop.getOperand(i).getType())) continue;
        Attribute desired = values.lookup(loop.getBeforeArguments()[i]);
        if (inputs[op][i] != desired || inputs[yield][i] != desired)
          return llvm::createStringError(llvm::inconvertibleErrorCode(), "Inconsistent while init/before/yield layout");
      }
      for (unsigned i = 0; i < loop.getNumResults(); ++i) {
        if (!isa<RankedTensorType>(loop.getResult(i).getType())) continue;
        Attribute desired = values.lookup(loop.getResult(i));
        if (values.lookup(loop.getAfterArguments()[i]) != desired || inputs[condition][i + 1] != desired)
          return llvm::createStringError(llvm::inconvertibleErrorCode(), "Inconsistent while condition/after/result layout");
      }
    }
    if (auto conditional = dyn_cast<scf::IfOp>(op)) {
      for (unsigned i = 0; i < conditional.getNumResults(); ++i) {
        if (!isa<RankedTensorType>(conditional.getResult(i).getType()))
          continue;
        Attribute result = values.lookup(conditional.getResult(i));
        if (inputs[conditional.thenYield()][i] != result ||
            inputs[conditional.elseYield()][i] != result)
          return llvm::createStringError(llvm::inconvertibleErrorCode(), "Inconsistent if/yield result layout");
      }
    }
  }
  bool matched = true;
  (*clone)->setAttr("hcu.layout.candidate", UnitAttr::get(module.getContext()));
  clone->walk([&](FuncOp function) {
    LayoutMaterializer rewrite(function);
    rewrite.useCompletePlan(values, inputs);
    rewrite.rewrite();
    matched &= rewrite.planMatched();
  });
  if (!matched)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "materialization_mismatch: frozen tensor port");
  if (failed(verify(clone.get())))
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "Materialized HCU layout plan failed MLIR verification");
  if (auto error = checkHcuLayoutCapabilities(*clone)) return std::move(error);
  return clone.release();
}
} // namespace

llvm::Expected<ModuleOp> materializeHcuLayoutModule(ModuleOp module, const std::string &planJSON) {
  HcuPlanningSnapshot snapshot(module, false);
  return materializeHcuLayoutIndexed(snapshot, planJSON);
}

HcuLayoutMaterialization createHcuLayoutMaterialization(ModuleOp module) {
  return createHcuLayoutMaterialization(std::make_shared<HcuPlanningSnapshot>(module, true));
}

HcuLayoutMaterialization createHcuLayoutMaterialization(std::shared_ptr<HcuPlanningSnapshot> snapshot) {
  return [snapshot](const std::string &plan) {
    auto result = materializeHcuLayoutIndexed(*snapshot, plan);
    if (!result) return result;
    OwningOpRef<ModuleOp> storage(*result);
    if (auto error = cseHcuLayoutModuleInPlace(*storage))
      return llvm::Expected<ModuleOp>(std::move(error));
    return llvm::Expected<ModuleOp>(storage.release());
  };
}
} // namespace mlir::triton::gpu
