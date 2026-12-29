#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include <cmath>

using namespace mlir;
namespace tt = mlir::triton;
namespace layoutdp {
namespace {
constexpr double maxExact = 9007199254740991.;
unsigned width(Type t) {
  if (auto i = dyn_cast<IntegerType>(t)) return i.getWidth();
  return t.isIndex() ? 64 : 0;
}

unsigned reinterpretDtypeBits(llvm::StringRef dtype) {
  if (dtype == "bf16" || dtype == "fp16") return 16;
  if (dtype == "fp32") return 32;
  if (dtype == "fp64") return 64;
  if (dtype == "fp8e4nv" || dtype == "fp8e4b15" || dtype == "fp8e4b8" ||
      dtype == "fp8e5" || dtype == "fp8e5b16") return 8;
  // The runtime emits exact canonical names. Do not accept alternate integer
  // spellings such as i08, u-8 or partially parsed strings.
  if (dtype == "i8" || dtype == "u8") return 8;
  if (dtype == "i16" || dtype == "u16") return 16;
  if (dtype == "i32" || dtype == "u32") return 32;
  if (dtype == "i64" || dtype == "u64") return 64;
  return 0;
}

bool matchesReinterpretAbi(Type type, llvm::StringRef dtype) {
  if (dtype == "bf16") return type.isBF16();
  if (dtype == "fp16") return type.isF16();
  if (dtype == "fp32") return type.isF32();
  if (dtype == "fp64") return type.isF64();
  if (dtype == "fp8e4nv") return isa<Float8E4M3FNType>(type);
  if (dtype == "fp8e4b15") return isa<Float8E4M3B11FNUZType>(type);
  if (dtype == "fp8e4b8") return isa<Float8E4M3FNUZType>(type);
  if (dtype == "fp8e5") return isa<Float8E5M2Type>(type);
  if (dtype == "fp8e5b16") return isa<Float8E5M2FNUZType>(type);
  auto bits = reinterpretDtypeBits(dtype);
  return bits && type.isInteger(bits);
}

bool validReinterpretStorage(const llvm::json::Object &tensor, Type abiElement,
    const llvm::json::Array &shape, const llvm::json::Array &strides, int64_t bytes) {
  if (!tensor.get("reinterpret_storage")) return true;
  const auto *proof = tensor.getObject("reinterpret_storage");
  if (!proof || proof->size() != 9 || proof->getString("binding") != "triton.runtime.TensorWrapper" ||
      proof->getBoolean("same_address") != true)
    return false;
  auto sourceType = proof->getString("source_dtype"), abiType = proof->getString("abi_dtype");
  auto sourceBytes = proof->getInteger("element_bytes");
  auto storage = proof->getInteger("storage_bytes"), offset = proof->getInteger("storage_offset_bytes");
  const auto *sourceShape = proof->getArray("shape"), *sourceStrides = proof->getArray("strides");
  if (!sourceType || !abiType || !sourceBytes || *sourceBytes <= 0 || *sourceBytes > 16 || *sourceBytes == bytes ||
      reinterpretDtypeBits(*sourceType) != 8 * *sourceBytes || reinterpretDtypeBits(*abiType) != 8 * bytes ||
      !matchesReinterpretAbi(abiElement,*abiType) || !sourceShape || !sourceStrides || shape.empty() ||
      sourceShape->size() != shape.size() || sourceStrides->size() != strides.size() || !storage || !offset ||
      *offset < 0 || *offset >= *storage || double(*storage) > maxExact || *offset % bytes || *offset % *sourceBytes)
    return false;
  __int128 span = 1;
  for (unsigned i = 0; i < shape.size(); ++i) {
    auto n=(*sourceShape)[i].getAsInteger(), s=(*sourceStrides)[i].getAsInteger();
    auto target=shape[i].getAsInteger(), targetStride=strides[i].getAsInteger();
    if (!n || !s || !target || !targetStride || *n<=0 || *s<0 || *target<=0 || *targetStride<0 ||
        double(*n)>maxExact || double(*s)>maxExact || double(*target)>maxExact || double(*targetStride)>maxExact)
      return false;
    span += __int128(*n-1)* *s;
    if (i+1==shape.size()) {
      if (*s!=1 || *targetStride!=1 || __int128(*n)* *sourceBytes != __int128(*target)*bytes)
        return false;
    } else if (*n!=*target || __int128(*s)* *sourceBytes != __int128(*targetStride)*bytes)
      return false;
  }
  if (__int128(*offset)+span* *sourceBytes > *storage) return false;
  if (tensor.get("base_allocation_bytes") && (*offset || tensor.getInteger("base_allocation_bytes") != storage))
    return false;
  return true;
}
}

LayoutExecutionContext::LayoutExecutionContext(ModuleOp module, llvm::StringRef payload) {
  if (payload.empty()) return;
  present = true;
  auto parsed = llvm::json::parse(payload);
  if (!parsed) { llvm::consumeError(parsed.takeError()); error = "invalid execution context JSON"; return; }
  auto *doc = parsed->getAsObject();
  if (!doc || doc->size() != 5 + unsigned(doc->get("storage_separation") != nullptr) ||
      doc->getString("schema") != "hcu-layout-execution-context-v1" ||
      doc->getString("origin") != "jit.bound_args+grid") {
    error = "invalid generic execution context schema/provenance"; return;
  }
  auto *arguments = doc->getArray("arguments");
  auto arity = doc->getInteger("launch_arity");
  if (!arguments || !arity || *arity < 0 || *arity > 1024 || arguments->size() > 1024) {
    error = "invalid execution context argument count"; return;
  }
  tt::FuncOp entry;
  for (auto f : module.getOps<tt::FuncOp>()) if (!f.isPrivate() && !f.isExternal()) {
    if (entry) { error = "execution context requires one entry function"; return; }
    entry = f;
  }
  if (!entry || entry.getNumArguments() != arguments->size()) {
    error = "execution context ABI arity mismatch"; return;
  }
  if (auto *dims = doc->getArray("grid")) {
    double product = 1;
    if (dims->size() != 3) { error = "invalid execution grid"; return; }
    for (unsigned i = 0; i < 3; ++i) {
      auto n = (*dims)[i].getAsInteger();
      if (!n || *n < 0 || *n > INT32_MAX) { error = "invalid execution grid extent"; return; }
      grid[i] = *n; product *= *n;
    }
    if (product > maxExact) { error = "execution grid exceeds exact range"; return; }
    gridKnown = true;
  } else if (!doc->get("grid") || !doc->get("grid")->getAsNull()) {
    error = "execution grid must be known or explicit null"; return;
  }
  for (unsigned i = 0; i < arguments->size(); ++i) {
    auto *row = (*arguments)[i].getAsObject();
    if (!row || row->getInteger("index") != i || !row->getArray("path")) {
      error = "invalid execution context ABI index/path"; return;
    }
    auto *path = row->getArray("path");
    if (path->empty() || path->size() > 32) { error = "invalid execution context argument path"; return; }
    for (unsigned j = 0; j < path->size(); ++j) {
      auto x = (*path)[j].getAsInteger();
      if (!x || *x < 0 || *x >= 1024 || (!j && *x >= *arity)) {
        error = "invalid execution context argument path index"; return;
      }
    }
    auto arg = entry.getArgument(i);
    auto kind = row->getString("kind");
    if (kind == "integer") {
      auto bits = row->getInteger("bits"), value = row->getInteger("value");
      auto unsign = row->getBoolean("unsigned");
      if (!bits || !value || !unsign || *bits != width(arg.getType()) || *bits < 1 || *bits > 64 ||
          std::abs(double(*value)) > maxExact) {
        error = "execution context integer ABI/type mismatch"; return;
      }
      if ((*unsign && *value < 0) ||
          (*bits < 64 && (*unsign ? uint64_t(*value) >= (1ULL << *bits) :
              *value < -(1LL << (*bits - 1)) || *value >= (1LL << (*bits - 1))))) {
        error = "execution context integer does not fit ABI"; return;
      }
      // i1 true and unsigned values with the high bit set do not fit the
      // signed range of their ABI width. Preserve the declared signedness.
      scalars.insert({arg, llvm::APInt(*bits, uint64_t(*value), !*unsign)});
    } else if (kind == "pointer") {
      auto pointer = dyn_cast<tt::PointerType>(arg.getType());
      if (!pointer) { error = "execution context pointer ABI mismatch"; return; }
      auto *t = row->getObject("tensor");
      if (!t) { ++unknownTensors; continue; }
      auto *shape = t->getArray("shape"), *strides = t->getArray("strides");
      auto bytes = t->getInteger("element_bytes");
      auto element = pointer.getPointeeType();
      if (!shape || !strides || shape->size() != strides->size() || shape->size() > 32 ||
          !bytes || !element.isIntOrFloat() || *bytes != std::max(1u, (element.getIntOrFloatBitWidth() + 7) / 8)) {
        error = "execution context tensor metadata/type mismatch"; return;
      }
      if (!validReinterpretStorage(*t, element, *shape, *strides, *bytes)) {
        error = "invalid execution context reinterpretation storage proof"; return;
      }
      double elements = 1, span = 1;
      for (unsigned j = 0; j < shape->size(); ++j) {
        auto n = (*shape)[j].getAsInteger(), stride = (*strides)[j].getAsInteger();
        if (!n || !stride || *n < 0 || *stride < 0 || double(*n) > maxExact || double(*stride) > maxExact) {
          error = "invalid execution context tensor extent/stride"; return;
        }
        elements *= *n; span += std::max<int64_t>(0, *n - 1) * double(*stride);
        if (*stride == 1) ++contiguousAxes;
      }
      if (!elements) span = 0;
      if (std::max(elements, span) * *bytes > maxExact) { error = "execution tensor extent exceeds exact range"; return; }
      if (t->get("base_allocation_bytes")) {
        auto allocation = t->getInteger("base_allocation_bytes");
        if (!allocation || !span || *allocation < span * *bytes ||
            *allocation > INT32_MAX - 1) {
          error = "invalid base allocation extent"; return;
        }
        baseAllocations.insert({arg, *allocation});
      }
      ++tensorCount; tensorElements += elements; tensorBytes += elements * *bytes;
      tensorSpanBytes += span * *bytes;
    } else if (kind != "other" || isa<IntegerType, tt::PointerType>(arg.getType())) {
      error = "execution context argument kind mismatch"; return;
    }
  }
  if (doc->get("storage_separation")) {
    auto *relations = doc->getArray("storage_separation");
    if (!relations || relations->size() > 2016) {
      error = "invalid execution context storage separation"; return;
    }
    auto knownPointer = [&](int64_t i) {
      auto *row = (*arguments)[i].getAsObject();
      return row->getString("kind") == "pointer" && row->getObject("tensor");
    };
    for (const auto &value : *relations) {
      const auto *pair = value.getAsArray();
      auto lhs = pair && pair->size() == 2 ? (*pair)[0].getAsInteger() : std::nullopt;
      auto rhs = lhs ? (*pair)[1].getAsInteger() : std::nullopt;
      if (!lhs || !rhs || *lhs < 0 || *lhs >= *rhs || *rhs >= int64_t(arguments->size()) ||
          !knownPointer(*lhs) || !knownPointer(*rhs) ||
          (!disjointAllocations.empty() && std::pair{*lhs, *rhs} <= *disjointAllocations.rbegin())) {
        error = "invalid execution context storage separation pair"; return;
      }
      disjointAllocations.emplace(*lhs, *rhs);
    }
  }
}

bool LayoutExecutionContext::disjointStorage(int64_t lhs, int64_t rhs) const {
  return valid() && disjointAllocations.count(std::minmax(lhs, rhs));
}

std::optional<int64_t> LayoutExecutionContext::baseAllocationBytes(Value pointer) const {
  auto found = baseAllocations.find(pointer);
  if (!valid() || found == baseAllocations.end())
    return std::nullopt;
  return found->second;
}

std::optional<llvm::APInt> LayoutExecutionContext::integer(Value value, unsigned depth) const {
  unsigned bits = width(value.getType());
  if (!bits || bits > 64 || depth > 64) return {};
  if (auto it = scalars.find(value); it != scalars.end()) return it->second;
  if (auto c = value.getDefiningOp<arith::ConstantOp>())
    if (auto a = dyn_cast<IntegerAttr>(c.getValue())) return a.getValue();
  if (auto it = memo.find(value); it != memo.end()) return it->second;
  memo[value] = {};
  auto *op = value.getDefiningOp();
  if (!op) return {};
  auto done = [&](llvm::APInt x) -> std::optional<llvm::APInt> { memo[value] = x; return x; };
  if (auto p = dyn_cast<tt::GetNumProgramsOp>(op))
    if (gridKnown) return done(llvm::APInt(bits, grid[unsigned(p.getAxis())]));
  auto name = op->getName().getStringRef();
  if (op->getNumOperands() == 1) {
    auto a = integer(op->getOperand(0), depth + 1); if (!a) return {};
    if (name == "arith.extsi" || name == "arith.index_cast") return done(a->sextOrTrunc(bits));
    if (name == "arith.extui" || name == "arith.index_castui" || name == "arith.trunci") return done(a->zextOrTrunc(bits));
  }
  if (op->getNumOperands() != 2) return {};
  auto a = integer(op->getOperand(0), depth + 1), b = integer(op->getOperand(1), depth + 1);
  if (!a || !b || a->getBitWidth() != b->getBitWidth()) return {};
  if (name == "arith.addi") return done(*a + *b);
  if (name == "arith.subi") return done(*a - *b);
  if (name == "arith.muli") return done(*a * *b);
  if (name == "arith.andi") return done(*a & *b);
  if (name == "arith.ori") return done(*a | *b);
  if (name == "arith.xori") return done(*a ^ *b);
  if (name == "arith.divui" && !b->isZero()) return done(a->udiv(*b));
  if (name == "arith.remui" && !b->isZero()) return done(a->urem(*b));
  if ((name == "arith.divsi" || name == "arith.remsi") && !b->isZero() && !(a->isMinSignedValue() && b->isAllOnes()))
    return done(name == "arith.divsi" ? a->sdiv(*b) : a->srem(*b));
  if (name == "arith.minsi") return done(a->slt(*b) ? *a : *b);
  if (name == "arith.maxsi") return done(a->sgt(*b) ? *a : *b);
  if (name == "arith.minui") return done(a->ult(*b) ? *a : *b);
  if (name == "arith.maxui") return done(a->ugt(*b) ? *a : *b);
  if (b->ult(a->getBitWidth())) {
    if (name == "arith.shli") return done(a->shl(b->getZExtValue()));
    if (name == "arith.shrsi") return done(a->ashr(b->getZExtValue()));
    if (name == "arith.shrui") return done(a->lshr(b->getZExtValue()));
  }
  return {};
}

std::optional<double> LayoutExecutionContext::trips(scf::ForOp loop) const {
  auto a = integer(loop.getLowerBound()), b = integer(loop.getUpperBound()), s = integer(loop.getStep());
  if (!a || !b || !s || s->getSExtValue() <= 0 || loop->hasAttr("unsignedCmp")) return {};
  __int128 distance = __int128(b->getSExtValue()) - a->getSExtValue();
  if (distance <= 0) return 0.;
  __int128 step = s->getSExtValue(), n = (distance + step - 1) / step;
  if (n > int64_t(maxExact)) return {};
  return double(n);
}

bool LayoutExecutionContext::whileExitsAtFirstTest(scf::WhileOp loop) const {
  if (!loop.getBefore().hasOneBlock()) return false;
  auto test = dyn_cast<scf::ConditionOp>(loop.getBefore().front().getTerminator());
  if (!test) return false;
  auto result = integer(test.getCondition());
  return result && result->isZero();
}

std::optional<double>
layoutExecutionWeight(Operation *op, const LayoutExecutionContext &context) {
  double weight = 1.;
  bool resolved = context.valid();
  for (Operation *child = op, *parent = child->getParentOp(); parent;
       child = parent, parent = child->getParentOp()) {
    if (!child->getParentRegion()->hasOneBlock())
      resolved = false;
    if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      auto trips = context.trips(loop);
      if (!trips) resolved = false;
      else if (*trips == 0.) return 0.;
      else weight *= *trips;
    } else if (auto loop = dyn_cast<scf::WhileOp>(parent)) {
      if (!context.whileExitsAtFirstTest(loop)) resolved = false;
      else if (child->getParentRegion() == &loop.getAfter()) return 0.;
    } else if (auto branch = dyn_cast<scf::IfOp>(parent)) {
      auto condition = context.integer(branch.getCondition());
      if (!condition) resolved = false;
      else if ((child->getParentRegion() == &branch.getThenRegion()) == condition->isZero())
        return 0.;
    } else if (!isa<tt::FuncOp, ModuleOp, scf::ExecuteRegionOp>(parent)) {
      resolved = false;
    }
  }
  if (!resolved || !std::isfinite(weight) || weight > maxExact) return std::nullopt;
  return weight;
}

llvm::json::Object LayoutExecutionContext::scaleFacts(ModuleOp module) const {
  double resolved = 0, unknown = 0, sum = 0, max = 0;
  module.walk([&](scf::ForOp loop) {
    bool dynamic = !loop.getLowerBound().getDefiningOp<arith::ConstantOp>() ||
        !loop.getUpperBound().getDefiningOp<arith::ConstantOp>() || !loop.getStep().getDefiningOp<arith::ConstantOp>();
    if (!dynamic) return;
    if (auto n = trips(loop)) { ++resolved; sum += *n; max = std::max(max, *n); }
    else ++unknown;
  });
  module.walk([&](scf::WhileOp) { ++unknown; });
  return llvm::json::Object{{"execution_context_present", double(present)},
      {"execution_grid_known", double(gridKnown)},
      {"execution_grid_x", double(grid[0])}, {"execution_grid_y", double(grid[1])}, {"execution_grid_z", double(grid[2])},
      {"execution_cta_count", gridKnown ? double(grid[0]) * grid[1] * grid[2] : 0.},
      {"execution_tensor_count", tensorCount}, {"execution_tensor_metadata_unknown", unknownTensors},
      {"execution_tensor_elements", tensorElements}, {"execution_tensor_logical_bytes", tensorBytes},
      {"execution_tensor_span_bytes", tensorSpanBytes}, {"execution_tensor_unit_stride_axes", contiguousAxes},
      {"execution_resolved_loop_sites", resolved}, {"execution_unresolved_loop_sites", unknown},
      {"execution_resolved_trip_sum", sum}, {"execution_resolved_trip_max", max},
      {"execution_mask_population_known", 0.}, {"execution_branch_probabilities_known", 0.}};
}
} // namespace layoutdp
