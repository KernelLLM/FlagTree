#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "TritonHCUGPUTransforms/LayoutTuningCost.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <numeric>

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace hcu = mlir::triton::hcugpu;
namespace json = llvm::json;
using Clock = std::chrono::steady_clock;

struct Access {
  Value data, address, mask, base;
};

Access getAccess(Operation *op) {
  if (auto a = dyn_cast<tt::LoadOp>(op))
    return {a.getResult(), a.getPtr(), a.getMask(), {}};
  if (auto a = dyn_cast<tt::StoreOp>(op))
    return {a.getValue(), a.getPtr(), a.getMask(), {}};
  if (auto a = dyn_cast<hcu::BufferLoadOp>(op))
    return {a.getResult(), a.getOffsets(), a.getMask(), a.getPtr()};
  if (auto a = dyn_cast<hcu::BufferStoreOp>(op))
    return {a.getValue(), a.getOffsets(), a.getMask(), a.getPtr()};
  return {};
}

Attribute root(Attribute layout) {
  while (auto slice = dyn_cast_or_null<ttg::SliceEncodingAttr>(layout))
    layout = slice.getParent();
  return layout;
}

ttg::BlockedEncodingAttr blocked(Type type) {
  auto shaped = dyn_cast<RankedTensorType>(type);
  return shaped ? dyn_cast_or_null<ttg::BlockedEncodingAttr>(root(shaped.getEncoding()))
                : ttg::BlockedEncodingAttr();
}

ttg::DistributedEncodingTrait project(Attribute old, ttg::BlockedEncodingAttr layout) {
  if (auto slice = dyn_cast<ttg::SliceEncodingAttr>(old))
    return ttg::SliceEncodingAttr::get(layout.getContext(), slice.getDim(),
                                      project(slice.getParent(), layout));
  return layout;
}

RankedTensorType relayout(RankedTensorType type, ttg::BlockedEncodingAttr layout) {
  return RankedTensorType::get(type.getShape(), type.getElementType(),
                               project(type.getEncoding(), layout));
}

template <typename T> std::string printed(T value) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  value.print(stream);
  return text;
}

std::string label(unsigned index) { return "L" + std::to_string(index); }
std::string nodeId(unsigned index) {
  auto digits = std::to_string(index);
  return "n" + std::string(digits.size() < 5 ? 5 - digits.size() : 0, '0') + digits;
}

using Layouts = SmallVector<ttg::BlockedEncodingAttr>;
Layouts layouts(ttg::BlockedEncodingAttr original) {
  Layouts out{original};
  SmallVector<unsigned> size(original.getSizePerThread());
  SmallVector<unsigned> threads(original.getThreadsPerWarp());
  SmallVector<unsigned> warps(original.getWarpsPerCTA());
  SmallVector<unsigned> order(original.getOrder());
  auto add = [&](ArrayRef<unsigned> s, ArrayRef<unsigned> t, ArrayRef<unsigned> w) {
    auto candidate = ttg::BlockedEncodingAttr::get(original.getContext(), s, t, w, order,
                                                    original.getCTALayout());
    if (!llvm::is_contained(out, candidate)) out.push_back(candidate);
  };
  unsigned minor = order.front();
  for (unsigned factor : {1u, 2u, 4u, 8u}) {
    auto candidate = size;
    candidate[minor] = factor;
    add(candidate, threads, warps);
  }
  if (order.size() > 1) {
    unsigned next = order[1];
    auto candidate = warps;
    if (candidate[minor] > 1) {
      candidate[minor] /= 2;
      candidate[next] *= 2;
    } else if (candidate[next] > 1) {
      candidate[next] /= 2;
      candidate[minor] *= 2;
    }
    add(size, threads, candidate);
    candidate = threads;
    if (candidate[minor] > 1) {
      candidate[minor] /= 2;
      candidate[next] *= 2;
    } else if (candidate[next] > 1) {
      candidate[next] /= 2;
      candidate[minor] *= 2;
    }
    add(size, candidate, warps);
  }
  return out;
}

struct Node {
  unsigned ordinal;
  Operation *op;
  RankedTensorType anchor;
  Access access;
};

std::optional<Node> identify(Operation *op, unsigned ordinal) {
  Access access = getAccess(op);
  Value anchor = access.data;
  if (!anchor && isa<tt::ReduceOp>(op))
    anchor = op->getOperand(0);
  auto name = op->getName().getStringRef();
  if (!anchor && (name.starts_with("arith.") || name.starts_with("math.")) &&
      !isa<arith::ConstantOp>(op) && op->getNumResults() == 1)
    anchor = op->getResult(0);
  if (!anchor) return std::nullopt;
  auto type = dyn_cast<RankedTensorType>(anchor.getType());
  auto geometry = blocked(anchor.getType());
  if (!type || !geometry || !type.hasStaticShape() || !type.getRank() ||
      !type.getElementType().isIntOrFloat()) return std::nullopt;
  if (access.address) {
    auto addressType = dyn_cast<RankedTensorType>(access.address.getType());
    if (!addressType) return std::nullopt;
    if (auto pointer = dyn_cast<tt::PointerType>(addressType.getElementType()))
      if (pointer.getAddressSpace() != 1) return std::nullopt;
  }
  for (Value value : llvm::concat<Value>(op->getOperands(), op->getResults())) {
    if (isa<RankedTensorType>(value.getType()) && blocked(value.getType()) != geometry)
      return std::nullopt;
  }
  return Node{ordinal, op, type, access};
}

std::optional<layoutdp::MemoryAccessWork> memoryWork(const Node &node, ttg::BlockedEncodingAttr layout,
                                  tt::ModuleAxisInfoAnalysis &axes) {
  auto access = node.access;
  layoutdp::MemoryPattern pattern;
  pattern.shape.assign(node.anchor.getShape().begin(), node.anchor.getShape().end());
  pattern.elementBytes = std::max(1u, node.anchor.getElementTypeBitWidth() / 8);
  pattern.sizePerThread.assign(layout.getSizePerThread().begin(), layout.getSizePerThread().end());
  pattern.threadsPerWarp.assign(layout.getThreadsPerWarp().begin(), layout.getThreadsPerWarp().end());
  pattern.warpsPerCTA.assign(layout.getWarpsPerCTA().begin(), layout.getWarpsPerCTA().end());
  pattern.order.assign(layout.getOrder().begin(), layout.getOrder().end());
  if (auto *info = axes.getAxisInfo(access.address)) {
    pattern.contiguity.assign(info->getContiguity().begin(), info->getContiguity().end());
    pattern.alignment.assign(info->getDivisibility().begin(), info->getDivisibility().end());
    auto addressType = cast<RankedTensorType>(access.address.getType());
    bool pointer = isa<tt::PointerType>(addressType.getElementType());
    int64_t baseAlignment = 1;
    if (access.base)
      if (auto *base = axes.getAxisInfo(access.base))
        baseAlignment = std::max<int64_t>(1, base->getDivisibility(0) / pattern.elementBytes);
    for (auto &alignment : pattern.alignment) {
      if (pointer) alignment = std::max<int64_t>(1, alignment / pattern.elementBytes);
      if (access.base) alignment = std::min(alignment, baseAlignment);
    }
  }
  if (access.mask) {
    pattern.maskAlignment.assign(node.anchor.getRank(), 1);
    if (auto *info = axes.getAxisInfo(access.mask))
      pattern.maskAlignment.assign(info->getConstancy().begin(), info->getConstancy().end());
  }
  for (Attribute old = node.anchor.getEncoding();
       auto slice = dyn_cast<ttg::SliceEncodingAttr>(old); old = slice.getParent()) {
    unsigned dim = slice.getDim();
    for (auto *values : {&pattern.shape, &pattern.contiguity, &pattern.alignment,
                         &pattern.maskAlignment})
      if (!values->empty()) values->insert(values->begin() + dim, 1);
  }
  return layoutdp::candidateMemoryWork(pattern);
}

std::optional<double> memoryPrice(const Node &node, ttg::BlockedEncodingAttr layout,
                                  tt::ModuleAxisInfoAnalysis &axes) {
  auto work = memoryWork(node, layout, axes);
  if (!work) return std::nullopt;
  return work->work * 13.5;
}

std::optional<double> nodePrice(const Node &node, ttg::BlockedEncodingAttr layout,
                                tt::ModuleAxisInfoAnalysis &axes) {
  if (node.access.data) return memoryPrice(node, layout, axes);
  auto type = relayout(node.anchor, layout);
  if (auto reduce = dyn_cast<tt::ReduceOp>(node.op)) {
    unsigned axis = reduce.getAxis(), rootAxis = axis;
    for (Attribute enc = type.getEncoding(); auto slice = dyn_cast<ttg::SliceEncodingAttr>(enc);
         enc = slice.getParent())
      if (slice.getDim() <= rootAxis) ++rootAxis;
    auto local = ttg::getElemsPerThread(type)[axis];
    auto lanes = layout.getThreadsPerWarp()[rootAxis];
    auto warps = layout.getWarpsPerCTA()[rootAxis];
    return (10.0 * std::log2(lanes) * 2 + local + (warps > 1 ? 400 : 0)) / 10;
  }
  double elements = ttg::getTotalElemsPerThread(type);
  double scale = node.op->getName().getStringRef().contains("div") ? 1 : 0.1;
  return scale * elements * (1 + 0.002 * elements);
}

struct ConversionTable {
  explicit ConversionTable(MLIRContext *context) : context(context) {}

  MLIRContext *context;
  llvm::DenseMap<std::pair<Type, Type>, json::Object> cache;
  uint64_t nativeNs = 0;

  const json::Object &facts(RankedTensorType src, RankedTensorType dst) {
    auto [entry, inserted] = cache.try_emplace({src, dst});
    if (!inserted) return entry->second;
    auto begin = Clock::now();
    auto loc = UnknownLoc::get(context);
    Block block;
    OpBuilder builder(context);
    builder.setInsertionPointToEnd(&block);
    auto arg = block.addArgument(src, loc);
    auto convert = builder.create<ttg::ConvertLayoutOp>(loc, dst, arg);
    entry->second = layoutdp::analyzeLayoutConversionFacts(convert);
    nativeNs += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    return entry->second;
  }
};

json::Object extract(ModuleOp module, ArrayRef<Node> nodes,
                     const llvm::DenseMap<Operation *, unsigned> &ordinals) {
  tt::ModuleAxisInfoAnalysis axes(module);
  llvm::DenseMap<Operation *, unsigned> included;
  json::Object observed, geometries, omitted;
  json::Array edges, boundaries;
  ConversionTable conversions{module->getContext()};
  for (const Node &node : nodes) {
    auto layout = blocked(node.anchor);
    auto family = printed(Attribute(layout));
    auto candidates = layouts(layout);
    json::Object prices;
    for (auto [index, candidate] : llvm::enumerate(candidates))
      if (auto price = nodePrice(node, candidate, axes))
        prices[label(index)] = std::round(*price * 1e9) / 1e9;
    if (prices.size() != candidates.size()) {
      omitted[nodeId(node.ordinal)] = "incomplete-native-node-prices";
      continue;
    }
    included[node.op] = node.ordinal;
    if (!geometries.getObject(family)) {
      json::Object table;
      for (auto [index, candidate] : llvm::enumerate(candidates))
        table[label(index)] = printed(Attribute(candidate));
      geometries[family] = std::move(table);
    }
    observed[nodeId(node.ordinal)] = json::Object{
        {"op", node.op->getName().getStringRef()}, {"location", printed(node.op->getLoc())},
        {"block_family", family}, {"anchor_type", printed(Type(node.anchor))},
        {"prices", std::move(prices)}};
  }
  for (const Node &node : nodes) {
    if (!included.count(node.op)) continue;
    auto layout = blocked(node.anchor);
    auto candidates = layouts(layout);
    for (OpOperand &operand : node.op->getOpOperands()) {
      Value value = operand.get();
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type) continue;
      Operation *producer = value.getDefiningOp();
      std::string id = nodeId(node.ordinal) + "-in" + std::to_string(operand.getOperandNumber());
      if (!producer || !included.count(producer) || producer->getBlock() != node.op->getBlock() ||
          !type.getElementType().isIntOrFloat()) {
        boundaries.push_back(json::Object{{"id", id}, {"node", nodeId(node.ordinal)},
          {"direction", "input"}, {"type", printed(Type(type))},
          {"other_op", producer ? producer->getName().getStringRef() : "block-argument"}});
        continue;
      }
      json::Object table;
      for (auto [i, left] : llvm::enumerate(candidates)) {
        json::Object row;
        for (auto [j, right] : llvm::enumerate(candidates)) {
          const auto &facts = conversions.facts(relayout(type, left), relayout(type, right));
          row[label(j)] = json::Object(facts);
        }
        table[label(i)] = std::move(row);
      }
      edges.push_back(json::Object{{"id", id}, {"src", nodeId(included.lookup(producer))},
         {"dst", nodeId(node.ordinal)}, {"value_type", printed(Type(type))}, {"facts", std::move(table)}});
    }
    for (Value value : node.op->getResults()) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type) continue;
      for (OpOperand &use : value.getUses()) {
        Operation *consumer = use.getOwner();
        if (included.count(consumer) && consumer->getBlock() == node.op->getBlock()) continue;
        boundaries.push_back(json::Object{{"id", nodeId(ordinals.lookup(consumer)) + "-in" +
                              std::to_string(use.getOperandNumber())}, {"node", nodeId(node.ordinal)},
          {"direction", "output"}, {"type", printed(Type(type))},
          {"other_op", consumer->getName().getStringRef()}});
      }
    }
  }
  auto integer = [&](StringRef attr) {
    auto value = module->getAttrOfType<IntegerAttr>(attr);
    return value ? value.getInt() : -1;
  };
  json::Object excluded;
  module->walk([&](Operation *op) {
    if (included.count(op) ||
        llvm::none_of(op->getResultTypes(), [](Type t) { return isa<RankedTensorType>(t); })) return;
    auto name = op->getName().getStringRef();
    excluded[name] = excluded.getInteger(name).value_or(0) + 1;
  });
  return json::Object{{"nodes", std::move(observed)}, {"edges", std::move(edges)},
          {"boundaries", std::move(boundaries)}, {"layouts", std::move(geometries)},
          {"omitted", std::move(omitted)}, {"unsupported_tensor_ops", std::move(excluded)},
          {"num_warps", integer("ttg.num-warps")}, {"num_ctas", integer("ttg.num-ctas")},
          {"threads_per_warp", integer("ttg.threads-per-warp")},
          {"native_conversion_facts_ns", int64_t(conversions.nativeNs)},
          {"native_conversion_type_pairs", int64_t(conversions.cache.size())}};
}

#include "mixed_rank2_layouts.h"

bool apply(ModuleOp module, ArrayRef<Node> nodes, const json::Object &selection) {
  std::map<Operation *, ttg::BlockedEncodingAttr> selected;
  for (const Node &node : nodes) {
    auto request = selection.getString(nodeId(node.ordinal));
    if (!request) continue;
    if (!admitsRankTwo(node)) return false;
    auto candidates = rankTwoLayouts(blocked(node.anchor));
    auto candidate = llvm::find_if(candidates, [&](auto layout) {
      return printed(Attribute(layout)) == *request;
    });
    if (candidate == candidates.end() || candidate == candidates.begin()) return false;
    selected.emplace(node.op, *candidate);
  }
  if (selected.size() != selection.size()) return false;
  struct Use {
    Operation *op;
    unsigned slot;
    Value value;
    RankedTensorType expected;
  };
  SmallVector<Use> uses;
  module->walk([&](Operation *op) {
    for (OpOperand &operand : op->getOpOperands()) {
      auto value = operand.get();
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type) continue;
      if (auto it = selected.find(op); it != selected.end())
        type = relayout(type, it->second);
      if (selected.count(op) || selected.count(value.getDefiningOp()))
        uses.push_back(Use{op, operand.getOperandNumber(), value, type});
    }
  });
  for (const auto &[op, layout] : selected)
    for (Value value : op->getResults())
      if (auto type = dyn_cast<RankedTensorType>(value.getType()))
        value.setType(relayout(type, layout));
  OpBuilder builder(module);
  for (const Use &use : uses) {
    if (use.expected == use.value.getType()) continue;
    builder.setInsertionPoint(use.op);
    auto conversion = builder.create<ttg::ConvertLayoutOp>(use.op->getLoc(), use.expected, use.value);
    use.op->setOperand(use.slot, conversion.getResult());
  }
  return succeeded(verify(module));
}

#include "unary_facts.h"
#include "port_probe.h"

static bool restrictDomains(ModuleOp module, PortInventory &inventory, StringRef file) {
  auto source = llvm::MemoryBuffer::getFile(file);
  if (!source) return false;
  auto selected = json::parse((*source)->getBuffer());
  if (!selected) {
    llvm::errs() << selected.takeError();
    return false;
  }
  auto *domains = selected->getAsObject();
  if (!domains || !bindStructuralDemands(module, inventory, *domains)) return false;
  for (auto &[op, entry] : inventory) {
    if (!entry.variable()) continue;
    auto *allowed = domains->getArray(entry.id);
    if (!allowed) return false;
    Layouts kept;
    for (auto layout : entry.layouts) {
      auto key = printed(Attribute(layout));
      if (llvm::any_of(*allowed, [&](const json::Value &v) {
            auto label = v.getAsString();
            return label && *label == key;
          })) kept.push_back(layout);
    }
    if (kept.size() != allowed->size() || kept.empty()) return false;
    entry.layouts = std::move(kept);
  }
  return true;
}

static bool writePorts(StringRef file, json::Object data) {
  std::error_code error;
  llvm::raw_fd_ostream stream(file, error);
  if (error) {
    llvm::errs() << error.message() << '\n';
    return false;
  }
  stream << llvm::formatv("{0:2}\n", json::Value(std::move(data)));
  stream.flush();
  return !stream.has_error();
}

#include "matrix_operand_candidates.h"

int main(int argc, char **argv) {
  const bool session = argc == 6 && StringRef(argv[2]) == "--budgeted-port-session";
  const bool matrixOperands = argc == 4 && StringRef(argv[2]) == "--matrix-operand-candidates";
  if (!matrixOperands && !session && argc != 2 && argc != 3) return 2;
  const bool catalogue = std::getenv("LAYOUT_BUDGET_CATALOGUE");
  const bool dotFacts = std::getenv("LAYOUT_BUDGET_DOT_FACTS");
  const char *domainFile = std::getenv("LAYOUT_BUDGET_DOMAINS");
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, cf::ControlFlowDialect, LLVM::LLVMDialect,
                  math::MathDialect, scf::SCFDialect, tensor::TensorDialect,
                  tt::TritonDialect, ttg::TritonGPUDialect,
                  hcu::TritonHCUGPUDialect, tt::tle::TleDialect>();
  MLIRContext context(registry);
  auto module = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!module || failed(verify(*module))) return 3;
  if (matrixOperands) {
    auto data = matrixOperandCandidates(*module, argv[3]);
    llvm::outs() << llvm::formatv("{0:2}\n", json::Value(std::move(data)));
    return 0;
  }
  llvm::DenseMap<Operation *, unsigned> ordinals;
  SmallVector<Node> nodes;
  module->walk([&](Operation *op) {
    unsigned index = ordinals.size();
    ordinals[op] = index;
    if (auto node = identify(op, index)) nodes.push_back(*node);
  });
  auto inventory = portInventory(*module, nodes, ordinals, session || catalogue || domainFile);
  if (session) {
    if (!writePorts(argv[3], extractPorts(*module, inventory, ordinals, true, false)))
      return 8;
    std::cout << "catalogue\n" << std::flush;
    std::string command;
    if (!std::getline(std::cin, command) || command != "graph") return 8;
    if (!restrictDomains(*module, inventory, argv[4])) return 7;
    if (!writePorts(argv[5], extractPorts(*module, inventory, ordinals, false, dotFacts)))
      return 8;
    std::cout << "graph\n" << std::flush;
    return 0;
  }
  if (domainFile && !restrictDomains(*module, inventory, domainFile)) return 7;
  if (argc == 3 && StringRef(argv[2]) == "--port-domains") {
    auto data = extractPorts(*module, inventory, ordinals, catalogue, dotFacts);
    llvm::outs() << llvm::formatv("{0:2}\n", json::Value(std::move(data)));
    return 0;
  }
  if (argc == 2) {
    auto data = extract(*module, nodes, ordinals);
    llvm::outs() << llvm::formatv("{0:2}\n", json::Value(std::move(data)));
    return 0;
  }
  auto source = llvm::MemoryBuffer::getFile(argv[2]);
  if (!source) return 4;
  auto selected = json::parse((*source)->getBuffer());
  if (!selected) {
    llvm::errs() << selected.takeError();
    return 4;
  }
  auto *plan = selected->getAsObject();
  if (!plan || !applyPorts(*module, inventory, *plan)) return 5;
  module->print(llvm::outs(), OpPrintingFlags().enableDebugInfo());
  llvm::outs() << '\n';
}
