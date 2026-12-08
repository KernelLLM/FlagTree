#include "TritonHCUGPUTransforms/LayoutTuningReadyWindow.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "Analysis/MemoryAccess.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/DenseMap.h"
#include <cmath>

namespace layoutdp {
namespace {
using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = tt::gpu;
using Object = llvm::json::Object;

// A result becomes ready after the last required input. Each entry holds
// the delay from one input, including the kernel entry at the null key.
using Symbol = const void *;
using Expr = llvm::SmallDenseMap<Symbol, double, 4>;
using Map = llvm::DenseMap<Symbol, Expr>;
Symbol symbol(Value value) { return value.getAsOpaquePointer(); }

void join(Expr &target, const Expr &input, double delay = 0) {
  for (auto [key, cost] : input) {
    auto [it, inserted] = target.try_emplace(key, cost + delay);
    if (!inserted)
      it->second = std::max(it->second, cost + delay);
  }
}

Expr substitute(const Expr &expr, const Map &values) {
  Expr result;
  for (auto [key, cost] : expr) {
    auto it = values.find(key);
    if (it == values.end()) {
      Expr term{{key,cost}};
      join(result, term);
    } else
      join(result, it->second, cost);
  }
  return result;
}

Map compose(const Map &outer, const Map &inner) {
  Map result;
  for (auto &row : outer)
    result.try_emplace(row.first, substitute(row.second, inner));
  return result;
}

// The transfer contains loop-carried values and the completion time of any
// operation so far. Independent iterations may overlap. Only SSA and control
// dependencies can add a full iteration's latency to the next iteration.
Map repeat(Map transfer, Map state, uint64_t trips) {
  while (trips) {
    if (trips & 1)
      state = compose(transfer, state);
    trips >>= 1;
    if (trips)
      transfer = compose(transfer, transfer);
  }
  return state;
}

using Typed = llvm::function_ref<std::optional<EarlyWaveService>(Operation *)>;
using Buffer = llvm::function_ref<std::optional<double>(int64_t)>;

class ReadyWindow {
public:
  ReadyWindow(const LayoutExecutionContext &context, const EarlyHardwareProfile &hw,
              Typed typed, Buffer buffer, const EarlyMemoryVectorCaps &widths,
              bool masked, unsigned unknownTrips)
      : context(context), hw(hw), typed(typed), buffer(buffer), widths(widths),
        masked(masked), unknownTrips(unknownTrips) {}

  Object run(tt::FuncOp func) {
    Expr start{{nullptr, 0}}, end = start;
    graph(func.getBody(), start, end);
    if (!failure.empty())
      return Object{{"available",false},{"reason",failure}};
    if (end.size() != 1 || !end.contains(nullptr) || !std::isfinite(end.at(nullptr)))
      return Object{{"available",false},{"reason","unresolved ready-time expression"}};
    return Object{{"available",true},{"per_cta_ns",end.at(nullptr)},{"known_for_loops",knownLoops},
                  {"unknown_loops",unknownLoops},{"masked_reads",maskedReads},
                  {"loads",loads},{"conditional_branches",conditionalBranches},{"reductions",reductions},
                  {"typed_operations",typedOps},{"unpriced_operators",unpricedOps},
                  {"scope","first-result SSA latency; independent iterations may overlap; no cache or contention inference"}};
  }

private:
  Expr get(Value value) const {
    auto it = ready.find(value);
    return it == ready.end() ? Expr{{nullptr, 0}} : it->second;
  }

  void assign(ValueRange results, const Expr &value) {
    for (Value result : results) ready[result] = value;
  }

  Expr arrival(ValueRange inputs, const Expr &control) const {
    Expr value = control;
    for (Value input : inputs) join(value, get(input));
    return value;
  }

  void block(Block &block, const Expr &control, Expr &end) {
    for (Operation &op : block.without_terminator()) {
      if (!failure.empty()) return;
      if (auto loop = dyn_cast<scf::ForOp>(op))
        forLoop(loop, control, end);
      else if (auto loop = dyn_cast<scf::WhileOp>(op))
        whileLoop(loop, control, end);
      else if (auto cond = dyn_cast<scf::IfOp>(op))
        conditional(cond, control, end);
      else {
        Expr finish;
        join(finish, arrival(op.getOperands(), control), latency(&op));
        join(end, finish);
        assign(op.getResults(), finish);
      }
    }
  }

  void graph(Region &region, const Expr &entry, Expr &end) {
    llvm::DenseMap<Block *, unsigned> incoming;
    llvm::DenseMap<Block *, Expr> reachable;
    SmallVector<Block *> order;
    for (Block &b : region)
      for (Block *next : b.getSuccessors())
        ++incoming[next];
    for (Block &b : region)
      if (!incoming.lookup(&b)) order.push_back(&b);
    reachable[&region.front()] = entry;
    for (size_t index = 0; index < order.size(); ++index) {
      Block *current = order[index];
      auto it = reachable.find(current);
      if (it != reachable.end()) {
        Expr active = it->second;
        block(*current, active, end);
        Operation *terminator = current->getTerminator();
        auto edge = [&](Block *target, ValueRange operands, const Expr &guard) {
          join(reachable[target],guard);
          for (auto [arg,value] : llvm::zip_equal(target->getArguments(), operands))
            join(ready[arg], arrival(value, guard));
        };
        if (auto jump = dyn_cast<cf::BranchOp>(terminator)) {
          edge(jump.getDest(),jump.getDestOperands(),active);
        } else if (auto branch = dyn_cast<cf::CondBranchOp>(terminator)) {
          auto known = context.integer(branch.getCondition());
          if (!known) ++conditionalBranches;
          Expr guard = arrival(branch.getCondition(),active);
          join(end,guard);
          if (!known || !known->isZero()) edge(branch.getTrueDest(),branch.getTrueDestOperands(),guard);
          if (!known || known->isZero()) edge(branch.getFalseDest(),branch.getFalseDestOperands(),guard);
        } else if (!isa<tt::ReturnOp>(terminator)) {
          failure = "unresolved CFG terminator";
          return;
        }
      }
      for (Block *next : current->getSuccessors())
        if (!--incoming[next]) order.push_back(next);
    }
    if (order.size() != std::distance(region.begin(),region.end()))
      failure = "cyclic unstructured CFG";
  }

  double reduction(tt::ReduceOp op) {
    auto tensor = cast<RankedTensorType>(op->getOperand(0).getType());
    if (!hasEarlyDistributedOwnership(tensor)) {
      ++unpricedOps;
      return 0;
    }
    ++reductions;
    unsigned axis = op.getAxis();
    auto linear = ttg::toLinearLayout(tensor);
    auto steps = [&](StringRef name) {
      const auto &bases = linear.getBases().find(StringAttr::get(op.getContext(),name))->second;
      return llvm::count_if(bases, [&](const auto &basis) { return basis[axis] != 0; });
    };
    llvm::DenseMap<Value,double> local;
    double combine = 0;
    for (auto &part : op->getRegion(0).front().without_terminator()) {
      double previous = 0;
      for (Value arg : part.getOperands()) previous = std::max(previous,local.lookup(arg));
      if (auto service = typed(&part)) previous += service->latencyNs;
      else ++unpricedOps;
      combine = std::max(combine,previous);
      for (auto value : part.getResults()) local[value] = previous;
    }
    auto reg = steps("register"), lane = steps("lane"), warp = steps("warp");
    double ns = (reg+lane+warp)*combine + (lane+warp)*hw.parameters.at("wave_exchange_latency");
    if (warp) ns += 2*hw.parameters.at("shared_latency") + hw.parameters.at("barrier_latency");
    return ns;
  }

  void forLoop(scf::ForOp loop, const Expr &control, Expr &end) {
    auto known = context.trips(loop);
    uint64_t trips = known ? uint64_t(*known) : unknownTrips;
    known ? ++knownLoops : ++unknownLoops;
    Expr launch = arrival({loop.getLowerBound(), loop.getUpperBound(), loop.getStep()}, control);
    Map init, next;
    for (auto [arg, value] : llvm::zip_equal(loop.getRegionIterArgs(), loop.getInitArgs())) {
      init[symbol(arg)] = get(value);
      ready[arg] = Expr{{symbol(arg),0}};
    }
    // The induction's arithmetic latency is deliberately left to throughput
    // service. Loading through the previous iteration's result is explicit.
    ready[loop.getInductionVar()] = launch;
    char completed;
    Expr last{{&completed,0}};
    init[&completed] = launch;
    block(*loop.getBody(), launch, last);
    next[&completed] = last;
    for (auto [arg, value] : llvm::zip_equal(loop.getRegionIterArgs(), loop.getBody()->getTerminator()->getOperands()))
      next[symbol(arg)] = get(value);
    auto final = repeat(std::move(next), std::move(init), trips);
    join(end, final.at(&completed));
    for (auto [arg,result] : llvm::zip_equal(loop.getRegionIterArgs(), loop.getResults())) {
      ready[result] = launch;
      join(ready[result], final.at(symbol(arg)));
    }
  }

  void conditional(scf::IfOp cond, const Expr &control, Expr &end) {
    auto known = context.integer(cond.getCondition());
    if (!known) ++conditionalBranches;
    Expr guard = arrival(cond.getCondition(), control);
    assign(cond.getResults(), guard);
    auto branch = [&](Region &region) {
      if (region.empty()) return;
      if (!region.hasOneBlock()) { failure = "multi-block scf.if"; return; }
      Block &b = region.front();
      block(b, guard, end);
      for (auto [result, value] : llvm::zip_equal(cond.getResults(), b.getTerminator()->getOperands()))
        join(ready[result], get(value));
    };
    if (!known || !known->isZero()) branch(cond.getThenRegion());
    if (!known || known->isZero()) branch(cond.getElseRegion());
  }

  void whileLoop(scf::WhileOp loop, const Expr &control, Expr &end) {
    if (!loop.getBefore().hasOneBlock() || !loop.getAfter().hasOneBlock()) {
      failure = "multi-block scf.while";
      return;
    }
    ++unknownLoops;
    Block &before = loop.getBefore().front(), &after = loop.getAfter().front();
    Map init, next;
    for (auto [arg, value] : llvm::zip_equal(before.getArguments(), loop.getInits())) {
      init[symbol(arg)] = get(value);
      ready[arg] = Expr{{symbol(arg),0}};
    }
    char completed;
    Expr last{{&completed,0}};
    init[&completed] = control;
    block(before, control, last);
    auto cond = cast<scf::ConditionOp>(before.getTerminator());
    Expr guard = arrival(cond.getCondition(), control);
    for (auto [arg, value] : llvm::zip_equal(after.getArguments(), cond.getArgs())) {
      ready[arg] = guard;
      join(ready[arg],get(value));
    }
    Expr beforeEnd = last;
    SmallVector<Expr> resultAtTest;
    for (auto value : cond.getArgs()) {
      resultAtTest.push_back(guard);
      join(resultAtTest.back(),get(value));
    }
    block(after, guard, last);
    next[&completed] = last;
    for (auto [arg, value] : llvm::zip_equal(before.getArguments(), after.getTerminator()->getOperands()))
      next[symbol(arg)] = get(value);
    // The final condition is evaluated once more, even if it yields false.
    auto constant = context.integer(cond.getCondition());
    uint64_t count = constant && constant->isZero() ? 0 : unknownTrips;
    auto final = repeat(std::move(next),std::move(init),count);
    join(end, substitute(beforeEnd,final));
    for (auto [result, value] : llvm::zip_equal(loop.getResults(),resultAtTest))
      ready[result] = substitute(value,final);
  }

  double latency(Operation *op) {
    if (auto access = tt::HCU::describeMemoryAccess(op)) {
      if (access->store) return 0;
      ++loads;
      if (access->mask) {
        ++maskedReads;
        auto known = context.integer(access->mask);
        if ((known && known->isZero()) || (!known && !masked)) return 0;
      }
      auto ptr = dyn_cast<tt::PointerType>(getElementTypeOrSelf(access->pointer.getType()));
      if (ptr && ptr.getAddressSpace() == 3) return hw.parameters.at("shared_latency");
      auto type = getElementTypeOrSelf(access->payload.getType());
      if (access->offsets && type.isIntOrFloat())
        if (auto ns = buffer(std::max(1u,widths.lookup(op)) * ((type.getIntOrFloatBitWidth()+7)/8)))
          return *ns;
      return hw.parameters.at("global_latency");
    }
    if (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(op)) {
      auto from = cvt.getSrc().getType(), to = cvt.getType();
      if (hasEarlyDistributedOwnership(from) && hasEarlyDistributedOwnership(to)) {
        if (cvtReordersRegisters(from,to)) return 0;
        return cvtNeedsWarpShuffle(from,to) ? hw.parameters.at("wave_exchange_latency")
              : 2*hw.parameters.at("shared_latency")+hw.parameters.at("barrier_latency");
      }
    }
    if (auto reduce = dyn_cast<tt::ReduceOp>(op)) return reduction(reduce);
    if (auto price = typed(op)) {
      ++typedOps;
      return price->latencyNs;
    }
    ++unpricedOps;
    return 0;
  }

  const LayoutExecutionContext &context;
  const EarlyHardwareProfile &hw;
  Typed typed;
  Buffer buffer;
  const EarlyMemoryVectorCaps &widths;
  bool masked;
  unsigned unknownTrips;
  DenseMap<Value,Expr> ready;
  std::string failure;
  int64_t knownLoops=0,unknownLoops=0,maskedReads=0,loads=0,conditionalBranches=0,typedOps=0,unpricedOps=0,reductions=0;
};
}

llvm::json::Object describeEarlyReadyWindow(ModuleOp module, llvm::StringRef data,
    const EarlyHardwareProfile &hw, Typed typed, Buffer buffer) {
  auto functions = module.getOps<tt::FuncOp>();
  if (!llvm::hasSingleElement(functions))
    return Object{{"available",false},{"reason","requires one kernel function"}};
  LayoutExecutionContext ctx(module,data);
  if (!ctx.valid()) return Object{{"available",false},{"reason",ctx.failure()}};
  auto widths = getEarlyMemoryVectorCaps(module);
  Object result;
  for (unsigned trips : {1u,8u}) {
    for (bool active : {false,true}) {
      auto name = std::string(active ? "possible-active" : "proven-active")+"-trip-"+std::to_string(trips);
      result[name] = ReadyWindow(ctx,hw,typed,buffer,widths,active,trips).run(*functions.begin());
    }
  }
  return result;
}
}
