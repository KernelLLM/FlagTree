#ifndef TRITON_HCU_LAYOUT_EXECUTION_CONTEXT_H
#define TRITON_HCU_LAYOUT_EXECUTION_CONTEXT_H
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/JSON.h"
#include <optional>
#include <set>

namespace layoutdp {
// Runtime bindings only resolve scalar SSA expressions. No names/families,
// pointer addresses, tensor contents, measured times or seed inputs.
class LayoutExecutionContext {
public:
  LayoutExecutionContext(mlir::ModuleOp module, llvm::StringRef payload);
  bool valid() const { return error.empty(); }
  const std::string &failure() const { return error; }
  llvm::ArrayRef<int64_t> launchGrid() const {
    return valid() && gridKnown ? llvm::ArrayRef<int64_t>(grid) : llvm::ArrayRef<int64_t>();
  }
  std::optional<llvm::APInt> integer(mlir::Value value, unsigned depth = 0) const;
  std::optional<double> trips(mlir::scf::ForOp loop) const;
  bool whileExitsAtFirstTest(mlir::scf::WhileOp loop) const;
  bool disjointStorage(int64_t lhs, int64_t rhs) const;
  std::optional<int64_t> baseAllocationBytes(mlir::Value pointer) const;
  llvm::json::Object scaleFacts(mlir::ModuleOp module) const;
private:
  bool present = false, gridKnown = false;
  int64_t grid[3] = {0, 0, 0};
  double tensorCount = 0, tensorElements = 0, tensorBytes = 0,
         tensorSpanBytes = 0, contiguousAxes = 0, unknownTensors = 0;
  std::string error;
  llvm::DenseMap<mlir::Value, llvm::APInt> scalars;
  llvm::DenseMap<mlir::Value, int64_t> baseAllocations;
  std::set<std::pair<int64_t, int64_t>> disjointAllocations;
  mutable llvm::DenseMap<mlir::Value, std::optional<llvm::APInt>> memo;
};
// Absent means the complete multiplicity is unknown. A proven unreachable
// ancestor yields zero, even when some inner control is unknown.
std::optional<double> layoutExecutionWeight(mlir::Operation *op,
                                            const LayoutExecutionContext &context);
} // namespace layoutdp
#endif
