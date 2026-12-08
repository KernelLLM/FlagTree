#ifndef TRITON_HCU_ANALYSIS_MEMORY_ACCESS_H
#define TRITON_HCU_ANALYSIS_MEMORY_ACCESS_H

#include "llvm/ADT/StringRef.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include <algorithm>
#include <optional>

namespace mlir::triton::HCU {

inline constexpr llvm::StringLiteral kBufferLoadFromSmallTensor = "hcug.buffer_load_from_small_tensor";

struct BufferAddress {
  Value base;
  Value offsets;
};

struct MemoryAccess {
  Value pointer;
  Value offsets; // Populated for buffer operations with a separate scalar base.
  Value mask;
  Value payload;
  bool store;
};

std::optional<MemoryAccess> describeMemoryAccess(Operation *op);

// Shared structural precondition for the uniform-base, i32 offset path.
std::optional<BufferAddress> matchBufferAddress(Value pointer);
bool hasBufferArgumentRange(Value base);
unsigned getBufferMemoryContiguity(Value base, Value offsets,
                                   triton::ModuleAxisInfoAnalysis &axes);
unsigned getBufferMemoryVectorSize(Value base, Value offsets,
                                  triton::ModuleAxisInfoAnalysis &axes);

inline unsigned getPlainMemoryVectorSize(Value pointer,
                                         triton::ModuleAxisInfoAnalysis &axes) {
  if (!isa<RankedTensorType>(pointer.getType()))
    return 1;
  return std::min<unsigned>(128 / getPointeeBitWidth(pointer.getType()),
                            axes.getContiguity(pointer));
}

} // namespace mlir::triton::HCU

#endif
