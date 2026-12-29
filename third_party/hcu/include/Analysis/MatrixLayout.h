#ifndef TRITON_HCU_ANALYSIS_MATRIXLAYOUT_H
#define TRITON_HCU_ANALYSIS_MATRIXLAYOUT_H

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include <utility>

namespace mlir::LLVM::HCU {

inline constexpr int chainedDotPipelineStages = 4;
inline constexpr int chainedDotSyncBuffersPerLoad = 1;

// Follow same-region SSA uses from a dot result to another dot's operand.
bool isChainDotHead(triton::DotOpInterface dot, unsigned operandIndex = 0);
bool isChainDotTail(triton::DotOpInterface dot);

SmallVector<unsigned, 3>
chooseMatrixWarpsPerTile(Operation *dot, ArrayRef<int64_t> shape, int numWarps,
                         std::pair<int64_t, int64_t> shapePerWarp);

llvm::SmallVector<std::pair<int32_t, int32_t>, 3>
matrixWarpSplitCandidates(ModuleOp module);
llvm::SmallVector<std::pair<int32_t, int32_t>, 3>
matrixConversionWarpSplits(ModuleOp module);
bool setMatrixWarpSplit(ModuleOp module, int32_t m, int32_t n);
bool isProvenMatrixWarpSplit(Operation *op, NamedAttribute attr);

unsigned chooseMatrixOperandKWidth(triton::DotOpInterface dot, unsigned kBase,
                                   int kPack, bool operandIs16Bit);

} // namespace mlir::LLVM::HCU

#endif
