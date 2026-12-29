#include "Analysis/MemoryAccess.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"

namespace mlir::triton::HCU {

std::optional<MemoryAccess> describeMemoryAccess(Operation *op) {
  if (auto load = dyn_cast<LoadOp>(op))
    return MemoryAccess{load.getPtr(), {}, load.getMask(), load.getResult(), false};
  if (auto store = dyn_cast<StoreOp>(op))
    return MemoryAccess{store.getPtr(), {}, store.getMask(), store.getValue(), true};
  if (auto load = dyn_cast<hcugpu::BufferLoadOp>(op))
    return MemoryAccess{load.getPtr(), load.getOffsets(), load.getMask(), load.getResult(), false};
  if (auto store = dyn_cast<hcugpu::BufferStoreOp>(op))
    return MemoryAccess{store.getPtr(), store.getOffsets(), store.getMask(), store.getValue(), true};
  return std::nullopt;
}

std::optional<BufferAddress> matchBufferAddress(Value pointer) {
  auto tensor = dyn_cast<RankedTensorType>(pointer.getType());
  auto ptr = tensor ? dyn_cast<PointerType>(tensor.getElementType()) : PointerType{};
  if (!ptr || ptr.getAddressSpace() == 3)
    return std::nullopt;
  auto add = pointer.getDefiningOp<AddPtrOp>();
  auto offsetType = add ? dyn_cast<RankedTensorType>(add.getOffset().getType()) : RankedTensorType{};
  if (!offsetType || !offsetType.getElementType().isInteger(32))
    return std::nullopt;
  auto splat = add.getPtr().getDefiningOp<SplatOp>();
  if (!splat || !isa<PointerType>(splat.getSrc().getType()))
    return std::nullopt;
  return BufferAddress{splat.getSrc(), add.getOffset()};
}

bool hasBufferArgumentRange(Value base) {
  auto argument = dyn_cast<BlockArgument>(base);
  if (!argument)
    return false;
  auto *block = argument.getOwner();
  auto func = dyn_cast_or_null<FuncOp>(block->getParentOp());
  if (!func || block != &func.getBody().front())
    return false;
  auto attr = func.getArgAttrOfType<IntegerAttr>(argument.getArgNumber(), "tt.pointer_range");
  return attr && attr.getInt() <= 32;
}

unsigned getBufferMemoryContiguity(Value base, Value offsets,
                                   triton::ModuleAxisInfoAnalysis &axes) {
  auto type = cast<RankedTensorType>(offsets.getType());
  auto tensor = cast<RankedTensorType>(type.cloneWith(std::nullopt, base.getType()));
  unsigned bits = getPointeeBitWidth(tensor);
  unsigned contiguity = axes.getContiguity(offsets, bits);
  auto *baseInfo = axes.getAxisInfo(base);
  auto elementBytes = std::max<unsigned>(bits / 8, 1);
  unsigned alignment = std::max<unsigned>(baseInfo->getDivisibility(0) / elementBytes, 1);
  // Keep the register-contiguity cap used in buffer lowering when layout
  // orders reported by different analyses do not coincide.
  auto layout = gpu::LinearEncodingAttr::get(tensor.getContext(), gpu::toLinearLayout(tensor));
  auto order = gpu::getOrder(tensor);
  auto contigPerThread = layout.getContigPerThread();
  assert(order.front() < contigPerThread.size() && "unexpected buffer register contiguity rank");
  return std::min({alignment, contiguity, unsigned(contigPerThread[order.front()])});
}

unsigned getBufferMemoryVectorSize(Value base, Value offsets,
                                  triton::ModuleAxisInfoAnalysis &axes) {
  return std::min(128u / getPointeeBitWidth(base.getType()),
                  getBufferMemoryContiguity(base, offsets, axes));
}

} // namespace mlir::triton::HCU
