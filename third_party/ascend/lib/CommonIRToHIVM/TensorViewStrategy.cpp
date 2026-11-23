/*
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "ascend/include/CommonIRToHIVM/TensorViewStrategy.h"

namespace mlir {
namespace triton {

namespace {

/// Byte width of the payload's innermost contiguous run, or 0 when the run is
/// not contiguous or its extent is not statically known.
int64_t innermostRunBytes(const TensorViewAccessInfo &view,
                          const GatherScatterAccessInfo &access) {
  if (access.payload.shape.empty())
    return 0;
  if (!access.payload.staticStrides.empty() &&
      access.payload.staticStrides.back() != 1)
    return 0;
  int64_t extent = access.payload.shape.back();
  if (extent <= 0 || !view.elementType.isIntOrFloat())
    return 0;
  int64_t bits = extent * view.elementType.getIntOrFloatBitWidth();
  return bits % 8 == 0 ? bits / 8 : 0;
}

} // namespace

/// Select scalar transfer unless per-index payload DMA is supported.
FailureOr<TensorViewPlan>
chooseTensorViewPlan(const TensorViewAccessInfo &view,
                     const GatherScatterAccessInfo &access) {
  TensorViewPlan plan;

  // The payload is the dense suffix after the last sparse dim. Leading sparse
  // dims read index tensors; leading dense dims use index * traversal + coord.
  // Either ordering uses the same payload DMA; sparse dims need not be a
  // prefix.
  if (access.sparseDims.empty())
    return plan;

  // An innermost sparse dim leaves no dense payload; use scalar transfer.
  if (access.payload.isScalar())
    return plan;

  // A strideable payload can use one DMA even with gaps in the base layout.
  // emitPayloadGmView preserves base strides. Fall back to scalar transfer when
  // strideability cannot be proved, including transposed or dynamic strides.
  if (!access.payload.affine || !access.payload.staticallyStrideable)
    return plan;

  if (access.sparseIndices.size() != access.sparseDims.size())
    return failure();

  // Keep Segmented and General on scalar transfer. Check every sparse dim,
  // since each has its own index pattern.
  for (const IndexPatternInfo &index : access.sparseIndices)
    if (index.kind == IndexPatternKind::Segmented ||
        index.kind == IndexPatternKind::General)
      return plan;

  // A per-index DMA transfers one innermost row at a time, and every transfer
  // must cover whole 32-byte units; rows that do not are written to the wrong
  // target. Such payloads, and payloads whose innermost run is unknown, use
  // scalar transfer instead. Only the strategy changes: the bounds predicate
  // and the data written are identical.
  int64_t innerBytes = innermostRunBytes(view, access);
  if (innerBytes == 0 || innerBytes % 32 != 0)
    return plan;

  // Per-index DMA handles the remaining patterns by resolving each coordinate.
  // Do not select SingleAffineDMA until its gather/scatter emitters are
  // implemented; their failure() stubs would reject otherwise supported views.
  plan.strategy = TensorViewStrategy::PerIndexPayloadDMA;
  return plan;
}

} // namespace triton
} // namespace mlir
