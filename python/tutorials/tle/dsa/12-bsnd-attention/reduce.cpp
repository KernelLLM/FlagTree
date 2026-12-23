// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
#include "Utils.h"
using Vec = memref_t<__ubuf__ float, 1>;
extern "C" {
__aiv__ __attribute__((always_inline)) void
_mlir_ciface_custom_bsnd_rowmax_f32(Vec *src, Vec *a, Vec *b, Vec *dst) {
  set_mask_norm();
  set_vector_mask(0, 0xffffffffffffffffULL);
  vcgmax(a->aligned + a->offset, src->aligned + src->offset, 128, 1, 1, 8);
  pipe_barrier(PIPE_V);
  vcgmax(b->aligned + b->offset, a->aligned + a->offset, 16, 1, 1, 8);
  pipe_barrier(PIPE_V);
  vcgmax(dst->aligned + dst->offset, b->aligned + b->offset, 2, 1, 1, 8);
}
__aiv__ __attribute__((always_inline)) void
_mlir_ciface_custom_bsnd_rowsum_f32(Vec *src, Vec *a, Vec *b, Vec *dst) {
  set_mask_norm();
  set_vector_mask(0, 0xffffffffffffffffULL);
  vcgadd(a->aligned + a->offset, src->aligned + src->offset, 128, 1, 1, 8);
  pipe_barrier(PIPE_V);
  vcgadd(b->aligned + b->offset, a->aligned + a->offset, 16, 1, 1, 8);
  pipe_barrier(PIPE_V);
  vcgadd(dst->aligned + dst->offset, b->aligned + b->offset, 2, 1, 1, 8);
}
}
