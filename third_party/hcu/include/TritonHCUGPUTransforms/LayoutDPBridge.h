//===- LayoutDPBridge.h - encoding 属性 <-> 价签 -------------------------===//
//
// 离线那一侧用的是**字符串**价签（`blk_siz116_thr164_war41_ord01`、
// `dop_op_0_k_w4@mma_war22_ins161616_is_False`），因为它们要跟实测产物对齐；
// 编译期手上是**类型化属性**（`#ttg.blocked<{…}>`、`#ttg.amd_mfma<{…}>` …）。
// DP 的输入输出横跨这两边，所以中间必须有一座桥：
//
//   IR 属性 --fieldsOfEncoding--> 字段 --LabelTable::byFields--> 价签（= seed / 域的候选）
//   价签   --encodingOfLabel----> 属性（布局回写）
//
// **不重新实现 `common/layouts.py::label()`**：`label()` 把 per-dim 数字直接拼起来
// （`thr164` 既是 `[16,4]` 也是 `[1,64]`），而且 `#n` 去重后缀取决于**枚举顺序** ——
// 自己拼字符串迟早会静默指到另一个候选（文档里记的 3.8× 价差就是这么来的）。
// 这里改成"比字段"，价签由 `label_fields` 这张表给。
//
//===--------------------------------------------------------------------===//
#ifndef TRITONHCUGPU_LAYOUTDPBRIDGE_H
#define TRITONHCUGPU_LAYOUTDPBRIDGE_H

#include "TritonHCUGPUTransforms/LayoutDPJson.h"

#include "mlir/IR/BuiltinAttributes.h"

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace layoutdp {

using Fields = std::map<std::string, std::vector<int64_t>>;

//: encoding 属性 -> `(family, fields)`。认不出这种属性返回 `false`。
bool fieldsOfEncoding(mlir::Attribute enc, std::string &family, Fields &fields);

//: 属性 -> 价签（查 `LabelTable::byFields`）。查不到返回 `""`。
std::string labelOfEncoding(mlir::Attribute enc, const LabelTable &tbl);

//: 价签 -> 属性。`like` = 要被替换的那个属性，用来沿用 `CTALayout`（面板/CTA 切分
//: 不是我们的自变量，DP 域里也没有它），以及确定 family 的类型。
mlir::Attribute encodingOfLabel(mlir::Attribute like, const std::string &label,
                                const LabelTable &tbl);

} // namespace layoutdp

#endif // TRITONHCUGPU_LAYOUTDPBRIDGE_H
