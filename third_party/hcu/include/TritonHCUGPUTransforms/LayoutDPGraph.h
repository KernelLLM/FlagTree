//===- LayoutDPGraph.h - TTGIR -> 决策图 ---------------------------------===//
//
// `selection/dp.py::Graph._build` 的 MLIR 版。后者是解析 TTGIR **文本**建的图
// （按 `%v` 名字做 def/use），这里是走 MLIR 的 `Value` 身份 —— 同一个图，两种取法。
// 三条必须一致的规则（改一处要改两处）：
//
// 1. **顶点 = 决策单元**，不是 op 行：`tt.dot` / `tt.load|store` / `hcug.buffer_*`
//    以及浮点数据张量上的 elementwise 各自成单元；`ttg.local_*`（smem 流水线）并进
//    下游的 `tt.dot`；`tt.splat|broadcast|expand_dims|slice|memdesc_index|make_range|
//    convert_layout` 收缩掉；其余（地址算术、`scf.yield`…）删掉。
// 2. **槽位 = 布局变量**（视图与源、跨 encoding 的 `convert_layout`/`truncf` 并成
//    一个代表元，`tt.dot` 的累加器与结果也并）；循环携带值不动（它们是接口量）。
// 3. **owner**：每个 tensor 只让"离消费者最近的那个产出单元"结账，否则同一笔 convert
//    会被收两次。
//
// 域（每个槽位的候选价签）从价表的 `domains[族]` 取，族由**该单元那一格的 encoding**
// 决定（同一个布局变量在 dot 那边是 `#mma`、在 store 那边是 `#blocked1`）；
// `dot_op` 按 kWidth 收一维、parent 由单元的 mma 槽位现拼（和 `dp_price._kw_grid` 同一条）。
//
//===--------------------------------------------------------------------===//
#ifndef TRITONHCUGPU_LAYOUTDPGRAPH_H
#define TRITONHCUGPU_LAYOUTDPGRAPH_H

#include "TritonHCUGPUTransforms/LayoutDPCore.h"
#include "TritonHCUGPUTransforms/LayoutDPBridge.h"

#include "mlir/IR/BuiltinOps.h"

#include <map>
#include <string>
#include <vector>

namespace layoutdp {

struct GraphBuildResult {
  Graph graph;
  //: `单元 key -> 槽位名`（调试/对账用；槽位名是给 JSON 用的稳定串）
  std::map<std::string, std::vector<std::string>> slotNames;
  //: `槽位名 -> 这一类里的全部 IR value`（布局回写要按**类**改类型：视图/跨 encoding
  //: 合并之后，一个布局变量对应好几个 value）。
  std::map<std::string, std::vector<mlir::Value>> classValues;
  //: `槽位名 -> 该类的代表 encoding`（回写时沿用 CTALayout）。
  std::map<std::string, mlir::Attribute> classLike;
  //: `IR value -> 产出它的单元 key`（成员 op 的结果）。回写时"这个 value 该听谁的份"
  //: 就是查这张表：消费者那一侧的要求不写进 IR，只由收尾 pass 插 convert。
  //: （`mlir::Value` 没有 `operator<`，所以用 `DenseMap` 不用 `std::map`。）
  llvm::DenseMap<mlir::Value, std::string> valueUnit;
  size_t nOps = 0, nDecide = 0, nSmem = 0, nTransparent = 0, nDelete = 0,
         nOther = 0;
  size_t nViewShared = 0;              //: 被并成一个布局变量的 value 个数
  std::vector<std::string> warnings;   //: 认不出的 encoding 之类
};

//: 从 MLIR 模块建决策图。`topK` = 每个槽位保留的候选数（0 = 全域，和离线 `--top-k` 同义）。
GraphBuildResult buildGraphFromIR(mlir::ModuleOp mod, const PriceTable &price,
                                  const LabelTable &labels, unsigned topK);

} // namespace layoutdp

#endif // TRITONHCUGPU_LAYOUTDPGRAPH_H
