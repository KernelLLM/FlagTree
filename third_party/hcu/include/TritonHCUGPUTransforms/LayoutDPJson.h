//===- LayoutDPJson.h - 价表 / 决策图 JSON 的装载 --------------------------===//
//
// `export_prices.py`（价）与 `export_graph.py`（图）产出的 JSON 转成 `LayoutDPCore` 的
// 结构体。**pass 和离线对拍工具共用这一份装载代码**：同一段代码在
// `op_microbench/dpcore/main.cpp` 里能被本地编译并跑出和 `dp.py` 一致的最优价，
// 所以"接进编译器之后数变了"只可能是**图建错了**，不会是装载错了。
//
// 只依赖 `llvm::Support/JSON.h`（不碰 MLIR），因此：
//   * pass 里直接用（`NiceTreeLayoutDP.cpp`）；
//   * 离线用 `op_microbench/scripts/build_dpcore.sh` 编成一个独立可执行。
//
//===--------------------------------------------------------------------===//
#ifndef TRITONHCUGPU_LAYOUTDPJSON_H
#define TRITONHCUGPU_LAYOUTDPJSON_H

#include "TritonHCUGPUTransforms/LayoutDPCore.h"

#include "llvm/Support/JSON.h"

#include <optional>
#include <string>

namespace layoutdp {

//: `label_fields[label]` = 这个价签对应的候选（`common/layouts.py` 的枚举结果）。
//: 这是 IR 里的 **encoding 属性** 和**价签字符串**之间的唯一桥梁：
//: 属性 -> 字段 -> 价签（拿 seed），价签 -> 字段 -> 属性（回写）。
struct LabelInfo {
  std::string family;
  std::map<std::string, std::vector<int64_t>> fields;
  std::string parent;                 // 只有 `dot_op` 有（父 mma 的价签）
};

struct LabelTable {
  std::map<std::string, LabelInfo> byLabel;
  //: `fieldsKey(family, fields) -> label`（反查；`#n` 撞名靠字段区分）
  std::map<std::string, std::string> byFields;
};

//: 字段的规范化键（键名排序 + 值用逗号连），撞名时用来唯一确定一个候选。
std::string fieldsKey(const std::string &family,
                      const std::map<std::string, std::vector<int64_t>> &fields);

//: 读文件并解析成 JSON（失败时把原因写到 stderr 并返回 `nullopt`）。
std::optional<llvm::json::Value> parseJsonFile(const std::string &path);

//: `[op, 族, 寄存器侧|null, 价签, ns]` 等摊平数组 -> `PriceTable`。
PriceTable priceTableFromJson(const llvm::json::Value &doc);

//: 价表 JSON 的 `label_fields` -> `LabelTable`。
LabelTable labelTableFromJson(const llvm::json::Value &doc);

//: `units / edges / owner_of / label_family` -> `Graph`。
Graph graphFromJson(const llvm::json::Value &doc);

//: `Graph` -> 同一套 schema 的 JSON（pass 侧 `--dump-graph` 用；和 `export_graph.py`
//: 的输出结构一致，可以直接 diff）。
llvm::json::Value graphToJson(const Graph &graph, const llvm::json::Object *meta);

} // namespace layoutdp

#endif // TRITONHCUGPU_LAYOUTDPJSON_H
