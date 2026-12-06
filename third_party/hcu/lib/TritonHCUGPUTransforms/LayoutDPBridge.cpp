//===- LayoutDPBridge.cpp - encoding 属性 <-> 价签 -----------------------===//
#include "TritonHCUGPUTransforms/LayoutDPBridge.h"

#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include <cstdlib>
#include <cstdio>

using namespace mlir;
using namespace mlir::triton::gpu;

namespace layoutdp {

namespace {

std::vector<int64_t> toVec(ArrayRef<unsigned> xs) {
  std::vector<int64_t> out;
  out.reserve(xs.size());
  for (unsigned x : xs)
    out.push_back(static_cast<int64_t>(x));
  return out;
}

//: 取 `CTALayout`：DP 的自变量里没有它，回写时沿用原属性那一份。
CTAEncodingAttr ctaOf(Attribute enc) {
  if (auto a = dyn_cast<BlockedEncodingAttr>(enc))
    return a.getCTALayout();
  if (auto a = dyn_cast<AMDMfmaEncodingAttr>(enc))
    return a.getCTALayout();
  if (auto a = dyn_cast<SwizzledSharedEncodingAttr>(enc))
    return a.getCTALayout();
  if (auto a = dyn_cast<SliceEncodingAttr>(enc))
    return ctaOf(a.getParent());
  return CTAEncodingAttr{};
}

} // namespace

bool fieldsOfEncoding(Attribute enc, std::string &family, Fields &fields) {
  if (auto a = dyn_cast<BlockedEncodingAttr>(enc)) {
    family = "blocked";
    fields["size_per_thread"] = toVec(a.getSizePerThread());
    fields["threads_per_warp"] = toVec(a.getThreadsPerWarp());
    fields["warps_per_cta"] = toVec(a.getWarpsPerCTA());
    fields["order"] = toVec(a.getOrder());
    return true;
  }
  if (auto a = dyn_cast<AMDMfmaEncodingAttr>(enc)) {
    family = "amd_mfma";
    fields["warps_per_cta"] = toVec(a.getWarpsPerCTA());
    fields["instr_shape"] = toVec(a.getInstrShape());
    fields["is_transposed"] = {a.getIsTransposed() ? 1 : 0};
    return true;
  }
  if (auto a = dyn_cast<DotOperandEncodingAttr>(enc)) {
    family = "dot_op";
    fields["op_idx"] = {static_cast<int64_t>(a.getOpIdx())};
    fields["k_width"] = {static_cast<int64_t>(a.getKWidth())};
    return true;
  }
  if (auto a = dyn_cast<SwizzledSharedEncodingAttr>(enc)) {
    family = "swizzled_shared";
    fields["vec"] = {static_cast<int64_t>(a.getVec())};
    fields["per_phase"] = {static_cast<int64_t>(a.getPerPhase())};
    fields["max_phase"] = {static_cast<int64_t>(a.getMaxPhase())};
    fields["order"] = toVec(a.getOrder());
    return true;
  }
  if (auto a = dyn_cast<SliceEncodingAttr>(enc)) {
    //: `#ttg.slice<{dim, parent}>` 只是 parent 的一个视图（一维地址/索引张量）。
    //: 它的数据布局就是 parent 的布局沿 `dim` 切片，所以**价跟着 parent 走**。
    //: 不递归的话，索引类 kernel（int32 的 topk/attention 索引搬运）的 load/store
    //: 槽位全是"encoding 认不出"，DP 报 INF、只能整条回退到 compiler。
    return fieldsOfEncoding(a.getParent(), family, fields);
  }
  return false;
}

std::string labelOfEncoding(Attribute enc, const LabelTable &tbl) {
  std::string family;
  Fields fields;
  if (!fieldsOfEncoding(enc, family, fields))
    return "";
  //: `dot_op` 的价签里带 `@parent`，而 parent 是**另一条 mma 候选的价签**
  //: （枚举时 `enumerate_dot_op` 直接拼 `label(parent)`）。所以这里要先递归算出
  //: 父 mma 的价签，再拼上去 —— 不拼的话永远查不到（`#n` 那一档尤其明显）。
  if (family == "dot_op") {
    auto dot = cast<DotOperandEncodingAttr>(enc);
    std::string parent = labelOfEncoding(dot.getParent(), tbl);
    if (parent.empty())
      return "";
    auto it = tbl.byFields.find(fieldsKey(family, fields));
    if (it == tbl.byFields.end())
      return "";
    //: `byFields` 是按**字段**建的，而 48 条 `dot_op` 价签的字段只有 `(op_idx, k_width)`
    //: 两个 —— 于是这张表里"dot_op 的 base"存的是**最后一条带 `@parent` 的全名**。
    //: 直接用会拼出 `dop_op_0_k_w4@A@B` 这种查不到的价签（实测就是这个）。
    //: 所以要先把 base 里的 `@parent` 剥掉，再接当前算出来的 parent。
    std::string base = it->second;
    auto at = base.find('@');
    if (at != std::string::npos)
      base = base.substr(0, at);
    return base + "@" + parent;
  }
  auto it = tbl.byFields.find(fieldsKey(family, fields));
  if (it != tbl.byFields.end())
    return it->second;
  //: 精确键查不到时**按表里的字段逐个比**（表是权威）。为什么需要这条兜底：
  //: 查询侧是从 MLIR 属性读出来的（`unsigned`/`bool`），表侧是从 `common/layouts.py`
  //: 的枚举读出来的（Python `int`/`bool`）——同一个字段两边类型不完全一样时精确键会
  //: 永远对不上（`amd_mfma` 就是这么挂的）。按"表里的每个字段都在查询里有且相等"来比，
  //: 查询侧多一个/少一个字段都不影响，也不会指错候选（表里字段组合是唯一的）。
  for (const auto &kv : tbl.byLabel) {
    if (kv.second.family != family)
      continue;
    bool ok = !kv.second.fields.empty();
    for (const auto &f : kv.second.fields) {
      auto q = fields.find(f.first);
      if (q == fields.end() || q->second != f.second) {
        ok = false;
        break;
      }
    }
    if (ok && !kv.first.empty() && kv.first.find('@') == std::string::npos)
      return kv.first;
  }
  if (std::getenv("FLAGTREE_NICETREE_DP_DEBUG"))
    fprintf(stderr, "[nice-tree-dp]         查不到价签: key=%s（表里 %zu 条）\n",
            fieldsKey(family, fields).c_str(), tbl.byFields.size());
  return "";
}

Attribute encodingOfLabel(Attribute like, const std::string &label,
                          const LabelTable &tbl) {
  auto it = tbl.byLabel.find(label);
  if (it == tbl.byLabel.end())
    return {};
  const LabelInfo &info = it->second;
  MLIRContext *ctx = like.getContext();
  auto get = [&](const std::string &k) -> std::vector<int64_t> {
    auto f = info.fields.find(k);
    return f == info.fields.end() ? std::vector<int64_t>() : f->second;
  };
  auto getU = [&](const std::string &k) -> SmallVector<unsigned> {
    SmallVector<unsigned> out;
    for (int64_t v : get(k))
      out.push_back(static_cast<unsigned>(v));
    return out;
  };
  auto get1 = [&](const std::string &k) -> unsigned {
    auto v = get(k);
    return v.empty() ? 0u : static_cast<unsigned>(v[0]);
  };
  CTAEncodingAttr cta = ctaOf(like);
  //: **rank 门**：价签的 rank 必须和 CTALayout 的 rank 一致，否则
  //: `BlockedEncodingAttr::get` 会直接 assert（"BlockedEncodingAttr and CTALayout's
  //: fields must have the same rank"）。vLLM MoE 的偏移量/索引链里有一批**由 2-D
  //: blocked 派生的 1-D slice**：`fieldsOfEncoding` 会递归拿到 parent 的 rank-2 字段，
  //: 但那个值的 CTALayout 是 rank-1 —— 这类槽位不该改，返回空让调用方跳过。
  auto rankOk = [&](const std::vector<int64_t> &rankField) {
    if (!cta || rankField.empty())
      return true;
    return cta.getCTAsPerCGA().size() == rankField.size();
  };
  if (info.family == "blocked") {
    if (!rankOk(get("size_per_thread")))
      return {};
    return BlockedEncodingAttr::get(ctx, getU("size_per_thread"),
                                    getU("threads_per_warp"),
                                    getU("warps_per_cta"), getU("order"), cta);
  }
  if (info.family == "swizzled_shared") {
    if (!rankOk(get("order")))
      return {};
    return SwizzledSharedEncodingAttr::get(ctx, get1("vec"), get1("per_phase"),
                                           get1("max_phase"), getU("order"), cta);
  }
  if (info.family == "amd_mfma") {
    if (!rankOk(get("warps_per_cta")))
      return {};
    auto mfmaLike = dyn_cast<AMDMfmaEncodingAttr>(like);
    unsigned version = mfmaLike ? mfmaLike.getVersion() : 3u;
    SmallVector<unsigned> tiles;
    if (mfmaLike)
      tiles.assign(mfmaLike.getTilesPerWarp().begin(),
                   mfmaLike.getTilesPerWarp().end());
    unsigned bits = mfmaLike ? mfmaLike.getElementBitWidth() : 32u;
    return AMDMfmaEncodingAttr::get(ctx, version, getU("warps_per_cta"),
                                    getU("instr_shape"), get1("is_transposed") != 0,
                                    cta, tiles, bits);
  }
  if (info.family == "dot_op") {
    //: parent 从价签后缀（`...#mma_war22_ins161616_is_False`）里取回来。
    auto at = label.find('@');
    if (at == std::string::npos)
      return {};
    auto parentLabel = label.substr(at + 1);
    //: 父属性用"当前属性里那个 parent"当模板（沿用 version/CTA/tilesPerWarp）。
    Attribute likeParent;
    if (auto dot = dyn_cast<DotOperandEncodingAttr>(like))
      likeParent = dot.getParent();
    Attribute parent = encodingOfLabel(likeParent ? likeParent : like,
                                       parentLabel, tbl);
    if (!parent)
      return {};
    return DotOperandEncodingAttr::get(ctx, get1("op_idx"), parent,
                                       get1("k_width"));
  }
  return {};
}

} // namespace layoutdp
