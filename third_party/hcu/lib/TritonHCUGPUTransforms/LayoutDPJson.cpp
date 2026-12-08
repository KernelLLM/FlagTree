//===- LayoutDPJson.cpp - 价表 / 决策图 JSON 的装载 ------------------------===//
#include "TritonHCUGPUTransforms/LayoutDPJson.h"

#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

namespace layoutdp {

namespace {

//: 字符串数组（缺字段 / 类型不对都当空数组 —— JSON 是自家工具产的，宽容一点）。
std::vector<std::string> strArray(const json::Value *v) {
  std::vector<std::string> out;
  if (auto *arr = v ? v->getAsArray() : nullptr)
    for (const auto &e : *arr)
      if (auto s = e.getAsString())
        out.push_back(s->str());
  return out;
}

std::vector<int64_t> intArray(const json::Value *v) {
  std::vector<int64_t> out;
  if (auto *arr = v ? v->getAsArray() : nullptr)
    for (const auto &e : *arr)
      if (auto n = e.getAsInteger())
        out.push_back(*n);
  return out;
}

std::string str(const json::Object *o, StringRef key) {
  if (!o)
    return "";
  if (auto s = o->getString(key))
    return s->str();
  return "";
}

//: `Value` -> 字符串（不是字符串就是 `""`）。写成 helper 而不是
//: `getAsString().value_or("")`：LLVM 14 的 `getAsString()` 返回 `llvm::Optional`
//: 而不是 `std::optional`，没有 `value_or` —— 这一层要能跨 LLVM 版本编
//: （HCU 用的是 hcu-llvm22，本地对拍用 14/19 都试过）。
std::string optStr(const json::Value &v) {
  if (auto s = v.getAsString())
    return s->str();
  return "";
}

bool optBool(const json::Object *o, StringRef key) {
  if (!o)
    return false;
  if (auto b = o->getBoolean(key))
    return *b;
  return false;
}

} // namespace

std::optional<json::Value> parseJsonFile(const std::string &path) {
  auto buf = MemoryBuffer::getFile(path);
  if (!buf) {
    errs() << "[layoutdp] 读不了 " << path << ": " << buf.getError().message()
           << "\n";
    return std::nullopt;
  }
  auto parsed = json::parse((*buf)->getBuffer());
  if (!parsed) {
    errs() << "[layoutdp] 解析不了 " << path << ": " << toString(parsed.takeError())
           << "\n";
    return std::nullopt;
  }
  return std::move(*parsed);
}

std::string fieldsKey(const std::string &family,
                      const std::map<std::string, std::vector<int64_t>> &fields) {
  std::string out = family;
  for (const auto &kv : fields) {          // std::map 已经按名字排好序
    out += "|";
    out += kv.first;
    out += "=";
    for (size_t i = 0; i < kv.second.size(); ++i) {
      if (i)
        out += ",";
      out += std::to_string(kv.second[i]);
    }
  }
  return out;
}

LabelTable labelTableFromJson(const json::Value &doc) {
  LabelTable out;
  auto obj = doc.getAsObject();
  auto *lf = obj->getObject("label_fields");
  if (!lf)
    return out;
  for (const auto &kv : *lf) {
    auto *rec = kv.second.getAsObject();
    if (!rec)
      continue;
    LabelInfo info;
    info.family = str(rec, "family");
    if (auto *fields = rec->getObject("fields"))
      for (const auto &f : *fields) {
        std::vector<int64_t> vals;
        //: `amd_mfma` 的 `is_transposed` 在 `common/layouts.py` 里是 **bool**，
        //: 落到 JSON 就是 `false`/`true`（不是数组）。只认数组的话这一条会存成空向量，
        //: 于是 `byFields` 的键 `...|is_transposed=` 和查询时的 `...|is_transposed=0`
        //: **永远对不上** —— 症状是 mma 槽位的 seed 查不出来（域空 → DP 不可行）。
        if (auto *arr = f.second.getAsArray()) {
          for (const auto &e : *arr)
            if (auto n = e.getAsInteger())
              vals.push_back(*n);
        } else if (auto b = f.second.getAsBoolean()) {
          vals.push_back(*b ? 1 : 0);
        } else if (auto n = f.second.getAsInteger()) {
          vals.push_back(*n);
        }
        info.fields[f.first.str()] = std::move(vals);
      }
    info.parent = str(rec, "parent");
    out.byFields[fieldsKey(info.family, info.fields)] = kv.first.str();
    out.byLabel[kv.first.str()] = std::move(info);
  }
  return out;
}

PriceTable priceTableFromJson(const json::Value &doc) {
  PriceTable p;
  auto obj = doc.getAsObject();
  if (auto *meta = obj->getObject("meta"))
    p.shape = intArray(meta->get("shape"));
  if (auto f = obj->getNumber("negative_floor"))
    p.negativeFloor = *f;
  //: `axis_source`: `op -> 族 -> "T5"/"P5B"`（哪些 `(op,族)` 是价表里的真轴）
  if (auto *as = obj->getObject("axis_source"))
    for (const auto &kv : *as) {
      std::set<std::string> fams;
      if (auto *fam = kv.second.getAsObject())
        for (const auto &f : *fam) {
          fams.insert(f.first.str());
          p.axisKind[kv.first.str()][f.first.str()] =
              optStr(f.second);
        }
      p.axisSource[kv.first.str()] = std::move(fams);
    }
  if (auto *pa = obj->getObject("primary_axis"))
    for (const auto &kv : *pa)
      p.primaryAxis[kv.first.str()] = optStr(kv.second);
  if (auto *ph = obj->getObject("phase_of"))
    for (const auto &kv : *ph)
      p.phaseOf[kv.first.str()] = optStr(kv.second);
  if (auto *ra = obj->getArray("reg_axes"))
    for (const auto &e : *ra)
      if (auto *pair = e.getAsArray(); pair && pair->size() == 2)
        p.regAxes.insert({optStr((*pair)[0]),
                          optStr((*pair)[1])});
  //: `tt.dot` 绝对价的单价 + 每条 mma 价签的 `[wM, wN, iM, iN]`（见 `axisValueOf`）。
  if (auto u = obj->getNumber("mma_unit_ns"))
    p.mmaUnitNs = *u;
  if (auto *ml = obj->getObject("mma_layout"))
    for (const auto &kv : *ml)
      if (auto v = intArray(&kv.second); v.size() >= 4)
        p.mmaLayout[kv.first.str()] = std::move(v);
  if (auto *lf = obj->getObject("label_family"))
    for (const auto &kv : *lf)
      p.labelFamily[kv.first.str()] = optStr(kv.second);
  //: `族 -> [价签]`：pass 侧按 encoding 定族之后取候选集合。
  if (auto *dm = obj->getObject("domains"))
    for (const auto &kv : *dm) {
      std::vector<std::string> labs;
      if (auto *arr = kv.second.getAsArray())
        for (const auto &e : *arr)
          if (auto s = e.getAsString())
            labs.push_back(s->str());
      p.domains[kv.first.str()] = std::move(labs);
    }
  //: anchors：`[op, 族, 寄存器侧|null, 价签, ns]`
  if (auto *arr = obj->getArray("anchors"))
    for (const auto &e : *arr) {
      auto *row = e.getAsArray();
      if (!row || row->size() < 5)
        continue;
      std::string reg = optStr((*row)[2]);
      if (auto n = (*row)[4].getAsNumber())
        p.anchors[{optStr((*row)[0]),
                   optStr((*row)[1]), reg,
                   optStr((*row)[3])}] = *n;
    }
  if (auto *ae = obj->getObject("anchor_coverage"))
    for (const auto &kv : *ae)
      if (auto n = kv.second.getAsInteger())
        p.anchorCoverage[kv.first.str()] = *n;
  if (auto *re = obj->getObject("anchor_ref_elems"))
    for (const auto &kv : *re)
      if (auto n = kv.second.getAsInteger())
        p.anchorRefElems[kv.first.str()] = *n;
  //: `anchor_fields`：`价签 -> {spt/tw/wp/order: [..]}`（`blocked` 的四维投影，
  //: `PriceTable.anchorFields`）。缺这个键时 `widthFactor` 恒 1.0 —— 旧表照常回放。
  if (auto *af = obj->getObject("anchor_fields"))
    for (const auto &kv : *af) {
      if (auto *flds = kv.second.getAsObject())
        for (const auto &f : *flds)
          p.anchorFields[kv.first.str()][f.first.str()] =
              intArray(&f.second);
    }
  //: ---- 老表的兜底：`label_fields` 就是同一份四维投影 --------------------------
  //:
  //: 按维价的路径（`coverDimsOf` / `instrPerWaveOf` / `rungKeyOf`）要的是
  //: `价签 -> {spt/tpw/wpc/order}`。远端那张表**没有** `anchor_fields` 这个键，
  //: 于是这些修正全部空转：`spt` 在标量 `coverage`（三个数组的连乘）里被约掉，
  //: DP 会给一个 **4 元素**的 1-D store 挑 `spt=128`（实测 62us → 451us）。
  //: 缺 `anchor_fields` 时从 `label_fields` 里补 `blocked` 的那四维，语义与
  //: 导出侧写出来的完全一致；不补的话只有"新表"才享受得到按维价。
  if (p.anchorFields.empty()) {
    if (auto *lf = obj->getObject("label_fields"))
      for (const auto &kv : *lf) {
        auto *rec = kv.second.getAsObject();
        if (!rec || str(rec, "family") != "blocked")
          continue;
        auto *fields = rec->getObject("fields");
        if (!fields)
          continue;
        for (const auto &f : *fields) {
          const std::string name = f.first.str();
          if (name != "size_per_thread" && name != "threads_per_warp" &&
              name != "warps_per_cta" && name != "order")
            continue;
          p.anchorFields[kv.first.str()][name] = intArray(&f.second);
        }
      }
  }
  //: 宽度罚项的两个常数（`width_ref`）。放在 JSON 里是为了**不重编**就能调参：
  //: 层二拟合出新值只改表。缺键时用头文件里的默认值（同 `prices.WIDTH_*`）。
  if (auto *wr = obj->getObject("width_ref")) {
    if (auto n = wr->getInteger("ref_elems"); n && *n > 0)
      p.widthRefElems = *n;
    if (auto a = wr->getNumber("alpha"); a && *a >= 0.0)
      p.widthAlpha = *a;
  }
  //: ---- 2-D `blocked` 的"每条访存指令价"分档表 + 参考波数（见 `PriceTable::RungTable`）----
  //:
  //: `rung`：`{"op|族": {"entries": [[contigBytes, adjLanes, rows(带符号), ns], ...],
  //:                    "ns": 兜底价, "calib": 校正比}, ...}`。
  //: **缺这个键 = 老口径**（只认锚点 + 标量波数），所以现在表里没有它时行为一字不变。
  if (auto *rg = obj->getObject("rung"))
    for (const auto &kv : *rg) {
      auto *spec = kv.second.getAsObject();
      if (!spec)
        continue;
      PriceTable::RungTable t;
      if (auto *arr = spec->getArray("entries"))
        for (const auto &e : *arr) {
          auto *row = e.getAsArray();
          if (!row || row->size() < 4)
            continue;
          std::array<double, 4> v{};
          bool ok = true;
          for (size_t i = 0; i < 4; ++i)
            if (auto n = (*row)[i].getAsNumber())
              v[i] = *n;
            else
              ok = false;
          if (ok)
            t.entries.push_back(v);
        }
      if (auto n = spec->getNumber("ns"))
        t.fallbackNs = *n;
      if (auto c = spec->getNumber("calib"))
        p.rungCalib[kv.first.str()] = *c;
      if (!t.empty())
        p.rungs[kv.first.str()] = std::move(t);
    }
  if (auto n = obj->getInteger("rung_elem_bytes"); n && *n > 0)
    p.rungElemBytes = *n;
  //: `价签 -> 参考波数`（锚点那块 tile 上每线程要发几条指令）。缺键时按老标量口径折算。
  if (auto *arw = obj->getObject("anchor_ref_waves"))
    for (const auto &kv : *arw)
      if (auto n = kv.second.getAsInteger())
        p.anchorRefWaves[kv.first.str()] = *n;
  //: cells：`[phase, [[族,价签], ...], ns]`
  if (auto *arr = obj->getArray("cells"))
    for (const auto &e : *arr) {
      auto *row = e.getAsArray();
      if (!row || row->size() < 3)
        continue;
      std::vector<std::pair<std::string, std::string>> pairs;
      if (auto *ps = (*row)[1].getAsArray())
        for (const auto &pe : *ps)
          if (auto *pair = pe.getAsArray(); pair && pair->size() == 2)
            pairs.emplace_back(optStr((*pair)[0]),
                               optStr((*pair)[1]));
      if (auto n = (*row)[2].getAsNumber())
        p.cells[cellKey(optStr((*row)[0]), pairs)] = *n;
    }
  //: convert：`[src族, src价签, dst族, dst价签, ns]`
  if (auto *arr = obj->getArray("convert"))
    for (const auto &e : *arr) {
      auto *row = e.getAsArray();
      if (!row || row->size() < 5)
        continue;
      if (auto n = (*row)[4].getAsNumber())
        p.convert[{optStr((*row)[0]),
                   optStr((*row)[1]),
                   optStr((*row)[2]),
                   optStr((*row)[3])}] = *n;
    }
  return p;
}

Graph graphFromJson(const json::Value &doc) {
  Graph g;
  auto obj = doc.getAsObject();
  if (auto *arr = obj->getArray("units"))
    for (const auto &e : *arr) {
      auto *u = e.getAsObject();
      Unit unit;
      unit.key = str(u, "key");
      unit.op = str(u, "op");
      unit.ins = strArray(u->get("ins"));
      unit.outs = strArray(u->get("outs"));
      std::string mmaSlot = str(u, "mma_slot");
      if (auto *slots = u->getArray("slots"))
        for (const auto &se : *slots) {
          auto *s = se.getAsObject();
          Slot slot;
          slot.value = str(s, "value");
          slot.seed = str(s, "seed");
          slot.cands = strArray(s->get("cands"));
          if (!mmaSlot.empty() && slot.value == mmaSlot)
            unit.mmaSlot = static_cast<int>(unit.slots.size());
          unit.slots.push_back(std::move(slot));
        }
      if (auto *members = u->getArray("members"))
        for (const auto &me : *members) {
          auto *mo = me.getAsObject();
          Member m;
          m.op = str(mo, "op");
          std::string kind = str(mo, "kind");
          m.kind = kind == "zero" ? Member::Zero
                   : kind == "hole" ? Member::Hole
                                    : Member::Priced;
          m.inLoop = optBool(mo, "in_loop");
          if (auto r = mo->getString("reg")) {
            m.hasReg = true;
            m.reg = r->str();
          }
          if (auto *terms = mo->getArray("terms"))
            for (const auto &te : *terms) {
              auto *to = te.getAsObject();
              Term t;
              t.axis = str(to, "axis");
              t.seed = str(to, "seed");
              t.shape = intArray(to->get("shape"));
              t.isKw = str(to, "kind") == "kw";
              std::string slot = str(to, "slot");
              t.slot = -1;
              for (size_t i = 0; i < unit.slots.size(); ++i)
                if (unit.slots[i].value == slot) {
                  t.slot = static_cast<int>(i);
                  break;
                }
              m.terms.push_back(std::move(t));
            }
          unit.members.push_back(std::move(m));
        }
      g.units.push_back(std::move(unit));
    }
  if (auto *arr = obj->getArray("edges"))
    for (const auto &e : *arr)
      if (auto *row = e.getAsArray(); row && row->size() == 2)
        g.edges[optStr((*row)[0])].push_back(
            optStr((*row)[1]));
  if (auto *oo = obj->getObject("owner_of"))
    for (const auto &kv : *oo)
      g.ownerOf[kv.first.str()] = optStr(kv.second);
  return g;
}

json::Value graphToJson(const Graph &graph, const json::Object *meta) {
  json::Object root;
  if (meta)
    root["meta"] = json::Object(*meta);
  json::Array units;
  for (const Unit &u : graph.units) {
    json::Object o;
    o["key"] = u.key;
    o["op"] = u.op;
    json::Array ins, outs;
    for (const auto &t : u.ins)
      ins.push_back(t);
    for (const auto &t : u.outs)
      outs.push_back(t);
    o["ins"] = std::move(ins);
    o["outs"] = std::move(outs);
    o["mma_slot"] = (u.mmaSlot >= 0 && static_cast<size_t>(u.mmaSlot) < u.slots.size())
                        ? json::Value(u.slots[u.mmaSlot].value)
                        : json::Value(nullptr);
    json::Array slots;
    for (const Slot &s : u.slots) {
      json::Array cands;
      for (const auto &c : s.cands)
        cands.push_back(c);
      slots.push_back(json::Object{{"value", s.value},
                                   {"seed", s.seed},
                                   {"cands", std::move(cands)}});
    }
    o["slots"] = std::move(slots);
    json::Array members;
    for (const Member &m : u.members) {
      json::Object mo;
      mo["op"] = m.op;
      mo["kind"] = m.kind == Member::Zero ? "zero"
                   : m.kind == Member::Hole ? "hole"
                                            : "priced";
      mo["in_loop"] = m.inLoop;
      if (m.hasReg)
        mo["reg"] = m.reg;
      json::Array terms;
      for (const Term &t : m.terms) {
        json::Object to;
        to["axis"] = t.axis;
        to["seed"] = t.seed;
        json::Array shp;
        for (int64_t d : t.shape)
          shp.push_back(d);
        to["shape"] = std::move(shp);
        to["kind"] = t.isKw ? "kw" : "var";
        to["slot"] = (t.slot >= 0 && static_cast<size_t>(t.slot) < u.slots.size())
                         ? json::Value(u.slots[t.slot].value)
                         : json::Value(nullptr);
        terms.push_back(std::move(to));
      }
      mo["terms"] = std::move(terms);
      members.push_back(std::move(mo));
    }
    o["members"] = std::move(members);
    units.push_back(std::move(o));
  }
  root["units"] = std::move(units);
  json::Array edges;
  for (const auto &kv : graph.edges)
    for (const auto &v : kv.second)
      edges.push_back(json::Array{json::Value(kv.first), json::Value(v)});
  root["edges"] = std::move(edges);
  json::Object owner;
  for (const auto &kv : graph.ownerOf)
    owner[kv.first] = kv.second;
  root["owner_of"] = std::move(owner);
  return json::Value(std::move(root));
}

} // namespace layoutdp
