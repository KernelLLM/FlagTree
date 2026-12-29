// Serialization and value identity shared by profile readers and score reports.
#pragma once

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/JSON.h"
#include <map>
#include <set>
#include <string>

namespace layoutdp::scoring {

using Object = llvm::json::Object;
using Array = llvm::json::Array;
using IDs = std::set<int64_t>;
using Rows = std::map<int64_t,const Object *>;

inline std::string encode(const llvm::json::Value &value) {
  std::string result; llvm::raw_string_ostream out(result); out << value; out.flush(); return result;
}
inline std::string digest(llvm::StringRef value) {
  llvm::SHA256 hash; hash.update(value); return llvm::toHex(hash.final(),true);
}
inline bool fields(const Object *row, std::initializer_list<llvm::StringRef> keys,
            std::initializer_list<llvm::StringRef> optional = {}) {
  if (!row) return false;
  size_t size = keys.size();
  for (auto key : optional) size += bool(row->get(key));
  if (row->size() != size) return false;
  for (auto key : keys) if (!row->get(key)) return false;
  return true;
}
inline Array indices(const IDs &values) { Array result; for (auto value : values) result.push_back(value); return result; }
inline std::string typeKey(const Object &value) {
  return (value.getArray("shape") ? "tensor:" : "scalar:") +
      value.getString("element_type").value_or(value.getString("type").value_or("")).str();
}
inline std::string serviceKey(const Object &node, const Rows &values) {
  std::string result = node.getString("operation")->str() + "|";
  bool first = true;
  for (auto &v : *node.getArray("inputs")) {
    if (!first) result += ","; first = false; result += typeKey(*values.at(*v.getAsInteger()));
  }
  result += "->"; first = true;
  for (auto &v : *node.getArray("outputs")) {
    if (!first) result += ","; first = false; result += typeKey(*values.at(*v.getAsInteger()));
  }
  return result;
}

} // namespace layoutdp::scoring
