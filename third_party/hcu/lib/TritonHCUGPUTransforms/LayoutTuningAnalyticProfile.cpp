#include "TritonHCUGPUTransforms/LayoutTuningAnalyticProfile.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>

namespace layoutdp {
namespace {
bool fields(const llvm::json::Object *object, std::initializer_list<llvm::StringRef> names) {
  if (!object || object->size() != names.size()) return false;
  for (auto name : names) if (!object->get(name)) return false;
  return true;
}
bool textField(const llvm::json::Object *object, llvm::StringRef key) {
  auto value = object->getString(key);
  return value && !value->empty();
}
// LLVM's JSON object representation drops duplicate keys. Scan the already
// parsed valid document as well, decoding string keys so escaped duplicates
// are rejected too. Primitive syntax has already been checked by the parser.
class UniqueKeys {
  llvm::StringRef text;
  size_t pos = 0;
  void space() { while (pos < text.size() && llvm::isSpace(text[pos])) ++pos; }
  llvm::StringRef stringToken() {
    auto begin = pos++;
    while (pos < text.size()) {
      if (text[pos++] == '"') break;
      if (text[pos-1] == '\\') ++pos;
    }
    return text.slice(begin, pos);
  }
  bool value(unsigned depth) {
    if (depth > 64) return false;
    space();
    if (text[pos] == '{') {
      ++pos; space(); std::set<std::string> keys;
      while (text[pos] != '}') {
        auto token = stringToken();
        auto key = llvm::json::parse(token);
        if (!key) { llvm::consumeError(key.takeError()); return false; }
        if (!keys.insert(key->getAsString()->str()).second) return false;
        space(); ++pos;
        if (!value(depth+1)) return false;
        space(); if (text[pos] == ',') { ++pos; space(); } else break;
      }
      ++pos;
    } else if (text[pos] == '[') {
      ++pos; space();
      while (text[pos] != ']') {
        if (!value(depth+1)) return false;
        space(); if (text[pos] == ',') { ++pos; space(); } else break;
      }
      ++pos;
    } else if (text[pos] == '"') stringToken();
    else while (pos < text.size() && text[pos] != ',' && text[pos] != '}' && text[pos] != ']' && !llvm::isSpace(text[pos])) ++pos;
    return true;
  }
public:
  explicit UniqueKeys(llvm::StringRef text) : text(text) {}
  bool check() { return value(0); }
};

llvm::json::Object capacity(const EarlyHardwareProfile &p, int64_t warps,
    int64_t words, int64_t shared, llvm::ArrayRef<int64_t> grid) {
  llvm::json::Object row{{"schema", "early-residency-estimate-v1"}, {"available", false},
      {"profile_payload_sha256", p.payloadSHA256}, {"is_hardware_occupancy_measurement", false},
      {"timing_calculated", false}};
  auto fail = [&](llvm::StringRef reason) { row["failure"] = reason.str(); return std::move(row); };
  auto r = [&](const char *name) { return p.resources.at(name); };
  if (warps < 1 || warps > 32 || (warps & (warps-1)) || words < 0 || shared < 0 || grid.size() != 3)
    return fail("invalid warp, pressure, shared size or grid");
  __int128 ctas = 1;
  for (auto n : grid) { if (n < 0) return fail("negative grid extent"); ctas *= n; if (ctas > INT64_MAX) return fail("grid overflow"); }
  int64_t threads = warps * p.waveSize;
  if (threads > r("max_threads_per_cta")) return fail("CTA thread count exceeds hardware limit");
  auto round = [](__int128 n, int64_t q) { return ((n+q-1)/q)*q; };
  __int128 regWave = round(__int128(words)*p.waveSize, r("register_allocation_words_per_wave"));
  __int128 regCTA = regWave*warps;
  __int128 sharedCTA = round(shared, r("shared_allocation_bytes_per_cta"));
  if (regCTA > INT64_MAX || sharedCTA > INT64_MAX) return fail("resource allocation overflow");
  std::map<std::string,int64_t> limits{
      {"cta_limit", r("max_ctas_per_cu")}, {"wave_limit", r("max_waves_per_cu")/warps},
      {"register_limit", regCTA ? r("register_words_per_cu")/int64_t(regCTA) : r("max_ctas_per_cu")},
      {"shared_limit", sharedCTA ? r("shared_bytes_per_cu")/int64_t(sharedCTA) : r("max_ctas_per_cu")}};
  int64_t resident = std::numeric_limits<int64_t>::max();
  for (auto &entry : limits) resident = std::min(resident, entry.second);
  __int128 slots128 = __int128(resident)*r("compute_units");
  if (slots128 > INT64_MAX) return fail("resident slot overflow");
  int64_t slots = int64_t(slots128), count = int64_t(ctas);
  int64_t rounds = count && slots ? int64_t((ctas+slots-1)/slots) : 0;
  int64_t last = count && slots ? (count-1)%slots+1 : 0;
  llvm::json::Object caps; llvm::json::Array limiting;
  for (auto &entry : limits) { caps[entry.first] = entry.second; if (entry.second == resident) limiting.push_back(entry.first); }
  row["available"] = resident > 0 || count == 0;
  row["capacity_limits"] = std::move(caps); row["limiting_resources"] = std::move(limiting);
  row["threads_per_cta"] = threads; row["register_words_per_wave"] = int64_t(regWave);
  row["register_words_per_cta"] = int64_t(regCTA); row["shared_bytes_per_cta"] = int64_t(sharedCTA);
  row["resident_ctas_per_cu"] = resident; row["resident_waves_per_cu"] = resident*warps;
  row["grid_ctas"] = count; row["active_cus_upper_bound"] = resident ? std::min(count,r("compute_units")) : 0;
  row["concurrent_cta_slots"] = slots; row["minimum_residency_rounds"] = rounds;
  row["last_round_ctas"] = last; row["last_round_slot_utilization"] = slots ? double(last)/slots : 0.;
  row["last_round_active_cus_upper_bound"] = std::min(last,r("compute_units"));
  row["assumptions"] = "per-CU pooled capacity; given SSA pressure; no per-SIMD allocation or scheduler simulation";
  return row;
}
} // namespace

bool uniqueEarlyJSONKeys(llvm::StringRef payload) {
  // The service profile reader validates JSON syntax and its payload limit.
  return UniqueKeys(payload).check();
}

bool readEarlyHardwareProfile(llvm::StringRef payload, llvm::StringRef target,
    bool allowAssumptions, EarlyHardwareProfile &profile, std::string &reason) {
  auto reject = [&](llvm::StringRef message) { reason = message.str(); return false; };
  if (payload.empty() || payload.size() > 1048576) return reject("profile payload size invalid");
  auto parsed = llvm::json::parse(payload);
  if (!parsed) { llvm::consumeError(parsed.takeError()); return reject("invalid profile JSON"); }
  if (!UniqueKeys(payload).check()) return reject("duplicate JSON key or profile nesting limit exceeded");
  auto *doc = parsed->getAsObject();
  if (!fields(doc,{"schema","target","wave_size","parameters","resources","calibration"}) ||
      doc->getString("schema") != "early-analytic-hardware-v1" || !textField(doc,"target"))
    return reject("profile schema/fields invalid");
  profile.target = doc->getString("target")->str();
  if (!target.empty() && target != profile.target) return reject("hardware target mismatch");
  auto wave = doc->getInteger("wave_size");
  if (!wave || (*wave != 32 && *wave != 64) || (profile.target == "gfx936" && *wave != 64))
    return reject("invalid wave size; gfx936 requires Wave64");
  profile.waveSize = *wave;
  struct Parameter { const char *name,*unit,*domain; };
  static constexpr Parameter parameters[] = {
      {"global_bandwidth","byte/ns","device"}, {"global_latency","ns","wave"}, {"global_batch_interval","ns","wave"},
      {"local_compute_rate","element/ns","CU"}, {"local_compute_latency","ns","wave"},
      {"wave_exchange_bandwidth","byte/ns","CU"}, {"wave_exchange_latency","ns","wave"},
      {"shared_bandwidth","byte/ns","CU"}, {"shared_latency","ns","wave"}, {"barrier_latency","ns","CTA"}};
  auto *prices = doc->getObject("parameters");
  if (!prices || prices->size() != std::size(parameters)) return reject("parameter fields invalid");
  for (auto spec : parameters) {
    auto *entry = prices->getObject(spec.name);
    if (!fields(entry,{"value","unit","domain","status","source","conditions"}) ||
        entry->getString("unit") != spec.unit || entry->getString("domain") != spec.domain)
      return reject("parameter schema or unit/domain mismatch");
    auto state = entry->getString("status");
    if (!state || (*state != "measured" && *state != "documented" && *state != "assumption"))
      return reject("unknown parameter cannot score");
    if (*state == "assumption" && !allowAssumptions) return reject("assumptions require explicit fixture/development mode");
    auto value = entry->getNumber("value"); auto *conditions = entry->getObject("conditions");
    if (!value || !std::isfinite(*value) || *value <= 0 || !textField(entry,"source") || !conditions || conditions->empty())
      return reject("parameter positive value, source and conditions required");
    profile.parameters[spec.name] = *value;
  }
  static constexpr const char *resources[] = {"compute_units","max_waves_per_cu","max_ctas_per_cu",
      "max_threads_per_cta","register_words_per_cu","register_allocation_words_per_wave",
      "shared_bytes_per_cu","shared_allocation_bytes_per_cta","memory_segment_bytes"};
  auto *caps = doc->getObject("resources");
  if (!caps || caps->size() != std::size(resources)) return reject("resource fields invalid");
  for (auto name : resources) {
    auto *entry = caps->getObject(name);
    if (!fields(entry,{"value","status","source"}) || !textField(entry,"source")) return reject("resource fields/source invalid");
    auto state = entry->getString("status"); auto value = entry->getInteger("value");
    if (!value || *value <= 0 || !state || (*state != "measured" && *state != "documented" && *state != "assumption"))
      return reject("resource positive integer and status required");
    if (*state == "assumption" && !allowAssumptions) return reject("resource assumptions require explicit fixture/development mode");
    profile.resources[name] = *value;
  }
  if (profile.resources["max_threads_per_cta"] < profile.waveSize) return reject("CTA limit smaller than a wave");
  auto *calibration = doc->getObject("calibration");
  if (!fields(calibration,{"source_commit","device","compiler","raw_samples_sha256"}) ||
      !textField(calibration,"source_commit") || !textField(calibration,"device") || !textField(calibration,"compiler"))
    return reject("calibration source identity required");
  auto hash = calibration->getString("raw_samples_sha256");
  if (!hash || hash->size() != 64 || !llvm::all_of(*hash,[](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }))
    return reject("raw sample SHA256 required");
  llvm::SHA256 sha; sha.update(payload); profile.payloadSHA256 = llvm::toHex(sha.final(),true);
  return true;
}

static llvm::json::Object estimateCapacity(const llvm::json::Object &layoutReport,
    const EarlyHardwareProfile *validated, llvm::StringRef profileJSON,
    llvm::ArrayRef<int64_t> grid, bool allowAssumptions) {
  llvm::json::Object result{{"schema","early-resource-scenarios-v1"}, {"available",false},
      {"alternatives_are_additive",false}, {"kernel_time_available",false}};
  auto fail = [&](llvm::StringRef message) { result["failure"] = message.str(); return std::move(result); };
  if (layoutReport.getString("schema") != "early-layout-plan-v1" ||
      layoutReport.getString("pipeline_stage") != layoutTuningStage ||
      !layoutReport.getBoolean("available").value_or(false)) return fail("complete early layout report required");
  auto target = layoutReport.getString("target");
  if (!target || !target->starts_with("hip:")) return fail("HIP target required");
  EarlyHardwareProfile parsed;
  if (!validated) {
    std::string reason;
    if (!readEarlyHardwareProfile(profileJSON, target->drop_front(4),
                                  allowAssumptions, parsed, reason))
      return fail(reason);
    validated = &parsed;
  }
  const auto &profile = *validated;
  auto architecture = target->drop_front(4);
  if (!architecture.empty() && profile.target != architecture)
    return fail("hardware target mismatch");
  if (layoutReport.getInteger("wave_size") != profile.waveSize) return fail("module/profile wave mismatch");
  auto warps = layoutReport.getInteger("num_warps");
  if (!warps || *warps < 1 || *warps > 32 || (*warps & (*warps-1))) return fail("invalid warp count");
  if (*warps*profile.waveSize > profile.resources.at("max_threads_per_cta")) return fail("CTA thread count exceeds hardware limit");
  if (grid.size() != 3) return fail("explicit three-dimensional grid required");
  __int128 count = 1;
  for (auto n : grid) {
    if (n < 0) return fail("negative grid extent");
    count *= n;
    if (count > INT64_MAX) return fail("grid overflow");
  }
  bool boundGrid = false;
  if (auto *context = layoutReport.getObject("execution_context")) {
    boundGrid = context->getNumber("execution_grid_known").value_or(0.) == 1.;
    if (boundGrid) {
      std::array<const char *,3> axes{"execution_grid_x", "execution_grid_y", "execution_grid_z"};
      for (unsigned i = 0; i < 3; ++i)
        if (context->getNumber(axes[i]) != double(grid[i])) return fail("capacity grid disagrees with bound execution context");
    }
  }
  auto *resources = layoutReport.getObject("resources");
  if (!warps || !resources || resources->getString("schema") != "early-ssa-pressure-v1" ||
      !resources->getBoolean("available").value_or(false) ||
      resources->getBoolean("is_hardware_register_count") != false) return fail("complete early SSA pressure report required");
  auto *shared = resources->getObject("shared_plan");
  if (!shared || shared->getString("schema") != "early-shared-scenarios-v1" ||
      !shared->getBoolean("available").value_or(false) ||
      shared->getBoolean("implementation_committed") != false || shared->getBoolean("alternatives_are_additive") != false)
    return fail("explicit conditional shared strategy report required");
  auto *scenarios = shared->getArray("scenarios");
  if (!scenarios || scenarios->empty()) return fail("nonempty shared scenario list required");
  llvm::json::Object rows; std::set<std::string> names;
  bool allValid = true;
  for (auto &value : *scenarios) {
    auto *scenario = value.getAsObject();
    if (!scenario) return fail("invalid shared scenario");
    auto name = scenario->getString("name"); auto bytes = scenario->getInteger("allocated_bytes");
    if (!name || name->empty() || !names.insert(name->str()).second || !bytes || *bytes < 0)
      return fail("shared scenario names/size invalid");
    for (auto packing : {"packed","unpacked"}) {
      auto words = resources->getInteger(std::string(packing)+"_peak_words_per_thread");
      if (!words || *words < 0) return fail("nonnegative pressure integer required");
      auto row = capacity(profile,*warps,*words,*bytes,grid);
      allValid &= row.getBoolean("available").value_or(false);
      row["shared_strategy"] = name->str(); row["packing"] = packing;
      row["conditional_on_current_early_types_and_backend_strategy"] = true;
      row["backend_consistency_validated"] = scenario->getBoolean("backend_consistency_validated").value_or(false);
      rows[std::string(packing)+":"+name->str()] = std::move(row);
    }
  }
  result["available"] = true;
  result["all_scenarios_feasible"] = allValid;
  result["profile_payload_sha256"] = profile.payloadSHA256;
  result["grid_source"] = boundGrid ? "bound_execution_context" : "explicit_capacity_grid";
  result["input_sha256"] = layoutReport.get("input_sha256") ? *layoutReport.get("input_sha256") : llvm::json::Value(nullptr);
  result["scenarios"] = std::move(rows);
  return result;
}

llvm::json::Object estimateEarlyCapacity(const llvm::json::Object &layoutReport,
    llvm::StringRef profileJSON, llvm::ArrayRef<int64_t> grid, bool allowAssumptions) {
  return estimateCapacity(layoutReport, nullptr, profileJSON, grid, allowAssumptions);
}

llvm::json::Object estimateEarlyCapacity(const llvm::json::Object &layoutReport,
    const EarlyHardwareProfile &profile, llvm::ArrayRef<int64_t> grid) {
  return estimateCapacity(layoutReport, &profile, "", grid, false);
}
} // namespace layoutdp
