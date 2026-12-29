// Parse closed schemas before constructing any scheduling state.

#include "BufferAddressing.h"
#include "../LayoutTuningRegionPricing.h"
#include "../LayoutTuningServiceEvidence.h"
#include "../LayoutTuningInstructionPricing.h"
#include "../LayoutTuningSemanticLocalPricing.h"
#include "TritonHCUGPUTransforms/LayoutTuningServiceDemand.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutExecutionContext.h"
#include "../LayoutTuningControlFlowAPI.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"
#include "triton/Tools/Sys/GetEnv.hpp"
#include <numeric>

namespace layoutdp::scoring {

bool readPrivateBufferRevisitPrices(const Object *doc, Profile &profile) {
  if (!fields(doc, {"source", "cases"}) || doc->getString("source").value_or("").empty())
    return false;
  auto *cases = doc->getArray("cases");
  if (!cases || cases->empty())
    return false;
  PrivateBufferRevisitPrices prices;
  prices.source = doc->getString("source")->str();
  for (const auto &entry : *cases) {
    auto *row = entry.getAsObject();
    if (!fields(row, {"grid_ctas", "warps", "lane_bytes", "private_bytes", "saved_device_fraction"}))
      return false;
    auto grid = row->getInteger("grid_ctas"), waves = row->getInteger("warps");
    auto width = row->getInteger("lane_bytes"), bytes = row->getInteger("private_bytes");
    auto saved = row->getNumber("saved_device_fraction");
    if (!grid || *grid <= 0 || !waves || *waves <= 0 || !width || *width <= 0 ||
        !bytes || *bytes <= 0 || !saved || !std::isfinite(*saved) || *saved < 0. || *saved > 1.)
      return false;
    if (!prices.savedDeviceFraction.emplace(PrivateBufferRevisitPrices::Key{*grid, *waves, *width, *bytes},
                                            *saved).second)
      return false;
  }
  profile.privateBufferRevisit = std::move(prices);
  profile.containsAssumptions = true;
  return true;
}

bool readSharedBatchPrices(const Object *doc, Profile &p) {
  if (!fields(doc, {"source", "model", "parameters", "anchors"}) ||
      doc->getString("source").value_or("").empty() ||
      doc->getString("model") != "bank_work_with_batch_startup")
    return false;
  const auto *parameters = doc->getObject("parameters");
  const auto *anchors = doc->getArray("anchors");
  if (!fields(parameters, {"read", "write"}) || !anchors || anchors->empty() ||
      anchors->size() > 200)
    return false;
  auto positive = [](std::optional<double> value) {
    return value && std::isfinite(*value) && *value > 0.;
  };
  for (bool read : {false, true}) {
    const auto *row = parameters->getObject(read ? "read" : "write");
    if (!fields(row, {"ns_per_bank_work", "issue_floor_ns"}))
      return false;
    auto bank = row->getNumber("ns_per_bank_work");
    auto issue = row->getNumber("issue_floor_ns");
    if (!positive(bank) || !positive(issue))
      return false;
    p.synchronousBatchSlopes[read] = {*bank, *issue};
  }
  for (const auto &entry : *anchors) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"direction", "waves", "lane_bytes", "bank_rounds",
                      "one_packet_ns", "four_packets_ns", "max_packets_per_wave"}))
      return false;
    auto direction = row->getString("direction");
    auto waves = row->getInteger("waves"), width = row->getInteger("lane_bytes");
    auto rounds = row->getInteger("bank_rounds");
    auto maxPackets = row->getInteger("max_packets_per_wave");
    auto one = row->getNumber("one_packet_ns"), four = row->getNumber("four_packets_ns");
    bool longNarrowRead = width == 2 && direction == "read";
    int packetLimit = width == 1 || longNarrowRead ? 256 : 64;
    if (!direction || (*direction != "read" && *direction != "write") ||
        !waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
        !width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
        !rounds || !llvm::is_contained({1, 2, 4, 8, 16}, *rounds) ||
        !maxPackets || *maxPackets < 4 || *maxPackets > packetLimit ||
        !positive(one) || !positive(four) || *four < *one ||
        !p.synchronousBatchAnchors
             .emplace(SharedBatchKey{*direction == "read", *width, *rounds, *waves},
                      SharedBatchAnchor{*one, *four, *maxPackets})
             .second)
      return false;
  }
  return true;
}

bool readExchangePrices(const Object *doc, Profile &p) {
  if (!fields(doc, {"source", "lds", "wave"}) &&
      !fields(doc, {"source", "lds", "wave", "synchronous_cta_batch"}) &&
      !fields(doc, {"source", "lds", "wave", "synchronous_cta_batch",
                    "i8_mmac_consumers"}))
    return false;
  auto source = doc->getString("source");
  auto *lds = doc->getArray("lds"), *wave = doc->getArray("wave");
  if (!source || source->empty() || !lds || !wave || lds->size() > 50 ||
      wave->size() > 4 || (lds->empty() && wave->empty())) return false;
  auto price = [](const Object &row) -> std::optional<ExchangePrice> {
    auto issue = row.getNumber("issue_ns"), completion = row.getNumber("completion_ns");
    auto source = row.getString("source");
    if (!source || source->empty() || !issue || !std::isfinite(*issue) || *issue <= 0 ||
        !completion || !std::isfinite(*completion) || *completion <= 0) return std::nullopt;
    return ExchangePrice{*issue, *completion};
  };
  for (const auto &entry : *lds) {
    auto *row = entry.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "bank_rounds", "issue_ns", "completion_ns", "source"}))
      return false;
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes"), rounds = row->getInteger("bank_rounds");
    auto value = price(*row);
    if (!direction || (*direction != "read" && *direction != "write") ||
        !width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
        !rounds ||
        (!llvm::is_contained({1, 2, 4, 8}, *rounds) &&
         !(*width == 4 && llvm::is_contained({16, 32}, *rounds))) || !value ||
        !p.sharedExchange.emplace(SharedExchangeKey{*direction == "read", *width, *rounds}, *value).second)
      return false;
  }
  for (const auto &entry : *wave) {
    auto *row = entry.getAsObject();
    if (!fields(row, {"mechanism", "issue_ns", "completion_ns", "source"})) return false;
    auto kind = row->getString("mechanism");
    auto value = price(*row);
    if (!kind || !llvm::is_contained({"lane_alu", "dpp", "ds_swizzle", "ds_bpermute"}, *kind) ||
        !value || !p.waveExchange.emplace(kind->str(), *value).second) return false;
    if (p.reductionLocalPricing)
      p.waveExchangeProvenance.emplace(kind->str(), row->getString("source")->str());
  }
  if (doc->get("synchronous_cta_batch") &&
      !readSharedBatchPrices(doc->getObject("synchronous_cta_batch"), p))
    return false;
  if (doc->get("i8_mmac_consumers")) {
    const auto *matrix = doc->getObject("i8_mmac_consumers");
    if ((!fields(matrix, {"source", "waves"}) &&
         !fields(matrix, {"source", "waves", "narrow_lds_shared_issue"})) ||
        matrix->getString("source").value_or("").empty())
      return false;
    const auto *wavePrices = matrix->getArray("waves");
    if (!wavePrices || wavePrices->empty() || wavePrices->size() > 4)
      return false;
    for (const auto &entry : *wavePrices) {
      const auto *row = entry.getAsObject();
      if (!fields(row, {"waves_per_cta", "pack_word_ns", "matrix_ns"}))
        return false;
      auto waves = row->getInteger("waves_per_cta");
      auto pack = row->getNumber("pack_word_ns");
      auto mmac = row->getNumber("matrix_ns");
      if (!waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
          !pack || !std::isfinite(*pack) || *pack <= 0 ||
          !mmac || !std::isfinite(*mmac) || *mmac <= 0 ||
          !p.i8MmacConsumers.emplace(*waves, MmacConsumerPrice{*pack, *mmac}).second)
        return false;
    }
    if (matrix->get("narrow_lds_shared_issue")) {
      const auto *issue = matrix->getObject("narrow_lds_shared_issue");
      if ((!fields(issue, {"source", "ns_per_read"}) &&
           !fields(issue, {"source", "ns_per_read", "wait_window"})) ||
          issue->getString("source").value_or("").empty())
        return false;
      auto ns = issue->getNumber("ns_per_read");
      if (!ns || !std::isfinite(*ns) || *ns <= 0)
        return false;
      p.narrowLdsSharedIssueNs = *ns;
      if (issue->get("wait_window")) {
        const auto *window = issue->getObject("wait_window");
        if (!fields(window, {"source", "credits", "read_issue_ns", "return_tail_ns"}) ||
            window->getString("source").value_or("").empty())
          return false;
        auto cap = window->getInteger("credits");
        auto interval = window->getNumber("read_issue_ns");
        const auto *tails = window->getObject("return_tail_ns");
        if (!cap || *cap < 1 || *cap > 64 || !interval || !std::isfinite(*interval) ||
            *interval <= 0. || !fields(tails, {"1", "2", "4", "8"}))
          return false;
        LdsCreditProfile credit{*cap, *interval, {}};
        for (int64_t rounds : {1, 2, 4, 8}) {
          auto tail = tails->getNumber(std::to_string(rounds));
          if (!tail || !std::isfinite(*tail) || *tail < 0.)
            return false;
          credit.returnTailNs[rounds] = *tail;
        }
        p.narrowLdsCredits = std::move(credit);
      }
    }
  }
  p.exchangeSource = source->str();
  return true;
}

bool readMemoryPrices(const Array &rows, MemoryPrices &prices, llvm::StringRef path,
                      std::string &error) {
  auto fail = [&](llvm::StringRef reason) {
    error = (llvm::Twine(path) + ": " + reason).str();
    return false;
  };
  for (const auto &entry : rows) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "issue_interval_ns",
                      "completion_anchor_ns", "issue_prefix_ns", "source"}))
      return fail("invalid memory service fields");
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes");
    auto interval = row->getNumber("issue_interval_ns");
    auto completion = row->getNumber("completion_anchor_ns");
    auto source = row->getString("source");
    auto *prefix = row->getArray("issue_prefix_ns");
    if (!direction || (*direction != "load" && *direction != "store") ||
        !width || *width < 1 || *width > 16 || (*width & (*width - 1)) ||
        !interval || !std::isfinite(*interval) || *interval <= 0 ||
        !completion || !std::isfinite(*completion) || *completion < 0 ||
        !source || source->empty() || !prefix || prefix->empty() || prefix->size() > 16)
      return fail("invalid memory service value or provenance");
    MemoryPrice price{*interval, *completion, {}};
    for (const auto &point : *prefix) {
      auto time = point.getAsNumber();
      if (!time || !std::isfinite(*time) ||
          (price.issuePrefix.empty() ? *time != 0 : *time < price.issuePrefix.back()))
        return fail("memory issue prefix must start at zero and be nondecreasing");
      price.issuePrefix.push_back(*time);
    }
    if (!prices.emplace(std::make_pair(*direction == "store", *width),
                                std::move(price)).second)
      return fail("duplicate memory direction/width");
  }
  return true;
}

bool readBufferPrices(const Array &rows, BufferPrices &prices) {
  for (const auto &entry : rows) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "batch_endpoints", "source"}))
      return false;
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes");
    auto *batches = row->getArray("batch_endpoints");
    if (!direction || (*direction != "load" && *direction != "store") ||
        !width || *width < 1 || *width > 16 || !llvm::isPowerOf2_64(*width) ||
        !batches || batches->empty() || batches->size() > 6 ||
        row->getString("source").value_or("").empty())
      return false;
    for (const auto &batch : *batches) {
      const auto *endpoint = batch.getAsObject();
      if (!fields(endpoint, {"packets", "issue_ns", "completion_ns"}))
        return false;
      auto packets = endpoint->getInteger("packets");
      auto issue = endpoint->getNumber("issue_ns");
      auto completion = endpoint->getNumber("completion_ns");
      if (!packets || !llvm::is_contained({1, 2, 4, 8, 16, 32}, *packets) ||
          !issue || !completion || !std::isfinite(*issue) || !std::isfinite(*completion) ||
          *issue < 0 || *completion <= 0 || *completion < *issue ||
          !prices.emplace(std::make_tuple(*direction == "store", *width, *packets),
                          ExchangePrice{*issue, *completion}).second)
        return false;
    }
  }
  return true;
}

bool readCompactBufferPrices(const Array &rows, Profile &profile) {
  if (rows.empty() || rows.size() > 1024)
    return false;
  for (const auto &item : rows) {
    const auto *row = item.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "active_ctas_per_cu", "wave_masks", "wave_endpoints"},
                {"address_basis"}))
      return false;
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes");
    auto ctAs = row->getInteger("active_ctas_per_cu");
    auto masks = readCompactWaveMasks(row->getArray("wave_masks"));
    auto *endpoints = row->getArray("wave_endpoints");
    if (!direction || (*direction != "load" && *direction != "store") ||
        !width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
        !ctAs || *ctAs < 1 || *ctAs > 32 || !masks ||
        !endpoints || endpoints->size() != masks->size())
      return false;
    std::vector<ExchangePrice> prices;
    for (const auto &entry : *endpoints) {
      const auto *point = entry.getAsObject();
      if (!fields(point, {"issue_ns", "completion_ns"}))
        return false;
      auto issue = point->getNumber("issue_ns");
      auto completion = point->getNumber("completion_ns");
      if (!issue || !completion || !std::isfinite(*issue) ||
          !std::isfinite(*completion) || *issue < 0 || *completion <= 0 || *completion < *issue)
        return false;
      prices.push_back({*issue, *completion});
    }
    std::vector<int64_t> addressBasis;
    int64_t originPhase = 0;
    if (row->get("address_basis")) {
      const auto *basis = row->getObject("address_basis");
      if (!basisFields(basis) ||
          llvm::count_if(*masks, [](uint64_t mask) { return mask != 0; }) != 1)
        return false;
      auto proved = readBufferAddressBasis(basis, *width, 1, 1);
      auto phase = readBasisOrigin(*basis, *width);
      if (!proved || !phase || !distinctBasisAddresses(*proved))
        return false;
      addressBasis = std::move(*proved);
      originPhase = *phase;
    }
    if (!profile.compactBufferPrices.emplace(
            CompactBufferKey{*direction == "store", *width, *ctAs, std::move(*masks),
                             std::move(addressBasis), originPhase},
            std::move(prices)).second)
      return false;
  }
  return true;
}

bool readBufferReadWindows(const Object *config, Profile &profile) {
  if (!fields(config, {"source", "readiness", "cases"}, {"require_scalar_contract"}))
    return false;
  auto source = config->getString("source");
  auto readiness = config->getString("readiness");
  auto requireScalar = config->getBoolean("require_scalar_contract");
  auto *cases = config->getArray("cases");
  if (!source || source->empty() || !readiness ||
      (*readiness != "batch-drain" && *readiness != "uniform-progress") ||
      (config->get("require_scalar_contract") && !requireScalar.has_value()) ||
      !cases || cases->empty() || cases->size() > 120)
    return false;
  BufferReadWindowPrices prices{source->str(), *readiness == "batch-drain",
                               requireScalar.value_or(false), {}};
  for (const auto &entry : *cases) {
    auto *row = entry.getAsObject();
    if (!fields(row, {"grid_ctas", "waves", "packets", "words_per_segment",
                      "unique_waves", "issue_ns", "completion_ns"}))
      return false;
    auto grid = row->getInteger("grid_ctas");
    auto waves = row->getInteger("waves");
    auto packets = row->getInteger("packets");
    auto words = row->getInteger("words_per_segment");
    auto unique = row->getInteger("unique_waves");
    auto issue = row->getNumber("issue_ns");
    auto completion = row->getNumber("completion_ns");
    if (!grid || !llvm::is_contained({32, 80}, *grid) ||
        !waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
        !packets || !llvm::is_contained({8, 16, 32}, *packets) ||
        !words || !llvm::is_contained({1, 4}, *words) ||
        !unique || !llvm::is_contained({1, 2, 4, 8}, *unique) || *unique > *waves ||
        !issue || !completion || !std::isfinite(*issue) || !std::isfinite(*completion) ||
        *issue <= 0 || *completion < *issue ||
        !prices.endpoints.emplace(std::array{*grid, *waves, *packets, *words, *unique},
                                  ExchangePrice{*issue, *completion}).second)
      return false;
  }
  profile.bufferReadWindows = std::move(prices);
  return true;
}

bool readGroupedPredicateReads(const Object *config, Profile &profile) {
  if (profile.hardware.target != "gfx936" || profile.hardware.waveSize != 64 ||
      profile.hardware.resources.at("memory_segment_bytes") != 16 ||
      !fields(config, {"source", "group_lanes", "active_groups", "cases"}))
    return false;
  auto source = config->getString("source");
  auto lanes = config->getInteger("group_lanes");
  auto active = config->getInteger("active_groups");
  auto cases = config->getArray("cases");
  if (!source || source->empty() || lanes != 8 || !active ||
      *active < 0 || *active > profile.hardware.waveSize / *lanes ||
      !cases || cases->empty() ||
      cases->size() > 64)
    return false;
  GroupedPredicateReadPrices prices{{unsigned(*lanes), unsigned(*active)}, source->str(), {}};
  for (const auto &entry : *cases) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"lane_bytes", "waves_per_cta", "active_ctas_per_cu", "wave_endpoints"}))
      return false;
    auto width = row->getInteger("lane_bytes");
    auto waves = row->getInteger("waves_per_cta");
    auto ctas = row->getInteger("active_ctas_per_cu");
    auto endpoints = row->getArray("wave_endpoints");
    if ((width != 2 && width != 4) || !waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
        !ctas || *ctas < 1 || *ctas > 32 || *ctas * *waves > 40 ||
        !endpoints || endpoints->size() != size_t(*waves))
      return false;
    std::vector<ExchangePrice> perWave;
    for (const auto &value : *endpoints) {
      auto endpoint = value.getAsObject();
      if (!fields(endpoint, {"issue_ns", "completion_ns"}))
        return false;
      auto issue = endpoint->getNumber("issue_ns");
      auto completion = endpoint->getNumber("completion_ns");
      if (!issue || !completion || !std::isfinite(*issue) ||
          !std::isfinite(*completion) || *issue < 0 || *completion <= 0 ||
          *completion < *issue)
        return false;
      perWave.push_back({*issue, *completion});
    }
    if (!prices.endpoints.emplace(std::array{*width, *waves, *ctas}, std::move(perWave)).second)
      return false;
  }
  profile.groupedPredicateReads = std::move(prices);
  return true;
}

bool readScalarBF16Mask(const Object *config, Profile &profile) {
  if (profile.hardware.target != "gfx936" || profile.hardware.waveSize != 64 ||
      !fields(config, {"source", "active", "cases"}))
    return false;
  auto source = config->getString("source");
  auto active = config->getBoolean("active");
  auto *cases = config->getArray("cases");
  if (!source || source->empty() || !active || !cases || cases->empty() || cases->size() > 64)
    return false;
  ScalarBF16MaskPrices prices{source->str(), *active, {}};
  for (const auto &entry : *cases) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"waves_per_cta", "active_ctas_per_cu", "dispatch_ns",
                      "issue_ns", "completion_ns"}))
      return false;
    auto waves = row->getInteger("waves_per_cta");
    auto ctas = row->getInteger("active_ctas_per_cu");
    auto dispatch = row->getNumber("dispatch_ns");
    auto issue = row->getNumber("issue_ns");
    auto completion = row->getNumber("completion_ns");
    if (!waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
        !ctas || *ctas < 1 || *ctas > 32 || *ctas * *waves > 40 ||
        !dispatch || !issue || !completion || !std::isfinite(*dispatch) ||
        !std::isfinite(*issue) || !std::isfinite(*completion) ||
        *dispatch < 0 || *issue < 0 || *completion <= 0 || *completion < *issue ||
        !prices.endpoints.emplace(std::make_pair(*waves, *ctas),
                                  ScalarBF16MaskPrice{*dispatch, {*issue, *completion}}).second)
      return false;
  }
  profile.scalarBF16Mask = std::move(prices);
  return true;
}

bool readStaticBufferPrices(const Array *rows, Profile &profile) {
  // The profile byte limit bounds calibrated rows. Validate each geometry below.
  if (!rows || rows->empty())
    return false;
  for (const auto &item : *rows) {
    const auto *row = item.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "waves_per_cta", "packets",
                      "active_ctas_per_cu", "offsets", "wave_endpoints"}))
      return false;
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes");
    auto waves = row->getInteger("waves_per_cta");
    auto packets = row->getInteger("packets");
    auto ctas = row->getInteger("active_ctas_per_cu");
    auto *endpoints = row->getArray("wave_endpoints");
    if (!direction || (*direction != "load" && *direction != "store") ||
        !width || !waves || !packets || !ctas || *ctas < 1 || *ctas > 32 ||
        !endpoints || endpoints->size() != size_t(*waves))
      return false;
    const bool store = *direction == "store";
    auto offsets = readStaticBufferOffsets(row->getArray("offsets"), *width,
                                           *waves, *packets, store);
    if (!offsets)
      return false;
    std::vector<ExchangePrice> prices;
    for (const auto &item : *endpoints) {
      const auto *point = item.getAsObject();
      if (!fields(point, {"issue_ns", "completion_ns"}))
        return false;
      auto issue = point->getNumber("issue_ns");
      auto completion = point->getNumber("completion_ns");
      if (!issue || !completion || !std::isfinite(*issue) || !std::isfinite(*completion) ||
          *issue < 0 || *completion <= 0 || *completion < *issue)
        return false;
      prices.push_back({*issue, *completion});
    }
    StaticBufferKey key{store, *width, *waves, *packets, *ctas, std::move(*offsets)};
    if (!profile.staticBufferPrices.emplace(std::move(key), std::move(prices)).second)
      return false;
  }
  return true;
}

bool readBufferConcurrency(const Object &config, Profile &profile) {
  if (!fields(&config, {"source", "cases"},
              {"compact_cases", "static_packet_cases", "row_activity", "window_policy", "read_windows",
               "grouped_predicate_reads", "fallback_to_isolated_wave", "interpolate_resident_ctas",
               "fold_register_aliases"}))
    return false;
  auto source = config.getString("source");
  auto *cases = config.getArray("cases");
  // The profile byte limit bounds calibrated rows. Validate each geometry below.
  if (!source || source->empty() || !cases || cases->empty())
    return false;
  if (config.get("fallback_to_isolated_wave")) {
    auto fallback = config.getBoolean("fallback_to_isolated_wave");
    if (!fallback)
      return false;
    profile.fallbackToIsolatedBufferWave = *fallback;
  }
  if (config.get("interpolate_resident_ctas")) {
    auto interpolate = config.getBoolean("interpolate_resident_ctas");
    if (!interpolate)
      return false;
    profile.interpolateResidentBufferCTAs = *interpolate;
  }
  if (config.get("fold_register_aliases")) {
    auto enabled = config.getBoolean("fold_register_aliases");
    if (!enabled)
      return false;
    profile.foldRegisterAliases = *enabled;
  }
  if (config.get("window_policy")) {
    auto policy = config.getString("window_policy");
    if (!policy || !llvm::is_contained({"round-robin", "all-ctas-floor", "all-ctas-ceiling"}, *policy))
      return false;
    profile.bufferWindowPolicy = policy->str();
  }
  if (config.get("read_windows") &&
      !readBufferReadWindows(config.getObject("read_windows"), profile))
    return false;
  if (config.get("grouped_predicate_reads") &&
      !readGroupedPredicateReads(config.getObject("grouped_predicate_reads"), profile))
    return false;
  if (config.get("row_activity")) {
    const auto *scenario = config.getObject("row_activity");
    if (!fields(scenario, {"active_rows_per_64", "pattern"}))
      return false;
    auto active = scenario->getInteger("active_rows_per_64");
    auto pattern = scenario->getString("pattern");
    if (!active || !llvm::is_contained({0, 4, 16, 32, 64}, *active) ||
        !pattern || (*pattern != "cluster" && *pattern != "spread"))
      return false;
    profile.bufferRowActivity = BufferRowActivity{unsigned(*active), *pattern == "spread"};
  }
  for (const auto &entry : *cases) {
    const auto *row = entry.getAsObject();
    if (!fields(row, {"direction", "lane_bytes", "packets", "waves_per_cta",
                      "active_ctas_per_cu", "lane_pattern", "packet_order",
                      "issue_ns", "completion_ns"},
                {"packets_per_stripe", "wave_role", "address_basis", "row_prefix_columns"}))
      return false;
    auto direction = row->getString("direction");
    auto width = row->getInteger("lane_bytes");
    auto packets = row->getInteger("packets");
    auto waves = row->getInteger("waves_per_cta");
    auto concurrency = row->getInteger("active_ctas_per_cu");
    auto lanes = row->getString("lane_pattern");
    auto order = row->getString("packet_order");
    auto stripe = row->get("packets_per_stripe") ? row->getInteger("packets_per_stripe")
                                                : std::optional<int64_t>{1};
    auto role = row->get("wave_role") ? row->getString("wave_role")
                                     : std::optional<llvm::StringRef>{"all"};
    auto issue = row->getNumber("issue_ns");
    auto completion = row->getNumber("completion_ns");
    if (!direction || (*direction != "load" && *direction != "store") ||
        !width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
        !packets || !llvm::is_contained({1, 2, 4, 8, 16, 32, 64, 128}, *packets) ||
        !waves || !llvm::is_contained({1, 2, 4, 8}, *waves) ||
        !concurrency || *concurrency < 1 || *concurrency > 32 ||
        !lanes || !llvm::is_contained({"full", "prefix32", "alternating32", "zero",
                                     "alternate-waves", "alternate-packets", "last-packet-tail",
                                     "alternate-half-waves", "row-predicate", "canonical-store"}, *lanes) ||
        !order || (*order != "wave-major" && *order != "packet-major" && *order != "address-basis") ||
        !stripe || !llvm::is_contained({1, 2, 4}, *stripe) || *packets % *stripe ||
        !role ||
        !issue || !completion || !std::isfinite(*issue) || !std::isfinite(*completion) ||
        *issue < 0 || *completion <= 0 || *completion < *issue)
      return false;
    if (*packets >= 64 && *lanes != "full" &&
        (*direction != "load" || *packets != 64 || *lanes != "row-predicate"))
      return false;
    const bool rowPredicate = *lanes == "row-predicate";
    if (rowPredicate && (!profile.bufferRowActivity || *direction != "load" ||
                         *width != 2 || *order != "address-basis" || *concurrency != 1 ||
                         !llvm::is_contained({8, 16, 32, 64}, *packets)))
      return false;
    int64_t prefixColumns = 0;
    if (row->get("row_prefix_columns")) {
      auto prefix = row->getInteger("row_prefix_columns");
      if (!rowPredicate || !prefix || *prefix <= 0 || *prefix > 64)
        return false;
      prefixColumns = *prefix;
    }
    const bool canonicalStore = *lanes == "canonical-store";
    if (canonicalStore && (*direction != "store" || *order != "address-basis"))
      return false;
    std::vector<int64_t> addressBasis;
    int64_t originPhase = 0;
    unsigned canonicalWaveMask = 0;
    if (row->get("address_basis") || *order == "address-basis") {
      auto *basis = row->getObject("address_basis");
      if (*order != "address-basis" || (*lanes != "full" && !rowPredicate && !canonicalStore) ||
          *stripe != 1 || !basisFields(basis))
        return false;
      // Full loads retain physical lane, wave and packet ordering in the
      // key. A negative increment must match an exact independently measured endpoint.
      const bool signedLoad = *direction == "load" && *lanes == "full";
      auto proved = readBufferAddressBasis(basis, *width, *waves, *packets, signedLoad);
      auto phase = readBasisOrigin(*basis, *width);
      if (!proved || !phase)
        return false;
      if (canonicalStore) {
        canonicalWaveMask = canonicalStoreWaveMask(*proved, *waves);
        if (canonicalWaveMask) {
          auto lane = llvm::ArrayRef<int64_t>(*proved).take_front(6);
          auto wave = llvm::ArrayRef<int64_t>(*proved).slice(6, llvm::Log2_64(*waves));
          auto packet = llvm::ArrayRef<int64_t>(*proved).drop_front(6 + wave.size());
          std::vector<int64_t> owners(lane.begin(), lane.end());
          llvm::copy_if(wave, std::back_inserter(owners), [](int64_t delta) { return delta != 0; });
          owners.insert(owners.end(), packet.begin(), packet.end());
          if (!distinctBasisAddresses(std::move(owners)))
            return false;
        } else if (*width != 4 || *packets < 2 || *concurrency != 1 ||
                   !distinctCanonicalStoreAddresses(*proved)) {
          return false;
        }
      } else if ((*direction == "store" || rowPredicate) && !distinctBasisAddresses(*proved)) {
        return false;
      }
      originPhase = *phase;
      addressBasis = std::move(*proved);
      profile.hasBufferAddressBasis = true;
      profile.hasCanonicalStorePrices |= canonicalStore;
    }
    if (*role != bufferWaveRole(*lanes, 0, *waves, canonicalWaveMask) &&
        *role != bufferWaveRole(*lanes, *waves - 1, *waves, canonicalWaveMask))
      return false;
    BufferConcurrencyKey key{*direction == "store", *width, *packets, *waves,
                             *concurrency, lanes->str(), order->str(), *stripe,
                             role->str(), std::move(addressBasis), originPhase, prefixColumns};
    if (!profile.bufferConcurrencyPrices.emplace(std::move(key),
                                                 ExchangePrice{*issue, *completion}).second)
      return false;
  }
  // Pair exact measured endpoints once when loading the profile. Keep the
  // measured table untouched. The conservative completion floor substitutes
  // only the return endpoint and retains the owner's measured issue interval.
  if (profile.hasCanonicalStorePrices) {
    for (const auto &[key, nominal] : profile.bufferConcurrencyPrices) {
      auto reference = canonicalStoreOwnerReference(key);
      if (!reference)
        continue;
      auto full = profile.bufferConcurrencyPrices.find(*reference);
      if (full != profile.bufferConcurrencyPrices.end() &&
          full->second.completion > nominal.completion)
        profile.canonicalStoreOwnerPrices.emplace(
            key, ExchangePrice{nominal.issue, full->second.completion});
    }
  }
  profile.bufferConcurrencySource = source->str();
  if (config.get("static_packet_cases") &&
      !readStaticBufferPrices(config.getArray("static_packet_cases"), profile))
    return false;
  if (config.get("compact_cases")) {
    auto *compact = config.getArray("compact_cases");
    if (!compact || !readCompactBufferPrices(*compact, profile))
      return false;
  }
  return true;
}

bool readBufferRowCalibration(const Object *config, Profile &profile) {
  if (!fields(config, {"schema", "families"}) ||
      config->getString("schema") != "gfx936-calibrated-row-pitch-v1")
    return false;
  auto *families = config->getArray("families");
  if (!families || families->empty() || families->size() > 32)
    return false;
  for (const auto &item : *families) {
    auto *row = item.getAsObject();
    if (!fields(row, {"source", "anchors", "validation_shapes", "validation"}))
      return false;
    auto source = row->getString("source");
    auto *anchors = row->getArray("anchors");
    auto *shapes = row->getArray("validation_shapes");
    auto *validation = row->getObject("validation");
    if (!source || source->empty() || source->size() > 4096 ||
        !anchors || anchors->size() < 3 || anchors->size() > 32 ||
        !shapes || shapes->size() < 3 || shapes->size() > 32 ||
        !fields(validation, {"samples", "independent_runs", "heldout_pitches",
                             "issue_wape_pct", "issue_p90_pct",
                             "completion_wape_pct", "completion_p90_pct"}))
      return false;
    auto n = validation->getInteger("samples");
    auto runs = validation->getInteger("independent_runs");
    auto heldout = validation->getInteger("heldout_pitches");
    if (!n || !runs || !heldout || *runs < 2 || *runs > 128 ||
        *heldout != int64_t(shapes->size()) || *n < 3 * *runs * *heldout ||
        *n > 1000000)
      return false;
    auto iWape = validation->getNumber("issue_wape_pct");
    auto iP90 = validation->getNumber("issue_p90_pct");
    auto cWape = validation->getNumber("completion_wape_pct");
    auto cP90 = validation->getNumber("completion_p90_pct");
    auto within = [](std::optional<double> value, double threshold) {
      return value && std::isfinite(*value) && *value >= 0 && *value <= threshold;
    };
    // Independent family calibration acceptance, not a deployment guarantee.
    // The frozen evidence records worst pooled/cross-run and per-phase metrics.
    if (!within(iWape, 5.) || !within(cWape, 5.) ||
        !within(iP90, 10.) || !within(cP90, 10.))
      return false;

    buffer_row_calibration::Curve curve;
    curve.validation = {source->str(), *n, *runs, *heldout, *iWape, *iP90, *cWape, *cP90};
    Profile training;
    Object trainingConfig{{"source", source->str()}, {"cases", Array(*anchors)}};
    if (!readBufferConcurrency(trainingConfig, training))
      return false;
    for (const auto &[key, price] : training.bufferConcurrencyPrices) {
      auto shape = buffer_row_calibration::describe(key);
      if (!shape || !curve.addAnchor(*shape, price.issue, price.completion))
        return false;
    }
    Array geometryOnly;
    for (const auto &item : *shapes) {
      const auto *key = item.getAsObject();
      // Heldout physical geometry is admissible evidence for the window
      // support domain; heldout timing is never an interpolation knot.
      if (!key || key->get("issue_ns") || key->get("completion_ns"))
        return false;
      Object shape(*key);
      shape["issue_ns"] = 1.;
      shape["completion_ns"] = 2.;
      geometryOnly.push_back(std::move(shape));
    }
    // The isolated parser validates heldout key format. Dummy fields are
    // consumed exclusively by that parser, never by a price lookup.
    Profile geometry;
    Object geometryConfig{{"source", "heldout geometry format only"},
                          {"cases", std::move(geometryOnly)}};
    if (!readBufferConcurrency(geometryConfig, geometry))
      return false;
    for (const auto &[key, _] : geometry.bufferConcurrencyPrices) {
      auto shape = buffer_row_calibration::describe(key);
      if (!shape || !curve.addValidationShape(*shape))
        return false;
    }
    if (!curve.valid() || !curve.family())
      return false;
    auto family = *curve.family();
    if (!profile.bufferPhaseRowCurves.emplace(std::move(family), std::move(curve)).second)
      return false;
  }
  profile.hasBufferAddressBasis = true;
  return true;
}

bool readBufferPhaseSupplement(const Object *config, Profile &profile) {
  if (!fields(config, {"schema", "scenario", "source", "calibration_sha256", "cases"},
              {"row_calibration"}) ||
      config->getString("schema") != "gfx936-buffer-phase-supplement-v1")
    return false;
  auto scenario = config->getString("scenario");
  auto source = config->getString("source");
  auto sha = config->getString("calibration_sha256");
  const auto *cases = config->getArray("cases");
  if (!scenario || !llvm::is_contained({"allocation-phase-0", "allocation-phase-16",
                                         "allocation-phase-64"}, *scenario) ||
      !source || source->empty() || source->size() > 4096 || !sha || sha->size() != 64 ||
      !llvm::all_of(*sha, [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
      }) || !cases || cases->empty() || cases->size() > 256)
    return false;
  Array ordinary;
  for (const auto &entry : *cases) {
    auto *row = entry.getAsObject();
    if (!row)
      return false;
    auto waves = row->getInteger("waves_per_cta");
    if (!waves)
      return false;
    if (*waves == 16) {
      // The ordinary parser and the two linear models keep W <= 8.
      // Only an independently assayed dense one-packet read/write is
      // permitted in W16. A store requires an explicitly measured grid.
      auto direction = row->getString("direction");
      auto grid = row->get("grid_ctas") ? row->getInteger("grid_ctas")
                                        : std::optional<int64_t>(0);
      if (!fields(row, {"direction", "lane_bytes", "packets", "waves_per_cta",
                        "active_ctas_per_cu", "lane_pattern", "packet_order",
                        "issue_ns", "completion_ns"}, {"packets_per_stripe", "wave_role", "grid_ctas"}) ||
          !direction || (*direction != "load" && *direction != "store") ||
          !grid || (row->get("grid_ctas") && (*grid < 1 || *grid > 80)) ||
          (*direction == "store" && !*grid) || row->getInteger("lane_bytes") != 16 ||
          row->getInteger("packets") != 1 || row->getInteger("active_ctas_per_cu") != 1 ||
          row->getString("lane_pattern") != "full" ||
          row->getString("packet_order") != "wave-major" ||
          (row->get("packets_per_stripe") && row->getInteger("packets_per_stripe") != 1) ||
          (row->get("wave_role") && row->getString("wave_role") != "all"))
        return false;
      auto issue = row->getNumber("issue_ns"), completion = row->getNumber("completion_ns");
      if (!issue || !completion || !std::isfinite(*issue) || !std::isfinite(*completion) ||
          *issue <= 0 || *completion < *issue)
        return false;
      BufferConcurrencyKey key{*direction == "store", 16, 1, 16, 1,
                               "full", "wave-major", 1, "all", {}, 0, 0};
      if (!profile.bufferPhaseSupplementPrices.emplace(
              BufferPhaseSupplementKey{std::move(key), *grid},
              ExchangePrice{*issue, *completion}).second)
        return false;
      continue;
    }
    auto pattern = row->getString("lane_pattern");
    auto order = row->getString("packet_order");
    if (!pattern || (*pattern != "full" && *pattern != "zero") ||
        !order || (row->get("wave_role") && row->getString("wave_role") != "all") ||
        row->get("row_prefix_columns"))
      return false;
    // A zero or single-packet ordinary template has only one canonical
    // supplemental key. Native lookups can still normalize either order.
    if ((*pattern == "zero" || row->getInteger("packets") == 1) &&
        *order == "packet-major")
      return false;
    if (*pattern == "zero" && (row->getString("direction") != "load" ||
                               *order != "wave-major"))
      return false;
    auto issue = row->getNumber("issue_ns");
    if (!issue || *issue <= 0)
      return false;
    ordinary.push_back(Object(*row));
  }
  if (!ordinary.empty()) {
    // Reuse the complete old exact key validator with an isolated price
    // table. No optional policies, canonical owners or static rows enter.
    Profile isolated;
    Object terms{{"source", source->str()}, {"cases", std::move(ordinary)}};
    if (!readBufferConcurrency(terms, isolated))
      return false;
    for (auto &[key, price] : isolated.bufferConcurrencyPrices)
      if (!profile.bufferPhaseSupplementPrices.emplace(BufferPhaseSupplementKey{key, 0}, price).second)
        return false;
    profile.hasBufferAddressBasis |= isolated.hasBufferAddressBasis;
  }
  if (config->get("row_calibration") &&
      !readBufferRowCalibration(config->getObject("row_calibration"), profile))
    return false;
  profile.bufferPhaseSupplementScenario = scenario->str();
  profile.bufferPhaseSupplementSource = source->str();
  profile.bufferPhaseSupplementCalibrationSHA = sha->str();
  return true;
}

bool readProfile(llvm::StringRef payload, bool assumptions, Profile &p, std::string &error) {
  auto fail = [&](const char *message) { error = message; return false; };
  if (payload.empty() || payload.size() > 8 * 1024 * 1024)
    return fail("service profile size invalid");
  auto parsed = llvm::json::parse(payload);
  if (!parsed) { llvm::consumeError(parsed.takeError()); return fail("invalid service profile JSON"); }
  if (!uniqueEarlyJSONKeys(payload)) return fail("duplicate service profile key or nesting limit exceeded");
  auto *doc = parsed->getAsObject();
  bool version1=doc && doc->getString("schema")=="early-analytic-service-profile-v1";
  bool version2=doc && doc->getString("schema")=="early-analytic-service-profile-v2";
  p.version3 = doc && doc->getString("schema") == "early-analytic-service-profile-v3";
  bool version3Fields = p.version3 &&
      doc->size() == size_t(6 + bool(doc->get("replicated_read_cache")) +
                           bool(doc->get("global_request_queue")) +
                           bool(doc->get("register_dependencies")) +
                           bool(doc->get("wave_issue_order")) +
                           bool(doc->get("layout_exchange")) + bool(doc->get("row_reduction")) +
                           bool(doc->get("layout_exchange_capacity_accounting")) +
                           bool(doc->get("scan_decomposition")) +
                           bool(doc->get("scratch_reuse_barriers")) +
                           bool(doc->get("shared_global_load")) +
                           bool(doc->get("shared_global_memory")) +
                           bool(doc->get("shared_buffer_read")) +
                           bool(doc->get("loop_buffer_address_capacity")) +
                           bool(doc->get("scalar_memory")) +
                           bool(doc->get("symbolic_tensor_loads")) +
                           bool(doc->get("scalar_load_branch")) +
                           bool(doc->get("scalar_load_branch_mixture")) +
                           bool(doc->get("valid_uniform_buffer_translation")) +
                           bool(doc->get("indirect_buffer_read_reuse")) +
                           bool(doc->get("omit_indirect_buffer_device_service")) +
                           bool(doc->get("omit_grid_invariant_buffer_device_service")) +
                           bool(doc->get("account_grid_invariant_buffer_device_service_once")) +
                           bool(doc->get("private_buffer_revisit_device_service")) +
                           bool(doc->get("repeated_grid")) +
                           bool(doc->get("compact_forwarding_tasks")) +
                           bool(doc->get("periodic_memory_geometry")) +
                           bool(doc->get("ready_resource_order")) +
                           bool(doc->get("refine_global_memory_order")) +
                           bool(doc->get("cta_turnover_floor")) +
                           bool(doc->get("structural_service_demand")) +
                           bool(doc->get("structural_wave_exposure")) +
                           bool(doc->get("structural_ready_window")) +
                           bool(doc->get("structural_mmac_windows")) +
                           bool(doc->get("buffer_store_drain")) +
                           bool(doc->get("buffer_memory")) +
                           bool(doc->get("buffer_concurrency")) +
                           bool(doc->get("global_buffer_linear_pricing")) +
                           bool(doc->get("buffer_phase_supplement")) +
                           bool(doc->get("global_buffer_workload_sensitivity")) +
                           bool(doc->get("semantic_local_pricing")) +
                           bool(doc->get("launch_argument_pricing")) +
                           bool(doc->get("layout_region_pricing")) +
                           bool(doc->get("control_flow_scenarios")) +
                           bool(doc->get("reduction_local_pricing")) +
                           bool(doc->get("layout_opt_policy"))) &&
      doc->get("hardware_profile") && doc->get("semantic_services") &&
      doc->get("compute_partitioning") && doc->get("global_memory") &&
      doc->get("store_consumer_waves");
  if ((!version1 && !version2 && !p.version3) ||
      (version1 && !fields(doc,{"schema","hardware_profile","semantic_services"})) ||
      (version2 && !fields(doc,{"schema","hardware_profile","semantic_services","compute_partitioning"})) ||
      (p.version3 && !version3Fields) ||
      !doc->getObject("hardware_profile"))
    return fail("service profile schema/fields invalid");
  if (!readEarlyHardwareProfile(encode(*doc->get("hardware_profile")), "",
                                assumptions, p.hardware, error))
    return false;
  auto structural = doc->getString("structural_service_demand");
  if (doc->get("structural_service_demand")) {
    if (!assumptions ||
        (structural != "rank-only-v1" && structural != "rank-only-v2-mmac"))
      return fail("structural service demand requires an explicit rank-only scenario");
    p.serviceDemand = true;
  }
  if (doc->get("structural_wave_exposure")) {
    if (!p.serviceDemand || doc->getString("structural_wave_exposure") != "bw1000-issue-dependency-v1" ||
        p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        p.hardware.resources.at("compute_units") != 80)
      return fail("wave exposure requires a structural BW1000 Wave64 profile");
    p.waveExposure = true;
  }
  if (doc->get("structural_ready_window")) {
    if (!p.waveExposure || doc->getString("structural_ready_window") != "scf-ssa-first-result-v1")
      return fail("structured readiness requires the BW1000 wave exposure profile");
    p.readyWindow = true;
  }
  if (structural == "rank-only-v2-mmac") {
    p.structuralMmacWindows.emplace();
    if (!readEarlyMmacWindowProfile(doc->getObject("structural_mmac_windows"),
                                    p.hardware, *p.structuralMmacWindows, error))
      return false;
  } else if (doc->get("structural_mmac_windows")) {
    return fail("structural_mmac_windows requires the rank-only-v2-mmac profile");
  }
  if (doc->get("cta_turnover_floor")) {
    auto *row = doc->getObject("cta_turnover_floor");
    if (!fields(row, {"ns_per_grid_cta", "minimum_grid_ctas", "maximum_grid_ctas",
                      "source", "status"}) ||
        p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        p.hardware.resources.at("compute_units") != 80)
      return fail("invalid CTA turnover profile scope");
    auto price = row->getNumber("ns_per_grid_cta");
    auto first = row->getInteger("minimum_grid_ctas");
    auto last = row->getInteger("maximum_grid_ctas");
    auto source = row->getString("source");
    if (!price || *price <= 0 || !first || !last || *first <= 0 || *last < *first ||
        !std::isfinite(*price * *last) || !source || source->empty() ||
        row->getString("status") != "measured")
      return fail("invalid measured CTA turnover price");
    p.ctaTurnover = CTATurnoverPrice{*price, *first, *last, source->str()};
  }
  if (doc->get("semantic_local_pricing")) {
    if (!p.version3 || !assumptions ||
        doc->getString("semantic_local_pricing") != semantic_local::mode ||
        p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        p.hardware.resources.at("compute_units") != 80)
      return fail("semantic local pricing requires an explicit gfx936 Wave64 80CU development profile");
    p.semanticLocalPricing = true;
  }
  if (doc->get("layout_region_pricing")) {
    if (!p.version3 || !assumptions ||
        doc->getString("layout_region_pricing") != region_pricing::mode ||
        p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        p.hardware.resources.at("compute_units") != 80)
      return fail("region pricing requires an explicit gfx936 Wave64 80CU development profile");
    p.regionPricing = true;
    p.containsAssumptions = true;
  }
  // The immutable profile digest binds scheduling and Python admission.
  // This switch alone never adds a price or enables a service here.
  p.unifiedPolicy = bool(doc->get("layout_opt_policy"));
  p.unifiedPolicyV2 = doc->getString("layout_opt_policy") == "unified-v2";
  if (doc->get("layout_opt_policy") &&
      (!p.version3 || !assumptions ||
       (!p.unifiedPolicyV2 && doc->getString("layout_opt_policy") != "unified-v1") ||
       p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
       p.hardware.resources.at("compute_units") != 80))
    return fail("unified-v1 or unified-v2 requires an explicit gfx936 Wave64 80CU development profile");
  if (doc->get("launch_argument_pricing")) {
    if (!p.unifiedPolicy || !assumptions)
      return fail("launch argument pricing requires unified development assumptions");
    p.launchArguments = launch_argument::readCalibration(
        doc->getObject("launch_argument_pricing"));
    if (!p.launchArguments)
      return fail("invalid launch argument warm joint calibration");
    p.containsAssumptions = true;
  }
  if (doc->get("control_flow_scenarios")) {
    if (!p.version3 || !assumptions ||
        doc->getString("control_flow_scenarios") != "cta-static-v1" ||
        p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        p.hardware.resources.at("compute_units") != 80)
      return fail("control flow scenarios require an explicit gfx936 Wave64 80CU development profile");
    p.controlFlowScenarios = true;
    p.containsAssumptions = true;
  }
  if (doc->get("reduction_local_pricing")) {
    if (!p.version3 || !assumptions ||
        doc->getString("reduction_local_pricing") != "gfx936-wave64-v1" ||
        p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        p.hardware.resources.at("compute_units") != 80)
      return fail("local reduction pricing requires an explicit gfx936 Wave64 80CU development profile");
    p.reductionLocalPricing = true;
    p.containsAssumptions = true;
  }
  auto *prices = doc->getObject("semantic_services");
  if (!prices || prices->size() > 4096) return fail("typed semantic service table required");
  // Reuse the strict hardware provenance validator for capacities. Semantic
  // services retain separate typed keys, resource domains and calibration.
  for (auto &entry : *prices) {
    auto *row = entry.second.getAsObject();
    if (entry.first.str().empty() || !fields(row,{"latency_ns","rate_elements_per_ns_cu","pipeline","status","source"}))
      return fail("invalid typed semantic service fields");
    auto latency = row->getNumber("latency_ns"), rate = row->getNumber("rate_elements_per_ns_cu");
    auto pipeline = row->getString("pipeline"), status = row->getString("status"), source = row->getString("source");
    if (!latency || !rate || !std::isfinite(*latency) || !std::isfinite(*rate) || *latency < 0 || *rate <= 0 ||
        !pipeline || pipeline->empty() || pipeline->size() > 32 ||
        !llvm::all_of(*pipeline,[](char c) { return (c >= 'a' && c <= 'z') || c == '_'; }) ||
        !source || source->empty() || !status ||
        (*status != "measured" && *status != "documented" && *status != "assumption"))
      return fail("semantic service value, pipeline or provenance invalid");
    if (*status == "assumption" && !assumptions) return fail("semantic assumptions require explicit development mode");
    p.containsAssumptions |= *status == "assumption";
    p.prices[entry.first.str()] = {*latency,*rate,pipeline->str()};
    if (p.semanticLocalPricing || p.reductionLocalPricing || p.controlFlowScenarios || p.regionPricing)
      p.semanticPriceProvenance.emplace(entry.first.str(),
                                          std::make_pair(status->str(), source->str()));
  }
  if(version2 || p.version3) {
    auto *partitioning=doc->getObject("compute_partitioning");
    if(!fields(partitioning,{"count","pipelines","status","source"}))return fail("invalid compute partition fields");
    auto count=partitioning->getInteger("count");auto status=partitioning->getString("status");
    auto source=partitioning->getString("source");auto *pipelines=partitioning->getArray("pipelines");
    if(!count || *count<1 || *count>16 || (*count&(*count-1)) || !status ||
        (*status!="measured" && *status!="documented" && *status!="assumption") ||
        !source || source->empty() || !pipelines || pipelines->empty() || pipelines->size()>32)
      return fail("invalid compute partition value/provenance");
    if(*status=="assumption" && !assumptions)return fail("compute partition assumptions require explicit development mode");
    p.containsAssumptions|=*status=="assumption";p.partitionsPerCU=*count;
    for(auto &entry:*pipelines) {
      auto name=entry.getAsString();
      if(!name || !p.partitionedPipelines.insert(name->str()).second ||
          !llvm::any_of(p.prices,[&](const auto &price){return price.second.pipeline==*name;}))
        return fail("compute partition pipeline must be unique and used by a typed service");
    }
  }
  if (p.version3) {
    auto *memory = doc->getArray("global_memory");
    auto consumerWaves = doc->getBoolean("store_consumer_waves");
    if (p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        !memory || memory->size() > 10 || !consumerWaves)
      return fail("invalid gfx936 Wave64 memory or consumer-wave policy");
    p.storeConsumerWaves = *consumerWaves;
    if (doc->get("scan_decomposition")) {
      auto enabled = doc->getBoolean("scan_decomposition");
      if (!enabled || (*enabled && !assumptions))
        return fail("scan decomposition requires a boolean and explicit development mode when enabled");
      p.scanDecomposition = *enabled;
      p.containsAssumptions |= *enabled;
    }
    if (doc->get("scratch_reuse_barriers")) {
      auto enabled = doc->getBoolean("scratch_reuse_barriers");
      if (!enabled || (*enabled && !assumptions))
        return fail("scratch reuse barrier option requires a boolean and explicit development mode when enabled");
      p.scratchReuseBarriers = *enabled;
      p.containsAssumptions |= *enabled;
    }
    if (doc->get("repeated_grid")) {
      auto enabled = doc->getBoolean("repeated_grid");
      if (!enabled)
        return fail("repeated grid option must be a boolean");
      p.repeatedGrid = *enabled;
    }
    if (doc->get("compact_forwarding_tasks")) {
      auto enabled = doc->getBoolean("compact_forwarding_tasks");
      if (!enabled || (*enabled && !assumptions))
        return fail("forwarding task compaction requires an explicit development scenario");
      p.compactForwardingTasks = *enabled;
      p.containsAssumptions |= *enabled;
    }
    if (doc->get("periodic_memory_geometry")) {
      auto enabled = doc->getBoolean("periodic_memory_geometry");
      if (!enabled)
        return fail("periodic memory geometry option must be a boolean");
      p.periodicMemoryGeometry = *enabled;
    }
    if (doc->get("ready_resource_order")) {
      auto enabled = doc->getBoolean("ready_resource_order");
      if (!enabled || (*enabled && !assumptions))
        return fail("ready-resource scheduling requires an explicit development scenario");
      p.readyResourceOrder = *enabled;
      p.containsAssumptions |= *enabled;
    }
    if (p.storeConsumerWaves && !assumptions)
      return fail("store-consumer execution scenario requires explicit development mode");
    if (!memory->empty() && !assumptions)
      return fail("global memory transfer scenario requires explicit development mode");
    p.containsAssumptions |= p.storeConsumerWaves;
    p.containsAssumptions |= !memory->empty();
    if (doc->get("replicated_read_cache")) {
      auto *cache = doc->getObject("replicated_read_cache");
      if (!fields(cache, {"bandwidth_byte_per_ns_device", "source"}) &&
          !fields(cache, {"bandwidth_byte_per_ns_device", "source", "reuse_scope"}))
        return fail("invalid replicated read cache fields");
      auto bandwidth = cache->getNumber("bandwidth_byte_per_ns_device");
      auto source = cache->getString("source");
      if (!assumptions || !bandwidth || !std::isfinite(*bandwidth) || *bandwidth <= 0 ||
          !source || source->empty())
        return fail("replicated read cache requires a development scenario and provenance");
      if (cache->get("reuse_scope")) {
        if (cache->getString("reuse_scope") != "wave_segments")
          return fail("unknown replicated read cache reuse scope");
        p.retainWaveReadSegments = true;
      }
      p.replicaReadBandwidth = *bandwidth;
      p.containsAssumptions = true;
    }
    if (doc->get("global_request_queue")) {
      const auto *queue = doc->getObject("global_request_queue");
      if (!fields(queue, {"requests_per_wave", "source"}))
        return fail("invalid global request queue fields");
      auto requests = queue->getInteger("requests_per_wave");
      auto source = queue->getString("source");
      if (!assumptions || memory->empty() || !requests || *requests < 1 || *requests > 64 ||
          !source || source->empty())
        return fail("global request queue requires width prices and an explicit 1..64 request scenario");
      p.requestsPerWave = *requests;
      p.queueSource = source->str();
      p.containsAssumptions = true;
    }
    if (doc->get("wave_issue_order")) {
      const auto *order = doc->getObject("wave_issue_order");
      if (!assumptions || !p.requestsPerWave || !fields(order, {"source", "policy"}, {"lookahead"}))
        return fail("wave issue order requires a request queue and an explicit scenario");
      auto source = order->getString("source");
      auto policy = order->getString("policy");
      const bool bufferLookahead = policy == "loop_local_buffer_lookahead";
      if (!source || source->empty() ||
          (policy != "ttgir_order" && policy != "loop_local_ttgir_order" && !bufferLookahead))
        return fail("invalid wave issue order policy or source");
      if (bufferLookahead) {
        auto lookahead = order->getInteger("lookahead");
        if (!lookahead || *lookahead < 1 || *lookahead > 64)
          return fail("loop buffer lookahead must be an integer in [1,64]");
        p.loopBufferIssueLookahead = *lookahead;
      } else if (order->get("lookahead"))
        return fail("lookahead requires the loop-local buffer policy");
      p.waveIssueOrderSource = source->str();
      p.loopLocalWaveIssueOrder = policy == "loop_local_ttgir_order" || bufferLookahead;
      p.containsAssumptions = true;
    }
    if (doc->get("register_dependencies")) {
      const auto *dependencies = doc->getObject("register_dependencies");
      if (!fields(dependencies, {"source"}, {"row_reduction_inputs", "buffer_batch_progress"}))
        return fail("invalid register dependency fields");
      auto source = dependencies->getString("source");
      if (!assumptions || !p.requestsPerWave || !source || source->empty())
        return fail("register dependencies require an explicit per-wave request scenario and provenance");
      p.registerDependencySource = source->str();
      if (dependencies->get("row_reduction_inputs")) {
        auto enabled = dependencies->getBoolean("row_reduction_inputs");
        if (!enabled)
          return fail("row reduction register dependency option must be a boolean");
        p.registerReductionInputs = *enabled;
      }
      if (dependencies->get("buffer_batch_progress")) {
        auto enabled = dependencies->getBoolean("buffer_batch_progress");
        if (!enabled)
          return fail("buffer batch progress option must be a boolean");
        p.bufferBatchProgress = *enabled;
      }
      p.containsAssumptions = true;
    }
    p.sharedReadWrite = doc->get("shared_global_memory") != nullptr;
    bool legacySharedLoad = doc->get("shared_global_load") != nullptr;
    if (p.sharedReadWrite || legacySharedLoad) {
      auto *services = doc->getObject(p.sharedReadWrite ? "shared_global_memory" : "shared_global_load");
      if (!assumptions || !p.requestsPerWave || (p.sharedReadWrite && legacySharedLoad) ||
          !(p.sharedReadWrite ? fields(services, {"source", "load", "store"})
                              : fields(services, {"source", "widths"})))
        return fail("shared global memory requires the request queue and one service table");
      auto readWidths = [&](const Array *widths, bool store) {
        if (!widths || widths->empty() || widths->size() > 5) return false;
        for (const auto &value : *widths) {
          const auto *entry = value.getAsObject();
          if (!fields(entry, {"lane_bytes", "ns_per_request"})) return false;
          auto width = entry->getInteger("lane_bytes");
          auto interval = entry->getNumber("ns_per_request");
          if (!width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
              !interval || !std::isfinite(*interval) || *interval <= 0 ||
              !p.sharedGlobalMemory.emplace(std::make_pair(store, *width), *interval).second)
            return false;
        }
        return true;
      };
      auto source = services->getString("source");
      if (!source || source->empty() ||
          !readWidths(services->getArray(p.sharedReadWrite ? "load" : "widths"), false) ||
          (p.sharedReadWrite && !readWidths(services->getArray("store"), true)))
        return fail("invalid shared global memory source, width or interval");
      p.sharedGlobalMemorySource = source->str();
      p.containsAssumptions = true;
    }
    if (doc->get("scalar_memory")) {
      const auto *scalar = doc->getObject("scalar_memory");
      if (!assumptions || !fields(scalar, {"source", "completion_ns"}, {"runtime_bf16_mask"}))
        return fail("scalar memory requires an explicit development service table");
      auto source = scalar->getString("source");
      const auto *prices = scalar->getObject("completion_ns");
      if (!source || source->empty() || !prices || prices->empty())
        return fail("invalid scalar memory source or completion table");
      for (const auto &[key, value] : *prices) {
        auto name = key.str();
        auto completion = value.getAsNumber();
        if (!llvm::is_contained({"load_i32", "load_i32_masked", "load_i64", "load_f32",
                                 "load_bf16", "load_bf16_masked", "store_f32", "store_bf16", "store_i32"},
                                name) ||
            !completion || !std::isfinite(*completion) || *completion <= 0)
          return fail("invalid scalar memory signature or completion scenario");
        p.scalarMemory.emplace(name, *completion);
      }
      p.scalarMemorySource = source->str();
      if (scalar->get("runtime_bf16_mask") &&
          !readScalarBF16Mask(scalar->getObject("runtime_bf16_mask"), p))
        return fail("invalid runtime scalar BF16 mask scenario or resident endpoints");
      p.containsAssumptions = true;
    }
    if (doc->get("symbolic_tensor_loads")) {
      const auto *loads = doc->getObject("symbolic_tensor_loads");
      if (!assumptions || (!fields(loads, {"source", "overlap"}) &&
                           !fields(loads, {"source", "overlap", "uniform_load_guard"})))
        return fail("symbolic tensor loads require an explicit development scenario");
      auto source = loads->getString("source");
      auto overlap = loads->getString("overlap");
      if (!source || source->empty() || !overlap ||
          (*overlap != "disjoint" && *overlap != "same_translation"))
        return fail("invalid symbolic tensor load overlap or provenance");
      p.symbolicLoadSource = source->str();
      p.symbolicSameTranslation = *overlap == "same_translation";
      if (loads->get("uniform_load_guard")) {
        auto guard = loads->getString("uniform_load_guard");
        if (!guard)
          return fail("load guard scenario must be a string");
        if (*guard == "active")
          p.uniformLoadGuard = UniformLoadGuard::Active;
        else if (*guard == "inactive")
          p.uniformLoadGuard = UniformLoadGuard::Inactive;
        else if (*guard == "active_with_signed_prefix")
          p.uniformLoadGuard = UniformLoadGuard::ActiveWithSignedPrefix;
        else if (*guard == "inactive_with_signed_prefix")
          p.uniformLoadGuard = UniformLoadGuard::InactiveWithSignedPrefix;
        else
          return fail("unknown load guard scenario");
      }
      p.containsAssumptions = true;
    }
    if (doc->get("scalar_load_branch")) {
      auto sign = doc->getString("scalar_load_branch");
      if (!assumptions || !sign || (*sign != "negative" && *sign != "nonnegative"))
        return fail("scalar load branch requires an explicit negative or nonnegative development scenario");
      p.scalarLoadNonnegative = *sign == "nonnegative";
      p.containsAssumptions = true;
    }
    if (doc->get("scalar_load_branch_mixture")) {
      const auto *mixture = doc->getObject("scalar_load_branch_mixture");
      if (!assumptions || p.scalarLoadNonnegative.has_value() ||
          !fields(mixture, {"pattern", "nonnegative_ctas"}))
        return fail("scalar branch mixture requires one explicit development scenario");
      auto pattern = mixture->getString("pattern");
      auto active = mixture->getInteger("nonnegative_ctas");
      if (!pattern || (*pattern != "prefix" && *pattern != "spread") ||
          !active || *active <= 0 || *active > 65536)
        return fail("invalid scalar branch mixture pattern or CTA count");
      p.scalarBranchMixture = Profile::ScalarBranchMixture{*active, *pattern == "spread"};
      p.containsAssumptions = true;
    }
    if (doc->get("valid_uniform_buffer_translation")) {
      auto enabled = doc->getBoolean("valid_uniform_buffer_translation");
      if (!enabled || (*enabled && !assumptions))
        return fail("uniform buffer translation requires an explicit valid-range development scenario");
      p.validUniformBufferTranslation = *enabled;
      p.containsAssumptions |= *enabled;
    }
    if (doc->get("refine_global_memory_order")) {
      if (!assumptions || !doc->getBoolean("refine_global_memory_order").value_or(false))
        return fail("refined global memory order requires an explicit diagnostic");
      p.refineGlobalMemoryOrder = true;
      p.containsAssumptions = true;
    }
    if (doc->get("buffer_store_drain")) {
      if (!p.refineGlobalMemoryOrder || !doc->getBoolean("buffer_store_drain").value_or(false))
        return fail("buffer store drain requires the refined global order diagnostic");
      p.bufferStoreDrain = true;
    }
    if (doc->get("indirect_buffer_read_reuse")) {
      if (!assumptions)
        return fail("indirect buffer reuse requires an explicit diagnostic");
      if (doc->getString("indirect_buffer_read_reuse") == "ideal-data") {
        p.idealIndirectBufferData = true;
      } else {
        auto *reuse = doc->getObject("indirect_buffer_read_reuse");
        Profile measured;
        if (!fields(reuse, {"source", "cases"}) || !readBufferConcurrency(*reuse, measured) ||
            llvm::any_of(measured.bufferConcurrencyPrices, [](const auto &entry) {
              const auto &key = entry.first;
              return std::get<0>(key) || std::get<2>(key) != 1 || std::get<5>(key) != "full";
            }))
          return fail("invalid independently measured indirect buffer read endpoints");
        p.indirectBufferPrices = std::move(measured.bufferConcurrencyPrices);
        p.indirectBufferSource = std::move(measured.bufferConcurrencySource);
      }
      p.containsAssumptions = true;
    }
    if (doc->get("omit_indirect_buffer_device_service")) {
      if (!assumptions || !doc->getBoolean("omit_indirect_buffer_device_service").value_or(false) ||
          p.idealIndirectBufferData)
        return fail("omitting indirect buffer device service requires an explicit traffic-only diagnostic");
      p.omitIndirectBufferDeviceService = true;
      p.containsAssumptions = true;
    }
    auto omitInvariant = doc->get("omit_grid_invariant_buffer_device_service");
    auto countInvariantOnce = doc->get("account_grid_invariant_buffer_device_service_once");
    if (omitInvariant || countInvariantOnce) {
      auto *policy = omitInvariant ? omitInvariant : countInvariantOnce;
      if (!assumptions || (omitInvariant && countInvariantOnce) ||
          !policy->getAsBoolean().value_or(false))
        return fail("grid-invariant buffer accounting requires one explicit diagnostic");
      p.invariantGridDeviceAccounting = omitInvariant ? Profile::InvariantGridDeviceAccounting::Omit
                                                      : Profile::InvariantGridDeviceAccounting::Once;
      p.containsAssumptions = true;
    }
    if (auto *revisit = doc->get("private_buffer_revisit_device_service"))
      if (!assumptions || !readPrivateBufferRevisitPrices(revisit->getAsObject(), p))
        return fail("private buffer revisit requires explicit diagnostic device fractions");
    if (doc->get("layout_exchange")) {
      if (!assumptions || !readExchangePrices(doc->getObject("layout_exchange"), p))
        return fail("layout exchange requires an explicit gfx936 engineering service table");
      p.containsAssumptions = true;
    }
    if (doc->get("layout_exchange_capacity_accounting")) {
      auto mode = doc->getString("layout_exchange_capacity_accounting");
      if (!assumptions || !doc->get("layout_exchange") ||
          (mode != "legacy" && mode != "wave-only" && mode != "width4-no-conflict-legacy-proxy"))
        return fail("layout exchange capacity accounting requires an explicit diagnostic scenario");
      p.exchangeCapacityDiagnostic = true;
      p.containsAssumptions = true;
      if (mode == "wave-only")
        p.exchangeCapacityAccounting = Profile::ExchangeCapacityAccounting::WaveOnly;
      else if (mode == "width4-no-conflict-legacy-proxy")
        p.exchangeCapacityAccounting = Profile::ExchangeCapacityAccounting::Width4NoConflictProxy;
    }
    if (doc->get("row_reduction")) {
      const auto *rows = doc->getObject("row_reduction");
      if (!fields(rows, {"source"}) && !fields(rows, {"source", "cross_wave"}))
        return fail("invalid row reduction fields");
      auto source = rows->getString("source");
      if (!assumptions || !source || source->empty() ||
          (rows->get("cross_wave") && !rows->getBoolean("cross_wave").has_value()))
        return fail("row reduction requires an explicit development scenario and provenance");
      p.crossWaveRows = rows->getBoolean("cross_wave").value_or(false);
      if (p.crossWaveRows && p.sharedExchange.empty())
        return fail("cross-wave row reduction requires an LDS service table");
      p.rowReductionSource = source->str();
      p.containsAssumptions = true;
    }
    if (!readMemoryPrices(*memory, p.memoryPrices, "global", error))
      return false;
    if (doc->get("buffer_memory")) {
      auto *buffer = doc->getArray("buffer_memory");
      if (!assumptions || !buffer || buffer->empty() || buffer->size() > 10)
        return fail("buffer memory requires an explicit single-wave warm-cache scenario");
      if (!readBufferPrices(*buffer, p.bufferMemoryPrices))
        return fail("invalid buffer memory batch service fields or values");
      p.containsAssumptions = true;
    }
    if (doc->get("buffer_concurrency")) {
      auto *buffer = doc->getObject("buffer_concurrency");
      if (!assumptions || !buffer || !readBufferConcurrency(*buffer, p))
        return fail("invalid buffer concurrency scenario or batch endpoints");
      p.containsAssumptions = true;
    }
    if (doc->get("buffer_phase_supplement")) {
      if (!assumptions || p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
          p.hardware.resources.at("compute_units") != 80 ||
          p.bufferConcurrencyPrices.empty() ||
          !readBufferPhaseSupplement(doc->getObject("buffer_phase_supplement"), p))
        return fail("invalid independent buffer phase supplement");
      p.containsAssumptions = true;
    }
    if (doc->get("global_buffer_linear_pricing")) {
      auto mode = doc->getString("global_buffer_linear_pricing");
      if (!assumptions ||
          (mode != "missing-geometry-v1" && mode != "workload-v1") ||
          p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
          p.hardware.resources.at("compute_units") != 80 ||
          p.bufferConcurrencyPrices.empty())
        return fail("linear buffer pricing requires the explicit gfx936 Wave64 80CU scenario with resident calibration");
      auto model = std::make_shared<buffer_linear::Model>();
      model->build(p.bufferConcurrencyPrices, p.staticBufferPrices);
      p.linearBuffer = std::move(model);
      p.workloadLinearBuffer = mode == "workload-v1";
      p.containsAssumptions = true;
    }
    if (doc->get("global_buffer_workload_sensitivity")) {
      auto *sensitivity = doc->getObject("global_buffer_workload_sensitivity");
      if (!assumptions || !p.workloadLinearBuffer ||
          !fields(sensitivity, {"schema", "scenario", "source", "calibration_sha256", "factors"}) ||
          sensitivity->getString("schema") != "buffer-workload-shared-sensitivity-v1")
        return fail("invalid workload-only buffer sensitivity scenario");
      auto scenario = sensitivity->getString("scenario");
      auto source = sensitivity->getString("source");
      auto sha = sensitivity->getString("calibration_sha256");
      auto *factors = sensitivity->getObject("factors");
      if (!scenario || !llvm::is_contained({"observed-low", "observed-high"}, *scenario) ||
          !source || source->empty() || source->size() > 4096 ||
          !sha || sha->size() != 64 || !llvm::all_of(*sha, [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
          }) || !factors || factors->empty() || factors->size() > 4)
        return fail("invalid workload-only buffer sensitivity fields");
      for (const auto &entry : *factors) {
        auto method = entry.first.str();
        auto *row = entry.second.getAsObject();
        if (!llvm::is_contained({"workload-boundary", "workload-linear-bounded",
                                 "workload-linear", "workload-same"}, method) ||
            !fields(row, {"issue_factor", "remaining_factor"}))
          return fail("invalid workload-only buffer sensitivity method");
        auto issue = row->getNumber("issue_factor");
        auto remaining = row->getNumber("remaining_factor");
        if (!issue || !remaining || !std::isfinite(*issue) || !std::isfinite(*remaining) ||
            *issue <= 0 || *remaining <= 0)
          return fail("invalid workload-only buffer sensitivity factors");
        p.bufferWorkloadSensitivity.emplace(method, std::make_pair(*issue, *remaining));
      }
      p.bufferWorkloadSensitivityScenario = scenario->str();
      p.bufferWorkloadSensitivitySource = source->str();
      p.bufferWorkloadSensitivitySHA = sha->str();
    }
    if (p.fallbackToIsolatedBufferWave &&
        (p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
         p.hardware.resources.at("compute_units") != 80 || p.bufferMemoryPrices.empty()))
      return fail("isolated wave buffer fallback requires gfx936 Wave64 80CU and isolated buffer batch endpoints");
    if (p.interpolateResidentBufferCTAs &&
        (p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
         p.hardware.resources.at("compute_units") != 80 || !p.hasBufferAddressBasis))
      return fail("buffer residency interpolation requires gfx936 Wave64 80CU and measured address-basis endpoints");
    if (p.loopBufferIssueLookahead && p.bufferConcurrencyPrices.empty())
      return fail("loop buffer lookahead requires resident buffer concurrency prices");
    if (p.bufferBatchProgress && p.bufferConcurrencyPrices.empty())
      return fail("buffer batch progress requires concurrency endpoints");
    if (p.foldRegisterAliases && (!p.hasBufferAddressBasis ||
        p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
        p.hardware.resources.at("compute_units") != 80))
      return fail("register aliases require gfx936 Wave64 80CU address-basis endpoints");
    if (doc->get("shared_buffer_read")) {
      const auto *services = doc->getObject("shared_buffer_read");
      if (!assumptions || p.bufferConcurrencyPrices.empty() || p.bufferReadWindows ||
          !fields(services, {"source", "widths"}))
        return fail("shared buffer read requires resident endpoints and an explicit unbundled scenario");
      auto source = services->getString("source");
      const auto *widths = services->getArray("widths");
      if (!source || source->empty() || !widths || widths->empty() || widths->size() > 13)
        return fail("shared buffer read requires measured widths and provenance");
      for (const auto &value : *widths) {
        auto *row = value.getAsObject();
        if (!fields(row, {"lane_bytes", "ns_per_request"}, {"packets_per_stripe"}))
          return fail("invalid shared buffer read endpoint fields");
        auto width = row->getInteger("lane_bytes");
        auto interval = row->getNumber("ns_per_request");
        auto stripe = row->get("packets_per_stripe") ?
            row->getInteger("packets_per_stripe") : std::optional<int64_t>(1);
        if (!width || !llvm::is_contained({1, 2, 4, 8, 16}, *width) ||
            !stripe || !llvm::is_contained({1, 2, 4}, *stripe) ||
            (*stripe != 1 && *width < 2) ||
            !interval || !std::isfinite(*interval) || *interval <= 0 ||
            !p.sharedBufferRead.emplace(std::make_pair(*width, *stripe), *interval).second)
          return fail("invalid shared buffer read width, stripe or interval");
      }
      p.sharedBufferReadSource = source->str();
      p.containsAssumptions = true;
    }
    if (doc->get("loop_buffer_address_capacity")) {
      const auto *capacity = doc->getObject("loop_buffer_address_capacity");
      if (!assumptions || p.hardware.target != "gfx936" || p.hardware.waveSize != 64 ||
          !fields(capacity, {"source", "encoded_vaddr_values"}))
        return fail("loop buffer address capacity requires an explicit gfx936 Wave64 scenario");
      auto source = capacity->getString("source");
      auto values = capacity->getInteger("encoded_vaddr_values");
      if (!source || source->empty() || !values || *values <= 0 || *values > 1024 ||
          !llvm::isPowerOf2_64(*values))
        return fail("invalid direct vector address register range");
      p.loopBufferAddressCapacity = LoopBufferAddressCapacity{source->str(), *values};
      p.containsAssumptions = true;
    }
  }
  for (auto name : {"parameters","resources"})
    for (auto &entry : *doc->getObject("hardware_profile")->getObject(name))
      p.containsAssumptions |= entry.second.getAsObject()->getString("status") == "assumption";
  p.sha = digest(payload); return true;
}

} // namespace layoutdp::scoring
