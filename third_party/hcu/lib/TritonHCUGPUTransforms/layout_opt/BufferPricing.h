// Select a measured service, a supported interpolation or a scoped workload price.
#pragma once

#include "BufferGeometry.h"
#include "llvm/Support/MathExtras.h"

namespace layoutdp::scoring {

// Mutable quote caches and provenance belong to exactly one scoring call.
// A geometry may carry multiple alternatives, never multiple paid prices.
class BufferPricing {
  const Profile &configuration;
  const bool valid;
  Object &result;

public:
  BufferPricing(const Profile &profile, bool profileValid, Object &output)
      : configuration(profile), valid(profileValid), result(output) {}

  std::map<BufferConcurrencyKey, std::optional<ResidentBufferInterpolation>> residencyInterpolations;

  auto reportResidencyInterpolation() {
    Array batches;
    for (const auto &[key, estimate] : residencyInterpolations) {
      if (!estimate || !estimate->waveBatches)
        continue;
      const auto &[store, width, packets, waves, ctas, lanes, order, stripe, role,
                    basis, origin, prefixColumns] = key;
      batches.push_back(Object{
          {"direction", store ? "store" : "load"}, {"lane_bytes", width}, {"packets", packets},
          {"waves_per_cta", waves}, {"active_ctas_per_cu", ctas}, {"lane_pattern", lanes},
          {"packet_order", order}, {"packets_per_stripe", stripe}, {"wave_role", role},
          {"address_basis_bytes", Array(basis)}, {"origin_phase_bytes", origin},
          {"lower_measured_ctas", estimate->lowerCTAs}, {"upper_measured_ctas", estimate->upperCTAs},
          {"lower_measured_issue_ns", estimate->lower.issue}, {"upper_measured_issue_ns", estimate->upper.issue},
          {"lower_measured_completion_ns", estimate->lower.completion}, {"upper_measured_completion_ns", estimate->upper.completion},
          {"issue_ns", estimate->price.issue}, {"completion_ns", estimate->price.completion},
          {"wave_batches", estimate->waveBatches}});
    }
    if (batches.empty())
      return false;
    result["buffer_residency_interpolation"] = Object{
        {"source", configuration.bufferConcurrencySource}, {"batches", std::move(batches)},
        {"policy", "linear between nearest measured resident CTA counts for an identical address basis"},
        {"target_candidate_timings_used", false}, {"deployment_eligible", false}};
    return true;
  }
  // Cache model quotes only by the fully proved instance geometry and physical
  // wave. The access row used to form the key is selected per execution scene.
  using LinearQuote = buffer_linear::Quote;
  struct SelectedLinearQuote {
    LinearQuote price;
    bool workload;
  };
  std::map<std::pair<BufferConcurrencyKey, int64_t>, std::optional<SelectedLinearQuote>> linearRegularCache;
  std::map<StaticBufferKey, std::vector<SelectedLinearQuote>> linearMaskedCache;
  using LinearBatchKey = std::tuple<std::string, std::string, bool, int64_t,
                                    int64_t, int64_t, int64_t, bool, int64_t>;
  std::map<LinearBatchKey, int64_t> linearBufferBatches;
  const bool linearEnabled = valid && bool(configuration.linearBuffer);
  const bool workloadEnabled = linearEnabled && configuration.workloadLinearBuffer;
  const bool workloadSensitivityEnabled = workloadEnabled &&
      !configuration.bufferWorkloadSensitivity.empty();
  int64_t unresolvedSensitivityLookups = 0;

  auto validLinearQuote(const std::optional<LinearQuote> &quote) {
    return quote && quote->method && std::isfinite(quote->issue) &&
           std::isfinite(quote->completion) && quote->issue >= 0 &&
           quote->completion > 0 && quote->completion >= quote->issue;
  }
  // Only ask the broader workload curve when strict interpolation has no
  // valid endpoint. Keep the chosen level with the physical wave's quote.

  template <typename Workload>
  auto selectLinearQuote(std::optional<LinearQuote> strict, Workload workload)
      -> std::optional<SelectedLinearQuote> {
    if (validLinearQuote(strict))
      return SelectedLinearQuote{*strict, false};
    if (workloadEnabled) {
      if (auto quote = workload(); validLinearQuote(quote)) {
        if (workloadSensitivityEnabled) {
          const auto &factors = configuration.bufferWorkloadSensitivity;
          auto factor = factors.find(quote->method);
          const double remaining = quote->completion - quote->issue;
          // The diagnostic multiplier cannot turn an unresolved zero into
          // a positive price. Missing method calibration must also abstain.
          if (factor == factors.end() || quote->issue <= 0 || remaining <= 0) {
            ++unresolvedSensitivityLookups;
            return std::nullopt;
          }
          quote->issue *= factor->second.first;
          quote->completion = quote->issue + remaining * factor->second.second;
          if (!validLinearQuote(quote) || quote->issue <= 0 ||
              quote->completion <= quote->issue) {
            ++unresolvedSensitivityLookups;
            return std::nullopt;
          }
        }
        return SelectedLinearQuote{*quote, true};
      }
    }
    return std::nullopt;
  }

  auto linearRegular(const Object &row, const BufferConcurrencyKey &key,
                           const BufferLookupGeometry &proof, int64_t wave)
      -> std::optional<SelectedLinearQuote> {
    if (!linearEnabled || !proof.provedOrdinary() ||
        row.getObject("buffer_row_activity") || row.getObject("buffer_uniform_translation") ||
        row.get("symbolic_anchors") || row.getObject("buffer_grouped_predicate") ||
        proof.lanes == "mixed" || proof.lanes == "other" || proof.lanes == "canonical-store")
      return std::nullopt;
    auto [found, inserted] = linearRegularCache.try_emplace({key, wave});
    if (inserted)
      found->second = selectLinearQuote(configuration.linearBuffer->regular(key, wave), [&] {
        return configuration.linearBuffer->workloadRegular(key, wave);
      });
    return found->second;
  }

  auto linearMasked(const BufferLookupGeometry &proof)
      -> const std::vector<SelectedLinearQuote> * {
    if (!linearEnabled || !proof.exact)
      return nullptr;
    // All waves must have a supported quote before replacing this whole
    // explicit packet plan. A partial fit cannot license pricing its peers.
    const auto &key = *proof.exact;
    auto [found, inserted] = linearMaskedCache.try_emplace(key);
    if (inserted) {
      auto &quotes = found->second;
      for (int64_t wave = 0; wave < std::get<2>(key); ++wave) {
        auto quote = selectLinearQuote(configuration.linearBuffer->masked(key, wave), [&] {
          return configuration.linearBuffer->workloadMasked(key, wave);
        });
        if (!quote) {
          quotes.clear();
          break;
        }
        quotes.push_back(*quote);
      }
    }
    return found->second.empty() ? nullptr : &found->second;
  }

  auto recordLinear(const SelectedLinearQuote &quote, llvm::StringRef kind, bool store,
                          int64_t width, int64_t packets, int64_t waves,
                          int64_t residents, int64_t wave, int64_t count) {
    linearBufferBatches[{kind.str(), quote.price.method, store, width, packets, waves,
                         residents, quote.workload, workloadEnabled ? wave : -1}] += count;
  }
  std::map<BufferPhaseSupplementKey, int64_t> supplementalBufferBatches;
  using SupplementalEntry = std::pair<const BufferPhaseSupplementKey, ExchangePrice>;

  auto phaseSupplementKey(const BufferPhaseSupplementKey &key) {
    auto result = bufferPriceKey(key.first);
    if (key.second)
      result["grid_ctas"] = key.second;
    return result;
  }
  // Reuse is permitted only across verified supplements that have exactly
  // the same lookup domains. A matching curve counts even if it later fails
  // to interpolate a price (its decision may depend on the anchor values).
  bool touchedPhaseDomain = false;

  auto findBufferPhaseSupplement(const Object &row, const BufferLookupGeometry &proof,
                                        BufferConcurrencyKey key, int64_t gridCTAs) -> const SupplementalEntry * {
    // W16 has one resident CTA. Only the directly measured first launch
    // round is eligible. No transfer to uncalibrated multiple-round traffic.
    if (std::get<3>(key) == 16 && gridCTAs > 80)
      return nullptr;
    const auto &table = configuration.bufferPhaseSupplementPrices;
    if (table.empty() || !proof.provedOrdinary() ||
        row.getObject("buffer_row_activity") || row.getObject("buffer_uniform_translation") ||
        row.get("symbolic_anchors") || row.getObject("buffer_grouped_predicate"))
      return nullptr;
    if (proof.eitherOrder())
      std::get<6>(key) = "wave-major";
    auto entry = table.find(BufferPhaseSupplementKey{key, gridCTAs});
    if (entry == table.end())
      entry = table.find(BufferPhaseSupplementKey{key, 0});
    if (entry == table.end())
      return nullptr;
    touchedPhaseDomain = true;
    return &*entry;
  }
  struct RowPriceSelection {
    ExchangePrice price;
    buffer_row_calibration::Quote quote;
    const buffer_row_calibration::Curve *curve;
  };
  std::map<BufferConcurrencyKey, std::optional<RowPriceSelection>> rowPriceCache;
  std::map<BufferConcurrencyKey, int64_t> calibratedRowBatches;

  auto findCalibratedRow(const Object &row, const BufferLookupGeometry &proof,
                               const BufferConcurrencyKey &key) -> const RowPriceSelection * {
    const auto &curves = configuration.bufferPhaseRowCurves;
    if (curves.empty() || !proof.provedOrdinary() ||
        row.getObject("buffer_row_activity") || row.getObject("buffer_uniform_translation") ||
        row.get("symbolic_anchors") || row.getObject("buffer_grouped_predicate"))
      return nullptr;
    auto [entry, inserted] = rowPriceCache.try_emplace(key);
    if (inserted) {
      auto family = buffer_row_calibration::describe(key, /*withWindows=*/false);
      if (family) {
        auto curve = curves.find(family->family);
        if (curve != curves.end()) {
          touchedPhaseDomain = true;
          auto shape = buffer_row_calibration::describe(key);
          if (shape) {
            auto quote = curve->second.quote(*shape);
            if (quote)
              entry->second = RowPriceSelection{
                  ExchangePrice{quote->issue, quote->completion}, *quote, &curve->second};
          }
        }
      }
    }
    return entry->second ? &*entry->second : nullptr;
  }
  // Last-resort composition for an exactly proved ordinary canonical store.
  // Reject the complete conversion if any old price path can price any wave.
  // This preflight also protects partial old endpoint coverage from replacement.

  auto tryUnpricedOrdinaryStore(const Object &row, BufferLookupGeometry &proof, bool store,
                                      int64_t width, int64_t warps, int64_t residents,
                                      int64_t gridCTAs, bool measuredIndirect) {
    if (!linearEnabled || !store || measuredIndirect || !proof.provedOrdinary() || proof.compact ||
        proof.exact || proof.canUseIsolatedWave || !proof.geometry ||
        (!proof.geometry->getArray("ordinary_store_physical_packets") && !row.getArray("batches")))
      return;
    const auto &profile = configuration;
    for (int64_t wave = 0; wave < warps; ++wave) {
      auto key = proof.key(true, width, warps, residents, wave);
      if (profile.bufferConcurrencyPrices.count(key))
        return;
      if (proof.eitherOrder()) {
        std::get<6>(key) = "packet-major";
        if (profile.bufferConcurrencyPrices.count(key))
          return;
      }
      if (linearRegular(row, key, proof, wave) || findBufferPhaseSupplement(row, proof, key, gridCTAs) ||
          findCalibratedRow(row, proof, key))
        return;
      if (profile.interpolateResidentBufferCTAs && proof.lanes == "full" && proof.order == "address-basis") {
        auto maxResident = std::min({int64_t{32}, profile.hardware.resources.at("max_ctas_per_cu"),
            profile.hardware.resources.at("max_waves_per_cu") / warps});
        if (interpolateBufferResidency(profile.bufferConcurrencyPrices, key, maxResident))
          return;
      }
    }
    auto offsets = ordinaryStoreStaticOffsets(row, proof, width, warps);
    if (!offsets)
      return;
    auto recovered = proof;
    recovered.exact = StaticBufferKey{true, width, warps, *proof.count, residents, std::move(*offsets)};
    if (profile.staticBufferPrices.count(*recovered.exact) || linearMasked(recovered)) {
      proof.exact = std::move(recovered.exact);
      proof.recoveredOrdinaryStoreOffsets = true;
    }
  }

  auto calibratedRowReceipt(const BufferConcurrencyKey &key, const RowPriceSelection &row) {
    const auto &q = row.quote;
    const auto &v = row.curve->validation;
    return Object{{"key", bufferPriceKey(key)}, {"method", "calibrated-row-pitch-linear"},
                  {"pitch_bytes", q.pitch}, {"lower_pitch_bytes", q.lowerPitch},
                  {"upper_pitch_bytes", q.upperPitch}, {"lower_issue_ns", q.lowerIssue},
                  {"lower_remaining_ns", q.lowerRemaining}, {"upper_issue_ns", q.upperIssue},
                  {"upper_remaining_ns", q.upperRemaining},
                  {"local_validation_shapes", q.supportingValidationShapes},
                  {"issue_ns", row.price.issue}, {"completion_ns", row.price.completion},
                  {"scenario", configuration.bufferPhaseSupplementScenario},
                  {"source", v.source},
                  {"calibration_sha256", configuration.bufferPhaseSupplementCalibrationSHA},
                  {"validation", Object{{"samples", v.samples}, {"independent_runs", v.independentRuns},
                                        {"heldout_pitches", v.heldoutPitches},
                                        {"issue_wape_pct", v.issueWape}, {"issue_p90_pct", v.issueP90},
                                        {"completion_wape_pct", v.completionWape},
                                        {"completion_p90_pct", v.completionP90}}},
                  {"evidence", "assumption"}, {"unit", "physical_wave_batch"}};
  }

  auto reportBufferPhaseSupplement(bool partial) {
    if (supplementalBufferBatches.empty() && calibratedRowBatches.empty())
      return false;
    Array batches;
    int64_t count = 0;
    const auto &profile = configuration;
    for (const auto &[key, waveBatches] : supplementalBufferBatches) {
      const auto &price = profile.bufferPhaseSupplementPrices.at(key);
      batches.push_back(Object{{"key", phaseSupplementKey(key)}, {"wave_batches", waveBatches},
                               {"issue_ns", price.issue}, {"completion_ns", price.completion}});
      count += waveBatches;
    }
    const int64_t exactCount = count;
    for (const auto &[key, waveBatches] : calibratedRowBatches) {
      auto batch = calibratedRowReceipt(key, *rowPriceCache.at(key));
      batch["wave_batches"] = waveBatches;
      batches.push_back(std::move(batch));
      count += waveBatches;
    }
    result["buffer_phase_supplement"] = Object{
        {"schema", "gfx936-buffer-phase-supplement-v1"},
        {"scenario", profile.bufferPhaseSupplementScenario},
        {"source", profile.bufferPhaseSupplementSource},
        {"calibration_sha256", profile.bufferPhaseSupplementCalibrationSHA},
        {"evidence", "assumption"}, {"wave_batches", count},
        {"exact_wave_batches", exactCount}, {"calibrated_row_wave_batches", count - exactCount},
        {"batches", std::move(batches)}, {"partial_schedule", partial},
        {"deployment_eligible", false}, {"target_candidate_timings_used", false}};
    return true;
  }

  auto reportLinearPricing(bool partial) {
    if (!linearEnabled)
      return false;
    Array batches;
    int64_t count = 0, workloadCount = 0;
    for (const auto &[key, waveBatches] : linearBufferBatches) {
      const auto &[kind, method, store, width, packets, waves, residents, workload, wave] = key;
      Object batch{{"geometry", kind}, {"method", method},
          {"direction", store ? "store" : "load"}, {"lane_bytes", width},
          {"packets", packets}, {"waves_per_cta", waves}, {"active_ctas_per_cu", residents},
          {"wave_batches", waveBatches}};
      if (workloadEnabled) {
        batch["pricing_level"] = workload ? "workload" : "strict";
        batch["wave"] = wave;
      }
      batches.push_back(std::move(batch));
      count += waveBatches;
      if (workload)
        workloadCount += waveBatches;
    }
    Object report{
        {"mode", workloadEnabled ? "workload-v1" : "missing-geometry-v1"},
        {"source", configuration.bufferConcurrencySource},
        {"wave_batches", count}, {"batches", std::move(batches)},
        {"partial_schedule", partial}, {"target_candidate_timings_used", false},
        {"deployment_eligible", false}};
    if (workloadEnabled) {
      report["strict_wave_batches"] = count - workloadCount;
      report["workload_wave_batches"] = workloadCount;
    }
    if (workloadSensitivityEnabled) {
      Object factors;
      const auto &profile = configuration;
      for (const auto &[method, terms] : profile.bufferWorkloadSensitivity)
        factors[method] = Object{{"issue_factor", terms.first},
                                 {"remaining_factor", terms.second}};
      report["sensitivity"] = Object{
          {"scenario", profile.bufferWorkloadSensitivityScenario},
          {"source", profile.bufferWorkloadSensitivitySource},
          {"calibration_sha256", profile.bufferWorkloadSensitivitySHA},
          {"factors", std::move(factors)}, {"diagnostic_only", true},
          {"unresolved_unique_quote_lookups", unresolvedSensitivityLookups}};
    }
    result["global_buffer_linear_pricing"] = std::move(report);
    return count > 0;
  }
};

} // namespace layoutdp::scoring
