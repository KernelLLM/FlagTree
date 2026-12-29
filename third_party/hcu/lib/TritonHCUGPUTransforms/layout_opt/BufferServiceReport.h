// Audit reuse and wait grouping without changing the charged service.
#pragma once

#include "ScoreRecords.h"
#include "../LayoutTuningBufferServiceDomain.h"

namespace layoutdp::scoring {

inline void reportBufferDomain(
    Object &result, bool gridMemoryReusable, int64_t total, int64_t warps,
    const std::map<int64_t, buffer_service_domain::PaidBatches> &bufferServiceDomains,
    const std::map<int64_t, buffer_service_domain::ReadAddressReuse> &bufferReuseDomains) {
  Array operations, warnings;
  bool overflow = false, reuseUnknown = false, reuseProved = false, writeIsolationUnknown = false;
  bool overlapUnknown = false, multiplePackets = false, uniformReadiness = false;
  for (const auto &[id, row] : bufferServiceDomains) {
    if (!row.valid) {
      overflow = true;
      operations.push_back(Object{{"operation", id}, {"reference_counts_available", false}});
      continue;
    }
    if (!row.waveBatches)
      continue;
    Object reuse{{"hardware_cache_hits_claimed", false},
                 {"cache_supply_price_qualified", false}};
    if (row.store || total == 1) {
      reuse["status"] = row.store ? "not-a-read" : "single-cta";
    } else if (auto it = bufferReuseDomains.find(id); it != bufferReuseDomains.end()) {
      const auto &fact = it->second.addressing;
      reuse["status"] = "proved-affine-read-address-translation";
      reuse["read_write_storage_isolation_proved"] = it->second.writeIsolationProved;
      reuse["content_reuse_permitted_by_write_isolation"] =
          it->second.writeIsolationProved && fact.equalAddressGroupCTAs > 1;
      reuse["equal_address_ctas_per_zero_stride_group"] = fact.equalAddressGroupCTAs;
      reuse["translation_groups"] = fact.translationGroups;
      reuse["distinct_group_intervals_disjoint_proved"] = fact.disjointTranslationIntervals;
      reuse["additional_cross_group_overlap_unknown"] = !fact.disjointTranslationIntervals;
      if (auto repeated = row.repeatedPrimaryReferenceBytes(fact))
        reuse["logical_repeated_address_reference_bytes_within_groups"] = *repeated;
      reuseProved |= fact.equalAddressGroupCTAs > 1 && it->second.writeIsolationProved;
      writeIsolationUnknown |= fact.equalAddressGroupCTAs > 1 && !it->second.writeIsolationProved;
      overlapUnknown |= !fact.disjointTranslationIntervals;
    } else {
      reuse["status"] = "unproved-address-reuse";
      reuse["reason"] = "requires proved affine read addressing, PID-independent mask and valid allocation range";
      reuseUnknown = true;
    }
    multiplePackets |= row.multiPacketBatches > 0;
    uniformReadiness |= row.uniformProgressBatches > 0;
    operations.push_back(Object{
        {"operation", id}, {"direction", row.store ? "store" : "load"},
        {"reference_counts_available", true}, {"wave_batches", row.waveBatches},
        {"wave_packets", row.wavePackets},
        {"primary_reference_bytes", row.primaryReferenceBytes},
        {"replica_reference_bytes", row.replicaReferenceBytes},
        {"lane_bytes_min", row.minWidth}, {"lane_bytes_max", row.maxWidth},
        {"modeled_resident_ctas_min", row.minResidents},
        {"modeled_resident_ctas_max", row.maxResidents},
        {"cross_cta_read_reuse", std::move(reuse)},
        {"packet_wait", Object{
            {"packets_per_wave_batch_min", row.minPackets},
            {"packets_per_wave_batch_max", row.maxPackets},
            {"multi_packet_wave_batches", row.multiPacketBatches},
            {"whole_result_wave_batches", row.waveBatches - row.uniformProgressBatches},
            {"uniform_packet_progress_wave_batches", row.uniformProgressBatches},
            {"uniform_progress_wave_packets", row.uniformProgressPackets},
            {"backend_wait_groups_known", false},
            {"packet_timing_measured", false},
            {"hardware_queue_capacity_claimed", false}}}});
  }
  if (reuseUnknown)
    warnings.push_back("cross-cta-read-address-reuse-unproved");
  if (reuseProved)
    warnings.push_back("cross-cta-equal-address-groups-cache-supply-unvalidated");
  if (writeIsolationUnknown)
    warnings.push_back("cross-cta-equal-address-groups-write-isolation-unproved");
  if (overlapUnknown)
    warnings.push_back("affine-cross-group-overlap-unproved");
  if (multiplePackets)
    warnings.push_back("multi-packet-backend-wait-groups-unmeasured");
  if (uniformReadiness)
    warnings.push_back("uniform-buffer-packet-cadence-assumption");
  if (overflow)
    warnings.push_back("buffer-reference-count-overflow");
  if (auto *linear = result.getObject("global_buffer_linear_pricing"))
    if (linear->getInteger("workload_wave_batches").value_or(0))
      warnings.push_back("unvalidated-workload-geometry-prices");
  if (result.getObject("buffer_phase_supplement"))
    warnings.push_back("phase-supplement-scenario-assumption");
  result["buffer_service_domain_diagnostics"] = Object{
      {"schema", "gfx936-buffer-service-domain-diagnostics-v1"},
      {"diagnostic_only", true}, {"score_changed", false},
      {"target_candidate_timings_used", false},
      {"geometry_translation_proved", gridMemoryReusable},
      {"grid_ctas", total}, {"waves_per_cta", warps},
      {"reference_bytes_scope", "model segments before device-service adjustments"},
      {"reference_bytes_are_hardware_transactions", false},
      {"hardware_cache_hits_claimed", false},
      {"hardware_wait_groups_claimed", false},
      {"warnings", std::move(warnings)}, {"operations", std::move(operations)}};
}

} // namespace layoutdp::scoring
