"""Check the scope of memory facts without upgrading observations to prices."""

from collections import Counter


def _count(value, *, positive=False):
    if type(value) is not int or value < int(positive):
        raise ValueError("invalid service count")
    return value


def buffer_domain(raw):
    """Compact a native certificate. Addresses alone never establish cache hits."""
    if (raw.get("schema") != "gfx936-buffer-service-domain-diagnostics-v1" or
            raw.get("diagnostic_only") is not True or
            any(raw.get(k) is not False for k in (
                "score_changed", "target_candidate_timings_used", "hardware_cache_hits_claimed",
                "hardware_wait_groups_claimed", "reference_bytes_are_hardware_transactions"))):
        raise ValueError("invalid buffer service scope")
    grid = _count(raw["grid_ctas"], positive=True)
    _count(raw["waves_per_cta"], positive=True)
    ids, counts = set(), Counter()
    for op in raw["operations"]:
        key = _count(op["operation"])
        if key in ids:
            raise ValueError("duplicate buffer operation")
        ids.add(key)
        if op["reference_counts_available"] is False:
            counts["unknown"] += 1
            continue
        if op["reference_counts_available"] is not True or op["direction"] not in ("load", "store"):
            raise ValueError("invalid buffer reference scope")
        batches = _count(op["wave_batches"], positive=True)
        packets = _count(op["wave_packets"], positive=True)
        wait, reuse = op["packet_wait"], op["cross_cta_read_reuse"]
        if (any(wait.get(k) is not False for k in (
                "backend_wait_groups_known", "packet_timing_measured", "hardware_queue_capacity_claimed")) or
                reuse.get("hardware_cache_hits_claimed") is not False or
                reuse.get("cache_supply_price_qualified") is not False):
            raise ValueError("unproved cache or wait service")
        whole = _count(wait["whole_result_wave_batches"])
        progress = _count(wait["uniform_packet_progress_wave_batches"])
        multiple = _count(wait["multi_packet_wave_batches"])
        if whole + progress != batches or multiple > batches or packets < batches:
            raise ValueError("inconsistent packet grouping")
        counts.update(wave_batches=batches, wave_packets=packets, multi_packet_batches=multiple,
                      uniform_progress_batches=progress)
        primary = _count(op["primary_reference_bytes"])
        counts.update(primary_bytes=primary, replica_bytes=_count(op["replica_reference_bytes"]))
        if reuse["status"] == "proved-affine-read-address-translation":
            size = _count(reuse["equal_address_ctas_per_zero_stride_group"], positive=True)
            groups = _count(reuse["translation_groups"], positive=True)
            allowed = reuse["read_write_storage_isolation_proved"] is True and size > 1
            if (groups * size != grid or op["direction"] != "load" or
                    reuse.get("content_reuse_permitted_by_write_isolation") is not allowed):
                raise ValueError("inconsistent affine address groups")
            name = "logical_repeated_address_reference_bytes_within_groups"
            if name in reuse:
                repeated = _count(reuse[name])
                if repeated > primary:
                    raise ValueError("repeated address references exceed primary references")
                counts["known_repeated_reference_bytes"] += repeated
            counts["equal_address_reads"] += int(size > 1)
            counts["storage_isolated_reuse"] += int(allowed)
        elif reuse["status"] == "unproved-address-reuse":
            counts["unknown_address_reuse"] += 1
        elif reuse["status"] not in ("not-a-read", "single-cta"):
            raise ValueError("unknown reuse proof")
    return dict(operations=len(ids), diagnostic_only=True, cache_hits_claimed=False,
                backend_wait_groups_known=False, reference_bytes_scope=raw["reference_bytes_scope"],
                warnings=sorted(raw["warnings"]), counts=dict(counts))


def launch_domain(raw, catalog, *, scheduled):
    if (any(raw.get(k) is not False for k in (
            "ordinary_joint_wait_proved", "cold_entry_cache_proved", "shared_issue_capacity_proved",
            "deployment_eligible", "hard_physical_rejection", "target_candidate_timings_used")) or
            type(raw.get("applicable")) is not bool):
        raise ValueError("invalid conditional launch argument scope")
    if not raw["applicable"]:
        if scheduled or not raw.get("reason"):
            raise ValueError("invalid unproved launch scope")
        return dict(applicable=False, reason=raw["reason"])
    axis, = raw["axis_ids"]
    price = catalog.warm_launch(raw["scenario"], axis)
    if (price.latency_ns != raw["conditional_completion_ns"] or price.source != raw["source"] or
            raw.get("separate_lgkm_wait_charged") is not False or
            raw.get("width_independent_marginal_scenario") is not True or
            raw.get("source_packets_per_potential_consumer_wave") != 1):
        raise ValueError("inconsistent launch argument evidence")
    result = dict(applicable=True, axis=axis, scenario=raw["scenario"], evidence=price.evidence,
                  conditional_completion_ns=price.latency_ns, separate_issue_charged=False,
                  shared_capacity_claimed=False, cold_entry_proved=False, deployment_eligible=False)
    if scheduled:
        if raw.get("separate_issue_service_charged") is not False:
            raise ValueError("duplicate launch issue service")
        result["wave_packets"] = _count(raw["modeled_implicit_wave_packets"])
        result["forwarded_instances"] = _count(raw["same_axis_forwarded_instances"])
    return result
