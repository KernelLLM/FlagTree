"""Production R17 mechanism guards for a statically frozen TTGIR pool."""

from ..registry import R17_ORDER
from ..policy.collective_fallback import choose as collective
from .matrix.mmac_fallback import choose as mmac
from ..policy.sector_search import choose as sector, validate_prices
from ..policy.resident_wave_pair import choose_projected as wave_pair


def choose(rows, default_w, grid, structural_profile, sector_prices, load, *, reference_trial=None):
    """Return one statically qualified frozen candidate and its guard evidence."""
    reference = default_w, 0 if reference_trial is None else reference_trial
    if not any((r["num_warps"], r["trial"]) == reference for r in rows):
        return None, {"decision": "missing-verified-compiler-default", "checked": {}}
    args = rows, default_w, grid, structural_profile
    work, evidence = {}, {}
    routes = {
        "projected-sector-guard": lambda: sector(
            *args, validate_prices(sector_prices), load, projected_work=work,
            require_buffer_mapping=True, issue_supply="single-wave", reference_trial=reference_trial),
        "projected-collective-guard": lambda: collective(*args, load, existing_work=work, reference_trial=reference[1]),
        "projected-mmac-guard": lambda: mmac(*args, load, existing_work=work, issue_supply="single-wave", reference_trial=reference[1]),
        "projected-loop-exchange-guard": lambda: collective(*args, load, existing_work=work, loop_exchange=True, reference_trial=reference[1]),
        "projected-wave-pair-guard": lambda: wave_pair(*args, load, reference_trial=reference[1]),
    }
    for method in R17_ORDER:
        guard = routes[method]
        selected, detail = guard()
        evidence[method] = detail
        if selected is not None:
            if (selected["num_warps"], selected["trial"]) == reference or selected not in rows:
                raise ValueError("R17 mechanism did not select a frozen alternative")
            return selected, dict(decision=method, checked=evidence)
        if method == "projected-mmac-guard" and detail.get("previous_mmac_choice"):
            return None, dict(decision="mmac-issue-supply-rejected", checked=evidence)
    return None, dict(decision="no-qualified-special-rule", checked=evidence)


def compare_read_windows(rows, payloads, options, grid, native, load_projected):
    """Compare the fastest reference scenario with each candidate's slowest."""
    import json

    from ..core.profiles import (
        BW1000_LAUNCH_FLOOR_NS, DEFAULT_ADVANTAGE_RATIO, STAGE, absolute_score, model_version_for,
        read_window_is_eligible, UNVALIDATED_SCAN_SERVICES, uses_unvalidated_scan_services,
    )
    from ..core.identity import digest

    profiles = [(payload, digest(payload), model_version_for(payload)) for payload in payloads]
    context_sha = digest(options.layout_execution_context)
    scores = []
    for row in rows:
        entry = dict(num_warps=row["num_warps"], trial=row["trial"],
                     input_sha256=row["input_sha256"], predicted_ns=[])
        scores.append(entry)
        module = load_projected(row)
        if (not module.verify() or module.get_int_attr("ttg.num-warps") != row["num_warps"]
                or digest(module.str_nodebug()) != row["input_sha256"]):
            raise ValueError("read window review changed the frozen scoring projection")
        packets = set()
        for payload, sha, version in profiles:
            score = json.loads(native.score_early_layout(
                module, options.layout_execution_context, STAGE, payload, grid,
                options.layout_analytic_allow_assumptions))
            if uses_unvalidated_scan_services(score):
                entry["rejection"] = UNVALIDATED_SCAN_SERVICES
                break
            if not score.get("score_available") or not read_window_is_eligible(score):
                entry["rejection"] = score.get("failure") or "scalar-window-contract-not-proved"
                break
            if score["input_sha256"] != row["input_sha256"]:
                raise ValueError("read window score differs from frozen TTGIR")
            entry["predicted_ns"].append(absolute_score(score, sha, context_sha, version))
            packets.add(score["buffer_read_window"]["packets_per_wave"])
        if len(entry["predicted_ns"]) == len(profiles) and len(packets) == 1:
            entry["packets_per_wave"] = packets.pop()

    reference = scores[0]
    evidence = dict(profiles=[sha for _, sha, _ in profiles], scores=scores,
                    launch_floor_ns=BW1000_LAUNCH_FLOOR_NS, threshold=DEFAULT_ADVANTAGE_RATIO)
    if "packets_per_wave" not in reference:
        return None, evidence
    fastest_reference = min(reference["predicted_ns"]) + BW1000_LAUNCH_FLOOR_NS
    qualifying = []
    for row, entry in zip(rows[1:], scores[1:], strict=True):
        if "packets_per_wave" not in entry:
            continue
        ratio = (max(entry["predicted_ns"]) + BW1000_LAUNCH_FLOOR_NS) / fastest_reference
        entry["worst_time_ratio_to_reference"] = ratio
        if ratio < DEFAULT_ADVANTAGE_RATIO:
            qualifying.append((ratio, row["num_warps"], row["trial"], row))
    if not qualifying:
        return None, evidence
    return min(qualifying)[-1], evidence
