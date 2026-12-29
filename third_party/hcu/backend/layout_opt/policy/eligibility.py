"""Common applicability policy for experimental event comparisons and pruning."""

from ..core.cost import WaveCost, valid_cost
from ..core.profiles import UNIFIED_POLICIES, UNIFIED_V1, deployment_limits


POLICY = UNIFIED_V1
MULTIPLE_RESIDENT_ROUNDS = "global-read-write-multiple-resident-rounds"


def active_policy(profiles, allow_assumptions):
    names = tuple(p.get("layout_opt_policy", "") for p in profiles)
    if not any("layout_opt_policy" in p for p in profiles):
        return None
    if (not allow_assumptions or not names or names[0] not in UNIFIED_POLICIES
            or any(name != names[0] for name in names)):
        raise ValueError("unified pricing requires the same experimental policy in every scenario")
    for profile in profiles:
        hw = profile.get("hardware_profile", {})
        if (profile.get("schema") != "early-analytic-service-profile-v3" or hw.get("target") != "gfx936"
                or hw.get("wave_size") != 64 or hw.get("resources", {}).get("compute_units", {}).get("value") != 80):
            raise ValueError("unified pricing requires a gfx936 Wave64 80CU service profile")
    return names[0]


def applicability(scenario):
    # Standalone request anchors do not determine the overlap of mixed reads
    # and writes across successive resident windows. Keep nominal diagnostics.
    if MULTIPLE_RESIDENT_ROUNDS in deployment_limits(scenario):
        return MULTIPLE_RESIDENT_ROUNDS
    if gap := (scenario.get("partition_placement") or {}).get("gap"):
        return gap
    if not valid_cost(scenario.get("predicted_ns")):
        return "unpriced"
    return None


def applicable_cost(cost, row):
    return WaveCost(cost.basis, tuple(
        (name, value if applicability(scenario) is None else None)
        for (name, value), scenario in zip(cost.scenarios_ns, row["scenarios"], strict=True)))


def pair_status(reference, alternative):
    """Report both sides, even when one lacks a comparable event estimate."""
    def side(row):
        return [dict(profile_sha256=scenario.get("profile_sha256"), gap=applicability(scenario),
                     limits=sorted(deployment_limits(scenario))) for scenario in row["scenarios"]]

    return dict(reference=side(reference), candidate=side(alternative))


def audit_widths(receipt, rows, widths, *, policy=POLICY):
    """An ordinary seed is an observation, never a bound on all other trials."""
    if len(widths) < 2:
        return receipt
    observed = {row["num_warps"]: [dict(profile_sha256=scenario.get("profile_sha256"),
                                        predicted_ns=scenario["predicted_ns"], gap=applicability(scenario),
                                        limits=sorted(deployment_limits(scenario)))
                                  for scenario in row["scenarios"]] for row in rows}
    # No service provider currently certifies a lower bound covering a complete
    # unmaterialized width. Preserve the old proposal as a counterfactual.
    result = dict(receipt, policy=policy, ordinary_scenarios=observed, width_pool=list(widths))
    if receipt["state"] == "single-width":
        result.update(state="retained-without-width-bound", ordinary_winner=receipt["best"],
                      proposed_exclusions=[w for w in widths if w != receipt["best"]])
    return result
