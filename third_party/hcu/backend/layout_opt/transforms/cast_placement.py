"""Post-selection placement of an exact widening on the unique producer.

A layout round has already selected and risk-reviewed the axis and width.
This rewrite keeps them fixed. It cannot admit a layout or change the order.
Only the distributive location of one pure conversion is changed.
"""
from math import fsum

from ..models.matrix import conversion as matrix
from ..core.identity import candidate_key, ordinary_event_identity

POLICY = "normal-cast-before-replication-v1"
MISSING = (ArithmeticError, AttributeError, ImportError, IndexError, KeyError, OSError, RuntimeError,
           TypeError, ValueError)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def eligible(selected, report, options):
    width, trial = candidate_key(selected)
    axis = report.get("matrix_conversion") or {}
    risk = report.get("wave_risk") or {}
    retained = risk.get("retained") or []
    return (options.arch == "gfx936" and options.num_ctas == 1 and options.warp_size == 64
            and width > options.num_warps and trial > 0
            and options.layout_analytic_matrix_conversion and options.layout_analytic_resource_fallback_profile
            and not options.layout_analytic_mmac_operand_placement
            and not report.get("wave_secondary") and tuple(axis.get("winner") or ()) == (width, trial)
            and risk.get("policy") == "reserve-service" and not risk.get("errors") and not risk.get("removed")
            and bool(retained) and tuple(retained[0]) == (width, trial))


def compare(prior, after, profile):
    """Check Pareto improvement over the accepted layout, under each paired tariff."""
    modes = matrix._relative(prior, after, profile)
    x, y = prior["arm"], after["arm"]
    require(x["register_pressure"]["peak_words_per_lane"] == y["register_pressure"]["peak_words_per_lane"]
            and x["memory_regions"] == y["memory_regions"] and prior["fences"] == after["fences"]
            and x["normal_shared_bytes"] == y["normal_shared_bytes"], "changed footprint or synchronization")
    require(y["physical_regions"][after["region"]]["valu_wave_groups"]
            < x["physical_regions"][prior["region"]]["valu_wave_groups"], "no reduction of lane instructions")
    slots = range(1, max(x["resident_cta_limit"], y["resident_cta_limit"]) + 1)
    old, new = [dict(matrix._prices(a, profile, slots, modes)) for a in (prior, after)]
    require(old and old.keys() == new.keys(), "missing paired comparisons")
    ratios = {k: [left[0] / right[1] for left, right in zip(old[k], new[k], strict=True)] for k in old}
    minimum = min(min(pair) for pair in ratios.values())
    require(minimum > 1, "higher worst-case service than the approved layout")
    mean = min(fsum(pair[0] for pair in old[k]) / fsum(pair[1] for pair in new[k])
               for k in old if k.endswith("/none"))
    return dict(minimum=minimum, mean=mean, scenarios=ratios)


def prepare(original, descriptor, selected, report, options, grid, native, load, measure, duplicate, normal_sha):
    require(eligible(selected, report, options), "layout has no reviewed matrix conversion")
    control = report["matrix_conversion"]
    ident = ordinary_event_identity(original, descriptor)
    require(ident == control["binding"] and normal_sha == ident["normal_sha256"], "unbound normal layout")
    private = duplicate(original)
    require(private is not original and private.verify() and ordinary_event_identity(private, descriptor) == ident,
            "failed private replay")
    counts = native.move_cast_before_replica(private)
    require(len(counts) == 2 and all(type(n) is int and n > 0 for n in counts) and counts[0] > counts[1],
            "no reduction in per-thread conversions")
    require(private.verify() and ordinary_event_identity(original, descriptor) == ident, "mutated original layout")
    profile = matrix.physical_profile(options)
    seed = dict(num_warps=selected["num_warps"], trial=0)
    anchor = matrix._observe(seed, options, grid, native, load, measure, profile)
    require(anchor["identity"] == control["reference"], "unbound ordinary seed")
    prior = matrix._observe(selected, options, grid, native, lambda _: (original, descriptor), measure, profile)
    moved = matrix._observe(selected, options, grid, native, lambda _: (private, descriptor), measure, profile,
                            placement=tuple(counts))
    require(prior["identity"] == ident and moved["identity"] != ident
            and prior["operand"][3] == counts[0] * selected["num_warps"], "mismatched cast multiplicity")
    # Preserve the full primary margin relative to the same ordinary seed.
    # The direct comparison holds the chosen matrix split fixed.
    proof = matrix.compare(anchor, moved, profile)
    margin = compare(prior, moved, profile)
    return private, dict(policy=POLICY, key=candidate_key(selected), layout=ident, binding=moved["identity"],
                         per_thread=counts, ordinary=proof, relative=margin, issue_tariffs=matrix.CAST_ISSUES)


def lower(original, metadata, selected, report, options, grid, native, load, measure, duplicate, normal_sha,
          validate, backend_error):
    """Fall back to the identical approved materialization on any failed proof or failed backend check."""
    event = report["matrix_cast_placement"] = dict(policy=POLICY, applied=False)
    try:
        alternative, proof = prepare(original, metadata.get("tensordesc_meta"), selected, report, options, grid,
                                     native, load, measure, duplicate, normal_sha)
        event.update(proof)
        from copy import deepcopy
        private = deepcopy(metadata)
        binding = proof["binding"]
        stages = validate(alternative, private, binding["normal_sha256"], binding)
        event["applied"] = True
        return alternative, private, stages
    except MISSING + (backend_error,) as error:
        event["rejection"] = str(error)
        return None
