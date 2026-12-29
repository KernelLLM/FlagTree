"""Adapt uncovered-only models to frozen proposals without committing any layout."""

from hashlib import sha256

from ..core.identity import candidate_key
from ..providers import load_provider
from ..registry import PRICE_MODELS, SPECIALISTS
from .dispatch import WaveProposal


def propose_special(fallback_rows, baseline, report, options, grid, hcu, root, stage,
                    load_normal, load_ordinary):
    """Apply the existing specialty policies lazily, only to uncovered rows."""
    if load_normal is None:
        return None

    fallback_keys = {candidate_key(row) for row in fallback_rows}
    checked_fallback = {
        width: [point for point in points if (int(width), point.get("trial")) in fallback_keys]
        for width, points in report.get("wave_generation", {}).get("normal_ttgir_checked", {}).items()
    }

    def pressure(spec):
        if len(fallback_rows) <= 1 or not report.get("transport_estimate"):
            return None
        provider = load_provider(spec)
        if not provider.enabled():
            return None

        def load_pressure_normal(row):
            warps, trial = candidate_key(row)
            module, _ = load_normal(warps, trial)
            if module is None or not module.verify() or module.get_int_attr("ttg.num-warps") != warps:
                raise ValueError("prevalidated normal TTGIR unavailable for matrix pressure")
            return module, sha256(module.str_nodebug().encode()).hexdigest()

        selected, evidence = provider.choose(
            baseline, fallback_rows, options, grid, hcu, load_pressure_normal, load_ordinary)
        return normal_proposal(spec, selected, evidence)

    def normal_proposal(spec, selected, evidence):
        report[spec.name] = evidence
        if selected is not None:
            return WaveProposal(candidate_key(selected), evidence["policy"],
                                normal_sha=evidence["selected"]["normal_sha256"])

    def masked(spec):
        if len(fallback_rows) <= 1 or not report.get("dynamic_work"):
            return None
        provider = load_provider(spec)
        if provider.selected_policy():
            selected, evidence = provider.choose(
                fallback_rows, report["dynamic_work"], lambda row: load_normal(*candidate_key(row))[0])
            return normal_proposal(spec, selected, evidence)

    def atomic(spec):
        if not report.get("dynamic_work") or not baseline:
            return None
        provider = load_provider(spec)
        if not provider.selected_policy():
            return None
        try:
            chosen, evidence = provider.choose(
                baseline, fallback_rows, report["dynamic_work"], lambda row: load_normal(*candidate_key(row)))
            report[spec.name] = evidence
            if chosen is not None:
                module, private, selected = chosen
                # The legacy receipt has no top-level policy for this proposal.
                return WaveProposal(candidate_key(selected), None, prepared=(module, private))
        except (ValueError, RuntimeError, KeyError, IndexError) as error:
            report[spec.name] = dict(policy=provider.selected_policy(), decision="compiler-default",
                                     unavailable=str(error))

    def span(spec):
        if len(fallback_rows) <= 1:
            return None
        provider = load_provider(spec)
        if not provider.enabled():
            return None
        operand_metadata = {}

        def load_operand_normal(row):
            key = candidate_key(row)
            module, operand_metadata[key] = load_normal(*key)
            if module is None:
                raise ValueError("prevalidated normal TTGIR unavailable for operand span")
            return module

        module, evidence = provider.choose(options.num_warps, checked_fallback, options, hcu, load_operand_normal)
        report[spec.name] = evidence
        if module is not None:
            key = candidate_key(evidence["selected"])
            return WaveProposal(key, evidence["policy"], prepared=(module, operand_metadata[key]))

    def prepared(spec, chosen, evidence):
        report[spec.name] = evidence
        if chosen is not None:
            arm = evidence["selected"]
            return WaveProposal((arm["w"], arm["t"]), evidence["policy"], prepared=chosen)

    def predicate(spec):
        if len(fallback_rows) <= 1:
            return None
        provider = load_provider(spec)
        if provider.selected_policy():
            try:
                result = provider.choose(options.num_warps, checked_fallback, options, grid, hcu, load_normal, root)
                return prepared(spec, *result)
            except (ValueError, RuntimeError, KeyError, IndexError) as error:
                report[spec.name] = dict(policy=provider.selected_policy(), decision="compiler-default",
                                         unavailable=str(error))

    def keyed(spec):
        if len(fallback_rows) <= 1:
            return None
        provider = load_provider(spec)
        if provider.selected_policy():
            return prepared(spec, *provider.choose(options.num_warps, checked_fallback, options, grid, hcu, load_normal))

    adapters = {
        "matrix_pressure": pressure, "masked_mean": masked, "atomic_exchange": atomic,
        "loop_operand_span": span, "grid_predicate_direction": predicate, "keyed_workload": keyed,
    }
    for spec in SPECIALISTS:
        proposal = adapters[spec.name](spec)
        if proposal is not None:
            return proposal
    if len(fallback_rows) <= 1:
        return None

    from ..config.presets import policy_setting

    binding = options.layout_execution_context
    estimators = []
    for spec in PRICE_MODELS:
        if policy_setting(spec.setting) != "1":
            continue
        provider = load_provider(spec)
        if spec.name == "grouped_read_price":
            if provider.accepts_context(binding):
                estimators.append((spec.name, provider.choose_grouped_read_price, (binding,), {}))
        elif spec.name == "dual_recurrence_price":
            if provider.accepts_context(binding, options):
                estimators.append((spec.name, provider.choose_dual_recurrence_price,
                                   (options, grid, hcu, options.layout_analytic_profile), {"stage": stage}))
        elif spec.name == "dual_paged_price":
            if provider.accepts_context(binding, options):
                estimators.append((spec.name, provider.choose_dual_paged_price, (binding,),
                                   {"native": hcu, "stage": stage, "options": options,
                                    "layout_storage_context": options.layout_storage_context}))
        elif spec.name == "linked_matrix_price":
            if provider.eligible_context(binding) is not None:
                estimators.append((spec.name, provider.choose_linked_matrix_price, (binding, hcu), {}))
        else:
            raise ValueError(f"unregistered price adapter: {spec.name}")

    if estimators:
        frozen = {}
        for width, points in checked_fallback.items():
            for point in points:
                if "trial" not in point:
                    continue
                key = int(width), point["trial"]
                module, private = load_normal(*key)
                if module is not None:
                    frozen[key] = module, private
        modules = [(key, item[0]) for key, item in frozen.items()]
        for name, estimate, args, kwargs in estimators:
            winner, evidence = estimate(modules, (options.num_warps, 0), *args, **kwargs)
            report[name] = evidence
            if winner is not None:
                return WaveProposal(winner, evidence["model"]["policy"], prepared=frozen[winner])
    return None
