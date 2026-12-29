"""Opt-in gfx936 calibration, bound before the JIT and backend cache lookups.

Static shape is never a service key. A quote can depend on a verified
instruction domain, the toolchain and the explicitly selected scenario.
Unknown compiler conditions leave that particular service unpriced.
"""

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path

from ..core.profiles import UNIFIED_V2, _prepare_preset, bundled_layout_price, unified_event_profile
from ..policy.eligibility import POLICY
from .analytic import SERVICE_PROFILE_MAX_BYTES


EXPERIMENT = "gfx936-joint-v1"
VNEXT_EXPERIMENT = "gfx936-joint-v2"
EXPERIMENTS = (EXPERIMENT, VNEXT_EXPERIMENT)
VNEXT_CATALOG = "gfx936_joint_calibration_v2.json"
VNEXT_CATALOG_SHA = "5d14c315cdf4bf87729b2b814b57a4a5f6717d3d84e8b61f9c8614e56266b69f"
CATALOG = "gfx936_joint_calibration_v1.json"
CATALOG_SHA = "23ec536e83c0ba456e39350cc87657f30d750f5468539dac019d85950c2cd6e9"
SCENARIOS = tuple((p, lds) for p in (0, 16, 64) for lds in ("legacy", "wave-only"))
_LOCAL = "gfx936-wave64-v1"
FEATURES = dict(semantic_local_pricing=_LOCAL, control_flow_scenarios="cta-static-v1",
                layout_opt_policy=POLICY, reduction_local_pricing=_LOCAL, layout_region_pricing=_LOCAL,
                global_buffer_linear_pricing="workload-v1")


def _canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(payload):
    return sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class InstructionDomain:
    compiler_sha256: str | None
    ocml_sha256: str | None
    ordinary: bool
    feedback: bool


@lru_cache(maxsize=8)
def _file_digest(path, size, mtime, ctime):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _identity(path):
    try:
        path = Path(path).resolve(strict=True)
        st = path.stat()
        return _file_digest(path, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except (TypeError, OSError):
        return None


def instruction_domain(backend, options, knobs):
    """Resolve the actual compiler inputs before HIPOptions is constructed."""
    def get(key, default):
        value = options.get(key)
        return value if value is not None else default

    target = get("arch", knobs.runtime.override_arch or backend.target.arch)
    if target != "gfx936" or backend.target.warp_size != 64 or get("num_ctas", 1) != 1:
        raise ValueError("gfx936-joint-v1 requires gfx936, Wave64, one CTA per workgroup")
    env = os.environ
    ordinary = not any((get("debug", False), get("instrumentation_mode", ""),
                        get("wasp_enabled", False), get("wdra_enabled", False),
                        knobs.compilation.enable_asan, env.get("LLVM_PASS_PLUGIN_PATH"),
                        env.get("DISABLE_LLVM_OPT", "") not in ("", "0")))
    feedback = (get("enable_fp_fusion", knobs.language.default_fp_fusion) is True
                and get("allow_flush_denorm", False) is False and get("waves_per_eu", 1) == 1
                and get("schedule_hint", "none") == "none"
                and get("instruction_sched_variant", "none") == "none")
    # HIPOptions always replaces the OCML path with this device library.
    library = Path(backend.path_to_rocm()) / "amdgcn/bitcode/ocml.bc"
    return InstructionDomain(_identity(backend.path_to_rocm_clang()), _identity(library), ordinary, feedback)


def _catalog(raw):
    data = json.loads(raw)
    if (_digest(_canonical(data)) != CATALOG_SHA or data.get("schema") != "gfx936-joint-calibration-v1"
            or (data["target"], data["wave_size"], data["compute_units"]) != ("gfx936", 64, 80)
            or data["target_timings_used"] is not False):
        raise ValueError("unverified gfx936 calibration data")
    rates = data["semantic"]
    if (set(rates) != set(data["semantic_domain"]) or _digest(_canonical(rates)) != data["semantic_sha256"]
            or data["semantic_units"] != {"latency_ns": "ns/dependent-step",
                                          "rate_elements_per_ns_cu": "elements/ns/CU"}):
        raise ValueError("invalid instruction service identities or units")
    for key, item in rates.items():
        values = (item.get("latency_ns"), item.get("rate_elements_per_ns_cu"))
        if (item.get("pipeline") != "valu" or not item.get("source")
                or item.get("status") not in ("assumption", "measured")
                or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in values)):
            raise ValueError("invalid instruction service for " + key)
    return data


def _valid_sha(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(x in "0123456789abcdef" for x in value))


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _exact_phase_key(case):
    """Canonical identity for exact phase rows, independent of numeric terms."""
    key = {k: v for k, v in case.items() if k not in ("issue_ns", "completion_ns")}
    key.setdefault("packets_per_stripe", 1)
    key.setdefault("wave_role", "all")
    key.setdefault("grid_ctas", 0)
    if key.get("packets") == 1 or key.get("lane_pattern") == "zero":
        key["packet_order"] = "wave-major"
    return _canonical(key)


def _composition(raw):
    data = json.loads(raw)
    if (_digest(_canonical(data)) != VNEXT_CATALOG_SHA or
            data.get("schema") != "gfx936-joint-calibration-composition-v1" or
            (data.get("target"), data.get("wave_size"), data.get("compute_units")) != ("gfx936", 64, 80) or
            data.get("target_candidate_timings_used") is not False or
            (data.get("base_catalog"), data.get("base_catalog_sha256")) != (CATALOG, CATALOG_SHA)):
        raise ValueError("unverified gfx936 joint calibration composition")
    archives = data.get("archives")
    if (not isinstance(archives, list) or not archives or len(archives) > 8 or
            any(set(x) != {"archive_id", "filename", "sha256"} or
                not isinstance(x["archive_id"], str) or not x["archive_id"] or
                not isinstance(x["filename"], str) or Path(x["filename"]).name != x["filename"] or
                not x["filename"].endswith(".json") or not _valid_sha(x["sha256"])
                for x in archives) or len({x["archive_id"] for x in archives}) != len(archives)):
        raise ValueError("invalid independent calibration archive list")
    return data


def _archive(raw, fingerprint, archive_id):
    data = json.loads(raw)
    if (_digest(_canonical(data)) != fingerprint or
            data.get("schema") != "gfx936-phase-exact-calibration-archive-v1" or
            data.get("archive_id") != archive_id or
            (data.get("target"), data.get("wave_size"), data.get("compute_units")) != ("gfx936", 64, 80) or
            data.get("target_candidate_timings_used") is not False or
            not _valid_sha(data.get("independent_receipt_sha256")) or not data.get("evidence_source")):
        raise ValueError("unverified independent exact phase archive")
    requires = data.get("requires", {})
    if (set(requires) != {"ordinary", "compiler_sha256"} or requires["ordinary"] is not True or
            not _valid_sha(requires["compiler_sha256"])):
        raise ValueError("invalid independent calibration compiler domain")
    evidence = data.get("sources")
    if (not isinstance(evidence, list) or not evidence or
            any(not _valid_sha(row.get("sha256")) or
                type(row.get("new_exact_proposed")) is not int or row["new_exact_proposed"] < 0
                for row in evidence)):
        raise ValueError("invalid independent repeated measurement provenance")
    phases = data.get("phases")
    if not isinstance(phases, dict) or set(phases) != {"0", "16", "64"}:
        raise ValueError("invalid independent calibration phase roster")
    required = {"direction", "lane_bytes", "waves_per_cta", "active_ctas_per_cu", "packets",
                "lane_pattern", "packet_order", "issue_ns", "completion_ns"}
    keys = None
    for entries in phases.values():
        if not isinstance(entries, list) or not entries or len(entries) > 256:
            raise ValueError("empty or excessive independent phase archive")
        phase_keys = set()
        for entry in entries:
            case, observations = entry.get("case", {}), entry.get("observations")
            if (not required <= case.keys() or entry.get("role") not in ("calibration", "holdout") or
                    entry.get("repeat_qualified") is not True or
                    any(type(case[k]) is not int or case[k] <= 0 for k in
                        ("lane_bytes", "waves_per_cta", "active_ctas_per_cu", "packets")) or
                    not _positive(case["issue_ns"]) or not _positive(case["completion_ns"]) or
                    case["completion_ns"] <= case["issue_ns"] or
                    not isinstance(observations, list) or len(observations) != 2):
                raise ValueError("invalid independently repeated exact case")
            for observation in observations:
                price = observation.get("price", {})
                if (not _valid_sha(observation.get("raw_sha256")) or not observation.get("id") or
                        type(observation.get("maximum_resident_ctas")) is not int or
                        observation["maximum_resident_ctas"] < case["active_ctas_per_cu"] or
                        set(price) != {"I", "R", "D"} or not all(map(_positive, price.values())) or
                        not math.isclose(price["I"] + price["R"], price["D"], rel_tol=1e-12, abs_tol=1e-12)):
                    raise ValueError("invalid independent observation or unit")
            first, second = observations
            if (first["id"] != second["id"] or first["raw_sha256"] == second["raw_sha256"] or
                    first["maximum_resident_ctas"] != second["maximum_resident_ctas"]):
                raise ValueError("independent exact repetitions must agree in identity and capacity")
            measured_issue = (first["price"]["I"] + second["price"]["I"]) / 2
            measured_remaining = (first["price"]["R"] + second["price"]["R"]) / 2
            if (not math.isclose(case["issue_ns"], measured_issue, rel_tol=1e-12, abs_tol=1e-12) or
                    not math.isclose(case["completion_ns"], measured_issue + measured_remaining,
                                     rel_tol=1e-12, abs_tol=1e-12)):
                raise ValueError("exact case does not equal its repeated direct observations")
            key = _exact_phase_key(case)
            if key in phase_keys:
                raise ValueError("duplicate independent exact phase key")
            phase_keys.add(key)
        if keys is None:
            keys = phase_keys
        elif phase_keys != keys:
            raise ValueError("independent calibration phase domains differ")
    if sum(row["new_exact_proposed"] for row in evidence) != len(keys):
        raise ValueError("independent calibration provenance count mismatch")
    return data


def _phase_archive_composition(base, regular_cases, domain, experiment):
    """Compose an independently pinned archive set; never overwrite or extrapolate."""
    if experiment == EXPERIMENT:
        return base["phases"], {}
    if experiment != VNEXT_EXPERIMENT:
        raise ValueError("unknown layout pricing experiment")
    manifest = _composition(bundled_layout_price(VNEXT_CATALOG))
    phases = deepcopy(base["phases"])
    regular_keys = {_exact_phase_key(row) for row in regular_cases}
    applied, skipped = [], {}
    for source in manifest["archives"]:
        archive_id = source["archive_id"]
        archive = _archive(bundled_layout_price(source["filename"]), source["sha256"], archive_id)
        if not domain.ordinary or domain.compiler_sha256 != archive["requires"]["compiler_sha256"]:
            skipped["calibration-archive:" + archive_id] = "compiler-or-pipeline-outside-calibration"
            continue
        for phase, supplement in phases.items():
            additions = [row["case"] for row in archive["phases"][phase]]
            keys = {_exact_phase_key(case) for case in additions}
            existing = {_exact_phase_key(case) for case in supplement["cases"]}
            if keys & (regular_keys | existing) or len(supplement["cases"]) + len(additions) > 256:
                raise ValueError("independent phase calibration duplicates an existing price")
            supplement["cases"].extend(additions)
        applied.append(source)
    if applied:
        archive_ids = ", ".join(x["archive_id"] for x in applied)
        for supplement in phases.values():
            binding = dict(base=supplement["calibration_sha256"], archives=applied,
                           composition_sha256=VNEXT_CATALOG_SHA)
            supplement["calibration_sha256"] = _digest(_canonical(binding))
            supplement["source"] += "; independent exact calibration archives: " + archive_ids
            if len(supplement["source"]) > 4096:
                raise ValueError("independent phase calibration source exceeds native limit")
    return phases, skipped


def _services(data, domain, previous):
    """Never overwrite a pre-existing typed price or infer a data-dependent rate."""
    added, skipped = {}, {}
    for key, item in data["semantic"].items():
        required = data["semantic_domain"][key]
        if key in previous:
            skipped[key] = "preexisting-typed-service"
        elif not domain.ordinary or domain.compiler_sha256 != data["compiler_sha256"]:
            skipped[key] = "compiler-or-pipeline-outside-calibration"
        elif required not in ("builtin-chain", "ocml-chain", "valu-opcode"):
            skipped[key] = "unknown-service-domain"
        elif required != "valu-opcode" and not domain.feedback:
            skipped[key] = "feedback-options-outside-calibration"
        elif required == "ocml-chain" and domain.ocml_sha256 != data["ocml_sha256"]:
            skipped[key] = "ocml-outside-calibration"
        else:
            added[key] = item
    return added, skipped


@lru_cache(maxsize=6)
def _resolve(domain, experiment=EXPERIMENT):
    """Resolve the native payloads and their separate diagnostic exclusions."""
    if not isinstance(domain, InstructionDomain):
        raise ValueError("missing actual compilation context")
    data = _catalog(bundled_layout_price(CATALOG))
    nominal = bundled_layout_price("nominal.json")
    if _digest(nominal) != data["nominal_sha256"]:
        raise ValueError("calibration belongs to another nominal service profile")
    profile = json.loads(unified_event_profile(nominal))
    if FEATURES.keys() & profile.keys():
        raise ValueError("conflicting features in nominal service profile")
    profile.update(FEATURES)
    if experiment == VNEXT_EXPERIMENT:
        profile["layout_opt_policy"] = UNIFIED_V2
    added, skipped = _services(data, domain, profile["semantic_services"])
    profile["semantic_services"].update(added)
    phases, archive_skips = _phase_archive_composition(
        data, profile["buffer_concurrency"]["cases"], domain, experiment)
    skipped.update(archive_skips)
    for phase, _ in SCENARIOS:
        supplement = phases[str(phase)]
        if (supplement["scenario"] != f"allocation-phase-{phase}" or
                supplement["schema"] != "gfx936-buffer-phase-supplement-v1"):
            raise ValueError("inconsistent buffer calibration scenario")
    result = _prepare_preset(profile, phases, SCENARIOS, SERVICE_PROFILE_MAX_BYTES)
    # Diagnostics are not price fields. The native profile has a closed
    # schema, and skipping a single service must not invalidate the others.
    return result, tuple(sorted(skipped.items()))


def profiles(domain, experiment=EXPERIMENT):
    """Produce independent native scenarios over one instruction basis."""
    return _resolve(domain, experiment)[0]


def bind(name, backend, options, bound, knobs):
    """Use one preset or explicit files. Rebinding the same JIT options is idempotent."""
    if name not in EXPERIMENTS:
        raise ValueError("unknown layout pricing experiment")
    if (bound.get("layout_analytic_deployment") != "unified"
            or bound.get("layout_analytic_allow_assumptions") is not True):
        raise ValueError(f"{name} needs unified scoring with assumptions enabled")
    if any(os.environ.get("FLAGTREE_EARLY_ANALYTIC_" + suffix)
           for suffix in ("PROFILE", "COMPARISON_PROFILES")):
        raise ValueError("cannot mix a named layout experiment with profile files")
    entries = profiles(instruction_domain(backend, options, knobs), name)
    incoming = (options.get("layout_analytic_profile"), *(options.get("layout_analytic_comparison_profiles") or ()))
    if any(incoming) and incoming != entries:
        raise ValueError("cannot replace explicit or previously bound layout profiles")
    return dict(bound, layout_analytic_profile=entries[0], layout_analytic_comparison_profiles=entries[1:])


def describe(domain, experiment=EXPERIMENT):
    """A portable recipe for reproducing the binding without embedding large tables."""
    if experiment not in EXPERIMENTS:
        raise ValueError("unknown layout pricing experiment")
    calibration_sha = CATALOG_SHA if experiment == EXPERIMENT else VNEXT_CATALOG_SHA
    result = dict(experiment=experiment, calibration_sha256=calibration_sha, target_timings_used=False,
                  profiles=[dict(phase=phase, lds=lds, sha256=_digest(value))
                            for (phase, lds), value in zip(SCENARIOS, profiles(domain, experiment), strict=True)],
                  skipped=dict(_resolve(domain, experiment)[1]))
    if experiment == VNEXT_EXPERIMENT:
        result["calibration_archives"] = _composition(bundled_layout_price(VNEXT_CATALOG))["archives"]
    return result
