"""Read-only service prices. A native lookup is not a scheduled event or a kernel time."""

from dataclasses import dataclass
from math import isclose, isfinite
from typing import Optional, Tuple

from .profiles import UNIFIED_POLICIES


@dataclass(frozen=True)
class ResourceDemand:
    resource: str
    scope: str
    interval_ns: float
    unit: str
    interval_bounds_ns: Optional[Tuple[float, float]] = None

    def __post_init__(self):
        if not self.resource or not self.scope or not self.unit:
            raise ValueError("missing resource or unit")
        _nonnegative(self.interval_ns)
        if self.interval_bounds_ns is not None:
            lo, hi = self.interval_bounds_ns
            _nonnegative(lo)
            _nonnegative(hi)
            if not lo <= self.interval_ns <= hi:
                raise ValueError("invalid resource interval bounds")


def _nonnegative(value):
    if type(value) not in (float, int) or not isfinite(value) or value < 0:
        raise ValueError("expected a finite non-negative number")


@dataclass(frozen=True)
class ServicePrice:
    """One provider's terms for a lookup. Only a bound event can own operations.

    A native-only result references its original table and alternative keys.
    Do not multiply terms by inventory observations or sum dependency latencies.
    """

    evidence: str
    source: str
    latency_ns: Optional[float] = None
    demands: Tuple[ResourceDemand, ...] = ()
    covered_operations: Tuple[int, ...] = ()
    dependencies: Tuple[int, ...] = ()
    latency_bounds_ns: Optional[Tuple[float, float]] = None

    def __post_init__(self):
        if self.evidence not in ("measured", "assumption", "native", "unknown", "bounded") or not self.source:
            raise ValueError("invalid price evidence")
        if self.latency_ns is not None:
            _nonnegative(self.latency_ns)
        if self.evidence in ("unknown", "native") and (
                self.latency_ns is not None or self.demands or self.latency_bounds_ns is not None):
            raise ValueError("unresolved terms cannot carry numeric prices")
        if self.evidence in ("measured", "assumption") and self.latency_ns is None and not self.demands:
            raise ValueError("missing price terms")
        if self.latency_bounds_ns is not None:
            lo, hi = self.latency_bounds_ns
            _nonnegative(lo)
            _nonnegative(hi)
            if lo > hi or (self.latency_ns is not None and not lo <= self.latency_ns <= hi):
                raise ValueError("invalid latency bounds")
        elif self.evidence == "bounded":
            raise ValueError("bounds required")
        if len(set(self.covered_operations)) != len(self.covered_operations):
            raise ValueError("duplicate operation in service")
        if set(self.covered_operations).intersection(self.dependencies):
            raise ValueError("internal dependency on covered operation")


class ServiceCatalog:
    """Expose profile terms after native matching. Never choose a fallback here."""

    def __init__(self, profile):
        self._semantic = profile.get("semantic_services", {})
        self._local = profile.get("semantic_local_pricing")
        self._launch = profile.get("launch_argument_pricing")
        self._unified = profile.get("layout_opt_policy") in UNIFIED_POLICIES
        self._hardware = profile.get("hardware_profile", {})
        self._wave = profile.get("hardware_profile", {}).get("wave_size")
        self._partitioning = profile.get("compute_partitioning", {})

    def semantic(self, key):
        return self.quote(dict(table="semantic_services", keys=[key], missing=key not in self._semantic))

    def quote(self, lookup):
        table, keys = lookup["table"], lookup["keys"]
        if not keys or type(lookup["missing"]) is not bool:
            raise ValueError("invalid native service lookup")
        if table == "launch_argument_pricing":
            key, = keys
            witness = lookup.get("witness", {})
            alias = key["same_axis_forwarded"]
            if (lookup["missing"] or type(alias) is not bool or
                    witness.get("same_axis_forwarded") is not alias or
                    witness.get("warm_joint_assumption") is not True or
                    witness.get("source_packets_per_potential_wave") != int(not alias)):
                raise ValueError("inconsistent implicit launch argument binding")
            price = self.warm_launch(key["scenario"], key["axis"])
            # The native graph forwards the SSA readiness of the first read.
            # No second latency, physical packet, or zero-cost event is created.
            return ServicePrice("native", "same-axis-launch-forwarding") if alias else price
        if table == "semantic_local_pricing":
            if lookup["missing"]:
                raise ValueError("a local quote must carry resolved terms")
            key, = keys
            return self.local_price(key, lookup.get("witness", {}).get("local_price", {}))
        if table != "semantic_services":
            # Complex packet plans are selected by native geometry proofs. Retain
            # the complete reference rather than inventing a scalar duration.
            return ServicePrice("unknown" if lookup["missing"] else "native", table)
        key, = keys
        entry = self._semantic.get(key)
        if (entry is None) != lookup["missing"]:
            raise ValueError("semantic lookup disagrees with profile")
        if entry is None:
            return ServicePrice("unknown", table)
        return self._price(entry)

    def warm_launch(self, scenario, axis):
        entry = self._launch or {}
        value = entry.get("completion_ns")
        if (not self._unified or self._wave != 64 or self._hardware.get("target") != "gfx936" or
                self._hardware["resources"]["compute_units"]["value"] != 80 or
                "tt.get_num_programs|->scalar:i32" in self._semantic or
                type(axis) is not int or axis not in (0, 1, 2) or
                entry.get("status") != "assumption" or entry.get("scenario") != scenario or
                scenario not in ("warm-joint-low-v1", "warm-joint-high-v1") or
                not isinstance(entry.get("source"), str) or not entry["source"] or
                type(value) not in (int, float) or not isfinite(value) or value <= 0):
            raise ValueError("invalid warm launch argument scenario")
        return ServicePrice("assumption", entry["source"], latency_ns=value)

    def _register_chain(self, terms):
        """Check each step of a dependency chain on a single physical pipeline."""
        chain = terms["register_chain"]
        keys = terms["anchor_keys"]
        if (not self._unified or not isinstance(chain, dict)
                or chain.get("schema") != "gfx936-register-chain-v1"
                or chain.get("scope") != "one-physical-wave-register-group"
                or chain.get("multiplicity_owner") != "native-task-builder"
                or chain.get("isa_equivalence_claimed") is not False or not chain.get("family")
                or any(k in terms for k in ("register_work", "issue_factor", "latency_factor", "independent_words"))
                or not isinstance(keys, list) or len(keys) < 2 or not all(isinstance(k, str) for k in keys)
                or not isinstance(chain.get("steps"), list) or len(chain["steps"]) != len(keys)):
            raise ValueError("invalid register chain shape")
        latency, interval = 0., 0.
        anchors = [self._semantic.get(k) for k in keys]
        if (not all(anchors) or terms.get("anchor_sources") != [x["source"] for x in anchors]
                or terms.get("anchor_status") != [x["status"] for x in anchors]):
            raise ValueError("register chain anchor identity mismatch")
        for key, entry, step in zip(keys, anchors, chain["steps"]):
            price = self._price(entry)
            demand, = price.demands
            if (not isinstance(step, dict) or step.get("anchor") != key or entry["pipeline"] != terms.get("pipeline")
                    or terms.get("scope") != demand.scope or terms.get("unit") != demand.unit
                    or price.evidence not in ("measured", "assumption")
                    or not price.latency_ns or step.get("latency_ns") != price.latency_ns
                    or step.get("interval_ns") != demand.interval_ns):
                raise ValueError("invalid register chain step")
            latency += price.latency_ns
            interval += demand.interval_ns
        result = self._price(dict(terms, status="assumption"))
        if (not isclose(result.latency_ns, latency, rel_tol=1e-12)
                or not isclose(terms["interval_ns"], interval, rel_tol=1e-12)
                or not isclose(result.demands[0].interval_ns, interval, rel_tol=1e-12)):
            raise ValueError("register chain totals do not match the calibrated steps")
        return result

    def local_price(self, key, terms):
        """Verify the native substitution against this exact profile, including units.

        The lowerer owns implementation proofs and the choice of an anchor. A
        receipt can explain that choice, never request a different substitution.
        """
        work = terms.get("register_work") if isinstance(terms, dict) else None
        widths = (1, 2, 4, 8, 16) if work and self._unified else (1, 2, 4, 8)
        if (self._local != "gfx936-wave64-v1" or self._wave != 64
                or self._hardware.get("target") != "gfx936"
                or self._hardware.get("resources", {}).get("compute_units", {}).get("value") != 80
                or key in self._semantic or not isinstance(terms, dict)
                or key != terms.get("key") or terms.get("evidence") != "assumption"
                or type(terms.get("waves_per_cta")) is not int
                or terms["waves_per_cta"] not in widths
                or not terms.get("rule") or not isinstance(terms.get("rule"), str)
                or terms.get("source") != self._local + ": " + terms["rule"]):
            raise ValueError("unbound semantic service substitution")
        if "register_chain" in terms:
            return self._register_chain(terms)
        keys = terms.get("anchor_keys")
        if not isinstance(keys, list) or len(keys) != 1 or not isinstance(keys[0], str):
            raise ValueError("expected one typed semantic anchor")
        anchor = self._semantic.get(keys[0])
        if (not anchor or anchor["pipeline"] != terms.get("pipeline")
                or [anchor["source"]] != terms.get("anchor_sources")
                or [anchor["status"]] != terms.get("anchor_status")):
            raise ValueError("semantic service anchor identity mismatch")
        for field in ("latency_factor", "issue_factor", "interval_ns", "latency_ns", "rate_elements_per_ns_cu"):
            _nonnegative(terms.get(field))
        if (any(type(terms[k]) is not int or terms[k] < 1 for k in ("issue_factor", "latency_factor"))
                or type(terms.get("independent_words")) is not bool):
            raise ValueError("missing semantic service factors")
        if work is not None:
            # Verify the native accounting, without selecting another anchor or
            # applying the CTA count a second time.
            if (not self._unified or not isinstance(work, dict)
                    or work.get("schema") != "gfx936-register-work-v1"
                    or work.get("scope") != "one-physical-wave-register-group"
                    or work.get("multiplicity_owner") != "native-task-builder"
                    or work.get("isa_equivalence_claimed") is not False
                    or not work.get("family") or type(work.get("bits")) is not int
                    or work["bits"] not in (8, 16, 32, 64) or work.get("word_bits") != 32
                    or type(work.get("words")) is not int or work["words"] != (work["bits"] + 31) // 32
                    or work["words"] != terms["issue_factor"] or terms["latency_factor"] != 1
                    or terms["independent_words"] != (work["words"] > 1)
                    or work.get("representation") not in ("lane-dwords", "uniform-dwords")
                    or ("valu" if work["representation"] == "lane-dwords" else "scalar_alu") != terms["pipeline"]):
                raise ValueError("inconsistent native register work")
        original = self._price(anchor)
        if not original.latency_ns or original.evidence not in ("measured", "assumption"):
            raise ValueError("invalid semantic service anchor")
        latency = original.latency_ns * terms["latency_factor"]
        if terms["independent_words"]:
            # First result latency plus the issue spacing for the other words.
            latency += (terms["issue_factor"] - 1) * original.demands[0].interval_ns
        price = self._price(dict(terms, status="assumption"))
        demand, = price.demands
        if (terms.get("unit") != demand.unit or terms.get("scope") != demand.scope
                or not isclose(demand.interval_ns, terms["interval_ns"], rel_tol=1e-12)
                or not isclose(latency, price.latency_ns, rel_tol=1e-12)
                or not isclose(anchor["rate_elements_per_ns_cu"] / terms["issue_factor"],
                               terms["rate_elements_per_ns_cu"], rel_tol=1e-12)):
            raise ValueError("semantic service units or calibration mismatch")
        return price

    def _price(self, entry):
        pipeline = entry["pipeline"]
        rate = entry["rate_elements_per_ns_cu"]
        _nonnegative(rate)
        if not rate or type(self._wave) is not int or self._wave <= 0:
            raise ValueError("invalid service rate or wave size")
        # Nominal interval per wave group. Active waves, repetitions and
        # special resource routing are applied by the native scheduler.
        partitions = self._partitioning
        partitioned = pipeline in partitions.get("pipelines", ())
        count = partitions["count"] if partitioned else 1
        if type(count) is not int or count <= 0:
            raise ValueError("invalid issue partition count")
        scope = "partition" if partitioned else "cu"
        if pipeline == "wave_predicate_issue":
            scope = "wave"
        if pipeline in ("lds_store", "lds_atomic"):
            scope, count = "cu", 1
        demand = ResourceDemand(pipeline, scope, self._wave * count / rate, "wave_group")
        return ServicePrice(entry["status"], entry["source"], entry["latency_ns"], (demand,))
