"""One compiler-verified physical view for a single frozen search.

The early materialization stays immutable for lineage and backend checks.
Only a descriptor-bound normal suffix can feed an active physical pool.
"""

from copy import deepcopy
from functools import partial
import json
import time

from .identity import candidate_key, digest, ordinary_event_identity
from .profiles import UNIFIED_V2, evaluator_fields

VERSION = "normal-ttgir-physical-v4"
LDS_CAPACITY_SCHEMA = "hcu-normal-lds-capacity-v1"
NORMAL_LDS_MODE = "normal-backend-allocation"
LDS_ALLOCATION_PREFIX = (
    "update_async_wait_count", "optimize_lds_usage", "scf_to_cf", "gluon_inliner",
    "index_to_llvmir", "allocate_shared_memory",
)
_ERRORS = (KeyError, IndexError, OSError, RuntimeError, TypeError, ValueError)


def normal_policy(options):
    payload = getattr(options, "layout_analytic_profile", None)
    try:
        profile = evaluator_fields(payload) if isinstance(payload, str) else payload
    except ValueError:
        return False
    return isinstance(profile, dict) and profile.get("layout_opt_policy") == UNIFIED_V2


def allocation_for_resources(resources):
    """Read the capacity appropriate to the provenance of the resource record."""
    if "normal_lds_capacity" in resources:
        return resources["normal_lds_capacity"]
    return resources.get("lds_current", {})


def normal_lds_capacity(native, module, row):
    read = getattr(native, "normal_lds_capacity", None)
    if not callable(read):
        raise ValueError("unavailable descriptor-bound Normal LDS reader")
    return read(module, row)


class PhysicalInputs:
    """Keep modules, descriptor identities and analysis caches local to one search."""

    def __init__(self, run):
        self.run = run
        self.entries = {}
        self.shared = {}
        self.allocations = {}
        self.module_bindings = {}
        self._analysis = None
        self.active = False
        self.stats = dict(stage=VERSION, bound=0, unavailable=[], same_projection=0,
                          same_materialization=0, reads=0, shared_hits=0, shared_misses=0,
                          analysis_hits=0, analysis_misses=0, service_hits=0, service_misses=0)

    def bind(self, rows):
        if self.active:
            raise ValueError("normal pool already bound")
        self.active = True
        start = time.perf_counter()
        ref_key = (self.run.options.num_warps, 0)
        for row in rows:
            key = candidate_key(row)
            if key in self.entries:
                raise ValueError("duplicate physical candidate")
            row["early_input_sha256"] = row["input_sha256"]
            row["early_failure"] = row.get("failure")
            row["input_sha256"] = row["physical_input_sha256"] = None
            try:
                if row.get("failure") == "candidate changed logical shapes, types, attributes or SSA":
                    raise ValueError(row["failure"])
                identity = self.run.describe_verified_event(row)
                if identity is None:
                    raise ValueError("normal suffix unavailable")
                metadata = dict(self.run.metadata)
                module = self.run.frozen_normal(*key, metadata, compiler_default=key[1] == 0)
                if (module is None or not module.verify() or module.get_int_attr("ttg.num-warps") != key[0]
                        or ordinary_event_identity(module, metadata.get("tensordesc_meta")) != identity):
                    raise ValueError("normal TTGIR, width or descriptor ABI changed")
                sha = identity["normal_sha256"]
                self.entries[key] = (module, metadata, dict(identity), row["materialized_input_sha256"])
                self.module_bindings.setdefault(id(module), set()).add(identity["normal_with_abi_sha256"])
                row.update(input_sha256=sha, physical_input_sha256=sha, failure=None,
                           normal_ttgir_sha256=identity["normal_with_abi_sha256"])
                self.stats["bound"] += 1
                self.stats["same_projection"] += int(sha == row["early_input_sha256"])
                self.stats["same_materialization"] += int(sha == row["materialized_input_sha256"])
            except _ERRORS as error:
                self.stats["unavailable"].append(dict(key=key, reason=str(error)))
                row["ordinary_event_identity_conflict"] = "normal-physical-input-unavailable"
                if row["failure"] != "candidate changed logical shapes, types, attributes or SSA":
                    row["failure"] = row["ordinary_event_identity_conflict"]
        for row in rows:
            if ref_key not in self.entries:
                row["ordinary_event_identity_conflict"] = "normal-reference-unavailable"
            elif row["physical_input_sha256"]:
                row["ordinary_event_binding"] = dict(
                    **self.entries[candidate_key(row)][2], reference=dict(self.entries[ref_key][2]),
                    materialized_input_sha256=row["materialized_input_sha256"],
                    early_input_sha256=row["early_input_sha256"])
        config = getattr(self.run, "local_allocation_config", None)
        if callable(config):
            self.stats["normal_lds_capacity"] = [
                dict(num_warps=row["num_warps"], trial=row["trial"], **self.capacity(self.read(row), row))
                for row in rows if row["physical_input_sha256"]
            ]
        self.stats["bind_seconds"] = time.perf_counter() - start
        self.run.report["physical_inputs"] = self.stats

    def analysis(self, native):
        """Share the same bound readers through scoring and final risk review."""
        if not self.active:
            raise ValueError("Normal readers require a frozen pool")
        if self._analysis is None:
            self._analysis = PhysicalAnalysis(native, self)
        elif self._analysis._native is not native:
            raise ValueError("inconsistent native analysis provider")
        return self._analysis

    def normal(self, warps, trial, metadata, *, compiler_default=False):
        if not self.active:
            if self.run.frozen_normal is None:
                return None
            return self.run.frozen_normal(warps, trial, metadata, compiler_default=compiler_default)
        entry = self.entries.get((warps, trial))
        if entry is None or compiler_default != (trial == 0):
            return None
        module, saved, _, _ = entry
        metadata.update(saved)
        self.stats["reads"] += 1
        return module

    def read(self, row, scored=False):
        if not self.active:
            return self.run.load_cost_input(row, scored)
        entry = self.entries.get(candidate_key(row))
        if (entry is None or row["materialized_input_sha256"] != entry[3]
                or row.get("physical_input_sha256") != entry[2]["normal_sha256"]
                or row.get("normal_ttgir_sha256") != entry[2]["normal_with_abi_sha256"]):
            raise ValueError("unbound physical input")
        self.stats["reads"] += 1
        return entry[0]

    def event(self, row):
        if not self.active:
            return self.run.load_verified_event(row)
        module = self.read(row)
        return module, self.entries[candidate_key(row)][1].get("tensordesc_meta")

    def measure(self, module, *, binding=None, config_sha=None):
        if not self.active:
            return self.run.measure_local(module)
        members = self.module_bindings.get(id(module), set())
        if binding is None:
            if len(members) != 1:
                raise ValueError("ambiguous or unbound measured Normal module")
            binding, = members
        elif binding not in members:
            raise ValueError("unbound measured Normal descriptor ABI")
        if config_sha is None:
            config = getattr(self.run, "local_allocation_config", None)
            if callable(config):
                config_sha = self._config_identity(config())
        key = binding, config_sha
        if key not in self.shared:
            self.stats["shared_misses"] += 1
            self.shared[key] = self.run.measure_local(module)
        else:
            self.stats["shared_hits"] += 1
        return self.shared[key]

    @staticmethod
    def _config_identity(config):
        return digest(json.dumps(config, sort_keys=True, separators=(",", ":")))

    def capacity(self, module, row):
        if self.read(row) is not module:
            raise ValueError("unbound Normal LDS capacity module")
        _, meta, identity, _ = self.entries[candidate_key(row)]
        if ordinary_event_identity(module, meta.get("tensordesc_meta")) != identity:
            raise ValueError("Normal changed before LDS capacity read")
        config = self.run.local_allocation_config()
        config_sha = self._config_identity(config)
        binding = identity["normal_with_abi_sha256"]
        key = binding, config_sha
        if key not in self.allocations:
            receipt = dict(schema=LDS_CAPACITY_SCHEMA, available=False, allocated_bytes=None,
                           **identity, allocation_config=config, allocation_config_sha256=config_sha)
            try:
                size = self.measure(module, binding=binding, config_sha=config_sha)
                if type(size) is not int or size < 0:
                    raise ValueError("missing actual Normal LDS allocation")
                receipt.update(available=True, allocated_bytes=size, reason=None)
            except _ERRORS as error:
                receipt["reason"] = str(error)
            self.allocations[key] = receipt
        return deepcopy(self.allocations[key])

    def check_decision(self, baseline, row, choice, expected, proof):
        """Require the exact reference and executable, including descriptor ABI."""
        for bound in (baseline, row):
            self.read(bound)
            key = candidate_key(bound)
            if self.run.describe_verified_event(bound) != self.entries[key][2]:
                raise ValueError("physical decision changed normal binding")
        sha = row["physical_input_sha256"]
        if expected is not None and expected != sha:
            raise ValueError("physical decision changed normal layout")
        if choice.get("ordinary_event_binding") is not None and (
                choice["ordinary_event_binding"] != row.get("ordinary_event_binding")
                or choice["ordinary_event_binding"]["reference"] != self.entries[candidate_key(baseline)][2]):
            raise ValueError("event decision changed normal reference")
        if proof and (proof != sha or choice["baseline_projection_sha256"] != baseline["physical_input_sha256"]):
            raise ValueError("resource proof differs from frozen normal pair")

    def verify(self):
        # Model passes must use private copies. Never publish a mutated candidate.
        for (w, _), (module, meta, expected, _) in self.entries.items():
            if (module.get_int_attr("ttg.num-warps") != w
                    or ordinary_event_identity(module, meta.get("tensordesc_meta")) != expected):
                raise ValueError("physical analysis mutated the frozen normal pool")


class PhysicalAnalysis:
    """Cache only immutable results of read-only probes, scoped to the frozen pool."""

    _READERS = ("analyze_current_layout_transport_closure", "analyze_early_layout",
                "projected_mmac_replica_facts", "projected_structural_service", "early_wave_supply_resources")

    def __init__(self, native, inputs):
        self._native = native
        self._inputs = inputs
        self._stats = inputs.stats
        self._cache = {}
        # Module objects remain alive throughout this search. Only these exact
        # modules qualify. Analysis copies and source programs never alias them.
        self._members = {id(module): identity["normal_with_abi_sha256"]
                         for module, _, identity, _ in inputs.entries.values()}

    def __getattr__(self, name):
        fn = getattr(self._native, name)
        return partial(self._read, name, fn) if name in self._READERS else fn

    def _read(self, name, fn, module, *args, **kwargs):
        identity = self._members.get(id(module))
        if identity is None:
            return fn(module, *args, **kwargs)
        key = (name, identity, json.dumps([args, kwargs], sort_keys=True, separators=(",", ":")))
        if key in self._cache:
            self._stats["analysis_hits"] += 1
            return self._cache[key]
        value = fn(module, *args, **kwargs)
        self._stats["analysis_misses"] += 1
        if isinstance(value, str):
            self._cache[key] = value
        return value

    def normal_lds_capacity(self, module, row):
        return self._inputs.capacity(module, row)

    def cached_normal_service(self, module, context, payload, grid, read):
        identity = self._members.get(id(module))
        if identity is None:
            return read(self._native, module, context, payload, grid)
        key = ("normal-service", identity, context, payload, tuple(grid))
        if key not in self._cache:
            self._stats["service_misses"] += 1
            self._cache[key] = read(self._native, module, context, payload, grid)
        else:
            self._stats["service_hits"] += 1
        return deepcopy(self._cache[key])
