"""Finite complete kernel domains, derived from one native candidate closure.

There are deliberately no operator names, benchmark labels or reference-layout
files here. Families and sites are interleaved before expensive materialization;
otherwise an early load with many seeds can starve a late store/reduction.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
import json
from ..contracts import ContractError, KernelPlan, PortChoice, Topology
from ..configurations import configuration_key
from ..native import baseline_materialization
from .planner import VariantChoice
from ..domains import _typed_plan
from ..propagation import InferenceMemo, PropagationPolicy, close_layout_candidates, derive_complete_plan


@dataclass(frozen=True)
class KernelDomain:
    choices: tuple[VariantChoice, ...]
    native_specifications: dict
    closure_truncated: bool
    candidate_budget_truncated: bool
    native_rejections: int
    baseline_id: str
    rejected_roots: tuple[dict, ...] = ()
    closure_requests: int = 0
    composition_count: int = 0
    pin_intent_count: int = 0




def geometry_family(port, encoding, family):
    """Physical register-contiguity/lane-axis coverage, not attr text parsing."""
    if encoding == port['encoding']:
        physical = port.get('physical'); kind = port.get('encoding_kind')
    else:
        seed = next((value for value in port.get('candidates', ()) if value['encoding'] == encoding), {})
        physical = seed.get('physical'); kind = seed.get('encoding_kind')
    if not physical or kind != 'blocked': return family
    rank = len(port.get('shape', ()))
    spans = [1] * rank
    for basis in physical.get('register', ()):
        nonzero = [axis for axis, value in enumerate(basis) if value]
        if len(nonzero) == 1:
            axis = nonzero[0]
            if basis[axis] == spans[axis]: spans[axis] *= 2
    lane_axis = next((axis for basis in physical.get('lane', ()) for axis, value in enumerate(basis) if value), -1)
    return family + ':register-' + 'x'.join(map(str, spans)) + ':lane-' + str(lane_axis)


def root_requests(catalog, closure, *, fair=False):
    existing = {port['encoding'] for op in catalog['operations']
                for port in op['operands'] + op['results'] if port.get('tensor')}
    groups = defaultdict(list)
    for op in catalog['operations']:
        kind = op['kind']
        if kind not in ('soft-memory', 'reduction-input', 'coupled-compute'):
            continue
        if kind == 'soft-memory':
            roles = op.get('semantic_roles', {})
            refs = roles.get('load-value') or roles.get('store-value')
        elif kind == 'reduction-input':
            refs = op.get('semantic_roles', {}).get('reduce-input')
        else:
            refs = op.get('semantic_roles', {}).get('mma-result')
        if not refs:
            # No guessed operand ordinal for memory operations. A missing typed
            # role is an incomplete native catalog, not evidence about a layout.
            continue
        for ref in refs:
            side, index = ref['side'], ref['index']
            role = 'operands' if side == 'operand' else 'results'
            if index >= len(op[role]) or not op[role][index].get('tensor'):
                continue
            port = op[role][index]
            # A natural anchor config can remove an existing edge conversion
            # and forward its ownership to another anchor without retagging the
            # root itself. It is a complete candidate, not the untouched B0.
            groups[(geometry_family(port, port['encoding'], 'natural-anchor'), kind, op['id'], side, index)].append(
                (op['id'], side, index, port['encoding']))
            for encoding, family in closure.port_domains.get((op['id'], side, index), {}).items():
                if encoding == port['encoding']:
                    continue
                if encoding in existing:
                    family = 'anchor-exchange'
                # Each site has its own queue; interleaving families alone still
                # spends every early-load encoding before reaching later loads.
                groups[(geometry_family(port, encoding, family), kind, op['id'], side, index)].append(
                    (op['id'], side, index, encoding))
    if fair:
        # Round-robin *sites and seed families*. Flattening geometry/site keys
        # drains an entire early family before a late load ever sees a canonical
        # order, even though its local domain already contains that encoding.
        from collections import deque
        sites = {}
        for key, requests in groups.items():
            family, kind, operation, side, index = key
            base_family = family.split(':', 1)[0]
            site = (kind, operation, side, index)
            families = sites.setdefault(site, {})
            families.setdefault(base_family, deque()).append((family, deque(requests)))
        priority = {'natural-anchor': 0, 'anchor-exchange': 1, 'mma-warp-factorization': 2,
                    'blocked-vectorization': 3, 'blocked-warp-factorization': 4,
                    'blocked-structural': 5}
        schedules = deque()
        for families in sites.values():
            schedules.append(deque(families[key] for key in sorted(families, key=lambda k: (priority.get(k, 6), k))))
        while schedules:
            families = schedules.popleft()
            while families:
                geometries = families.popleft()
                while geometries:
                    family, requests = geometries.popleft()
                    if not requests: continue
                    request = requests.popleft()
                    if requests: geometries.append((family, requests))
                    if geometries: families.append(geometries)
                    if families: schedules.append(families)
                    yield request, family
                    break
                else:
                    continue
                break
        return
    priority = {'natural-anchor': 0, 'anchor-exchange': 1, 'mma-warp-factorization': 2}
    keys = sorted(groups, key=lambda key: (priority.get(key[0].split(':', 1)[0], 3),
        ('coupled-compute', 'reduction-input', 'soft-memory').index(key[1]), key))
    position = 0
    while any(position < len(groups[key]) for key in keys):
        for key in keys:
            if position < len(groups[key]):
                yield groups[key][position], key[0]
        position += 1


def interleave_root_policies(tasks, policies):
    groups = defaultdict(list)
    for root, extra, family in tasks:
        groups[(family, root[0], tuple(item[0] for item in extra))].append((root, extra, family))
    levels = max((len(group) for group in groups.values()), default=0) + len(policies) - 1
    for level in range(levels):
        for policy_index in range(min(level + 1, len(policies))):
            root_index = level - policy_index
            for group in groups.values():
                if root_index < len(group):
                    yield group[root_index], policies[policy_index]


def build_kernel_domain(compiler, *, max_plans=512, domain_cap=None, request_cap=200000):
    """Explicitly bounded adapter to the production source/template policy.

    The legacy endpoint products and depth-two/three compositions are retired.
    A budget limits this probe's output and always sets incomplete; it never
    defines a different supposedly complete candidate pool. domain_cap is a
    deprecated compatibility argument; closure uses the production domain.
    """
    if type(max_plans) is not int or max_plans < 1:
        raise ContractError('max_plans must be a positive integer')
    import copy
    from ..candidate_space import LocalCandidateSpace
    catalog = copy.deepcopy(compiler.catalog)
    memo = InferenceMemo(compiler.infer)
    closure = close_layout_candidates(catalog, memo, request_cap=request_cap, domain_cap=None)
    space = LocalCandidateSpace(catalog, closure, memo, late_pipeline=getattr(compiler, 'late_pipeline', False))
    baseline = baseline_materialization(catalog)
    base_plan = _typed_plan(compiler, baseline)
    choices = [VariantChoice(base_plan, 'baseline')]
    specifications = {base_plan.id: baseline}
    rejections = []
    truncated = False
    for spec, family in space.iter_specifications():
        plan = _typed_plan(compiler, spec)
        if plan.id in specifications:
            continue
        if len(specifications) >= max_plans:
            truncated = True
            break
        try:
            private = compiler.hcu.layout.materialize(compiler.planning, json.dumps(spec))
            private.context = compiler.context
            if not private.verify():
                raise ValueError('Materialized candidate failed MLIR verification')
        except (ValueError, RuntimeError) as error:
            rejections.append(dict(stage='native-materialization', error_type=type(error).__name__, reason=str(error)))
            continue
        specifications[plan.id] = spec
        choices.append(VariantChoice(plan, family))
    return KernelDomain(tuple(choices), specifications, closure.truncated, truncated,
                        len(memo.errors), base_plan.id, tuple(rejections), closure.requests,
                        0, len(space.source_intents))
