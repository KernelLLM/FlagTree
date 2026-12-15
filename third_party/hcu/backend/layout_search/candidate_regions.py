"""Shared facts and explicit decision ownership over Native graph relations."""
from dataclasses import asdict, replace
from functools import cached_property
from .candidate_intents import OwnerClaim, StageKey
from .propagation import GraphIndex
from .structural_graph import TensorDataflow, compute_ownership


class CandidateFacts:
    def __init__(self, catalog, graph=None, ownership=None, stage=None):
        self.catalog = catalog
        self.graph = graph or GraphIndex(catalog)
        self.flow = TensorDataflow(self.graph)
        self.compute = ownership or catalog.get('source_ownership') or compute_ownership(catalog, self.graph)
        self.stage = stage or (StageKey(**catalog['candidate_stage']) if catalog.get('candidate_stage') else
                              StageKey('unknown', 'unknown', catalog.get('num_warps', 0), catalog.get('structural_mode', 'identity')))
        self.claims = []
        self.events = []
        self._components = {}
        for op in catalog['operations']:
            self._components[op['id']] = {self.flow.component(p['value_id'])
                for p in (*op.get('operands', ()), *op.get('results', ()))
                if p.get('tensor') and p.get('value_id')}
        self.matrix_region = self.region(self.compute.get('matrix_roots', ())) | set(self.compute.get('owned_loads', ())) | set(self.compute.get('owned_stores', ())) | set(self.compute.get('owned_reductions', ()))
        self.protocol_roots = {op['id'] for op in catalog['operations'] if op.get('layout_mutable')}
        self.protocol_region = self.region(self.protocol_roots)
        for owner, region in (('matrix-interface', self.matrix_region), ('atomic-protocol', self.protocol_region)):
            if region:
                self.claims.append(OwnerClaim('source', owner, tuple(sorted(region)), self.stage,
                    ('native-semantic-roles', 'tensor-dataflow'), replacement_available=True))
        for name, operations in (('compute-transport', self.compute.get('owned_loads', ())),
                                 ('compute-publication', self.compute.get('owned_stores', ())),
                                 ('compute-collective', self.compute.get('owned_reductions', ()))):
            if operations:
                self.claims.append(OwnerClaim('source', name, tuple(operations), self.stage,
                    ('native-compute-ownership',), replacement_available=True))
        # These are finite-domain choices inherited from v35, deliberately
        # distinct from the SSA/storage claims above. A disconnected region
        # is not thereby proved owned or physically replaced by a matrix or
        # protocol. B0 retains its original behavior in every complete plan.
        for enabled, owner in ((bool(self.compute.get('matrix_roots')), 'matrix-finite-domain'),
                               (bool(self.protocol_roots), 'protocol-finite-domain'),
                               (catalog.get('structural_mode') in ('use-ownership', 'scalar-views'), 'typed-view-finite-domain')):
            if enabled:
                self.claims.append(OwnerClaim('source-domain', owner, tuple(self.graph.operations), self.stage,
                    ('v35-finite-search-policy',), scope='v35-kernel-policy',
                    failure='retain-original-interface', replacement_available=False))

    def region(self, roots):
        components = set().union(*(self._components.get(r, set()) for r in roots)) if roots else set()
        return {op for op, values in self._components.items() if values & components} | set(roots)

    @cached_property
    def transport_components(self):
        """Coordinate actual SSA corridors and typed ABI-storage copies.

        Full/tail/branch accesses to the same typed storage are one transport
        strategy even when no payload SSA crosses between the branches. This
        is coordination evidence, not a value alias or physical equivalence.
        GraphIndex keeps different roles, shapes and dtypes distinct.
        """
        parent = {}
        def find(value):
            parent.setdefault(value, value)
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value
        for key, *peers in self.graph.memory_groups:
            if not peers:
                continue
            source = self.flow.component(self.graph.port(*key).get('value_id'))
            for peer in peers:
                target = self.flow.component(self.graph.port(*peer).get('value_id'))
                left, right = find(source), find(target)
                if left != right:
                    parent[max(left, right)] = min(left, right)
        return {value: find(value) for value in parent}

    def transport_region(self, value):
        component = self.flow.component(value)
        return self.transport_components.get(component, component)

    def owners(self, operation, decision='source'):
        return tuple(c for c in self.claims if c.decision == decision and operation in c.operations)

    def source_origin(self, operation):
        """Instruction dependency position, not discovery/SSA-name ordinal.

        Lowering may split one source dot into an accumulator chain. Its first
        instruction and its dependent continuation are distinct decisions even
        when Native lineage, family and geometry coincide. Loop headers are
        iteration boundaries; we never traverse a backedge to invent a rank.
        Independent instructions at the same depth remain ambiguous.
        """
        parents = []
        current = self.graph.operations[operation]
        seen = set()
        while current.get('parent_id') in self.graph.operations and current['parent_id'] not in seen:
            seen.add(current['parent_id'])
            parent = self.graph.operations[current['parent_id']]
            parents.append((parent.get('name'), current.get('parent_region'), current.get('parent_block')))
            current = parent
        cache = getattr(self, '_instruction_depths', None)
        if cache is None:
            self._instruction_depths = cache = {}
        def depth(ident, active):
            if ident in cache:
                return cache[ident]
            if ident in active:
                return 0
            op = self.graph.operations[ident]
            if op.get('name', '').startswith('scf.') or op.get('kind') == 'soft-memory':
                return 0
            predecessors = {self.graph.definitions[p['value_id']][0]
                for p in op.get('operands', ()) if p.get('tensor') and p.get('value_id') in self.graph.definitions}
            value = max((depth(parent, active | {ident}) for parent in predecessors), default=0)
            cache[ident] = value + (op.get('kind') == 'coupled-compute')
            return cache[ident]
        op = self.graph.operations[operation]
        return ('instruction-dependency', depth(operation, set()), tuple(reversed(parents))) if op.get('kind') == 'coupled-compute' else ()

    @cached_property
    def collective_bodies(self):
        children = {}
        for op in self.catalog['operations']:
            children.setdefault(op.get('parent_id'), []).append(op.get('name'))
        return {op['id']: tuple(children.get(op['id'], ())) for op in self.catalog['operations']
                if op.get('kind') == 'reduction-input'}

    @cached_property
    def scalar_sum_stages(self):
        stages = {}
        for op in self.catalog['operations']:
            if op.get('kind') != 'reduction-input' or len(op['operands']) != 1 or any(p.get('tensor') for p in op['results']):
                continue
            p = op['operands'][0]
            if len(p.get('shape', ())) == 1 and str(p.get('element_type', '')).startswith(('f', 'bf')) and p.get('element_bits') and self.collective_bodies[op['id']] == ('arith.addf', 'tt.reduce.return'):
                stages[op['id']] = (op.get('parent_id'), op.get('parent_region'), op.get('parent_block'), tuple(p['shape']), p['element_bits'])
        return stages

    def omitted(self, reason, operation, *, owner=None, evidence=(), scope='policy'):
        claims = self.owners(operation)
        policies = self.owners(operation, 'source-domain')
        self.events.append(dict(category='policy-omitted', reason=reason, operation=operation,
            owners=[c.id for c in claims], source_domain_policies=[c.id for c in policies],
            owner=owner, evidence=evidence, scope=scope))

    def record(self):
        return {'stage': asdict(self.stage), 'claims': [dict(id=c.id, **asdict(c)) for c in self.claims], 'events': self.events}


def bind_late_contexts(spaces, source):
    """Only a discovered context with the same topology may take over early.

    Lineage is Native evidence. Catalogs predating lineage retain the explicit
    same-source/topology migration policy, diagnosed as policy rather than SSA
    equivalence. Missing topologies never inherit another topology's witness.
    """
    for space, context, options in spaces:
        space.facts.stage = StageKey(source, 'late' if space.late_pipeline else 'early',
                                     options['num_warps'], context.structural_mode)
        space.facts.claims = [replace(claim, stage=space.facts.stage) for claim in space.facts.claims]
        space.late_context_claims = []
        for owner, predicate in (
            ('late-matrix', lambda other: bool(other.ownership['matrix_roots'])),
            ('late-atomic', lambda other: bool(other.facts.protocol_roots))):
            witnesses = [(other, ctx) for other, ctx, opts in spaces if other.late_pipeline and
                         opts['num_warps'] == options['num_warps'] and predicate(other)]
            available = bool(witnesses)
            setattr(space, 'late_matrix_available' if owner == 'late-matrix' else 'late_atomic_available', available)
            if not available:
                continue
            roots = space.ownership['matrix_roots'] if owner == 'late-matrix' else space.facts.protocol_roots
            early_lineage = {x for op in roots for x in space.graph.operations[op].get('lineage_ids', ())}
            matching = [(other, ctx) for other, ctx in witnesses if not early_lineage or
                        early_lineage & {x for op in other.catalog['operations'] for x in op.get('lineage_ids', ())}]
            if not matching:
                setattr(space, 'late_matrix_available' if owner == 'late-matrix' else 'late_atomic_available', False)
                space.facts.events.append(dict(category='unknown-evidence', reason='late-lineage-unmatched', owner=owner))
                continue
            claim = OwnerClaim('representation', owner, tuple(sorted(roots)), space.facts.stage,
                tuple((ctx.compilation_identity, ctx.structural_mode) for _, ctx in matching),
                scope='lineage' if early_lineage else 'same-source-topology-policy', replacement_available=True)
            space.late_context_claims.append(claim)
            space.facts.claims.append(claim)
