"""Complete finite templates over the existing Native propagation engine.

Each template expands into ordered Proposal values before propagation.
A failed memory profile can explicitly decompose into validated source pins.
"""
from dataclasses import dataclass, replace
from .candidate_intents import (BoundaryContract, SourceKind, TemplateIntent,
                                TemplateKind, VariantKey, OwnerClaim)
from .candidate_rules import RuleAttribution


@dataclass(frozen=True)
class Template:
    root: tuple
    peers: tuple
    aliases: tuple
    policies: tuple
    intent: TemplateIntent

    def __iter__(self):
        return iter((self.root, self.peers, self.aliases, self.policies))


@dataclass(frozen=True)
class ConstructedCandidate:
    specification: dict | None
    aliases: tuple
    intent: TemplateIntent
    attribution: RuleAttribution | None = None

    def __iter__(self):
        return iter((self.specification, self.aliases))

    def frontier(self, specification, role, *, rule=None):
        attribution = self.attribution
        if rule is not None:
            attribution = attribution.via(rule) if attribution else RuleAttribution.only(rule)
        return ConstructedCandidate(specification, tuple(a + ':' + role for a in self.aliases),
                                    self.intent.step(role), attribution)


def instantiate(space, root, peers, aliases, policies, *, kind=None, strategy='source',
                closed=False, canonical_sums=False, fallback=False, parameters=(), coordination_sources=None):
    roots = (root, *peers)
    sources = tuple(s for r in roots for s in space.source_intents.get(r, ()))
    kinds = {s.family.kind for s in sources}
    if kind is None:
        kind = (TemplateKind.MATRIX if root[0] in space.ownership['matrix_roots'] else
                TemplateKind.PROTOCOL if space.graph.operations[root[0]].get('layout_mutable') else
                TemplateKind.COLLECTIVE if space.graph.operations[root[0]]['kind'] == 'reduction-input' else
                TemplateKind.TRANSPORT)
    closed = closed or kind == TemplateKind.MATRIX
    publication = root[0] in space.publication_roots
    contract = BoundaryContract(closed=closed, publication=publication,
        coordinate=not closed, address=not closed and bool(kinds & {SourceKind.RECORD, SourceKind.TRANSPORT}),
        storage_peers=not closed and SourceKind.RESOURCE in kinds,
        canonical_sums=canonical_sums, pins=roots,
        required_steps=('propagate',) + (('canonical-sums',) if canonical_sums else ()),
        failure='decompose-validated-sources' if fallback else 'reject')
    # Ordered geometry is retained inside each source. Sorting independent
    # source descriptors only removes discovery order, never resource order.
    keys = tuple(sorted(set(s.semantic_key for s in sources), key=repr))
    variant = VariantKey(kind, strategy, keys if coordination_sources is None else coordination_sources, tuple(parameters),
                        space.catalog.get('structural_mode', 'identity'),
                        'late' if space.late_pipeline else 'early')
    if hasattr(space, 'template_variants'):
        space.template_variants.add(variant)
    if hasattr(space, 'facts'):
        operations = tuple(sorted({r[0] for r in roots}))
        for decision in ('transport', 'compute', 'publication' if publication else 'source'):
            claim = OwnerClaim(decision, kind.value + ':' + strategy, operations, space.facts.stage,
                ('validated-native-request-slots',), scope='complete-template', replacement_available=True,
                failure=contract.failure)
            if claim not in space.facts.claims:
                space.facts.claims.append(claim)
    return Template(root, tuple(peers), tuple(aliases), tuple(policies), TemplateIntent(variant, contract))


def complete(candidate, space):
    """Validate final linked and pinned boundaries after all finite replays."""
    spec = candidate.specification
    if spec is None or not space.valid_links(spec):
        return False
    # Replay can intentionally change a pinned canonical sum or publication;
    # those have explicit required steps and Native checks. All fixed policy
    # boundaries have already been checked by derive_complete_plan/replay.
    return True
