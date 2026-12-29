"""Validated graph facts and identities scoped to one planning snapshot."""
from .budget import check_deadline
from .candidate_regions import CandidateFacts
from .contracts import ContractError
from .physical_layout import PhysicalLayoutIndex
from .propagation import GraphIndex
from .structural_graph import compute_ownership


class CandidateSpace:
    def __init__(self, catalog, closure, inference=None, *, deadline=None):
        self.catalog, self.closure, self.inference = catalog, closure, inference
        self.deadline = deadline
        if deadline is not None:
            check_deadline(deadline)
        self.scheduled = catalog.get('candidate_stage', {}).get('snapshot') == 'interfaces'
        self.interface_matrix_available = False
        self.interface_atomic_available = False
        self.interface_claims = []
        self.graph = GraphIndex(catalog)
        self.baseline = self.graph.canonical_specification
        self.links = tuple(tuple(group) for group in catalog.get('layout_links', ()))
        if any(not group for group in self.links):
            raise ContractError('Empty control-flow layout link')
        if not self.valid_links(self.baseline):
            raise ContractError('Baseline violates a linked SCF field')
        self.ownership = catalog.get('source_ownership') or compute_ownership(catalog, self.graph)
        self.facts = CandidateFacts(catalog, self.graph, self.ownership)
        self.physical = PhysicalLayoutIndex(catalog)
        self.source_intents = {}
        self.source_descriptors = {}
        self.specification_intents = {}
        self.specification_rules = {}
        self.template_variants = set()
        self.statistics = {"root_requests": 0, "equivalent_roots": 0,
                           "specification_proposals": 0, "equivalent_specifications": 0,
                           "invalid_links": 0, "propagation_rejections": 0,
                           "coherent_cohorts": 0, "coherent_roots": 0,
                           "natural_memory_cohorts": 0, "natural_memory_roots": 0,
                           "packing_templates": 0, "unchanged_frontiers": 0,
                           "direct_frozen_frontiers": 0,
                           "source_family_omissions": {}, "ownership_source_omissions": {}}
        self.rejection_reasons = {}
        self.recipe_aliases = {}
        self.derivations = {}

    def checked_configurations(self):
        base = self.graph.canonical_assignments
        for relation in self.closure.local_configurations:
            if self.deadline is not None:
                check_deadline(self.deadline)
            for config in relation['configurations']:
                if config['id'] not in base:
                    raise ContractError('Native inference introduced a foreign operation')
                original = base[config['id']]
                if any(len(config[role]) != len(original[role]) for role in ('operands', 'results')):
                    raise ContractError('Native inference changed operation arity')
                if any((a is None) != (b is None) for role in ('operands', 'results')
                       for a, b in zip(original[role], config[role])):
                    raise ContractError('Native inference changed scalar/tensor port identity')
                yield config

    def valid_links(self, spec):
        if not self.links:
            return True
        assignments = {op['id']: op for op in spec['operations']}
        def value(key):
            if key.startswith('arg:'):
                return spec['block_arguments'].get(key[4:])
            op, side, index = key.rsplit(':', 2)
            return assignments[op]['operands' if side == 'operand' else 'results'][int(index)]
        return all(len({value(key) for key in group}) == 1 for group in self.links)


def candidate_space_from_catalog(catalog, closure, inference=None, **options):
    from .candidate_space import LocalCandidateSpace
    return LocalCandidateSpace(catalog, closure, inference, **options)
