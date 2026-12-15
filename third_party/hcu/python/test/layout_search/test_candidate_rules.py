import importlib
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from _support import PACKAGE_NAME, load_package
import test_candidate_collection as fixtures

load_package()
rules = importlib.import_module(PACKAGE_NAME + '.candidate_rules')
intents = importlib.import_module(PACKAGE_NAME + '.candidate_intents')
templates = importlib.import_module(PACKAGE_NAME + '.candidate_templates')
Rule = rules.Rule
only = rules.RuleAttribution.only


class CandidateRuleTests(unittest.TestCase):
    def test_origins_from_native_aliases_keep_individual_anchors(self):
        ledger = rules.CandidateRuleLedger()
        left = ('op0', 'result', 0, '#layout')
        right = ('op1', 'operand', 0, '#layout')
        ledger.accept('chosen', 'chosen', rules.RuleAttribution.only(Rule.ANCHOR).trace(Rule.ANCHOR, 'natural', (left,)))
        ledger.emit('operator', (('chosen', 'chosen'),))
        ledger.accept('equivalent', 'chosen', rules.RuleAttribution.only(Rule.MEMORY).trace(Rule.MEMORY, 'grain', (right,)))
        record = ledger.kernel('chosen').record()
        self.assertEqual(record['primary_rule']['id'], 'natural')
        self.assertEqual({(p['rule'], p['kernel_plan_id'], p['roots']) for p in record['origins']},
                         {('natural', 'chosen', (left,)), ('memory', 'equivalent', (right,))})
        self.assertEqual(ledger.operator('operator').rules, {Rule.ANCHOR, Rule.MEMORY})

    def test_registry_and_typed_root_sources(self):
        for family, proof, expected in (
            ('natural-anchor', 'baseline-port', Rule.ANCHOR),
            ('memory-register-group-4', 'native-seed', Rule.MEMORY),
            ('guided-terminal-sibling-projection', 'native-guidance', Rule.HANDOFF),
            ('guided-matrix-terminal-canonical', 'native-guidance', Rule.MATRIX),
            ('guided-coordinate-projection', 'native-guidance', Rule.RECORD),
            ('canonical-grid', 'exploration-grid', Rule.HANDOFF),
            ('algebra-lane-reverse', 'exploration-algebra', Rule.HANDOFF),
            ('structure-slice-parent', 'exploration-structure', Rule.COLLECTIVE),
            ('closure-endpoint', 'frozen-native-closure', Rule.HANDOFF),
        ):
            with self.subTest(family=family):
                source = intents.SourceIntent(('op0', 'result', 0, '#layout'), intents.adapt_family(family),
                                              native_family=family, proof_origin=proof)
                self.assertIs(rules.source_rule(source), expected)
        self.assertEqual(rules.HEURISTIC_RULES, ('wave', 'memory', 'record', 'collective',
                                                'matrix', 'handoff', 'shared'))

    def test_primary_is_the_first_emitted_raw_path_not_the_representative(self):
        ledger = rules.CandidateRuleLedger()
        ledger.accept('catalog', 'catalog', only(Rule.MEMORY))
        ledger.accept('grid', 'catalog', only(Rule.HANDOFF))
        ledger.accept('other', 'other', only(Rule.RECORD))
        ledger.emit('B0', ())
        ledger.emit('pair', (('grid', 'catalog'), ('other', 'other')))
        ledger.accept('wave', 'catalog', only(Rule.WAVE))
        ledger.emit('pair', (('catalog', 'catalog'), ('other', 'other')))
        self.assertEqual(ledger.operator('B0'), only(Rule.ORIGINAL_BASELINE))
        self.assertIs(ledger.operator('pair').primary, Rule.HANDOFF)
        self.assertEqual(ledger.operator('pair').rules, {Rule.MEMORY, Rule.HANDOFF, Rule.RECORD, Rule.WAVE})
        summary = ledger.summary(('B0', 'pair'))
        self.assertEqual(sum(summary['primary_counts'].values()), 2)
        self.assertEqual(sum(summary['all_counts'].values()), 5)

    def test_same_physical_specification_accumulates_sources_before_native(self):
        catalog, memo, closure = fixtures.fixture(1)
        space = fixtures.s.LocalCandidateSpace(catalog, closure, memo)
        spec = next(spec for spec, _ in space.iter_specifications()
                    if spec['operations'][0]['results'] == ['#new'])
        key = space.physical.specification_identity(spec)
        space.specification_rules.clear()
        intent = intents.TemplateIntent(intents.VariantKey(intents.TemplateKind.TRANSPORT, 'fixture'),
                                        intents.BoundaryContract(closed=True))
        catalog_path = templates.ConstructedCandidate(spec, ('irrelevant-a',), intent, only(Rule.MEMORY))
        grid_path = replace(catalog_path, aliases=('irrelevant-b',), attribution=only(Rule.HANDOFF))
        with patch.object(space, '_propagated', return_value=iter((catalog_path, grid_path))):
            list(space.iter_specifications())
        attribution = space.specification_rules[key]
        self.assertIs(attribution.primary, Rule.MEMORY)
        self.assertEqual(attribution.rules, {Rule.MEMORY, Rule.HANDOFF})
        self.assertEqual({(origin.rule, origin.boundary) for origin in attribution.origins},
                         {(Rule.MEMORY, ('irrelevant-a',)), (Rule.HANDOFF, ('irrelevant-b',))})

    def test_operator_rule_attaches_to_verified_combination(self):
        ledger = rules.CandidateRuleLedger()
        ledger.accept('left', 'left', only(Rule.MEMORY))
        ledger.accept('right', 'right', only(Rule.MATRIX))
        ledger.emit('combined', (('left', 'left'), ('right', 'right')), Rule.COMPOSITION)
        self.assertIs(ledger.operator('combined').primary, Rule.COMPOSITION)
        self.assertEqual(ledger.operator('combined').rules, {Rule.MEMORY, Rule.MATRIX, Rule.COMPOSITION})

    def test_rejected_raw_path_is_not_an_equivalent_source(self):
        with TemporaryDirectory() as root, fixtures.CandidateCollectionTests().make(root) as collection:
            source = next(iter(collection.sources.values()))
            space, context, options = collection.spaces[source.id][0]
            variants = iter(collection._context_variants(source, space, context, options))
            candidate, _ = next(variants)
            with patch.object(collection.rule_ledger, 'accept') as accept:
                self.assertIsNone(collection._record_variant(source, candidate, accepted=False))
            accept.assert_not_called()
            self.assertIsNone(collection.canonical_plan_ids[candidate.plan.id])
