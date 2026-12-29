"""Semantic boundary regressions for the complete candidate policy."""
import copy
import importlib
from dataclasses import replace
from types import SimpleNamespace as S
import unittest
from _support import PACKAGE_NAME, load_package
from test_candidate_collection import fixture

load_package()
i = importlib.import_module(PACKAGE_NAME + '.candidate_intents')
r = importlib.import_module(PACKAGE_NAME + '.candidate_regions')
s = importlib.import_module(PACKAGE_NAME + '.candidate_space')
c = importlib.import_module(PACKAGE_NAME + '.candidates')


class CandidateIntentTests(unittest.TestCase):
    def test_source_nature_does_not_invent_missing_parent_evidence(self):
        op = dict(id='load', kind='soft-memory', semantic_roles={})
        port = dict(encoding='#base', candidates=[])
        primitive = i.adapt_source(op, port, ('load', 'result', 0, '#base'), 'natural-anchor', validated=True)
        derived = i.adapt_source(op, port, ('load', 'result', 0, '#other'), 'ordered-lane-adjacent-0', validated=True)
        endpoint = i.adapt_source(op, port, ('load', 'result', 0, '#other'), 'guided-compute-axis-direction')
        self.assertEqual(primitive.nature, i.SourceNature.PRIMITIVE)
        self.assertEqual(derived.nature, i.SourceNature.DERIVED_RELATION)
        self.assertEqual(endpoint.nature, i.SourceNature.INTERFACE_ENDPOINT)
        self.assertIsNone(derived.parent_request)
        self.assertEqual(derived.parent_evidence, 'unknown')

    def test_provenance_rename_does_not_change_specs_or_semantic_keys(self):
        catalog, memo, closure = fixture(3)
        first = s.LocalCandidateSpace(catalog, closure, memo)
        second = s.LocalCandidateSpace(catalog, closure, memo)
        second.root_recipes = {root: {'renamed-' + str(n)} for n, root in enumerate(second.root_recipes)}
        a = {first.physical.specification_identity(spec) for spec, _ in first.iter_specifications()}
        b = {second.physical.specification_identity(spec) for spec, _ in second.iter_specifications()}
        self.assertEqual(a, b)
        self.assertEqual(first.specification_intents, second.specification_intents)

    def test_geometry_and_parent_belong_to_encoding_even_if_seed_order_changes(self):
        op = dict(id='load', kind='soft-memory', semantic_roles={})
        port = dict(encoding='#base', candidates=[
            dict(encoding='#a', family='memory-register-group-4', geometry={'size_per_thread': [4, 1]}, projection_parent='#pa'),
            dict(encoding='#b', family='memory-register-group-4', geometry={'size_per_thread': [1, 4]}, projection_parent='#pb')])
        before = i.adapt_source(op, port, ('load', 'result', 0, '#b'), 'memory-register-group-4')
        port['candidates'].reverse()
        after = i.adapt_source(op, port, ('load', 'result', 0, '#b'), 'memory-register-group-4')
        self.assertEqual(before, after)
        self.assertEqual(before.parent_request[-1], '#pb')
        self.assertEqual(before.geometry, (('size_per_thread', (1, 4)),))

    def test_unknown_family_retains_source_without_inventing_parent_proof(self):
        catalog, memo, closure = fixture(1)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        unknown = [source for sources in space.source_intents.values() for source in sources
                   if source.family.kind == i.SourceKind.UNKNOWN]
        self.assertTrue(unknown)
        self.assertTrue(all(source.parent_request is None for source in unknown))
        self.assertEqual(len(list(space.iter_specifications())), 2)

    def test_atomic_ownership_does_not_claim_disconnected_same_dtype_io(self):
        catalog, _, _ = fixture(2)
        atomic = catalog['operations'][0]
        atomic.update(layout_mutable=True, name='tt.atomic_rmw')
        facts = r.CandidateFacts(catalog)
        self.assertIn(atomic['id'], facts.protocol_region)
        self.assertNotIn('op1', facts.protocol_region)
        self.assertFalse(any(claim.owner == 'atomic-protocol' for claim in facts.owners('op1')))

    def test_instruction_dependency_origin_survives_discovery_order_and_ssa_rename(self):
        catalog, _, _ = fixture(2)
        first, second = catalog['operations']
        for op in (first, second):
            op.update(name='tt.dot', kind='coupled-compute')
        second['operands'][0]['value_id'] = first['results'][0]['value_id']
        facts = r.CandidateFacts(catalog)
        self.assertNotEqual(facts.source_origin(first['id']), facts.source_origin(second['id']))
        before = (facts.source_origin(first['id']), facts.source_origin(second['id']))
        renamed = copy.deepcopy(catalog)
        renamed['operations'].reverse()
        for op in renamed['operations']:
            op['id'] = 'renamed-' + op['id']
            for port in (*op['operands'], *op['results']):
                port['value_id'] = 'renamed-' + port['value_id']
        after = r.CandidateFacts(renamed)
        self.assertEqual(before, (after.source_origin('renamed-' + first['id']), after.source_origin('renamed-' + second['id'])))

    def test_split_instruction_lineage_uses_each_members_own_native_encoding(self):
        catalog, _, _ = fixture(2)
        p = importlib.import_module(PACKAGE_NAME + '.propagation')
        for index, op in enumerate(catalog['operations']):
            op.update(name='tt.dot', kind='coupled-compute', lineage_ids=['logical-dot'],
                      semantic_roles={'mma-result': [{'side': 'result', 'index': 0}]})
            op['results'][0].update(encoding_kind='mma', candidates=[
                dict(family='mma-load-balanced', encoding='#native' + str(index))])
        def infer(ident, side, index, encoding):
            op = next(op for op in catalog['operations'] if op['id'] == ident)
            if encoding not in (op['results'][0]['encoding'], op['results'][0]['candidates'][0]['encoding']):
                raise ValueError('Foreign instruction encoding')
            return dict(schema='hcu-local-layout-config.v1', block_arguments={},
                        configurations=[dict(id=ident, operands=[encoding], results=[encoding])])
        memo = p.InferenceMemo(infer)
        closure = p.close_layout_candidates(catalog, memo, domain_cap=None)
        stage = dict(source='test', snapshot='interfaces', topology=4, representation='identity')
        space = s.LocalCandidateSpace(dict(catalog, candidate_stage=stage), closure, memo)
        plans = list(space.iter_specifications())
        self.assertTrue(any([op['results'][0] for op in spec['operations']] == ['#native0', '#native1']
                            for spec, _ in plans))

    def test_scalar_interface_coordinates_shapes_and_real_io_across_control_blocks(self):
        p = importlib.import_module(PACKAGE_NAME + '.propagation')
        def port(value, size, reduction=False):
            families = [('reduction-scalar-input' if reduction else 'memory-register-group-1', '#g1', 1),
                        ('reduction-register-vector-128' if reduction else 'memory-register-group-4', '#g4', 4)]
            if not reduction:
                families.append(('memory-register-group-2', '#g2', 2))
            return dict(tensor=True, value_id=value, shape=[size], encoding='#g1',
                element_type='f32', element_bits=32, encoding_kind='blocked', geometry={'size_per_thread': [1]},
                candidates=[dict(family=family, encoding=encoding, encoding_kind='blocked',
                                 geometry={'size_per_thread': [grain]}) for family, encoding, grain in families])
        operations = []
        for size in (64, 128):
            suffix = str(size); loaded = port('x' + suffix, size); summed = dict(tensor=False, value_id='sum' + suffix)
            operations.extend([
                dict(id='load' + suffix, name='tt.load', kind='soft-memory', operands=[], results=[loaded],
                     semantic_roles={'load-value': [{'side': 'result', 'index': 0}]}),
                dict(id='sum' + suffix, name='tt.reduce', kind='reduction-input', operands=[port('x' + suffix, size, True)], results=[summed],
                     semantic_roles={'reduce-input': [{'side': 'operand', 'index': 0}], 'reduce-result': [{'side': 'result', 'index': 0}]}),
                dict(id='body' + suffix, name='arith.addf', kind='transfer', parent_id='sum' + suffix, operands=[], results=[]),
                dict(id='return' + suffix, name='tt.reduce.return', kind='boundary', parent_id='sum' + suffix, operands=[], results=[]),
                dict(id='normalize' + suffix, name='arith.addf', kind='transfer', operands=[loaded, summed], results=[port('out' + suffix, size)]),
                dict(id='store' + suffix, name='tt.store', kind='soft-memory', parent_id='different-block',
                     operands=[port('out' + suffix, size)], results=[],
                     semantic_roles={'store-value': [{'side': 'operand', 'index': 0}]}),
            ])
        unrelated = dict(id='unrelated', name='tt.load', kind='soft-memory', operands=[], results=[port('other', 64)],
                         semantic_roles={'load-value': [{'side': 'result', 'index': 0}]})
        operations.append(unrelated)
        catalog = dict(schema='hcu-layout-catalog.v1', target='hip:gfx936', wave_size=64, num_warps=1,
                       module_fingerprint='scalar-interface', operations=operations, layout_links=[])
        table = {op['id']: op for op in operations}
        def infer(ident, side, index, encoding):
            op = table[ident]
            return dict(schema='hcu-local-layout-config.v1', block_arguments={}, configurations=[dict(id=ident,
                operands=[encoding if port.get('tensor') else None for port in op['operands']],
                results=[encoding if port.get('tensor') else None for port in op['results']])])
        memo = p.InferenceMemo(infer)
        closure = p.close_layout_candidates(catalog, memo, domain_cap=None)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        proposals = [proposal for proposal in space._typed_stage_roots()
                     if proposal.intent.variant.strategy == 'scalar-stage-uniform-grain' and proposal.intent.variant.parameters == (2,)]
        self.assertTrue(proposals)
        pins = proposals[0].intent.boundary.pins
        self.assertEqual({pin[0] for pin in pins}, {'load64', 'sum64', 'store64', 'load128', 'sum128', 'store128'})
        self.assertTrue(all(pin[3] == '#g2' for pin in pins))

    def test_multiple_owners_remain_explicit(self):
        catalog, _, _ = fixture(1)
        facts = r.CandidateFacts(catalog)
        stage = i.StageKey('src', 'early', 4, 'identity')
        facts.claims.extend([i.OwnerClaim('publication', owner, ('op0',), stage, ('native',))
                             for owner in ('collective', 'protocol')])
        self.assertEqual({claim.owner for claim in facts.owners('op0', 'publication')}, {'collective', 'protocol'})

    def test_late_context_at_another_topology_cannot_take_over_early(self):
        catalog, memo, closure = fixture(1)
        early = s.LocalCandidateSpace(catalog, closure, memo)
        stage = dict(source='test', snapshot='interfaces', topology=4, representation='identity')
        late = s.LocalCandidateSpace(dict(catalog, candidate_stage=stage), closure, memo)
        late.facts.protocol_roots.add('op0')
        ctx = lambda name: S(structural_mode='identity', compilation_identity=name)
        r.bind_interface_owners([(early, ctx('early'), {'num_warps': 4}),
                             (late, ctx('late'), {'num_warps': 8})], 'src')
        self.assertFalse(early.interface_atomic_available)
        self.assertFalse(early.interface_claims)

    def test_late_lineage_mismatch_is_unknown_not_ownership_proof(self):
        catalog, memo, closure = fixture(1)
        catalog['operations'][0]['layout_mutable'] = True
        catalog['operations'][0]['lineage_ids'] = ['early-only']
        early = s.LocalCandidateSpace(catalog, closure, memo)
        other = copy.deepcopy(catalog)
        other['operations'][0]['lineage_ids'] = ['unrelated']
        stage = dict(source='test', snapshot='interfaces', topology=4, representation='identity')
        late = s.LocalCandidateSpace(dict(other, candidate_stage=stage), closure, memo)
        ctx = S(structural_mode='identity', compilation_identity='late')
        r.bind_interface_owners([(early, ctx, {'num_warps': 4}), (late, ctx, {'num_warps': 4})], 'src')
        self.assertFalse(early.interface_atomic_available)
        self.assertTrue(any(event['category'] == 'unknown-evidence' for event in early.facts.events))


    def test_width_boundary_is_a_typed_relation_independent_of_labels(self):
        a = i.VariantKey(i.TemplateKind.COLLECTIVE, 'scalar', sources=(i.adapt_family('reduction-register-vector-128'),))
        b = replace(a, sources=(i.adapt_family('reduction-register-vector-256'),))
        self.assertNotEqual(a, b)
        self.assertEqual(a.without_accumulator_width(), b.without_accumulator_width())

    def test_occurrence_keeps_rejection_and_alias_separate_from_executable_identity(self):
        intent = i.TemplateIntent(i.VariantKey(i.TemplateKind.MATRIX, 'instruction'), i.BoundaryContract(closed=True))
        occurrence = i.PlanOccurrence('raw', intent, i.Outcome.NATIVE_REJECTED, aliases=('display',))
        self.assertIsNone(occurrence.canonical_plan_id)
        self.assertEqual(replace(occurrence, aliases=('renamed',)).intent, intent)


if __name__ == '__main__':
    unittest.main()
