import importlib
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
p = importlib.import_module(PACKAGE_NAME + '.propagation')


def catalog():
    def port(value, *, pointer=False):
        return {'tensor': True, 'value_id': value, 'encoding': '#base', 'shape': [256],
                'element_bits': 64 if pointer else 32,
                'pointer_address_space': 1 if pointer else None,
                'candidates': [{'encoding': '#base', 'family': 'baseline'},
                               {'encoding': '#new', 'family': 'blocked-vectorization'}]}
    return {'schema': 'hcu-layout-catalog.v1', 'target': 'hip:gfx936', 'wave_size': 64,
            'num_warps': 4, 'module_fingerprint': 'a' * 64, 'domain_truncated': False, 'operations': [
                {'id': 'op0', 'name': 'tt.load', 'kind': 'soft-memory',
                 'operands': [port('argument', pointer=True)], 'results': [port('loaded')]},
                {'id': 'op1', 'name': 'arith.mulf', 'kind': 'transfer',
                 'operands': [port('loaded'), port('loaded')], 'results': [port('computed')]},
                {'id': 'op2', 'name': 'tt.store', 'kind': 'soft-memory',
                 'operands': [port('argument', pointer=True), port('computed')], 'results': []},
                {'id': 'op3', 'name': 'tt.reduce', 'kind': 'reduction-input',
                 'operands': [port('loaded')], 'results': [{'tensor': False, 'value_id': 'sum'}]}]}


def infer_mock(source):
    operations = {op['id']: op for op in source['operations']}
    def infer(op_id, side, index, encoding):
        if encoding not in ('#base', '#new'): raise ValueError('Invalid encoding')
        op = operations[op_id]
        if op['kind'] == 'boundary': raise ValueError('Unknown operation semantics')
        config = {'id': op_id,
                  'operands': [encoding if port.get('tensor') else None for port in op['operands']],
                  'results': [encoding if port.get('tensor') else None for port in op['results']]}
        return {'schema': 'hcu-local-layout-config.v1', 'configurations': [config], 'block_arguments': {}}
    return infer


class PropagationTests(unittest.TestCase):
    def test_monotone_closure_crosses_memory_and_reduction_anchors(self):
        source = catalog(); memo = p.InferenceMemo(infer_mock(source))
        closure = p.close_layout_candidates(source, memo, domain_cap=8)
        self.assertFalse(closure.truncated)
        self.assertIn('#new', closure.port_domains[('op2', 'operand', 1)])
        self.assertIn('#new', closure.port_domains[('op3', 'operand', 0)])
        self.assertLess(closure.requests, 100)
        before = len(memo.cache)
        p.close_layout_candidates(source, memo, domain_cap=8)
        self.assertEqual(before, len(memo.cache))

    def test_complete_root_propagates_to_other_anchors(self):
        source = catalog(); memo = p.InferenceMemo(infer_mock(source))
        p.close_layout_candidates(source, memo, domain_cap=8)
        result = p.derive_complete_plan(source, memo, ('op2', 'operand', 1, '#new'))
        choices = {op['id']: op for op in result.specification['operations']}
        self.assertEqual(set(choices), {'op0', 'op1', 'op2', 'op3'})
        self.assertEqual(choices['op0']['results'], ['#new'])
        self.assertEqual(choices['op1']['results'], ['#new'])
        self.assertEqual(choices['op2']['operands'], ['#new', '#new'])
        self.assertEqual(choices['op3']['operands'], ['#new'])
        self.assertEqual(choices['op3']['results'], [None])
        self.assertEqual(source['operations'][0]['results'][0]['encoding'], '#base')

    def test_preserved_global_load_uses_an_edge_conversion(self):
        source = catalog(); memo = p.InferenceMemo(infer_mock(source))
        result = p.derive_complete_plan(source, memo, ('op2', 'operand', 1, '#new'),
                                       policy=p.PropagationPolicy(preserve_global_loads=True))
        choices = {op['id']: op for op in result.specification['operations']}
        self.assertEqual(choices['op0']['results'], ['#base'])
        self.assertEqual(choices['op1']['operands'], ['#new', '#new'])
        self.assertTrue(result.boundary_conversions)

    def test_unknown_boundary_is_not_retagged(self):
        source = catalog(); source['operations'][0]['kind'] = 'boundary'
        source['operations'][0]['name'] = 'custom.opaque'
        memo = p.InferenceMemo(infer_mock(source))
        result = p.derive_complete_plan(source, memo, ('op2', 'operand', 1, '#new'))
        choices = {op['id']: op for op in result.specification['operations']}
        self.assertEqual(choices['op0']['results'], ['#base'])
        self.assertTrue(result.boundary_conversions)

    def test_closure_budget_exhaustion_is_explicit(self):
        source = catalog(); memo = p.InferenceMemo(infer_mock(source))
        closure = p.close_layout_candidates(source, memo, domain_cap=1, request_cap=2)
        self.assertTrue(closure.truncated)
        self.assertLessEqual(closure.requests, 2)


    def test_independent_reduction_can_remain_an_explicit_boundary(self):
        source = catalog(); memo = p.InferenceMemo(infer_mock(source))
        result = p.derive_complete_plan(source, memo, ('op0', 'result', 0, '#new'),
            policy=p.PropagationPolicy(preserve_reductions=True))
        choices = {operation['id']: operation for operation in result.specification['operations']}
        self.assertEqual(choices['op0']['results'], ['#new'])
        self.assertEqual(choices['op3']['operands'], ['#base'])
        self.assertTrue(any(item['request'][0] == 'op3' for item in result.boundary_conversions))

    def test_multiple_anchor_roots_are_coherent_or_rejected_not_silently_dropped(self):
        source = catalog(); memo = p.InferenceMemo(infer_mock(source))
        result = p.derive_complete_plan(source, memo, ('op0', 'result', 0, '#new'),
            additional_roots=(('op2', 'operand', 1, '#new'),))
        choices = {operation['id']: operation for operation in result.specification['operations']}
        self.assertEqual(choices['op2']['operands'][1], '#new')
        with self.assertRaises(ValueError):
            p.derive_complete_plan(source, memo, ('op0', 'result', 0, '#new'),
                additional_roots=(('op0', 'result', 0, '#base'),))


    def test_natural_anchor_propagates_through_an_existing_conversion(self):
        source = catalog()
        load, compute, store = source['operations'][:3]
        source['operations'] = [load,
            {'id': 'cvt', 'name': 'ttg.convert_layout', 'kind': 'transfer',
             'operands': [dict(load['results'][0])],
             'results': [dict(load['results'][0], value_id='converted', encoding='#new')]},
            dict(store, operands=[dict(store['operands'][0]), dict(store['operands'][1],
                  value_id='converted', encoding='#new')])]
        memo = p.InferenceMemo(infer_mock(source))
        result = p.derive_complete_plan(source, memo, ('op0', 'result', 0, '#base'))
        choices = {item['id']: item for item in result.specification['operations']}
        self.assertEqual(choices['cvt']['results'], ['#base'])
        self.assertEqual(choices['op2']['operands'][1], '#base')
        self.assertIn('cvt', result.changed_operations)
        # The reverse direction can move an existing destination layout toward
        # its producer even if the conversion output was already compatible.
        result = p.derive_complete_plan(source, memo, ('op2', 'operand', 1, '#new'))
        choices = {item['id']: item for item in result.specification['operations']}
        self.assertEqual(choices['cvt']['operands'], ['#new'])
        self.assertEqual(choices['op0']['results'], ['#new'])


    def test_independent_scf_fields_merge_but_same_field_conflicts(self):
        baseline = {'id': 'loop', 'operands': [None, None, None, '#base', '#base'], 'results': ['#base', '#base']}
        first = {'id': 'loop', 'operands': [None, None, None, '#a', '#base'], 'results': ['#a', '#base']}
        second = {'id': 'loop', 'operands': [None, None, None, '#base', '#b'], 'results': ['#base', '#b']}
        merged = p.merge_linked_configuration(first, second, baseline)
        self.assertEqual(merged['results'], ['#a', '#b'])
        self.assertEqual(merged['operands'], [None, None, None, '#a', '#b'])
        self.assertEqual(second['results'], ['#base', '#b'])
        conflicting = dict(second, operands=[None, None, None, '#other', '#b'], results=['#other', '#b'])
        self.assertIsNone(p.merge_linked_configuration(first, conflicting, baseline))


    def test_bulk_global_policy_does_not_freeze_scale_vectors(self):
        source = catalog(); memo = p.InferenceMemo(infer_mock(source))
        result = p.derive_complete_plan(source, memo, ('op2', 'operand', 1, '#new'),
            policy=p.PropagationPolicy(preserve_bulk_global_loads=True))
        choices = {item['id']: item for item in result.specification['operations']}
        self.assertEqual(choices['op0']['results'], ['#new'])
        for port in source['operations'][0]['operands'] + source['operations'][0]['results']:
            port['shape'] = [16, 128]
        memo = p.InferenceMemo(infer_mock(source))
        result = p.derive_complete_plan(source, memo, ('op2', 'operand', 1, '#new'),
            policy=p.PropagationPolicy(preserve_bulk_global_loads=True))
        choices = {item['id']: item for item in result.specification['operations']}
        self.assertEqual(choices['op0']['results'], ['#base'])

    def test_compatible_memory_and_reduction_anchors_are_still_traversed(self):
        source = catalog(); memo = p.InferenceMemo(infer_mock(source))
        result = p.derive_complete_plan(source, memo, ('op2', 'operand', 1, '#base'))
        self.assertIn(('op0', 'result', 0, '#base'), memo.cache)
        self.assertIn(('op3', 'operand', 0, '#base'), memo.cache)
        self.assertFalse(result.changed_operations)

    def test_index_address_demand_does_not_preempt_data_consumer(self):
        def port(value): return {'tensor': True, 'value_id': value, 'shape': [64], 'encoding': '#base'}
        source = {'schema': 'hcu-layout-catalog.v1', 'target': 'hip:gfx936', 'wave_size': 64,
            'num_warps': 4, 'module_fingerprint': 'fixture', 'operations': [
            {'id': 'indices', 'name': 'tt.load', 'kind': 'soft-memory', 'operands': [port('ids')], 'results': [port('idx')],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'input', 'name': 'arith.addi', 'kind': 'transfer', 'operands': [port('idx')], 'results': [port('input-value')]},
            {'id': 'address', 'name': 'arith.addi', 'kind': 'transfer', 'operands': [port('input-value')], 'results': [port('address-value')]},
            {'id': 'weights', 'name': 'tt.load', 'kind': 'soft-memory', 'operands': [port('address-value')], 'results': [port('weights-value')],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'root', 'name': 'tt.dot', 'kind': 'coupled-compute', 'operands': [port('input-value')], 'results': [port('compute')]},
            {'id': 'epilogue', 'name': 'arith.addf', 'kind': 'transfer', 'operands': [port('compute')], 'results': [port('epilogue-value')]},
            {'id': 'multiply', 'name': 'arith.mulf', 'kind': 'transfer', 'operands': [port('epilogue-value'), port('weights-value')], 'results': [port('result')]}]}
        def infer(operation, side, index, encoding):
            op = next(op for op in source['operations'] if op['id'] == operation)
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {}, 'configurations': [
                {'id': operation, 'operands': ['#input' if operation == 'root' else encoding for _ in op['operands']],
                 'results': [encoding for _ in op['results']]}]}
        derived = p.derive_complete_plan(source, p.InferenceMemo(infer), ('root', 'result', 0, '#new'))
        weight = next(op for op in derived.specification['operations'] if op['id'] == 'weights')
        self.assertEqual(weight['results'], ['#new'])
        self.assertTrue(any(edge['reason'] == 'memory-value-controls-address-layout' for edge in derived.boundary_conversions))


if __name__ == '__main__': unittest.main()
