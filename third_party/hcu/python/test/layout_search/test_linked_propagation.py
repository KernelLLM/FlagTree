import importlib
import unittest
import copy
from _support import PACKAGE_NAME, load_package
from test_propagation import catalog

load_package()
p = importlib.import_module(PACKAGE_NAME + '.propagation')


class LinkedPropagationTests(unittest.TestCase):
    def source(self):
        source = catalog()
        source['operations'][0]['semantic_roles'] = {'load-value': [{'side': 'result', 'index': 0}]}
        source['operations'][2]['semantic_roles'] = {'store-value': [{'side': 'operand', 'index': 1}]}
        source['operations'][3]['semantic_roles'] = {'reduce-input': [{'side': 'operand', 'index': 0}]}
        return source

    def test_frontier_replay_keeps_independent_scf_fields(self):
        def port(value):
            return {'tensor': True, 'value_id': value, 'shape': [64], 'encoding': '#base'}
        source = self.source()
        source['operations'] = [
            {'id': 'if', 'name': 'scf.if', 'kind': 'transfer', 'operands': [],
             'results': [port('left'), port('right')]},
            {'id': 'yield', 'name': 'scf.yield', 'kind': 'transfer',
             'operands': [port('a'), port('b')], 'results': []}]
        source['layout_links'] = [['if:result:0', 'yield:operand:0'],
                                  ['if:result:1', 'yield:operand:1']]
        def infer(op, side, index, encoding):
            fields = ['#base', '#base']; fields[index] = encoding
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                    'configurations': [{'id': 'if', 'operands': [], 'results': list(fields)},
                                       {'id': 'yield', 'operands': list(fields), 'results': []}]}
        base = p.baseline_materialization(source)
        base['operations'][0]['results'] = ['#a', '#b']
        base['operations'][1]['operands'] = ['#a', '#b']
        result = p.derive_complete_plan(source, p.InferenceMemo(infer),
            ('if', 'result', 0, '#c'), baseline=base)
        self.assertEqual(result.specification['operations'][0]['results'], ['#c', '#b'])
        self.assertEqual(result.specification['operations'][1]['operands'], ['#c', '#b'])
        with self.assertRaises(p.ContractError):
            p.derive_complete_plan(source, p.InferenceMemo(infer), ('if', 'result', 0, '#c'),
                additional_roots=(('if', 'result', 0, '#d'),), baseline=base)

    def test_gather_replay_preserves_source_but_coordinates_index_result(self):
        source = self.source()
        def port(value):
            return {'tensor': True, 'value_id': value, 'shape': [64], 'encoding': '#base'}
        source['operations'] = [{'id': 'g', 'name': 'tt.gather', 'kind': 'constrained-collective',
            'operands': [port('src'), port('idx')], 'results': [port('out')],
            'semantic_roles': {'gather-source': [{'side': 'operand', 'index': 0}]}}]
        def infer(op, side, index, encoding):
            operands = ['#base', '#base']; results = ['#base']
            if side == 'operand' and index == 0: operands[0] = encoding
            else: operands[1] = results[0] = encoding
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                    'configurations': [{'id': 'g', 'operands': operands, 'results': results}]}
        base = p.baseline_materialization(source)
        base['operations'][0]['operands'][0] = '#source'
        original = copy.deepcopy(base)
        result = p.derive_complete_plan(source, p.InferenceMemo(infer),
            ('g', 'operand', 1, '#index'), baseline=base)
        self.assertEqual(result.specification['operations'][0]['operands'], ['#source', '#index'])
        self.assertEqual(result.specification['operations'][0]['results'], ['#index'])
        self.assertEqual(base, original)
        joint = p.derive_complete_plan(source, p.InferenceMemo(infer), ('g', 'operand', 0, '#source'),
            additional_roots=(('g', 'operand', 1, '#index'),))
        self.assertEqual(joint.specification['operations'][0]['operands'], ['#source', '#index'])


if __name__ == '__main__':
    unittest.main()
