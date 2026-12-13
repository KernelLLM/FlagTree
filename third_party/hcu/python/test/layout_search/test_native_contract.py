import importlib
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
n = importlib.import_module(PACKAGE_NAME + '.native')


class NativeContractTests(unittest.TestCase):
    def catalog(self):
        tensor = {'tensor': True, 'encoding': '#b', 'shape': [256], 'value_id': 'op1.result0'}
        scalar = {'tensor': False, 'value_id': 'op3.result0'}
        return {'schema': 'hcu-layout-catalog.v1', 'target': 'hip:gfx936', 'wave_size': 64,
                'num_warps': 4, 'module_fingerprint': 'a' * 64, 'operations': [
                    {'id': 'op1', 'kind': 'boundary', 'operands': [], 'results': [dict(tensor)]},
                    {'id': 'op2', 'kind': 'soft-memory', 'operands': [dict(tensor), dict(tensor)], 'results': []},
                    {'id': 'op3', 'kind': 'reduction-input', 'operands': [dict(tensor)], 'results': [scalar]}]}

    def test_store_and_scalar_reduce_remain_in_complete_plan(self):
        plan = n.baseline_materialization(self.catalog())
        self.assertEqual({x['id'] for x in plan['operations']}, {'op1', 'op2', 'op3'})
        self.assertEqual(plan['operations'][1]['results'], [])
        self.assertEqual(plan['operations'][2]['results'], [None])

    def test_memory_ports_change_together_without_mutating_catalog(self):
        catalog = self.catalog()
        plan = n.memory_anchor_materialization(catalog, 'op2', '#other')
        self.assertEqual(plan['operations'][1]['operands'], ['#other', '#other'])
        self.assertEqual(catalog['operations'][1]['operands'][0]['encoding'], '#b')
        self.assertEqual(plan['operations'][0]['results'], ['#b'])

    def test_scalar_reduce_changes_only_execution_inputs(self):
        plan = n.scalar_reduction_materialization(self.catalog(), 'op3', '#other')
        self.assertEqual(plan['operations'][2]['operands'], ['#other'])
        self.assertEqual(plan['operations'][2]['results'], [None])

    def test_unknown_scope_or_encoding_rejected(self):
        catalog = self.catalog(); catalog['target'] = 'hip:gfx938'
        with self.assertRaises(c.UnsupportedScope): n.baseline_materialization(catalog)
        with self.assertRaises(c.ContractError): n.memory_anchor_materialization(self.catalog(), 'op3', '#x')
        catalog = self.catalog(); catalog['operations'][0]['results'][0].pop('encoding')
        with self.assertRaises(c.UnsupportedScope): n.baseline_materialization(catalog)


if __name__ == '__main__': unittest.main()
