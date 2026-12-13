"""Fail-closed correspondence checks for the narrow offline TTGIR comparator."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[3] / 'tools/layout_search'
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location('_simple_reference_compare', TOOLS / 'compare_simple_operator_ttgir.py')
compare = importlib.util.module_from_spec(spec); spec.loader.exec_module(compare)


def catalog():
    physical = {'register': [[1]], 'lane': [[2], [4], [8], [16], [32], [64]],
                'warp': [[0], [0]], 'block': []}
    value = {'tensor': True, 'shape': [128], 'element_type': 'f32', 'encoding_kind': 'blocked',
             'physical': physical, 'source_roots': [0], 'type': 'tensor<128xf32>', 'value_id': 'load.result0'}
    return {'target': 'hip:gfx936', 'wave_size': 64, 'num_warps': 4,
        'arguments': [{'index': 0, 'type': '!tt.ptr<f32>', 'source_names': ['x']}],
        'operations': [{'id': 'load', 'kind': 'soft-memory', 'name': 'tt.load', 'operands': [dict(copy.deepcopy(value), value_id='arg0')],
            'results': [copy.deepcopy(value)], 'semantic_roles': {
                'address': [{'side': 'operand', 'index': 0}], 'load-value': [{'side': 'result', 'index': 0}]}}]}


class SimpleReferenceCompareTests(unittest.TestCase):
    def test_pure_tensor_constructors_do_not_hide_unknown_boundaries(self):
        a = catalog()
        for name in ('tt.make_range', 'arith.constant', 'tt.splat'):
            b = copy.deepcopy(a)
            b['operations'].append({'id': 'constructor', 'name': name, 'kind': 'boundary',
                'operands': [], 'results': [copy.deepcopy(a['operations'][0]['results'][0])],
                'attributes': {}, 'semantic_roles': {}})
            self.assertEqual(compare.signature(a), compare.signature(b))
            b['operations'][-1]['name'] = 'unknown.tensor_effect'
            with self.assertRaisesRegex(ValueError, 'Unsupported tensor-bearing boundary'):
                compare.signature(b)

    def test_representation_does_not_override_ordered_physical_mapping(self):
        a = catalog(); b = copy.deepcopy(a)
        b['operations'][0]['results'][0]['encoding_kind'] = 'linear'
        self.assertEqual(compare.signature(a), compare.signature(b))
        b['operations'][0]['results'][0]['physical']['lane'].reverse()
        self.assertNotEqual(compare.signature(a), compare.signature(b))

    def test_topology_is_not_erased_by_replicated_basis(self):
        a = catalog(); b = copy.deepcopy(a); b['num_warps'] = 1
        self.assertNotEqual(compare.signature(a), compare.signature(b))

    def test_ambiguous_semantic_anchors_fail_closed(self):
        a = catalog(); a['operations'].append(copy.deepcopy(a['operations'][0]))
        with self.assertRaisesRegex(ValueError, 'Ambiguous'): compare.signature(a)

    def test_unhandled_coupling_is_not_reported_as_a_layout_match(self):
        for kind in ('coupled-compute', 'constrained-collective', 'hard-atomic'):
            a = catalog(); a['operations'][0]['kind'] = kind
            with self.assertRaises(ValueError): compare.signature(a)
        a = catalog(); a['operations'][0]['results'][0]['encoding_kind'] = 'slice'
        with self.assertRaises(ValueError): compare.signature(a)

    def test_native_loop_regions_disambiguate_repeated_reads(self):
        a = catalog(); first = a['operations'][0]
        first.update(id='load0', parent_id='loop0', parent_region=0, parent_block=0)
        second = copy.deepcopy(first); second.update(id='load1', parent_id='loop1')
        loop = lambda name: {'id': name, 'name': 'scf.for', 'kind': 'boundary',
            'parent_id': '', 'attributes': {}, 'operands': [], 'results': [], 'semantic_roles': {}}
        a['operations'] = [loop('loop0'), first, loop('loop1'), second]
        self.assertEqual(len(compare.signature(a)['anchors']), 2)
        second['parent_id'] = 'loop0'
        with self.assertRaisesRegex(ValueError, 'Ambiguous'): compare.signature(a)
        second['parent_id'] = 'loop1'; del second['parent_region']
        with self.assertRaisesRegex(ValueError, 'control-region'): compare.signature(a)

    def test_proven_constant_true_mask_is_not_a_semantic_frontier(self):
        a = catalog(); b = copy.deepcopy(a)
        load = b['operations'][0]
        load['operands'].append({'tensor': False, 'type': 'i1', 'value_id': 'truth.result0'})
        load['semantic_roles']['mask'] = [{'side': 'operand', 'index': 1}]
        constant = {'id': 'truth', 'name': 'arith.constant', 'kind': 'transfer', 'operands': [],
                    'results': [{'tensor': False, 'type': 'i1', 'value_id': 'truth.result0'}],
                    'attributes': {'value': 'true'}, 'semantic_roles': {}}
        b['operations'].insert(0, constant)
        self.assertEqual(compare.signature(a), compare.signature(b))
        constant['attributes']['value'] = 'false'
        self.assertNotEqual(compare.signature(a), compare.signature(b))

    def test_reduction_axis_combiner_and_ssa_binding_are_native_evidence(self):
        a = catalog(); tensor = copy.deepcopy(a['operations'][0]['results'][0])
        tensor['value_id'] = 'input'
        scalar = lambda value: {'tensor': False, 'type': 'f32', 'value_id': value, 'source_roots': [0]}
        reduction = {'id': 'r0', 'name': 'tt.reduce', 'kind': 'reduction-input', 'attributes': {'axis': '0 : i32'},
            'operands': [tensor], 'results': [scalar('r0.result0')],
            'semantic_roles': {'reduce-input': [{'side': 'operand', 'index': 0}],
                               'reduce-result': [{'side': 'result', 'index': 0}]}}
        add = {'id': 'add0', 'name': 'arith.addf', 'kind': 'transfer', 'parent_id': 'r0', 'attributes': {},
            'operands': [scalar('r0.region0.block0.arg0'), scalar('r0.region0.block0.arg1')],
            'results': [scalar('add0.result0')], 'semantic_roles': {}}
        ret = {'id': 'ret0', 'name': 'tt.reduce.return', 'kind': 'boundary', 'parent_id': 'r0',
            'attributes': {}, 'operands': [scalar('add0.result0')], 'results': [], 'semantic_roles': {}}
        a['operations'] = [reduction, add, ret]
        b = copy.deepcopy(a)
        for op in b['operations']:
            for key in ('id', 'parent_id'):
                if key in op: op[key] = op[key].replace('r0', 'renamed').replace('add0', 'sum123')
            for port in op['operands'] + op['results']:
                port['value_id'] = port['value_id'].replace('r0', 'renamed').replace('add0', 'sum123')
        self.assertEqual(compare.signature(a), compare.signature(b))
        b['operations'][1]['name'] = 'arith.maximumf'
        self.assertNotEqual(compare.signature(a), compare.signature(b))
        del b['operations'][0]['attributes']
        with self.assertRaisesRegex(ValueError, 'axis'): compare.signature(b)

    def test_scalar_memory_steps_cannot_disappear(self):
        a = catalog(); b = copy.deepcopy(a)
        b['arguments'].append({'index': 1, 'type': '!tt.ptr<f32>', 'source_names': ['inverse']})
        b['operations'].append({'name': 'tt.store', 'kind': 'soft-memory', 'results': [],
            'operands': [{'tensor': False, 'type': '!tt.ptr<f32>', 'source_roots': [1]},
                         {'tensor': False, 'type': 'f32', 'source_roots': [0]}],
            'semantic_roles': {'address': [{'side': 'operand', 'index': 0}],
                               'store-value': [{'side': 'operand', 'index': 1}]}})
        self.assertNotEqual(compare.signature(a), compare.signature(b))


if __name__ == '__main__': unittest.main()
