import copy
import importlib
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
from pathlib import Path
spec = importlib.util.spec_from_file_location('offline_candidate_audit_tests',
    Path(__file__).resolve().parents[3] / 'tools/layout_search/candidate_audit.py')
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)


def tensor(shape=(4, 8), roots=(0,)):
    return {'tensor': True, 'shape': list(shape), 'element_type': 'f16', 'source_roots': list(roots),
            'physical': {'register': [[0, 1], [0, 2]], 'lane': [[1, 0], [0, 0]], 'warp': [[0, 4]], 'block': []}}


def catalog(index=0, name='a_desc', store=False):
    value = tensor(roots=(index,))
    return {'arguments': [{'index': index, 'source_names': [name], 'type': '!tt.ptr<f16>'}],
            'operations': [{'name': 'tt.store' if store else 'tt.load',
                            'semantic_roles': {'store-value' if store else 'load-value': [
                                {'side': 'operand' if store else 'result', 'index': 0}],
                                               'address': [{'side': 'operand', 'index': 1 if store else 0}]},
                            'operands': [value, value] if store else [value], 'results': [] if store else [value]}]}


class CandidateAuditTests(unittest.TestCase):
    def test_descriptor_expansion_indices_are_not_pointer_identity(self):
        self.assertEqual(a.catalog_anchors(catalog(10), True), a.catalog_anchors(catalog(4), True))

    def test_equal_physical_layout_on_wrong_input_does_not_match(self):
        left, right = catalog(name='input_a'), catalog(name='input_b')
        self.assertEqual(a.catalog_anchors(left), a.catalog_anchors(right))
        self.assertNotEqual(a.catalog_anchors(left, True), a.catalog_anchors(right, True))

    def test_store_destination_is_part_of_the_typed_match(self):
        left = catalog(store=True)
        right = copy.deepcopy(left)
        right['arguments'].append({'index': 1, 'source_names': ['other_output'], 'type': '!tt.ptr<f16>'})
        right['operations'][0]['operands'][1] = tensor(roots=(1,))
        self.assertNotEqual(a.catalog_anchors(left, True), a.catalog_anchors(right, True))

    def test_multiple_pointer_fields_under_same_formal_keep_slot_identity(self):
        left = catalog(0)
        left['arguments'].append({'index': 1, 'source_names': ['a_desc'], 'type': '!tt.ptr<f16>'})
        right = copy.deepcopy(left)
        for port in right['operations'][0]['operands'] + right['operations'][0]['results']:
            port['source_roots'] = [1]
        self.assertNotEqual(a.catalog_anchors(left, True), a.catalog_anchors(right, True))

    def test_missing_source_name_cannot_be_silently_guessed(self):
        left = catalog(); left['arguments'][0]['source_names'] = []
        with self.assertRaisesRegex(ValueError, 'source-name'):
            a.catalog_anchors(left, True)

    def test_buffer_offsets_and_combined_pointer_have_same_provenance(self):
        left = catalog()
        left['arguments'].append({'index': 1, 'source_names': ['offsets'], 'type': '!tt.ptr<i32>'})
        left['operations'][0]['operands'][0] = tensor(roots=(0, 1))
        left['operations'][0]['results'][0] = tensor(roots=(0, 1))
        right = copy.deepcopy(left)
        right['operations'][0]['operands'] = [tensor(roots=(0,)), tensor(roots=(1,))]
        right['operations'][0]['semantic_roles']['offsets'] = [{'side': 'operand', 'index': 1}]
        self.assertEqual(a.catalog_anchors(left, True), a.catalog_anchors(right, True))

    def test_raw_as3_and_typed_shared_load_are_not_different_memories(self):
        left = catalog()
        left['operations'][0]['operands'][0]['pointer_address_space'] = 3
        right = copy.deepcopy(left)
        right['operations'][0]['semantic_roles']['shared-source'] = right['operations'][0]['semantic_roles'].pop('address')
        self.assertEqual(a.catalog_anchors(left, True), a.catalog_anchors(right, True))
        self.assertFalse(a.catalog_anchors(left, 'address'))

    def test_pre_pipeline_filter_does_not_require_final_data_ancestors(self):
        left = catalog(); right = copy.deepcopy(left)
        right['arguments'].append({'index': 1, 'source_names': ['other_input'], 'type': '!tt.ptr<f16>'})
        right['operations'][0]['results'][0] = tensor(roots=(1,))
        self.assertEqual(a.catalog_anchors(left, 'address'), a.catalog_anchors(right, 'address'))
        self.assertNotEqual(a.catalog_anchors(left, True), a.catalog_anchors(right, True))

    def test_unit_axis_projection_preserves_zero_basis_and_order(self):
        left = tensor(shape=(1, 8))
        right = {'shape': [8], 'element_type': 'f16',
                 'physical': {'register': [[1], [2]], 'lane': [[0], [0]], 'warp': [[4]], 'block': []}}
        self.assertEqual(a.physical_key('load', left), a.physical_key('load', right))
        right['physical']['lane'].pop()
        self.assertNotEqual(a.physical_key('load', left), a.physical_key('load', right))
        right['physical']['register'].reverse()
        self.assertNotEqual(a.physical_key('load', left), a.physical_key('load', right))

    def test_non_unit_axis_is_not_projected(self):
        self.assertNotEqual(a.physical_key('load', tensor(shape=(2, 8))),
                            a.physical_key('load', tensor(shape=(1, 8))))
