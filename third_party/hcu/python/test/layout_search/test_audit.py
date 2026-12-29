import copy
import importlib
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
a = importlib.import_module(PACKAGE_NAME + '.audit')


def tensor(dtype='f32', basis=None):
    return {'tensor': True, 'shape': [64], 'element_type': dtype,
            'physical': basis or {'register': [], 'lane': [[1], [2], [4], [8], [16], [32]], 'warp': [[0], [0]], 'block': []}}


class AuditTests(unittest.TestCase):
    def test_buffer_atomic_keeps_memory_contract_and_both_value_roles(self):
        op = dict(id='o', name='tt.atomic_rmw', origin_ids=['op8'],
                  attributes={'scope': 'gpu', 'sem': 'relaxed', 'atomic_rmw_op': 'add'},
                  operands=[dict(tensor('!tt.ptr<i32>'), pointer_address_space=1), tensor('i32')],
                  results=[tensor('i32')], semantic_roles={
                      'atomic-value': [dict(side='operand', index=1)],
                      'atomic-result': [dict(side='result', index=0)],
                      'address': [dict(side='operand', index=0)]})
        expected = {'op8': {k: a.role_signatures(op, k) for k in ('atomic-value', 'atomic-result')}}
        op['name'] = 'hcug.buffer_atomic_rmw'
        op['operands'][0] = dict(tensor=False, pointer_address_space=1)
        op['operands'].insert(1, tensor('i32'))
        op['semantic_roles']['atomic-value'][0]['index'] = 2
        self.assertTrue(a.audit_lowered_anchors(expected, {'operations': [op]}).passed)
        for mutator in [lambda x: x['attributes'].update(sem='acquire'),
                        lambda x: x['operands'][0].update(pointer_address_space=3),
                        lambda x: x['results'][0].update(physical={'lane': []}),
                        lambda x: x['operands'][2].update(element_type='f32')]:
            changed = copy.deepcopy(op)
            mutator(changed)
            self.assertFalse(a.audit_lowered_anchors(expected, {'operations': [changed]}).passed)
        del op['attributes']['scope']
        with self.assertRaisesRegex(ValueError, 'memory semantics'):
            a.audit_lowered_anchors(expected, {'operations': [op]})

    def test_buffer_store_data_role_not_assumed_pointer_position(self):
        signature = {'shape': [64], 'element_type': 'f32', 'physical': tensor()['physical']}
        expected = {'op7': {'store-value': [signature]}}
        final = {'operations': [{'id': 'lowered', 'name': 'hcug.buffer_store', 'origin_ids': ['op7'],
                  'operands': [tensor(), {'tensor': False}, tensor('i32')], 'results': [],
                  'semantic_roles': {'store-value': [{'side': 'operand', 'index': 0}]}}]}
        self.assertTrue(a.audit_lowered_anchors(expected, final).passed)
        final['operations'][0]['operands'][0]['physical']['lane'][0] = [2]
        self.assertFalse(a.audit_lowered_anchors(expected, final).passed)

    def test_async_address_basis_can_prove_logical_load_ownership(self):
        signature = {'shape': [64], 'element_type': 'i8', 'physical': tensor()['physical']}
        final = {'operations': [{'id': 'copy', 'name': 'ttg.async_copy_global_to_local', 'origin_ids': ['op4'],
                  'operands': [tensor('!tt.ptr<i8>')], 'results': [{'tensor': False}],
                  'semantic_roles': {'load-value': [{'side': 'operand', 'index': 0, 'logical_dtype': 'i8'}]}}]}
        self.assertTrue(a.audit_lowered_anchors({'op4': {'load-value': [signature]}}, final).passed)

    def test_missing_origin_is_not_accepted_as_dead_code(self):
        result = a.audit_lowered_anchors({'op3': {'reduce-input': []}}, {'operations': []})
        self.assertFalse(result.passed)
        self.assertIn('without_equivalence', result.failures[0]['reason'])

    def test_pure_transfer_inheriting_load_location_is_not_a_second_anchor(self):
        port=tensor();port['encoding']='#old'
        source={'operations':[{'id':'op0','name':'tt.load','kind':'soft-memory',
            'operands':[],'results':[port], 'semantic_roles':{'load-value':[{'side':'result','index':0}]}}]}
        spec={'operations':[{'id':'op0','operands':[],'results':['#new']}]}
        actual=copy.deepcopy(source['operations'][0]);actual['origin_ids']=['op0'];actual['id']='load'
        transfer={'id':'convert','name':'ttg.convert_layout','origin_ids':['op0'],
                  'semantic_roles':{},'operands':[tensor('i32')],'results':[tensor('i32')]}
        expected=a.capture_expectations(source,spec,{'operations':[actual,transfer]})
        self.assertIn('op0',expected)
        duplicate=copy.deepcopy(actual);duplicate['id']='another-load'
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            a.capture_expectations(source,spec,{'operations':[actual,duplicate,transfer]})

    def test_new_lds_reader_does_not_replace_the_global_read(self):
        read = dict(id='op1', name='tt.load', kind='soft-memory', operands=[], results=[tensor()],
                    origin_ids=['op1'], semantic_roles={'load-value': [{'side': 'result', 'index': 0}]})
        local = copy.deepcopy(read)
        local.update(id='op2', name='ttg.local_load', origin_ids=['op1', 'op2'])
        local['semantic_roles']['shared-source'] = [{'side': 'operand', 'index': 0}]
        local['results'][0]['physical']['lane'][0] = [2]
        source = {'operations': [read, copy.deepcopy(local)]}
        both = {'operations': [read, local]}
        expected = a.capture_expectations(source, {}, both,
                                          edited={'op1': {'load-value'}, 'op2': {'load-value'}})
        self.assertTrue(a.audit_lowered_anchors(expected, both).passed)
        for remaining in (read, local):
            self.assertFalse(a.audit_lowered_anchors(expected, {'operations': [remaining]}).passed)
        local['results'][0]['physical'] = tensor()['physical']
        self.assertFalse(a.audit_lowered_anchors(expected, both).passed)

    def test_every_clone_must_match(self):
        signature = {'shape': [64], 'element_type': 'f32', 'physical': tensor()['physical']}
        op = {'id': 'a', 'name': 'tt.load', 'origin_ids': ['op0'], 'operands': [], 'results': [tensor()],
              'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}}
        other = copy.deepcopy(op); other['id'] = 'b'; other['results'][0]['shape'] = [32]
        self.assertFalse(a.audit_lowered_anchors({'op0': {'load-value': [signature]}},
                                                {'operations': [op, other]}).passed)


if __name__ == '__main__': unittest.main()
