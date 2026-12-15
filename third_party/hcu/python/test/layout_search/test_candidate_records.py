import importlib
import json
from types import SimpleNamespace
import unittest

from _support import PACKAGE_NAME, load_package

load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
r = importlib.import_module(PACKAGE_NAME + '.candidate_records')
s = importlib.import_module(PACKAGE_NAME + '.serde')
p = importlib.import_module(PACKAGE_NAME + '.physical_layout')
d = importlib.import_module(PACKAGE_NAME + '.domains')


def specimen():
    # Include scalar ports, replicated-resource spelling, Unicode and a linked
    # argument. None and repeated zero bits must survive lossless storage.
    a = '#linear<register=[[0,1],[0,0]],lane=[[1,0],[0,0]],标签="λ">'
    b = '#linear<register=[[0,0],[0,1]],lane=[[0,0],[1,0]],标签="λ">'
    spec = dict(schema='hcu-kernel-materialization.v1', num_warps=4,
                module_fingerprint='snapshot',
                operations=[dict(id='op1', operands=[a, None], results=[b]),
                            dict(id='op2', operands=[b], results=[])],
                block_arguments={'op0.region0.block0.arg0': a})
    context = SimpleNamespace(source_identity='source', compilation_identity='compiler',
                              catalog={'module_fingerprint': 'snapshot'},
                              options=SimpleNamespace(num_warps=4))
    return context, spec


class CandidateRecordTests(unittest.TestCase):
    def test_native_wire_dictionary_preserves_all_assignments_between_requests(self):
        _, spec = specimen()
        encoder = r.MaterializationEncoder()
        first = json.loads(json.dumps(encoder.encode(spec)))
        changed = dict(spec, operations=[dict(op) for op in spec['operations']])
        changed['operations'][0] = dict(changed['operations'][0], results=['#another'])
        second = encoder.encode(changed)
        self.assertEqual(first['encodings'], second['encodings'][:-1])
        self.assertEqual(first['operations'][0][1], second['operations'][0][1])
        self.assertNotEqual(first['operations'][0][2], second['operations'][0][2])
        for packed, original in ((first, spec), (second, changed)):
            table = [None, *packed['encodings']]
            restored = [dict(id=name, operands=[table[i] for i in operands],
                             results=[table[i] for i in results])
                        for name, operands, results in packed['operations']]
            self.assertEqual(restored, original['operations'])
            self.assertEqual({k: table[v] for k, v in packed['block_arguments'].items()},
                             original['block_arguments'])

    def test_indexed_disk_roundtrip_preserves_archived_identity_and_all_ports(self):
        context, spec = specimen()
        plan = d._typed_plan(context, spec)
        self.assertEqual(plan.id, c.identity(plan))
        packed = r.pack_candidate_record(plan, spec, source='kernel.ttir', family='cohort')
        unpacked = r.unpack_candidate_record(json.loads(json.dumps(packed)))
        restored = s.kernel_plan_from_dict(unpacked['plan'])
        self.assertEqual(restored, plan)
        self.assertEqual(restored.id, plan.id)
        self.assertEqual(unpacked['specification'], spec)
        self.assertEqual(unpacked['family'], 'cohort')
        self.assertNotEqual(plan.choices[0].operands[0], plan.choices[0].results[0])

    def test_plan_identity_matches_legacy_for_nondefault_fields_and_required_order(self):
        context, spec = specimen()
        plan = d._typed_plan(context, spec)
        from dataclasses import replace
        plan = replace(plan, required_op_ids=tuple(reversed(plan.required_op_ids)),
                       view_choices=(('view', 'different encoding'),))
        packed = r.pack_candidate_record(plan, spec)
        restored = s.kernel_plan_from_dict(r.unpack_candidate_record(packed)['plan'])
        self.assertEqual(plan.id, c.identity(plan))
        self.assertEqual(restored, plan)
        self.assertEqual(restored.id, plan.id)

    def test_indexed_record_rejects_invalid_encoding_indices_and_null_arguments(self):
        context, spec = specimen()
        plan = d._typed_plan(context, spec)
        for bad in (True, -1, 100, '1'):
            packed = r.pack_candidate_record(plan, spec)
            packed['assignments'][0][1][0] = bad
            with self.assertRaises(c.ContractError):
                r.unpack_candidate_record(packed)
        packed = r.pack_candidate_record(plan, spec)
        packed['arguments'][0][1] = 0
        with self.assertRaises(c.ContractError):
            r.unpack_candidate_record(packed)

    def test_plan_and_materialization_disagreement_is_not_hidden(self):
        context, spec = specimen()
        plan = d._typed_plan(context, spec)
        spec['operations'][0]['operands'].reverse()
        with self.assertRaises(c.ContractError):
            r.pack_candidate_record(plan, spec)

    def test_exact_subtree_identity_and_immutable_port_reuse(self):
        context, spec = specimen()
        first = d._typed_plan(context, spec)
        second = d._typed_plan(context, spec)
        self.assertIs(first.choices[0], second.choices[0])
        index = p.PhysicalLayoutIndex({'operations': []})
        self.assertEqual(index.specification_identity(spec), c.identity(spec))
        spec['operations'][0]['results'].append(None)
        self.assertEqual(index.specification_identity(spec), c.identity(spec))
        self.assertEqual(first.id, c.identity(first))
        self.assertEqual(first.choices[0].results, second.choices[0].results)

    def test_legacy_and_extended_records_remain_readable(self):
        context, spec = specimen()
        plan = d._typed_plan(context, spec)
        spec['operations'][0]['extension'] = {'kept': [True, None]}
        packed = r.pack_candidate_record(plan, spec)
        self.assertNotIn('encodings', packed)
        unpacked = r.unpack_candidate_record(json.loads(json.dumps(packed)))
        self.assertEqual(unpacked['specification'], spec)
        self.assertEqual(s.kernel_plan_from_dict(unpacked['plan']), plan)

    def test_disk_reader_reuses_only_equal_choices_in_the_same_snapshot(self):
        context, spec = specimen()
        plan = d._typed_plan(context, spec)
        record = r.unpack_candidate_record(r.pack_candidate_record(plan, spec))['plan']
        cache = {}
        first = s.kernel_plan_from_dict(record, choice_cache=cache)
        second = s.kernel_plan_from_dict(record, choice_cache=cache)
        self.assertIs(first.choices[0], second.choices[0])
        changed = dict(record, catalog_id='another snapshot')
        third = s.kernel_plan_from_dict(changed, choice_cache=cache)
        self.assertIsNot(first.choices[0], third.choices[0])
        self.assertEqual(first.id, c.identity(first))


if __name__ == '__main__':
    unittest.main()


def test_loop_delta_includes_unchanged_sibling_arguments_and_terminator():
    base = dict(operations=[dict(id='loop', operands=[None]*3 + ['a', 'b'], results=['a', 'b']),
                            dict(id='yield', operands=['a', 'b'], results=[]),
                            dict(id='other', operands=['b'], results=[])],
                block_arguments={'x': 'a', 'y': 'b'})
    links = [['loop:operand:3', 'loop:result:0', 'arg:x', 'yield:operand:0'],
             ['loop:operand:4', 'loop:result:1', 'arg:y', 'yield:operand:1']]
    encoder = r.MaterializationEncoder(base, layout_links=links)
    assert len(encoder.encode(base)['operations']) == 3
    changed = dict(base, operations=[dict(id='loop', operands=[None]*3 + ['c', 'b'], results=['c', 'b']),
                                     dict(id='yield', operands=['c', 'b'], results=[]), base['operations'][2]],
                   block_arguments={'x': 'c', 'y': 'b'})
    delta = encoder.encode(changed)
    assert [row[0] for row in delta['operations']] == ['loop', 'yield', 'other']
    assert delta['block_arguments'].keys() == {'x', 'y'}
