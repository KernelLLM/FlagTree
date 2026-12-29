import importlib
from pathlib import Path
import tempfile
import unittest

from _support import PACKAGE_NAME, load_package

load_package()
v = importlib.import_module(PACKAGE_NAME + '.verified_candidates')
r = importlib.import_module(PACKAGE_NAME + '.candidate_records')
d = importlib.import_module(PACKAGE_NAME + '.domains')
from test_candidate_records import specimen


class VerifiedCandidateTests(unittest.TestCase):
    def test_native_rejection_is_recorded_without_skipping_other_candidates(self):
        compiler, spec = specimen()
        compiler.initial_metadata = {}
        compiler.codegen_identity = 'backend'
        def prepare(value, *, interfaces):
            if value['operations'][0]['results'][0] == '#invalid':
                raise ValueError('Invalid native assignment')
            return dict(final_ir='complete native IR', materialized_ir='complete native IR', expectations={},
                        certificate={'passed': True}, metadata={}, arguments=[])
        compiler.prepare_selected_ir = prepare
        plan = d._typed_plan(compiler, spec)
        invalid = dict(spec, operations=[dict(op) for op in spec['operations']])
        invalid['operations'][0] = dict(invalid['operations'][0], results=['#invalid'])
        bad = d._typed_plan(compiler, invalid)
        items = [dict(plan_id=bad.id, record=r.pack_candidate_record(bad, invalid)),
                 dict(plan_id=plan.id, record=r.pack_candidate_record(plan, spec))]
        with tempfile.TemporaryDirectory() as root:
            result = v.verify_materializations(compiler, items, root)
            self.assertEqual([x['status'] for x in result], ['rejected', 'accepted'])
            self.assertTrue(Path(result[1]['materialized_ttgir']).is_file())

    def test_unsealed_materialization_is_not_a_candidate(self):
        with self.assertRaisesRegex(v.ContractError, 'survival proof'):
            v.MaterializationIndex().find_or_add('unsealed', {'native_materialization_verified': True})

    def test_digest_collision_never_merges_different_native_layouts(self):
        with tempfile.TemporaryDirectory() as root:
            first = verified_receipt(root, 'first', 'register = [(1,0),(0,0)]')
            second = verified_receipt(root, 'second', 'register = [(0,0),(1,0)]')
            index = v.MaterializationIndex()
            self.assertIsNone(index.find_or_add('first', first))
            # Force the second lookup into the first bucket after both
            # receipts have been validated, as on an actual hash collision.
            key, values = next(iter(index.entries.items()))
            index.entries[key[0], second['equivalence_sha256']] = values
            self.assertIsNone(index.find_or_add('second', second))


def verified_receipt(root, compilation, final):
    compiler, spec = specimen()
    compiler.codegen_identity = 'backend'
    compiler.compilation_identity = compilation
    compiler.prepare_selected_ir = lambda *args, **kwargs: dict(
        final_ir=final, materialized_ir=final, expectations={}, certificate={'passed': True},
        metadata={}, arguments=[])
    plan = d._typed_plan(compiler, spec)
    request = dict(plan_id=plan.id, record=r.pack_candidate_record(plan, spec))
    return v.verify_materializations(compiler, [request], root)[0]


if __name__ == '__main__':
    unittest.main()
