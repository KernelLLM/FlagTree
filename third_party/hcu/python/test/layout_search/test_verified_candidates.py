import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from _support import PACKAGE_NAME, load_package

load_package()
products = importlib.import_module(PACKAGE_NAME + '.diagnostics.products')
v = importlib.import_module(PACKAGE_NAME + '.verified_candidates')
r = importlib.import_module(PACKAGE_NAME + '.candidate_records')
d = importlib.import_module(PACKAGE_NAME + '.domains')
a = importlib.import_module(PACKAGE_NAME + '.candidates')
from test_candidate_records import specimen


class VerifiedCandidateTests(unittest.TestCase):
    def test_native_rejection_is_recorded_without_skipping_other_candidates(self):
        compiler, spec = specimen()
        compiler.initial_metadata = {}
        compiler.codegen_identity = 'backend'
        compiler.materialize = lambda value: SimpleNamespace(
            verify=lambda: value['operations'][0]['results'][0] != '#invalid',
            str=lambda: 'complete native IR')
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

    def test_exact_module_equivalence_retains_codegen_and_continuation(self):
        with tempfile.TemporaryDirectory() as root:
            first = Path(root) / 'first.ttgir'; first.write_text('same exact native module')
            second = Path(root) / 'second.ttgir'; second.write_bytes(first.read_bytes())
            certificate = dict(native_materialization_verified=True, materialized_ttgir=str(first),
                               materialized_sha256=v.hashlib.sha256(first.read_bytes()).hexdigest(),
                               codegen_context='context', continuation='layout-suffix')
            index = v.MaterializationIndex()
            self.assertIsNone(index.find_or_add('first', certificate))
            self.assertEqual(index.find_or_add('second', dict(
                certificate, materialized_ttgir=str(second))), 'first')
            self.assertIsNone(index.find_or_add('another-stage', dict(certificate, continuation='final-ttgir')))
            self.assertIsNone(index.find_or_add('another-context', dict(certificate, codegen_context='other')))

    def test_digest_collision_never_merges_different_native_layouts(self):
        with tempfile.TemporaryDirectory() as root:
            first = Path(root) / 'first.ttgir'; first.write_text('register = [(1,0),(0,0)]')
            second = Path(root) / 'second.ttgir'; second.write_text('register = [(0,0),(1,0)]')
            certificate = dict(native_materialization_verified=True, materialized_ttgir=str(first),
                               materialized_sha256='collision', codegen_context='context', continuation='layout-suffix')
            digest = SimpleNamespace(sha256=lambda unused: SimpleNamespace(hexdigest=lambda: 'collision'))
            with patch.object(v, 'hashlib', digest):
                index = v.MaterializationIndex()
                self.assertIsNone(index.find_or_add('first', certificate))
                self.assertIsNone(index.find_or_add('second', dict(certificate, materialized_ttgir=str(second))))

    def test_rejected_intents_keep_their_original_joint_recipe_slot(self):
        def plan(name, recipe=None):
            return SimpleNamespace(id=name, recipe=recipe)
        graph = SimpleNamespace(calls=[SimpleNamespace(id='left'), SimpleNamespace(id='right')], tensors=[])
        domains = dict(left=[plan('l0'), plan('bad', 'joint'), plan('l2', 'joint')],
                       right=[plan('r0'), plan('r1', 'joint'), plan('r2', 'joint')])
        roles = dict(left={'coupled-compute'}, right={'coupled-compute'})
        proposals = list(products.complete_operator_products(graph, domains, roles,
                                                     eligible=lambda p: p.id != 'bad'))
        pairs = {(row['left'].id, row['right'].id) for row in proposals}
        self.assertIn(('l2', 'r2'), pairs)
        self.assertNotIn(('l2', 'r1'), pairs)
        self.assertFalse(any('bad' in pair for pair in pairs))


if __name__ == '__main__':
    unittest.main()
