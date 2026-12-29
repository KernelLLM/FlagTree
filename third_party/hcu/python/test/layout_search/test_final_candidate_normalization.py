import importlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from _support import PACKAGE_NAME, load_package

load_package()
records = importlib.import_module(PACKAGE_NAME + '.candidate_records')
domains = importlib.import_module(PACKAGE_NAME + '.domains')
verified = importlib.import_module(PACKAGE_NAME + '.verified_candidates')
from test_candidate_records import specimen


class FinalCandidateNormalizationTests(unittest.TestCase):
    def compiler(self, *, compilation='early', metadata=None, final='complete final TTGIR', passed=True,
                 semantic=None):
        compiler, spec = specimen()
        compiler.compilation_identity = compilation
        compiler.codegen_identity = 'same complete code generator'
        compiler.initial_metadata = {}
        compiler.prepare_selected_ir = lambda _, **kwargs: dict(final_ir=final,
            module=SimpleNamespace(verify=lambda: True, str=lambda: final),
            materialized_ir='different planning stage ' + compilation,
            expectations={}, metadata=dict(metadata or {}), arguments=[{'type': '!tt.ptr<f32>'}],
            certificate={'passed': passed, 'decisions': [], 'failures': []},
            **({'semantic_ir': semantic} if semantic is not None else {}))
        plan = domains._typed_plan(compiler, spec)
        item = dict(plan_id=plan.id, record=records.pack_candidate_record(plan, spec))
        return compiler, item

    def test_early_and_late_graphs_merge_only_after_their_complete_continuation(self):
        with tempfile.TemporaryDirectory() as root:
            early, first = self.compiler(compilation='early')
            late, second = self.compiler(compilation='late')
            a = verified.verify_materializations(early, [first], root)[0]
            b = verified.verify_materializations(late, [second], root)[0]
            self.assertEqual((a['status'], b['status']), ('accepted', 'accepted'))
            self.assertNotEqual(a['materialized_sha256'], b['materialized_sha256'])
            self.assertEqual(a['canonical_sha256'], b['canonical_sha256'])
            index = verified.MaterializationIndex()
            self.assertIsNone(index.find_or_add(first['plan_id'], a))
            self.assertEqual(index.find_or_add(second['plan_id'], b), first['plan_id'])

    def test_descriptor_metadata_and_different_physical_ir_remain_distinct(self):
        with tempfile.TemporaryDirectory() as root:
            index = verified.MaterializationIndex()
            for name, metadata, text in (
                ('one', {'tensordesc_meta': [16]}, 'ordered physical module A'),
                ('two', {'tensordesc_meta': [32]}, 'ordered physical module A'),
                ('three', {'tensordesc_meta': [16]}, 'ordered physical module B')):
                compiler, item = self.compiler(compilation=name, metadata=metadata, final=text)
                row = verified.verify_materializations(compiler, [item], root)[0]
                self.assertEqual(row['status'], 'accepted')
                self.assertIsNone(index.find_or_add(item['plan_id'], row))

    def test_typed_metadata_roundtrip_preserves_tuples_and_distinguishes_lists(self):
        with tempfile.TemporaryDirectory() as root:
            index = verified.MaterializationIndex()
            for name, value in (('tuple', (1, [2, 3])), ('list', [1, [2, 3]])):
                compiler, item = self.compiler(compilation=name, metadata={'descriptor': value})
                row = verified.verify_materializations(compiler, [item], root)[0]
                self.assertEqual(row['status'], 'accepted')
                self.assertIsNone(index.find_or_add(item['plan_id'], row))

    def test_debug_provenance_is_preserved_but_does_not_split_complete_semantic_code(self):
        with tempfile.TemporaryDirectory() as root:
            index = verified.MaterializationIndex()
            first_id = None
            for name in ('early-origin', 'late-origin'):
                compiler, item = self.compiler(compilation=name,
                    final='same body with distinct source location ' + name,
                    semantic='all operations, layouts and semantic attributes')
                row = verified.verify_materializations(compiler, [item], root)[0]
                self.assertEqual(row['status'], 'accepted')
                if first_id is None:
                    self.assertIsNone(index.find_or_add(item['plan_id'], row))
                    first_id = item['plan_id']
                else:
                    self.assertEqual(index.find_or_add(item['plan_id'], row), first_id)
                self.assertIn(name, Path(row['canonical_ttgir']).read_text())

    def test_lost_physical_decision_is_rejected_before_it_enters_the_domain(self):
        with tempfile.TemporaryDirectory() as root:
            compiler, item = self.compiler(passed=False)
            row = verified.verify_materializations(compiler, [item], root)[0]
            self.assertEqual(row['status'], 'rejected')
            self.assertIn('physical anchor', row['reason'])
            self.assertNotIn('native_materialization_verified', row)

    def test_changed_final_ir_or_proof_cannot_reuse_a_verified_equivalence(self):
        with tempfile.TemporaryDirectory() as root:
            compiler, item = self.compiler()
            row = verified.verify_materializations(compiler, [item], root)[0]
            original = Path(row['canonical_ttgir']).read_bytes()
            Path(row['canonical_ttgir']).write_bytes(original + b'changed layout')
            with self.assertRaisesRegex(Exception, 'bytes changed'):
                verified.MaterializationIndex().find_or_add(item['plan_id'], row)
            Path(row['canonical_ttgir']).write_bytes(original)
            Path(row['final_verification']).write_text('{}')
            with self.assertRaisesRegex(Exception, 'proof changed'):
                verified.MaterializationIndex().find_or_add(item['plan_id'], row)


if __name__ == '__main__':
    unittest.main()
