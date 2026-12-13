import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
from _support import PACKAGE_NAME,load_package
load_package()
resources=importlib.import_module(PACKAGE_NAME+'.resources')


class SubmoduleModelTests(unittest.TestCase):
    def test_canonical_package_not_private_copy(self):
        module=resources._model_package()
        self.assertEqual(module.__name__,'cost_model_ttgir')
        self.assertTrue(Path(module.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[5]/'cost_model'))
        self.assertFalse(any('.vendor.cost_model_ttgir' in name for name in sys.modules))

    def test_foreign_package_cannot_shadow_checkout(self):
        with patch.dict(sys.modules,{'cost_model_ttgir':SimpleNamespace(__file__='/tmp/foreign/cost_model_ttgir/__init__.py')}):
            with self.assertRaisesRegex(ImportError,'Foreign'):
                resources._model_package()

    def test_compiler_uses_source_content_identity(self):
        identity=resources.model_identity()
        self.assertEqual(identity, resources.model_resources().model_identity())
        self.assertEqual(len(identity), 64)

    def test_identity_is_not_a_generated_parent_binding(self):
        with patch.object(resources, 'model_resources', return_value=SimpleNamespace(model_identity=lambda: 'new-source')):
            self.assertEqual(resources.model_identity(), 'new-source')

class ActualSpawnWorkerTests(unittest.TestCase):
    def test_real_spawn_scoring_without_model_pythonpath(self):
        import importlib.util
        import os
        import tempfile
        import time
        root=Path(__file__).resolve().parents[5]
        spec=importlib.util.spec_from_file_location('_frozen_model_fixture',root/'cost_model/tests/integration/frozen_fixture.py')
        fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
        adapter=importlib.import_module(PACKAGE_NAME+'.model_adapter').OperatorModelAdapter
        for persistent in (False, True):
            with self.subTest(persistent=persistent), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                request = fixture.materialize(directory/'inputs')
                (directory/'request.json').write_text(json.dumps(request))
                with patch.dict(os.environ, {'PYTHONPATH': ''}):
                    result = adapter(model_jobs=2, persistent=persistent).predict_bounded(
                        request, deadline=time.monotonic()+60, progress=directory/'progress.json')
                self.assertEqual(result['schema'], 'ttgir-selection.v1')
                # The fixture has distinct caller proofs: score both, but do
                # not pretend that their domains are comparable.
                self.assertIsNone(result['selected_candidate'])
                self.assertEqual(len(result['candidate_scores']), 2)
                self.assertTrue(all(row['status'] == 'scored' for row in result['candidate_scores'].values()))
