import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest

from _support import PACKAGE_NAME, load_package

load_package()
model = importlib.import_module(PACKAGE_NAME + '.model_adapter')
inputs = importlib.import_module(PACKAGE_NAME + '.model_inputs')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SourceInitializerExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.producer = self.root / 'producer.py'
        self.helper = self.root / 'helper.py'
        self.sidecar = self.root / 'facts.json'
        for path in (self.producer, self.helper):
            path.write_text('# source-only producer fixture\n')
        self.facts = {
            'schema': 'source-initializer-facts.v1', 'compiler_graph_id': 'graph',
            'tensor_payload_read': False, 'gpu_execution': False, 'operator_timings_used': False,
            'buffers': {'tensor0': {'initializer': {'kind': 'fill', 'value': 2}}},
            'producer': {'path': str(self.producer), 'sha256': sha(self.producer),
                         'dependencies': [{'path': str(self.helper), 'sha256': sha(self.helper)}]},
        }
        self.request = {
            'schema': 'ttgir-request.v1',
            'instance': {'provenance': {'compiler_graph_id': 'graph'}},
            'candidates': [{'id': 'a', 'ttgir': {'kernels': []}}],
            'read_contract': {},
        }

    def attach(self):
        self.sidecar.write_text(json.dumps(self.facts))
        inputs.attach_source_initializers(self.request, self.sidecar, self.root)

    def test_snapshot_and_candidate_seed_key_include_fact_and_producer_closure(self):
        self.attach()
        frozen = Path(self.request['input_facts'])
        expected = {str(p): sha(p) for p in (frozen, self.producer, self.helper)}
        self.sidecar.write_text('{}')
        self.assertEqual(json.loads(frozen.read_bytes()), self.facts)
        prepared = model.prepared_ttgir_payloads(self.request)
        self.assertEqual(prepared['a']['contract'], expected)

    def test_reject_wrong_graph_and_payload_derived_facts(self):
        self.facts['compiler_graph_id'] = 'another-graph'
        with self.assertRaisesRegex(model.ContractError, 'not valid for this compiler graph'):
            self.attach()
        self.facts['compiler_graph_id'] = 'graph'
        self.facts['tensor_payload_read'] = True
        with self.assertRaisesRegex(model.ContractError, 'not valid for this compiler graph'):
            self.attach()
        self.assertNotIn('input_facts', self.request)

    def test_reject_changed_producer_dependency(self):
        self.helper.write_text('# changed\n')
        with self.assertRaisesRegex(model.ContractError, 'producer proof changed'):
            self.attach()
        self.assertNotIn('input_facts', self.request)
