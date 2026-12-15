import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

path = Path(__file__).resolve().parents[3] / 'tools/layout_search/probe_inputs.py'
spec = importlib.util.spec_from_file_location('hcu_probe_inputs_under_test', path)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


class ProbeInputTests(unittest.TestCase):
    def test_nested_original_launch_options_are_not_ignored(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root / 'input.ttir'; source.write_bytes(b'original IR')
            metadata = root / 'metadata.json'
            metadata.write_text(json.dumps({'case': 'not-an-option', 'metadata': {'num_warps': 8, 'num_stages': 3},
                'launch': {'num_warps': 8}, 'sha256': {'ttir': hashlib.sha256(b'original IR').hexdigest()}}))
            options = module.source_record_options({'ttir': str(source), 'metadata': str(metadata)})
            self.assertEqual(options, {'num_warps': 8, 'num_stages': 3})
            source.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'hash'):
                module.source_record_options({'ttir': str(source), 'metadata': str(metadata)})

    def test_saved_launch_disagreement_is_not_silently_overridden(self):
        with tempfile.TemporaryDirectory() as temp:
            metadata = Path(temp) / 'metadata.json'
            metadata.write_text(json.dumps({'metadata': {'num_warps': 4}, 'launch': {'num_warps': 8}}))
            with self.assertRaisesRegex(ValueError, 'disagree'):
                module.source_record_options({'metadata': str(metadata)})


if __name__ == '__main__': unittest.main()
