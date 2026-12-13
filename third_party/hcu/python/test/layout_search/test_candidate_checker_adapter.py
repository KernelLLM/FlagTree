import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('candidate_checker_adapter_under_test',
    Path(__file__).resolve().parents[3] / 'tools/layout_search/validate_candidate_witnesses.py')
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)


class CheckerAdapterTests(unittest.TestCase):
    def test_no_module_installers_and_numerical_assertions_are_retained(self):
        source = '''raise RuntimeError("module installer must not execute")
def execute():
    jobs = [("tle", 1), ("legacy", MISSING_LEGACY_INSTALLER)]
    record = {}
    for version, kernel in jobs:
        assert kernel == 1
        record[version] = "passed"
        snapshots = AUDIT.extract("layout report is not numerical evidence")
        Path("must-not-write").write_text("layout report")
    raise RuntimeError("post-loop timing/audit must not execute")
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'original.py'; path.write_text(source)
            captures = []; namespace = {'__capture_numeric': captures.append}
            function = a.functions_from_source(path, ['execute'], namespace, numeric=True)['execute']
            self.assertEqual(function(), {'tle': 'passed'})
            self.assertEqual(len(captures), 1)
            self.assertEqual(namespace['__checker_receipts'][0]['numerical_checks'], 1)
            self.assertEqual(path.read_text(), source)

    def test_methods_keep_the_original_numeric_failure(self):
        source = '''class Session:
    def run_case(self):
        record = {}
        for v in ["tle", "legacy"]:
            assert False, "original numeric checker failed"
        return record
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'original.py'; path.write_text(source)
            namespace = {'__capture_numeric': lambda value: None}
            method = a.functions_from_source(path, ['run_case'], namespace, method=True, numeric=True)['run_case']
            with self.assertRaisesRegex(AssertionError, 'original numeric checker failed'):
                method(object())

    def test_unrecognized_job_source_is_rejected_instead_of_executed(self):
        source = '''def execute():
    jobs = unknown_legacy_job_builder()
    record = {}
    for version, kernel in jobs:
        assert kernel
    return record
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'original.py'; path.write_text(source)
            with self.assertRaisesRegex(ValueError, 'job-list'):
                a.functions_from_source(path, ['execute'], {'__capture_numeric': lambda value: None}, numeric=True)
