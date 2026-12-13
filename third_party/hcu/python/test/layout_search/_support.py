"""Load CPU-only HCU planning code without a locally built libtriton."""
import importlib.util
from pathlib import Path
import sys
import os

PACKAGE_ROOT = Path(__file__).resolve().parents[3] / 'backend/layout_search'
PACKAGE_NAME = '_hcu_layout_search_under_test'


def selection_evidence(selected, best, ids):
    """Minimal scored evidence for compiler orchestration fixtures."""
    return {'candidate_scores': {cid: {'status': 'scored', 'score': 1., 'comparability_key': 'test-domain',
                                       'execution_status': 'completed'} for cid in ids} if selected is not None else {},
            'candidate_dispositions': {cid: {'status': 'scored', 'state':
                'selected_execution_representative' if cid == selected else 'tied_best' if cid in best else 'ranked_nonbest'}
                for cid in ids}}


def load_package():
    if PACKAGE_NAME not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            PACKAGE_NAME, PACKAGE_ROOT / '__init__.py', submodule_search_locations=[str(PACKAGE_ROOT)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE_NAME] = module
        spec.loader.exec_module(module)
    from importlib import import_module
    # Candidate-only validation must also work in a compiler deployment that
    # deliberately omits the cost model. Model tests retain their old default.
    if os.environ.get('HCU_LAYOUT_TEST_NO_MODEL') != '1':
        import_module(PACKAGE_NAME + '.resources')._model_package()
    return sys.modules[PACKAGE_NAME]
