"""Load the source cost_model Git submodule, without installation or sys.path edits."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys


def _model_source():
    here = Path(__file__).resolve()
    root = here.parent / '_model'
    if not root.is_dir():
        root = here.parents[4] / 'cost_model'
    source = root / 'src/cost_model_ttgir'
    if not (source/'__init__.py').is_file():
        raise ImportError('Missing cost model source: git submodule update --init -- cost_model')
    return source


def _model_package():
    source = _model_source()
    existing = sys.modules.get('cost_model_ttgir')
    if existing is not None:
        if Path(existing.__file__).resolve().parent != source.resolve():
            raise ImportError('Foreign cost_model_ttgir shadows the compiler submodule')
        return existing
    spec = importlib.util.spec_from_file_location('cost_model_ttgir', source/'__init__.py',
                                                 submodule_search_locations=[str(source)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


@lru_cache(maxsize=1)
def model_resources():
    # Resource identity is needed for a cache lookup before any model trial.
    # The submodule's standalone resource reader has no predictor dependencies.
    spec = importlib.util.spec_from_file_location('_hcu_model_resources', _model_source() / '_resources.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model_identity():
    return model_resources().model_identity()


def prediction_config():
    return model_resources().prediction_config()


def create_predictor(*, score_observer=None):
    _model_package()
    config = prediction_config()
    # The compiler owns the absolute pool deadline; the scorer applies the
    # per-candidate limits inside that deadline.
    config.pop('pool_deadline_seconds', None)
    from cost_model_ttgir.api import Predictor
    return Predictor(config, score_observer=score_observer)


def model_runtime_options():
    """Canonical runtime selection/output controls, also part of cache identity."""
    return {'output_mode': 'fast'}
