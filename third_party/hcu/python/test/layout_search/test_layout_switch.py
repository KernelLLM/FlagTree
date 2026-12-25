"""Public HCU API, configuration precedence and inactive-path isolation."""
import os
import subprocess
import sys

import pytest


def run(code, *, enabled, common='0', alias='1'):
    env = dict(os.environ, FLAGTREE_COMMON_IR=common, TRITON_HCU_LAYOUT_SEARCH=alias)
    if enabled is None:
        env.pop('TRITON_HCU_ENABLE_LAYOUT_TUNING', None)
    else:
        env['TRITON_HCU_ENABLE_LAYOUT_TUNING'] = enabled
    subprocess.run([sys.executable, '-B', '-c', code], env=env, check=True, timeout=60)


@pytest.mark.parametrize('common', ['0', '1'])
def test_disabled_operator_uses_plain_host(common):
    run("""
import sys, os, triton, inspect
assert not triton.knobs.enable_layout_tuning
os.environ['TRITON_HCU_ENABLE_LAYOUT_TUNING'] = '1'
@triton.layout_tune_op()
def op(x, scale=2):
    return x * scale
assert str(inspect.signature(op)) == '(x, scale=2)'
assert op(7) == 14
assert not any(n.startswith(('cost_model_ttgir', 'triton.backends.hcu.layout_search')) for n in sys.modules)
""", enabled='0', common=common)


def test_legacy_alias_and_effective_common_ir():
    run("""
import triton
from triton._common_ir import ENABLED
assert triton.knobs.enable_layout_tuning
if ENABLED:
    @triton.layout_tune_op()
    def op():
        raise AssertionError('capture started')
    try:
        op()
    except triton.LayoutTuneError as e:
        assert 'FLAGTREE_COMMON_IR=0' in str(e) and 'restart' in str(e)
    else:
        raise AssertionError('missing CommonIR configuration error')
""", enabled=None, common='1')


def test_production_api_only():
    import triton
    from triton.backends.hcu import layout_search
    from triton.backends.hcu.layout_search.operator import PreparedOperator
    with pytest.raises(TypeError):
        triton.layout_tune()(lambda: None)
    for name in ('prepare_operator', 'generate_layout_candidates', 'BenchmarkFixture', 'BenchmarkConfig'):
        assert not hasattr(layout_search, name)
    assert not hasattr(PreparedOperator, 'candidate')
    assert not hasattr(PreparedOperator, 'rebenchmark')
