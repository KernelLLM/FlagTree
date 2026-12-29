"""Regression coverage for the user-facing whole-operator entry point."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from triton.backends.hcu.layout_search import automatic
from triton.backends.hcu.layout_search.automatic_fixture import private_inputs
from triton.backends.hcu.layout_search.benchmark_state import NumericalError, StorageSnapshot


def test_cold_start_has_one_owner_and_cleans_up_after_a_key_failure(monkeypatch, tmp_path):
    monkeypatch.setenv('TRITON_CACHE_DIR', str(tmp_path))
    starts = []
    closed = []

    def preload(stack, logs, deadline):
        assert logs.is_dir()
        starts.append(logs)
        stack.callback(closed.append, logs)
        return 'model', 'native'

    monkeypatch.setattr(automatic, 'start_search_workers', preload)
    monkeypatch.setattr(automatic, '_input_fields', lambda *_: ())
    def fail(*args):
        assert starts
        raise RuntimeError('fingerprint failure')
    monkeypatch.setattr(automatic, '_input_key', fail)
    with pytest.raises(RuntimeError, match='fingerprint failure'), ExitStack() as stack:
        automatic._resolve(None, {}, {}, stack)
    assert len(starts) == 1 and closed == starts and not starts[0].exists()

    # A pre-existing root can contain a valid on-disk deployment. Lookup
    # must not start a second pool before it checks the actual key.
    monkeypatch.setattr(automatic, '_input_key', lambda *_: 'key')
    seen = []
    def prepare(fn, args, root, key, workers):
        seen.append(workers)
        return SimpleNamespace(extraction=None)
    monkeypatch.setattr(automatic, '_prepare', prepare)
    with ExitStack() as stack:
        automatic._resolve(None, {}, {}, stack)
    assert seen == [(None, None)] and len(starts) == 1


def test_private_storage_preserves_repeated_tensors_and_partial_views():
    base = torch.arange(18, dtype=torch.float32)
    view = base[1::2]
    copy = private_inputs({'x': base, 'views': (view, view, base[3:])})
    a, b, c = copy['views']
    assert a is b and a.stride() == view.stride() and a.storage_offset() == 1
    assert a.data_ptr() % 16 == view.data_ptr() % 16
    assert c.untyped_storage()._cdata == a.untyped_storage()._cdata
    a.add_(1)
    assert copy['x'][3] == 4 and base[3] == 3
    snapshot = StorageSnapshot(copy, {'whole': copy['x']}, {'written': a},
                               explicit_writes=True, device_type='cpu')
    copy['x'][2] += 1
    with pytest.raises(NumericalError, match='Illegal write'):
        snapshot.unchanged()


@triton.layout_tune()
@triton.jit
def _increment(x, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, i < n, other=0.)
    tl.store(x + i, v + 1, i < n)


@triton.jit
def _missing(x):
    tl.store(x, 0.)


@triton.layout_tune_op()
def _mixed(x, position):
    for index in range(3):
        if index == position or position == -1:
            _missing[(1,)](x)
        else:
            _increment[(1,)](x, 1, BLOCK=1)
    return x


@triton.layout_tune_op()
def _pair(x, block):
    n = x.numel()
    grid = (triton.cdiv(n, block),)
    _increment[grid](x, n, BLOCK=block)
    _increment[grid](x, n, BLOCK=block)
    return x


gpu = pytest.mark.skipif(os.getenv('HCU_LAYOUT_GPU_TESTS') != '1', reason='requires an exclusive HCU')


@gpu
def test_missing_markers_never_touch_user_storage(monkeypatch, tmp_path):
    monkeypatch.setenv('TRITON_CACHE_DIR', str(tmp_path))
    x = torch.ones(1, device='cuda')
    for position in (-1, 0, 1, 2):
        with pytest.raises(triton.LayoutTuneError, match='_mixed.*_missing.*launch'):
            _mixed(x, position)
        assert x.item() == 1.
    with pytest.raises(triton.LayoutTuneError, match='boundary'):
        _increment[(1,)](x, 1, BLOCK=1)
    assert x.item() == 1.


@gpu
def test_concurrent_first_use_and_markers(monkeypatch, tmp_path):
    monkeypatch.setenv('TRITON_CACHE_DIR', str(tmp_path))
    preparations = []
    original = automatic.prepare_operator

    def count(*args, **kwargs):
        preparations.append(1)
        prepared = original(*args, **kwargs)
        assert not prepared.bundle.report_path.exists()
        assert not (prepared.bundle.report_path.parent / 'prediction.json').exists()
        return prepared

    monkeypatch.setattr(automatic, 'prepare_operator', count)
    xs = [torch.full((257,), float(i), device='cuda') for i in range(2)]
    torch.cuda.synchronize()
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = list(pool.map(lambda x: _pair(x, 256), xs))
    assert len(preparations) == 1
    for i, x in enumerate(actual):
        torch.testing.assert_close(x, torch.full_like(x, i + 2.))
    _pair(xs[0], 128)
    assert len(preparations) == 2
    manifests = list((tmp_path / 'hcu-layout-v13').glob('*/prepared.json'))
    assert len(manifests) == 2
    for path in manifests:
        record = json.loads(path.read_text())
        assert record['policy'] == 'layout-static.v13.1'
        assert set(record['artifacts']) == {'call0', 'call1'}
        summary = json.loads((path.parent / 'search/report.json').read_text())
        assert summary['mappings'] > 0 and 'candidate_pool' not in summary
    monkeypatch.setattr(_increment, '_hcu_layout_tune', False)
    with pytest.raises(triton.LayoutTuneError, match='_increment'):
        _pair(xs[0], 256)
    torch.testing.assert_close(xs[0], torch.full_like(xs[0], 4.))
