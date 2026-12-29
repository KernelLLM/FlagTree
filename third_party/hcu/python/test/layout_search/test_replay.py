"""Single-launch replay must reject a miss before any observable launch."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gc
import os
from types import SimpleNamespace
import weakref

import pytest
import torch

from triton.backends.hcu.layout_search import replay, serving
from triton.backends.hcu.layout_search.runtime import ArgumentBinder
from triton.backends.hcu.layout_search.module_lifetime import SelectedKernel
from triton.runtime._layout_region import active_layout_region, outside_layout_region

gpu = pytest.mark.skipif(os.environ.get('HCU_LAYOUT_GPU_TESTS') != '1', reason='requires HCU torch')


def test_cache_admits_later_specs_and_evicts_misses(monkeypatch):
    monkeypatch.setattr(serving, '_CACHE_LIMIT', 2)
    cache = OrderedDict()
    for n in range(4):
        serving._remember(cache, n, n or None)
    assert list(cache.items()) == [(2, 2), (3, 3)]


def test_flat_abi_only():
    binder = ArgumentBinder([dict(source_names=['x'], index=1), dict(source_names=['y'], index=0)], ['x', 'y'])
    assert binder.positions(['x', 'constexpr', 'y']) == (2, 0)
    grouped = ArgumentBinder([dict(source_names=['x'], index=i) for i in range(2)], ['x'])
    with pytest.raises(ValueError, match='Structured ABI'):
        grouped.positions(['x'])


def test_cached_calls_respect_regions_and_late_hooks(monkeypatch):
    calls = []
    fn = SimpleNamespace(module='m', __name__='f', arg_names=['x'], pre_run_hooks=[], launch_metadata=None)
    kernel = SimpleNamespace(src=SimpleNamespace(fn=fn), options=object(),
                             _hcu_matcher=lambda *a: calls.append('indexed') or True)
    monkeypatch.setattr(serving, '_config', lambda: ('replay', {'m.f': {'x': [1]}}, None, 'index'))
    run = serving.direct_runner(kernel, (1, 1, 1), lambda *a, **kw: calls.append('regular'))
    run(1, stream=0)
    with outside_layout_region():
        run(1, stream=0)
    token = active_layout_region.set(object())
    try:
        run(1, stream=0)
    finally:
        active_layout_region.reset(token)
    fn.pre_run_hooks.append(object())
    run(1, stream=0)
    assert calls == ['indexed', 'regular', 'regular', 'regular']


def test_cached_legacy_call_uses_saved_options(monkeypatch):
    calls = []
    jit = SimpleNamespace(module='m', __name__='f', arg_names=['x'], pre_run_hooks=[], launch_metadata=None)
    kernel = SimpleNamespace(src=SimpleNamespace(fn=jit), options=object(), _hcu_launch_options={'num_warps': 2})
    monkeypatch.setattr(serving, '_config', lambda: ('capture', {'m.f': {'x': [1]}}, None, None))
    monkeypatch.setattr(serving, 'dispatch', lambda *a: calls.append(a[3:]) or True)
    run = serving.direct_runner(kernel, (1, 1, 1), lambda *a, **kw: pytest.fail('unexpected launch'))
    run(1, stream=3)
    assert calls == [({'x': 1}, {'num_warps': 2}, 3)]


def test_preload_publishes_once_per_device_and_skips_capture(tmp_path, monkeypatch):
    device = [0]
    loads = []
    monkeypatch.setattr(replay, '_TABLES', {})
    monkeypatch.setattr(replay.driver, '_active', SimpleNamespace(get_current_device=lambda: device[0]))
    monkeypatch.setattr(serving, '_config', lambda: ('replay', {}, tmp_path, 'index'))
    monkeypatch.setattr(replay, '_load_table', lambda *args: loads.append(1) or {'table': len(loads)})
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    assert replay.preload() is None
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    with ThreadPoolExecutor(4) as pool:
        tables = list(pool.map(lambda _: replay.preload(), range(8)))
    assert len(loads) == 1 and all(t is tables[0] for t in tables)
    device[0] = 1
    assert replay.preload() == {'table': 2}


def test_failed_preload_does_not_retry(tmp_path, monkeypatch):
    target = SimpleNamespace(backend='hip', arch='gfx936', warp_size=64)
    monkeypatch.setattr(replay.driver, '_active', SimpleNamespace(get_current_device=lambda: 0,
                                                                  get_current_target=lambda: target))
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    path = tmp_path / 'index.json'
    monkeypatch.setattr(replay, '_TABLES', {})
    monkeypatch.setattr(serving, '_config', lambda: ('replay', {}, tmp_path, str(path)))
    monkeypatch.setattr(replay, 'deployment_identity', lambda: 'old')
    replay.write_index(path, [])
    monkeypatch.setattr(replay, 'deployment_identity', lambda: 'new')
    with pytest.raises(ValueError, match='Stale'):
        replay.preload()
    path.unlink()
    assert replay.preload() == {}


def test_fast_path_preserves_tracking_hooks_and_scratch(monkeypatch):
    calls = []
    kernel = SelectedKernel.__new__(SelectedKernel)
    kernel._owner = SimpleNamespace(track_launch=lambda stream: calls.append(('tracked', stream)))
    kernel._launcher = SimpleNamespace(global_scratch_size=0, profile_scratch_size=0,
                                       launch_cooperative_grid=False, launch=lambda *a: calls.append(a))
    kernel.metadata = SimpleNamespace()
    kernel.name, kernel.src = 'test', None
    kernel.packed_metadata = (1, 2, 3)
    kernel.function = 55
    kernel.module = 1
    kernel._run = lambda *a: calls.append(('regular', a[3]))
    launch = kernel.bind_checked_launch((8, 1, 4))
    launch(100, stream=7)
    assert calls == [('tracked', 7), (False, 8, 1, 4, 7, 55, None, None, (1, 2, 3), None, None, None, 100)]
    with monkeypatch.context() as patch:
        patch.setattr(replay.knobs.runtime, 'launch_enter_hook', lambda _: None)
        launch(100, stream=8)
    kernel._launcher.global_scratch_size = 16
    kernel.bind_checked_launch((8, 1, 4))(100, stream=9)
    assert calls[2:] == [('regular', 8), ('regular', 9)]


def plan(args, launch, **checks):
    values = {f'x{i}': value for i, value in enumerate(args)}
    jit = SimpleNamespace(arg_names=list(values))
    _, _, arguments = replay._restore(jit, dict(arguments=replay._describe(values)))
    row = dict(grid=(2, 1, 1), options={'num_warps': 4}, arguments=arguments, launch=launch,
               order=list(reversed(range(len(args)))), nonempty=[], disjoint=[], spans=[])
    return dict(row, **checks)


@gpu
def test_same_grid_separate_scalars_and_storage_guards():
    calls = []
    a, b = torch.empty(32, device='cuda'), torch.empty(32, device='cuda')

    def launch(*args, stream):
        calls.append((args, stream))

    rows = [plan((a[:8], b[:8], n, -0.), launch, nonempty=[0, 1], disjoint=[(0, 1)]) for n in (1, 2)]
    matcher = replay.native().Matcher(a.device.index, {'x2'}, rows)
    args = (a[:8], b[:8], 2, -0.)
    assert matcher((2,), args, 12, {'x2': 2, 'num_warps': 4})
    assert calls == [(args[::-1], 12)]
    assert matcher((2, 1, 1), args, 13, None)
    assert not matcher((2, 1, 2), args, 13, None)
    assert not matcher((2,), args, 13, {'num_warps': 8})
    assert not matcher((2,), args, 13, {'num_warps': 4, 'other': 0})
    assert not matcher((2,), (*args[:3], 0.), 13, None)
    assert not matcher((2,), (*args[:2], True, -0.), 13, None)
    for other in (a[1:9], a[:16:2], a[:7], a[:8].view(2, 4), b[:8], a[:8].double(),
                  torch.empty(16, device='cuda')[:8], torch.empty(8)):
        assert not matcher((2,), (other, *args[1:]), 13, None)
    if torch.cuda.device_count() > 1:
        assert not matcher((2,), (a.to('cuda:1')[:8], *args[1:]), 13, None)
    assert len(calls) == 2


@gpu
def test_actual_intervals_and_no_retained_inputs():
    a = torch.empty(16, device='cuda')
    ref = weakref.ref(a)

    def matcher(args, **guards):
        row = plan(args, lambda *a, **kw: None, **guards)
        return replay.native().Matcher(a.device.index, set(), [row])

    same = matcher((a, a))
    assert same((2,), (a, a), 0, None)
    assert not same((2,), (a, a[:]), 0, None)
    assert not matcher((a, a[:]), disjoint=[(0, 1)])((2,), (a, a[:]), 0, None)
    assert not matcher((a,), spans=[(0, 65)])((2,), (a,), 0, None)
    assert not matcher((a, a[4:]), spans=[(0, 32), (1, 16)])((2,), (a, a[4:]), 0, None)
    assert matcher((a, a[4:]), spans=[(0, 16), (1, 16)])((2,), (a, a[4:]), 0, None)
    del a
    gc.collect()
    assert ref() is None


@gpu
def test_ambiguous_rules_and_no_launch_retry():
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise RuntimeError('submitted')

    row = plan((4,), fail)
    assert not replay.native().Matcher(0, set(), [row, row])((2,), (4,), 0, None)
    with pytest.raises(RuntimeError, match='submitted'):
        replay.native().Matcher(0, set(), [row])((2,), (4,), 0, None)
    assert calls == [1]
