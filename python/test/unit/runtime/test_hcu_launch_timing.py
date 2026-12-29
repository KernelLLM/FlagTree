"""Device events exclude unified layout binding only for direct kernel autotuning."""

import importlib
from types import SimpleNamespace

import pytest

from triton.backends.hcu import driver as hcu
from triton.runtime.autotuner import Autotuner, Config
from triton.runtime.jit import JITFunction

at = importlib.import_module("triton.runtime.autotuner")


class Event:
    def __init__(self, clock):
        self.clock = clock
        self.timestamps = []

    def record(self):
        self.timestamps.append(self.clock[0])


def launcher(clock, layout=True):
    obj = object.__new__(hcu.HIPLauncher)
    obj._layout_timing = layout
    obj.launch_cooperative_grid = False
    obj.metadata = SimpleNamespace(debug_enabled=False)
    obj.num_ctas = 1
    obj.global_scratch_size, obj.global_scratch_align = 0, 1
    obj.profile_scratch_size = obj.profile_scratch_align = 0
    obj.launch = lambda *args: clock.__setitem__(0, clock[0] + 600)
    return obj


@pytest.mark.parametrize("layout,hook,expected", [
    (False, False, 2600), (True, False, 600), (True, True, 2600)
])
def test_event_boundary(monkeypatch, layout, hook, expected):
    clock = [0]
    start, end = Event(clock), Event(clock)
    kernel = launcher(clock, layout)
    if hook:
        monkeypatch.setattr(hcu.knobs.runtime.launch_exit_hook, "calls", [lambda: None])

    def call():
        clock[0] += 2000
        kernel(1, 1, 1, 0, None)

    hcu._time_single_kernel(call, start, end)
    assert clock[0] == 2600
    assert end.timestamps[-1] - start.timestamps[-1] == expected
    assert hcu._autotune_start.get() is None
    kernel(1, 1, 1, 0, None)
    assert start.timestamps[-1] == 2600 - expected


def test_benchmark_scope_restored_after_failure():
    clock = [0]
    a, b = Event(clock), Event(clock)

    def fail():
        raise RuntimeError("synthetic launch failure")

    def outer():
        with pytest.raises(RuntimeError, match="synthetic launch failure"):
            hcu._time_single_kernel(fail, Event(clock), Event(clock))
        assert hcu._autotune_start.get() is a

    hcu._time_single_kernel(outer, a, b)
    assert hcu._autotune_start.get() is None


def make_tuner(monkeypatch, **kwargs):
    backend = SimpleNamespace(get_benchmarker=lambda: "ordinary", get_single_kernel_benchmarker=lambda: "kernel")
    monkeypatch.setattr(at, "driver", SimpleNamespace(active=backend))
    fn = object.__new__(JITFunction)
    fn.fn = lambda: None
    fn.pre_run_hooks, fn.launch_metadata = [], None
    return Autotuner(fn, [], [Config({})], [], **dict(dict(reset_to_zero=None, restore_value=None), **kwargs))


@pytest.mark.parametrize("options", [
    dict(reset_to_zero=["x"]), dict(restore_value=["x"]),
    dict(pre_hook=lambda _: None), dict(post_hook=lambda _: None),
])
def test_stateful_benchmarks_keep_call_timing(monkeypatch, options):
    assert make_tuner(monkeypatch, **options).do_bench == "ordinary"


def test_benchmarker_selection(monkeypatch):
    assert make_tuner(monkeypatch).do_bench == "kernel"
    custom = lambda *args, **kwargs: None
    assert make_tuner(monkeypatch, do_bench=custom).do_bench is custom
    wrapped = make_tuner(monkeypatch)
    wrapped.fn = SimpleNamespace(fn=wrapped.fn)
    assert wrapped.do_bench == "ordinary"
    tuner = make_tuner(monkeypatch)
    tuner.configs[0].pre_hook = custom
    assert tuner.do_bench == "ordinary"
    tuner = make_tuner(monkeypatch)
    tuner.fn.pre_run_hooks.append(custom)
    assert tuner.do_bench == "ordinary"
    tuner = make_tuner(monkeypatch)
    del at.driver.active.get_single_kernel_benchmarker
    assert tuner.do_bench == "ordinary"


def test_real_benchmark_loop_keeps_all_repetitions_and_quantiles(monkeypatch):
    import triton.testing as testing

    clock = [0]
    calls = []
    kernel = launcher(clock)

    class TimedEvent(Event):
        def elapsed_time(self, end):
            return (end.timestamps[-1] - self.timestamps[-1]) / 1000

    device = SimpleNamespace(Event=lambda **kw: TimedEvent(clock), synchronize=lambda: None)
    backend = SimpleNamespace(get_device_interface=lambda: device, clear_cache=lambda _: None,
                              get_empty_cache_for_benchmark=lambda: None)
    monkeypatch.setattr(testing, "_get_runtime_driver_active", lambda _: backend)

    def call():
        calls.append(1)
        clock[0] += 2000
        kernel(1, 1, 1, 0, None)

    options = dict(warmup=6, rep=12, quantiles=(0.5, 0.2, 0.8))
    assert testing.do_bench(call, **options) == pytest.approx([2.6] * 3)
    original_count = len(calls)
    calls.clear()
    bench = hcu.HIPDriver.get_single_kernel_benchmarker(hcu.HIPDriver.__new__(hcu.HIPDriver))
    assert bench(call, **options) == pytest.approx([0.6] * 3)
    assert len(calls) == original_count == 1 + 5 + 2 + 4
    assert hcu._autotune_start.get() is None
