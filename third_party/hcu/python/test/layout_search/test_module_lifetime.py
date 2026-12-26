"""Exercise ownership on CPU, including the real C extension with a fake HIP ABI."""

from contextlib import contextmanager
import ctypes
import gc
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from triton.backends.hcu.module_lifetime import HIPModule, capture_graph
from triton.compiler import compiler
from triton.runtime.build import compile_module_from_src
from triton.runtime.errors import OutOfResources


def test_module_cleanup_waits_for_last_launcher_reference(monkeypatch):
    unload = Mock()
    launch = Mock()
    utils = SimpleNamespace(load_binary=lambda *_: (9, 10, 8, 0, 256),
        own_binary=lambda module, device: HIPModule(module, device, unload, lambda _: False))
    kernel = fake_kernel(monkeypatch, utils, launch, warps=4)
    kernel._init_handles()
    run = kernel[(1, 1, 1)]
    del kernel
    gc.collect()
    unload.assert_not_called()
    run(stream=12)
    launch.assert_called_once()
    del run
    gc.collect()
    unload.assert_called_once_with(9, 3, True)


def fake_kernel(monkeypatch, utils, launch, *, warps):
    monkeypatch.setattr(compiler.driver, '_active', SimpleNamespace(get_current_device=lambda: 3))
    monkeypatch.setattr(compiler, 'max_shared_mem', lambda _: 1024)
    kernel = compiler.CompiledKernel.__new__(compiler.CompiledKernel)
    kernel._get_kernel_driver = lambda: SimpleNamespace(utils=utils, launcher_cls=lambda *_: launch)
    kernel.module = kernel.function = kernel._run = kernel.src = None
    kernel.metadata = SimpleNamespace(shared=0, target=SimpleNamespace(warp_size=64), num_warps=warps)
    kernel.kernel = b'hsaco'
    kernel.name = 'test'
    kernel.hash = 'hash'
    kernel.metadata_group = {}
    kernel.packed_metadata = ()
    kernel._manage_module = True
    return kernel


def test_thread_limit_discards_unpublished_module_and_caches_error(monkeypatch):
    utils = SimpleNamespace(load_binary=lambda *_: (9, 10, 8, 0, 256), own_binary=Mock(), unload_binary=Mock())
    kernel = fake_kernel(monkeypatch, utils, Mock(), warps=8)
    with pytest.raises(OutOfResources, match='threads'):
        kernel._init_handles()
    with pytest.raises(OutOfResources, match='threads'):
        kernel.run()
    assert kernel.module is None and kernel.function is None
    utils.unload_binary.assert_called_once_with(9, 3, False)
    utils.own_binary.assert_not_called()


def test_ordinary_kernel_does_not_enter_the_owned_loader(monkeypatch):
    utils = SimpleNamespace(load_binary=Mock(return_value=(9, 10, 8, 0, 256)),
                            load_owned_binary=Mock(side_effect=AssertionError), own_binary=Mock(),
                            unload_binary=Mock())
    kernel = fake_kernel(monkeypatch, utils, Mock(), warps=8)
    kernel._manage_module = False
    kernel.metadata.target.backend = 'hip'
    with pytest.raises(OutOfResources, match='threads'):
        kernel._init_handles()
    assert (kernel.module, kernel.function) == (9, 10)
    utils.load_binary.assert_called_once()
    utils.unload_binary.assert_not_called()
    utils.own_binary.assert_not_called()


@pytest.mark.parametrize('status', (True, None))
def test_external_or_unknown_capture_pins_module(status):
    unload = Mock()
    module = HIPModule(9, 3, unload, lambda _: status)
    module.track_launch(12)
    del module
    gc.collect()
    unload.assert_not_called()


def test_graph_holds_lease_through_replay_and_reset(monkeypatch):
    import torch

    events = []

    @contextmanager
    def capture(graph, *, stream):
        events.append('begin')
        yield
        events.append('end')

    monkeypatch.setattr(torch, 'cuda', SimpleNamespace(graph=capture,
        current_stream=lambda: SimpleNamespace(cuda_stream=12),
        CUDAGraph=lambda: SimpleNamespace(replay=lambda: events.append('replay'), reset=lambda: events.append('reset'))))
    unload = lambda *args: events.append(args)
    module = HIPModule(9, 3, unload, Mock(side_effect=AssertionError('managed stream is already known')))
    unrelated = [HIPModule(20, 3, unload, lambda _: False)]

    def invoke():
        module.track_launch(12)
        unrelated.pop()  # Released only after capture ends, even though never launched.

    graph = capture_graph(invoke)
    del module
    gc.collect()
    graph.replay()
    graph.reset()
    graph.reset()
    assert events == ['begin', 'end', (20, 3, False), 'replay', 'reset', (9, 3, True)]


@pytest.mark.parametrize('ownership', [True, False])
def test_native_unload_switches_device_and_keeps_module_if_drain_fails(tmp_path, ownership):
    cc = shutil.which('cc')
    if cc is None:
        pytest.skip('requires a CPU C compiler')
    lib = tmp_path / 'libfakehip.so'
    source = tmp_path / 'hip.c'
    source.write_text(r'''
#include <string.h>
static int device, live, trace, fail_sync;
int testLive(void) { return live; }
int testDevice(void) { return device; }
int testTrace(void) { return trace; }
void testReset(int new_device, int fail) { device = new_device; trace = 0; fail_sync = fail; }
int hipGetDevice(int *out) { *out = device; return 0; }
int hipSetDevice(int next) { device = next; trace = trace * 10 + 1; return 0; }
int hipDeviceSynchronize(void) { trace = trace * 10 + 2; return fail_sync; }
int hipModuleUnload(void *module) { --live; trace = trace * 10 + 3; return 0; }
const char *hipGetErrorString(int code) { return "simulated HIP failure"; }
int testHipProperties(void *out, int dev) { return 0; }
int hipModuleLoadDataEx(void **mod, const void *image, unsigned int count, void *options, void **values) {
  ++live; *mod = (void *)17; return 0;
}
int hipModuleGetFunction(void **fun, void *mod, const char *name) {
  if (strcmp(name, "missing") == 0) return 1;
  *fun = (void *)18; return 0;
}
int hipFuncGetAttribute(int *attr, int kind, void *fun) { *attr = 256; return 0; }
int hipStreamIsCapturing(void *stream, int *state) {
  if (stream == (void *)13) return 1;
  *state = stream != (void *)0; return 0;
}
''')
    if not ownership:
        source.write_text(source.read_text().replace('int hipModuleUnload(', 'int missingUnload('))
    subprocess.run([cc, '-shared', '-fPIC', str(source), '-o', str(lib)], check=True, capture_output=True)
    fake = ctypes.CDLL(str(lib))
    backend = Path(__file__).resolve().parents[3] / 'backend'
    code = (backend / 'driver.c').read_text().replace('/*py_libhip_search_path*/', str(lib)).replace(
        '/*py_hip_get_device_properties_sym*/ NULL', '"testHipProperties"')
    driver = compile_module_from_src(code, 'hip_utils', include_dirs=[str(backend / 'include')])
    assert driver.is_stream_capturing(0) is False
    assert driver.is_stream_capturing(12) is True
    assert driver.is_stream_capturing(13) is None
    if not ownership:
        with pytest.raises(RuntimeError, match='independently loaded'):
            driver.load_owned_binary('test', b'hsaco', 0, 0)
        assert fake.testLive() == 0
        assert driver.load_binary('test', b'hsaco', 0, 0)[:2] == (17, 18)
        return

    with pytest.raises(RuntimeError, match='simulated HIP failure'):
        driver.load_binary('missing', b'hsaco', 0, 0)
    assert fake.testLive() == 0
    module, function, *_ = driver.load_binary('test', b'hsaco', 0, 0)
    assert (module, function) == (17, 18)
    fake.testReset(1, 1)
    with pytest.raises(RuntimeError, match='simulated HIP failure'):
        driver.unload_binary(module, 0, True)
    assert (fake.testTrace(), fake.testLive(), fake.testDevice()) == (121, 1, 1)
    fake.testReset(1, 0)
    driver.unload_binary(module, 0, True)
    assert (fake.testTrace(), fake.testLive(), fake.testDevice()) == (1231, 0, 1)
