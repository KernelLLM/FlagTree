from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from triton.backends.compiler import GPUTarget
from triton.backends.hcu import compiler_hcu
from triton.runtime.errors import HSACOError


BACKEND = compiler_hcu.HIPBackend
OPTIONS = SimpleNamespace(arch='gfx936', wdra_enabled=False, schedule_hint='none', sched_latency='none')
LLIR = 'define amdgpu_kernel void @entry() { ret void }'


@pytest.fixture
def toolchain(tmp_path, monkeypatch):
    clang = tmp_path / 'clang'
    clang.write_text('clang version 18.1.0\n')
    temp = tmp_path / 'temp'
    temp.mkdir()
    monkeypatch.setattr(compiler_hcu.tempfile, 'tempdir', str(temp))
    monkeypatch.setattr(BACKEND, 'path_to_rocm_clang', staticmethod(lambda: clang))
    version = Mock(side_effect=lambda argv, **kw: Path(argv[0]).read_text())
    monkeypatch.setattr(compiler_hcu.subprocess, 'check_output', version)
    return clang, temp, version


def test_codegen_probes_once_across_hash_asm_and_link_and_removes_temporary_files(toolchain, monkeypatch):
    clang, temp, version = toolchain
    commands = []

    def run(argv, **kwargs):
        commands.append(argv)
        output = Path(argv[-1])
        assert output.parent.parent == temp
        assert kwargs == ({'capture_output': True, 'text': True} if output.suffix == '.amdgcn'
                          else {'check': True, 'capture_output': True, 'text': True})
        if output.suffix == '.amdgcn':
            assert Path(argv[-4]).read_text() == LLIR
            output.write_text('ISA')
        else:
            assert Path(argv[-3]).read_text() == 'ISA'
            output.write_bytes(b'HSACO')
        return subprocess.CompletedProcess(argv, 0, '', '')

    monkeypatch.setattr(compiler_hcu.subprocess, 'run', run)
    target = GPUTarget('hip', 'gfx936', 64)
    backend = BACKEND(target)
    assert backend.hash() == f'clang version 18.1.0\n-{target}'
    metadata = {}
    asm = backend.make_amdgcn(LLIR, metadata, OPTIONS)
    assert backend.make_hsaco(asm, metadata, OPTIONS) == b'HSACO'
    assert BACKEND(target).hash() == backend.hash()
    version.assert_called_once_with([clang, '--version'], encoding='utf-8')
    assert metadata['name'] == 'entry'
    assert all('-mllvm=-hcu-update-wait-by-reverse-search=true' in argv for argv in commands)
    assert list(temp.iterdir()) == []

    new = clang.with_name('updated-clang')
    new.write_text('clang version 19.0.0\n')
    new.replace(clang)
    assert backend.hash() == f'clang version 19.0.0\n-{target}'
    assert '-mllvm=-hcu-update-wait-by-reverse-search=true' not in backend._get_clang_args({}, OPTIONS)
    assert version.call_count == 2


@pytest.mark.parametrize(('codegen', 'source'), [('make_amdgcn', LLIR), ('make_hsaco', 'ISA')])
def test_codegen_preserves_error_and_cleans_partial_output(toolchain, monkeypatch, codegen, source):
    _, temp, _ = toolchain

    def fail(argv, **kwargs):
        Path(argv[-1]).write_bytes(b'partial output')
        raise subprocess.CalledProcessError(1, argv, stderr='mock clang diagnostic')

    monkeypatch.setattr(compiler_hcu.subprocess, 'run', fail)
    stage = getattr(BACKEND, codegen)
    with pytest.raises(HSACOError, match='mock clang diagnostic') as error:
        stage(source, {}, OPTIONS)
    assert isinstance(error.value.__cause__, subprocess.CalledProcessError)
    assert list(temp.iterdir()) == []

    failure = OSError('cannot create working directory')
    monkeypatch.setattr(compiler_hcu, 'tempfile', SimpleNamespace(TemporaryDirectory=Mock(side_effect=failure)))
    with pytest.raises(HSACOError, match='cannot create working directory') as error:
        stage(source, {}, OPTIONS)
    assert error.value.__cause__ is failure
