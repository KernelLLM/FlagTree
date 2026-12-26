from contextlib import ExitStack
import errno
import importlib
from pathlib import Path

import pytest

from _support import PACKAGE_NAME, load_package

load_package()
CandidateWorkspace = importlib.import_module(PACKAGE_NAME + '.candidate_workspace').CandidateWorkspace


@pytest.mark.parametrize('out_of_space', [False, True])
def test_search_keeps_verified_inputs_until_workers_close(tmp_path, monkeypatch, out_of_space):
    search = importlib.import_module(PACKAGE_NAME + '.search')
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    monkeypatch.setenv('HCU_LAYOUT_WORK_DIR', str(scratch))
    monkeypatch.setenv('HCU_LAYOUT_WORKER_MODE', 'persistent')
    closed = []

    class Collection:
        def __init__(self, graph, sources, directory, limits, *, deadline, workspace=None, native_pool, worker_count):
            assert worker_count == 1
            assert native_pool is None
            self.staged = workspace is not None
            directory.mkdir(exist_ok=True)
            self.ir = directory / 'final.ttgir'
            self.ir.write_text('sealed IR')

        def iter_operator_plans(self):
            if self.staged and out_of_space:
                raise OSError(errno.ENOSPC, 'scratch full')
            yield 'plan'

        def close(self):
            assert self.ir.read_text() == 'sealed IR'
            closed.append(self.staged)

    monkeypatch.setattr(search, 'CandidateCollection', Collection)
    report = {'timings_seconds': {}, 'diagnostics': []}
    directory = tmp_path / 'candidates'
    with ExitStack() as lifetime:
        collection, plans = search.OperatorSearch(lowering_jobs=1)._collect(
            None, {}, directory, work_deadline=1e12, deadline=1e12, staged=True, report=report, lifetime=lifetime)
        assert plans == ['plan']
        assert collection.ir.read_text() == 'sealed IR'
        assert directory.is_symlink() == (not out_of_space)
        assert not (tmp_path / 'candidate-data').exists()
    assert closed == ([True, False] if out_of_space else [True])
    assert not any(scratch.iterdir())
    assert not directory.is_symlink()


@pytest.mark.parametrize('spill', [False, True])
def test_candidate_publication_preserves_paths_and_hardlinks(tmp_path, monkeypatch, spill):
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    monkeypatch.setenv('HCU_LAYOUT_WORK_DIR', str(scratch))
    destination = tmp_path / 'candidates'
    with CandidateWorkspace(destination, enabled=True) as workspace:
        assert workspace.staged
        original = destination / 'final.ttgir'
        original.write_text('sealed IR')
        alias = destination / 'materialized.ttgir'
        alias.hardlink_to(original)
        if spill:
            workspace.reserve_bytes = 2**100
            workspace.check_capacity()
            assert workspace.mode == 'private-workspace-spilled'
        else:
            workspace.publish()

    assert not any(scratch.iterdir())
    assert Path(destination.readlink()) == Path('candidate-data')
    assert original.read_text() == 'sealed IR'
    assert original.stat().st_ino == alias.stat().st_ino


def test_server_log_outlives_staged_pool_publication(tmp_path, monkeypatch):
    from _support import PACKAGE_NAME
    workers = importlib.import_module(PACKAGE_NAME + '.candidates')
    scratch = tmp_path/'scratch'
    scratch.mkdir()
    monkeypatch.setenv('HCU_LAYOUT_WORK_DIR', str(scratch))
    destination = tmp_path/'candidates'
    with CandidateWorkspace(destination, enabled=True) as workspace:
        with workers.CandidateWorkers(1e12, destination/'workers', workspace=workspace) as pool:
            server = pool.server_directory/'server-0'
            server.mkdir(parents=True)
            log = server/'server.log'
            with log.open('w') as stream:
                workspace.publish()
                stream.write('after publication')
            assert log.read_text() == 'after publication'
    assert not any(scratch.iterdir())
