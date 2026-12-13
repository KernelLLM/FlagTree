from pathlib import Path
import importlib

import pytest

from _support import PACKAGE_NAME, load_package

load_package()
CandidateWorkspace = importlib.import_module(PACKAGE_NAME + '.candidate_workspace').CandidateWorkspace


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
