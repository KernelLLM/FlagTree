"""Stage candidate generation on private storage and publish sealed evidence."""

import errno
import os
from pathlib import Path
import shutil
import tempfile
import time


def storage_full(error):
    return isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT)


class CandidateWorkspace:
    # Leave room for a discovery reply or a batch of materializations.
    # The filesystem (e.g. a size-limited tmpfs) owns the actual capacity.
    reserve_bytes = 128 * 1024**2
    reserve_inodes = 1024

    def __init__(self, directory, *, enabled):
        self.directory = directory
        self.enabled = enabled
        self.scratch = None
        self.mode = 'output-directory'
        self.publish_seconds = 0.0

    @property
    def staged(self):
        return self.scratch is not None

    def __enter__(self):
        if not self.enabled:
            return self
        configured = os.environ.get('HCU_LAYOUT_WORK_DIR')
        root = Path(configured or tempfile.gettempdir()).resolve()
        try:
            if not configured and root.stat().st_dev == self.directory.parent.stat().st_dev:
                return self
            if not self._has_headroom(root):
                return self
            scratch = tempfile.TemporaryDirectory(prefix='hcu-candidate-pool-', dir=root)
        except OSError:
            return self
        try:
            self.directory.symlink_to(scratch.name, target_is_directory=True)
        except OSError:
            scratch.cleanup()
            raise
        self.scratch = scratch
        self.mode = 'private-workspace'
        return self

    def _has_headroom(self, path):
        space = os.statvfs(path)
        return (space.f_bavail * space.f_frsize >= self.reserve_bytes and
                (space.f_files == 0 or space.f_favail >= self.reserve_inodes))

    def check_capacity(self):
        if self.staged and not self._has_headroom(self.scratch.name):
            self.publish()
            self.mode = 'private-workspace-spilled'

    def publish(self):
        if not self.staged:
            return
        begin = time.monotonic()
        parent = self.directory.parent
        # Keep the logical candidate path valid across the switch, including
        # paths that are already sealed into hashed verification proofs.
        with tempfile.TemporaryDirectory(prefix='.candidate-publication-', dir=parent) as staging:
            staging = Path(staging)
            links = {}

            def copy_file(source, target):
                stat = os.stat(source, follow_symlinks=False)
                if stat.st_nlink == 1:
                    shutil.copy2(source, target)
                    return
                key = stat.st_dev, stat.st_ino
                if key in links:
                    os.link(links[key], target)
                else:
                    shutil.copy2(source, target)
                    links[key] = target

            staged_pool = staging / 'pool'
            shutil.copytree(self.scratch.name, staged_pool, symlinks=True, copy_function=copy_file)
            published = parent / 'candidate-data'
            pointer = staging / 'candidates'
            pointer.symlink_to(published.name, target_is_directory=True)
            staged_pool.rename(published)
            try:
                pointer.replace(self.directory)
            except OSError:
                published.rename(staged_pool)
                raise
        scratch, self.scratch = self.scratch, None
        scratch.cleanup()
        self.publish_seconds += time.monotonic() - begin

    def __exit__(self, *args):
        if self.staged:
            self.directory.unlink()
            self.scratch.cleanup()
