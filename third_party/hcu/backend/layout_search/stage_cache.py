"""Strong content-addressed CPU compiler stages, shared across immutable runs.

This is a trusted local artifact cache, not an authentication mechanism. Entries
are single-writer, atomically published and fully rehashed on each acquisition.
No candidate identity, numerical policy, or runtime measurement lives here.
"""
from __future__ import annotations
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time
from .contracts import ContractError

SCHEMA = 'hcu-layout-stage-cache.layout-static.v13'


def sha(data): return hashlib.sha256(data).hexdigest()


def token(path):
    path = Path(path)
    if path.is_symlink(): raise ContractError('Symlink compiler evidence is not accepted: ' + str(path))
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def read_stable(path):
    path = Path(path)
    before = token(path)
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(fd, 'rb') as stream:
        st = os.fstat(stream.fileno())
        if before != (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns):
            raise ContractError('Compiler evidence changed before reading')
        value = stream.read()
    if token(path) != before: raise ContractError('Compiler evidence changed while reading')
    return value


class StageCache:
    def __init__(self, root=None):
        if root is None:
            root = os.environ.get('HCU_LAYOUT_CACHE_DIR')
            if root is None:
                root = Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache'))) / 'flagtree/hcu-layout-v13'
        self.root = None if str(root).lower() in ('off', 'none', 'disabled') else Path(root).expanduser().absolute()
        self.events = []

    @staticmethod
    def key(stage, inputs):
        # Compilation inputs are already compiler JSON; normalize tuple/list
        # metadata the same way the artifact protocol serializes them.
        return sha(json.dumps([SCHEMA, stage, inputs], sort_keys=True, separators=(',', ':'),
                              allow_nan=False).encode())

    def _entry(self, stage, key):
        if not stage.replace('-', '').isalnum() or len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
            raise ContractError('Invalid compiler cache key')
        parent = self.root / stage
        parent.mkdir(parents=True, exist_ok=True)
        if parent.is_symlink() or self.root.is_symlink(): raise ContractError('Symlink compiler cache root')
        return parent / key

    def _read(self, entry, stage, key):
        if entry.is_symlink(): raise ContractError('Symlink compiler cache entry')
        record = json.loads(read_stable(entry / 'manifest.json'))
        if record.get('schema') != SCHEMA or record.get('key') != key or record.get('stage') != stage:
            raise ContractError('Foreign compiler cache manifest')
        files = record.get('files')
        if not isinstance(files, dict) or not files: raise ContractError('Empty compiler cache entry')
        payload = {}
        for name, digest in files.items():
            if Path(name).name != name or name in ('.', '..', 'manifest.json'):
                raise ContractError('Unsafe compiler cache payload')
            data = read_stable(entry / name)
            if sha(data) != digest: raise ContractError('Compiler cache payload changed: ' + name)
            payload[name] = data
        return payload

    @staticmethod
    def _published(entry):
        try:
            mode = entry.lstat().st_mode
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(mode):
            raise ContractError('Symlink compiler cache entry')
        if not stat.S_ISDIR(mode):
            raise ContractError('Compiler cache entry must be a directory')
        return True

    def peek(self, stage, inputs):
        """Acquire an already sealed entry, never manufacture a cache miss."""
        if self.root is None: return None
        key = self.key(stage, inputs); entry = self._entry(stage, key)
        return self._read(entry, stage, key) if self._published(entry) else None

    def _publish(self, entry, stage, key, value):
        if not isinstance(value, dict) or not value:
            raise ContractError('Empty compiler cache computation')
        temporary = Path(tempfile.mkdtemp(prefix=key + '.tmp-', dir=entry.parent))
        try:
            for name, data in value.items():
                if Path(name).name != name or name in ('.', '..', 'manifest.json') or not isinstance(data, bytes):
                    raise ContractError('Invalid compiler cache output')
                (temporary / name).write_bytes(data)
            record = {'schema': SCHEMA, 'key': key, 'stage': stage,
                      'files': {name: sha(data) for name, data in value.items()}}
            (temporary / 'manifest.json').write_text(json.dumps(record, sort_keys=True))
            temporary.rename(entry)
        finally:
            if temporary.exists(): shutil.rmtree(temporary)

    def resolve(self, stage, inputs, compute):
        start = time.monotonic(); key = self.key(stage, inputs)
        if self.root is None:
            value = compute()
            self.events.append({'stage': stage, 'key': key, 'hit': False, 'enabled': False,
                                'seconds': time.monotonic() - start,'compute_seconds':time.monotonic()-start,
                                'lookup_seconds':0,'publish_seconds':0,'lock_wait_seconds':0})
            return value, False
        entry = self._entry(stage, key)
        lookup_seconds = compute_seconds = publish_seconds = lock_wait_seconds = 0
        hit = self._published(entry)
        if not hit:
            lock_path = entry.with_suffix('.lock')
            wait_begin = time.monotonic()
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
            with os.fdopen(fd, 'a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                lock_wait_seconds = time.monotonic() - wait_begin
                hit = self._published(entry)
                if not hit:
                    compute_begin = time.monotonic()
                    value = compute()
                    publish_begin = time.monotonic()
                    compute_seconds = publish_begin - compute_begin
                    self._publish(entry, stage, key, value)
                    publish_seconds = time.monotonic() - publish_begin
        if hit:
            # Published entries never change. Even readers that waited for a
            # competing publisher rehash the payload outside the writer lock.
            lookup_begin = time.monotonic()
            value = self._read(entry, stage, key)
            lookup_seconds = time.monotonic() - lookup_begin
        self.events.append({'stage': stage, 'key': key, 'hit': hit, 'enabled': True,
                            'seconds': time.monotonic() - start,'lookup_seconds':lookup_seconds,
                            'compute_seconds':compute_seconds,'publish_seconds':publish_seconds,
                            'lock_wait_seconds':lock_wait_seconds})
        return value, hit
