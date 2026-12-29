"""Identify the external executable used by the unified TTGIR worker."""

from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import stat
from time import time_ns


# Some filesystems give several successive writes the same ctime. Do not
# memoize a just-installed executable until its metadata has settled.
_STABLE_FILE_AGE_NS = 1_000_000_000


@lru_cache(maxsize=1)
def packaged_probe():
    from triton._C import libtriton

    return Path(libtriton.__file__).with_name("triton-layout-wave-probe")


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _content(path, identity):
    if not stat.S_ISREG(identity[2]) or not os.access(path, os.X_OK):
        return "not-executable"
    try:
        with path.open("rb") as handle:
            if _identity(os.fstat(handle.fileno())) != identity:
                return None
            digest = sha256()
            for data in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(data)
            if _identity(os.fstat(handle.fileno())) == identity:
                return digest.hexdigest()
    except FileNotFoundError:
        return None
    except OSError:
        # Executable-only installations may allow launch but deny the open.
        # Use inode/ctime identity to invalidate them on file changes.
        return "unreadable-" + sha256(repr(identity).encode()).hexdigest()
    return None


_cached_content = lru_cache(maxsize=8)(_content)


def probe_cache_identity(path):
    for _ in range(2):
        try:
            identity = _identity(path.stat())
        except FileNotFoundError:
            return "wave-probe-v1-missing"
        except OSError:
            return "wave-probe-v1-inaccessible"
        fingerprint = (_cached_content(path, identity) if time_ns() - identity[-1] > _STABLE_FILE_AGE_NS
                       else _content(path, identity))
        if fingerprint is not None:
            return "wave-probe-v1-" + fingerprint
    # A file changing during both reads has no stable cache identity.
    return "wave-probe-v1-changing-" + os.urandom(16).hex()
