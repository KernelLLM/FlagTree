"""Support standalone benchmark imports without adding their directory to production imports."""

from importlib import import_module
from pathlib import Path
import sys


def standalone(name):
    # A legacy benchmark can import a generator file by basename without Triton.
    # Only the initial package import needs a search path. Its imports are relative.
    if "triton.backends.hcu.layout_opt" in sys.modules:
        return import_module("triton.backends.hcu.layout_opt.generator." + name)
    backend = str(Path(__file__).resolve().parents[1])
    sys.path.insert(0, backend)
    try:
        return import_module("layout_opt.generator." + name)
    finally:
        sys.path.remove(backend)
