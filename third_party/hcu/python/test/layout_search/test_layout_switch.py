"""The opt-in is fixed before import and does not require model/device access."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


HCU_ROOT = Path(__file__).resolve().parents[3]
SWITCH = "TRITON_HCU_LAYOUT_SEARCH"
DISABLED = "HCU layout search is disabled; set TRITON_HCU_LAYOUT_SEARCH=1 before starting Python."


def run_python(*args, switch=None):
    env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    env.pop(SWITCH, None)
    if switch is not None:
        env[SWITCH] = switch
    return subprocess.run([sys.executable, "-B", *args], env=env, capture_output=True, text=True, timeout=25)


@pytest.mark.parametrize("switch", (None, "0", "true"))
def test_disabled_without_importing_implementation(tmp_path, switch):
    program = f"""
import importlib.abc
import os
from pathlib import Path
import sys

class RejectLayoutImplementation(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if (fullname.startswith(('triton.backends.hcu.layout_search.', 'cost_model_ttgir'))
                or fullname == 'triton.runtime._layout_region'):
            raise AssertionError('Unexpected import: ' + fullname)

sys.meta_path.insert(0, RejectLayoutImplementation())
from triton.backends.hcu import layout_search
os.environ[{SWITCH!r}] = '1'  # Changing the environment after import is not a switch.

def operator():
    raise AssertionError('The operator must not run')

directory = Path(sys.argv[1])
for entry, args in ((layout_search.prepare_operator, (operator, {{}}, directory)),
                    (layout_search.save_prepared_operator, (None,)),
                    (layout_search.load_prepared_operator, (operator, {{}}, directory)),
                    (layout_search.load_prepared_operator_isolated, (operator, {{}}, directory)),
                    (layout_search.generate_layout_candidates, (None, None, directory))):
    try:
        entry(*args)
    except RuntimeError as e:
        assert str(e) == {DISABLED!r}, str(e)
    else:
        raise AssertionError('Expected disabled entry: ' + entry.__name__)
assert not directory.exists()
"""
    result = run_python("-c", program, str(tmp_path / "disabled"), switch=switch)
    assert result.returncode == 0, result.stderr


def test_enabled_is_sticky_and_import_is_lazy():
    program = f"""
import os
import sys
from triton.backends.hcu import layout_search
os.environ[{SWITCH!r}] = '0'
layout_search._require_enabled()
assert not any(n.startswith(('triton.backends.hcu.layout_search.', 'cost_model_ttgir')) for n in sys.modules)
"""
    result = run_python("-c", program, switch="1")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("tool,args", (
    ("prepare_operator.py", ("--input", "not-present.json")),
    ("collect_layout_candidates.py", ("--input", "not-present.json")),
    ("evaluate_operator.py", ("--fixture", "not-present.py", "--case", "unused")),
))
def test_disabled_cli_has_no_side_effects(tmp_path, tool, args):
    script = HCU_ROOT / "tools" / "layout_search" / tool
    result = run_python(str(script), *args, "--output", str(tmp_path / "disabled"), switch="0")
    assert result.returncode != 0
    assert DISABLED in result.stderr
    assert not list(tmp_path.iterdir())
