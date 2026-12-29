"""The installed HCU package must work without the benchmark directory on sys.path."""

from importlib import import_module
from pathlib import Path
import ast
import subprocess
import sys

import pytest

from triton.backends.hcu import layout_wave_pipeline
from triton.backends.hcu.layout_opt import pipeline
from triton.backends.hcu.layout_opt.backend import probe
from triton.backends.hcu.layout_opt.core import resources
from triton.backends.hcu.layout_opt.generator import live_widths


ROOT = Path(pipeline.__file__).parent
GENERATOR = ROOT / "generator"


def test_package_local_generator_dependencies():
    names = {f.stem for f in GENERATOR.glob("*.py")} | {"wave_policy", "wave_local"}
    for f in GENERATOR.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.ImportFrom) and not node.level:
                assert node.module.split(".")[0] not in names, f
            elif isinstance(node, ast.Import):
                assert not any(alias.name.split(".")[0] in names for alias in node.names), f
    assert live_widths.freeze_width.__module__.endswith("layout_opt.generator.budgeted_search")


@pytest.mark.parametrize("path", sorted(p for p in GENERATOR.glob("*.py") if p.stem != "__init__"),
                         ids=lambda p: p.stem)
def test_legacy_generator_alias(path):
    old = {"settings": "wave_policy", "local_reduction": "wave_local"}.get(path.stem, path.stem)
    assert import_module("triton.backends.hcu.wave_generator." + old) is import_module(
        "triton.backends.hcu.layout_opt.generator." + path.stem)


def test_replay_and_native_paths():
    assert layout_wave_pipeline.compile_wave is pipeline.compile_wave
    assert Path(layout_wave_pipeline.__file__).parent == ROOT.parent
    assert import_module("triton.backends.hcu.layout_wave_probe") is probe
    for key in ("evidence", "shadow"):
        assert import_module("triton.backends.hcu.layout_wave_" + key) is import_module(
            "triton.backends.hcu.layout_opt.diagnostics." + key)
    for name in ("PRICE.json", "PROFILE.json", "nominal.json", "gfx936_lds8_bursts.json"):
        assert resources.price_path(name).stat().st_size > 0


@pytest.mark.parametrize("worker", [ROOT / "live_widths.py", ROOT.parent / "wave_generator/live_widths.py"])
def test_width_worker_outside_checkout(worker, tmp_path):
    result = subprocess.run([sys.executable, "-E", "-s", str(worker), "--help"], cwd=tmp_path,
                            check=True, capture_output=True, text=True)
    assert "--wave-budget" in result.stdout
