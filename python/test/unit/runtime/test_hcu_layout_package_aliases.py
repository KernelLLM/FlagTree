"""Each historical layout import is an alias of one installed implementation."""

import ast
import importlib
from pathlib import Path
import subprocess
import sys

import pytest

from triton.backends import hcu


MOVED = {
    "layout_analytic": "layout_opt.backend.search",
    "layout_cast_placement": "layout_opt.transforms.cast_placement",
    "layout_cfg_resource_cost": "layout_opt.models.control.cfg_resource_cost",
    "layout_collective_fallback": "layout_opt.policy.collective_fallback",
    "layout_control_pairing": "layout_opt.analysis.control_pairing",
    "layout_default_source_cost": "layout_opt.models.control.default_source_cost",
    "layout_dual_paged_geometry": "layout_opt.models.memory.dual_paged_geometry",
    "layout_dual_paged_price_data": "layout_opt.calibration.dual_paged_price_data",
    "layout_dual_recurrence_geometry": "layout_opt.models.memory.dual_recurrence_geometry",
    "layout_dual_recurrence_price_data": "layout_opt.calibration.dual_recurrence_price_data",
    "layout_dynamic_work": "layout_opt.analysis.dynamic_work",
    "layout_exchange_cost": "layout_opt.models.exchange.exchange_cost",
    "layout_gather_cost": "layout_opt.models.memory.gather_cost",
    "layout_grouped_read_geometry": "layout_opt.models.memory.grouped_read_geometry",
    "layout_grouped_read_price_data": "layout_opt.calibration.grouped_read_price_data",
    "layout_heavy_load_order": "layout_opt.analysis.heavy_load_order",
    "layout_issue_envelope": "layout_opt.scheduling.issue_envelope",
    "layout_lds_versions": "layout_opt.models.exchange.lds_versions",
    "layout_linked_matrix_price_data": "layout_opt.calibration.linked_matrix_price_data",
    "layout_local_reduction": "layout_opt.models.exchange.local_reduction",
    "layout_loop_exchange": "layout_opt.models.exchange.loop_exchange",
    "layout_matrix_axis_cost": "layout_opt.models.matrix.axis_cost",
    "layout_matrix_conversion": "layout_opt.models.matrix.conversion",
    "layout_matrix_cost": "layout_opt.models.matrix.cost",
    "layout_mmac_fallback": "layout_opt.models.matrix.mmac_fallback",
    "layout_mmac_issue_supply": "layout_opt.models.matrix.mmac_issue_supply",
    "layout_mmac_ranking": "layout_opt.models.matrix.mmac_ranking",
    "layout_nominal_scan": "layout_opt.calibration.nominal_scan",
    "layout_nonmatrix_width": "layout_opt.policy.nonmatrix_width",
    "layout_normal_physical_tariffs": "layout_opt.calibration.physical_tariffs",
    "layout_normal_scan_cost": "layout_opt.models.exchange.scan_cost",
    "layout_normal_scan_order": "layout_opt.models.exchange.scan_order",
    "layout_normal_segment_bounds": "layout_opt.analysis.segment_bounds",
    "layout_normal_spill_cost": "layout_opt.models.spill_cost",
    "layout_normal_sync": "layout_opt.models.exchange.sync",
    "layout_num_warps": "layout_opt.config.width_domain",
    "layout_operand_cost": "layout_opt.models.memory.operand_cost",
    "layout_paired_operand_service": "layout_opt.calibration.paired_operand_service",
    "layout_path_cost_breakdown": "layout_opt.diagnostics.path_cost_breakdown",
    "layout_prebroadcast": "layout_opt.transforms.prebroadcast",
    "layout_r17_mechanisms": "layout_opt.models.r17_mechanisms",
    "layout_register_reduction": "layout_opt.models.exchange.register_reduction",
    "layout_replicated_reads": "layout_opt.models.memory.replicated_reads",
    "layout_row_cost": "layout_opt.models.memory.row_cost",
    "layout_row_overlap": "layout_opt.scheduling.row_overlap",
    "layout_scoped_estimate": "layout_opt.models.control.scoped_estimate",
    "layout_sector_geometry": "layout_opt.analysis.sector_geometry",
    "layout_sector_search": "layout_opt.policy.sector_search",
    "layout_sector_services": "layout_opt.calibration.sector_services",
    "layout_shared_loop_cost": "layout_opt.models.control.shared_loop_cost",
    "layout_shared_operand": "layout_opt.models.exchange.shared_operand",
    "layout_shared_windows": "layout_opt.scheduling.shared_windows",
    "layout_source_visits": "layout_opt.analysis.source_visits",
    "layout_transport_estimate": "layout_opt.models.exchange.transport_estimate",
    "layout_unified_scoring": "layout_opt.scheduling.evaluator",
    "layout_wave_dependency": "layout_opt.scheduling.wave_dependency",
    "layout_wave_locality": "layout_opt.policy.lane_locality",
    "layout_wave_pair": "layout_opt.policy.resident_wave_pair",
    "layout_wave_risk": "layout_opt.policy.risk",
    "layout_wave_supply": "layout_opt.scheduling.issue_supply",
    "layout_wave_visits": "layout_opt.analysis.wave_visits",
    "layout_wave_width_preselection": "layout_opt.policy.width_preselection",
    "layout_width_cost": "layout_opt.policy.width_cost",
}


@pytest.mark.parametrize("old,target", list(MOVED.items()))
def test_module_alias_and_import_identity(old, target):
    legacy = importlib.import_module("." + old, hcu.__name__)
    impl = importlib.import_module("." + target, hcu.__name__)
    assert legacy is impl
    assert str(impl.__name__) == hcu.__name__ + "." + target
    assert "layout_opt" in Path(impl.__file__).parts


def test_internal_modules_do_not_import_historical_wrappers():
    package = Path(hcu.__file__).parent / "layout_opt"
    assert package.is_dir()
    for py in package.rglob("*.py"):
        for n in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            if isinstance(n, ast.ImportFrom):
                assert n.module not in MOVED, (py, n.module)
                if n.module is None:
                    assert all(m.name not in MOVED for m in n.names), py


def test_dependency_freeze_still_works_without_importing_a_backend():
    src = Path(hcu.__file__).parent
    command = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import layout_wave_dependency as dep, layout_wave_pair as pair; "
        "assert dep.WaveProgram is pair.WaveProgram; assert 'triton' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-I", "-c", command, str(src)], check=True)
