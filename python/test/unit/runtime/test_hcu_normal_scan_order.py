from importlib import import_module
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace


def load_orderer(monkeypatch):
    here = Path(__file__).resolve()
    backend = next(parent / "third_party/hcu/backend" for parent in here.parents
                   if (parent / "third_party/hcu/backend/layout_normal_scan_order.py").exists())
    name = "hcu_normal_scan_order_test"
    package = ModuleType(name)
    package.__path__ = [str(backend)]
    monkeypatch.setitem(sys.modules, name, package)
    return import_module(f"{name}.layout_normal_scan_order")


def test_report_requires_complete_prices_within_each_width(monkeypatch):
    model = load_orderer(monkeypatch)
    admitted = [dict(num_warps=w, trial=t) for w, t in ((4, 1), (2, 1), (4, 2), (2, 2))]
    work = {(4, 1): 40, (4, 2): 40, (2, 1): 40, (2, 2): 30}
    monkeypatch.setattr(model, "_scan_work", lambda physical, *args: work[tuple(physical)])
    native = SimpleNamespace(projected_structural_service=lambda *args: json.dumps(args[0]))

    def load(row):
        return row["num_warps"], row["trial"]

    evidence = model.normal_scan_scores(admitted, load, native, "", '{"hardware_profile":{}}', [196, 1, 1])
    assert [row["trial"] for row in evidence[2]] == [2, 1]
    assert [row["trial"] for row in evidence[4]] == [1, 2]

    work[(2, 2)] = None
    evidence = model.normal_scan_scores(admitted, load, native, "", '{"hardware_profile":{}}', [196, 1, 1])
    assert 2 not in evidence


def test_corrected_store_bytes_do_not_change_the_ordinary_score(monkeypatch):
    model = load_orderer(monkeypatch)
    receipt = dict(available=True, service_demand_ns=50,
                   per_cta={"global_payload_bytes": 400},
                   normal_scan_projection=dict(disjoint_stores=2, disjoint_global_bytes_per_cta=300,
                                               integer_scan_services=["scan"]))

    def price(corrected, grid, hardware):
        assert corrected["per_cta"]["global_payload_bytes"] == 100
        assert corrected["integer_scan_services"] == ["scan"]
        return dict(service_demand_ns=42, nominal_scan_service={"scans": ["scan"]})

    monkeypatch.setattr(model, "adjust_opaque_scan", price)
    assert model._scan_work(receipt, [196, 1, 1], {}) == 42
    assert receipt["per_cta"]["global_payload_bytes"] == 400
    assert receipt["service_demand_ns"] == 50
