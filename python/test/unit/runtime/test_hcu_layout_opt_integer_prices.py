"""Wave64 accounting and conservative fallback boundaries for signed integers."""
import json
import math

from triton.backends.hcu.layout_opt.core.profiles import bundled_layout_price


def test_uniform_wave_prices():
    prices = json.loads(bundled_layout_price("nominal.json"))["semantic_services"]
    fixed = [v for v in prices.values() if "64 per uniform wave" in v["source"]]
    assert len(fixed) == 8
    assert all(v["status"] == "measured" for v in fixed)
    key = "arith.divsi|scalar:i32,scalar:i32->scalar:i32|divisor=scalar_pow2_"
    div = prices[key + "128"]
    assert math.isclose(div["rate_elements_per_ns_cu"], 64 * 0.3074785066820361)
    assert math.isclose(div["latency_ns"], 11.333270973946002)
    assert div["pipeline"] == prices[key + "512"]["pipeline"] == "scalar_alu"
    assert not any(v["pipeline"] == "salu" for v in prices.values())


def test_signed_literal_price_families():
    prices = json.loads(bundled_layout_price("nominal.json"))["semantic_services"]
    for shape in ("scalar", "tensor"):
        for bits in (32, 64):
            t = f"{shape}:i{bits}"
            for op in ("divsi", "remsi", "divrem"):
                results = f"{t},{t}" if op == "divrem" else t
                key = f"arith.{op}|{t},{t}->{results}"
                assert key not in prices
                for family in ("positive_pow2", "positive_constant"):
                    price = prices[key + "|divisor=" + family]
                    assert price["status"] == "assumption"
                    assert price["rate_elements_per_ns_cu"] > 0 and price["latency_ns"] > 0
                    vector = shape == "tensor" or (bits == 64 and family == "positive_constant")
                    assert price["pipeline"] == ("valu" if vector else "scalar_alu")
    assert prices["arith.cmpi|scalar:i64,scalar:i64->scalar:i1"]["status"] == "assumption"
