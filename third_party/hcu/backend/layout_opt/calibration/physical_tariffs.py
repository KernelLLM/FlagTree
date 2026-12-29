"""Independent gfx936 Wave64 prices used only on verified ordinary TTGIR."""

from functools import cache
from hashlib import sha256
import json

from ..core.resources import price_path

# Calibration evidence: fp16/MMAC-KEY.json
# SHA256 d04b1b939d30cf290c1e4daaf0402e3df5b211d218f82b89f1a489b6d158cf14.
# Exact v_mmac_f32_16x16x16_f16, grid 32, W1, 64 iterations, 3 seeds.
# Units are ns per Wave64 instruction on one occupied SIMD. Four-SIMD
# aggregate endpoints are deliberately excluded from dependent latency.
FP16_MM_ACCUMULATE = (5.3125, 5.357142857142857)


# Calibration evidence: f32/MMAC-KEY.json
# SHA256 642f8e16af3d1a450ff70277ce40f43b13ff43d210c8fe50bfea61e6ee074c27.
# Exact v_mmac_16x16x8_f32 builtin with control subtraction on HCU6.
# 1, 2, 4 and 8 independent accumulators, including compiler hazard NOPs.
FP32_MM_ACCUMULATE = (21.339285714285715, 29.330357142857142, 29.330357142857142)


# Independent gfx936 Wave64 HCU microbenchmark, archive i8cards2.tgz
# SHA256 4b23dec7cf2d0da1f83cbdbb02240636280da7b5eb2c17731fe8bfd5357b82df.
# v_mmac_i32_16x16x32_i8 only. Grid 32, W1, 2 cards x 3 input seeds.
# Ns per instruction after subtracting a matched zero-op control and
# taking the 64-to-256 iteration slope. Median of per-card/seed medians:
# pooled chains 4 and 8 for throughput and one chain for dependence.
INT8_MM_ACCUMULATE = (5.426428970133463, 5.429124434570312, 5.429124434570312)


def matrix_tariffs(profile):
    bf16 = profile["matrix_ns"]
    return {"bf16_f32_16x16x16": (bf16, bf16, bf16),
            "f16_f32_16x16x16": (*FP16_MM_ACCUMULATE, FP16_MM_ACCUMULATE[1]),
            "f32_f32_16x16x8": FP32_MM_ACCUMULATE,
            "i8_i32_16x16x32": INT8_MM_ACCUMULATE}


# Calibration evidence: scratch-noglc-proof.tgz
# SHA256 d046ec7e8c98623602c8664fb67fa58eebc29419979161a90716d8ffdb11e405.
# Independent fixed-offset Wave64 buffer_{store,load}_dword off, no GLC.
# Use the qualified W1/grid80 store and W1/grid1 reload windows.
# The W1/grid80 reload window did not satisfy its same-code control.
# Use the measured units as one-wave endpoints, not HCU kernel predictions.
PRIVATE_SCRATCH = {
    "issue": {"store": 195.6770833333, "reload": 2.6041666667},
    "dependent": {"store": 205.3125, "reload": 93.75},
}

# Calibration evidence: lds-proof.tgz
# SHA256 cd31fddcb5c8cd0abbdf9db8d41295aa70690a5f80a66e817ab0384fb8fd9ead.
# ds_write_b16 verified with distinct 4B words, 16 rounds per full wave.
# W4 endpoint is the maximum concurrent wave window for one CTA.
LDS_WRITE_B16_16_ROUNDS = {
    "single_wave": ((5.416666666666667, 32.5), (5.833333333333333, 40.0)),
    "four_wave_window_upper": (38.66666666666667, 65.0),
}


@cache
def accepted_lds_write_4byte(rounds, width, partitions, endpoint):
    if partitions != 4 or (rounds, width) not in {(16, 4), (32, 8)}:
        return None
    payload = price_path("accepted-matrix-lds.json").read_bytes()
    if sha256(payload).hexdigest() != "e34d2f6381164ed405da57e3eddc8502b9a4951ce09efe77c695529a0b7fdbda":
        raise ValueError("independent high-conflict LDS receipt changed")
    rows = json.loads(payload)["conservative" if endpoint else "nominal"]
    entry, = (row for row in rows if row["direction"] == "write" and
              row["lane_bytes"] == 4 and row["bank_rounds"] == rounds)
    return entry


# Calibration evidence: LDS4 W8/P4 calibration receipt
# 90748e4fd83f93b0d79749f45a324fa052965e5af890d879d92adfa64716f93f
# Native four-byte store, Wave64, W8/P4 availability, 32 full-wave rounds,
# two packets per physical wave. Endpoints are total CTA issue/drain.
LDS_WRITE_B32_W8_TWO_PACKETS = ((35.0, 370.0), (37.5, 373.75))


# Calibration evidence: lds-w8-exact-proof.tgz
# SHA256 014ce25fabbf7a8facc728ee5ef05603093378a8c2b44bcaf0d3de195e259875.
# Two-bank W8 packed half-word geometry; each pair of lanes writes
# complementary halves of the same word. Include tested grid1/grid80
# endpoints for the exact packet group, with one resident CTA.
LDS_WRITE_B16_W8_GROUP = {
    8: ((485.0, 707.5), (493.75, 710.0)),
    32: ((2536.25, 2752.5), (2542.5, 2762.5)),
}


def lds_bases_match(packet, registers, lanes, waves):
    if packet.get("dynamic_padding_address"):
        return False
    bases = {row["dimension"]: row["bases"] for row in packet.get("relative_mapping", ())}
    return (bases.get("register") == [[x] for x in registers]
            and bases.get("lane") == [[x] for x in lanes]
            and bases.get("warp") == [[x] for x in waves])


def _lds8_price_bytes():
    try:
        return price_path("gfx936_lds8_bursts.json").read_bytes()
    except OSError:
        return None


def lds8_price_cache_identity():
    data = _lds8_price_bytes()
    digest = sha256(data).hexdigest() if data is not None else "missing"
    return "lds8-burst-v1-" + digest


@cache
def _lds8_burst_tariffs(data):
    if data is None or sha256(data).hexdigest() != "e1d4692e80e5c5e32cc31ab638fd64a343878a5d6c08aa0078e4568b76dc3b94":
        return ()
    return json.loads(data)["burst_tariffs"]


def measured_lds8_burst(packet, profile, issue_partitions, packets, rounds):
    """Drain scenarios for one full CTA burst of verified explicit LDS."""
    waves = packet["physical_waves"]
    if (profile.get("target") != "gfx936" or profile.get("arch") != "gfx936" or
            profile["caps"]["wave_size"] != 64 or packet["vector_bits"] != 64 or
            packet.get("transport_kind") != "explicit-local" or
            profile.get("normal_resident_ctas_in_price") != 1 or profile.get("normal_width") != waves or
            issue_partitions != 4 or waves not in (4, 8) or packet.get("dynamic_padding_address")):
        return None
    for row in _lds8_burst_tariffs(_lds8_price_bytes()):
        if (row["read"] == packet["read"] and row["waves"] == waves and row["packets_per_wave"] == packets and
                row["bank_rounds"] == rounds and lds_bases_match(
                    packet, *(row["bases"][name] for name in ("register", "lane", "warp")))):
            return row["net_drain_ns"]
    return None
