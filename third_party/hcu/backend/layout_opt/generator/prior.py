from decimal import Decimal

def conversion_price(row):
    """Use the conversion priors from the fixed-warp native replay."""
    get = lambda key: Decimal(str(row[key]))
    route = row["route"]
    if route == "register-only":
        return 0
    registers = get("src_unique_elems_per_thread") + get("dst_unique_elems_per_thread")
    if route == "warp-shuffle":
        cost = 20 * max(1, get("mixed_transpositions") + int(row["lane_permutation"]))
        cost *= max(1, get("packed_register_words") / 16)
        return float(cost + (Decimal("0.1") * registers if row["bitwidth"] < 32 else 0))
    if route == "lds":
        return float(80 * get("swizzled_repetitions") + Decimal("0.5") *
                     get("padded_vector_ops_proxy") + Decimal("0.1") * registers)
    raise ValueError(f"no local prior for {route}")
