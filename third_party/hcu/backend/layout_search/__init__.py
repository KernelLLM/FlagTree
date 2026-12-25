"""Internal HCU whole-operator layout tuning."""


def _require_enabled():
    from triton import knobs

    if not knobs.enable_layout_tuning:
        raise RuntimeError("HCU layout search is disabled; set TRITON_HCU_ENABLE_LAYOUT_TUNING=1 before starting Python.")
