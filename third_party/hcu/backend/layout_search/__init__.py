"""Internal HCU whole-operator layout tuning."""


def _require_enabled():
    from triton import knobs

    if not knobs._HCU_LAYOUT_SEARCH_ENABLED:
        raise RuntimeError("HCU layout search is disabled; set TRITON_HCU_LAYOUT_SEARCH=1 before starting Python.")
