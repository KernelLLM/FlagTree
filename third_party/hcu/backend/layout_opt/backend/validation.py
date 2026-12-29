"""Check TTGIR, descriptor ABI and backend stages before publication."""

from hashlib import sha256

from ..core.identity import ordinary_event_identity, same_scored_layout


def validate_backend(module, metadata, options, *, native, lower, make_hsaco,
                     normal_sha=None, binding=None, projection=None):
    """Return reusable stages only after the selected HSACO has been produced."""
    if not module.verify() or module.get_int_attr("ttg.num-warps") != options.num_warps:
        raise ValueError("ordinary TTGIR suffix rejected selected warp layout")
    if normal_sha is not None and sha256(module.str_nodebug().encode()).hexdigest() != normal_sha:
        raise ValueError("normal TTGIR differs from the frozen selection projection")
    if binding is not None:
        observed = ordinary_event_identity(module, metadata.get("tensordesc_meta"))
        if any(binding.get(key) != value for key, value in observed.items()):
            raise ValueError("normal TTGIR or descriptor ABI differs from the frozen candidate")
    if projection is not None and not same_scored_layout(native, projection, module):
        raise ValueError("normal-suffix-changes-scored-ir")
    llir, asm = lower(module, options, metadata)
    binary = make_hsaco(asm, metadata, options)
    return dict(llir=(module, llir), amdgcn=(llir, asm), hsaco=(asm, binary))
