"""Factor full-tile experiments using verified control layouts.

These are search decisions. They confer neither physical equivalence nor
permission to run a candidate without validation.
"""

from collections import defaultdict

from .cta_partition import GROUPS
from .trial_frontier import OBJECTIVES, VGPR_WORDS_PER_CU


def _uniform_control(edit):
    """Common contiguous ownership, with no payload or survivor exchange."""
    g = edit.geometry
    payload = edit.payload
    if (
        not edit.baseline
        or edit.scheduled
        or g.matrices
        or g.protocols
        or g.reductions
        or edit.transfer_bits
        or not payload
        or len(payload) != len(g.memory)
    ):
        return False
    if {b.site.role for b in payload} != {'load-value', 'store-value'}:
        return False
    if len({(b.site.shape, b.site.axis, b.encoding) for b in payload}) != 1:
        return False
    return all(
        b.replicas == 1
        and b.site.contiguous > 1
        and b.grain <= b.site.vector
        and b.packet_span >= min(b.site.contiguous, edit.wave_size)
        for b in payload
    )


def _adds_exchange(control, edit):
    # A wider useful packet or lane span can justify moving the data.
    # With a fully covered control, doubling both the width and the number
    # of copies does not reduce the number of memory issues per useful tile.
    if (
        edit.direct
        or edit.transfer_bits < min(b.site.size * b.site.bits for b in control.payload)
        or len(control.payload) != len(edit.payload)
    ):
        return False
    for before, after in zip(control.payload, edit.payload):
        if (
            before.site != after.site
            or after.replicas is None
            or not after.packet_span
            or min(after.grain, after.site.vector) > before.grain * after.replicas
            or after.packet_span > before.packet_span * after.replicas
        ):
            return False
    return True


def _control_pressure(control, edit, uniform):
    if edit.direct or edit.geometry.protocols or edit.geometry.matrices or not edit.payload:
        return None
    # The fullest of four SIMDs must hold all of its waves. Compare only
    # against the verified control on the very same launch. The estimate is
    # for the largest single live tile, before instructions and temporaries.
    words = min(256, VGPR_WORDS_PER_CU // (4 * ((edit.waves + 3) // 4) * edit.wave_size))
    if control.costs[3] <= words * 32 < edit.costs[3]:
        return 'register-capacity'
    if uniform and _adds_exchange(control, edit):
        return 'uniform-stream'
    if (
        not control.payload
        or any(b.replicas != 1 for b in control.payload)
        or not any((b.replicas or 1) > 1 for b in edit.payload)
    ):
        return None
    # Repeating full input tiles is sometimes a deliberate way to avoid
    # a reduction or an exchange. Keep those and any improved memory site.
    if (
        len(edit.payload) != len(control.payload)
        or edit.transfer_bits < control.transfer_bits
        or edit.geometry.reductions != control.geometry.reductions
    ):
        return None
    if all(
        a.site == b.site
        and b.replicas is not None
        and a.packet_span >= b.packet_span > 0
        and min(a.grain, a.site.vector) >= min(b.grain, b.site.vector)
        for a, b in zip(control.payload, edit.payload)
    ):
        return 'duplicate-payload'
    return None


def control_trials(pending, edits, check_budget):
    """Defer an isolated ownership change only behind its actual control.

    No cross-CTA or cross-call inference. The caller restores every deferred
    trial if the control fails materialization, is aliased or loses an anchor.
    """
    control = next((k for k in pending if k in edits and edits[k].baseline), None)
    if control is None:
        return
    uniform = _uniform_control(edits[control])
    held = defaultdict(set)
    for key in pending:
        check_budget()
        if key == control or key not in edits:
            continue
        reason = _control_pressure(edits[control], edits[key], uniform)
        if reason:
            held[reason].add(key)
    for reason, alternatives in held.items():
        yield 'region:' + reason, {control}, alternatives


def _vector_product_pressure(edit):
    """Identify the full packet launch for a matrix-vector data flow.

    Require one reduction, a contiguous matrix stream, a reused vector on
    the reduction dimension and a small output. Other reductions and memory
    orientations retain their own search. Only verified peers may cover an
    experiment. Always explore the original and the one-packet topology.
    """
    geometry = edit.geometry
    if len(geometry.reductions) != 1 or not edit.payload:
        return False
    reduction = geometry.reductions[0].site
    if len(reduction.shape) != 2 or reduction.axis is None or min(reduction.shape) <= 1:
        return False
    width = reduction.shape[reduction.axis]
    if not any(b.site.role == 'load-value' and b.site.size == width for b in geometry.memory):
        return False
    if not all(
        b.site.role == 'load-value'
        and b.site.shape == reduction.shape
        and b.site.axis == reduction.axis
        and b.site.contiguous == width
        and b.site.vector > 1
        for b in edit.payload
    ):
        return False
    per_lane = min(b.site.vector for b in edit.payload)
    packets = 1 << ((reduction.size - 1) // (edit.wave_size * per_lane)).bit_length()
    return edit.waves not in (packets, edit.original_waves) or any((b.replicas or 1) > 1 for b in edit.payload)


def _shared_statistics(edit):
    """Find full-vector statistics reused across an in-place tile.

    Splitting the independent rows among waves replicates a scalar fold or
    makes it cross-wave. Check the original launch and keep representatives
    of all resource objectives at each additional wave count.
    """
    if edit.original_waves != 1 or not edit.payload:
        return False
    inputs = {b.site.argument for b in edit.payload if b.site.role == 'load-value' and b.site.argument is not None}
    state = {b.site.shape for b in edit.payload if b.site.role == 'store-value' and b.site.argument in inputs}
    axes = {
        site.shape[site.axis]
        for b in edit.geometry.reductions
        if (site := b.site).axis is not None and len(site.shape) == 2 and site.shape in state
    }
    return any(len(b.site.shape) == 1 and b.site.size in axes for b in edit.geometry.reductions)


def _pointwise_depth(edit):
    """Number of transaction widths per lane, with matching input and output.

    Independent row splits can keep a full packet and remove a long chain
    of per-element operations. Keep both single and double buffering depths
    before covering deeper launches by their resource extrema.
    """
    payload = edit.payload
    g = edit.geometry
    if not payload or g.reductions or g.matrices or g.protocols or len(g.memory) != len(payload):
        return None
    if {b.site.role for b in payload} != {'load-value', 'store-value'}:
        return None
    if len({(b.site.shape, b.site.axis) for b in payload}) != 1:
        return None
    if any(b.site.vector <= 1 or not b.site.contiguous for b in payload):
        return None
    total = payload[0].site.size
    capacity = edit.wave_size * edit.waves * min(b.site.vector for b in payload)
    if total < capacity or total % capacity:
        return None
    return total // capacity


def _panel(edit):
    """A contiguous input row folded along the vectorized dimension."""
    if not edit.payload or edit.scheduled or edit.geometry.matrices or edit.geometry.protocols:
        return None
    first = edit.payload[0].site
    if len(first.shape) != 2 or first.axis is None or min(first.shape) <= 1:
        return None
    if not any(r.site.shape == first.shape and r.site.axis == first.axis for r in edit.geometry.reductions):
        return None
    if not all(
        b.site.shape == first.shape
        and b.site.axis == first.axis
        and b.site.vector > 1
        and b.site.contiguous == first.shape[first.axis]
        and b.replicas == 1
        for b in edit.payload
    ):
        return None
    return tuple(b.site for b in edit.payload)


def _panel_controls(keys, edits, reasons):
    """Retain a narrow row when it buys a cheaper exchange or live tile."""
    controls = {}
    panels = {}
    for key in keys:
        if key in reasons:
            continue
        edit = edits[key]
        panel = _panel(edit)
        if not panel:
            continue
        if all(b.grain == b.site.vector for b in edit.payload):
            cost = (edit.costs[0], edit.transfer_bits, edit.costs[3])
            if panel not in controls or cost < controls[panel]:
                controls[panel] = cost
        elif not edit.direct:
            panels[key] = panel
    for key, panel in panels.items():
        if panel not in controls:
            continue
        traffic, exchange, registers = controls[panel]
        edit = edits[key]
        if traffic < edit.costs[0] and exchange <= edit.transfer_bits and registers <= edit.costs[3]:
            reasons[key] = 'region:reduction-packets'


def dispatch_controls(variants, edits, check_budget, partitions):
    """Keep verified physical extrema on expensive secondary launches.

    A grouped program explores the same logical work at a lower CTA count.
    A distributed read/write loop admits independent iterations. Preserve
    the original launch for each resource objective, and apply the same
    cover to over- or under-filled matrix-vector tiles.
    """
    keys = [
        v.plan.id for v in variants if (v.native_verification or {}).get('final_layout_verified') and v.plan.id in edits
    ]
    # Verify the geometry in the same topology in which the proof was
    # established. A proposal alone never authorizes covering other layouts.
    remapped = compacted = False
    packet_rows = set()
    for key in keys:
        e = edits[key]
        # Required arithmetic-order pins can change even the planning
        # baseline. Any surviving native layout with this exact mapping
        # establishes the launch. Never infer it just from a mode name.
        proof = partitions.get((e.mode, e.waves), {})
        remapped |= (e.mode in GROUPS and 'programs_per_cta' in proof) or proof.get('kind') == 'iterations'
        if proof.get('kind') == 'rows' and _pointwise_depth(e) in (1, 2):
            packet_rows.add(e.waves)
        if 'active_extent' in proof:
            compacted |= 2 * proof['active_extent'] <= proof['logical_grid'][proof['grid_axis']]
    single_wave = {edits[k].mode for k in keys if edits[k].waves == 1 and _shared_statistics(edits[k])}
    families = defaultdict(list)
    reasons = {}
    for key in keys:
        check_budget()
        edit = edits[key]
        if compacted and (edit.mode, edit.waves) not in partitions:
            # More CTAs are provably inactive than productive. Keep a
            # control at each launch and pipeline entry, with independent
            # resource extrema, while refining the active grid in full.
            families['original-grid', edit.waves, edit.scheduled].append(key)
            reasons[key] = 'region:inactive-grid'
            continue
        if edit.scheduled or edit.geometry.matrices or edit.geometry.protocols:
            continue
        families[edit.mode, edit.waves].append(key)
        if remapped and edit.mode in ('identity', 'chains'):
            reasons[key] = 'region:ungrouped-control'
        elif edit.waves in packet_rows and (_pointwise_depth(edit) or 0) > 2:
            reasons[key] = 'region:packet-depth'
        elif _vector_product_pressure(edit):
            reasons[key] = 'region:vector-packets'
        elif edit.waves > 1 and edit.mode in single_wave and _shared_statistics(edit):
            reasons[key] = 'region:shared-statistics'
    omitted = {}
    for keys in families.values():
        _panel_controls(keys, edits, reasons)
        if not any(k in reasons for k in keys):
            continue
        witnesses = {min(keys, key=lambda k: (edits[k].preference(i), k)) for i in range(len(OBJECTIVES))}
        for key in keys:
            if key in reasons and key not in witnesses and not edits[key].baseline:
                omitted[key] = reasons[key]
    return omitted
