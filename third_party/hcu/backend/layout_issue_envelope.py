"""Sensitivity of a layout comparison to the common, exposed VMEM issue interval."""

import math


def issue_curve(work, exposure, grid, hardware):
    ctas = math.prod(grid)
    active_cus = min(ctas, hardware["resources"]["compute_units"]["value"])
    if not active_cus:
        return (0.0, 0.0, 0.0)
    turns = ctas / active_cus
    params = hardware["parameters"]
    alu = work["compute_service_ns_cu"] * turns
    global_link = work["global_payload_bytes"] * ctas / params["global_bandwidth"]["value"]
    shared = work["lds_bytes"] * turns / params["shared_bandwidth"]["value"]
    shuffle = work["shuffle_bytes"] * turns / params["wave_exchange_bandwidth"]["value"]
    barrier = work["barriers"] * turns * params["barrier_latency"]["value"]
    fixed = max(max(alu,global_link,shared,shuffle) + barrier, exposure["partition_service_ns"],
                exposure["dependency_window_ns"], exposure["cta_turnover_ns"])
    return fixed, work["vmem_wave_packets"] * turns, barrier


def time_at(curve, interval):
    fixed, slope, barrier = curve
    return max(fixed, slope * interval + barrier)


def minimum_speedup(default, candidate, upper):
    # Each cost is flat up to one breakpoint and affine afterwards. The
    # ratio of positive affine functions is monotone between breakpoints.
    # Use the same issue interval for both alternative layouts.
    points = {0.0, upper}
    for floor, slope, barrier in (default, candidate):
        if slope > 0:
            points.add(min(upper,max(0.0,(floor-barrier)/slope)))
    values = [(time_at(default,p)/time_at(candidate,p),p) for p in points if time_at(candidate,p)>0]
    return min(values) if values else (1.0,0.0)


def exposure_curves(rows, grid, profile):
    hardware = profile["hardware_profile"]
    upper = hardware["parameters"]["global_batch_interval"]["value"]
    curves = {}
    for key,r in rows.items():
        pair = [issue_curve(r[work], r["exposure"], grid, hardware)
                for work in ("per_cta","eight_trip_per_cta")]
        if not all(math.isclose(time_at(curve,upper),r[k],rel_tol=2e-12,abs_tol=1e-9)
                   for curve,k in zip(pair,("nominal_ns","eight_trip_ns"))):
            raise ValueError("upper endpoint does not reproduce frozen native wave score")
        curves[key] = pair
    return upper, curves


def traffic_planes(work, duplicate, exposure, grid, hardware):
    """Three affine services in (fraction of isolated issue, fraction of repeated read bytes)."""
    ctas = math.prod(grid)
    if not ctas:
        return [(0.0, 0.0, 0.0)]
    if not 0 <= duplicate <= work["global_payload_bytes"]:
        raise ValueError("invalid repeated device read payload")
    turns = ctas/min(ctas,hardware["resources"]["compute_units"]["value"])
    params = hardware["parameters"]
    barrier = turns * work["barriers"] * params["barrier_latency"]["value"]
    floor = max(turns*work["compute_service_ns_cu"],
                turns*work["lds_bytes"]/params["shared_bandwidth"]["value"],
                turns*work["shuffle_bytes"]/params["wave_exchange_bandwidth"]["value"]) + barrier
    stable = max(floor,exposure["partition_service_ns"],exposure["dependency_window_ns"],exposure["cta_turnover_ns"])
    issue = turns*work["vmem_wave_packets"]*params["global_batch_interval"]["value"]
    byte_ns = ctas/params["global_bandwidth"]["value"]
    link = (work["global_payload_bytes"]-duplicate)*byte_ns
    return [(0.0,0.0,stable), (issue,0.0,barrier), (0.0,duplicate*byte_ns,link+barrier)]


def plane_value(planes,x,y):
    return max(a*x+b*y+c for a,b,c in planes)


def minimum_traffic_speedup(default,candidate):
    # The active planes of both layouts partition the unit square into
    # polygons. A positive ratio of affine functions reaches an extremum at
    # a vertex of each polygon. The same (x,y) is used on both sides.
    from itertools import combinations
    boundaries = [(1.,0.,0.),(1.,0.,-1.),(0.,1.,0.),(0.,1.,-1.)]
    for planes in (default,candidate):
        for p,q in combinations(planes,2):
            delta = tuple(a-b for a,b in zip(p,q))
            if delta[0] or delta[1]:
                boundaries.append(delta)
    points = {(0.,0.),(1.,0.),(0.,1.),(1.,1.)}
    for (a,b,c),(d,e,f) in combinations(boundaries,2):
        det=a*e-b*d
        if not det:
            continue
        x,y=(b*f-c*e)/det,(c*d-a*f)/det
        if 0<=x<=1 and 0<=y<=1:
            points.add((x,y))
    ratios = [(plane_value(default,x,y)/v,(x,y)) for x,y in points
              if (v := plane_value(candidate,x,y)) > 0]
    return min(ratios) if ratios else (1.0,(0.0,0.0))


def shared_traffic_curves(rows,grid,profile):
    result={}
    for key,r in rows.items():
        planes = [traffic_planes(r[w],r[d],r["exposure"],grid,profile["hardware_profile"])
                  for w,d in (("per_cta","repeated_read_bytes_per_cta"),
                              ("eight_trip_per_cta","eight_trip_repeated_read_bytes_per_cta"))]
        if not all(math.isclose(plane_value(p,1.,1.),r[k],rel_tol=2e-12,abs_tol=1e-9)
                   for p,k in zip(planes,("nominal_ns","eight_trip_ns"))):
            raise ValueError("independent-read and isolated-issue endpoint differs from native score")
        result[key]=planes
    return result
