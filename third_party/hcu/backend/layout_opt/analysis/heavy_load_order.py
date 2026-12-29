"""Rank covered loop work on a source-bound axis independently of admission."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil, floor, fsum, isfinite


POLICY = "fixed-default-loop-work-v1"


@dataclass(frozen=True)
class Visits:
    minimum: int
    maximum: int | None

    def __post_init__(self):
        if type(self.minimum) is not int or self.minimum < 0:
            raise ValueError("invalid loop visit minimum")
        if self.maximum is not None and (type(self.maximum) is not int or self.maximum < self.minimum):
            raise ValueError("invalid loop visit maximum")


@dataclass(frozen=True)
class Affine:
    startup: float
    repeated: float

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in (self.startup, self.repeated)):
            raise ValueError("invalid affine loop tariff")

    def at(self, visits):
        return self.repeated if visits is None else fsum((self.startup, visits * self.repeated))


def scope_digest(evidence):
    return sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_visit_domain(expressions, execution):
    """Extract signed iteration bounds without treating a type limit as work evidence."""
    arguments = {row["index"]: row["value"] for row in execution["arguments"]
                 if row["kind"] == "integer"}
    grid = execution["grid"]

    def limits(expr):
        ty = expr[2] if expr[0] in {"argument", "induction"} else expr[1]
        if ty not in {"i8", "i16", "i32", "i64"}:
            raise ValueError("unsupported signed loop bound type")
        width = int(ty[1:])
        return -(1 << (width - 1)), (1 << (width - 1)) - 1

    def span(expr):
        kind = expr[0]
        smallest, largest = limits(expr)
        if kind == "argument":
            value = arguments.get(expr[1])
            return (value, value) if type(value) is int and smallest <= value <= largest else (None, None)
        if kind in {"induction", "tt.load"}:
            return None, None
        attributes, operands = expr[2:]
        attributes = dict(attributes)
        if kind == "arith.constant":
            value = int(attributes["value"].split()[0])
            return (value, value) if smallest <= value <= largest else (None, None)
        if kind in {"tt.get_program_id", "tt.get_num_programs"}:
            axis = int(attributes["axis"].split()[0])
            if not 0 <= axis < len(grid) or not 0 < grid[axis] <= largest:
                return None, None
            return (0, grid[axis] - 1) if kind == "tt.get_program_id" else (grid[axis], grid[axis])
        if kind == "arith.extsi":
            source, = operands
            return span(source)
        if kind not in {"arith.minsi", "arith.maxsi", "arith.addi", "arith.subi", "arith.muli", "arith.divsi"}:
            return None, None
        (lo0, hi0), (lo1, hi1) = (span(operand) for operand in operands)
        if kind == "arith.minsi":
            upper = [value for value in (hi0, hi1) if value is not None]
            return (min(lo0, lo1) if None not in (lo0, lo1) else None,
                    min(upper) if upper else None)
        if kind == "arith.maxsi":
            lower = [value for value in (lo0, lo1) if value is not None]
            return (max(lower) if lower else None,
                    max(hi0, hi1) if None not in (hi0, hi1) else None)
        if kind == "arith.divsi" and lo1 == hi1 and lo1 is not None and lo1 > 0:
            def signed_divide(value):
                if value is None:
                    return None
                sign = -1 if value < 0 else 1
                return sign * (abs(value) // lo1)

            return signed_divide(lo0), signed_divide(hi0)
        if None in (lo0, hi0, lo1, hi1):
            return None, None
        if kind == "arith.addi":
            result = lo0 + lo1, hi0 + hi1
        elif kind == "arith.subi":
            result = lo0 - hi1, hi0 - lo1
        elif kind == "arith.muli":
            extents = lo0 * lo1, lo0 * hi1, hi0 * lo1, hi0 * hi1
            result = min(extents), max(extents)
        else:
            return None, None
        return result if smallest <= result[0] <= result[1] <= largest else (None, None)

    lower, upper, step = expressions
    first, last = span(lower)
    lo, hi = span(upper)
    quantum, step_hi = span(step)
    if first is None or last is None or quantum is None or quantum != step_hi or quantum <= 0:
        return None
    if quantum != 1 and (hi is None or hi > limits(upper)[1] - quantum + 1):
        return None
    minimum = 0 if lo is None else max(0, (lo - last + quantum - 1) // quantum)
    maximum = None if hi is None else max(0, (hi - first + quantum - 1) // quantum)
    return Visits(minimum, maximum)


def fixed_endpoint_ratios(reference, candidate):
    if not reference or reference.keys() != candidate.keys():
        return None
    ratios = {}
    for name, before in reference.items():
        after = candidate[name]
        if not isfinite(before) or not isfinite(after) or before <= 0 or after < 0:
            return None
        ratio = after / before
        if not isfinite(ratio):
            return None
        ratios[name] = ratio
    return ratios


def order_evidence(visits, reference, candidate, scope):
    """Use one physical scenario at a time, then the least favorable ratio."""
    if visits.maximum == visits.minimum or not reference or reference.keys() != candidate.keys():
        return None
    endpoint = visits.maximum
    before_times = {name: quote.at(endpoint) for name, quote in reference.items()}
    after_times = {name: quote.at(endpoint) for name, quote in candidate.items()}
    ratios = fixed_endpoint_ratios(before_times, after_times)
    if ratios is None:
        return None
    quotes = {}
    for scenario, default in sorted(reference.items()):
        alternative = candidate[scenario]
        quotes[scenario] = dict(default=[default.startup, default.repeated],
                                candidate=[alternative.startup, alternative.repeated],
                                default_endpoint=before_times[scenario], candidate_endpoint=after_times[scenario],
                                ratio=ratios[scenario])
    if not any(default.repeated > 0 for default in reference.values()):
        return None
    basis = scope_digest(dict(policy=POLICY, scope=scope, visits=[visits.minimum, visits.maximum],
                              reference=[(name, quote.startup, quote.repeated)
                                         for name, quote in sorted(reference.items())]))
    worst = max(q["ratio"] for q in quotes.values())
    # Expand (candidate startup + N * candidate slope) / the same fixed
    # default through its 1/N term. Only the worst limiting scenarios can
    # govern the first finite-workload correction as N tends to infinity.
    correction = 0.
    if endpoint is None:
        correction = max((candidate[name].startup - worst * reference[name].startup) / reference[name].repeated
                         for name, ratio in ratios.items() if ratio == worst)
        if not isfinite(correction):
            return None
    return dict(policy=POLICY, basis_sha256=basis,
                coordinate="repeated-service" if endpoint is None else "maximum-visits",
                minimum_visits=visits.minimum, maximum_visits=endpoint,
                worst_time_ratio=worst, startup_ratio_correction=correction, quotes=quotes)


def only_dynamic_axis(tree):
    """Reject independent visit axes and unresolved branches in an affine price."""
    hits = []

    def walk(node, inside_loop):
        kind = node["kind"]
        children = node["children"]
        if kind == "branch":
            taken = node["taken_arm"]
            if type(taken) is not int or taken not in (0, 1):
                raise ValueError("unresolved branch in loop ordering scope")
            walk(children[taken], inside_loop)
        elif kind == "loop":
            trips = node["trip_count"]
            if trips is None:
                if inside_loop:
                    raise ValueError("nested unresolved loop count")
                hits.append(node["region_id"])
            elif type(trips) is not int or trips < 0:
                raise ValueError("invalid fixed loop count")
            if trips != 0:
                child, = children
                walk(child, True)
        elif kind in {"root", "sequence"}:
            for child in children:
                walk(child, inside_loop)
        else:
            raise ValueError("unknown loop control node")

    walk(tree, False)
    return hits[0] if len(hits) == 1 else None


def affine_visit_prices(tree, costs, axis, bound):
    """Compose one priced visit tree on a proved single workload axis."""
    if only_dynamic_axis(tree) != axis:
        raise ValueError("unproved or multiple loop visit axes")

    def price(node):
        kind = node["kind"]
        children = node["children"]
        if kind == "branch":
            return price(children[node["taken_arm"]])
        if kind == "loop":
            trips = node["trip_count"]
            if trips == 0:
                return Affine(0., 0.)
            child, = children
            value = price(child)
            if trips is None:
                if node["region_id"] != axis or value.repeated != 0:
                    raise ValueError("loop price is not affine in the shared axis")
                return Affine(0., value.startup)
            return Affine(trips * value.startup, trips * value.repeated)
        own = costs.get(node["region_id"], (0., 0.))[bound]
        priced = [price(child) for child in children]
        return Affine(fsum([own, *(quote.startup for quote in priced)]),
                      fsum(quote.repeated for quote in priced))

    return price(tree)


def certified_crossing(visits, left, right):
    """Return integer regions with opposite provable signs in one paired scenario."""
    left_low, left_high = left
    right_low, right_high = right
    delta_upper = (left_high.startup - right_low.startup, left_high.repeated - right_low.repeated)
    delta_lower = (left_low.startup - right_high.startup, left_low.repeated - right_high.repeated)
    # Require both bounds to agree on the direction of slope dominance.
    if delta_lower[1] < 0 and delta_upper[1] < 0:
        crossing = certified_crossing(visits, right, left)
        return None if crossing is None else dict(crossing, low_workload_winner="right")
    if delta_lower[1] <= 0 or delta_upper[1] <= 0:
        return None
    earlier = min(ceil(-delta_upper[0] / delta_upper[1]) - 1, visits.maximum
                  if visits.maximum is not None else float("inf"))
    later = max(floor(-delta_lower[0] / delta_lower[1]) + 1, visits.minimum)
    if earlier < visits.minimum or later <= earlier or (visits.maximum is not None and later > visits.maximum):
        return None
    # Verify the integer boundary after the floating-point root calculation.
    if delta_upper[0] + earlier * delta_upper[1] >= 0 or delta_lower[0] + later * delta_lower[1] <= 0:
        return None
    return dict(low_workload_winner="left", low_workload_through=earlier, high_workload_from=later)
