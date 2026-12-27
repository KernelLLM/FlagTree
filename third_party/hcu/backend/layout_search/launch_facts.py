"""Facts guarded by the captured launch ABI, shared across all uses of a source."""
from .contracts import ContractError, ControlOrigin
from . import cta_partition


def _integers(call, controls):
    result = {}
    for arg in call.arguments:
        if arg.scalar is None:
            continue
        control = controls[arg.scalar]
        value = control.value
        if (control.origin is not ControlOrigin.COMMON_PREFIX
                and type(value) is int and -(1 << 63) <= value < 1 << 63):
            result[arg.index] = value
    return result


def common_launch_facts(graph, sources):
    """Retain only unconditional facts for a complete shared specialization.

    Zero marks a grid dimension for which no positive i32 bound is available.
    Never bind tensor data, pointers or launch values produced by a device prefix.
    """
    if graph.requires_common_prefix:
        return {}
    controls = {c.name: c for c in graph.controls}
    groups = {}
    for call in graph.calls:
        source = sources[call.id]
        if source.stage == 'ttir':
            groups.setdefault(source.id, []).append(call)
    result = {}
    for key, calls in groups.items():
        grid = []
        for sizes in zip(*(c.grid for c in calls)):
            grid.append(sizes[0] if len(set(sizes)) == 1 and 0 < sizes[0] < 1 << 31 else 0)
        agreed = set.intersection(*[set(_integers(c, controls).items()) for c in calls])
        if any(grid) or agreed:
            result[key] = {'grid': grid, 'integers': [list(pair) for pair in sorted(agreed)]}
            if len(grid) == 3 and all(grid):
                distinct = cta_partition.distinct_arguments(calls, graph.tensors)
                if distinct:
                    result[key]['distinct_arguments'] = distinct
    return result


def check_launch_facts(artifact, call, controls):
    facts = artifact.certificate.get('launch_facts')
    if packet := index_packets(artifact):
        ports = {a.index for a in call.arguments if a.tensor is not None}
        if not ports.issuperset((*packet['read_arguments'], *packet['write_arguments'])):
            raise ContractError('Scheduled index reads require tensor-backed arguments')
    if artifact.certificate.get('private_store_spans'):
        ports = {a.index for a in call.arguments if a.tensor is not None}
        if not all(index in ports for index, _ in private_spans(artifact)):
            raise ContractError('Forwarding requires tensor-backed destinations')
    if facts is None:
        return
    observed = _integers(call, controls)
    if (len(facts['grid']) != len(call.grid)
            or any(bound and bound != value for bound, value in zip(facts['grid'], call.grid))
            or any(observed.get(index) != value for index, value in facts['integers'])):
        raise ContractError('Candidate specialization does not cover the captured launch')


def index_packets(artifact):
    packet = artifact.certificate.get('index_packets')
    if packet is None:
        return None
    facts = artifact.certificate.get('launch_facts') or {}
    distinct = facts.get('distinct_arguments', ())
    if not isinstance(packet, dict) or not distinct or facts.get('preserve_iteration'):
        raise ContractError('Missing indirect load schedule proof')
    reads, writes = packet.get('read_arguments'), packet.get('write_arguments')
    if (not isinstance(reads, list) or not isinstance(writes, list) or (writes and not reads)
            or any(type(i) is not int or i < 0 for i in (*reads, *writes))
            or len(set(reads + writes)) != len(reads) + len(writes) or not set(writes) <= set(distinct)):
        raise ContractError('Unproved indirect load schedule')
    return packet if writes else None


def private_spans(artifact):
    cert = artifact.certificate
    spans = cert.get('private_store_spans')
    if spans is None:
        return ()
    grid = cert.get('launch_facts', {}).get('grid', ())
    if (cert.get('layout_partition') or len(grid) != 3 or not grid[0] or grid[1:] != [1, 1]
            or not spans or any(type(i) is not int or i < 0 or type(n) is not int or n <= 0
                                for i, n in spans)
            or len({i for i, _ in spans}) != len(spans)):
        raise ContractError('Invalid forwarding footprint for this launch')
    return tuple(spans)


def check_private_storage(spans, args):
    """Validate byte intervals on live views, including direct and graph launches."""
    intervals = []
    for index, length in spans:
        try:
            tensor = args[index]
            storage = tensor.untyped_storage()
            start = tensor.data_ptr()
            end = start + length
        except (AttributeError, IndexError, TypeError) as error:
            raise ContractError('Forwarding requires a storage-backed argument') from error
        if not start or start < storage.data_ptr() or end > storage.data_ptr() + storage.nbytes():
            raise ContractError('Forwarded strip exceeds its allocation')
        intervals.append((start, end))
    intervals.sort()
    if any(end > start for (_, end), (start, _) in zip(intervals, intervals[1:])):
        raise ContractError('Forwarded strips overlap')


def native_grid(facts, grid):
    """Bind the logical grid before applying any physical subdivision."""
    logical = tuple(grid)
    if not 1 <= len(logical) <= 3:
        raise ContractError('Expected one to three launch dimensions')
    logical += (1,) * (3 - len(logical))
    if (len(facts['grid']) != 3 or any(bound and bound != actual
                                       for bound, actual in zip(facts['grid'], logical))):
        raise ContractError('Launch grid differs from specialized TTIR')
    return logical


def check_native_integers(integers, args):
    """A directly loaded executable can outlive its high-level call graph."""
    for index, expected in integers:
        if not 0 <= index < len(args) or type(args[index]) is not int or args[index] != expected:
            raise ContractError('Native scalar differs from specialized TTIR')
