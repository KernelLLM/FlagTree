"""Exact immutable port assignments for persistent complete-plan construction."""
import json
from functools import cached_property

from .contracts import canonical_value


def _immutable(*unused, **keywords):
    raise TypeError('Shared layout assignments are immutable; use clone_specification for an editable copy')


class FrozenPorts(list):
    __setitem__ = __delitem__ = append = clear = extend = insert = pop = remove = _immutable
    reverse = sort = __iadd__ = __imul__ = _immutable

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class FrozenConfiguration(dict):
    def __init__(self, key):
        dict.__init__(self, id=key[0], operands=FrozenPorts(key[1]), results=FrozenPorts(key[2]))
        object.__setattr__(self, '_key', key)

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable
    __setattr__ = __delattr__ = _immutable

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    @cached_property
    def identity_json(self):
        # List/dict subclasses preserve the existing typed canonical schema.
        return json.dumps(canonical_value(self), sort_keys=True, separators=(',', ':'),
                          allow_nan=False).encode()


def configuration_key(config):
    if isinstance(config, FrozenConfiguration):
        return config._key
    if set(config) != {'id', 'operands', 'results'} or not isinstance(config['id'], str):
        return None
    operands, results = tuple(config['operands']), tuple(config['results'])
    if any(value is not None and not isinstance(value, str) for value in (*operands, *results)):
        return None
    return config['id'], operands, results
