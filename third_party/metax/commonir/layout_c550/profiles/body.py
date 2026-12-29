"""Remove only the debug annotations emitted by the recorded TTGIR printer."""
import re
from hashlib import sha256

_LOCATION = re.compile(r' loc\((?:#loc\d*|"\w+"\(#loc\d*\)|callsite\(#loc\d* at #loc\d*\))\)')


def statements(ir):
    return [
        _LOCATION.sub("", line).strip()
        for line in ir.splitlines()
        if line.strip() and not re.fullmatch(r"#loc\d* = loc\(.*\)", line)
    ]


def signature(lines):
    """Input-domain guard only. No hash is used in the cost formula."""
    return sha256("\n".join(lines).encode()).hexdigest()
