"""Atomic records and bounded progress I/O for the compiler coordinator."""
import json
import os
from pathlib import Path
import time
from .budget import check_deadline


def write_record(path, record, *, compact=None, deadline=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if compact is None:
        compact = os.environ.get('HCU_LAYOUT_OUTPUT_MODE', 'fast') == 'fast'
    data = json.dumps(record, indent=None if compact else 2, sort_keys=True,
                      separators=(',', ':') if compact else None)
    if deadline is not None: check_deadline(deadline)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(data)
    if deadline is not None: check_deadline(deadline)
    temporary.replace(path)


class ProgressWriter:
    """Keep live counters in memory; publish periodically and at every terminal."""
    def __init__(self, path, *, interval=1.):
        self.path = path
        self.interval = interval
        self.updated = -float('inf')

    def __call__(self, record, *, final=False):
        now = time.monotonic()
        if self.path is not None and (final or now-self.updated >= self.interval):
            write_record(self.path, record, compact=True)
            self.updated = now
