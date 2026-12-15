"""Read saved compiler evidence without silently losing nested launch options.

Development probes only; production search receives explicit KernelSource opts.
"""
import hashlib
import json
from pathlib import Path


def source_record_options(record):
    options = {}
    if record.get('metadata'):
        data = json.loads(Path(record['metadata']).read_text())
        options.update(data.get('metadata', data))
        launch = data.get('launch', {})
        for key, value in launch.items():
            if key in options and options[key] != value:
                raise ValueError('Saved launch/metadata disagree for ' + key)
            options[key] = value
        digest = data.get('sha256', {}).get('ttir')
        if digest and hashlib.sha256(Path(record['ttir']).read_bytes()).hexdigest() != digest:
            raise ValueError('Saved TTIR does not match its original metadata hash')
    options.update(record.get('options', {}))
    return options
