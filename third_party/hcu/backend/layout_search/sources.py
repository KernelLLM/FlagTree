"""Model-independent identity of an explicitly staged IR specialization."""
from dataclasses import dataclass
from pathlib import Path
import json
from .contracts import ContractError, identity
from .compiler import _file_identity


@dataclass(frozen=True)
class KernelSource:
    ttir: Path
    options: dict
    stage: str = 'ttir'

    def __post_init__(self):
        if self.stage not in ('ttir', 'ttgir'):
            raise ContractError('Kernel source stage must be ttir or ttgir')

    @property
    def id(self):
        key = (_file_identity(self.ttir), self.options)
        frontend_path = self.ttir.parent / 'frontend.json'
        if self.stage == 'ttir' and frontend_path.is_file():
            frontend = json.loads(frontend_path.read_text())
            if frontend.get('schema') == 'hcu-frontend-export.v2':
                if frontend['call']['specialization'] != key[0]:
                    raise ContractError('Official JIT export source changed')
                key += (frontend['jit_identity'],)
        return identity(key if self.stage == 'ttir' else key + (self.stage,))
