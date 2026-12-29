"""A search-owned snapshot of verified artifacts, extended by ISA cohorts."""
import json
from pathlib import Path
from .contracts import ContractError
from .artifacts import acquire_variant
from .stage_cache import token, read_stable, sha
from .budget import check_deadline


class ExportSnapshot:
    def __init__(self, candidates=None, *, stage='isa', deadline=None):
        self.deadline = deadline
        self.artifacts = {}; self.abis = {}; self.tokens = {}; self.digests = {}
        self._paths = {}; self._json = {}
        if candidates:
            self.include(candidates, stage=stage)

    def acquire(self, directory, *, stage='isa', expected_id=None):
        if self.deadline is not None: check_deadline(self.deadline)
        directory = Path(directory).resolve()
        key = str(directory)
        artifact = self.artifacts.get(key)
        if artifact is not None:
            self.check(paths=self._paths[key])
            if stage == 'isa' and artifact.stage != 'isa':
                raise ContractError('Variant is not complete for the requested stage')
        else:
            artifact, generation, sealed_abi = acquire_variant(directory, stage=stage, deadline=self.deadline)
            paths = []
            for name, file_token, digest in generation:
                path = directory / name
                self.tokens[path] = file_token
                self.digests[path] = digest
                paths.append(path)
            abi = directory / 'kernel-abi.json'
            if sealed_abi is not None:
                self.abis[key] = self._json[abi] = json.loads(sealed_abi)
            else:
                if not abi.is_file(): raise ContractError('Actual compiler ABI export is required')
                self.abis[key] = self.read_json(abi)
                paths.append(abi)
            self.check(paths=paths)
            self._paths[key] = tuple(paths)
            self.artifacts[key] = artifact
        if expected_id is not None and artifact.id != expected_id:
            raise ContractError('Foreign lowered artifact handle')
        return artifact

    def include(self, candidates, *, stage='isa'):
        # Call occurrences often share a kernel. Acquire once per cohort.
        unique = {}
        for mapping in candidates.values():
            for supplied in mapping.values():
                key = str(Path(supplied.directory).resolve())
                previous = unique.setdefault(key, supplied)
                if previous.id != supplied.id: raise ContractError('Conflicting artifact handles')
        paths = set()
        for key, supplied in unique.items():
            self.acquire(key, stage=stage, expected_id=supplied.id)
            paths.update(self._paths[key])
        return paths

    def digest(self, path):
        if self.deadline is not None: check_deadline(self.deadline)
        path = Path(path)
        if path not in self.digests:
            self.tokens[path] = token(path)
            self.digests[path] = sha(read_stable(path))
        return self.digests[path]

    def read_json(self, path):
        path = Path(path)
        if path not in self._json:
            self.tokens.setdefault(path, token(path))
            data = read_stable(path)
            digest = sha(data)
            if path in self.digests and digest != self.digests[path]:
                raise ContractError('Frozen model export content changed: ' + str(path))
            self.digests[path] = digest
            self._json[path] = json.loads(data)
        self.check(paths=(path,))
        return self._json[path]

    def check(self, *, paths=None, full=False):
        for path in self.tokens if paths is None else paths:
            if self.deadline is not None: check_deadline(self.deadline)
            current = token(path)
            if current != self.tokens[path]:
                # ISA publication adds hard links to the retained TTGIR/ABI.
                # This changes ctime without changing the sealed content.
                if path not in self.digests or sha(read_stable(path)) != self.digests[path]:
                    raise ContractError('Frozen model export input changed: ' + str(path))
                if token(path) != current:
                    raise ContractError('Frozen model export generation changed during acquisition: ' + str(path))
                self.tokens[path] = current
            if full and path in self.digests and sha(read_stable(path)) != self.digests[path]:
                raise ContractError('Frozen model export content changed: ' + str(path))
