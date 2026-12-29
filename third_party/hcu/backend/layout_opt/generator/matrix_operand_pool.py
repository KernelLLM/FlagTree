"""Materialize verified matrix endpoints from a fixed ordinary early TTGIR."""

from hashlib import sha256
import json
import subprocess


MATRIX_OPERAND_FIRST_X = 4


def matrix_operand_proposals(probe, source, directory, *, timeout):
    # The ordinary printer uses the custom tt.dot syntax. Avoid launching an
    # extra process for pointwise and reduction kernels.
    if b" tt.dot " not in source.read_bytes():
        return (), None

    output = directory / (source.stem + "-matrix-operands")
    try:
        output.mkdir()
        child = subprocess.run((probe, source, "--matrix-operand-candidates", output), capture_output=True, timeout=timeout)
        if child.returncode:
            return (), {"state": "unavailable", "returncode": child.returncode}
        if child.stdout:
            (output / "REPORT.json").write_bytes(child.stdout)
        report = json.loads(child.stdout)
        candidates = report["candidates"]
        if not isinstance(candidates, list) or len(candidates) > 3:
            raise ValueError("invalid matrix endpoint inventory")
        proposals = []
        for index, item in enumerate(candidates):
            filename = f"operand-{index}.ttgir"
            if item["file"] != filename or item["kind"] not in {"matrix-operand", "matrix-epilogue"}:
                raise ValueError("invalid matrix endpoint entry")
            path = output / filename
            if path.is_symlink() or not path.is_file():
                raise ValueError("missing or invalid matrix endpoint file")
            proposals.append(dict(
                early_path=str(path.relative_to(directory)), early_sha256=sha256(path.read_bytes()).hexdigest(),
                proposal_role=item["kind"],
                matrix_operand_proof={name: value for name, value in item.items() if name != "file"},
            ))
    except (KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError) as error:
        return (), {"state": "fallback", "reason": str(error)}
    return proposals, {
        "state": "complete", "native_candidates": len(proposals), "skipped": report.get("skipped", []),
    }
