"""Terminal decisions and report publication for HCU layout preparation."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
import tempfile

from .compiler import LoweredVariant
from .recording import write_record
from .selection import Choice


@dataclass(frozen=True)
class WinnerBundle:
    graph_id: str | None
    choice: Choice
    artifacts: dict[str,LoweredVariant]
    report_path: Path
    binaries: dict[str,Path]
    # In ``all-candidates`` mode these contain one independent executable plan
    # per key.  The selected fields above remain the compatibility view used by
    # PreparedOperator and by the ordinary cost-model mode.
    candidate_artifacts: dict[str,dict[str,LoweredVariant]] = field(default_factory=dict)
    candidate_binaries: dict[str,dict[str,Path]] = field(default_factory=dict)


def dispatch_mode(choice):
    if choice.status.startswith('fallback') or choice.status in ('equivalent_baseline', 'selected_main'):
        return 'original_host'
    return 'bound_calls'


def record_selection(report, bundle):
    report.update(status='committed', deployment=dispatch_mode(bundle.choice), selection=asdict(bundle.choice),
                  selected_artifacts={call: str(a.directory) for call, a in bundle.artifacts.items()},
                  binaries={key: str(path) for key, path in bundle.binaries.items()})
    report.setdefault('model_selected_nonbaseline', False)
    return bundle


@contextmanager
def terminal_report(path):
    """Publish once after the owner has finished its work and released its workers."""
    record = {}
    try:
        yield record
    except Exception as error:
        if record:
            record.update(status='failed', error_type=type(error).__name__, reason=str(error))
        raise
    finally:
        if record:
            write_record(path, record)


def publish_benchmark(prepared, result, *, repeat):
    bundle = prepared.bundle
    path = bundle.report_path
    if repeat:
        with tempfile.NamedTemporaryFile(prefix='rebenchmark-', suffix='.json', dir=path.parent,
                                         delete=False) as log:
            path = Path(log.name)
        report = {'search_report': str(bundle.report_path)}
    else:
        report = json.loads(path.read_text())
    record_benchmark(report, bundle, result)
    write_record(path, report)
    prepared.benchmark_report_path = path


def record_benchmark(report, bundle, result):
    record_selection(report, bundle)
    report.update(benchmark=result, operator_timings_used=result['status'] == 'measured',
                  candidate_gpu_execution=bool(result.get('model_replay_attempted')))
