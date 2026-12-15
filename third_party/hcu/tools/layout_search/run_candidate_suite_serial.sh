#!/usr/bin/env bash
# HOST-side formal-suite controller. Waits for frozen native domains; each GPU
# phase independently takes/releases the established lock; CPU prepare does not.
set -uo pipefail
work=${1:-/work/layout-search-20261025}
context=$2
host_work=${HCU_CANDIDATE_HOST_WORK:-/root/lihaide/tle-dev/layout-search-20261025}
container=${HCU_CANDIDATE_CONTAINER:-tle-dev-lihaide-20261023}
tools="$host_work/src/third_party/hcu/tools/layout_search"
failed=0
for operator in conv2d fused_inv_rope_fp8_quant fused_marlin_moe_w8a16_int8 group_mm mv rms_norm silu_and_mul_with_clamp fp8_fp4_paged_mqa_logits; do
  ready=0
  while :; do
    if docker exec -i "$container" "$work/venv/bin/python" - "$work/candidate-validation/formal-request.json" "$context/summary.json" "$operator" <<'PY'
import json,sys
from pathlib import Path
source,summary,operator=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
context=summary.parent
expected={(row['id'],wave)for row in json.loads(source.read_text())['cases']if row['id'].split('/')[1]==operator for wave in row['topologies']}
if not summary.exists():raise SystemExit(78 if (context.parent/'final-status').exists() else 75)
try:rows=json.loads(summary.read_text())
except json.JSONDecodeError:raise SystemExit(75)
done={(row['id'],row['num_warps'])for row in rows}
print('native_readiness',operator,len(expected&done),'/',len(expected),flush=True)
if not expected or not expected<=done:
 if (context.parent/'final-status').is_file():raise SystemExit(78)
 raise SystemExit(75)
context=summary.parent
(context/'request.json').write_text(source.read_text())
PY
    then
      ready=1; break
    else
      rc=$?
      if [ "$rc" -ne 75 ]; then
        printf 'readiness_error=%s operator=%s\n' "$rc" "$operator"
        failed=1; break
      fi
      sleep 300
    fi
  done
  if [ "$ready" -ne 1 ]; then continue; fi
  for mode in capture prepare run; do
    if bash "$tools/run_candidate_numeric.sh" "$work" "$context" "$mode" "$operator"; then rc=0; else rc=$?; failed=1; fi
    printf 'operator=%s stage=%s exit_code=%s\n' "$operator" "$mode" "$rc"
    docker exec -i "$container" "$work/venv/bin/python" - "$context" "$operator" "$mode" "$rc" <<'PY'
import json,sys
from pathlib import Path
path=Path(sys.argv[1])/'numeric-suite-status.json'
records=json.loads(path.read_text())if path.exists()else[]
records.append({'operator':sys.argv[2],'stage':sys.argv[3],'exit_code':int(sys.argv[4])})
temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(records,indent=2));temporary.replace(path)
PY
  done
done
printf 'numeric_suite_exit_code=%s\n' "$failed"
exit "$failed"
