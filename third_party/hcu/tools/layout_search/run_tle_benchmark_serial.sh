#!/usr/bin/env bash
# HOST controller: CPU preparation never owns the physical GPU coordination lock.
set -uo pipefail
work=${HCU_LAYOUT_WORK:-/work/layout-search-20261025}
host_work=${HCU_LAYOUT_HOST_WORK:-/root/lihaide/tle-dev/layout-search-20261025}
container=${HCU_LAYOUT_CONTAINER:-tle-dev-lihaide-20261023}
run=${1:?usage: run_tle_benchmark_serial.sh NEW_RUN_NAME [OPERATOR [ORDINAL]]}
only=${2:-};ordinal_filter=${3:-}
case "$run" in *[!a-zA-Z0-9._-]*|'') echo 'Unsafe run name';exit 2;; esac
root="$work/artifacts/$run";host_root="$host_work/artifacts/$run"
if [ -e "$host_root/controller-finished.json" ] || [ -d "$host_root/cases" ]; then echo 'Existing case run is immutable; use a fresh name';exit 2;fi
mkdir -p "$host_root/logs"
tool="$work/src/third_party/hcu/tools/layout_search/benchmark_tle.py"
suite="$work/candidate-validation/suite"
function invoke {
  local phase=$1 op=$2 ordinal=$3 output=$4 python=$5;shift 5
  local log="$host_root/logs/${op}-${ordinal}-${phase}.log" rc=0
  (
    if [ "$phase" != modified-prepare ] && [ "$phase" != inventory ]; then
      exec 9<>/root/lihaide/hard81-new-20261016/validation/gpu.lock
      flock -x 9
      local gpu=/sys/class/drm/renderD128/device
      local busy used total
      busy=$(cat "$gpu/gpu_busy_percent");used=$(cat "$gpu/mem_info_vram_used");total=$(cat "$gpu/mem_info_vram_total")
      if [ "$busy" -ne 0 ] || [ "$((total-used))" -lt 34359738368 ]; then
        printf 'GPU ineligible: busy=%s used=%s total=%s\n' "$busy" "$used" "$total";exit 76
      fi
    fi
    docker exec -i "$container" bash -s -- "$work" "$tool" "$suite" "$phase" "$op" "$ordinal" "$output" "$python" "$@" <<'CONTAINER'
set -eu
work=$1;tool=$2;suite=$3;phase=$4;op=$5;ordinal=$6;output=$7;python=$8;shift 8
source /work/env.sh
export HOME="$work/home" TMPDIR="$work/tmp" PYTHONDONTWRITEBYTECODE=1 FLAGTREE_BACKEND=hcu
export GLUON_OPTIMIZE=1 GLUON_PIPELINE=1 GLUON_BUFFEROPS=1 GLUON_PRESERVE_LAYOUTS=1
export TRITON_CACHE_DIR="$output/jit-cache" TRITON_DUMP_DIR="$output/dump"
mkdir -p "$TRITON_CACHE_DIR"
if [ "$phase" = modified-prepare ]; then export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='';else unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES;fi
exec "$python" -B "$tool" --suite "$suite" --output "$output" --phase "$phase" --operator "$op" --ordinal "$ordinal" "$@"
CONTAINER
  ) >"$log" 2>&1 || rc=$?
  printf '%s\n' "$rc" >"$log.exit-code"
  printf 'phase=%s operator=%s ordinal=%s exit_code=%s log=%s\n' "$phase" "$op" "$ordinal" "$rc" "$log"
  if [ "$rc" -ne 0 ]; then tail -c 3500 "$log";fi
  return "$rc"
}
# Inventory is a CPU-only construction of the exact original formal case list.
if [ ! -f "$host_root/inventory/inventory.json" ]; then
  invoke inventory silu_and_mul_with_clamp 0 "$root/inventory" "$work/venv/bin/python" || exit $?
fi
if docker exec "$container" "$work/venv/bin/python" -c '
import json,sys
from pathlib import Path
d=json.load(open(sys.argv[1]));order={}
for row in d["cases"]:order.setdefault(row["operator"],len(order))
rows=sorted(d["cases"],key=lambda r:(r["ordinal"],order[r["operator"]]))
Path(sys.argv[2]).write_text(json.dumps({"policy":"ordinal-round-robin","cases":rows},indent=2)+"\n")
for row in rows:print(row["operator"],row["ordinal"])
' "$root/inventory/inventory.json" "$root/inventory/execution-schedule.json" >"$host_root/inventory/jobs.txt";then
  mapfile -t jobs <"$host_root/inventory/jobs.txt"
else
  echo 'Cannot construct complete execution schedule';exit 2
fi
if [ "${#jobs[@]}" -eq 0 ];then echo 'Empty formal schedule';exit 2;fi
failed=0;attempted=0
for job in "${jobs[@]}";do
  read -r op ordinal <<<"$job"
  if [ -n "$only" ] && [ "$only" != "$op" ];then continue;fi
  if [ -n "$ordinal_filter" ] && [ "$ordinal_filter" != "$ordinal" ];then continue;fi
  attempted=$((attempted+1));case_root="$root/cases/$op/$(printf '%03d' "$ordinal")"
  upstream_ok=1
  if ! invoke upstream "$op" "$ordinal" "$case_root/upstream" /work/upstream/venv/bin/python;then upstream_ok=0;failed=$((failed+1));fi
  modified_ok=1
  for phase in modified-capture modified-prepare modified-check;do
    if ! invoke "$phase" "$op" "$ordinal" "$case_root/modified" "$work/venv/bin/python";then modified_ok=0;failed=$((failed+1));break;fi
  done
  extra=()
  if [ "$upstream_ok" -eq 1 ] && [ "$modified_ok" -eq 0 ];then extra=(--baseline-only);fi
  if [ "$upstream_ok" -eq 0 ] && [ "$modified_ok" -eq 1 ];then extra=(--modified-only);fi
  if [ "$upstream_ok" -eq 1 ] || [ "$modified_ok" -eq 1 ];then
    if ! invoke performance "$op" "$ordinal" "$case_root/performance" "$work/venv/bin/python" --case-root "$case_root" "${extra[@]}";then failed=$((failed+1));fi
  else
    mkdir -p "$host_root/cases/$op/$(printf '%03d' "$ordinal")/performance"
    printf '{"status":"skipped_both_failed","phase":"performance"}\n' >"$host_root/cases/$op/$(printf '%03d' "$ordinal")/performance/result.json"
  fi
  printf 'completed_cases=%s failures=%s\n' "$attempted" "$failed"
done
printf '{"attempted_cases":%s,"failed_phases":%s,"finished":true}\n' "$attempted" "$failed" >"$host_root/controller-finished.json"
printf 'final_attempted=%s final_failed_phases=%s\n' "$attempted" "$failed"
[ "$failed" -eq 0 ]
