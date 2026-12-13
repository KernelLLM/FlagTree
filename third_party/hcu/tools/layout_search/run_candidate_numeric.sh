#!/usr/bin/env bash
# HOST-side serial numeric validation. CPU prepare never owns the GPU lock.
set -uo pipefail
if [ "$#" -lt 4 ]; then
  printf 'usage: bash %s WORK_CONTAINER_PATH CONTEXT_CONTAINER_PATH MODE OPERATOR [CASE]\n' "$0" >&2
  exit 2
fi
work=$1; context=$2; mode=$3; operator=$4; case_filter=${5:-}
container=${HCU_CANDIDATE_CONTAINER:-tle-dev-lihaide-20261023}
case "$mode" in capture|prepare|run) ;; *) exit 2 ;; esac
if [ "$mode" != prepare ]; then
  lock=/root/lihaide/hard81-new-20261016/validation/gpu.lock
  exec 9<>"$lock"
  printf 'waiting_for_existing_gpu_lock=%s\n' "$lock"
  flock -x 9
  gpu=/sys/class/drm/renderD128/device
  busy=$(cat "$gpu/gpu_busy_percent")
  used=$(cat "$gpu/mem_info_vram_used")
  total=$(cat "$gpu/mem_info_vram_total")
  printf 'numeric_only=true device=%s busy=%s vram_used=%s vram_total=%s\n' "$(readlink -f "$gpu")" "$busy" "$used" "$total"
  # No timing/perf experiment and no reset of resident foreign contexts. Require
  # an idle execution engine and ample headroom for the original formal oracle.
  if [ "$busy" -ne 0 ] || [ "$((total-used))" -lt 34359738368 ]; then
    printf 'GPU is not eligible for numeric validation; no kernels executed\n'
    exit 76
  fi
fi
docker exec -i "$container" bash -s -- "$work" "$context" "$mode" "$operator" "$case_filter" <<'CONTAINER'
set -u
work=$1; context=$2; mode=$3; operator=$4; case_filter=$5
source /work/env.sh
export HOME="$work/home" TMPDIR="$work/tmp" TRITON_CACHE_DIR="$work/cache" FLAGTREE_BACKEND=hcu
export PYTHONDONTWRITEBYTECODE=1
if [ "$mode" = prepare ]; then
  export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
else
  unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
fi
export GLUON_OPTIMIZE=1 GLUON_PIPELINE=1 GLUON_BUFFEROPS=1 GLUON_PRESERVE_LAYOUTS=1
log="$context/numeric-$mode-$operator.log"
extra=(); if [ -n "$case_filter" ]; then extra=(--case "$case_filter"); fi
if "$work/venv/bin/python" "$work/src/third_party/hcu/tools/layout_search/validate_candidate_witnesses.py" \
    --request "$context/request.json" --coverage "$context" --suite "$work/candidate-validation/suite" \
    --output "$context/checks-$operator" --mode "$mode" --only "$operator" "${extra[@]}" >"$log" 2>&1; then
  rc=0
else
  rc=$?
fi
printf 'exit_code=%s\nlog=%s\n' "$rc" "$log"
if [ "$rc" -ne 0 ]; then tail -c 3500 "$log"; fi
exit "$rc"
CONTAINER
