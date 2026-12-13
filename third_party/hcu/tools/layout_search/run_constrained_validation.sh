#!/usr/bin/env bash
# Container-side serial validation; all independent stages retain exit codes.
# Never execute kernels here. Numeric validation uses the separate GPU-lock driver.
set -uo pipefail
work=${1:-/work/layout-search-20261025}
output=${2:-$work/artifacts/constrained-$(date +%Y%m%dT%H%M%S)}
mkdir -p "$output"
printf '%s\n' "$output" > "$work/logs/current-constrained"
failed=0
run_stage() {
  local stage=$1 rc; shift
  if "$@" >"$output/$stage.log" 2>&1; then rc=0; else rc=$?; failed=1; fi
  printf 'stage=%s exit_code=%s log=%s\n' "$stage" "$rc" "$output/$stage.log" | tee -a "$output/status.txt"
  printf '%s\n' "$rc" > "$output/$stage.exit-code"
  return "$rc"
}
source /work/setup/build-env.sh
export HOME="$work/home" TMPDIR="$work/tmp"
jobs=${HCU_LAYOUT_BUILD_JOBS:-2}
if [[ ! "$jobs" =~ ^[12]$ ]]; then printf 'Build parallelism must be 1 or 2 to avoid OOM\n' >&2; exit 2; fi
if ! run_stage build ninja -C "$work/build" -j"$jobs" libtriton.so triton-opt; then
  printf 'exit_code=1\noutput=%s\n' "$output" > "$output/final-status"
  exit 1  # Do not test a stale native binary.
fi
source /work/env.sh
export HOME="$work/home" TMPDIR="$work/tmp" TRITON_CACHE_DIR="$work/cache-constrained"
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
py="$work/venv/bin/python"
tools="$work/src/third_party/hcu/tools/layout_search"
run_stage cpu "$py" -B -m unittest discover -s "$work/src/third_party/hcu/python/test/layout_search" -p 'test_candidate*.py' || :
run_stage native "$py" -B "$tools/native_catalog_smoke.py" --output "$output/native-results.json" || :
run_stage geometry "$py" -B "$tools/native_candidate_space_smoke.py" --output "$output/geometry" || :
run_stage representative "$py" -B "$tools/probe_domain_coverage.py" \
  --request "$work/candidate-validation/representative-request.json" --output "$output/representative" \
  --candidate-mode --lower-matches --max-plans 0 --require-reference-coverage || :
if [ -n "${HCU_LAYOUT_SANITY_REQUEST:-}" ]; then
  run_stage sanity "$py" -B "$tools/probe_domain_coverage.py" \
    --request "$HCU_LAYOUT_SANITY_REQUEST" --output "$output/sanity" \
    --candidate-mode --lower-matches --max-plans 0 --require-reference-coverage || :
fi
if [ "${HCU_LAYOUT_SKIP_FORMAL:-0}" != 1 ]; then
run_stage formal "$py" -B "$tools/probe_domain_coverage.py" \
  --request "$work/candidate-validation/formal-request.json" --output "$output/formal" \
  --candidate-mode --lower-matches --max-plans 0 --require-reference-coverage || :
fi
printf 'exit_code=%s\noutput=%s\n' "$failed" "$output" | tee "$output/final-status"
exit "$failed"
