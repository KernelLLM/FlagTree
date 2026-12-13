#!/usr/bin/env bash
# Build/install only our task's wheel in an independent venv, fully offline.
set -euo pipefail
source /work/setup/build-env.sh
w=${HCU_LAYOUT_WORK_DIR:-/work/layout-search-20261025}
run="$w/artifacts/independent-wheel-$(date +%Y%m%dT%H%M%S)"
mkdir -p "$run/wheels"
printf '%s\n' "$run" > "$w/logs/current-independent-wheel"
export HOME="$w/home" TMPDIR="$w/tmp" TRITON_CACHE_DIR="$w/cache"
export FLAGTREE_BACKEND=hcu TRITON_OFFLINE_BUILD=1
export TRITON_BUILD_DIR="$w/build" TRITON_WHEEL_DIR="$w/src/python/triton"
export MAX_JOBS=${HCU_LAYOUT_BUILD_JOBS:-2} TRITON_PARALLEL_LINK_JOBS=1
case "$MAX_JOBS" in 1|2) ;; *) echo "Build concurrency must be 1 or 2" >&2; exit 2;; esac
export TRITON_BUILD_PROTON=OFF TRITON_BUILD_FLAGPRISM=OFF TRITON_BUILD_UT=OFF
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
unset FLAGTREE_WHEEL_VERSION
finish() { rc=$?; printf 'exit_code=%s\noutput=%s\n' "$rc" "$run" > "$run/final-status"; }
trap finish EXIT
"$w/venv/bin/python" -m pip wheel --no-index --no-deps --no-build-isolation --verbose \
  --wheel-dir "$run/wheels" "$w/src" >"$run/build.log" 2>&1
python3 -m virtualenv --system-site-packages --no-download "$run/venv" >"$run/venv.log" 2>&1
wheels=("$run"/wheels/*.whl)
if [ "${#wheels[@]}" -ne 1 ]; then printf 'Expected one compiler wheel\n'; exit 2; fi
"$run/venv/bin/python" -m pip install --no-index --no-deps "${wheels[0]}" >"$run/install.log" 2>&1
mkdir -p "$run/empty-cwd"; cd "$run/empty-cwd"
"$run/venv/bin/python" -I -B "$w/src/third_party/hcu/tools/layout_search/independent_wheel_probe.py" \
  --installation-root "$run/venv" --source-root "$w/src" --output "$run/result.json" >"$run/probe.log" 2>&1
printf 'output=%s\n' "$run"
cat "$run/probe.log"
