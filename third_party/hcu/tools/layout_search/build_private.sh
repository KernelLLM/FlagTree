#!/usr/bin/env bash
# Build only this task's source/env. Never replace the established dev Pythons.
set -euo pipefail
work=${HCU_LAYOUT_WORK_DIR:-/work/layout-search-20261025}
mkdir -p "$work"/{logs,home,tmp,cache,build}
log="$work/logs/build-$(date +%Y%m%dT%H%M%S).log"
printf '%s\n' "$log" > "$work/logs/current-build-log"
status_file="$work/build-status"
printf 'state=running\nlog=%s\n' "$log" > "$status_file"
finish() { rc=$?; printf 'exit_code=%s\nlog=%s\n' "$rc" "$log" > "$status_file"; }
trap finish EXIT
exec >"$log" 2>&1
printf 'phase=environment\n'
source /work/setup/build-env.sh
export HOME="$work/home" TMPDIR="$work/tmp"
export FLAGTREE_BACKEND=hcu
export TRITON_BUILD_DIR="$work/build" TRITON_CACHE_DIR="$work/cache"
export MAX_JOBS=${HCU_LAYOUT_BUILD_JOBS:-2}
export TRITON_PARALLEL_LINK_JOBS=1
unset FLAGTREE_WHEEL_VERSION
src="$work/src"
if [ ! -e "$src/third_party/nvidia/backend/include" ]; then
  ln -s /work/deps/cuda-headers/include "$src/third_party/nvidia/backend/include"
fi
if [ ! -x "$work/venv/bin/python" ]; then
  python3 -m virtualenv --system-site-packages --no-download "$work/venv"
fi
py="$work/venv/bin/python"
"$py" -m pip install --no-index --no-deps --find-links=/work/deps/wheels pybind11-stubgen==2.5.5
printf 'phase=configure\n'
cmake -S "$src" -B "$work/build" -G Ninja \
  -DCMAKE_MAKE_PROGRAM=/usr/local/bin/ninja \
  -DCMAKE_BUILD_TYPE=TritonRelBuildWithAsserts \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DLLVM_ENABLE_WERROR=ON \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$src/python/triton/_C" \
  -DTRITON_WHEEL_DIR="$src/python/triton" \
  -DTRITON_BUILD_PYTHON_MODULE=ON -DEDITABLE_MODE=ON \
  -DFLAGTREE_BACKEND=hcu -DTRITON_CODEGEN_BACKENDS=hcu \
  -DTRITON_BUILD_PROTON=OFF -DTRITON_BUILD_FLAGPRISM=OFF -DTRITON_BUILD_UT=OFF \
  -DTRITON_PARALLEL_LINK_JOBS=1 \
  -DPython3_EXECUTABLE="$py" -DPython3_INCLUDE_DIR=/usr/include/python3.10 \
  -Dpybind11_DIR="$("$py" -c 'import pybind11; print(pybind11.get_cmake_dir())')" \
  -DLLVM_INCLUDE_DIRS="$LLVM_INCLUDE_DIRS" -DLLVM_LIBRARY_DIR="$LLVM_LIBRARY_DIR" \
  -DLLVM_SYSPATH="$LLVM_SYSPATH" \
  -DCUPTI_INCLUDE_DIR=/work/deps/cuda-headers/include \
  -DROCTRACER_INCLUDE_DIR=/opt/dtk/include -DJSON_INCLUDE_DIR=/work/deps/json/include
printf 'phase=tablegen\n'
cmake --build "$work/build" --target TleTableGen TritonTLETransformsIncGen TritonNvidiaGPUOpInterfacesIncGen -j"$MAX_JOBS"
printf 'phase=editable-build\n'
cd "$src"
"$py" -m pip install --no-index --no-deps --no-build-isolation --editable . --verbose
printf 'phase=identity\n'
"$py" -c 'import sys, triton, triton._C.libtriton as native; print(sys.executable); print(triton.__file__); print(native.__file__)'
printf 'phase=finished\n'
