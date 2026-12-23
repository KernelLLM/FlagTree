#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
include=${TLE_CANN_TEMPLATE_INCLUDE:-../../../../../third_party/ascend/AscendNPU-IR/bishengir/lib/Template/include}
if [[ ! -f "$include/Utils.h" ]]; then
    echo "Set TLE_CANN_TEMPLATE_INCLUDE to the directory containing Utils.h" >&2
    exit 1
fi
bin=$(dirname "$(readlink -f "$(command -v ccec)")")
build() {
    local name=$1 arch=$2
    local flags=(-O2 -std=c++17 -x cce --cce-auto-sync=off --cce-aicore-only
                 --cce-generic-addrspace=off -mllvm -disable-llvm-optzns
                 "--cce-aicore-arch=dav-c220-$arch" --cce-enable-print
                 --cce-enable-sanitizer -I "$include" -emit-llvm -c "$name.cpp")
    ccec "${flags[@]}" -o "$name.normal.bc"
    ccec "${flags[@]}" -cce-enable-mix -mllvm -enable-mix=true -o "$name.mix.bc"
    "$bin/llvm-link" "$name.normal.bc" "$name.mix.bc" -o "$name.bc"
}
build bsnd_cube cube
build reduce vec
