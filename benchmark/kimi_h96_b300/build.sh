#!/usr/bin/env bash
# The production three-stage kernel and two-stage control use the same flags.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
cd "$here/../.."
test -f csrc/cutlass/include/cutlass/cutlass.h || {
    echo 'Run git submodule update --init csrc/cutlass first' >&2
    exit 1
}

nvcc --version
kernel=csrc/sm100/prefill/sparse/fwd_for_small_topk/head128/instantiations/phase1_prefill_k576.cu
flags=(-std=c++20 -O3 -DNDEBUG --expt-relaxed-constexpr --expt-extended-lambda
       --use_fast_math -cudart shared -Xcompiler=-fPIC -Icsrc -Icsrc/kerutils/include
       -Icsrc/sm90 -Icsrc/cutlass/include -Icsrc/cutlass/tools/util/include
       -gencode 'arch=compute_100f,code=[sm_100f,compute_100f]')
for src in "$kernel" "$here/launch.cu"; do
    name=$(basename "$src" .cu)
    nvcc "${flags[@]}" --keep --keep-dir "$out" -Xptxas=-v,--warn-on-spills \
        -c "$src" -o "$out/$name.o"
    for op in 'tcgen05.mma.cta_group::2' 'tcgen05.cp.cta_group::2' 'tile::gather4'; do
        grep -Fq "$op" "$out/$name"*.ptx || { echo "$name missing $op" >&2; exit 1; }
        echo "$name: found $op"
    done
done
nvcc -shared -cudart shared "$out/phase1_prefill_k576.o" "$out/launch.o" -o "$out/libkimi_h96.so"
