#!/usr/bin/env bash
# Run from any directory inside a Linux environment with the CUDA toolkit
# and PantheonSim installed. Run the compiled machine code on the B300 profile.
set -euo pipefail
cd "$(dirname "$0")/../.."
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT

kernel=csrc/sm100/prefill/sparse/fwd_for_small_topk/head128/instantiations/phase1_prefill_k576.cu
test -f csrc/cutlass/include/cutlass/cutlass.h || {
    echo 'Run git submodule update --init csrc/cutlass first' >&2
    exit 1
}
nvcc --version
vgpu info --gpu nvidia/b300
flags=(-std=c++20 -O3 -DNDEBUG --expt-relaxed-constexpr --expt-extended-lambda
       --use_fast_math -cudart shared -Icsrc -Icsrc/kerutils/include -Icsrc/sm90
       -Icsrc/cutlass/include -Icsrc/cutlass/tools/util/include
       -gencode 'arch=compute_100f,code=[sm_100f,compute_100f]')

# Assemble the actual sm_100f image too. Keep the PTX to verify the fast path
# was emitted before the simulation starts, even on a CPU-only runner.
nvcc "${flags[@]}" --keep --keep-dir "$build" -Xptxas=-v,--warn-on-spills \
    -c "$kernel" -o "$build/h96.o"
for op in 'tcgen05.mma.cta_group::2' 'tcgen05.cp.cta_group::2' 'tile::gather4'; do
    grep -Fq "$op" "$build"/*.ptx || { echo "Missing PTX instruction $op" >&2; exit 1; }
    echo "Found $op"
done
nvcc "${flags[@]}" tests/pantheonsim/kimi_h96.cu "$build/h96.o" -o "$build/kimi_h96"
# The 0.2.3 PTX parser rejects an nvcc 13.0 mov in this translation unit.
# Require the native instruction engine and log the selected cubin.
VGPU_SASS=1 VGPU_SASS_LOG=1 timeout --kill-after=15s 12m vgpu run --gpu nvidia/b300 "$build/kimi_h96" \
    2>&1 | tee "$build/trace.log"
# A launcher that swallows an error or skips execution cannot report success.
grep -Fq '[vgpu] running SASS:' "$build/trace.log"
grep -Fxq 'PASS Kimi H96 B300 (7 cases)' "$build/trace.log"
