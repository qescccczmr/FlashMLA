#!/usr/bin/env bash
# Run from any directory inside a Linux environment with the CUDA toolkit
# and PantheonSim installed. Run the compiled machine code on the B300 profile.
set -euo pipefail
cd "$(dirname "$0")/../.."
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT

vgpu info --gpu nvidia/b300
bash benchmark/kimi_h96_b300/build.sh "$build"
nvcc -std=c++20 -O3 -cudart shared -Icsrc -Icsrc/cutlass/include -arch=sm_100f \
    tests/pantheonsim/kimi_h96.cu -L"$build" -lkimi_h96 -o "$build/kimi_h96"
export LD_LIBRARY_PATH="$build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# The 0.2.3 PTX parser rejects an nvcc 13.0 mov in this translation unit.
# Require the native instruction engine and log the selected cubin.
VGPU_SASS=1 VGPU_SASS_LOG=1 timeout --kill-after=15s 12m vgpu run --gpu nvidia/b300 "$build/kimi_h96" \
    2>&1 | tee "$build/trace.log"
# A launcher that swallows an error or skips execution cannot report success.
grep -Fq '[vgpu] running SASS:' "$build/trace.log"
grep -Fxq 'PASS Kimi H96 B300 (7 inputs, 13 comparisons)' "$build/trace.log"
