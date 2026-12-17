#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-python3}
for arg in "$@"; do
    case "$arg" in --dry-run|--help|-h) exec "$python" "$here/bench.py" "$@" ;; esac
done

case "${GPUS:-1}" in
    1) launcher=("$python") ;;
    8) launcher=("$python" -m torch.distributed.run --standalone --nproc-per-node=8) ;;
    *) echo 'GPUS must be 1 or 8' >&2; exit 2 ;;
esac
if [[ -n "${VGPU_GPU:-}" || -n "${VGPU_SHIM_DIR:-}" ]]; then
    echo 'Use a real B300 for timing. The simulator workflow only checks numerics.' >&2
    exit 1
fi

build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
bash "$here/build.sh" "$build"
export KIMI_BENCH_LIB="$build/libkimi_h96.so"
KIMI_BENCH_COMMIT=$(git -C "$here" rev-parse HEAD 2>/dev/null || echo unknown)
KIMI_BENCH_NVCC=$(nvcc --version | tail -n 2)
KIMI_BENCH_DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u || echo unknown)
export KIMI_BENCH_COMMIT KIMI_BENCH_NVCC KIMI_BENCH_DRIVER
cuda_root=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
export LD_LIBRARY_PATH="$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"${launcher[@]}" "$here/bench.py" "$@"
