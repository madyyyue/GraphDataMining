#!/usr/bin/env bash
set -euo pipefail

# Run all 4 factorial variants of Improvement 1 (5 seeds each) across 2 GPUs (default: GPU 0 and GPU 1)
GPU_A="${1:-0}"
GPU_B="${2:-$GPU_A}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
OUT_DIR="$REPO_ROOT/iterations/iter3_imp1/results"
mkdir -p "$OUT_DIR"

if [ "$GPU_A" = "$GPU_B" ]; then
    OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES="$GPU_A" \
        python "$REPO_ROOT/src/exp_iter3_imp1.py" --modes rw_l2 rw_nol2 sym_l2 dual_l2 --out_dir "$OUT_DIR"
else
    OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES="$GPU_A" \
        python "$REPO_ROOT/src/exp_iter3_imp1.py" --modes rw_l2 rw_nol2 --out_dir "$OUT_DIR" > "$OUT_DIR/gpuA.log" 2>&1 &
    PID_A=$!
    OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES="$GPU_B" \
        python "$REPO_ROOT/src/exp_iter3_imp1.py" --modes sym_l2 dual_l2 --out_dir "$OUT_DIR" > "$OUT_DIR/gpuB.log" 2>&1 &
    PID_B=$!
    wait "$PID_A" "$PID_B"
fi
echo "All Improvement 1 experiments finished. Results saved to $OUT_DIR"
