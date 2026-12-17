#!/bin/bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OGB_DATA_ROOT="${OGB_DATA_ROOT:-$REPO_ROOT/data}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_OGB="${1:-0}"
GPU_CIT="${2:-$GPU_OGB}"

mkdir -p "$REPO_ROOT/iterations/iter1/results"

echo "Running Iter 1 P1/P2 Citation experiments on GPU $GPU_CIT..."
CUDA_VISIBLE_DEVICES="$GPU_CIT" "$PYTHON_BIN" "$REPO_ROOT/src/exp_iter1_citation.py" \
    --data_root "$OGB_DATA_ROOT" \
    --out_dir "$REPO_ROOT/iterations/iter1/results"

echo "Running Iter 1 P0 Ogbn-products experiments on GPU $GPU_OGB..."
CUDA_VISIBLE_DEVICES="$GPU_OGB" "$PYTHON_BIN" "$REPO_ROOT/src/exp_iter1_ogbn.py" \
    --data_root "$OGB_DATA_ROOT" \
    --v1_result_dir "$REPO_ROOT/results/ogbn" \
    --out_dir "$REPO_ROOT/iterations/iter1/results"

echo "Generating Iter 1 figures and CSV summaries..."
"$PYTHON_BIN" "$REPO_ROOT/src/analyze_and_plot_iter1.py"
echo "All Iter 1 experiments and plots completed!"
