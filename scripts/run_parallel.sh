#!/bin/bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OGB_DATA_ROOT="${OGB_DATA_ROOT:-$REPO_ROOT/data}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "$REPO_ROOT/results/ogbn"

MODEL="$1"
shift || true
GPUS=("$@")

if [ -z "$MODEL" ] || [ ${#GPUS[@]} -eq 0 ]; then
    echo "Usage: bash scripts/run_parallel.sh <mlp|gcn_sparse|cluster_gcn|sage|decoupled_ppr|decoupled_ppr_nogate> <gpu_ids...>"
    echo "Example: bash scripts/run_parallel.sh decoupled_ppr 0 1 2 3 4"
    exit 1
fi

EXTRA_ARGS=""
if [ "$MODEL" = "gcn_sparse" ]; then
    EXTRA_ARGS="--hidden_dim 128 --epochs 200 --eval_every 40 --lr 0.01"
elif [ "$MODEL" = "mlp" ]; then
    EXTRA_ARGS="--hidden_dim 256 --epochs 30 --eval_every 5 --lr 0.003"
elif [ "$MODEL" = "decoupled_ppr" ] || [ "$MODEL" = "decoupled_ppr_nogate" ]; then
    EXTRA_ARGS="--hidden_dim 256 --epochs 30 --eval_every 5 --lr 0.003 --K 10"
elif [ "$MODEL" = "sage" ]; then
    EXTRA_ARGS="--hidden_dim 256 --epochs 20 --eval_every 5 --lr 0.003"
elif [ "$MODEL" = "cluster_gcn" ]; then
    EXTRA_ARGS="--hidden_dim 256 --epochs 30 --eval_every 10 --lr 0.003"
fi

for i in "${!GPUS[@]}"; do
    GPU="${GPUS[$i]}"
    echo "Launching $MODEL (seed=$i) on GPU $GPU..."
    CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" "$REPO_ROOT/src/train_ogbn.py" \
        --model "$MODEL" --seed "$i" $EXTRA_ARGS --use_cs --save_probs \
        --data_root "$OGB_DATA_ROOT" --result_dir "$REPO_ROOT/results/ogbn" \
        > "$REPO_ROOT/results/ogbn/${MODEL}_s${i}.log" 2>&1 &
done
wait
echo "All parallel runs for $MODEL completed."
