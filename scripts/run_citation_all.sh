#!/bin/bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OGB_DATA_ROOT="${OGB_DATA_ROOT:-$REPO_ROOT/data}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${1:-0}"

export CUDA_VISIBLE_DEVICES="$GPU"
mkdir -p "$REPO_ROOT/results/citation"
PY="$PYTHON_BIN $REPO_ROOT/src/train_citation.py --data_root $OGB_DATA_ROOT --result_dir $REPO_ROOT/results/citation"

for DS in Cora CiteSeer; do
    echo "================ $DS Baselines ================"
    $PY --dataset "$DS" --model mlp --tag mlp --use_cs
    $PY --dataset "$DS" --model node2vec --tag node2vec --n2v_epochs 100
    $PY --dataset "$DS" --model gcn --tag gcn_nobn
    $PY --dataset "$DS" --model gcn --tag gcn_bn --use_bn
    $PY --dataset "$DS" --model sage --tag sage_nobn
    $PY --dataset "$DS" --model sage --tag sage_bn --use_bn
    $PY --dataset "$DS" --model gat --tag gat

    echo "================ $DS Innovation A: AdaptivePPRGNN ================"
    $PY --dataset "$DS" --model ppr_gnn --tag ppr_K10_a01 --K 10 --alpha 0.1 --prop_dropout 0.2 --hop_lr 0.01
    $PY --dataset "$DS" --model ppr_gnn --tag ppr_K10_a015_pd05 --K 10 --alpha 0.15 --prop_dropout 0.5 --dropout 0.6 --hop_lr 0.005

    echo "================ $DS Oversmoothing Ablation ================"
    for L in 2 4 8 16; do
        $PY --dataset "$DS" --model gcn --num_layers "$L" --tag "gcn_L${L}"
    done
    for K in 2 5 10 20; do
        $PY --dataset "$DS" --model ppr_gnn --K "$K" --alpha 0.1 --prop_dropout 0.2 --tag "ppr_K${K}"
    done

    echo "================ $DS Innovation B: DualGraphGNN & Ablations ================"
    $PY --dataset "$DS" --model gcn_struct --tag gcn_struct
    $PY --dataset "$DS" --model dual_graph --no_struct_feats --knn_k 10 --tag dual_knn_only
    $PY --dataset "$DS" --model dual_graph --knn_k 10 --tag dual_full_k10
    $PY --dataset "$DS" --model dual_graph --knn_k 15 --tag dual_full_k15
done
echo "All citation experiments finished!"
