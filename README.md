# GraphDataMining — Cross-Scale Semi-Supervised Node Classification

> **Course Project — Algorithm for Big Data (Section 5: Graph Data Mining)**  
> **Tasks**: Citation Benchmarks (**Cora** & **CiteSeer**, 10-seed) + Million-Scale Graph Benchmark (**Ogbn-products**, 2.45M nodes / 61.9M edges, 5-seed with official OGB `Evaluator`)

## Key Highlights & Results

- **Innovation A — Adaptive Multi-Hop PPR GNN (`AdaptivePPRGNN` & `DecoupledAdaptivePPR`)**:
  - **Cora**: Achieves **`83.42% ± 0.59%`** Test Accuracy (best overall, surpassing `GAT` 83.02% and `GCN` 81.35%), completely immune to over-smoothing at $K=20$ hops (whereas 16-layer `GCN` collapses to 24.99%).
  - **Ogbn-products**: CPU sparse precomputation + GPU-resident training features (`~0.86 GB`) achieves **18×–57.5× faster** training (`0.65–2.05 s/ep` vs. `GraphSAGE` `37.56 s/ep`) with only **`2.05 GB`** peak training VRAM; node-level attention gating improves over global weights (`77.60%` vs. `76.83%`).
  - **Iter 3 Improvement 1 (Per-Hop Node L2 Row Normalization & Row-Stochastic Operators)**: Eliminates cross-degree feature norm shift between Top-8% popular training hubs and Bottom-90% long-tail test nodes with **zero extra parameters**, boosting standalone `DecoupledAdaptivePPR` from `77.60%` to **`80.57% ± 0.10%`** (`sym_l2`, `+2.97%`, `+C&S`: **`81.44% ± 0.14%`**) and **`80.37% ± 0.28%`** (`rw_l2`, `+2.77%`), cleanly surpassing `GraphSAGE` (`79.29%`) by **+1.28%**.
  - **[M32 + L2](iterations/iter3_m32/)** retains 11 scales through hop 32. In a matched five-seed study, test accuracy rose from 77.51% to 80.43% with row normalization and to **80.78% ± 0.19%** with wider propagation. In a separate fusion study, node gating scored 80.63% versus 80.67% for global weights. Run `python -m src.exp_m32` from the repository root.
- **Innovation B — Structural Prior & SVD k-NN Dual-Graph Gated Fusion (`DualGraphGNN`)**:
  - Improves Cora over `GCN` by **+0.80%** (`82.15% ± 0.62%`), outperforms `GCN`/`GAT` on CiteSeer sparse leaf nodes (`deg=1`, n=367: **`67.03%`**), and demonstrates that 16D community SVD mean features (`CommMean`) recover +1.73% over high-dimensional sparse Louvain one-hot encodings.
- **Innovation C — Symmetrically Normalized Correct & Smooth (`C&S`) & Cross-Paradigm Ensemble**:
  - Uses $S = D^{-1/2} A D^{-1/2}$ diffusion (`<3 s` on GPU) to boost `MLP` on `ogbn-products` from `58.52%` to **`83.35% ± 0.06%`** (+24.83%).
  - **Controlled Overfitting Ablation**: Proves that suppressing training overfitting (`dropout=0.65, wd=1e-4, label_smoothing=0.1`) expands C&S gain on `DecoupledAdaptivePPR` from +1.79% to **+5.92%** (`80.30% ± 0.08%`).
  - **Zero-Retrain Cross-Paradigm Ensemble (`0.7 MLP + 0.3 DecoupledAdaptivePPR + C&S`)**: Achieves **`83.44% ± 0.11%`** Test Accuracy (Val **`91.71% ± 0.08%`**), outperforming all standalone baselines and pure `MLP + C&S` on both validation and test sets.

### Summary Table — Ogbn-products (5 Seeds, Official OGB Evaluator)

| Model | Base Train (%) | Base Val (%) | Base Test (%) | +C&S Test (%) | C&S Gain | Epoch Time | Train Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MLP` (Level 0) | 74.62 ± 0.36 | 72.66 ± 0.32 | 58.52 ± 0.32 | 83.35 ± 0.06 | +24.83% | 3.44 s | 0.04 GB |
| `GCN-Sparse` (h=128) | 92.97 ± 0.05 | 91.63 ± 0.08 | 76.56 ± 0.17 | 79.96 ± 0.36 | +3.40% | **0.41 s** | 17.78 GB |
| `DecoupledPPR` (No Gate) | 94.22 ± 0.14 | 92.36 ± 0.11 | 76.83 ± 0.74 | 78.76 ± 0.50 | +1.92% | 0.60 s | 2.04 GB |
| `DecoupledPPR` (Node Gate, v1) | 94.59 ± 0.14 | 92.59 ± 0.13 | 77.60 ± 0.34 | 79.39 ± 0.33 | +1.79% | 0.65 s | 2.05 GB |
| `Reg-DecoupledPPR` (Strong Reg) | 92.15 ± 0.07 | 91.20 ± 0.03 | 74.38 ± 0.63 | 80.30 ± 0.08 | +5.92% | 0.65 s | 2.05 GB |
| `Cluster-GCN` (METIS) | 92.17 ± 0.14 | 91.18 ± 0.10 | 78.40 ± 0.90 | 79.86 ± 0.90 | +1.47% | 3.20 s | 2.81 GB |
| `GraphSAGE` (NeighborLoader) | 93.86 ± 0.09 | 92.16 ± 0.07 | 79.29 ± 0.49 | 80.36 ± 0.39 | +1.07% | 37.56 s | 4.91 GB |
| **`DecoupledPPR + Imp1 (rw_l2)`** | 95.18 ± 0.19 | 92.66 ± 0.10 | 80.37 ± 0.28 | 81.31 ± 0.14 | +0.94% | 2.12 s | 2.05 GB |
| **`DecoupledPPR + Imp1 (sym_l2)`** | 95.25 ± 0.23 | **92.80 ± 0.09** | **80.57 ± 0.10** | **81.44 ± 0.14** | +0.87% | 2.05 s | 2.05 GB |
| [DecoupledPPR + M32 + L2](iterations/iter3_m32/) | — | 92.87 ± 0.11 | **80.78 ± 0.19** | — | — | 1.60 s | 1.28 GiB (incl. validation) |
| **`0.7 MLP + 0.3 PPR` (Ensemble)** | — | — | 71.48 ± 0.26 | **83.44 ± 0.11** | +11.96% | 0 s (zero-retrain) | 2.05 GB |

---

## Repository Structure

```text
GraphDataMining/
├── models/
│   ├── baselines.py                   # MLP, GCN (use_bn & pre-norm SparseTensor), GraphSAGE (layer-wise inference), GAT
│   ├── ppr_gnn.py                     # Innovation A: AdaptivePPRGNN + precompute_ppr_features + DecoupledAdaptivePPR
│   ├── dual_graph.py                  # Innovation B: Structural priors + SVD k-NN DualGraphGNN
│   └── correct_smooth.py              # Innovation C: Symmetrically normalized Correct & Smooth
├── src/
│   ├── train_citation.py              # Cora & CiteSeer training/evaluation entry point
│   ├── train_ogbn.py                  # Ogbn-products training/evaluation entry point (OGB Evaluator)
│   ├── eval_cs_saved.py               # Unified normalized C&S evaluation on saved probabilities
│   ├── exp_iter1_ogbn.py              # Iter 1 P0: C&S scale fairness, cross-paradigm ensemble, overfitting ablation
│   ├── exp_iter1_citation.py          # Iter 1 P1/P2: CiteSeer degree slicing, struct ablation, small-graph C&S, t-SNE
│   ├── analyze_and_plot.py            # Aggregate v1 CSVs and generate v1 figures
│   ├── analyze_and_plot_iter1.py      # Aggregate Iter 1 CSVs and generate 7 refined 300 DPI figures
│   └── exp_iter3_imp1.py              # Iter 3: Controlled 2x2 + dual-operator 5-seed ablation of Improvement 1
├── scripts/
│   ├── run_citation_all.sh            # Run full 10-seed Cora & CiteSeer suite
│   ├── run_parallel.sh                # Multi-GPU parallel runner for Ogbn-products
│   ├── run_iter1_all.sh               # One-click runner for all Iter 1 experiments & figures
│   └── run_iter3_imp1.sh              # One-click runner for Iter 3 Improvement 1 5-seed ablations
├── results/                           # [v1] JSON & CSV experiment summaries
├── figures/                           # [v1] 5 baseline figures
├── report.md                          # [v1] Initial experiment report
├── iterations/
│   ├── iter1/
│   │   ├── results/                   # [Iter 1] Extended ablation, fairness, ensemble, & t-SNE results
│   │   ├── figures/                   # [Iter 1] 7 publication-grade 300 DPI figures
│   │   ├── report_iter1.md            # [Iter 1] Final refined experiment report
│   │   └── Section5_Graph_Data_Mining_Presentation.pptx  # 13-slide defense presentation
│   └── iter3_imp1/
│       ├── results/                   # [Iter 3] 5-seed JSON summaries & per-seed logs for rw_nol2, rw_l2, sym_l2, dual_l2
│       └── report_iter3_imp1.md       # [Iter 3] Controlled Improvement 1 experiment & mechanism report
├── requirements.txt                   # Verified core dependencies (PyTorch 2.5.1+cu121 / PyG 2.8.1 / OGB 1.3.6)
└── .gitignore
```

---

## Quick Start & Reproduction

### 1. Environment Setup (Python 3.10+, CUDA 12.1)

```bash
python3 -m venv venv
source venv/bin/activate

# Install PyTorch (CUDA 12.1)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# Install PyG compiled extensions matching PyTorch 2.5.1 + cu121
pip install pyg_lib torch_scatter torch_sparse torch_cluster \
    -f https://data.pyg.org/whl/torch-2.5.1+cu121.html

# Install remaining dependencies
pip install -r requirements.txt
```

> **Tip**: Set `export OGB_DATA_ROOT=/path/to/data` if your datasets (`Cora`, `CiteSeer`, `ogbn_products`) are stored outside `./data`.

### 2. Run Citation Benchmarks (Cora & CiteSeer, 10 Seeds)

```bash
# Single model example
python src/train_citation.py --dataset Cora --model ppr_gnn --K 10 --alpha 0.1 --num_seeds 10

# Full 10-seed benchmark, BN ablation, oversmoothing curve, and Innovation A/B ablations (on GPU 0)
bash scripts/run_citation_all.sh 0
```

### 3. Run Ogbn-products Benchmarks (5 Seeds, Multi-GPU Parallel)

```bash
# Single model example
python src/train_ogbn.py --model decoupled_ppr --seed 0 --epochs 30 --K 10 --use_cs --save_probs

# Multi-GPU parallel 5-seed runs (pass free GPU IDs)
for M in mlp decoupled_ppr decoupled_ppr_nogate gcn_sparse cluster_gcn sage; do
    bash scripts/run_parallel.sh $M 0 1 2 3 4
done

# Unified symmetrically normalized C&S evaluation
python src/eval_cs_saved.py
```

### 4. Run Iter 1 Ablations & Generate All Figures

```bash
# Run P0 (Ogbn-products) & P1/P2 (Citation) Iter 1 experiments and regenerate all 7 figures
bash scripts/run_iter1_all.sh 0 0

# Or regenerate figures directly from committed JSON/CSV results
python src/analyze_and_plot_iter1.py
```

### 5. Run Iter 3 Improvement 1 (`DecoupledAdaptivePPR` Operator & Per-Hop L2 Norm)

```bash
# Single seed via train_ogbn.py with Improvement 1 enabled (sym + L2 norm -> ~80.57% Base Test)
python src/train_ogbn.py --model decoupled_ppr --epochs 30 --K 10 --prop_mode sym --l2_norm --use_cs

# Full 5-seed 4-variant controlled ablation (rw_l2, rw_nol2, sym_l2, dual_l2) across 2 GPUs (e.g. GPU 0 & 1)
bash scripts/run_iter3_imp1.sh 0 1
```
