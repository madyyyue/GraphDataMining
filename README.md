# GraphDataMining — Cross-Scale Semi-Supervised Node Classification

> **Course Project — Algorithm for Big Data (Section 5: Graph Data Mining)**  
> **Tasks**: Citation Benchmarks (**Cora** & **CiteSeer**, 10-seed) + Million-Scale Graph Benchmark (**Ogbn-products**, 2.45M nodes / 61.9M edges, 5-seed with official OGB `Evaluator`)

---

## Final Report Guide (*Multi-Hop Node Classification Across Graph Scales*)

To match the 5-page ACM report (**Semantic Paths and Per-Hop Feature Normalization**), start directly with the two primary experimental packages below. Both focus on standalone multi-hop propagation architectures without test-time label diffusion, and each includes self-contained unit tests, per-seed CSV/JSON logs, and sub-group diagnostics:

| Task & Dataset | Final Report Method | Key Finding (Report Tables 2–6) | Core Code & Sub-Report | Quick Verification / Reproduction |
| :--- | :--- | :--- | :--- | :--- |
| **Task 1 (Basic)**<br>`Cora` & `CiteSeer`<br>*(10 seeds, Planetoid public split)* | **Dual-Graph `AdaptivePPRGNN`**<br>Shared MLP encoder & learnable hop weights; separate citation ($S_c^k H$) and cosine semantic ($S_s^k H$) class-score propagation | **CiteSeer**: `71.01% → 72.46%` (`+1.45` pts; **`+3.35` pts** on the 310 test nodes disconnected from training components, accounting for 72% of net gain).<br>**Cora**: `83.44%` (citation-only) vs. `83.41%` (dual; only 59 unreachable test nodes). | • Model: [`models/dual_adaptive_ppr.py`](models/dual_adaptive_ppr.py)<br>• Runner: [`src/train_dual_ppr.py`](src/train_dual_ppr.py)<br>• Report & CSVs: [`iterations/dual_ppr/README.md`](iterations/dual_ppr/README.md)<br>• Baselines: [`src/train_citation.py`](src/train_citation.py) | `python -m unittest discover -s tests -p test_dual_ppr.py -v`<br>`python -m src.train_dual_ppr --dataset CiteSeer`<br>`python -m src.train_dual_ppr --dataset Cora` |
| **Task 2 (Extended)**<br>`ogbn-products`<br>*(5 seeds, official OGB `Evaluator`)* | **`DecoupledAdaptivePPR` (`M32 + Per-Hop L2`)**<br>Offline CSR propagation retaining 11 scales up to hop 32 ($\mathcal{K}=\{0..4,6,8,10,16,24,32\}$) + per-node per-hop L2 row normalization | **Ogbn-products**: Row L2 normalization lifts accuracy at hops `0–10` from `77.51%` to `80.43%` (`+2.92` pts; **`+7.50` pts** on `deg 0–4`), and `M32` reaches **`80.78% ± 0.19%`** (`+1.49` pts over `GraphSAGE` `79.29%`) at **`1.60 s/ep`** and **`1.07 GiB`** online training VRAM. | • Model: [`models/ppr_gnn.py`](models/ppr_gnn.py)<br>• Runner: [`src/exp_m32.py`](src/exp_m32.py)<br>• Report & CSVs: [`iterations/iter3_m32/README.md`](iterations/iter3_m32/README.md)<br>• Operator 2×2 Study: [`iterations/iter3_imp1/report_iter3_imp1.md`](iterations/iter3_imp1/report_iter3_imp1.md) | `python -m unittest discover -s tests -p test_m32.py -v`<br>`python -m src.exp_m32 --out results/m32/main`<br>`python -m src.exp_m32 --fusion mean ppr global node --out results/m32/fusion` |

> **Note on Additional Archive Directories**: Earlier exploratory studies — including structural priors + SVD $k$-NN gated fusion (`DualGraphGNN`), row-stochastic vs. symmetric operator ablations (`iterations/iter3_imp1/`), and orthogonal post-hoc label diffusion (`Correct & Smooth` / cross-paradigm `0.7 MLP + 0.3 PPR` ensemble reaching `83.44%` in `results/` and `iterations/iter1/`) — are preserved in full below for completeness.

---

## Key Highlights & Full Project Timeline

- **[Dual-Graph AdaptivePPRGNN](iterations/dual_ppr/README.md)** *(Final Report — Task 1)*:
  - Shared encoder and hop weights, separate citation and cosine-weighted semantic propagation. On the Planetoid public split, the 10-seed comparison improved CiteSeer from `71.01%` to **`72.46% ± 0.69%`** (`+3.35` points for nodes outside training components). Cora was flat (`83.44%` vs. `83.41%`). Includes per-seed CSVs, an independent rerun, and unit tests.
- **[DecoupledAdaptivePPR with M32 + Per-Hop L2](iterations/iter3_m32/README.md)** *(Final Report — Task 2)*:
  - Retains 11 scales through hop 32 (`{0,1,2,3,4,6,8,10,16,24,32}`). In a matched five-seed study, test accuracy rose from `77.51%` to `80.43%` with per-hop row L2 normalization and to **`80.78% ± 0.19%`** with wider propagation (`1.60 s/ep`, `1.07 GiB` online training peak VRAM). In a separate matched fusion study, node gating scored `80.63%` versus `80.67%` for global weights while assigning higher long-range weights (`22.1%` vs. `16.7%`) to `deg 0–4` products.
  - **Operator × L2 2×2 Factorial Study ([`iterations/iter3_imp1/`](iterations/iter3_imp1/report_iter3_imp1.md))**: Demonstrates on hops `0–10` that replacing $\hat{A}$ with row-stochastic $D^{-1}A$ alone gains `+2.19%` (`77.60% → 79.79%`), while per-hop node L2 row normalization eliminates both first-order row-sum drift and second-order neighborhood-averaging norm shrinkage (`sym_l2`: **`80.57% ± 0.10%`**, `+C&S`: **`81.44% ± 0.14%`**).
- **Exploratory Innovation B — Structural Prior & SVD $k$-NN Dual-Graph Gated Fusion (`DualGraphGNN`)**:
  - Improves Cora over 2-layer `GCN` by `+0.80%` (`82.15% ± 0.62%`), outperforms `GCN`/`GAT` on CiteSeer sparse leaf nodes (`deg=1`, $n=367$: `67.03%`), and demonstrates that 16D community SVD mean features (`CommMean`) recover `+1.73%` over high-dimensional sparse Louvain one-hot encodings.
- **Exploratory Innovation C — Symmetrically Normalized Correct & Smooth (`C&S`) & Cross-Paradigm Ensemble**:
  - Uses $S = D^{-1/2} A D^{-1/2}$ post-hoc label/error diffusion (`<3 s` on GPU) to boost `MLP` on `ogbn-products` from `58.52%` to **`83.35% ± 0.06%`** (`+24.83%`), and reaches **`83.44% ± 0.11%`** via zero-retrain `0.7 MLP + 0.3 DecoupledAdaptivePPR + C&S` ensemble.

### Summary Table — Ogbn-products (5 Seeds, Official OGB Evaluator)

| Model | Base Train (%) | Base Val (%) | Base Test (%) | +C&S Test (%) | C&S Gain | Epoch Time | Train Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MLP` (Level 0) | 74.62 ± 0.36 | 72.66 ± 0.32 | 58.52 ± 0.32 | 83.35 ± 0.06 | +24.83% | 3.44 s | 0.04 GB |
| `GCN-Sparse` (h=128) | 92.97 ± 0.05 | 91.63 ± 0.08 | 76.56 ± 0.17 | 79.96 ± 0.36 | +3.40% | **0.41 s** | 17.78 GB |
| `DecoupledPPR` (No Gate, v1) | 94.22 ± 0.14 | 92.36 ± 0.11 | 76.83 ± 0.74 | 78.76 ± 0.50 | +1.92% | 0.60 s | 2.04 GB |
| `DecoupledPPR` (Node Gate, v1) | 94.59 ± 0.14 | 92.59 ± 0.13 | 77.60 ± 0.34 | 79.39 ± 0.33 | +1.79% | 0.65 s | 2.05 GB |
| `Reg-DecoupledPPR` (Strong Reg) | 92.15 ± 0.07 | 91.20 ± 0.03 | 74.38 ± 0.63 | 80.30 ± 0.08 | +5.92% | 0.65 s | 2.05 GB |
| `Cluster-GCN` (METIS) | 92.17 ± 0.14 | 91.18 ± 0.10 | 78.40 ± 0.90 | 79.86 ± 0.90 | +1.47% | 3.20 s | 2.81 GB |
| `GraphSAGE` (NeighborLoader) | 93.86 ± 0.09 | 92.16 ± 0.07 | 79.29 ± 0.49 | 80.36 ± 0.39 | +1.07% | 37.56 s | 4.91 GB |
| `DecoupledPPR + Imp1 (rw_l2, 0–10)` | 95.18 ± 0.19 | 92.66 ± 0.10 | 80.37 ± 0.28 | 81.31 ± 0.14 | +0.94% | 2.12 s | 2.05 GB |
| `DecoupledPPR + Imp1 (sym_l2, 0–10)` | 95.25 ± 0.23 | 92.80 ± 0.09 | 80.57 ± 0.10 | 81.44 ± 0.14 | +0.87% | 2.05 s | 2.05 GB |
| **[`DecoupledPPR + M32 + L2`](iterations/iter3_m32/) (Report Main)** | — | **92.87 ± 0.11** | **80.78 ± 0.19** | — | — | 1.60 s | **1.07 GiB** (1.28 GiB w/ val) |
| `0.7 MLP + 0.3 PPR + C&S` (Post-Hoc Ensemble) | — | 91.71 ± 0.08 | 71.48 ± 0.26 | **83.44 ± 0.11** | +11.96% | 0 s (zero-retrain) | 2.05 GB |

---

## Repository Structure

```text
GraphDataMining/
├── models/
│   ├── baselines.py                   # MLP, GCN (use_bn & pre-norm SparseTensor), GraphSAGE (layer-wise inference), GAT
│   ├── ppr_gnn.py                     # AdaptivePPRGNN + precompute_ppr_features + DecoupledAdaptivePPR (with return_weights)
│   ├── dual_adaptive_ppr.py           # [Report Task 1] Weighted cosine semantic k-NN & DualGraphAdaptivePPRGNN
│   ├── dual_graph.py                  # [Exploratory] Structural priors + SVD k-NN gated DualGraphGNN
│   └── correct_smooth.py              # [Exploratory] Symmetrically normalized Correct & Smooth post-processing
├── src/
│   ├── train_dual_ppr.py              # [Report Task 1] 10-seed Cora & CiteSeer dual-graph benchmark & reachability/degree slicing
│   ├── exp_m32.py                     # [Report Task 2] 5-seed ogbn-products M32 + per-hop L2 & 4-way fusion ablation runner
│   ├── exp_iter3_imp1.py              # [Iter 3] Controlled 2x2 operator (sym/rw/dual) x per-hop L2 5-seed ablation
│   ├── train_citation.py              # Cora & CiteSeer baselines (MLP, Node2vec, GCN, GraphSAGE, GAT) & depth/BN suite
│   ├── train_ogbn.py                  # Ogbn-products baselines (MLP, GCN-Sparse, Cluster-GCN, GraphSAGE, DecoupledPPR)
│   ├── eval_cs_saved.py               # Unified normalized C&S evaluation on saved probabilities
│   ├── exp_iter1_ogbn.py              # Iter 1: C&S scale fairness, cross-paradigm ensemble, overfitting ablation
│   ├── exp_iter1_citation.py          # Iter 1: CiteSeer degree slicing, struct ablation, small-graph C&S, t-SNE
│   ├── analyze_and_plot.py            # Aggregate v1 CSVs and generate v1 figures
│   └── analyze_and_plot_iter1.py      # Aggregate Iter 1 CSVs and generate 7 refined 300 DPI figures
├── tests/
│   ├── test_dual_ppr.py               # Unit tests for weighted semantic k-NN, zero-beta equivalence, & no cross-graph walks
│   └── test_m32.py                    # Unit tests for M32 selected matrix powers, 4 fusion modes, & CPU mini-run
├── iterations/
│   ├── dual_ppr/                      # [Report Task 1] Sub-report, architecture diagram, validation logs, & per-seed CSVs
│   ├── iter3_m32/                     # [Report Task 2] Sub-report, attention plot, 35 per-seed runs.csv, degree.csv, & weights.csv
│   ├── iter3_imp1/                    # [Iter 3] Operator x per-hop L2 5-seed JSON summaries & mechanism report
│   └── iter1/                         # [Iter 1] Extended C&S/ensemble/overfitting ablations, 7 figures, & earlier report
├── scripts/
│   ├── run_citation_all.sh            # Run full 10-seed Cora & CiteSeer baseline suite
│   ├── run_parallel.sh                # Multi-GPU parallel runner for Ogbn-products baselines
│   ├── run_iter1_all.sh               # One-click runner for Iter 1 experiments & figures
│   └── run_iter3_imp1.sh              # One-click runner for Iter 3 Improvement 1 5-seed ablations
├── results/                           # [v1] Baseline JSON & CSV experiment summaries
├── figures/                           # [v1] 5 baseline figures
├── report.md                          # [v1] Initial exploratory experiment report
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

# Fast offline unit tests (no dataset download required)
python -m unittest discover -s tests -v
```

> **Tip**: Set `export OGB_DATA_ROOT=/path/to/data` if your datasets (`Cora`, `CiteSeer`, `ogbn_products`) are stored outside `./data`.

### 2. Reproduce Final Report Main Experiments

```bash
# Task 1 (Cora & CiteSeer): 10-seed Dual-Graph AdaptivePPRGNN + reachability & low-degree breakdown
python -m src.train_dual_ppr --dataset CiteSeer
python -m src.train_dual_ppr --dataset Cora

# Task 2 (ogbn-products): 5-seed M32 + Per-Hop L2 main run & 0-10 hop normalization controls
python -m src.exp_m32 --out results/m32/main
python -m src.exp_m32 --scale k10 --no-l2 --out results/m32/scale
python -m src.exp_m32 --scale k10 --out results/m32/scale

# Task 2 (ogbn-products): Matched 5-seed 4-rule fusion study (mean / fixed PPR / global / node gate)
python -m src.exp_m32 --fusion mean ppr global node --out results/m32/fusion
```

### 3. Reproduce Citation & Ogbn-products Baselines

```bash
# Full 10-seed citation baselines (MLP, Node2vec, GCN, GraphSAGE, GAT) & depth sweep (on GPU 0)
bash scripts/run_citation_all.sh 0

# Multi-GPU parallel 5-seed Ogbn-products baselines (pass free GPU IDs)
for M in mlp gcn_sparse cluster_gcn sage decoupled_ppr decoupled_ppr_nogate; do
    bash scripts/run_parallel.sh $M 0 1 2 3 4
done
```

### 4. Reproduce Exploratory Ablations (Operator 2×2 & Post-Hoc C&S)

```bash
# Iter 3 Improvement 1: 5-seed 4-variant operator x L2 ablation (rw_l2, rw_nol2, sym_l2, dual_l2)
bash scripts/run_iter3_imp1.sh 0 1

# Iter 1: C&S scale fairness, cross-paradigm ensemble, & figure regeneration
bash scripts/run_iter1_all.sh 0 0
python src/analyze_and_plot_iter1.py
```
