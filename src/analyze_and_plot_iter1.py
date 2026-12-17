import glob
import json
import os
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1_CIT_DIR = os.path.join(BASE_DIR, "results", "citation")
V1_OGB_DIR = os.path.join(BASE_DIR, "results", "ogbn")
ITER1_RES_DIR = os.path.join(BASE_DIR, "iterations", "iter1", "results")
ITER1_FIG_DIR = os.path.join(BASE_DIR, "iterations", "iter1", "figures")
os.makedirs(ITER1_FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def load_v1_citation():
    data = {}
    for p in sorted(glob.glob(os.path.join(V1_CIT_DIR, "*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        data[(d["dataset"], d["tag"])] = d
    return data


def load_v1_ogbn():
    by_model = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(V1_OGB_DIR, "ogbn_*_s*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        by_model[d["model"]].append(d)
    summary = {}
    for m, ds in by_model.items():
        summary[m] = {
            "n_seeds": len(ds),
            "train_mean": np.mean([d["train_acc"] for d in ds]),
            "train_std": np.std([d["train_acc"] for d in ds], ddof=1) if len(ds) > 1 else 0.0,
            "val_mean": np.mean([d["val_acc"] for d in ds]),
            "val_std": np.std([d["val_acc"] for d in ds], ddof=1) if len(ds) > 1 else 0.0,
            "test_mean": np.mean([d["test_acc"] for d in ds]),
            "test_std": np.std([d["test_acc"] for d in ds], ddof=1) if len(ds) > 1 else 0.0,
            "cs_val_mean": np.mean([d["cs_val_acc"] for d in ds]),
            "cs_val_std": np.std([d["cs_val_acc"] for d in ds], ddof=1) if len(ds) > 1 else 0.0,
            "cs_test_mean": np.mean([d["cs_test_acc"] for d in ds]),
            "cs_test_std": np.std([d["cs_test_acc"] for d in ds], ddof=1) if len(ds) > 1 else 0.0,
            "precompute_sec": np.mean([d["precompute_time_sec"] for d in ds]),
            "epoch_sec": np.mean([d["mean_epoch_time_sec"] for d in ds]),
            "peak_mem_gb": np.mean([d["peak_gpu_mem_gb"] for d in ds]),
        }
    return summary


def export_iter1_ogbn_csv(ogb, ens, overfit):
    rows = []
    order = ["mlp", "gcn_sparse", "decoupled_ppr_nogate", "decoupled_ppr", "cluster_gcn", "sage"]
    for m in order:
        s = ogb[m]
        rows.append({
            "model": m,
            "n_seeds": s["n_seeds"],
            "train_mean": round(s["train_mean"], 2),
            "train_std": round(s["train_std"], 2),
            "val_mean": round(s["val_mean"], 2),
            "val_std": round(s["val_std"], 2),
            "test_mean": round(s["test_mean"], 2),
            "test_std": round(s["test_std"], 2),
            "cs_val_mean": round(s["cs_val_mean"], 2),
            "cs_test_mean": round(s["cs_test_mean"], 2),
            "cs_test_std": round(s["cs_test_std"], 2),
            "cs_gain": round(s["cs_test_mean"] - s["test_mean"], 2),
            "epoch_sec": round(s["epoch_sec"], 3),
            "peak_mem_gb": round(s["peak_mem_gb"], 2),
        })
    # Add Strong-Reg DecoupledPPR (Ep 15, 3 seeds)
    sr15 = overfit["strong_reg_summary"]["15"]
    rows.append({
        "model": "reg_decoupled_ppr_ep15",
        "n_seeds": 3,
        "train_mean": sr15["train_mean"],
        "train_std": sr15["train_std"],
        "val_mean": sr15["val_mean"],
        "val_std": sr15["val_std"],
        "test_mean": sr15["test_mean"],
        "test_std": sr15["test_std"],
        "cs_val_mean": sr15["cs_s20_val_mean"],
        "cs_test_mean": sr15["cs_s20_test_mean"],
        "cs_test_std": sr15["cs_s20_test_std"],
        "cs_gain": round(sr15["cs_s20_test_mean"] - sr15["test_mean"], 2),
        "epoch_sec": 0.653,
        "peak_mem_gb": 2.05,
    })
    # Add 0.7 MLP + 0.3 DecoupledPPR + C&S (5 seeds)
    e73 = ens["five_seed_ensembles"]["ens_mlp0.7_ppr0.3_beforeCS_s20"]
    rows.append({
        "model": "ens_0.7mlp_0.3ppr",
        "n_seeds": 5,
        "train_mean": np.nan,
        "train_std": np.nan,
        "val_mean": np.nan,
        "val_std": np.nan,
        "test_mean": e73["base_test_mean"],
        "test_std": e73["base_test_std"],
        "cs_val_mean": e73["val_mean"],
        "cs_test_mean": e73["test_mean"],
        "cs_test_std": e73["test_std"],
        "cs_gain": round(e73["test_mean"] - e73["base_test_mean"], 2),
        "epoch_sec": 0.0,
        "peak_mem_gb": 2.05,
    })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ITER1_RES_DIR, "ogbn_summary_iter1.csv"), index=False)
    print("\n=== OGBN-PRODUCTS ITER1 SUMMARY (WITH TRAIN ACC & ENSEMBLE) ===")
    print(df.to_string(index=False))


def plot_fig1(cit):
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 4.9))
    colors = ["#94a3b8", "#64748b", "#fca5a5", "#3b82f6", "#fdba74", "#2563eb", "#0ea5e9", "#10b981", "#7c3aed"]
    for ax, ds in zip(axes, ["Cora", "CiteSeer"]):
        ppr_key = "ppr_K10_a01" if ds == "Cora" else "ppr_K20"
        ppr_lbl = "AdaptPPR\n(K=10)" if ds == "Cora" else "AdaptPPR\n(K=20)"
        models = [
            ("mlp", "MLP"),
            ("node2vec", "node2vec"),
            ("gcn_bn", "GCN\n(+BN)"),
            ("gcn_nobn", "GCN\n(no BN)"),
            ("sage_bn", "SAGE\n(+BN)"),
            ("sage_nobn", "SAGE\n(no BN)"),
            ("gat", "GAT"),
            ("dual_knn_only", "DualGNN\n(Ours B)"),
            (ppr_key, ppr_lbl),
        ]
        means = [cit[(ds, k)]["test_mean"] for k, _ in models]
        stds = [cit[(ds, k)]["test_std"] for k, _ in models]
        labels = [lbl for _, lbl in models]
        x = np.arange(len(models))
        bars = ax.bar(x, means, yerr=stds, capsize=3.5, color=colors, edgecolor="#1e293b", linewidth=0.6, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title(f"{ds} (10-Seed Mean ± Std)")
        ax.set_ylim(42 if ds == "CiteSeer" else 52, 88 if ds == "Cora" else 78)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bar, m, s in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.55, f"{m:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    fig.suptitle("Citation Benchmarks: Baselines, Small-Sample BN Ablation, and Proposed Models", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(ITER1_FIG_DIR, "fig1_citation_baselines_bn.png"), bbox_inches="tight")
    plt.close()


def plot_fig2(cit):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    gcn_depths = [2, 4, 8, 16]
    ppr_hops = [2, 5, 10, 20]
    all_ticks = [2, 4, 5, 8, 10, 16, 20]

    for ax, ds in zip(axes[:2], ["Cora", "CiteSeer"]):
        g_m = [cit[(ds, f"gcn_L{L}")]["test_mean"] for L in gcn_depths]
        g_s = [cit[(ds, f"gcn_L{L}")]["test_std"] for L in gcn_depths]
        p_m = [cit[(ds, f"ppr_K{K}")]["test_mean"] for K in ppr_hops]
        p_s = [cit[(ds, f"ppr_K{K}")]["test_std"] for K in ppr_hops]
        # 统一使用 ppr_K10_a01 与表 3.1 口径完全一致
        p_m[2] = cit[(ds, "ppr_K10_a01")]["test_mean"]
        p_s[2] = cit[(ds, "ppr_K10_a01")]["test_std"]

        ax.errorbar(gcn_depths, g_m, yerr=g_s, marker="o", linewidth=2.2, capsize=4, color="#ef4444", label="GCN (Layers L)")
        ax.errorbar(ppr_hops, p_m, yerr=p_s, marker="s", linewidth=2.2, capsize=4, color="#7c3aed", label="AdaptivePPRGNN (Hops K)")
        ax.set_xticks(all_ticks)
        ax.set_xticklabels([str(t) for t in all_ticks], fontsize=9)
        ax.set_xlabel("Propagation Depth (Integer L or K)")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title(f"{ds}: Over-Smoothing Resistance")
        ax.set_ylim(15, 88 if ds == "Cora" else 78)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=9)

    ax = axes[2]
    for ds, color in [("Cora", "#7c3aed"), ("CiteSeer", "#10b981")]:
        w = np.array(cit[(ds, "ppr_K10_a01")]["mean_hop_weights"])
        w_norm = w / np.sum(w)
        ax.plot(range(len(w_norm)), w_norm, marker="o", linewidth=2, label=f"{ds} Normalized γ̃_k", color=color)
    init_w = np.array([0.1 * (0.9 ** k) for k in range(10)] + [0.9 ** 10])
    init_w = init_w / np.sum(init_w)
    ax.plot(range(11), init_w, linestyle="--", color="#64748b", linewidth=1.8, label="Initial PPR (α=0.1)")
    ax.annotate("Truncated PPR tail\n(1-α)^10 ≈ 0.349", xy=(10, init_w[10]), xytext=(5.2, 0.31),
                arrowprops=dict(arrowstyle="->", color="#475569"), fontsize=8.3, color="#334155")
    ax.set_xticks(range(11))
    ax.set_xlabel("Hop k")
    ax.set_ylabel("Normalized Weight γ̃_k = γ_k / Σγ_j")
    ax.set_title("Normalized PPR Hop Weights (K=10)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(ITER1_FIG_DIR, "fig2_oversmoothing_and_hop_weights.png"), bbox_inches="tight")
    plt.close()


def plot_fig3(cit, struct_abl, deg_slice):
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Full-graph ablation (with improved pr_deg and comm_mean)
    ax = axes[0]
    variants = [
        ("GCN\n(Topo)", cit[("Cora", "gcn_nobn")], cit[("CiteSeer", "gcn_nobn")]),
        ("GCN +\nOne-Hot", cit[("Cora", "gcn_struct")], cit[("CiteSeer", "gcn_struct")]),
        ("GCN +\nPR+Deg", struct_abl["Cora"]["gcn_pr_deg"], struct_abl["CiteSeer"]["gcn_pr_deg"]),
        ("Dual +\nOne-Hot", cit[("Cora", "dual_full_k10")], cit[("CiteSeer", "dual_full_k10")]),
        ("Dual +\nCommMean", struct_abl["Cora"]["dual_comm_mean"], struct_abl["CiteSeer"]["dual_comm_mean"]),
        ("Dual\n(Topo+kNN)", cit[("Cora", "dual_knn_only")], cit[("CiteSeer", "dual_knn_only")]),
    ]
    x = np.arange(len(variants))
    w = 0.36
    cora_m = [v[1]["test_mean"] for v in variants]
    cora_s = [v[1]["test_std"] for v in variants]
    cite_m = [v[2]["test_mean"] for v in variants]
    cite_s = [v[2]["test_std"] for v in variants]

    b1 = ax.bar(x - w / 2, cora_m, w, yerr=cora_s, capsize=3, label="Cora", color="#3b82f6", edgecolor="#1e293b", linewidth=0.6)
    b2 = ax.bar(x + w / 2, cite_m, w, yerr=cite_s, capsize=3, label="CiteSeer", color="#10b981", edgecolor="#1e293b", linewidth=0.6)
    for bar, m, s in zip(b1, cora_m, cora_s):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.45, f"{m:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1e3a8a")
    for bar, m, s in zip(b2, cite_m, cite_s):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.45, f"{m:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels([v[0] for v in variants], fontsize=8.8)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("(a) Innovation B Component & Structural Feature Ablation")
    ax.set_ylim(62, 87)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper left")

    # Right: CiteSeer degree-sliced test accuracy
    ax = axes[1]
    slice_keys = [
        ("isolated_deg0", "Isolated\n(deg=0, n=12)"),
        ("leaf_deg1", "Leaf\n(deg=1, n=367)"),
        ("connected_deg2p", "Connected\n(deg≥2, n=621)"),
    ]
    models_s = [
        ("mlp", "MLP", "#94a3b8"),
        ("gcn_nobn", "GCN (no BN)", "#3b82f6"),
        ("gat", "GAT", "#0ea5e9"),
        ("dual_knn", "DualGNN (Topo+kNN)", "#10b981"),
    ]
    xs = np.arange(len(slice_keys))
    bw = 0.19
    for idx, (mk, mlbl, col) in enumerate(models_s):
        ms = [deg_slice[mk]["slices"][sk]["mean"] for sk, _ in slice_keys]
        offset = (idx - 1.5) * bw
        bars = ax.bar(xs + offset, ms, bw, label=mlbl, color=col, edgecolor="#1e293b", linewidth=0.5)
        for bar, val in zip(bars, ms):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in slice_keys], fontsize=9)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("(b) CiteSeer Degree-Sliced Accuracy (10 Seeds)")
    ax.set_ylim(48, 81)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.3, loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(ITER1_FIG_DIR, "fig3_dual_graph_ablation.png"), bbox_inches="tight")
    plt.close()


def plot_fig4(ogb, ens, overfit):
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    sr15 = overfit["strong_reg_summary"]["15"]
    e73 = ens["five_seed_ensembles"]["ens_mlp0.7_ppr0.3_beforeCS_s20"]

    items = [
        ("MLP\n(Level 0)", ogb["mlp"]["test_mean"], ogb["mlp"]["test_std"], ogb["mlp"]["cs_test_mean"], ogb["mlp"]["cs_test_std"]),
        ("GCN-Sparse\n(h=128)", ogb["gcn_sparse"]["test_mean"], ogb["gcn_sparse"]["test_std"], ogb["gcn_sparse"]["cs_test_mean"], ogb["gcn_sparse"]["cs_test_std"]),
        ("DecoupledPPR\n(No Gate)", ogb["decoupled_ppr_nogate"]["test_mean"], ogb["decoupled_ppr_nogate"]["test_std"], ogb["decoupled_ppr_nogate"]["cs_test_mean"], ogb["decoupled_ppr_nogate"]["cs_test_std"]),
        ("DecoupledPPR\n(Node Gate)", ogb["decoupled_ppr"]["test_mean"], ogb["decoupled_ppr"]["test_std"], ogb["decoupled_ppr"]["cs_test_mean"], ogb["decoupled_ppr"]["cs_test_std"]),
        ("Reg-PPR\n(Strong Reg)", sr15["test_mean"], sr15["test_std"], sr15["cs_s20_test_mean"], sr15["cs_s20_test_std"]),
        ("Cluster-GCN\n(METIS)", ogb["cluster_gcn"]["test_mean"], ogb["cluster_gcn"]["test_std"], ogb["cluster_gcn"]["cs_test_mean"], ogb["cluster_gcn"]["cs_test_std"]),
        ("GraphSAGE\n(Sampling)", ogb["sage"]["test_mean"], ogb["sage"]["test_std"], ogb["sage"]["cs_test_mean"], ogb["sage"]["cs_test_std"]),
        ("0.7 MLP + 0.3 PPR\n(Ours Best)", e73["base_test_mean"], e73["base_test_std"], e73["test_mean"], e73["test_std"]),
    ]
    x = np.arange(len(items))
    w = 0.37
    bm = [it[1] for it in items]
    bs = [it[2] for it in items]
    cm = [it[3] for it in items]
    cs = [it[4] for it in items]

    cs_colors = ["#7c3aed"] * (len(items) - 1) + ["#e11d48"]
    b1 = ax.bar(x - w / 2, bm, w, yerr=bs, capsize=3, label="Base Model", color="#60a5fa", edgecolor="#1e293b", linewidth=0.6)
    b2 = ax.bar(x + w / 2, cm, w, yerr=cs, capsize=3, label="+ Correct & Smooth (Ours C)", color=cs_colors, edgecolor="#1e293b", linewidth=0.6)

    for i, (bar, b_val, c_val, c_std) in enumerate(zip(b2, bm, cm, cs)):
        gain = c_val - b_val
        col = "#be123c" if i == len(items) - 1 else "#4c1d95"
        ax.text(bar.get_x() + bar.get_width() / 2, c_val + c_std + 0.7, f"{c_val:.2f}%\n(+{gain:.2f})", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=col)
    for bar, b_val, b_std in zip(b1, bm, bs):
        ax.text(bar.get_x() + bar.get_width() / 2, b_val + b_std + 0.5, f"{b_val:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#1e3a8a")

    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in items], fontsize=8.8)
    ax.set_ylabel("OGB Official Test Accuracy (%)")
    ax.set_title("Ogbn-products (2.45M Nodes): Base Models vs. +C&S and Cross-Paradigm Ensemble")
    ax.set_ylim(52, 92)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(ITER1_FIG_DIR, "fig4_ogbn_cs_comparison.png"), bbox_inches="tight")
    plt.close()


def plot_fig5(ogb, ens):
    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    configs = [
        ("mlp", "MLP + C&S", "#10b981", ogb["mlp"]["cs_test_mean"], ogb["mlp"]["epoch_sec"], ogb["mlp"]["peak_mem_gb"], (12, -16)),
        ("gcn_sparse", "GCN-Sparse + C&S", "#ef4444", ogb["gcn_sparse"]["cs_test_mean"], ogb["gcn_sparse"]["epoch_sec"], ogb["gcn_sparse"]["peak_mem_gb"], (-14, 34)),
        ("decoupled_ppr", "DecoupledPPR + C&S", "#7c3aed", ogb["decoupled_ppr"]["cs_test_mean"], ogb["decoupled_ppr"]["epoch_sec"], ogb["decoupled_ppr"]["peak_mem_gb"], (12, -18)),
        ("cluster_gcn", "Cluster-GCN + C&S", "#f59e0b", ogb["cluster_gcn"]["cs_test_mean"], ogb["cluster_gcn"]["epoch_sec"], ogb["cluster_gcn"]["peak_mem_gb"], (14, -6)),
        ("sage", "GraphSAGE + C&S", "#2563eb", ogb["sage"]["cs_test_mean"], ogb["sage"]["epoch_sec"], ogb["sage"]["peak_mem_gb"], (-95, 18)),
    ]
    e73 = ens["five_seed_ensembles"]["ens_mlp0.7_ppr0.3_beforeCS_s20"]
    configs.append(("ens", "0.7 MLP + 0.3 PPR + C&S", "#e11d48", e73["test_mean"], ogb["decoupled_ppr"]["epoch_sec"] + ogb["mlp"]["epoch_sec"], ogb["decoupled_ppr"]["peak_mem_gb"], (12, 6)))

    for _, lbl, col, acc, ep, mem, offset in configs:
        ax.scatter(ep, acc, s=max(mem, 0.35) * 85 + 90, color=col, alpha=0.84, edgecolors="#0f172a", linewidth=1.2)
        ax.annotate(
            f"{lbl}\n({acc:.2f}%, {ep:.2f}s/ep, {mem:.2f} GB)",
            xy=(ep, acc),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold",
            color=col,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Mean Training Time per Epoch (seconds, log scale)")
    ax.set_ylabel("OGB Official Test Accuracy with C&S (%)")
    ax.set_title("Ogbn-products 3D Trade-Off: Accuracy vs. Speed vs. Training Peak GPU VRAM\n(Bubble Size = Training Peak VRAM; C&S Full-Graph Inference Uses ~5.6 GB, <3 s)", fontsize=10.8)
    ax.set_ylim(78.2, 84.8)
    ax.set_xlim(0.25, 70)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(ITER1_FIG_DIR, "fig5_ogbn_tradeoff.png"), bbox_inches="tight")
    plt.close()


def plot_fig6_overfit(overfit):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    epochs = [1, 3, 5, 10, 15, 20, 30]
    std_s = overfit["standard_summary"]
    reg_s = overfit["strong_reg_summary"]

    # Left: Train Acc & Base Test Acc vs Epoch
    ax = axes[0]
    ax.plot(epochs, [std_s[str(e)]["train_mean"] for e in epochs], marker="o", linestyle="--", color="#ef4444", linewidth=2, label="Standard: Train Acc")
    ax.plot(epochs, [reg_s[str(e)]["train_mean"] for e in epochs], marker="s", linestyle="--", color="#10b981", linewidth=2, label="Strong Reg: Train Acc")
    ax.plot(epochs, [std_s[str(e)]["test_mean"] for e in epochs], marker="o", color="#b91c1c", linewidth=2.2, label="Standard: Base Test")
    ax.plot(epochs, [reg_s[str(e)]["test_mean"] for e in epochs], marker="s", color="#047857", linewidth=2.2, label="Strong Reg: Base Test")
    ax.set_xticks(epochs)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) Training Overfitting vs. Base Test Generalization")
    ax.set_ylim(68, 97)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.8)

    # Right: +C&S Test Acc & C&S Gain vs Epoch
    ax = axes[1]
    std_cs = [std_s[str(e)]["cs_s20_test_mean"] for e in epochs]
    reg_cs = [reg_s[str(e)]["cs_s20_test_mean"] for e in epochs]
    std_gain = [std_s[str(e)]["cs_s20_test_mean"] - std_s[str(e)]["test_mean"] for e in epochs]
    reg_gain = [reg_s[str(e)]["cs_s20_test_mean"] - reg_s[str(e)]["test_mean"] for e in epochs]

    ax.plot(epochs, std_cs, marker="o", color="#ef4444", linewidth=2.3, label="Standard + C&S Test")
    ax.plot(epochs, reg_cs, marker="s", color="#10b981", linewidth=2.3, label="Strong Reg + C&S Test")
    ax.fill_between(epochs, std_cs, reg_cs, where=[r >= s for r, s in zip(reg_cs, std_cs)], color="#10b981", alpha=0.14)
    ax.set_xticks(epochs)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("OGB Test Accuracy with C&S (%)")
    ax.set_title("(b) Suppressing Overfitting Unlocks Larger C&S Gains")
    ax.set_ylim(76.5, 81.5)
    ax.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax.twinx()
    ax2.bar([e - 0.35 for e in epochs], std_gain, width=0.65, color="#fca5a5", alpha=0.45, label="Standard C&S Gain")
    ax2.bar([e + 0.35 for e in epochs], reg_gain, width=0.65, color="#6ee7b7", alpha=0.45, label="Strong Reg C&S Gain")
    ax2.set_ylabel("C&S Test Gain (+%)", color="#475569")
    ax2.set_ylim(0, 14)
    ax2.spines["top"].set_visible(False)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=True, fontsize=8.3, loc="lower right")

    fig.suptitle("Controlled Overfitting Ablation on Ogbn-products (DecoupledAdaptivePPR, 3 Seeds)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(ITER1_FIG_DIR, "fig6_ogbn_overfit_curve.png"), bbox_inches="tight")
    plt.close()


def plot_fig7_tsne():
    npz = np.load(os.path.join(ITER1_RES_DIR, "cora_tsne_embeddings.npz"))
    y = npz["y_test"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    specs = [
        ("emb_mlp", "MLP (Test Acc: 59.2%)"),
        ("emb_gcn", "GCN no-BN (Test Acc: 81.4%)"),
        ("emb_ppr", "AdaptivePPRGNN K=10 (Test Acc: 83.4%)"),
    ]
    cmap = plt.get_cmap("tab10")
    for ax, (key, title) in zip(axes, specs):
        emb = npz[key]
        z2d = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(emb)
        for cls in np.unique(y):
            m = y == cls
            ax.scatter(z2d[m, 0], z2d[m, 1], s=14, alpha=0.82, color=cmap(cls), label=f"C{cls}")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(frameon=True, fontsize=8, ncol=2, loc="lower left", markerscale=1.4)
    fig.suptitle("Cora Test-Set Representation Geometry (2D t-SNE of Penultimate 64D Embeddings)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(ITER1_FIG_DIR, "fig7_cora_tsne.png"), bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    cit = load_v1_citation()
    ogb = load_v1_ogbn()
    ens = json.load(open(os.path.join(ITER1_RES_DIR, "ogbn_ensemble_cs.json"), encoding="utf-8"))
    overfit = json.load(open(os.path.join(ITER1_RES_DIR, "ogbn_overfit_curve.json"), encoding="utf-8"))
    struct_abl = json.load(open(os.path.join(ITER1_RES_DIR, "citation_struct_ablation.json"), encoding="utf-8"))
    deg_slice = json.load(open(os.path.join(ITER1_RES_DIR, "citeseer_degree_slice.json"), encoding="utf-8"))

    export_iter1_ogbn_csv(ogb, ens, overfit)
    plot_fig1(cit)
    plot_fig2(cit)
    plot_fig3(cit, struct_abl, deg_slice)
    plot_fig4(ogb, ens, overfit)
    plot_fig5(ogb, ens)
    plot_fig6_overfit(overfit)
    plot_fig7_tsne()
    print("\nAll 7 iter1 figures generated cleanly in:", ITER1_FIG_DIR)
