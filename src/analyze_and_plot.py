import glob
import json
import os
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CIT_DIR = os.path.join(BASE_DIR, "results", "citation")
OGB_DIR = os.path.join(BASE_DIR, "results", "ogbn")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def load_citation():
    data = {}
    for p in sorted(glob.glob(os.path.join(CIT_DIR, "*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        data[(d["dataset"], d["tag"])] = d
    return data


def load_ogbn():
    by_model = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(OGB_DIR, "ogbn_*_s*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        by_model[d["model"]].append(d)
    summary = {}
    for m, ds in by_model.items():
        summary[m] = {
            "n_seeds": len(ds),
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
            "total_sec": np.mean([d["total_time_sec"] for d in ds]),
            "peak_mem_gb": np.mean([d["peak_gpu_mem_gb"] for d in ds]),
            "cs_time_sec": np.mean([d["cs_time_sec"] for d in ds]),
        }
    return summary


def export_csvs(cit, ogb):
    cit_rows = []
    for (ds, tag), d in sorted(cit.items()):
        row = {
            "dataset": ds,
            "tag": tag,
            "model": d["model"],
            "val_mean": round(d["val_mean"], 2),
            "val_std": round(d["val_std"], 2),
            "test_mean": round(d["test_mean"], 2),
            "test_std": round(d["test_std"], 2),
            "elapsed_sec": d["elapsed_sec"],
        }
        if "cs_test_mean" in d:
            row["cs_test_mean"] = round(d["cs_test_mean"], 2)
            row["cs_test_std"] = round(d["cs_test_std"], 2)
        cit_rows.append(row)
    pd.DataFrame(cit_rows).to_csv(os.path.join(BASE_DIR, "results", "citation_summary.csv"), index=False)

    ogb_rows = []
    order = ["mlp", "gcn_sparse", "decoupled_ppr_nogate", "decoupled_ppr", "cluster_gcn", "sage"]
    for m in order:
        if m not in ogb:
            continue
        s = ogb[m]
        ogb_rows.append({
            "model": m,
            "n_seeds": s["n_seeds"],
            "val_mean": round(s["val_mean"], 2),
            "val_std": round(s["val_std"], 2),
            "test_mean": round(s["test_mean"], 2),
            "test_std": round(s["test_std"], 2),
            "cs_val_mean": round(s["cs_val_mean"], 2),
            "cs_test_mean": round(s["cs_test_mean"], 2),
            "cs_test_std": round(s["cs_test_std"], 2),
            "cs_gain": round(s["cs_test_mean"] - s["test_mean"], 2),
            "precompute_sec": round(s["precompute_sec"], 2),
            "epoch_sec": round(s["epoch_sec"], 3),
            "peak_mem_gb": round(s["peak_mem_gb"], 2),
        })
    df_ogb = pd.DataFrame(ogb_rows)
    df_ogb.to_csv(os.path.join(BASE_DIR, "results", "ogbn_summary.csv"), index=False)
    print("\n=== OGBN-PRODUCTS SUMMARY (5 SEEDS) ===")
    print(df_ogb.to_string(index=False))


def plot_fig1_citation_baselines(cit):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    models = [
        ("mlp", "MLP"),
        ("node2vec", "node2vec"),
        ("gcn_bn", "GCN\n(+BN)"),
        ("gcn_nobn", "GCN\n(no BN)"),
        ("sage_bn", "SAGE\n(+BN)"),
        ("sage_nobn", "SAGE\n(no BN)"),
        ("gat", "GAT"),
        ("dual_knn_only", "DualGNN\n(Ours B)"),
        ("ppr_K10_a01", "AdaptPPR\n(Ours A)"),
    ]
    colors = ["#94a3b8", "#64748b", "#fca5a5", "#3b82f6", "#fdba74", "#2563eb", "#0ea5e9", "#10b981", "#7c3aed"]
    for ax, ds in zip(axes, ["Cora", "CiteSeer"]):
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
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, m + 1.1, f"{m:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    fig.suptitle("Citation Benchmarks: Baselines, Small-Sample BN Ablation, and Proposed Models", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_citation_baselines_bn.png"), bbox_inches="tight")
    plt.close()


def plot_fig2_oversmoothing(cit):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    gcn_depths = [2, 4, 8, 16]
    ppr_hops = [2, 5, 10, 20]

    for ax, ds in zip(axes[:2], ["Cora", "CiteSeer"]):
        g_m = [cit[(ds, f"gcn_L{L}")]["test_mean"] for L in gcn_depths]
        g_s = [cit[(ds, f"gcn_L{L}")]["test_std"] for L in gcn_depths]
        p_m = [cit[(ds, f"ppr_K{K}")]["test_mean"] for K in ppr_hops]
        p_s = [cit[(ds, f"ppr_K{K}")]["test_std"] for K in ppr_hops]

        ax.errorbar(gcn_depths, g_m, yerr=g_s, marker="o", linewidth=2.2, capsize=4, color="#ef4444", label="GCN (Layers L)")
        ax.errorbar(ppr_hops, p_m, yerr=p_s, marker="s", linewidth=2.2, capsize=4, color="#7c3aed", label="AdaptivePPRGNN (Hops K)")
        ax.set_xlabel("Propagation Depth (L or K)")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title(f"{ds}: Over-Smoothing Resistance")
        ax.set_ylim(15, 88 if ds == "Cora" else 78)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=9)

    ax = axes[2]
    for ds, color in [("Cora", "#7c3aed"), ("CiteSeer", "#10b981")]:
        w = cit[(ds, "ppr_K10_a01")]["mean_hop_weights"]
        ax.plot(range(len(w)), w, marker="o", linewidth=2, label=f"{ds} Learned γ_k", color=color)
    init_w = [0.1 * (0.9 ** k) for k in range(10)] + [0.9 ** 10]
    ax.plot(range(11), init_w, linestyle="--", color="#64748b", linewidth=1.6, label="Initial PPR (α=0.1)")
    ax.set_xlabel("Hop k")
    ax.set_ylabel("Learned Weight γ_k")
    ax.set_title("Learned Adaptive PPR Hop Weights (K=10)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_oversmoothing_and_hop_weights.png"), bbox_inches="tight")
    plt.close()


def plot_fig3_dual_graph(cit):
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    variants = [
        ("gcn_nobn", "GCN\n(Topo Only)"),
        ("gcn_struct", "GCN + Struct\n(PR+Deg+Louvain)"),
        ("dual_knn_only", "DualGraph\n(Topo + k-NN)"),
        ("dual_full_k10", "DualGraph Full\n(+Struct, k=10)"),
        ("dual_full_k15", "DualGraph Full\n(+Struct, k=15)"),
    ]
    x = np.arange(len(variants))
    w = 0.36
    cora_m = [cit[("Cora", k)]["test_mean"] for k, _ in variants]
    cora_s = [cit[("Cora", k)]["test_std"] for k, _ in variants]
    cite_m = [cit[("CiteSeer", k)]["test_mean"] for k, _ in variants]
    cite_s = [cit[("CiteSeer", k)]["test_std"] for k, _ in variants]

    b1 = ax.bar(x - w / 2, cora_m, w, yerr=cora_s, capsize=3.5, label="Cora", color="#3b82f6", edgecolor="#1e293b", linewidth=0.6)
    b2 = ax.bar(x + w / 2, cite_m, w, yerr=cite_s, capsize=3.5, label="CiteSeer", color="#10b981", edgecolor="#1e293b", linewidth=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in variants], fontsize=9.5)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Innovation B (DualGraphGNN) Component Ablation (10 Seeds)")
    ax.set_ylim(62, 86)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_dual_graph_ablation.png"), bbox_inches="tight")
    plt.close()


def plot_fig4_ogbn_cs(ogb):
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    order = [
        ("mlp", "MLP\n(Level 0)"),
        ("gcn_sparse", "GCN-Sparse\n(Level 1, h=128)"),
        ("decoupled_ppr_nogate", "Decoupled PPR\n(No Gate)"),
        ("decoupled_ppr", "Decoupled PPR\n(Node Gate, Ours A)"),
        ("cluster_gcn", "Cluster-GCN\n(Level 2, METIS)"),
        ("sage", "GraphSAGE\n(NeighborLoader)"),
    ]
    x = np.arange(len(order))
    w = 0.36
    base_m = [ogb[k]["test_mean"] for k, _ in order]
    base_s = [ogb[k]["test_std"] for k, _ in order]
    cs_m = [ogb[k]["cs_test_mean"] for k, _ in order]
    cs_s = [ogb[k]["cs_test_std"] for k, _ in order]

    b1 = ax.bar(x - w / 2, base_m, w, yerr=base_s, capsize=3.5, label="Base Model", color="#60a5fa", edgecolor="#1e293b", linewidth=0.6)
    b2 = ax.bar(x + w / 2, cs_m, w, yerr=cs_s, capsize=3.5, label="+ Correct & Smooth (Ours C)", color="#7c3aed", edgecolor="#1e293b", linewidth=0.6)

    for bar, bm, cm in zip(b2, base_m, cs_m):
        gain = cm - bm
        ax.text(bar.get_x() + bar.get_width() / 2, cm + 0.9, f"{cm:.2f}%\n(+{gain:.2f})", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#4c1d95")
    for bar, bm in zip(b1, base_m):
        ax.text(bar.get_x() + bar.get_width() / 2, bm + 0.6, f"{bm:.2f}%", ha="center", va="bottom", fontsize=8.3, color="#1e3a8a")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=9.5)
    ax.set_ylabel("OGB Official Test Accuracy (%)")
    ax.set_title("Ogbn-products (2.45M Nodes): Base Models vs. Correct & Smooth Post-Processing (5 Seeds)")
    ax.set_ylim(52, 92)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_ogbn_cs_comparison.png"), bbox_inches="tight")
    plt.close()


def plot_fig5_ogbn_tradeoff(ogb):
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    configs = [
        ("mlp", "MLP + C&S", "#10b981", True, (12, -4)),
        ("gcn_sparse", "GCN-Sparse + C&S", "#ef4444", True, (-14, 34)),
        ("decoupled_ppr", "DecoupledPPR + C&S", "#7c3aed", True, (12, -16)),
        ("cluster_gcn", "Cluster-GCN + C&S", "#f59e0b", True, (14, -4)),
        ("sage", "GraphSAGE + C&S", "#2563eb", True, (-85, 16)),
    ]
    for k, lbl, col, use_cs, offset in configs:
        s = ogb[k]
        acc = s["cs_test_mean"] if use_cs else s["test_mean"]
        ep = max(s["epoch_sec"], 0.05)
        mem = max(s["peak_mem_gb"], 0.3)
        ax.scatter(ep, acc, s=mem * 85 + 90, color=col, alpha=0.82, edgecolors="#0f172a", linewidth=1.2)
        ax.annotate(
            f"{lbl}\n({acc:.2f}%, {ep:.2f}s/ep, {s['peak_mem_gb']:.2f} GB)",
            xy=(ep, acc),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.8,
            fontweight="bold",
            color=col,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Mean Training Time per Epoch (seconds, log scale)")
    ax.set_ylabel("OGB Official Test Accuracy with C&S (%)")
    ax.set_title("Ogbn-products 3D Trade-Off: Accuracy vs. Training Speed vs. Peak GPU VRAM (Bubble Size)")
    ax.set_ylim(78.0, 84.8)
    ax.set_xlim(0.25, 65)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_ogbn_tradeoff.png"), bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    cit = load_citation()
    ogb = load_ogbn()
    export_csvs(cit, ogb)
    plot_fig1_citation_baselines(cit)
    plot_fig2_oversmoothing(cit)
    plot_fig3_dual_graph(cit)
    plot_fig4_ogbn_cs(ogb)
    plot_fig5_ogbn_tradeoff(ogb)
    print("\nAll 5 figures successfully generated in:", FIG_DIR)
