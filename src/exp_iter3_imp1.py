import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from ogb.nodeproppred import PygNodePropPredDataset, Evaluator

from models.ppr_gnn import DecoupledAdaptivePPR, precompute_ppr_features
from models.correct_smooth import evaluate_probs, apply_correct_and_smooth, build_normalized_adj


MODE_CONFIGS = {
    "rw_l2": ("rw", True),      # 完整改进一：无自环行均值 P_rw = D^{-1}A + 逐跳节点 L2 行归一化
    "rw_nol2": ("rw", False),   # 改进一子项 A：仅无自环行均值 P_rw = D^{-1}A，无 L2 归一化
    "sym_l2": ("sym", True),    # 改进一子项 B：原对称算子 A_sym + 逐跳节点 L2 行归一化
    "dual_l2": ("dual", True),  # 改进一双算子视角：[P_rw^k X || A_sym^k X] + 逐跳节点 L2 行归一化
}


def run_variant(mode, data, split_idx, num_classes, evaluator, adj_cs_norm, device, out_dir, seeds=(0, 1, 2, 3, 4)):
    if mode not in MODE_CONFIGS:
        raise ValueError(f"Unknown mode: {mode}. Expected one of {list(MODE_CONFIGS.keys())}")
    prop_mode, l2_norm = MODE_CONFIGS[mode]

    print(f"\n==================== Running Mode: {mode} (prop={prop_mode}, l2={l2_norm}) ====================", flush=True)
    t_pre = time.time()
    hop_feats = precompute_ppr_features(
        data.x, data.edge_index, data.num_nodes, K=10, prop_mode=prop_mode, l2_norm=l2_norm
    )
    pre_sec = time.time() - t_pre
    in_dim = hop_feats[0].size(1)
    print(f"[{mode}] Precomputed 11 hops (dim={in_dim}) in {pre_sec:.2f}s", flush=True)

    train_idx = split_idx["train"]
    train_hop_feats = [f[train_idx].to(device) for f in hop_feats]
    train_y = data.y[train_idx].squeeze(-1).to(device)
    num_train = train_idx.size(0)

    seed_records = []
    for seed in seeds:
        # 严格复刻 train_ogbn.py 的全部参数与随机种子协议
        torch.manual_seed(seed)
        np.random.seed(seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        model = DecoupledAdaptivePPR(
            in_dim, 256, num_classes, K=10, dropout=0.5, node_gate=True
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

        best_val, best_test, best_train = 0.0, 0.0, 0.0
        best_ep = 0
        best_probs = None
        epoch_times = []

        for epoch in range(1, 31):
            t_ep = time.time()
            model.train()
            total_loss = 0.0
            perm = torch.randperm(num_train, device=device)
            num_batches = 0
            for start in range(0, num_train, 1024):
                b_idx = perm[start : start + 1024]
                optimizer.zero_grad()
                out = model([f[b_idx] for f in train_hop_feats])
                loss = F.cross_entropy(out, train_y[b_idx])
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                num_batches += 1
            epoch_times.append(time.time() - t_ep)

            if epoch % 5 == 0 or epoch == 30:
                model.eval()
                probs_list = []
                with torch.no_grad():
                    for start in range(0, data.num_nodes, 32768):
                        end = min(start + 32768, data.num_nodes)
                        logits = model([f[start:end].to(device) for f in hop_feats])
                        probs_list.append(F.softmax(logits, dim=-1).cpu())
                probs = torch.cat(probs_list, dim=0)
                res = evaluate_probs(probs, data.y, split_idx, evaluator)
                print(
                    f"  [{mode} s={seed}] Ep {epoch:02d} | Loss={total_loss/num_batches:.4f} | "
                    f"Train={res['train']*100:.2f}% | Val={res['valid']*100:.2f}% | Test={res['test']*100:.2f}% | {epoch_times[-1]:.2f}s/ep",
                    flush=True,
                )
                if res["valid"] > best_val:
                    best_val, best_test, best_train = res["valid"], res["test"], res["train"]
                    best_ep = epoch
                    best_probs = probs

        peak_mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

        # 同步评估与原版一致的 C&S (autoscale=True, 0.979, 0.756) 与固定缩放 scale=10.0
        cs_auto, _ = apply_correct_and_smooth(
            best_probs, data, split_idx, evaluator, device, adj_norm=adj_cs_norm,
            num_correction_layers=50, correction_alpha=0.979,
            num_smoothing_layers=50, smoothing_alpha=0.756,
            autoscale=True, scale=1.0,
        )
        cs_s10, _ = apply_correct_and_smooth(
            best_probs, data, split_idx, evaluator, device, adj_norm=adj_cs_norm,
            num_correction_layers=50, correction_alpha=1.0,
            num_smoothing_layers=50, smoothing_alpha=0.8,
            autoscale=False, scale=10.0,
        )

        rec = {
            "mode": mode,
            "seed": seed,
            "best_epoch": best_ep,
            "in_dim": in_dim,
            "precompute_time_sec": round(pre_sec, 2),
            "mean_epoch_time_sec": round(float(np.mean(epoch_times)), 3),
            "peak_gpu_mem_gb": round(peak_mem_gb, 2),
            "train_acc": round(best_train * 100, 4),
            "val_acc": round(best_val * 100, 4),
            "test_acc": round(best_test * 100, 4),
            "cs_auto_val_acc": round(cs_auto["valid"] * 100, 4),
            "cs_auto_test_acc": round(cs_auto["test"] * 100, 4),
            "cs_s10_test_acc": round(cs_s10["test"] * 100, 4),
        }
        seed_records.append(rec)
        with open(os.path.join(out_dir, f"ogbn_imp1_{mode}_s{seed}.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)
        print(
            f"  >> [{mode} s={seed} BEST@Ep{best_ep}] Train={rec['train_acc']:.2f}% | Val={rec['val_acc']:.2f}% | "
            f"BaseTest={rec['test_acc']:.2f}% | +C&S(auto)={rec['cs_auto_test_acc']:.2f}% | +C&S(s10)={rec['cs_s10_test_acc']:.2f}%",
            flush=True,
        )

    del train_hop_feats, hop_feats
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def ms(key):
        arr = [r[key] for r in seed_records]
        return round(float(np.mean(arr)), 2), round(float(np.std(arr, ddof=1)), 2)

    tr_m, tr_s = ms("train_acc")
    va_m, va_s = ms("val_acc")
    te_m, te_s = ms("test_acc")
    ca_m, ca_s = ms("cs_auto_test_acc")
    c10_m, c10_s = ms("cs_s10_test_acc")
    summary = {
        "mode": mode,
        "n_seeds": len(seed_records),
        "in_dim": in_dim,
        "precompute_time_sec": round(pre_sec, 2),
        "mean_epoch_time_sec": round(float(np.mean([r["mean_epoch_time_sec"] for r in seed_records])), 3),
        "peak_gpu_mem_gb": round(float(np.max([r["peak_gpu_mem_gb"] for r in seed_records])), 2),
        "train_mean": tr_m, "train_std": tr_s,
        "val_mean": va_m, "val_std": va_s,
        "test_mean": te_m, "test_std": te_s,
        "cs_auto_test_mean": ca_m, "cs_auto_test_std": ca_s,
        "cs_s10_test_mean": c10_m, "cs_s10_test_std": c10_s,
        "seeds": seed_records,
    }
    with open(os.path.join(out_dir, f"summary_imp1_{mode}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n*** SUMMARY [{mode}] (5 seeds): Train={tr_m:.2f}±{tr_s:.2f}% | Val={va_m:.2f}±{va_s:.2f}% | "
        f"BaseTest={te_m:.2f}±{te_s:.2f}% | +C&S(auto)={ca_m:.2f}±{ca_s:.2f}% | "
        f"Time={summary['mean_epoch_time_sec']:.3f}s/ep | Mem={summary['peak_gpu_mem_gb']:.2f}GB ***\n",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Controlled 5-seed ablation of Improvement 1 (operator & per-hop L2 row normalization) on ogbn-products"
    )
    parser.add_argument(
        "--modes",
        type=str,
        nargs="+",
        default=["rw_l2", "rw_nol2", "sym_l2", "dual_l2"],
        choices=list(MODE_CONFIGS.keys()),
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=os.environ.get("OGB_DATA_ROOT", os.path.join(REPO_ROOT, "data")),
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join(REPO_ROOT, "iterations", "iter3_imp1", "results"),
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PygNodePropPredDataset(name="ogbn-products", root=args.data_root)
    data = dataset[0]
    split_idx = dataset.get_idx_split()
    evaluator = Evaluator(name="ogbn-products")
    adj_cs_norm = build_normalized_adj(data.edge_index, data.num_nodes, device)

    for m in args.modes:
        run_variant(m, data, split_idx, dataset.num_classes, evaluator, adj_cs_norm, device, args.out_dir)


if __name__ == "__main__":
    main()
