import argparse
import glob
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

from models.ppr_gnn import precompute_ppr_features, DecoupledAdaptivePPR
from models.correct_smooth import build_normalized_adj, apply_correct_and_smooth, evaluate_probs


DATA_ROOT = os.environ.get("OGB_DATA_ROOT", os.path.join(REPO_ROOT, "data"))
V1_RES_DIR = os.path.join(REPO_ROOT, "results", "ogbn")
OUT_DIR = os.path.join(REPO_ROOT, "iterations", "iter1", "results")
os.makedirs(OUT_DIR, exist_ok=True)


def run_cs_fairness_audit(data, split_idx, evaluator, adj_norm, device):
    """P0-2.1b: 核验 DecoupledPPR 与 GraphSAGE 上 autoscale=True vs 固定 scale 的公平性"""
    print("\n=== [P0-2.1b] C&S Scale Fairness Audit ===", flush=True)
    configs = [
        ("autoscale_0.979_0.756", {"correction_alpha": 0.979, "smoothing_alpha": 0.756, "autoscale": True, "scale": 1.0}),
        ("scale_1.0", {"correction_alpha": 1.0, "smoothing_alpha": 0.8, "autoscale": False, "scale": 1.0}),
        ("scale_5.0", {"correction_alpha": 1.0, "smoothing_alpha": 0.8, "autoscale": False, "scale": 5.0}),
        ("scale_10.0", {"correction_alpha": 1.0, "smoothing_alpha": 0.8, "autoscale": False, "scale": 10.0}),
        ("scale_20.0", {"correction_alpha": 1.0, "smoothing_alpha": 0.8, "autoscale": False, "scale": 20.0}),
    ]
    results = {}
    for model_name in ["decoupled_ppr", "sage", "mlp"]:
        results[model_name] = {}
        for cfg_name, cfg in configs:
            vals, tests = [], []
            for seed in range(5):
                p_path = os.path.join(V1_RES_DIR, f"{model_name}_s{seed}_probs.pt")
                if not os.path.exists(p_path):
                    continue
                probs = torch.load(p_path, map_location="cpu", weights_only=True)
                res, _ = apply_correct_and_smooth(
                    probs, data, split_idx, evaluator, device, adj_norm=adj_norm,
                    num_correction_layers=50, num_smoothing_layers=50, **cfg
                )
                vals.append(res["valid"] * 100)
                tests.append(res["test"] * 100)
            results[model_name][cfg_name] = {
                "val_mean": round(float(np.mean(vals)), 2),
                "val_std": round(float(np.std(vals, ddof=1)), 2),
                "test_mean": round(float(np.mean(tests)), 2),
                "test_std": round(float(np.std(tests, ddof=1)), 2),
            }
            print(
                f"  {model_name:15s} | {cfg_name:22s} | Val={np.mean(vals):.2f}±{np.std(vals,ddof=1):.2f}% "
                f"| Test={np.mean(tests):.2f}±{np.std(tests,ddof=1):.2f}%",
                flush=True,
            )
    with open(os.path.join(OUT_DIR, "ogbn_cs_scale_fairness.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results


def run_overfit_gradient_ablation(data, split_idx, evaluator, adj_norm, device, num_classes):
    """P0-2.2: 强正则化 vs 标准配置 DecoupledPPR，在多检查点观察 Train Acc 与 Base/+C&S Test 的分化"""
    print("\n=== [P0-2.2] DecoupledPPR Overfitting Gradient Ablation ===", flush=True)
    t0 = time.time()
    hop_feats = precompute_ppr_features(data.x, data.edge_index, data.num_nodes, K=10)
    print(f"Precomputed 11 hops in {time.time() - t0:.1f}s", flush=True)

    train_idx = split_idx["train"]
    train_hop_feats = [f[train_idx].to(device) for f in hop_feats]
    train_y = data.y[train_idx].squeeze(-1).to(device)
    num_train = train_idx.size(0)

    checkpoints = [1, 3, 5, 10, 15, 20, 30]
    reg_configs = {
        "standard": {"dropout": 0.50, "weight_decay": 0.0, "label_smoothing": 0.0, "lr": 0.003},
        "strong_reg": {"dropout": 0.65, "weight_decay": 1e-4, "label_smoothing": 0.1, "lr": 0.003},
    }
    num_seeds = 3
    all_out = {}

    for reg_name, cfg in reg_configs.items():
        all_out[reg_name] = {str(ep): {"train": [], "val": [], "test": [], "cs_auto_test": [], "cs_s20_test": [], "cs_s20_val": []} for ep in checkpoints}
        for seed in range(num_seeds):
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = DecoupledAdaptivePPR(
                data.num_features, 256, num_classes, K=10, dropout=cfg["dropout"], node_gate=True
            ).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

            for epoch in range(1, max(checkpoints) + 1):
                model.train()
                perm = torch.randperm(num_train, device=device)
                for start in range(0, num_train, 1024):
                    b_idx = perm[start : start + 1024]
                    optimizer.zero_grad()
                    out = model([f[b_idx] for f in train_hop_feats])
                    loss = F.cross_entropy(out, train_y[b_idx], label_smoothing=cfg["label_smoothing"])
                    loss.backward()
                    optimizer.step()

                if epoch in checkpoints:
                    model.eval()
                    probs_list = []
                    with torch.no_grad():
                        for start in range(0, data.num_nodes, 32768):
                            end = min(start + 32768, data.num_nodes)
                            logits = model([f[start:end].to(device) for f in hop_feats])
                            probs_list.append(F.softmax(logits, dim=-1).cpu())
                    probs = torch.cat(probs_list, dim=0)
                    base_res = evaluate_probs(probs, data.y, split_idx, evaluator)

                    cs_auto, _ = apply_correct_and_smooth(
                        probs, data, split_idx, evaluator, device, adj_norm=adj_norm,
                        num_correction_layers=50, correction_alpha=0.979,
                        num_smoothing_layers=50, smoothing_alpha=0.756,
                        autoscale=True, scale=1.0,
                    )
                    cs_s20, _ = apply_correct_and_smooth(
                        probs, data, split_idx, evaluator, device, adj_norm=adj_norm,
                        num_correction_layers=50, correction_alpha=1.0,
                        num_smoothing_layers=50, smoothing_alpha=0.8,
                        autoscale=False, scale=20.0,
                    )
                    bucket = all_out[reg_name][str(epoch)]
                    bucket["train"].append(base_res["train"] * 100)
                    bucket["val"].append(base_res["valid"] * 100)
                    bucket["test"].append(base_res["test"] * 100)
                    bucket["cs_auto_test"].append(cs_auto["test"] * 100)
                    bucket["cs_s20_test"].append(cs_s20["test"] * 100)
                    bucket["cs_s20_val"].append(cs_s20["valid"] * 100)
                    print(
                        f"  [{reg_name:10s} s={seed}] Ep {epoch:02d} | Train={base_res['train']*100:.2f}% "
                        f"| Val={base_res['valid']*100:.2f}% | BaseTest={base_res['test']*100:.2f}% "
                        f"| +C&S(auto)={cs_auto['test']*100:.2f}% | +C&S(s20)={cs_s20['test']*100:.2f}%",
                        flush=True,
                    )

        # 汇总均值和标准差
        summary = {}
        for ep in checkpoints:
            b = all_out[reg_name][str(ep)]
            summary[str(ep)] = {
                k + "_mean": round(float(np.mean(v)), 2) for k, v in b.items()
            }
            summary[str(ep)].update({
                k + "_std": round(float(np.std(v, ddof=1)), 2) for k, v in b.items()
            })
        all_out[reg_name + "_summary"] = summary

    with open(os.path.join(OUT_DIR, "ogbn_overfit_curve.json"), "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2, ensure_ascii=False)
    return all_out


def run_ensemble_cs(data, split_idx, evaluator, adj_norm, device):
    """P0-2.3: 跨范式概率集成 + C&S（MLP + DecoupledPPR，以及 MLP + DecoupledPPR + GraphSAGE）"""
    print("\n=== [P0-2.3] Cross-Paradigm Probability Ensemble + C&S ===", flush=True)
    # 1. 在 seed=0 上扫描权重 w_mlp ∈ [0.0, 0.1, ..., 1.0]（严格按 Val 选择，记录全曲线）
    p_mlp_0 = torch.load(os.path.join(V1_RES_DIR, "mlp_s0_probs.pt"), map_location="cpu", weights_only=True)
    p_ppr_0 = torch.load(os.path.join(V1_RES_DIR, "decoupled_ppr_s0_probs.pt"), map_location="cpu", weights_only=True)
    p_sage_0 = torch.load(os.path.join(V1_RES_DIR, "sage_s0_probs.pt"), map_location="cpu", weights_only=True)

    sweep_2way = []
    for w in [round(x * 0.1, 1) for x in range(11)]:
        y_soft = w * p_mlp_0 + (1.0 - w) * p_ppr_0
        base_res = evaluate_probs(y_soft, data.y, split_idx, evaluator)
        cs_s20, _ = apply_correct_and_smooth(
            y_soft, data, split_idx, evaluator, device, adj_norm=adj_norm,
            num_correction_layers=50, correction_alpha=1.0,
            num_smoothing_layers=50, smoothing_alpha=0.8,
            autoscale=False, scale=20.0,
        )
        cs_auto, _ = apply_correct_and_smooth(
            y_soft, data, split_idx, evaluator, device, adj_norm=adj_norm,
            num_correction_layers=50, correction_alpha=0.979,
            num_smoothing_layers=50, smoothing_alpha=0.756,
            autoscale=True, scale=1.0,
        )
        row = {
            "w_mlp": w,
            "base_val": round(base_res["valid"] * 100, 2),
            "base_test": round(base_res["test"] * 100, 2),
            "cs_s20_val": round(cs_s20["valid"] * 100, 2),
            "cs_s20_test": round(cs_s20["test"] * 100, 2),
            "cs_auto_val": round(cs_auto["valid"] * 100, 2),
            "cs_auto_test": round(cs_auto["test"] * 100, 2),
        }
        sweep_2way.append(row)
        print(
            f"  [2-way s0] w_mlp={w:.1f} | Base={row['base_test']:.2f}% "
            f"| +C&S(s20) Val={row['cs_s20_val']:.2f}% Test={row['cs_s20_test']:.2f}% "
            f"| +C&S(auto) Val={row['cs_auto_val']:.2f}% Test={row['cs_auto_test']:.2f}%",
            flush=True,
        )

    # 2. 在全部 5 个种子上评估关键融合方案（含 2-way MLP+PPR 和 3-way MLP+PPR+SAGE）
    # 也测试先 C&S 再融合（logit/prob ensemble after C&S）与先融合再 C&S！
    candidates = [
        ("ens_mlp0.7_ppr0.3_beforeCS_s20", (0.7, 0.3, 0.0), "before", {"correction_alpha": 1.0, "smoothing_alpha": 0.8, "autoscale": False, "scale": 20.0}),
        ("ens_mlp0.5_ppr0.5_beforeCS_s20", (0.5, 0.5, 0.0), "before", {"correction_alpha": 1.0, "smoothing_alpha": 0.8, "autoscale": False, "scale": 20.0}),
        ("ens_mlp0.6_ppr0.2_sage0.2_beforeCS_s20", (0.6, 0.2, 0.2), "before", {"correction_alpha": 1.0, "smoothing_alpha": 0.8, "autoscale": False, "scale": 20.0}),
        ("ens_mlp0.5_ppr0.25_sage0.25_beforeCS_s20", (0.5, 0.25, 0.25), "before", {"correction_alpha": 1.0, "smoothing_alpha": 0.8, "autoscale": False, "scale": 20.0}),
        ("ens_mlp0.5_ppr0.5_afterCS", (0.5, 0.5, 0.0), "after", None),
        ("ens_mlp0.6_ppr0.2_sage0.2_afterCS", (0.6, 0.2, 0.2), "after", None),
        ("ens_mlp0.5_ppr0.25_sage0.25_afterCS", (0.5, 0.25, 0.25), "after", None),
    ]

    # 也把 sweep 中 cs_s20_val 最高的 w 加入 5 种子验证
    best_w_row = max(sweep_2way, key=lambda r: r["cs_s20_val"])
    bw = best_w_row["w_mlp"]
    if bw not in (0.5, 0.7):
        candidates.insert(0, (f"ens_mlp{bw:.1f}_ppr{1-bw:.1f}_valbest_s20", (bw, round(1 - bw, 1), 0.0), "before", {"correction_alpha": 1.0, "smoothing_alpha": 0.8, "autoscale": False, "scale": 20.0}))

    from torch_geometric.nn import CorrectAndSmooth
    cs_mlp_fn = CorrectAndSmooth(50, 1.0, 50, 0.8, autoscale=False, scale=20.0)
    cs_gnn_fn = CorrectAndSmooth(50, 0.979, 50, 0.756, autoscale=True, scale=1.0)
    y_train = data.y[split_idx["train"]].to(device)
    train_idx = split_idx["train"].to(device)

    five_seed_results = {}
    # 预先缓存各 seed 的 post-C&S 概率用于 afterCS 融合
    cs_cache = {}
    for seed in range(5):
        pm = torch.load(os.path.join(V1_RES_DIR, f"mlp_s{seed}_probs.pt"), map_location="cpu", weights_only=True)
        pp = torch.load(os.path.join(V1_RES_DIR, f"decoupled_ppr_s{seed}_probs.pt"), map_location="cpu", weights_only=True)
        ps = torch.load(os.path.join(V1_RES_DIR, f"sage_s{seed}_probs.pt"), map_location="cpu", weights_only=True)
        cm = cs_mlp_fn.smooth(cs_mlp_fn.correct(pm.to(device), y_train, train_idx, adj_norm), y_train, train_idx, adj_norm).cpu()
        cp = cs_gnn_fn.smooth(cs_gnn_fn.correct(pp.to(device), y_train, train_idx, adj_norm), y_train, train_idx, adj_norm).cpu()
        cs = cs_gnn_fn.smooth(cs_gnn_fn.correct(ps.to(device), y_train, train_idx, adj_norm), y_train, train_idx, adj_norm).cpu()
        cs_cache[seed] = (pm, pp, ps, cm, cp, cs)

    for name, (wm, wp, ws), mode, cfg in candidates:
        vals, tests, base_tests = [], [], []
        for seed in range(5):
            pm, pp, ps, cm, cp, cs = cs_cache[seed]
            y_base = wm * pm + wp * pp + ws * ps
            base_res = evaluate_probs(y_base, data.y, split_idx, evaluator)
            base_tests.append(base_res["test"] * 100)
            if mode == "before":
                res, _ = apply_correct_and_smooth(
                    y_base, data, split_idx, evaluator, device, adj_norm=adj_norm,
                    num_correction_layers=50, num_smoothing_layers=50, **cfg
                )
            else:
                # 归一化每个 post-C&S 输出后再加权融合
                cm_n = cm / (cm.sum(dim=-1, keepdim=True) + 1e-12)
                cp_n = cp / (cp.sum(dim=-1, keepdim=True) + 1e-12)
                cs_n = cs / (cs.sum(dim=-1, keepdim=True) + 1e-12)
                y_ens = wm * cm_n + wp * cp_n + ws * cs_n
                res = evaluate_probs(y_ens, data.y, split_idx, evaluator)
            vals.append(res["valid"] * 100)
            tests.append(res["test"] * 100)
        five_seed_results[name] = {
            "weights": {"mlp": wm, "ppr": wp, "sage": ws},
            "mode": mode,
            "base_test_mean": round(float(np.mean(base_tests)), 2),
            "base_test_std": round(float(np.std(base_tests, ddof=1)), 2),
            "val_mean": round(float(np.mean(vals)), 2),
            "val_std": round(float(np.std(vals, ddof=1)), 2),
            "test_mean": round(float(np.mean(tests)), 2),
            "test_std": round(float(np.std(tests, ddof=1)), 2),
        }
        print(
            f"  [5-seed] {name:40s} | Base={np.mean(base_tests):.2f}% | "
            f"Val={np.mean(vals):.2f}±{np.std(vals,ddof=1):.2f}% | "
            f"Test={np.mean(tests):.2f}±{np.std(tests,ddof=1):.2f}%",
            flush=True,
        )

    out = {"sweep_2way_s0": sweep_2way, "five_seed_ensembles": five_seed_results}
    with open(os.path.join(OUT_DIR, "ogbn_ensemble_cs.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


def main():
    global DATA_ROOT, V1_RES_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Run Iter 1 P0 Ogbn-products experiments.")
    parser.add_argument("--data_root", type=str, default=DATA_ROOT)
    parser.add_argument("--v1_result_dir", type=str, default=V1_RES_DIR)
    parser.add_argument("--out_dir", type=str, default=OUT_DIR)
    args = parser.parse_args()
    DATA_ROOT, V1_RES_DIR, OUT_DIR = args.data_root, args.v1_result_dir, args.out_dir
    os.makedirs(OUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PygNodePropPredDataset(name="ogbn-products", root=DATA_ROOT)
    data = dataset[0]
    split_idx = dataset.get_idx_split()
    evaluator = Evaluator(name="ogbn-products")
    adj_norm = build_normalized_adj(data.edge_index, data.num_nodes, device)

    run_cs_fairness_audit(data, split_idx, evaluator, adj_norm, device)
    run_ensemble_cs(data, split_idx, evaluator, adj_norm, device)
    run_overfit_gradient_ablation(data, split_idx, evaluator, adj_norm, device, dataset.num_classes)
    print("\nAll P0 Ogbn-products iter1 experiments finished!", flush=True)


if __name__ == "__main__":
    main()
