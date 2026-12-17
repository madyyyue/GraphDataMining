import argparse
import glob
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from ogb.nodeproppred import PygNodePropPredDataset, Evaluator

from models.correct_smooth import build_normalized_adj, apply_correct_and_smooth


def get_cs_cfg(model_name):
    if model_name == "mlp":
        # MLP 特征基线残差较大，使用固定缩放 scale=20.0（与 OGB 官方 C&S 实践一致）
        return {"correction_alpha": 1.0, "smoothing_alpha": 0.8, "autoscale": False, "scale": 20.0}
    # GNN 主干训练残差较小，使用 autoscale=True 自适应匹配残差尺度
    return {"correction_alpha": 0.979, "smoothing_alpha": 0.756, "autoscale": True, "scale": 1.0}


def main():
    parser = argparse.ArgumentParser(description="Evaluate normalized Correct & Smooth on saved ogbn-products probabilities.")
    parser.add_argument("--data_root", type=str, default=os.environ.get("OGB_DATA_ROOT", os.path.join(REPO_ROOT, "data")))
    parser.add_argument("--result_dir", type=str, default=os.path.join(REPO_ROOT, "results", "ogbn"))
    args = parser.parse_args()

    data_root = args.data_root
    result_dir = args.result_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = PygNodePropPredDataset(name="ogbn-products", root=data_root)
    data = dataset[0]
    split_idx = dataset.get_idx_split()
    evaluator = Evaluator(name="ogbn-products")

    adj_norm = build_normalized_adj(data.edge_index, data.num_nodes, device)

    for probs_path in sorted(glob.glob(os.path.join(result_dir, "*_probs.pt"))):
        base = os.path.basename(probs_path).replace("_probs.pt", "")
        json_path = os.path.join(result_dir, f"ogbn_{base}.json")
        if not os.path.exists(json_path):
            continue
        with open(json_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        probs = torch.load(probs_path, map_location="cpu", weights_only=True)
        cfg = get_cs_cfg(summary["model"])
        cs_res, cs_time = apply_correct_and_smooth(
            probs, data, split_idx, evaluator, device, adj_norm=adj_norm,
            num_correction_layers=50, num_smoothing_layers=50, **cfg,
        )
        summary["cs_time_sec"] = round(cs_time, 2)
        summary["cs_train_acc"] = round(cs_res["train"] * 100, 4)
        summary["cs_val_acc"] = round(cs_res["valid"] * 100, 4)
        summary["cs_test_acc"] = round(cs_res["test"] * 100, 4)
        summary["cs_cfg"] = cfg
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(
            f"[{base:25s}] Base Test: {summary['test_acc']:.2f}% -> +C&S Test: {summary['cs_test_acc']:.2f}% "
            f"(Val: {summary['val_acc']:.2f}% -> {summary['cs_val_acc']:.2f}%, {cs_time:.2f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
