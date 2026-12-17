import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import community as community_louvain
import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import kneighbors_graph
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import CorrectAndSmooth
import torch_geometric.transforms as T
from torch_geometric.utils import degree, to_networkx
from torch_sparse import SparseTensor

from models.baselines import MLP, GCN, GAT
from models.ppr_gnn import AdaptivePPRGNN
from models.dual_graph import DualGraphGNN


DATA_ROOT = os.environ.get("OGB_DATA_ROOT", os.path.join(REPO_ROOT, "data"))
OUT_DIR = os.path.join(REPO_ROOT, "iterations", "iter1", "results")
os.makedirs(OUT_DIR, exist_ok=True)


def build_views_v2(data, k=10, svd_dim=128, struct_mode="none"):
    """
    struct_mode:
      - 'none': 仅原始特征 X
      - 'pr_deg': 拼接连续 2 维结构特征 (PageRank + log1p(degree))
      - 'comm_mean': 拼接低维社区均值特征 (16维 SVD 社区平均表示 + PR + log1p(deg)，替代高维稀疏 one-hot)
    """
    x_cpu = data.x.cpu()
    svd = TruncatedSVD(n_components=min(svd_dim, x_cpu.size(1) - 1), random_state=42)
    x_svd = svd.fit_transform(x_cpu.numpy())

    knn = kneighbors_graph(x_svd, n_neighbors=k, mode="connectivity", metric="cosine", include_self=False)
    knn = knn.maximum(knn.T).tocoo()
    edge_index_feat = torch.tensor(np.array([knn.row, knn.col]), dtype=torch.long)

    if struct_mode == "none":
        return x_cpu, edge_index_feat

    G = to_networkx(data, to_undirected=True)
    pr = nx.pagerank(G, alpha=0.85)
    pr_feat = torch.tensor([pr[i] for i in range(data.num_nodes)], dtype=torch.float).unsqueeze(1)
    pr_feat = (pr_feat - pr_feat.mean()) / (pr_feat.std() + 1e-6) * 0.1
    deg_feat = torch.tensor([G.degree[i] for i in range(data.num_nodes)], dtype=torch.float).unsqueeze(1)
    deg_feat = torch.log1p(deg_feat)
    deg_feat = (deg_feat - deg_feat.mean()) / (deg_feat.std() + 1e-6) * 0.1

    if struct_mode == "pr_deg":
        x_aug = torch.cat([x_cpu, pr_feat, deg_feat], dim=1)
        return x_aug, edge_index_feat

    if struct_mode == "comm_mean":
        part = community_louvain.best_partition(G, random_state=42)
        comm_ids = np.array([part[i] for i in range(data.num_nodes)])
        x_svd_16 = x_svd[:, :16]
        comm_mean = np.zeros_like(x_svd_16, dtype=np.float32)
        for c in np.unique(comm_ids):
            mask = comm_ids == c
            comm_mean[mask] = x_svd_16[mask].mean(axis=0)
        comm_t = torch.tensor(comm_mean, dtype=torch.float) * 0.2
        x_aug = torch.cat([x_cpu, pr_feat, deg_feat, comm_t], dim=1)
        return x_aug, edge_index_feat

    raise ValueError(f"Unknown struct_mode: {struct_mode}")


def apply_citation_cs(probs, data, adj_norm, device):
    y_soft = probs.to(device)
    train_idx = data.train_mask.nonzero(as_tuple=False).view(-1).to(device)
    y_train = data.y[train_idx].to(device)
    cs = CorrectAndSmooth(
        num_correction_layers=50,
        correction_alpha=0.8,
        num_smoothing_layers=50,
        smoothing_alpha=0.8,
        autoscale=True,
    )
    y_soft = cs.correct(y_soft, y_train, train_idx, adj_norm)
    y_soft = cs.smooth(y_soft, y_train, train_idx, adj_norm)
    pred = y_soft.argmax(dim=-1)
    val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item() * 100
    test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item() * 100
    return val_acc, test_acc


def train_and_eval_seeds(ds_name, model_type, data, num_classes, device, x_in=None, edge_feat=None, K=10, num_seeds=10, collect_degree_slice=False, run_cs=False):
    adj = SparseTensor.from_edge_index(data.edge_index, sparse_sizes=(data.num_nodes, data.num_nodes)).to_symmetric()
    deg_inv_sqrt = adj.sum(dim=1).to(torch.float).pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0
    adj_norm = (deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)).to(device)

    deg = degree(data.edge_index[0], num_nodes=data.num_nodes).to(device)
    in_dim = x_in.size(1) if x_in is not None else data.x.size(1)
    x_use = x_in.to(device) if x_in is not None else data.x.to(device)
    ef_use = edge_feat.to(device) if edge_feat is not None else None
    data = data.to(device)

    slices = {
        "isolated_deg0": data.test_mask & (deg == 0),
        "leaf_deg1": data.test_mask & (deg == 1),
        "connected_deg2p": data.test_mask & (deg >= 2),
    }

    val_accs, test_accs = [], []
    cs_val_accs, cs_test_accs = [], []
    slice_accs = {k: [] for k in slices}

    for seed in range(num_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if model_type == "mlp":
            model = MLP(in_dim, 64, num_classes, num_layers=2, dropout=0.5, use_bn=False).to(device)
        elif model_type == "gcn":
            model = GCN(in_dim, 64, num_classes, num_layers=2, dropout=0.5, use_bn=False).to(device)
        elif model_type == "gat":
            model = GAT(in_dim, 8, num_classes, heads=8, dropout=0.6).to(device)
        elif model_type == "ppr":
            model = AdaptivePPRGNN(in_dim, 64, num_classes, K=K, alpha=0.1, dropout=0.5, prop_dropout=0.2).to(device)
        elif model_type == "dual":
            model = DualGraphGNN(in_dim, 64, num_classes, dropout=0.5).to(device)
        else:
            raise ValueError(model_type)

        if model_type == "ppr":
            lin_p = [p for n, p in model.named_parameters() if "hop_weights" not in n]
            hop_p = [p for n, p in model.named_parameters() if "hop_weights" in n]
            opt = torch.optim.Adam([{"params": lin_p, "lr": 0.01, "weight_decay": 5e-4}, {"params": hop_p, "lr": 0.01, "weight_decay": 0.0}])
        else:
            opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

        best_val, best_test, best_pred, best_probs = 0.0, 0.0, None, None
        for _ in range(300):
            model.train()
            opt.zero_grad()
            out = model(x_use, data.edge_index, ef_use) if model_type == "dual" else model(x_use, data.edge_index)
            loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            opt.step()

            model.eval()
            with torch.no_grad():
                logits = model(x_use, data.edge_index, ef_use) if model_type == "dual" else model(x_use, data.edge_index)
                pred = logits.argmax(dim=-1)
                va = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item() * 100
                ta = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item() * 100
                if va > best_val:
                    best_val, best_test = va, ta
                    best_pred = pred.detach()
                    best_probs = F.softmax(logits, dim=-1).detach()

        val_accs.append(best_val)
        test_accs.append(best_test)
        if collect_degree_slice:
            for sk, smask in slices.items():
                if smask.sum() > 0:
                    s_acc = (best_pred[smask] == data.y[smask]).float().mean().item() * 100
                    slice_accs[sk].append(s_acc)
        if run_cs:
            cv, ct = apply_citation_cs(best_probs, data, adj_norm, device)
            cs_val_accs.append(cv)
            cs_test_accs.append(ct)

    res = {
        "val_mean": round(float(np.mean(val_accs)), 2),
        "val_std": round(float(np.std(val_accs, ddof=1)), 2),
        "test_mean": round(float(np.mean(test_accs)), 2),
        "test_std": round(float(np.std(test_accs, ddof=1)), 2),
    }
    if collect_degree_slice:
        res["slices"] = {
            sk: {
                "n": int(slices[sk].sum().item()),
                "mean": round(float(np.mean(v)), 2),
                "std": round(float(np.std(v, ddof=1)), 2),
            }
            for sk, v in slice_accs.items()
        }
    if run_cs:
        res["cs_val_mean"] = round(float(np.mean(cs_val_accs)), 2)
        res["cs_test_mean"] = round(float(np.mean(cs_test_accs)), 2)
        res["cs_test_std"] = round(float(np.std(cs_test_accs, ddof=1)), 2)
    return res


def extract_cora_embeddings(device):
    """P2-5: 抽取 Cora 测试集上 MLP、GCN (no BN)、AdaptivePPRGNN (K=10) 倒数第二层隐藏表示"""
    print("\n=== [P2-5] Extracting Cora Penultimate Embeddings for t-SNE ===", flush=True)
    ds = Planetoid(root=DATA_ROOT, name="Cora", transform=T.NormalizeFeatures())
    data = ds[0].to(device)
    emb_dict = {"y_test": data.y[data.test_mask].cpu().numpy()}

    for name in ["mlp", "gcn", "ppr"]:
        torch.manual_seed(0)
        np.random.seed(0)
        if name == "mlp":
            model = MLP(ds.num_features, 64, ds.num_classes, num_layers=2, dropout=0.5, use_bn=False).to(device)
        elif name == "gcn":
            model = GCN(ds.num_features, 64, ds.num_classes, num_layers=2, dropout=0.5, use_bn=False).to(device)
        else:
            model = AdaptivePPRGNN(ds.num_features, 64, ds.num_classes, K=10, alpha=0.1, dropout=0.5, prop_dropout=0.2).to(device)

        opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        best_val, best_emb = 0.0, None
        for _ in range(300):
            model.train()
            opt.zero_grad()
            out = model(data.x, data.edge_index)
            loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            opt.step()

            model.eval()
            with torch.no_grad():
                logits = model(data.x, data.edge_index)
                va = (logits.argmax(-1)[data.val_mask] == data.y[data.val_mask]).float().mean().item()
                if va > best_val:
                    best_val = va
                    if name == "mlp":
                        h = F.relu(model.lins[0](data.x))
                    elif name == "gcn":
                        h = F.relu(model.convs[0](data.x, data.edge_index))
                    else:
                        # AdaptivePPRGNN: 取传播后的最终 logits 表示（或 64 维传播表示）
                        # 为真实反映多跳 PPR 传播后的聚类效果，取传播后的最终特征表示 logits (7D) 或传播 64D
                        # 这里使用 PPR 传播后的 64D 隐藏表示（更公平，同为 64 维）
                        h0 = F.relu(model.lin1(data.x))
                        row, col = model._cached_edge_index
                        norm = model._cached_norm
                        h_cur = h0
                        h_out = model.hop_weights[0] * h_cur
                        for k in range(1, model.K + 1):
                            msg = h_cur[col] * norm.unsqueeze(-1)
                            h_cur = torch.zeros_like(h_cur).index_add_(0, row, msg)
                            h_out = h_out + model.hop_weights[k] * h_cur
                        h = h_out
                    best_emb = h[data.test_mask].cpu().numpy()
        emb_dict[f"emb_{name}"] = best_emb
        print(f"  Extracted Cora {name} test embeddings: shape={best_emb.shape}, best_val={best_val*100:.2f}%", flush=True)

    np.savez(os.path.join(OUT_DIR, "cora_tsne_embeddings.npz"), **emb_dict)


def main():
    global DATA_ROOT, OUT_DIR
    parser = argparse.ArgumentParser(description="Run Iter 1 P1/P2 Citation experiments.")
    parser.add_argument("--data_root", type=str, default=DATA_ROOT)
    parser.add_argument("--out_dir", type=str, default=OUT_DIR)
    args = parser.parse_args()
    DATA_ROOT, OUT_DIR = args.data_root, args.out_dir
    os.makedirs(OUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. P1-3.1: CiteSeer 按节点度切片评估
    print("=== [P1-3.1] CiteSeer Degree-Sliced Evaluation (10 Seeds) ===", flush=True)
    ds_cite = Planetoid(root=DATA_ROOT, name="CiteSeer", transform=T.NormalizeFeatures())
    data_cite = ds_cite[0]
    x_none_c, ef_c = build_views_v2(data_cite, k=10, struct_mode="none")
    deg_slice_res = {}
    for name, mtype, x_in, ef in [
        ("mlp", "mlp", None, None),
        ("gcn_nobn", "gcn", None, None),
        ("gat", "gat", None, None),
        ("dual_knn", "dual", x_none_c, ef_c),
    ]:
        r = train_and_eval_seeds("CiteSeer", mtype, data_cite, ds_cite.num_classes, device, x_in=x_in, edge_feat=ef, collect_degree_slice=True, run_cs=False)
        deg_slice_res[name] = r
        sl = r["slices"]
        print(
            f"  [CiteSeer {name:10s}] All={r['test_mean']:.2f}±{r['test_std']:.2f}% | "
            f"deg=0(n={sl['isolated_deg0']['n']}): {sl['isolated_deg0']['mean']:.2f}% | "
            f"deg=1(n={sl['leaf_deg1']['n']}): {sl['leaf_deg1']['mean']:.2f}% | "
            f"deg>=2(n={sl['connected_deg2p']['n']}): {sl['connected_deg2p']['mean']:.2f}%",
            flush=True,
        )
    with open(os.path.join(OUT_DIR, "citeseer_degree_slice.json"), "w", encoding="utf-8") as f:
        json.dump(deg_slice_res, f, indent=2, ensure_ascii=False)

    # 2. P1-3.2a: 结构特征改进消融 (pr_deg & comm_mean) on Cora & CiteSeer
    print("\n=== [P1-3.2a] Innovation B Improved Structural Feature Ablation (10 Seeds) ===", flush=True)
    struct_ablation = {}
    for ds_name in ["Cora", "CiteSeer"]:
        ds = Planetoid(root=DATA_ROOT, name=ds_name, transform=T.NormalizeFeatures())
        data = ds[0]
        struct_ablation[ds_name] = {}
        for mode in ["pr_deg", "comm_mean"]:
            x_aug, ef = build_views_v2(data, k=10, struct_mode=mode)
            r_gcn = train_and_eval_seeds(ds_name, "gcn", data, ds.num_classes, device, x_in=x_aug)
            r_dual = train_and_eval_seeds(ds_name, "dual", data, ds.num_classes, device, x_in=x_aug, edge_feat=ef)
            struct_ablation[ds_name][f"gcn_{mode}"] = r_gcn
            struct_ablation[ds_name][f"dual_{mode}"] = r_dual
            print(
                f"  [{ds_name:8s} | {mode:9s}] GCN+{mode}: {r_gcn['test_mean']:.2f}±{r_gcn['test_std']:.2f}% | "
                f"Dual+{mode}: {r_dual['test_mean']:.2f}±{r_dual['test_std']:.2f}%",
                flush=True,
            )
    with open(os.path.join(OUT_DIR, "citation_struct_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(struct_ablation, f, indent=2, ensure_ascii=False)

    # 3. P1-3.2b: 小图 + C&S 完整对照 (GCN, AdaptivePPRGNN, DualGraphGNN)
    print("\n=== [P1-3.2b] Citation Models + C&S Comparison (10 Seeds) ===", flush=True)
    cit_cs = {}
    for ds_name in ["Cora", "CiteSeer"]:
        ds = Planetoid(root=DATA_ROOT, name=ds_name, transform=T.NormalizeFeatures())
        data = ds[0]
        x_none, ef = build_views_v2(data, k=10, struct_mode="none")
        cit_cs[ds_name] = {}
        ppr_k = 10 if ds_name == "Cora" else 20
        for name, mtype, x_in, e_f, k_val in [
            ("mlp", "mlp", None, None, 10),
            ("gcn_nobn", "gcn", None, None, 10),
            ("ppr_gnn", "ppr", None, None, ppr_k),
            ("dual_knn", "dual", x_none, ef, 10),
        ]:
            r = train_and_eval_seeds(ds_name, mtype, data, ds.num_classes, device, x_in=x_in, edge_feat=e_f, K=k_val, run_cs=True)
            cit_cs[ds_name][name] = r
            print(
                f"  [{ds_name:8s} | {name:10s}] Base={r['test_mean']:.2f}±{r['test_std']:.2f}% -> "
                f"+C&S={r['cs_test_mean']:.2f}±{r['cs_test_std']:.2f}%",
                flush=True,
            )
    with open(os.path.join(OUT_DIR, "citation_cs_all.json"), "w", encoding="utf-8") as f:
        json.dump(cit_cs, f, indent=2, ensure_ascii=False)

    # 4. P2-5: Cora t-SNE embeddings
    extract_cora_embeddings(device)
    print("\nAll P1/P2 Citation iter1 experiments finished!", flush=True)


if __name__ == "__main__":
    main()
