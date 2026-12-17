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
from sklearn.linear_model import LogisticRegression
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import Node2Vec, CorrectAndSmooth
import torch_geometric.transforms as T
from torch_sparse import SparseTensor

from models.baselines import MLP, GCN, GraphSAGE, GAT
from models.ppr_gnn import AdaptivePPRGNN
from models.dual_graph import build_augmented_views, DualGraphGNN


def run_node2vec(data, device, num_seeds, epochs=100, lr=0.01):
    test_accs = []
    val_accs = []
    train_mask = data.train_mask.cpu().numpy()
    val_mask = data.val_mask.cpu().numpy()
    test_mask = data.test_mask.cpu().numpy()
    y_np = data.y.cpu().numpy()

    for seed in range(num_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = Node2Vec(
            data.edge_index,
            embedding_dim=128,
            walk_length=20,
            context_size=10,
            walks_per_node=10,
            num_negative_samples=1,
            p=1.0,
            q=1.0,
            sparse=True,
            num_nodes=data.num_nodes,
        ).to(device)
        loader = model.loader(batch_size=128, shuffle=True, num_workers=0)
        optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=lr)

        model.train()
        for _ in range(epochs):
            for pos_rw, neg_rw in loader:
                optimizer.zero_grad()
                loss = model.loss(pos_rw.to(device), neg_rw.to(device))
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            z = model().cpu().numpy()

        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
        clf.fit(z[train_mask], y_np[train_mask])
        val_acc = float((clf.predict(z[val_mask]) == y_np[val_mask]).mean())
        test_acc = float((clf.predict(z[test_mask]) == y_np[test_mask]).mean())
        val_accs.append(val_acc)
        test_accs.append(test_acc)

    return val_accs, test_accs


def apply_citation_cs(probs, data, device):
    adj = SparseTensor.from_edge_index(data.edge_index, sparse_sizes=(data.num_nodes, data.num_nodes))
    adj = adj.to_symmetric().to(device)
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
    y_soft = cs.correct(y_soft, y_train, train_idx, adj)
    y_soft = cs.smooth(y_soft, y_train, train_idx, adj)
    pred = y_soft.argmax(dim=-1)
    val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
    test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
    return val_acc, test_acc


def run_citation(args):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Planetoid(root=args.data_root, name=args.dataset, transform=T.NormalizeFeatures())
    data = dataset[0]

    if args.model == "node2vec":
        val_accs, test_accs = run_node2vec(data, device, args.num_seeds, epochs=args.n2v_epochs, lr=args.lr)
        elapsed = time.time() - t0
        acc_t = torch.tensor(test_accs) * 100
        val_t = torch.tensor(val_accs) * 100
        print(
            f"[{args.dataset} | node2vec] Val: {val_t.mean():.2f}% ± {val_t.std():.2f}% | "
            f"Test: {acc_t.mean():.2f}% ± {acc_t.std():.2f}% ({elapsed:.1f}s)"
        )
        result = {
            "dataset": args.dataset,
            "tag": args.tag or "node2vec",
            "model": "node2vec",
            "num_seeds": args.num_seeds,
            "val_mean": float(val_t.mean()),
            "val_std": float(val_t.std()),
            "test_mean": float(acc_t.mean()),
            "test_std": float(acc_t.std()),
            "test_accs": [round(a * 100, 4) for a in test_accs],
            "elapsed_sec": round(elapsed, 2),
        }
        save_result(args, result)
        return

    x_aug, edge_index_feat = None, None
    if args.model in ("dual_graph", "gcn_struct"):
        x_aug, edge_index_feat = build_augmented_views(
            data, k=args.knn_k, svd_dim=args.svd_dim, use_struct_feats=not args.no_struct_feats
        )
        x_aug, edge_index_feat = x_aug.to(device), edge_index_feat.to(device)
        in_dim = x_aug.size(1)
    else:
        in_dim = dataset.num_features
    data = data.to(device)

    val_accs, test_accs = [], []
    cs_val_accs, cs_test_accs = [], []
    learned_hop_weights = []

    for seed in range(args.num_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if args.model == "mlp":
            model = MLP(in_dim, args.hidden_dim, dataset.num_classes, num_layers=args.num_layers, dropout=args.dropout, use_bn=args.use_bn).to(device)
        elif args.model in ("gcn", "gcn_struct"):
            model = GCN(in_dim, args.hidden_dim, dataset.num_classes, num_layers=args.num_layers, dropout=args.dropout, use_bn=args.use_bn).to(device)
        elif args.model == "sage":
            model = GraphSAGE(in_dim, args.hidden_dim, dataset.num_classes, num_layers=args.num_layers, dropout=args.dropout, use_bn=args.use_bn).to(device)
        elif args.model == "gat":
            model = GAT(in_dim, 8, dataset.num_classes, heads=8, dropout=0.6).to(device)
        elif args.model == "ppr_gnn":
            model = AdaptivePPRGNN(
                in_dim,
                args.hidden_dim,
                dataset.num_classes,
                K=args.K,
                alpha=args.alpha,
                dropout=args.dropout,
                prop_dropout=args.prop_dropout,
            ).to(device)
        elif args.model == "dual_graph":
            model = DualGraphGNN(in_dim, args.hidden_dim, dataset.num_classes, dropout=args.dropout).to(device)
        else:
            raise ValueError(f"Unknown model: {args.model}")

        if args.model == "ppr_gnn":
            lin_params = [p for n, p in model.named_parameters() if "hop_weights" not in n]
            hop_params = [p for n, p in model.named_parameters() if "hop_weights" in n]
            optimizer = torch.optim.Adam(
                [
                    {"params": lin_params, "lr": args.lr, "weight_decay": args.weight_decay},
                    {"params": hop_params, "lr": args.hop_lr, "weight_decay": 0.0},
                ]
            )
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        best_val, best_test, best_probs = 0.0, 0.0, None
        best_hop_w = None

        for _ in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()
            if args.model == "dual_graph":
                out = model(x_aug, data.edge_index, edge_index_feat)
            elif args.model == "gcn_struct":
                out = model(x_aug, data.edge_index)
            else:
                out = model(data.x, data.edge_index)
            loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                if args.model == "dual_graph":
                    logits = model(x_aug, data.edge_index, edge_index_feat)
                elif args.model == "gcn_struct":
                    logits = model(x_aug, data.edge_index)
                else:
                    logits = model(data.x, data.edge_index)
                pred = logits.argmax(dim=-1)
                val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
                test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
                if val_acc > best_val:
                    best_val, best_test = val_acc, test_acc
                    if args.use_cs:
                        best_probs = F.softmax(logits, dim=-1).detach()
                    if args.model == "ppr_gnn":
                        best_hop_w = model.hop_weights.detach().cpu().tolist()

        val_accs.append(best_val)
        test_accs.append(best_test)
        if best_hop_w is not None:
            learned_hop_weights.append(best_hop_w)
        if args.use_cs and best_probs is not None:
            c_val, c_test = apply_citation_cs(best_probs, data, device)
            cs_val_accs.append(c_val)
            cs_test_accs.append(c_test)

    elapsed = time.time() - t0
    acc_t = torch.tensor(test_accs) * 100
    val_t = torch.tensor(val_accs) * 100
    tag = args.tag or f"{args.model}_bn{int(args.use_bn)}"
    msg = (
        f"[{args.dataset} | {tag}] Val: {val_t.mean():.2f}% ± {val_t.std():.2f}% | "
        f"Test: {acc_t.mean():.2f}% ± {acc_t.std():.2f}% ({elapsed:.1f}s)"
    )
    if args.use_cs and cs_test_accs:
        cs_t = torch.tensor(cs_test_accs) * 100
        msg += f" | +C&S Test: {cs_t.mean():.2f}% ± {cs_t.std():.2f}%"
    print(msg)

    result = {
        "dataset": args.dataset,
        "tag": tag,
        "model": args.model,
        "use_bn": args.use_bn,
        "num_layers": args.num_layers,
        "hidden_dim": args.hidden_dim,
        "K": args.K,
        "alpha": args.alpha,
        "prop_dropout": args.prop_dropout,
        "knn_k": args.knn_k,
        "use_struct_feats": not args.no_struct_feats,
        "num_seeds": args.num_seeds,
        "val_mean": float(val_t.mean()),
        "val_std": float(val_t.std()),
        "test_mean": float(acc_t.mean()),
        "test_std": float(acc_t.std()),
        "test_accs": [round(a * 100, 4) for a in test_accs],
        "elapsed_sec": round(elapsed, 2),
    }
    if learned_hop_weights:
        result["mean_hop_weights"] = np.mean(learned_hop_weights, axis=0).tolist()
    if args.use_cs and cs_test_accs:
        cs_t = torch.tensor(cs_test_accs) * 100
        cs_v = torch.tensor(cs_val_accs) * 100
        result["cs_val_mean"] = float(cs_v.mean())
        result["cs_test_mean"] = float(cs_t.mean())
        result["cs_test_std"] = float(cs_t.std())

    save_result(args, result)


def save_result(args, result):
    if args.result_dir:
        os.makedirs(args.result_dir, exist_ok=True)
        fname = f"citation_{args.dataset}_{result['tag']}.json"
        with open(os.path.join(args.result_dir, fname), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Cora", choices=["Cora", "CiteSeer"])
    parser.add_argument(
        "--model",
        type=str,
        default="ppr_gnn",
        choices=["mlp", "node2vec", "gcn", "gcn_struct", "sage", "gat", "ppr_gnn", "dual_graph"],
    )
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--data_root", type=str, default=os.environ.get("OGB_DATA_ROOT", os.path.join(REPO_ROOT, "data")))
    parser.add_argument("--result_dir", type=str, default=os.path.join(REPO_ROOT, "results", "citation"))
    parser.add_argument("--num_seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--n2v_epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--hop_lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--prop_dropout", type=float, default=0.2)
    parser.add_argument("--use_bn", action="store_true", help="小图默认关闭 BN，传入此项开启消融对比")
    parser.add_argument("--use_cs", action="store_true", help="是否追加 Correct & Smooth 后处理")
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--knn_k", type=int, default=10)
    parser.add_argument("--svd_dim", type=int, default=128)
    parser.add_argument("--no_struct_feats", action="store_true")
    run_citation(parser.parse_args())
