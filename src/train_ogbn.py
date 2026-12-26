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
from torch.utils.data import DataLoader, TensorDataset
from ogb.nodeproppred import PygNodePropPredDataset, Evaluator
from torch_geometric.loader import NeighborLoader, ClusterData, ClusterLoader
from torch_sparse import SparseTensor

from models.baselines import MLP, GCN, GraphSAGE
from models.ppr_gnn import precompute_ppr_features, DecoupledAdaptivePPR
from models.correct_smooth import evaluate_probs, apply_correct_and_smooth


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_total = time.time()
    dataset = PygNodePropPredDataset(name="ogbn-products", root=args.data_root)
    data = dataset[0]
    split_idx = dataset.get_idx_split()
    evaluator = Evaluator(name="ogbn-products")

    best_val, best_test, best_train = 0.0, 0.0, 0.0
    best_probs = None
    precompute_time = 0.0
    epoch_times = []

    if args.model == "gcn_sparse":
        # 全图稀疏矩阵模式：CPU 预归一化 SparseTensor + normalize=False，3层 hidden=128（峰值 ~17 GiB）
        t0 = time.time()
        adj = SparseTensor.from_edge_index(data.edge_index, sparse_sizes=(data.num_nodes, data.num_nodes))
        adj = adj.to_symmetric().set_diag()
        deg = adj.sum(dim=1).to(torch.float)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0
        adj = deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)
        adj = adj.to(device)
        x = data.x.to(device)
        y = data.y.squeeze(-1).to(device)
        train_idx = split_idx["train"].to(device)
        precompute_time = time.time() - t0

        model = GCN(
            data.num_features, args.hidden_dim, dataset.num_classes,
            num_layers=3, dropout=0.5, use_bn=True, cached=False, normalize=False,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        for epoch in range(1, args.epochs + 1):
            t_ep = time.time()
            model.train()
            optimizer.zero_grad()
            out = model(x, adj)
            loss = F.cross_entropy(out[train_idx], y[train_idx])
            loss.backward()
            optimizer.step()
            epoch_times.append(time.time() - t_ep)

            if epoch % args.eval_every == 0 or epoch == args.epochs:
                model.eval()
                with torch.no_grad():
                    logits = model(x, adj)
                    probs = F.softmax(logits, dim=-1).cpu()
                res = evaluate_probs(probs, data.y, split_idx, evaluator)
                print(
                    f"[gcn_sparse s={args.seed}] Epoch {epoch:03d} | Loss: {loss.item():.4f} | "
                    f"Val: {res['valid']*100:.2f}% | Test: {res['test']*100:.2f}% | {epoch_times[-1]:.2f}s/ep",
                    flush=True,
                )
                if res["valid"] > best_val:
                    best_val, best_test, best_train = res["valid"], res["test"], res["train"]
                    best_probs = probs

    elif args.model == "cluster_gcn":
        # Level 2: Cluster-GCN（呼应 Lecture 13 METIS 社区划分）
        t0 = time.time()
        train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        train_mask[split_idx["train"]] = True
        data.train_mask = train_mask
        save_dir = os.path.join(args.data_root, "ogbn_products", "cluster_cache")
        os.makedirs(save_dir, exist_ok=True)
        cluster_data = ClusterData(data, num_parts=1500, recursive=False, save_dir=save_dir)
        train_loader = ClusterLoader(cluster_data, batch_size=32, shuffle=True, num_workers=4)
        eval_loader = NeighborLoader(
            data, input_nodes=None, num_neighbors=[-1], batch_size=4096, shuffle=False, num_workers=4
        )
        precompute_time = time.time() - t0
        print(f"[cluster_gcn s={args.seed}] ClusterData ready in {precompute_time:.1f}s", flush=True)

        model = GraphSAGE(data.num_features, args.hidden_dim, dataset.num_classes, num_layers=3, dropout=0.5, use_bn=True).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        for epoch in range(1, args.epochs + 1):
            t_ep = time.time()
            model.train()
            total_loss = 0.0
            steps = 0
            for batch in train_loader:
                batch = batch.to(device)
                if batch.train_mask.sum() == 0:
                    continue
                optimizer.zero_grad()
                out = model(batch.x, batch.edge_index)
                loss = F.cross_entropy(out[batch.train_mask], batch.y[batch.train_mask].squeeze(-1))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                steps += 1
            epoch_times.append(time.time() - t_ep)

            if epoch % args.eval_every == 0 or epoch == args.epochs:
                logits = model.inference(data.x, eval_loader, device)
                probs = F.softmax(logits, dim=-1)
                res = evaluate_probs(probs, data.y, split_idx, evaluator)
                print(
                    f"[cluster_gcn s={args.seed}] Epoch {epoch:02d} | Loss: {total_loss/max(steps,1):.4f} | "
                    f"Val: {res['valid']*100:.2f}% | Test: {res['test']*100:.2f}% | {epoch_times[-1]:.1f}s/ep",
                    flush=True,
                )
                if res["valid"] > best_val:
                    best_val, best_test, best_train = res["valid"], res["test"], res["train"]
                    best_probs = probs

    elif args.model == "sage":
        train_loader = NeighborLoader(
            data,
            input_nodes=split_idx["train"],
            num_neighbors=[15, 10, 5],
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=6,
            persistent_workers=True,
        )
        eval_loader = NeighborLoader(
            data,
            input_nodes=None,
            num_neighbors=[-1],
            batch_size=4096,
            shuffle=False,
            num_workers=6,
        )
        model = GraphSAGE(data.num_features, args.hidden_dim, dataset.num_classes, num_layers=3, dropout=0.5, use_bn=True).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        for epoch in range(1, args.epochs + 1):
            t_ep = time.time()
            model.train()
            total_loss = 0.0
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                out = model(batch.x, batch.edge_index)[: batch.batch_size]
                loss = F.cross_entropy(out, batch.y[: batch.batch_size].squeeze(-1))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            epoch_times.append(time.time() - t_ep)

            if epoch % args.eval_every == 0 or epoch == args.epochs:
                logits = model.inference(data.x, eval_loader, device)
                probs = F.softmax(logits, dim=-1)
                res = evaluate_probs(probs, data.y, split_idx, evaluator)
                print(
                    f"[sage s={args.seed}] Epoch {epoch:02d} | Loss: {total_loss/len(train_loader):.4f} | "
                    f"Val: {res['valid']*100:.2f}% | Test: {res['test']*100:.2f}% | {epoch_times[-1]:.1f}s/ep",
                    flush=True,
                )
                if res["valid"] > best_val:
                    best_val, best_test, best_train = res["valid"], res["test"], res["train"]
                    best_probs = probs

    elif args.model in ("mlp", "decoupled_ppr", "decoupled_ppr_nogate"):
        if args.model.startswith("decoupled_ppr"):
            t0 = time.time()
            hop_feats = precompute_ppr_features(
                data.x, data.edge_index, data.num_nodes,
                K=args.K, prop_mode=args.prop_mode, l2_norm=args.l2_norm,
            )
            precompute_time = time.time() - t0
            in_dim = hop_feats[0].size(1)
            print(
                f"[{args.model} s={args.seed} mode={args.prop_mode} l2={args.l2_norm}] "
                f"Precomputed {args.K+1} hops (dim={in_dim}) on CPU in {precompute_time:.1f}s",
                flush=True,
            )
            node_gate = args.model == "decoupled_ppr"
            model = DecoupledAdaptivePPR(
                in_dim, args.hidden_dim, dataset.num_classes, K=args.K, dropout=0.5, node_gate=node_gate
            ).to(device)
        else:
            hop_feats = [data.x]
            model = MLP(data.num_features, args.hidden_dim, dataset.num_classes, num_layers=3, dropout=0.5, use_bn=True).to(device)

        train_idx = split_idx["train"]
        # 将训练集特征常驻 GPU（~0.86 GB），彻底消除 CPU 索引与 PCIe 瓶颈
        train_hop_feats = [f[train_idx].to(device) for f in hop_feats]
        train_y = data.y[train_idx].squeeze(-1).to(device)
        num_train = train_idx.size(0)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        for epoch in range(1, args.epochs + 1):
            t_ep = time.time()
            model.train()
            total_loss = 0.0
            perm = torch.randperm(num_train, device=device)
            num_batches = 0
            for start in range(0, num_train, args.batch_size):
                b_idx = perm[start : start + args.batch_size]
                optimizer.zero_grad()
                if args.model.startswith("decoupled_ppr"):
                    out = model([f[b_idx] for f in train_hop_feats])
                else:
                    out = model(train_hop_feats[0][b_idx])
                loss = F.cross_entropy(out, train_y[b_idx])
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                num_batches += 1
            epoch_times.append(time.time() - t_ep)

            if epoch % args.eval_every == 0 or epoch == args.epochs:
                model.eval()
                probs_list = []
                eval_bs = 32768
                with torch.no_grad():
                    for start in range(0, data.num_nodes, eval_bs):
                        end = min(start + eval_bs, data.num_nodes)
                        if args.model.startswith("decoupled_ppr"):
                            logits = model([f[start:end].to(device) for f in hop_feats])
                        else:
                            logits = model(hop_feats[0][start:end].to(device))
                        probs_list.append(F.softmax(logits, dim=-1).cpu())
                probs = torch.cat(probs_list, dim=0)
                res = evaluate_probs(probs, data.y, split_idx, evaluator)
                print(
                    f"[{args.model} s={args.seed}] Epoch {epoch:02d} | Loss: {total_loss/max(num_batches,1):.4f} | "
                    f"Val: {res['valid']*100:.2f}% | Test: {res['test']*100:.2f}% | {epoch_times[-1]:.2f}s/ep",
                    flush=True,
                )
                if res["valid"] > best_val:
                    best_val, best_test, best_train = res["valid"], res["test"], res["train"]
                    best_probs = probs

    peak_mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

    os.makedirs(args.result_dir, exist_ok=True)
    if args.save_probs and best_probs is not None:
        save_path = os.path.join(args.result_dir, f"{args.model}_s{args.seed}_probs.pt")
        torch.save(best_probs, save_path)

    cs_res, cs_time = None, 0.0
    if args.use_cs and best_probs is not None:
        # 释放训练图显存以防 C&S 阶段显存不足
        if device.type == "cuda":
            torch.cuda.empty_cache()
        cs_res, cs_time = apply_correct_and_smooth(best_probs, data, split_idx, evaluator, device)
        print(
            f"[{args.model} s={args.seed} + C&S | {cs_time:.1f}s] "
            f"Train: {cs_res['train']*100:.2f}% | Valid: {cs_res['valid']*100:.2f}% | Test: {cs_res['test']*100:.2f}%",
            flush=True,
        )

    summary = {
        "model": args.model,
        "seed": args.seed,
        "hidden_dim": args.hidden_dim,
        "epochs": args.epochs,
        "K": args.K if args.model.startswith("decoupled_ppr") else None,
        "prop_mode": args.prop_mode if args.model.startswith("decoupled_ppr") else None,
        "l2_norm": args.l2_norm if args.model.startswith("decoupled_ppr") else None,
        "precompute_time_sec": round(precompute_time, 2),
        "mean_epoch_time_sec": round(float(np.mean(epoch_times)), 3) if epoch_times else 0.0,
        "total_time_sec": round(time.time() - t_total, 2),
        "peak_gpu_mem_gb": round(peak_mem_gb, 2),
        "train_acc": round(best_train * 100, 4),
        "val_acc": round(best_val * 100, 4),
        "test_acc": round(best_test * 100, 4),
    }
    if cs_res is not None:
        summary["cs_time_sec"] = round(cs_time, 2)
        summary["cs_train_acc"] = round(cs_res["train"] * 100, 4)
        summary["cs_val_acc"] = round(cs_res["valid"] * 100, 4)
        summary["cs_test_acc"] = round(cs_res["test"] * 100, 4)

    json_path = os.path.join(args.result_dir, f"ogbn_{args.model}_s{args.seed}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved summary to {json_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="decoupled_ppr",
        choices=["mlp", "gcn_sparse", "cluster_gcn", "sage", "decoupled_ppr", "decoupled_ppr_nogate"],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument(
        "--prop_mode",
        type=str,
        default="sym",
        choices=["sym", "rw", "dual"],
        help="离线多跳特征传播算子: sym (原版对称归一化), rw (无自环行均值 D^{-1}A), dual (双算子拼接)",
    )
    parser.add_argument(
        "--l2_norm",
        action="store_true",
        help="启用逐跳节点级 L2 行归一化 F.normalize(p=2, dim=-1) 以消除跨度数模长偏移 (改进一)",
    )
    parser.add_argument("--use_cs", action="store_true", help="对最优验证集预测执行 C&S 后处理")
    parser.add_argument("--save_probs", action="store_true")
    parser.add_argument("--data_root", type=str, default=os.environ.get("OGB_DATA_ROOT", os.path.join(REPO_ROOT, "data")))
    parser.add_argument("--result_dir", type=str, default=os.path.join(REPO_ROOT, "results", "ogbn"))
    main(parser.parse_args())
